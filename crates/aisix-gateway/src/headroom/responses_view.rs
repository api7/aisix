//! The Chat-shaped Headroom turn for a provider that speaks native Responses.

use bytes::Bytes;
use serde_json::{json, Value};

use super::{transcript, Failure, Wire, RETRIEVE};

pub(super) fn input_as_messages(input: &Value) -> Value {
    Value::Array(
        input
            .as_array()
            .into_iter()
            .flatten()
            .map(|item| {
                if item["type"]
                    .as_str()
                    .is_some_and(transcript::is_responses_tool_result)
                {
                    let mut row = json!({
                        "role": "tool",
                        "content": chat_content(&item["output"]),
                    });
                    // An output may answer no call.
                    if let Some(id) = transcript::result_id(item) {
                        row["tool_call_id"] = json!(id);
                    }
                    row
                } else if let Some(call) = chat_call(item) {
                    json!({"role": "assistant", "content": null, "tool_calls": [call]})
                } else if let Some(role) = item["role"].as_str() {
                    json!({"role": role, "content": chat_content(&item["content"])})
                } else {
                    // Keep item positions stable without handing opaque provider
                    // state to a sidecar that cannot interpret it.
                    json!({"role": "assistant", "content": null})
                }
            })
            .collect(),
    )
}

fn chat_content(content: &Value) -> Value {
    if let Some(parts) = content.as_array() {
        return Value::Array(
            parts
                .iter()
                .map(|part| json!({"type": "text", "text": part["text"].as_str().unwrap_or_default()}))
                .collect(),
        );
    }
    content.as_str().map_or(Value::Null, |text| json!(text))
}

fn chat_call(item: &Value) -> Option<Value> {
    let kind = item["type"].as_str()?;
    if !kind.ends_with("_call") {
        return None;
    }
    Some(json!({
        "id": item["call_id"].as_str()?,
        "type": "function",
        "function": {
            "name": item["name"].as_str()?,
            "arguments": item["arguments"].as_str()
                .or_else(|| item["input"].as_str()).unwrap_or_default(),
        }
    }))
}

pub(super) fn compressed_slot(path: &str) -> String {
    path.replacen("/input/", "/messages/", 1)
        .replacen("/output", "/content", 1)
}

pub(super) fn flatten_tool(tool: &Value) -> Result<Value, Failure> {
    let mut function = tool["function"]
        .as_object()
        .cloned()
        .ok_or(Failure::InvalidAnswer)?;
    function.insert("type".to_owned(), json!("function"));
    Ok(Value::Object(function))
}

pub(super) fn relay_response(response: &Value) -> Value {
    let calls: Vec<_> = response["output"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(chat_call)
        .collect();
    let finish_reason = if calls.is_empty() {
        "stop"
    } else {
        "tool_calls"
    };
    json!({
        "id": response["id"], "model": response["model"], "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": finish_reason,
            "message": {"role": "assistant", "content": null, "tool_calls": calls}}],
    })
}

pub(super) struct TurnView {
    history: Value,
}

impl TurnView {
    pub(super) fn new(history: Value) -> Self {
        Self { history }
    }

    pub(super) fn redrive(
        &self,
        request: &[u8],
        provider_response: &Value,
        relay_response: &Value,
        mut offered: Value,
    ) -> Result<(Bytes, Self), Failure> {
        let history = self.history.as_array().ok_or(Failure::InvalidAnswer)?;
        let next = offered["messages"]
            .as_array()
            .ok_or(Failure::InvalidAnswer)?;
        let suffix = transcript::validate_continuation(Wire::Chat, history, next, relay_response)?;
        let output = provider_response["output"]
            .as_array()
            .ok_or(Failure::InvalidAnswer)?;
        if output.iter().any(|item| match item["type"].as_str() {
            Some("function_call") => item["name"] != RETRIEVE,
            Some(
                "custom_tool_call" | "local_shell_call" | "apply_patch_call" | "computer_call",
            ) => true,
            _ => false,
        }) {
            return Err(Failure::InvalidAnswer);
        }
        let mut provider: Value =
            serde_json::from_slice(request).map_err(|_| Failure::InvalidAnswer)?;
        let input = provider["input"]
            .as_array_mut()
            .ok_or(Failure::InvalidAnswer)?;
        // The provider owns its reasoning and tool-call items. Only the
        // matched tool results come from Headroom's projected turn.
        input.extend_from_slice(output);
        for result in suffix.iter().filter(|row| row["role"] == "tool") {
            let content = result["content"].as_str().ok_or(Failure::InvalidAnswer)?;
            input.push(json!({
                "type": "function_call_output",
                "call_id": result["tool_call_id"],
                "output": content,
            }));
        }
        let provider = transcript::encode(&provider)?;
        Ok((provider, Self::new(offered["messages"].take())))
    }
}
