//! Structured output through a synthetic tool, for the Converse publishers
//! whose models take no `outputConfig.textFormat`.
//!
//! The caller's JSON schema rides a tool named [`JSON_TOOL_NAME`] that the
//! model is asked to call; the call's input *is* the answer. On the way
//! back [`unwrap_json_tool_call`] turns the call into the plain JSON content
//! the caller asked for, and [`response_into_stream_chunks`] renders the
//! completed response as a stream, because the JSON only exists once the
//! call is complete.

use aisix_gateway::reasoning_state::ReasoningDelta;
use aisix_gateway::{ChatChunk, ChatDelta, ChatResponse, FinishReason, Role};

/// Name of the synthetic tool. The response side recognises the call by
/// this name, so the two sides must agree.
pub(crate) const JSON_TOOL_NAME: &str = "json_tool_call";

/// Description carried on the synthetic tool.
pub(crate) const JSON_TOOL_DESCRIPTION: &str =
    "Respond by calling this tool with your answer as JSON matching its input schema.";

/// Turn the model's call to the synthetic tool back into the JSON content
/// the caller asked for. Applied only to a response whose request carried
/// the synthetic tool, so a caller's own tool of that name is never touched.
///
/// When it is the only call, the JSON **replaces** the content: a model
/// that narrated before calling the tool would otherwise leave the caller
/// with a string that is not JSON. `tool_calls` goes with it and a
/// tool-call finish reason becomes `stop`, which is what a client that
/// never offered a tool must see; any other reason (a `length` cut, a
/// content filter) is kept. When the model called the caller's own tools beside
/// it, those calls and their finish reason stay, and the JSON is appended
/// to whatever text came with them.
pub(crate) fn unwrap_json_tool_call(resp: &mut ChatResponse) {
    let mut json_parts: Vec<String> = Vec::new();
    let mut real_calls_remain = false;
    if let Some(serde_json::Value::Array(calls)) = resp.message.extra.get_mut("tool_calls") {
        calls.retain(|call| {
            if call.pointer("/function/name").and_then(|n| n.as_str()) != Some(JSON_TOOL_NAME) {
                return true;
            }
            if let Some(args) = call.pointer("/function/arguments").and_then(|a| a.as_str()) {
                json_parts.push(args.to_string());
            }
            false
        });
        real_calls_remain = !calls.is_empty();
    }
    if json_parts.is_empty() {
        return;
    }
    let json = json_parts.join("\n");
    if !real_calls_remain {
        resp.message.extra.shift_remove("tool_calls");
        if resp.finish_reason == FinishReason::ToolCalls {
            resp.finish_reason = FinishReason::Stop;
        }
        resp.message.content = Some(json);
        return;
    }
    resp.message.content = Some(match resp.message.content.take() {
        Some(text) if !text.is_empty() => format!("{text}\n{json}"),
        _ => json,
    });
}

/// Render a complete response as the chunk sequence a streaming client
/// expects: role, reasoning (when the response carries any), content,
/// finish, and usage on its own terminal chunk, as a real upstream sends
/// it.
pub(crate) fn response_into_stream_chunks(resp: ChatResponse) -> Vec<ChatChunk> {
    let ChatResponse {
        id,
        model,
        message,
        finish_reason,
        logprobs,
        // Converse answers with one choice.
        more_choices: _,
        usage,
        service_tier,
        provider_fields,
    } = resp;
    let chunk = |delta, finish_reason, usage| ChatChunk {
        provider_fields: Default::default(),
        id: id.clone(),
        model: model.clone(),
        choice_index: 0,
        delta,
        finish_reason,
        logprobs: None,
        usage,
        service_tier: service_tier.clone(),
        accounting_usage: None,
    };
    // A streamed `tool_calls` entry carries an `index`, which SDKs and the
    // Anthropic SSE encoder key each call by.
    let tool_calls = message
        .extra
        .get("tool_calls")
        .and_then(|c| c.as_array())
        .map(|calls| {
            calls
                .iter()
                .enumerate()
                .map(|(i, call)| {
                    let mut call = call.clone();
                    if let Some(obj) = call.as_object_mut() {
                        obj.entry("index").or_insert(i.into());
                    }
                    call
                })
                .collect()
        });
    let reasoning_content = message
        .extra
        .get("reasoning_content")
        .and_then(|r| r.as_str())
        .filter(|r| !r.is_empty())
        .map(str::to_string);
    let reasoning_blocks: Vec<ReasoningDelta> = message
        .reasoning_blocks
        .into_iter()
        .enumerate()
        .map(|(index, item)| ReasoningDelta {
            index: index as u32,
            item,
        })
        .collect();
    let mut chunks = vec![chunk(
        ChatDelta {
            role: Some(Role::Assistant),
            ..ChatDelta::default()
        },
        None,
        None,
    )];
    if reasoning_content.is_some() || !reasoning_blocks.is_empty() {
        chunks.push(chunk(
            ChatDelta {
                reasoning_content,
                reasoning_blocks,
                ..ChatDelta::default()
            },
            None,
            None,
        ));
    }
    let mut content = chunk(
        ChatDelta {
            content: Some(message.content.unwrap_or_default()),
            tool_calls,
            ..ChatDelta::default()
        },
        None,
        None,
    );
    content.logprobs = logprobs;
    let mut finish = chunk(ChatDelta::default(), Some(finish_reason), None);
    finish.provider_fields = provider_fields;
    chunks.extend([
        content,
        finish,
        chunk(ChatDelta::default(), None, Some(usage)),
    ]);
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_gateway::{ChatMessage, UsageStats};

    fn response(calls: serde_json::Value) -> ChatResponse {
        let mut message = ChatMessage::assistant("Here you go:");
        message.extra.insert("tool_calls".into(), calls);
        ChatResponse {
            provider_fields: Default::default(),
            id: "r".into(),
            model: "m".into(),
            message,
            finish_reason: FinishReason::ToolCalls,
            logprobs: None,
            more_choices: Vec::new(),
            usage: UsageStats::default(),
            service_tier: None,
        }
    }

    fn call(name: &str, arguments: &str) -> serde_json::Value {
        serde_json::json!({"id": "c", "type": "function",
            "function": {"name": name, "arguments": arguments}})
    }

    #[test]
    fn the_synthetic_call_alone_becomes_the_content() {
        let mut resp = response(serde_json::json!([call(JSON_TOOL_NAME, r#"{"a":1}"#)]));
        unwrap_json_tool_call(&mut resp);
        assert_eq!(resp.message.content.as_deref(), Some(r#"{"a":1}"#));
        assert!(!resp.message.extra.contains_key("tool_calls"));
        assert_eq!(resp.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn a_cut_off_answer_keeps_its_finish_reason() {
        let mut resp = response(serde_json::json!([call(JSON_TOOL_NAME, r#"{"a":"#)]));
        resp.finish_reason = FinishReason::Length;
        unwrap_json_tool_call(&mut resp);
        assert_eq!(resp.message.content.as_deref(), Some(r#"{"a":"#));
        assert_eq!(resp.finish_reason, FinishReason::Length);
    }

    #[test]
    fn the_callers_own_calls_stay_beside_the_json() {
        let mut resp = response(serde_json::json!([
            call("get_weather", "{}"),
            call(JSON_TOOL_NAME, r#"{"a":1}"#),
        ]));
        unwrap_json_tool_call(&mut resp);
        assert_eq!(
            resp.message.content.as_deref(),
            Some("Here you go:\n{\"a\":1}")
        );
        assert_eq!(
            resp.message.extra["tool_calls"].as_array().unwrap().len(),
            1
        );
        assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    }
}
