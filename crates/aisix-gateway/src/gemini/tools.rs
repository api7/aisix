//! Function calling on Vertex's native Gemini wire (`:generateContent` /
//! `:streamGenerateContent`).
//!
//! The gateway carries tools in the OpenAI chat shape: `tools` /
//! `tool_choice` on the request, `tool_calls` on assistant turns and
//! `role: "tool"` results. This module translates each of those to the
//! Gemini shape and back:
//!
//! - `tools[].function` → one `{"functionDeclarations": [...]}` tool
//!   ([`gemini_tools`]); the parameters go verbatim as
//!   `parametersJsonSchema`;
//! - `tool_choice` → `toolConfig.functionCallingConfig`
//!   ([`gemini_tool_config`]);
//! - assistant `tool_calls` → `functionCall` parts, tool results →
//!   `functionResponse` parts, both carrying the call id;
//! - response `functionCall` parts → OpenAI `tool_calls`
//!   ([`tool_call_from_function_call`]).
//!
//! Thought signatures. Gemini rejects history whose function calls lack
//! the `thoughtSignature` it returned with them, and an OpenAI-shaped
//! client has no field to carry one back in. The signature therefore
//! rides in the tool call id the client is handed, with the provider key
//! that issued it (`<id>__o_<origin>__thought__<signature>`, URL-safe base64
//! without padding so the id stays `[A-Za-z0-9_-]`), and is split back out
//! here when the history returns to that provider key. Every other bridge
//! strips it ([`crate::tool_calls`]). A history with no signature for the
//! target on a turn's first call (one written by another model, or signed
//! through another provider key) gets Google's documented placeholder
//! instead, whatever the model.
//! <https://cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures>

use std::collections::{HashMap, HashSet};

use crate::{
    tool_calls::{
        replayed_thought_signature, signed_id, split_thought_signature, strip_thought_signature,
        PLACEHOLDER_THOUGHT_SIGNATURE, THOUGHT_SIGNATURE_SEPARATOR,
    },
    BridgeError, ChatMessage,
};
use serde_json::{json, Map, Value};

/// Longest tool call id this gateway hands out, and the character set it
/// keeps to: what OpenAI and Bedrock accept, so the base id survives a
/// conversation moving to another provider.
const MAX_TOOL_CALL_ID_LEN: usize = 64;

/// `tools` → Gemini's `tools` array: every function tool becomes a
/// declaration in ONE `functionDeclarations` tool. An OpenAI `custom` tool
/// takes free-form text, which Gemini has no declaration for, and is
/// dropped; a tool of any other type (another provider's hosted tool) is
/// refused.
/// The parameters go verbatim as `parametersJsonSchema`.
pub(super) fn gemini_tools(tools: &Value) -> Result<Option<Vec<Value>>, BridgeError> {
    let entries = match tools {
        Value::Null => return Ok(None),
        Value::Array(entries) => entries,
        _ => return Err(BridgeError::InvalidRequest("tools must be an array".into())),
    };
    let mut declarations = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let kind = entry.get("type").and_then(Value::as_str);
        // `{"type":"function","function":{...}}`, or the bare function
        // object some clients send.
        let function = match (kind, entry.get("function")) {
            (Some("custom"), _) => continue,
            (None | Some("function"), Some(f)) => f,
            (None, None) if entry.get("name").is_some() => entry,
            _ => {
                return Err(BridgeError::InvalidRequest(format!(
                    "tool type {:?} is not supported for this model; only function tools are",
                    kind.unwrap_or("<missing>")
                )))
            }
        };
        let Some(name) = function.get("name").and_then(Value::as_str) else {
            return Err(BridgeError::InvalidRequest(format!(
                "tools[{i}].function.name is required"
            )));
        };
        let mut declaration = Map::new();
        declaration.insert("name".into(), name.into());
        if let Some(description) = function.get("description").filter(|d| !d.is_null()) {
            declaration.insert("description".into(), description.clone());
        }
        match function.get("parameters") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) if s.is_empty() => {
                declaration.insert("parametersJsonSchema".into(), json!({"type": "object"}));
            }
            Some(schema) => {
                declaration.insert("parametersJsonSchema".into(), schema.clone());
            }
        }
        declarations.push(Value::Object(declaration));
    }
    if declarations.is_empty() {
        return Ok(None);
    }
    Ok(Some(vec![json!({ "functionDeclarations": declarations })]))
}

/// `tool_choice` → `toolConfig`. `none` / `auto` / `required` become the
/// `NONE` / `AUTO` / `ANY` calling modes, a named function becomes `ANY`
/// restricted to that one name, and an `allowed_tools` subset in
/// `required` mode becomes `ANY` restricted to the subset's functions.
/// `null`, an `allowed_tools` subset in `auto` mode and a `custom` tool
/// set no calling mode: Gemini restricts names only when a call is
/// forced, so [`restrict_allowed_function_calls`] narrows the sent
/// declarations for the `auto` subset instead.
/// Any other shape is not a valid OpenAI `tool_choice` and is refused.
pub(super) fn gemini_tool_config(choice: &Value) -> Result<Option<Value>, BridgeError> {
    let invalid = || {
        BridgeError::InvalidRequest(
            "tool_choice must be \"none\", \"auto\", \"required\" or a \
             {\"type\": \"function\", \"function\": {\"name\": …}} object"
                .into(),
        )
    };
    let config = match choice {
        Value::Null => return Ok(None),
        Value::String(mode) => {
            let mode = match mode.as_str() {
                "none" => "NONE",
                "auto" => "AUTO",
                "required" => "ANY",
                _ => return Err(invalid()),
            };
            json!({ "mode": mode })
        }
        Value::Object(o) => match o.get("type").and_then(Value::as_str) {
            None | Some("function") => {
                let Some(name) = choice
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .filter(|n| !n.is_empty())
                else {
                    return Err(BridgeError::InvalidRequest(
                        "tool_choice.function.name is required".into(),
                    ));
                };
                json!({ "mode": "ANY", "allowedFunctionNames": [name] })
            }
            Some("allowed_tools") => {
                let allowed = choice.get("allowed_tools");
                if allowed.and_then(|a| a.get("mode")).and_then(Value::as_str) != Some("required") {
                    return Ok(None);
                }
                let names = allowed_function_names(&choice["allowed_tools"])?;
                if names.is_empty() {
                    return Ok(None);
                }
                json!({ "mode": "ANY", "allowedFunctionNames": names })
            }
            Some("custom") => return Ok(None),
            Some(_) => return Err(invalid()),
        },
        _ => return Err(invalid()),
    };
    Ok(Some(json!({ "functionCallingConfig": config })))
}

/// The function names an `allowed_tools` subset permits. A `custom` tool
/// is not declared to Gemini and is dropped; any other entry must name a
/// function tool.
fn allowed_function_names(allowed: &Value) -> Result<Vec<&str>, BridgeError> {
    let invalid = || {
        BridgeError::InvalidRequest(
            "tool_choice.allowed_tools.tools must name declared function tools".into(),
        )
    };
    allowed["tools"]
        .as_array()
        .ok_or_else(invalid)?
        .iter()
        .filter(|tool| tool["type"] != "custom")
        .map(|tool| {
            if !matches!(tool["type"].as_str(), None | Some("function")) {
                return None;
            }
            tool.pointer("/function/name")
                .or_else(|| tool.get("name"))
                .and_then(Value::as_str)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)
}

/// Apply an `allowed_tools` subset to the sent declarations. A subset that
/// permits no function sends no tools in either mode. In `auto` mode the
/// declarations are narrowed to the subset, because Gemini restricts
/// names only when a call is forced; `required` mode restricts through
/// [`gemini_tool_config`] instead.
pub(super) fn restrict_allowed_function_calls(
    choice: &Value,
    tools: &mut Option<Vec<Value>>,
) -> Result<(), BridgeError> {
    if choice["type"] != "allowed_tools" {
        return Ok(());
    }
    let mode = &choice["allowed_tools"]["mode"];
    if mode != "auto" && mode != "required" {
        return Ok(());
    }
    let names = allowed_function_names(&choice["allowed_tools"])?;
    if names.is_empty() {
        *tools = None;
        return Ok(());
    }
    if mode != "auto" {
        return Ok(());
    }
    let invalid = || {
        BridgeError::InvalidRequest(
            "tool_choice.allowed_tools.tools must name declared function tools".into(),
        )
    };
    let declarations = tools
        .as_mut()
        .and_then(|tools| tools.first_mut())
        .and_then(|tool| tool["functionDeclarations"].as_array_mut())
        .ok_or_else(invalid)?;
    let names: HashSet<&str> = names.into_iter().collect();
    let declared: HashSet<&str> = declarations
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    if !names.is_subset(&declared) {
        return Err(invalid());
    }
    declarations.retain(|tool| {
        tool["name"]
            .as_str()
            .is_some_and(|name| names.contains(name))
    });
    Ok(())
}

/// An assistant turn's `tool_calls` → `functionCall` parts, each with its
/// call id and the thought signature it was returned with, when
/// `provider_key` (the target's id) issued it.
pub(super) fn function_call_parts(
    tool_calls: &[Value],
    provider_key: &str,
) -> Result<Vec<Value>, BridgeError> {
    let mut parts = Vec::with_capacity(tool_calls.len());
    for call in tool_calls {
        let Some(function) = call.get("function") else {
            return Err(BridgeError::InvalidRequest(
                "assistant tool call is not a function call; only function tool calls \
                 can be replayed to this model"
                    .into(),
            ));
        };
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let args = match function.get("arguments") {
            None | Some(Value::Null) => json!({}),
            Some(Value::String(s)) if s.is_empty() => json!({}),
            Some(Value::String(s)) => serde_json::from_str(s).map_err(|e| {
                BridgeError::InvalidRequest(format!(
                    "assistant tool call {name:?} has arguments that are not valid JSON: {e}"
                ))
            })?,
            Some(other) => other.clone(),
        };
        let mut function_call = Map::new();
        if let Some(id) = call
            .get("id")
            .and_then(Value::as_str)
            .map(|id| split_thought_signature(id).0)
            .filter(|id| !id.is_empty())
        {
            function_call.insert("id".into(), id.into());
        }
        function_call.insert("name".into(), name.into());
        function_call.insert("args".into(), args);
        let mut part = Map::new();
        part.insert("functionCall".into(), Value::Object(function_call));
        // Gemini signs only the first call of a parallel batch, so only
        // that one gets the placeholder when the history has none.
        let signature = replayed_thought_signature(call, provider_key).or_else(|| {
            parts
                .is_empty()
                .then(|| PLACEHOLDER_THOUGHT_SIGNATURE.to_string())
        });
        if let Some(signature) = signature {
            part.insert("thoughtSignature".into(), signature.into());
        }
        parts.push(Value::Object(part));
    }
    Ok(parts)
}

/// The function name of every tool call an assistant turn made so far, by the
/// call's base id. The latest call with an id wins.
#[derive(Default)]
pub(super) struct CalledFunctions<'a>(HashMap<&'a str, Option<&'a str>>);

impl<'a> CalledFunctions<'a> {
    pub(super) fn record(&mut self, calls: &'a [Value]) {
        for call in calls {
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                let name = call.pointer("/function/name").and_then(Value::as_str);
                self.0.insert(strip_thought_signature(id), name);
            }
        }
    }

    fn name(&self, base_id: &str) -> Option<&'a str> {
        self.0.get(base_id).copied().flatten()
    }
}

/// A `role: "tool"` result → a `functionResponse` part.
///
/// Gemini keys the response by function name, which an OpenAI tool
/// message does not carry: it is recovered from the latest earlier
/// assistant call with the same base id, else from the message's own
/// `name`. A JSON-object result is passed as the response itself;
/// anything else is wrapped as `{"content": <text>}`. A result whose tool
/// `failed` goes under `error`, the key Gemini reads a failure from. The
/// result's media go in `functionResponse.parts`.
pub(super) fn function_response_part(
    message: &ChatMessage,
    failed: bool,
    called: &CalledFunctions<'_>,
    media: Vec<Value>,
) -> Result<Value, BridgeError> {
    let call_id = message.tool_call_id.as_deref();
    let name = call_id
        .and_then(|id| called.name(strip_thought_signature(id)))
        .or(message.name.as_deref())
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            BridgeError::InvalidRequest(
                "tool message has no corresponding tool call in an earlier assistant turn".into(),
            )
        })?;
    let content = message.content_str();
    let trimmed = content.trim_start();
    let response = if trimmed.starts_with('{') || trimmed.starts_with('[') {
        match serde_json::from_str::<Value>(&content) {
            Ok(object @ Value::Object(_)) => object,
            _ => json!({ "content": content }),
        }
    } else {
        json!({ "content": content })
    };
    let response = match response {
        Value::Object(mut wrapped) if failed => {
            let error = match wrapped.len() {
                1 => wrapped.shift_remove("content"),
                _ => None,
            };
            json!({ "error": error.unwrap_or(Value::Object(wrapped)) })
        }
        response => response,
    };
    let mut function_response = Map::new();
    if let Some(id) = call_id
        .map(|id| split_thought_signature(id).0)
        .filter(|id| !id.is_empty())
    {
        function_response.insert("id".into(), id.into());
    }
    function_response.insert("name".into(), name.into());
    function_response.insert("response".into(), response);
    if !media.is_empty() {
        function_response.insert("parts".into(), Value::Array(media));
    }
    Ok(json!({ "functionResponse": function_response }))
}

/// Whether an id Gemini minted can be handed out as it is: short enough
/// and in the character set every upstream accepts.
fn portable_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_TOOL_CALL_ID_LEN
        && !id.contains(THOUGHT_SIGNATURE_SEPARATOR)
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// A response `functionCall` part → an OpenAI `tool_calls[]` entry
/// (without `index`; the streaming path adds it). The id is Gemini's own
/// when it sent a portable one, else a minted `call_…`; a thought
/// signature on the part is appended to it, with `provider_key` (the id of
/// the key that answered) as its origin, so the client hands it back with
/// the history.
pub(super) fn tool_call_from_function_call(
    function_call: &GeminiFunctionCall,
    thought_signature: Option<&str>,
    provider_key: &str,
) -> Value {
    let mut id = function_call
        .id
        .clone()
        .filter(|id| portable_id(id))
        .unwrap_or_else(|| format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..28]));
    if let Some(signature) = thought_signature.filter(|s| !s.is_empty()) {
        id = signed_id(&id, signature, provider_key);
    }
    let arguments = function_call
        .args
        .as_ref()
        .map(Value::to_string)
        .unwrap_or_else(|| "{}".to_string());
    json!({
        "id": id,
        "type": "function",
        "function": { "name": function_call.name, "arguments": arguments },
    })
}

/// A `functionCall` part as Gemini returns it.
#[derive(Debug, serde::Deserialize)]
pub(super) struct GeminiFunctionCall {
    #[serde(default)]
    pub(super) id: Option<String>,
    pub(super) name: String,
    #[serde(default)]
    pub(super) args: Option<Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_choice_maps_to_function_calling_modes() {
        let mode = |c: Value| gemini_tool_config(&c).unwrap().unwrap();
        assert_eq!(
            mode(json!("none")),
            json!({"functionCallingConfig": {"mode": "NONE"}})
        );
        assert_eq!(
            mode(json!("auto")),
            json!({"functionCallingConfig": {"mode": "AUTO"}})
        );
        assert_eq!(
            mode(json!("required")),
            json!({"functionCallingConfig": {"mode": "ANY"}})
        );
        assert_eq!(
            mode(json!({"type": "function", "function": {"name": "get_weather"}})),
            json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["get_weather"]}})
        );
        assert_eq!(
            mode(
                json!({"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [
                    {"type": "function", "function": {"name": "get_weather"}},
                    {"type": "custom", "name": "grammar"},
                    {"type": "function", "function": {"name": "now"}},
                ]}})
            ),
            json!({"functionCallingConfig": {"mode": "ANY",
                                             "allowedFunctionNames": ["get_weather", "now"]}})
        );
        for unset in [
            Value::Null,
            json!({"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [
                {"type": "function", "function": {"name": "get_weather"}}]}}),
            json!({"type": "custom", "custom": {"name": "grammar"}}),
        ] {
            assert_eq!(gemini_tool_config(&unset).unwrap(), None, "{unset}");
        }
        let refusal = |c: Value| match gemini_tool_config(&c) {
            Err(BridgeError::InvalidRequest(m)) => m,
            other => panic!("{c}: {other:?}"),
        };
        for refused in [
            json!("any"),
            json!(1),
            json!(true),
            json!({"type": "hosted"}),
        ] {
            assert_eq!(
                refusal(refused),
                "tool_choice must be \"none\", \"auto\", \"required\" or a \
                 {\"type\": \"function\", \"function\": {\"name\": …}} object"
            );
        }
        assert_eq!(
            refusal(json!({"type": "function", "function": {}})),
            "tool_choice.function.name is required"
        );
    }

    #[test]
    fn function_tools_become_one_declarations_tool_with_verbatim_json_schema() {
        let parameters = json!({"type": "object", "properties": {"city": {"type": "string"}},
                                "required": ["city"], "additionalProperties": false});
        let tools = json!([
            {"type": "function", "function": {
                "name": "get_weather", "description": "Weather", "strict": true,
                "parameters": parameters}},
            {"type": "function", "function": {"name": "now"}},
            {"type": "function", "function": {"name": "blank", "parameters": ""}},
        ]);
        assert_eq!(
            gemini_tools(&tools).unwrap().unwrap(),
            vec![json!({"functionDeclarations": [
                {"name": "get_weather", "description": "Weather", "parametersJsonSchema": parameters},
                {"name": "now"},
                {"name": "blank", "parametersJsonSchema": {"type": "object"}},
            ]})]
        );
        assert_eq!(gemini_tools(&json!([])).unwrap(), None);
        assert_eq!(gemini_tools(&Value::Null).unwrap(), None);
    }

    #[test]
    fn a_custom_tool_is_dropped_and_another_tool_type_refused() {
        let tools = json!([
            {"type": "custom", "custom": {"name": "x"}},
            {"type": "function", "function": {"name": "now"}},
        ]);
        assert_eq!(
            gemini_tools(&tools).unwrap().unwrap(),
            vec![json!({"functionDeclarations": [{"name": "now"}]})]
        );
        let only_custom = json!([{"type": "custom", "custom": {"name": "x"}}]);
        assert_eq!(gemini_tools(&only_custom).unwrap(), None);
        assert!(matches!(
            gemini_tools(&json!([{"type": "web_search_preview"}])),
            Err(BridgeError::InvalidRequest(_))
        ));
    }

    #[test]
    fn malformed_tools_are_refused_naming_the_field() {
        let message = |tools: Value| match gemini_tools(&tools) {
            Err(BridgeError::InvalidRequest(m)) => m,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            message(json!({"type": "function"})),
            "tools must be an array"
        );
        assert_eq!(
            message(json!([{"type": "function", "function": {"name": "a"}},
                           {"type": "function", "function": {}}])),
            "tools[1].function.name is required"
        );
    }

    fn call(id: &str, name: &str, arguments: &str) -> Value {
        json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}})
    }

    #[test]
    fn history_tool_calls_carry_their_id_and_decoded_signature() {
        // `+/=` in Gemini's signature travel as `-_` and no padding.
        let calls = [
            call(
                "call_a__thought__ab-c_d",
                "get_weather",
                r#"{"city":"Paris"}"#,
            ),
            call("call_b", "get_weather", r#"{"city":"Rome"}"#),
        ];
        let expected = vec![
            json!({"functionCall": {"id": "call_a", "name": "get_weather", "args": {"city": "Paris"}},
                   "thoughtSignature": "ab+c/d=="}),
            json!({"functionCall": {"id": "call_b", "name": "get_weather", "args": {"city": "Rome"}}}),
        ];
        assert_eq!(function_call_parts(&calls, "pk").unwrap(), expected);
    }

    #[test]
    fn a_signature_goes_back_only_to_the_provider_key_that_issued_it() {
        let fc: GeminiFunctionCall =
            serde_json::from_value(json!({"id": "call_a", "name": "f"})).unwrap();
        let first = tool_call_from_function_call(&fc, Some("c2lnQQ=="), "ai-studio");
        let fc: GeminiFunctionCall =
            serde_json::from_value(json!({"id": "call_b", "name": "f"})).unwrap();
        let second = tool_call_from_function_call(&fc, Some("c2lnQg=="), "ai-studio");
        let calls = [first, second];

        let same = function_call_parts(&calls, "ai-studio").unwrap();
        assert_eq!(same[0]["thoughtSignature"], "c2lnQQ==");
        assert_eq!(same[1]["thoughtSignature"], "c2lnQg==");
        assert_eq!(same[0]["functionCall"]["id"], "call_a");

        // Vertex AI refuses a signature AI Studio issued, and the reverse.
        let other = function_call_parts(&calls, "vertex").unwrap();
        assert_eq!(other[0]["thoughtSignature"], PLACEHOLDER_THOUGHT_SIGNATURE);
        assert!(other[1].get("thoughtSignature").is_none());
        assert_eq!(other[1]["functionCall"]["id"], "call_b");
    }

    #[test]
    fn a_signature_without_its_origin_goes_to_any_provider_key() {
        let parts =
            function_call_parts(&[call("call_a__thought__c2ln", "f", "{}")], "any").unwrap();
        assert_eq!(parts[0]["thoughtSignature"], "c2ln");
        assert_eq!(parts[0]["functionCall"]["id"], "call_a");
    }

    #[test]
    fn a_signature_kept_in_extra_content_is_replayed() {
        let mut signed = call("call_a", "f", "{}");
        signed["extra_content"] = json!({"google": {"thought_signature": "c2ln"}});
        let parts = function_call_parts(&[signed], "pk").unwrap();
        assert_eq!(parts[0]["thoughtSignature"], "c2ln");
    }

    #[test]
    fn unsigned_history_gets_the_placeholder_on_its_first_call_only() {
        let calls = [call("call_a", "f", "{}"), call("call_b", "f", "")];
        let parts = function_call_parts(&calls, "pk").unwrap();
        assert_eq!(parts[0]["thoughtSignature"], PLACEHOLDER_THOUGHT_SIGNATURE);
        assert!(parts[1].get("thoughtSignature").is_none());
    }

    #[test]
    fn a_call_without_arguments_replays_empty_args() {
        let calls = [
            json!({"id": "a", "type": "function", "function": {"name": "now", "arguments": ""}}),
            json!({"id": "b", "type": "function", "function": {"name": "now"}}),
        ];
        for part in function_call_parts(&calls, "pk").unwrap() {
            assert_eq!(part["functionCall"]["args"], json!({}));
        }
    }

    #[test]
    fn unparseable_history_arguments_are_refused() {
        assert!(matches!(
            function_call_parts(&[call("c", "f", "{not json")], "pk"),
            Err(BridgeError::InvalidRequest(_))
        ));
    }

    fn tool_message(id: &str, content: &str) -> ChatMessage {
        let mut m = ChatMessage::tool(content);
        m.tool_call_id = Some(id.into());
        m
    }

    #[test]
    fn tool_results_recover_the_function_name_and_carry_the_id() {
        let calls = [call("call_a__thought__SIG", "get_weather", "{}")];
        let mut called = CalledFunctions::default();
        called.record(&calls);
        let part = function_response_part(
            &tool_message("call_a__thought__SIG", "sunny"),
            false,
            &called,
            vec![],
        )
        .unwrap();
        assert_eq!(
            part,
            json!({"functionResponse": {"id": "call_a", "name": "get_weather",
                                        "response": {"content": "sunny"}}})
        );
        let part = function_response_part(
            &tool_message("call_a__thought__SIG", r#" {"temp": 21}"#),
            false,
            &called,
            vec![],
        )
        .unwrap();
        assert_eq!(part["functionResponse"]["response"], json!({"temp": 21}));
        for (text, error) in [
            ("boom", json!("boom")),
            (r#"{"code": 7}"#, json!({"code": 7})),
        ] {
            let part = function_response_part(&tool_message("call_a", text), true, &called, vec![])
                .unwrap();
            assert_eq!(
                part["functionResponse"]["response"],
                json!({ "error": error })
            );
        }
        let part = function_response_part(
            &tool_message("x", "[1,2]"),
            false,
            &CalledFunctions::default(),
            vec![],
        );
        assert!(matches!(part, Err(BridgeError::InvalidRequest(_))));
    }

    #[test]
    fn response_calls_get_portable_ids_and_carry_the_signature() {
        let fc: GeminiFunctionCall =
            serde_json::from_value(json!({"name": "get_weather", "args": {"city": "Paris"}}))
                .unwrap();
        let tc = tool_call_from_function_call(&fc, Some("ab+c/d=="), "pk");
        let id = tc["id"].as_str().unwrap();
        let (bare, origin, sig) = crate::tool_calls::split_signed_id(id);
        assert!(bare.starts_with("call_") && bare.len() == 33, "{bare}");
        assert_eq!(
            origin,
            crate::tool_calls::thought_signature_origin("pk").as_deref()
        );
        assert_eq!(sig, Some("ab-c_d"));
        assert!(id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'));
        assert_eq!(tc["function"]["arguments"], r#"{"city":"Paris"}"#);

        let fc: GeminiFunctionCall =
            serde_json::from_value(json!({"id": "native-1", "name": "now"})).unwrap();
        let tc = tool_call_from_function_call(&fc, None, "pk");
        assert_eq!(tc["id"], "native-1");
        assert_eq!(tc["function"]["arguments"], "{}");

        for unportable in ["has space", "a/b", &"x".repeat(65)] {
            let fc: GeminiFunctionCall =
                serde_json::from_value(json!({"id": unportable, "name": "now"})).unwrap();
            let tc = tool_call_from_function_call(&fc, None, "pk");
            assert!(
                tc["id"].as_str().unwrap().starts_with("call_"),
                "{unportable}"
            );
        }
    }

    #[test]
    fn a_result_finds_its_call_by_base_id_in_any_earlier_turn() {
        let first = [call("call_a__thought__SIG", "get_weather", "{}")];
        let second = [call("call_b", "get_time", "{}")];
        let mut called = CalledFunctions::default();
        called.record(&first);
        called.record(&second);
        // The suffix was stripped on the way through another hop.
        let part = function_response_part(&tool_message("call_a", "sunny"), false, &called, vec![])
            .unwrap();
        assert_eq!(part["functionResponse"]["name"], "get_weather");
    }

    #[test]
    fn a_result_takes_its_name_from_the_latest_call_with_its_id() {
        let turns = [
            [call("call_a", "get_weather", "{}")],
            [call("call_a__thought__SIG", "get_time", "{}")],
            [json!({"id": "call_b", "type": "function"})],
        ];
        let mut called = CalledFunctions::default();
        for calls in &turns {
            called.record(calls);
        }
        let name = |message: &ChatMessage| {
            function_response_part(message, false, &called, vec![])
                .map(|part| part["functionResponse"]["name"].clone())
        };
        assert_eq!(name(&tool_message("call_a", "noon")).unwrap(), "get_time");

        // Else from the message itself.
        let mut result = tool_message("call_b", "ok");
        assert!(matches!(name(&result), Err(BridgeError::InvalidRequest(_))));
        result.name = Some("own_name".into());
        assert_eq!(name(&result).unwrap(), "own_name");
        result.tool_call_id = None;
        assert_eq!(name(&result).unwrap(), "own_name");
    }

    #[test]
    fn a_non_function_tool_call_in_history_is_refused() {
        let custom =
            json!({"id": "c", "type": "custom", "custom": {"name": "apply_patch", "input": "x"}});
        assert!(matches!(
            function_call_parts(&[custom], "pk"),
            Err(BridgeError::InvalidRequest(_))
        ));
    }
}
