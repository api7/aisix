use std::collections::{HashMap, HashSet, VecDeque};

use aisix_gateway::content_part::{file_name_for, input_audio_format};
use aisix_gateway::ChatFormat;
use serde_json::{json, Map, Value};

use crate::ProxyError;

fn invalid(message: impl Into<String>) -> ProxyError {
    ProxyError::InvalidRequest(message.into())
}

// ProtoJSON parsers accept the proto field name as well as its lowerCamelCase
// name, and read a null as the field left out.
fn field<'a>(object: &'a Value, camel: &str, snake: &str) -> Option<&'a Value> {
    present(object, camel).or_else(|| present(object, snake))
}

fn present<'a>(object: &'a Value, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|v| !v.is_null())
}

/// Every spelling of a field the object carries, for a reader that must miss
/// nothing: each is forwarded.
fn spellings<'a>(
    object: &'a Value,
    camel: &'static str,
    snake: &'static str,
) -> impl Iterator<Item = &'a Value> {
    [camel, snake]
        .into_iter()
        .filter_map(move |key| present(object, key))
}

fn system_instructions(body: &Value) -> impl Iterator<Item = &Value> {
    spellings(body, "systemInstruction", "system_instruction")
}

pub(super) fn number(value: &Value) -> Option<f64> {
    value.as_f64().or_else(|| value.as_str()?.parse().ok())
}

/// ProtoJSON writes an integer as `256.0` or "256" too.
fn integer(value: &Value, name: &str) -> Result<i64, ProxyError> {
    value
        .as_i64()
        .or_else(|| {
            value
                .as_f64()
                .filter(|n| n.fract() == 0.0 && n.abs() < i64::MAX as f64)
                .map(|n| n as i64)
        })
        .or_else(|| value.as_str()?.parse::<i64>().ok())
        .ok_or_else(|| invalid(format!("expected integer for {name}")))
}

fn array(value: &Value) -> Result<&[Value], ProxyError> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid("expected a JSON array"))
}

fn string<'a>(obj: &'a Value, key: &str) -> Result<&'a str, ProxyError> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| invalid(format!("expected a string for {key}")))
}

// Gemini Schema uses ProtoJSON int64 strings for size constraints. Walk
// schema positions only: an example, default or property name is user data.
fn json_schema(mut schema: Value) -> Result<Value, ProxyError> {
    let Some(obj) = schema.as_object_mut() else {
        return Ok(schema);
    };
    if let Some(Value::String(ty)) = obj.get_mut("type") {
        ty.make_ascii_lowercase();
    }
    for (name, snake) in [
        ("minLength", "min_length"),
        ("maxLength", "max_length"),
        ("minItems", "min_items"),
        ("maxItems", "max_items"),
        ("minProperties", "min_properties"),
        ("maxProperties", "max_properties"),
    ] {
        if let Some(v) = obj.shift_remove(name).or_else(|| obj.shift_remove(snake)) {
            let count = v
                .as_u64()
                .or_else(|| v.as_str()?.parse::<u64>().ok())
                .ok_or_else(|| {
                    invalid(format!("expected a nonnegative integer for schema {name}"))
                })?;
            obj.insert(name.into(), count.into());
        }
    }
    let ordering = obj
        .shift_remove("propertyOrdering")
        .or_else(|| obj.shift_remove("property_ordering"));
    if let Some(Value::Object(properties)) = obj.get_mut("properties") {
        // JSON Schema has no ordering of its own: both sides write an
        // object's members in the order the schema lists them.
        if let Some(ordering) = ordering.as_ref().and_then(Value::as_array) {
            let mut rest = std::mem::take(properties);
            for name in ordering.iter().filter_map(Value::as_str) {
                if let Some((name, prop)) = rest.shift_remove_entry(name) {
                    properties.insert(name, prop);
                }
            }
            properties.extend(rest);
        }
        for prop in properties.values_mut() {
            *prop = json_schema(prop.take())?;
        }
    }
    if let Some(items) = obj.get_mut("items") {
        *items = json_schema(items.take())?;
    }
    if let Some(others) = obj
        .shift_remove("additionalProperties")
        .or_else(|| obj.shift_remove("additional_properties"))
    {
        obj.insert("additionalProperties".into(), json_schema(others)?);
    }
    // Vertex AI's spelling of shared definitions.
    if let Some(mut defs) = obj.shift_remove("defs") {
        for def in defs.as_object_mut().into_iter().flat_map(Map::values_mut) {
            *def = json_schema(def.take())?;
        }
        obj.insert("$defs".into(), defs);
    }
    if let Some(Value::String(target)) = obj.shift_remove("ref") {
        let target = target.replacen("#/defs/", "#/$defs/", 1);
        obj.insert("$ref".into(), target.into());
    }
    if let Some(mut options) = obj
        .shift_remove("anyOf")
        .or_else(|| obj.shift_remove("any_of"))
    {
        if let Some(options) = options.as_array_mut() {
            for option in options {
                *option = json_schema(option.take())?;
            }
        }
        obj.insert("anyOf".into(), options);
    }
    if obj.shift_remove("nullable") == Some(Value::Bool(true)) {
        if let Some(ty) = obj.get_mut("type") {
            *ty = json!([ty, "null"]);
        }
    }
    Ok(schema)
}

fn schema(
    obj: &Value,
    raw: (&str, &str),
    typed: (&str, &str),
) -> Result<Option<Value>, ProxyError> {
    let value = match field(obj, raw.0, raw.1) {
        Some(raw) => Some(raw.clone()),
        None => field(obj, typed.0, typed.1)
            .cloned()
            .map(json_schema)
            .transpose()?,
    };
    if value
        .as_ref()
        .is_some_and(|s| !s.is_object() && !s.is_boolean())
    {
        return Err(invalid("expected a JSON schema"));
    }
    Ok(value)
}

fn media(part: &Value) -> Result<Option<Value>, ProxyError> {
    let inline = field(part, "inlineData", "inline_data");
    let file = field(part, "fileData", "file_data");
    let Some(data) = inline.or(file) else {
        return Ok(None);
    };
    let declared = field(data, "mimeType", "mime_type").and_then(Value::as_str);
    let mime = declared.unwrap_or("application/octet-stream");
    let url = if inline.is_some() {
        let bytes = string(data, "data")?;
        if let Some(format) = input_audio_format(mime) {
            return Ok(Some(
                json!({"type":"input_audio","input_audio":{"data":bytes,"format":format}}),
            ));
        }
        format!("data:{mime};base64,{bytes}")
    } else {
        field(data, "fileUri", "file_uri")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("expected fileUri"))?
            .to_owned()
    };
    Ok(Some(if mime.starts_with("image/") {
        json!({"type":"image_url","image_url":{"url":url}})
    } else if inline.is_some() {
        let mut file = json!({"file_data":url});
        if let Some(name) = file_name_for(mime) {
            file["filename"] = name.into();
        }
        json!({"type":"file","file":file})
    } else {
        // The declared type wins over what the URL's server reports.
        let mut file = json!({"file_id":url});
        if let Some(mime) = declared {
            file["format"] = mime.into();
        }
        json!({"type":"file","file":file})
    }))
}

fn content(blocks: Vec<Value>) -> Value {
    if blocks.iter().all(|b| b["type"] == "text") {
        Value::String(blocks.iter().filter_map(|b| b["text"].as_str()).collect())
    } else {
        Value::Array(blocks)
    }
}

/// What a server-side tool ran and what it returned: code execution, and the
/// calls Google's other built-in tools make (`toolCall`) with their results
/// (`toolResponse`), which a client echoes back.
pub(super) fn execution_slot(part: &Value) -> Option<(&'static str, &'static str)> {
    execution_slots(part).next()
}

fn execution_slots(part: &Value) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
    [
        ("executableCode", "code"),
        ("executable_code", "code"),
        ("codeExecutionResult", "output"),
        ("code_execution_result", "output"),
        ("toolCall", "args"),
        ("tool_call", "args"),
        ("toolResponse", "response"),
        ("tool_response", "response"),
    ]
    .into_iter()
    .filter(|&(key, child)| part.get(key).and_then(|v| present(v, child)).is_some())
}

pub(super) fn contents(body: &Value) -> &[Value] {
    body.get("contents").map_or(&[], |v| {
        v.as_array()
            .map(Vec::as_slice)
            .unwrap_or_else(|| std::slice::from_ref(v))
    })
}

/// Write a lone part in `parts`, which Google reads as a list of one, as that
/// list, the shape every reader of a turn expects.
pub(super) fn list_parts(body: &mut Value) {
    let list = |turn: &mut Value| {
        if let Some(parts) = turn.get_mut("parts").filter(|p| p.is_object()) {
            *parts = Value::Array(vec![parts.take()]);
        }
    };
    for name in ["systemInstruction", "system_instruction"] {
        if let Some(system) = body.get_mut(name) {
            list(system);
        }
    }
    match body.get_mut("contents") {
        Some(Value::Array(turns)) => turns.iter_mut().for_each(list),
        Some(turn) => list(turn),
        None => {}
    }
}

/// The generateContent request a countTokens body asks about: the body
/// itself, or the one it wraps in `generateContentRequest`.
/// <https://ai.google.dev/api/tokens#method:-models.counttokens>
pub(super) fn counted_request(mut body: Value) -> Value {
    let wrapped = ["generateContentRequest", "generate_content_request"]
        .iter()
        .find_map(|name| {
            body.get_mut(*name)
                .filter(|v| v.is_object())
                .map(Value::take)
        });
    match wrapped {
        Some(mut request) => {
            // The path names the model.
            if let Some(fields) = request.as_object_mut() {
                fields.shift_remove("model");
            }
            request
        }
        None => body,
    }
}

pub(crate) fn has_execution(body: &Value) -> bool {
    request_parts(body).any(|part| execution_slot(part).is_some())
}

/// Whether [`translate`] leaves out text the body forwards, so an input
/// guardrail has to read [`policy_input`].
pub(crate) fn needs_policy_input(body: &Value) -> bool {
    let twice = |part, camel, snake| spellings(part, camel, snake).nth(1).is_some();
    has_execution(body)
        || request_parts(body).any(|part| {
            twice(part, "functionCall", "function_call")
                || twice(part, "functionResponse", "function_response")
        })
}

fn request_parts(body: &Value) -> impl Iterator<Item = &Value> {
    system_instructions(body)
        .chain(contents(body))
        .flat_map(|turn| turn["parts"].as_array().into_iter().flatten())
}

/// The calls of one function that no result has answered yet. A result names
/// its call by id, or answers the earliest one.
#[derive(Default)]
struct PendingCalls {
    /// Ids in call order, `None` once answered.
    calls: Vec<Option<String>>,
    /// Every call before this one is answered.
    first: usize,
    /// Where each id is still pending in `calls`, earliest first.
    by_id: HashMap<String, VecDeque<usize>>,
}

impl PendingCalls {
    fn push(&mut self, id: String) {
        let at = self.calls.len();
        self.by_id.entry(id.clone()).or_default().push_back(at);
        self.calls.push(Some(id));
    }

    /// Answer the earliest pending call named `id`, if there is one.
    fn answer(&mut self, id: &str) {
        if let Some(at) = self.by_id.get_mut(id).and_then(VecDeque::pop_front) {
            self.calls[at] = None;
        }
    }

    /// Answer the earliest pending call and return its id.
    fn answer_first(&mut self) -> Option<String> {
        while let Some(call) = self.calls.get_mut(self.first) {
            self.first += 1;
            if let Some(id) = call.take() {
                self.by_id.get_mut(&id).and_then(VecDeque::pop_front);
                return Some(id);
            }
        }
        None
    }
}

#[derive(Default)]
struct History<'a> {
    pending: HashMap<String, PendingCalls>,
    explicit_ids: HashSet<&'a str>,
    next: usize,
}

impl History<'_> {
    fn messages(
        &mut self,
        turn: &Value,
        role: &str,
        out: &mut Vec<Value>,
        policy_view: bool,
    ) -> Result<(), ProxyError> {
        let mut blocks = Vec::new();
        let mut calls = Vec::new();
        let mut results = Vec::new();
        let mut thoughts = String::new();
        let mut execution_text = String::new();
        for part in array(&turn["parts"])? {
            if let Some(call) = field(part, "functionCall", "function_call") {
                let name = string(call, "name")?;
                let args = present(call, "args").cloned().unwrap_or_else(|| json!({}));
                if role != "assistant" || !args.is_object() {
                    return Err(invalid("invalid functionCall"));
                }
                let id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| loop {
                        let id = format!("call_{}", self.next);
                        self.next += 1;
                        if !self.explicit_ids.contains(id.as_str()) {
                            break id;
                        }
                    });
                self.pending
                    .entry(name.into())
                    .or_default()
                    .push(id.clone());
                let mut call = json!({"id":id,"type":"function","function":{"name":name,"arguments":args.to_string()}});
                if let Some(signature) = field(part, "thoughtSignature", "thought_signature") {
                    call["extra_content"] = json!({"google":{"thought_signature":signature}});
                }
                calls.push(call);
                // Read, not validated: the first spelling is the call.
                for other in spellings(part, "functionCall", "function_call")
                    .skip(1)
                    .filter(|_| policy_view)
                {
                    let name = other["name"].as_str().unwrap_or_default();
                    let args = present(other, "args").map_or_else(String::new, Value::to_string);
                    calls.push(json!({"id":"","type":"function","function":{"name":name,"arguments":args}}));
                }
            } else if let Some(result) = field(part, "functionResponse", "function_response") {
                let name = string(result, "name")?;
                let calls = self.pending.entry(name.into()).or_default();
                let id = if let Some(id) = result.get("id").and_then(Value::as_str) {
                    calls.answer(id);
                    id.to_owned()
                } else {
                    calls.answer_first().ok_or_else(|| {
                        invalid(format!(
                            "functionResponse has no matching functionCall for {name}"
                        ))
                    })?
                };
                let response = result
                    .get("response")
                    .filter(|v| v.is_object())
                    .ok_or_else(|| invalid("expected functionResponse.response object"))?;
                let mut blocks = vec![json!({"type":"text","text":response.to_string()})];
                if let Some(parts) = present(result, "parts") {
                    for media_part in array(parts)? {
                        if let Some(block) = media(media_part)? {
                            blocks.push(block);
                        }
                    }
                }
                results.push(json!({"role":"tool","tool_call_id":id,"content":content(blocks)}));
                for other in spellings(part, "functionResponse", "function_response")
                    .skip(1)
                    .filter(|_| policy_view)
                    .filter_map(|other| present(other, "response"))
                {
                    let text = other.to_string();
                    results.push(json!({"role":"tool","tool_call_id":"","content":text}));
                }
            } else if let Some(text) = present(part, "text") {
                let text = text
                    .as_str()
                    .ok_or_else(|| invalid("expected text string"))?;
                if role == "assistant" && part["thought"] == true {
                    thoughts.push_str(text);
                } else {
                    blocks.push(json!({"type":"text","text":text}));
                }
            } else if execution_slot(part).is_some() {
                for (key, child) in execution_slots(part).filter(|_| policy_view) {
                    execution_text.push('\n');
                    match &part[key][child] {
                        Value::String(text) => execution_text.push_str(text),
                        other => execution_text.push_str(&other.to_string()),
                    }
                }
            } else if let Some(block) = media(part)? {
                blocks.push(block);
            }
        }
        // Tool replies must immediately follow the assistant's calls, even when
        // a Gemini user turn combines those replies with a new user message.
        out.extend(results);
        if !execution_text.is_empty() {
            blocks.push(json!({"type":"text","text":execution_text}));
        }
        if !blocks.is_empty() || !calls.is_empty() || !thoughts.is_empty() {
            // Chat Completions requires `content` of a turn without calls.
            let content = match blocks.is_empty() {
                false => content(blocks),
                true if calls.is_empty() => "".into(),
                true => Value::Null,
            };
            let mut msg = json!({"role":role,"content":content});
            if !calls.is_empty() {
                msg["tool_calls"] = calls.into();
            }
            if !thoughts.is_empty() {
                msg["reasoning_content"] = thoughts.into();
            }
            out.push(msg);
        }
        Ok(())
    }
}

fn messages(body: &Value, policy_view: bool) -> Result<Vec<Value>, ProxyError> {
    if body.get("contents").is_none() {
        return Err(invalid("expected contents"));
    }
    let mut messages = Vec::new();
    let contents = contents(body);
    let explicit_ids = contents
        .iter()
        .flat_map(|turn| turn["parts"].as_array().into_iter().flatten())
        .filter_map(|p| {
            field(p, "functionCall", "function_call")
                .or_else(|| field(p, "functionResponse", "function_response"))
        })
        .filter_map(|call| call["id"].as_str())
        .collect();
    let mut history = History {
        explicit_ids,
        ..Default::default()
    };
    for system in system_instructions(body) {
        history.messages(system, "system", &mut messages, policy_view)?;
    }
    for turn in contents {
        let role = match turn.get("role").and_then(Value::as_str).unwrap_or("user") {
            "model" => "assistant",
            "user" => "user",
            _ => return Err(invalid("expected contents role user or model")),
        };
        history.messages(turn, role, &mut messages, policy_view)?;
    }
    Ok(messages)
}

pub(crate) fn policy_input(model: &str, body: &Value) -> Result<ChatFormat, ProxyError> {
    serde_json::from_value(json!({"model":model,"messages":messages(body, true)?}))
        .map_err(|e| invalid(e.to_string()))
}

pub(crate) fn translate(
    model: &str,
    streaming: bool,
    body: &Value,
) -> Result<ChatFormat, ProxyError> {
    let messages = messages(body, false)?;
    let mut req = json!({"model":model, "stream":streaming,"messages":messages});
    if streaming {
        req["stream_options"] = json!({"include_usage":true});
    }
    let cfg = field(body, "generationConfig", "generation_config").unwrap_or(&Value::Null);
    if !cfg.is_null() && !cfg.is_object() {
        return Err(invalid("expected generationConfig object"));
    }
    for (camel, snake, key) in [
        ("temperature", "temperature", "temperature"),
        ("maxOutputTokens", "max_output_tokens", "max_tokens"),
        ("topP", "top_p", "top_p"),
        ("stopSequences", "stop_sequences", "stop"),
        ("candidateCount", "candidate_count", "n"),
        ("presencePenalty", "presence_penalty", "presence_penalty"),
        ("frequencyPenalty", "frequency_penalty", "frequency_penalty"),
        ("responseLogprobs", "response_logprobs", "logprobs"),
        ("logprobs", "logprobs", "top_logprobs"),
        ("seed", "seed", "seed"),
    ] {
        // An empty stop list is none; Chat Completions takes no empty one.
        let value = field(cfg, camel, snake)
            .filter(|v| key != "stop" || v.as_array().is_none_or(|stops| !stops.is_empty()));
        if let Some(v) = value {
            req[key] = match key {
                "temperature" | "top_p" | "presence_penalty" | "frequency_penalty" => {
                    let n = number(v)
                        .and_then(serde_json::Number::from_f64)
                        .ok_or_else(|| invalid(format!("expected number for {camel}")))?;
                    Value::Number(n)
                }
                "max_tokens" | "n" | "top_logprobs" | "seed" => Value::from(integer(v, camel)?),
                "stop"
                    if !(v.is_string()
                        || v.as_array()
                            .is_some_and(|arr| arr.iter().all(Value::is_string))) =>
                {
                    return Err(invalid("expected stopSequences strings"))
                }
                "logprobs" if !v.is_boolean() => {
                    return Err(invalid("expected responseLogprobs boolean"))
                }
                _ => v.clone(),
            };
        }
    }
    if let Some(v) = field(cfg, "responseModalities", "response_modalities") {
        req["modalities"] = array(v)?
            .iter()
            .filter_map(Value::as_str)
            .filter(|v| matches!(*v, "TEXT" | "AUDIO"))
            .map(str::to_ascii_lowercase)
            .collect();
        if req["modalities"] == json!([]) {
            req.as_object_mut().unwrap().shift_remove("modalities");
        }
    }
    let mime = field(cfg, "responseMimeType", "response_mime_type").and_then(Value::as_str);
    if matches!(mime, None | Some("application/json")) {
        if let Some(schema) = schema(
            cfg,
            ("responseJsonSchema", "response_json_schema"),
            ("responseSchema", "response_schema"),
        )? {
            req["response_format"] =
                json!({"type":"json_schema","json_schema":{"name":"response","schema":schema}});
        } else if mime.is_some() {
            req["response_format"] = json!({"type":"json_object"});
        }
    }
    let thinking = field(cfg, "thinkingConfig", "thinking_config").unwrap_or(&Value::Null);
    if !thinking.is_null() && !thinking.is_object() {
        return Err(invalid("expected thinkingConfig object"));
    }
    if let Some(level) = field(thinking, "thinkingLevel", "thinking_level").and_then(Value::as_str)
    {
        req["reasoning_effort"] = level.to_ascii_lowercase().into();
    }
    // `unspecified` is no tier, and any other value has no Chat Completions
    // counterpart.
    let tier = field(body, "serviceTier", "service_tier").and_then(Value::as_str);
    match tier.map(str::to_ascii_lowercase).as_deref() {
        Some(tier @ ("flex" | "priority")) => req["service_tier"] = tier.into(),
        Some("standard") => req["service_tier"] = "default".into(),
        _ => {}
    }
    if let Some(tools) = present(body, "tools") {
        let mut declarations = Vec::new();
        for tool in array(tools)? {
            if let Some(functions) = field(tool, "functionDeclarations", "function_declarations") {
                for decl in array(functions)? {
                    let mut func = Map::from_iter([(
                        "name".into(),
                        Value::String(string(decl, "name")?.into()),
                    )]);
                    if let Some(v) = decl.get("description") {
                        func.insert("description".into(), v.clone());
                    }
                    if let Some(v) = schema(
                        decl,
                        ("parametersJsonSchema", "parameters_json_schema"),
                        ("parameters", "parameters"),
                    )? {
                        func.insert("parameters".into(), v);
                    }
                    declarations.push(json!({"type":"function","function":func}));
                }
            }
        }
        if !declarations.is_empty() {
            req["tools"] = declarations.into();
        }
    }
    if let Some(config) = field(body, "toolConfig", "tool_config")
        .and_then(|cfg| field(cfg, "functionCallingConfig", "function_calling_config"))
    {
        let names = field(config, "allowedFunctionNames", "allowed_function_names");
        let mode = config.get("mode").and_then(Value::as_str);
        let choice = match mode.unwrap_or("AUTO").to_ascii_uppercase().as_str() {
            "ANY" if names.is_some_and(|n| n.as_array().is_some_and(|a| a.len() == 1)) => {
                json!({"type":"function","function":{"name":names.unwrap()[0]}})
            }
            mode @ ("ANY" | "AUTO" | "VALIDATED")
                if names.is_some_and(|n| n.as_array().is_some_and(|a| !a.is_empty())) =>
            {
                let tools: Vec<_> = array(names.unwrap())?
                    .iter()
                    .map(|n| json!({"type":"function","function":{"name":n}}))
                    .collect();
                json!({"type":"allowed_tools","allowed_tools":{"mode":if mode=="ANY" {"required"} else {"auto"},"tools":tools}})
            }
            "ANY" => json!("required"),
            "AUTO" | "VALIDATED" | "MODE_UNSPECIFIED" => json!("auto"),
            "NONE" => json!("none"),
            _ => return Err(invalid("unknown functionCallingConfig.mode")),
        };
        // Chat Completions refuses a `tool_choice` without `tools`; Google's
        // own tools have no place there.
        if req.get("tools").is_some() {
            req["tool_choice"] = choice;
        }
    }
    let mut chat: ChatFormat = serde_json::from_value(req).map_err(|e| invalid(e.to_string()))?;
    chat.translated_from_other_api = true;
    chat.thoughts_requested = field(thinking, "includeThoughts", "include_thoughts")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    chat.thinking_budget_tokens = field(thinking, "thinkingBudget", "thinking_budget")
        .map(|v| integer(v, "thinkingBudget"))
        .transpose()?
        .and_then(|n| u64::try_from(n).ok());
    chat.top_k = field(cfg, "topK", "top_k")
        .map(|v| integer(v, "topK"))
        .transpose()?
        .and_then(|n| u64::try_from(n).ok());
    Ok(chat)
}

pub(crate) fn redact(
    chain: &dyn aisix_guardrails::Guardrail,
    body: &mut Value,
) -> crate::redact::RedactionCounts {
    use crate::redact::{redact_value_strings, Direction, RedactionCounts};
    use aisix_gateway::Role;
    use aisix_guardrails::MessageRef;
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    let mut walk = |turn: &mut Value, dir, role, at| {
        let model_turn = turn["role"] == "model";
        let role = if model_turn { Role::Assistant } else { role };
        // What a turn's tools answered comes before what its user then says.
        let (results_at, at) = (2 * at, 2 * at + 1);
        chain.enter_message(MessageRef { role, at });
        let Some(parts) = turn["parts"].as_array_mut() else {
            return;
        };
        let has_media = parts.iter().any(|p| {
            field(p, "inlineData", "inline_data").is_some()
                || field(p, "fileData", "file_data").is_some()
        });
        // Match the Chat message channels: all-text content and assistant thoughts
        // are concatenated, while a multimodal message retains its typed blocks.
        for thought in [false, true] {
            let slots: Vec<_> = parts
                .iter_mut()
                .filter(|p| (model_turn && p["thought"] == true) == thought)
                .filter_map(|p| p.get_mut("text").filter(|v| v.is_string()))
                .collect();
            if slots.len() < 2 || (has_media && !thought) {
                for slot in slots {
                    redact_value_strings(chain, dir, slot, &mut counts);
                }
            } else {
                let mut joined = Value::String(slots.iter().filter_map(|s| s.as_str()).collect());
                let mut local = RedactionCounts::new();
                redact_value_strings(chain, dir, &mut joined, &mut local);
                if !local.is_empty() {
                    let mut remaining = joined.as_str().unwrap();
                    let last = slots.len() - 1;
                    for (i, slot) in slots.into_iter().enumerate() {
                        let boundary = if i == last {
                            remaining.len()
                        } else {
                            remaining.floor_char_boundary(
                                slot.as_str().unwrap().len().min(remaining.len()),
                            )
                        };
                        let (head, tail) = remaining.split_at(boundary);
                        *slot = Value::from(head);
                        remaining = tail;
                    }
                    crate::redact::merge_counts(&mut counts, local);
                }
            }
        }
        for part in parts {
            chain.enter_message(MessageRef { role, at });
            for (key, child) in execution_slots(part).collect::<Vec<_>>() {
                redact_value_strings(chain, dir, &mut part[key][child], &mut counts);
            }
            for (field, child) in [
                ("functionCall", "args"),
                ("function_call", "args"),
                ("functionResponse", "response"),
                ("function_response", "response"),
            ] {
                let (role, at) = if child == "response" {
                    (Role::Tool, results_at)
                } else {
                    (role, at)
                };
                chain.enter_message(MessageRef { role, at });
                crate::redact::offer_tool_name(
                    chain,
                    dir,
                    part.get(field).and_then(|v| v.get("name")),
                );
                if let Some(v) = part.get_mut(field).and_then(|parent| parent.get_mut(child)) {
                    redact_value_strings(chain, dir, v, &mut counts);
                }
            }
        }
    };
    for key in ["systemInstruction", "system_instruction"] {
        if let Some(system) = body.get_mut(key).filter(|v| !v.is_null()) {
            walk(system, Direction::InputHistory, Role::System, 0);
        }
    }
    if let Some(contents) = body.get_mut("contents") {
        if let Some(turns) = contents.as_array_mut() {
            let end = turns.len().saturating_sub(1);
            let start = turns[..end]
                .iter()
                .rposition(|m| m["role"] == "model")
                .map_or(0, |i| i + 1);
            for (i, t) in turns.iter_mut().enumerate() {
                walk(
                    t,
                    if i < start {
                        Direction::InputHistory
                    } else {
                        Direction::Input
                    },
                    Role::User,
                    i + 1,
                );
            }
        } else {
            walk(contents, Direction::Input, Role::User, 1);
        }
    }
    counts
}

pub(crate) fn with_model_effort<'a>(
    body: &'a Value,
    model: &aisix_core::Model,
) -> std::borrow::Cow<'a, Value> {
    use aisix_core::EffortAction;
    use std::borrow::Cow;
    let key = |v: &Value, camel: &'static str, snake: &'static str| {
        if present(v, camel).is_none() && present(v, snake).is_some() {
            snake
        } else {
            camel
        }
    };
    let generation = key(body, "generationConfig", "generation_config");
    let thinking = key(&body[generation], "thinkingConfig", "thinking_config");
    let cfg = &body[generation][thinking];
    let level = key(cfg, "thinkingLevel", "thinking_level");
    if present(cfg, level).is_none() && field(cfg, "thinkingBudget", "thinking_budget").is_some() {
        return Cow::Borrowed(body);
    }
    let effort = cfg[level].as_str().map(str::to_ascii_lowercase);
    match model.mapped_effort(effort.as_deref()) {
        EffortAction::Keep => Cow::Borrowed(body),
        EffortAction::Set(v) if effort.as_deref() == Some(v) => Cow::Borrowed(body),
        EffortAction::Set(v) => {
            let mut changed = body.clone();
            changed[generation][thinking][level] = v.to_ascii_uppercase().into();
            Cow::Owned(changed)
        }
        EffortAction::Remove if cfg.get(level).is_some() => {
            let mut changed = body.clone();
            changed[generation][thinking]
                .as_object_mut()
                .unwrap()
                .shift_remove(level);
            Cow::Owned(changed)
        }
        EffortAction::Remove => Cow::Borrowed(body),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_null_field_is_absent_and_both_system_spellings_are_read() {
        let view = |body: Value| {
            serde_json::to_string(&policy_input("m", &body).unwrap().messages).unwrap()
        };
        let contents = json!([{"role":"user","parts":[{"text":"hi"}]}]);
        let turn = |text: &str| json!({"parts":[{"text":text}]});
        let read = view(json!({
            "contents": contents, "systemInstruction": null, "system_instruction": turn("SNAKE")
        }));
        assert!(read.contains("SNAKE"), "{read}");
        let read = view(json!({
            "contents": contents, "systemInstruction": turn("CAMEL"), "system_instruction": turn("SNAKE")
        }));
        assert!(read.contains("CAMEL") && read.contains("SNAKE"), "{read}");
        let read = view(json!({"contents": [
            {"role":"model","parts":[
                {"functionCall": null, "function_call": {"name":"f","args":{"q":"ARGUMENT"}}}
            ]}
        ]}));
        assert!(read.contains("ARGUMENT"), "{read}");
    }

    /// Any mix of calls, results by id and results without one is matched as
    /// by a queue that is searched from the front.
    #[test]
    fn pending_calls_match_results_in_queue_order() {
        for seed in 1..200u64 {
            let mut state = seed;
            let mut next = |bound: u64| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state % bound
            };
            let mut calls = PendingCalls::default();
            let mut queue = VecDeque::new();
            for _ in 0..200 {
                let id = format!("call_{}", next(6));
                match next(3) {
                    0 => {
                        calls.push(id.clone());
                        queue.push_back(id);
                    }
                    1 => {
                        calls.answer(&id);
                        if let Some(at) = queue.iter().position(|pending| *pending == id) {
                            queue.remove(at);
                        }
                    }
                    _ => assert_eq!(calls.answer_first(), queue.pop_front(), "seed {seed}"),
                }
            }
            while let Some(id) = queue.pop_front() {
                assert_eq!(calls.answer_first(), Some(id), "seed {seed}");
            }
            assert_eq!(calls.answer_first(), None);
        }
    }
}
