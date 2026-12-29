//! Facts the OTLP span encoder reports beside a [`crate::UsageEvent`], under
//! the OpenTelemetry GenAI and HTTP semantic conventions (semantic-conventions
//! v1.41.1, the last release that defines `gen_ai.*` in that repository).
//!
//! None of this is serialized: the usage event is the control plane's wire
//! contract, and the request parameters, the dispatched upstream and the
//! inbound HTTP request shape matter only to a trace backend. They ride the
//! exporter path as [`SpanFacts`] on the sink record instead.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{json, Map, Value};

/// Export-only facts about one usage event's request. Every field is
/// optional: a family that never parses a GenAI request, or a request that
/// never resolved a target, simply reports less.
#[derive(Debug, Clone, Default)]
pub struct SpanFacts {
    /// The inbound HTTP request, for the SERVER span.
    pub http: Option<Arc<HttpServerFacts>>,
    /// The caller's GenAI request parameters, for the inference span.
    pub request: Option<Arc<GenAiRequestParams>>,
    /// The upstream this event's attempt was addressed to.
    pub upstream: Option<UpstreamFacts>,
}

/// The inbound HTTP request, as the HTTP server span conventions name it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpServerFacts {
    /// `http.request.method`: the method when it is one of the RFC 9110 /
    /// RFC 5789 methods, otherwise `_OTHER` (with the original kept in
    /// `method_original`).
    pub method: &'static str,
    pub method_original: Option<String>,
    /// `url.path`, capped.
    pub path: String,
    /// `http.route`: only when the path IS a static route the gateway
    /// serves. A prefix-matched or parameterised path has no template the
    /// router reports, and the conventions forbid substituting the path.
    pub route: Option<&'static str>,
    /// `url.scheme` of the hop that reached the gateway.
    pub scheme: Option<&'static str>,
    /// `url.query`, with credential values replaced (see
    /// [`redact_query`]); `None` when the request carried no query.
    pub query: Option<String>,
}

/// Longest `url.path` exported. Paths are caller-chosen; a trace backend
/// stores the value on every span of the request's root.
const MAX_URL_PATH_BYTES: usize = 512;

/// Longest `url.query` exported, after redaction.
const MAX_URL_QUERY_BYTES: usize = 1024;

/// Query keys whose value the HTTP conventions redact by default
/// (semantic-conventions v1.41.1, `url.query`). Matched case-sensitively, as
/// the conventions list them.
const SEMCONV_SENSITIVE_QUERY_KEYS: [&str; 4] =
    ["AWSAccessKeyId", "Signature", "sig", "X-Goog-Signature"];

/// Query keys the gateway itself treats as credentials: the Vertex / Gemini
/// API's `key` and `access_token` (reserved in the Vertex bridge), and the
/// credential parameters the OIDC discovery / JWKS URL screen refuses.
/// Matched case-insensitively, as those checks match them.
const GATEWAY_CREDENTIAL_QUERY_KEYS: [&str; 7] = [
    "key",
    "access_token",
    "token",
    "client_secret",
    "password",
    "api_key",
    "apikey",
];

/// The query string with every credential value replaced by `REDACTED` and
/// every other byte kept verbatim.
pub fn redact_query(query: &str) -> String {
    query
        .split('&')
        .map(|pair| {
            let Some((raw_key, _)) = pair.split_once('=') else {
                return pair.to_string();
            };
            let key = percent_decode(raw_key);
            let sensitive = SEMCONV_SENSITIVE_QUERY_KEYS.contains(&key.as_str())
                || GATEWAY_CREDENTIAL_QUERY_KEYS
                    .iter()
                    .any(|k| k.eq_ignore_ascii_case(&key));
            if sensitive {
                format!("{raw_key}=REDACTED")
            } else {
                pair.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("&")
}

/// `application/x-www-form-urlencoded` key decoding, enough to recognise an
/// encoded key (`%6Bey`, `+`); an invalid escape is kept as written.
fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(b) => {
                        out.push(b);
                        i += 3;
                        continue;
                    }
                    Err(_) => out.push(b'%'),
                }
            }
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

impl HttpServerFacts {
    pub fn new(
        method: &str,
        path: &str,
        route: Option<&'static str>,
        scheme: Option<&'static str>,
    ) -> Self {
        const KNOWN: [&str; 10] = [
            "CONNECT", "DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT", "QUERY", "TRACE",
        ];
        let known = KNOWN.iter().copied().find(|m| *m == method);
        Self {
            method: known.unwrap_or("_OTHER"),
            method_original: known.is_none().then(|| capped(method, 64).to_string()),
            path: capped(path, MAX_URL_PATH_BYTES).to_string(),
            route,
            scheme,
            query: None,
        }
    }

    /// Attach the request's query string, redacted.
    pub fn with_query(mut self, query: Option<&str>) -> Self {
        self.query = query
            .filter(|q| !q.is_empty())
            .map(|q| capped(&redact_query(q), MAX_URL_QUERY_BYTES).to_string());
        self
    }

    /// The SERVER span name: `{method} {route}`, `{method}` without a
    /// route, and `HTTP` in place of an unknown method.
    pub fn span_name(&self) -> String {
        let method = if self.method == "_OTHER" {
            "HTTP"
        } else {
            self.method
        };
        match self.route {
            Some(route) => format!("{method} {route}"),
            None => method.to_string(),
        }
    }
}

/// The upstream one attempt was addressed to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UpstreamFacts {
    /// `gen_ai.provider.name`, already mapped onto the conventions'
    /// well-known values (see [`genai_provider_name`]). Empty when the
    /// upstream is not a GenAI provider the gateway can name.
    pub provider_name: String,
    /// `gen_ai.request.model`: the model name sent to the upstream.
    pub request_model: String,
    /// `server.address` / `server.port` of the upstream.
    pub server_address: String,
    pub server_port: Option<u16>,
    /// `request_model` was filled from the caller's own alias (a wildcard
    /// row), so it is caller-chosen cardinality: the span name leaves it
    /// out, the attribute keeps it.
    pub request_model_caller_named: bool,
}

impl UpstreamFacts {
    /// Fill `server.address` / `server.port` from an upstream base URL.
    /// The port is the explicit one, else the scheme's default; a URL that
    /// does not parse leaves both unset rather than guessing.
    pub fn with_base_url(mut self, base: &str) -> Self {
        if let Some((address, port)) = server_of(base) {
            self.server_address = address;
            self.server_port = port;
        }
        self
    }
}

type Server = Option<(String, Option<u16>)>;

/// Far more upstreams than a worker serves at a time. Past it the thread
/// starts over, so URLs that left the configuration do not pile up.
const KEPT_SERVERS: usize = 256;

thread_local! {
    static PARSED: RefCell<HashMap<String, Server>> = RefCell::default();
}

/// Address and port of a configured upstream base URL. Every request asks for
/// the same few, so each thread keeps the ones it has parsed.
fn server_of(base: &str) -> Server {
    PARSED.with_borrow_mut(|parsed| {
        if let Some(server) = parsed.get(base) {
            return server.clone();
        }
        let url = reqwest::Url::parse(base.trim()).ok();
        let server = url.and_then(|url| {
            let address = url.host_str()?.trim_matches(['[', ']']).to_string();
            Some((address, url.port_or_known_default()))
        });
        if parsed.len() == KEPT_SERVERS {
            parsed.clear();
        }
        parsed.insert(base.to_owned(), server.clone());
        server
    })
}

/// `gen_ai.provider.name` for a dispatched upstream.
///
/// The value is the conventions' discriminator for which provider's
/// telemetry flavour a span follows, so a platform that hosts other vendors'
/// models wins over the vendor: Claude reached through Bedrock is
/// `aws.bedrock`. Otherwise the catalog vendor id maps onto the well-known
/// value it names, and a vendor the conventions do not list keeps its own id,
/// which they allow as a custom value.
pub fn genai_provider_name(vendor: &str, adapter: Option<aisix_core::Adapter>) -> String {
    use aisix_core::Adapter;
    match adapter {
        Some(Adapter::Bedrock) => return "aws.bedrock".into(),
        Some(Adapter::Vertex) => return "gcp.vertex_ai".into(),
        Some(Adapter::AzureOpenai) => return "azure.ai.openai".into(),
        Some(Adapter::Openai) | Some(Adapter::Anthropic) | None => {}
    }
    let vendor = vendor.trim().to_ascii_lowercase();
    let known = match vendor.as_str() {
        "openai" => "openai",
        "anthropic" => "anthropic",
        "amazon-bedrock" | "bedrock" => "aws.bedrock",
        "azure" | "azure-openai" | "azure_openai" => "azure.ai.openai",
        "google" | "gemini" => "gcp.gemini",
        "google-vertex" | "vertex" | "vertex_ai" => "gcp.vertex_ai",
        "cohere" => "cohere",
        "deepseek" => "deepseek",
        "groq" => "groq",
        "mistral" | "mistralai" | "mistral_ai" => "mistral_ai",
        "perplexity" => "perplexity",
        "xai" | "x_ai" => "x_ai",
        "ibm" | "watsonx" | "ibm.watsonx.ai" => "ibm.watsonx.ai",
        // A legacy row with no vendor is dispatched by its adapter family.
        "" => match adapter {
            Some(Adapter::Openai) => "openai",
            Some(Adapter::Anthropic) => "anthropic",
            _ => return String::new(),
        },
        _ => return vendor,
    };
    known.to_string()
}

/// The caller's GenAI request parameters, read from the inbound body in the
/// protocol it was written in.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenAiRequestParams {
    pub max_tokens: Option<i64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<f64>,
    pub stop_sequences: Vec<String>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub seed: Option<i64>,
    /// `n`, reported only when it is not 1 (the conventions' condition).
    pub choice_count: Option<i64>,
    pub stream: bool,
    /// `gen_ai.output.type`, only when the request names an output format.
    pub output_type: Option<&'static str>,
    pub encoding_formats: Vec<String>,
    pub embedding_dimensions: Option<i64>,
    /// `openai.request.service_tier`, when the request set one other than
    /// `auto`. Reported only on spans whose provider is `openai`.
    pub openai_service_tier: Option<String>,
}

fn num(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64)
}

fn int(v: Option<&Value>) -> Option<i64> {
    v.and_then(Value::as_i64)
}

/// Most entries of a caller's string list a span carries.
const MAX_LIST_ENTRIES: usize = 128;

/// Longest entry of a caller's string list a span carries.
const MAX_LIST_ENTRY_BYTES: usize = 256;

/// A list the caller sent, bounded to what a span carries: the caller chooses
/// how many entries there are and how long each is.
pub fn span_strings<'a>(values: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    values
        .into_iter()
        .take(MAX_LIST_ENTRIES)
        .map(|value| capped(value, MAX_LIST_ENTRY_BYTES).to_string())
        .collect()
}

fn strings(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => span_strings([s.as_str()]),
        Some(Value::Array(items)) => span_strings(items.iter().filter_map(Value::as_str)),
        _ => Vec::new(),
    }
}

fn service_tier(body: &Map<String, Value>) -> Option<String> {
    body.get("service_tier")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty() && *t != "auto")
        .map(|t| capped(t, 64).to_string())
}

/// The OpenAI-wire `response_format` / Responses `text.format` type, read
/// as the conventions' output modality.
fn output_type_of(format_type: Option<&str>) -> Option<&'static str> {
    match format_type? {
        "json_object" | "json_schema" => Some("json"),
        "text" => Some("text"),
        _ => None,
    }
}

impl GenAiRequestParams {
    /// `/v1/chat/completions` (OpenAI Chat Completions).
    pub fn from_openai_chat(body: &Map<String, Value>) -> Self {
        Self {
            max_tokens: int(body.get("max_completion_tokens")).or(int(body.get("max_tokens"))),
            temperature: num(body.get("temperature")),
            top_p: num(body.get("top_p")),
            top_k: num(body.get("top_k")),
            stop_sequences: strings(body.get("stop")),
            frequency_penalty: num(body.get("frequency_penalty")),
            presence_penalty: num(body.get("presence_penalty")),
            seed: int(body.get("seed")),
            choice_count: int(body.get("n")).filter(|n| *n != 1),
            stream: body.get("stream").and_then(Value::as_bool) == Some(true),
            output_type: output_type_of(
                body.get("response_format")
                    .and_then(|f| f.get("type"))
                    .and_then(Value::as_str),
            ),
            openai_service_tier: service_tier(body),
            ..Self::default()
        }
    }

    /// `/v1/completions` (OpenAI legacy Completions).
    pub fn from_openai_completions(body: &Map<String, Value>) -> Self {
        Self {
            max_tokens: int(body.get("max_tokens")),
            temperature: num(body.get("temperature")),
            top_p: num(body.get("top_p")),
            stop_sequences: strings(body.get("stop")),
            frequency_penalty: num(body.get("frequency_penalty")),
            presence_penalty: num(body.get("presence_penalty")),
            seed: int(body.get("seed")),
            choice_count: int(body.get("n")).filter(|n| *n != 1),
            stream: body.get("stream").and_then(Value::as_bool) == Some(true),
            openai_service_tier: service_tier(body),
            ..Self::default()
        }
    }

    /// `/v1/messages` (Anthropic Messages).
    pub fn from_anthropic_messages(body: &Map<String, Value>) -> Self {
        Self {
            max_tokens: int(body.get("max_tokens")),
            temperature: num(body.get("temperature")),
            top_p: num(body.get("top_p")),
            top_k: num(body.get("top_k")),
            stop_sequences: strings(body.get("stop_sequences")),
            stream: body.get("stream").and_then(Value::as_bool) == Some(true),
            ..Self::default()
        }
    }

    /// `/v1/responses` (OpenAI Responses).
    pub fn from_openai_responses(body: &Map<String, Value>) -> Self {
        Self {
            max_tokens: int(body.get("max_output_tokens")),
            temperature: num(body.get("temperature")),
            top_p: num(body.get("top_p")),
            stream: body.get("stream").and_then(Value::as_bool) == Some(true),
            output_type: output_type_of(
                body.get("text")
                    .and_then(|t| t.get("format"))
                    .and_then(|f| f.get("type"))
                    .and_then(Value::as_str),
            ),
            openai_service_tier: service_tier(body),
            ..Self::default()
        }
    }
}

fn capped(value: &str, max_bytes: usize) -> &str {
    let mut end = max_bytes.min(value.len());
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

/// Captured content converted to the conventions' structured attributes.
/// Each is the JSON-string form the conventions allow on spans.
#[derive(Debug, Default, PartialEq)]
pub struct StructuredContent {
    pub input_messages: Option<String>,
    pub system_instructions: Option<String>,
    pub tool_definitions: Option<String>,
    pub output_messages: Option<String>,
}

/// Which inbound wire a captured prompt was written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptWire {
    OpenAiChat,
    AnthropicMessages,
    OpenAiResponses,
    OpenAiCompletions,
}

impl PromptWire {
    /// The wire of an event's captured prompt, from the operation the
    /// gateway stamped on it. `None` for a payload that is not a message
    /// list (embeddings, images, audio, jobs, tools, agents).
    pub fn for_operation(operation: &str) -> Option<Self> {
        match operation {
            "chat" => Some(Self::OpenAiChat),
            "messages" => Some(Self::AnthropicMessages),
            "responses" => Some(Self::OpenAiResponses),
            "completions" => Some(Self::OpenAiCompletions),
            _ => None,
        }
    }
}

/// Convert a captured inbound request body and the response into the
/// structured content attributes. A prompt that does not parse as the
/// expected wire yields no input attributes at all — never a partial or
/// malformed list. A content part or tool call the converter cannot read
/// costs only itself: it is exported as it was sent.
///
/// The output message takes its ordered parts from `output` when the
/// surface captured them ([`crate::output`]); otherwise it is the assembled
/// response text as one `text` part. It needs the finish reason the schema
/// requires, so it is omitted when the event carries none.
pub fn structured_content(
    wire: PromptWire,
    prompt: &str,
    response: &str,
    output: Option<&crate::output::OutputCapture>,
    finish_reason: &str,
) -> StructuredContent {
    let mut out = StructuredContent::default();
    if let Ok(Value::Object(body)) = serde_json::from_str::<Value>(prompt) {
        let converted = match wire {
            PromptWire::OpenAiChat => openai_chat_input(&body),
            PromptWire::AnthropicMessages => anthropic_input(&body),
            PromptWire::OpenAiResponses => responses_input(&body),
            PromptWire::OpenAiCompletions => completions_input(&body),
        };
        if let Some((messages, system, tools)) = converted {
            out.input_messages = Some(Value::Array(messages).to_string());
            out.system_instructions = system.map(|s| Value::Array(s).to_string());
            out.tool_definitions = tools
                .filter(|t| !t.is_empty())
                .map(|t| Value::Array(t).to_string());
        }
    }
    let parts = output
        .and_then(crate::output::OutputCapture::parts_json)
        .or_else(|| (!response.is_empty()).then(|| vec![text_part(response)]));
    if let (Some(parts), false) = (parts, finish_reason.is_empty()) {
        out.output_messages = Some(
            json!([{
                "role": "assistant",
                "parts": parts,
                "finish_reason": otel_finish_reason(finish_reason),
            }])
            .to_string(),
        );
    }
    out
}

/// The GenAI conventions' finish-reason enum (v1.41
/// `gen-ai-output-messages.json`: `stop`, `length`, `content_filter`,
/// `tool_call`, `error`) for a raw reason any protocol the gateway speaks
/// reports: OpenAI chat and the Responses-derived values, Anthropic's
/// `stop_reason`, Gemini / Vertex `finishReason`, Bedrock Converse
/// `stopReason`. Compared case-insensitively; an unrecognised value is
/// `stop`, the generation having ended without a stated cause. Only the
/// output message speaks the enum — `gen_ai.response.finish_reasons` and
/// the usage event keep the raw value.
pub fn otel_finish_reason(raw: &str) -> &'static str {
    match raw.to_ascii_lowercase().as_str() {
        "tool_calls" | "tool_call" | "function_call" | "tool_use" => "tool_call",
        "length" | "max_tokens" | "max_output_tokens" | "model_context_window_exceeded" => "length",
        "content_filter"
        | "content_filtered"
        | "refusal"
        | "safety"
        | "recitation"
        | "blocklist"
        | "prohibited_content"
        | "spii"
        | "image_safety"
        | "language"
        | "guardrail_intervened" => "content_filter",
        "malformed_function_call" | "unexpected_tool_call" | "too_many_tool_calls" | "error" => {
            "error"
        }
        _ => "stop",
    }
}

type Converted = (Vec<Value>, Option<Vec<Value>>, Option<Vec<Value>>);

fn text_part(text: &str) -> Value {
    json!({"type": "text", "content": text})
}

/// `data:<mime>;base64,<payload>` → (mime, payload).
fn data_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(',')?;
    let mime = meta.strip_suffix(";base64")?;
    Some((mime, payload))
}

fn media_part(url: &str, modality: &str) -> Value {
    match data_url(url) {
        Some((mime, payload)) => json!({
            "type": "blob", "modality": modality, "mime_type": mime, "content": payload,
        }),
        None => json!({"type": "uri", "modality": modality, "uri": url}),
    }
}

/// Tool-call arguments as the object the conventions expect, deserialized
/// from the wire's JSON string when it is one.
fn arguments(raw: Option<&Value>) -> Value {
    match raw {
        Some(Value::String(s)) => {
            serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
        }
        Some(other) => other.clone(),
        None => Value::Null,
    }
}

/// A part the conventions have no specific shape for: the wire's own block,
/// which already carries the `type` a generic part requires.
fn generic_part(block: &Value) -> Option<Value> {
    block
        .get("type")
        .and_then(Value::as_str)
        .map(|_| block.clone())
}

fn openai_content_parts(content: Option<&Value>) -> Option<Vec<Value>> {
    match content {
        None | Some(Value::Null) => Some(Vec::new()),
        Some(Value::String(s)) => Some(vec![text_part(s)]),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| openai_content_part(p).or_else(|| generic_part(p)))
            .collect(),
        Some(_) => None,
    }
}

fn openai_content_part(p: &Value) -> Option<Value> {
    match p.get("type").and_then(Value::as_str) {
        Some("text") | Some("input_text") | Some("output_text") => {
            p.get("text").and_then(Value::as_str).map(text_part)
        }
        Some("image_url") => p
            .get("image_url")
            .and_then(|i| i.get("url").or(Some(i)))
            .and_then(Value::as_str)
            .map(|u| media_part(u, "image")),
        Some("input_image") => match p.get("image_url").and_then(Value::as_str) {
            Some(u) => Some(media_part(u, "image")),
            None => p
                .get("file_id")
                .and_then(Value::as_str)
                .map(|id| json!({"type": "file", "modality": "image", "file_id": id})),
        },
        Some("input_audio") => {
            let audio = p.get("input_audio")?;
            let data = audio.get("data").and_then(Value::as_str)?;
            let mut part = json!({"type": "blob", "modality": "audio", "content": data});
            if let Some(format) = audio.get("format").and_then(Value::as_str) {
                part["mime_type"] = Value::String(format!("audio/{format}"));
            }
            Some(part)
        }
        // Replayed reasoning written as a content part is recorded
        // as the `reasoning_content` slot is.
        Some("thinking" | "reasoning") if aisix_gateway::chat::is_reasoning_part(p) => {
            let text = aisix_gateway::chat::reasoning_part_text(p).unwrap_or_default();
            Some(json!({"type": "reasoning", "content": text}))
        }
        _ => generic_part(p),
    }
}

/// One `gen_ai.tool.definitions` entry: the tool's type and name, plus its
/// description and parameter schema when the definition carries them.
fn tool_definition(
    kind: &str,
    name: &str,
    description: Option<&Value>,
    parameters: Option<&Value>,
) -> Value {
    let mut tool = json!({"type": kind, "name": name});
    if let Some(d) = description.filter(|d| !d.is_null()) {
        tool["description"] = d.clone();
    }
    if let Some(p) = parameters.filter(|p| !p.is_null()) {
        tool["parameters"] = p.clone();
    }
    tool
}

fn openai_tools(tools: Option<&Value>) -> Option<Vec<Value>> {
    Some(openai_tool_definitions(tools?.as_array()?))
}

fn openai_tool_definitions<'a>(tools: impl IntoIterator<Item = &'a Value>) -> Vec<Value> {
    tools
        .into_iter()
        .filter_map(|t| {
            let kind = t.get("type").and_then(Value::as_str)?;
            // Chat nests the definition; Responses flattens it.
            let def = t.get("function").or_else(|| t.get("custom")).unwrap_or(t);
            let name = def
                .get("name")
                .or_else(|| t.get("name"))
                .and_then(Value::as_str)?;
            let mut tool =
                tool_definition(kind, name, def.get("description"), def.get("parameters"));
            if let Some(members) = def.get("tools").and_then(Value::as_array) {
                tool["tools"] = Value::Array(openai_tool_definitions(members));
            }
            Some(tool)
        })
        .collect()
}

/// The name a tool call gives, empty when it gives none.
fn call_name(call: &Value) -> &str {
    call.get("name").and_then(Value::as_str).unwrap_or("")
}

/// One Chat `tool_calls` entry: a function call, or a custom tool's with its
/// free text in `input`. An entry that is neither is exported as sent.
fn chat_tool_call_part(call: &Value) -> Value {
    let object = |key: &str| call.get(key).filter(|v| v.is_object());
    let (name, raw) = match (object("function"), object("custom")) {
        (Some(function), _) => (call_name(function), function.get("arguments")),
        (None, Some(custom)) => (call_name(custom), custom.get("input")),
        (None, None) => match generic_part(call) {
            Some(part) => return part,
            None => ("", None),
        },
    };
    let mut part = json!({"type": "tool_call", "name": name, "arguments": arguments(raw)});
    if let Some(id) = call.get("id").and_then(Value::as_str) {
        part["id"] = Value::String(id.to_string());
    }
    part
}

fn openai_chat_input(body: &Map<String, Value>) -> Option<Converted> {
    // The answer the caller predicts is content with no place among messages.
    if body.get("prediction").is_some_and(|p| !p.is_null()) {
        return None;
    }
    let messages = body.get("messages")?.as_array()?;
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let role = m.get("role").and_then(Value::as_str)?;
        let mut parts = Vec::new();
        if role == "tool" {
            let mut part = json!({
                "type": "tool_call_response",
                "response": m.get("content").cloned().unwrap_or(Value::Null),
            });
            if let Some(id) = m.get("tool_call_id").and_then(Value::as_str) {
                part["id"] = Value::String(id.to_string());
            }
            parts.push(part);
        } else if role == "function" {
            // The legacy form answers the call by name; it has no id.
            parts.push(json!({
                "type": "tool_call_response",
                "response": m.get("content").cloned().unwrap_or(Value::Null),
            }));
        } else {
            if let Some(reasoning) = m.get("reasoning_content").and_then(Value::as_str) {
                parts.push(json!({"type": "reasoning", "content": reasoning}));
            }
            parts.extend(openai_content_parts(m.get("content"))?);
            if let Some(refusal) = m.get("refusal").and_then(Value::as_str) {
                parts.push(json!({"type": "refusal", "refusal": refusal}));
            }
            if let Some(images @ Value::Array(_)) = m.get("images") {
                parts.extend(openai_content_parts(Some(images))?);
            }
            for call in m
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                parts.push(chat_tool_call_part(call));
            }
            if let Some(call) = m.get("function_call").filter(|call| call.is_object()) {
                parts.push(json!({
                    "type": "tool_call",
                    "name": call_name(call),
                    "arguments": arguments(call.get("arguments")),
                }));
            }
        }
        let mut message = json!({"role": role, "parts": parts});
        if let Some(name) = m.get("name").and_then(Value::as_str) {
            message["name"] = Value::String(name.to_string());
        }
        out.push(message);
    }
    // Chat carries its system prompt inside the message list, which is
    // where the conventions want history-borne instructions recorded.
    let mut tools = openai_tools(body.get("tools"));
    // The legacy declarations are bare function definitions.
    if let Some(functions) = body.get("functions").and_then(Value::as_array) {
        let declared = functions.iter().filter_map(|f| {
            let name = f.get("name").and_then(Value::as_str)?;
            Some(tool_definition(
                "function",
                name,
                f.get("description"),
                f.get("parameters"),
            ))
        });
        tools.get_or_insert_default().extend(declared);
    }
    Some((out, None, tools))
}

fn anthropic_blocks(content: Option<&Value>) -> Option<Vec<Value>> {
    match content {
        Some(Value::String(s)) => Some(vec![text_part(s)]),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .map(|b| anthropic_block(b).or_else(|| generic_part(b)))
            .collect(),
        _ => None,
    }
}

fn anthropic_block(b: &Value) -> Option<Value> {
    match b.get("type").and_then(Value::as_str) {
        Some("text") => b.get("text").and_then(Value::as_str).map(text_part),
        Some("thinking") => b
            .get("thinking")
            .and_then(Value::as_str)
            .map(|t| json!({"type": "reasoning", "content": t})),
        Some("image") | Some("document") => {
            let modality = if b["type"] == "image" {
                "image"
            } else {
                "document"
            };
            let source = b.get("source")?;
            match source.get("type").and_then(Value::as_str) {
                Some("base64") => Some(json!({
                    "type": "blob",
                    "modality": modality,
                    "mime_type": source.get("media_type").cloned().unwrap_or(Value::Null),
                    "content": source.get("data").and_then(Value::as_str)?,
                })),
                Some("url") => Some(json!({
                    "type": "uri",
                    "modality": modality,
                    "uri": source.get("url").and_then(Value::as_str)?,
                })),
                _ => generic_part(b),
            }
        }
        Some("tool_use") => {
            let mut part = json!({
                "type": "tool_call",
                "name": call_name(b),
                "arguments": b.get("input").cloned().unwrap_or(Value::Null),
            });
            if let Some(id) = b.get("id").and_then(Value::as_str) {
                part["id"] = Value::String(id.to_string());
            }
            Some(part)
        }
        Some("tool_result") => {
            let mut part = json!({
                "type": "tool_call_response",
                "response": b.get("content").cloned().unwrap_or(Value::Null),
            });
            if let Some(id) = b.get("tool_use_id").and_then(Value::as_str) {
                part["id"] = Value::String(id.to_string());
            }
            Some(part)
        }
        _ => generic_part(b),
    }
}

fn anthropic_input(body: &Map<String, Value>) -> Option<Converted> {
    let messages = body.get("messages")?.as_array()?;
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let role = m.get("role").and_then(Value::as_str)?;
        out.push(json!({"role": role, "parts": anthropic_blocks(m.get("content"))?}));
    }
    let system = match body.get("system") {
        None | Some(Value::Null) => None,
        Some(system) => Some(anthropic_blocks(Some(system))?),
    };
    let tools = body.get("tools").and_then(Value::as_array).map(|tools| {
        tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name").and_then(Value::as_str)?;
                // A client tool carries no `type` (or `custom`); a server
                // tool names its versioned kind.
                let kind = match t.get("type").and_then(Value::as_str) {
                    None | Some("custom") => "function",
                    Some(kind) => kind,
                };
                Some(tool_definition(
                    kind,
                    name,
                    t.get("description"),
                    t.get("input_schema"),
                ))
            })
            .collect()
    });
    Some((out, system, tools))
}

/// The `tool` turn of a Responses item answering a call with `response`. A
/// `local_shell_call_output` names the call it answers in `id`; every other
/// item's `id` is its own.
fn tool_response_message(item: &Value, response: Option<&Value>) -> Value {
    let mut part = json!({"type": "tool_call_response", "response": response});
    let call_id = match item.get("type").and_then(Value::as_str) {
        Some("local_shell_call_output") => item.get("call_id").or_else(|| item.get("id")),
        _ => item.get("call_id"),
    };
    if let Some(id) = call_id.and_then(Value::as_str) {
        part["id"] = Value::String(id.to_string());
    }
    json!({"role": "tool", "parts": [part]})
}

fn responses_input(body: &Map<String, Value>) -> Option<Converted> {
    // What a stored prompt is filled in with is content the messages lack.
    if body
        .get("prompt")
        .and_then(|prompt| prompt.get("variables"))
        .is_some_and(|variables| !variables.is_null())
    {
        return None;
    }
    let messages = match body.get("input")? {
        Value::String(s) => vec![json!({"role": "user", "parts": [text_part(s)]})],
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let kind = item.get("type").and_then(Value::as_str);
                match kind {
                    Some(call @ ("function_call" | "custom_tool_call")) => {
                        // A custom tool takes free text, in `input`.
                        let raw = if call == "custom_tool_call" {
                            "input"
                        } else {
                            "arguments"
                        };
                        let mut part = json!({
                            "type": "tool_call",
                            "name": call_name(item),
                            "arguments": arguments(item.get(raw)),
                        });
                        if let Some(id) = item.get("call_id").and_then(Value::as_str) {
                            part["id"] = Value::String(id.to_string());
                        }
                        out.push(json!({"role": "assistant", "parts": [part]}));
                    }
                    // What the caller's side ran and sent back.
                    Some(
                        "function_call_output"
                        | "custom_tool_call_output"
                        | "computer_call_output"
                        | "local_shell_call_output",
                    ) => out.push(tool_response_message(item, item.get("output"))),
                    // Whether the patch applied is in `status`; `output` is an
                    // optional log beside it.
                    Some("apply_patch_call_output") => {
                        let response: Map<String, Value> = ["status", "output"]
                            .into_iter()
                            .filter_map(|k| Some((k.to_string(), item.get(k)?.clone())))
                            .filter(|(_, v)| !v.is_null())
                            .collect();
                        out.push(tool_response_message(item, Some(&Value::Object(response))));
                    }
                    // Either side can run these: the caller's own runs only.
                    Some("video_read_call_output" | "video_metadata_call_output")
                        if item.get("execution").and_then(Value::as_str) == Some("client") =>
                    {
                        out.push(tool_response_message(item, item.get("output")));
                    }
                    None | Some("message") => {
                        let role = item.get("role").and_then(Value::as_str)?;
                        out.push(json!({
                            "role": role,
                            "parts": openai_content_parts(item.get("content"))?,
                        }));
                    }
                    // A search the client ran for the model: a call to its
                    // `tool_search` tool, answered with the tools it loaded.
                    Some("tool_search_call")
                        if aisix_gateway::tool_calls::client_tool_search_item_call_id(
                            item,
                            "tool_search_call",
                        )
                        .is_some() =>
                    {
                        let mut part = json!({
                            "type": "tool_call",
                            "name": aisix_gateway::tool_calls::CLIENT_TOOL_SEARCH_NAME,
                            "arguments": arguments(item.get("arguments")),
                        });
                        if let Some(id) = item.get("call_id").and_then(Value::as_str) {
                            part["id"] = Value::String(id.to_string());
                        }
                        out.push(json!({"role": "assistant", "parts": [part]}));
                    }
                    Some("tool_search_output")
                        if aisix_gateway::tool_calls::client_tool_search_item_call_id(
                            item,
                            "tool_search_output",
                        )
                        .is_some() =>
                    {
                        out.push(tool_response_message(item, item.get("tools")));
                    }
                    // A reference names an earlier item without saying
                    // whose it was: no role can be claimed for it.
                    Some("item_reference") => return None,
                    // Tool declarations, not a turn: they are read into the
                    // tool definitions below.
                    Some("additional_tools") => {}
                    // The caller's decision on a call the model asked to make.
                    Some("mcp_approval_response") => {
                        out.push(json!({"role": "user", "parts": [item.clone()]}));
                    }
                    // Readable text only, as an answer's reasoning is recorded:
                    // `encrypted_content` is opaque.
                    Some("reasoning") => {
                        let text: Vec<&str> = ["summary", "content"]
                            .into_iter()
                            .filter_map(|key| item.get(key)?.as_array())
                            .flatten()
                            .filter_map(|part| part.get("text")?.as_str())
                            .collect();
                        out.push(json!({
                            "role": "assistant",
                            "parts": [{"type": "reasoning", "content": text.join("\n")}],
                        }));
                    }
                    // Server-side tool calls replayed
                    // from an earlier turn are the model's own output: the
                    // item itself, as a generic part of an assistant turn.
                    Some(_) => out.push(json!({"role": "assistant", "parts": [item.clone()]})),
                }
            }
            out
        }
        _ => return None,
    };
    let system = body
        .get("instructions")
        .and_then(Value::as_str)
        .map(|s| vec![text_part(s)]);
    let declared =
        aisix_gateway::tool_calls::responses_declared_tools(body.get("tools"), body.get("input"));
    let declared: Vec<std::borrow::Cow<'_, Value>> = declared
        .into_iter()
        .map(|t| {
            if aisix_gateway::tool_calls::is_client_tool_search(&t) {
                // Named as the function the model is offered it as.
                let mut search = aisix_gateway::tool_calls::client_tool_search_function(&t);
                search["type"] = json!("tool_search");
                std::borrow::Cow::Owned(search)
            } else {
                t
            }
        })
        .collect();
    let tools = openai_tool_definitions(declared.iter().map(AsRef::as_ref));
    Some((messages, system, Some(tools)))
}

fn completions_input(body: &Map<String, Value>) -> Option<Converted> {
    // A prompt array is a batch of independent prompts, not one history.
    let prompt = body.get("prompt")?.as_str()?;
    // The text after the cursor is as much of the request as the text before.
    if body.get("suffix").is_some_and(|suffix| !suffix.is_null()) {
        return None;
    }
    Some((
        vec![json!({"role": "user", "parts": [text_part(prompt)]})],
        None,
        None,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn finish_reasons_normalize_onto_the_conventions_enum() {
        for (raw, expected) in [
            ("stop", "stop"),
            ("end_turn", "stop"),
            ("stop_sequence", "stop"),
            ("STOP", "stop"),
            ("pause_turn", "stop"),
            ("OTHER", "stop"),
            ("something-new", "stop"),
            ("length", "length"),
            ("max_tokens", "length"),
            ("MAX_TOKENS", "length"),
            ("model_context_window_exceeded", "length"),
            ("tool_calls", "tool_call"),
            ("function_call", "tool_call"),
            ("tool_use", "tool_call"),
            ("content_filter", "content_filter"),
            ("content_filtered", "content_filter"),
            ("refusal", "content_filter"),
            ("SAFETY", "content_filter"),
            ("RECITATION", "content_filter"),
            ("PROHIBITED_CONTENT", "content_filter"),
            ("guardrail_intervened", "content_filter"),
            ("MALFORMED_FUNCTION_CALL", "error"),
            ("UNEXPECTED_TOOL_CALL", "error"),
        ] {
            assert_eq!(otel_finish_reason(raw), expected, "{raw}");
        }
    }

    #[test]
    fn provider_name_prefers_the_hosting_platform_then_the_vendor() {
        use aisix_core::Adapter;
        assert_eq!(
            genai_provider_name("openai", Some(Adapter::Openai)),
            "openai"
        );
        assert_eq!(
            genai_provider_name("anthropic", Some(Adapter::Bedrock)),
            "aws.bedrock"
        );
        assert_eq!(genai_provider_name("google-vertex", None), "gcp.vertex_ai");
        assert_eq!(genai_provider_name("xai", Some(Adapter::Openai)), "x_ai");
        assert_eq!(
            genai_provider_name("wafer.ai", Some(Adapter::Openai)),
            "wafer.ai"
        );
        assert_eq!(
            genai_provider_name("", Some(Adapter::Anthropic)),
            "anthropic"
        );
        assert_eq!(genai_provider_name("", None), "");
    }

    #[test]
    fn chat_params_read_the_openai_names() {
        let p = GenAiRequestParams::from_openai_chat(&obj(json!({
            "max_completion_tokens": 50, "max_tokens": 10, "temperature": 0.2,
            "top_p": 0.9, "stop": "END", "n": 2, "seed": 7, "stream": true,
            "frequency_penalty": 0.1, "presence_penalty": 0.3,
            "response_format": {"type": "json_schema"}, "service_tier": "flex",
        })));
        assert_eq!(p.max_tokens, Some(50));
        assert_eq!(p.stop_sequences, vec!["END"]);
        assert_eq!(p.choice_count, Some(2));
        assert_eq!(p.output_type, Some("json"));
        assert!(p.stream);
        assert_eq!(p.openai_service_tier.as_deref(), Some("flex"));
        let single =
            GenAiRequestParams::from_openai_chat(&obj(json!({"n": 1, "service_tier": "auto"})));
        assert_eq!(single.choice_count, None);
        assert_eq!(single.openai_service_tier, None);
    }

    #[test]
    fn a_callers_string_list_is_bounded_in_entries_and_length() {
        let mut stop = vec!["é".repeat(200)];
        stop.extend((0..500).map(|i| format!("s{i}")));
        let p = GenAiRequestParams::from_anthropic_messages(&obj(json!({"stop_sequences": stop})));
        assert_eq!(p.stop_sequences.len(), 128);
        assert_eq!(p.stop_sequences[0], "é".repeat(128));
        assert_eq!(p.stop_sequences[1..], stop[1..128]);
    }

    #[test]
    fn responses_and_completions_params_read_their_own_names() {
        let r = GenAiRequestParams::from_openai_responses(&obj(json!({
            "max_output_tokens": 300, "temperature": 1.0, "stream": true,
            "text": {"format": {"type": "json_schema"}},
        })));
        assert_eq!(r.max_tokens, Some(300));
        assert_eq!(r.output_type, Some("json"));
        assert!(r.stream);
        let c = GenAiRequestParams::from_openai_completions(&obj(json!({
            "max_tokens": 16, "stop": ["\n", "END"], "n": 3, "seed": 1,
        })));
        assert_eq!(c.max_tokens, Some(16));
        assert_eq!(c.stop_sequences, vec!["\n", "END"]);
        assert_eq!(c.choice_count, Some(3));
        assert!(!c.stream);
    }

    #[test]
    fn chat_content_records_reasoning_parts_as_reasoning() {
        let body = json!({"messages": [{
            "role": "assistant",
            "content": [
                {"type": "thinking", "signature": "sig", "thinking": [{"type": "text", "text": "mistral"}]},
                {"type": "thinking", "thinking": "anthropic"},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "databricks", "signature": "sig"}]},
                {"type": "text", "text": "answer"}
            ]
        }]});
        let c = structured_content(PromptWire::OpenAiChat, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(
            input[0]["parts"],
            json!([
                {"type": "reasoning", "content": "mistral"},
                {"type": "reasoning", "content": "anthropic"},
                {"type": "reasoning", "content": "databricks"},
                {"type": "text", "content": "answer"}
            ])
        );
    }

    /// Tools declared in an `additional_tools` input item are tool
    /// definitions, read the same way as the top-level ones and listed
    /// after them; the item itself is not a turn of the conversation.
    #[test]
    fn responses_additional_tools_are_tool_definitions_not_messages() {
        let namespace = json!({"type": "namespace", "name": "functions", "description": "Tools.",
            "tools": [{"type": "custom", "name": "exec"}]});
        let body = json!({
            "input": [
                {"type": "additional_tools", "role": "developer", "id": "at_1", "tools": [namespace]},
                {"role": "user", "content": "hi"}
            ],
            "tools": [{"type": "function", "name": "w"}]
        });
        let c = structured_content(PromptWire::OpenAiResponses, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(
            input,
            json!([{"role": "user", "parts": [{"type": "text", "content": "hi"}]}])
        );
        let top_level_only = structured_content(
            PromptWire::OpenAiResponses,
            &json!({"input": "hi", "tools": [{"type": "function", "name": "w"}, namespace]})
                .to_string(),
            "",
            None,
            "",
        );
        assert_eq!(c.tool_definitions, top_level_only.tool_definitions);
        let tools: Value = serde_json::from_str(c.tool_definitions.as_deref().unwrap()).unwrap();
        assert_eq!(tools[1]["name"], "functions");
    }

    /// A tool declared again in a later `additional_tools` item replaces
    /// the earlier declaration.
    #[test]
    fn responses_redeclared_tool_is_one_definition_with_the_later_schema() {
        let body = json!({"input": [
            {"type": "additional_tools", "tools": [{"type": "function", "name": "w", "description": "old"}]},
            {"role": "user", "content": "hi"},
            {"type": "additional_tools", "tools": [{"type": "function", "name": "w", "description": "new"}]}
        ]});
        let c = structured_content(PromptWire::OpenAiResponses, &body.to_string(), "", None, "");
        assert_eq!(
            c.tool_definitions.as_deref(),
            Some(r#"[{"description":"new","name":"w","type":"function"}]"#)
        );
    }

    /// A client tool search in the history is a tool call and its
    /// response, and the tool definitions are what the model was offered:
    /// the search, then the tools it loaded.
    #[test]
    fn responses_client_tool_search_is_a_tool_call_and_loads_tool_definitions() {
        let body = json!({
            "tools": [{"type": "tool_search", "execution": "client", "description": "find"}],
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "tool_search_call", "call_id": "ts_1", "execution": "client",
                 "arguments": {"query": "docs"}},
                {"type": "tool_search_output", "call_id": "ts_1", "execution": "client",
                 "status": "completed", "tools": [{"type": "namespace", "name": "mcp__docs",
                    "tools": [{"type": "function", "name": "read", "defer_loading": true}]}]},
            ]
        });
        let c = structured_content(PromptWire::OpenAiResponses, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(input[1]["role"], "assistant");
        assert_eq!(
            input[1]["parts"][0],
            json!({"type": "tool_call", "id": "ts_1", "name": "tool_search", "arguments": {"query": "docs"}})
        );
        assert_eq!(input[2]["role"], "tool");
        assert_eq!(input[2]["parts"][0]["type"], "tool_call_response");
        assert_eq!(input[2]["parts"][0]["id"], "ts_1");
        let tools: Value = serde_json::from_str(c.tool_definitions.as_deref().unwrap()).unwrap();
        assert_eq!(tools[0]["name"], "tool_search");
        assert_eq!(tools[0]["type"], "tool_search");
        assert_eq!(tools[1]["name"], "mcp__docs");
    }

    #[test]
    fn responses_content_maps_instructions_and_function_items() {
        let body = json!({
            "instructions": "be kind",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
                {"type": "function_call", "call_id": "c1", "name": "w", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "sunny"}
            ],
            "tools": [{"type": "function", "name": "w"}, {"type": "web_search"}]
        });
        let c = structured_content(PromptWire::OpenAiResponses, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(input[0]["parts"][0]["content"], "weather?");
        assert_eq!(input[1]["parts"][0]["type"], "tool_call");
        assert_eq!(input[2]["role"], "tool");
        assert_eq!(
            c.system_instructions.as_deref(),
            Some(r#"[{"content":"be kind","type":"text"}]"#)
        );
        // A tool with no name cannot be a valid definition; it is left out.
        assert_eq!(
            c.tool_definitions.as_deref(),
            Some(r#"[{"name":"w","type":"function"}]"#)
        );
    }

    /// A replayed custom tool call exports as the answer that made it did:
    /// its input text, parsed when it is JSON.
    #[test]
    fn responses_custom_tool_items_are_a_tool_call_and_its_response() {
        let parts = json!([{"type": "input_text", "text": "a.txt"}]);
        let body = json!({"input": [
            {"type": "custom_tool_call", "id": "ctc_1", "call_id": "c1", "name": "exec",
             "namespace": "functions", "input": "ls -la"},
            {"type": "custom_tool_call_output", "call_id": "c1", "output": parts},
            {"type": "custom_tool_call", "call_id": "c2", "name": "exec", "input": "{\"cmd\":\"ls\"}"},
            {"type": "custom_tool_call_output", "id": "ctco_1", "output": "no id"},
        ]});
        let c = structured_content(PromptWire::OpenAiResponses, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(
            input,
            json!([
                {"role": "assistant", "parts": [
                    {"type": "tool_call", "id": "c1", "name": "exec", "arguments": "ls -la"}]},
                {"role": "tool", "parts": [
                    {"type": "tool_call_response", "id": "c1", "response": parts}]},
                {"role": "assistant", "parts": [
                    {"type": "tool_call", "id": "c2", "name": "exec", "arguments": {"cmd": "ls"}}]},
                {"role": "tool", "parts": [
                    {"type": "tool_call_response", "response": "no id"}]},
            ])
        );
    }

    #[test]
    fn responses_patch_result_keeps_its_status() {
        let body = json!({"input": [
            {"type": "apply_patch_call_output", "call_id": "c1", "status": "failed", "output": "no such file"},
            {"type": "apply_patch_call_output", "call_id": "c2", "status": "failed"},
        ]});
        let c = structured_content(PromptWire::OpenAiResponses, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(
            input,
            json!([
                {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c1",
                    "response": {"status": "failed", "output": "no such file"}}]},
                {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c2",
                    "response": {"status": "failed"}}]},
            ])
        );
    }

    #[test]
    fn chat_custom_tool_call_and_definition_are_exported() {
        let body = json!({
            "tools": [{"type": "custom", "custom": {"name": "exec", "description": "Run a command"}}],
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "custom", "custom": {"name": "exec", "input": "ls -la"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
            ]
        });
        let c = structured_content(PromptWire::OpenAiChat, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(
            input[0]["parts"],
            json!([{"type": "tool_call", "id": "c1", "name": "exec", "arguments": "ls -la"}])
        );
        assert_eq!(input[1]["parts"][0]["response"], "a.txt");
        assert_eq!(
            c.tool_definitions.as_deref(),
            Some(r#"[{"description":"Run a command","name":"exec","type":"custom"}]"#)
        );
    }

    #[test]
    fn chat_legacy_calls_and_refusals_are_exported() {
        let body = json!({
            "functions": [{"name": "f", "description": "d", "parameters": {"type": "object"}}],
            "messages": [
                {"role": "assistant", "content": null,
                    "function_call": {"name": "f", "arguments": "{\"a\":1}"}},
                {"role": "function", "name": "f", "content": "42"},
                {"role": "assistant", "content": null, "refusal": "no"},
            ]
        });
        let c = structured_content(PromptWire::OpenAiChat, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(
            input,
            json!([
                {"role": "assistant", "parts": [
                    {"type": "tool_call", "name": "f", "arguments": {"a": 1}}]},
                {"role": "function", "name": "f", "parts": [
                    {"type": "tool_call_response", "response": "42"}]},
                {"role": "assistant", "parts": [{"type": "refusal", "refusal": "no"}]},
            ])
        );
        let tools: Value = serde_json::from_str(c.tool_definitions.as_deref().unwrap()).unwrap();
        assert_eq!(
            tools,
            json!([{"type": "function", "name": "f", "description": "d",
                "parameters": {"type": "object"}}])
        );
    }

    #[test]
    fn responses_namespace_members_approvals_and_reasoning_are_exported() {
        let approval = json!({"type": "mcp_approval_response", "approval_request_id": "a",
            "approve": true});
        let body = json!({
            "tools": [{"type": "namespace", "name": "crm", "description": "CRM", "tools": [
                {"type": "function", "name": "find", "parameters": {"type": "object"}}]}],
            "input": [
                {"type": "reasoning", "id": "rs", "encrypted_content": "ENC",
                    "summary": [{"type": "summary_text", "text": "think"}]},
                approval,
            ],
        });
        let c = structured_content(PromptWire::OpenAiResponses, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(
            input,
            json!([
                {"role": "assistant", "parts": [{"type": "reasoning", "content": "think"}]},
                {"role": "user", "parts": [approval]},
            ])
        );
        let tools: Value = serde_json::from_str(c.tool_definitions.as_deref().unwrap()).unwrap();
        assert_eq!(
            tools,
            json!([{"type": "namespace", "name": "crm", "description": "CRM", "tools": [
                {"type": "function", "name": "find", "parameters": {"type": "object"}}]}])
        );
    }

    /// Content the messages have no place for leaves the request as sent.
    #[test]
    fn content_outside_the_messages_is_not_dropped_silently() {
        let user = json!([{"role": "user", "content": "hi"}]);
        for (wire, mut body, key, value) in [
            (
                PromptWire::OpenAiCompletions,
                json!({"prompt": "def f("}),
                "suffix",
                json!("return x"),
            ),
            (
                PromptWire::OpenAiChat,
                json!({"messages": user}),
                "prediction",
                json!({"type": "content", "content": "x"}),
            ),
            (
                PromptWire::OpenAiResponses,
                json!({"input": user}),
                "prompt",
                json!({"id": "pmpt_1", "variables": {"city": "Oslo"}}),
            ),
        ] {
            let structured = |body: &Value| {
                structured_content(wire, &body.to_string(), "", None, "").input_messages
            };
            assert!(structured(&body).is_some());
            body[key] = value;
            assert_eq!(structured(&body), None, "{key}");
        }
    }

    /// One call or content part the converter cannot read is exported as far
    /// as it is known, and the rest of the request with it.
    #[test]
    fn one_unreadable_element_does_not_discard_the_conversation() {
        let export = |wire, body: Value| -> Value {
            let c = structured_content(wire, &body.to_string(), "", None, "");
            serde_json::from_str(c.input_messages.as_deref().expect("structured input")).unwrap()
        };
        let unknown_call = json!({"id": "c2", "type": "later_kind", "later_kind": {"x": 1}});
        let bad_image = json!({"type": "image_url"});
        let chat = export(
            PromptWire::OpenAiChat,
            json!({"messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}, bad_image]},
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"arguments": "{}"}},
                    unknown_call,
                    {"id": "c3"},
                ]},
            ]}),
        );
        assert_eq!(
            chat,
            json!([
                {"role": "user", "parts": [{"type": "text", "content": "hi"}, bad_image]},
                {"role": "assistant", "parts": [
                    {"type": "tool_call", "id": "c1", "name": "", "arguments": {}},
                    unknown_call,
                    {"type": "tool_call", "id": "c3", "name": "", "arguments": null},
                ]},
            ])
        );
        let bad_document = json!({"type": "document", "source": {"type": "base64"}});
        let messages = export(
            PromptWire::AnthropicMessages,
            json!({"messages": [{"role": "assistant", "content": [
                {"type": "text", "text": "hi"}, bad_document, {"type": "tool_use", "id": "t1", "input": {}},
            ]}]}),
        );
        assert_eq!(
            messages[0]["parts"],
            json!([
                {"type": "text", "content": "hi"},
                bad_document,
                {"type": "tool_call", "id": "t1", "name": "", "arguments": {}},
            ])
        );
        let responses = export(
            PromptWire::OpenAiResponses,
            json!({"input": [
                {"role": "user", "content": "hi"},
                {"type": "function_call", "call_id": "c1", "arguments": "{}"},
            ]}),
        );
        assert_eq!(
            responses,
            json!([
                {"role": "user", "parts": [{"type": "text", "content": "hi"}]},
                {"role": "assistant", "parts": [
                    {"type": "tool_call", "id": "c1", "name": "", "arguments": {}}]},
            ])
        );
    }

    /// The other results a caller sends back are tool turns too. An item the
    /// provider may have produced itself stays whole, in an assistant turn.
    #[test]
    fn responses_caller_run_tool_results_are_tool_responses() {
        let screenshot = json!({"type": "computer_screenshot", "file_id": "file_1"});
        for (item, response) in [
            (
                json!({"type": "computer_call_output", "call_id": "c", "output": screenshot}),
                screenshot.clone(),
            ),
            (
                json!({"type": "local_shell_call_output", "call_id": "c", "output": "{}"}),
                json!("{}"),
            ),
            (
                json!({"type": "local_shell_call_output", "id": "c", "output": "{}"}),
                json!("{}"),
            ),
            (
                json!({"type": "video_read_call_output", "call_id": "c", "execution": "client",
                    "status": "completed", "output": "unreadable"}),
                json!("unreadable"),
            ),
            (
                json!({"type": "video_metadata_call_output", "call_id": "c",
                    "execution": "client", "output": "unreadable"}),
                json!("unreadable"),
            ),
        ] {
            let body = json!({"input": [item]});
            let c =
                structured_content(PromptWire::OpenAiResponses, &body.to_string(), "", None, "");
            let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
            assert_eq!(
                input,
                json!([{"role": "tool", "parts": [
                    {"type": "tool_call_response", "id": "c", "response": response}]}]),
                "{item}"
            );
        }
        for item in [
            json!({"type": "video_read_call_output", "call_id": "c", "execution": "server",
                "status": "completed", "output": "unreadable"}),
            json!({"type": "shell_call_output", "call_id": "c", "output": []}),
            json!({"type": "mcp_call", "id": "m", "name": "t", "server_label": "s",
                "arguments": "{}", "output": "x"}),
        ] {
            let body = json!({"input": [item]});
            let c =
                structured_content(PromptWire::OpenAiResponses, &body.to_string(), "", None, "");
            let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
            assert_eq!(input, json!([{"role": "assistant", "parts": [item]}]));
        }
    }

    #[test]
    fn query_credentials_are_redacted_and_the_rest_kept_verbatim() {
        assert_eq!(
            redact_query("key=AIza123&alt=sse&Signature=abc&signature=x&X-Goog-Signature=s&API_KEY=k&%6Bey=z&q=a%20b"),
            "key=REDACTED&alt=sse&Signature=REDACTED&signature=x&X-Goog-Signature=REDACTED&API_KEY=REDACTED&%6Bey=REDACTED&q=a%20b"
        );
        assert_eq!(redact_query("flag&tenant=ops"), "flag&tenant=ops");
        let facts =
            HttpServerFacts::new("GET", "/x", None, None).with_query(Some("access_token=t"));
        assert_eq!(facts.query.as_deref(), Some("access_token=REDACTED"));
        assert_eq!(
            HttpServerFacts::new("GET", "/x", None, None)
                .with_query(Some(""))
                .query,
            None
        );
    }

    #[test]
    fn server_facts_follow_the_http_naming_rules() {
        let known =
            HttpServerFacts::new("POST", "/v1/messages", Some("/v1/messages"), Some("http"));
        assert_eq!(known.span_name(), "POST /v1/messages");
        let unrouted = HttpServerFacts::new("GET", "/passthrough/x/y", None, None);
        assert_eq!(unrouted.span_name(), "GET");
        let odd = HttpServerFacts::new("BREW", "/", None, None);
        assert_eq!(odd.method, "_OTHER");
        assert_eq!(odd.method_original.as_deref(), Some("BREW"));
        assert_eq!(odd.span_name(), "HTTP");
    }

    #[test]
    fn a_thread_keeps_a_bounded_number_of_parsed_base_urls() {
        for _ in 0..2 {
            for i in 0..=KEPT_SERVERS {
                for _ in 0..2 {
                    let url = format!("http://h{i}:81/v1");
                    let f = UpstreamFacts::default().with_base_url(&url);
                    assert_eq!(f.server_address, format!("h{i}"));
                    assert_eq!(f.server_port, Some(81));
                    let f = UpstreamFacts::default().with_base_url("not a url");
                    assert_eq!((f.server_address.as_str(), f.server_port), ("", None));
                    PARSED.with_borrow(|parsed| assert!(parsed.len() <= KEPT_SERVERS));
                }
            }
        }
    }

    #[test]
    fn upstream_address_comes_from_the_base_url() {
        let f = UpstreamFacts::default().with_base_url("https://api.example.com/v1");
        assert_eq!(f.server_address, "api.example.com");
        assert_eq!(f.server_port, Some(443));
        let f = UpstreamFacts::default().with_base_url("http://[::1]:8080");
        assert_eq!(f.server_address, "::1");
        assert_eq!(f.server_port, Some(8080));
        let f = UpstreamFacts::default().with_base_url("not a url");
        assert_eq!(f.server_address, "");
        assert_eq!(f.server_port, None);
    }

    #[test]
    fn anthropic_content_maps_system_tools_and_tool_blocks() {
        let body = json!({
            "system": "be brief",
            "tools": [{"name": "get_weather", "input_schema": {}}],
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Paris"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "rainy"}
                ]}
            ]
        });
        let c = structured_content(
            PromptWire::AnthropicMessages,
            &body.to_string(),
            "It rains.",
            None,
            "end_turn",
        );
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(input[1]["parts"][0]["type"], "tool_call");
        assert_eq!(input[1]["parts"][0]["arguments"]["city"], "Paris");
        assert_eq!(input[2]["parts"][0]["type"], "tool_call_response");
        assert_eq!(
            c.system_instructions.as_deref(),
            Some(r#"[{"content":"be brief","type":"text"}]"#)
        );
        assert_eq!(
            c.tool_definitions.as_deref(),
            Some(r#"[{"name":"get_weather","parameters":{},"type":"function"}]"#)
        );
        let output: Value = serde_json::from_str(c.output_messages.as_deref().unwrap()).unwrap();
        assert_eq!(output[0]["finish_reason"], "stop");
    }

    #[test]
    fn unparseable_prompt_or_missing_finish_reason_yields_nothing() {
        let c = structured_content(PromptWire::OpenAiChat, "{\"messages\": [", "x", None, "");
        assert_eq!(c, StructuredContent::default());
    }

    #[test]
    fn openai_chat_tool_call_arguments_are_deserialized() {
        let body = json!({"messages": [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]}
        ]});
        let c = structured_content(PromptWire::OpenAiChat, &body.to_string(), "", None, "");
        let input: Value = serde_json::from_str(c.input_messages.as_deref().unwrap()).unwrap();
        assert_eq!(input[0]["role"], "system");
        assert_eq!(input[1]["parts"][0]["arguments"]["a"], 1);
        assert_eq!(input[2]["role"], "tool");
        assert_eq!(input[3]["parts"][1]["type"], "blob");
        assert_eq!(input[3]["parts"][1]["mime_type"], "image/png");
        assert!(c.output_messages.is_none());
    }
}
