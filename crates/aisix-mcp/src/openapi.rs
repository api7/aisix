//! OpenAPI-backed MCP bridge (`type: openapi`).
//!
//! Instead of tunnelling to a real upstream MCP server, this bridge generates
//! the tool surface itself from a registered OpenAPI 3.x document and executes
//! `tools/call` as plain HTTP requests against the API's base URL. Each
//! `paths` operation becomes one tool; the gateway-held credential is injected
//! on every outbound request and is never visible to the calling agent.
//!
//! The generation rules follow LiteLLM's `openapi_to_mcp_generator` so tool
//! names and argument shapes stay familiar across gateways: the tool name is
//! the sanitized `operationId` (fallback `<method>_<path>`), path/query
//! parameters become top-level schema properties, and a JSON request body
//! becomes a single `body` property. Two deliberate improvements over the
//! baseline: local `$ref`s are resolved (bounded) so referenced schemas keep
//! their shape, and a non-2xx response is flagged `is_error` so the agent can
//! react to a failed call.
//!
//! The spec is read from the resource snapshot (shared, never re-fetched at
//! runtime): the control plane validates and materializes it at write time, so
//! the tool set only changes when the resource does. The generation itself is
//! [`aisix_core::mcp_openapi`], shared with the resource loaders, which reject
//! a document it yields no tools from.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use aisix_core::mcp_openapi::{generate, GeneratedTool, ParamStyle};
use aisix_core::snapshot::ResourceTable;
use aisix_core::{McpAuthType, McpServer, ResourceEntry};
use async_trait::async_trait;
use percent_encoding::{utf8_percent_encode, AsciiSet, CONTROLS};
use serde_json::{json, Map, Value};

use crate::bridge::{
    McpBridge, McpTool, McpToolResult, OAuthClientConfig, MAX_UPSTREAM_MESSAGE_BYTES,
};
use crate::error::{McpError, ToolCallFailure};

/// Header the API key is sent under for `auth_type: api_key` when the
/// resource sets no `api_key_header`.
pub const DEFAULT_API_KEY_HEADER: &str = "x-api-key";

/// Everything except RFC 3986 unreserved characters is percent-encoded when a
/// path parameter value is substituted into the URL template.
const PATH_SEGMENT_ENCODE: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'#')
    .add(b'%')
    .add(b'/')
    .add(b'<')
    .add(b'>')
    .add(b'?')
    .add(b'`')
    .add(b'{')
    .add(b'}')
    .add(b'\\')
    .add(b'^')
    .add(b'|')
    .add(b'&')
    .add(b'+')
    .add(b',')
    .add(b':')
    .add(b';')
    .add(b'=')
    .add(b'@')
    .add(b'[')
    .add(b']')
    .add(b'!')
    .add(b'$')
    .add(b'\'')
    .add(b'(')
    .add(b')')
    .add(b'*');

/// Shared HTTP client for generated tool calls: the process-wide upstream
/// connection settings, no redirect following (a redirect could re-send the
/// gateway-held credential to a host the operator never configured).
fn http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        aisix_gateway::client_builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("failed to build openapi tool HTTP client")
    })
}

/// [`McpBridge`] over an OpenAPI-backed `mcp_server` resource. Holds the
/// snapshot entry (`Arc`, shared with the snapshot) so the spec is never
/// deep-cloned per request.
pub struct OpenApiBridge {
    entry: Arc<ResourceEntry<McpServer>>,
    timeout: Duration,
    /// Inbound client headers this server's `forward_client_headers`
    /// admits, resolved per request against the calling agent's own
    /// request and delivered to the REST API behind these tools.
    forwarded_client_headers: Vec<(reqwest::header::HeaderName, reqwest::header::HeaderValue)>,
    /// The calling agent's own credentials, read by `oauth_delegate` and
    /// `oauth2_token_exchange`.
    caller: crate::bridge::CallerCredentials,
}

impl OpenApiBridge {
    pub fn new(entry: Arc<ResourceEntry<McpServer>>) -> Self {
        let timeout = entry
            .value
            .timeout_ms
            .map(Duration::from_millis)
            .unwrap_or(crate::bridge::DEFAULT_UPSTREAM_TIMEOUT);
        Self {
            entry,
            timeout,
            forwarded_client_headers: Vec::new(),
            caller: crate::bridge::CallerCredentials::default(),
        }
    }

    /// Deliver the calling agent's own credentials for the auth types that
    /// act for the caller.
    pub fn with_caller_credentials(mut self, caller: crate::bridge::CallerCredentials) -> Self {
        self.caller = caller;
        self
    }

    fn token_exchange(&self) -> crate::token_exchange::TokenExchangeAuth {
        crate::token_exchange::TokenExchangeAuth {
            config: crate::bridge::token_exchange_config(self.server()),
            subject: self
                .caller
                .subject_token
                .clone()
                .map(crate::token_exchange::SubjectToken),
        }
    }

    /// Deliver the client headers this server forwards, as already
    /// resolved against the inbound request.
    pub fn with_forwarded_client_headers(
        mut self,
        forwarded: Vec<(reqwest::header::HeaderName, reqwest::header::HeaderValue)>,
    ) -> Self {
        self.forwarded_client_headers = forwarded;
        self
    }

    fn server(&self) -> &McpServer {
        &self.entry.value
    }

    /// This server's tool set, generated once per row version.
    ///
    /// The aggregating `/mcp` endpoint builds a bridge per enabled server
    /// per request, and both `tools/list` and `tools/call` ask for the
    /// tools — so without this every call walked every registered
    /// server's whole OpenAPI document, resolving `$ref`s and building a
    /// JSON Schema per operation (AISIX-Cloud#1542).
    fn tools(&self) -> Result<Arc<Vec<GeneratedTool>>, McpError> {
        let spec = self.server().spec.as_ref().ok_or_else(|| {
            McpError::Request("openapi server has no spec configured".to_string())
        })?;
        // Row identity is the snapshot's `Arc`: a copy-on-write publish
        // shares rows it did not change, so the same allocation means the
        // same spec. The cache keeps its own `Arc`, so the address cannot
        // be recycled underneath it.
        if let Some(hit) = lookup_tools(&self.entry) {
            return Ok(hit);
        }
        // Generated with the lock RELEASED. One lock serves every
        // registered server, so holding it across the spec walk would
        // make one server's miss block every other server's hit — and a
        // write that replaces one row makes the aggregating endpoint's
        // concurrent requests all miss at once. The cost is that a race
        // may generate the same tool set twice; the second insert simply
        // replaces the first, and both are equal.
        let tools = Arc::new(generate_tools(spec)?);
        let mut cache = tool_cache();
        cache.by_id.insert(
            self.entry.id.clone(),
            CachedTools {
                row: Arc::clone(&self.entry),
                tools: Arc::clone(&tools),
            },
        );
        Ok(tools)
    }

    /// Inject the gateway-held credential for this server. For `oauth2` this
    /// mints (or reuses) an access token via the shared token cache.
    async fn apply_auth(
        &self,
        request: reqwest::RequestBuilder,
        deadline: tokio::time::Instant,
    ) -> Result<reqwest::RequestBuilder, McpError> {
        let server = self.server();
        // A credential the gateway holds is not sent beside one of the
        // caller's, whichever slot either is in, nor in a slot a forwarded
        // header names: `RequestBuilder::header` appends, and two credentials
        // on the wire would let the REST API pick between them.
        //
        // The claimed set is read before anything fills a slot, so
        // suppressing the server credential and delivering the forwarded
        // value cannot disagree.
        let forwarded = &self.forwarded_client_headers;
        let claims = |name: &str| forwarded.iter().any(|(n, _)| n.as_str() == name);
        let replaced = aisix_core::brings_api_credential(forwarded);
        let api_key_header = server
            .api_key_header
            .as_deref()
            .filter(|h| !h.is_empty())
            .unwrap_or(DEFAULT_API_KEY_HEADER);
        let request = match server.auth_type {
            McpAuthType::None => request,
            McpAuthType::Bearer | McpAuthType::ApiKey | McpAuthType::OAuth2 if replaced => request,
            McpAuthType::Bearer
            | McpAuthType::ApiKey
            | McpAuthType::OAuth2
            | McpAuthType::OAuth2TokenExchange
                if server.unresolved_secret.is_some() =>
            {
                return Err(McpError::credential_failure(
                    crate::bridge::unresolved_secret(server),
                ));
            }
            McpAuthType::Bearer => request.bearer_auth(server.secret.as_deref().unwrap_or("")),
            McpAuthType::ApiKey if claims(api_key_header.to_ascii_lowercase().as_str()) => request,
            McpAuthType::ApiKey => {
                request.header(api_key_header, server.secret.as_deref().unwrap_or(""))
            }
            McpAuthType::OAuth2 => {
                let token =
                    crate::oauth::token(&OAuthClientConfig::from_mcp_server(server), deadline)
                        .await?;
                request.bearer_auth(token)
            }
            McpAuthType::OauthDelegate if claims("authorization") => request,
            McpAuthType::OauthDelegate => match &self.caller.delegated_authorization {
                Some(value) => {
                    let mut value = value.clone();
                    value.set_sensitive(true);
                    request.header(reqwest::header::AUTHORIZATION, value)
                }
                None => request,
            },
            McpAuthType::OAuth2TokenExchange if claims("authorization") => request,
            McpAuthType::OAuth2TokenExchange => {
                request.bearer_auth(self.token_exchange().token(deadline).await?)
            }
            // `type: mcp` only; a row combining it with `type: openapi` fails
            // both schemas and never gets here.
            McpAuthType::OAuth2AuthorizationCode => request,
        };
        Ok(forwarded.iter().fold(request, |req, (name, value)| {
            req.header(name.clone(), value.clone())
        }))
    }

    /// Run one tool call. Every step that waits on the network is bounded
    /// by `deadline` on its own, rather than the call as a whole, so a token
    /// exchange that runs out of it is reported as the identity provider
    /// being unavailable.
    async fn execute(
        &self,
        tool: &GeneratedTool,
        arguments: Value,
        deadline: tokio::time::Instant,
    ) -> Result<McpToolResult, McpError> {
        let mut args = match arguments {
            Value::Object(map) => map,
            Value::Null => Map::new(),
            _ => {
                return Err(McpError::Request(
                    "tool arguments must be a JSON object or null".to_string(),
                ))
            }
        };

        // An argument-shaped failure is a tool-level error result, not a
        // protocol error: the agent sees the message and can correct the
        // call, mirroring how a non-2xx response is surfaced.
        let server = self.server();
        let url = match build_url(&server.url, tool, &args) {
            Ok(url) => url,
            Err(message) => {
                crate::gateway::note_tool_failure(ToolCallFailure::InvalidRequest(message.clone()));
                return Ok(tool_error(message));
            }
        };
        let method = reqwest::Method::from_bytes(tool.method.to_uppercase().as_bytes())
            .map_err(|_| McpError::Request(format!("unsupported HTTP method {}", tool.method)))?;

        let query = build_query_pairs(tool, &args);
        // As bytes, once for both attempts: the parsed arguments are many times
        // larger and are not kept while the API answers.
        let body = tool
            .body_type
            .is_some()
            .then(|| coerce_body(args.shift_remove("body")))
            .flatten()
            .map(|body| bytes::Bytes::from(body.to_string()));
        drop(args);
        // A minted or exchanged token the REST API rejects is dropped and
        // obtained afresh, once, as `bridge.rs` does for an MCP server.
        let forwarded = &self.forwarded_client_headers;
        let renewable = match server.auth_type {
            McpAuthType::OAuth2 => !aisix_core::brings_api_credential(forwarded),
            McpAuthType::OAuth2TokenExchange => {
                !forwarded.iter().any(|(name, _)| name == "authorization")
            }
            _ => false,
        };
        let attempts = if renewable { 2 } else { 1 };
        let mut attempt = 0;
        let response = loop {
            attempt += 1;
            let request = http_client().request(method.clone(), url.clone());
            let mut request = self.apply_auth(request, deadline).await?;
            if !query.is_empty() {
                request = request.query(&query);
            }
            if let Some(body) = &body {
                request = request.body(body.clone());
            }

            // The error text is logged server-side by the gateway and never
            // returned to the agent; sanitizing bounds it and strips
            // log-injection vectors. The URL stays out: it carries the tool's
            // arguments, and a long one would push the cause past the bound.
            let mut request = request
                .build()
                .map_err(|e| transport_error("upstream OpenAPI request", e))?;
            if body.is_some() {
                let declared = tool.body_type.as_deref().unwrap_or_default();
                let media_type = http::HeaderValue::from_str(declared)
                    .unwrap_or(http::HeaderValue::from_static("application/json"));
                request
                    .headers_mut()
                    .entry(http::header::CONTENT_TYPE)
                    .or_insert(media_type);
            }
            let response = tokio::time::timeout_at(deadline, async {
                crate::gateway::note_tool_dispatch();
                http_client().execute(request).await
            })
            .await
            .map_err(|_| openapi_timed_out("upstream OpenAPI request"))?
            .map_err(|e| transport_error("upstream OpenAPI request", e))?;
            if !renewable || response.status() != reqwest::StatusCode::UNAUTHORIZED {
                break response;
            }
            match server.auth_type {
                McpAuthType::OAuth2 => {
                    crate::oauth::invalidate(&OAuthClientConfig::from_mcp_server(server))
                }
                McpAuthType::OAuth2TokenExchange => self.token_exchange().invalidate(),
                _ => {}
            }
            if attempt >= attempts {
                break response;
            }
        };

        let status = response.status();
        let body = tokio::time::timeout_at(
            deadline,
            read_text_within(response, MAX_UPSTREAM_MESSAGE_BYTES),
        )
        .await
        .map_err(|_| openapi_timed_out("reading the upstream OpenAPI response"))?
        .map_err(|e| transport_error("reading the upstream OpenAPI response", e))?;
        let Some(body) = body else {
            let message = format!(
                "the upstream response is larger than the {MAX_UPSTREAM_MESSAGE_BYTES} bytes \
                 the gateway accepts"
            );
            crate::gateway::note_tool_failure(ToolCallFailure::Undecodable(message.clone()));
            return Ok(McpToolResult {
                upstream_status: (!status.is_success()).then_some(status.as_u16()),
                ..tool_error(message)
            });
        };

        if status.is_success() {
            Ok(McpToolResult {
                content: json!([{ "type": "text", "text": body }]),
                structured_content: None,
                is_error: false,
                upstream_status: None,
            })
        } else {
            Ok(McpToolResult {
                upstream_status: Some(status.as_u16()),
                ..tool_error(format!("HTTP {}: {}", status.as_u16(), body))
            })
        }
    }
}

/// The response body as text, or `None` once it outgrows `limit` bytes. The
/// chunks are the decompressed body, and each is measured before it is kept.
async fn read_text_within(
    mut response: reqwest::Response,
    limit: usize,
) -> Result<Option<String>, reqwest::Error> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > limit - body.len() {
            return Ok(None);
        }
        body.extend_from_slice(&chunk);
    }
    Ok(Some(String::from_utf8_lossy(&body).into_owned()))
}

fn openapi_timed_out(phase: &str) -> McpError {
    McpError::reported(ToolCallFailure::Timeout(format!("{phase} timed out")))
}

fn transport_error(phase: &str, error: reqwest::Error) -> McpError {
    let failure = if error.is_timeout() {
        ToolCallFailure::Timeout(format!("{phase} timed out"))
    } else if error.is_builder() {
        ToolCallFailure::Transport("upstream OpenAPI request could not be built".to_string())
    } else {
        ToolCallFailure::transport(&format!("{phase} failed"), &error)
    };
    McpError::Upstream {
        failure,
        detail: format!(
            "upstream MCP request failed: {phase}: {}",
            crate::bridge::sanitize_error_message(&aisix_gateway::transport_error_message(
                &error.without_url()
            ))
        ),
    }
}

/// A tool-level error result (`isError: true` with a text message) — the
/// agent-visible failure shape for bad arguments and non-2xx responses.
fn tool_error(text: String) -> McpToolResult {
    McpToolResult {
        content: json!([{ "type": "text", "text": text }]),
        structured_content: None,
        is_error: true,
        upstream_status: None,
    }
}

/// Tool sets generated from `type: openapi` rows, keyed by the row's
/// etcd id and shared across every per-request bridge in the process.
static TOOL_CACHE: OnceLock<Mutex<ToolCache>> = OnceLock::new();

#[derive(Default)]
struct ToolCache {
    /// The `mcp_servers` table generation the map was last swept against.
    swept: Option<u64>,
    by_id: HashMap<String, CachedTools>,
}

struct CachedTools {
    row: Arc<ResourceEntry<McpServer>>,
    tools: Arc<Vec<GeneratedTool>>,
}

/// The cached tool set for `entry`, if this exact row version has one.
/// Holds the lock only long enough to read it.
fn lookup_tools(entry: &Arc<ResourceEntry<McpServer>>) -> Option<Arc<Vec<GeneratedTool>>> {
    let cache = tool_cache();
    let cached = cache.by_id.get(&entry.id)?;
    Arc::ptr_eq(&cached.row, entry).then(|| Arc::clone(&cached.tools))
}

fn tool_cache() -> std::sync::MutexGuard<'static, ToolCache> {
    TOOL_CACHE
        .get_or_init(|| Mutex::new(ToolCache::default()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Forget cached tool sets for servers the snapshot no longer carries.
///
/// Called where a snapshot is in hand — the bridge itself only ever sees
/// its own row. Cheap when nothing changed: a create/delete moves the
/// `mcp_servers` generation and nothing else does.
pub(crate) fn sweep_tool_cache(servers: &ResourceTable<McpServer>) {
    let generation = servers.generation();
    let mut cache = tool_cache();
    if cache.swept == Some(generation) {
        return;
    }
    cache.by_id.retain(|id, _| servers.get_by_id(id).is_some());
    cache.swept = Some(generation);
}

#[async_trait]
impl McpBridge for OpenApiBridge {
    async fn list_tools(&self) -> Result<Vec<McpTool>, McpError> {
        Ok(self
            .tools()?
            .iter()
            .map(|t| McpTool {
                name: t.name.clone(),
                description: Some(t.description.clone()),
                input_schema: Arc::clone(&t.input_schema),
                ..McpTool::default()
            })
            .collect())
    }

    async fn call_tool(&self, name: &str, arguments: Value) -> Result<McpToolResult, McpError> {
        let tools = self.tools()?;
        let tool = tools
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| McpError::Upstream {
                failure: ToolCallFailure::ToolNotFound,
                detail: format!("upstream MCP request failed: unknown tool '{name}'"),
            })?;
        self.execute(tool, arguments, tokio::time::Instant::now() + self.timeout)
            .await
    }

    async fn preflight_auth(&self) -> Result<(), McpError> {
        let claimed = self
            .forwarded_client_headers
            .iter()
            .any(|(name, _)| name == reqwest::header::AUTHORIZATION);
        if self.server().auth_type == McpAuthType::OAuth2TokenExchange && !claimed {
            self.token_exchange()
                .token(tokio::time::Instant::now() + self.timeout)
                .await?;
        }
        Ok(())
    }
}

/// Generate the tool set from an OpenAPI 3.x document — the same walk the
/// loaders judge a spec by ([`aisix_core::mcp_openapi::generate`]), so a
/// row that loaded always yields at least one tool here. Name collisions
/// after sanitization are disambiguated with `_2` / `_3` … suffixes and
/// every tool stays callable.
pub(crate) fn generate_tools(spec: &Value) -> Result<Vec<GeneratedTool>, McpError> {
    let generation = generate(spec).map_err(McpError::Request)?;
    if !generation.skipped.is_empty() {
        tracing::warn!(
            operations = %generation.skipped.join(", "),
            "openapi operations without an application/json request body are not served as tools"
        );
    }
    Ok(generation.tools)
}

/// Substitute path parameters into the template and join with the base URL.
///
/// Every `{param}` in the template must be supplied: OpenAPI path parameters
/// are required by definition, and leaving a literal `{param}` in the URL
/// (LiteLLM's behavior) produces a request that can only 404. Values are
/// checked against traversal (`/`, `\`, `.`, `..`) and percent-encoded; the
/// items of an array are joined with commas.
fn build_url(
    base_url: &str,
    tool: &GeneratedTool,
    args: &Map<String, Value>,
) -> Result<String, String> {
    let mut path = tool.path.clone();
    for param in &tool.path_params {
        let argument = param.argument.as_str();
        let safe = match param.value(args) {
            Some(Value::Array(items)) if !items.is_empty() => items
                .iter()
                .map(|item| path_value(item, argument))
                .collect::<Result<Vec<_>, _>>()?
                .join(","),
            value => path_value(value.unwrap_or(&Value::Null), argument)?,
        };
        path = path.replace(&format!("{{{}}}", param.name), &safe);
    }
    // Values are encoded, so a brace left here is the template's own.
    if let Some((_, rest)) = path.split_once('{') {
        let name = rest.split('}').next().unwrap_or(rest);
        return Err(format!(
            "the API document does not describe path parameter '{name}', so this tool cannot be called"
        ));
    }
    Ok(format!("{}{}", base_url.trim_end_matches('/'), path))
}

fn path_value(value: &Value, param: &str) -> Result<String, String> {
    let raw = match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => return Err(format!("missing required path parameter '{param}'")),
        _ => {
            return Err(format!(
                "path parameter '{param}' must be a string, number, or boolean, or a non-empty list of them"
            ))
        }
    };
    sanitize_path_value(&raw, param)
}

/// Reject path values that could change the request target (segment
/// separators, `.`/`..`), then percent-encode the rest.
fn sanitize_path_value(raw: &str, param: &str) -> Result<String, String> {
    if raw.is_empty() {
        return Err(format!("missing required path parameter '{param}'"));
    }
    if raw.contains('/') || raw.contains('\\') {
        return Err(format!(
            "path parameter '{param}' must not contain path separators"
        ));
    }
    if raw == "." || raw == ".." {
        return Err(format!("path parameter '{param}' cannot be '.' or '..'"));
    }
    Ok(utf8_percent_encode(raw, PATH_SEGMENT_ENCODE).to_string())
}

/// Build the query string pairs from the declared query parameters present in
/// the arguments: scalars serialize plainly, arrays and objects as the
/// parameter's [`ParamStyle`] says.
fn build_query_pairs(tool: &GeneratedTool, args: &Map<String, Value>) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for param in &tool.query_params {
        let Some(value) = param.value(args) else {
            continue;
        };
        let name = &param.name;
        match (value, param.style) {
            (Value::Null, _) => {}
            (Value::Array(items), ParamStyle::Joined(separator)) => {
                if !items.is_empty() {
                    pairs.push((name.clone(), join(items.iter(), separator)));
                }
            }
            (Value::Array(items), _) => {
                for item in items {
                    pairs.push((name.clone(), scalar_to_string(item)));
                }
            }
            (Value::Object(fields), ParamStyle::Exploded) => {
                for (field, value) in fields {
                    pairs.push((field.clone(), scalar_to_string(value)));
                }
            }
            (Value::Object(fields), ParamStyle::DeepObject) => {
                for (field, value) in fields {
                    pairs.push((format!("{name}[{field}]"), scalar_to_string(value)));
                }
            }
            (Value::Object(fields), ParamStyle::Joined(separator)) => {
                let flat: Vec<Value> = fields
                    .iter()
                    .flat_map(|(field, value)| [json!(field), value.clone()])
                    .collect();
                pairs.push((name.clone(), join(flat.iter(), separator)));
            }
            (other, _) => pairs.push((name.clone(), scalar_to_string(other))),
        }
    }
    pairs
}

fn join<'a>(items: impl Iterator<Item = &'a Value>, separator: char) -> String {
    let items: Vec<String> = items.map(scalar_to_string).collect();
    items.join(&separator.to_string())
}

fn scalar_to_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Coerce the `body` argument into the JSON body to send, mirroring LiteLLM:
/// objects and arrays pass through; a string is parsed as JSON when possible
/// and wrapped as `{"data": <string>}` otherwise; other scalars wrap the same
/// way; null/absent means no body.
fn coerce_body(value: Option<Value>) -> Option<Value> {
    match value? {
        Value::Null => None,
        v @ (Value::Object(_) | Value::Array(_)) => Some(v),
        Value::String(s) => match serde_json::from_str::<Value>(&s) {
            Ok(parsed) => Some(parsed),
            Err(_) => Some(json!({ "data": s })),
        },
        scalar => Some(json!({ "data": scalar })),
    }
}

#[cfg(test)]
mod tests {
    use aisix_core::mcp_openapi::ToolParam;

    use super::*;

    fn plain(name: &str) -> ToolParam {
        ToolParam {
            name: name.into(),
            argument: name.into(),
            by_name: false,
            style: ParamStyle::Unstated,
        }
    }

    fn names(params: &[ToolParam]) -> Vec<&str> {
        params.iter().map(|p| p.name.as_str()).collect()
    }

    fn tool_names(spec: &Value) -> Vec<String> {
        generate_tools(spec)
            .unwrap()
            .into_iter()
            .map(|t| t.name)
            .collect()
    }

    fn find<'a>(tools: &'a [GeneratedTool], name: &str) -> &'a GeneratedTool {
        tools
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("tool {name} not generated"))
    }

    fn openapi_server(id: &str, path: &str) -> Arc<ResourceEntry<McpServer>> {
        let server: McpServer = serde_json::from_value(json!({
            "name": format!("srv-{id}"),
            "type": "openapi",
            "url": "http://127.0.0.1:1/",
            "spec": {
                "openapi": "3.0.0",
                "paths": { path: { "get": { "operationId": "listItems" } } }
            }
        }))
        .expect("test mcp_server");
        Arc::new(ResourceEntry::new(id, server, 1))
    }

    fn server_table(entries: &[Arc<ResourceEntry<McpServer>>]) -> ResourceTable<McpServer> {
        let table = ResourceTable::new();
        for e in entries {
            table.insert_arc(Arc::clone(e));
        }
        table
    }

    /// The aggregating `/mcp` endpoint builds a bridge per enabled server
    /// per REQUEST, and both `tools/list` and `tools/call` ask for the
    /// tool set — so regenerating it from the spec each time made one
    /// call cost a walk of every registered document (AISIX-Cloud#1542).
    // Uses ids of its own: `TOOL_CACHE` is process-wide, and
    // `sweep_tool_cache` with a table that does not carry a row evicts it.
    // A second test in THIS crate's lib-test binary that reaches the cache
    // (anything going through `McpGateway::from_snapshot*`) would have to
    // coordinate with this one; today there is none.
    #[test]
    fn tool_generation_is_cached_per_row_and_evicted_with_it() {
        let row = openapi_server("cache-row-1", "/items");
        let table = server_table(&[Arc::clone(&row)]);
        sweep_tool_cache(&table);

        // Two bridges, as two requests would build them.
        let first = OpenApiBridge::new(Arc::clone(&row)).tools().unwrap();
        let second = OpenApiBridge::new(Arc::clone(&row)).tools().unwrap();
        assert!(Arc::ptr_eq(&first, &second), "the tool set was regenerated");
        assert_eq!(first[0].name, "listitems");

        // A rewritten row is a different `Arc`: regenerate.
        let rewritten = openapi_server("cache-row-1", "/things");
        let after_write = OpenApiBridge::new(Arc::clone(&rewritten)).tools().unwrap();
        assert!(!Arc::ptr_eq(&first, &after_write));
        assert_eq!(after_write[0].path, "/things");

        // Deleting the row evicts it, so the map cannot grow under
        // create/delete churn.
        sweep_tool_cache(&server_table(&[]));
        let after_delete = OpenApiBridge::new(Arc::clone(&rewritten)).tools().unwrap();
        assert!(
            !Arc::ptr_eq(&after_write, &after_delete),
            "the deleted row was still cached",
        );
    }

    #[test]
    fn generates_tools_with_fallback_names_and_descriptions() {
        let spec = json!({
            "openapi": "3.0.0",
            "paths": {
                "/items": {
                    "get": { "operationId": "listItems", "summary": "List items" },
                    // No operationId: name falls back to `<method>_<path>`.
                    "post": {}
                }
            }
        });
        let tools = generate_tools(&spec).unwrap();
        let names = tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>();
        assert!(names.contains(&"listitems"), "{names:?}");
        assert!(names.contains(&"post__items"), "{names:?}");
        assert_eq!(find(&tools, "listitems").description, "List items");
        assert_eq!(find(&tools, "post__items").description, "POST /items");
    }

    #[test]
    fn disambiguates_sanitized_name_collisions() {
        let spec = json!({
            "paths": {
                "/a": { "get": { "operationId": "foo/list" } },
                "/b": { "get": { "operationId": "foo.list" } }
            }
        });
        let mut names = tool_names(&spec);
        names.sort();
        assert_eq!(names, vec!["foo_list", "foo_list_2"]);
    }

    #[test]
    fn builds_schema_from_params_and_body() {
        let spec = json!({
            "paths": {
                "/items/{id}": {
                    // Path-level param applies to the operation.
                    "parameters": [
                        { "name": "id", "in": "path", "required": true,
                          "schema": { "type": "integer" } }
                    ],
                    "patch": {
                        "operationId": "updateItem",
                        "parameters": [
                            { "name": "dry_run", "in": "query",
                              "description": "Validate only",
                              "schema": { "type": "boolean" } },
                            // Header params are the gateway's, not the agent's.
                            { "name": "x-tenant", "in": "header",
                              "schema": { "type": "string" } }
                        ],
                        "requestBody": {
                            "required": true,
                            "description": "Fields to update",
                            "content": { "application/json": {
                                "schema": { "type": "object",
                                    "properties": { "note": { "type": "string" } },
                                    "required": ["note"] } } }
                        }
                    }
                }
            }
        });
        let tools = generate_tools(&spec).unwrap();
        let tool = find(&tools, "updateitem");
        assert_eq!(tool.method, "patch");
        assert_eq!(tool.path, "/items/{id}");
        assert_eq!(names(&tool.path_params), ["id"]);
        assert_eq!(names(&tool.query_params), ["dry_run"]);
        assert_eq!(tool.body_type.as_deref(), Some("application/json"));

        let schema = &tool.input_schema;
        let props = schema.get("properties").unwrap();
        assert_eq!(props["id"]["type"], "integer");
        assert_eq!(props["dry_run"]["type"], "boolean");
        assert_eq!(props["dry_run"]["description"], "Validate only");
        assert!(props.get("x-tenant").is_none(), "header params excluded");
        assert_eq!(props["body"]["type"], "object");
        assert_eq!(props["body"]["description"], "Fields to update");
        assert_eq!(props["body"]["properties"]["note"]["type"], "string");
        let required = schema.get("required").unwrap().as_array().unwrap();
        assert!(required.contains(&json!("id")));
        assert!(required.contains(&json!("body")));
        assert!(!required.contains(&json!("dry_run")));
    }

    #[test]
    fn operation_params_override_path_level_on_same_name() {
        let spec = json!({
            "paths": {
                "/x/{v}": {
                    "parameters": [
                        { "name": "v", "in": "path", "required": true,
                          "schema": { "type": "string" } }
                    ],
                    "get": {
                        "operationId": "getX",
                        "parameters": [
                            { "name": "v", "in": "path", "required": true,
                              "schema": { "type": "integer" } }
                        ]
                    }
                }
            }
        });
        let tools = generate_tools(&spec).unwrap();
        let tool = find(&tools, "getx");
        assert_eq!(tool.input_schema["properties"]["v"]["type"], "integer");
        assert_eq!(names(&tool.path_params), ["v"]);
    }

    #[test]
    fn resolves_component_refs_in_params_and_body() {
        let spec = json!({
            "components": {
                "parameters": {
                    "PerPage": { "name": "per_page", "in": "query",
                                 "schema": { "type": "integer" } }
                },
                "schemas": {
                    "Order": { "type": "object",
                        "properties": {
                            "sku": { "type": "string" },
                            "customer": { "$ref": "#/components/schemas/Customer" }
                        } },
                    "Customer": { "type": "object",
                        "properties": { "name": { "type": "string" } } }
                }
            },
            "paths": {
                "/orders": {
                    "post": {
                        "operationId": "createOrder",
                        "parameters": [ { "$ref": "#/components/parameters/PerPage" } ],
                        "requestBody": { "content": { "application/json": {
                            "schema": { "$ref": "#/components/schemas/Order" } } } }
                    }
                }
            }
        });
        let tools = generate_tools(&spec).unwrap();
        let tool = find(&tools, "createorder");
        assert_eq!(names(&tool.query_params), ["per_page"]);
        let body = &tool.input_schema["properties"]["body"];
        assert_eq!(body["properties"]["sku"]["type"], "string");
        // Nested ref resolved one level deeper.
        assert_eq!(
            body["properties"]["customer"]["properties"]["name"]["type"],
            "string"
        );
    }

    #[test]
    fn cyclic_refs_degrade_to_empty_schema_instead_of_hanging() {
        let spec = json!({
            "components": { "schemas": {
                "Node": { "type": "object",
                    "properties": { "next": { "$ref": "#/components/schemas/Node" } } }
            } },
            "paths": { "/nodes": { "post": {
                "operationId": "createNode",
                "requestBody": { "content": { "application/json": {
                    "schema": { "$ref": "#/components/schemas/Node" } } } }
            } } }
        });
        let tools = generate_tools(&spec).unwrap();
        // Terminates; the innermost expansion bottoms out at `{}`.
        let body = &tools[0].input_schema["properties"]["body"];
        assert_eq!(body["type"], "object");
    }

    #[test]
    fn unresolvable_and_external_refs_degrade_to_any() {
        let spec = json!({
            "paths": { "/a": { "post": {
                "operationId": "a",
                "requestBody": { "content": { "application/json": {
                    "schema": { "$ref": "https://elsewhere.example/schema.json" } } } }
            } } }
        });
        let tools = generate_tools(&spec).unwrap();
        // A present schema whose ref degrades to `{}` stays "anything".
        assert_eq!(tools[0].input_schema["properties"]["body"], json!({}));
    }

    fn body_and_query(spec: &Value) -> (Value, Value) {
        let tools = generate_tools(spec).unwrap();
        let props = &tools[0].input_schema["properties"];
        (props["body"].clone(), props["q"].clone())
    }

    fn op_with(version: Option<&str>, query_schema: Value, body_schema: Value) -> Value {
        let mut spec = json!({
            "paths": { "/a": { "post": {
                "operationId": "a",
                "parameters": [ { "name": "q", "in": "query", "schema": query_schema } ],
                "requestBody": { "content": { "application/json": { "schema": body_schema } } }
            } } }
        });
        if let Some(v) = version {
            spec["openapi"] = json!(v);
        }
        spec
    }

    #[test]
    fn present_schemas_are_kept_as_written_and_missing_ones_get_defaults() {
        for version in ["3.0.3", "3.1.0"] {
            let (body, q) = body_and_query(&op_with(Some(version), json!({}), json!({})));
            assert_eq!((body, q), (json!({}), json!({})), "{version}");
        }
        let (body, q) = body_and_query(&op_with(Some("3.1.0"), json!(true), json!(false)));
        assert_eq!(q, json!({}));
        assert_eq!(body, json!({ "not": {} }));

        // A description still lands on an otherwise empty schema.
        let mut spec = op_with(Some("3.1.0"), json!({}), json!({}));
        spec["paths"]["/a"]["post"]["parameters"][0]["description"] = json!("free form");
        let (_, q) = body_and_query(&spec);
        assert_eq!(q, json!({ "description": "free form" }));

        // Missing schema, and a present value that is no schema at all.
        let missing = json!({
            "paths": { "/a": { "post": {
                "operationId": "a",
                "parameters": [ { "name": "q", "in": "query" } ],
                "requestBody": { "content": { "application/json": {} } }
            } } }
        });
        assert_eq!(
            body_and_query(&missing),
            (json!({ "type": "object" }), json!({ "type": "string" }))
        );
        assert_eq!(
            body_and_query(&op_with(Some("3.1.0"), json!("x"), json!(null))),
            (json!({ "type": "object" }), json!({ "type": "string" }))
        );
    }

    fn labeled_spec(version: &str) -> Value {
        json!({
            "openapi": version,
            "components": { "schemas": {
                "Item": { "type": "object", "description": "target",
                    "properties": { "id": { "type": "string" } },
                    "required": ["id"] },
                "Tagged": { "type": "object",
                    "allOf": [ { "required": ["a"] } ] }
            } },
            "paths": { "/a": { "post": {
                "operationId": "a",
                "requestBody": { "content": { "application/json": { "schema": {
                    "type": "object",
                    "properties": {
                        "item": { "$ref": "#/components/schemas/Item",
                                  "description": "nearer",
                                  "x-label": "kept",
                                  "required": ["label"],
                                  "properties": { "label": { "type": "string" } } },
                        "tagged": { "$ref": "#/components/schemas/Tagged",
                                    "required": ["b"] }
                    }
                } } } }
            } } }
        })
    }

    #[test]
    fn openapi_31_schema_ref_siblings_constrain_alongside_the_target() {
        let (body, _) = body_and_query(&labeled_spec("3.1.0"));
        assert_eq!(
            body["properties"]["item"],
            json!({
                "type": "object",
                "description": "nearer",
                "x-label": "kept",
                "properties": { "id": { "type": "string" } },
                "required": ["id"],
                "allOf": [ {
                    "required": ["label"],
                    "properties": { "label": { "type": "string" } }
                } ]
            })
        );
        // Appended after the target's own allOf entries.
        assert_eq!(
            body["properties"]["tagged"]["allOf"],
            json!([ { "required": ["a"] }, { "required": ["b"] } ])
        );
    }

    #[test]
    fn openapi_30_schema_ref_siblings_keep_annotations_and_drop_the_rest() {
        for version in ["3.0.3", "not-a-version", "3.+1.0"] {
            let (body, _) = body_and_query(&labeled_spec(version));
            assert_eq!(
                body["properties"]["item"],
                json!({
                    "type": "object",
                    "description": "nearer",
                    "x-label": "kept",
                    "properties": { "id": { "type": "string" } },
                    "required": ["id"]
                }),
                "{version}"
            );
            assert_eq!(
                body["properties"]["tagged"]["allOf"],
                json!([ { "required": ["a"] } ]),
                "{version}"
            );
        }
    }

    #[test]
    fn non_schema_refs_keep_overlaying_their_siblings() {
        // A RequestBody ref's siblings overlay the target in either version,
        // while the Schema Object ref inside it follows the 3.1 rule.
        let spec = json!({
            "openapi": "3.1.0",
            "components": {
                "requestBodies": { "Note": {
                    "required": false,
                    "description": "target",
                    "content": { "application/json": { "schema": {
                        "$ref": "#/components/schemas/Note", "required": ["text"] } } }
                } },
                "schemas": { "Note": { "type": "object", "required": ["id"] } }
            },
            "paths": { "/a": { "post": {
                "operationId": "a",
                "requestBody": { "$ref": "#/components/requestBodies/Note",
                                 "required": true, "description": "nearer" }
            } } }
        });
        let tools = generate_tools(&spec).unwrap();
        let schema = &tools[0].input_schema;
        assert_eq!(schema["required"], json!(["body"]));
        assert_eq!(
            schema["properties"]["body"],
            json!({
                "type": "object",
                "required": ["id"],
                "description": "nearer",
                "allOf": [ { "required": ["text"] } ]
            })
        );
    }

    #[test]
    fn ref_budgets_still_bound_schema_refs_with_siblings() {
        // Depth: a self-referencing property bottoms out at `{}`, which then
        // carries the sibling conjunct.
        let spec = json!({
            "openapi": "3.1.0",
            "components": { "schemas": {
                "Node": { "type": "object",
                    "properties": { "next": {
                        "$ref": "#/components/schemas/Node", "minProperties": 1 } } }
            } },
            "paths": { "/a": { "post": {
                "operationId": "a",
                "requestBody": { "content": { "application/json": {
                    "schema": { "$ref": "#/components/schemas/Node" } } } }
            } } }
        });
        let (body, _) = body_and_query(&spec);
        let mut node = body["properties"]["next"].clone();
        let mut depth = 0;
        while node.get("type").is_some() {
            assert_eq!(node["allOf"], json!([ { "minProperties": 1 } ]));
            node = node["properties"]["next"].clone();
            depth += 1;
        }
        assert_eq!(depth, 15);
        assert_eq!(node, json!({ "allOf": [ { "minProperties": 1 } ] }));

        // Expansions: past 256 lookups a ref degrades to `{}` too.
        let properties: Map<String, Value> = (0..300)
            .map(|i| {
                (
                    format!("p{i:03}"),
                    json!({ "$ref": "#/components/schemas/S", "minLength": 1 }),
                )
            })
            .collect();
        let spec = json!({
            "openapi": "3.1.0",
            "components": { "schemas": { "S": { "type": "string" } } },
            "paths": { "/a": { "post": {
                "operationId": "a",
                "requestBody": { "content": { "application/json": {
                    "schema": { "type": "object", "properties": properties } } } }
            } } }
        });
        let (body, _) = body_and_query(&spec);
        let props = body["properties"].as_object().unwrap();
        let expanded = props.values().filter(|p| p.get("type").is_some()).count();
        assert_eq!(expanded, 256);
        assert!(props
            .values()
            .all(|p| p["allOf"] == json!([ { "minLength": 1 } ])));
    }

    fn body_spec(version: &str, schemas: Value, body_schema: Value) -> Value {
        json!({
            "openapi": version,
            "components": { "schemas": schemas },
            "paths": { "/a": { "post": {
                "operationId": "a",
                "requestBody": { "content": { "application/json": { "schema": body_schema } } }
            } } }
        })
    }

    #[test]
    fn unevaluated_ref_siblings_go_on_the_target_copy_and_summary_is_an_annotation() {
        let schemas = json!({
            "Item": { "type": "object", "summary": "target",
                "properties": { "id": { "type": "string" } } },
            "List": { "type": "array", "prefixItems": [ { "type": "string" } ] }
        });
        let body_schema = json!({
            "type": "object",
            "properties": {
                "item": { "$ref": "#/components/schemas/Item",
                          "unevaluatedProperties": false,
                          "required": ["label"],
                          "summary": "nearer" },
                "list": { "$ref": "#/components/schemas/List",
                          "unevaluatedItems": false }
            }
        });
        let (body, _) = body_and_query(&body_spec("3.1.0", schemas.clone(), body_schema.clone()));
        // The top-level keyword still sees `id` from the target and anything
        // the in-place allOf entry declares.
        assert_eq!(
            body["properties"]["item"],
            json!({
                "type": "object",
                "summary": "nearer",
                "properties": { "id": { "type": "string" } },
                "unevaluatedProperties": false,
                "allOf": [ { "required": ["label"] } ]
            })
        );
        assert_eq!(
            body["properties"]["list"],
            json!({
                "type": "array",
                "prefixItems": [ { "type": "string" } ],
                "unevaluatedItems": false
            })
        );

        let (body, _) = body_and_query(&body_spec("3.0.3", schemas, body_schema));
        assert_eq!(
            body["properties"]["item"],
            json!({
                "type": "object",
                "summary": "nearer",
                "properties": { "id": { "type": "string" } }
            })
        );
        assert_eq!(
            body["properties"]["list"],
            json!({ "type": "array", "prefixItems": [ { "type": "string" } ] })
        );
    }

    #[test]
    fn an_unevaluated_sibling_the_target_also_declares_keeps_the_ref_as_allof() {
        let schemas = json!({
            "Closed": { "type": "object",
                "properties": { "id": { "type": "string" } },
                "unevaluatedProperties": false }
        });
        let body_schema = json!({
            "$ref": "#/components/schemas/Closed",
            "unevaluatedProperties": { "type": "string" },
            "minProperties": 1,
            "description": "nearer",
            "x-label": "kept"
        });
        let (body, _) = body_and_query(&body_spec("3.1.0", schemas, body_schema));
        assert_eq!(
            body,
            json!({
                "allOf": [ {
                    "type": "object",
                    "properties": { "id": { "type": "string" } },
                    "unevaluatedProperties": false
                } ],
                "description": "nearer",
                "minProperties": 1,
                "unevaluatedProperties": { "type": "string" },
                "x-label": "kept"
            })
        );
    }

    fn closed_spec(property: Value) -> (Value, Value) {
        let schemas = json!({
            "Closed": { "type": "object",
                "properties": { "id": { "type": "string" } },
                "unevaluatedProperties": false }
        });
        let closed = schemas["Closed"].clone();
        let body_schema = json!({ "type": "object", "properties": { "p": property } });
        let (body, _) = body_and_query(&body_spec("3.1.0", schemas, body_schema));
        (body["properties"]["p"].clone(), closed)
    }

    #[test]
    fn a_closed_target_never_sees_its_ref_siblings_evaluations() {
        // `extra` must stay rejected by the target's own keyword.
        let (p, closed) = closed_spec(json!({ "$ref": "#/components/schemas/Closed",
            "properties": { "extra": { "type": "string" } } }));
        assert_eq!(
            p,
            json!({
                "allOf": [ closed.clone() ],
                "properties": { "extra": { "type": "string" } }
            })
        );
        // Annotations alone keep the copy form.
        let (p, _) = closed_spec(json!({ "$ref": "#/components/schemas/Closed",
            "description": "nearer" }));
        let mut described = closed;
        described["description"] = json!("nearer");
        assert_eq!(p, described);
    }

    #[test]
    fn a_sibling_allof_is_merged_after_the_wrapped_target() {
        let (p, closed) = closed_spec(json!({ "$ref": "#/components/schemas/Closed",
            "unevaluatedProperties": { "type": "string" },
            "allOf": [ { "required": ["label"] } ] }));
        assert_eq!(
            p,
            json!({
                "allOf": [ closed, { "required": ["label"] } ],
                "unevaluatedProperties": { "type": "string" }
            })
        );
    }

    #[test]
    fn data_keywords_are_copied_as_written_not_resolved() {
        let data = json!({ "$ref": "#/components/schemas/S" });
        let schemas = json!({
            "S": { "type": "string" },
            "Item": { "type": "object" }
        });
        let body_schema = json!({
            "type": "object",
            "default": data,
            "example": data,
            "examples": [ data ],
            "properties": {
                // A property *named* like a data keyword is still a schema.
                "default": { "$ref": "#/components/schemas/S" },
                "choice": { "enum": [ data, "x" ] },
                "fixed": { "const": data },
                "item": { "$ref": "#/components/schemas/Item",
                          "default": data, "example": data,
                          "enum": [ data ], "const": data }
            }
        });
        for version in ["3.0.3", "3.1.0"] {
            let (body, _) =
                body_and_query(&body_spec(version, schemas.clone(), body_schema.clone()));
            assert_eq!(body["default"], data, "{version}");
            assert_eq!(body["example"], data, "{version}");
            assert_eq!(body["examples"], json!([data]), "{version}");
            let props = &body["properties"];
            assert_eq!(props["default"], json!({ "type": "string" }), "{version}");
            assert_eq!(
                props["choice"],
                json!({ "enum": [ data, "x" ] }),
                "{version}"
            );
            assert_eq!(props["fixed"], json!({ "const": data }), "{version}");
            let mut item = json!({ "type": "object", "default": data, "example": data });
            if version == "3.1.0" {
                item["allOf"] = json!([ { "enum": [ data ], "const": data } ]);
            }
            assert_eq!(props["item"], item, "{version}");
        }
    }

    #[test]
    fn skips_operations_without_a_json_body_variant() {
        let spec = json!({
            "paths": {
                "/upload": { "post": {
                    "operationId": "uploadFile",
                    "requestBody": { "content": { "multipart/form-data": {
                        "schema": { "type": "object" } } } }
                } },
                "/ok": { "post": {
                    "operationId": "jsonVariant",
                    "requestBody": { "content": {
                        "application/json; charset=utf-8": { "schema": { "type": "object" } }
                    } }
                } },
                "/problem": { "post": {
                    "operationId": "problemJson",
                    "requestBody": { "content": {
                        "application/problem+json": { "schema": { "type": "object" } }
                    } }
                } }
            }
        });
        let mut names = tool_names(&spec);
        names.sort();
        // `uploadFile` is absent; parameterized and `+json` variants count.
        assert_eq!(names, vec!["jsonvariant", "problemjson"]);
    }

    #[test]
    fn spec_without_paths_is_an_error() {
        let err = generate_tools(&json!({ "openapi": "3.0.0" })).unwrap_err();
        assert!(err.to_string().contains("paths"), "{err}");
    }

    #[test]
    fn build_url_substitutes_encodes_and_rejects_traversal() {
        let tool = GeneratedTool {
            name: "t".into(),
            description: String::new(),
            input_schema: Default::default(),
            method: "get".into(),
            path: "/items/{id}/sub".into(),
            path_params: vec![plain("id")],
            query_params: vec![],
            body_type: None,
        };
        let args = |v: Value| {
            let mut m = Map::new();
            m.insert("id".into(), v);
            m
        };

        assert_eq!(
            build_url("https://api.example.com/v1/", &tool, &args(json!("a b#c"))).unwrap(),
            "https://api.example.com/v1/items/a%20b%23c/sub"
        );
        assert_eq!(
            build_url("https://api.example.com", &tool, &args(json!(42))).unwrap(),
            "https://api.example.com/items/42/sub"
        );
        for bad in [
            json!("../etc"),
            json!("a/b"),
            json!("a\\b"),
            json!(".."),
            json!("."),
        ] {
            assert!(
                build_url("https://api.example.com", &tool, &args(bad.clone())).is_err(),
                "expected rejection for {bad}"
            );
        }
        let missing = Map::new();
        let err = build_url("https://api.example.com", &tool, &missing).unwrap_err();
        assert!(err.to_string().contains("missing required path parameter"));
    }

    #[test]
    fn query_pairs_serialize_scalars_arrays_and_objects() {
        let tool = GeneratedTool {
            name: "t".into(),
            description: String::new(),
            input_schema: Default::default(),
            method: "get".into(),
            path: "/".into(),
            path_params: vec![],
            query_params: ["q", "tags", "filter", "absent"].map(plain).to_vec(),
            body_type: None,
        };
        let mut args = Map::new();
        args.insert("q".into(), json!("text"));
        args.insert("tags".into(), json!(["a", 2]));
        args.insert("filter".into(), json!({"k": "v"}));
        args.insert("undeclared".into(), json!("dropped"));
        assert_eq!(
            build_query_pairs(&tool, &args),
            vec![
                ("q".to_string(), "text".to_string()),
                ("tags".to_string(), "a".to_string()),
                ("tags".to_string(), "2".to_string()),
                ("filter".to_string(), r#"{"k":"v"}"#.to_string()),
            ]
        );
    }

    #[test]
    fn coerce_body_matches_litellm_semantics() {
        assert_eq!(coerce_body(Some(json!({"a": 1}))), Some(json!({"a": 1})));
        assert_eq!(
            coerce_body(Some(json!(r#"{"parsed": true}"#))),
            Some(json!({"parsed": true}))
        );
        assert_eq!(
            coerce_body(Some(json!("plain text"))),
            Some(json!({"data": "plain text"}))
        );
        assert_eq!(coerce_body(Some(json!(5))), Some(json!({"data": 5})));
        assert_eq!(coerce_body(Some(Value::Null)), None);
        assert_eq!(coerce_body(None), None);
    }

    /// What this text becomes is the gateway's `upstream tools/call failed`
    /// warn line. A tool's arguments can land in the URL, so the URL stays out
    /// and a long one cannot push the cause past the bound.
    #[tokio::test]
    async fn a_failed_call_names_its_cause_and_not_the_arguments() {
        let server: McpServer = serde_json::from_value(json!({
            "name": "srv-transport-cause",
            "type": "openapi",
            "url": "http://127.0.0.1:1/",
            "spec": {
                "openapi": "3.0.0",
                "paths": { "/items": { "get": {
                    "operationId": "searchItems",
                    "parameters": [
                        { "name": "q", "in": "query", "schema": { "type": "string" } }
                    ]
                } } }
            }
        }))
        .expect("test mcp_server");
        let bridge = OpenApiBridge::new(Arc::new(ResourceEntry::new(
            "transport-cause-row",
            server,
            1,
        )));
        let name = bridge.tools().unwrap()[0].name.clone();
        let err = bridge
            .call_tool(&name, json!({ "q": "secret-arg".repeat(100) }))
            .await
            .expect_err("nothing listens on port 1");
        let text = err.to_string();
        assert!(text.to_lowercase().contains("refused"), "{text}");
        assert!(!text.contains("secret-arg"), "{text}");
    }

    /// The cap is on the bytes kept, whatever the response declares.
    #[tokio::test]
    async fn a_body_past_the_cap_is_not_kept() {
        async fn body(limit: usize) -> Option<String> {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut request = [0u8; 4096];
                let _ = sock.read(&mut request).await;
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n\
                          4\r\nabcd\r\n4\r\nefgh\r\n0\r\n\r\n",
                    )
                    .await;
            });
            let response = http_client()
                .get(format!("http://{addr}/"))
                .send()
                .await
                .unwrap();
            read_text_within(response, limit).await.unwrap()
        }
        assert_eq!(body(8).await.as_deref(), Some("abcdefgh"));
        assert_eq!(body(7).await, None);
    }

    /// Answers one request with a `200` whose body stops short of its length.
    async fn cut_short_url(path: &str) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 4096];
            let _ = sock.read(&mut request).await;
            sock.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\nshort")
                .await
                .unwrap();
        });
        format!("http://{addr}{path}")
    }

    #[tokio::test]
    async fn a_cut_short_body_names_its_cause() {
        let server: McpServer = serde_json::from_value(json!({
            "name": "srv-cut-short",
            "type": "openapi",
            "url": cut_short_url("/").await,
            "spec": {
                "openapi": "3.0.0",
                "paths": { "/items": { "get": { "operationId": "listItems" } } }
            }
        }))
        .expect("test mcp_server");
        let bridge = OpenApiBridge::new(Arc::new(ResourceEntry::new("cut-short-row", server, 1)));
        let name = bridge.tools().unwrap()[0].name.clone();
        let err = bridge
            .call_tool(&name, json!({}))
            .await
            .expect_err("the body is cut short");
        assert!(err.to_string().contains("end of file"), "{err}");
    }
}
