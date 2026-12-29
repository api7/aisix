//! End-to-end test of [`RmcpBridge`] against a *real* MCP server.
//!
//! No mock transport: we stand up an actual `rmcp` Streamable HTTP server
//! (an "echo" tool) on an ephemeral port, nested in axum, and drive it through
//! the public `McpBridge` surface over real HTTP — the same path a production
//! upstream takes. Two contracts are pinned:
//!   1. `initialize` → `tools/list` → `tools/call` round-trips correctly.
//!   2. The gateway-held Bearer is sent to the upstream (and its absence is
//!      rejected), per the MCP authorization no-passthrough model.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use aisix_core::McpTokenEndpointAuthMethod;
use aisix_mcp::{EphemeralBridge, McpBridge, McpUpstream, OAuthClientConfig, RmcpBridge};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{ErrorData, RoleServer, ServerHandler};

/// A minimal real MCP server exposing one tool, `echo`, that returns its
/// `text` argument back as a text content block.
#[derive(Clone, Default)]
struct EchoServer;

impl ServerHandler for EchoServer {
    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"],
        });
        let schema_obj = schema.as_object().expect("schema is an object").clone();
        let tool = Tool::new("echo", "Echo back the provided text", schema_obj);
        Ok(ListToolsResult::with_all_items(vec![tool]))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        if request.name != "echo" {
            return Err(ErrorData::invalid_params(
                format!("unknown tool: {}", request.name),
                None,
            ));
        }
        let text = request
            .arguments
            .as_ref()
            .and_then(|m| m.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        // A `sleep` argument lets the timeout test drive a slow upstream.
        if text == "sleep" {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }
        Ok(CallToolResult::success(vec![ContentBlock::text(text)]).into())
    }

    fn get_info(&self) -> ServerConfig {
        let mut info = ServerConfig::default();
        info.capabilities = ServerCapabilities::builder().enable_tools().build();
        info
    }
}

/// Reject any request whose `Authorization` header is not `Bearer <expected>`,
/// when an expected token is configured. Lets the test assert that the
/// gateway-held credential actually reaches the upstream on every request.
async fn require_bearer(
    axum::extract::State(expected): axum::extract::State<Option<String>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if let Some(expected) = expected.as_deref() {
        let presented = request
            .headers()
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok());
        if presented != Some(&format!("Bearer {expected}")) {
            return (axum::http::StatusCode::UNAUTHORIZED, "missing bearer").into_response();
        }
    }
    next.run(request).await
}

/// Exact-header gate for the richer auth types: reject any request that does
/// not carry `name: expected` with a `401`. `www_authenticate` toggles the
/// `WWW-Authenticate` challenge on the rejection — the rmcp client maps a 401
/// with and without the challenge to two different error shapes, and the
/// token-invalidation path must handle both.
#[derive(Clone)]
struct RequiredHeader {
    name: &'static str,
    expected: String,
    www_authenticate: bool,
}

async fn require_exact_header(
    axum::extract::State(required): axum::extract::State<RequiredHeader>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let presented = request
        .headers()
        .get(required.name)
        .and_then(|v| v.to_str().ok());
    if presented != Some(required.expected.as_str()) {
        let mut response =
            (axum::http::StatusCode::UNAUTHORIZED, "credential rejected").into_response();
        if required.www_authenticate {
            response.headers_mut().insert(
                axum::http::header::WWW_AUTHENTICATE,
                axum::http::HeaderValue::from_static("Bearer realm=\"mcp\""),
            );
        }
        return response;
    }
    next.run(request).await
}

/// Start an echo server that requires an exact header on every request.
async fn spawn_echo_server_requiring_header(required: RequiredHeader) -> SocketAddr {
    let service = StreamableHttpService::new(
        || Ok(EchoServer),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let app = axum::Router::new().nest_service("/mcp", service).layer(
        axum::middleware::from_fn_with_state(required, require_exact_header),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    addr
}

/// A minimal OAuth token endpoint minting `tok-<n>` (`n` = 1-based hit count)
/// with a long `expires_in`. Returns its URL and the hit counter, so tests can
/// assert exactly how many times a token was (re-)minted.
async fn spawn_token_endpoint() -> (String, Arc<AtomicUsize>) {
    spawn_token_endpoint_until(usize::MAX).await
}

/// The same, answering `503` after `last` tokens.
async fn spawn_token_endpoint_until(last: usize) -> (String, Arc<AtomicUsize>) {
    use axum::response::IntoResponse;
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    let app = axum::Router::new().route(
        "/oauth/token",
        axum::routing::post(move || {
            let counter = counter.clone();
            async move {
                let n = counter.fetch_add(1, Ordering::SeqCst) + 1;
                if n > last {
                    return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                axum::Json(serde_json::json!({
                    "access_token": format!("tok-{n}"),
                    "token_type": "Bearer",
                    "expires_in": 3600,
                }))
                .into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    (format!("http://{addr}/oauth/token"), hits)
}

/// Start the echo server on an ephemeral port; return its bound address.
async fn spawn_echo_server(require_bearer_token: Option<&str>) -> SocketAddr {
    let service = StreamableHttpService::new(
        || Ok(EchoServer),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let expected = require_bearer_token.map(str::to_string);
    let app = axum::Router::new().nest_service("/mcp", service).layer(
        axum::middleware::from_fn_with_state(expected, require_bearer),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    addr
}

#[tokio::test]
async fn lists_and_calls_tools_over_streamable_http() {
    let addr = spawn_echo_server(None).await;
    let upstream = McpUpstream::new(format!("http://{addr}/mcp"));
    let bridge = RmcpBridge::connect(&upstream)
        .await
        .expect("connect to upstream MCP server");

    // tools/list surfaces the echo tool with its schema.
    let tools = bridge.list_tools().await.expect("list tools");
    assert_eq!(tools.len(), 1, "expected exactly one tool");
    let echo = &tools[0];
    assert_eq!(echo.name, "echo");
    assert_eq!(
        echo.description.as_deref(),
        Some("Echo back the provided text")
    );
    assert!(
        echo.input_schema["properties"]["text"].is_object(),
        "schema should describe the `text` argument, got: {:?}",
        echo.input_schema
    );

    // tools/call echoes the argument back.
    let result = bridge
        .call_tool("echo", serde_json::json!({ "text": "hello mcp" }))
        .await
        .expect("call echo tool");
    assert!(!result.is_error, "echo should not be a tool error");
    assert_eq!(
        result.content[0]["text"], "hello mcp",
        "echoed text block should equal the input, got: {}",
        result.content
    );

    // An unknown tool surfaces as an error, not a silent empty result.
    let unknown = bridge
        .call_tool("does_not_exist", serde_json::Value::Null)
        .await;
    assert!(unknown.is_err(), "unknown tool must error");
}

#[tokio::test]
async fn forwards_gateway_held_bearer_to_upstream() {
    let addr = spawn_echo_server(Some("s3cret-token")).await;
    let url = format!("http://{addr}/mcp");

    // Without the gateway-held credential, the upstream rejects the session.
    let unauth = RmcpBridge::connect(&McpUpstream::new(url.clone())).await;
    assert!(
        unauth.is_err(),
        "connect without bearer must fail against an auth-required upstream"
    );

    // With it, the session establishes and tools are reachable — proving the
    // gateway-held Bearer is forwarded to the upstream.
    let upstream = McpUpstream::new(url).with_bearer("s3cret-token");
    let bridge = RmcpBridge::connect(&upstream)
        .await
        .expect("connect with gateway-held bearer");
    let tools = bridge.list_tools().await.expect("list tools");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "echo");
}

#[tokio::test]
async fn forwards_gateway_held_api_key_to_upstream() {
    let addr = spawn_echo_server_requiring_header(RequiredHeader {
        name: "x-api-key",
        expected: "k-123".to_string(),
        www_authenticate: false,
    })
    .await;
    let url = format!("http://{addr}/mcp");

    // Without the gateway-held key, the upstream rejects the session.
    let unauth = RmcpBridge::connect(&McpUpstream::new(url.clone())).await;
    assert!(
        unauth.is_err(),
        "connect without the API key must fail against a key-required upstream"
    );

    // With it, the session establishes — proving `x-api-key` is sent on
    // every upstream request.
    let upstream = McpUpstream::new(url).with_api_key("k-123");
    let bridge = RmcpBridge::connect(&upstream)
        .await
        .expect("connect with gateway-held API key");
    let tools = bridge.list_tools().await.expect("list tools");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "echo");
}

#[tokio::test]
async fn api_key_with_invalid_header_bytes_fails_cleanly() {
    let addr = spawn_echo_server(None).await;
    // A newline is not a valid HTTP header byte: the connect must return a
    // clean config error (no panic) and must not echo the key material.
    let upstream = McpUpstream::new(format!("http://{addr}/mcp")).with_api_key("bad\nkey");
    let err = match RmcpBridge::connect(&upstream).await {
        Ok(_) => panic!("invalid header bytes must fail cleanly, not connect"),
        Err(err) => err,
    };
    let msg = err.to_string();
    assert!(
        msg.contains("not a valid HTTP header value"),
        "expected the config-error message, got: {msg}"
    );
    assert!(!msg.contains("bad\n"), "key material must not leak: {msg}");
}

#[tokio::test]
async fn oauth2_mints_token_and_reuses_it_across_operations() {
    let (token_url, mints) = spawn_token_endpoint().await;
    // The upstream accepts exactly the first minted token — so a passing
    // list/call proves the gateway attached `Authorization: Bearer tok-1`.
    let addr = spawn_echo_server(Some("tok-1")).await;

    let upstream = McpUpstream::new(format!("http://{addr}/mcp")).with_oauth2(OAuthClientConfig {
        client_id: "cid-roundtrip".to_string(),
        client_secret: "cs".to_string(),
        token_url,
        token_endpoint_auth_method: McpTokenEndpointAuthMethod::ClientSecretPost,
        scopes: Vec::new(),
    });

    // EphemeralBridge reconnects per operation: the second operation must
    // reuse the cached token instead of minting a new one.
    let bridge = EphemeralBridge::new(upstream);
    let tools = bridge.list_tools().await.expect("list via minted token");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "echo");
    let result = bridge
        .call_tool("echo", serde_json::json!({ "text": "hello oauth" }))
        .await
        .expect("call via cached token");
    assert_eq!(result.content[0]["text"], "hello oauth");
    assert_eq!(
        mints.load(Ordering::SeqCst),
        1,
        "the token must be minted once and then served from the cache"
    );
}

/// Start an echo server that answers `401` to any request in `methods` (every
/// request when empty) whose token is not `accepted`.
async fn spawn_echo_server_rejecting_tokens(
    methods: &'static [&'static str],
    accepted: &'static str,
    www_authenticate: bool,
) -> SocketAddr {
    use axum::response::IntoResponse;
    let service = StreamableHttpService::new(
        || Ok(EchoServer),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let gate = move |request: axum::extract::Request, next: axum::middleware::Next| async move {
        let (parts, body) = request.into_parts();
        let body = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        let method = serde_json::from_slice::<serde_json::Value>(&body)
            .ok()
            .and_then(|v| v["method"].as_str().map(str::to_owned))
            .unwrap_or_default();
        let gated = methods.is_empty() || methods.contains(&method.as_str());
        if gated && parts.headers.get("authorization").unwrap() != &format!("Bearer {accepted}") {
            let mut response =
                (axum::http::StatusCode::UNAUTHORIZED, "token rejected").into_response();
            if www_authenticate {
                response.headers_mut().insert(
                    axum::http::header::WWW_AUTHENTICATE,
                    axum::http::HeaderValue::from_static("Bearer realm=\"mcp\""),
                );
            }
            return response;
        }
        next.run(axum::extract::Request::from_parts(parts, body.into()))
            .await
    };
    let app = axum::Router::new()
        .nest_service("/mcp", service)
        .layer(axum::middleware::from_fn(gate));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move { axum::serve(listener, app).await });
    addr
}

fn oauth2_bridge(addr: SocketAddr, token_url: String) -> EphemeralBridge {
    EphemeralBridge::new(oauth2_upstream(addr, token_url))
}

fn oauth2_upstream(addr: SocketAddr, token_url: String) -> McpUpstream {
    // The token cache is process-global and a port may be reused.
    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    McpUpstream::new(format!("http://{addr}/mcp")).with_oauth2(OAuthClientConfig {
        client_id: format!("cid-rejected-{id}"),
        client_secret: "cs".to_string(),
        token_url,
        token_endpoint_auth_method: McpTokenEndpointAuthMethod::ClientSecretPost,
        scopes: Vec::new(),
    })
}

/// The upstream has revoked the first minted token, whether it says so at the
/// handshake or only once a tool is listed or called. rmcp reports a 401 with
/// and without a challenge in different shapes.
#[tokio::test]
async fn a_rejected_minted_token_is_replaced_within_the_operation() {
    for methods in [
        &[] as &'static [&'static str],
        &["tools/list", "tools/call"],
    ] {
        for www_authenticate in [true, false] {
            for call in [true, false] {
                let case = format!("{methods:?} challenge={www_authenticate} call={call}");
                let (token_url, mints) = spawn_token_endpoint().await;
                let addr =
                    spawn_echo_server_rejecting_tokens(methods, "tok-2", www_authenticate).await;
                let bridge = oauth2_bridge(addr, token_url);

                if call {
                    let result = bridge
                        .call_tool("echo", serde_json::json!({ "text": "hi" }))
                        .await
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                    assert_eq!(result.content[0]["text"], "hi", "{case}");
                } else {
                    let tools = bridge
                        .list_tools()
                        .await
                        .unwrap_or_else(|e| panic!("{case}: {e}"));
                    assert_eq!(tools.len(), 1, "{case}");
                }
                // The accepted token is the one kept.
                bridge.list_tools().await.expect("list");
                assert_eq!(mints.load(Ordering::SeqCst), 2, "{case}");
            }
        }
    }
}

/// The first token is refused on the second page of a list, or, on a server that
/// wants an argument repeated in a header, on the listing that says so.
#[tokio::test]
async fn a_token_rejected_while_listing_is_replaced_within_the_operation() {
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::IntoResponse;
    let app = axum::Router::new().route(
        "/mcp",
        axum::routing::post(|headers: HeaderMap, body: axum::body::Bytes| async move {
            let message: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let fresh = headers["authorization"] == "Bearer tok-2";
            let modern = headers
                .get("mcp-protocol-version")
                .is_some_and(|version| version == "2026-07-28");
            let paged = message["params"]["cursor"].is_string();
            let (status, answer) = match message["method"].as_str().unwrap() {
                "notifications/initialized" => return StatusCode::ACCEPTED.into_response(),
                "initialize" => (
                    StatusCode::OK,
                    serde_json::json!({ "result": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "stub", "version": "0" },
                    } }),
                ),
                "server/discover" => (
                    StatusCode::OK,
                    serde_json::json!({ "result": {
                        "resultType": "complete",
                        "supportedVersions": ["2026-07-28"],
                        "capabilities": { "tools": {} },
                        "ttlMs": 0,
                        "cacheScope": "private",
                    } }),
                ),
                "tools/list"
                    if !fresh
                        && (modern || paged || headers["authorization"] == "Bearer tok-4") =>
                {
                    return (StatusCode::UNAUTHORIZED, "token rejected").into_response()
                }
                "tools/list" => {
                    let mut result = serde_json::json!({ "tools": [{
                        "name": if paged { "second" } else { "first" },
                        "inputSchema": { "type": "object", "properties": {
                            "region": { "type": "string", "x-mcp-header": "Region" },
                        } },
                    }] });
                    if !paged {
                        result["nextCursor"] = "2".into();
                    }
                    (StatusCode::OK, serde_json::json!({ "result": result }))
                }
                _ if headers.contains_key("mcp-param-region") => (
                    StatusCode::OK,
                    serde_json::json!({ "result": { "content": [], "isError": false } }),
                ),
                _ => (
                    StatusCode::BAD_REQUEST,
                    serde_json::json!({ "error": { "code": -32020, "message": "header" } }),
                ),
            };
            let mut answer = answer;
            answer["jsonrpc"] = "2.0".into();
            answer["id"] = message["id"].clone();
            (status, axum::Json(answer)).into_response()
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await });

    let (token_url, mints) = spawn_token_endpoint().await;
    let tools = oauth2_bridge(addr, token_url).list_tools().await.unwrap();
    let names: Vec<_> = tools.iter().map(|tool| tool.name.as_str()).collect();
    assert_eq!(names, ["first", "second"]);
    assert_eq!(mints.load(Ordering::SeqCst), 2);

    // A credential that cannot be replaced leaves what was listed.
    let fixed = McpUpstream::new(format!("http://{addr}/mcp")).with_bearer("fixed");
    let tools = EphemeralBridge::new(fixed).list_tools().await.unwrap();
    assert_eq!(tools.len(), 1);

    // So does a new token that is refused from the first page on (`tok-4`),
    // and one that cannot be had.
    let (token_url, mints) = spawn_token_endpoint().await;
    mints.store(2, Ordering::SeqCst);
    let tools = oauth2_bridge(addr, token_url).list_tools().await.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(mints.load(Ordering::SeqCst), 4);
    let (token_url, _) = spawn_token_endpoint_until(1).await;
    let tools = oauth2_bridge(addr, token_url).list_tools().await.unwrap();
    assert_eq!(tools.len(), 1);

    let (token_url, mints) = spawn_token_endpoint().await;
    let modern = oauth2_upstream(addr, token_url).with_protocol(aisix_mcp::McpProtocol::V20260728);
    EphemeralBridge::new(modern)
        .call_tool("first", serde_json::json!({ "region": "eu" }))
        .await
        .unwrap();
    assert_eq!(mints.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_token_rejected_twice_fails_the_operation_and_is_not_kept() {
    let (token_url, mints) = spawn_token_endpoint().await;
    let addr = spawn_echo_server_rejecting_tokens(&["tools/list"], "none", true).await;
    let bridge = oauth2_bridge(addr, token_url);

    assert!(bridge.list_tools().await.is_err());
    assert_eq!(mints.load(Ordering::SeqCst), 2);
    assert!(bridge.list_tools().await.is_err());
    assert_eq!(mints.load(Ordering::SeqCst), 4);
}

/// The aggregated `tools/list` waits for its slowest server, so connecting and
/// listing do not each get the whole timeout.
#[tokio::test]
async fn connecting_and_listing_share_one_timeout() {
    let service = StreamableHttpService::new(
        || Ok(EchoServer),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let app = axum::Router::new()
        .nest_service("/mcp", service)
        .layer(axum::middleware::from_fn(
            |request: axum::extract::Request, next: axum::middleware::Next| async move {
                // `initialize`, `notifications/initialized` and `tools/list`:
                // no one of them reaches the timeout, all three do.
                tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                next.run(request).await
            },
        ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await });

    let upstream = McpUpstream::new(format!("http://{addr}/mcp"))
        .with_timeout(std::time::Duration::from_millis(1000));
    let started = std::time::Instant::now();
    assert!(EphemeralBridge::new(upstream).list_tools().await.is_err());
    assert!(started.elapsed() < std::time::Duration::from_millis(1400));
}

#[tokio::test]
async fn misconfigured_oauth2_upstream_fails_cleanly_without_leaking() {
    let addr = spawn_echo_server(None).await;
    // `token_url` missing — the canonical mis-configured row the flat schema
    // deliberately lets through. The operation must fail with a clean error,
    // not a panic, and never surface the client secret.
    let upstream = McpUpstream::new(format!("http://{addr}/mcp")).with_oauth2(OAuthClientConfig {
        client_id: "cid-misconfig".to_string(),
        client_secret: "super-secret".to_string(),
        token_url: String::new(),
        token_endpoint_auth_method: McpTokenEndpointAuthMethod::ClientSecretPost,
        scopes: Vec::new(),
    });
    let err = EphemeralBridge::new(upstream)
        .list_tools()
        .await
        .expect_err("a token fetch with no token_url must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("oauth2"),
        "error should name the misconfiguration: {msg}"
    );
    assert!(
        !msg.contains("super-secret"),
        "the client secret must never leak: {msg}"
    );
}

/// The stream for messages a server starts on its own has no reader here.
#[tokio::test]
async fn a_session_opens_no_standalone_stream() {
    let gets = Arc::new(AtomicUsize::new(0));
    let service = StreamableHttpService::new(
        || Ok(EchoServer),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let app = axum::Router::new()
        .nest_service("/mcp", service)
        .layer(axum::middleware::from_fn({
            let gets = gets.clone();
            move |request: axum::extract::Request, next: axum::middleware::Next| {
                if request.method() == axum::http::Method::GET {
                    gets.fetch_add(1, Ordering::SeqCst);
                }
                next.run(request)
            }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await });

    let bridge = RmcpBridge::connect(&McpUpstream::new(format!("http://{addr}/mcp")))
        .await
        .expect("connect");
    // Long enough for the transport's own task to have opened one.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let result = bridge
        .call_tool("echo", serde_json::json!({ "text": "hi" }))
        .await
        .expect("call");
    assert_eq!(result.content[0]["text"], "hi");
    assert_eq!(gets.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn upstream_call_times_out_instead_of_hanging() {
    let addr = spawn_echo_server(None).await;
    let upstream = McpUpstream::new(format!("http://{addr}/mcp"))
        .with_timeout(std::time::Duration::from_millis(200));
    let bridge = RmcpBridge::connect(&upstream).await.expect("connect");

    // The server sleeps 2s on this call; the 200ms deadline must fire first.
    let started = std::time::Instant::now();
    let result = bridge
        .call_tool("echo", serde_json::json!({ "text": "sleep" }))
        .await;
    assert!(result.is_err(), "a call exceeding the deadline must error");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(1),
        "call should give up at the ~200ms deadline, not wait out the 2s server sleep"
    );
}

/// Reject any request that does not carry `authorization` EXACTLY once,
/// with the given value.
///
/// The single-value part is what the gateway-credential-replacement test
/// needs: a server reading only the first value would pass just as happily
/// with two credentials on the wire, which is the bug (`RequestBuilder`
/// appends), not the contract.
async fn require_sole_authorization(
    axum::extract::State(expected): axum::extract::State<String>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let values: Vec<_> = request
        .headers()
        .get_all(axum::http::header::AUTHORIZATION)
        .iter()
        .filter_map(|v| v.to_str().ok().map(str::to_string))
        .collect();
    if values.len() != 1 || values[0] != expected {
        return (
            axum::http::StatusCode::UNAUTHORIZED,
            format!("expected exactly [{expected}], got {values:?}"),
        )
            .into_response();
    }
    next.run(request).await
}

async fn spawn_echo_server_requiring_sole_authorization(expected: String) -> SocketAddr {
    let service = StreamableHttpService::new(
        || Ok(EchoServer),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let app = axum::Router::new().nest_service("/mcp", service).layer(
        axum::middleware::from_fn_with_state(expected, require_sole_authorization),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    addr
}

/// A forwarded client header reaches the upstream server — on the session
/// handshake and on every subsequent operation, since the bridge
/// reconnects per operation.
#[tokio::test]
async fn a_forwarded_client_header_reaches_the_upstream_server() {
    let addr = spawn_echo_server_requiring_header(RequiredHeader {
        name: "x-user-jwt",
        expected: "eyJhbGciOi.caller".to_string(),
        www_authenticate: false,
    })
    .await;

    let upstream = McpUpstream::new(format!("http://{addr}/mcp"))
        .with_forwarded_client_headers(headers(&[("x-user-jwt", "eyJhbGciOi.caller")]));

    let bridge = EphemeralBridge::new(upstream);
    let tools = bridge
        .list_tools()
        .await
        .expect("list with forwarded header");
    assert_eq!(tools.len(), 1);
    let result = bridge
        .call_tool("echo", serde_json::json!({ "text": "hi" }))
        .await
        .expect("call with forwarded header");
    assert_eq!(result.content[0]["text"], "hi");
}

/// Forwarding `authorization` hands the upstream the caller's own
/// credential INSTEAD of the gateway's bearer — exactly one credential on
/// the wire, not both.
#[tokio::test]
async fn a_forwarded_authorization_replaces_the_gateway_bearer() {
    let addr =
        spawn_echo_server_requiring_sole_authorization("Bearer caller-token".to_string()).await;

    let upstream = McpUpstream::new(format!("http://{addr}/mcp"))
        .with_bearer("gateway-held-secret")
        .with_forwarded_client_headers(headers(&[("authorization", "Bearer caller-token")]));

    let bridge = EphemeralBridge::new(upstream);
    let tools = bridge
        .list_tools()
        .await
        .expect("the caller's credential must win the authorization slot, alone");
    assert_eq!(tools.len(), 1);
}

/// A server forwarding nothing still gets the gateway's own credential and
/// nothing else — the default every registered server keeps.
#[tokio::test]
async fn without_a_forward_the_gateway_bearer_is_still_the_only_credential() {
    let addr =
        spawn_echo_server_requiring_sole_authorization("Bearer gateway-held-secret".to_string())
            .await;

    let upstream =
        McpUpstream::new(format!("http://{addr}/mcp")).with_bearer("gateway-held-secret");

    let bridge = EphemeralBridge::new(upstream);
    let tools = bridge.list_tools().await.expect("gateway bearer unchanged");
    assert_eq!(tools.len(), 1);
}

/// A forwarded value never reaches a log through `Debug`, which the
/// connect path formats on error — it may be the caller's own credential.
#[test]
fn a_forwarded_value_is_redacted_in_debug() {
    let upstream = McpUpstream::new("http://x/mcp")
        .with_forwarded_client_headers(headers(&[("x-user-jwt", "eyJhbGciOi.caller")]));
    let rendered = format!("{upstream:?}");
    assert!(
        rendered.contains("x-user-jwt"),
        "the slot stays diagnosable: {rendered}"
    );
    assert!(
        !rendered.contains("eyJhbGciOi.caller"),
        "the value must not print: {rendered}"
    );
}

/// Header name/value pairs for the forward, as the gateway resolves them.
fn headers(pairs: &[(&str, &str)]) -> Vec<(http::HeaderName, http::HeaderValue)> {
    pairs
        .iter()
        .map(|(k, v)| {
            (
                http::HeaderName::try_from(*k).expect("header name"),
                http::HeaderValue::from_str(v).expect("header value"),
            )
        })
        .collect()
}
