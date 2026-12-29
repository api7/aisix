//! The per-server `protocol_version` bridge contract (AISIX-Cloud#1151):
//!
//! - `protocol_version: "2026-07-28"` opens the upstream session with the
//!   handshake-free `server/discover` lifecycle — the only way to reach a
//!   server that no longer answers `initialize`.
//! - The selection is EXPLICIT in both directions: a modern-only server
//!   under the default (legacy handshake) config fails visibly, and a
//!   legacy server under the `2026-07-28` config fails visibly. No probe,
//!   no silent cross-generation fallback — automatic bridging is how
//!   version/session context ends up crossing the protocol boundary (the
//!   open bug class in auto-bridging gateways).
//! - Downstream context never crosses to the upstream: the bridge opens
//!   its own session, so the caller's `Authorization`, session id, and
//!   protocol version header are absent from upstream requests by
//!   construction — pinned here against a header-capturing upstream.
//! - A stateful legacy upstream receives the COMPLETE handshake sequence
//!   (`initialize` → `notifications/initialized` → operation) on every
//!   bridge session.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use aisix_mcp::{
    streamable_http_service, EphemeralBridge, McpBridge, McpGateway, McpProtocol, McpUpstream,
    RmcpBridge,
};
use axum::extract::State;
use axum::response::IntoResponse;

/// Which generation the stub upstream speaks.
#[derive(Clone, Copy, PartialEq)]
enum StubGeneration {
    /// Answers `initialize` (optionally minting a session id); rejects
    /// `server/discover` with JSON-RPC method-not-found.
    Legacy { stateful: bool },
    /// Answers `server/discover` and stateless operations; rejects
    /// `initialize` with JSON-RPC method-not-found.
    ModernOnly,
}

#[derive(Default)]
struct StubRecorder {
    initialize: AtomicUsize,
    discover: AtomicUsize,
    /// JSON-RPC method sequence, in arrival order.
    sequence: Mutex<Vec<String>>,
    /// `params.protocolVersion` of every `initialize`, in arrival order.
    initialize_versions: Mutex<Vec<String>>,
    /// Headers seen on the most recent `tools/call`.
    call_headers: Mutex<Vec<(String, String)>>,
}

#[derive(Clone)]
struct Stub {
    generation: StubGeneration,
    recorder: Arc<StubRecorder>,
}

async fn stub_mcp(
    State(stub): State<Stub>,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let message: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return (axum::http::StatusCode::BAD_REQUEST, "not json").into_response(),
    };
    let method = message["method"].as_str().unwrap_or_default().to_string();
    let id = message["id"].clone();
    // A STATEFUL legacy server enforces its session: every post-initialize
    // request must carry the exact minted id, or the sequence test would
    // pass even if the bridge dropped the session header entirely.
    if let StubGeneration::Legacy { stateful: true } = stub.generation {
        if method != "initialize" {
            let session = headers.get("mcp-session-id").and_then(|v| v.to_str().ok());
            if session != Some("sess-legacy-1") {
                return (
                    axum::http::StatusCode::NOT_FOUND,
                    format!("missing or wrong session id on {method}: {session:?}"),
                )
                    .into_response();
            }
        }
    }
    stub.recorder
        .sequence
        .lock()
        .expect("sequence lock")
        .push(method.clone());
    let respond = |result: serde_json::Value| {
        (
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            serde_json::json!({ "jsonrpc": "2.0", "id": id.clone(), "result": result }).to_string(),
        )
            .into_response()
    };
    let method_not_found = |what: &str| {
        (
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": id.clone(),
                "error": { "code": -32601, "message": format!("method not found: {what}") }
            })
            .to_string(),
        )
            .into_response()
    };
    match method.as_str() {
        "initialize" => {
            stub.recorder.initialize.fetch_add(1, Ordering::SeqCst);
            stub.recorder
                .initialize_versions
                .lock()
                .expect("versions lock")
                .push(
                    message["params"]["protocolVersion"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                );
            match stub.generation {
                StubGeneration::ModernOnly => method_not_found("initialize"),
                StubGeneration::Legacy { stateful } => {
                    let result = serde_json::json!({
                        "protocolVersion": "2025-11-25",
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "stub", "version": "0.0.0" },
                    });
                    if stateful {
                        (
                            [
                                (axum::http::header::CONTENT_TYPE, "application/json"),
                                (
                                    axum::http::HeaderName::from_static("mcp-session-id"),
                                    "sess-legacy-1",
                                ),
                            ],
                            serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": result })
                                .to_string(),
                        )
                            .into_response()
                    } else {
                        respond(result)
                    }
                }
            }
        }
        "server/discover" => {
            stub.recorder.discover.fetch_add(1, Ordering::SeqCst);
            match stub.generation {
                StubGeneration::Legacy { .. } => method_not_found("server/discover"),
                StubGeneration::ModernOnly => respond(serde_json::json!({
                    "resultType": "complete",
                    "supportedVersions": ["2026-07-28"],
                    "capabilities": { "tools": {} },
                    "ttlMs": 0,
                    "cacheScope": "private",
                })),
            }
        }
        "notifications/initialized" => axum::http::StatusCode::ACCEPTED.into_response(),
        "tools/list" => respond(serde_json::json!({
            "tools": [{
                "name": "echo",
                "description": "echo",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "region": { "type": "string", "x-mcp-header": "Region" },
                    },
                },
            }],
        })),
        "tools/call"
            if message["params"]["arguments"]["region"].is_string()
                && !headers.contains_key("mcp-param-region") =>
        {
            (
                axum::http::StatusCode::BAD_REQUEST,
                [(axum::http::header::CONTENT_TYPE, "application/json")],
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32020, "message": "missing Mcp-Param-Region header" },
                })
                .to_string(),
            )
                .into_response()
        }
        "tools/call" => {
            let mut seen = stub
                .recorder
                .call_headers
                .lock()
                .expect("call_headers lock");
            *seen = headers
                .iter()
                .map(|(name, value)| {
                    (
                        name.as_str().to_ascii_lowercase(),
                        String::from_utf8_lossy(value.as_bytes()).into_owned(),
                    )
                })
                .collect();
            respond(serde_json::json!({
                "content": [{ "type": "text", "text": "ok" }],
                "isError": false,
            }))
        }
        other => (
            axum::http::StatusCode::BAD_REQUEST,
            format!("unexpected method {other}"),
        )
            .into_response(),
    }
}

async fn spawn_stub(generation: StubGeneration) -> (SocketAddr, Arc<StubRecorder>) {
    let recorder = Arc::new(StubRecorder::default());
    let stub = Stub {
        generation,
        recorder: Arc::clone(&recorder),
    };
    let app = axum::Router::new()
        .route("/mcp", axum::routing::post(stub_mcp))
        .with_state(stub);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    (addr, recorder)
}

/// `protocol_version: "2026-07-28"` reaches a modern-only upstream:
/// handshake-free startup, list + call work, and `initialize` is never
/// attempted.
#[tokio::test]
async fn modern_only_upstream_works_with_the_dated_protocol_version() {
    let (addr, recorder) = spawn_stub(StubGeneration::ModernOnly).await;
    let upstream =
        McpUpstream::new(format!("http://{addr}/mcp")).with_protocol(McpProtocol::V20260728);
    let bridge = RmcpBridge::connect(&upstream)
        .await
        .expect("discover-lifecycle connect");

    let tools = bridge.list_tools().await.expect("list tools");
    assert_eq!(tools[0].name, "echo");
    let result = bridge
        .call_tool("echo", serde_json::json!({}))
        .await
        .expect("call tool");
    assert!(!result.is_error);

    assert_eq!(
        recorder.initialize.load(Ordering::SeqCst),
        0,
        "a 2026-07-28 session must never attempt the legacy handshake"
    );
    assert!(recorder.discover.load(Ordering::SeqCst) >= 1);
}

/// An argument the tool's schema marks with `x-mcp-header` reaches the server
/// in its header too, on a connection that never listed the tools.
#[tokio::test]
async fn an_argument_marked_for_a_header_is_sent_in_it() {
    let (addr, recorder) = spawn_stub(StubGeneration::ModernOnly).await;
    let bridge = EphemeralBridge::new(
        McpUpstream::new(format!("http://{addr}/mcp")).with_protocol(McpProtocol::V20260728),
    );
    let result = bridge
        .call_tool("echo", serde_json::json!({ "region": "eu" }))
        .await
        .expect("call tool");
    assert!(!result.is_error);
    assert!(recorder
        .call_headers
        .lock()
        .unwrap()
        .contains(&("mcp-param-region".to_string(), "eu".to_string())));

    // A tool that asks for no header costs no listing.
    recorder.sequence.lock().unwrap().clear();
    bridge
        .call_tool("echo", serde_json::json!({}))
        .await
        .expect("call tool");
    assert!(!recorder
        .sequence
        .lock()
        .unwrap()
        .contains(&"tools/list".to_string()));
}

/// A modern-only upstream under the DEFAULT (legacy handshake) config
/// fails visibly at connect — and the bridge does not secretly probe
/// `server/discover` to save it.
#[tokio::test]
async fn modern_only_upstream_fails_visibly_under_default_config() {
    let (addr, recorder) = spawn_stub(StubGeneration::ModernOnly).await;
    let result = RmcpBridge::connect(&McpUpstream::new(format!("http://{addr}/mcp"))).await;
    assert!(
        result.is_err(),
        "a modern-only server must fail the legacy handshake visibly"
    );
    assert_eq!(
        recorder.discover.load(Ordering::SeqCst),
        0,
        "the legacy lifecycle must not silently probe server/discover"
    );
}

/// A legacy upstream under the `2026-07-28` config fails visibly — no
/// silent fallback to the `initialize` handshake.
#[tokio::test]
async fn legacy_upstream_fails_visibly_under_modern_config_without_fallback() {
    let (addr, recorder) = spawn_stub(StubGeneration::Legacy { stateful: false }).await;
    let upstream =
        McpUpstream::new(format!("http://{addr}/mcp")).with_protocol(McpProtocol::V20260728);
    let result = RmcpBridge::connect(&upstream).await;
    assert!(
        result.is_err(),
        "a legacy server must fail the discover lifecycle visibly"
    );
    assert_eq!(
        recorder.initialize.load(Ordering::SeqCst),
        0,
        "the discover lifecycle must not silently fall back to initialize"
    );
}

/// Drive one modern downstream `tools/call` through the full gateway chain
/// and return the headers the upstream saw.
async fn upstream_headers_after_gateway_call(
    stub_addr: SocketAddr,
    recorder: &StubRecorder,
) -> Vec<(String, String)> {
    let bridge = EphemeralBridge::new(McpUpstream::new(format!("http://{stub_addr}/mcp")));
    let gateway = McpGateway::new([("alpha".to_string(), Arc::new(bridge) as Arc<dyn McpBridge>)]);
    let app = axum::Router::new().nest_service("/mcp", streamable_http_service(gateway, 0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind gateway port");
    let gw_addr = listener.local_addr().expect("gateway addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve gateway");
    });

    // A modern (2026-07-28) downstream caller carrying context that must
    // NOT cross to the upstream: an API credential, a stale session id,
    // and its own protocol version header.
    let response = reqwest::Client::new()
        .post(format!("http://{gw_addr}/mcp"))
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .header("authorization", "Bearer sk-DOWNSTREAM-SECRET")
        .header("mcp-session-id", "downstream-session-1")
        .header("mcp-protocol-version", "2026-07-28")
        .header("mcp-method", "tools/call")
        .header("mcp-name", "alpha__echo")
        .body(
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "alpha__echo",
                    "arguments": {},
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "io.modelcontextprotocol/clientInfo": {
                            "name": "ctx-test", "version": "0.0.0"
                        },
                        "io.modelcontextprotocol/clientCapabilities": {},
                    }
                }
            })
            .to_string(),
        )
        .send()
        .await
        .expect("send");
    assert_eq!(response.status(), 200, "{}", response.text().await.unwrap());

    recorder
        .call_headers
        .lock()
        .expect("call_headers lock")
        .clone()
}

/// Downstream `Authorization`, session id, and protocol version never
/// cross the protocol boundary: the bridge opens its own upstream session
/// with its own negotiated context.
#[tokio::test]
async fn downstream_context_never_crosses_to_the_upstream() {
    let (stub_addr, recorder) = spawn_stub(StubGeneration::Legacy { stateful: false }).await;
    let headers = upstream_headers_after_gateway_call(stub_addr, &recorder).await;

    // Collect EVERY value per name: a duplicated header (bridge's own plus
    // a forwarded downstream copy) must fail, not hide behind first-match.
    let values = |name: &str| -> Vec<&str> {
        headers
            .iter()
            .filter(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
            .collect()
    };
    assert!(
        values("authorization").is_empty(),
        "the caller's credential must never be forwarded (upstream auth is \
         gateway-held): {headers:?}"
    );
    assert!(
        values("mcp-session-id").is_empty(),
        "a downstream session id must never leak into the upstream session: {headers:?}"
    );
    let versions = values("mcp-protocol-version");
    assert!(
        !versions.contains(&"2026-07-28"),
        "the downstream protocol version must not be mirrored upstream — the \
         bridge negotiated its own (legacy) session: {headers:?}"
    );
}

/// The full user-facing chain for the new field: a registered row carrying
/// `protocol_version: "2026-07-28"` — the exact wire value a control plane
/// writes — is deserialized, loaded through `from_snapshot_scoped`, and
/// reaches a modern-only upstream through the production bridge. Pins
/// deserialization → snapshot → lifecycle selection in one, so no single
/// link of the mapping can be reverted silently.
#[tokio::test]
async fn snapshot_row_with_protocol_version_reaches_modern_only_upstream() {
    let (stub_addr, recorder) = spawn_stub(StubGeneration::ModernOnly).await;
    let server: aisix_core::McpServer = serde_json::from_value(serde_json::json!({
        "name": "modern",
        "url": format!("http://{stub_addr}/mcp"),
        "protocol_version": "2026-07-28",
    }))
    .expect("valid mcp_servers row");
    let snapshot = aisix_core::AisixSnapshot::new();
    snapshot
        .mcp_servers
        .insert(aisix_core::ResourceEntry::new("mcp-modern", server, 1));
    let gateway = McpGateway::from_snapshot_scoped(&snapshot, "modern")
        .expect("scoped gateway over the registered row");
    let app = axum::Router::new().nest_service("/mcp", streamable_http_service(gateway, 0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind gateway port");
    let gw_addr = listener.local_addr().expect("gateway addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve gateway");
    });

    // Downstream generation is independent of the upstream lifecycle: a
    // plain stateless legacy call is enough to force one bridge session.
    let response = reqwest::Client::new()
        .post(format!("http://{gw_addr}/mcp"))
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .body(
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": { "name": "echo", "arguments": {} }
            })
            .to_string(),
        )
        .send()
        .await
        .expect("send");
    assert_eq!(response.status(), 200, "{}", response.text().await.unwrap());

    assert_eq!(
        recorder.initialize.load(Ordering::SeqCst),
        0,
        "the configured revision must select the discover lifecycle end to end"
    );
    assert!(recorder.discover.load(Ordering::SeqCst) >= 1);
}

/// A stateful legacy upstream sees the COMPLETE handshake sequence for the
/// bridge's session — never a bare `tools/call` riding on a session the
/// upstream doesn't have.
#[tokio::test]
async fn stateful_legacy_upstream_receives_the_full_handshake_sequence() {
    let (stub_addr, recorder) = spawn_stub(StubGeneration::Legacy { stateful: true }).await;
    let _ = upstream_headers_after_gateway_call(stub_addr, &recorder).await;

    let sequence = recorder.sequence.lock().expect("sequence lock").clone();
    assert_eq!(
        sequence,
        vec![
            "initialize".to_string(),
            "notifications/initialized".to_string(),
            "tools/call".to_string(),
        ],
        "every bridge session must run the full legacy lifecycle"
    );
}

/// An upstream that answers `server/discover` with a plain HTTP 4xx (a wrong
/// path, say) is reported by that status, as the same failure under the
/// legacy handshake is — not as an in-band JSON-RPC error.
#[tokio::test]
async fn discover_rejected_with_http_404_reports_the_status() {
    let app = axum::Router::new().route(
        "/mcp",
        axum::routing::post(|| async { (axum::http::StatusCode::NOT_FOUND, "no such endpoint") }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    let upstream =
        McpUpstream::new(format!("http://{addr}/mcp")).with_protocol(McpProtocol::V20260728);
    let error = match RmcpBridge::connect(&upstream).await {
        Ok(_) => panic!("a 404 must fail the connect"),
        Err(error) => error,
    };
    assert_eq!(
        error.tool_call_failure(),
        Some(aisix_mcp::ToolCallFailure::UpstreamStatus(404)),
        "{error}"
    );
}

/// The default (handshake) lifecycle asks the upstream for `2025-11-25`, a
/// revision that has an `initialize` handshake — never the SDK's newest
/// version, which has none and would move the session onto the stateless
/// lifecycle if the upstream echoed it.
#[tokio::test]
async fn legacy_handshake_requests_2025_11_25() {
    let (addr, recorder) = spawn_stub(StubGeneration::Legacy { stateful: false }).await;
    RmcpBridge::connect(&McpUpstream::new(format!("http://{addr}/mcp")))
        .await
        .expect("legacy upstream connects under the default config");
    assert_eq!(
        *recorder.initialize_versions.lock().expect("versions lock"),
        vec!["2025-11-25".to_string()]
    );
}
