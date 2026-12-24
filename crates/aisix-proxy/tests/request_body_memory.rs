//! Bytes the gateway holds per byte of request body while a proxied request
//! waits on its upstream.
//!
//! A request carrying tens of MB of base64 images is sent through the real
//! router to a mock upstream that reads the whole body, discards it, and
//! then withholds its response. While it withholds, the process's live heap
//! (counted by the allocator below, by allocated size) is compared with what
//! it was before the request body existed. Everything the gateway keeps for
//! that one request — the parsed request it retries from, the outbound body,
//! any copy in between — shows up in the difference, so the ratio to the
//! body length is the in-flight multiplier.
//!
//! A request whose JSON holds many small values takes far more than its text
//! once parsed, which the gateway estimates before it parses one
//! (`json_admission`). The same allocator checks the estimate against the most
//! memory each route holds for such a request.
//!
//! The counter is process-wide, so two measurements must never overlap: the
//! tests here take turns ([`TURN`]).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use aisix_core::models::Adapter;
use aisix_core::resource::ResourceEntry;
use aisix_core::snapshot::SnapshotHandle;
use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
use aisix_gateway::Hub;
use aisix_provider_anthropic::AnthropicBridge;
use aisix_provider_azure_openai::AzureOpenAiBridge;
use aisix_provider_bedrock::BedrockBridge;
use aisix_provider_openai::OpenAiBridge;
use aisix_provider_vertex::VertexBridge;
use aisix_proxy::{build_router, JsonMemory, ProxyState};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::response::IntoResponse;
use axum::Router;
use futures::StreamExt;
use tokio::sync::{mpsc, watch};
use tower::ServiceExt;

struct CountingAllocator;

static LIVE: AtomicIsize = AtomicIsize::new(0);
/// The highest `LIVE` has been since it was last reset.
static PEAK: AtomicIsize = AtomicIsize::new(0);

/// Count a buffer that grows beside the one it moves to: an allocator that
/// cannot extend it in place holds both at once.
static COUNT_MOVES: AtomicBool = AtomicBool::new(false);
/// Held by the test that is measuring.
static TURN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

thread_local! {
    /// Set on the mock upstream's own threads: its connection buffers are
    /// not the gateway's.
    static UNCOUNTED: Cell<bool> = const { Cell::new(false) };
}

fn count(delta: isize) {
    if !UNCOUNTED.with(Cell::get) {
        let now = LIVE.fetch_add(delta, Ordering::Relaxed) + delta;
        PEAK.fetch_max(now, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_MOVES.load(Ordering::Relaxed) {
            count(new_size as isize);
            count(-(layout.size() as isize));
        } else {
            count(new_size as isize - layout.size() as isize);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}

/// Room above the bound for bookkeeping. Every whole extra copy of the
/// request costs a full 1.0.
const MARGIN: f64 = 0.1;

const PK_ID: &str = "11111111-1111-1111-1111-111111111111";
const ANTHROPIC_PK_ID: &str = "22222222-2222-2222-2222-222222222222";

/// A mock upstream that consumes each request body chunk by chunk without
/// keeping it, reports how many bytes it read, and — while the test holds
/// it — answers only once released. It runs on a runtime of its own whose
/// threads the allocator does not count.
struct HeldUpstream {
    base: String,
    received: mpsc::UnboundedReceiver<usize>,
    hold: watch::Sender<bool>,
    streaming: Arc<AtomicBool>,
    /// Whether a stream reports no usage, which leaves the counting of its
    /// tokens to the gateway.
    unmetered: Arc<AtomicBool>,
    stream_hold: watch::Sender<bool>,
    /// How many of the next calls are answered at once, without being
    /// held or reported — the calls a request makes before the one being
    /// measured.
    pass: Arc<AtomicUsize>,
}

fn start_upstream() -> HeldUpstream {
    let (tx, received) = mpsc::unbounded_channel();
    let (hold, held) = watch::channel(true);
    let (stream_hold, stream_held) = watch::channel(true);
    let streaming = Arc::new(AtomicBool::new(false));
    let unmetered = Arc::new(AtomicBool::new(false));
    let pass = Arc::new(AtomicUsize::new(0));
    let app = Router::new().fallback({
        let pass = pass.clone();
        let streaming = streaming.clone();
        let unmetered = unmetered.clone();
        move |req: Request<Body>| {
            let tx = tx.clone();
            let mut held = held.clone();
            let mut stream_held = stream_held.clone();
            let streaming = streaming.clone();
            let unmetered = unmetered.clone();
            let pass = pass.clone();
            async move {
                let path = req.uri().path().to_string();
                let sse = req
                    .headers()
                    .get("accept")
                    .is_some_and(|v| v.as_bytes() == b"text/event-stream");
                let mut body = req.into_body().into_data_stream();
                let mut n = 0usize;
                while let Some(chunk) = body.next().await {
                    n += chunk.expect("upstream body chunk").len();
                }
                drop(body);
                let passed = pass
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |p| p.checked_sub(1))
                    .is_ok();
                if !passed {
                    let _ = tx.send(n);
                    let _ = held.wait_for(|holding| !*holding).await;
                }
                if streaming.load(Ordering::SeqCst) {
                    let (first, last) = if path.ends_with("/messages") {
                        (SSE_MESSAGES_START, SSE_MESSAGES_END)
                    } else if path.ends_with("/responses") {
                        (SSE_RESPONSES_START, SSE_RESPONSES_END)
                    } else if path.ends_with(":streamGenerateContent") {
                        (SSE_GEMINI_START, SSE_GEMINI_END)
                    } else {
                        let first = SSE_CHAT_RESPONSE.find("\n\n").unwrap() + 2;
                        SSE_CHAT_RESPONSE.split_at(first)
                    };
                    let [first, last] = [first, last].map(|sse| {
                        bytes::Bytes::from(if unmetered.load(Ordering::SeqCst) {
                            without_usage(sse)
                        } else {
                            sse.to_string()
                        })
                    });
                    let stream = async_stream::stream! {
                        yield Ok::<_, std::io::Error>(first);
                        stream_held
                            .wait_for(|holding| !*holding)
                            .await
                            .expect("stream hold control channel closed");
                        yield Ok(last);
                    };
                    axum::response::Response::builder()
                        .header("content-type", "text/event-stream")
                        .body(Body::from_stream(stream))
                        .unwrap()
                } else if sse {
                    axum::response::Response::builder()
                        .header("content-type", "text/event-stream")
                        .body(Body::from(SSE_CHAT_RESPONSE))
                        .unwrap()
                } else {
                    axum::Json(upstream_response(&path)).into_response()
                }
            }
        }
    });
    let app = app
        .route("/mcp", axum::routing::post(tool_server))
        .route("/v1/compress", axum::routing::post(compressor));
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        UNCOUNTED.with(|u| u.set(true));
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                axum::serve(listener, app).await.unwrap()
            })
    });
    HeldUpstream {
        base: format!("http://{addr}"),
        received,
        hold,
        streaming,
        unmetered,
        stream_hold,
        pass,
    }
}

const SSE_RESPONSES_START: &str = concat!(
    "event: response.created\ndata: {\"type\":\"response.created\",",
    "\"response\":{\"id\":\"resp_stream\",\"status\":\"in_progress\"}}\n\n",
);
const SSE_RESPONSES_END: &str = concat!(
    "event: response.completed\ndata: {\"type\":\"response.completed\",",
    "\"response\":{\"id\":\"resp_stream\",\"status\":\"completed\",",
    "\"output\":[],\"usage\":{\"input_tokens\":2,\"output_tokens\":1,\"total_tokens\":3}}}\n\n",
);
const SSE_MESSAGES_START: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{",
    "\"id\":\"msg_stream\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],",
    "\"model\":\"claude-sonnet-4-5\",\"usage\":{\"input_tokens\":2,\"output_tokens\":0}}}\n\n",
);
const SSE_MESSAGES_END: &str = concat!(
    "event: message_delta\ndata: {\"type\":\"message_delta\",",
    "\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
);

const SSE_GEMINI_START: &str = concat!(
    "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"o\"}]}}],",
    "\"usageMetadata\":{}}\n\n",
);
const SSE_GEMINI_END: &str = concat!(
    "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"k\"}]},",
    "\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":2,",
    "\"candidatesTokenCount\":1,\"totalTokenCount\":3}}\n\n",
);

/// `sse` with its token counts left out.
fn without_usage(sse: &str) -> String {
    let mut rest = sse;
    let mut out = String::new();
    while let Some(at) = rest.find("\"usage") {
        let counts = at + rest[at..].find('{').unwrap() + 1;
        out.push_str(&rest[..counts]);
        rest = &rest[counts + rest[counts..].find('}').unwrap()..];
    }
    out + rest
}

const SSE_CHAT_RESPONSE: &str = concat!(
    "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",",
    "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
    "\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n",
    "data: [DONE]\n\n",
);

/// An MCP server, as far as one `tools/call` needs it.
async fn tool_server(axum::Json(call): axum::Json<serde_json::Value>) -> axum::response::Response {
    let result = match call["method"].as_str() {
        Some("initialize") => serde_json::json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tools", "version": "1"}
        }),
        Some("tools/list") => serde_json::json!({
            "tools": [{"name": "t", "inputSchema": {"type": "object"}}]
        }),
        Some("tools/call") => serde_json::json!({"content": [{"type": "text", "text": "ok"}]}),
        _ => return StatusCode::ACCEPTED.into_response(),
    };
    axum::Json(serde_json::json!({"jsonrpc": "2.0", "id": call["id"], "result": result}))
        .into_response()
}

/// A service that compresses requests and finds nothing to leave out, so
/// what it returns is as large as what it was sent.
async fn compressor(
    axum::Json(request): axum::Json<serde_json::Value>,
) -> axum::Json<serde_json::Value> {
    let part = &request["messages"][0]["content"][0];
    let shape = if request.get("contents").is_some() {
        "gemini"
    } else if request.get("input").is_some() {
        "openai_responses"
    } else if part.is_object() && part.get("type").is_none() {
        "converse"
    } else {
        "messages"
    };
    axum::Json(serde_json::json!({
        "body": request, "wire_shape": shape, "turn_id": "turn-1", "obligations": [],
        "tokens_before": 2, "tokens_after": 2,
    }))
}

fn upstream_response(path: &str) -> serde_json::Value {
    if path.ends_with(":generateContent") {
        serde_json::json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "ok"}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3}
        })
    } else if path.ends_with(":countTokens") {
        serde_json::json!({"totalTokens": 2})
    } else if path.ends_with("/count_tokens") || path.ends_with("/input_tokens") {
        serde_json::json!({"object": "response.input_tokens", "input_tokens": 2})
    } else if path.ends_with(":predict") {
        serde_json::json!({
            "predictions": [{"embeddings": {"values": [0.1], "statistics": {"token_count": 2}}}]
        })
    } else if path.ends_with("/converse") {
        serde_json::json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 2, "outputTokens": 1, "totalTokens": 3},
            "metrics": {"latencyMs": 1}
        })
    } else if path.ends_with("/decisions") {
        serde_json::json!({
            "model": "gpt-4o",
            "answers": [{"type": "predicate", "name": "a", "probability": 0.5}],
            "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}
        })
    } else if path.ends_with("/videos") {
        serde_json::json!({"id": "video_1", "object": "video", "status": "queued"})
    } else if path.ends_with("/files") || path.ends_with("/batches") || path.ends_with("/jobs") {
        serde_json::json!({"id": "file-1", "object": "file", "status": "validating"})
    } else if path.ends_with("/messages") {
        serde_json::json!({
            "id": "msg_upstream",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 2, "output_tokens": 1}
        })
    } else if path.ends_with("/responses") {
        serde_json::json!({
            "id": "resp_upstream",
            "object": "response",
            "status": "completed",
            "model": "gpt-4o",
            "output": [{
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}]
            }],
            "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}
        })
    } else if path.ends_with("/embeddings") {
        serde_json::json!({
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2}
        })
    } else {
        serde_json::json!({
            "id": "cmpl-upstream",
            "object": "chat.completion",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
        })
    }
}

fn snapshot(api_base: &str, capture_content: bool) -> AisixSnapshot {
    let snap = AisixSnapshot::new();
    for (pk_id, provider) in [(PK_ID, "openai"), (ANTHROPIC_PK_ID, "anthropic")] {
        let pk: aisix_core::ProviderKey = serde_json::from_str(&format!(
            r#"{{"display_name":"{provider}-up","api_key":"sk-upstream","api_base":"{api_base}","provider":"{provider}","adapter":"{provider}"}}"#
        ))
        .unwrap();
        snap.provider_keys.insert(ResourceEntry::new(pk_id, pk, 1));
    }
    for (id, name, provider, upstream, pk_id) in [
        ("model-chat", "vision", "openai", "gpt-4o", PK_ID),
        (
            "model-embed",
            "embedder",
            "openai",
            "text-embedding-3-small",
            PK_ID,
        ),
        (
            "model-claude",
            "claude",
            "anthropic",
            "claude-sonnet-4-5",
            ANTHROPIC_PK_ID,
        ),
        ("model-rerank", "reranker", "openai", "rerank-v3", PK_ID),
        ("model-speech", "speaker", "openai", "tts-1", PK_ID),
        ("model-chat-b", "vision-b", "openai", "gpt-4o-mini", PK_ID),
    ] {
        let model: Model = serde_json::from_str(&format!(
            r#"{{"display_name":"{name}","provider":"{provider}","model_name":"{upstream}","provider_key_id":"{pk_id}"}}"#
        ))
        .unwrap();
        snap.models.insert(ResourceEntry::new(id, model, 1));
    }
    let key: ApiKey = serde_json::from_str(&format!(
        r#"{{"key_hash":"{}","allowed_models":["vision","embedder","claude","reranker","speaker","effort","panel"]}}"#,
        ApiKey::hash_bearer("sk-caller")
    ))
    .unwrap();
    snap.apikeys.insert(ResourceEntry::new("key-1", key, 1));
    // A model whose effort mapping rewrites every request it serves.
    let effort: Model = serde_json::from_str(&format!(
        r#"{{"display_name":"effort","provider":"openai","model_name":"gpt-4o","provider_key_id":"{PK_ID}","effort_mapping":{{"":"low"}}}}"#
    ))
    .unwrap();
    snap.models
        .insert(ResourceEntry::new("model-effort", effort, 1));
    let panel: Model = serde_json::from_str(
        r#"{"display_name":"panel","ensemble":{"panel":[{"model":"vision"},{"model":"vision-b"}],"judge":{"model":"vision"}}}"#,
    )
    .unwrap();
    snap.models
        .insert(ResourceEntry::new("model-panel", panel, 1));
    // An exporter that captures full content, so every route also builds
    // its captured prompt: that copy must not be held across the wait
    // either. Nothing is delivered — the proxy only reads the setting.
    let exporter: aisix_core::models::ObservabilityExporter = serde_json::from_str(
        r#"{"name":"capture","enabled":true,"kind":"otlp_http","endpoint":"http://127.0.0.1:9/v1/traces","content_mode":"full","content_max_bytes":1048576}"#,
    )
    .unwrap();
    if capture_content {
        snap.observability_exporters
            .insert(ResourceEntry::new("exporter-1", exporter, 1));
    }
    snap
}

fn router(api_base: &str, capture_content: bool) -> Router {
    build_router(state(snapshot(api_base, capture_content)))
}

fn state(snapshot: AisixSnapshot) -> ProxyState {
    let hub = Arc::new(Hub::new());
    hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
    hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
    hub.register_family(Adapter::Openai, Arc::new(OpenAiBridge::new()));
    hub.register_family(Adapter::AzureOpenai, Arc::new(AzureOpenAiBridge::new()));
    hub.register_family(Adapter::Vertex, Arc::new(VertexBridge::new()));
    hub.register_family(Adapter::Bedrock, Arc::new(BedrockBridge::new()));
    let cfg = ProxyConfig {
        addr: "127.0.0.1:0".into(),
        request_body_limit_bytes: 256 * 1024 * 1024,
        real_ip: Default::default(),
        request_id: Default::default(),
        url_rewrites: Vec::new(),
        expose_debug_headers: false,
        tls: None,
        listeners: Vec::new(),
        thread_per_core: None,
        workers: Some(1),
    };
    // A thread that estimates tokens loads a tokenizer of its own. With one
    // such thread that happens once, not in the middle of any measurement.
    aisix_proxy::configure_estimate_pool(&cfg);
    ProxyState::new(SnapshotHandle::new(snapshot), hub, &cfg).without_cache()
}

/// Base64 text of `len` bytes that no allocator or parser can share with
/// another image: every image differs. Each blob is a rotation of one random
/// pool, so it is built by copying rather than character by character.
fn base64_blob(len: usize, seed: usize) -> String {
    static POOL: OnceLock<String> = OnceLock::new();
    let pool = POOL.get_or_init(|| random_base64(LARGE.1));
    // Prime stride: distinct offsets, so distinct blobs, for every seed a
    // request uses.
    let mut start = seed * 7919 % pool.len();
    let mut blob = String::with_capacity(len);
    while blob.len() < len {
        let take = (len - blob.len()).min(pool.len() - start);
        blob.push_str(&pool[start..start + take]);
        start = 0;
    }
    blob
}

fn random_base64(len: usize) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ALPHABET[(x % 64) as usize] as char
        })
        .collect()
}

/// Stands in a body template for one blob; `fill` replaces each with its own.
const SLOT: &str = "<blob>";

/// Serializes `template`, then replaces each `SLOT` in turn with the next of
/// `bulk`. Base64 needs no JSON escaping, so the bulk is copied instead of
/// serialized, which an unoptimised test build takes seconds over per 21 MB
/// request. Built up piece by piece from an empty string, like
/// `Value::to_string`, so the body's spare capacity — which the gateway
/// keeps with the bytes it is handed, and the bounds count — is the same.
fn fill(template: serde_json::Value, bulk: impl IntoIterator<Item = String>) -> String {
    let template = template.to_string();
    let mut bulk = bulk.into_iter();
    let mut body = String::new();
    for (n, piece) in template.split(SLOT).enumerate() {
        if n > 0 {
            body.push_str(&bulk.next().expect("a blob for every slot"));
        }
        body.push_str(piece);
    }
    body
}

/// `count` distinct blobs of `bytes` each.
fn blobs(count: usize, bytes: usize) -> impl Iterator<Item = String> {
    (0..count).map(move |i| base64_blob(bytes, i))
}

/// Builds a request body of `(blocks, bytes per block)`.
type BodyFn = fn((usize, usize)) -> String;

/// The measured request: 16 images of 1.3 MB base64 each (~21 MB).
const LARGE: (usize, usize) = (16, 1_300_000);
/// The same request shape at a size where only per-request overhead —
/// connection buffers, task state — shows, subtracted from the large one.
const SMALL: (usize, usize) = (1, 1_000);

fn chat_body(size: (usize, usize)) -> String {
    chat_body_for("vision", size)
}

/// Content as an array of text blocks: the text is the blocks' own, not
/// also a separate string beside them.
fn chat_text_blocks_body((blocks, block_bytes): (usize, usize)) -> String {
    let content: Vec<_> = (0..blocks)
        .map(|_| serde_json::json!({"type": "text", "text": SLOT}))
        .collect();
    fill(
        serde_json::json!({"model": "vision", "messages": [{"role": "user", "content": content}]}),
        blobs(blocks, block_bytes),
    )
}

/// A streaming request to the ensemble: the panel answers buffered, then
/// the judge streams. Text content, since the judge's prompt renders the
/// caller's messages as text.
fn streaming_ensemble_body((blocks, block_bytes): (usize, usize)) -> String {
    let content: Vec<_> = (0..blocks)
        .map(|_| serde_json::json!({"type": "text", "text": SLOT}))
        .collect();
    fill(
        serde_json::json!({
            "model": "panel",
            "stream": true,
            "messages": [{"role": "user", "content": content}]
        }),
        blobs(blocks, block_bytes),
    )
}

fn effort_mapped_chat_body(size: (usize, usize)) -> String {
    chat_body_for("effort", size)
}

fn ensemble_body(size: (usize, usize)) -> String {
    chat_body_for("panel", size)
}

/// An Anthropic request addressed to the OpenAI model: translated into
/// the gateway's chat format for the OpenAI bridge on every attempt.
fn messages_to_openai_body(size: (usize, usize)) -> String {
    messages_body_for("vision", size)
}

/// A Responses request addressed to the Anthropic model, which does not
/// serve the Responses API: translated for the Anthropic bridge. That
/// bridge does not carry images across, so the bulk here is text.
fn responses_to_anthropic_body((parts, part_bytes): (usize, usize)) -> String {
    let content: Vec<_> = (0..parts)
        .map(|_| serde_json::json!({"type": "input_text", "text": SLOT}))
        .collect();
    fill(
        serde_json::json!({
            "model": "claude",
            "max_output_tokens": 64,
            "input": [{"role": "user", "content": content}]
        }),
        blobs(parts, part_bytes),
    )
}

/// An OpenAI-shape request addressed to the Anthropic model, so the
/// Anthropic bridge translates it into an owned Anthropic request. That
/// bridge does not carry images across, so the bulk here is text, sent as
/// plain string messages.
fn chat_to_anthropic_body((count, message_bytes): (usize, usize)) -> String {
    let messages: Vec<_> = (0..count)
        .map(|i| {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            serde_json::json!({"role": role, "content": SLOT})
        })
        .chain(std::iter::once(
            serde_json::json!({"role": "user", "content": "Summarise the above."}),
        ))
        .collect();
    fill(
        serde_json::json!({"model": "claude", "max_tokens": 64, "messages": messages}),
        blobs(count, message_bytes),
    )
}

fn chat_body_for(model: &str, (images, image_bytes): (usize, usize)) -> String {
    let mut content = vec![serde_json::json!({"type": "text", "text": "Describe these images."})];
    for _ in 0..images {
        content.push(serde_json::json!({
            "type": "image_url",
            "image_url": {"url": format!("data:image/jpeg;base64,{SLOT}")}
        }));
    }
    fill(
        serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": content}]
        }),
        blobs(images, image_bytes),
    )
}

fn messages_body(size: (usize, usize)) -> String {
    messages_body_for("claude", size)
}

fn messages_body_for(model: &str, (images, image_bytes): (usize, usize)) -> String {
    let mut content = vec![serde_json::json!({"type": "text", "text": "Describe these images."})];
    for _ in 0..images {
        content.push(serde_json::json!({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": SLOT}
        }));
    }
    fill(
        serde_json::json!({
            "model": model,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": content}]
        }),
        blobs(images, image_bytes),
    )
}

fn responses_body((images, image_bytes): (usize, usize)) -> String {
    let mut content =
        vec![serde_json::json!({"type": "input_text", "text": "Describe these images."})];
    for _ in 0..images {
        content.push(serde_json::json!({
            "type": "input_image",
            "image_url": format!("data:image/jpeg;base64,{SLOT}")
        }));
    }
    fill(
        serde_json::json!({
            "model": "vision",
            "input": [{"role": "user", "content": content}]
        }),
        blobs(images, image_bytes),
    )
}

fn rerank_body((documents, document_bytes): (usize, usize)) -> String {
    fill(
        serde_json::json!({"model": "reranker", "query": "which one?", "documents": vec![SLOT; documents]}),
        blobs(documents, document_bytes),
    )
}

fn speech_body((parts, part_bytes): (usize, usize)) -> String {
    // One string, written into the body whole: what the speech bounds
    // below are worked out for.
    let input: String = blobs(parts, part_bytes).collect();
    fill(
        serde_json::json!({"model": "speaker", "input": SLOT, "voice": "alloy"}),
        [input],
    )
}

fn embeddings_body((images, image_bytes): (usize, usize)) -> String {
    fill(
        serde_json::json!({"model": "embedder", "input": vec![SLOT; images]}),
        blobs(images, image_bytes),
    )
}

/// Send `body` to `path` and, once `requests` upstream calls have arrived
/// and are being withheld, return the live-heap growth since before the
/// body existed and its highest point up to then, together with the body
/// length.
async fn held_while_pending(
    app: &Router,
    upstream: &mut HeldUpstream,
    path: &str,
    (passed, requests): (usize, usize),
    make_body: impl FnOnce() -> String,
) -> (isize, isize, usize) {
    upstream.hold.send_replace(true);
    upstream.pass.store(passed, Ordering::SeqCst);
    let before = live();
    let body = make_body();
    let body_len = body.len();
    // Building the body is the test's own cost; the peak starts from the
    // finished body, which the gateway then receives.
    PEAK.store(live(), Ordering::Relaxed);
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("authorization", "Bearer sk-caller")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let call = tokio::spawn(app.clone().oneshot(req));

    for _ in 0..requests {
        let received = tokio::time::timeout(Duration::from_secs(60), upstream.received.recv())
            .await
            .expect("upstream never received the request")
            .unwrap();
        assert!(
            received >= body_len / 2,
            "{path}: upstream read only {received} bytes"
        );
    }
    // Let anything transient from the send settle before sampling.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let held = live() - before;
    let peak = PEAK.load(Ordering::Relaxed) - before;

    upstream.hold.send_replace(false);
    let resp = call.await.unwrap().unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "{path}");
    let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await;
    // Later calls of the same request (an ensemble's judge) answered
    // without being held; drain their receipts.
    while upstream.received.try_recv().is_ok() {}
    (held, peak, body_len)
}

/// Bytes held, and at most alive, per byte of request body: the large
/// request's growth less the small one's, over the difference in their
/// lengths.
async fn in_flight_multiplier(
    app: &Router,
    upstream: &mut HeldUpstream,
    family: &Family,
) -> (f64, f64) {
    let (small_held, small_peak, small_len) =
        held_while_pending(app, upstream, family.path, family.calls(), || {
            (family.body)(SMALL)
        })
        .await;
    let (large_held, large_peak, large_len) =
        held_while_pending(app, upstream, family.path, family.calls(), || {
            (family.body)(LARGE)
        })
        .await;
    let per_byte =
        |large: isize, small: isize| (large - small) as f64 / (large_len - small_len) as f64;
    (
        per_byte(large_held, small_held),
        per_byte(large_peak, small_peak),
    )
}

/// Unlike the send-window measurement, return the response headers and
/// read its first event, but keep the upstream terminal event withheld.
/// This includes estimator construction in the peak and its whole-stream
/// retained input in the held count.
async fn held_while_streaming(
    app: &Router,
    upstream: &mut HeldUpstream,
    family: &Family,
    size: (usize, usize),
) -> (isize, isize, usize) {
    upstream.hold.send_replace(true);
    upstream.stream_hold.send_replace(true);
    upstream.streaming.store(true, Ordering::SeqCst);
    let before = live();
    let mut body = (family.body)(size);
    assert_eq!(body.pop(), Some('}'));
    body.push_str(",\"stream\":true}");
    let len = body.len();
    PEAK.store(live(), Ordering::Relaxed);
    let request = Request::builder()
        .method("POST")
        .uri(family.path)
        .header("authorization", "Bearer sk-caller")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let call = tokio::spawn(app.clone().oneshot(request));
    let received = tokio::time::timeout(Duration::from_secs(60), upstream.received.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(received >= len / 2);
    upstream.hold.send_replace(false);
    let response = tokio::time::timeout(Duration::from_secs(60), call)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "{}", family.name);
    let mut stream = response.into_body().into_data_stream();
    let first = tokio::time::timeout(Duration::from_secs(60), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(std::str::from_utf8(&first).unwrap().contains("data:"));
    drop(first);
    tokio::time::sleep(Duration::from_millis(200)).await;
    let held = live() - before;
    let peak = PEAK.load(Ordering::Relaxed) - before;
    upstream.stream_hold.send_replace(false);
    tokio::time::timeout(Duration::from_secs(60), async {
        while let Some(chunk) = stream.next().await {
            chunk.unwrap();
        }
    })
    .await
    .expect("stream did not end within 60 s of releasing the hold");
    upstream.streaming.store(false, Ordering::SeqCst);
    (held, peak, len)
}

struct Family {
    name: &'static str,
    path: &'static str,
    body: BodyFn,
    /// Upstream calls the request makes at once — each carries its own
    /// wire copy of the body, so the bound grows by one per call.
    requests: usize,
    /// Calls answered before the measured ones are made (an ensemble's
    /// panel, when the judge is measured).
    passed: usize,
    /// Bound on the highest point while the request is sent, where one is
    /// enforced.
    peak: Option<f64>,
    /// Full prompt capture has its own copies before sending or during a
    /// stream. Disable it only where measuring the send/estimator copy.
    capture_content: bool,
}

impl Family {
    const fn new(name: &'static str, path: &'static str, body: BodyFn) -> Self {
        Self {
            name,
            path,
            body,
            requests: 1,
            passed: 0,
            peak: None,
            capture_content: true,
        }
    }

    fn calls(&self) -> (usize, usize) {
        (self.passed, self.requests)
    }

    /// The parsed request the handler keeps, plus one wire body per
    /// upstream call in flight.
    fn limit(&self) -> f64 {
        1.0 + self.requests as f64 + MARGIN
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_body_is_held_at_most_twice_while_upstream_is_pending() {
    let _turn = TURN.lock().await;
    COUNT_MOVES.store(false, Ordering::Relaxed);
    let mut upstream = start_upstream();
    let app = router(&upstream.base, true);
    let uncaptured_app = router(&upstream.base, false);

    // Bound per family: the parsed request the handler keeps for retry,
    // fail-over and Model Group routing, plus the wire body reqwest holds
    // until the response head — 2x the body for a single upstream call.
    let families = [
        Family::new("chat -> openai", "/v1/chat/completions", chat_body),
        Family::new(
            "chat -> anthropic",
            "/v1/chat/completions",
            chat_to_anthropic_body,
        ),
        Family::new(
            "chat, text-block content",
            "/v1/chat/completions",
            chat_text_blocks_body,
        ),
        // The effort mapping rewrites a copy of the request per attempt.
        Family::new(
            "chat, effort-mapped",
            "/v1/chat/completions",
            effort_mapped_chat_body,
        ),
        // Two panel members in flight at once, each with its own request.
        Family {
            requests: 2,
            ..Family::new("ensemble panel", "/v1/chat/completions", ensemble_body)
        },
        // The streamed judge, once the two panel members have answered: its
        // prompt renders the caller's text, so its wire body is a copy.
        Family {
            passed: 2,
            ..Family::new(
                "ensemble judge (streaming)",
                "/v1/chat/completions",
                streaming_ensemble_body,
            )
        },
        Family::new("embeddings", "/v1/embeddings", embeddings_body),
        // Relayed to an Anthropic upstream as-is: the route builds the
        // outbound body itself rather than through a provider bridge.
        Family::new("messages passthrough", "/v1/messages", messages_body),
        Family::new(
            "messages -> openai (bridged)",
            "/v1/messages",
            messages_to_openai_body,
        ),
        Family::new(
            "count_tokens passthrough",
            "/v1/messages/count_tokens",
            messages_body,
        ),
        // Served natively by the OpenAI upstream, likewise built by the route.
        Family::new("responses passthrough", "/v1/responses", responses_body),
        Family::new(
            "responses -> anthropic (bridged)",
            "/v1/responses",
            responses_to_anthropic_body,
        ),
        Family::new("rerank", "/v1/rerank", rerank_body),
        Family::new("speech", "/v1/audio/speech", speech_body),
        // Only `model` changes on the way out, so the outbound body is
        // serialized from the parsed request as it stands, not from a copy.
        // A full-content export renders the request for failure rows first,
        // a separate copy, so the send peak is measured without one. The
        // bound is the parsed request plus the wire buffer at its final
        // size; `to_vec` doubling can leave that buffer near 2x before it is
        // shrunk, and LARGE's 16 equal blocks land on a doubling, so other
        // sizes may peak higher. A whole-request clone costs 1x above either
        // bound.
        Family {
            peak: Some(2.0 + MARGIN),
            capture_content: false,
            ..Family::new(
                "messages passthrough (no content capture)",
                "/v1/messages",
                messages_body,
            )
        },
        Family {
            peak: Some(2.0 + MARGIN),
            capture_content: false,
            ..Family::new(
                "count_tokens passthrough (no content capture)",
                "/v1/messages/count_tokens",
                messages_body,
            )
        },
        Family {
            peak: Some(2.0 + MARGIN),
            capture_content: false,
            ..Family::new(
                "responses passthrough (no content capture)",
                "/v1/responses",
                responses_body,
            )
        },
        Family {
            peak: Some(2.0 + MARGIN),
            capture_content: false,
            ..Family::new("rerank (no content capture)", "/v1/rerank", rerank_body)
        },
        // One large string is written whole, so the next write doubles the
        // buffer: both this test's request string and the wire buffer reach
        // 2x capacity, each alongside the parsed 1x, so the bound is 3x.
        Family {
            peak: Some(3.0 + MARGIN),
            capture_content: false,
            ..Family::new(
                "speech (no content capture)",
                "/v1/audio/speech",
                speech_body,
            )
        },
    ];

    // Warm lazily-initialised statics (TLS roots, regexes, metric
    // registries, the pooled upstream connections) so they are not charged
    // to a measurement.
    for family in &families {
        let family_app = if family.capture_content {
            &app
        } else {
            &uncaptured_app
        };
        held_while_pending(
            family_app,
            &mut upstream,
            family.path,
            family.calls(),
            || (family.body)(SMALL),
        )
        .await;
    }

    let mut report = Vec::new();
    for family in &families {
        let family_app = if family.capture_content {
            &app
        } else {
            &uncaptured_app
        };
        let (m, peak) = in_flight_multiplier(family_app, &mut upstream, family).await;
        eprintln!(
            "{}: {m:.4}x request body held while upstream is pending (limit {:.1}x), peak {peak:.4}x",
            family.name,
            family.limit()
        );
        report.push((family, m, peak));
    }
    let streaming_families = [
        Family::new("responses stream", "/v1/responses", responses_body),
        Family::new("messages stream", "/v1/messages", messages_body),
    ];
    let mut stream_failures = Vec::new();
    for family in &streaming_families {
        // Prompt capture retains its own full string; these cases isolate
        // the token estimator's retained input with capture disabled.
        held_while_streaming(&uncaptured_app, &mut upstream, family, SMALL).await;
        let (small, small_peak, small_len) =
            held_while_streaming(&uncaptured_app, &mut upstream, family, SMALL).await;
        let (large, large_peak, large_len) =
            held_while_streaming(&uncaptured_app, &mut upstream, family, LARGE).await;
        let held = (large - small) as f64 / (large_len - small_len) as f64;
        let peak = (large_peak - small_peak) as f64 / (large_len - small_len) as f64;
        eprintln!(
            "{}: {held:.4}x held during stream (limit 1.1x), peak {peak:.4}x (limit 2.1x)",
            family.name
        );
        if held > 1.0 + MARGIN || peak > 2.0 + MARGIN {
            stream_failures.push(format!("{}: held {held:.4}x, peak {peak:.4}x", family.name));
        }
    }
    assert!(stream_failures.is_empty(), "{}", stream_failures.join("; "));
    for (family, m, peak) in report {
        assert!(
            m <= family.limit(),
            "{} held {m:.2}x the request body while waiting on the upstream (limit {:.1}x)",
            family.name,
            family.limit()
        );
        if let Some(limit) = family.peak {
            assert!(
                peak <= limit,
                "{} peaked at {peak:.2}x the request body while it was sent (limit {limit:.1}x)",
                family.name
            );
        }
    }
}

/// Stands in a body template for a list of small values: [`list_of`] one.
const LIST: &str = "<list>";
/// The same list inside a string that holds a JSON document.
const LIST_IN_TEXT: &str = "<list in text>";

/// About 100 KB of `item`, comma separated and numbered at each `#`.
fn list_of(item: &str) -> String {
    let items: Vec<_> = (0..100_000 / (item.len() + 1))
        .map(|i| item.replace('#', &i.to_string()))
        .collect();
    items.join(",")
}

/// `template` with a list of `item` for its [`LIST`], among the items of an
/// array or as the members of an object, or for its [`LIST_IN_TEXT`].
fn with_list(template: &serde_json::Value, item: &str) -> String {
    let escaped = serde_json::to_string(item).unwrap();
    let escaped = &escaped[1..escaped.len() - 1];
    template
        .to_string()
        .replace(&format!("\"{LIST}\":null"), &list_of(item))
        .replace(&format!("\"{LIST}\""), &list_of(item))
        .replace(LIST_IN_TEXT, &list_of(escaped))
}

/// [`snapshot`], with an upstream of every protocol a request can be
/// converted to and a resource behind every other route that parses JSON.
fn every_surface(api_base: &str) -> AisixSnapshot {
    let snap = snapshot(api_base, true);
    let vertex = r#"{"project":"p","region":"us-central1","access_token":"t"}"#;
    let bedrock = r#"{"access_key_id":"a","secret_access_key":"b","region":"us-east-1"}"#;
    for (id, provider, adapter, secret, models) in [
        (
            "33333333-3333-3333-3333-333333333333",
            "google-vertex",
            "vertex",
            vertex,
            &[
                ("gemini", "gemini-2.5-pro"),
                ("vertex-embedder", "text-embedding-005"),
            ][..],
        ),
        (
            "44444444-4444-4444-4444-444444444444",
            "amazon-bedrock",
            "bedrock",
            bedrock,
            &[
                ("nova", "amazon.nova-pro-v1:0"),
                ("bedrock-reranker", "cohere.rerank-v3-5:0"),
            ],
        ),
        (
            "55555555-5555-5555-5555-555555555555",
            "azure",
            "azure-openai",
            "k",
            &[("azure", "gpt-image-1")],
        ),
    ] {
        let pk = serde_json::from_value(serde_json::json!({
            "display_name": provider, "provider": provider, "adapter": adapter,
            "api_key": secret, "api_base": api_base,
        }))
        .unwrap();
        snap.provider_keys.insert(ResourceEntry::new(id, pk, 1));
        for (name, upstream) in models {
            let model = serde_json::from_value(serde_json::json!({
                "display_name": name, "provider": provider, "model_name": upstream,
                "provider_key_id": id,
            }))
            .unwrap();
            snap.models.insert(ResourceEntry::new(*name, model, 1));
        }
    }
    // The one setting of a model that has its requests copied whole.
    for entry in snap.models.entries() {
        let mut model = entry.value.clone();
        if model.provider.is_some() {
            model.effort_mapping = Some([(String::new(), Some("low".into()))].into());
            snap.models.insert(ResourceEntry::new(&entry.id, model, 2));
        }
    }
    // Many members at once, one of every protocol among them.
    let members = ["vision", "claude", "gemini", "nova", "azure", "vision-b"];
    let panel = serde_json::json!({"display_name": "mixed-panel", "ensemble": {
        "panel": members.map(|name| serde_json::json!({"model": name})),
        "judge": {"model": "vision"}
    }});
    snap.models.insert(ResourceEntry::new(
        "mixed-panel",
        serde_json::from_value(panel).unwrap(),
        1,
    ));
    let agent = serde_json::json!({"name": "agent", "url": format!("{api_base}/a2a")});
    snap.a2a_agents.insert(ResourceEntry::new(
        "agent-1",
        serde_json::from_value(agent).unwrap(),
        1,
    ));
    let server = serde_json::json!({"name": "tools", "url": format!("{api_base}/mcp")});
    snap.mcp_servers.insert(ResourceEntry::new(
        "mcp-1",
        serde_json::from_value(server).unwrap(),
        1,
    ));
    let route = serde_json::json!({
        "name": "relay", "path_prefix": "/relay", "target_url": api_base,
        "auth_mode": "gateway_key", "credential_mode": "forward_client",
    });
    snap.passthrough_routes.insert(ResourceEntry::new(
        "route-1",
        serde_json::from_value(route).unwrap(),
        1,
    ));
    let key = serde_json::json!({
        "key_hash": ApiKey::hash_bearer("sk-caller"), "allowed_models": ["*"],
        "allowed_routes": ["*"], "allowed_agents": ["*"], "mcp_access": {"allow": ["*"]},
    });
    snap.apikeys.insert(ResourceEntry::new(
        "key-1",
        serde_json::from_value(key).unwrap(),
        1,
    ));
    let mask = serde_json::json!({"type": "email", "action": "mask"});
    guard(
        &snap,
        serde_json::json!({"kind": "pii", "detectors": [mask]}),
        None,
    );
    snap
}

/// Attach a guardrail to every request, or to those for one model.
fn guard(snap: &AisixSnapshot, mut guardrail: serde_json::Value, model_id: Option<&str>) {
    let id = guardrail["kind"].as_str().unwrap().to_string();
    guardrail["name"] = id.clone().into();
    guardrail["hook_point"] = "input".into();
    guardrail["fail_open"] = false.into();
    let mut attachment =
        serde_json::json!({"guardrail_id": id, "scope_type": "env", "priority": 1});
    if let Some(model_id) = model_id {
        attachment["scope_type"] = "model".into();
        attachment["scope_id"] = model_id.into();
    }
    let guardrail = serde_json::from_value(guardrail).unwrap();
    snap.guardrails
        .insert(ResourceEntry::new(&id, guardrail, 1));
    let attachment = serde_json::from_value(attachment).unwrap();
    snap.guardrail_attachments
        .insert(ResourceEntry::new(&id, attachment, 1));
}

/// The length of a text that a conversion writes out for each item of a list.
const LONG_TEXT: usize = 2_000;

/// A namespace of a [`LIST`] of [`NAMESPACE_MEMBER`]s, each of which a
/// conversion gives its name and its description.
fn namespace_tool() -> serde_json::Value {
    let text = |letter: &str| letter.repeat(LONG_TEXT);
    serde_json::json!({
        "type": "namespace", "name": text("n"), "description": text("d"), "tools": [LIST]
    })
}
const NAMESPACE_MEMBER: &str = r##"{"type":"function","name":"f#"}"##;

/// Requests a conversion writes out longest, for the guardrail that has them
/// compressed to parse again.
fn requests_to_compress() -> Vec<(&'static str, String)> {
    let turns = r#"{"role":"user","content":"a"},{"role":"assistant","content":"b"}"#;
    let messages =
        |model: &str| serde_json::json!({"model": model, "max_tokens": 5, "messages": [LIST]});
    let input = |model: &str| serde_json::json!({"model": model, "input": [LIST]});
    [
        ("/v1/chat/completions", messages("nova"), turns),
        ("/v1/chat/completions", messages("gemini"), turns),
        ("/v1/messages", messages("gemini"), turns),
        ("/v1/messages", messages("claude"), turns),
        ("/v1/responses", input("nova"), turns),
        ("/v1/responses", input("vision"), turns),
        ("/v1/responses", input("gemini"), r#""a""#),
    ]
    .into_iter()
    .map(|(path, template, item)| (path, with_list(&template, item)))
    .collect()
}

/// A request to every route that parses JSON, and to one target of each
/// protocol it can be converted to, with a long list of small values where
/// that conversion holds the most of it.
fn requests_of_small_values(file_id: &str) -> Vec<(&'static str, String)> {
    use serde_json::json;

    let hi = json!({"role": "user", "content": "hi"});
    let schema = json!({"type": "object", "enum": [LIST]});
    let record = r#"{"a":1}"#;
    let chat_call = |arguments: &str| {
        let function = json!({"name": "f", "arguments": arguments});
        json!({
            "role": "assistant", "content": null,
            "tool_calls": [{"id": "a", "type": "function", "function": function}]
        })
    };
    let document = format!(r#"{{"a":[{LIST_IN_TEXT}]}}"#);
    let mut long_call = chat_call("{}");
    long_call["tool_calls"][0]["function"]["name"] = "n".repeat(LONG_TEXT).into();
    let turn = json!({"role": "user", "parts": [{"text": "hi"}]});
    let allowed = json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [LIST]}});
    let image = json!({"type": "input_image", "image_url": "data:image/png;base64,AAAA"});
    let mut requests = vec![
        (
            "/v1/chat/completions",
            json!({"model": "mixed-panel", "messages": [hi], "response_format": {
                "type": "json_schema", "json_schema": {"name": "s", "schema": schema}
            }}),
            record,
        ),
        (
            "/v1/chat/completions",
            json!({"model": "claude", "messages": [hi], "functions": [LIST]}),
            r#"{"name":"a","parameters":{"type":"object"}}"#,
        ),
        (
            "/v1/chat/completions",
            json!({"model": "gemini", "messages": [hi, chat_call("{}"), LIST]}),
            r#"{"role":"tool","tool_call_id":"a","content":"x"}"#,
        ),
        (
            "/v1/chat/completions",
            json!({"model": "nova", "messages": [hi], "functions": [{"name": "f", "parameters": schema}]}),
            record,
        ),
        (
            "/v1/chat/completions",
            json!({"model": "vision", "messages": [hi], "x": [LIST]}),
            "1",
        ),
        // A conversion parses the document a tool call's arguments hold, and
        // the one its result may be.
        (
            "/v1/chat/completions",
            json!({"model": "claude", "messages": [
                hi, chat_call(&document), {"role": "tool", "tool_call_id": "a", "content": "x"}
            ]}),
            record,
        ),
        (
            "/v1/chat/completions",
            json!({"model": "gemini", "messages": [
                hi, chat_call("{}"), {"role": "tool", "tool_call_id": "a", "content": document}
            ]}),
            record,
        ),
        // The name of the tool that was called goes into each result.
        (
            "/v1/chat/completions",
            json!({"model": "gemini", "messages": [hi, long_call, LIST]}),
            r#"{"role":"tool","tool_call_id":"a","content":"x"}"#,
        ),
        (
            "/v1beta/models/vision:generateContent",
            json!({"contents": [turn], "tools": [{
                "functionDeclarations": [{"name": "f", "parametersJsonSchema": schema}]
            }]}),
            record,
        ),
        (
            "/v1beta/models/vision:generateContent",
            json!({"contents": [turn], "tools": [{"functionDeclarations": [LIST]}]}),
            r#"{"name":""}"#,
        ),
        (
            "/v1/embeddings",
            json!({"model": "vertex-embedder", "input": [LIST]}),
            r#""a""#,
        ),
        (
            "/v1/embeddings",
            json!({"model": "embedder", "input": [LIST]}),
            "1",
        ),
        (
            "/v1/rerank",
            json!({"model": "bedrock-reranker", "query": "q", "documents": [LIST]}),
            record,
        ),
        (
            "/v1/rerank",
            json!({"model": "reranker", "query": "q", "documents": [LIST]}),
            r#""a""#,
        ),
        (
            "/v1/completions",
            json!({"model": "vision", "prompt": [LIST]}),
            "1",
        ),
        (
            "/v1/images/generations",
            json!({"model": "azure", "prompt": "hi", "x": [LIST]}),
            record,
        ),
        (
            "/v1/audio/speech",
            json!({"model": "speaker", "input": "hi", "voice": "alloy", "x": [LIST]}),
            record,
        ),
        (
            "/v1/videos",
            json!({"model": "vision", "prompt": "hi", "x": [LIST]}),
            record,
        ),
        (
            "/v1/systemone",
            json!({"model": "vision", "state": "s", "questions": {
                "a": {"type": "noul", "instructions": "q"},
                "b": {"type": "choice", "criteria": {LIST: null}}
            }}),
            r##""#":"a""##,
        ),
        (
            "/v1/systemone",
            json!({"model": "vision", "state": [LIST], "questions": {
                "a": {"type": "noul", "instructions": "q"}
            }}),
            record,
        ),
        (
            "/v1/decisions",
            json!({"model": "vision", "input": "s", "x": [LIST], "questions": [
                {"name": "a", "type": "predicate", "instructions": "q"}
            ]}),
            record,
        ),
        (
            "/v1/batches",
            json!({"input_file_id": file_id, "endpoint": "/v1/chat/completions", "x": [LIST]}),
            record,
        ),
        (
            "/v1/fine_tuning/jobs",
            json!({"training_file": file_id, "model": "gpt-4o", "x": [LIST]}),
            record,
        ),
        (
            "/a2a/agent",
            json!({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {
                "message": {"messageId": "m", "role": "user", "parts": [LIST]}
            }}),
            record,
        ),
        (
            "/mcp",
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "tools__t", "arguments": {"a": [LIST]}
            }}),
            record,
        ),
        (
            "/relay/v1/chat/completions",
            json!({"model": "gpt-4o", "messages": [hi], "x": [LIST]}),
            record,
        ),
    ];
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let call = json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "f", "input": {}}
        ]});
        requests.push((
            path,
            json!({"model": "gemini", "max_tokens": 5, "messages": [
                hi, call, {"role": "user", "content": [LIST]}
            ]}),
            r#"{"type":"tool_result","tool_use_id":"a","content":"x"}"#,
        ));
        for model in ["vision", "nova", "claude"] {
            requests.push((
                path,
                json!({"model": model, "max_tokens": 5, "messages": [hi], "tools": [
                    {"name": "f", "input_schema": schema}
                ]}),
                record,
            ));
        }
    }
    for path in [
        "/v1beta/models/vision:generateContent",
        "/v1beta/models/gemini:generateContent",
        "/v1beta/models/vision:countTokens",
    ] {
        requests.push((
            path,
            json!({"contents": [turn], "toolConfig": allowed}),
            r#""a""#,
        ));
    }
    for path in ["/v1/responses", "/v1/responses/input_tokens"] {
        for model in ["claude", "gemini"] {
            requests.push((
                path,
                json!({"model": model, "input": "hi", "tools": [namespace_tool()]}),
                NAMESPACE_MEMBER,
            ));
        }
        requests.extend([
            (
                path,
                json!({"model": "claude", "input": [
                    hi,
                    {"type": "function_call", "call_id": "a", "name": "f", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "a", "output": [image, LIST]}
                ]}),
                r#""a""#,
            ),
            (path, json!({"model": "gemini", "input": [LIST]}), r#""a""#),
            (
                path,
                json!({"model": "gemini", "input": [hi, LIST]}),
                r#"{"type":"custom_tool_call","call_id":"a","name":"a","input":"x"},{"type":"custom_tool_call_output","call_id":"a","output":"x"}"#,
            ),
            (
                path,
                json!({"model": "claude", "input": "hi", "text": {
                    "format": {"type": "json_schema", "name": "s", "schema": schema}
                }}),
                record,
            ),
            (
                path,
                json!({"model": "vision", "input": "hi", "x": [LIST]}),
                record,
            ),
        ]);
    }
    requests
        .into_iter()
        .map(|(path, template, item)| (path, with_list(&template, item)))
        .collect()
}

fn post(path: &str, content_type: &str, body: String) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header("host", "localhost")
        .header("authorization", "Bearer sk-caller")
        .header("content-type", content_type)
        .header("accept", "application/json, text/event-stream")
        .body(Body::from(body))
        .unwrap()
}

/// Upload a file, for the routes whose request names one.
async fn uploaded_file(app: &Router) -> String {
    let part = |disposition: &str, value: &str| {
        format!("--b\r\ncontent-disposition: form-data; {disposition}\r\n\r\n{value}\r\n")
    };
    let form = [
        part(r#"name="purpose""#, "batch"),
        part(r#"name="model""#, "vision"),
        part(r#"name="file"; filename="a.jsonl""#, "{}"),
        "--b--\r\n".into(),
    ]
    .concat();
    let request = post("/v1/files", "multipart/form-data; boundary=b", form);
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let file = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let file: serde_json::Value = serde_json::from_slice(&file).unwrap();
    file["id"].as_str().expect("a file id").to_string()
}

/// Streamed requests whose upstream counts no tokens: the gateway parses each
/// again to do so when its stream ends, and renders its tools.
fn streamed_requests() -> Vec<(&'static str, String)> {
    use serde_json::json;

    let hi = json!([{"role": "user", "content": "hi"}]);
    let schema = json!({"type": "object", "enum": [LIST]});
    let mut requests = vec![(
        "/v1beta/models/vision:streamGenerateContent?alt=sse",
        json!({"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "tools": [{
            "functionDeclarations": [{"name": "f", "parametersJsonSchema": schema}]
        }]}),
    )];
    for model in ["vision", "claude", "gemini"] {
        requests.extend([
            (
                "/v1/chat/completions",
                json!({"model": model, "stream": true, "messages": hi, "tools": [
                    {"type": "function", "function": {"name": "f", "parameters": schema}}
                ]}),
            ),
            (
                "/v1/messages",
                json!({"model": model, "stream": true, "max_tokens": 5, "messages": hi, "tools": [
                    {"name": "f", "input_schema": schema}
                ]}),
            ),
            (
                "/v1/responses",
                json!({"model": model, "stream": true, "input": "hi", "tools": [
                    {"type": "function", "name": "f", "parameters": schema}
                ]}),
            ),
        ]);
    }
    requests.push((
        "/relay/v1/chat/completions",
        json!({"model": "gpt-4o", "stream": true, "messages": hi, "x": [LIST]}),
    ));
    let records = requests
        .into_iter()
        .map(|(path, template)| (path, template, r#"{"a":1}"#));
    let others = [
        (
            "/v1beta/models/vision:streamGenerateContent?alt=sse",
            json!({"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "toolConfig": {
                "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [LIST]}
            }}),
            r#""a""#,
        ),
        (
            "/v1/responses",
            json!({"model": "claude", "stream": true, "input": "hi", "tools": [namespace_tool()]}),
            NAMESPACE_MEMBER,
        ),
    ];
    records
        .chain(others)
        .map(|(path, template, item)| (path, with_list(&template, item)))
        .collect()
}

/// The label of the route that serves `path`, which the estimate goes by.
fn label(path: &str) -> &str {
    let path = path.split('?').next().unwrap();
    match path.split_once(':') {
        Some((_, "generateContent")) => "/v1beta/models/:model:generateContent",
        Some((_, "streamGenerateContent")) => "/v1beta/models/:model:streamGenerateContent",
        Some((_, "countTokens")) => "/v1beta/models/:model:countTokens",
        _ if path.starts_with("/a2a/") => "/a2a",
        _ if path.starts_with("/relay/") => "/passthrough_route",
        _ => path,
    }
}

/// `json_admission` estimates what a request takes once parsed and converted,
/// before anything parses it. Too low an estimate would let requests take more
/// memory together than they are allowed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_takes_no_more_memory_than_estimated() {
    let _turn = TURN.lock().await;
    COUNT_MOVES.store(true, Ordering::Relaxed);
    let upstream = start_upstream();
    upstream.hold.send_replace(false);
    upstream.stream_hold.send_replace(false);
    let secret = "0123456789abcdef0123456789abcdef".to_string();
    let plain = state(every_surface(&upstream.base)).with_id_signing_key(Some(secret.into()));
    let file_id = uploaded_file(&build_router(plain.clone())).await;
    let compressed = every_surface(&upstream.base);
    let compress = serde_json::json!({"kind": "headroom", "api_base": upstream.base});
    guard(&compressed, compress, None);

    let mut over = Vec::new();
    for (state, requests, compressed, streaming) in [
        (
            plain.clone(),
            requests_of_small_values(&file_id),
            false,
            false,
        ),
        (state(compressed), requests_to_compress(), true, false),
        (plain, streamed_requests(), false, true),
    ] {
        upstream.streaming.store(streaming, Ordering::SeqCst);
        upstream.unmetered.store(streaming, Ordering::SeqCst);
        let app = build_router(state);
        for (path, body) in requests {
            let what = format!("{path} {:.60}", body.replace('"', ""));
            let needs = aisix_proxy::estimate_json_memory(label(path), body.as_bytes());
            let compression_bytes = u64::from(compressed) * needs.compression_bytes;
            // Until the response starts, and while it is streamed.
            let mut peaks = [isize::MAX; 2];
            // Whatever is loaded once, a connection for one, counts against
            // the request that is first to need it.
            for _ in 0..3 {
                let request = post(path, "application/json", body.clone());
                let before = live();
                PEAK.store(before, Ordering::Relaxed);
                let response = app.clone().oneshot(request).await.unwrap();
                let status = response.status();
                let until_response = PEAK.swap(live(), Ordering::Relaxed) - before;
                let answer = axum::body::to_bytes(response.into_body(), usize::MAX).await;
                let while_streamed = PEAK.load(Ordering::Relaxed) - before;
                assert!(status.is_success(), "{what}: {status} {answer:?}");
                peaks[0] = peaks[0].min(until_response);
                peaks[1] = peaks[1].min(while_streamed);
                // A request can end a moment after its answer.
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            let until_response = needs.bytes + compression_bytes;
            let mut phases = vec![("until its response", peaks[0], until_response)];
            if streaming {
                phases.push(("while streamed", peaks[1], needs.streaming_bytes));
            }
            for (phase, peak, estimate) in phases {
                let share = peak as f64 / estimate as f64;
                eprintln!("{share:.2} of the estimate {phase}: {what}");
                if share > 1.0 {
                    over.push(format!("{share:.2} of the estimate {phase}: {what}"));
                }
            }
        }
    }
    assert!(over.is_empty(), "{}", over.join("\n"));
}

/// A request refused for what it would take has not been parsed: a list of
/// small values takes many times its text once it is.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_is_refused_before_it_is_parsed() {
    let _turn = TURN.lock().await;
    COUNT_MOVES.store(true, Ordering::Relaxed);
    let upstream = start_upstream();
    let mut state = state(every_surface(&upstream.base));
    // One request may take 16 MiB, and no more.
    state.json_memory = Arc::new(JsonMemory::of(32 << 20));
    let app = build_router(state);
    let mut routes = std::collections::BTreeMap::new();
    for (path, body) in requests_of_small_values("file-1") {
        let refused = routes.entry(label(path)).or_insert(false);
        let needs = aisix_proxy::estimate_json_memory(label(path), body.as_bytes());
        if needs.bytes <= 16 << 20 {
            continue;
        }
        *refused = true;
        let what = format!("{path} {:.60}", body.replace('"', ""));
        let mut peak = isize::MAX;
        for _ in 0..3 {
            let request = post(path, "application/json", body.clone());
            let before = live();
            PEAK.store(before, Ordering::Relaxed);
            let response = app.clone().oneshot(request).await.unwrap();
            peak = peak.min(PEAK.load(Ordering::Relaxed) - before);
            assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE, "{what}");
        }
        let copies = peak as f64 / body.len() as f64;
        eprintln!("{copies:.2} copies of its text: {what}");
        assert!(copies < 1.0, "{copies:.2} copies of its text: {what}");
    }
    assert!(routes.values().all(|refused| *refused), "{routes:?}");
}

/// The charge covers the parsed body for as long as something may hold it:
/// it is given back when the request is over, however it ends, and not
/// before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_is_charged_until_it_is_over() {
    let _turn = TURN.lock().await;
    let mut upstream = start_upstream();
    let mut state = state(every_surface(&upstream.base));
    state.json_memory = Arc::new(JsonMemory::of(1 << 30));
    let app = build_router(state.clone());
    let charged = || state.json_memory.charged_bytes();

    for (path, model) in [
        ("/v1/chat/completions", "vision"),
        ("/v1/chat/completions", "claude"),
        ("/v1/messages", "claude"),
        ("/v1/messages", "vision"),
        ("/v1/responses", "vision"),
        ("/v1/responses", "claude"),
    ] {
        let case = format!("{path} to {model}");
        let turns = if path == "/v1/responses" {
            "input"
        } else {
            "messages"
        };
        let body = |stream: bool| {
            let mut body = serde_json::json!({"model": model, "stream": stream, "x": [LIST]});
            body[turns] = serde_json::json!([{"role": "user", "content": "hi"}]);
            if path == "/v1/messages" {
                body["max_tokens"] = 5.into();
            }
            with_list(&body, r#"{"a":1}"#)
        };
        let request = |stream: bool| post(path, "application/json", body(stream));
        let needs = |stream: bool| aisix_proxy::estimate_json_memory(path, body(stream).as_bytes());

        upstream.hold.send_replace(true);
        let call = tokio::spawn(app.clone().oneshot(request(false)));
        upstream.received.recv().await.unwrap();
        assert_eq!(charged(), needs(false).bytes, "{case}: waiting");
        upstream.hold.send_replace(false);
        let response = call.await.unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{case}");
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(charged(), 0, "{case}: answered");

        upstream.hold.send_replace(true);
        let call = tokio::spawn(app.clone().oneshot(request(false)));
        upstream.received.recv().await.unwrap();
        assert_eq!(charged(), needs(false).bytes, "{case}: waiting");
        call.abort();
        assert!(call.await.unwrap_err().is_cancelled());
        assert_eq!(charged(), 0, "{case}: its caller left before the answer");

        upstream.hold.send_replace(false);
        upstream.streaming.store(true, Ordering::SeqCst);
        for ending in ["never read", "left half-way", "read to its end"] {
            upstream.stream_hold.send_replace(true);
            let response = app.clone().oneshot(request(true)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{case}");
            let mut stream = response.into_body().into_data_stream();
            let streaming = needs(true).streaming_bytes;
            assert_eq!(charged(), streaming, "{case}: stream open");
            if ending != "never read" {
                // Not every upstream's first event makes a frame.
                let _ = tokio::time::timeout(Duration::from_millis(100), stream.next()).await;
                assert_eq!(charged(), streaming, "{case}: stream under way");
            }
            if ending == "read to its end" {
                upstream.stream_hold.send_replace(false);
                while let Some(chunk) = stream.next().await {
                    chunk.unwrap();
                }
            }
            drop(stream);
            assert_eq!(charged(), 0, "{case}: stream {ending}");
        }
        upstream.streaming.store(false, Ordering::SeqCst);
        while upstream.received.try_recv().is_ok() {}
    }
}

/// A guardrail that has requests compressed is no charge on those it leaves
/// alone: the ones for another model, on a route that knows no compression,
/// or that ask to be left alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_a_request_that_is_compressed_is_charged_for_it() {
    use serde_json::json;

    let _turn = TURN.lock().await;
    let mut upstream = start_upstream();
    let snapshot = every_surface(&upstream.base);
    let compress = json!({"kind": "headroom", "api_base": upstream.base});
    guard(&snapshot, compress, Some("model-chat"));
    let state = state(snapshot);
    let hi = json!([{"role": "user", "content": "hi"}]);
    let chat = |model| json!({"model": model, "max_tokens": 5, "messages": hi, "x": [LIST]});
    let record = r#"{"a":1}"#;
    for (path, body, item, bypass, compressed) in [
        ("/v1/chat/completions", chat("vision"), record, false, true),
        ("/v1/messages", chat("vision"), record, false, true),
        (
            "/v1/responses",
            json!({"model": "vision", "input": hi, "x": [LIST]}),
            record,
            false,
            true,
        ),
        ("/v1/chat/completions", chat("vision"), record, true, false),
        ("/v1/chat/completions", chat("claude"), record, false, false),
        (
            "/v1/embeddings",
            json!({"model": "embedder", "input": [LIST]}),
            "1",
            false,
            false,
        ),
    ] {
        let case = format!("{path} to {}, bypassed: {bypass}", body["model"]);
        let body = with_list(&body, item);
        let needs = aisix_proxy::estimate_json_memory(path, body.as_bytes());
        let with_compression = needs.bytes + needs.compression_bytes;
        let call = |memory: &Arc<JsonMemory>| {
            let mut state = state.clone();
            state.json_memory = memory.clone();
            let mut request = post(path, "application/json", body.clone());
            if bypass {
                let headers = request.headers_mut();
                headers.insert("x-headroom-bypass", "true".parse().unwrap());
            }
            tokio::spawn(build_router(state).oneshot(request))
        };

        let memory = Arc::new(JsonMemory::of(1 << 30));
        upstream.hold.send_replace(true);
        let waiting = call(&memory);
        upstream.received.recv().await.unwrap();
        let charged = if compressed {
            with_compression
        } else {
            needs.bytes
        };
        assert_eq!(memory.charged_bytes(), charged, "{case}");
        upstream.hold.send_replace(false);
        let response = waiting.await.unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{case}");

        // Where there is room for the request, and none for compressing it.
        let memory = Arc::new(JsonMemory::of(2 * (with_compression - 1)));
        let response = call(&memory).await.unwrap().unwrap();
        let answer = if compressed {
            StatusCode::PAYLOAD_TOO_LARGE
        } else {
            StatusCode::OK
        };
        assert_eq!(response.status(), answer, "{case}: little memory");
        drop(response);
        assert_eq!(memory.charged_bytes(), 0, "{case}: over");
        while upstream.received.try_recv().is_ok() {}
    }
}
