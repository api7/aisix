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
//! One test function drives every family in turn: the counter is
//! process-wide, so two measurements must never overlap.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use aisix_core::resource::ResourceEntry;
use aisix_core::snapshot::SnapshotHandle;
use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
use aisix_gateway::Hub;
use aisix_provider_anthropic::AnthropicBridge;
use aisix_provider_azure_openai::AzureOpenAiBridge;
use aisix_provider_bedrock::BedrockBridge;
use aisix_provider_openai::OpenAiBridge;
use aisix_provider_vertex::VertexBridge;
use aisix_proxy::{build_router, ProxyState};
use axum::body::Body;
use axum::http::header::CONNECTION;
use axum::http::{HeaderValue, Request, StatusCode};
use axum::response::IntoResponse;
use axum::Router;
use futures::StreamExt;
use tokio::sync::{mpsc, watch};
use tower::ServiceExt;

struct CountingAllocator;

static LIVE: AtomicIsize = AtomicIsize::new(0);
/// The highest `LIVE` has been since it was last reset.
static PEAK: AtomicIsize = AtomicIsize::new(0);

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
        count(new_size as isize - layout.size() as isize);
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
    let pass = Arc::new(AtomicUsize::new(0));
    let app = Router::new().fallback({
        let pass = pass.clone();
        let streaming = streaming.clone();
        move |req: Request<Body>| {
            let tx = tx.clone();
            let mut held = held.clone();
            let mut stream_held = stream_held.clone();
            let streaming = streaming.clone();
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
                    let (first, last) =
                        if path.ends_with("/messages") || path.ends_with(":streamRawPredict") {
                            (SSE_MESSAGES_START, SSE_MESSAGES_END)
                        } else if path.ends_with("/chat/completions") {
                            SSE_CHAT_RESPONSE.split_at(SSE_CHAT_RESPONSE.find("\n\n").unwrap() + 2)
                        } else {
                            (SSE_RESPONSES_START, SSE_RESPONSES_END)
                        };
                    let stream = async_stream::stream! {
                        yield Ok::<_, std::io::Error>(bytes::Bytes::from_static(first.as_bytes()));
                        stream_held
                            .wait_for(|holding| !*holding)
                            .await
                            .expect("stream hold control channel closed");
                        yield Ok(bytes::Bytes::from_static(last.as_bytes()));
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
    // A connection that stays open for the next request is closed after 30
    // seconds, at any point of a later measurement, and its buffers then
    // come off what that request seems to hold.
    let app = app.layer(axum::middleware::map_response(
        |mut resp: axum::response::Response| async move {
            resp.headers_mut()
                .insert(CONNECTION, HeaderValue::from_static("close"));
            resp
        },
    ));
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

const SSE_CHAT_RESPONSE: &str = concat!(
    "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",",
    "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
    "\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n",
    "data: [DONE]\n\n",
);

fn upstream_response(path: &str) -> serde_json::Value {
    if path.ends_with("/count-tokens") {
        serde_json::json!({"inputTokens": 2})
    } else if path.contains("/count-tokens") {
        serde_json::json!({"input_tokens": 2})
    } else if path.ends_with("/images/generations") {
        serde_json::json!({"created": 1, "data": [{"b64_json": "eA=="}]})
    } else if path.ends_with(":predict") {
        serde_json::json!({"predictions": [
            {"embeddings": {"values": [0.1], "statistics": {"token_count": 2}}}
        ]})
    } else if path.ends_with("/messages")
        || path.ends_with("/invoke")
        || path.ends_with(":rawPredict")
    {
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
    for (name, adapter, secret, model, upstream) in [
        (
            "azure",
            "azure-openai",
            "az-key",
            "azure-deployment",
            "gpt-image-1",
        ),
        (
            "vertex",
            "vertex",
            r#"{"access_token":"t","project":"p","region":"us-central1"}"#,
            "vertex-claude",
            "claude-sonnet-4-5",
        ),
        (
            "vertex",
            "vertex",
            r#"{"access_token":"t","project":"p","region":"us-central1"}"#,
            "vertex-embedder",
            "text-embedding-005",
        ),
        (
            "bedrock",
            "bedrock",
            r#"{"access_key_id":"a","secret_access_key":"s","region":"us-east-1"}"#,
            "bedrock-claude",
            "anthropic.claude-sonnet-4-5-v1:0",
        ),
    ] {
        let pk = serde_json::from_value(serde_json::json!({
            "display_name": name, "provider": name, "adapter": adapter,
            "api_key": secret, "api_base": api_base,
        }))
        .unwrap();
        snap.provider_keys
            .insert(ResourceEntry::new(format!("pk-{name}"), pk, 1));
        let entry: Model = serde_json::from_value(serde_json::json!({
            "display_name": model, "provider": name, "model_name": upstream,
            "provider_key_id": format!("pk-{name}"),
        }))
        .unwrap();
        snap.models
            .insert(ResourceEntry::new(format!("model-{model}"), entry, 1));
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
        // The upstreams know these by the same name.
        ("model-gpt", "gpt-4o", "openai", "gpt-4o", PK_ID),
        (
            "model-sonnet",
            "claude-sonnet-4-5",
            "anthropic",
            "claude-sonnet-4-5",
            ANTHROPIC_PK_ID,
        ),
    ] {
        let model: Model = serde_json::from_str(&format!(
            r#"{{"display_name":"{name}","provider":"{provider}","model_name":"{upstream}","provider_key_id":"{pk_id}"}}"#
        ))
        .unwrap();
        snap.models.insert(ResourceEntry::new(id, model, 1));
    }
    let key: ApiKey = serde_json::from_str(&format!(
        r#"{{"key_hash":"{}","allowed_models":["*"]}}"#,
        ApiKey::hash_bearer("sk-caller")
    ))
    .unwrap();
    snap.apikeys.insert(ResourceEntry::new("key-1", key, 1));
    // Groups whose first target, of the client's protocol, cannot be reached,
    // and whose second one speaks the other.
    for (group, provider, second) in [
        ("claude-then-vision", "anthropic", "vision"),
        ("gpt-then-claude", "openai", "claude"),
    ] {
        let (pk_id, first) = (
            format!("pk-closed-{provider}"),
            format!("closed-{provider}"),
        );
        let pk = serde_json::from_value(serde_json::json!({
            "display_name": first, "provider": provider, "adapter": provider,
            "api_key": "sk-upstream", "api_base": "http://127.0.0.1:1",
        }))
        .unwrap();
        snap.provider_keys
            .insert(ResourceEntry::new(&*pk_id, pk, 1));
        for (name, model) in [
            (
                &*first,
                serde_json::json!({
                    "display_name": first, "provider": provider, "model_name": "closed",
                    "provider_key_id": pk_id,
                }),
            ),
            (
                group,
                serde_json::json!({
                    "display_name": group,
                    "routing": {
                        "strategy": "failover",
                        "targets": [{"model": first}, {"model": second}],
                    },
                }),
            ),
        ] {
            let model: Model = serde_json::from_value(model).unwrap();
            snap.models
                .insert(ResourceEntry::new(format!("model-{name}"), model, 1));
        }
    }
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
    for (id, model) in [
        (
            "model-router",
            serde_json::json!({
                "display_name": "router",
                "semantic": {
                    "embedding_model": "router-embedder",
                    "routes": [{"name": "r", "target": "vision", "examples": ["x"]}],
                    "default": "vision",
                    "match": {"threshold": 0.5},
                },
            }),
        ),
        (
            "model-router-embedder",
            serde_json::json!({
                "display_name": "router-embedder", "provider": "openai",
                "model_name": "text-embedding-3-small", "provider_key_id": PK_ID,
                "embedding": {"dimensions": 2},
            }),
        ),
    ] {
        let model: Model = serde_json::from_value(model).unwrap();
        snap.models.insert(ResourceEntry::new(id, model, 1));
    }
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
    let hub = Arc::new(Hub::new());
    hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
    hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
    hub.register_specialized("azure", Arc::new(AzureOpenAiBridge::new()));
    hub.register_specialized("vertex", Arc::new(VertexBridge::new()));
    hub.register_specialized("bedrock", Arc::new(BedrockBridge::new()));
    let cfg = ProxyConfig {
        addr: "127.0.0.1:0".into(),
        request_body_limit_bytes: 256 * 1024 * 1024,
        real_ip: Default::default(),
        request_id: Default::default(),
        url_rewrites: Vec::new(),
        expose_debug_headers: false,
        tls: None,
        listeners: Vec::new(),
        workers: None,
        max_connections_per_worker: 2048,
    };
    build_router(
        ProxyState::new(
            SnapshotHandle::new(snapshot(api_base, capture_content)),
            hub,
            &cfg,
        )
        .without_cache(),
    )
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

fn completions_body((count, bytes): (usize, usize)) -> String {
    fill(
        serde_json::json!({"model": "vision", "prompt": vec![SLOT; count]}),
        blobs(count, bytes),
    )
}

fn image_generation_body((count, bytes): (usize, usize)) -> String {
    fill(
        serde_json::json!({"model": "vision", "prompt": "x", "reference_images": vec![SLOT; count]}),
        blobs(count, bytes),
    )
}

/// `body` with another model's name, in what the client says about its
/// request, before that of its own.
fn after_another_name(body: String) -> String {
    let body = body.strip_prefix('{').unwrap();
    format!(r#"{{"metadata":{{"model":"vision"}},{body}"#)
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

/// Stands in a request for the schema that [`schema_body`] gives it.
const SCHEMA: &str = "<schema>";

/// `request` with a JSON schema of `(properties, bytes of each description)`.
fn schema_body(request: serde_json::Value, (count, bytes): (usize, usize)) -> String {
    let properties: serde_json::Map<_, _> = (0..count)
        .map(|i| {
            let property = serde_json::json!({"type": "string", "description": SLOT});
            (format!("p{i}"), property)
        })
        .collect();
    let schema = serde_json::json!({"type": "object", "properties": properties}).to_string();
    let request = request
        .to_string()
        .replacen(&format!("\"{SCHEMA}\""), &schema, 1);
    fill(serde_json::from_str(&request).unwrap(), blobs(count, bytes))
}

/// A Chat request with a small output schema that takes `spelling` to write.
fn chat_with_schema_spelled(spelling: &str) -> String {
    format!(
        r#"{{"model":"vision","messages":[{{"role":"user","content":"hi"}}],"response_format":{{"type":"json_schema","json_schema":{{"name":"answer","schema":{{"type":"object",{spelling}}}}}}}}}"#
    )
}

/// With descriptions of 14 KB, each letter of which is an escape of six bytes.
fn escaped_schema_body(size: (usize, usize)) -> String {
    let letters = if size == LARGE { 14_000 } else { 100 };
    let description = r"\u0061".repeat(letters);
    chat_with_schema_spelled(&format!(r#""description":"{description}""#))
}

/// With as much space in it as `size` says.
fn spaced_schema_body((blocks, block_bytes): (usize, usize)) -> String {
    let space = " ".repeat(blocks * block_bytes);
    chat_with_schema_spelled(&format!(r#"{space}"description":"x""#))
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

/// `count` text parts of one character each: what a parsed tree costs over
/// the bytes it came from shows on small values, not on large strings.
fn tiny_parts(kind: &str, (blocks, block_bytes): (usize, usize)) -> Vec<serde_json::Value> {
    vec![serde_json::json!({"type": kind, "text": "x"}); (blocks * block_bytes).div_ceil(1_000)]
}

fn tiny_chat_body(size: (usize, usize)) -> String {
    serde_json::json!({
        "model": "vision",
        "messages": [{"role": "user", "content": tiny_parts("text", size)}],
    })
    .to_string()
}

fn tiny_messages_body_for(model: &str, size: (usize, usize)) -> String {
    serde_json::json!({
        "model": model,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": tiny_parts("text", size)}],
    })
    .to_string()
}

fn tiny_responses_body(size: (usize, usize)) -> String {
    serde_json::json!({
        "model": "claude",
        "max_output_tokens": 64,
        "input": [{"role": "user", "content": tiny_parts("input_text", size)}],
    })
    .to_string()
}

fn azure_images_body(size: (usize, usize)) -> String {
    let prompt: String = blobs(size.0, size.1).collect();
    fill(
        serde_json::json!({"model": "azure-deployment", "prompt": SLOT}),
        [prompt],
    )
}

fn azure_embeddings_body((count, bytes): (usize, usize)) -> String {
    fill(
        serde_json::json!({"model": "azure-deployment", "input": vec![SLOT; count]}),
        blobs(count, bytes),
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
    excerpt: bool,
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
        assert_eq!(
            excerpt,
            received < body_len / 2,
            "{path}: upstream read {received} bytes"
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
    let (small_held, small_peak, small_len) = held_while_pending(
        app,
        upstream,
        family.path,
        family.calls(),
        family.excerpt,
        || (family.body)(SMALL),
    )
    .await;
    let (large_held, large_peak, large_len) = held_while_pending(
        app,
        upstream,
        family.path,
        family.calls(),
        family.excerpt,
        || (family.body)(LARGE),
    )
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
    assert!(received > 0);
    upstream.hold.send_replace(false);
    let response = tokio::time::timeout(Duration::from_secs(60), call)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "{}", family.name);
    let mut stream = response.into_body().into_data_stream();
    // A bridged stream may open with a bare comment line.
    let first = tokio::time::timeout(Duration::from_secs(60), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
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
    /// The measured call carries only some of the caller's text (a semantic
    /// router's question to its embedding model), no wire copy of the body.
    excerpt: bool,
    /// Bound on the highest point while the request is sent, where one is
    /// enforced.
    peak: Option<f64>,
    /// Parsed copies of the request held: the handler's, unless the route
    /// states another it needs.
    parsed: usize,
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
            excerpt: false,
            peak: None,
            parsed: 1,
            capture_content: true,
        }
    }

    fn calls(&self) -> (usize, usize) {
        (self.passed, self.requests)
    }

    /// The parsed copies of the request, plus one wire body per
    /// upstream call in flight.
    fn limit(&self) -> f64 {
        let wire = if self.excerpt { 0 } else { self.requests };
        (self.parsed + wire) as f64 + MARGIN
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_body_is_held_at_most_twice_while_upstream_is_pending() {
    let mut upstream = start_upstream();
    let app = router(&upstream.base, true);
    let uncaptured_app = router(&upstream.base, false);

    // Bound per family: the parsed request the handler keeps for retry,
    // fail-over and Model Group routing, plus the wire body reqwest holds
    // until the response head — 2x the body for a single upstream call.
    let families = [
        Family {
            peak: Some(2.0 + MARGIN),
            ..Family::new("chat -> openai", "/v1/chat/completions", chat_body)
        },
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
        Family::new(
            "images -> azure",
            "/v1/images/generations",
            azure_images_body,
        ),
        Family::new(
            "embeddings -> azure",
            "/v1/embeddings",
            azure_embeddings_body,
        ),
        // The platform's own body is the one kept for capture and estimation.
        Family::new("messages -> vertex claude", "/v1/messages", |size| {
            messages_body_for("vertex-claude", size)
        }),
        Family::new("messages -> bedrock claude", "/v1/messages", |size| {
            messages_body_for("bedrock-claude", size)
        }),
        Family::new(
            "count_tokens -> vertex claude",
            "/v1/messages/count_tokens",
            |size| messages_body_for("vertex-claude", size),
        ),
        // Bedrock's second counting endpoint takes the body as it was before
        // it was shaped for the first, so that one is kept too; and the SDK
        // writes the first one's as base64 into a buffer that doubles.
        Family {
            parsed: 4,
            ..Family::new(
                "count_tokens -> bedrock claude",
                "/v1/messages/count_tokens",
                |size| messages_body_for("bedrock-claude", size),
            )
        },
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
        Family {
            peak: Some(2.0 + MARGIN),
            capture_content: false,
            ..Family::new(
                "embeddings (no content capture)",
                "/v1/embeddings",
                embeddings_body,
            )
        },
        // The converted request is a second copy until the wire bytes exist.
        Family {
            peak: Some(3.0 + MARGIN),
            capture_content: false,
            ..Family::new(
                "messages -> openai (no content capture)",
                "/v1/messages",
                messages_to_openai_body,
            )
        },
        // The client's own bytes went to the first target, and are of no use
        // for the second one.
        Family {
            capture_content: false,
            ..Family::new(
                "messages, fail-over to openai (no content capture)",
                "/v1/messages",
                |size| messages_body_for("claude-then-vision", size),
            )
        },
        Family {
            capture_content: false,
            ..Family::new(
                "chat, fail-over to anthropic (no content capture)",
                "/v1/chat/completions",
                |size| chat_body_for("gpt-then-claude", size),
            )
        },
        Family {
            capture_content: false,
            ..Family::new(
                "responses, fail-over to anthropic (no content capture)",
                "/v1/responses",
                |size| {
                    responses_to_anthropic_body(size).replacen(
                        "\"claude\"",
                        "\"gpt-then-claude\"",
                        1,
                    )
                },
            )
        },
        // Another model's name comes first, one that the client's own bytes
        // could go to.
        Family {
            requests: 2,
            capture_content: false,
            ..Family::new(
                "ensemble panel (no content capture)",
                "/v1/chat/completions",
                ensemble_body,
            )
        },
        Family {
            requests: 2,
            capture_content: false,
            ..Family::new(
                "ensemble panel, after another name (no content capture)",
                "/v1/chat/completions",
                |size| after_another_name(ensemble_body(size)),
            )
        },
        Family {
            excerpt: true,
            capture_content: false,
            ..Family::new(
                "chat, semantic router, after another name (no content capture)",
                "/v1/chat/completions",
                |size| after_another_name(chat_body_for("router", size)),
            )
        },
        Family {
            excerpt: true,
            capture_content: false,
            ..Family::new(
                "messages, semantic router, after another name (no content capture)",
                "/v1/messages",
                |size| {
                    after_another_name(messages_body_for("router", size)).replacen(
                        "\"vision\"",
                        "\"claude\"",
                        1,
                    )
                },
            )
        },
        Family {
            excerpt: true,
            capture_content: false,
            ..Family::new(
                "responses, semantic router, after another name (no content capture)",
                "/v1/responses",
                |size| {
                    let body = responses_body(size).replacen("\"vision\"", "\"router\"", 1);
                    after_another_name(body)
                },
            )
        },
        // What is not content is built beside the client's own bytes, so it
        // has to be small.
        Family {
            capture_content: false,
            ..Family::new(
                "messages, output schema (no content capture)",
                "/v1/messages",
                |size| {
                    schema_body(
                        serde_json::json!({
                            "model": "claude",
                            "max_tokens": 64,
                            "messages": [{"role": "user", "content": "hi"}],
                            "output_config": {"format": {
                                "type": "json_schema",
                                "schema": SCHEMA,
                            }},
                        }),
                        size,
                    )
                },
            )
        },
        Family {
            capture_content: false,
            ..Family::new(
                "responses, output schema (no content capture)",
                "/v1/responses",
                |size| {
                    schema_body(
                        serde_json::json!({
                            "model": "vision",
                            "input": "hi",
                            "text": {"format": {
                                "type": "json_schema",
                                "name": "answer",
                                "schema": SCHEMA,
                            }},
                        }),
                        size,
                    )
                },
            )
        },
        Family {
            capture_content: false,
            ..Family::new(
                "chat, output schema (no content capture)",
                "/v1/chat/completions",
                |size| {
                    schema_body(
                        serde_json::json!({
                            "model": "vision",
                            "messages": [{"role": "user", "content": "hi"}],
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {"name": "answer", "schema": SCHEMA},
                            },
                        }),
                        size,
                    )
                },
            )
        },
        Family {
            peak: Some(2.0 + MARGIN),
            capture_content: false,
            ..Family::new(
                "completions (no content capture)",
                "/v1/completions",
                completions_body,
            )
        },
        Family {
            peak: Some(2.0 + MARGIN),
            capture_content: false,
            ..Family::new(
                "image generation (no content capture)",
                "/v1/images/generations",
                image_generation_body,
            )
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
            family.excerpt,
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
        Family {
            peak: Some(2.0 + MARGIN),
            ..Family::new("responses stream", "/v1/responses", responses_body)
        },
        Family {
            peak: Some(2.0 + MARGIN),
            ..Family::new("messages stream", "/v1/messages", messages_body)
        },
        Family::new("responses stream (same name)", "/v1/responses", |size| {
            responses_body(size).replacen("\"vision\"", "\"gpt-4o\"", 1)
        }),
        Family::new("messages stream (same name)", "/v1/messages", |size| {
            messages_body_for("claude-sonnet-4-5", size)
        }),
        Family::new("chat stream", "/v1/chat/completions", tiny_chat_body),
        // The estimate of the tokens leaves these out.
        Family {
            parsed: 0,
            ..Family::new("chat stream, functions", "/v1/chat/completions", |size| {
                schema_body(
                    serde_json::json!({
                        "model": "vision",
                        "messages": [{"role": "user", "content": "hi"}],
                        "functions": [{"name": "answer", "parameters": SCHEMA}],
                    }),
                    size,
                )
            })
        },
        Family {
            parsed: 0,
            ..Family::new(
                "chat stream, escaped output schema",
                "/v1/chat/completions",
                escaped_schema_body,
            )
        },
        Family {
            parsed: 0,
            ..Family::new(
                "chat stream, spaced output schema",
                "/v1/chat/completions",
                spaced_schema_body,
            )
        },
        Family::new("messages stream (bridged)", "/v1/messages", |size| {
            tiny_messages_body_for("vision", size)
        }),
        Family::new("messages stream (vertex claude)", "/v1/messages", |size| {
            tiny_messages_body_for("vertex-claude", size)
        }),
        Family::new(
            "responses stream (bridged)",
            "/v1/responses",
            tiny_responses_body,
        ),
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
        // The bridged Responses stream keeps the few fields it echoes too.
        let limit = family.parsed as f64 + 2.0 * MARGIN;
        eprintln!(
            "{}: {held:.4}x held during stream (limit {limit:.1}x), peak {peak:.4}x",
            family.name
        );
        if held > limit || family.peak.is_some_and(|limit| peak > limit) {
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
