//! A request's media downloads and its upstream call share one deadline:
//! the call gets only what the downloads left of it.
//!
//! An integration test, so its process-wide SSRF setting (loopback media
//! server allowed) cannot leak into the crate's unit tests.

use std::sync::Arc;
use std::time::Duration;

use aisix_core::{Model, ProviderKey};
use aisix_gateway::{Bridge, BridgeContext, BridgeError, ChatFormat, ChatMessage};
use aisix_provider_bedrock::BedrockBridge;
use wiremock::matchers::{method, path, path_regex};
use wiremock::{Mock, MockServer, ResponseTemplate};

const DEADLINE: Duration = Duration::from_millis(800);
/// Each of the download and the upstream answer takes this long: either
/// alone fits the deadline, the two together do not.
const HALF: Duration = Duration::from_millis(500);

fn ctx(model_name: &str, upstream: &str) -> BridgeContext {
    let model: Model = serde_json::from_value(serde_json::json!({
        "display_name": "m",
        "provider": "bedrock",
        "model_name": model_name,
        "provider_key_id": "11111111-1111-1111-1111-111111111111",
    }))
    .unwrap();
    let secret =
        r#"{"access_key_id":"AKIA-test","secret_access_key":"sk-test","region":"us-west-2"}"#;
    let pk: ProviderKey = serde_json::from_value(serde_json::json!({
        "display_name": "bedrock",
        "api_key": secret,
        "api_base": upstream,
    }))
    .unwrap();
    BridgeContext::new("req-media-deadline", Arc::new(model), Arc::new(pk)).with_deadline(DEADLINE)
}

async fn slow_media_server() -> MockServer {
    aisix_gateway::ssrf::init(&aisix_core::config::SsrfProtectionConfig {
        enabled: false,
        allowed_hosts: Vec::new(),
    })
    .unwrap();
    let media = MockServer::builder().start().await;
    Mock::given(method("GET"))
        .and(path("/shot.png"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "image/png")
                .set_body_bytes(vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a])
                .set_delay(HALF),
        )
        .mount(&media)
        .await;
    media
}

fn request_with_image(url: &str) -> ChatFormat {
    let mut user = ChatMessage::user("what is this?");
    user.content_blocks = Some(vec![
        serde_json::json!({"type": "text", "text": "what is this?"}),
        serde_json::json!({"type": "image_url", "image_url": {"url": url}}),
    ]);
    ChatFormat::new("m", vec![user])
}

async fn assert_upstream_gets_only_the_rest(
    model_name: &str,
    route: &str,
    reply: serde_json::Value,
) {
    let media = slow_media_server().await;
    let upstream = MockServer::builder().start().await;
    Mock::given(method("POST"))
        .and(path_regex(route))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(reply)
                .set_delay(HALF),
        )
        .mount(&upstream)
        .await;

    let req = request_with_image(&format!("{}/shot.png", media.uri()));
    let err = BedrockBridge::new()
        .chat(&req, &ctx(model_name, &upstream.uri()))
        .await
        .expect_err("the download and the upstream answer together exceed the deadline");
    assert!(
        matches!(err, BridgeError::Timeout { .. }),
        "expected Timeout, got {err:?}"
    );
    assert_eq!(
        media.received_requests().await.unwrap().len(),
        1,
        "the image was downloaded"
    );
}

#[tokio::test]
async fn claude_invoke_gets_the_deadline_left_after_media_downloads() {
    assert_upstream_gets_only_the_rest(
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
        r"^/model/.+/invoke$",
        serde_json::json!({
            "id": "msg_01",
            "model": "claude",
            "content": [{"type": "text", "text": "a png"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 2}
        }),
    )
    .await;
}

#[tokio::test]
async fn converse_gets_the_deadline_left_after_media_downloads() {
    assert_upstream_gets_only_the_rest(
        "amazon.nova-pro-v1:0",
        r"^/model/.+/converse$",
        serde_json::json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "a png"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
            "metrics": {"latencyMs": 1}
        }),
    )
    .await;
}
