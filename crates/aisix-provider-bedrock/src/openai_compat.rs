//! Bedrock Runtime's OpenAI-compatible Chat Completions endpoint
//! (`POST /openai/v1/chat/completions` on the bedrock-runtime host).
//!
//! AWS serves Grok and OpenAI GPT 5.6 and newer here, and the request keeps
//! its OpenAI shape instead of being rewritten to Converse. A request that
//! needs something only Converse offers — a Bedrock-native block, a
//! `json_schema` format without its schema, or tools on a GPT model while it
//! reasons — is still served by Converse ([`needs_converse`]).
//!
//! The endpoint authenticates with the provider key's AWS credentials,
//! signed with SigV4 for the `bedrock` service.

use std::borrow::Cow;
use std::time::{Duration, Instant};

use aisix_gateway::{
    BridgeContext, BridgeError, ChatChunk, ChatChunkStream, ChatFormat, ChatResponse, SseDecoder,
    SseEvent,
};
use aisix_provider_openai::wire::{
    build_request, messages_with_system_policy, response_into_chat_response_from,
    stream_chunk_into_chat_chunks, translated_chat_has_mid_instruction, with_system_placement_hint,
    DeveloperRoleMode, OpenAiResponse, OpenAiStreamChunk, ToolCallIndexer,
};
use futures::StreamExt;
use serde_json::Value;

use crate::bridge::{
    auth_headers, capability_id, is_arn, strip_region_prefix, BedrockSecret, RequestAuth,
};

const CHAT_COMPLETIONS_PATH: &str = "/openai/v1/chat/completions";

/// The version an `openai.gpt-…` model id names: the first number of its
/// name, which a family name may precede (`openai.gpt-daybreak-blue-5.6-sol`).
/// `None` for anything else, gpt-oss included.
fn gpt_version(model_id: &str) -> Option<(u32, u32)> {
    let bytes = model_id.as_bytes();
    let needle = "openai.gpt-";
    let mut from = 0;
    while let Some(found) = model_id[from..].find(needle) {
        let at = from + found;
        from = at + needle.len();
        if at > 0 && !matches!(bytes[at - 1], b'.' | b'/') {
            continue;
        }
        let rest = &model_id[from..];
        if rest.starts_with("oss") {
            continue;
        }
        let rest = rest
            .split('-')
            .find(|part| part.starts_with(|c: char| c.is_ascii_digit()))
            .unwrap_or_default();
        let major_len = rest.bytes().take_while(u8::is_ascii_digit).count();
        if major_len == 0 || major_len > 3 {
            continue;
        }
        let major: u32 = rest[..major_len].parse().ok()?;
        let after = &rest[major_len..];
        let minor = after
            .strip_prefix('.')
            .map(|m| {
                let len = m.bytes().take_while(u8::is_ascii_digit).count();
                (len > 0 && len <= 3)
                    .then(|| m[..len].parse::<u32>().ok())
                    .flatten()
            })
            .unwrap_or(Some(0));
        return Some((major, minor.unwrap_or(0)));
    }
    None
}

fn is_grok(model_id: &str) -> bool {
    let bytes = model_id.as_bytes();
    model_id
        .match_indices("xai.grok-")
        .any(|(at, _)| at == 0 || matches!(bytes[at - 1], b'.' | b'/'))
}

/// A GPT-5.x or GPT-6.x model id, never gpt-oss.
pub(crate) fn is_openai_gpt(model_id: &str) -> bool {
    gpt_version(model_id).is_some()
}

/// GPT 5.6 and newer, whose Converse `json_schema` output AWS documents as
/// strict only with `text.format.strict` beside it.
pub(crate) fn takes_strict_text_format(model_id: &str) -> bool {
    gpt_version(model_id).is_some_and(|v| v >= (5, 6))
}

/// Grok, and GPT 5.6 and newer: the families AWS serves on the Chat
/// Completions endpoint.
fn chat_completions_family(model_id: &str) -> bool {
    is_grok(model_id) || gpt_version(model_id).is_some_and(|v| v >= (5, 6))
}

/// Whether a model is served by the Chat Completions endpoint by default:
/// a family above, addressed through a cross-region inference profile
/// (`global.`, `us.`, `us-gov.`, …). An in-region id and an ARN stay on
/// Converse.
pub(crate) fn is_default_route(model_id: &str) -> bool {
    !is_arn(model_id)
        && strip_region_prefix(model_id) != model_id
        && chat_completions_family(model_id)
}

/// Bedrock-native request fields only Converse forwards.
const CONVERSE_ONLY_FIELDS: &[&str] = &[
    "guardrailConfig",
    "performanceConfig",
    "serviceTier",
    "requestMetadata",
    "outputConfig",
    "additionalModelRequestFields",
    "additionalModelResponseFieldPaths",
    "promptVariables",
];

/// Whether a request on a Chat Completions model must still go to Converse.
pub(crate) fn needs_converse(req: &ChatFormat, model_id: &str) -> bool {
    if CONVERSE_ONLY_FIELDS
        .iter()
        .any(|k| req.extra.get(*k).is_some_and(|v| !v.is_null()))
    {
        return true;
    }
    // A `json_schema` format without its schema object stays on Converse.
    if let Some(Value::Object(rf)) = req.extra.get("response_format") {
        if rf.get("type").and_then(Value::as_str) == Some("json_schema")
            && !rf.contains_key("json_schema")
        {
            return true;
        }
    }
    let has_tools = ["tools", "functions"].iter().any(|k| {
        req.extra
            .get(*k)
            .is_some_and(|v| v.as_array().is_some_and(|a| !a.is_empty()))
    });
    // GPT takes function tools here only while it does not reason, which is
    // every effort but "none" and the default; Converse serves tools at any
    // effort. Grok takes them here with any effort.
    has_tools
        && !is_grok(model_id)
        && req.extra.get("reasoning_effort").and_then(Value::as_str) != Some("none")
}

/// Whether this request is served by the Chat Completions endpoint.
pub(crate) fn serves(req: &ChatFormat, model_id: &str) -> bool {
    is_default_route(model_id) && !needs_converse(req, model_id)
}

/// Shape the OpenAI body for this endpoint. Every parameter goes out as
/// the caller sent it, including ones AWS refuses for the model, so the
/// caller gets AWS's own error; only `max_tokens` is sent as
/// `max_completion_tokens`, which every model here accepts and GPT 5.6
/// requires.
fn shape_body(body: &mut Value) {
    aisix_provider_openai::reasoning::apply_max_completion_tokens(body);
}

/// The endpoint URL: the provider key's `api_base` when set, else the
/// region's bedrock-runtime host, with the Chat Completions path appended
/// unless the base already carries it.
fn endpoint_url(base: Option<&str>, region: &str) -> String {
    let base = match base.map(str::trim).filter(|b| !b.is_empty()) {
        Some(b) => b.trim_end_matches('/').to_string(),
        None => format!("https://bedrock-runtime.{region}.amazonaws.com"),
    };
    format!("{}{CHAT_COMPLETIONS_PATH}", runtime_root(&base))
}

/// The Bedrock Runtime root of an `api_base`. AWS's GPT model cards give the
/// base URL with `/openai/v1`, which only the Chat Completions endpoint has:
/// every other operation hangs off the root.
pub(crate) fn runtime_root(base: &str) -> &str {
    let base = base.trim().trim_end_matches('/');
    base.strip_suffix(CHAT_COMPLETIONS_PATH)
        .or_else(|| base.strip_suffix("/openai/v1"))
        .unwrap_or(base)
}

/// The request headers plus the ones that authenticate them.
fn authenticated_headers(
    auth: &RequestAuth,
    region: &str,
    url: &str,
    mut headers: Vec<(String, String)>,
    body: &[u8],
) -> Result<http::HeaderMap, BridgeError> {
    let auth = auth_headers(auth, region, "POST", url, &headers, body)?;
    headers.extend(auth);
    let mut map = http::HeaderMap::new();
    for (name, value) in headers {
        if let (Ok(n), Ok(v)) = (
            http::HeaderName::from_bytes(name.as_bytes()),
            http::HeaderValue::from_str(&value),
        ) {
            map.append(n, v);
        }
    }
    Ok(map)
}

/// Positional tool-call ids (`call_0`, `call_1`) are numbered from zero in
/// every response, so a multi-turn history would hold the same id for
/// different calls; they are replaced with unique ones. Ids that are already
/// unique pass through.
fn is_positional_tool_call_id(id: &str) -> bool {
    id.strip_prefix("call_")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

fn mint_tool_call_id() -> String {
    format!("call_{}", uuid::Uuid::new_v4().simple())
}

/// A streamed delta names its call by its choice and `index`, so one call
/// keeps one minted id across its deltas; a whole response's calls carry no
/// `index` and are told apart by position.
fn mint_positional_ids(
    tool_calls: &mut [Value],
    choice: u32,
    minted: &mut Vec<((u32, u64), String)>,
    by_position: bool,
) {
    for (position, call) in tool_calls.iter_mut().enumerate() {
        let Some(obj) = call.as_object_mut() else {
            continue;
        };
        let Some(id) = obj.get("id").and_then(Value::as_str) else {
            continue;
        };
        if !is_positional_tool_call_id(id) {
            continue;
        }
        let index = if by_position {
            position as u64
        } else {
            obj.get("index").and_then(Value::as_u64).unwrap_or(0)
        };
        let key = (choice, index);
        let id = match minted.iter().find(|(k, _)| *k == key) {
            Some((_, id)) => id.clone(),
            None => {
                let id = mint_tool_call_id();
                minted.push((key, id.clone()));
                id
            }
        };
        obj.insert("id".into(), Value::String(id));
    }
}

fn request_id_header(headers: &reqwest::header::HeaderMap) -> String {
    headers
        .get("x-amzn-requestid")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string()
}

/// An error answer from the endpoint, in AWS's shape (`x-amzn-errortype`
/// plus a `message` body) or OpenAI's (`{"error": {...}}`).
async fn http_error(resp: reqwest::Response, started: Instant) -> BridgeError {
    let status = resp.status().as_u16();
    let retry_after = aisix_gateway::parse_retry_after(resp.headers());
    let errortype = resp
        .headers()
        .get("x-amzn-errortype")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let aisix_gateway::UpstreamErrorBody {
        bytes: body,
        read_error,
    } = aisix_gateway::read_body_capped(resp, aisix_gateway::MAX_UPSTREAM_ERROR_BODY_BYTES).await;
    let parsed: Option<Value> = serde_json::from_slice(&body).ok();
    let field = |v: &Value, k: &str| {
        v.get(k)
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .map(str::to_string)
    };
    let error_obj = parsed
        .as_ref()
        .and_then(|v| v.get("error"))
        .filter(|e| e.is_object());
    let message = error_obj
        .and_then(|e| field(e, "message"))
        .or_else(|| {
            parsed
                .as_ref()
                .and_then(|v| field(v, "message").or_else(|| field(v, "Message")))
        })
        .or_else(|| parsed.as_ref().and_then(|v| field(v, "error")))
        .unwrap_or_else(|| aisix_gateway::upstream_error_message(&body));
    let code = error_obj.and_then(|e| field(e, "code"));
    let kind = errortype.or_else(|| error_obj.and_then(|e| field(e, "type")).or(code.clone()));
    crate::errors::upstream_error(status, kind, code, message, retry_after, started)
        .with_body_read_error(read_error)
}

async fn with_deadline<T, F>(
    deadline: Option<Duration>,
    started: Instant,
    fut: F,
) -> Result<T, BridgeError>
where
    F: std::future::Future<Output = Result<T, BridgeError>>,
{
    match deadline {
        None => fut.await,
        Some(d) => tokio::time::timeout(d, fut).await.unwrap_or_else(|_| {
            Err(BridgeError::Timeout {
                elapsed_ms: started.elapsed().as_millis() as u64,
                cause: String::new(),
            })
        }),
    }
}

/// What a dispatch on this endpoint needs from the bridge.
pub(crate) struct Endpoint {
    pub client: reqwest::Client,
    pub creds: BedrockSecret,
    pub base: Option<String>,
    pub extra_headers: Vec<(String, String)>,
}

async fn send(
    endpoint: &Endpoint,
    req: Cow<'_, ChatFormat>,
    ctx: &BridgeContext,
    model_id: &str,
    stream: bool,
) -> Result<(reqwest::Response, Instant, Option<Duration>), BridgeError> {
    // This endpoint reads no media URL itself: every image, and a file the
    // translation referenced by URL, is downloaded and sent inline — a PDF
    // as a `file` part.
    let (req, charged) =
        aisix_provider_openai::remote_media::inline_remote_media(req, ctx, true).await?;
    let deadline = charged.deadline;
    let (body, has_mid_instruction) = {
        let messages =
            messages_with_system_policy(&req, DeveloperRoleMode::Preserve, false, &ctx.model);
        let mut body = serde_json::to_value(build_request(
            &req,
            &capability_id(model_id),
            &messages,
            stream,
        ))
        .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?;
        shape_body(&mut body);
        aisix_provider_openai::close_strict_response_format_schema(
            &mut body,
            req.gateway_strict_schema,
        );
        let mut messages_field = Some("messages");
        if let Some(r) = ctx.provider_key.request.as_ref() {
            use aisix_gateway::body_overrides as o;
            messages_field =
                o::apply_param_renames_tracking(&mut body, &r.param_renames, messages_field);
            if let Some(constraints) = &r.param_constraints {
                o::apply_param_constraints(&mut body, constraints);
            }
            // A default `max_tokens` fills a cap the caller did not send, so
            // it is converted as `shape_body` converted the caller's own.
            let had_max_tokens = body.get("max_tokens").is_some();
            o::apply_default_body_fields(&mut body, &r.default_body_fields);
            if !had_max_tokens {
                aisix_provider_openai::reasoning::apply_default_token_cap(
                    &mut body,
                    &r.param_renames,
                );
            }
            o::apply_drop_params(&mut body, &r.drop_params);
        }
        let bytes = bytes::Bytes::from(
            serde_json::to_vec(&body)
                .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?,
        );
        (
            bytes,
            translated_chat_has_mid_instruction(&req, &body, messages_field),
        )
    };
    drop(req);
    let body = aisix_gateway::headroom::marker_free_body(
        aisix_gateway::headroom::Wire::Chat,
        model_id,
        body,
    )
    .await?;
    let url = aisix_gateway::url_cache::cached_endpoint_url::<BridgeError>(
        &ctx.provider_key_id,
        "bedrock/chat_completions",
        &[
            endpoint.base.as_deref().unwrap_or(""),
            endpoint.creds.region(),
        ],
        || {
            Ok(endpoint_url(
                endpoint.base.as_deref(),
                endpoint.creds.region(),
            ))
        },
    )?;
    let url_text = match &url {
        aisix_gateway::url_cache::EndpointUrl::Parsed(u) => u.as_str().to_string(),
        aisix_gateway::url_cache::EndpointUrl::Unparsed(raw) => raw.clone(),
    };
    let mut headers = vec![
        ("content-type".to_string(), "application/json".to_string()),
        (
            "accept".to_string(),
            if stream {
                "text/event-stream"
            } else {
                "application/json"
            }
            .to_string(),
        ),
    ];
    // A header the gateway already set is not sent twice.
    let extra = endpoint.extra_headers.iter().filter(|(name, _)| {
        !["content-type", "accept"]
            .iter()
            .any(|own| name.eq_ignore_ascii_case(own))
    });
    headers.extend(extra.cloned());
    let started = Instant::now();
    let auth = endpoint.creds.request_auth(deadline).await?;
    let headers = authenticated_headers(&auth, endpoint.creds.region(), &url_text, headers, &body)?;
    let client = endpoint.client.clone();
    let left = deadline.map(|d| d.saturating_sub(started.elapsed()));
    let resp = with_deadline(left, started, async move {
        url.post_on(&client)
            .headers(headers)
            .body(body)
            .send()
            .await
            .map_err(aisix_gateway::send_error(started))
    })
    .await?;
    let resp = aisix_gateway::tap_upstream_response(resp);
    if !resp.status().is_success() {
        let error =
            aisix_gateway::upstream_error_within(left, resp, |resp| http_error(resp, started))
                .await;
        return Err(with_system_placement_hint(
            error,
            has_mid_instruction,
            &ctx.model,
        ));
    }
    Ok((resp, started, deadline))
}

pub(crate) async fn chat(
    endpoint: Endpoint,
    req: Cow<'_, ChatFormat>,
    ctx: &BridgeContext,
    model_id: &str,
) -> Result<ChatResponse, BridgeError> {
    let (resp, started, deadline) = send(&endpoint, req, ctx, model_id, false).await?;
    let request_id = request_id_header(resp.headers());
    // The body read gets what is left of the one budget, not a fresh one.
    let left = deadline.map(|d| d.saturating_sub(started.elapsed()));
    let parsed: OpenAiResponse = with_deadline(left, started, async {
        aisix_gateway::decode_success_body(resp, aisix_gateway::UpstreamWire::OpenAI, started).await
    })
    .await?;
    let mut chat = response_into_chat_response_from(parsed, &ctx.provider_key_id);
    if chat.id.is_empty() {
        chat.id = request_id;
    }
    for message in chat.messages_mut() {
        if let Some(Value::Array(calls)) = message.extra.get_mut("tool_calls") {
            mint_positional_ids(calls, 0, &mut Vec::new(), true);
        }
    }
    Ok(chat)
}

pub(crate) async fn chat_stream(
    endpoint: Endpoint,
    req: Cow<'_, ChatFormat>,
    ctx: &BridgeContext,
    model_id: &str,
) -> Result<ChatChunkStream, BridgeError> {
    let (resp, _, _) = send(&endpoint, req, ctx, model_id, true).await?;
    let request_id = request_id_header(resp.headers());
    let byte_stream = aisix_gateway::upstream_sse_stream(resp);
    let mut indexer = ToolCallIndexer::for_provider_key(&ctx.provider_key_id);
    let stream = async_stream::try_stream! {
        let mut decoder = SseDecoder::new();
        let mut minted: Vec<((u32, u64), String)> = Vec::new();
        let mut byte_stream = Box::pin(byte_stream);
        'outer: while let Some(next) = byte_stream.next().await {
            let bytes = next.map_err(|e| BridgeError::http_transport(&e))?;
            for event in decoder.feed(bytes.as_ref()).map_err(|e| BridgeError::UpstreamDecode(e.to_string()))? {
                match event {
                    SseEvent::Done => {
                        aisix_gateway::read_out(byte_stream);
                        break 'outer;
                    }
                    SseEvent::Data(payload) => {
                        for chunk in chunk_from(&payload, &mut indexer, &mut minted, &request_id)? {
                            yield chunk;
                        }
                    }
                }
            }
        }
        if let Some(SseEvent::Data(payload)) = decoder.finish().map_err(|e| BridgeError::UpstreamDecode(e.to_string()))? {
            for chunk in chunk_from(&payload, &mut indexer, &mut minted, &request_id)? {
                yield chunk;
            }
        }
    };
    Ok(Box::pin(stream))
}

fn chunk_from(
    payload: &str,
    indexer: &mut ToolCallIndexer,
    minted: &mut Vec<((u32, u64), String)>,
    request_id: &str,
) -> Result<Vec<ChatChunk>, BridgeError> {
    let parsed: OpenAiStreamChunk = serde_json::from_str(payload).map_err(|e| {
        aisix_gateway::capture_in_band_error(payload, aisix_gateway::UpstreamWire::OpenAI)
            .unwrap_or_else(|| BridgeError::upstream_json_decode("Bedrock OpenAI SSE data", &e))
    })?;
    let mut chunks = stream_chunk_into_chat_chunks(parsed, indexer);
    for chunk in &mut chunks {
        if chunk.id.is_empty() {
            chunk.id = request_id.to_string();
        }
        if let Some(calls) = chunk.delta.tool_calls.as_mut() {
            mint_positional_ids(calls, chunk.choice_index, minted, false);
        }
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_positional_ids_are_minted_per_choice() {
        let mut indexer = ToolCallIndexer::default();
        let mut minted = Vec::new();
        let delta = |choice: u32, args: &str| {
            serde_json::json!({
                "id": "r",
                "object": "chat.completion.chunk",
                "model": "m",
                "choices": [{"index": choice, "delta": {"tool_calls": [{
                    "index": 0, "id": "call_0", "type": "function",
                    "function": {"name": "f", "arguments": args}
                }]}}]
            })
            .to_string()
        };
        let mut id_of = |payload: String| {
            let chunks = chunk_from(&payload, &mut indexer, &mut minted, "r").unwrap();
            chunks[0].delta.tool_calls.as_ref().unwrap()[0]["id"]
                .as_str()
                .unwrap()
                .to_string()
        };
        let c0_first = id_of(delta(0, "{"));
        let c1 = id_of(delta(1, "{"));
        let c0_again = id_of(delta(0, "}"));
        assert_ne!(c0_first, c1);
        assert_eq!(c0_first, c0_again);
        assert_ne!(c0_first, "call_0");
    }

    #[test]
    fn default_route_needs_the_family_and_a_cross_region_prefix() {
        for id in [
            "global.openai.gpt-6.1-sol",
            "us.openai.gpt-6-luna",
            "us.openai.gpt-5.6-sol",
            "global.xai.grok-4.6",
            "us-gov.xai.grok-4.7",
        ] {
            assert!(is_default_route(id), "{id}");
        }
        for id in [
            "openai.gpt-6-sol",
            "us.openai.gpt-5.5",
            "us.openai.gpt-oss-120b-1:0",
            "openai.gpt-oss-20b-1:0",
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.openai.gpt-6-sol",
        ] {
            assert!(!is_default_route(id), "{id}");
        }
    }

    #[test]
    fn gpt_versions_parse_major_and_minor() {
        assert_eq!(gpt_version("global.openai.gpt-6.1-sol"), Some((6, 1)));
        assert_eq!(gpt_version("us.openai.gpt-6-luna"), Some((6, 0)));
        assert_eq!(gpt_version("openai.gpt-5.6-terra"), Some((5, 6)));
        assert_eq!(gpt_version("openai.gpt-oss-120b-1:0"), None);
    }

    #[test]
    fn positional_ids_are_recognised() {
        assert!(is_positional_tool_call_id("call_0"));
        assert!(is_positional_tool_call_id("call_12"));
        assert!(!is_positional_tool_call_id("call_0a9f"));
        assert!(!is_positional_tool_call_id("chatcmpl-tool-1"));
    }

    #[test]
    fn a_family_name_before_the_version_is_still_gpt() {
        for (id, version) in [
            ("openai.gpt-daybreak-blue-5.6-sol", Some((5, 6))),
            ("global.openai.gpt-daybreak-blue-6-luna", Some((6, 0))),
            ("openai.gpt-6.1-sol", Some((6, 1))),
            ("us.openai.gpt-oss-120b-1:0", None),
            ("openai.gpt-oss-safeguard-20b", None),
        ] {
            assert_eq!(gpt_version(id), version, "{id}");
        }
        assert!(is_default_route("global.openai.gpt-daybreak-blue-6-sol"));
    }

    #[tokio::test]
    async fn the_request_carries_one_of_each_header_and_a_closed_strict_schema() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "x", "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "{}"}}],
            })))
            .mount(&server)
            .await;
        let key: aisix_core::ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "k",
            "api_key": r#"{"access_key_id":"AKIA-test","secret_access_key":"sk-test","region":"us-east-1"}"#,
            "api_base": server.uri(),
            "request": {"default_headers": {"Content-Type": "application/json", "x-team": "a"}},
        }))
        .unwrap();
        let model: aisix_core::Model = serde_json::from_value(serde_json::json!({
            "display_name": "m", "provider": "bedrock",
            "model_name": "global.openai.gpt-6-sol",
            "provider_key_id": "11111111-1111-1111-1111-111111111111",
        }))
        .unwrap();
        let ctx = BridgeContext::new(
            "req-1",
            std::sync::Arc::new(model),
            std::sync::Arc::new(key),
        );
        let mut req: ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "out", "strict": true,
                "schema": {"type": "object", "properties": {"x": {"type": "string"}}},
            }},
        }))
        .unwrap();
        req.gateway_strict_schema = true;
        use aisix_gateway::Bridge as _;
        crate::BedrockBridge::new().chat(&req, &ctx).await.unwrap();
        let sent = &server.received_requests().await.unwrap()[0];
        assert_eq!(sent.headers.get_all("content-type").iter().count(), 1);
        assert_eq!(sent.headers["x-team"], "a");
        let body: Value = serde_json::from_slice(&sent.body).unwrap();
        assert_eq!(
            body["response_format"]["json_schema"]["schema"]["required"],
            serde_json::json!(["x"])
        );
    }
}
