//! `/v1/messages` and `/v1/messages/count_tokens` for Claude on Bedrock,
//! served on Bedrock's own Anthropic Messages routes: `InvokeModel`,
//! `InvokeModelWithResponseStream` and `CountTokens`. The caller's body
//! reaches Claude as it was sent, apart from what
//! [`aisix_provider_anthropic::platform::shape_request`] adapts, and the
//! response comes back in the same wire.

use std::sync::{Arc, OnceLock};
use std::time::Instant;

use aisix_gateway::media_fetch::{fetch_urls, Encoding};
use aisix_gateway::{
    BridgeContext, BridgeError, NativeMessages, UpstreamBodyFormat, UpstreamBodyTap,
};
use aisix_provider_anthropic::platform::{self, Platform};
use aws_sdk_bedrockruntime::config::interceptors::BeforeTransmitInterceptorContextRef;
use aws_sdk_bedrockruntime::config::{ConfigBag, Intercept, RuntimeComponents};
use aws_sdk_bedrockruntime::error::SdkError;
use aws_sdk_bedrockruntime::primitives::Blob;
use aws_sdk_bedrockruntime::types::error::ResponseStreamError;
use aws_sdk_bedrockruntime::types::{
    ConverseTokensRequest, CountTokensInput, InvokeModelTokensRequest, Message, ResponseStream,
    SystemContentBlock, ToolConfiguration,
};
use aws_smithy_runtime_api::box_error::BoxError;
use aws_smithy_types::body::SdkBody;
use serde_json::Value;

use crate::bridge::{
    capability_id, strip_region_prefix, upstream_model, validate_model_id_chars, BedrockBridge,
    BedrockPublisher, BedrockSecret, StableJsonBodyInterceptor,
};

/// Whether `/v1/messages` for `upstream_id` takes Bedrock's own Anthropic
/// route: a Claude model, addressed by its id (region prefix or not), an
/// inference profile ARN, an ARN with a path segment naming one (a custom
/// model), or an application inference profile ARN once resolved
/// ([`crate::profile`]). An unresolved application inference profile keeps
/// the chat translation.
pub(crate) fn serves_anthropic_messages(upstream_id: &str) -> bool {
    BedrockPublisher::from_model_id(upstream_id) == Some(BedrockPublisher::Anthropic)
        || crate::bridge::is_arn(upstream_id)
            && upstream_id.split('/').skip(1).any(|segment| {
                BedrockPublisher::from_model_id(segment) == Some(BedrockPublisher::Anthropic)
            })
}

/// Notes the body the SDK sends as [`BridgeContext::sent_body`], sharing the
/// SDK's own buffer.
#[derive(Debug)]
struct SentBodyInterceptor(Arc<OnceLock<bytes::Bytes>>);

impl Intercept for SentBodyInterceptor {
    fn name(&self) -> &'static str {
        "AisixBedrockSentBody"
    }

    fn read_before_transmit(
        &self,
        context: &BeforeTransmitInterceptorContextRef<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        struct Shared(SdkBody);
        impl AsRef<[u8]> for Shared {
            fn as_ref(&self) -> &[u8] {
                self.0.bytes().unwrap_or_default()
            }
        }
        if let Some(body) = context.request().body().try_clone() {
            let _ = self.0.set(bytes::Bytes::from_owner(Shared(body)));
        }
        Ok(())
    }
}

impl BedrockBridge {
    pub(crate) async fn native_messages(
        &self,
        mut body: Value,
        ctx: &BridgeContext,
    ) -> Result<NativeMessages, BridgeError> {
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        crate::profile::resolve(&self.http, &ctx.provider_key, upstream_id).await;
        let stream = body.get("stream").and_then(Value::as_bool) == Some(true);
        let fetched = fetch_urls(platform::media_urls(&body), ctx, Encoding::Base64).await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        platform::inline_media(&mut body, Platform::Bedrock, &fetched)
            .map_err(BridgeError::InvalidRequest)?;
        drop(fetched);
        let mut betas = platform::header_betas(ctx.client_headers.as_deref());
        betas.extend(crate::bridge::header_betas(ctx));
        platform::shape_request(
            &mut body,
            Platform::Bedrock,
            betas,
            ctx.provider_key.request.as_ref(),
        );
        // After the shaping, which can add fields of its own.
        if let Some(r) = ctx.provider_key.request.as_ref() {
            aisix_gateway::body_overrides::apply_drop_params(&mut body, &r.drop_params);
        }
        let bytes = aisix_gateway::json_body(&body)
            .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?;
        drop(body);
        let shaped = bytes.clone();
        let bytes = aisix_gateway::headroom::marker_free_body(
            aisix_gateway::headroom::Wire::Messages,
            upstream_id,
            bytes,
        )
        .await?;
        if bytes.as_ptr() != shaped.as_ptr() {
            let _ = ctx.sent_body.set(shaped);
        } else {
            // Left to the hook: a second handle here would make the SDK copy
            // the bytes to own them.
            drop(shaped);
        }
        let sent_body = SentBodyInterceptor(Arc::clone(&ctx.sent_body));

        let (client, auth_wait) = self.build_client_from_ctx(ctx).await?;
        let started = Instant::now() - auth_wait;
        let deadline = ctx.deadline;
        if !stream {
            let resp = client
                .invoke_model()
                .model_id(upstream_id)
                .content_type("application/json")
                .accept("application/json")
                .body(Blob::new(Vec::from(bytes)))
                .customize()
                .interceptor(sent_body)
                .send()
                .await
                .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
            let json: Value = serde_json::from_slice(resp.body().as_ref())
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;
            return Ok(NativeMessages::Json(json));
        }

        let mut resp = client
            .invoke_model_with_response_stream()
            .model_id(upstream_id)
            .content_type("application/json")
            .accept("application/json")
            .body(Blob::new(Vec::from(bytes)))
            .customize()
            .interceptor(sent_body)
            .send()
            .await
            .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;

        let capture = aisix_gateway::tap_upstream_body(true, UpstreamBodyFormat::JsonLines);
        // The first event is awaited here, before the response is committed,
        // so an exception Bedrock raises before any content (a throttle is
        // the common one) fails this attempt and the caller can fail over.
        let first = match deadline {
            Some(d) => tokio::time::timeout(d.saturating_sub(started.elapsed()), resp.body.recv())
                .await
                .map_err(|_| BridgeError::Timeout {
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    cause: String::new(),
                })?,
            None => resp.body.recv().await,
        };
        let first = match first {
            Ok(Some(event)) => event_bytes(event, capture.as_deref()),
            Ok(None) => return Err(BridgeError::StreamAborted),
            Err(e) => {
                if let (Some(capture), Some(payload)) =
                    (&capture, crate::errors::stream_error_payload(&e))
                {
                    capture.push_json_frame(payload);
                }
                return Err(match stream_error(&e) {
                    Ok(exception) => exception.into_bridge_error(),
                    Err(error) => error,
                });
            }
        };
        let frames = async_stream::stream! {
            if let Some(frame) = first {
                yield Ok(frame);
            }
            loop {
                match resp.body.recv().await {
                    Ok(Some(event)) => {
                        if let Some(frame) = event_bytes(event, capture.as_deref()) {
                            yield Ok(frame);
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        if let (Some(capture), Some(payload)) = (&capture, crate::errors::stream_error_payload(&e)) {
                            capture.push_json_frame(payload);
                        }
                        match stream_error(&e) {
                            Ok(exception) => yield Ok(platform::error_frame(exception.kind, &exception.message)),
                            Err(error) => yield Err(error),
                        }
                        break;
                    }
                }
            }
        };
        Ok(NativeMessages::Stream(Box::pin(frames)))
    }

    pub(crate) async fn native_count_tokens(
        &self,
        body: Value,
        ctx: &BridgeContext,
    ) -> Result<Value, BridgeError> {
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        crate::profile::resolve(&self.http, &ctx.provider_key, upstream_id).await;
        // CountTokens names the base model: no inference-profile prefix, no
        // ARN path, the model an application inference profile routes to.
        let capability = capability_id(upstream_id);
        let model_id = strip_region_prefix(&capability);
        let mut invoke =
            platform::bedrock_count_tokens_invoke_body(&body, ctx.provider_key.request.as_ref());
        if let Some(r) = ctx.provider_key.request.as_ref() {
            aisix_gateway::body_overrides::apply_drop_params(&mut invoke, &r.drop_params);
        }
        let bytes = Vec::from(
            aisix_gateway::json_body(&invoke)
                .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?,
        );
        drop(invoke);
        let input = CountTokensInput::InvokeModel(
            InvokeModelTokensRequest::builder()
                .body(Blob::new(bytes))
                .build()
                .map_err(|e| BridgeError::Config(e.to_string()))?,
        );
        let (client, auth_wait) = self.build_client_from_ctx(ctx).await?;
        let started = Instant::now() - auth_wait;
        let runtime = client
            .count_tokens()
            .model_id(model_id)
            .input(input)
            .send()
            .await
            .map_err(|e| crate::errors::sdk_error(e, started, ctx.deadline));
        match runtime {
            Ok(resp) => Ok(serde_json::json!({"input_tokens": resp.input_tokens()})),
            // bedrock-runtime's CountTokens does not count every Claude model
            // (those Bedrock serves only through cross-region inference); AWS
            // counts them on Bedrock Mantle's Anthropic count_tokens instead.
            // The same 400 also refuses an invalid body, so when Mantle refuses
            // too the caller gets CountTokens' own error, as from `/v1/messages`;
            // a transient Mantle failure stays the caller's to retry.
            Err(
                runtime_error @ BridgeError::UpstreamStatus {
                    status: 400 | 404, ..
                },
            ) if model_id.to_ascii_lowercase().contains("claude") => {
                let runtime_response = aisix_gateway::response_tap::take_upstream_response();
                match mantle_count_tokens(&body, model_id, ctx, started).await {
                    Ok(count) => Ok(count),
                    // A host with no address is a region without Mantle.
                    Err(mantle_error)
                        if is_transient(&mantle_error) && !is_unresolved_host(&mantle_error) =>
                    {
                        Err(mantle_error)
                    }
                    Err(mantle_error) => {
                        tracing::warn!(
                            model = model_id,
                            error = %mantle_error,
                            "Bedrock Mantle count_tokens failed; returning CountTokens' error"
                        );
                        if let Some(captured) = runtime_response {
                            aisix_gateway::response_tap::restore_upstream_response(captured);
                        }
                        Err(runtime_error)
                    }
                }
            }
            Err(e) => Err(e),
        }
    }

    /// `CountTokens` over Converse content, for the models Bedrock's
    /// Anthropic routes do not serve. The answer, a refusal included, is
    /// Bedrock's own.
    pub(crate) async fn count_converse_tokens(
        &self,
        system: Vec<SystemContentBlock>,
        messages: Vec<Message>,
        tool_config: Option<ToolConfiguration>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<u64, BridgeError> {
        // The base model, as in `native_count_tokens`, or the ARN when the
        // model behind it is not known.
        let capability = capability_id(upstream_id);
        let model_id = match BedrockPublisher::from_model_id(&capability) {
            Some(_) => strip_region_prefix(&capability),
            None => upstream_id,
        };
        let input = CountTokensInput::Converse(
            ConverseTokensRequest::builder()
                .set_system((!system.is_empty()).then_some(system))
                .set_messages(Some(messages))
                .set_tool_config(tool_config)
                .build(),
        );
        let (client, auth_wait) = self.build_client_from_ctx(ctx).await?;
        let started = Instant::now() - auth_wait;
        let counted = client
            .count_tokens()
            .model_id(model_id)
            .input(input)
            .customize()
            .interceptor(StableJsonBodyInterceptor::for_converse_count(ctx))
            .send()
            .await
            .map_err(|e| crate::errors::sdk_error(e, started, ctx.deadline))?;
        u64::try_from(counted.input_tokens()).map_err(|_| {
            BridgeError::UpstreamDecode("CountTokens answered a negative count".into())
        })
    }
}

fn is_transient(error: &BridgeError) -> bool {
    match error {
        BridgeError::UpstreamStatus { status, .. } => *status == 429 || *status >= 500,
        BridgeError::Timeout { .. }
        | BridgeError::Transport(_)
        | BridgeError::TransportWithDiagnostic { .. } => true,
        _ => false,
    }
}

fn is_unresolved_host(error: &BridgeError) -> bool {
    matches!(
        error,
        BridgeError::Transport(_) | BridgeError::TransportWithDiagnostic { .. }
    ) && error.to_string().contains("dns error")
}

static MANTLE_ENDPOINT: OnceLock<Option<String>> = OnceLock::new();

/// Install `upstream.bedrock.mantle_endpoint`. Called once during boot.
pub fn init_mantle_endpoint(endpoint: Option<String>) {
    let _ = MANTLE_ENDPOINT.set(endpoint.filter(|e| !e.trim().is_empty()));
}

const MANTLE_MESSAGES_PATH: &str = "/anthropic/v1/messages";

/// `{mantle}/anthropic/v1/messages/count_tokens`, where `{mantle}` is the
/// configured endpoint (which may already end in the messages path) or the
/// public regional host.
fn mantle_count_tokens_url(region: &str) -> String {
    let base = match MANTLE_ENDPOINT.get().cloned().flatten() {
        Some(configured) => {
            let base = configured.trim().trim_end_matches('/').to_string();
            if base.ends_with(MANTLE_MESSAGES_PATH) {
                base
            } else {
                format!("{base}{MANTLE_MESSAGES_PATH}")
            }
        }
        None => format!("https://bedrock-mantle.{region}.api.aws{MANTLE_MESSAGES_PATH}"),
    };
    format!("{base}/count_tokens")
}

/// The region a Mantle endpoint is in, from its host:
/// `bedrock-mantle.<region>.api.aws`, or the interface VPC endpoint
/// `vpce-….bedrock-mantle.<region>.vpce.amazonaws.com`.
fn mantle_region(url: &reqwest::Url) -> Option<&str> {
    let mut labels = url.host_str()?.split('.');
    labels.find(|label| *label == "bedrock-mantle")?;
    labels.next().filter(|region| region.contains('-'))
}

/// The body fields a provider key may name that counting refuses: they only
/// shape the generation, or belong in the headers.
const NOT_COUNTED: &[&str] = &[
    "stream",
    "metadata",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "service_tier",
    "anthropic_beta",
    "anthropic_version",
];

/// Count on Bedrock Mantle's Anthropic `count_tokens`: the base model id,
/// the request's messages, `system` and `tools`, and the options counting
/// reads (`thinking`, `tool_choice`, `output_config`, `context_management`),
/// with the betas they need in the header, authenticated like
/// every other Bedrock call on the provider key: its bearer API key, or
/// SigV4 (service `bedrock`).
async fn mantle_count_tokens(
    body: &Value,
    model_id: &str,
    ctx: &BridgeContext,
    started: Instant,
) -> Result<Value, BridgeError> {
    // CountTokens spent part of the one budget.
    let deadline = ctx.deadline.map(|d| d.saturating_sub(started.elapsed()));
    let creds = BedrockSecret::parse(&ctx.provider_key.api_key)?;
    let mut count = serde_json::Map::new();
    count.insert("model".to_string(), Value::String(model_id.to_string()));
    for key in [
        "messages",
        "system",
        "tools",
        "thinking",
        "tool_choice",
        "output_config",
        "context_management",
    ] {
        if let Some(v) = body.get(key).filter(|v| !v.is_null()) {
            count.insert(key.to_string(), v.clone());
        }
    }
    // The fields the provider key's body overrides name, as on InvokeModel.
    for key in platform::override_fields(ctx.provider_key.request.as_ref()) {
        if NOT_COUNTED.contains(&key) {
            continue;
        }
        if let (false, Some(v)) = (count.contains_key(key), body.get(key)) {
            count.insert(key.to_string(), v.clone());
        }
    }
    // A display cannot change the count, and Bedrock refuses some values.
    if let Some(thinking) = count.get_mut("thinking").and_then(Value::as_object_mut) {
        thinking.shift_remove("display");
    }
    if let Some(format) = body.get("output_format") {
        count.insert("output_format".to_string(), format.clone());
        platform::fold_output_format(&mut count);
    }
    let mut count = Value::Object(count);
    // As on InvokeModel: Bedrock refuses a marker's `scope`.
    aisix_provider_anthropic::wire::retain_cache_control_fields(&mut count, |k| {
        matches!(k, "type" | "ttl")
    });
    let betas = platform::count_tokens_betas(&count).join(",");
    let bytes = Vec::from(
        aisix_gateway::json_body(&count)
            .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?,
    );
    let url = mantle_count_tokens_url(creds.region());

    let mut unsigned = vec![
        ("content-type".to_string(), "application/json".to_string()),
        ("anthropic-version".to_string(), "2023-06-01".to_string()),
    ];
    if !betas.is_empty() {
        unsigned.push(("anthropic-beta".to_string(), betas));
    }
    let auth = creds.request_auth(deadline).await?;
    let client = aisix_gateway::upstream_tls::raw_client_for_provider_key(
        ctx.provider_key.upstream_connection().as_ref(),
    );
    let endpoint = aisix_gateway::url_cache::cached_endpoint_url(
        &ctx.provider_key_id,
        "bedrock/mantle-count-tokens",
        &[&url],
        || Ok::<_, BridgeError>(url.clone()),
    )?;
    // Signed for the URL as it is sent and the region that receives it: one
    // configured endpoint serves the keys of every region.
    let (url, region) = match &endpoint {
        aisix_gateway::url_cache::EndpointUrl::Parsed(parsed) => (
            parsed.as_str(),
            mantle_region(parsed).unwrap_or(creds.region()),
        ),
        aisix_gateway::url_cache::EndpointUrl::Unparsed(raw) => (raw.as_str(), creds.region()),
    };
    let signed = crate::bridge::auth_headers(&auth, region, "POST", url, &unsigned, &bytes)?;
    let mut req = endpoint.post_on(&client).body(bytes);
    for (name, value) in unsigned.iter().chain(signed.iter()) {
        req = req.header(name, value);
    }
    if let Some(d) = ctx.deadline {
        req = req.timeout(d.saturating_sub(started.elapsed()));
    }
    let resp = req
        .send()
        .await
        .map_err(aisix_gateway::send_error(started))?;
    let resp = aisix_gateway::tap_upstream_response(resp);
    let status = resp.status();
    if !status.is_success() {
        let retry_after = aisix_gateway::parse_retry_after(resp.headers());
        let kind = resp
            .headers()
            .get("x-amzn-errortype")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let body =
            aisix_gateway::read_body_capped(resp, aisix_gateway::MAX_UPSTREAM_ERROR_BODY_BYTES)
                .await;
        return Err(crate::errors::upstream_error(
            status.as_u16(),
            kind,
            None,
            aisix_gateway::upstream_error_message(&body.bytes),
            retry_after,
            started,
        )
        .with_body_read_error(body.read_error));
    }
    let json: Value = aisix_gateway::upstream_json(resp, started).await?;
    let tokens = json
        .get("input_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            BridgeError::UpstreamDecode("count_tokens answer carries no input_tokens".into())
        })?;
    Ok(serde_json::json!({"input_tokens": tokens}))
}

/// One stream event as an Anthropic SSE frame. A `chunk` carries the
/// Anthropic event JSON itself.
fn event_bytes(event: ResponseStream, capture: Option<&UpstreamBodyTap>) -> Option<bytes::Bytes> {
    let ResponseStream::Chunk(part) = event else {
        return None;
    };
    let payload = part.bytes?;
    if let Some(capture) = capture {
        capture.push_json_frame(payload.as_ref());
    }
    Some(platform::event_frame(payload.as_ref()))
}

/// An exception Bedrock raised inside the event stream, in Anthropic's
/// error taxonomy so an Anthropic client's retry logic reads it.
struct StreamException {
    kind: &'static str,
    status: Option<u16>,
    message: String,
    code: Option<String>,
}

fn stream_error(
    e: &SdkError<ResponseStreamError, aws_smithy_types::event_stream::RawMessage>,
) -> Result<StreamException, BridgeError> {
    let Some(svc) = e.as_service_error() else {
        return Err(crate::errors::stream_transport_error(
            "native messages stream",
            e,
        ));
    };
    let (kind, status) = match svc {
        ResponseStreamError::ThrottlingException(_) => ("rate_limit_error", Some(429)),
        ResponseStreamError::ServiceUnavailableException(_) => ("overloaded_error", Some(529)),
        ResponseStreamError::ValidationException(_) => ("invalid_request_error", Some(400)),
        ResponseStreamError::ModelTimeoutException(_) => ("timeout_error", Some(504)),
        ResponseStreamError::InternalServerException(_) => ("api_error", Some(500)),
        // The model backend's own status, when Bedrock relays one.
        ResponseStreamError::ModelStreamErrorException(inner) => {
            match inner.original_status_code() {
                Some(429) => ("rate_limit_error", Some(429)),
                Some(503 | 529) => ("overloaded_error", Some(529)),
                Some(400) => ("invalid_request_error", Some(400)),
                Some(c) => ("api_error", u16::try_from(c).ok()),
                None => ("api_error", Some(502)),
            }
        }
        _ => ("api_error", None),
    };
    // The upstream's own text; a status-keyed phrase only when it sent none.
    let message = svc
        .meta()
        .message()
        .filter(|m| !m.is_empty())
        .map(|m| aisix_gateway::truncate_lossy(m, aisix_gateway::MAX_UPSTREAM_ERROR_MESSAGE_BYTES))
        .unwrap_or_else(|| match status {
            Some(s) => format!("upstream reported stream error {s}"),
            None => "upstream reported a stream error".to_string(),
        });
    Ok(StreamException {
        kind,
        status,
        message,
        code: svc.meta().code().map(str::to_string),
    })
}

impl StreamException {
    fn into_bridge_error(self) -> BridgeError {
        BridgeError::UpstreamInBand {
            status: self.status,
            message: self.message,
            parsed: Some(Box::new(aisix_gateway::UpstreamErrorView {
                kind: self.code.or(Some(self.kind.to_string())),
                message: None,
                code: None,
                param: None,
                native_body: None,
            })),
            wire: aisix_gateway::UpstreamWire::Bedrock,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_stream_non_service_error_retains_the_transport_cause() {
        use aws_smithy_runtime_api::client::result::ConnectorError;

        let cause = std::io::Error::new(std::io::ErrorKind::ConnectionReset, "diagnostic marker");
        let error = SdkError::dispatch_failure(ConnectorError::io(Box::new(cause)));
        let Err(BridgeError::TransportWithDiagnostic {
            message,
            diagnostic,
        }) = stream_error(&error)
        else {
            panic!("expected typed transport failure");
        };
        assert_eq!(message, "connection reset");
        assert!(diagnostic.contains("native messages stream"));
        assert!(diagnostic.contains("diagnostic marker"));
    }

    #[test]
    fn native_stream_service_exception_preserves_anthropic_error_kind_and_message() {
        use aws_smithy_types::error::ErrorMetadata;

        let exception = aws_sdk_bedrockruntime::types::error::ThrottlingException::builder()
            .meta(
                ErrorMetadata::builder()
                    .message("model rate limited")
                    .build(),
            )
            .build();
        let error = SdkError::service_error(
            ResponseStreamError::ThrottlingException(exception),
            aws_smithy_types::event_stream::RawMessage::Invalid(None),
        );
        let Ok(exception) = stream_error(&error) else {
            panic!("expected an upstream service exception");
        };
        assert_eq!(exception.kind, "rate_limit_error");
        assert_eq!(exception.message, "model rate limited");
    }

    #[test]
    fn claude_ids_take_the_anthropic_route() {
        for id in [
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "us.anthropic.claude-haiku-4-5-20251001-v1:0",
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-v1:0",
            "arn:aws:bedrock:us-east-1:123456789012:custom-model/anthropic.claude-3-haiku-20240307-v1:0:200k/abc123",
        ] {
            assert!(serves_anthropic_messages(id), "{id}");
        }
        for id in [
            "meta.llama3-3-70b-instruct-v1:0",
            "openai.gpt-oss-120b-1:0",
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcd1234",
        ] {
            assert!(!serves_anthropic_messages(id), "{id}");
        }
    }

    #[test]
    fn a_mantle_endpoint_names_its_own_region() {
        for (url, region) in [
            (
                "https://bedrock-mantle.eu-west-1.api.aws/x",
                Some("eu-west-1"),
            ),
            (
                "https://vpce-1-a.bedrock-mantle.us-east-2.vpce.amazonaws.com/x",
                Some("us-east-2"),
            ),
            ("https://proxy.internal/x", None),
        ] {
            let url = reqwest::Url::parse(url).unwrap();
            assert_eq!(mantle_region(&url), region, "{url}");
        }
    }
}
