//! Gemini generateContent wire protocol (including Antigravity enterprise gateway URLs).
pub(crate) mod native;
mod request;
mod response;

use aisix_gateway::{BridgeError, ChatChunk, ChatFormat, ChatResponse, GeminiAction};
use aisix_obs::{CapturedContent, OutputCollector, OutputWire};
use axum::response::sse::{Event, KeepAlive};
use axum::{
    extract::{FromRequestParts, State},
    http::Method,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};

use crate::{auth::AuthenticatedKey, client_ip::ClientContext, ProxyError, ProxyState};

/// Labels name the method, not the API version the caller's path spells:
/// `/v1/models/{model}:{method}` is the same endpoint as `/v1beta/models/…`.
pub(crate) const ENDPOINT: &str = "/v1beta/models/:model:generateContent";
pub(crate) const STREAM_ENDPOINT: &str = "/v1beta/models/:model:streamGenerateContent";
pub(crate) const COUNT_ENDPOINT: &str = "/v1beta/models/:model:countTokens";

/// The endpoint label of a route serving `action`.
pub(crate) fn endpoint(action: GeminiAction) -> &'static str {
    match action {
        GeminiAction::Generate => ENDPOINT,
        GeminiAction::Stream => STREAM_ENDPOINT,
        GeminiAction::CountTokens => COUNT_ENDPOINT,
    }
}

pub(crate) fn unsupported_target() -> ProxyError {
    ProxyError::InvalidRequest("this model has no Gemini or OpenAI Chat Completions target".into())
}

/// The model and method a request path names on the Gemini routes this
/// gateway serves. Every reader of such a path goes through here, so a
/// method served by one is reserved, authenticated and labelled by all.
pub(crate) fn path(path: &str) -> Option<(&str, GeminiAction)> {
    let model_action = if let Some(short) = path
        .strip_prefix("/v1beta/models/")
        .or_else(|| path.strip_prefix("/v1/models/"))
    {
        short
    } else {
        let mut segments = path.strip_prefix("/v1beta1/projects/")?.splitn(7, '/');
        if segments.next()?.is_empty()
            || segments.next()? != "locations"
            || segments.next()?.is_empty()
            || segments.next()? != "publishers"
            || segments.next()? != "google"
            || segments.next()? != "models"
        {
            return None;
        }
        segments.next()?
    };
    let (model, method) = model_action.rsplit_once(':')?;
    if model.is_empty() {
        return None;
    }
    [
        GeminiAction::Generate,
        GeminiAction::Stream,
        GeminiAction::CountTokens,
    ]
    .into_iter()
    .find(|action| action.method() == method)
    .map(|action| (model, action))
}

pub(crate) async fn entry(
    State(state): State<ProxyState>,
    req: axum::extract::Request,
) -> Response {
    use axum::extract::FromRequest;
    let (mut parts, raw_body) = req.into_parts();
    let started = crate::attribution::request_started();
    let route = path(parts.uri.path()).map(|(m, s)| (m.to_owned(), s));
    let Some((model, action)) = route.filter(|_| parts.method == Method::POST) else {
        let client = ClientContext::from_request_parts(&mut parts, &state)
            .await
            .unwrap();
        return crate::passthrough_route::entry(
            State(state),
            client,
            axum::extract::Request::from_parts(parts, raw_body),
        )
        .await;
    };
    let stream = action == GeminiAction::Stream;
    let operation = match action {
        GeminiAction::Generate | GeminiAction::Stream => crate::operation::CHAT,
        GeminiAction::CountTokens => crate::operation::COUNT_TOKENS,
    };
    let auth = match AuthenticatedKey::from_request_parts(&mut parts, &state).await {
        Ok(auth) => auth,
        Err(e) => return e.gemini_response(),
    };
    let client = ClientContext::from_request_parts(&mut parts, &state)
        .await
        .unwrap();
    let model = percent_encoding::percent_decode_str(&model).decode_utf8();
    let reject = |err| {
        crate::reject::reject_before_dispatch(
            &state,
            "POST",
            client.endpoint,
            &client.request_id,
            Some(&auth.entry.id),
            started,
            crate::reject::Envelope::Gemini,
            err,
        )
    };
    let reject_with_usage =
        |snapshot: &aisix_core::AisixSnapshot, err: ProxyError, body: Option<&Value>| {
            let requested_model = model.as_deref().unwrap_or_default();
            if !requested_model.is_empty() {
                let _ = crate::model_resolve::resolve_model(snapshot, requested_model);
            }
            if let Some(body) = body {
                crate::usage_attr::note_failure_request(snapshot, || body.to_string());
            }
            let status = err.status().as_u16();
            let event_error = crate::usage_attr::EventError::of(&err);
            let response = reject(err);
            crate::usage_attr::emit_error_usage_event(
                &state,
                snapshot,
                operation,
                crate::inbound_protocol_for_endpoint(client.endpoint),
                &client.request_id,
                requested_model,
                &auth.entry.id,
                status,
                event_error,
                false,
                &client,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                String::new(),
            );
            response
        };
    if stream
        && !url::form_urlencoded::parse(parts.uri.query().unwrap_or_default().as_bytes())
            .filter_map(|(name, value)| (name == "alt").then_some(value))
            .eq(["sse"])
    {
        let snapshot = state.snapshot.load();
        crate::usage_attr::note_rejected_request_body(
            &snapshot,
            raw_body,
            state.request_body_limit_bytes,
        )
        .await;
        return reject_with_usage(
            &snapshot,
            ProxyError::InvalidRequest("streamGenerateContent requires alt=sse".into()),
            None,
        );
    }
    let body = match Json::<Value>::from_request(
        axum::extract::Request::from_parts(parts, raw_body),
        &state,
    )
    .await
    {
        Ok(Json(body)) => body,
        Err(e) => {
            return reject(crate::error::proxy_error_from_json_rejection(
                e,
                state.request_body_limit_bytes,
            ))
        }
    };
    let model = match model.as_deref() {
        Ok(m) => m,
        Err(_) => {
            return reject_with_usage(
                &state.snapshot.load(),
                ProxyError::InvalidRequest("invalid UTF-8 model name".into()),
                Some(&body),
            );
        }
    };
    let mut body = match action {
        GeminiAction::CountTokens => request::counted_request(body),
        GeminiAction::Generate | GeminiAction::Stream => body,
    };
    request::list_parts(&mut body);
    let chat = match request::translate(model, stream, &body) {
        Ok(r) => r,
        Err(e) => return reject_with_usage(&state.snapshot.load(), e, Some(&body)),
    };
    if action == GeminiAction::CountTokens {
        return crate::count_tokens::serve_gemini(&state, auth, client, chat, body, started).await;
    }
    crate::chat::serve(&state, auth, client, chat, Some(body), started).await
}

pub(crate) fn google_status(code: u16) -> &'static str {
    match code {
        400 | 413 | 415 | 422 => "INVALID_ARGUMENT",
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        408 | 504 => "DEADLINE_EXCEEDED",
        409 => "ABORTED",
        429 => "RESOURCE_EXHAUSTED",
        499 => "CANCELLED",
        501 => "UNIMPLEMENTED",
        502 | 503 => "UNAVAILABLE",
        _ => "INTERNAL",
    }
}

pub(crate) fn error(code: u16, message: &str) -> Value {
    json!({"error":{"code":code,"status":google_status(code),"message":message}})
}

pub(crate) fn native_error(err: &BridgeError) -> Option<&Value> {
    match err {
        BridgeError::UpstreamStatus { parsed, .. } | BridgeError::UpstreamInBand { parsed, .. } => {
            parsed.as_ref()?.native_body.as_ref()
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wire {
    OpenAi,
    Converted {
        audio_mime: Option<&'static str>,
        /// The origin tag of the provider key that answered: the
        /// signatures it issued are tagged with it.
        origin: Option<[u8; 8]>,
    },
    Native,
}

impl Wire {
    pub(crate) fn for_target(client: &ClientContext, native: bool) -> Self {
        if !matches!(client.endpoint, ENDPOINT | STREAM_ENDPOINT) {
            Self::OpenAi
        } else if native {
            Self::Native
        } else {
            Self::Converted {
                audio_mime: None,
                origin: None,
            }
        }
    }

    /// The heartbeat of a stream on this wire.
    pub(crate) fn keep_alive(self, interval: std::time::Duration) -> KeepAlive {
        let keep_alive = KeepAlive::new().interval(interval);
        match self {
            Self::OpenAi => keep_alive,
            Self::Converted { .. } | Self::Native => {
                keep_alive.event(Event::default().data(crate::sse_keepalive::GEMINI_HEARTBEAT_DATA))
            }
        }
    }

    pub(crate) fn for_attempt(self, ctx: &aisix_gateway::BridgeContext) -> Self {
        match self {
            Self::Converted { .. } => Self::Converted {
                audio_mime: ctx.chat_audio_mime.get().copied(),
                origin: aisix_gateway::tool_calls::thought_signature_origin(&ctx.provider_key_id)
                    .and_then(|o| o.into_bytes().try_into().ok()),
            },
            wire => wire,
        }
    }

    pub(crate) fn unary(
        self,
        now: i64,
        resp: ChatResponse,
        req: &ChatFormat,
        content_cap: Option<u32>,
    ) -> (Response, Option<CapturedContent>) {
        let capture = content_cap.map(|cap| {
            let content = CapturedContent::new(
                &crate::chat::captured_request_json(req),
                &crate::chat::answer_with_refusal(&resp.message),
                cap as usize,
            );
            (content, cap)
        });
        let body = match self {
            Self::OpenAi => {
                let content = capture.map(|(c, cap)| {
                    c.with_output(crate::chat::chat_message_output(&resp.message, cap))
                });
                return (
                    Json(crate::render::render_response(now, resp, &req.model)).into_response(),
                    content,
                );
            }
            // A native body goes out as `native_unary` renders it.
            Self::Native => {
                let openai = crate::render::render_response(now, resp, &req.model);
                response::unary(
                    serde_json::to_value(openai).expect("serializable chat completion"),
                    None,
                    None,
                )
            }
            Self::Converted { audio_mime, origin } => {
                let openai = crate::render::render_response(now, resp, &req.model);
                response::unary(
                    serde_json::to_value(openai).expect("serializable chat completion"),
                    audio_mime,
                    origin,
                )
            }
        };
        let content = capture.map(|(c, cap)| {
            c.with_output(Some(OutputCollector::from_body(
                OutputWire::Gemini,
                cap as usize,
                &body,
            )))
        });
        (Json(body).into_response(), content)
    }
}

/// A non-streamed native response: `raw`, the upstream's body as
/// [`native::chat`] returned it, with what the output policy rewrote in
/// `resp` spliced in.
pub(crate) fn native_unary(
    raw: Vec<u8>,
    resp: ChatResponse,
    req: &ChatFormat,
    content_cap: Option<u32>,
) -> (Response, Option<CapturedContent>) {
    let body = native::render_body(raw, &resp);
    let content = content_cap.map(|cap| {
        CapturedContent::new(
            &crate::chat::captured_request_json(req),
            &resp.message.content_str(),
            cap as usize,
        )
        .with_output(
            serde_json::from_slice(&body)
                .ok()
                .map(|v| OutputCollector::from_body(OutputWire::Gemini, cap as usize, &v)),
        )
    });
    let response = (
        [(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        )],
        body,
    )
        .into_response();
    (response, content)
}

#[derive(Default)]
pub(crate) struct Encoder {
    converted: response::Stream,
}

impl Encoder {
    pub(crate) fn chunk(
        &mut self,
        wire: Wire,
        now: i64,
        chunk: ChatChunk,
        alias: &str,
    ) -> Option<Event> {
        let openai = crate::render::render_chunk(now, chunk, alias);
        // A native stream is relayed frame by frame, never encoded here.
        let (audio_mime, origin) = match wire {
            Wire::Converted { audio_mime, origin } => (audio_mime, origin),
            Wire::Native => (None, None),
            Wire::OpenAi => {
                // Not `Event::json_data`: it searches each of the serializer's
                // small writes for line breaks, which compact JSON never has.
                let json = serde_json::to_string(&openai).expect("serializable chat chunk");
                return Some(Event::default().data(json));
            }
        };
        self.converted
            .chunk(
                serde_json::to_value(openai).expect("serializable chat chunk"),
                audio_mime,
                origin,
            )
            .map(|v| Event::default().data(v.to_string()))
    }

    pub(crate) fn finish(&mut self, wire: Wire) -> Option<Event> {
        match wire {
            Wire::Native => None,
            Wire::OpenAi => Some(Event::default().data("[DONE]")),
            Wire::Converted { .. } => self
                .converted
                .finish()
                .map(|v| Event::default().data(v.to_string())),
        }
    }
}

pub(crate) fn guardrail_event(wire: Wire, name: Option<&str>, unavailable: Option<&str>) -> Event {
    stream_error(
        wire,
        422,
        crate::error::guardrail_block_frame_payload(name, unavailable),
        None,
    )
}

pub(crate) fn stream_error(
    wire: Wire,
    code: u16,
    payload: String,
    native: Option<&Value>,
) -> Event {
    if wire == Wire::OpenAi {
        if aisix_gateway::wants_upstream_error_body() {
            crate::attribution::note_client_error_body(format!(
                "event: error\ndata: {payload}\n\n"
            ));
        }
        return Event::default().event("error").data(payload);
    }
    Event::default().data(stream_error_body(code, payload, native))
}

/// The `data` of a Gemini stream's error frame, as [`stream_error`] sends it.
pub(crate) fn stream_error_body(code: u16, payload: String, native: Option<&Value>) -> String {
    let body = native.cloned().unwrap_or_else(|| {
        let v = serde_json::from_str::<Value>(&payload).unwrap_or_default();
        error(
            code,
            v.pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("Stream failed"),
        )
    });
    let body = body.to_string();
    if aisix_gateway::wants_upstream_error_body() {
        crate::attribution::note_client_error_body(format!("data: {body}\n\n"));
    }
    body
}

pub(crate) use request::{
    has_execution, needs_policy_input, policy_input, redact, translate, with_model_effort,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A chat event is what axum's `Event::json_data` makes of the chunk,
    /// byte for byte.
    #[tokio::test]
    async fn a_chat_event_has_the_bytes_of_json_data() {
        let mut chunks: Vec<ChatChunk> = [
            "hello",
            "",
            "line\nline\r\n\ttab \"quoted\" back\\slash \u{0}\u{1f}",
            "你好 🦀 \u{2028}\u{feff}",
        ]
        .into_iter()
        .map(|text| {
            serde_json::from_value(json!({
                "id": "chatcmpl-1", "model": "up", "delta": {"content": text},
            }))
            .unwrap()
        })
        .collect();
        chunks.push(
            serde_json::from_value(json!({
                "id": "chatcmpl-1", "model": "up", "choice_index": 1,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [{"index": 0, "function": {"arguments": "{\"a\":\n1.5}"}}],
                    "refusal": "no\nway",
                },
                "finish_reason": "stop",
                "logprobs": {"content": [{"token": "\n", "logprob": -1e-7}]},
            }))
            .unwrap(),
        );
        // A part that is kept as the text it came in, spread over lines.
        let spread = "{\"id\": \"chatcmpl-1\", \"model\": \"up\", \"delta\": {\"content\": \"x\"},
            \"logprobs\": {\r\n \"content\": [ {\"token\": \"a \\n\"} ] } }";
        chunks.push(serde_json::from_str(spread).unwrap());
        async fn bytes(event: Event) -> bytes::Bytes {
            let events = futures::stream::iter([Ok::<_, std::convert::Infallible>(event)]);
            let body = axum::response::Sse::new(events).into_response().into_body();
            axum::body::to_bytes(body, usize::MAX).await.unwrap()
        }
        for chunk in chunks {
            let want = crate::render::render_chunk(7, chunk.clone(), "alias");
            let want = bytes(Event::default().json_data(want).unwrap()).await;
            let got = Encoder::default()
                .chunk(Wire::OpenAi, 7, chunk, "alias")
                .unwrap();
            assert_eq!(bytes(got).await, want);
            assert!(want.starts_with(b"data: {") && want.ends_with(b"}\n\n"));
        }
    }
}
