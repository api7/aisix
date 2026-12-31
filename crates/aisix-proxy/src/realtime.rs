//! `/v1/realtime` — OpenAI Realtime WebSocket relay (#721,
//! AISIX-Cloud#873 §⑤).
//!
//! Authenticates on connect, resolves the target Model from `?model=`,
//! opens the provider WebSocket and relays frames bidirectionally.
//!
//! The relay is verbatim with one exception, the model a session names — see
//! [`restamp_session_model_out`] and its mirror, and
//! [`force_transcription_model`].
//!
//! ## Protocol scope
//!
//! v1 relays the **OpenAI Realtime wire protocol**: adapter `openai`
//! (api.openai.com and any OpenAI-compatible `api_base`, which covers
//! xAI-style vendors) and `azure-openai` (`{base}/openai/v1/realtime
//! ?model=…`, or `{base}/openai/realtime?api-version=…&deployment=…` for a
//! dated `api_version` or a beta client; `api-key` header). Gemini Live / AWS
//! Bedrock speak entirely different session/event models and need a
//! cross-protocol translation layer (LiteLLM ships those as dedicated
//! per-provider `transform_realtime_request/response` modules) — that is
//! a separate feature, not part of this endpoint.
//!
//! OpenAI's Realtime API is GA and its GA endpoint **rejects**
//! `openai-beta: realtime=v1` (`beta_api_shape_disabled`), so the
//! gateway does not send it on its own. Beta and GA use different event
//! vocabularies, so the opt-in belongs to the caller that parses those
//! events: a client that sends the beta opt-in — as the `openai-beta`
//! header, or as the `openai-beta.realtime-v1` subprotocol item that the
//! browser flow uses — has it forwarded upstream, and nothing else does.
//!
//! ## Transcription sessions
//!
//! `intent` is forwarded. OpenAI and Azure's v1 route open a transcription
//! session for `intent=transcription` only when the URL names no model, so it
//! is left out there and the session's transcription configuration names it
//! instead ([`force_transcription_model`]). `model` stays required on the
//! gateway: it is what the caller is authorized for and billed by.
//!
//! ## Auth
//!
//! Two credential channels, checked before the upgrade completes:
//!
//! 1. `Authorization: Bearer <key>` / `x-api-key` headers — server-side
//!    clients (LiteLLM parity: `user_api_key_auth_websocket`).
//! 2. The `sec-websocket-protocol` item `openai-insecure-api-key.<key>`
//!    — browser clients cannot set headers; this is the documented
//!    OpenAI browser flow. The gateway echoes the `realtime` subprotocol
//!    when offered.
//!
//! Auth/ACL/quota failures reject the HTTP upgrade itself (401/403/429
//! envelope) rather than accept-then-close-1008: same enforcement point,
//! observable to every WS client as a failed handshake.
//!
//! ## Forwarded client headers
//!
//! The ProviderKey's `request.forward_client_headers` applies here as on
//! every other `/v1/*` face: the named headers ride the upstream
//! handshake, and a named credential slot displaces the ProviderKey's own
//! rather than joining it. The handshake slots this surface owns are the
//! one addition to the shared refusals — see [`REALTIME_HANDSHAKE_SLOTS`].
//! `request.default_headers` is a separate feature that this face has
//! never applied.
//!
//! ## Usage
//!
//! The relay harvests `response.done` usage frames (and, on a transcription
//! session, `conversation.item.input_audio_transcription.completed` usage, in
//! tokens or in seconds of audio)
//! from the upstream stream and emits ONE aggregated UsageEvent per
//! session (`inbound_protocol = "realtime"`).
//!
//! ## Token limits
//!
//! Each usage frame is charged to the session's token limits as it arrives.
//! While one of them is spent, a client's `response.create` is answered with
//! an `error` event instead of being forwarded, and a response the upstream
//! starts by itself is cancelled and its events withheld ([`CancelledResponses`]).
//! Everything else keeps flowing, and responses resume once the window has
//! room. A transcription session has no response to refuse: its tokens are
//! charged as they are reported, and the limit applies to the next session.

pub(crate) mod fun_asr;
mod socket;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use aisix_core::models::model::Adapter;
use aisix_obs::{AccessLog, ErrorSource, UsageEvent};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, Method};
use axum::response::{IntoResponse, Response};
use futures::{SinkExt, StreamExt};
use serde_json::Value;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::{CloseFrame, Role};
use tokio_tungstenite::tungstenite::Message;

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::state::ProxyState;
use aisix_gateway::upstream_dial::UpstreamStream;
use aisix_gateway::BridgeError;
use socket::{ClientSocket, FrameAligned, Socket, Upgrade};

/// Azure Realtime api-version for a client that asks for the beta event
/// shape through a Provider Key with no `api_version`.
const AZURE_REALTIME_BETA_API_VERSION: &str = "2024-10-01-preview";

/// Subprotocol item carrying the caller's API key in the browser flow.
const SUBPROTOCOL_KEY_PREFIX: &str = "openai-insecure-api-key.";

/// Header value by which a client opts into the legacy beta event shape.
const HEADER_BETA_VALUE: &str = "realtime=v1";

/// Subprotocol item by which a browser client opts into the legacy beta
/// event shape (a subprotocol token cannot contain `=`, so the header's
/// `realtime=v1` is spelled `realtime-v1` here).
const SUBPROTOCOL_BETA_ITEM: &str = "openai-beta.realtime-v1";

/// Handshake slots this surface owns, refused to `forward_client_headers`
/// on top of the shared lists.
///
/// Every other `/v1/*` face rebuilds an HTTP request; this one performs a
/// second WebSocket handshake, and these headers describe the handshake
/// the CALLER made rather than the request's content.
///
/// `sec-websocket-protocol` is the dangerous one: the documented browser
/// flow puts the caller's own AISIX key in it
/// (`openai-insecure-api-key.<key>`), so relaying it would hand the
/// provider the credential this gateway authenticates with. It also
/// selects the subprotocol the gateway echoes back to the client, which
/// is the gateway's answer to make, not the upstream's. Nothing else
/// declines it — the outbound handshake does not carry one, so a matching
/// pattern would insert the caller's list verbatim. `-extensions` is the
/// same shape and enables a compression the gateway's own codec never
/// negotiated.
///
/// `sec-websocket-key` and `-version` are listed for completeness rather
/// than because they are reachable today: the outbound request already
/// carries both, and a non-credential name already present is declined on
/// delivery. Naming them here keeps that from being the only thing
/// standing between a caller's key and the accept value computed from it.
const REALTIME_HANDSHAKE_SLOTS: &[&str] = &[
    "sec-websocket-accept",
    "sec-websocket-extensions",
    "sec-websocket-key",
    "sec-websocket-protocol",
    "sec-websocket-version",
];

/// Is `needle` one of the comma-separated items across every value of
/// `name`? Both headers are list-valued and may repeat, so a first-value
/// substring test would both miss a repeat and accept `realtime=v10`.
fn header_list_has(headers: &HeaderMap, name: &str, needle: &str) -> bool {
    headers
        .get_all(name)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .any(|item| item.trim().eq_ignore_ascii_case(needle))
}

/// Did the caller ask for the legacy beta Realtime shape?
///
/// OpenAI's beta and GA Realtime APIs use different event vocabularies,
/// so the opt-in belongs to the client that has to parse those events —
/// not to us. We forward `openai-beta: realtime=v1` upstream only when
/// the caller sent the same opt-in, via either channel it has: the
/// header (server-side clients) or the `sec-websocket-protocol` item
/// (browser clients, which cannot set headers).
fn client_requested_beta_realtime(headers: &HeaderMap) -> bool {
    header_list_has(headers, "openai-beta", HEADER_BETA_VALUE)
        || header_list_has(headers, "sec-websocket-protocol", SUBPROTOCOL_BETA_ITEM)
}

type UpstreamSocket = Socket<UpstreamStream>;

type UpstreamDial = Result<
    (
        UpstreamSocket,
        tokio_tungstenite::tungstenite::handshake::client::Response,
    ),
    DialFailure,
>;

/// A dial that opened no session, with the stream when the handshake got far
/// enough to have one to give back.
struct DialFailure {
    error: tokio_tungstenite::tungstenite::Error,
    stream: Option<FrameAligned<UpstreamStream>>,
    endpoint: String,
}

/// The dial's stream, handed back when the handshake drops it. tungstenite keeps
/// only the bytes that came with a refused upgrade's response head and drops the
/// stream, so the rest of the body can only be read from here.
struct HandedBack {
    stream: Option<FrameAligned<UpstreamStream>>,
    back: Option<tokio::sync::oneshot::Sender<FrameAligned<UpstreamStream>>>,
}

impl HandedBack {
    fn io(self: std::pin::Pin<&mut Self>) -> std::pin::Pin<&mut FrameAligned<UpstreamStream>> {
        std::pin::Pin::new(
            self.get_mut()
                .stream
                .as_mut()
                .expect("the stream leaves only on drop"),
        )
    }
}

impl Drop for HandedBack {
    fn drop(&mut self) {
        if let (Some(stream), Some(back)) = (self.stream.take(), self.back.take()) {
            // No receiver once the upgrade succeeded: the stream just closes.
            let _ = back.send(stream);
        }
    }
}

impl tokio::io::AsyncRead for HandedBack {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        self.io().poll_read(cx, buf)
    }
}

impl tokio::io::AsyncWrite for HandedBack {
    fn poll_write(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        self.io().poll_write(cx, buf)
    }

    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        self.io().poll_flush(cx)
    }

    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        self.io().poll_shutdown(cx)
    }
}

/// What a refused upgrade answered, for the failure row.
struct RefusedResponse {
    headers: HeaderMap,
    body: bytes::Bytes,
}

/// What a failed dial reports. An upgrade the upstream answered with an error
/// reads as an HTTP route's upstream failure, the OpenAI envelope included, and
/// comes with what it answered. A dial past its budget is a timeout, as it is on
/// those routes: their `reqwest::Error::is_timeout` also takes the kernel's
/// `ETIMEDOUT` for one.
async fn connect_failure(
    failure: DialFailure,
    elapsed: Duration,
    read_budget: Option<Duration>,
    request_id: &str,
    client_gone: impl std::future::Future<Output = ()>,
) -> (BridgeError, Option<RefusedResponse>) {
    use tokio_tungstenite::tungstenite::Error;
    let describe = |cause: &str| {
        aisix_gateway::bridge::upstream_endpoint_diagnostic(
            "upstream websocket handshake failed",
            &failure.endpoint,
            Some(cause),
        )
    };
    let response = match failure.error {
        Error::Http(response) => response,
        Error::Io(e) if e.kind() == std::io::ErrorKind::TimedOut => {
            let error = BridgeError::Timeout {
                elapsed_ms: elapsed.as_millis() as u64,
                cause: describe(&aisix_gateway::error_with_causes(&e)),
            };
            return (error, None);
        }
        other => {
            let raw = aisix_gateway::error_with_causes(&other);
            let cause = match aisix_gateway::upstream_http::transport_diagnostic(&other) {
                Some(reason) => format!("{reason}: {raw}"),
                None => raw,
            };
            let error = BridgeError::Transport(describe(&cause));
            return (error, None);
        }
    };
    let status = response.status().as_u16();
    let retry_after = aisix_gateway::parse_retry_after(response.headers());
    let wire = aisix_gateway::UpstreamWire::OpenAI;
    let body = read_refused_body(&response, failure.stream, read_budget, client_gone).await;
    if let Some(reason) = &body.read_error {
        tracing::warn!(status, request_id, %reason, "failed to read upstream error response body");
    }
    let blank = body.read_error.is_none() && body.bytes.iter().all(u8::is_ascii_whitespace);
    let error = if status < 400 && blank {
        BridgeError::UpstreamStatus {
            status,
            message: String::new(),
            parsed: None,
            wire,
            retry_after,
            diagnostic: Some(format!(
                "upstream returned HTTP {status} during the realtime handshake"
            )),
        }
    } else {
        aisix_gateway::upstream_status_of_body(
            status,
            body.whole(),
            retry_after,
            wire,
            aisix_provider_openai::parse_openai_error_envelope,
        )
        .with_body_read_error(body.read_error.clone())
    };
    let refused = RefusedResponse {
        headers: response.headers().clone(),
        body: body.bytes,
    };
    (error, Some(refused))
}

/// The session's `error` frame for a failed dial: an upstream's answer in the
/// envelope an HTTP route would send, fixed text when there was no answer.
fn connect_failure_frame(err: &ProxyError) -> String {
    let error = match err {
        ProxyError::Bridge(aisix_gateway::BridgeError::UpstreamStatus { .. }) => {
            err.envelope().error
        }
        _ => {
            crate::error::ErrorEnvelope::new(
                "failed to connect to the upstream realtime endpoint",
                "upstream_error",
            )
            .error
        }
    };
    serde_json::json!({ "type": "error", "error": error }).to_string()
}

/// The refused upgrade's body, up to the bound and the time limit of an HTTP
/// route's error body, or until the client leaves, which on this detached task
/// would otherwise cancel nothing. A compressed one stays unread: the handshake
/// asks for no encoding and nothing here decodes one.
async fn read_refused_body(
    response: &tokio_tungstenite::tungstenite::handshake::client::Response,
    stream: Option<FrameAligned<UpstreamStream>>,
    budget: Option<Duration>,
    client_gone: impl std::future::Future<Output = ()>,
) -> aisix_gateway::UpstreamErrorBody {
    let headers = response.headers();
    let coding = headers
        .get(axum::http::header::TRANSFER_ENCODING)
        .map(|v| v.to_str().unwrap_or_default());
    let chunked = coding.is_some_and(|c| c.eq_ignore_ascii_case("chunked"));
    let other_coding = coding.is_some_and(|c| !chunked && !c.eq_ignore_ascii_case("identity"));
    if other_coding || headers.contains_key(axum::http::header::CONTENT_ENCODING) {
        return aisix_gateway::UpstreamErrorBody {
            bytes: bytes::Bytes::new(),
            read_error: None,
        };
    }
    let declared = if matches!(response.status().as_u16(), 204 | 304) {
        Some(0)
    } else {
        headers
            .get(axum::http::header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()?.parse::<usize>().ok())
    };
    let mut raw = response.body().clone().unwrap_or_default();
    let read = read_body_framing(&mut raw, chunked, declared, stream);
    let timed = async {
        match budget {
            Some(budget) => tokio::time::timeout(budget, read)
                .await
                .unwrap_or_else(|_| Err(format!("timed out after {}ms", budget.as_millis()))),
            None => read.await,
        }
    };
    let read_error = tokio::select! {
        outcome = timed => outcome.err(),
        () = client_gone => Some("the client closed the session".to_string()),
    };
    let mut body = if chunked {
        decode_chunked(&raw).map_or_else(Vec::new, |(body, _)| body)
    } else {
        raw
    };
    if let Some(declared) = declared {
        body.truncate(declared);
    }
    body.truncate(aisix_gateway::MAX_UPSTREAM_ERROR_BODY_BYTES);
    aisix_gateway::UpstreamErrorBody {
        bytes: body.into(),
        read_error,
    }
}

/// Read into `raw` by the framing the head declares: `Content-Length`, chunked,
/// or up to the end of the connection. Nothing past the bound is read, so a
/// longer body reads as an HTTP route's does once cut at the same bound.
async fn read_body_framing(
    raw: &mut Vec<u8>,
    chunked: bool,
    declared: Option<usize>,
    mut stream: Option<FrameAligned<UpstreamStream>>,
) -> Result<(), String> {
    use tokio::io::AsyncReadExt as _;
    const LIMIT: usize = aisix_gateway::MAX_UPSTREAM_ERROR_BODY_BYTES;
    let mut buf = [0u8; 8 * 1024];
    loop {
        if chunked {
            match decode_chunked(raw) {
                Some((_, true)) => return Ok(()),
                Some((body, false)) if body.len() >= LIMIT => return Ok(()),
                // Room for a body in one-byte chunks; only broken framing gets here.
                Some(_) if raw.len() < 8 * LIMIT => {}
                _ => return Err("malformed chunked body".to_string()),
            }
        } else if raw.len() >= declared.unwrap_or(LIMIT).min(LIMIT) {
            return Ok(());
        }
        let read = match stream.as_mut() {
            Some(stream) => stream.read(&mut buf).await,
            None => Ok(0),
        };
        match read {
            Ok(0) if chunked || declared.is_some() => {
                return Err("the connection closed before the whole body arrived".to_string())
            }
            Ok(0) => return Ok(()),
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// The payload of the chunked bytes so far, and whether they reached the last
/// chunk. `None` when they are not chunked framing.
fn decode_chunked(mut raw: &[u8]) -> Option<(Vec<u8>, bool)> {
    let mut body = Vec::new();
    loop {
        let Some(line_end) = raw.windows(2).position(|w| w == b"\r\n") else {
            return Some((body, false));
        };
        let size = std::str::from_utf8(&raw[..line_end]).ok()?;
        let size = size.split(';').next()?.trim();
        let size = usize::from_str_radix(size, 16).ok()?;
        raw = &raw[line_end + 2..];
        if size == 0 {
            return Some((body, true));
        }
        if raw.len() < size {
            body.extend_from_slice(raw);
            return Some((body, false));
        }
        body.extend_from_slice(&raw[..size]);
        raw = &raw[size..];
        if raw.len() < 2 {
            return Some((body, false));
        }
        raw = raw.strip_prefix(b"\r\n")?;
    }
}

/// Dial the upstream Realtime endpoint under the deployment's outbound
/// TLS trust, on the deployment's connect budget, through the
/// environment proxy that takes it (`upstream_dial`).
///
/// `connect_async` would build its own connector over the compiled-in
/// root set only, which leaves this the one upstream path that ignores
/// `upstream.tls` *and* `SSL_CERT_FILE` — a self-hosted Realtime
/// endpoint behind an enterprise CA would fail here while the same
/// provider's `/v1/chat/completions` worked.
async fn connect_upstream(
    request: tokio_tungstenite::tungstenite::handshake::client::Request,
) -> UpstreamDial {
    connect_upstream_within(
        aisix_gateway::upstream_http::config().connect_timeout,
        request,
    )
    .await
}

/// The dial itself, budget passed in so a test can use one far shorter
/// than the deployment default.
///
/// The budget covers the WHOLE dial — DNS, TCP, any proxy tunnel, TLS
/// *and* the WebSocket handshake exchange — where the HTTP routes'
/// `connect_timeout` stops at the end of TLS. The extra phase is the one
/// that matters most here: an upstream that completes TLS and then never answers the upgrade is as
/// stuck as one that never answers the SYN, and nothing downstream
/// bounds it — the session's idle deadline only starts once the socket
/// is up. Left unbounded the upgrade hangs until the kernel exhausts its
/// SYN retries, minutes after every other route would have failed.
async fn connect_upstream_within(
    budget: Option<Duration>,
    request: tokio_tungstenite::tungstenite::handshake::client::Request,
) -> UpstreamDial {
    let endpoint = request.uri().to_string();
    let (back, mut handed_back) = tokio::sync::oneshot::channel();
    let dial = async {
        let uri = request.uri();
        let secure = match uri.scheme_str() {
            Some("wss") => true,
            Some("ws") => false,
            _ => {
                return Err(tokio_tungstenite::tungstenite::Error::Url(
                    tokio_tungstenite::tungstenite::error::UrlError::UnsupportedUrlScheme,
                ))
            }
        };
        let host = uri
            .host()
            .ok_or(tokio_tungstenite::tungstenite::Error::Url(
                tokio_tungstenite::tungstenite::error::UrlError::NoHostName,
            ))?;
        let port = uri.port_u16().unwrap_or(if secure { 443 } else { 80 });
        let mut stream = aisix_gateway::upstream_dial::connect(host, port, secure).await?;
        if secure {
            stream = aisix_gateway::upstream_dial::connect_tls(stream, host).await?;
        }
        let stream = HandedBack {
            stream: Some(FrameAligned::before_response(stream)),
            back: Some(back),
        };
        let (mut ws, response) = tokio_tungstenite::client_async(request, stream).await?;
        let stream = ws
            .get_mut()
            .stream
            .take()
            .expect("the stream leaves only on drop");
        Ok((Socket::new(stream, Role::Client), response))
    };
    // The error type is the WebSocket library's own.
    #[allow(clippy::result_large_err)]
    let outcome = match budget {
        None => dial.await,
        Some(budget) => tokio::time::timeout(budget, dial)
            .await
            .unwrap_or_else(|_| {
                Err(tokio_tungstenite::tungstenite::Error::Io(
                    std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!("upstream connect exceeded upstream.connect_timeout ({budget:?})"),
                    ),
                ))
            }),
    };
    outcome.map_err(|error| DialFailure {
        error,
        stream: handed_back.try_recv().ok(),
        endpoint,
    })
}

pub(crate) async fn realtime(
    State(state): State<ProxyState>,
    method: Method,
    Query(params): Query<HashMap<String, String>>,
    headers: HeaderMap,
    mut client: ClientContext,
    ws: Result<Upgrade, axum::extract::ws::rejection::WebSocketUpgradeRejection>,
) -> Response {
    let request_id = client.request_id.clone();
    let started = Instant::now();

    // A non-WebSocket request (plain GET, malformed upgrade headers, a
    // connection that cannot upgrade, or a HEAD — `get()` serves HEAD
    // too) used to get axum's bare rejection — no access log, no metrics,
    // no usage event, no envelope; the same silent class #863/#880/#884
    // collected (#885). Map it into this endpoint's normal error arm,
    // keeping axum's own status classification (400 / 426 / 405) and its
    // per-variant diagnostic.
    //
    // Auth runs here rather than through the extractor (the browser flow
    // carries the credential in a subprotocol item), so a failure between
    // auth and dispatch must hand the resolved key back for attribution —
    // pre-#932 those errors were emitted as if anonymous.
    //
    // One snapshot for the whole pre-upgrade phase (#941): `prepare`
    // resolves the model against it and the rejection arm below reports
    // through it, so a refused upgrade cannot straddle two config
    // generations. The detached session's terminal emit deliberately reads
    // a fresh one — it can run for minutes.
    let snapshot = state.load_dispatch_snapshot();
    let outcome = match ws {
        Ok(ws) => match authenticate(&state, &headers, &client).await {
            Ok(auth) => {
                // Every other family gets `client.jwt` published by the
                // auth extractor; do the same here so the session clone
                // and the error emits below attribute the JWT identity.
                client.jwt = auth.jwt.clone();
                client.caller = auth.caller();
                prepare(&state, &snapshot, &params, &headers, &client, auth.clone())
                    .await
                    .map(|prep| (ws, prep))
                    .map_err(|err| (Some(auth), err))
            }
            Err(err) => Err((None, err)),
        },
        Err(rejection) => Err((
            None,
            crate::error::ProxyError::WebSocketUpgradeRequired {
                status: rejection.status(),
                detail: rejection.body_text(),
            },
        )),
    };

    match outcome {
        Ok((ws, prep)) => {
            let state2 = state.clone();
            let client2 = client.clone();
            // `on_upgrade` runs the session on a detached task, so the
            // request span has to be attached to the future rather than
            // inherited — without it the session's guardrail checks log
            // without a `request_id` (AISIX-Cloud#1060).
            let span = tracing::Span::current();
            // The session is in flight for the drain exactly like a
            // streaming response, so a shutdown waits for it. Taken here,
            // while the request's own guard is still held, and released
            // only after `run_session` has emitted the session's
            // UsageEvent, so the usage sender cannot stop between the two.
            let in_flight = crate::DrainGuard::new(state.livez.clone());
            let resource_tags = state.resource_tags.for_snapshot(&snapshot);
            let downstream_tls = crate::attribution::downstream_tls();
            ws.accept(Some("realtime"), move |socket| {
                use tracing::Instrument as _;
                async move {
                    crate::usage_attr::with_detached_resource_tags(
                        resource_tags,
                        run_session(
                            state2,
                            prep,
                            socket,
                            client2,
                            request_id,
                            started,
                            downstream_tls,
                        ),
                    )
                    .await;
                    drop(in_flight);
                }
                .instrument(span)
            })
        }
        Err((auth, err)) => {
            let status = err.status().as_u16();
            let api_key_id = auth.as_ref().map(|a| a.entry.id.as_str());
            // `prepare` notes the model when it finds it and the target when
            // it selects one, so what is empty here is what it never reached.
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            let addressed = Some(attributed.requested_model.as_str()).filter(|m| !m.is_empty());
            emit_access_log(
                "/v1/realtime",
                &method,
                status,
                started.elapsed(),
                &request_id,
                api_key_id,
                addressed.map(|model| {
                    let provider = last_target.provider();
                    let known = provider != crate::request_metrics::UNKNOWN;
                    (if known { provider } else { "" }, model)
                }),
                None,
                Some(&err),
                None,
                None,
                None,
            );
            // Count the refusal like every other pre-dispatch rejection —
            // logs and the request-rate metrics must not disagree about
            // whether these requests exist. Before `prepare` found the model
            // the labels are unresolved, same as `reject_before_dispatch`.
            // Authentication may not have run, so the caller is attributed
            // only when a key was resolved (#932).
            crate::request_metrics::record(
                &state,
                "/v1/realtime",
                match auth.as_ref() {
                    Some(a) => crate::request_metrics::Caller::new(a),
                    None => crate::request_metrics::Caller::unattributed(None),
                },
                last_target.upstream(
                    &addressed.map_or(
                        std::borrow::Cow::Borrowed(crate::usage_attr::UNRESOLVED_MODEL_LABEL),
                        |model| crate::usage_attr::metric_model_label(&snapshot, model),
                    ),
                    false,
                    false,
                ),
                status,
                crate::attempt::error_source(&err),
                started.elapsed(),
            );
            // As on every other route, a refused credential is no usage: the
            // row would name no key, and a model its sender made up.
            if auth.is_none() && !matches!(err, ProxyError::WebSocketUpgradeRequired { .. }) {
                return err.into_response();
            }
            crate::usage_attr::note_client_error(&snapshot, &err);
            crate::usage_attr::emit_error_usage_event(
                &state,
                &snapshot,
                crate::operation::REALTIME,
                "realtime",
                &request_id,
                params.get("model").map_or("", |model| model.trim()),
                api_key_id.unwrap_or(""),
                status,
                crate::usage_attr::EventError::of(&err),
                err.is_guardrail_block(),
                &client,
                // Refused before the handshake, so no chain was ever
                // resolved: none applied, and none can have enforced
                // anything — nor scored anything, nor been bypassed.
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                String::new(),
            );
            err.into_response()
        }
    }
}

/// Everything resolved before the upgrade is accepted.
struct Prepared {
    auth: AuthenticatedKey,
    model_entry: std::sync::Arc<aisix_core::ResourceEntry<aisix_core::Model>>,
    pk_id: String,
    caller_credential: bool,
    upstream_request: tokio_tungstenite::tungstenite::handshake::client::Request,
    reservation: aisix_ratelimit::MultiReservation,
    requested_model: String,
    /// Provider-side model id the upstream session was opened with. Only
    /// [`restamp_session_model_in`] reads it — see there for why.
    upstream_model: String,
    /// Opened with `intent=transcription`.
    transcription: bool,
    provider_label: String,
}

async fn prepare(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    params: &HashMap<String, String>,
    headers: &HeaderMap,
    client: &ClientContext,
    auth: AuthenticatedKey,
) -> Result<Prepared, ProxyError> {
    let beta_realtime = client_requested_beta_realtime(headers);
    let requested_model = params
        .get("model")
        .map(String::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if requested_model.is_empty() {
        return Err(ProxyError::InvalidRequest(
            "`model` query parameter is required on /v1/realtime".into(),
        ));
    }

    let intent = params
        .get("intent")
        .map(|intent| intent.trim())
        .filter(|intent| !intent.is_empty());
    let transcription = intent == Some("transcription");

    let model_entry = crate::model_resolve::resolve_model(snapshot, &requested_model)
        .ok_or_else(|| ProxyError::ModelNotFound(requested_model.to_string()))?;
    if !auth.key().can_access(snapshot, &requested_model) {
        return Err(ProxyError::ModelForbidden(requested_model.to_string()));
    }
    let model = &model_entry.value;
    if model.is_routing() || model.is_ensemble() || model.is_semantic() {
        return Err(ProxyError::InvalidRequest(format!(
            "model {requested_model:?} is a virtual router; /v1/realtime requires a direct model"
        )));
    }
    crate::dispatch::check_ip_access(model, &client.source_ip)?;

    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
    let secret = crate::dispatch::require_api_key(&pk_entry.value, model)?.to_string();
    let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();

    // The ProviderKey's `request.forward_client_headers`, resolved against
    // the caller's own handshake. This face builds its upstream request by
    // hand instead of through the shared bridge pipeline, which is exactly
    // where a per-request mechanism goes silently missing — an operator
    // who declared that this upstream reads the caller's credential got it
    // on every other `/v1/*` endpoint and not here.
    let mut forwarded = aisix_gateway::ForwardedClientHeaders::resolve(
        &aisix_gateway::UpstreamHeaderContext::from_overrides(pk_entry.value.request.as_ref())
            .with_client_headers(headers)
            .with_surface_blocked(REALTIME_HANDSHAKE_SLOTS),
    );
    // The WebSocket client renders the handshake as text and refuses a
    // header value it cannot read as a string, failing the whole upstream
    // connection. Dropping the entry keeps a caller who sent one obs-text
    // byte from being unable to open a session at all — on every other
    // face the same header is forwarded byte-for-byte.
    let dropped = forwarded.drop_non_ascii_values();
    if dropped > 0 {
        tracing::debug!(
            dropped,
            "forwarded client headers with non-ASCII values are not sent on a realtime handshake"
        );
    }

    let (mut upstream_request, auth_name) =
        match crate::dispatch::openai_relay_adapter(&pk_entry.value) {
            Some(Adapter::Openai) => {
                let base = crate::dispatch::resolve_base_url(&pk_entry.value)?;
                let url = crate::dispatch::build_openai_url(&base, "/realtime");
                let url = openai_url(&to_ws_scheme(&url)?, &upstream_model, intent);
                let mut req = url.as_str().into_client_request().map_err(|e| {
                    realtime_url_error("invalid upstream realtime URL", &url, Some(&e.to_string()))
                })?;
                req.headers_mut().insert(
                    "authorization",
                    format!("Bearer {secret}").parse().map_err(|_| {
                        ProxyError::InvalidRequest("provider secret is not header-safe".into())
                    })?,
                );
                // Only when the CALLER opted into the legacy beta shape.
                // OpenAI's GA `/v1/realtime` rejects the header outright
                // (`beta_api_shape_disabled`) and closes the session, so
                // sending it unconditionally broke every GA connection.
                // LiteLLM parity (OpenAIRealtime._get_additional_headers):
                // forward it iff the client asked for it.
                if beta_realtime {
                    req.headers_mut()
                        .insert("openai-beta", "realtime=v1".parse().unwrap());
                }
                (req, axum::http::header::AUTHORIZATION)
            }
            Some(Adapter::AzureOpenai) => {
                let base = aisix_provider_azure_openai::AzureUpstreamRef::api_base_url(
                    pk_entry.value.api_base.as_deref(),
                )
                .map_err(ProxyError::Bridge)?;
                let url = azure_url(
                    &to_ws_scheme(&base)?,
                    pk_entry.value.api_version.as_deref(),
                    &upstream_model,
                    intent,
                    beta_realtime,
                );
                let mut req = url.as_str().into_client_request().map_err(|e| {
                    realtime_url_error("invalid upstream realtime URL", &url, Some(&e.to_string()))
                })?;
                // A resource key goes out as `api-key`; an Entra ID
                // client-credentials secret is exchanged for a bearer token.
                let deadline =
                    crate::routing::effective_timeouts(model, None, state.default_timeouts).request;
                let credential = aisix_provider_azure_openai::resolve_credential(&secret, deadline)
                    .await
                    .map_err(ProxyError::Bridge)?;
                let (name, value) = aisix_provider_azure_openai::auth_header(&credential)
                    .map_err(ProxyError::Bridge)?;
                req.headers_mut().insert(name.clone(), value);
                (req, name)
            }
            _ => {
                return Err(ProxyError::InvalidRequest(format!(
                    "model {requested_model:?} uses provider {:?} which does not speak the OpenAI \
                 Realtime protocol; /v1/realtime supports OpenAI-compatible and Azure OpenAI \
                 providers",
                    pk_entry.value.provider
                )));
            }
        };
    // AFTER the per-adapter build, which is what lets a credential slot
    // the operator named displace the ProviderKey's own — the ordering
    // `apply` documents and every other face follows. It leaves any other
    // header the arms above set alone: those select how the exchange
    // works, not who it is from.
    forwarded.apply(upstream_request.headers_mut(), auth_name.as_str());
    set_request_id(&mut upstream_request, &client.request_id);

    let caller_credential = forwarded.brings_credential();
    let reservation = crate::quota::enforce_single_attempt(
        state,
        snapshot,
        &auth,
        Some(&crate::quota::ModelRateLimit::from_model(
            &requested_model,
            &model_entry.id,
            &model_entry.value,
        )),
        Some(&model.tags),
        (!caller_credential).then_some(pk_entry.as_ref()),
        Some(&pk_entry.id),
    )
    .await?;

    let provider_label = model.provider.clone().unwrap_or_default();
    Ok(Prepared {
        auth,
        pk_id: pk_entry.id.to_string(),
        caller_credential,
        model_entry,
        upstream_request,
        reservation,
        requested_model,
        upstream_model,
        transcription,
        provider_label,
    })
}

/// Carry the caller's request id upstream, as every HTTP route does.
fn set_request_id(
    request: &mut tokio_tungstenite::tungstenite::handshake::client::Request,
    request_id: &str,
) {
    if let Ok(value) = request_id.parse() {
        request.headers_mut().insert("x-aisix-request-id", value);
    }
}

/// `endpoint` with the query an OpenAI-compatible upstream reads. OpenAI's own
/// API takes no `model` with `intent=transcription`; another server behind the
/// same protocol may route on it.
fn openai_url(endpoint: &str, upstream_model: &str, intent: Option<&str>) -> String {
    let own_api = url::Url::parse(endpoint)
        .ok()
        .and_then(|url| {
            url.host_str()
                .map(crate::responses_upstream::is_openai_host)
        })
        .unwrap_or(false);
    let model = (intent != Some("transcription") || !own_api).then_some(upstream_model);
    with_query(endpoint, &[("model", model), ("intent", intent)])
}

/// The v1 route names the deployment as `model`, except for a transcription
/// session, and takes no api-version; the dated route names it as
/// `deployment`. Azure serves the GA events on the first and the beta ones on
/// the second, so without a configured version the client's own choice of
/// events picks the route. A transcription session takes the v1 route either
/// way: the beta default serves conversations.
fn azure_url(
    base: &str,
    api_version: Option<&str>,
    deployment: &str,
    intent: Option<&str>,
    beta_realtime: bool,
) -> String {
    let transcription = intent == Some("transcription");
    let default = if beta_realtime && !transcription {
        AZURE_REALTIME_BETA_API_VERSION
    } else {
        "v1"
    };
    let dated = aisix_provider_azure_openai::dated_api_version(api_version.or(Some(default)), "");
    match dated {
        Some(version) => with_query(
            &format!("{base}/openai/realtime?api-version={version}"),
            &[("deployment", Some(deployment)), ("intent", intent)],
        ),
        None => with_query(
            &format!("{base}/openai/v1/realtime"),
            &[
                ("model", (!transcription).then_some(deployment)),
                ("intent", intent),
            ],
        ),
    }
}

fn with_query(url: &str, params: &[(&str, Option<&str>)]) -> String {
    let mut out = url.to_owned();
    for (name, value) in params {
        let Some(value) = value else { continue };
        out.push(if out.contains('?') { '&' } else { '?' });
        out.push_str(&format!("{name}={}", urlencode(value)));
    }
    out
}

/// Header credential (`x-aisix-api-key` / `Authorization` / `x-api-key`,
/// see [`crate::auth::header_credential`]) first, then the browser
/// subprotocol credential.
async fn authenticate(
    state: &ProxyState,
    headers: &HeaderMap,
    client: &ClientContext,
) -> Result<AuthenticatedKey, ProxyError> {
    // `/v1/realtime` is a WebSocket upgrade, so there are no request parts
    // to read here — the resolved client context carries the same two
    // identifying fields the HTTP extractor puts on a denial.
    let ctx = crate::auth::DenialContext {
        method: "GET",
        path: "/v1/realtime",
        request_id: &client.request_id,
        source_ip: crate::auth::LazySourceIp::Ready(&client.source_ip),
    };
    if let Some(token) = crate::auth::header_credential(headers) {
        let token = token.inspect_err(|_| crate::auth::note_missing_credential(state, &ctx))?;
        return crate::auth::authenticate_token(state, &token, ctx).await;
    }
    // List-valued and splittable across repeated fields, like the beta
    // opt-in above: reading only the first field 401s a caller whose
    // credential rides a later one.
    for proto in headers.get_all("sec-websocket-protocol").iter() {
        let Ok(s) = proto.to_str() else { continue };
        for item in s.split(',') {
            if let Some(token) = item.trim().strip_prefix(SUBPROTOCOL_KEY_PREFIX) {
                if !token.is_empty() {
                    return crate::auth::authenticate_token(state, token, ctx).await;
                }
            }
        }
    }
    crate::auth::note_missing_credential(state, &ctx);
    Err(ProxyError::MissingAuth(crate::auth::AUTHORIZATION_LABEL))
}

fn to_ws_scheme(url: &str) -> Result<String, ProxyError> {
    // The scheme is case-insensitive (RFC 3986 §3.1).
    let (scheme, rest) = url.split_once("://").unwrap_or_default();
    match scheme.to_ascii_lowercase().as_str() {
        "https" | "wss" => Ok(format!("wss://{rest}")),
        "http" | "ws" => Ok(format!("ws://{rest}")),
        _ => Err(realtime_url_error(
            "api_base must use an HTTP or WebSocket scheme",
            url,
            None,
        )),
    }
}

fn realtime_url_error(message: &str, url: &str, cause: Option<&str>) -> ProxyError {
    BridgeError::InvalidRequestWithDiagnostic {
        message: message.to_owned(),
        diagnostic: aisix_gateway::bridge::upstream_endpoint_diagnostic(message, url, cause),
    }
    .into()
}

fn urlencode(s: &str) -> String {
    // Conservative percent-encoding for the query-value position.
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Restamp `session.model` on its way DOWN to the client.
///
/// `session.created` and `session.updated` are the only Realtime server
/// events that name a model, and they name the one the provider is running —
/// so a caller who connected with a gateway alias was told a different name
/// than the one they addressed. That is the `model_echo` contract, applied on
/// this surface (#1088).
///
/// A frame that names no model, or that the splice scanner refuses, is
/// returned unchanged.
fn restamp_session_model_out(text: String, client_facing_model: &str) -> String {
    splice_or_keep(text, |bytes| {
        crate::model_echo::restamp_json_bytes(
            bytes,
            client_facing_model,
            crate::model_echo::realtime_session_model,
        )
    })
}

/// Translate `session.model` back on its way UP to the provider.
///
/// The mirror of [`restamp_session_model_out`], and it exists because of it.
/// Realtime clients routinely take the `session` object the gateway just
/// handed them, change one field and send the whole thing back as
/// `session.update` — which now carries the gateway's alias where it used to
/// carry the provider's own id. Only that alias is translated; a client that
/// names anything else reaches the provider with its own words, and gets the
/// provider's own answer about it.
///
/// Forwarding those other values verbatim is what this relay has always
/// done, and this function does not change it — but note what it is and is
/// not. The upstream session's model is fixed by the connect-time query
/// parameter, and the Realtime protocol documents `model` as one of the two
/// fields `session.update` cannot change, so a provider that follows the
/// spec ignores whatever a client puts there. That is the PROVIDER's
/// guarantee, not one the gateway enforces: against a permissive
/// OpenAI-compatible server that did honour it, a caller could name a model
/// the gateway attributed nothing to. Pre-existing either way, and out of
/// scope here — do not read the passthrough as a check.
fn restamp_session_model_in(
    text: String,
    client_facing_model: &str,
    upstream_model: &str,
) -> String {
    splice_or_keep(text, |bytes| {
        crate::model_echo::splice_model_value(
            bytes,
            crate::model_echo::realtime_session_model,
            |named| (named == client_facing_model).then(|| upstream_model.to_string()),
        )
    })
}

/// Name the session's own model in the transcription configuration a client
/// sends on a transcription session: it is the only model of such a session, so
/// it is the one the caller was authorized for, whatever name the client puts
/// there or leaves out. `transcription` says the session is one already; the
/// client's own event can also make it one.
fn force_transcription_model(text: String, upstream_model: &str, transcription: bool) -> String {
    if !text.contains("transcription") && !text.contains('\\') {
        return text;
    }
    let Ok(event) = serde_json::from_str::<Value>(&text) else {
        return text;
    };
    if !transcription
        && event["session"]["type"] != "transcription"
        && event["type"] != "transcription_session.update"
    {
        return text;
    }
    let mut edited = event.clone();
    for path in [
        "/session/audio/input/transcription",
        "/session/input_audio_transcription",
    ] {
        if let Some(Value::Object(transcription)) = edited.pointer_mut(path) {
            transcription.insert("model".into(), upstream_model.into());
        }
    }
    if edited == event {
        return text;
    }
    String::from_utf8(crate::json_splice::apply_edits(text.as_bytes(), &edited)).unwrap_or(text)
}

/// Run a splice over one WebSocket text frame, keeping the original string
/// whenever there is nothing to rewrite.
///
/// The fast path matters: every audio delta is a text frame, and only two
/// event types in the protocol carry a session at all.
///
/// It tests for a backslash as well as for the literal key, and that second
/// condition is what makes it safe rather than merely quick. JSON lets a key
/// be spelled with escapes, so `session` can also arrive as
/// `\u0073ession` — the splice walker decodes keys and would match it, but a
/// fast path looking only for the literal spelling would have skipped the
/// frame before the walker ever saw it. An escape needs a backslash, so a
/// frame carrying neither cannot name `session` at all, and skipping it is
/// sound. (An audio delta is base64, which has no backslash, so the cheap
/// case stays cheap.)
fn splice_or_keep(text: String, splice: impl FnOnce(&[u8]) -> Option<Vec<u8>>) -> String {
    if !text.contains("\"session\"") && !text.contains('\\') {
        return text;
    }
    match splice(text.as_bytes()).map(String::from_utf8) {
        Some(Ok(rewritten)) => rewritten,
        _ => text,
    }
}

/// Accumulated session usage harvested from upstream frames.
#[derive(Default)]
struct SessionUsage {
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    responses: u32,
    /// Summed across the session's usage frames, `None` where none
    /// reported the modality.
    modality: aisix_gateway::ModalityTokens,
    /// The upstream's own `total_tokens` across the usage frames.
    upstream_total: crate::usage_attr::ReportedTotalSum,
    /// Audio length of the transcriptions reported by length, not tokens.
    transcribed_seconds: f64,
    /// A transcription session: opened as one, or reported as one by the
    /// upstream. In any other a second model transcribes, whose usage is not
    /// this model's.
    transcription: bool,
}

impl SessionUsage {
    fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }

    fn absorb(&mut self, text: &str) {
        // Fast path: only parse frames that can carry usage or the session's
        // type.
        if !text.contains("\"response.done\"")
            && !text.contains("\"conversation.item.input_audio_transcription.completed\"")
            && !text.contains("session.created\"")
            && !text.contains("session.updated\"")
        {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(text) else {
            return;
        };
        match v.get("type").and_then(Value::as_str) {
            Some("response.done") => {
                let usage = &v["response"]["usage"];
                let input = usage["input_tokens"].as_u64().unwrap_or(0);
                let output = usage["output_tokens"].as_u64().unwrap_or(0);
                self.input_tokens += input;
                self.output_tokens += output;
                self.upstream_total.add(usage, input + output > 0);
                self.cached_tokens += usage["input_token_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or(0);
                self.modality = self.modality.saturating_add(
                    &aisix_gateway::ModalityTokens::from_openai_details(
                        usage.get("input_token_details"),
                        usage.get("output_token_details"),
                    ),
                );
                self.responses += 1;
            }
            Some("transcription_session.created" | "transcription_session.updated") => {
                self.transcription = true;
            }
            Some("session.created" | "session.updated") => {
                self.transcription |= v["session"]["type"] == "transcription";
            }
            Some("conversation.item.input_audio_transcription.completed") if self.transcription => {
                let usage = &v["usage"];
                if usage.get("type").and_then(Value::as_str) == Some("tokens") {
                    let input = usage["input_tokens"].as_u64().unwrap_or(0);
                    let output = usage["output_tokens"].as_u64().unwrap_or(0);
                    self.input_tokens += input;
                    self.output_tokens += output;
                    self.upstream_total.add(usage, input + output > 0);
                    self.modality = self.modality.saturating_add(
                        &aisix_gateway::ModalityTokens::from_openai_details(
                            usage.get("input_token_details"),
                            None,
                        ),
                    );
                    self.responses += 1;
                } else if let Some(seconds) = crate::audio::duration_from_response(&v) {
                    self.transcribed_seconds += seconds;
                }
            }
            _ => {}
        }
    }
}

async fn run_session(
    state: ProxyState,
    prep: Prepared,
    client_ws: ClientSocket,
    client: ClientContext,
    request_id: String,
    started: Instant,
    downstream_tls: Option<aisix_obs::DownstreamTlsInfo>,
) {
    let Prepared {
        auth,
        model_entry,
        pk_id,
        caller_credential,
        upstream_request,
        reservation,
        requested_model,
        upstream_model,
        transcription,
        provider_label,
    } = prep;
    let sampling = client.trace.as_ref().and_then(|trace| trace.sampling());
    let sampling = sampling.map(std::sync::Arc::as_ref);

    let guardrail_ctx = aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        model_tags: Some(&model_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let chain = state.resolve_guardrails(&guardrail_ctx);
    // Read back on every terminal emit below — the session's own event and
    // the upstream-connect failure (AISIX-Cloud#1330 / #1024).
    let audit = chain.audit_log();

    let (mut client_tx, mut client_rx) = client_ws.split();

    // The upstream wait of a session is everything from the dial on, so
    // the gateway's own share is the time before it (`gateway_overhead_ms`).
    // Measured here because the session runs detached from the request's
    // attribution scope that measures every other family.
    let dial_started = Instant::now();
    let upstream_endpoint = upstream_request.uri().to_string();
    let mut upstream_response_headers = std::collections::BTreeMap::new();
    // Stream idle deadline, resolved model → `upstream.stream_timeout_ms`
    // / `timeout_ms`. Realtime sessions are long-lived by design, so the
    // deployment default (6000 s) only reaps sessions with no traffic in
    // either direction for that long; `timeout: 0` on the model lifts it.
    // It is also the bound on reading a refused upgrade's body, as a
    // streaming HTTP route's error body has its stream budget.
    let idle_cap =
        crate::routing::effective_timeouts(&model_entry.value, None, state.default_timeouts).stream;
    let (upstream, upgrade_request_id) = match connect_upstream(upstream_request).await {
        Ok((ws, resp)) => {
            let upgrade_request_id = crate::usage_attr::sanitize_provider_response_id(
                &aisix_gateway::provider_request_id(resp.headers()),
            );
            let names = crate::client_ip::exported_header_names(&state.snapshot.load(), true);
            if !names.is_empty() {
                upstream_response_headers =
                    aisix_gateway::capture_header_values(resp.headers(), &names);
            }
            (ws, upgrade_request_id)
        }
        Err(failure) => {
            let client_gone = async {
                while let Some(Ok(message)) = client_rx.next().await {
                    if matches!(message, Message::Close(_)) {
                        break;
                    }
                }
            };
            let (connect_err, refused) = connect_failure(
                failure,
                dial_started.elapsed(),
                idle_cap,
                &request_id,
                client_gone,
            )
            .await;
            let provider_request_id = refused
                .as_ref()
                .map(|r| {
                    crate::usage_attr::sanitize_provider_response_id(
                        &aisix_gateway::provider_request_id(&r.headers),
                    )
                })
                .unwrap_or_default();
            let status = connect_err.http_status();
            crate::attempt::RoutingTelemetry::record_deployment(&state, &model_entry.id, status);
            // `note_failure` hands the error back, so the same value that
            // drove the cooldown decision also names the failure to the
            // caller and in the access log instead of being rebuilt.
            let connect_err = ProxyError::Bridge(crate::cooldown::note_failure(
                &state.runtime_status,
                &model_entry.id,
                model_entry.value.cooldown.as_ref(),
                connect_err,
            ));
            let client_error_frame = end_client(
                &mut client_tx,
                Some(connect_failure_frame(&connect_err)),
                close_frame(1011, "upstream connect failed"),
            )
            .await;
            emit_access_log(
                "/v1/realtime",
                &Method::GET,
                status,
                started.elapsed(),
                &request_id,
                Some(&auth.entry.id),
                Some((&provider_label, &requested_model)),
                Some((
                    &upstream_model,
                    (!caller_credential).then_some(pk_id.as_str()),
                )),
                Some(&connect_err),
                None,
                Some(&provider_request_id)
                    .filter(|id| !id.is_empty())
                    .map(String::as_str),
                downstream_tls,
            );
            // One load shared by the ProviderKey resolution below and the
            // usage event, like the session's own terminal path (#941) —
            // and, as there, not by `request_metrics::record`, which takes
            // its own for the model-label collapse.
            let snap = state.snapshot.load();
            // Count the failure like the session that did open, and like
            // every pre-dispatch rejection above — logs and the
            // request-rate metrics must not disagree about whether these
            // requests exist. Attribution is fully resolved here: `prepare`
            // has already picked the model and the ProviderKey, so this
            // carries the same labels a successful session would, not the
            // `unknown` placeholders of a path that never selected a
            // target.
            let pk = crate::usage_attr::ResolvedPk::resolve(&snap, &pk_id);
            crate::request_metrics::record(
                &state,
                "/v1/realtime",
                crate::request_metrics::Caller::new(&auth),
                crate::request_metrics::Upstream {
                    provider: &provider_label,
                    // The requested string, as in the session's own emit below.
                    model: &requested_model,
                    upstream_model: model_entry
                        .value
                        .upstream_model()
                        .unwrap_or(crate::request_metrics::UNKNOWN),
                    pk: pk.labels(),
                    ..Default::default()
                },
                status,
                aisix_obs::ErrorSource::Upstream,
                started.elapsed(),
            );
            let mut event = crate::usage_attr::build_error_usage_event(
                "realtime",
                &request_id,
                &requested_model,
                &auth.entry.id,
                status,
                crate::usage_attr::EventError::of(&connect_err),
                // Failing to open the upstream socket is not a guardrail
                // decision, whatever the chain went on to allow.
                /* guardrail_blocked */
                false,
                &client,
                crate::usage_attr::applied_guardrails(&audit),
                crate::usage_attr::enforced_hits(&audit),
                crate::usage_attr::monitor_hits(&audit),
                crate::usage_attr::guardrail_scores(&audit),
                crate::usage_attr::bypass_reason(&audit),
            );
            // The detached session keeps the upgrade request's classification.
            event.client_type = client.client_type().to_owned();
            // Same reason as the session-end event: no attribution cell here.
            // Realtime serves only direct models, so the entry is the target.
            event.model_id = model_entry.id.clone();
            event.requested_model_id = model_entry.id.clone();
            event.provider_request_id = provider_request_id;
            let model = crate::usage_attr::usage_event_model_label(&snap, &requested_model);
            let unresolved_pk = crate::usage_attr::ResolvedPk::unresolved();
            let attribution = crate::usage_attr::usage_attribution(&model, &unresolved_pk);
            let upstream_content = refused.as_ref().and_then(|refused| {
                if !caller_credential {
                    event.provider_key_id.clone_from(&pk_id);
                }
                let names = crate::client_ip::exported_header_names(&snap, true);
                if !names.is_empty() {
                    event.upstream_response_headers =
                        aisix_gateway::capture_header_values(&refused.headers, &names);
                }
                event.upstream_latency_ms = crate::attempt::measured_ms(dial_started.elapsed());
                failure_response_content(&snap, sampling, &refused.body)
            });
            let content = upstream_content.or_else(|| {
                client_error_frame
                    .as_deref()
                    .and_then(|frame| failure_response_content(&snap, sampling, frame.as_bytes()))
            });
            crate::usage_attr::emit_usage(
                &state,
                &snap,
                crate::operation::REALTIME,
                event,
                attribution,
                content.as_ref(),
                client.trace.as_ref(),
                /* terminal */ true,
                /* dispatched */ refused.is_some(),
            );
            await_client_close(&mut client_rx).await;
            return;
        }
    };
    let (mut up_tx, mut up_rx) = upstream.split();

    let mut usage = SessionUsage {
        transcription,
        ..Default::default()
    };
    let mut close_status: u16 = 200;
    // Paired with `close_status`: every branch that sets a FAILING status
    // also names the failure, so the access log can say why a session
    // ended (AISIX-Cloud#1093).
    //
    // A client-side transport error (`Some(Err(_))` on the receive half)
    // is deliberately not one of them: it keeps `close_status` 200 and
    // stays `None`. Reclassifying it is a behaviour change, not a logging
    // one — `RequestOutcome::from_status` would flip that session from
    // `success` to `client_error` and move every operator's realtime
    // success rate. That belongs with the termination-reason taxonomy
    // (`downstream_remote_disconnect` and friends) the issue asks for
    // separately, which needs its own status decision.
    let mut session_error: Option<ProxyError> = None;
    let mut client_error_frame = None;
    // What a session that ran into the idle deadline was waiting for.
    let mut stalled: Option<&'static str> = None;
    let mut opening = SessionOpening::default();
    let token_limited = reservation.limits_tokens();
    let mut charged_tokens = 0;
    let mut cancelled = CancelledResponses::default();
    let mut open = OpenResponses::default();
    let mut key = SessionKey::new(&state, &auth, &model_entry, &requested_model);
    let mut captured = crate::usage_attr::content_cap_for(&state.snapshot.load(), sampling)
        .filter(|_| {
            use aisix_guardrails::Guardrail;
            !chain.redacts_output() && !chain.stream_output_policy().holds_back()
        })
        .map(|cap| {
            (
                aisix_obs::CapturedContent::new("", "", cap as usize),
                cap as usize,
            )
        });

    // `Some` when the upstream's half is still to be closed, with the client's
    // own close frame where it sent one.
    let close = loop {
        let next = async {
            tokio::select! {
                m = client_rx.next() => Dir::FromClient(m),
                m = up_rx.next() => Dir::FromUpstream(m),
                err = key.revoked() => Dir::Revoked(err),
            }
        };
        let event = match idle_cap {
            Some(cap) => match tokio::time::timeout(cap, next).await {
                Ok(r) => r,
                Err(_) => {
                    stalled = Some("no realtime frame within the stream idle budget");
                    break Some(None);
                }
            },
            None => next.await,
        };

        let outbound = match event {
            Dir::FromClient(m) => match m {
                Some(Ok(Message::Text(text))) => {
                    if !chain.is_empty() {
                        if let Some(resp) = guardrail_block_event(
                            &chain,
                            &requested_model,
                            &realtime_frame_text(&text),
                            true,
                        )
                        .await
                        {
                            let (resp, refusal) = resp;
                            client_error_frame = end_client(
                                &mut client_tx,
                                Some(resp),
                                close_frame(1011, "content policy"),
                            )
                            .await;
                            close_status = 400;
                            session_error = Some(refusal);
                            break Some(None);
                        }
                    }
                    if token_limited && starts_response(&text) {
                        if let Err(err) =
                            crate::quota::check_session_tokens(&state, &reservation).await
                        {
                            let event_id = serde_json::from_str::<Value>(&text)
                                .ok()
                                .and_then(|v| v.get("event_id")?.as_str().map(str::to_owned));
                            let frame = token_limit_frame(&err, event_id.as_deref());
                            match send_within(idle_cap, &mut client_tx, Message::Text(frame)).await
                            {
                                Ok(()) => continue,
                                Err(end) => {
                                    stalled = end.stalled(CLIENT_STALLED);
                                    break Some(None);
                                }
                            }
                        }
                    }
                    let mut text =
                        restamp_session_model_in(text, &requested_model, &upstream_model);
                    text = force_transcription_model(text, &upstream_model, usage.transcription);
                    Message::Text(text)
                }
                Some(Ok(Message::Binary(b))) => Message::Binary(b),
                Some(Ok(Message::Close(frame))) => {
                    // The transport has already queued its reply (the
                    // client's code, or the library's 1002 for one that may
                    // not be sent); it goes out on the flush, and without
                    // one the client sees 1006.
                    let _ = tokio::time::timeout(UPSTREAM_CLOSE_ACK, client_tx.close()).await;
                    // A client code that may not be sent arrives as the
                    // library's substitute; the upstream gets 1011, not a
                    // 1002 the client never sent.
                    let frame = frame.map(|f| {
                        if (u16::from(f.code), f.reason.as_ref()) == LIBRARY_REJECTED_CLOSE {
                            CloseFrame {
                                code: 1011.into(),
                                reason: "".into(),
                            }
                        } else {
                            f
                        }
                    });
                    break Some(frame);
                }
                Some(Ok(_)) => continue, // ping/pong handled by the transports
                Some(Err(_)) | None => break Some(None),
            },
            Dir::Revoked(err) => {
                let event = serde_json::json!({ "type": "error", "error": err.envelope().error });
                client_error_frame =
                    end_client(&mut client_tx, Some(event.to_string()), revoked_close(&err)).await;
                close_status = err.status().as_u16();
                session_error = Some(err);
                break Some(None);
            }
            Dir::FromUpstream(m) => match m {
                Some(Ok(Message::Text(text))) => {
                    usage.absorb(&text);
                    opening.observe(Some(&text));
                    let created = open.observe(&text);
                    let uncharged = usage.total_tokens() - charged_tokens;
                    if uncharged > 0 {
                        reservation.add_tokens(aisix_ratelimit::TokenCharge::reported(uncharged));
                        charged_tokens += uncharged;
                    }
                    if cancelled.withholds(&text) {
                        continue;
                    }
                    if let Some(id) = created.filter(|_| token_limited) {
                        if let Err(err) =
                            crate::quota::check_session_tokens(&state, &reservation).await
                        {
                            open.cancelled(&id);
                            let cancel = Message::Text(cancelled.cancel(id));
                            if let Err(SendEnd::Stalled) =
                                send_within(idle_cap, &mut up_tx, cancel).await
                            {
                                stalled = Some(UPSTREAM_STALLED);
                                break Some(None);
                            }
                            // Any other write failure also ends the next read.
                            let frame = token_limit_frame(&err, None);
                            match send_within(idle_cap, &mut client_tx, Message::Text(frame)).await
                            {
                                Ok(()) => continue,
                                Err(end) => {
                                    stalled = end.stalled(CLIENT_STALLED);
                                    break Some(None);
                                }
                            }
                        }
                    }
                    if let Some((content, cap)) = captured
                        .as_mut()
                        .filter(|(content, _)| !content.response_truncated)
                    {
                        let frame = aisix_obs::sink::omit_base64_media_in_response_json(&text);
                        content.append_response_frame(&frame, *cap);
                    }
                    if !chain.is_empty() {
                        if let Some(resp) = guardrail_block_event(
                            &chain,
                            &requested_model,
                            &realtime_frame_text(&text),
                            false,
                        )
                        .await
                        {
                            let (resp, refusal) = resp;
                            client_error_frame = end_client(
                                &mut client_tx,
                                Some(resp),
                                close_frame(1011, "content policy"),
                            )
                            .await;
                            close_status = 400;
                            session_error = Some(refusal);
                            break Some(None);
                        }
                    }
                    let mut text = restamp_session_model_out(text, &requested_model);
                    if usage.transcription {
                        text = splice_or_keep(text, |bytes| {
                            crate::model_echo::restamp_json_bytes(
                                bytes,
                                &requested_model,
                                crate::model_echo::realtime_transcription_model,
                            )
                        });
                    }
                    match send_within(idle_cap, &mut client_tx, Message::Text(text)).await {
                        Ok(()) => continue,
                        Err(end) => {
                            stalled = end.stalled(CLIENT_STALLED);
                            break Some(None);
                        }
                    }
                }
                Some(Ok(Message::Binary(b))) => {
                    opening.observe(None);
                    match send_within(idle_cap, &mut client_tx, Message::Binary(b)).await {
                        Ok(()) => continue,
                        Err(end) => {
                            stalled = end.stalled(CLIENT_STALLED);
                            break Some(None);
                        }
                    }
                }
                result => {
                    let transport_error;
                    let end = match &result {
                        Some(Ok(Message::Close(Some(frame)))) => {
                            UpstreamEnd::Close(frame.code.into(), &frame.reason)
                        }
                        Some(Ok(Message::Close(None))) => UpstreamEnd::NoStatus,
                        Some(Ok(_)) => continue, // ping/pong/raw frames
                        Some(Err(err)) => {
                            transport_error = aisix_gateway::bridge::upstream_endpoint_diagnostic(
                                "upstream websocket read failed",
                                &upstream_endpoint,
                                Some(&aisix_gateway::error_with_causes(err)),
                            );
                            tracing::debug!(error = %transport_error, "realtime upstream stream error");
                            UpstreamEnd::Failed(&transport_error)
                        }
                        None => UpstreamEnd::Dropped,
                    };
                    if let Some((error, frame)) =
                        close_client_after_upstream(&mut client_tx, end, opening.refused()).await
                    {
                        close_status = 502;
                        session_error = Some(error);
                        client_error_frame = frame;
                    }
                    break None;
                }
            },
        };
        match send_within(idle_cap, &mut up_tx, outbound).await {
            Ok(()) => {}
            Err(SendEnd::Stalled) => {
                stalled = Some(UPSTREAM_STALLED);
                break Some(None);
            }
            Err(SendEnd::Failed(err)) => {
                let detail = aisix_gateway::bridge::upstream_endpoint_diagnostic(
                    "upstream websocket write failed",
                    &upstream_endpoint,
                    Some(&aisix_gateway::error_with_causes(&err)),
                );
                let end = UpstreamEnd::Failed(&detail);
                if let Some((error, frame)) =
                    close_client_after_upstream(&mut client_tx, end, opening.refused()).await
                {
                    close_status = 502;
                    session_error = Some(error);
                    client_error_frame = frame;
                }
                break None;
            }
        }
    };

    if let (Some(cause), Some(cap)) = (stalled, idle_cap) {
        end_client(&mut client_tx, None, close_frame(1001, "idle timeout")).await;
        close_status = 504;
        session_error = Some(ProxyError::Bridge(BridgeError::Timeout {
            elapsed_ms: cap.as_millis() as u64,
            cause: cause.into(),
        }));
    }

    if let Some(frame) = close {
        close_upstream(&mut up_tx, &mut up_rx, frame, &mut open, |text| {
            usage.absorb(text);
            opening.observe(Some(text));
        })
        .await;
    }
    // Flush the reply to the upstream's own Close.
    let _ = tokio::time::timeout(UPSTREAM_CLOSE_ACK, up_tx.close()).await;

    // Whoever hung up first, a session that only ever reported an error failed.
    // Anything that already named the session's end (a guardrail, the idle
    // deadline) keeps it.
    let refusal = if session_error.is_none() {
        opening.refusal.take()
    } else {
        None
    };
    let mut refusal_frame = None;
    if let Some(refusal) = refusal {
        close_status = refusal.error.http_status();
        session_error = Some(ProxyError::Bridge(crate::cooldown::note_failure(
            &state.runtime_status,
            &model_entry.id,
            model_entry.value.cooldown.as_ref(),
            refusal.error,
        )));
        refusal_frame = Some(refusal.frame);
    }
    let error_source = session_error
        .as_ref()
        .map_or(ErrorSource::None, crate::attempt::error_source);
    // Once the session is usable, either peer may be waiting for input.
    let idle_after_open = opening.usable
        && matches!(
            session_error.as_ref(),
            Some(ProxyError::Bridge(BridgeError::Timeout { .. }))
        );
    let deployment_status = if error_source == ErrorSource::Upstream && !idle_after_open {
        close_status
    } else {
        200
    };
    crate::attempt::RoutingTelemetry::record_deployment(&state, &model_entry.id, deployment_status);
    let provider_request_id = if refusal_frame.is_some() {
        upgrade_request_id
    } else {
        String::new()
    };

    let elapsed = started.elapsed();
    let total_tokens = usage.total_tokens();
    reservation
        .commit_tokens(aisix_ratelimit::TokenCharge::reported(
            total_tokens - charged_tokens,
        ))
        .await;

    emit_access_log(
        "/v1/realtime",
        &Method::GET,
        close_status,
        elapsed,
        &request_id,
        Some(&auth.entry.id),
        Some((&provider_label, &requested_model)),
        Some((
            &upstream_model,
            (!caller_credential).then_some(pk_id.as_str()),
        )),
        session_error.as_ref(),
        Some((usage.input_tokens, usage.output_tokens)),
        Some(provider_request_id.as_str()).filter(|id| !id.is_empty()),
        downstream_tls,
    );
    // A realtime session can run for minutes, so its terminal emits read a
    // FRESH snapshot rather than the one `prepare` resolved against (#941) —
    // one ProviderKey lookup shared by the request metric, the usage event
    // and `record_usage` below, where each used to do its own. The load
    // itself is shared by everything here except `request_metrics::record`,
    // which takes its own for the model-label collapse.
    let snap = state.snapshot.load();
    let pk = crate::usage_attr::ResolvedPk::resolve(&snap, &pk_id);
    crate::request_metrics::record(
        &state,
        "/v1/realtime",
        crate::request_metrics::Caller::new(&auth),
        crate::request_metrics::Upstream {
            provider: &provider_label,
            // The requested string so the emit chokepoint folds a
            // wildcard-served alias's pair to the row's identities (#451).
            model: &requested_model,
            // AISIX-Cloud#1325: a session that ends on an upstream error
            // still names the key it was talking to — these two used to be
            // `unknown` on every realtime sample, success included.
            upstream_model: model_entry.value.upstream_model().unwrap_or("unknown"),
            pk: pk.labels(),
            ..Default::default()
        },
        close_status,
        if idle_after_open {
            ErrorSource::Aisix
        } else {
            error_source
        },
        elapsed,
    );
    let mut event = UsageEvent {
        request_id: request_id.clone(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: model_entry.id.clone(),
        api_key_id: auth.entry.id.clone(),
        requested_model: requested_model.clone(),
        // The session runs outside the request scope, so the emit
        // chokepoint cannot read it off the attribution cell; realtime
        // serves direct models only, which address themselves.
        requested_model_id: model_entry.id.clone(),
        provider_request_id,
        prompt_tokens: usage.input_tokens.min(u32::MAX as u64) as u32,
        completion_tokens: usage.output_tokens.min(u32::MAX as u64) as u32,
        total_tokens: usage.upstream_total.recorded(),
        audio_duration_seconds: crate::audio::storable_duration(
            usage.transcribed_seconds,
            "upstream",
        ),
        cached_prompt_tokens: usage.cached_tokens.min(u32::MAX as u64) as u32,
        modality_tokens: usage.modality,
        status_code: close_status,
        // Single-attempt endpoint: the attempt spans the whole request, so
        // the upstream figure and what the caller waited for coincide.
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        gateway_overhead_ms: Some(
            dial_started
                .saturating_duration_since(started)
                .as_millis()
                .min(u32::MAX as u128) as u32,
        ),
        upstream_response_headers,
        inbound_protocol: "realtime".to_string(),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        client_type: client.client_type().to_owned(),
        request_headers: client.request_headers.clone(),
        // A frame the chain refused ends the session, so the session's one
        // terminal event is where the refusal has to be recorded — this is
        // the only realtime row the "Guardrail blocks" view can ever see
        // (AISIX-Cloud#1428).
        guardrail_blocked: session_error
            .as_ref()
            .is_some_and(ProxyError::is_guardrail_block),
        // Whatever ended the session names itself, as on every other
        // surface and as the session's access-log line does: a guardrail
        // refusal, or the upstream failure or timeout that cut it off.
        error_class: session_error
            .as_ref()
            .map(|e| crate::attempt::error_class(e).to_string())
            .unwrap_or_default(),
        error_message: session_error
            .as_ref()
            .map(crate::attempt::gateway_error_message)
            .unwrap_or_default(),
        guardrail_monitor_hits: crate::usage_attr::monitor_hits(&audit),
        applied_guardrails: crate::usage_attr::applied_guardrails(&audit),
        guardrail_enforced_hits: crate::usage_attr::enforced_hits(&audit),
        guardrail_scores: crate::usage_attr::guardrail_scores(&audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(&audit),
        ..Default::default()
    };
    if !caller_credential {
        event.provider_key_id.clone_from(&pk_id);
    }
    crate::usage_attr::apply_pk_telemetry(&mut event, &pk);
    crate::usage_attr::apply_caller_identity(&mut event, auth.jwt.as_ref(), &auth.caller());
    crate::usage_attr::report_findings(&mut event, true, &audit);
    let usage_model = crate::usage_attr::usage_event_model_label(&snap, &requested_model);
    let content = refusal_frame
        .as_deref()
        .and_then(|frame| failure_response_content(&snap, sampling, frame.as_bytes()))
        .or_else(|| {
            let (content, cap) =
                captured.filter(|_| session_error.is_some() && !event.guardrail_blocked)?;
            Some(match client_error_frame.as_deref() {
                Some(frame) if content.response.is_empty() && !content.response_truncated => {
                    content.with_response(frame, cap)
                }
                _ => content,
            })
        })
        .or_else(|| {
            client_error_frame
                .as_deref()
                .and_then(|frame| failure_response_content(&snap, sampling, frame.as_bytes()))
        });
    crate::usage_attr::emit_usage(
        &state,
        &snap,
        crate::operation::REALTIME,
        event,
        crate::usage_attr::usage_attribution(&usage_model, &pk),
        content.as_ref(),
        client.trace.as_ref(),
        /* terminal */ true,
        /* dispatched */ true,
    );
    // A realtime session bills real tokens against a real model, and this is
    // the only place that knows the session's totals.
    crate::request_metrics::record_usage(
        &state,
        "/v1/realtime",
        crate::request_metrics::Caller::new(&auth),
        crate::request_metrics::Upstream {
            provider: &provider_label,
            // The requested string so the emit chokepoint folds a
            // wildcard-served alias's pair to the row's identities
            // (non-wildcard: requested == display_name, unchanged).
            model: &requested_model,
            upstream_model: model_entry.value.upstream_model().unwrap_or("unknown"),
            pk: pk.labels(),
            ..Default::default()
        },
        crate::request_metrics::Tokens {
            input: usage.input_tokens.min(u32::MAX as u64) as u32,
            output: usage.output_tokens.min(u32::MAX as u64) as u32,
            total: total_tokens.min(u32::MAX as u64) as u32,
            // The Realtime session reports its cache hits in the
            // OpenAI shape — inside `input_tokens`, never beside it.
            cached: usage.cached_tokens.min(u32::MAX as u64) as u32,
            cache_read: 0,
            cache_creation: 0,
            client_type: client.client_type(),
        },
    );
    drop((up_tx, up_rx));
    await_client_close(&mut client_rx).await;
}

const UPSTREAM_STALLED: &str = "the upstream read nothing within the stream idle budget";
const CLIENT_STALLED: &str = "the client read nothing within the stream idle budget";

/// Why a frame did not go out.
enum SendEnd {
    Failed(tokio_tungstenite::tungstenite::Error),
    /// The peer read nothing for the whole idle deadline.
    Stalled,
}

impl SendEnd {
    fn stalled(&self, cause: &'static str) -> Option<&'static str> {
        matches!(self, Self::Stalled).then_some(cause)
    }
}

/// Write one frame under the session's idle deadline, which a peer that stops
/// reading runs into like one that sends nothing.
#[allow(clippy::result_large_err)] // The error type is the library's own.
async fn send_within<S>(
    idle_cap: Option<Duration>,
    sink: &mut S,
    message: Message,
) -> Result<(), SendEnd>
where
    S: futures::Sink<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    let send = sink.send(message);
    match idle_cap {
        Some(cap) => tokio::time::timeout(cap, send)
            .await
            .map_err(|_| SendEnd::Stalled)?,
        None => send.await,
    }
    .map_err(SendEnd::Failed)
}

/// End the client's half of a session with an `error` event, if any, and a
/// Close, without waiting long for a client that stopped reading. Returns the
/// event where it was delivered.
async fn end_client<S>(
    client_tx: &mut S,
    event: Option<String>,
    close: CloseFrame<'static>,
) -> Option<String>
where
    S: futures::Sink<Message> + Unpin,
{
    let mut delivered = None;
    let _ = tokio::time::timeout(UPSTREAM_CLOSE_ACK, async {
        if let Some(event) = event {
            delivered = send_client_error_frame(client_tx, event).await;
        }
        client_tx.send(Message::Close(Some(close))).await
    })
    .await;
    delivered
}

/// Read what the client still sends until its own Close. Closing the
/// connection over unread frames resets it, and the client then loses what it
/// had not read yet: the reason its session ended.
async fn await_client_close<R>(client_rx: &mut R)
where
    R: futures::Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    let _ = tokio::time::timeout(UPSTREAM_CLOSE_ACK, async {
        while let Some(Ok(message)) = client_rx.next().await {
            if message.is_close() {
                break;
            }
        }
    })
    .await;
}

/// The response column of a failure row, under a full-content export only.
fn failure_response_content(
    snap: &aisix_core::AisixSnapshot,
    sampling: Option<&aisix_obs::RequestSampling>,
    body: &[u8],
) -> Option<aisix_obs::CapturedContent> {
    if body.is_empty() {
        return None;
    }
    let cap = crate::usage_attr::content_cap_for(snap, sampling)?;
    Some(aisix_obs::CapturedContent::new(
        "",
        &String::from_utf8_lossy(body),
        cap as usize,
    ))
}

async fn send_client_error_frame<S>(client_tx: &mut S, frame: String) -> Option<String>
where
    S: futures::Sink<Message> + Unpin,
{
    client_tx
        .send(Message::Text(frame.clone()))
        .await
        .is_ok()
        .then_some(frame)
}

/// An upstream that completes the upgrade and then reports an error instead of
/// opening a session, which is how OpenAI answers a wrong key, a model it does
/// not serve, or the beta header.
struct SessionRefusal {
    error: BridgeError,
    frame: String,
}

/// How far a session has opened. It is usable from the first frame that is not
/// an `error` event: OpenAI's is `session.created`, but a compatible server need
/// not open with that, and an error after it is one the session survives.
#[derive(Default)]
struct SessionOpening {
    usable: bool,
    refusal: Option<SessionRefusal>,
}

impl SessionOpening {
    /// Note one upstream frame, `text` being `None` for a binary one.
    fn observe(&mut self, text: Option<&str>) {
        if self.usable {
            return;
        }
        match text.and_then(session_refusal_error) {
            Some(error) => {
                if self.refusal.is_none() {
                    self.refusal = Some(SessionRefusal {
                        error,
                        frame: text.unwrap_or_default().to_string(),
                    });
                }
            }
            None => {
                self.usable = true;
                self.refusal = None;
            }
        }
    }

    fn refused(&self) -> bool {
        self.refusal.is_some()
    }
}

/// The failure an `error` event reports. No HTTP status comes with it, so the
/// status is read off OpenAI's event vocabulary, the same `type` and `code` its
/// HTTP errors use; anything else has none and renders as a 502.
fn session_refusal_error(text: &str) -> Option<BridgeError> {
    let event = serde_json::from_str::<Value>(text).ok()?;
    if event.get("type").and_then(Value::as_str) != Some("error") {
        return None;
    }
    let mut error = crate::responses::responses_in_band_error(&event)?;
    if let BridgeError::UpstreamInBand { status, parsed, .. } = &mut error {
        let view = parsed.as_deref();
        let code = view.and_then(|v| v.code.as_deref());
        let kind = view.and_then(|v| v.kind.as_deref());
        *status = status.or(match (code, kind) {
            (Some("invalid_api_key"), _) => Some(401),
            (Some("invalid_model" | "model_not_found"), _) => Some(404),
            (Some("rate_limit_exceeded" | "insufficient_quota"), _) => Some(429),
            (_, Some("invalid_request_error")) => Some(400),
            _ => None,
        });
    }
    Some(error)
}

/// How long the end of a session waits for the upstream: for the usage of the
/// responses it cuts short, and then for the reply to the Close.
const UPSTREAM_CLOSE_ACK: Duration = Duration::from_secs(2);

/// Close the upstream socket and wait, briefly, for its acknowledgement,
/// so the upstream sees a completed handshake rather than a reset. A text frame
/// that arrives meanwhile (a response finishing) still goes to `on_text`.
///
/// An unfinished response reports its usage only on `response.done`, which a
/// cancellation brings forward, so those are cancelled first and their
/// `response.done` awaited.
async fn close_upstream<T, R>(
    up_tx: &mut T,
    up_rx: &mut R,
    frame: Option<CloseFrame<'static>>,
    open: &mut OpenResponses,
    mut on_text: impl FnMut(&str),
) where
    T: futures::Sink<Message> + Unpin,
    R: futures::Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    let deadline = tokio::time::Instant::now() + UPSTREAM_CLOSE_ACK;
    let cancel = async {
        while !open.is_empty() {
            for event in open.cancel_all() {
                if up_tx.send(Message::Text(event)).await.is_err() {
                    return;
                }
            }
            match up_rx.next().await {
                Some(Ok(Message::Text(text))) => {
                    on_text(&text);
                    open.observe(&text);
                }
                Some(Ok(Message::Close(_)) | Err(_)) | None => return,
                Some(Ok(_)) => {}
            }
        }
    };
    let _ = tokio::time::timeout_at(deadline, cancel).await;
    let sent = up_tx.send(Message::Close(frame));
    if !matches!(
        tokio::time::timeout(UPSTREAM_CLOSE_ACK, sent).await,
        Ok(Ok(()))
    ) {
        return;
    }
    let _ = tokio::time::timeout_at(deadline, async {
        while let Some(Ok(m)) = up_rx.next().await {
            match m {
                Message::Text(text) => on_text(&text),
                Message::Close(_) => break,
                _ => {}
            }
        }
    })
    .await;
}

/// Close codes an endpoint may put in a Close frame (RFC 6455 §7.4.1 and
/// the IANA registry), plus the 3000–4999 application range.
fn sendable_close_code(code: u16) -> bool {
    matches!(code, 1000..=1003 | 1007..=1014 | 3000..=4999)
}

/// The longest reason a Close frame carries: 125 payload bytes minus the
/// two-byte code.
const CLOSE_REASON_MAX_BYTES: usize = 123;

/// A Close frame, its reason cut to what one carries.
fn close_frame(code: u16, reason: &str) -> CloseFrame<'static> {
    let mut cut = reason.len().min(CLOSE_REASON_MAX_BYTES);
    while !reason.is_char_boundary(cut) {
        cut -= 1;
    }
    CloseFrame {
        code: code.into(),
        reason: reason[..cut].to_string().into(),
    }
}

/// The Close of a session whose key was revoked: 1008, a policy violation.
fn revoked_close(err: &ProxyError) -> CloseFrame<'static> {
    close_frame(1008, &err.to_string())
}

/// The key a session runs under. A session outlives the request that
/// authenticated it, so the key is looked at again on every configuration
/// change, and on nothing else: a key that only reaches its expiry keeps the
/// session it opened.
struct SessionKey<'a> {
    state: &'a ProxyState,
    key_id: &'a str,
    model: &'a aisix_core::ResourceEntry<aisix_core::Model>,
    requested_model: &'a str,
    config: tokio::sync::watch::Receiver<u64>,
}

impl<'a> SessionKey<'a> {
    fn new(
        state: &'a ProxyState,
        auth: &'a AuthenticatedKey,
        model: &'a aisix_core::ResourceEntry<aisix_core::Model>,
        requested_model: &'a str,
    ) -> Self {
        let mut config = state.snapshot.subscribe();
        // A change since the key was authenticated is one to look at too.
        config.mark_changed();
        Self {
            state,
            key_id: &auth.entry.id,
            model,
            requested_model,
            config,
        }
    }

    /// Wait until the key no longer allows the session. Cancel-safe.
    async fn revoked(&mut self) -> ProxyError {
        loop {
            if self.config.changed().await.is_err() {
                return std::future::pending().await;
            }
            if let Some(err) = self.refusal() {
                return err;
            }
        }
    }

    fn refusal(&self) -> Option<ProxyError> {
        let snap = self.state.snapshot.load();
        let Some(key) = snap.apikeys.get_by_id(self.key_id) else {
            return Some(ProxyError::InvalidApiKey);
        };
        if key.value.disabled {
            return Some(ProxyError::ApiKeyDisabled);
        }
        // A key granted the model by id still has it after a rename.
        let renamed = snap
            .models
            .get_by_id(&self.model.id)
            .filter(|now| now.value.display_name != self.model.value.display_name);
        let allowed = key.value.can_access(&snap, self.requested_model)
            || renamed.is_some_and(|now| key.value.can_access(&snap, &now.value.display_name));
        (!allowed).then(|| ProxyError::ModelForbidden(self.requested_model.to_owned()))
    }
}

/// How the upstream's half of a session ended.
enum UpstreamEnd<'a> {
    /// A Close frame with a status code and reason.
    Close(u16, &'a str),
    /// A Close frame without a status code.
    NoStatus,
    /// A transport or protocol error, with its description.
    Failed(&'a str),
    /// The stream ended without a Close frame.
    Dropped,
}

/// tungstenite (under both the upstream client and axum's server side)
/// replaces a received Close whose code may not be sent (1004, 1016–2999,
/// …) with exactly this frame and drops the original code, so it is
/// indistinguishable from the peer sending it itself.
const LIBRARY_REJECTED_CLOSE: (u16, &str) = (1002, "Protocol violation");
const UPSTREAM_CONNECTION_ENDED: &str = "upstream websocket connection ended without a close frame";

fn upstream_close_message(frame: Option<(u16, &str)>, include_reason: bool) -> String {
    match frame {
        Some(LIBRARY_REJECTED_CLOSE) => {
            "upstream websocket sent a close frame the gateway cannot relay: an invalid \
             close code, or 1002 \"Protocol violation\""
                .to_owned()
        }
        Some((code, reason)) if include_reason && !reason.is_empty() => {
            format!("upstream websocket closed with code {code}: {reason}")
        }
        Some((code, _)) => format!("upstream websocket closed with code {code}"),
        None => "upstream websocket closed without a status code".to_owned(),
    }
}

fn upstream_transport_error(detail: impl Into<String>) -> ProxyError {
    ProxyError::Bridge(BridgeError::Transport(detail.into()))
}

/// Relay the upstream's end of the session to the client: its code and
/// reason when the upstream closed with one that may be sent, 1011
/// otherwise. An end other than a normal close is preceded by a Realtime
/// `error` event describing it, since many clients surface only events, unless
/// the upstream's own error event already told the client (`refused`).
async fn close_client_after_upstream<S>(
    client_tx: &mut S,
    end: UpstreamEnd<'_>,
    refused: bool,
) -> Option<(ProxyError, Option<String>)>
where
    S: futures::Sink<Message> + Unpin,
{
    let (code, reason, message) = match end {
        UpstreamEnd::Close(1000, reason) => (1000, reason, None),
        UpstreamEnd::Close(code, reason) => {
            let message =
                upstream_close_message(Some((code, reason)), /* include_reason */ true);
            if (code, reason) == LIBRARY_REJECTED_CLOSE {
                (1011, "", Some(message))
            } else if sendable_close_code(code) {
                (code, reason, Some(message))
            } else {
                (1011, reason, Some(message))
            }
        }
        UpstreamEnd::NoStatus => (
            1011,
            "",
            Some(upstream_close_message(None, /* include_reason */ true)),
        ),
        UpstreamEnd::Failed(_) => (
            1011,
            "upstream error",
            Some("upstream websocket communication failed".to_owned()),
        ),
        UpstreamEnd::Dropped => (1011, "", Some(UPSTREAM_CONNECTION_ENDED.to_owned())),
    };
    let message = message.filter(|_| !refused);
    let event = message.as_ref().map(|message| {
        serde_json::json!({
            "type": "error",
            "error": { "type": "server_error", "message": message }
        })
        .to_string()
    });
    let frame = end_client(client_tx, event, close_frame(code, reason)).await;
    message.map(|message| {
        let error = match end {
            UpstreamEnd::Failed(error) => upstream_transport_error(error),
            _ => upstream_transport_error(message),
        };
        (error, frame)
    })
}

/// Whether a client frame asks for a response, read from its decoded `type`.
fn starts_response(frame: &str) -> bool {
    use crate::json_splice::{collect_string_values_where, PathSeg};
    // Audio frames carry neither; anything else is cheap to read.
    (frame.contains("response.create") || frame.contains('\\'))
        && collect_string_values_where(
            frame.as_bytes(),
            |p| matches!(p, [PathSeg::Key(k)] if k == "type"),
        )
        .is_ok_and(|types| types.lines().any(|t| t == "response.create"))
}

/// The responses the upstream has started and not reported done, and whether
/// each was cancelled.
#[derive(Default)]
struct OpenResponses(HashMap<String, bool>);

impl OpenResponses {
    /// Follow one upstream frame; returns the id of a response it starts.
    fn observe(&mut self, frame: &str) -> Option<String> {
        if !frame.contains("\"response.created\"") && !frame.contains("\"response.done\"") {
            return None;
        }
        let event = serde_json::from_str::<Value>(frame).ok()?;
        let id = event.pointer("/response/id")?.as_str()?;
        match event.get("type")?.as_str()? {
            "response.created" => {
                self.0.insert(id.to_owned(), false);
                Some(id.to_owned())
            }
            "response.done" => {
                self.0.remove(id);
                None
            }
            _ => None,
        }
    }

    fn cancelled(&mut self, id: &str) {
        if let Some(cancelled) = self.0.get_mut(id) {
            *cancelled = true;
        }
    }

    /// The events cancelling the responses not cancelled yet.
    fn cancel_all(&mut self) -> Vec<String> {
        self.0
            .iter_mut()
            .filter(|(_, cancelled)| !**cancelled)
            .map(|(id, cancelled)| {
                *cancelled = true;
                cancel_event(id)
            })
            .collect()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The `error` event for a response refused by a spent token limit: the
/// `error` object a 429 carries, plus the id of the client event it answers.
fn token_limit_frame(err: &ProxyError, client_event_id: Option<&str>) -> String {
    let mut error = serde_json::json!(err.envelope().error);
    error["code"] = "rate_limit_exceeded".into();
    error["event_id"] = client_event_id.into();
    serde_json::json!({
        "type": "error",
        "event_id": format!("event_{}", uuid::Uuid::new_v4().simple()),
        "error": error,
    })
    .to_string()
}

const CANCEL_EVENT_PREFIX: &str = "aisix_cancel_";

fn cancel_event(response_id: &str) -> String {
    serde_json::json!({
        "type": "response.cancel",
        "event_id": format!("{CANCEL_EVENT_PREFIX}{response_id}"),
        "response_id": response_id,
    })
    .to_string()
}

/// Responses the gateway cancelled at `response.created`, whose events the
/// client does not see.
#[derive(Default)]
struct CancelledResponses {
    /// Cancelled and not yet reported done.
    running: std::collections::HashSet<String>,
    /// Their output items, which `conversation.item.*` events name without
    /// the response.
    items: std::collections::HashSet<String>,
}

impl CancelledResponses {
    /// Withhold response `id` from now on; returns the event cancelling it.
    fn cancel(&mut self, id: String) -> String {
        let event = cancel_event(&id);
        self.running.insert(id);
        event
    }

    /// Whether an upstream frame belongs to a cancelled response, or answers
    /// the cancellation itself (it may arrive after the response ended).
    fn withholds(&mut self, frame: &str) -> bool {
        if self.running.is_empty()
            && !frame.contains(CANCEL_EVENT_PREFIX)
            && (self.items.is_empty() || !frame.contains("\"conversation.item."))
        {
            return false;
        }
        let Ok(event) = serde_json::from_str::<Value>(frame) else {
            return false;
        };
        let str_at = |path: &str| event.pointer(path).and_then(Value::as_str);
        let kind = str_at("/type").unwrap_or_default();
        if let Some(id) = str_at("/response_id")
            .or_else(|| str_at("/response/id"))
            .filter(|id| self.running.contains(*id))
        {
            if kind == "response.output_item.added" {
                self.items.extend(str_at("/item/id").map(str::to_owned));
            }
            if kind == "response.done" {
                self.running.remove(id);
            }
            return true;
        }
        if kind == "error" {
            return str_at("/error/event_id").is_some_and(|id| id.starts_with(CANCEL_EVENT_PREFIX));
        }
        kind.starts_with("conversation.item.")
            && str_at("/item/id")
                .or_else(|| str_at("/item_id"))
                .is_some_and(|id| self.items.contains(id))
    }
}

enum Dir {
    FromClient(Option<Result<Message, tokio_tungstenite::tungstenite::Error>>),
    FromUpstream(Option<Result<Message, tokio_tungstenite::tungstenite::Error>>),
    Revoked(ProxyError),
}

/// Whether `path` is an id the Realtime protocol names an event, response, item
/// or call by, at the place it defines for one: on the event itself, or on the
/// session, response or item it carries.
fn is_protocol_id(path: &[crate::json_splice::PathSeg]) -> bool {
    use crate::json_splice::PathSeg;
    let key = |seg: &PathSeg, names: &[&str]| names.iter().any(|name| seg.is_key(name));
    match path {
        [id] => key(
            id,
            &[
                "event_id",
                "response_id",
                "item_id",
                "previous_item_id",
                "call_id",
            ],
        ),
        [object, id] => {
            key(object, &["session", "response", "item"]) && key(id, &["id", "call_id"])
        }
        [response, items, PathSeg::Index(_), id] => {
            response.is_key("response")
                && key(items, &["input", "output"])
                && key(id, &["id", "call_id"])
        }
        _ => false,
    }
}

/// The text a guardrail reads on one Realtime event: its string values in
/// order, one per line, never its JSON keys, syntax or escape sequences.
/// Left out, outside caller `metadata`: a `type` discriminator, the protocol's
/// own ids ([`is_protocol_id`]), and base64 audio — a string `audio` field, and
/// the `delta` of an audio `.delta` event. A delta's text split across frames is read whole on the event that
/// closes it (`response.output_text.done`,
/// `response.output_audio_transcript.done`,
/// `response.function_call_arguments.done`, `response.done`), which every
/// response carries. A function call's `arguments` are read by
/// `aisix_gateway::tool_calls::arguments_scan_text`. Duplicate keys are all
/// read, as the relay forwards the frame as sent. A frame that is not one JSON document within the scanner's
/// limits is read as sent.
fn realtime_frame_text(frame: &str) -> std::borrow::Cow<'_, str> {
    use crate::json_splice::{collect_scan_values_where, collect_string_values_where, PathSeg};
    let key = |seg: &PathSeg, name: &str| matches!(seg, PathSeg::Key(k) if k == name);
    let Ok(types) = collect_string_values_where(
        frame.as_bytes(),
        |p| matches!(p, [only] if key(only, "type")),
    ) else {
        return frame.into();
    };
    let audio_delta = !types.is_empty() && types.lines().all(|t| t.ends_with("audio.delta"));
    collect_scan_values_where(frame.as_bytes(), |p| {
        // Caller metadata is free text under any key.
        let metadata = p
            .split_last()
            .is_some_and(|(_, parents)| parents.iter().any(|s| key(s, "metadata")));
        let include = match p.split_last() {
            _ if metadata => true,
            Some((last, _)) if key(last, "type") => false,
            Some(_) if is_protocol_id(p) => false,
            Some((last, [])) if key(last, "delta") => !audio_delta,
            Some((last, _)) => !key(last, "audio"),
            None => true,
        };
        // A function call's arguments: a `response.function_call_arguments`
        // event's own, the event's item's (`conversation.item.*`,
        // `response.output_item.*`), a `response.create` input's or a
        // `response.done` output's.
        let call_arguments = !metadata
            && match p {
                [a] => key(a, "arguments"),
                [item, a] => key(item, "item") && key(a, "arguments"),
                [r, o, PathSeg::Index(_), a] => {
                    key(r, "response")
                        && (key(o, "output") || key(o, "input"))
                        && key(a, "arguments")
                }
                _ => false,
            };
        include.then_some(call_arguments)
    })
    .map_or(frame.into(), Into::into)
}

/// Whole-frame guardrail scan (the `/passthrough` blob precedent applied
/// per WS text frame). Returns the client-facing error event on Block,
/// with the refusal it reports.
async fn guardrail_block_event(
    chain: &aisix_guardrails::GuardrailChain,
    model_name: &str,
    text: &str,
    input_side: bool,
) -> Option<(String, ProxyError)> {
    // The monitor hits are on the chain's audit log.
    let (verdict, _) = if input_side {
        let chat = aisix_gateway::ChatFormat::new(
            model_name,
            vec![aisix_gateway::ChatMessage::user(text.to_string())],
        );
        aisix_guardrails::Guardrail::check_input_unmaskable_observed(chain, &chat).await
    } else {
        let synth = aisix_gateway::ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: String::new(),
            model: model_name.to_string(),
            message: aisix_gateway::ChatMessage::assistant(text.to_string()),
            finish_reason: aisix_gateway::FinishReason::Stop,
            usage: aisix_gateway::UsageStats::default(),
            service_tier: None,
        };
        aisix_guardrails::Guardrail::check_output_unmaskable_observed(chain, &synth).await
    };
    if let aisix_guardrails::GuardrailVerdict::Block {
        reason,
        guardrail_name,
        unavailable,
    } = verdict
    {
        let side = if input_side { "input" } else { "output" };
        tracing::warn!(
            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
            guardrail_hook = side,
            reason = %reason,
            "guardrail blocked realtime frame",
        );
        let refusal = crate::error::guardrail_block_error(
            if input_side { "request" } else { "response" },
            guardrail_name.as_deref(),
            unavailable.as_deref(),
        );
        let event = serde_json::json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                // A check that could not run is told apart from a verdict.
                "code": refusal.envelope().error.code.unwrap_or_else(|| "content_filtered".into()),
                "message": refusal.to_string(),
            }
        })
        .to_string();
        return Some((event, refusal));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    path: &str,
    method: &Method,
    status: u16,
    elapsed: Duration,
    request_id: &str,
    api_key_id: Option<&str>,
    target: Option<(&str, &str)>,
    // The upstream model and the provider key spent on it. A `/v1/realtime`
    // session runs outside the request's attribution scope, where they are
    // otherwise read.
    upstream: Option<(&str, Option<&str>)>,
    error: Option<&ProxyError>,
    // The session's `(input, output)` totals, the same figures its usage
    // event records. `None` before a session ran.
    tokens: Option<(u64, u64)>,
    provider_request_id: Option<&str>,
    downstream_tls: Option<aisix_obs::DownstreamTlsInfo>,
) {
    // A session that counted nothing carries no token columns, as on every
    // other line.
    let tokens = tokens.filter(|(input, output)| input + output > 0);
    let (error_kind, error) = match error {
        Some(e) => {
            let (kind, msg) = crate::attempt::access_log_error(e);
            (Some(kind), Some(msg))
        }
        None => (None, None),
    };
    let log_target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log_with_tls(
        AccessLog {
            method: method.as_str(),
            path,
            status,
            latency: elapsed,
            duration: elapsed,
            provider: target.map(|(p, _)| p).filter(|p| !p.is_empty()),
            model: target.map(|(_, m)| m),
            upstream_model: match upstream {
                Some((model, _)) => Some(model),
                None => log_target.upstream_model(),
            },
            provider_key_id: match upstream {
                Some((_, key)) => key,
                None => log_target.provider_key_id(),
            },
            api_key_id,
            prompt_tokens: tokens.map(|(input, _)| input),
            completion_tokens: tokens.map(|(_, output)| output),
            // OpenAI's realtime usage reports a cache hit as a subset of
            // `input_tokens`, so the cache-inclusive total is the plain sum.
            total_tokens: tokens.map(|(input, output)| input + output),
            request_id,
            provider_request_id,
            served_by_model: None,
            routing_attempt_count: None,
            routing_fallback_count: None,
            error_kind,
            error: error.as_deref(),
            mcp: None,
            cache: None,
            request_body_bytes: None,
            response_body_bytes: None,
        },
        downstream_tls,
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_api_base_scheme_is_read_in_any_case() {
        for (base, dialed) in [
            ("HTTPS://up.example/v1", "wss://up.example/v1"),
            ("Http://up.example/v1", "ws://up.example/v1"),
            ("WSS://up.example/v1", "wss://up.example/v1"),
        ] {
            assert_eq!(to_ws_scheme(base).unwrap(), dialed);
        }
        for base in ["ftp://up.example", "up.example/v1", ""] {
            assert!(to_ws_scheme(base).is_err());
        }
    }

    #[test]
    fn a_transcription_counts_only_in_a_transcription_session() {
        let done = r#"{"type":"conversation.item.input_audio_transcription.completed","usage":{"type":"tokens","input_tokens":7,"output_tokens":3,"total_tokens":10}}"#;
        for (session, tokens) in [
            (
                r#"{"type":"session.created","session":{"type":"realtime"}}"#,
                0,
            ),
            (
                r#"{"type":"session.updated","session":{"type":"transcription"}}"#,
                10,
            ),
            (
                r#"{"type":"transcription_session.created","session":{}}"#,
                10,
            ),
        ] {
            let mut usage = SessionUsage::default();
            usage.absorb(session);
            usage.absorb(done);
            assert_eq!(usage.total_tokens(), tokens, "{session}");
        }
    }

    /// Every value of a duplicated key is read; a nested `audio` object's
    /// text is read while a base64 `audio` string is not; `type` is read only
    /// inside caller metadata.
    #[test]
    fn a_transcription_session_names_no_model_on_openais_own_api() {
        let url =
            |base: &str, intent| openai_url(&format!("wss://{base}/v1/realtime"), "gpt a", intent);
        for host in ["api.openai.com", "eu.api.openai.com"] {
            assert_eq!(
                url(host, Some("transcription")),
                format!("wss://{host}/v1/realtime?intent=transcription")
            );
            assert_eq!(
                url(host, Some("other")),
                format!("wss://{host}/v1/realtime?model=gpt%20a&intent=other")
            );
            assert_eq!(
                url(host, None),
                format!("wss://{host}/v1/realtime?model=gpt%20a")
            );
        }
        assert_eq!(
            url("api.openai.com.example", Some("transcription")),
            "wss://api.openai.com.example/v1/realtime?model=gpt%20a&intent=transcription"
        );
    }

    #[test]
    fn frame_text_reads_values_not_framing() {
        let frame = r#"{"type":"session.update","session":{"audio":{"input":{"transcription":{"prompt":"PROMPTMARK"}}}},"item":{"content":[{"type":"input_audio","audio":"QUJD"}]},"item":{"text":"FIRSTDUP"},"response":{"metadata":{"type":"METAMARK"}}}"#;
        let text = super::realtime_frame_text(frame);
        for want in ["PROMPTMARK", "FIRSTDUP", "METAMARK"] {
            assert!(text.contains(want), "{want} missing: {text:?}");
        }
        for framing in ["session.update", "input_audio", "QUJD", "{"] {
            assert!(!text.contains(framing), "{framing} scanned: {text:?}");
        }
        let audio =
            super::realtime_frame_text(r#"{"type":"response.output_audio.delta","delta":"QUJD"}"#);
        assert_eq!(audio, "");
        let text =
            super::realtime_frame_text(r#"{"type":"response.output_text.delta","delta":"hi"}"#);
        assert_eq!(text, "hi");
        // A call's arguments are read by value: names and decoded values.
        let args = super::realtime_frame_text(
            r#"{"type":"response.function_call_arguments.done","name":"f","arguments":"{\"q\":\"\\u5317\"}"}"#,
        );
        assert_eq!(args, "f\nq\n北");
        // Caller metadata is read as sent, whatever its keys.
        let meta = super::realtime_frame_text(
            r#"{"type":"response.create","response":{"metadata":{"audio":"A","arguments":"true","type":"T"}}}"#,
        );
        assert_eq!(meta, "A\ntrue\nT");
        // So is an `arguments` value that is no call's, a tool schema's say;
        // a call item's arguments are read by value.
        let schema = super::realtime_frame_text(
            r#"{"type":"session.update","session":{"tools":[{"name":"f","parameters":{"default":{"arguments":"true","item":{"arguments":"true"}}}}]}}"#,
        );
        assert_eq!(schema, "f\ntrue\ntrue");
        let item = super::realtime_frame_text(
            r#"{"type":"conversation.item.create","item":{"type":"function_call","name":"f","arguments":"{\"q\":1}"}}"#,
        );
        assert_eq!(item, "f\nq\n1");
        let input = super::realtime_frame_text(
            r#"{"type":"response.create","response":{"input":[{"type":"function_call","name":"f","arguments":"{\"q\":\"\\u5317\"}"}]}}"#,
        );
        assert_eq!(input, "f\nq\n北");
    }

    #[tokio::test]
    async fn realtime_generated_failure_keeps_diagnosis_out_of_websocket_events() {
        let (mut tx, mut rx) = futures::channel::mpsc::unbounded();
        let diagnostic = "diagnostic marker";
        let (error, frame) =
            close_client_after_upstream(&mut tx, UpstreamEnd::Failed(diagnostic), false)
                .await
                .unwrap();
        let frame: serde_json::Value = serde_json::from_str(&frame.unwrap()).unwrap();
        assert_eq!(
            frame["error"]["message"],
            "upstream websocket communication failed"
        );
        assert!(matches!(rx.next().await, Some(Message::Text(_))));
        let Some(Message::Close(Some(close))) = rx.next().await else {
            panic!("expected close after the generated error");
        };
        assert_eq!(u16::from(close.code), 1011);
        assert_eq!(close.reason, "upstream error");
        assert_eq!(
            crate::attempt::gateway_error_message(&error),
            format!("transport error: {diagnostic}")
        );
    }

    /// tungstenite gives a refused upgrade only the bytes that came with its
    /// head, undecoded. Only a body they demonstrably complete is quoted.
    #[tokio::test]
    async fn a_refused_upgrade_quotes_only_a_body_that_arrived_whole() {
        // With no stream left to read, what came with the head is all there is.
        async fn refused(headers: &[(&str, &str)], body: Option<&[u8]>) -> String {
            refused_with(400, headers, body).await
        }
        async fn refused_with(
            status: u16,
            headers: &[(&str, &str)],
            body: Option<&[u8]>,
        ) -> String {
            let mut response = axum::http::Response::builder().status(status);
            for (name, value) in headers {
                response = response.header(*name, *value);
            }
            let failure = super::DialFailure {
                error: tokio_tungstenite::tungstenite::Error::Http(
                    response.body(body.map(<[u8]>::to_vec)).unwrap(),
                ),
                stream: None,
                endpoint: String::new(),
            };
            super::connect_failure(failure, Duration::ZERO, None, "req", std::future::pending())
                .await
                .0
                .to_string()
        }
        let whole = br#"{"error":{"message":"bad session"}}"#;
        let quoted = "upstream returned HTTP 400: bad session";
        let length = whole.len().to_string();
        assert_eq!(
            refused(&[("content-length", &length)], Some(whole)).await,
            quoted
        );
        let json = String::from_utf8_lossy(whole);
        let chunked = format!("{:x}\r\n{json}\r\n0\r\n\r\n", whole.len());
        assert_eq!(
            refused(
                &[("transfer-encoding", "chunked")],
                Some(chunked.as_bytes())
            )
            .await,
            quoted
        );
        assert_eq!(
            refused(&[], Some(whole)).await,
            quoted,
            "up to the end of the connection"
        );

        let one_byte_chunks: String = "x"
            .repeat(30_000)
            .chars()
            .map(|c| format!("1\r\n{c}\r\n"))
            .collect();
        assert_eq!(
            refused(
                &[("transfer-encoding", "chunked")],
                Some(format!("{one_byte_chunks}0\r\n\r\n").as_bytes())
            )
            .await,
            format!("upstream returned HTTP 400: {}…", "x".repeat(1024)),
            "framing that outweighs its payload is still framing"
        );

        let cut = "upstream returned HTTP 400: failed to read response body: \
                   the connection closed before the whole body arrived";
        for (what, headers, body) in [
            (
                "detail still on its way",
                vec![("content-length", "4096")],
                Some(&b""[..]),
            ),
            (
                "part of the body",
                vec![("content-length", "4096")],
                Some(&whole[..]),
            ),
            (
                "a chunked body cut short",
                vec![("transfer-encoding", "chunked")],
                Some(&b"23\r\n{\"error\":{\"mess"[..]),
            ),
            (
                "a chunked body with no last chunk",
                vec![("transfer-encoding", "chunked")],
                Some(&b"3\r\nabc\r\n"[..]),
            ),
        ] {
            assert_eq!(refused(&headers, body).await, cut, "{what}");
        }
        assert_eq!(
            refused(&[("transfer-encoding", "chunked")], Some(b"zz\r\nabc")).await,
            "upstream returned HTTP 400: failed to read response body: malformed chunked body"
        );

        let no_detail = "upstream returned HTTP 400 with no error detail in the response";
        for (what, headers, body) in [
            (
                "compressed",
                vec![("content-length", "4"), ("content-encoding", "gzip")],
                Some(&b"\x1f\x8b\x08\x00"[..]),
            ),
            (
                "compressed in transfer",
                vec![("transfer-encoding", "gzip, chunked")],
                Some(&b"4\r\n\x1f\x8b\x08\x00\r\n0\r\n\r\n"[..]),
            ),
            ("nothing kept", vec![("content-length", "0")], None),
            (
                "an empty body",
                vec![("content-length", "0")],
                Some(&b""[..]),
            ),
        ] {
            assert_eq!(refused(&headers, body).await, no_detail, "{what}");
        }

        let empty = [("content-length", "0")];
        assert_eq!(
            refused_with(500, &empty, Some(b"")).await,
            "upstream returned HTTP 500 with no error detail in the response"
        );
        for status in [200, 302] {
            let in_handshake =
                format!("upstream returned HTTP {status} during the realtime handshake");
            assert_eq!(refused_with(status, &empty, Some(b"")).await, in_handshake);
            assert_eq!(
                refused_with(
                    status,
                    &[("content-length", "4"), ("content-encoding", "gzip")],
                    Some(b"\x1f\x8b\x08\x00"),
                )
                .await,
                in_handshake
            );
        }
    }

    /// `LIBRARY_REJECTED_CLOSE` mirrors a literal private to tungstenite;
    /// this fails if a tungstenite bump changes what it substitutes.
    #[tokio::test]
    async fn library_rejected_close_matches_what_tungstenite_substitutes() {
        use futures::StreamExt;
        use tokio::io::AsyncWriteExt;
        use tokio_tungstenite::tungstenite::protocol::Role;
        // A Close carrying 1004, a code that may not be sent: unmasked as
        // the upstream sends it to the gateway's client role, and masked
        // (all-zero key) as a client sends it to axum's server role.
        for (role, frame) in [
            (Role::Client, &[0x88, 0x04, 0x03, 0xEC, b'r', b'1'][..]),
            (
                Role::Server,
                &[0x88, 0x84, 0, 0, 0, 0, 0x03, 0xEC, b'r', b'1'][..],
            ),
        ] {
            let (local, mut remote) = tokio::io::duplex(64);
            let mut ws =
                tokio_tungstenite::WebSocketStream::from_raw_socket(local, role, None).await;
            remote.write_all(frame).await.unwrap();
            let Some(Ok(Message::Close(Some(close)))) = ws.next().await else {
                panic!("expected a Close frame ({role:?})");
            };
            assert_eq!(
                (u16::from(close.code), close.reason.as_ref()),
                super::LIBRARY_REJECTED_CLOSE,
                "{role:?}"
            );
        }
    }

    /// JSON lets both a key and a string value be spelled with escapes, and
    /// the two halves are handled in different places — so they are pinned
    /// separately.
    ///
    /// The KEY half is the one that was broken: the splice walker decodes
    /// keys and matches `"\u0073ession"` fine, but `splice_or_keep`'s fast
    /// path tested only for the literal spelling and returned before the
    /// walker ran, leaking the upstream model id.
    #[test]
    fn an_escaped_session_key_is_still_restamped() {
        let frame = r#"{"type":"session.created","\u0073ession":{"model":"up-1"}}"#;
        let out = restamp_session_model_out(frame.to_string(), "echo-realtime");
        assert!(
            out.contains(r#""model":"echo-realtime""#),
            "the fast path must not skip an escaped key: {out}"
        );
        assert!(!out.contains("up-1"));
    }

    /// The VALUE half needs no special handling and this proves it rather
    /// than assuming it: the walker offers the DECODED text to the rewrite
    /// closure, so an alias spelled with escapes compares equal and is
    /// translated back to the provider's own id.
    #[test]
    fn an_escaped_alias_value_still_translates_back_upstream() {
        let frame = r#"{"type":"session.update","session":{"model":"echo-\u0072ealtime"}}"#;
        let out = restamp_session_model_in(frame.to_string(), "echo-realtime", "gpt-realtime");
        assert!(
            out.contains(r#""model":"gpt-realtime""#),
            "an escaped spelling of the alias is still the alias: {out}"
        );
    }

    /// The fast path still skips the frames it exists for. An audio delta is
    /// base64 with no backslash and no session, so it must come back as the
    /// very same allocation-free string.
    #[test]
    fn an_audio_delta_takes_the_fast_path_unchanged() {
        let frame =
            r#"{"type":"response.output_audio.delta","delta":"UklGRiQAAABXQVZFZm10IBAAAAA="}"#;
        assert_eq!(
            restamp_session_model_out(frame.to_string(), "echo-realtime"),
            frame
        );
        assert_eq!(
            restamp_session_model_in(frame.to_string(), "echo-realtime", "gpt-realtime"),
            frame
        );
    }
    use super::*;
    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use aisix_obs::{UsageEvent as ObsUsageEvent, UsageSink};
    use futures::{SinkExt, StreamExt};
    use std::sync::{Arc, Mutex};
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;

    /// An upstream that accepts the connection and then never answers
    /// the upgrade must fail on the configured budget. Without one the
    /// dial has no deadline at all — the session's idle cap only starts
    /// once the socket is up — so the upgrade hangs for as long as the
    /// far end keeps the socket open.
    #[tokio::test]
    async fn a_silent_upstream_fails_the_dial_on_its_budget() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        // Accept and hold: the sockets stay open and unanswered for as
        // long as this task lives.
        let _silent = tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((sock, _)) = listener.accept().await {
                held.push(sock);
            }
        });

        let request = format!("ws://{addr}/v1/realtime")
            .into_client_request()
            .unwrap();
        let budget = Duration::from_millis(300);
        // The outer bound is the assertion: unbudgeted, the dial simply
        // never returns, so a plain `.await` here would hang the suite
        // rather than fail it.
        let err = tokio::time::timeout(
            Duration::from_secs(5),
            connect_upstream_within(Some(budget), request),
        )
        .await
        .expect("the dial must end on its own budget")
        .err()
        .expect("a silent upstream cannot complete the handshake");
        let (failure, refused) = connect_failure(
            err,
            Duration::from_millis(300),
            None,
            "req",
            std::future::pending(),
        )
        .await;
        assert!(refused.is_none());
        assert!(
            matches!(
                &failure,
                BridgeError::Timeout {
                    elapsed_ms: 300,
                    ..
                }
            ),
            "the dial's budget must report as a timeout: {failure}"
        );
    }

    /// [`connect_upstream_within`] takes its budget as an argument, so
    /// only its production caller binds it to the operator's setting. The
    /// workspace scan in `upstream_http` cannot see that binding — this
    /// module names the config too — so pin it to the function body.
    #[test]
    fn the_production_dial_takes_its_budget_from_the_upstream_config() {
        let src = include_str!("realtime.rs");
        let body = src
            .split_once("async fn connect_upstream(")
            .expect("connect_upstream is defined in this file")
            .1
            .split_once("\n}\n")
            .expect("its body ends at a top-level brace")
            .0;
        assert!(
            body.contains("upstream_http::config().connect_timeout"),
            "the Realtime dial must pass `upstream.connect_timeout` as its budget: {body}"
        );
    }

    fn cfg() -> ProxyConfig {
        ProxyConfig {
            addr: "127.0.0.1:0".into(),
            request_body_limit_bytes: 1_048_576,
            real_ip: Default::default(),
            request_id: Default::default(),
            url_rewrites: Vec::new(),
            expose_debug_headers: false,
            tls: None,
            listeners: Vec::new(),
            workers: None,
            max_connections_per_worker: 2048,
        }
    }

    const PK_ID: &str = "22222222-2222-2222-2222-222222222222";
    // sha256("sk-caller") — the plaintext used by all tests below.
    const CALLER_HASH: &str = "8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891";

    fn snapshot(api_base: &str, adapter: &str, provider: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        let pk_json = format!(
            r#"{{"display_name":"rt-pk","api_key":"sk-up","api_base":"{api_base}","provider":"{provider}","adapter":"{adapter}"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        let m_json = format!(
            r#"{{"display_name":"rt-model","provider":"{provider}","model_name":"gpt-realtime","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&m_json).unwrap();
        snap.models.insert(ResourceEntry::new("m-rt", m, 1));
        let k_json = format!(r#"{{"key_hash":"{CALLER_HASH}","allowed_models":["*"]}}"#);
        let k: ApiKey = serde_json::from_str(&k_json).unwrap();
        snap.apikeys.insert(ResourceEntry::new("k-1", k, 1));
        snap
    }

    /// [`snapshot`] whose ProviderKey opted into forwarding `forward`.
    fn snapshot_forwarding(api_base: &str, forward: &[&str]) -> AisixSnapshot {
        let snap = snapshot(api_base, "openai", "openai");
        let pk_json = format!(
            r#"{{"display_name":"rt-pk","api_key":"sk-up","api_base":"{api_base}",
                 "provider":"openai","adapter":"openai",
                 "request":{{"forward_client_headers":{}}}}}"#,
            serde_json::to_string(forward).unwrap()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        snap
    }

    /// Bind the full proxy router on a real TCP port (WS handshakes need a
    /// live connection; `oneshot` can't upgrade).
    async fn serve(
        snap: AisixSnapshot,
    ) -> (
        std::net::SocketAddr,
        crate::ProxyState,
        tokio::sync::mpsc::Receiver<ObsUsageEvent>,
    ) {
        let (tx, rx) = tokio::sync::mpsc::channel::<ObsUsageEvent>(16);
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        (addr, state, rx)
    }

    /// One header's value as a string, `""` when absent — the mock
    /// records the whole map, and every assertion below reads one name.
    fn header_str(headers: &HeaderMap, name: &str) -> String {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    }

    /// Scripted mock upstream: accepts ONE WebSocket, records the request
    /// path and its FULL header map, waits for one text frame, replies
    /// with a `response.done` usage frame, then closes.
    type SeenHandshake = Option<(String, HeaderMap)>;

    async fn spawn_upstream() -> (
        std::net::SocketAddr,
        Arc<Mutex<SeenHandshake>>,
        Arc<Mutex<Vec<String>>>,
    ) {
        let seen_handshake: Arc<Mutex<SeenHandshake>> = Arc::new(Mutex::new(None));
        let seen_frames: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hs = seen_handshake.clone();
        let frames = seen_frames.clone();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let hs2 = hs.clone();
            #[allow(clippy::result_large_err)] // The WebSocket library's callback type.
            let ws = tokio_tungstenite::accept_hdr_async(
                stream,
                move |req: &tokio_tungstenite::tungstenite::handshake::server::Request,
                      resp: tokio_tungstenite::tungstenite::handshake::server::Response| {
                    *hs2.lock().unwrap() = Some((req.uri().to_string(), req.headers().clone()));
                    Ok(resp)
                },
            )
            .await
            .unwrap();
            let (mut tx, mut rx) = ws.split();
            while let Some(Ok(msg)) = rx.next().await {
                if let Message::Text(t) = msg {
                    frames.lock().unwrap().push(t.clone());
                    tx.send(Message::Text(
                        serde_json::json!({
                            "type": "response.done",
                            "response": {"usage": {
                                "input_tokens": 7,
                                "output_tokens": 3,
                                "input_token_details": {"cached_tokens": 1}
                            }}
                        })
                        .to_string(),
                    ))
                    .await
                    .unwrap();
                    tx.send(Message::Close(None)).await.ok();
                    break;
                }
            }
        });
        (addr, seen_handshake, seen_frames)
    }

    /// The upstream dial failing is still the direct model's event: it
    /// names that model in `model_id`, not just in `requested_model_id`.
    #[tokio::test]
    async fn a_failed_upstream_dial_names_the_direct_model() {
        let snap = snapshot("http://127.0.0.1:1/v1", "openai", "openai");
        let (addr, _state, mut rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        let _client = tokio_tungstenite::connect_async(req).await;

        let ev = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("usage event expected")
            .expect("sink closed");
        assert_eq!(ev.status_code, 502, "{ev:?}");
        assert_eq!(ev.error_class, "transport", "{ev:?}");
        assert_eq!(ev.model_id, "m-rt");
        assert_eq!(ev.requested_model_id, "m-rt");
        assert!(ev.provider_key_id.is_empty());
    }

    #[tokio::test]
    async fn fun_asr_command_rejected_before_upgrade_omits_provider_key_id() {
        let upstream = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let snap = snapshot(
            &format!("http://{}", upstream.local_addr().unwrap()),
            "openai",
            "alibaba",
        );
        let (addr, _state, mut rx) = serve(snap).await;
        let mut req = format!("ws://{addr}/api-ws/v1/inference")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        let (mut ws, _) = tokio_tungstenite::connect_async(req).await.unwrap();
        ws.send(Message::Text(
            serde_json::json!({
                "header": { "action": "run-task", "task_id": uuid::Uuid::new_v4() },
                "payload": {
                    "task_group": "audio", "task": "asr", "function": "recognition", "model": "rt-model",
                },
            })
            .to_string(),
        ))
        .await
        .unwrap();
        ws.send(Message::Binary(vec![0; 4])).await.unwrap();

        let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .expect("usage event expected")
            .expect("sink closed");
        assert_eq!(ev.status_code, 400, "{ev:?}");
        assert_eq!(
            ev.error_message,
            "request payload is invalid: expected task-started before audio or finish-task"
        );
        assert_eq!(ev.model_id, "m-rt");
        assert!(ev.provider_key_id.is_empty());
    }

    #[tokio::test]
    async fn a_response_finishing_while_the_client_closes_still_counts() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let up_addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            let (mut tx, mut rx) = ws.split();
            while let Some(Ok(msg)) = rx.next().await {
                if let Message::Text(_) = msg {
                    // Finish the response after the client has hung up.
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    let done = serde_json::json!({
                        "type": "response.done",
                        "response": {"usage": {"input_tokens": 5, "output_tokens": 2}}
                    });
                    let _ = tx.send(Message::Text(done.to_string())).await;
                }
            }
        });
        let snap = snapshot(&format!("http://{up_addr}/v1"), "openai", "openai");
        let (addr, _state, mut rx) = serve(snap).await;
        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        let (ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("handshake");
        let (mut tx, mut client_rx) = ws.split();
        tx.send(Message::Text(r#"{"type":"response.create"}"#.into()))
            .await
            .unwrap();
        tx.send(Message::Close(None)).await.unwrap();
        while let Some(Ok(msg)) = client_rx.next().await {
            if matches!(msg, Message::Close(_)) {
                break;
            }
        }
        let ev = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("usage event expected")
            .expect("sink closed");
        assert_eq!((ev.prompt_tokens, ev.completion_tokens), (5, 2));
    }

    #[tokio::test]
    async fn relays_frames_and_emits_aggregated_usage_event() {
        let (up_addr, handshake, frames) = spawn_upstream().await;
        let snap = snapshot(&format!("http://{up_addr}/v1"), "openai", "openai");
        let (addr, _state, mut rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        let (ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("handshake");
        let (mut tx, mut client_rx) = ws.split();

        tx.send(Message::Text(
            serde_json::json!({"type": "session.update", "session": {"instructions": "hi"}})
                .to_string(),
        ))
        .await
        .unwrap();

        // The upstream's response.done frame must reach the client verbatim.
        let mut got_done = false;
        while let Some(Ok(msg)) = client_rx.next().await {
            match msg {
                Message::Text(t) if t.contains("response.done") => {
                    got_done = true;
                }
                Message::Close(_) => break,
                _ => {}
            }
        }
        assert!(got_done, "client must receive the upstream response.done");

        // Upstream saw the relayed client frame + the gateway's provider auth.
        assert_eq!(frames.lock().unwrap().len(), 1);
        assert!(frames.lock().unwrap()[0].contains("session.update"));
        let (uri, seen) = handshake
            .lock()
            .unwrap()
            .clone()
            .expect("handshake recorded");
        let auth = header_str(&seen, "authorization");
        let beta = seen.get("openai-beta").map(|_| ());
        assert!(
            uri.contains("/v1/realtime") && uri.contains("model=gpt-realtime"),
            "upstream URI must be the realtime path with the UPSTREAM model id, got {uri}"
        );
        assert_eq!(auth, "Bearer sk-up");
        assert_eq!(
            beta, None,
            "a caller that did not opt in must not have `openai-beta` forwarded upstream: \
             OpenAI's GA endpoint rejects it with beta_api_shape_disabled"
        );

        // Session-aggregate usage event.
        let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .expect("usage event expected")
            .expect("sink closed");
        assert_eq!(ev.inbound_protocol, "realtime");
        assert_eq!(ev.prompt_tokens, 7);
        assert_eq!(ev.completion_tokens, 3);
        assert_eq!(ev.cached_prompt_tokens, 1);
        assert_eq!(ev.requested_model, "rt-model");
        assert_eq!(ev.requested_model_id, "m-rt");
        assert_eq!(ev.api_key_id, "k-1");
        assert_eq!(ev.provider_key_id, PK_ID);
    }

    /// `/v1/realtime` builds its upstream handshake by hand rather than
    /// through the shared bridge pipeline, which is exactly where a
    /// per-request mechanism goes silently missing: the operator
    /// configured `forward_client_headers` on this ProviderKey and every
    /// other `/v1/*` endpoint honoured it.
    #[tokio::test]
    async fn a_named_client_header_rides_the_upstream_handshake() {
        let (up_addr, handshake, _frames) = spawn_upstream().await;
        let snap = snapshot_forwarding(
            &format!("http://{up_addr}/v1"),
            &["x-user-jwt", "sec-websocket-extensions", "x-*"],
        );
        let (addr, _state, _rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        req.headers_mut()
            .insert("x-user-jwt", "eyJraw".parse().unwrap());
        // A handshake slot the gateway's own client did NOT set, so
        // nothing would decline it on the way out — only the surface
        // list stops it.
        req.headers_mut().insert(
            "sec-websocket-extensions",
            "permessage-deflate".parse().unwrap(),
        );
        let (ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("handshake");
        let (mut tx, mut client_rx) = ws.split();
        tx.send(Message::Text("{\"type\":\"session.update\"}".into()))
            .await
            .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(3), client_rx.next()).await;

        let (_uri, seen) = handshake
            .lock()
            .unwrap()
            .clone()
            .expect("handshake recorded");
        assert_eq!(header_str(&seen, "x-user-jwt"), "eyJraw");
        // The caller did not name `authorization`, so the gateway's own
        // provider credential still authenticates the session.
        assert_eq!(header_str(&seen, "authorization"), "Bearer sk-up");
        // A `"*"`-shaped pattern is not consent to relay the handshake
        // this surface owns. `permessage-deflate` at the upstream would
        // enable a compression the gateway's own codec never negotiated,
        // so the relay would decode garbage.
        assert_eq!(
            header_str(&seen, "sec-websocket-extensions"),
            "",
            "the caller's own handshake negotiation must not reach the upstream"
        );
    }

    /// A header value the WebSocket client cannot render as text fails
    /// the whole upstream connection, not just that header — so the
    /// session must still open, minus the one entry. The same value is
    /// forwarded byte-for-byte on every other face.
    ///
    /// Driven over a raw socket rather than through `connect_async`:
    /// tungstenite renders the handshake as text on the way OUT too, so a
    /// tungstenite client cannot send this header at all. A browser can,
    /// and hyper accepts it inbound — which is exactly why the gateway
    /// has to handle it.
    #[tokio::test]
    async fn a_non_ascii_forwarded_value_does_not_sink_the_session() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (up_addr, handshake, _frames) = spawn_upstream().await;
        let snap = snapshot_forwarding(&format!("http://{up_addr}/v1"), &["x-*"]);
        let (addr, _state, _rx) = serve(snap).await;

        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        // Latin-1 `José` in `x-user-name`: legal in a header value, and
        // `x-*` admits it alongside the readable `x-user-jwt`.
        let mut req = Vec::new();
        req.extend_from_slice(b"GET /v1/realtime?model=rt-model HTTP/1.1\r\n");
        req.extend_from_slice(format!("Host: {addr}\r\n").as_bytes());
        req.extend_from_slice(b"Upgrade: websocket\r\nConnection: Upgrade\r\n");
        req.extend_from_slice(b"Sec-WebSocket-Version: 13\r\n");
        req.extend_from_slice(b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n");
        req.extend_from_slice(b"Authorization: Bearer sk-caller\r\n");
        req.extend_from_slice(b"x-user-jwt: eyJraw\r\n");
        req.extend_from_slice(b"x-user-name: Jos\xe9\r\n");
        req.extend_from_slice(b"\r\n");
        sock.write_all(&req).await.unwrap();

        let mut buf = [0u8; 256];
        let n = tokio::time::timeout(Duration::from_secs(5), sock.read(&mut buf))
            .await
            .expect("the gateway must answer the upgrade")
            .unwrap();
        let status = String::from_utf8_lossy(&buf[..n]).to_string();
        assert!(
            status.starts_with("HTTP/1.1 101"),
            "one unreadable header must not fail the session, got: {}",
            status.lines().next().unwrap_or_default()
        );

        // The upstream handshake happened, carrying the readable header
        // and not the other one.
        let (_uri, seen) = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(h) = handshake.lock().unwrap().clone() {
                    return h;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("upstream handshake recorded");
        assert_eq!(header_str(&seen, "x-user-jwt"), "eyJraw");
        assert!(seen.get("x-user-name").is_none());
    }

    /// The credential collision, on this face as on every other: the
    /// operator declared that this upstream reads the caller's own
    /// credential, so the ProviderKey's stands aside rather than joining
    /// it on the wire.
    #[tokio::test]
    async fn a_named_credential_slot_displaces_the_provider_key_s_own() {
        let (up_addr, handshake, _frames) = spawn_upstream().await;
        let snap = snapshot_forwarding(&format!("http://{up_addr}/v1"), &["authorization"]);
        let (addr, _state, _rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        let (ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("handshake");
        let (mut tx, mut client_rx) = ws.split();
        tx.send(Message::Text("{\"type\":\"session.update\"}".into()))
            .await
            .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(3), client_rx.next()).await;

        let (_uri, seen) = handshake
            .lock()
            .unwrap()
            .clone()
            .expect("handshake recorded");
        assert_eq!(header_str(&seen, "authorization"), "Bearer sk-caller");
        // And alone: a second value would let the upstream pick.
        assert_eq!(seen.get_all("authorization").iter().count(), 1);
    }

    /// The browser flow puts the caller's own AISIX key in
    /// `sec-websocket-protocol`. Relaying that list would hand the
    /// provider the credential this gateway authenticates with, so no
    /// pattern reaches it — not even one naming it in full.
    #[tokio::test]
    async fn the_browser_credential_never_rides_the_upstream_handshake() {
        let (up_addr, handshake, _frames) = spawn_upstream().await;
        let snap = snapshot_forwarding(
            &format!("http://{up_addr}/v1"),
            &["sec-websocket-protocol", "*"],
        );
        let (addr, _state, _rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut().insert(
            "sec-websocket-protocol",
            "realtime, openai-insecure-api-key.sk-caller"
                .parse()
                .unwrap(),
        );
        let (ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("subprotocol auth must be accepted");
        let (mut tx, mut client_rx) = ws.split();
        tx.send(Message::Text("{\"type\":\"session.update\"}".into()))
            .await
            .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(3), client_rx.next()).await;

        let (_uri, seen) = handshake
            .lock()
            .unwrap()
            .clone()
            .expect("handshake recorded");
        assert!(
            !header_str(&seen, "sec-websocket-protocol").contains("sk-caller"),
            "the caller's gateway key must not reach the provider"
        );
    }

    #[tokio::test]
    async fn subprotocol_key_authenticates_and_realtime_is_echoed() {
        let (up_addr, _handshake, _frames) = spawn_upstream().await;
        let snap = snapshot(&format!("http://{up_addr}/v1"), "openai", "openai");
        let (addr, _state, _rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        // Browser flow: no headers, key rides the subprotocol list.
        req.headers_mut().insert(
            "sec-websocket-protocol",
            "realtime, openai-insecure-api-key.sk-caller, openai-beta.realtime-v1"
                .parse()
                .unwrap(),
        );
        let (ws, resp) = tokio_tungstenite::connect_async(req)
            .await
            .expect("subprotocol auth must be accepted");
        assert_eq!(
            resp.headers()
                .get("sec-websocket-protocol")
                .and_then(|v| v.to_str().ok()),
            Some("realtime"),
            "the gateway must echo the `realtime` subprotocol"
        );
        drop(ws);
    }

    /// A browser may split its subprotocol offer across repeated header
    /// fields; the credential must still be found wherever it lands.
    #[tokio::test]
    async fn subprotocol_credential_is_found_in_a_repeated_header_field() {
        let (up_addr, handshake, _frames) = spawn_upstream().await;
        let snap = snapshot(&format!("http://{up_addr}/v1"), "openai", "openai");
        let (addr, _state, _rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        // Two fields: the credential and the beta opt-in ride the second.
        req.headers_mut()
            .append("sec-websocket-protocol", "realtime".parse().unwrap());
        req.headers_mut().append(
            "sec-websocket-protocol",
            "openai-insecure-api-key.sk-caller, openai-beta.realtime-v1"
                .parse()
                .unwrap(),
        );
        let (ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("a credential in a later subprotocol field must authenticate");
        let (mut tx, mut client_rx) = ws.split();
        tx.send(Message::Text(
            serde_json::json!({"type": "session.update"}).to_string(),
        ))
        .await
        .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(3), client_rx.next()).await;

        // The opt-in rode the same later field, so it reaches upstream.
        let (_uri, seen) = handshake
            .lock()
            .unwrap()
            .clone()
            .expect("handshake recorded");
        assert_eq!(header_str(&seen, "openai-beta"), "realtime=v1");
    }

    /// The predicate itself: neither channel set => GA (no header).
    #[test]
    fn beta_opt_in_is_recognised_on_both_channels() {
        let hm = |k: &'static str, v: &str| {
            let mut h = HeaderMap::new();
            h.insert(k, v.parse().unwrap());
            h
        };
        assert!(!client_requested_beta_realtime(&HeaderMap::new()));
        assert!(client_requested_beta_realtime(&hm(
            "openai-beta",
            "realtime=v1"
        )));
        assert!(client_requested_beta_realtime(&hm(
            "openai-beta",
            "Realtime=v1"
        )));
        // Browser flow: the opt-in rides the subprotocol list.
        assert!(client_requested_beta_realtime(&hm(
            "sec-websocket-protocol",
            "realtime, openai-insecure-api-key.sk-x, openai-beta.realtime-v1"
        )));
        // A plain browser handshake carrying only the credential is GA.
        assert!(!client_requested_beta_realtime(&hm(
            "sec-websocket-protocol",
            "realtime, openai-insecure-api-key.sk-x"
        )));
        // Assistants-style beta values are not the realtime opt-in.
        assert!(!client_requested_beta_realtime(&hm(
            "openai-beta",
            "assistants=v2"
        )));
        // A near match must NOT opt in: the value is a list item, not a
        // substring, so a future `realtime=v10` stays GA.
        assert!(!client_requested_beta_realtime(&hm(
            "openai-beta",
            "realtime=v10"
        )));
        // List-valued: the opt-in counts wherever it sits in the list.
        assert!(client_requested_beta_realtime(&hm(
            "openai-beta",
            "assistants=v2, realtime=v1"
        )));
        // Repeated headers: `HeaderMap::get` would only see the first.
        let mut repeated = HeaderMap::new();
        repeated.append("openai-beta", "assistants=v2".parse().unwrap());
        repeated.append("openai-beta", "realtime=v1".parse().unwrap());
        assert!(client_requested_beta_realtime(&repeated));
        // Same for the subprotocol list, which browsers may also repeat.
        let mut split_proto = HeaderMap::new();
        split_proto.append("sec-websocket-protocol", "realtime".parse().unwrap());
        split_proto.append(
            "sec-websocket-protocol",
            "openai-beta.realtime-v1".parse().unwrap(),
        );
        assert!(client_requested_beta_realtime(&split_proto));
    }

    /// A caller that DOES opt in still gets the beta header forwarded,
    /// so legacy beta clients keep working against upstreams that serve
    /// the beta shape.
    #[tokio::test]
    async fn client_beta_opt_in_is_forwarded_upstream() {
        let (up_addr, handshake, _frames) = spawn_upstream().await;
        let snap = snapshot(&format!("http://{up_addr}/v1"), "openai", "openai");
        let (addr, _state, _rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        req.headers_mut()
            .insert("openai-beta", "realtime=v1".parse().unwrap());
        let (ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("handshake");
        let (mut tx, mut client_rx) = ws.split();
        tx.send(Message::Text(
            serde_json::json!({"type": "session.update"}).to_string(),
        ))
        .await
        .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(3), client_rx.next()).await;

        let (_uri, seen) = handshake
            .lock()
            .unwrap()
            .clone()
            .expect("handshake recorded");
        assert_eq!(
            header_str(&seen, "openai-beta"),
            "realtime=v1",
            "an explicit client opt-in must reach the upstream"
        );
    }

    #[tokio::test]
    async fn missing_auth_rejects_the_handshake() {
        let snap = snapshot("http://127.0.0.1:9/v1", "openai", "openai");
        let (addr, state, mut rx) = serve(snap).await;

        let req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        let err = tokio_tungstenite::connect_async(req)
            .await
            .expect_err("handshake must fail without credentials");
        let msg = err.to_string();
        assert!(msg.contains("401"), "expected 401 rejection, got: {msg}");
        assert!(rx.try_recv().is_err(), "a refused credential is no usage");
        let scrape = state.metrics.render();
        assert!(
            scrape.lines().any(|line| {
                line.starts_with("aisix_auth_decisions_total")
                    && line.contains(r#"reason="missing_credentials""#)
                    && line.ends_with(" 1")
            }),
            "{scrape}"
        );
    }

    #[tokio::test]
    async fn missing_model_param_rejects_with_400() {
        let snap = snapshot("http://127.0.0.1:9/v1", "openai", "openai");
        let (addr, _state, mut rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        let err = tokio_tungstenite::connect_async(req)
            .await
            .expect_err("handshake must fail without ?model=");
        assert!(err.to_string().contains("400"), "got: {err}");

        // The failure surfaces in Logs under the SAME protocol tag as a
        // successful realtime session, so protocol filtering catches both.
        let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .expect("a failed realtime handshake must emit an error UsageEvent")
            .expect("sink closed");
        assert_eq!(ev.status_code, 400);
        assert_eq!(
            ev.inbound_protocol, "realtime",
            "error event must carry the realtime protocol tag, not \"openai\""
        );
    }

    #[tokio::test]
    async fn non_realtime_capable_adapter_is_rejected() {
        let snap = snapshot("http://127.0.0.1:9", "anthropic", "anthropic");
        let (addr, _state, _rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        let err = tokio_tungstenite::connect_async(req)
            .await
            .expect_err("handshake must fail on a non-OpenAI-protocol provider");
        assert!(err.to_string().contains("400"), "got: {err}");
    }

    #[tokio::test]
    async fn model_acl_rejects_unauthorized_key() {
        let (up_addr, _h, _f) = spawn_upstream().await;
        let snap = snapshot(&format!("http://{up_addr}/v1"), "openai", "openai");
        // Restrict the caller key to a different model.
        let k_json = format!(r#"{{"key_hash":"{CALLER_HASH}","allowed_models":["other-model"]}}"#);
        let k: ApiKey = serde_json::from_str(&k_json).unwrap();
        snap.apikeys.insert(ResourceEntry::new("k-1", k, 2));
        let (addr, state, mut rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        let err = tokio_tungstenite::connect_async(req)
            .await
            .expect_err("handshake must fail on model ACL");
        assert!(err.to_string().contains("403"), "got: {err}");

        // Auth succeeded before the ACL refused, so the error event must
        // name the caller — pre-#932 it was emitted as if anonymous.
        let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .expect("the refusal must emit an error UsageEvent")
            .expect("sink closed");
        assert_eq!(ev.status_code, 403);
        assert_eq!(
            ev.api_key_id, "k-1",
            "a post-auth refusal must attribute the resolved key"
        );

        // Second surface of the same fix: the request-rate metric label
        // set names the caller instead of `unknown`.
        let scrape = state.metrics.render();
        assert!(
            scrape.contains(r#"api_key_id="k-1""#),
            "the refusal metric must carry the caller label, got: {scrape}"
        );
    }

    /// State + router + usage receiver for driving the endpoint's
    /// REJECTION paths with `oneshot` (no live connection needed — the
    /// point is that no upgrade happens).
    fn oneshot_router() -> (
        axum::Router,
        crate::ProxyState,
        tokio::sync::mpsc::Receiver<ObsUsageEvent>,
    ) {
        let (tx, rx) = tokio::sync::mpsc::channel::<ObsUsageEvent>(4);
        let state = crate::ProxyState::new(
            SnapshotHandle::new(AisixSnapshot::new()),
            Arc::new(Hub::new()),
            &cfg(),
        )
        .without_cache()
        .with_usage_sink(UsageSink::new(tx));
        (crate::build_router(state.clone()), state, rx)
    }

    async fn body_json(response: axum::response::Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
            .await
            .unwrap_or_default();
        serde_json::from_slice(&bytes).expect("an error envelope, not a bare rejection body")
    }

    #[tokio::test]
    async fn non_websocket_request_is_recorded_and_enveloped() {
        use tower::ServiceExt as _;
        // Pre-#885 a plain GET (no upgrade headers) got axum's bare
        // rejection: nothing in the access log, metrics, or the usage
        // pipeline. It now takes this endpoint's normal error arm —
        // envelope + usage event + request metrics — keeping axum's 400
        // classification for bad/missing upgrade headers.
        let (router, state, mut rx) = oneshot_router();
        let response = router
            .oneshot(
                axum::http::Request::get("/v1/realtime?model=probe-model")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("router responds");
        assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
        let json = body_json(response).await;
        assert_eq!(json["error"]["type"], "websocket_upgrade_required");

        let event = rx.try_recv().expect("the refusal is recorded");
        assert_eq!(event.status_code, 400);
        assert_eq!(event.inbound_protocol, "realtime");
        // The handler authenticates only after the upgrade is accepted
        // as upgradable, so a rejected upgrade never reaches auth — no
        // key is attributed; the requested model rides along.
        assert_eq!(event.api_key_id, "");
        assert_eq!(event.requested_model, "probe-model");

        // Logs and the request-rate metrics must not disagree about
        // whether these requests exist.
        let scrape = state.metrics.render();
        assert!(
            scrape.contains(r#"status="400""#) && scrape.contains(r#"model="unresolved""#),
            "the refusal must be counted, got: {scrape}"
        );
    }

    #[tokio::test]
    async fn non_upgradable_connection_keeps_its_426() {
        use tower::ServiceExt as _;
        // Correct WebSocket headers over a connection that cannot upgrade
        // (a `oneshot` request carries no hyper upgrade extension) is
        // axum's ConnectionNotUpgradable — 426 Upgrade Required. The
        // status must survive the envelope mapping rather than being
        // flattened to 400, and the response must name the protocol to
        // switch to (RFC 9110 §15.5.22).
        let (router, _state, mut rx) = oneshot_router();
        let response = router
            .oneshot(
                axum::http::Request::get("/v1/realtime")
                    .header("connection", "upgrade")
                    .header("upgrade", "websocket")
                    .header("sec-websocket-version", "13")
                    .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("router responds");
        assert_eq!(
            response.status(),
            axum::http::StatusCode::UPGRADE_REQUIRED,
            "axum's 426 classification must survive"
        );
        assert_eq!(
            response
                .headers()
                .get("upgrade")
                .and_then(|v| v.to_str().ok()),
            Some("websocket")
        );
        let json = body_json(response).await;
        assert_eq!(json["error"]["type"], "websocket_upgrade_required");
        assert_eq!(rx.try_recv().expect("recorded").status_code, 426);
    }

    #[tokio::test]
    async fn head_request_keeps_its_405_and_allow_header() {
        use tower::ServiceExt as _;
        // axum's `get()` also serves HEAD, so a HEAD request reaches the
        // extractor's method check — 405, with the Allow header RFC 9110
        // §15.5.6 requires, and recorded like every other refusal.
        let (router, _state, mut rx) = oneshot_router();
        let response = router
            .oneshot(
                axum::http::Request::head("/v1/realtime")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .expect("router responds");
        assert_eq!(
            response.status(),
            axum::http::StatusCode::METHOD_NOT_ALLOWED
        );
        assert_eq!(
            response
                .headers()
                .get("allow")
                .and_then(|v| v.to_str().ok()),
            Some("GET, HEAD")
        );
        assert_eq!(rx.try_recv().expect("recorded").status_code, 405);
    }

    /// AISIX-Cloud#1330 / #1024: a realtime session's terminal usage
    /// event is emitted once, when the socket closes — including when a
    /// guardrail refused a frame and closed it. The audit handle is read
    /// there rather than at chain resolution because an output-hook mask
    /// can land at any point in the session's life.
    #[tokio::test]
    async fn blocked_frame_names_the_policy_on_the_session_usage_event() {
        let (up_addr, _handshake, _frames) = spawn_upstream().await;
        let snap = snapshot(&format!("http://{up_addr}/v1"), "openai", "openai");
        let g: aisix_core::Guardrail = serde_json::from_str(
            r#"{"name":"test-block","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{"kind":"literal","value":"BLOCKME"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(
            &snap,
            aisix_core::resource::ResourceEntry::new("g-1", g, 1),
        );
        let (addr, _state, mut rx) = serve(snap).await;

        let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("authorization", "Bearer sk-caller".parse().unwrap());
        let (ws, _) = tokio_tungstenite::connect_async(req)
            .await
            .expect("handshake");
        let (mut tx, mut client_rx) = ws.split();

        tx.send(Message::Text(
            serde_json::json!({"type": "session.update", "session": {"instructions": "please BLOCKME"}})
                .to_string(),
        ))
        .await
        .unwrap();
        // What is still on its way when the session ends is read off, rather
        // than left to reset the connection under the reason it ended for.
        let audio = Message::Text("A".repeat(1 << 20));
        for _ in 0..16 {
            tx.send(audio.clone()).await.unwrap();
        }
        // Drain until the gateway closes the socket, so the session's
        // terminal emit has run.
        while let Some(Ok(msg)) = client_rx.next().await {
            if matches!(msg, Message::Close(_)) {
                break;
            }
        }

        let ev = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("the session must emit a UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].guardrail_name, "test-block");
        assert_eq!(ev.guardrail_enforced_hits[0].hook, "input");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "blocked");
        let wire = serde_json::to_string(&ev).unwrap();
        assert!(!wire.contains("BLOCKME"), "{wire}");
    }

    /// A check that could not run is not a verdict on the content, and the
    /// client's `error` event says which it was.
    #[tokio::test]
    async fn an_unavailable_check_is_named_as_one() {
        for (guardrail, code) in [
            (
                r#"{"name":"g","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{"kind":"literal","value":"hi"}]}"#,
                "content_filtered",
            ),
            (
                r#"{"name":"g","enabled":true,"hook_point":"input","fail_open":false,"kind":"azure_content_safety_text_moderation","endpoint":"http://127.0.0.1:9","api_key":"k"}"#,
                "guardrail_unavailable",
            ),
        ] {
            let (up_addr, _handshake, _frames) = spawn_upstream().await;
            let snap = snapshot(&format!("http://{up_addr}/v1"), "openai", "openai");
            crate::seed_env_scoped_guardrail(
                &snap,
                aisix_core::resource::ResourceEntry::new(
                    "g-1",
                    serde_json::from_str::<aisix_core::Guardrail>(guardrail).unwrap(),
                    1,
                ),
            );
            let (addr, _state, _rx) = serve(snap).await;
            let mut req = format!("ws://{addr}/v1/realtime?model=rt-model")
                .into_client_request()
                .unwrap();
            req.headers_mut()
                .insert("authorization", "Bearer sk-caller".parse().unwrap());
            let (mut ws, _) = tokio_tungstenite::connect_async(req).await.unwrap();
            ws.send(Message::Text(
                r#"{"type":"session.update","session":{"instructions":"hi"}}"#.into(),
            ))
            .await
            .unwrap();
            let Some(Ok(Message::Text(event))) = ws.next().await else {
                panic!("an error event")
            };
            let event: Value = serde_json::from_str(&event).unwrap();
            assert_eq!(event["error"]["code"], code, "{event}");
        }
    }
}
