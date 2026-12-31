//! Outbound input compression at the provider HTTP boundary.

mod responses_view;
mod transcript;

use std::future::Future;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use aisix_core::models::guardrail::HeadroomConfig;
use bytes::{Bytes, BytesMut};
use futures::future::Either;
use reqwest::{Client, Request, RequestBuilder, Response, Url};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{BridgeError, ChatFormat, Role};

const RETRIEVE: &str = "headroom_retrieve";
const MAX_REDRIVES: u32 = 8;
const RESPONSE_LIMIT: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    Chat,
    Messages,
    Responses,
    Gemini,
    Converse,
}

impl Wire {
    fn shape(self) -> &'static str {
        match self {
            Self::Chat | Self::Messages => "messages",
            Self::Responses => "openai_responses",
            Self::Gemini => "gemini",
            Self::Converse => "converse",
        }
    }

    fn allows_redrive(self) -> bool {
        matches!(self, Self::Chat | Self::Messages | Self::Responses)
    }
}

pub struct Policy {
    pub cache_key: String,
    pub name: String,
    fail_open: bool,
    config: HeadroomConfig,
    /// Set when `config.api_key` could not be read from its secret store.
    unresolved: Option<String>,
}

impl Policy {
    pub fn new(
        id: &str,
        revision: i64,
        name: &str,
        fail_open: bool,
        config: &HeadroomConfig,
        unresolved: Option<&aisix_core::models::UnresolvedSecret>,
    ) -> Self {
        Self {
            cache_key: format!("{id}:{revision}"),
            name: name.to_owned(),
            fail_open,
            config: config.clone(),
            unresolved: unresolved.map(ToString::to_string),
        }
    }

    fn endpoint(&self, phase: Phase) -> Result<Url, Failure> {
        let mut url = Url::parse(&self.config.api_base)
            .ok()
            .filter(|url| {
                matches!(url.scheme(), "http" | "https")
                    && url.has_host()
                    && url.query().is_none()
                    && url.fragment().is_none()
            })
            .ok_or(Failure::InvalidBase)?;
        url.path_segments_mut()
            .map_err(|_| Failure::InvalidBase)?
            .pop_if_empty()
            .extend(["v1", "compress"]);
        if matches!(phase, Phase::Relay) {
            url.path_segments_mut()
                .map_err(|_| Failure::InvalidBase)?
                .push("response");
        }
        Ok(url)
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Compress,
    Relay,
}

impl Phase {
    fn as_str(self) -> &'static str {
        match self {
            Self::Compress => "compression",
            Self::Relay => "response relay",
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum Failure {
    #[error("invalid Headroom base URL")]
    InvalidBase,
    #[error("{0}")]
    Unresolved(String),
    #[error("Headroom call timed out")]
    Timeout,
    #[error("Headroom transport failed")]
    Transport,
    #[error("Headroom returned HTTP {0}")]
    Http(u16),
    #[error("Headroom returned an invalid compression or turn response")]
    InvalidAnswer,
    #[error("Headroom skipped compression")]
    Skipped,
    #[error("Headroom retrieval did not finish")]
    Unfinished,
}

fn bridge_error(phase: Phase, failure: Failure) -> BridgeError {
    BridgeError::Headroom {
        phase: phase.as_str(),
        diagnostic: failure.to_string(),
    }
}

pub struct Compression {
    pub before: u64,
    pub after: u64,
    pub saved: u64,
}

pub struct IntermediateRound<'a> {
    pub wire: Wire,
    pub headers: &'a http::HeaderMap,
    pub elapsed: Duration,
    pub request: &'a [u8],
    pub response: &'a Value,
}

#[async_trait::async_trait]
pub trait Observer: Send + Sync {
    fn compression_started(&self);
    fn compressed(&self, elapsed: Duration, stats: Option<Compression>);
    fn outbound(&self, wire: Wire, body: Bytes);
    async fn intermediate(&self, round: IntermediateRound<'_>);
    fn intermediate_on_drop(&self, round: IntermediateRound<'_>);
    async fn admit_redrive(&self) -> Result<(), BridgeError>;
}

struct Context {
    policy: Arc<Policy>,
    observer: Arc<dyn Observer>,
    streaming: bool,
    question: OnceLock<String>,
    auto_cache_markers: OnceLock<()>,
}

tokio::task_local! {
    static CURRENT: Arc<Context>;
}

pub fn is_active() -> bool {
    CURRENT.try_with(|_| ()).is_ok()
}

/// Not an `async fn`: that would store `future` once more for each time it
/// is moved, and an attempt's future is several KB.
pub fn scope<F: Future>(
    policy: Arc<Policy>,
    observer: Arc<dyn Observer>,
    streaming: bool,
    future: F,
) -> impl Future<Output = F::Output> {
    CURRENT.scope(
        Arc::new(Context {
            policy,
            observer,
            streaming,
            question: OnceLock::new(),
            auto_cache_markers: OnceLock::new(),
        }),
        future,
    )
}

/// Name the text of the user's latest turn when a tool output sent as a
/// user message follows it. The outbound body cannot tell the two apart,
/// and the turn is what compression must leave alone.
pub fn note_question(req: &ChatFormat) {
    let is_question = |i: &usize| {
        req.messages[*i].role == Role::User && req.tool_output_turns.binary_search(i).is_err()
    };
    let Some(question) = (0..req.messages.len()).rev().find(is_question) else {
        return;
    };
    if req.tool_output_turns.last() < Some(&question) {
        return;
    }
    let message = &req.messages[question];
    let text = match (&message.content, &message.content_blocks) {
        (Some(text), _) => Some(text.as_str()),
        (None, blocks) => blocks
            .iter()
            .flatten()
            .find_map(|part| part["text"].as_str().filter(|text| !text.is_empty())),
    };
    if let Some(text) = text.filter(|text| !text.is_empty()) {
        let _ = CURRENT.try_with(|context| context.question.set(text.to_owned()));
    }
}

/// Say that the cache breakpoints on the outbound messages are the gateway's
/// own, added because the caller sent none. They mark the end of the whole
/// history, so reading them as the caller's would leave nothing to compress;
/// they are to cache the compressed prompt.
pub fn note_auto_cache_markers() {
    let _ = CURRENT.try_with(|context| context.auto_cache_markers.set(()));
}

enum Outbound {
    Original(RequestBuilder),
    Prepared {
        client: Client,
        request: Request,
        turn: Option<Box<Turn>>,
    },
}

pub struct Prepared(Outbound);

/// Not an `async fn`: without a policy the request is handed straight back.
pub fn prepare(
    request: RequestBuilder,
    wire: Wire,
    model: &str,
) -> impl Future<Output = Result<Prepared, BridgeError>> + '_ {
    match CURRENT.try_with(Arc::clone) {
        Ok(context) => Either::Right(Box::pin(prepare_compressed(context, request, wire, model))),
        Err(_) => Either::Left(std::future::ready(Ok(Prepared(Outbound::Original(
            request,
        ))))),
    }
}

async fn prepare_compressed(
    context: Arc<Context>,
    request: RequestBuilder,
    wire: Wire,
    model: &str,
) -> Result<Prepared, BridgeError> {
    let (client, request) = request.build_split();
    let mut request = request.map_err(crate::send_error(Instant::now()))?;
    let Some(body) = request.body().and_then(reqwest::Body::as_bytes) else {
        return Ok(Prepared(Outbound::Prepared {
            client,
            request,
            turn: None,
        }));
    };
    let compressed = compress(&context, wire, model, body).await?;
    let mut turn = None;
    if let Some((body, plan)) = compressed {
        context.observer.outbound(wire, body.clone());
        *request.body_mut() = Some(body.into());
        request.headers_mut().remove(http::header::CONTENT_LENGTH);
        turn = plan.map(Box::new);
    }
    Ok(Prepared(Outbound::Prepared {
        client,
        request,
        turn,
    }))
}

impl Prepared {
    /// Give each provider call its own deadline during a reversible turn.
    /// The bridge keeps its usual outer deadline for a single provider call.
    pub fn separate_provider_deadline(&mut self, deadline: Option<Duration>) -> Option<Duration> {
        if let (
            Some(deadline),
            Outbound::Prepared {
                request,
                turn: Some(turn),
                ..
            },
        ) = (deadline, &mut self.0)
        {
            let request_timeout = request.timeout().map_or(deadline, |d| (*d).min(deadline));
            *request.timeout_mut() = Some(request_timeout);
            turn.provider_deadline = Some(deadline);
            return None;
        }
        deadline
    }

    pub fn send(self) -> impl Future<Output = Result<Response, BridgeError>> {
        self.send_with(crate::send_error(Instant::now()))
    }

    /// Not an `async fn`: that would keep the request a second time.
    #[allow(clippy::manual_async_fn)]
    pub fn send_with(
        self,
        map_error: impl Fn(reqwest::Error) -> BridgeError,
    ) -> impl Future<Output = Result<Response, BridgeError>> {
        async move {
            match self.0 {
                Outbound::Original(builder) => builder.send().await.map_err(map_error),
                Outbound::Prepared {
                    client,
                    request,
                    turn: None,
                } => client.execute(request).await.map_err(map_error),
                Outbound::Prepared {
                    client,
                    request,
                    turn: Some(turn),
                } => Box::pin(run_turn(client, request, *turn, map_error)).await,
            }
        }
    }
}

/// Compress a body whose transport must build or sign the request itself.
pub async fn marker_free_body(wire: Wire, model: &str, bytes: Bytes) -> Result<Bytes, BridgeError> {
    let Ok(context) = CURRENT.try_with(Arc::clone) else {
        return Ok(bytes);
    };
    let context = Arc::new(Context {
        policy: Arc::clone(&context.policy),
        observer: Arc::clone(&context.observer),
        streaming: true,
        question: context.question.clone(),
        auto_cache_markers: context.auto_cache_markers.clone(),
    });
    if let Some((body, _)) = compress(&context, wire, model, &bytes).await? {
        context.observer.outbound(wire, body.clone());
        Ok(body)
    } else {
        Ok(bytes)
    }
}

#[derive(Deserialize)]
struct CompressAnswer {
    body: Value,
    wire_shape: String,
    turn_id: String,
    obligations: Vec<String>,
    #[serde(default)]
    ccr_hashes: Vec<String>,
    tokens_before: u64,
    tokens_after: u64,
    tokens_saved: Option<u64>,
    #[serde(default)]
    compression_skipped: bool,
}

struct Turn {
    context: Arc<Context>,
    id: String,
    wire: Wire,
    responses_view: Option<responses_view::TurnView>,
    provider_deadline: Option<Duration>,
}

async fn compress(
    context: &Arc<Context>,
    wire: Wire,
    model: &str,
    bytes: &[u8],
) -> Result<Option<(Bytes, Option<Turn>)>, BridgeError> {
    let original = serde_json::from_slice(bytes).map_err(|_| {
        BridgeError::Config("could not decode outbound JSON for compression".into())
    })?;
    let Some(transcript) = transcript::Transcript::new(
        wire,
        original,
        context.question.get().map(String::as_str),
        context.auto_cache_markers.get().is_some(),
    ) else {
        return Ok(None);
    };
    let redrive = wire.allows_redrive()
        && !context.streaming
        && context.policy.config.ccr_retrieval
        && transcript.allows_retrieval();
    let started = Instant::now();
    // Headroom 0.45 does not append retrieved tool items to its native
    // Responses request. Use its Chat turn protocol behind the gateway.
    let relay_wire = if wire == Wire::Responses && redrive {
        Wire::Chat
    } else {
        wire
    };
    context.observer.compression_started();
    let result = async {
        let answer: CompressAnswer = call(
            &context.policy,
            Phase::Compress,
            &transcript.payload(model, relay_wire, redrive),
        )
        .await?;
        if answer.compression_skipped {
            return Err(Failure::Skipped);
        }
        let owes_redrive = answer.obligations.as_slice() == ["redrive"];
        let valid_obligations = answer.obligations.is_empty() || (redrive && owes_redrive);
        // Headroom also names the markers the history already held.
        let valid_markers = if owes_redrive {
            !answer.ccr_hashes.is_empty()
        } else {
            answer
                .ccr_hashes
                .iter()
                .all(|hash| transcript.sent_hash(hash))
        };
        if answer.wire_shape != relay_wire.shape()
            || answer.turn_id.trim().is_empty()
            || answer.turn_id.len() > 128
            || !valid_obligations
            || !valid_markers
        {
            return Err(Failure::InvalidAnswer);
        }
        let body = transcript.compressed(&answer.body, relay_wire, owes_redrive)?;
        let stats = Compression {
            before: answer.tokens_before,
            after: answer.tokens_after,
            saved: answer
                .tokens_saved
                .unwrap_or_else(|| answer.tokens_before.saturating_sub(answer.tokens_after)),
        };
        let mut turn = None;
        if owes_redrive {
            let responses_view = (wire != relay_wire)
                .then(|| {
                    answer.body["messages"]
                        .as_array()
                        .ok_or(Failure::InvalidAnswer)
                })
                .transpose()?
                .map(|rows| responses_view::TurnView::new(rows))
                .transpose()?;
            turn = Some(Turn {
                context: Arc::clone(context),
                id: answer.turn_id,
                wire,
                responses_view,
                provider_deadline: None,
            });
        }
        Ok((body, turn, stats))
    }
    .await;
    match result {
        Ok((body, turn, stats)) => {
            context.observer.compressed(started.elapsed(), Some(stats));
            Ok(Some((body, turn)))
        }
        Err(error) => {
            context.observer.compressed(started.elapsed(), None);
            tracing::warn!(guardrail = %context.policy.name, error = %error, "Headroom compression failed");
            if context.policy.fail_open {
                Ok(None)
            } else {
                Err(bridge_error(Phase::Compress, error))
            }
        }
    }
}

async fn call<T: serde::de::DeserializeOwned>(
    policy: &Policy,
    phase: Phase,
    payload: &impl Serialize,
) -> Result<T, Failure> {
    if let Some(reason) = &policy.unresolved {
        return Err(Failure::Unresolved(reason.clone()));
    }
    static CLIENT: OnceLock<Result<Client, reqwest::Error>> = OnceLock::new();
    let client = CLIENT
        .get_or_init(|| {
            crate::upstream_http::client_builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
        })
        .as_ref()
        .map_err(|_| Failure::Transport)?;
    let mut request = client
        .post(policy.endpoint(phase)?)
        .timeout(Duration::from_millis(u64::from(policy.config.timeout_ms)))
        .json(payload);
    if let Some(token) = &policy.config.api_key {
        request = request.bearer_auth(token);
    }
    let response = request.send().await.map_err(transport_failure)?;
    if !response.status().is_success() {
        return Err(Failure::Http(response.status().as_u16()));
    }
    let bytes = read_capped(response).await.map_err(|error| match error {
        BodyReadError::Read(error, _) => transport_failure(error),
        BodyReadError::TooLarge => Failure::InvalidAnswer,
    })?;
    serde_json::from_slice(&bytes).map_err(|_| Failure::InvalidAnswer)
}

fn transport_failure(error: reqwest::Error) -> Failure {
    if error.is_timeout() {
        Failure::Timeout
    } else {
        Failure::Transport
    }
}

enum BodyReadError {
    Read(reqwest::Error, Bytes),
    TooLarge,
}

async fn read_capped(mut response: Response) -> Result<Bytes, BodyReadError> {
    let mut bytes = BytesMut::new();
    loop {
        let chunk = match response.chunk().await {
            Ok(Some(chunk)) => chunk,
            Ok(None) => return Ok(bytes.freeze()),
            Err(error) => return Err(BodyReadError::Read(error, bytes.freeze())),
        };
        if chunk.len() > RESPONSE_LIMIT - bytes.len() {
            return Err(BodyReadError::TooLarge);
        }
        bytes.extend_from_slice(&chunk);
    }
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "lowercase")]
enum RelayAnswer {
    Done {
        turn_id: String,
    },
    Redrive {
        turn_id: String,
        round: u32,
        request: Value,
    },
}

/// A successful model answer is either handed back to the ordinary handler
/// or accounted for as an intermediate call, including on cancellation.
struct Held<'a> {
    turn: &'a Turn,
    elapsed: Duration,
    response: Option<Value>,
    headers: http::HeaderMap,
    request: &'a [u8],
}

impl Held<'_> {
    fn intermediate_round(&self) -> Option<IntermediateRound<'_>> {
        Some(IntermediateRound {
            wire: self.turn.wire,
            headers: &self.headers,
            elapsed: self.elapsed,
            request: self.request,
            response: self.response.as_ref()?,
        })
    }

    async fn record_intermediate(mut self) {
        if let Some(round) = self.intermediate_round() {
            self.turn.context.observer.intermediate(round).await;
            self.response.take();
        }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        if let Some(round) = self.intermediate_round() {
            self.turn.context.observer.intermediate_on_drop(round);
        }
    }
}

async fn run_turn(
    client: Client,
    mut request: Request,
    mut turn: Turn,
    map_error: impl Fn(reqwest::Error) -> BridgeError,
) -> Result<Response, BridgeError> {
    let mut round = 0;
    loop {
        let started = Instant::now();
        let provider_request = request
            .try_clone()
            .ok_or_else(|| bridge_error(Phase::Relay, Failure::InvalidAnswer))?;
        let response = client.execute(provider_request).await.map_err(|error| {
            provider_deadline_expired(turn.provider_deadline, started, &error)
                .unwrap_or_else(|| map_error(error))
        })?;
        let status = response.status();
        if !status.is_success() {
            return Ok(response);
        }
        let mut saved = BufferedResponse::from(&response);
        let bytes = read_capped(response).await.map_err(|error| {
            crate::note_upstream_response(&saved.headers);
            match error {
                BodyReadError::Read(error, prefix) => {
                    // A truncated tool invocation may include retrieval arguments
                    // before its name. Only publish a prefix without tool data.
                    let tool_fields = [
                        RETRIEVE,
                        "\"tools\"",
                        "\"tool_calls\"",
                        "\"tool_use\"",
                        "\"function_call\"",
                        "\"arguments\"",
                    ];
                    if !prefix.is_empty()
                        && !tool_fields.iter().any(|field| {
                            prefix
                                .windows(field.len())
                                .any(|bytes| bytes == field.as_bytes())
                        })
                    {
                        crate::response_tap::note_partial_success_body(&saved.headers, &prefix);
                    }
                    crate::upstream_body_read_error(&error, started)
                }
                BodyReadError::TooLarge => {
                    BridgeError::UpstreamDecode(format!("response exceeds {RESPONSE_LIMIT} bytes"))
                }
            }
        })?;
        let response = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .filter(Value::is_object);
        let mut held = Held {
            turn: &turn,
            elapsed: started.elapsed(),
            response,
            headers: saved.headers.clone(),
            request: request
                .body()
                .and_then(reqwest::Body::as_bytes)
                .ok_or_else(|| bridge_error(Phase::Relay, Failure::InvalidAnswer))?,
        };
        let usage = held.response.as_ref().and_then(|body| body.get("usage"));
        let projected = turn
            .responses_view
            .as_ref()
            .and(held.response.as_ref())
            .map(responses_view::relay_response);
        let relay_response = projected.as_ref().or(held.response.as_ref());
        let payload = json!({
            "turn_id": turn.id, "round": round, "status": status.as_u16(),
            "latency_ms": held.elapsed.as_millis(), "usage": usage, "response": relay_response,
        });
        let error = |failure| bridge_error(Phase::Relay, failure);
        let answer: Result<RelayAnswer, _> =
            call(&turn.context.policy, Phase::Relay, &payload).await;
        let retrieves = held
            .response
            .as_ref()
            .is_some_and(|v| transcript::calls_retrieve(turn.wire, v));
        if !retrieves {
            // The model finished without asking for an original, so this
            // answer is the caller's whatever Headroom made of it.
            if let Err(failure) = answer {
                tracing::warn!(guardrail = %turn.context.policy.name, error = %failure, "Headroom response relay failed after a finished answer");
            }
            // The latest provider answer owns its usage and response fields.
            // Intermediate usage is accounted for independently.
            let mut bytes = bytes;
            if turn.wire == Wire::Responses {
                if let Some(answer) = held.response.as_mut() {
                    if transcript::remove_retrieval_declaration(answer) {
                        saved.headers.remove(http::header::CONTENT_LENGTH);
                        bytes =
                            crate::json_body(answer).map_err(|_| error(Failure::InvalidAnswer))?;
                    }
                }
            }
            held.response.take();
            return Ok(saved.into_response(bytes));
        }
        match answer.map_err(error)? {
            RelayAnswer::Done { turn_id } if turn_id == turn.id => {
                return Err(error(Failure::Unfinished));
            }
            RelayAnswer::Redrive {
                turn_id,
                round: next_round,
                request: next,
            } if turn_id == turn.id && next_round == round + 1 && next_round <= MAX_REDRIVES => {
                let response = held
                    .response
                    .as_ref()
                    .ok_or_else(|| error(Failure::InvalidAnswer))?;
                let (body, response_view) = if let (Some(view), Some(projected)) =
                    (&turn.responses_view, projected.as_ref())
                {
                    let (body, view) = view
                        .redrive(held.request, response, projected, &next)
                        .map_err(error)?;
                    (body, Some(view))
                } else {
                    (
                        transcript::redrive(turn.wire, held.request, response, &next)
                            .map_err(error)?,
                        None,
                    )
                };
                held.record_intermediate().await;
                turn.context.observer.admit_redrive().await?;
                turn.responses_view = response_view;
                turn.context.observer.outbound(turn.wire, body.clone());
                *request.body_mut() = Some(body.into());
                request.headers_mut().remove(http::header::CONTENT_LENGTH);
                round = next_round;
            }
            _ => return Err(error(Failure::InvalidAnswer)),
        }
    }
}

fn provider_deadline_expired(
    deadline: Option<Duration>,
    started: Instant,
    error: &reqwest::Error,
) -> Option<BridgeError> {
    let elapsed = started.elapsed();
    (error.is_timeout() && deadline.is_some_and(|d| elapsed >= d)).then(|| BridgeError::Timeout {
        elapsed_ms: elapsed.as_millis() as u64,
        cause: String::new(),
    })
}

struct BufferedResponse {
    status: http::StatusCode,
    version: http::Version,
    headers: http::HeaderMap,
    url: Url,
}

impl BufferedResponse {
    fn from(response: &Response) -> Self {
        Self {
            status: response.status(),
            version: response.version(),
            headers: response.headers().clone(),
            url: response.url().clone(),
        }
    }

    fn into_response(self, body: Bytes) -> Response {
        use reqwest::ResponseBuilderExt as _;
        let mut response = http::Response::builder()
            .status(self.status)
            .version(self.version)
            .url(self.url)
            .body(body)
            .expect("upstream response head is valid");
        *response.headers_mut() = self.headers;
        response.into()
    }
}
