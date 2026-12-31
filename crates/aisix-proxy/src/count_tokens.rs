//! Token counting, on the three endpoints clients ask for it:
//!
//! - `POST /v1/messages/count_tokens` (Anthropic)
//! - `POST /v1/responses/input_tokens` (OpenAI)
//! - `POST /v1beta/models/{model}:countTokens` and its `/v1` spelling (Gemini), entered from
//!   `gemini::entry`
//!
//! Coding agents size their context with these, some of them dozens of times
//! per command, so each one answers for every target its generation endpoint
//! serves. A count is asked of the target that generation request would go
//! to: of the vendor's own token-counting API where there is one, else of
//! the gateway's tokenizer (`target`). A vendor's refusal is returned as an
//! error and never replaced by an estimate — a wrong number is worse than
//! none to a client that decides on it.
//!
//! Limits: a count generates nothing, so it neither checks nor consumes a
//! request, token or concurrency limit at any layer. Authentication, model
//! access, the IP allow-list and budgets hold as on the generation endpoint.
//!
//! Guardrails: the **input** hook runs here, exactly as on the generation
//! endpoints; the **output** hook does not (#555, revising #545). The answer
//! is a number, so an output guardrail has nothing to moderate. The REQUEST
//! is a different matter: it ships the caller's entire prompt to the
//! provider, which is precisely the transmission a PII / DLP guardrail
//! exists to govern, and nothing obliges a caller to ever issue the real
//! call after it. Mask-action rules rewrite the body here too, which keeps
//! the count that of the body the gateway would really send.
//!
//! Telemetry: a count is not metered and still emits a terminal `UsageEvent`
//! on every outcome, with `prompt_tokens`/`completion_tokens` at zero: every
//! question Logs exists to answer (did this request happen, which key sent
//! it, how long did it take, did a guardrail refuse it) needs a row
//! (AISIX-Cloud#1435). `guardrail_coverage`'s census asserts the reporting
//! half over the surfaces it reads out of the router.
//!
//! References:
//! - <https://platform.claude.com/docs/en/api/messages-count-tokens>
//! - <https://platform.openai.com/docs/api-reference/responses/input-tokens>
//! - <https://ai.google.dev/api/tokens#method:-models.counttokens>

mod target;

pub(crate) use target::upstream_base;

use aisix_gateway::ChatFormat;
use aisix_obs::AccessLog;
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::time::{Duration, Instant};

use crate::auth::{AnthropicAuth, AuthenticatedKey};
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::json::Json;
use crate::responses_affinity::ContextAffinity;
use crate::state::ProxyState;
use target::{Answer, Attempt, Counted};

const MESSAGES_ENDPOINT: &str = "/v1/messages/count_tokens";
const RESPONSES_ENDPOINT: &str = "/v1/responses/input_tokens";

/// One count request: the body in its caller's protocol, and what that
/// protocol's generation endpoint derives from it once per request.
struct CountRequest {
    body: Value,
    payload: Payload,
}

enum Payload {
    Messages,
    /// The context tags removed from the body.
    Responses(ContextAffinity),
    /// The body in chat form.
    Gemini(Box<ChatFormat>),
}

impl CountRequest {
    fn endpoint(&self) -> &'static str {
        match self.payload {
            Payload::Messages => MESSAGES_ENDPOINT,
            Payload::Responses(_) => RESPONSES_ENDPOINT,
            Payload::Gemini(_) => crate::gemini::COUNT_ENDPOINT,
        }
    }

    fn protocol(&self) -> &'static str {
        crate::inbound_protocol_for_endpoint(self.endpoint())
    }

    fn model(&self) -> Option<&str> {
        match &self.payload {
            Payload::Gemini(chat) => Some(&chat.model),
            _ => self.body.get("model")?.as_str(),
        }
    }

    /// What this request's captured content reports.
    fn captured(&self) -> String {
        match &self.payload {
            Payload::Messages => self.body.to_string(),
            Payload::Responses(_) => crate::responses::captured_request(&self.body),
            Payload::Gemini(chat) => crate::chat::captured_request_json(chat),
        }
    }

    fn credential_surface(&self) -> crate::dispatch::CredentialSurface {
        use crate::dispatch::CredentialSurface;
        match self.payload {
            Payload::Messages => CredentialSurface::Messages,
            Payload::Responses(_) => CredentialSurface::Responses {
                additional_tools: self.additional_tools(),
            },
            Payload::Gemini(_) => CredentialSurface::Gemini,
        }
    }

    fn open_ids(&mut self, ids: &crate::job_ids::IdOpener<'_>) -> Result<(), ProxyError> {
        let Payload::Responses(affinity) = &mut self.payload else {
            return Ok(());
        };
        let (read, opened) = ContextAffinity::open_request(&mut self.body, ids);
        *affinity = read;
        opened
    }

    fn additional_tools(&self) -> bool {
        aisix_gateway::tool_calls::responses_declares_additional_tools(&self.body)
    }

    fn redact(
        &mut self,
        chain: &dyn aisix_guardrails::Guardrail,
    ) -> crate::redact::RedactionCounts {
        match self.payload {
            Payload::Messages => crate::redact::redact_anthropic_request(chain, &mut self.body),
            Payload::Responses(_) => crate::redact::redact_responses_request(chain, &mut self.body),
            Payload::Gemini(_) => crate::gemini::redact(chain, &mut self.body),
        }
    }

    /// Bring the chat form in line with a redacted body.
    fn retranslate(&mut self) -> Result<(), ProxyError> {
        if let Payload::Gemini(chat) = &mut self.payload {
            **chat = crate::gemini::translate(&chat.model, false, &self.body)?;
        }
        Ok(())
    }

    fn answer(&self, answer: Answer) -> Response {
        let tokens = match answer {
            Answer::Tokens(tokens) => tokens,
            Answer::Body {
                bytes,
                content_type,
            } => {
                return ([(axum::http::header::CONTENT_TYPE, content_type)], bytes).into_response()
            }
        };
        Json(match self.payload {
            Payload::Messages => json!({"input_tokens": tokens}),
            Payload::Responses(_) => {
                json!({"object": "response.input_tokens", "input_tokens": tokens})
            }
            Payload::Gemini(_) => json!({"totalTokens": tokens}),
        })
        .into_response()
    }
}

pub async fn count_tokens(
    State(state): State<ProxyState>,
    AnthropicAuth(auth): AnthropicAuth,
    client: ClientContext,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    match body {
        Ok(Json(body)) => {
            let request = CountRequest {
                body,
                payload: Payload::Messages,
            };
            serve(&state, auth, client, request, started).await
        }
        Err(rej) => reject_body(
            &state,
            &auth,
            &client,
            started,
            MESSAGES_ENDPOINT,
            crate::reject::Envelope::Anthropic,
            rej,
        ),
    }
}

/// `POST /v1/responses/input_tokens`.
pub async fn input_tokens(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    match body {
        Ok(Json(body)) => {
            let request = CountRequest {
                body,
                payload: Payload::Responses(ContextAffinity::default()),
            };
            serve(&state, auth, client, request, started).await
        }
        Err(rej) => reject_body(
            &state,
            &auth,
            &client,
            started,
            RESPONSES_ENDPOINT,
            crate::reject::Envelope::OpenAi,
            rej,
        ),
    }
}

/// `:countTokens`, for a body `gemini::entry` has read: `body` is the
/// generateContent request it asks about, `chat` the same in chat form.
pub(crate) async fn serve_gemini(
    state: &ProxyState,
    auth: AuthenticatedKey,
    client: ClientContext,
    chat: ChatFormat,
    body: Value,
    started: Instant,
) -> Response {
    let request = CountRequest {
        body,
        payload: Payload::Gemini(Box::new(chat)),
    };
    serve(state, auth, client, request, started).await
}

/// Answer a body the extractor refused through `reject` — see messages.rs.
fn reject_body(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    client: &ClientContext,
    started: Instant,
    endpoint: &'static str,
    envelope: crate::reject::Envelope,
    rejection: JsonRejection,
) -> Response {
    crate::reject::reject_before_dispatch(
        state,
        "POST",
        endpoint,
        &client.request_id,
        Some(&auth.entry.id),
        started,
        envelope,
        crate::error::proxy_error_from_json_rejection(rejection, state.request_body_limit_bytes),
    )
}

async fn serve(
    state: &ProxyState,
    auth: AuthenticatedKey,
    client: ClientContext,
    mut request: CountRequest,
    started: Instant,
) -> Response {
    let endpoint = request.endpoint();
    let protocol = request.protocol();
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();

    let model_name = request.model().unwrap_or_default().to_string();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();
    // Before anything reads the body, as on `/v1/responses`.
    let opened = request.open_ids(&crate::job_ids::IdOpener::new(state, &snapshot, &auth));

    // Filled inside `dispatch`, so the failure branch — where a guardrail
    // block lands — stamps the enforced hits too (AISIX-Cloud#1330 / #1024).
    let mut screening = InputScreening::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch(
        state,
        &snapshot,
        &auth,
        &mut request,
        opened,
        &request_id,
        &client,
        &mut screening,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let elapsed = started.elapsed();
            let status = success.response.status().as_u16();
            let counted = &success.counted;
            // One ProviderKey lookup per completion (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &counted.provider_key_id)
                .for_attempt(&success.model_id);
            crate::request_metrics::record(
                state,
                endpoint,
                crate::request_metrics::Caller::new(&auth),
                crate::request_metrics::Upstream {
                    provider: &counted.provider,
                    model: &model_name,
                    upstream_model: &counted.upstream_model,
                    pk: pk.labels(),
                    is_fallback: routing.fallback_count() > 0,
                    ..Default::default()
                },
                status,
                crate::attempt::answered_error_source(false, &routing),
                elapsed,
            );
            // One zero-token event per attempt that failed first (#655);
            // the winner's is the terminal one below.
            crate::usage_attr::emit_failed_attempts_as(
                state,
                &snapshot,
                crate::operation::COUNT_TOKENS,
                protocol,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &screening.applied,
                &routing.attempts,
                false,
                false,
                &screening.audit,
            );
            emit_usage_event(
                state,
                &snapshot,
                &pk,
                protocol,
                &request_id,
                &success,
                &model_name,
                &api_key_id,
                status,
                elapsed,
                &client,
                &screening,
                routing.winner(),
            );
            // After the event: the count's id comes off the provider's
            // response head, which the event took.
            let provider_request_id = crate::attribution::terminal_provider_request_id();
            emit_access_log(
                endpoint,
                &model_name,
                &counted.provider,
                &api_key_id,
                status,
                elapsed,
                &request_id,
                Some(&provider_request_id),
                None,
                &routing,
            );
            success.response
        }
        Err(err) => {
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                endpoint,
                &model_name,
                last_target.provider(),
                &api_key_id,
                status,
                elapsed,
                &request_id,
                None,
                Some(&err),
                &routing,
            );
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            // AISIX-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                state,
                endpoint,
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            // Rendered before the rows below: rendering records the error body
            // they report for Gemini, and the notes do for the other two.
            let gemini_response = match request.payload {
                Payload::Messages => {
                    crate::usage_attr::note_client_error_body(&snapshot, || err.anthropic_body());
                    None
                }
                Payload::Responses(_) => {
                    crate::usage_attr::note_client_error(&snapshot, &err);
                    None
                }
                Payload::Gemini(_) => Some(err.gemini_response()),
            };
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts_as(
                state,
                &snapshot,
                crate::operation::COUNT_TOKENS,
                protocol,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &screening.applied,
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                &screening.audit,
            );
            // A failed count_tokens is a request the operator has to be
            // able to find, and a guardrail refusal is the one that must
            // carry the flag the "Guardrail blocks" view filters on. A
            // failure no attempt answers for — pre-dispatch — is this one
            // zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    state,
                    &snapshot,
                    crate::operation::COUNT_TOKENS,
                    protocol,
                    &request_id,
                    &model_name,
                    &api_key_id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    err.is_guardrail_block(),
                    &client,
                    crate::usage_attr::applied_guardrails(&screening.audit),
                    crate::usage_attr::enforced_hits(&screening.audit),
                    crate::usage_attr::monitor_hits(&screening.audit),
                    crate::usage_attr::guardrail_scores(&screening.audit),
                    crate::usage_attr::bypass_reason(&screening.audit),
                );
            }
            match gemini_response {
                Some(response) => response,
                None if matches!(request.payload, Payload::Messages) => {
                    err.into_anthropic_response()
                }
                None => err.into_response(),
            }
        }
    }
}

/// What the input hook produced, for the terminal `UsageEvent` to carry.
///
/// An out-param rather than part of [`Served`] because the
/// failure branch needs it too — a guardrail refusal IS the error, so the
/// error event is the one that must not drop the audit.
#[derive(Default)]
struct InputScreening {
    /// The request's ENFORCE-mode audit handle (AISIX-Cloud#1330).
    audit: crate::usage_attr::GuardrailAudit,
    /// The `{kind, hook}` set of guardrails that governed the request
    /// (#379 parity) — surfaced on the event so Logs can show them.
    applied: Vec<aisix_core::AppliedGuardrail>,
    /// Monitor-mode observations (AISIX-Cloud#562).
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// Per-detector PII mask counts (#932/#696). Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
}

/// Run the resolved input guardrail chain over the request as its
/// generation endpoint does, blocking before dispatch and writing
/// mask-action rewrites back into the body that is counted.
async fn screen_input(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_entry: &aisix_core::ResourceEntry<aisix_core::Model>,
    model_name: &str,
    request: &mut CountRequest,
    screening: &mut InputScreening,
) -> Result<(), ProxyError> {
    use crate::redact::WholeText;
    use aisix_guardrails::Guardrail;
    let endpoint = request.endpoint();
    let chain = state.resolve_guardrails(&aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        model_tags: Some(&model_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    });
    screening.applied = chain.applied().to_vec();
    screening.audit = chain.audit_log();
    if chain.is_empty() {
        return Ok(());
    }
    let body = &request.body;
    let parsed = match &request.payload {
        // Fail closed on a body the scanner cannot read — see the same arm
        // in `messages.rs`. Only when some guardrail would both read the
        // request and refuse when it cannot evaluate it.
        Payload::Messages => match aisix_provider_anthropic::parse_inbound_request_for_scan(body) {
            Ok(chat) => Some(chat),
            Err(err) => {
                if !chain.refuses_unevaluable_input() {
                    tracing::debug!(
                        guardrail_hook = "input",
                        model = %model_name,
                        endpoint,
                        error = %err,
                        "cannot scan the request body for guardrails; \
                         nothing attached both reads the request and fails closed",
                    );
                    // See the same arm in `messages.rs`: unscreened is a
                    // bypass, under the tag the fail-closed direction uses.
                    chain.record_unevaluable_input_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                    return Ok(());
                }
                tracing::warn!(
                    guardrail_hook = "input",
                    model = %model_name,
                    endpoint,
                    error = %err,
                    "cannot scan the request body for guardrails; blocking",
                );
                crate::usage_attr::mask_unparsed_request(&chain, &mut request.body);
                crate::usage_attr::note_failure_request(snapshot, || request.captured());
                return Err(crate::error::guardrail_block_error(
                    "request",
                    None,
                    Some(crate::error::TAG_UNSCANNABLE_BODY),
                ));
            }
        },
        Payload::Responses(_) => Some(crate::responses::responses_input_to_chat(model_name, body)),
        Payload::Gemini(_) if chain.runs_on_input() && crate::gemini::needs_policy_input(body) => {
            Some(crate::gemini::policy_input(model_name, body)?)
        }
        // Its chat form is already at hand.
        Payload::Gemini(_) => None,
    };
    // Same scan-only submission as the generation endpoints: they screen the
    // same body with the same chain and must reach the same verdict.
    let signed = match &request.payload {
        Payload::Messages => crate::redact::anthropic_signed_reasoning_texts(&request.body),
        Payload::Responses(_) => Vec::new(),
        Payload::Gemini(chat) => crate::redact::chat_signed_reasoning_texts(chat),
    };
    let screened = crate::redact::Screening {
        chain: &chain,
        dir: crate::redact::Direction::Input,
        model: Some(model_name),
        signed,
        unreleased: Vec::new(),
        joined: false,
        redactions: &mut screening.redactions,
        monitor_hits: &mut screening.monitor_hits,
    }
    .run(
        &mut (&mut *request, parsed),
        |(request, parsed), rewritten| {
            let body = &request.body;
            let reread = match (&request.payload, parsed) {
                (Payload::Messages, Some(chat)) => {
                    return crate::redact::anthropic_whole_text(body, chat, rewritten)
                }
                (_, Some(chat)) if !rewritten => return WholeText::Request(Cow::Borrowed(chat)),
                (Payload::Gemini(chat), None) if !rewritten => {
                    return WholeText::Request(Cow::Borrowed(chat))
                }
                (Payload::Gemini(_), Some(_)) => crate::gemini::policy_input(model_name, body),
                (Payload::Gemini(_), None) => crate::gemini::translate(model_name, false, body),
                _ => Ok(crate::responses::responses_input_to_chat(model_name, body)),
            };
            match reread {
                Ok(chat) => WholeText::Request(Cow::Owned(chat)),
                Err(_) => WholeText::raw_request(model_name, body),
            }
        },
        |g, (request, _)| request.redact(g),
    )
    .await;
    let verdict = screened.verdict;
    if let aisix_guardrails::GuardrailVerdict::Block {
        reason,
        guardrail_name,
        unavailable,
    } = verdict
    {
        tracing::warn!(
            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
            guardrail_hook = "input",
            model = %model_name,
            endpoint,
            reason = %reason,
            "guardrail blocked a token-count request",
        );
        // A blocked request exports what the success path would have sent.
        if crate::usage_attr::content_cap(snapshot).is_some() {
            request.redact(&chain.without_audit());
            if request.retranslate().is_ok() {
                crate::usage_attr::note_failure_request(snapshot, || request.captured());
            }
        }
        return Err(crate::error::guardrail_block_error(
            "request",
            guardrail_name.as_deref(),
            unavailable.as_deref(),
        ));
    }
    if screened.rewritten {
        request.retranslate()?;
    }
    Ok(())
}

/// A served count and the target that served it.
struct Served {
    response: Response,
    counted: ServedBy,
    /// The DISPATCHED target's Model row id: a group resolves to one of
    /// its members, and `UsageEvent::model_id` records that target while
    /// `requested_model` keeps the alias the caller addressed.
    model_id: String,
}

/// See [`Counted`]; `upstream_elapsed` is the WINNING attempt's own time,
/// zero for a count no upstream answered. Not the handler's elapsed: a count
/// fails over across a group's targets and retries within one, and
/// `upstream_latency_ms` is attempt-scoped everywhere else in Logs.
struct ServedBy {
    provider: String,
    upstream_model: String,
    provider_key_id: String,
    local: bool,
    upstream_elapsed: Duration,
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    request: &mut CountRequest,
    // Whether the caller may use the stored objects the request names.
    opened: Result<(), ProxyError>,
    request_id: &str,
    client: &ClientContext,
    screening: &mut InputScreening,
    routing: &mut crate::attempt::RoutingTelemetry,
) -> Result<Served, ProxyError> {
    crate::usage_attr::note_failure_request(snapshot, || request.captured());
    let model_name = request
        .model()
        .ok_or_else(|| ProxyError::InvalidRequest("`model` field missing".into()))?
        .to_string();
    match &request.payload {
        Payload::Responses(_) if request.body.get("input").is_none_or(Value::is_null) => {
            return Err(ProxyError::InvalidRequest("`input` field missing".into()));
        }
        Payload::Gemini(chat)
            if chat.messages.is_empty() && !crate::gemini::has_execution(&request.body) =>
        {
            return Err(ProxyError::InvalidRequest(
                "messages array must not be empty".into(),
            ));
        }
        _ => {}
    }

    let model_entry = crate::model_resolve::resolve_model(snapshot, &model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.clone()))?;

    if !auth.key().can_access(snapshot, &model_name) {
        return Err(ProxyError::ModelForbidden(model_name.clone()));
    }

    // Client-IP allowlist gate (#557): reject before guardrails / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client.source_ip)?;
    crate::dispatch::refuse_ensemble(&model_entry.value)?;
    let semantic_routes =
        crate::semantic::authorize_routes(snapshot, &model_entry.value, &model_name, auth.key())?;
    opened?;

    screen_input(
        state,
        snapshot,
        auth,
        &model_entry,
        &model_name,
        request,
        screening,
    )
    .await?;
    let request = &*request;
    crate::usage_attr::note_failure_request(snapshot, || request.captured());

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    crate::quota::enforce_uncounted(state, snapshot, auth, &model_rl)?;

    // Resolve the attempt list as the generation endpoint does, so the count
    // is that of the model that would serve the request. It balances on
    // state of its own and leaves session pins as they are.
    let credential_surface = request.credential_surface();
    let budget_gate =
        crate::budget::gate(state, snapshot).with_credential_surface(credential_surface);
    let gemini_target = |model: &aisix_core::Model| {
        model
            .provider_key_id
            .as_deref()
            .and_then(|id| snapshot.provider_keys.get_by_id(id))
            .and_then(|key| {
                crate::chat::ChatTarget::resolve(state, model, &key.value, Some(&request.body))
            })
            .is_some()
    };
    let target_filter = match &request.payload {
        Payload::Messages => crate::routing::TargetFilter::Messages,
        Payload::Responses(_) => crate::routing::TargetFilter::Responses {
            additional_tools: request.additional_tools(),
        },
        Payload::Gemini(_) => crate::routing::TargetFilter::Gemini(&gemini_target),
    };
    let pin = crate::context_pin::may_route(&model_entry.value)
        .then(|| {
            let envelope_key = crate::job_ids::envelope_key(state, snapshot);
            match &request.payload {
                Payload::Messages => {
                    crate::context_pin::messages(&request.body, envelope_key.as_ref())
                }
                Payload::Responses(affinity) => affinity.pin(&request.body, envelope_key.as_ref()),
                Payload::Gemini(_) => crate::context_pin::gemini_contents(&request.body),
            }
        })
        .flatten();
    let plan = crate::dispatch_plan::plan(
        state,
        snapshot,
        &model_name,
        &model_entry,
        semantic_routes,
        request_id,
        |blocks| match &request.payload {
            Payload::Messages => crate::semantic::anthropic_prompt(&request.body, blocks),
            Payload::Responses(_) => crate::semantic::responses_prompt(&request.body, blocks),
            Payload::Gemini(chat) => crate::semantic::chat_prompt(chat, blocks),
        },
        crate::routing::RoutingRequest {
            tags: &client.routing_tags,
            headers: Some(&client.headers),
            api_key_id: auth.entry.id.as_str(),
            source_ip: &client.source_ip,
            context_origin: pin.as_ref(),
            target_filter: Some(target_filter),
            counting: true,
            budget: Some(&budget_gate),
            checked_ancestor_tags: None,
            client: Some(client),
        },
        crate::semantic::SessionRequest {
            metadata: match &request.payload {
                Payload::Gemini(chat) => chat.extra.get("metadata"),
                _ => request.body.get("metadata"),
            },
            updates_pins: false,
        },
    )
    .await?;
    let attempt_models = &plan.attempts;
    let retry_on_429 = plan.retry_on_429(&model_entry.value);
    let fallback_statuses: &[u16] = plan.fallback_statuses(&model_entry.value);

    let is_routing_request = crate::dispatch_plan::is_routing_request(&model_entry.value);
    *routing = crate::attempt::RoutingTelemetry::for_token_count(&model_entry.value.display_name)
        .with_trace(client.trace.clone());
    let mut last_err: Option<ProxyError> = None;
    'targets: for (target_idx, target) in attempt_models.iter().enumerate() {
        crate::dispatch::prepare_target_model(&state.hub, snapshot, &target.model).await;
        let pk_id = target.model.provider_key_id.clone().unwrap_or_default();
        crate::attribution::note_target(&target.model, &pk_id);
        // The routing target's name on the attempt record; empty for a
        // direct model, whose `model_id` already identifies it.
        let target_model = if is_routing_request {
            target.model.display_name.clone()
        } else {
            String::new()
        };
        let attempt_target = crate::attempt::AttemptTarget {
            display_name: &target.model.display_name,
            target_model: &target_model,
            model_id: &target.id,
        };
        let has_fallback = target_idx + 1 < attempt_models.len();
        let budget = crate::routing::effective_retries(
            &target.model,
            plan.group_retries(&model_entry.value),
            state.default_retries,
            has_fallback,
        );
        let attempt = Attempt {
            state,
            snapshot,
            request,
            model_name: &model_name,
            model: &target.model,
            model_id: &target.id,
            timeout: plan
                .timeouts(&target.model, &model_entry.value, state.default_timeouts)
                .request,
            request_id,
            client,
        };
        for attempt_idx in 0..=budget.attempts {
            if attempt_idx > 0 {
                let hint = last_err.as_ref().and_then(|e| match e {
                    ProxyError::Bridge(be) => crate::routing::retry_after_hint(be),
                    _ => None,
                });
                tokio::time::sleep(crate::routing::retry_backoff(attempt_idx as u32, hint)).await;
            }
            let (index, kind) = routing.begin_attempt(&state.runtime_status, attempt_target);
            // An over-budget target is skipped for the remaining ones, as
            // the generation endpoints do. Its rate limits do not apply.
            if let Err(e) = crate::quota::check_attempt_budget(
                state,
                snapshot,
                auth,
                plan.quota_parent(&model_entry),
                credential_surface,
                &target.model,
                client,
            ) {
                routing.record_admission_refusal(state, (index, kind), attempt_target, &pk_id, &e);
                last_err = Some(e);
                continue 'targets;
            }
            let attempt_started = Instant::now();
            match attempt.count().await {
                Ok(counted) => {
                    let Counted {
                        answer,
                        provider,
                        upstream_model,
                        provider_key_id,
                        local,
                        elapsed,
                    } = counted;
                    let upstream_elapsed = if local { Duration::ZERO } else { elapsed };
                    let mut response = request.answer(answer);
                    routing.record(
                        state,
                        crate::attempt::AttemptRecord {
                            index,
                            kind,
                            target_model: target_model.clone(),
                            target_model_id: target.id.clone(),
                            provider_key_id: provider_key_id.clone(),
                            status: response.status().as_u16(),
                            success: true,
                            error_class: String::new(),
                            error_message: String::new(),
                            latency_ms: if local {
                                0
                            } else {
                                crate::attempt::ms_since(attempt_started)
                            },
                            dispatched: !local,
                            request_error: false,
                        },
                    );
                    // Only when it parses: an empty value would hurt log
                    // correlation more than an absent header.
                    if let Ok(id) = HeaderValue::from_str(request_id) {
                        response
                            .headers_mut()
                            .insert(HeaderName::from_static("x-aisix-request-id"), id);
                    }
                    if state.expose_debug_headers {
                        crate::dispatch_plan::insert_debug_headers(
                            response.headers_mut(),
                            request_id,
                            is_routing_request.then_some(target.model.display_name.as_str()),
                            plan.semantic_route.as_deref(),
                        );
                    }
                    return Ok(Served {
                        response,
                        counted: ServedBy {
                            provider,
                            upstream_model,
                            provider_key_id,
                            local,
                            upstream_elapsed,
                        },
                        model_id: target.id.clone(),
                    });
                }
                Err(e) => {
                    let (error_class, error_message) = crate::attempt::attempt_error_from_proxy(&e);
                    routing.record(
                        state,
                        crate::attempt::AttemptRecord {
                            index,
                            kind,
                            target_model: target_model.clone(),
                            target_model_id: target.id.clone(),
                            provider_key_id: pk_id.clone(),
                            status: e.status().as_u16(),
                            success: false,
                            error_class,
                            error_message,
                            latency_ms: crate::attempt::ms_since(attempt_started),
                            dispatched: crate::attempt::attempt_reached_upstream(&e),
                            request_error: crate::attempt::is_request_error(&e),
                        },
                    );
                    let retryable = matches!(
                        &e,
                        ProxyError::Bridge(be) if crate::routing::is_retryable(be, retry_on_429, fallback_statuses)
                    );
                    let moves_on =
                        retryable || crate::routing::target_unusable(snapshot, &target.model, &e);
                    crate::routing::log_attempt_failure(
                        request_id,
                        &target.model.display_name,
                        attempt_idx + 1,
                        &e,
                        moves_on,
                        fallback_statuses,
                    );
                    // See `RetryBudget::covers`: a default budget skips
                    // same-target retries for timeouts; fail-over is
                    // unaffected (the outer loop still moves on).
                    let budget_covers = match &e {
                        ProxyError::Bridge(be) => budget.covers(be),
                        _ => true,
                    };
                    // A platform's token-counting API serves fewer models
                    // and regions than its generation routes, so a refusal
                    // there moves on to the group's next target rather than
                    // ending the request a target behind it could have
                    // answered.
                    let moves_on = moves_on
                        || (has_fallback
                            && matches!(&e, ProxyError::Bridge(_))
                            && attempt.platform_may_not_count());
                    last_err = Some(e);
                    if !moves_on {
                        return Err(last_err.unwrap_or(ProxyError::ProviderUnavailable));
                    }
                    if !retryable || !budget_covers {
                        break;
                    }
                }
            }
        }
    }
    Err(last_err.unwrap_or(ProxyError::ProviderUnavailable))
}

/// The terminal `UsageEvent` for a served count_tokens.
///
/// Token counters stay at zero, deliberately: the number the caller gets
/// back is a MEASUREMENT of a prompt, not tokens any upstream
/// consumed or billed. Copying it into `prompt_tokens` would put spend on
/// a request that cost nothing and double-count the prompt once the caller
/// goes on to issue the real call.
///
/// No `request_metrics::record_usage` call for the same reason — the
/// `aisix_llm_*_tokens_total` families count consumed tokens, and this
/// route consumes none. The request families already carry the call
/// (`request_metrics::record`, above), and `aisix_usage_events_emitted_total`
/// counts this event under `handler="count_tokens"`.
#[allow(clippy::too_many_arguments)]
fn emit_usage_event(
    state: &ProxyState,
    snap: &aisix_core::AisixSnapshot,
    pk: &crate::usage_attr::ResolvedPk<'_>,
    inbound_protocol: &'static str,
    request_id: &str,
    served: &Served,
    requested_model: &str,
    api_key_id: &str,
    status_code: u16,
    // Request-scoped: what the caller actually waited for, guardrails and
    // any lost attempts included.
    elapsed: Duration,
    client: &ClientContext,
    screening: &InputScreening,
    // The attempt that answered, which this event describes (#655).
    winner: Option<&crate::attempt::AttemptRecord>,
) {
    let mut event = aisix_obs::UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: served.model_id.clone(),
        api_key_id: api_key_id.to_string(),
        requested_model: requested_model.to_string(),
        upstream_latency_ms: crate::attempt::measured_ms(served.counted.upstream_elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        status_code,
        inbound_protocol: inbound_protocol.to_string(),
        applied_guardrails: screening.applied.clone(),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        redacted_entity_counts: screening.redactions.clone(),
        guardrail_monitor_hits: screening.monitor_hits.clone(),
        guardrail_enforced_hits: crate::usage_attr::enforced_hits(&screening.audit),
        guardrail_scores: crate::usage_attr::guardrail_scores(&screening.audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(&screening.audit),
        ..Default::default()
    };
    if let Some(w) = winner {
        event.attempt_index = w.index;
        event.attempt_kind = w.kind.to_string();
        event.attempt_model = w.target_model.clone();
    }
    crate::usage_attr::apply_pk_telemetry(&mut event, pk);
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    crate::usage_attr::report_findings(&mut event, true, &screening.audit);
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::COUNT_TOKENS,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        // Content capture (#700) is not wired for a counted request; a failed
        // one reports its body through `failure_row_content`.
        None,
        client.trace.as_ref(),
        /* terminal */ true,
        /* dispatched */ !served.counted.local,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    path: &'static str,
    model: &str,
    provider: &str,
    api_key_id: &str,
    status: u16,
    elapsed: Duration,
    request_id: &str,
    provider_request_id: Option<&str>,
    error: Option<&ProxyError>,
    routing: &crate::attempt::RoutingTelemetry,
) {
    let summary = routing.access_log_summary();
    let (error_kind, error) = match error {
        Some(e) => {
            let (kind, msg) = crate::attempt::access_log_error(e);
            (Some(kind), Some(msg))
        }
        None => (None, None),
    };
    let target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log(AccessLog {
        method: "POST",
        path,
        status,
        latency: elapsed,
        duration: elapsed,
        provider: Some(provider),
        model: Some(model),
        upstream_model: target.upstream_model(),
        provider_key_id: target.provider_key_id(),
        api_key_id: Some(api_key_id),
        prompt_tokens: None,
        completion_tokens: None,
        total_tokens: None,
        request_id,
        provider_request_id: provider_request_id.filter(|s| !s.is_empty()),
        served_by_model: summary.served_by_model,
        routing_attempt_count: summary.attempt_count,
        routing_fallback_count: summary.fallback_count,
        error_kind,
        error: error.as_deref(),
        mcp: None,
        cache: None,
        request_body_bytes: None,
        response_body_bytes: None,
    });
}

#[cfg(test)]
mod tests {
    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use tower::ServiceExt;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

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

    const PK_ID: &str = "11111111-1111-1111-1111-111111111111";

    fn anthropic_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"anthropic","model_name":"claude-haiku-4-5-20251001","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn anthropic_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"anthropic-up","api_key":"sk-ant-test","api_base":"{api_base}","provider":"anthropic","adapter":"anthropic"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk(api_base));
        snap
    }

    fn apikey_entry(allowed: &[&str]) -> ResourceEntry<ApiKey> {
        // SHA-256 of "sk-caller".
        let json = format!(
            r#"{{"key_hash":"8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891","allowed_models":{}}}"#,
            serde_json::to_string(&allowed).unwrap()
        );
        let k: ApiKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("k-1", k, 1)
    }

    fn build_app(snap: AisixSnapshot) -> axum::Router {
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache())
    }

    fn make_req(body: serde_json::Value) -> Request<axum::body::Body> {
        // Anthropic SDK auth shape: x-api-key + anthropic-version.
        Request::builder()
            .method("POST")
            .uri("/v1/messages/count_tokens")
            .header("x-api-key", "sk-caller")
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    /// Every ingress against a provider key of each vendor that counts, and
    /// against one the gateway counts for: the answer's shape, and the
    /// upstream path that was asked. The vendors' real host names resolve to
    /// the mock.
    #[tokio::test]
    async fn every_ingress_counts_where_the_provider_key_points() {
        let upstream = MockServer::builder().start().await;
        let port = upstream.address().port();
        for (suffix, answer) in [
            (
                "/responses/input_tokens",
                serde_json::json!({"object": "response.input_tokens", "input_tokens": 11}),
            ),
            (":countTokens", serde_json::json!({"totalTokens": 12})),
            (
                "/messages/count_tokens",
                serde_json::json!({"input_tokens": 13}),
            ),
        ] {
            Mock::given(method("POST"))
                .and(wiremock::matchers::path_regex(format!("{suffix}$")))
                .respond_with(ResponseTemplate::new(200).set_body_json(answer))
                .mount(&upstream)
                .await;
        }

        const RESPONSES: Option<(&str, u64)> = Some(("/v1/responses/input_tokens", 11));
        const STUDIO: Option<(&str, u64)> = Some(("/v1beta/models/up:countTokens", 12));
        const ANTHROPIC: Option<(&str, u64)> = Some(("/v1/messages/count_tokens", 13));
        const DEEPSEEK: Option<(&str, u64)> = Some(("/anthropic/v1/messages/count_tokens", 13));
        // provider, adapter, host and path of the base, who counts.
        for (provider, adapter, base, counted) in [
            ("openai", "openai", ("api.openai.com", "/v1"), RESPONSES),
            ("mistral", "openai", ("api.mistral.ai", "/v1"), RESPONSES),
            (
                "google",
                "openai",
                ("generativelanguage.googleapis.com", "/v1beta/openai"),
                STUDIO,
            ),
            (
                "google",
                "openai",
                ("generativelanguage.googleapis.com", "/v1alpha/openai"),
                Some(("/v1alpha/models/up:countTokens", 12)),
            ),
            ("deepseek", "openai", ("api.deepseek.com", "/v1"), DEEPSEEK),
            ("anthropic", "anthropic", ("127.0.0.1", ""), ANTHROPIC),
            ("openai", "openai", ("127.0.0.1", "/v1"), None),
        ] {
            let snap = AisixSnapshot::new();
            let key: aisix_core::ProviderKey = serde_json::from_value(serde_json::json!({
                "display_name": "up", "api_key": "sk-up", "provider": provider, "adapter": adapter,
                "api_base": format!("http://{}:{port}{}", base.0, base.1),
                "resolve_addresses": ["127.0.0.1"],
                "request": {"default_body_fields": {"service_tier": "flex"}},
            }))
            .unwrap();
            snap.provider_keys.insert(ResourceEntry::new(PK_ID, key, 1));
            let model: Model = serde_json::from_value(serde_json::json!({
                "display_name": "m", "provider": provider, "model_name": "up", "provider_key_id": PK_ID,
            }))
            .unwrap();
            snap.models.insert(ResourceEntry::new("m-1", model, 1));
            snap.apikeys.insert(apikey_entry(&["*"]));
            let hub = Arc::new(Hub::new());
            hub.register_family(
                aisix_core::Adapter::Openai,
                Arc::new(aisix_provider_openai::OpenAiBridge::new()),
            );
            hub.register_family(
                aisix_core::Adapter::Anthropic,
                Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
            );
            let app = crate::build_router(
                crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg()).without_cache(),
            );

            let ingresses = [
                (
                    "/v1/messages/count_tokens",
                    "input_tokens",
                    serde_json::json!({"model": "m", "system": "Be brief.", "messages": [{"role": "user", "content": "hello"}]}),
                ),
                (
                    "/v1/responses/input_tokens",
                    "input_tokens",
                    serde_json::json!({"model": "m", "instructions": "Be brief.", "input": "hello"}),
                ),
                (
                    "/v1beta/models/m:countTokens",
                    "totalTokens",
                    serde_json::json!({"generateContentRequest": {"contents": [{"parts": [{"text": "hello"}]}]}}),
                ),
            ];
            for (uri, field, body) in ingresses {
                // A key without a Chat Completions target has no Gemini ingress.
                let refused = adapter == "anthropic" && uri.ends_with(":countTokens");
                let before = upstream.received_requests().await.unwrap().len();
                let mut req = make_req(body);
                *req.uri_mut() = uri.parse().unwrap();
                let res = app.clone().oneshot(req).await.unwrap();
                let status = res.status();
                let bytes = to_bytes(res.into_body(), 1 << 20).await.unwrap();
                let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                let case = format!("{provider} {} {uri}: {v}", base.0);
                let sent = upstream
                    .received_requests()
                    .await
                    .unwrap()
                    .split_off(before);
                if refused {
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{case}");
                    assert!(sent.is_empty(), "{case}");
                    continue;
                }
                assert_eq!(status, StatusCode::OK, "{case}");
                let tokens = v[field].as_u64().unwrap_or_else(|| panic!("{case}"));
                match counted {
                    Some((path, count)) => {
                        assert_eq!(tokens, count, "{case}");
                        assert_eq!(sent.len(), 1, "{case}");
                        assert_eq!(sent[0].url.path(), path, "{case}");
                        // Except on a request forwarded in its own protocol,
                        // where the operator's fields are the upstream's.
                        if !(adapter == "anthropic" && uri == "/v1/messages/count_tokens") {
                            let body = String::from_utf8_lossy(&sent[0].body);
                            assert!(!body.contains("service_tier"), "{case}: {body}");
                        }
                    }
                    None => {
                        assert!(tokens > 0, "{case}");
                        assert!(sent.is_empty(), "{case}");
                    }
                }
            }
        }
    }

    /// AISIX-Cloud#1435: the served request leaves a row, and that row
    /// carries what the guardrail chain did to the body.
    ///
    /// The mask count is the part worth pinning. `/v1/messages` merges the
    /// post-block-check masking pass into the counts its event reports
    /// (#932), and this route screens the same body with the same chain —
    /// so a mask counted on one and not the other reads as the sibling
    /// route masking more of the same payload. It is also invisible from
    /// the audit side: the enforced hit carries its own copy, so a reader
    /// checking only that would see the mask recorded while the field
    /// cp-api persists stayed empty. The upstream answers
    /// `input_tokens: 42`, which must NOT become spend: it measures a
    /// prompt, it does not consume one.
    #[tokio::test]
    async fn a_served_request_emits_a_zero_token_row_carrying_the_mask_it_applied() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 42})),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-mask"));
        snap.apikeys.insert(apikey_entry(&["ct-mask"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{
                "name": "eda-mask",
                "kind": "pii",
                "hook_point": "input",
                "detectors": [],
                "custom_patterns": [
                    {"name": "eda_version", "regex": "version\\s*:\\s*(\\d+(?:\\.\\d+)+)", "action": "mask", "replacement": "***"}
                ]
            }"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-mask", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index)
                .with_usage_sink(UsageSink::new(tx)),
        );

        let res = app
            .oneshot(make_req(serde_json::json!({
                "model": "ct-mask",
                "messages": [{ "role": "user", "content": "version: 9.9.9" }],
            })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("count_tokens must emit a usage event")
            .expect("channel open");
        assert_eq!(event.status_code, 200);
        assert_eq!(event.inbound_protocol, "anthropic");
        assert_eq!(event.requested_model, "ct-mask");
        assert_eq!(event.prompt_tokens, 0);
        assert_eq!(event.completion_tokens, 0);
        assert_eq!(
            event.redacted_entity_counts.get("eda_version").copied(),
            Some(1),
            "the mask this route applied is missing from its own row: {event:?}",
        );
    }

    /// Same gate as `/v1/messages`: a body the scan parser rejects is
    /// refused only when a guardrail would have read it. An output-hook-only
    /// row resolves into the chain but never sees the request, so the body
    /// goes upstream. Fails on `a456ab71` with 422.
    #[tokio::test]
    async fn unparseable_body_with_an_output_only_guardrail_is_forwarded() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 7})),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-out"));
        snap.apikeys.insert(apikey_entry(&["ct-out"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"out-only","kind":"keyword","hook_point":"output","patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-out", row, 1));

        // The premise, asserted rather than assumed: the seeded row IS in
        // the chain this request resolves, and it is not an input-side
        // one. Without this the forwarding assertion below is the same
        // observation as the no-guardrail case, and would pass just as
        // well if the row had never been indexed at all.
        let probe =
            aisix_guardrails::LiveGuardrailIndex::new(SnapshotHandle::new(snap.clone()), None)
                .resolve(&aisix_guardrails::RequestContext {
                    passthrough_route_id: "",
                    model_id: "",
                    model_tags: None,
                    mcp_server_id: "",
                    api_key_id: "",
                    team_id: None,
                });
        assert!(!probe.is_empty(), "the seeded row must reach the chain");
        assert!(
            !aisix_guardrails::Guardrail::runs_on_input(&probe),
            "and it must be output-side only"
        );

        let hub = Arc::new(Hub::new());
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index),
        );

        // No `messages` key: the scan parser rejects it.
        let res = app
            .oneshot(make_req(serde_json::json!({ "model": "ct-out" })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(upstream.received_requests().await.unwrap().len(), 1);
    }

    /// `fail_open: true` opts the row out of the refusal — same grounds as
    /// `/v1/messages`. Fails on `8955d6ab` with 422.
    #[tokio::test]
    async fn unparseable_body_with_a_fail_open_guardrail_is_forwarded() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 7})),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-open"));
        snap.apikeys.insert(apikey_entry(&["ct-open"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"in-open","kind":"keyword","hook_point":"input","fail_open":true,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-open", row, 1));

        // Premise: the row IS in the chain and DOES read the request; it
        // simply must not refuse. Without this, a row that never arrived
        // would forward for an entirely different reason.
        let probe =
            aisix_guardrails::LiveGuardrailIndex::new(SnapshotHandle::new(snap.clone()), None)
                .resolve(&aisix_guardrails::RequestContext {
                    passthrough_route_id: "",
                    model_id: "",
                    model_tags: None,
                    mcp_server_id: "",
                    api_key_id: "",
                    team_id: None,
                });
        assert!(aisix_guardrails::Guardrail::runs_on_input(&probe));
        assert!(!aisix_guardrails::Guardrail::refuses_unevaluable_input(
            &probe
        ));

        let hub = Arc::new(Hub::new());
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index),
        );

        let res = app
            .oneshot(make_req(serde_json::json!({ "model": "ct-open" })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(upstream.received_requests().await.unwrap().len(), 1);
    }

    /// The forwarding above is a fail-open BYPASS, and an operator has to
    /// be able to find it: the request reached the provider with nothing
    /// screening it, and its usage row otherwise reads exactly like a
    /// screened one. The tag matches what the fail-CLOSED direction puts in
    /// its refusal envelope, so one unscannable body reads the same
    /// whichever way the chain is configured.
    #[tokio::test]
    async fn a_forwarded_unparseable_body_records_the_bypass_on_its_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 7})),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-open"));
        snap.apikeys.insert(apikey_entry(&["ct-open"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"in-open","kind":"keyword","hook_point":"input","fail_open":true,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-open", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index)
                .with_usage_sink(UsageSink::new(tx)),
        );

        // No `messages` — the scan parser rejects it, which is what makes
        // the body unscannable.
        let res = app
            .oneshot(make_req(serde_json::json!({ "model": "ct-open" })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("count_tokens must emit a usage event")
            .expect("channel open");
        assert_eq!(
            event.guardrail_bypassed_reason,
            crate::error::TAG_UNSCANNABLE_BODY,
            "{event:?}",
        );
    }

    /// The same body with an INPUT-hook row keeps the fail-closed refusal.
    #[tokio::test]
    async fn unparseable_body_with_an_input_guardrail_is_refused() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 7})),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-in"));
        snap.apikeys.insert(apikey_entry(&["ct-in"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"in-only","kind":"keyword","hook_point":"input","patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-in", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index),
        );

        let res = app
            .oneshot(make_req(serde_json::json!({ "model": "ct-in" })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body = axum::body::to_bytes(res.into_body(), 1 << 16)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains(crate::error::TAG_UNSCANNABLE_BODY),
            "{v}"
        );
    }

    #[tokio::test]
    async fn unauthenticated_returns_401_anthropic_envelope() {
        let snap = new_snap("http://unused");
        let app = build_app(snap);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages/count_tokens")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        // Anthropic-shape envelope: `{type:"error", error:{type,message}}`.
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "authentication_error");
    }

    #[tokio::test]
    async fn unknown_model_returns_404() {
        let snap = new_snap("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "no-such-model",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn forbidden_model_returns_403() {
        let snap = new_snap("http://unused");
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["other-model"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    /// Regression: a >1024-byte upstream error body whose 1024th byte
    /// falls mid-codepoint must not panic the handler — a raw
    /// `&message[..1024]` slice would. Reaching the assertions at all
    /// proves no panic; the upstream 5xx collapses to a gateway 5xx with
    /// the Anthropic-shape error envelope.
    #[tokio::test]
    async fn oversize_non_ascii_upstream_error_does_not_panic() {
        // 1023 ASCII bytes + a 3-byte '€' occupying bytes 1023..1026, so
        // byte index 1024 lands in the middle of a multibyte character.
        let big_body = format!("{}€", "a".repeat(1023));
        assert!(!big_body.is_char_boundary(1024), "test setup invariant");

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(ResponseTemplate::new(500).set_body_string(big_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();

        assert!(resp.status().is_server_error());
        let bytes = to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
    }

    /// #418 happy path: the route is registered, dispatches to the
    /// Anthropic upstream at `…/v1/messages/count_tokens`, rewrites the
    /// model field, sends the Anthropic auth headers, and returns the
    /// `{"input_tokens": <n>}` body verbatim.
    #[tokio::test]
    async fn happy_path_forwards_to_anthropic_count_tokens() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(header("x-api-key", "sk-ant-test"))
            .and(header("anthropic-version", "2023-06-01"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 17
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hello"}]
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["input_tokens"], 17);

        // The model field must be rewritten to the upstream id, and the
        // request must reach the count_tokens sub-route (not /v1/messages).
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].url.path(), "/v1/messages/count_tokens");
        let sent: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(sent["model"], "claude-haiku-4-5-20251001");
        assert_eq!(sent["messages"][0]["content"], "hello");
    }

    /// A `provider: "byo"` model whose ProviderKey carries
    /// `adapter: anthropic` fronts an Anthropic-protocol upstream, so
    /// count_tokens must serve it exactly like the catalog vendor.
    /// Gating on the vendor id rejected it with a 400 while its sibling
    /// `/v1/messages` happily served the same model.
    #[tokio::test]
    async fn byo_model_on_the_anthropic_adapter_is_served() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(header("x-api-key", "sk-byo"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 23
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        let pk_json = format!(
            r#"{{"display_name":"byo-anthropic","api_key":"sk-byo","api_base":"{}","provider":"byo","adapter":"anthropic"}}"#,
            upstream.uri()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        let model_json = format!(
            r#"{{"display_name":"byo-claude","provider":"byo","model_name":"claude-sonnet-4-5","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&model_json).unwrap();
        snap.models.insert(ResourceEntry::new("m-1", m, 1));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "byo-claude",
                "messages": [{"role": "user", "content": "hello"}]
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["input_tokens"], 23);
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received[0].url.path(), "/v1/messages/count_tokens");
    }

    // ─── PK request.* overrides must apply identically to /v1/messages ──
    //
    // count_tokens shares the same Anthropic ProviderKey as /v1/messages,
    // so the operator's `request.*` overrides must reach this sibling too.
    // The mocks strict-match the EXPECTED post-override shape — if an
    // override silently no-ops, the matcher rejects the request and
    // wiremock 404s, surfacing here as a non-200.

    fn anthropic_pk_with_overrides(
        api_base: &str,
        request_overrides: serde_json::Value,
    ) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = serde_json::json!({
            "display_name": "anthropic-up",
            "api_key": "sk-ant-test",
            "api_base": api_base,
            "provider": "anthropic",
            "adapter": "anthropic",
            "request": request_overrides,
        });
        let pk: aisix_core::ProviderKey = serde_json::from_value(json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    /// The concrete count_tokens case: an operator `default_headers`
    /// block injecting `anthropic-beta` must reach the upstream request.
    #[tokio::test]
    async fn applies_default_headers_anthropic_beta() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(header("anthropic-beta", "token-counting-2024-11-01"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 5
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "default_headers": {"anthropic-beta": "token-counting-2024-11-01"}
            }),
        ));
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "default_headers must inject anthropic-beta on count_tokens"
        );
    }

    /// `param_renames` must rewrite the body field on the outbound
    /// count_tokens request, exactly as on /v1/messages.
    #[tokio::test]
    async fn applies_param_renames() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(wiremock::matchers::body_partial_json(
                serde_json::json!({"renamed_field": "v"}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 5
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "param_renames": {"orig_field": "renamed_field"}
            }),
        ));
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}],
                "orig_field": "v"
            })))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "param_renames must rewrite orig_field → renamed_field on count_tokens"
        );
    }

    /// Operator `default_headers` must NOT be able to overwrite the
    /// gateway-owned `x-api-key` auth header (ai-gateway#337) — the
    /// reserved blacklist in `apply_request_headers` protects it.
    #[tokio::test]
    async fn default_headers_cannot_overwrite_x_api_key() {
        let upstream = MockServer::builder().start().await;
        // Mock only 200s when x-api-key is the PK secret, NOT the value
        // the operator tried to smuggle via default_headers.
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(header("x-api-key", "sk-ant-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 5
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "default_headers": {"x-api-key": "attacker-key"}
            }),
        ));
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "the PK secret x-api-key must survive an operator default_headers override attempt"
        );
    }
}
