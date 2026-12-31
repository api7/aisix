//! `POST /v1/embeddings` — OpenAI-compatible embeddings pass-through.
//!
//! Flow:
//! 1. [`AuthenticatedKey`] extractor — 401 if auth fails.
//! 2. Parse [`EmbeddingRequestBody`] from JSON.
//! 3. Resolve model name → `Model` in snapshot → 404 if absent.
//! 4. Check `allowed_models` → 403 if denied.
//! 5. Look up Bridge on Hub → 503 if not registered.
//! 6. Normalise `input` (single string → one-element vec).
//! 7. Call `bridge.embed(req, ctx)` → forward response as JSON.
//! 8. On completion: record metrics and emit access log.
//!
//! Errors follow the same OpenAI-style envelope as chat completions.
//! Providers that don't implement embeddings return a 501 with
//! `"type": "not_implemented"`.

use aisix_core::AppliedGuardrail;
use aisix_gateway::{
    BridgeCapability, BridgeError, ChatFormat, ChatMessage, EmbeddingObject, EmbeddingRequest,
    TokenInput,
};
use aisix_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use serde::de::{SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::{not_implemented_response, ProxyError};
use crate::json::Json;
use crate::state::ProxyState;

/// The request body accepted by `POST /v1/embeddings`.
///
/// `input` may be a single string **or** an array of strings; both are
/// handled by the `InputField` helper so callers don't need to know.
#[derive(Debug, Deserialize, serde::Serialize)]
pub struct EmbeddingRequestBody {
    pub model: String,
    pub input: InputField,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_types: Option<serde_json::Value>,
    /// Every other field the caller sent (`user`, …).
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// The client-facing request body as content capture records it: the text
/// `serde_json::to_string` of the [`EmbeddingRequestBody`] gave, written
/// from the shared request once the upstream has answered instead of
/// serialized up front and held across the upstream wait.
fn captured_embeddings_prompt(req: &EmbeddingRequest) -> String {
    #[derive(serde::Serialize)]
    #[serde(untagged)]
    enum Input<'a> {
        Single(&'a str),
        Multi(&'a [String]),
        Tokens(&'a TokenInput),
    }
    #[derive(serde::Serialize)]
    struct Body<'a> {
        model: &'a str,
        input: Input<'a>,
        encoding_format: &'a Option<String>,
        dimensions: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        input_type: &'a Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        embedding_types: &'a Option<serde_json::Value>,
        #[serde(flatten)]
        extra: &'a serde_json::Map<String, serde_json::Value>,
    }
    let input = match (&req.token_input, req.input.as_slice()) {
        (Some(tokens), _) => Input::Tokens(tokens),
        (None, [single]) if req.input_was_single => Input::Single(single),
        (None, all) => Input::Multi(all),
    };
    serde_json::to_string(&Body {
        model: &req.model,
        input,
        encoding_format: &req.encoding_format,
        dimensions: req.dimensions,
        input_type: &req.input_type,
        embedding_types: &req.embedding_types,
        extra: &req.extra,
    })
    .unwrap_or_default()
}

/// The token ids in a token-id `input`, nested arrays included.
fn token_id_count(tokens: &TokenInput) -> u32 {
    let count = match tokens {
        TokenInput::One(ids) => ids.len(),
        TokenInput::Many(inputs) => inputs.iter().map(Vec::len).sum(),
    };
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// Deserialises every form of the OpenAI embeddings `input` field: a
/// string, an array of strings, an array of token ids, or an array of
/// token-id arrays.
///
/// Read straight into the form its first element says it has: an array can
/// hold very many short items, which `untagged` would buffer whole first.
#[derive(Debug, serde::Serialize)]
#[serde(untagged)]
pub enum InputField {
    Single(String),
    Multi(Vec<String>),
    Tokens(TokenInput),
}

impl<'de> Deserialize<'de> for InputField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(InputVisitor)
    }
}

struct InputVisitor;

impl<'de> Visitor<'de> for InputVisitor {
    type Value = InputField;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a string, an array of strings, or an array of token ids or of arrays of them")
    }

    fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<InputField, E> {
        Ok(InputField::Single(text.to_owned()))
    }

    fn visit_string<E: serde::de::Error>(self, text: String) -> Result<InputField, E> {
        Ok(InputField::Single(text))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<InputField, A::Error> {
        Ok(match seq.next_element::<FirstItem>()? {
            None => InputField::Multi(Vec::new()),
            Some(FirstItem::Text(text)) => InputField::Multi(items_after(text, seq)?),
            Some(FirstItem::Id(id)) => InputField::Tokens(TokenInput::One(items_after(id, seq)?)),
            Some(FirstItem::Ids(ids)) => {
                InputField::Tokens(TokenInput::Many(items_after(ids, seq)?))
            }
        })
    }
}

/// The first item of an array `input`, which says what the others are.
#[derive(Deserialize)]
#[serde(untagged)]
enum FirstItem {
    Text(String),
    Id(u64),
    Ids(Vec<u64>),
}

fn items_after<'de, T: Deserialize<'de>, A: SeqAccess<'de>>(
    first: T,
    mut seq: A,
) -> Result<Vec<T>, A::Error> {
    let mut items = vec![first];
    while let Some(item) = seq.next_element()? {
        items.push(item);
    }
    Ok(items)
}

impl InputField {
    /// The text inputs, and the token ids as the caller sent them: one of the
    /// two is empty.
    fn into_parts(self) -> (Vec<String>, Option<TokenInput>) {
        match self {
            InputField::Single(s) => (vec![s], None),
            InputField::Multi(v) => (v, None),
            InputField::Tokens(tokens) => (Vec::new(), Some(tokens)),
        }
    }
}

/// Build a [`ChatFormat`] of user messages from the embeddings `input` so
/// the input guardrail chain can scan it (#719). Each non-empty string
/// becomes one user message; the synthesized request is never sent
/// upstream (the original `input` shape is forwarded verbatim).
fn embeddings_input_to_chat(model: &str, input: &InputField) -> ChatFormat {
    let messages = match input {
        InputField::Single(s) if !s.is_empty() => vec![ChatMessage::user(s.clone())],
        InputField::Single(_) => Vec::new(),
        InputField::Multi(v) => v
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| ChatMessage::user(s.clone()))
            .collect(),
        // Token ids carry no text to scan.
        InputField::Tokens(_) => Vec::new(),
    };
    ChatFormat::new(model, messages)
}

/// Rewrite the input's texts through the chain's mask rules (#932).
fn mask_input(
    chain: &dyn aisix_guardrails::Guardrail,
    input: &mut InputField,
) -> crate::redact::RedactionCounts {
    let mut redactions = crate::redact::RedactionCounts::new();
    let texts = match input {
        InputField::Single(s) => std::slice::from_mut(s),
        InputField::Multi(items) => items.as_mut_slice(),
        InputField::Tokens(_) => return redactions,
    };
    if !chain.redacts_input() {
        return redactions;
    }
    for s in texts.iter_mut().filter(|s| !s.is_empty()) {
        if let Some(r) = chain.redact_input_text(s) {
            *s = r.text;
            crate::redact::merge_counts(&mut redactions, r.counts);
        }
    }
    redactions
}

pub async fn embeddings(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Issue #401 (follow-up to #324): catch the JSON-extractor
    // rejection here so we can map it to OpenAI's documented 400
    // invalid_request_error wire shape. Axum's `Json<T>` extractor
    // returns 422 on JsonDataError (valid-JSON-but-missing-required-
    // field, e.g. no `model` / no `input`), which diverges from
    // OpenAI — every SDK that branches on 400 vs 422 sees different
    // semantics here than it does talking to api.openai.com. Same
    // discriminate-then-map pattern chat.rs uses for #324.
    body: Result<Json<EmbeddingRequestBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();
    let body = match body {
        Ok(Json(b)) => b,
        // Classification stays in the shared helper so this route can't
        // drift from its siblings on the 413-vs-400 rules; `reject` gives
        // the refusal the same access log + metrics a served request gets.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/embeddings",
                &request_id,
                Some(&api_key_id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let model_name = body.model.clone();
    crate::span_facts::note_request(
        &client,
        Some(aisix_obs::GenAiRequestParams {
            encoding_formats: aisix_obs::genai::span_strings(body.encoding_format.as_deref()),
            embedding_dimensions: body.dimensions.map(i64::from),
            ..Default::default()
        }),
    );
    // One snapshot for the whole request (#941): dispatch, the terminal
    // metric emit and the usage event all read this handle instead of
    // loading their own. The request's view of config is therefore frozen
    // at entry — see the module note on `ProxyState::snapshot`.
    let snapshot = state.load_dispatch_snapshot();

    // Cloned off the resolved chain inside `dispatch` so BOTH terminal
    // branches below can stamp the request's enforced guardrail hits — the
    // failure branch most of all, since a guardrail block arrives here as
    // an error (AISIX-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch(
        &state,
        &snapshot,
        &auth,
        body,
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let elapsed = started.elapsed();
            // The actual response status, not a hardcoded 200: the 501
            // NotImplemented branch also returns `Ok(success)`, and calling
            // it a 200 both mislabels the access log and books it as
            // `outcome="success"` on the request metrics. Same fix #426 made
            // for completions / responses / rerank.
            let status = success.response.status().as_u16();
            emit_access_log(
                &model_name,
                &success.provider,
                &api_key_id,
                status,
                elapsed,
                &request_id,
                &routing,
                None,
            );
            // One ProviderKey lookup for the metric emit + the usage event
            // below (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                "/v1/embeddings",
                crate::request_metrics::Caller::new(&auth),
                crate::request_metrics::Upstream {
                    provider: &success.provider,
                    model: &model_name,
                    upstream_model: &success.upstream_model,
                    pk: pk.labels(),
                    is_fallback: routing.fallback_count() > 0,
                    ..Default::default()
                },
                status,
                crate::attempt::answered_error_source(false, &routing),
                elapsed,
            );
            // One zero-token event per attempt that failed first (#655).
            // The route's own 501 is the terminal event below.
            let superseded = crate::usage_attr::split_route_refusal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::EMBEDDINGS,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &success.applied_guardrails,
                superseded,
                false,
                false,
                &audit,
            );
            // Issue #226: emit UsageEvent so cp-api's budget ledger
            // and customer-facing /logs analytics see embeddings
            // spend. Pre-#226 the embedding handler dropped the
            // event entirely, so any /v1/embeddings traffic was
            // invisible to budget enforcement and billing
            // reconciliation. The route's own 501, which made no upstream
            // call, records zero tokens.
            {
                emit_usage_event(
                    &state,
                    &snapshot,
                    &pk,
                    &request_id,
                    &success.model_id,
                    &model_name,
                    &api_key_id,
                    &success.provider,
                    &success.upstream_model,
                    &success.applied_guardrails,
                    status,
                    elapsed,
                    success.prompt_tokens,
                    success.usage_estimated,
                    success.upstream_total_tokens,
                    &client,
                    success.redactions.clone(),
                    success.monitor_hits.clone(),
                    success.captured_content.as_ref(),
                    &audit,
                    success.upstream_called,
                    routing.attempts.last(),
                );
            }
            success.response
        }
        Err(err) => {
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                &model_name,
                last_target.provider(),
                &api_key_id,
                status,
                elapsed,
                &request_id,
                &routing,
                Some(&err),
            );
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            // AISIX-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/embeddings",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs with a
            // zero-token event (status + error class), instead of dropping it.
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            crate::usage_attr::note_client_error(&snapshot, &err);
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::EMBEDDINGS,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &crate::usage_attr::applied_guardrails(&audit),
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                &audit,
            );
            // A failure no attempt answers for — pre-dispatch, or after the
            // winner — is one zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::EMBEDDINGS,
                    "openai",
                    &request_id,
                    &model_name,
                    &api_key_id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    err.is_guardrail_block(),
                    &client,
                    crate::usage_attr::applied_guardrails(&audit),
                    crate::usage_attr::enforced_hits(&audit),
                    crate::usage_attr::monitor_hits(&audit),
                    crate::usage_attr::guardrail_scores(&audit),
                    crate::usage_attr::bypass_reason(&audit),
                );
            }
            err.into_response()
        }
    }
}

/// Per-request payload from a successful dispatch — carries
/// everything the handler needs to emit access-log + UsageEvent +
/// the actual HTTP response. Pre-#226 the dispatch only returned
/// the response + provider label; expanding to a struct surfaces
/// the model_id + prompt_tokens the UsageEvent emission needs
/// without threading two more positional args through the handler.
struct EmbedDispatchSuccess {
    response: Response,
    provider: String,
    model_id: String,
    /// Resolved ProviderKey UUID — feeds the per-PK telemetry attribution
    /// tags on the emitted UsageEvent (AISIX-Cloud#867 parity).
    provider_key_id: String,
    /// Provider-side model name, for the `upstream_model` metric label
    /// (AISIX-Cloud#1234 parity with chat / messages / responses).
    upstream_model: String,
    /// The `{kind, hook}` set of guardrails that governed this request (#379
    /// parity) — surfaced on the emitted UsageEvent.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// Per-detector PII mask counts (#932) applied to the input.
    redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations (AISIX-Cloud#562).
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// Captured request/response content for content-capturing exporters
    /// (#700, LiteLLM parity: the full response JSON — vectors included —
    /// truncated at the capture cap). `Some` only when an exporter opted
    /// into `content_mode = full`.
    captured_content: Option<CapturedContent>,
    prompt_tokens: u32,
    /// True when `prompt_tokens` came from the local estimator because
    /// the upstream reported no usage (AISIX-Cloud#1074).
    usage_estimated: bool,
    /// The upstream's own `usage.total_tokens`; 0 when it reported none.
    upstream_total_tokens: u32,
    /// `true` when the dispatch produced a real 200 from the upstream
    /// (we have authoritative usage data to attribute). `false` for the
    /// 501-NotImplemented branch where no upstream call was made.
    ///
    /// Explicitly distinguished from `prompt_tokens == 0` so a future
    /// provider that legitimately reports zero tokens on a 200 (empty
    /// input, special billing convention) still gets emitted — the
    /// "no upstream call" channel must not piggyback on a numeric
    /// sentinel that real responses could also produce.
    upstream_called: bool,
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    mut body: EmbeddingRequestBody,
    request_id: &str,
    client_ctx: &ClientContext,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
    routing_out: &mut crate::attempt::RoutingTelemetry,
) -> Result<EmbedDispatchSuccess, ProxyError> {
    crate::usage_attr::note_failure_request(snapshot, || {
        serde_json::to_string(&body).unwrap_or_default()
    });
    let model_entry = crate::model_resolve::resolve_model(snapshot, &body.model)
        .ok_or_else(|| ProxyError::ModelNotFound(body.model.clone()))?;

    if !auth.key().can_access(snapshot, &body.model) {
        return Err(ProxyError::ModelForbidden(body.model.clone()));
    }

    // Client-IP allowlist gate (#557): reject before guardrails / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;

    // #719: /v1/embeddings must run input guardrails. Before this the
    // handler explicitly bypassed all guardrails, so a content block
    // enforced on /v1/chat/completions was bypassable by sending the same
    // text to /v1/embeddings. The embeddings `input` (a string or array of
    // strings) carries scannable user content; translate it into the
    // internal ChatFormat and run the resolved input guardrail chain. A
    // Block short-circuits before the upstream call. (Embeddings responses
    // are vectors, not text, so there is no output hook to run.)
    //
    // #542: run this BEFORE the rate-limit reservation so a content-policy
    // block doesn't burn an RPM slot (matching /v1/chat/completions).
    let guardrail_ctx = aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        model_tags: Some(&model_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.resolve_guardrails(&guardrail_ctx);
    // Record which guardrails govern this request (#379 parity) so the emitted
    // UsageEvent surfaces them in Logs, like chat / messages. Empty when no
    // guardrail is attached.
    let applied_guardrails = resolved_chain.applied().to_vec();
    // Same line, same reason: fill the caller's out-param so the failure
    // path — the one a Block takes — can surface the enforced hits too.
    *audit_out = resolved_chain.audit_log();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    let mut redactions = crate::redact::RedactionCounts::new();
    if aisix_guardrails::Guardrail::runs_on_input(&resolved_chain) {
        // A mask rewrites the input in place, so the masked text is what gets
        // embedded and the matched values never reach the provider (#932).
        let verdict = crate::redact::screen_request_body(
            &resolved_chain,
            &body.model,
            &mut body.input,
            &mut redactions,
            &mut monitor_hits,
            |input| embeddings_input_to_chat(&body.model, input),
            mask_input,
        )
        .await;
        if let aisix_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            // Per #153 keep the matched-pattern detail in ops logs only; the
            // wire envelope names only the guardrail that fired (#519 B.4b).
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %body.model,
                reason = %reason,
                "guardrail blocked /v1/embeddings request",
            );
            // A blocked request exports what the success path would have sent.
            if crate::usage_attr::content_cap(snapshot).is_some() {
                mask_input(&resolved_chain.without_audit(), &mut body.input);
                crate::usage_attr::note_failure_request(snapshot, || {
                    serde_json::to_string(&body).unwrap_or_default()
                });
            }
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            ));
        }
    }

    // Also when nothing was counted: a service may rewrite a text without
    // naming what it found.
    crate::usage_attr::note_failure_request(snapshot, || {
        serde_json::to_string(&body).unwrap_or_default()
    });

    // Content capture (#700): the client-facing request body
    // (post-#932-redaction) is the prompt; the full response JSON — vectors
    // included, matching LiteLLM's logging payload — is the response, both
    // truncated at the largest cap an enabled exporter wants.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .rows()
            .iter()
            .map(|e| &e.value),
    );
    // The name the caller addressed, kept before `body` is consumed below —
    // the response echoes it rather than the id the provider reports (the
    // `model_echo` contract).
    let client_facing_model = body.model.clone();
    let model_rl =
        crate::quota::ModelRateLimit::from_model(&body.model, &model_entry.id, &model_entry.value);
    let mut reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // Preserve the caller's original `input` shape per #162 /
    // `docs/api-proxy.md` §4.4 "both pass through". The bridge will
    // use this flag to serialise the upstream wire body as either a
    // single string or an array — without it, the gateway always
    // forwarded `["text"]` even when the caller sent `"text"`,
    // which contradicts the docs and confuses operator-side packet
    // captures during billing reconciliation / debugging.
    let input_was_single = matches!(body.input, InputField::Single(_));
    // Shared by every attempt, never copied per target: `input` can be the
    // bulk of a large request, and a copy per attempt is held for the
    // whole upstream wait. Bridges take the upstream id from the target's
    // context, like chat.
    let (input, token_input) = body.input.into_parts();
    let req = EmbeddingRequest {
        model: client_facing_model.clone(),
        token_input,
        input,
        input_was_single,
        encoding_format: body.encoding_format,
        dimensions: body.dimensions,
        input_type: body.input_type,
        embedding_types: body.embedding_types,
        extra: body.extra,
        reject_truncation: false,
    };

    // A Model Group walks its targets (AISIX-Cloud#1111); every per-target
    // input — provider, key, bridge, upstream id, deadline — comes from the
    // target.
    *routing_out = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client_ctx.trace.clone());
    let dispatched = crate::routing::dispatch_with_failover(
        state,
        snapshot,
        auth,
        &mut reservation,
        client_ctx,
        crate::dispatch::CredentialSurface::Embeddings,
        &client_facing_model,
        &model_entry,
        routing_out,
        |_| true,
        |(answered, ..): &(Result<_, BridgeError>, String, String)| {
            answered.as_ref().err().map(ToString::to_string)
        },
        |target, timeouts| {
            let req = &req;
            async move {
                let provider =
                    crate::dispatch::require_provider(&target.model)?.to_ascii_lowercase();
                let pk_entry = crate::dispatch::resolve_provider_key(snapshot, &target.model)?;
                let bridge = crate::dispatch::resolve_bridge(&state.hub, &pk_entry.value)
                    .ok_or(ProxyError::ProviderUnavailable)?;
                crate::dispatch::require_upstream_model(&target.model)?;
                // #554: apply the configured request `timeout` as the upstream deadline.
                let mut ctx = crate::dispatch::bridge_ctx(
                    request_id,
                    &target.id,
                    Arc::new(target.model.clone()),
                    &pk_entry.id,
                    Arc::new(pk_entry.value.clone()),
                    Some(client_ctx),
                );
                if let Some(d) = timeouts.request {
                    ctx = ctx.with_deadline(d);
                }
                // #701: per-attempt cooldown accounting — see completions.rs.
                let answered = match bridge.embed(req, &ctx).await {
                    Ok(v) => Ok(v),
                    Err(e @ BridgeError::UnsupportedCapability(BridgeCapability::Embeddings)) => {
                        Err(e)
                    }
                    Err(e) => {
                        return Err(ProxyError::Bridge(crate::cooldown::note_failure(
                            &state.runtime_status,
                            &target.id,
                            target.model.cooldown.as_ref(),
                            e,
                        )))
                    }
                };
                Ok((answered, provider, pk_entry.id.to_string()))
            }
        },
    )
    .await;
    let crate::routing::Dispatched {
        value: (answered, provider, pk_id),
        target,
        member_reservation,
        ..
    } = match dispatched {
        Ok(d) => d,
        Err(e) => {
            reservation
                .commit_tokens(aisix_ratelimit::TokenCharge::NONE)
                .await;
            return Err(e);
        }
    };
    // Fold the target's model-layer reservation in (AISIX-Cloud#1087) so
    // one commit bills the member's TPM/TPD too.
    let mut reservation = reservation;
    if let Some(member) = member_reservation {
        reservation.merge(member);
    }
    let model = &target.model;

    match answered {
        Ok(mut embed_resp) => {
            // The provider bridge fills `model` from the upstream's own
            // document (or echoes the upstream id it was sent); the client
            // asked for an alias and gets the alias back.
            embed_resp.model = client_facing_model;
            // Vertex AI and Titan return floats whatever was asked, and so do
            // some compatible servers. A client library that asked for base64
            // decodes the array as if it were, into a wrong vector.
            if req.wants_base64() {
                embed_resp.data = embed_resp
                    .data
                    .into_iter()
                    .map(|object| EmbeddingObject {
                        embedding: object.embedding.into_base64(),
                        ..object
                    })
                    .collect();
            }
            // #701: clear any cooldown/unhealthy mark now the upstream
            // answered — same recovery signal as rerank/audio/chat.
            state.health.record_success(&model.display_name);
            state.runtime_status.mark_healthy(&target.id);
            // Token accounting (#226 / AISIX-Cloud#1074). Embeddings are
            // input-only, so `prompt_tokens == total_tokens` on the OpenAI
            // shape. Providers that report only `total_tokens` (e.g. some
            // rerank/embed backends) get prompt from total — upstream-
            // authoritative, not an estimate. A reported count stands, `0`
            // included; only when the upstream reports neither does the
            // local estimator count the request `input`, and the client is
            // told that estimate, as the usage record carries it.
            let (prompt_tokens, usage_estimated) =
                if let Some(reported) = reported_prompt_tokens(&embed_resp.usage) {
                    (reported, false)
                } else {
                    let estimated = estimate_prompt_tokens(
                        req.token_input.as_ref(),
                        &req.input,
                        model.upstream_model().unwrap_or("unknown"),
                        || {
                            crate::token_estimate::RateCommit::new(
                                &state.limiter,
                                [Some(&reservation)],
                                estimated_committed_tokens,
                            )
                        },
                        None,
                    )
                    .await;
                    (estimated, estimated > 0)
                };
            if usage_estimated {
                embed_resp.usage.prompt_tokens = prompt_tokens;
                embed_resp.usage.total_tokens = prompt_tokens;
            }
            // Commit the reservation — release the concurrency permit
            // and finalise RPM. Embeddings do report prompt_tokens via
            // EmbeddingResponse.usage; thread it through so TPM works
            // here even though other handlers commit 0. The estimation
            // fallback above keeps this accurate for upstreams that
            // report no usage.
            reservation
                .commit_tokens(aisix_ratelimit::TokenCharge::new(
                    u64::from((embed_resp.usage.total_tokens).max(prompt_tokens)),
                    usage_estimated,
                ))
                .await;
            let provider_label = provider.clone();
            let upstream_total_tokens = embed_resp.usage.upstream_total_tokens;
            // Content capture (#700): the full response JSON, vectors
            // included (LiteLLM parity), read off the body the client gets;
            // CapturedContent::new truncates to the cap.
            let body = serde_json::to_string(&embed_resp).unwrap_or_default();
            drop(embed_resp);
            let captured_content = content_cap.map(|cap| {
                CapturedContent::new(&captured_embeddings_prompt(&req), &body, cap as usize)
            });
            let json = axum::http::HeaderValue::from_static("application/json");
            Ok(EmbedDispatchSuccess {
                response: ([(axum::http::header::CONTENT_TYPE, json)], body).into_response(),
                provider: provider_label,
                model_id: target.id.clone(),
                provider_key_id: pk_id.clone(),
                upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
                applied_guardrails: applied_guardrails.clone(),
                redactions: redactions.clone(),
                monitor_hits: monitor_hits.clone(),
                prompt_tokens,
                usage_estimated,
                upstream_total_tokens,
                upstream_called: true,
                captured_content,
            })
        }
        // `Err` carries only the unsupported-capability refusal — every
        // other failure left through the dispatch.
        Err(e) => {
            // Provider doesn't implement embed → 501 Not Implemented.
            // Drop the reservation without committing — the request
            // didn't hit the upstream. The handler emits no usage unless a
            // guardrail decision was already recorded before this branch.
            reservation
                .commit_tokens(aisix_ratelimit::TokenCharge::NONE)
                .await;
            Ok(EmbedDispatchSuccess {
                response: not_implemented_response(e.to_string()),
                provider,
                model_id: target.id.clone(),
                provider_key_id: pk_id.clone(),
                upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
                applied_guardrails: applied_guardrails.clone(),
                redactions: redactions.clone(),
                monitor_hits: monitor_hits.clone(),
                prompt_tokens: 0,
                usage_estimated: false,
                upstream_total_tokens: 0,
                captured_content: None,
                // No upstream call happened. The handler normally skips the
                // event, except when guardrail attribution must survive.
                // Distinguished from
                // `prompt_tokens == 0` so a 200 that legitimately
                // reports zero tokens still emits.
                upstream_called: false,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    model: &str,
    provider: &str,
    api_key_id: &str,
    status: u16,
    latency: Duration,
    request_id: &str,
    routing: &crate::attempt::RoutingTelemetry,
    error: Option<&ProxyError>,
) {
    let (error_kind, error) = match error {
        Some(e) => {
            let (kind, msg) = crate::attempt::access_log_error(e);
            (Some(kind), Some(msg))
        }
        None => (None, None),
    };
    let now_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let _ = now_ts; // only used for context; access log uses elapsed
    let target = crate::attribution::AccessLogTarget::current();
    let summary = routing.access_log_summary();
    crate::attribution::emit_access_log(AccessLog {
        method: "POST",
        path: "/v1/embeddings",
        status,
        latency,
        duration: latency,
        provider: Some(provider),
        model: Some(model),
        upstream_model: target.upstream_model(),
        provider_key_id: target.provider_key_id(),
        api_key_id: Some(api_key_id),
        prompt_tokens: None,
        completion_tokens: None,
        total_tokens: None,
        request_id,
        // No provider response id: the OpenAI embeddings response shape
        // carries none (AISIX-Cloud#1289).
        provider_request_id: None,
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

/// The prompt count an embeddings `usage` block reports: `prompt_tokens`, or
/// `total_tokens` from a provider that reports only that (embeddings are
/// input-only). `None` when it reports neither.
pub(crate) fn reported_prompt_tokens(usage: &aisix_gateway::EmbeddingUsage) -> Option<u32> {
    if usage.prompt_reported || usage.prompt_tokens > 0 {
        Some(usage.prompt_tokens)
    } else if usage.total_reported || usage.total_tokens > 0 {
        Some(usage.total_tokens)
    } else {
        None
    }
}

/// What a call whose prompt was estimated commits: the estimate stands in
/// for a usage the upstream reported none of, so it is the prompt alone.
fn estimated_committed_tokens(usage: &aisix_gateway::UsageStats) -> u64 {
    u64::from(usage.prompt_tokens)
}

/// Token-estimation fallback (AISIX-Cloud#1074): count the request `input`
/// of a call whose upstream reported neither count.
async fn estimate_prompt_tokens(
    token_input: Option<&TokenInput>,
    input: &[String],
    upstream_model: &str,
    rate: impl FnOnce() -> Option<crate::token_estimate::RateCommit>,
    attempt_started: Option<Instant>,
) -> u32 {
    if let Some(tokens) = token_input {
        return token_id_count(tokens);
    }
    // Counted off the request worker unless the input is small.
    let upstream_model = upstream_model.to_owned();
    let input = input.to_vec();
    // The JSON-length rule of the prompt probe: each input with its quotes
    // and a separator, so the number of inputs is inside the bound too.
    let input_bytes = input
        .iter()
        .fold(0usize, |n, s| n.saturating_add(s.len()).saturating_add(3));
    let answered_after_ms = attempt_started.map(|t| crate::attempt::measured_ms(t.elapsed()));
    crate::token_estimate::run_recorded_on_cancel(
        input_bytes,
        move || {
            crate::token_estimate::count_texts(&upstream_model, input.iter().map(String::as_str))
        },
        move |prompt_tokens| crate::token_estimate::CancelledUsage {
            usage: aisix_gateway::UsageStats::new(prompt_tokens, 0),
            usage_estimated: prompt_tokens > 0,
            estimated_counts: aisix_obs::EstimatedCounts {
                prompt: prompt_tokens > 0,
                completion: false,
            },
            answered_after_ms,
        },
        rate,
    )
    .await
}

/// This endpoint's record of an answer a passthrough route relays. `call` is
/// `None` where a missing count must stay missing.
pub(crate) async fn read_relayed_answer(
    answer: &serde_json::Value,
    call: Option<crate::token_estimate::RelayedCall<'_>>,
) -> crate::token_estimate::AnswerRecord {
    use serde::Deserialize as _;
    let wire = answer
        .get("usage")
        .and_then(|u| aisix_provider_openai::wire::OpenAiEmbedUsage::deserialize(u).ok());
    let usage = aisix_provider_openai::wire::embed_usage_into(wire);
    if let Some(prompt) = reported_prompt_tokens(&usage) {
        return crate::token_estimate::AnswerRecord {
            charged_tokens: u64::from(usage.total_tokens.max(prompt)),
            usage: aisix_gateway::UsageStats {
                upstream_total_tokens: usage.upstream_total_tokens,
                reported: aisix_gateway::ReportedCounts {
                    prompt: true,
                    completion: false,
                },
                ..aisix_gateway::UsageStats::new(prompt, 0)
            },
            ..Default::default()
        };
    }
    let input = call.and_then(|call| {
        let body = crate::util::outbound_value(call.request);
        Some((call, InputField::deserialize(body.get("input")?).ok()?))
    });
    let Some((call, input)) = input else {
        return Default::default();
    };
    let (input, token_input) = input.into_parts();
    let prompt = estimate_prompt_tokens(
        token_input.as_ref(),
        &input,
        call.model,
        || call.rate(estimated_committed_tokens),
        Some(call.attempt_started),
    )
    .await;
    let usage = aisix_gateway::UsageStats::new(prompt, 0);
    crate::token_estimate::AnswerRecord {
        charged_tokens: estimated_committed_tokens(&usage),
        usage,
        usage_estimated: prompt > 0,
        estimated_counts: aisix_obs::EstimatedCounts {
            prompt: prompt > 0,
            completion: false,
        },
        ..Default::default()
    }
}

/// Push one `UsageEvent` onto cp-api's telemetry sink **and** fan it
/// out to every per-env OTLP/HTTP exporter in the live snapshot.
/// Non-blocking on both legs: the CP sink drops on full queue, the
/// OTLP fan-out detaches a tokio task per exporter. Mirrors the
/// shape of chat.rs::emit_usage_event for the fields that matter
/// to /v1/embeddings:
///
///   - `completion_tokens = 0` — embeddings have no completion side.
///   - `inbound_protocol = "openai"` — match chat.rs convention.
///   - No cache / streaming / reasoning / finish_reason metadata —
///     none of these concepts apply to the embeddings endpoint;
///     cp-api reads these UsageEvent fields with `omitempty`-equivalent
///     defaults so leaving them zero is the same as omitting.
///
/// Issue #226. /v1/embeddings is the first non-chat handler to gain
/// emission; follow-ups for completions / responses / rerank /
/// audio / images each get their own PR with the same shape.
#[allow(clippy::too_many_arguments)]
fn emit_usage_event(
    state: &ProxyState,
    // The request's snapshot + its one ProviderKey observation, resolved
    // by the handler (#941) — this emitter used to load and look up both
    // itself, on top of the metric emit that had already done the same.
    snap: &aisix_core::AisixSnapshot,
    pk: &crate::usage_attr::ResolvedPk<'_>,
    request_id: &str,
    model_id: &str,
    requested_model: &str,
    api_key_id: &str,
    // Metric labels the UsageEvent has no field for (AISIX-Cloud#1234
    // follow-up): the wire struct is the CP contract, so they ride
    // alongside rather than in it.
    provider: &str,
    upstream_model: &str,
    applied_guardrails: &[AppliedGuardrail],
    status_code: u16,
    elapsed: Duration,
    prompt_tokens: u32,
    usage_estimated: bool,
    upstream_total_tokens: u32,
    client: &ClientContext,
    // Per-detector PII mask counts (#932) applied to the input.
    redacted_entity_counts: crate::redact::RedactionCounts,
    // Monitor-mode guardrail observations (AISIX-Cloud#562).
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    // Captured request/response content (#700). Forwarded only to `fan_out`,
    // never to the CP sink.
    content: Option<&CapturedContent>,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330).
    audit: &crate::usage_attr::GuardrailAudit,
    dispatched: bool,
    // The attempt that answered (#655); `None` when none was dispatched.
    winner: Option<&crate::attempt::AttemptRecord>,
) {
    // Only populate fields meaningful to /v1/embeddings; rely on
    // UsageEvent's `#[derive(Default)]` for everything else. Wire-level
    // empty / zero / false maps to NULL on cp-api via skip_serializing_if,
    // identical to the legacy "field absent" semantics older DP images
    // emitted. Specifically left at Default:
    //   - completion_tokens / cached_prompt_tokens / reasoning_tokens /
    //     cache_creation_tokens / cache_read_tokens — embeddings have
    //     no completion side and no cache token concepts
    //   - provider_request_id / provider_model_version / finish_reason
    //     — not exposed by the OpenAI embeddings response shape
    //   - guardrail_blocked — a blocked input short-circuits before this
    //     emit (success-only path), so it is never set here
    //   - cache_status / cache_hit_saved_* — no caching on embeddings
    //   - ttft_ms — embeddings are not streamed
    //   - served_by_model / routing_* — embeddings don't run routing
    //
    // The per-PK attribution tags (provider_kind / provider_featured /
    // branded_provider / pk_label / byo_label) ARE populated — same lookup as
    // chat / messages / responses (AISIX-Cloud#867 parity) via
    // `usage_attr::apply_pk_telemetry` below.
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: model_id.to_string(),
        api_key_id: api_key_id.to_string(),
        requested_model: requested_model.to_string(),
        prompt_tokens,
        usage_estimated,
        total_tokens: upstream_total_tokens,
        // Narrowed to the winning attempt's own latency below
        // (`apply_winning_attempt`) once a failover put earlier attempts
        // in front of it; they emitted their own events.
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        status_code,
        inbound_protocol: "openai".to_string(),
        applied_guardrails: applied_guardrails.to_vec(),
        redacted_entity_counts,
        guardrail_monitor_hits,
        guardrail_enforced_hits: crate::usage_attr::enforced_hits(audit),
        guardrail_scores: crate::usage_attr::guardrail_scores(audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(audit),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        ..Default::default()
    };
    crate::usage_attr::apply_pk_telemetry(&mut event, pk);
    crate::usage_attr::apply_winning_attempt(&mut event, winner);
    // Handler label "embeddings" — bucketed prometheus counter (#408).
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    crate::usage_attr::report_findings(&mut event, true, audit);
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::EMBEDDINGS,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        content,
        client.trace.as_ref(),
        /* terminal */ true,
        dispatched,
    );
    let owned_caller = crate::request_metrics::Caller::from_api_key_id(snap, api_key_id);
    crate::request_metrics::record_usage(
        state,
        "/v1/embeddings",
        owned_caller.as_caller(),
        crate::request_metrics::Upstream {
            provider,
            model: requested_model,
            upstream_model,
            pk: pk.labels(),
            ..Default::default()
        },
        crate::request_metrics::Tokens {
            input: prompt_tokens,
            output: 0,
            total: prompt_tokens,
            // No upstream on this surface reports prompt-cache detail.
            cached: 0,
            cache_read: 0,
            cache_creation: 0,
            client_type: client.client_type(),
        },
    );
}
#[cfg(test)]
mod tests {

    #[test]
    fn captured_prompt_is_the_request_body_as_the_caller_sent_it() {
        for raw in [
            r#"{"model":"e","input":"one"}"#,
            r#"{"model":"e","input":["one"]}"#,
            r#"{"model":"e","input":["one","two"],"encoding_format":"base64","dimensions":8}"#,
            r#"{"model":"e","input":[1,2]}"#,
            r#"{"model":"e","input":[[1,2],[],[3]]}"#,
        ] {
            let body: super::EmbeddingRequestBody = serde_json::from_str(raw).unwrap();
            let expected = serde_json::to_string(&body).unwrap();
            let input_was_single = matches!(body.input, super::InputField::Single(_));
            let (input, token_input) = body.input.into_parts();
            let req = aisix_gateway::EmbeddingRequest {
                model: body.model.clone(),
                input_was_single,
                token_input,
                input,
                encoding_format: body.encoding_format,
                dimensions: body.dimensions,
                input_type: body.input_type,
                embedding_types: body.embedding_types,
                extra: body.extra,
                reject_truncation: false,
            };
            assert_eq!(super::captured_embeddings_prompt(&req), expected, "{raw}");
        }
    }

    #[test]
    fn input_is_one_form_throughout() {
        for (input, count) in [
            ("\"\"", None),
            ("[]", None),
            (r#"["a",""]"#, None),
            ("[7]", Some(1)),
            ("[[]]", Some(0)),
            ("[[1,2],[3]]", Some(3)),
        ] {
            let (texts, tokens) = serde_json::from_str::<super::InputField>(input)
                .unwrap()
                .into_parts();
            assert_eq!(tokens.as_ref().map(super::token_id_count), count, "{input}");
            assert!(tokens.is_none() || texts.is_empty(), "{input}");
        }
        for input in [
            "null",
            "3",
            "{}",
            "[null]",
            r#"["a",1]"#,
            r#"[1,"a"]"#,
            "[1,[2]]",
            "[[1],2]",
            r#"[["a"]]"#,
            "[-1]",
            "[1.5]",
            "[1,2.0]",
            "[[1],[1.5]]",
        ] {
            serde_json::from_str::<super::InputField>(input).expect_err(input);
        }
    }

    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use aisix_provider_openai::OpenAiBridge;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use wiremock::matchers::{method, path};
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

    fn model_entry(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "text-embedding-3-small",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn provider_key_entry(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-up","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(provider_key_entry(api_base));
        snap
    }

    /// A PK carrying per-PK telemetry attribution tags (AISIX-Cloud#867
    /// parity) so emitted UsageEvents can be asserted to surface the upstream
    /// vendor + PK label the dashboard's Logs detail shows.
    fn provider_key_entry_tagged(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-up","api_base":"{api_base}","provider":"openai","adapter":"openai","telemetry_tags":{{"kind":"catalog","featured":true,"branded_provider":"openai","pk_label":"prod-embeddings-key"}}}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap_tagged(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry_tagged(api_base));
        snap
    }

    fn apikey_entry(allowed: &[&str]) -> ResourceEntry<ApiKey> {
        let json = format!(
            r#"{{"key_hash": "8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891", "allowed_models": {}}}"#,
            serde_json::to_string(&allowed).unwrap()
        );
        let k: ApiKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("k-1", k, 1)
    }

    fn build_app(snap: AisixSnapshot) -> axum::Router {
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache())
    }

    fn make_req(body: serde_json::Value) -> Request<axum::body::Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/embeddings")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    fn upstream_response() -> serde_json::Value {
        serde_json::json!({
            "object": "list",
            "data": [{
                "object": "embedding",
                "index": 0,
                "embedding": [0.1_f32, 0.2_f32, 0.3_f32]
            }],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 4, "total_tokens": 4}
        })
    }

    /// A keyword input guardrail, attached env-wide by
    /// `seed_env_scoped_guardrail` so it applies to every request. Blocks on a
    /// literal. `fail_open:false` is irrelevant for keyword (local, never
    /// errors) but keeps the row explicit.
    fn keyword_input_guardrail(literal: &str) -> ResourceEntry<aisix_core::Guardrail> {
        let json = format!(
            r#"{{"name":"test-block","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{{"kind":"literal","value":"{literal}"}}]}}"#
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("g-1", g, 1)
    }

    /// #379 parity: a successful /v1/embeddings request whose input passes an
    /// attached input guardrail records that guardrail's `{kind, hook}` in the
    /// emitted UsageEvent's `applied_guardrails`. Before the fix the field was
    /// left empty on the non-chat handlers.
    #[tokio::test]
    async fn applied_guardrails_recorded_on_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1_f32]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 3, "total_tokens": 3}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        // Benign input (does not contain "BLOCKME") → passes the guardrail.
        let body = serde_json::json!({"model": "my-embed", "input": "hello world"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert!(
            !ev.applied_guardrails.is_empty(),
            "the attached input guardrail must be recorded"
        );
        assert_eq!(ev.applied_guardrails[0].kind, "keyword");
        assert_eq!(ev.applied_guardrails[0].hook, "input");
    }

    /// AISIX-Cloud#1074: an embeddings upstream that reports only
    /// `total_tokens` (no `prompt_tokens`) fills prompt from total —
    /// upstream-authoritative, NOT estimated, so the event stays
    /// unflagged. Pre-#1074 this recorded prompt_tokens=0.
    #[tokio::test]
    async fn prompt_falls_back_to_total_tokens_unflagged() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1_f32]}],
                "model": "text-embedding-3-small",
                "usage": {"total_tokens": 6}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "my-embed", "input": "hello world"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.prompt_tokens, 6, "prompt falls back to total_tokens");
        assert!(
            !ev.usage_estimated,
            "total_tokens is upstream-authoritative, not an estimate"
        );
    }

    /// AISIX-Cloud#1074: an embeddings upstream that reports NO usage at
    /// all gets the prompt estimated from the request `input` and the
    /// event flagged. "hello world" = 2 tokens (cl100k, and the seeded
    /// model name text-embedding-3-small maps to cl100k too).
    #[tokio::test]
    async fn prompt_estimated_and_flagged_when_usage_absent() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1_f32]}],
                "model": "text-embedding-3-small"
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "my-embed", "input": "hello world"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.prompt_tokens, 2, "estimated from the request input");
        assert!(ev.usage_estimated, "locally-counted tokens must be flagged");
    }

    /// #719: /v1/embeddings explicitly bypassed all guardrails, so a content
    /// block configured on /v1/chat/completions was evadable by sending the
    /// same text to /v1/embeddings. A configured input guardrail must now
    /// fire here: a blocked literal returns 422 content_filter and the
    /// upstream is never contacted (`expect(0)`).
    #[tokio::test]
    async fn input_guardrail_blocks_string_input_returns_422_content_filter() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_response()))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": "please BLOCKME now"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        // Per #153 the matched literal must not leak into the wire message.
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(!msg.contains("BLOCKME"), "blocklist literal leaked: {msg}");
    }

    /// #719: the array `input` form must be scanned too — a blocked literal
    /// in any element blocks the call.
    #[tokio::test]
    async fn input_guardrail_blocks_array_input() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_response()))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let body =
            serde_json::json!({"model": "my-embed", "input": ["totally fine", "now BLOCKME"]});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #719 companion: a benign input with a configured input guardrail must
    /// still reach the upstream (`expect(1)`) and return 200 — the guardrail
    /// must not block clean traffic.
    #[tokio::test]
    async fn input_guardrail_allows_benign_input_forwards_200() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_response()))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": "a perfectly fine request"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "list");
    }

    #[tokio::test]
    async fn happy_path_single_string_input() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": "hello world"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["object"], "embedding");
        let emb = v["data"][0]["embedding"].as_array().unwrap();
        assert_eq!(emb.len(), 3);
    }

    #[tokio::test]
    async fn happy_path_array_input() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": ["a", "b"]});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    /// Issue #162 regression: when the caller's `input` is a single
    /// string, the upstream wire body MUST be a single string (NOT a
    /// one-element array). Per `docs/api-proxy.md` §4.4, both shapes
    /// pass through; pre-fix the gateway always sent `["text"]` to
    /// the upstream regardless of the caller's shape.
    #[tokio::test]
    async fn single_string_input_preserves_string_shape_on_upstream_wire() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": "hello"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Drain the upstream's recorded request body and inspect the
        // `input` field on the upstream wire. A regression that
        // re-introduced the always-array normalisation would write
        // `["hello"]` here.
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1, "exactly one upstream call expected");
        let upstream_body: serde_json::Value =
            serde_json::from_slice(&received[0].body).expect("upstream body is valid JSON");
        assert!(
            upstream_body["input"].is_string(),
            "single-string caller input must reach upstream as a string, not an array; got {:?}",
            upstream_body["input"]
        );
        assert_eq!(upstream_body["input"], "hello");
    }

    /// Counterpart to the above: when the caller's `input` is an
    /// array (even single-element), the upstream wire body is also
    /// an array. Without this companion test, a regression that
    /// over-corrected to "always single-string when len==1" would
    /// silently rewrite the caller's explicit array.
    #[tokio::test]
    async fn array_input_preserves_array_shape_on_upstream_wire() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        // Caller uses array form even though there's only one
        // element. Gateway must NOT silently rewrite to a string.
        let body = serde_json::json!({"model": "my-embed", "input": ["only-one"]});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        let upstream_body: serde_json::Value =
            serde_json::from_slice(&received[0].body).expect("upstream body is valid JSON");
        assert!(
            upstream_body["input"].is_array(),
            "array-form caller input must reach upstream as an array, not coerced to a string; got {:?}",
            upstream_body["input"]
        );
        let arr = upstream_body["input"].as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0], "only-one");
    }

    #[tokio::test]
    async fn unauthenticated_request_returns_401() {
        let snap = new_snap("http://unused");
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/embeddings")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"my-embed","input":"hi"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn forbidden_model_returns_403() {
        let snap = new_snap("http://unused");
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["other-model"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": "hi"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn unknown_model_returns_404() {
        let snap = new_snap("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "nonexistent", "input": "hi"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn upstream_error_propagates_as_502_envelope() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": "hi"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "upstream_error");
    }

    #[tokio::test]
    async fn response_contains_usage_tokens_from_upstream() {
        // The existing `happy_path_*` tests assert response.data shape but
        // never pin the usage envelope; cp-api depends on it for billing.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1_f32, 0.2_f32]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 7, "total_tokens": 7}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": "hello world"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["usage"]["prompt_tokens"], 7);
        assert_eq!(v["usage"]["total_tokens"], 7);
    }

    #[tokio::test]
    async fn upstream_request_uses_provider_model_name_not_display_name() {
        // Model-alias resolution: the gateway's public display_name
        // (`my-embed`) must be rewritten to the upstream provider's
        // model id (`text-embedding-3-small`) before forwarding.
        // wiremock's body_partial_json matcher only fires on the
        // rewritten body; a 200 OK proves the alias was resolved.
        use wiremock::matchers::body_partial_json;
        let upstream = MockServer::builder().start().await;
        // `.expect(1)` forces wiremock to assert on Drop that the mock
        // fired exactly once. The 200-status check below already catches
        // the wiremock-default-404 fallthrough path; the additional value
        // of `.expect(1)` is catching a regression class the status
        // check cannot — a future refactor that returns success WITHOUT
        // ever reaching the upstream (cached response, synthetic 200,
        // dry-run path). Status would still be 200, but the mock count
        // would be 0 and `.expect(1)` would fail on Drop.
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .and(body_partial_json(serde_json::json!({
                "model": "text-embedding-3-small"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_response()))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": "hello"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "model alias was not rewritten to upstream provider model name"
        );
    }

    #[tokio::test]
    async fn upstream_429_propagates_status_to_client() {
        // ai-gateway's `BridgeError::UpstreamStatus` already maps 4xx
        // through (see crates/aisix-proxy/src/error.rs); this test pins
        // the contract for the embeddings path so a refactor can't
        // silently turn upstream 429 into a generic 502.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(429).set_body_string(
                r#"{"error":{"message":"rate limited","type":"rate_limit_error"}}"#,
            ))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "my-embed", "input": "hi"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    /// Issue #226: a successful /v1/embeddings call must emit a
    /// `UsageEvent` onto the `usage_sink`. Pre-#226 the embeddings
    /// handler dropped the event entirely, so any /v1/embeddings
    /// traffic was invisible to cp-api's budget ledger and the
    /// customer-facing /logs analytics. This test pins the contract:
    /// after a 200 response, exactly one event arrives with the
    /// caller's prompt_tokens, model_id, status, and `inbound_protocol
    /// = "openai"` (mirroring chat.rs's emission convention).
    #[tokio::test]
    async fn emits_usage_event_on_200_with_prompt_tokens_issue_226() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // Pin a specific upstream token count so a regression that
        // hardcoded 0 (or swapped prompt/completion semantics) would
        // surface here.
        let upstream_body = serde_json::json!({
            "object": "list",
            "data": [{
                "object": "embedding",
                "index": 0,
                "embedding": [0.1_f32, 0.2_f32]
            }],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 42, "total_tokens": 42}
        });
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "my-embed", "input": "hello world"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Event must arrive within a generous window — the emit is
        // try_send (non-blocking) so a 500ms ceiling is well clear of
        // schedule jitter.
        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent was never emitted for /v1/embeddings 200")
            .expect("usage_sink sender dropped before emission");

        assert_eq!(
            event.prompt_tokens, 42,
            "UsageEvent.prompt_tokens must mirror upstream usage.prompt_tokens"
        );
        assert_eq!(
            event.completion_tokens, 0,
            "embeddings have no completion side; completion_tokens must be zero"
        );
        assert_eq!(
            event.status_code, 200,
            "status_code must reflect the response"
        );
        assert_eq!(
            event.api_key_id, "k-1",
            "api_key_id must reflect the authenticated caller"
        );
        assert_eq!(
            event.model_id, "m-1",
            "model_id must reflect the resolved model row"
        );
        assert_eq!(
            event.inbound_protocol, "openai",
            "inbound_protocol must be \"openai\" for /v1/embeddings (matches chat.rs convention)"
        );
        assert!(
            !event.request_id.is_empty(),
            "request_id must be set for join with x-aisix-call-id"
        );
        assert!(
            !event.occurred_at.is_empty(),
            "occurred_at must be set (RFC 3339 UTC)"
        );
    }

    /// AISIX-Cloud#867 parity: a successful /v1/embeddings 200 must carry the
    /// resolved ProviderKey's telemetry attribution tags (provider_kind /
    /// provider_featured / branded_provider / pk_label) — same lookup as
    /// chat / messages / responses. Fails before the fix (empty tags), passes
    /// after.
    #[tokio::test]
    async fn emits_provider_telemetry_tags_issue_867() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let upstream_body = serde_json::json!({
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1_f32]}],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 7, "total_tokens": 7}
        });
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap_tagged(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "my-embed", "input": "hello"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/embeddings 200")
            .expect("usage_sink sender dropped");
        assert_eq!(event.provider_kind, "catalog");
        assert!(event.provider_featured);
        assert_eq!(event.branded_provider, "openai");
        assert_eq!(event.pk_label, "prod-embeddings-key");
    }

    /// `/v1/embeddings` retries a transient upstream failure.
    ///
    /// This endpoint dispatches to exactly one model and had no retry loop at
    /// all — a single 502 was the caller's problem. It now shares
    /// `routing::retrying_dispatch` with the other single-model endpoints, so
    /// the model's retry budget applies here too.
    #[tokio::test]
    async fn retries_a_transient_upstream_failure() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded"))
            .up_to_n_times(1)
            .with_priority(1)
            .expect(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_response()))
            .with_priority(2)
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("text-embedding-3-small"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let resp = tower::ServiceExt::oneshot(
            app,
            make_req(serde_json::json!({
                "model": "text-embedding-3-small",
                "input": "hello"
            })),
        )
        .await
        .unwrap();

        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "the retry must recover the request",
        );
        // The `.expect(1)` on both mocks asserts exactly two upstream calls.
    }

    /// A 501 emits a zero-token event, and one reached after a mask carries
    /// that attribution (#1083).
    /// Triggers the path by routing /v1/embeddings at an Anthropic-backed
    /// model; `AnthropicBridge` doesn't override `Bridge::embed()` so the
    /// trait default returns `BridgeError::Config(...)` → 501.
    #[tokio::test]
    async fn provider_lacking_embed_emits_a_zero_token_event() {
        use aisix_obs::UsageSink;
        use aisix_provider_anthropic::AnthropicBridge;

        const ANTHROPIC_PK_ID: &str = "22222222-2222-2222-2222-222222222222";

        let anthropic_pk_json = r#"{"display_name":"anthropic-up","api_key":"sk-ant-test","provider":"anthropic","adapter":"anthropic"}"#;
        let anthropic_pk: aisix_core::ProviderKey =
            serde_json::from_str(anthropic_pk_json).unwrap();
        let anthropic_pk_entry = ResourceEntry::new(ANTHROPIC_PK_ID, anthropic_pk, 1);

        let anthropic_model_json = format!(
            r#"{{"display_name":"claude-embed","provider":"anthropic","model_name":"claude-3-haiku-20240307","provider_key_id":"{ANTHROPIC_PK_ID}"}}"#
        );
        let anthropic_model: Model = serde_json::from_str(&anthropic_model_json).unwrap();
        let anthropic_model_entry = ResourceEntry::new("m-anthropic", anthropic_model, 1);

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk_entry);
        snap.models.insert(anthropic_model_entry);
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, masking_input_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "claude-embed", "input": "hello"});
        let resp = tower::ServiceExt::oneshot(app.clone(), make_req(body))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_IMPLEMENTED,
            "Anthropic-backed /v1/embeddings must surface as 501 \
             (default Bridge::embed returns BridgeError::Config)",
        );

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("the 501 must emit its zero-token UsageEvent")
            .expect("usage sink remains open");
        assert_eq!(ev.status_code, 501);
        assert_eq!(ev.error_class, "config", "{ev:?}");
        assert!(ev.error_message.contains("does not support"), "{ev:?}");
        assert_eq!((ev.prompt_tokens, ev.completion_tokens), (0, 0));
        assert!(ev.guardrail_enforced_hits.is_empty(), "{ev:?}");

        let body = serde_json::json!({
            "model": "claude-embed",
            "input": "build version: 9.9.9"
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("the masked 501 must emit its guardrail attribution")
            .expect("usage sink remains open");
        assert_eq!(ev.status_code, 501);
        assert_eq!(ev.prompt_tokens, 0);
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "masked");
    }

    /// Issue #226 audit M1: a 200 response with upstream-reported
    /// `prompt_tokens = 0` MUST still emit a UsageEvent. Pre-fix the
    /// handler gated emission on `prompt_tokens > 0`, conflating
    /// "no upstream call" (501 NotImplemented) with "upstream returned
    /// zero tokens" (legitimate 200, rare-but-possible for empty input
    /// or provider-specific billing conventions). The fix introduces an
    /// explicit `upstream_called: bool` flag on EmbedDispatchSuccess
    /// so the channel is unambiguous; this test pins the post-fix
    /// contract by driving a 200 with zero tokens and asserting the
    /// event still arrives.
    #[tokio::test]
    async fn emits_usage_event_on_200_with_zero_prompt_tokens_audit_m1() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // 200 with usage.prompt_tokens=0. The contract: emit anyway —
        // attribution belongs to the api_key for compliance / audit
        // even when the billable count is zero.
        let upstream_body = serde_json::json!({
            "object": "list",
            "data": [{
                "object": "embedding",
                "index": 0,
                "embedding": [0.1_f32, 0.2_f32]
            }],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 0, "total_tokens": 0}
        });
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "my-embed", "input": ""});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect(
                "UsageEvent must be emitted even when upstream reports prompt_tokens=0 \
                 (audit M1 — emission keyed on upstream_called, not on token count)",
            )
            .expect("usage_sink sender dropped before emission");

        assert_eq!(event.prompt_tokens, 0);
        assert_eq!(event.status_code, 200);
        assert_eq!(event.api_key_id, "k-1");
        assert_eq!(event.model_id, "m-1");
        assert_eq!(event.inbound_protocol, "openai");
    }

    /// Issue #401 (follow-up to #324): omitting the required `model`
    /// field on /v1/embeddings must surface as `400 Bad Request` with
    /// the OpenAI-shape `invalid_request_error` envelope — NOT 422.
    /// Pre-fix axum's `Json<EmbeddingRequestBody>` extractor returned
    /// `JsonRejection::JsonDataError` → 422 on missing fields, which
    /// every SDK that branches on 400 vs 422 (most of them) sees as a
    /// silent semantic divergence from api.openai.com. Same wire
    /// contract chat.rs pins for #324; this test pins it for
    /// embeddings.
    #[tokio::test]
    async fn missing_model_field_on_embeddings_returns_400_not_422() {
        let snap = new_snap("http://unused");
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        // Valid JSON, valid `input` field, but `model` omitted.
        let body = serde_json::json!({"input": "hello"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "missing model field must surface as 400 per OpenAI wire contract — #401",
        );
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "envelope must be OpenAI-shape invalid_request_error — #401",
        );
    }

    /// Companion case: missing `input` field also surfaces as 400.
    /// Same JsonRejection path as the missing-model case — pinning
    /// it independently so a regression that only special-cased one
    /// required field would surface here.
    #[tokio::test]
    async fn missing_input_field_on_embeddings_returns_400_not_422() {
        let snap = new_snap("http://unused");
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let body = serde_json::json!({"model": "my-embed"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "missing input field must surface as 400 per OpenAI wire contract — #401",
        );
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "envelope must be OpenAI-shape invalid_request_error — #401",
        );
    }

    /// #655 parity: an upstream 5xx on /v1/embeddings now emits ONE zero-token
    /// UsageEvent so the failed request is visible in Logs (status + error
    /// class) and attributed to the api_key — instead of being dropped, as the
    /// non-chat handlers used to do. Mirrors
    /// `completions.rs::upstream_5xx_emits_zero_token_error_event`.
    #[tokio::test]
    async fn upstream_5xx_emits_zero_token_error_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "my-embed", "input": "hi"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("a failed /v1/embeddings must emit a zero-token UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.status_code, 502, "upstream 5xx maps to 502");
        assert_eq!(ev.prompt_tokens, 0);
        assert_eq!(ev.api_key_id, "k-1");
        assert_eq!(ev.requested_model, "my-embed");
        assert!(
            !ev.error_class.is_empty(),
            "error_class must classify the failure"
        );
        // One event per upstream attempt (#655): each of the direct
        // model's own retries fails the same way and leaves its own row,
        // none of them billed.
        let mut events = vec![ev];
        while let Ok(more) = rx.try_recv() {
            events.push(more);
        }
        let hits = upstream.received_requests().await.unwrap_or_default().len();
        assert!(
            hits > 1,
            "the direct model's retry budget should replay a 5xx"
        );
        assert_eq!(events.len(), hits, "exactly one event per upstream attempt");
        for (i, ev) in events.iter().enumerate() {
            assert_eq!(ev.attempt_index, i as u32);
            assert_eq!(ev.attempt_kind, if i == 0 { "initial" } else { "retry" });
            assert_eq!(ev.status_code, events[0].status_code);
            assert_eq!((ev.prompt_tokens, ev.completion_tokens), (0, 0));
        }
    }

    /// Malformed JSON (syntax error) on /v1/embeddings must also
    /// surface as 400, not 422. Same JsonRejection → InvalidRequest
    /// path as the missing-field cases.
    #[tokio::test]
    async fn malformed_json_on_embeddings_returns_400() {
        let snap = new_snap("http://unused");
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/embeddings")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(r#"{not even valid json"#))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "malformed JSON must surface as 400, not 422 — #401",
        );
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            v["error"]["type"], "invalid_request_error",
            "envelope must be OpenAI-shape invalid_request_error — #401",
        );
    }

    /// #701: an upstream 5xx must mark the model's runtime status (cooldown)
    /// — /v1/embeddings previously never touched it.
    #[tokio::test]
    async fn upstream_5xx_marks_cooldown_issue_701() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        // Cooldown is opt-in (AISIX-Cloud#1499). The subject here is that
        // this handler routes its failures through the cooldown
        // chokepoint at all, so the model has to ask for cooldown.
        let mut entry = model_entry("embed-model");
        entry.value.cooldown = Some(aisix_core::CooldownConfig {
            enabled: Some(true),
            ..Default::default()
        });
        snap.models.insert(entry);
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg()).without_cache();
        let app = crate::build_router(state.clone());

        let body = serde_json::json!({"model": "embed-model", "input": "hi"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let status = state.runtime_status.status("m-1");
        assert!(
            status.cooldown_until.is_some(),
            "a 500 must mark the model in cooldown, got {status:?}"
        );
    }

    /// AISIX-Cloud#1330 / #1024: a guardrail BLOCK leaves this handler
    /// through `Err`, so the terminal usage event is the shared
    /// zero-token error event. That branch is the one an auditor reads —
    /// "which policy refused this request" — and a drain wired only into
    /// the success path misses it silently.
    #[tokio::test]
    async fn blocked_request_names_the_policy_on_the_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_usage_sink(UsageSink::new(tx)),
        );

        let resp = tower::ServiceExt::oneshot(
            app,
            make_req(serde_json::json!({"model": "my-embed", "input": "please BLOCKME"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for the refusal")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].guardrail_name, "test-block");
        assert_eq!(ev.guardrail_enforced_hits[0].hook, "input");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "blocked");
        // #153: the blocklist literal is caller content, not audit data.
        let wire = serde_json::to_string(&ev).unwrap();
        assert!(!wire.contains("BLOCKME"), "{wire}");
    }
    /// A `kind: "pii"` row whose one custom pattern masks a version string
    /// on input — the in-process rewrite this handler actually performs,
    /// as opposed to the keyword BLOCK the sibling test drives.
    fn masking_input_guardrail() -> ResourceEntry<aisix_core::Guardrail> {
        let g: aisix_core::Guardrail = serde_json::from_str(
            r#"{"name":"eda-mask","enabled":true,"hook_point":"input","kind":"pii","detectors":[],"custom_patterns":[{"name":"eda_version","regex":"version\\s*:\\s*(\\d+(?:\\.\\d+)+)","action":"mask","replacement":"***"}]}"#,
        )
        .unwrap();
        ResourceEntry::new("g-mask", g, 1)
    }

    /// AISIX-Cloud#1330 / #1024: the SUCCESS emitter drains too.
    ///
    /// The sibling test drives a refusal, which leaves through the shared
    /// error event — so on its own it would stay green if the drain were
    /// deleted from the success path. An enforcing MASK is the case that
    /// only the success emitter can report, and the case a masking
    /// deployment lives on: the request is served, nothing errors, and
    /// without the drain the /logs row is indistinguishable from one no
    /// guardrail touched.
    #[tokio::test]
    async fn masked_request_names_the_policy_on_the_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1_f32]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 3, "total_tokens": 3}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-embed"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, masking_input_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_usage_sink(UsageSink::new(tx)),
        );

        let resp = tower::ServiceExt::oneshot(
            app,
            make_req(serde_json::json!({"model": "my-embed", "input": "build version: 9.9.9 ok"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].guardrail_name, "eda-mask");
        assert_eq!(ev.guardrail_enforced_hits[0].hook, "input");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "masked");
        assert_eq!(
            ev.guardrail_enforced_hits[0]
                .counts
                .get("eda_version")
                .copied(),
            Some(1)
        );
        let wire = serde_json::to_string(&ev).unwrap();
        assert!(!wire.contains("9.9.9"), "{wire}");
    }
}
