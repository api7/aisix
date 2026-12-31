//! Semantic-routing runtime: embed the request, score it against each
//! route's cached example embeddings, and resolve a single direct-model
//! target (or the router's `default`).
//!
//! [`resolve`] produces a one-element `attempt_models` list that the
//! existing chat dispatch loop then drives exactly like a routing target —
//! so semantic routing reuses all of the streaming / failover / telemetry
//! machinery and only adds the "which target" decision on top.
//!
//! A router with a `classifier` block makes the same decision a different
//! way: one call to a hosted decision model ([`classify`]) picks a route by
//! its description. Everything after the pick — the member gates, the
//! failure policy, the served-route attribution — is shared.
//!
//! The scoring core ([`decide`], [`failure_target`]) and the
//! example-vector cache ([`SemanticVectorCache`]) are pure and unit-tested
//! in isolation; the async embedding call lives in [`resolve`].

use std::borrow::Cow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::HeaderMap;
use dashmap::DashMap;
use futures::StreamExt;

use aisix_core::models::{
    resolve_model_ref, ClassifierType, EmbeddingFailureMode, OnEmbeddingFailure, Semantic,
    SemanticClassifier, SemanticRoute, TYPESAFE_PROVIDER,
};
use aisix_core::resource::ResourceEntry;
use aisix_core::{AisixSnapshot, ApiKey, Model};
use aisix_gateway::{EmbeddingRequest, EmbeddingVector};
use aisix_obs::{InternalCallPurpose, SemanticAccessLog, SemanticFallback};

use crate::error::ProxyError;
use crate::routing::{AttemptModel, RoutingRequest};
use crate::session_affinity::Pin;
use crate::state::ProxyState;

// Scoring primitives are shared with the `kind: "semantic"` guardrail,
// which scores the same way against its example prototypes — one
// implementation in `aisix-core` so the two cannot drift on the
// degenerate cases (length mismatch, zero magnitude, empty prototype
// set).
pub(crate) use aisix_core::best_similarity;

/// Outcome of scoring a request against a semantic router.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RouteDecision {
    /// Index into the supplied routes of the winner, or `None` when
    /// no route cleared its threshold (the caller falls back to `default`).
    pub winner: Option<usize>,
    /// Per-route aggregated score, aligned with the supplied routes.
    pub scores: Vec<f32>,
}

/// Score `request_vec` against each route's example vectors and pick the
/// highest-scoring route that clears its (per-route or router-level)
/// threshold. `max` aggregation: a route's score is its single
/// best-matching example. `route_example_vecs[i]` are the cached vectors
/// for `routes[i]`.
pub(crate) fn decide(
    semantic: &Semantic,
    routes: &[&SemanticRoute],
    request_vec: &[f32],
    route_example_vecs: &[Vec<Arc<Vec<f32>>>],
) -> RouteDecision {
    let mut scores = Vec::with_capacity(routes.len());
    for ex_vecs in route_example_vecs {
        // A route with no cached example vectors scores 0.0, not
        // `-inf`: it must lose to every real route without poisoning the
        // comparison.
        scores.push(
            best_similarity(request_vec, ex_vecs.iter().map(|v| v.as_slice())).unwrap_or(0.0),
        );
    }
    let mut winner: Option<usize> = None;
    let mut best = f32::NEG_INFINITY;
    for (i, route) in routes.iter().enumerate() {
        if scores[i] >= semantic.route_threshold(route) && scores[i] > best {
            best = scores[i];
            winner = Some(i);
        }
    }
    RouteDecision { winner, scores }
}

/// Why a semantic router could not make its decision: the closed vocabulary
/// [`ProxyError::SemanticDecisionFailed`] carries to the caller and the
/// access log. Free text about the failure goes only to the warn line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionFailure {
    ClassifierTimeout,
    /// The classifier answered a non-2xx status, or the call failed in
    /// transport.
    ClassifierUpstream,
    /// The classifier answered 2xx with no usable choice.
    ClassifierInvalidResponse,
    /// The classifier model or its Provider Key is missing or misconfigured.
    ClassifierUnavailable,
    EmbeddingTimeout,
    /// The embedding upstream answered an error, or the call failed in
    /// transport or decoding.
    EmbeddingUpstream,
    /// The embedding model is missing, misconfigured, or returned vectors
    /// that do not fit it.
    EmbeddingUnavailable,
}

impl DecisionFailure {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::ClassifierTimeout => "classifier_timeout",
            Self::ClassifierUpstream => "classifier_upstream",
            Self::ClassifierInvalidResponse => "classifier_invalid_response",
            Self::ClassifierUnavailable => "classifier_unavailable",
            Self::EmbeddingTimeout => "embedding_timeout",
            Self::EmbeddingUpstream => "embedding_upstream",
            Self::EmbeddingUnavailable => "embedding_unavailable",
        }
    }

    fn of_classifier_transport(err: &reqwest::Error) -> (Self, String) {
        let failure = if err.is_timeout() {
            Self::ClassifierTimeout
        } else {
            Self::ClassifierUpstream
        };
        (failure, aisix_gateway::transport_error_message(err))
    }

    fn of_embedding_error(err: &EmbedTextsError) -> Self {
        use aisix_gateway::BridgeError;
        match err {
            EmbedTextsError::Dispatch(ProxyError::Bridge(BridgeError::Timeout { .. })) => {
                Self::EmbeddingTimeout
            }
            EmbedTextsError::Dispatch(ProxyError::Bridge(
                BridgeError::UpstreamStatus { .. }
                | BridgeError::TokenExchangeStatus {
                    status: 429 | 500..=599,
                    ..
                }
                | BridgeError::UpstreamInBand { .. }
                | BridgeError::UpstreamDecode(_)
                | BridgeError::UpstreamDecodeWithPublicMessage(_)
                | BridgeError::UpstreamBodyUnread { .. }
                | BridgeError::TokenExchangeDecode(_)
                | BridgeError::Transport(_)
                | BridgeError::TransportWithDiagnostic { .. }
                | BridgeError::StreamAborted,
            )) => Self::EmbeddingUpstream,
            EmbedTextsError::Dispatch(_) | EmbedTextsError::UnusableResponse(_) => {
                Self::EmbeddingUnavailable
            }
        }
    }
}

impl std::fmt::Display for DecisionFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Model alias (a direct model or a model group) to dispatch to when the router cannot decide — the
/// embedding call failed (`on_embedding_failure`), or the classifier call
/// did (`classifier.on_failure`). `None` means the policy is `fail` — the
/// caller returns `503`.
///
/// Each of the two aliases it can return is a model reference in its own
/// right, so both are resolved against the snapshot: an id spelling follows
/// a rename, and an id that resolves to nothing comes back as itself and
/// dispatches nowhere, exactly as a dangling alias does.
pub(crate) fn failure_target<'a>(
    snapshot: &AisixSnapshot,
    semantic: &'a Semantic,
) -> Option<Cow<'a, str>> {
    let policy = match &semantic.classifier {
        Some(classifier) => &classifier.on_failure,
        None => &semantic.on_embedding_failure,
    };
    match policy {
        OnEmbeddingFailure::Mode(EmbeddingFailureMode::Default) => {
            Some(semantic.default_ref(snapshot))
        }
        OnEmbeddingFailure::Mode(EmbeddingFailureMode::Fail) => None,
        OnEmbeddingFailure::Target { target, target_id } => {
            Some(resolve_model_ref(snapshot, target, target_id.as_deref()))
        }
    }
}

/// Per-instance cache of route example-utterance embeddings, populated
/// lazily on the first request that needs them and reused across requests
/// so a steady-state request's logical embedding batch contains only the
/// prompt. Keyed by the example text and the [`VectorSpace`] its vector is
/// in: vectors of two spaces have nothing to say about each other.
#[derive(Debug, Default)]
pub struct SemanticVectorCache {
    vectors: DashMap<(Arc<VectorSpace>, String), Arc<Vec<f32>>>,
}

/// What decides which vector a text gets: the embedding Model, and what it
/// sends the text to. The id alone does not say: the Model can be pointed at
/// another upstream model, and its Provider Key at another endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct VectorSpace {
    model_id: String,
    dimensions: u32,
    upstream_model: Option<String>,
    provider_key_id: Option<String>,
    api_base: Option<String>,
}

impl VectorSpace {
    /// `None` when `entry` is not an embedding Model.
    pub(crate) fn of(snapshot: &AisixSnapshot, entry: &ResourceEntry<Model>) -> Option<Arc<Self>> {
        let model = &entry.value;
        let provider_key =
            (model.provider_key_id.as_deref()).and_then(|id| snapshot.provider_keys.get_by_id(id));
        Some(Arc::new(Self {
            model_id: entry.id.clone(),
            dimensions: model.embedding.as_ref()?.dimensions,
            upstream_model: model.upstream_model().map(str::to_owned),
            provider_key_id: model.provider_key_id.clone(),
            api_base: provider_key.and_then(|pk| pk.value.api_base.clone()),
        }))
    }
}

impl SemanticVectorCache {
    /// Embeddings cached; nothing is ever evicted.
    pub fn entry_count(&self) -> u64 {
        self.vectors.len() as u64
    }

    pub(crate) fn get(&self, space: &Arc<VectorSpace>, text: &str) -> Option<Arc<Vec<f32>>> {
        self.vectors
            .get(&(Arc::clone(space), text.to_string()))
            .map(|e| e.clone())
    }

    pub(crate) fn insert(&self, space: &Arc<VectorSpace>, text: &str, vec: Arc<Vec<f32>>) {
        self.vectors
            .insert((Arc::clone(space), text.to_string()), vec);
    }
}

/// What a router's decision step produced, before the member gates run.
struct Pick {
    /// Index into the authorized routes of the chosen route. `None` sends the
    /// request to `default`.
    winner: Option<usize>,
    /// The deciding score: the winning (or, with no winner, the best)
    /// route's cosine similarity, or the classifier's confidence.
    score: Option<f64>,
    /// Why there is no winner.
    miss: Option<SemanticFallback>,
}

/// What a semantic router decided to dispatch to.
pub(crate) struct SemanticDispatch {
    /// The attempts the dispatch loop drives: the one direct target, or
    /// the members a model-group target selected for this request.
    pub attempts: Vec<AttemptModel>,
    /// Name of the route that served the request; `None` when it fell
    /// through to `default` or to the failure target.
    pub route: Option<String>,
    /// The chosen target, when it is a model group: its routing knobs
    /// govern the attempts, exactly as when a caller addresses it directly.
    pub group: Option<Arc<ResourceEntry<Model>>>,
}

pub(crate) struct AuthorizedRoutes<'a> {
    semantic: &'a Semantic,
    routes: Vec<&'a SemanticRoute>,
    api_key: &'a ApiKey,
}

/// Authorize named routes before the request reserves quota. The same
/// per-request pool is used later for classification and both pin paths.
pub(crate) fn authorize_routes<'a>(
    snapshot: &AisixSnapshot,
    router: &'a Model,
    model_name: &str,
    api_key: &'a ApiKey,
) -> Result<Option<AuthorizedRoutes<'a>>, ProxyError> {
    let Some(semantic) = &router.semantic else {
        return Ok(None);
    };
    let routes: Vec<_> = semantic
        .routes
        .iter()
        .filter(|route| target_allowed(snapshot, api_key, &route.target_ref(snapshot)))
        .collect();
    if routes.is_empty() {
        return Err(ProxyError::ModelForbidden(model_name.to_owned()));
    }
    Ok(Some(AuthorizedRoutes {
        semantic,
        routes,
        api_key,
    }))
}

fn target_allowed(snapshot: &AisixSnapshot, api_key: &ApiKey, alias: &str) -> bool {
    api_key.can_access(snapshot, alias)
        || snapshot
            .models
            .get_by_name(alias)
            .is_some_and(|entry| entry.value.is_routing())
}

struct DefaultTarget<'a> {
    alias: &'a str,
    authorized: bool,
}

/// Resolve a semantic router to its dispatch: the attempts of the chosen
/// target (one direct model, or a model group's members) + the name of the
/// route that matched (`None` when the request fell through to `default`).
/// Every endpoint that honours a semantic router decides through here.
///
/// The handler checks the requested entry for every model kind, including
/// wildcard aliases. Semantic routing also filters its direct targets,
/// including default and failure targets, using this request's key. A
/// routing-group target keeps its own member selection.
///
/// `prompt` is the request's classification text ([`classification_text`]).
/// `routing` carries what a model-group target needs to select its members.
/// How it decided is published for the request's access-log line
/// ([`crate::attribution::note_semantic_decision`]).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve(
    state: &ProxyState,
    snapshot: &AisixSnapshot,
    router_entry: &ResourceEntry<Model>,
    model_name: &str,
    authorized_routes: AuthorizedRoutes<'_>,
    prompt: &str,
    request_id: &str,
    routing: RoutingRequest<'_>,
    session: SessionRequest<'_>,
) -> Result<SemanticDispatch, ProxyError> {
    let AuthorizedRoutes {
        semantic,
        routes,
        api_key,
    } = authorized_routes;
    let router = &router_entry.value;

    // Every alias this function dispatches to is read through the model
    // reference helpers: a router that names its targets by id keeps
    // working across a rename of any of them, and an id that resolves to
    // nothing behaves as the dangling alias it stands in for.
    let forbidden = || ProxyError::ModelForbidden(model_name.to_owned());
    let default_alias = semantic.default_ref(snapshot);
    let default_target = DefaultTarget {
        alias: default_alias.as_ref(),
        authorized: target_allowed(snapshot, api_key, &default_alias),
    };
    let serve_default = || {
        if !default_target.authorized {
            return Err(forbidden());
        }
        select_eligible(state, snapshot, router, routing, default_target.alias, None)
            .map(|eligible| eligible.into_dispatch(None))
    };

    let affinity = session_affinity_key(router_entry, semantic, routing, session);
    if let Some((key, ttl)) = &affinity {
        if let Some(hit) = state.session_pins.lookup(key, *ttl).await {
            match pinned_route(snapshot, &routes, &hit.pin) {
                Some(route) => {
                    let dispatch = serve_route(
                        state,
                        snapshot,
                        router,
                        routing,
                        route,
                        &default_target,
                        None,
                        true,
                    )?;
                    if session.updates_pins {
                        state.session_pins.touch(key, hit, *ttl).await;
                    }
                    return Ok(dispatch);
                }
                None if session.updates_pins => state.session_pins.discard(key, &hit).await,
                None => {}
            }
        }
    }

    // No user text to classify (e.g. a system-only or tool-only request):
    // route to `default` without a decision call rather than deciding on
    // an empty string, which could spuriously match a route.
    if prompt.trim().is_empty() {
        note_decision(None, None, Some(SemanticFallback::EmptyPrompt));
        return serve_default();
    }

    let pick = match &semantic.classifier {
        Some(classifier) => match classify(
            snapshot,
            &routes,
            classifier,
            prompt,
            request_id,
            routing.client,
            default_target.authorized,
        )
        .await
        {
            Ok((picked, confidence)) => {
                let (winner, miss) = match picked {
                    None => (None, Some(SemanticFallback::NoMatch)),
                    Some(i) if confidence >= classifier.min_confidence => (Some(i), None),
                    Some(_) => (None, Some(SemanticFallback::LowConfidence)),
                };
                Ok(Pick {
                    winner,
                    score: Some(confidence),
                    miss,
                })
            }
            Err((failure, error)) => {
                tracing::warn!(
                    router = %router.display_name,
                    reason = %failure,
                    error = %error,
                    "semantic classifier call failed; applying classifier.on_failure",
                );
                Err(failure)
            }
        },
        None => {
            decide_by_embedding(
                state,
                snapshot,
                router_entry,
                semantic,
                &routes,
                prompt,
                request_id,
            )
            .await
        }
    };
    let pick = match pick {
        Ok(pick) => pick,
        Err(failure) => {
            note_decision(None, None, Some(SemanticFallback::DecisionFailed));
            return match failure_target(snapshot, semantic) {
                Some(alias) if target_allowed(snapshot, api_key, &alias) => {
                    select_eligible(state, snapshot, router, routing, &alias, None)
                        .map(|eligible| eligible.into_dispatch(None))
                }
                Some(_) => Err(forbidden()),
                None => Err(ProxyError::SemanticDecisionFailed {
                    router: router.display_name.clone(),
                    reason: failure,
                }),
            };
        }
    };

    let dispatch = match pick.winner {
        Some(i) => {
            let route = routes[i];
            let dispatch = serve_route(
                state,
                snapshot,
                router,
                routing,
                route,
                &default_target,
                pick.score,
                false,
            )?;
            match (&affinity, &dispatch.route) {
                (Some((key, ttl)), Some(route_name))
                    if session.updates_pins && !is_side_request(routing.headers, prompt) =>
                {
                    let target_id = snapshot
                        .models
                        .get_by_name(&route.target_ref(snapshot))
                        .map(|e| e.id.clone())
                        .expect("a served route's target resolves");
                    let own = Pin {
                        target_id,
                        route: route_name.clone(),
                    };
                    let pin = state
                        .session_pins
                        .create(key, own.clone(), *ttl, |p| {
                            pinned_route(snapshot, &routes, p).is_some()
                        })
                        .await;
                    if pin.target_id == own.target_id {
                        dispatch
                    } else {
                        // Another request of the session pinned it first:
                        // go where that one went.
                        let winner = pinned_route(snapshot, &routes, &pin)
                            .expect("create returns a usable winner");
                        serve_route(
                            state,
                            snapshot,
                            router,
                            routing,
                            winner,
                            &default_target,
                            None,
                            true,
                        )?
                    }
                }
                _ => dispatch,
            }
        }
        None => {
            note_decision(None, pick.score, pick.miss);
            serve_default()?
        }
    };
    tracing::debug!(
        router = %router_entry.value.display_name,
        resolved_route = ?dispatch.route,
        group = ?dispatch.group.as_ref().map(|g| g.value.display_name.as_str()),
        first_target = ?dispatch.attempts.first().map(|a| a.model.display_name.as_str()),
        "semantic routing decision",
    );
    Ok(dispatch)
}

/// What session affinity reads off a request besides its headers.
#[derive(Clone, Copy, Default)]
pub(crate) struct SessionRequest<'a> {
    /// The body's `metadata` object, where a client may name its session.
    pub metadata: Option<&'a serde_json::Value>,
    /// Whether the request may set, extend or drop the session's pin. Off
    /// for requests that only count tokens: they follow a pin and leave it
    /// as it is.
    pub updates_pins: bool,
}

/// Phrases of the prompts agent clients send beside a session's main loop
/// (titles, status lines, next-input suggestions), matched case-sensitively
/// anywhere in the classification text.
const SIDE_REQUEST_PHRASES: [&str; 5] = [
    "Write the title in the predominant language of the session",
    "You are coming up with a succinct title for a coding session",
    "Describe your most recent action in 3-5 words using present tense",
    "[SUGGESTION MODE: Suggest what the user might naturally type next into Claude Code.]",
    "Generate a concise, single-line task title",
];

/// Whether this is a client's side request rather than a turn of the
/// conversation: it follows a session's pin but never sets one, since its
/// text says nothing about where the conversation belongs.
fn is_side_request(headers: Option<&HeaderMap>, prompt: &str) -> bool {
    headers
        .and_then(|h| h.get("x-claude-code-request-class"))
        .is_some_and(|v| v.as_bytes() == b"auxiliary")
        || SIDE_REQUEST_PHRASES.iter().any(|p| prompt.contains(p))
}

/// The pin key and TTL for this request, when its router keeps session
/// affinity and the request names a session.
fn session_affinity_key(
    router_entry: &ResourceEntry<Model>,
    semantic: &Semantic,
    routing: RoutingRequest<'_>,
    session: SessionRequest<'_>,
) -> Option<(String, std::time::Duration)> {
    let affinity = semantic.session_affinity.as_ref().filter(|a| a.enabled)?;
    let session_id = crate::session_id::resolve(routing.headers?, session.metadata)?;
    Some((
        crate::session_affinity::pin_key(&router_entry.id, routing.api_key_id, &session_id),
        affinity.ttl(),
    ))
}

/// The route `pin` still holds: one whose target is the pinned model,
/// the pinned route's own name first. `None` once no route targets it.
fn pinned_route<'a>(
    snapshot: &AisixSnapshot,
    routes: &[&'a SemanticRoute],
    pin: &Pin,
) -> Option<&'a SemanticRoute> {
    let targets_pin = |route: &&SemanticRoute| {
        snapshot
            .models
            .get_by_name(&route.target_ref(snapshot))
            .is_some_and(|e| e.id == pin.target_id)
    };
    routes
        .iter()
        .copied()
        .find(|r| r.name == pin.route && targets_pin(r))
        .or_else(|| routes.iter().copied().find(targets_pin))
}

/// Dispatch the winning route or use the authorized default when its
/// target is unavailable.
#[allow(clippy::too_many_arguments)]
fn serve_route(
    state: &ProxyState,
    snapshot: &AisixSnapshot,
    router: &Model,
    routing: RoutingRequest<'_>,
    route: &SemanticRoute,
    default_target: &DefaultTarget<'_>,
    score: Option<f64>,
    pinned: bool,
) -> Result<SemanticDispatch, ProxyError> {
    let eligible = select_eligible(
        state,
        snapshot,
        router,
        routing,
        &route.target_ref(snapshot),
        Some(default_target),
    )
    .inspect_err(|_| note_unserved(score, pinned))?;
    // `x-aisix-route` reports the route that actually served the request:
    // a winner displaced by its target's gates is a fall-through to
    // `default`, not a served route.
    let name = (!eligible.fell_back).then(|| route.name.clone());
    crate::attribution::note_semantic_decision(SemanticAccessLog {
        route: name.clone(),
        score,
        fallback: eligible
            .fell_back
            .then_some(SemanticFallback::TargetUnavailable),
        pinned,
    });
    Ok(eligible.into_dispatch(name))
}

/// Record a route that was decided on and whose request nothing could serve.
fn note_unserved(score: Option<f64>, pinned: bool) {
    crate::attribution::note_semantic_decision(SemanticAccessLog {
        route: None,
        score,
        fallback: Some(SemanticFallback::TargetUnavailable),
        pinned,
    });
}

/// Text blocks a client injects into a user turn beside the human ask, as
/// `(opening, closing)` delimiters, lowercase: they match case-insensitively.
#[derive(Clone, Copy)]
pub(crate) struct InjectedBlocks(&'static [(&'static str, &'static str)]);

const REMINDER: (&str, &str) = ("<system-reminder>", "</system-reminder>");

/// What Codex puts in user turns of its own: the AGENTS.md instructions,
/// environment context, plugin hints and the skills a prompt names.
const CODEX_BLOCKS: [(&str, &str); 7] = [
    REMINDER,
    ("<skill>", "</skill>"),
    ("<environment_context>", "</environment_context>"),
    ("<recommended_plugins>", "</recommended_plugins>"),
    ("<user_instructions>", "</user_instructions>"),
    (
        "<environments_instructions>",
        "</environments_instructions>",
    ),
    ("# agents.md instructions for ", "</instructions>"),
];

impl InjectedBlocks {
    /// The blocks the calling client injects: Codex's own besides the
    /// `<system-reminder>` every caller's turns are cleared of.
    pub(crate) fn of(headers: Option<&HeaderMap>) -> Self {
        if headers.is_some_and(crate::session_id::is_codex_request) {
            Self(&CODEX_BLOCKS)
        } else {
            Self(std::slice::from_ref(&REMINDER))
        }
    }
}

/// The text a semantic router classifies: the newest user turn that has
/// human text. A turn's human text is its text parts, with every complete
/// injected block removed — agent harnesses inject those as ordinary text
/// beside the live ask, and a turn holding only tool results, images or
/// injected blocks has none, so the walk moves on to the turn before it.
/// Empty when no turn has any.
///
/// `user_turns` yields each user turn's text parts, newest turn first. The
/// per-protocol readers ([`chat_prompt`], [`anthropic_prompt`],
/// [`responses_prompt`]) decide what a user turn and a text part are.
pub(crate) fn classification_text<'a, T, P>(user_turns: T, blocks: InjectedBlocks) -> String
where
    T: IntoIterator<Item = P>,
    P: IntoIterator<Item = &'a str>,
{
    for parts in user_turns {
        // Part by part: a client injects a block whole, so one that opens in
        // the user's own words does not close in the next part.
        let text = parts
            .into_iter()
            .map(|part| strip_blocks(part, blocks))
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if !text.is_empty() {
            return text;
        }
    }
    String::new()
}

/// `text` without its complete injected blocks, the pieces around them
/// trimmed and joined by a space. The delimiters match case-insensitively;
/// an opening delimiter with no closing one after it is not a block and
/// stays. A literal scan rather than a regex: this runs on caller-controlled
/// input before routing, and every cursor only moves forward.
fn strip_blocks(text: &str, InjectedBlocks(blocks): InjectedBlocks) -> String {
    // ASCII lowering keeps every byte offset, so positions found in it
    // index `text` directly.
    let lowered = text.to_ascii_lowercase();
    // Each kind's next opening at or after the cursor; `None` once the
    // kind can no longer form a block.
    let mut next_open: Vec<Option<usize>> =
        blocks.iter().map(|(open, _)| lowered.find(open)).collect();
    let mut kept: Vec<&str> = Vec::new();
    let mut keep_from = 0;
    let mut cursor = 0;
    loop {
        for (slot, (open, _)) in next_open.iter_mut().zip(blocks) {
            if slot.is_some_and(|at| at < cursor) {
                *slot = lowered[cursor..].find(open).map(|at| cursor + at);
            }
        }
        let Some((kind, start)) = next_open
            .iter()
            .enumerate()
            .filter_map(|(kind, at)| Some((kind, (*at)?)))
            .min_by_key(|&(_, at)| at)
        else {
            break;
        };
        let (open, close) = blocks[kind];
        let body = start + open.len();
        match lowered[body..].find(close) {
            Some(end) => {
                kept.push(text[keep_from..start].trim());
                keep_from = body + end + close.len();
                cursor = keep_from;
            }
            // No closing delimiter anywhere after this opening, so no
            // later opening of the kind can close either.
            None => next_open[kind] = None,
        }
    }
    kept.push(text[keep_from..].trim());
    kept.retain(|piece| !piece.is_empty());
    kept.join(" ")
}

/// [`classification_text`] of a Chat Completions request: its `user`
/// messages, their string content or the `text` parts of an array content.
pub(crate) fn chat_prompt(req: &aisix_gateway::ChatFormat, blocks: InjectedBlocks) -> String {
    classification_text(
        req.messages
            .iter()
            .rev()
            .filter(|m| m.role == aisix_gateway::Role::User)
            .map(|m| -> Vec<&str> {
                match (&m.content, &m.content_blocks) {
                    (Some(text), _) => vec![text.as_str()],
                    (None, Some(blocks)) => text_parts(blocks, "text").collect(),
                    (None, None) => Vec::new(),
                }
            }),
        blocks,
    )
}

/// [`classification_text`] of an Anthropic Messages body: its `user`
/// messages, their string content or their `text` blocks (a `tool_result`
/// block is not text). The top-level `system` is never classified.
pub(crate) fn anthropic_prompt(body: &serde_json::Value, blocks: InjectedBlocks) -> String {
    let messages = body
        .get("messages")
        .and_then(serde_json::Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    classification_text(
        messages
            .iter()
            .rev()
            .filter(|m| m.get("role").and_then(serde_json::Value::as_str) == Some("user"))
            .map(|m| content_text_parts(m.get("content"), "text")),
        blocks,
    )
}

/// [`classification_text`] of a Responses body: a string `input` is the one
/// user turn; in an array `input`, the `message` items with role `user` are,
/// read through their `input_text` parts. Every other item type — a
/// `function_call_output` included — is not a user turn, and `instructions`
/// is never classified.
pub(crate) fn responses_prompt(body: &serde_json::Value, blocks: InjectedBlocks) -> String {
    match body.get("input") {
        Some(serde_json::Value::String(text)) => classification_text([[text.as_str()]], blocks),
        Some(serde_json::Value::Array(items)) => classification_text(
            items
                .iter()
                .rev()
                .filter(|item| {
                    item.get("type")
                        .and_then(serde_json::Value::as_str)
                        .is_none_or(|t| t == "message")
                        && item.get("role").and_then(serde_json::Value::as_str) == Some("user")
                })
                .map(|item| content_text_parts(item.get("content"), "input_text")),
            blocks,
        ),
        _ => String::new(),
    }
}

fn content_text_parts<'a>(
    content: Option<&'a serde_json::Value>,
    part_type: &'static str,
) -> Vec<&'a str> {
    match content {
        Some(serde_json::Value::String(text)) => vec![text.as_str()],
        Some(serde_json::Value::Array(parts)) => text_parts(parts, part_type).collect(),
        _ => Vec::new(),
    }
}

fn text_parts<'a>(
    parts: &'a [serde_json::Value],
    part_type: &'static str,
) -> impl Iterator<Item = &'a str> + 'a {
    parts
        .iter()
        .filter(move |p| p.get("type").and_then(serde_json::Value::as_str) == Some(part_type))
        .filter_map(|p| p.get("text").and_then(serde_json::Value::as_str))
}

fn note_decision(route: Option<String>, score: Option<f64>, fallback: Option<SemanticFallback>) {
    crate::attribution::note_semantic_decision(SemanticAccessLog {
        route,
        score,
        fallback,
        pinned: false,
    });
}

/// The embedding decision: embed the prompt, score it against every
/// route's examples. `Err` when the embedding could not be computed, which
/// the caller answers with `on_embedding_failure`.
async fn decide_by_embedding(
    state: &ProxyState,
    snapshot: &AisixSnapshot,
    router_entry: &ResourceEntry<Model>,
    semantic: &Semantic,
    routes: &[&SemanticRoute],
    prompt: &str,
    request_id: &str,
) -> Result<Pick, DecisionFailure> {
    // Resolve the embedding model + its modality metadata. A dangling or
    // wrong-kind reference is a config error; degrade via the failure
    // policy rather than 500.
    let embedding_model = semantic.embedding_model_ref(snapshot);
    let found = snapshot.models.get_by_name(&embedding_model);
    let space = found.as_ref().and_then(|e| VectorSpace::of(snapshot, e));
    let (embed_entry, space) = match (found, space) {
        (Some(e), Some(space)) => (e, space),
        (other, _) => {
            tracing::warn!(
                router = %router_entry.value.display_name,
                embedding_model = %embedding_model,
                found = other.is_some(),
                "semantic router references a missing or non-embedding embedding_model; \
                 applying on_embedding_failure",
            );
            return Err(DecisionFailure::EmbeddingUnavailable);
        }
    };
    // Assemble the prompt (index 0) with every uncached example text as one
    // logical embedding batch, sent in smaller ones when the upstream refuses
    // it whole. Steady state: only the prompt is uncached.
    let mut pending: Vec<String> = Vec::new();
    for route in routes {
        for ex in &route.examples {
            if state.semantic_cache.get(&space, ex).is_none() && !pending.iter().any(|p| p == ex) {
                pending.push(ex.clone());
            }
        }
    }
    let mut to_embed: Vec<String> = Vec::with_capacity(1 + pending.len());
    to_embed.push(prompt.to_string());
    to_embed.extend(pending.iter().cloned());

    // Deadline chain for the embed sub-call: the router-level knob wins,
    // then the embedding model's own `timeout`, then the deployment
    // default — previously only the router knob applied, so a hung
    // embedding upstream stalled every semantic request unbounded.
    let embed_deadline = semantic.embedding_timeout().or_else(|| {
        crate::routing::effective_timeouts(&embed_entry.value, None, state.default_timeouts).request
    });
    let open = tokio::sync::Semaphore::new(aisix_guardrails::MAX_CONCURRENT_CALLS);
    let call = EmbedCall {
        hub: &state.hub,
        snapshot,
        embed_entry: &embed_entry,
        timeout: embed_deadline,
        request_id,
        purpose: InternalCallPurpose::SemanticRouteEmbedding,
        open: &open,
    };
    let mut answers = embed_each(&call, &to_embed).await;
    if matches!(answers.first(), Some(Err(e)) if input_too_long(e)) {
        answers[0] = embed_each(&call, &[both_ends(prompt)]).await.remove(0);
    }

    let mut vectors = Vec::with_capacity(answers.len());
    let mut failed = None;
    for (i, answer) in answers.into_iter().enumerate() {
        match answer {
            Ok(vector) => {
                let vector = Arc::new(vector);
                // An example stays embedded even when the decision fails.
                if let Some(example) = i.checked_sub(1).and_then(|i| pending.get(i)) {
                    state
                        .semantic_cache
                        .insert(&space, example, Arc::clone(&vector));
                }
                vectors.push(vector);
            }
            Err(e) => {
                failed.get_or_insert(e);
            }
        }
    }
    if let Some(e) = failed {
        let failure = DecisionFailure::of_embedding_error(&e);
        tracing::warn!(
            router = %router_entry.value.display_name,
            reason = %failure,
            error = %embed_failure_text(&e),
            "semantic embedding call failed; applying on_embedding_failure",
        );
        return Err(failure);
    }
    let prompt_vec = vectors
        .first()
        .expect("embed_each answers for the prompt, the first text");

    let route_vecs: Vec<Vec<Arc<Vec<f32>>>> = routes
        .iter()
        .map(|route| {
            route
                .examples
                .iter()
                .filter_map(|ex| state.semantic_cache.get(&space, ex))
                .collect()
        })
        .collect();

    let decision = decide(semantic, routes, prompt_vec, &route_vecs);
    // The winner's score, or with no winner the closest miss: the number an
    // operator tunes a threshold against.
    let score = match decision.winner {
        Some(i) => decision.scores.get(i).copied(),
        None => decision.scores.iter().copied().reduce(f32::max),
    };
    Ok(Pick {
        winner: decision.winner,
        score: score.map(log_score),
        miss: decision
            .winner
            .is_none()
            .then_some(SemanticFallback::NoMatch),
    })
}

/// A cosine score as the access log writes it. Widening an `f32` exposes
/// its binary representation (`0.8` becomes `0.800000011920929`), which
/// reads as precision the score does not have.
fn log_score(score: f32) -> f64 {
    (f64::from(score) * 1e6).round() / 1e6
}

/// Endpoint a `typesafe` Provider Key reaches when it sets no `api_base`.
pub(crate) const TYPESAFE_DEFAULT_API_BASE: &str = "https://api.typesafe.ai";

/// The one question every classifier call asks. The wording is the one the
/// classifier mode was validated with; change it only against a fresh
/// evaluation.
const CLASSIFIER_QUESTION: &str = "route";
const CLASSIFIER_INSTRUCTIONS: &str =
    "Which route should handle this user request to an AI assistant?";
const GEMINI_DECISION_MODEL: &str = "gemini-decision-1";
const NO_MATCH: &str = "no_match";

#[derive(serde::Serialize)]
struct ClassifierRequest<'a> {
    #[serde(flatten)]
    input: ClassifierInput<'a>,
    model: &'a str,
    questions: ClassifierQuestions<'a>,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum ClassifierInput<'a> {
    State(&'a str),
    Input(&'a str),
}

#[derive(serde::Serialize)]
struct ClassifierQuestions<'a> {
    route: ClassifierChoice<'a>,
}

#[derive(serde::Serialize)]
struct ClassifierChoice<'a> {
    r#type: &'static str,
    instructions: &'static str,
    criteria: Criteria<'a>,
}

/// The authorized routes in configured order. A choice of one says nothing
/// about the prompt, so a single route is paired with a miss: always for
/// Gemini Decision, which requires two options, and for Jev when the caller
/// may use the default a miss is served by.
#[derive(Clone, Copy)]
struct Criteria<'a> {
    routes: &'a [&'a SemanticRoute],
    kind: ClassifierType,
    default_authorized: bool,
}

impl Criteria<'_> {
    fn has_no_match(&self) -> bool {
        self.routes.len() == 1
            && (self.kind == ClassifierType::GeminiDecision || self.default_authorized)
    }

    /// The miss's option key, apart from the one route's own name.
    fn no_match_key(&self) -> &'static str {
        if self.kind == ClassifierType::Jev && self.routes.iter().any(|r| r.name == NO_MATCH) {
            "no_match_other"
        } else {
            NO_MATCH
        }
    }
}

impl serde::Serialize for Criteria<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let has_no_match = self.has_no_match();
        let mut map = s.serialize_map(Some(self.routes.len() + usize::from(has_no_match)))?;
        for (index, route) in self.routes.iter().enumerate() {
            let description = route.description.as_deref().unwrap_or_default();
            match self.kind {
                ClassifierType::Jev => map.serialize_entry(&route.name, description)?,
                ClassifierType::GeminiDecision => map.serialize_entry(
                    &gemini_option_key(index),
                    &format!("{}: {description}", route.name),
                )?,
            }
        }
        if has_no_match {
            map.serialize_entry(
                self.no_match_key(),
                "The request does not fit the offered route.",
            )?;
        }
        map.end()
    }
}

// Gemini sorts the option keys by UTF-8 bytes before scoring them.
fn gemini_option_key(index: usize) -> String {
    format!("route_{index:03}")
}

#[derive(serde::Deserialize)]
struct ClassifierResponse {
    #[serde(default)]
    answers: std::collections::HashMap<String, ClassifierAnswer>,
}

#[derive(serde::Deserialize)]
struct ClassifierAnswer {
    choice: String,
    confidence: f64,
}

/// Ask the classifier which route fits `prompt`. Returns the index of the
/// route it picked and its confidence. The supplemental miss choice returns
/// no route.
/// Every way the call can fail comes back as `Err` with a reason for the
/// log, and the caller applies `classifier.on_failure`.
///
/// Detached, like the embedding sub-call: it is a call the GATEWAY decided
/// to make, not one the caller addressed, so it is recorded as the
/// request's child usage event rather than as its target.
/// The start and the end of a prompt the deciding model refused for its
/// length, where what it asks for is most likely said: short enough for a
/// model of a few hundred tokens, and never more than half of what was refused.
fn both_ends(prompt: &str) -> String {
    const END_CHARS: usize = 1000;
    let chars = prompt.chars().count();
    let keep = END_CHARS.min(chars / 4);
    let at = |n: usize| {
        prompt
            .char_indices()
            .nth(n)
            .map_or(prompt.len(), |(i, _)| i)
    };
    format!("{}\n{}", &prompt[..at(keep)], &prompt[at(chars - keep)..])
}

async fn classify(
    snapshot: &AisixSnapshot,
    routes: &[&SemanticRoute],
    classifier: &SemanticClassifier,
    prompt: &str,
    request_id: &str,
    client: Option<&crate::client_ip::ClientContext>,
    default_authorized: bool,
) -> Result<(Option<usize>, f64), (DecisionFailure, String)> {
    let started = Instant::now();
    let mut asked = Cow::Borrowed(prompt);
    let mut timeout = classifier.timeout();
    loop {
        let mut too_long = false;
        let answer = crate::attribution::detached(classify_inner(
            snapshot,
            routes,
            classifier,
            &asked,
            request_id,
            client,
            default_authorized,
            timeout,
            &mut too_long,
        ))
        .await;
        if !too_long || matches!(asked, Cow::Owned(_)) {
            return answer;
        }
        asked = Cow::Owned(both_ends(prompt));
        timeout = classifier.timeout().saturating_sub(started.elapsed());
    }
}

/// What a classifier call goes out on: a direct model when the classifier
/// names one by `model_id`, else the inline Provider Key and model name.
struct ClassifierTarget {
    pk: Arc<ResourceEntry<aisix_core::ProviderKey>>,
    model: Option<Arc<ResourceEntry<Model>>>,
    upstream_model: String,
}

fn classifier_target(
    snapshot: &AisixSnapshot,
    classifier: &SemanticClassifier,
) -> Result<ClassifierTarget, String> {
    let (pk, model) = match classifier.model_id.as_deref() {
        Some(id) => {
            let entry = snapshot
                .models
                .get_by_id(id)
                .ok_or_else(|| format!("classifier model_id {id:?} matches no model"))?;
            let m = &entry.value;
            if m.is_routing() || m.is_semantic() || m.is_ensemble() || m.is_embedding() {
                return Err(format!(
                    "classifier model {:?} is not a direct model",
                    m.display_name
                ));
            }
            if classifier.r#type == ClassifierType::GeminiDecision
                && (m.display_name.contains('*')
                    || m.provider.as_deref() != Some("google")
                    || m.model_name.as_deref() != Some(GEMINI_DECISION_MODEL))
            {
                return Err(format!(
                    "classifier model {:?} must have provider google, model_name {GEMINI_DECISION_MODEL}, and a non-wildcard alias",
                    m.display_name
                ));
            }
            let pk =
                crate::dispatch::resolve_provider_key(snapshot, m).map_err(|e| e.to_string())?;
            (pk, Some(entry))
        }
        None if classifier.r#type == ClassifierType::GeminiDecision => {
            return Err("the Gemini Decision classifier requires model_id".to_owned());
        }
        None => {
            let pk = snapshot
                .provider_keys
                .get_by_id(&classifier.provider_key_id)
                .ok_or_else(|| {
                    format!(
                        "classifier provider_key_id {:?} matches no provider key",
                        classifier.provider_key_id
                    )
                })?;
            crate::dispatch::require_resolved(&pk.value).map_err(|e| e.to_string())?;
            (pk, None)
        }
    };
    let provider = match classifier.r#type {
        ClassifierType::Jev => TYPESAFE_PROVIDER,
        ClassifierType::GeminiDecision => "google",
    };
    if pk.value.provider != provider {
        return Err(format!(
            "classifier provider key {:?} has provider {:?}, expected {provider:?}",
            pk.value.display_name, pk.value.provider
        ));
    }
    let upstream_model = match &model {
        Some(entry) => {
            crate::dispatch::require_api_key(&pk.value, &entry.value).map_err(|e| e.to_string())?;
            crate::dispatch::require_upstream_model(&entry.value)
                .map_err(|e| e.to_string())?
                .to_string()
        }
        None => classifier.model.clone(),
    };
    Ok(ClassifierTarget {
        pk,
        model,
        upstream_model,
    })
}

fn classifier_headers(
    target: &ClassifierTarget,
    kind: ClassifierType,
    request_id: &str,
    client: Option<&crate::client_ip::ClientContext>,
) -> Result<reqwest::header::HeaderMap, String> {
    use reqwest::header::{HeaderName, HeaderValue};
    let pk = &target.pk.value;
    let ctx = match (&target.model, client) {
        (Some(model), Some(client)) => {
            crate::dispatch::upstream_header_ctx(pk, &target.pk.id, &model.value, &model.id, client)
        }
        _ => aisix_gateway::UpstreamHeaderContext::from_overrides(pk.request.as_ref()),
    };
    if kind == ClassifierType::GeminiDecision {
        return crate::gemini::native::request_headers(&pk.api_key, request_id, &ctx)
            .map_err(|e| e.to_string());
    }
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {}", pk.api_key))
            .map_err(|_| "classifier api key contains invalid header chars".to_owned())?,
    );
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    if target.model.is_none() {
        return Ok(headers);
    }
    if let Ok(id) = HeaderValue::from_str(request_id) {
        headers.insert(HeaderName::from_static("x-aisix-request-id"), id);
    }
    aisix_gateway::apply_request_headers(&mut headers, &ctx, "authorization");
    Ok(headers)
}

#[allow(clippy::too_many_arguments)]
async fn classify_inner(
    snapshot: &AisixSnapshot,
    routes: &[&SemanticRoute],
    classifier: &SemanticClassifier,
    prompt: &str,
    request_id: &str,
    client: Option<&crate::client_ip::ClientContext>,
    default_authorized: bool,
    timeout: Duration,
    // Set when the classifier refused the prompt for its length.
    too_long: &mut bool,
) -> Result<(Option<usize>, f64), (DecisionFailure, String)> {
    use DecisionFailure::{ClassifierInvalidResponse, ClassifierUnavailable, ClassifierUpstream};
    let target =
        classifier_target(snapshot, classifier).map_err(|msg| (ClassifierUnavailable, msg))?;
    let pk = &target.pk.value;
    let kind = classifier.r#type;
    let criteria = Criteria {
        routes,
        kind,
        default_authorized,
    };
    let body = serde_json::to_vec(&ClassifierRequest {
        input: match kind {
            ClassifierType::Jev => ClassifierInput::State(prompt),
            ClassifierType::GeminiDecision => ClassifierInput::Input(prompt),
        },
        model: &target.upstream_model,
        questions: ClassifierQuestions {
            route: ClassifierChoice {
                r#type: "choice",
                instructions: CLASSIFIER_INSTRUCTIONS,
                criteria,
            },
        },
    })
    .map_err(|e| {
        (
            ClassifierUnavailable,
            format!("encoding the classifier request: {e}"),
        )
    })?;
    let body = match &target.model {
        Some(_) => crate::decisions::apply_body_overrides(pk, bytes::Bytes::from(body))
            .map_err(|e| (ClassifierUnavailable, e.to_string()))?,
        None => bytes::Bytes::from(body),
    };
    let headers = classifier_headers(&target, kind, request_id, client)
        .map_err(|msg| (ClassifierUnavailable, msg))?;

    let client = crate::http_client::client_for(pk.upstream_connection().as_ref());
    let (request, operation) = match kind {
        ClassifierType::Jev => (
            client.post(crate::decisions::typesafe_systemone_url(pk)),
            crate::operation::SYSTEMONE.operation,
        ),
        ClassifierType::GeminiDecision => (
            client.post(
                crate::gemini::native::decisions_endpoint(pk)
                    .map_err(|e| (ClassifierUnavailable, e.to_string()))?,
            ),
            crate::operation::DECISIONS.operation,
        ),
    };
    let mut child = crate::attribution::begin_internal_call(internal_call(
        InternalCallPurpose::SemanticRouteDecision,
        operation,
        target.model.as_deref(),
        &target.pk,
    ));
    let sent = request
        .headers(headers)
        .timeout(timeout)
        .body(body)
        .send()
        .await;
    let dispatched = sent.is_ok();
    if let Ok(resp) = &sent {
        aisix_gateway::note_upstream_response(resp.headers());
    }
    // A refusal's body is read only for whether it is about the length: the
    // router falls back on the status.
    let read = match sent {
        Ok(resp) if resp.status().is_success() => {
            let status = resp.status();
            resp.bytes().await.map(|bytes| (status, bytes))
        }
        Ok(resp) => {
            let status = resp.status();
            *too_long = match status.as_u16() {
                413 => true,
                400 | 422 => {
                    let body = aisix_gateway::read_body_capped(
                        resp,
                        aisix_gateway::MAX_UPSTREAM_ERROR_BODY_BYTES,
                    )
                    .await;
                    aisix_guardrails::says_input_too_long(&String::from_utf8_lossy(&body.bytes))
                }
                _ => false,
            };
            Ok((status, bytes::Bytes::new()))
        }
        Err(e) => Err(e),
    };
    let mut call = child.settle();
    call.dispatched = dispatched;
    let (status, bytes) = match read {
        Ok(read) => read,
        Err(e) => {
            let (failure, message) = DecisionFailure::of_classifier_transport(&e);
            let (code, class) = if e.is_timeout() {
                (504, "timeout")
            } else {
                (502, "transport")
            };
            call.status_code = code;
            call.error_class = class.to_owned();
            call.error_message = crate::attempt::sanitize_error_message(&message);
            child.record(call);
            return Err((failure, message));
        }
    };
    call.status_code = status.as_u16();
    if !status.is_success() {
        let message = format!("classifier returned HTTP {}", status.as_u16());
        call.error_class = "upstream_status".to_owned();
        call.error_message = message.clone();
        child.record(call);
        return Err((ClassifierUpstream, message));
    }
    // Record upstream usage even if the answer cannot be used for routing.
    let parsed = serde_json::from_slice::<serde_json::Value>(&bytes).ok();
    if let Some(doc) = &parsed {
        let usage = match kind {
            ClassifierType::Jev => crate::decisions_convert::systemone_usage(doc),
            ClassifierType::GeminiDecision => crate::decisions_convert::gemini_decisions_usage(doc),
        }
        .unwrap_or_default();
        call.prompt_tokens = usage.input;
        call.completion_tokens = usage.output;
        call.total_tokens = usage.upstream_total;
        call.provider_request_id = crate::usage_attr::provider_response_id(doc);
        call.provider_model_version = crate::chat::sanitize_tag(
            doc.get("model")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        );
    }
    child.record(call);
    // Neither error below repeats what the classifier answered: its
    // response can quote the prompt it was sent (`state`), and these
    // errors end up on the router's warn line.
    let mut parsed: ClassifierResponse = serde_json::from_slice(&bytes).map_err(|e| {
        (
            ClassifierInvalidResponse,
            format!(
                "classifier response is not the expected shape (line {} column {})",
                e.line(),
                e.column()
            ),
        )
    })?;
    let answer = parsed.answers.remove(CLASSIFIER_QUESTION).ok_or((
        ClassifierInvalidResponse,
        "classifier response carries no answer to the routing question".to_owned(),
    ))?;
    if criteria.has_no_match() && answer.choice == criteria.no_match_key() {
        return Ok((None, answer.confidence));
    }
    let picked = routes
        .iter()
        .enumerate()
        .position(|(index, route)| match kind {
            ClassifierType::Jev => route.name == answer.choice,
            ClassifierType::GeminiDecision => gemini_option_key(index) == answer.choice,
        })
        .ok_or((
            ClassifierInvalidResponse,
            "classifier picked a choice that is not one of the offered routes".to_owned(),
        ))?;
    Ok((Some(picked), answer.confidence))
}

/// A route, default or failure target, resolved: a model group is
/// dispatched through its own members, anything else as the one attempt.
enum Candidate {
    Direct(Arc<ResourceEntry<Model>>),
    Group(Arc<ResourceEntry<Model>>),
}

impl Candidate {
    fn model(&self) -> &Model {
        match self {
            Self::Direct(entry) | Self::Group(entry) => &entry.value,
        }
    }
}

/// The target named `alias`, or `None` when the configuration cannot serve
/// it: a row the loader rejected, a dangling reference in a resources file, or
/// a kind a router does not dispatch to. Named in the log, throttled as the
/// health exclusions are.
fn candidate_for_target(
    state: &ProxyState,
    snapshot: &AisixSnapshot,
    router: &Model,
    alias: &str,
) -> Option<Candidate> {
    let reason = match snapshot.models.get_by_name(alias) {
        None => "model_not_configured",
        Some(entry) if entry.value.is_routing() => return Some(Candidate::Group(entry)),
        Some(entry)
            if entry.value.is_ensemble()
                || entry.value.is_semantic()
                || entry.value.is_embedding() =>
        {
            "model_kind_not_dispatchable"
        }
        Some(entry)
            if entry
                .value
                .provider_key_id
                .as_deref()
                .is_some_and(|id| snapshot.provider_keys.get_by_id(id).is_some()) =>
        {
            return Some(Candidate::Direct(entry));
        }
        Some(_) => "provider_key_not_configured",
    };
    if state
        .runtime_status
        .should_log_exclusion(&router.display_name, alias, reason)
    {
        tracing::warn!(
            router = %router.display_name,
            target_model = alias,
            reason,
            "semantic target excluded before dispatch",
        );
    }
    None
}

/// The target [`select_eligible`] picked.
struct Eligible {
    attempts: Vec<AttemptModel>,
    group: Option<Arc<ResourceEntry<Model>>>,
    /// Id of the picked target: the direct model, or the model group.
    target_id: String,
    /// Whether the fallback displaced the primary.
    fell_back: bool,
}

impl Eligible {
    /// The dispatch, with its target recorded as the request's
    /// `route_target_model_id`.
    fn into_dispatch(self, route: Option<String>) -> SemanticDispatch {
        crate::attribution::note_route_target(&self.target_id);
        SemanticDispatch {
            attempts: self.attempts,
            route,
            group: self.group,
        }
    }
}

/// Pick the dispatchable target among `{primary, fallback}` — the
/// semantic single-winner analogue of the group filter
/// (`routing::targets_allowed_for_ip` + `filter_attempt_models`):
///
/// - a target the configuration cannot serve is dropped, and with none left
///   the request fails as a configuration error;
/// - the target's client-IP allowlist is a HARD gate: an excluded
///   candidate is dropped, and with every candidate excluded the caller
///   gets the same 403 as the entry gate, naming only the alias they
///   addressed (`routing.rs` does the same for all-excluded groups, so
///   a router never becomes a probe for which members exist);
/// - a direct target's provider-key budget is a HARD gate too: with every
///   candidate excluded by it, the caller gets the budget's own answer;
/// - a direct target's health (request-path cooldown / background-unhealthy)
///   is a SOFT preference: prefer an available candidate, but with none
///   available dispatch the first direct candidate anyway — the router has
///   no `when_all_unavailable` knob, and the semantically-right target
///   beats failing the request on an advisory signal;
/// - a model-group target is available when it selects at least one member
///   for this request, through the same selection a caller addressing the
///   group gets (its strategy, member allowlists and budgets, health and
///   `when_all_unavailable`). A group that selects none is passed over, and
///   when nothing else can serve, its refusal is the answer. It is resolved
///   only once it is reached, so a group that does not serve keeps its
///   balancing state untouched.
fn select_eligible(
    state: &ProxyState,
    snapshot: &AisixSnapshot,
    router: &Model,
    routing: RoutingRequest<'_>,
    primary: &str,
    fallback: Option<&DefaultTarget<'_>>,
) -> Result<Eligible, ProxyError> {
    let mut candidates: Vec<(Candidate, bool)> = Vec::with_capacity(2);
    candidates.extend(
        candidate_for_target(state, snapshot, router, primary).map(|target| (target, false)),
    );
    if let Some(default) = fallback.filter(|default| default.alias != primary) {
        if default.authorized {
            candidates.extend(
                candidate_for_target(state, snapshot, router, default.alias)
                    .map(|target| (target, true)),
            );
        } else if let Some(crate::routing::TargetFilter::Gemini(admits)) = routing.target_filter {
            // An ACL-denied default may still affect Gemini's compatibility
            // with a Chat cache entry keyed on the router alias.
            if let Some(entry) = snapshot
                .models
                .get_by_name(default.alias)
                .filter(|entry| entry.value.ip_allowed(routing.source_ip))
            {
                admits(&entry.value);
            }
        }
    }
    if candidates.is_empty() {
        // The log names the targets; the caller addressed only the router.
        return Err(ProxyError::Bridge(aisix_gateway::BridgeError::Config(
            "no semantic routing target has both its model and its provider key configured".into(),
        )));
    }
    candidates.retain(|(candidate, fell_back)| {
        let allowed = candidate.model().ip_allowed(routing.source_ip);
        if !allowed {
            tracing::debug!(
                router = %router.display_name,
                target = %candidate.model().display_name,
                fallback = fell_back,
                "semantic target excluded by its allowed_cidrs",
            );
        }
        allowed
    });
    if candidates.is_empty() {
        return Err(ProxyError::ModelIpRestricted(router.display_name.clone()));
    }
    if let Some(filter) = routing.target_filter {
        candidates.retain(|(candidate, _)| match candidate {
            Candidate::Direct(entry) => filter.admits(snapshot, &entry.value),
            Candidate::Group(_) => true,
        });
        if candidates.is_empty() {
            return Err(filter.unavailable());
        }
    }
    // A candidate on a provider key whose budget is exhausted is excluded
    // as hard as one outside its allowlist. A group carries no provider
    // key: its members are judged when it selects them.
    let owned_gate;
    let gate = match routing.budget {
        Some(gate) => gate,
        None => {
            owned_gate = crate::budget::gate(state, snapshot);
            &owned_gate
        }
    };
    let mut refusal: Option<ProxyError> = None;
    candidates.retain(|(candidate, fell_back)| {
        let Candidate::Direct(entry) = candidate else {
            return true;
        };
        match gate.check_model(
            snapshot,
            &entry.value,
            &[Some(&router.tags)],
            routing.client,
        ) {
            Ok(()) => true,
            Err(err) => {
                tracing::debug!(
                    router = %router.display_name,
                    target = %entry.value.display_name,
                    fallback = fell_back,
                    error = %err,
                    "semantic target excluded by its provider key's budget",
                );
                if !matches!(refusal, Some(ProxyError::BudgetExceeded(_))) {
                    refusal = Some(err);
                }
                false
            }
        }
    });
    if let (true, Some(err)) = (candidates.is_empty(), refusal) {
        return Err(err);
    }

    let mut group_refusal: Option<ProxyError> = None;
    let mut picked: Option<(usize, Vec<AttemptModel>)> = None;
    for (i, (candidate, _)) in candidates.iter().enumerate() {
        match candidate {
            Candidate::Direct(entry) => {
                let stale_after = crate::health::stale_after(&entry.value);
                if matches!(
                    state
                        .runtime_status
                        .status_with_stale(&entry.id, stale_after)
                        .status,
                    crate::RuntimeStatus::Healthy | crate::RuntimeStatus::NotApplicable
                ) {
                    picked = Some((i, vec![direct_attempt(entry)]));
                    break;
                }
            }
            Candidate::Group(group) => match crate::routing::resolve_attempt_models(
                &state.routing,
                &state.runtime_status,
                &state.pricing,
                snapshot,
                &group.value.display_name,
                &group.id,
                &group.value,
                crate::routing::RoutingRequest {
                    checked_ancestor_tags: Some(&router.tags),
                    ..routing
                },
            ) {
                Ok(members) => {
                    picked = Some((i, members));
                    break;
                }
                Err(err) => {
                    tracing::debug!(
                        router = %router.display_name,
                        group = %group.value.display_name,
                        error = %err,
                        "semantic group target selects no member",
                    );
                    group_refusal.get_or_insert(err);
                }
            },
        }
    }
    let picked = picked.or_else(|| {
        candidates
            .iter()
            .enumerate()
            .find_map(|(i, (c, _))| match c {
                Candidate::Direct(entry) => Some((i, vec![direct_attempt(entry)])),
                Candidate::Group(_) => None,
            })
    });
    let Some((i, attempts)) = picked else {
        // Every candidate is a group that selected nothing. Its refusal is
        // the answer, under the router's name where it names the group.
        let err = group_refusal.expect("a passed-over group recorded why");
        return Err(match err {
            ProxyError::ModelIpRestricted(_) => {
                ProxyError::ModelIpRestricted(router.display_name.clone())
            }
            other => other,
        });
    };
    let (candidate, fell_back) = candidates.swap_remove(i);
    if fell_back {
        tracing::debug!(
            router = %router.display_name,
            served = %candidate.model().display_name,
            "semantic route target unavailable; serving default",
        );
    }
    let (target_id, group) = match candidate {
        Candidate::Group(group) => (group.id.clone(), Some(group)),
        Candidate::Direct(entry) => (entry.id.clone(), None),
    };
    Ok(Eligible {
        attempts,
        group,
        target_id,
        fell_back,
    })
}

fn direct_attempt(entry: &ResourceEntry<Model>) -> AttemptModel {
    AttemptModel {
        id: entry.id.clone(),
        model: entry.value.clone(),
        priority: 0,
        weight: 1,
    }
}

/// Why [`embed_texts`] produced no vectors.
#[derive(Debug)]
pub(crate) enum EmbedTextsError {
    /// The call could not be made, or it failed: the embedding model's
    /// configuration, transport, a timeout, or an upstream error answer.
    Dispatch(ProxyError),
    /// The upstream answered 2xx with vectors that do not fit the request:
    /// the wrong dimension, base64 instead of floats, or the wrong count.
    /// The text names only lengths, never response content.
    UnusableResponse(String),
}

impl From<ProxyError> for EmbedTextsError {
    fn from(err: ProxyError) -> Self {
        Self::Dispatch(err)
    }
}

/// Everything about an embedding call but the texts. The deadline is a plain
/// `Option<Duration>`, applied per upstream call, rather than any one
/// feature's config type.
pub(crate) struct EmbedCall<'a> {
    pub hub: &'a aisix_gateway::Hub,
    pub snapshot: &'a AisixSnapshot,
    pub embed_entry: &'a ResourceEntry<Model>,
    pub timeout: Option<std::time::Duration>,
    pub request_id: &'a str,
    pub purpose: InternalCallPurpose,
    /// The upstream calls the caller may have open; each holds a permit.
    pub open: &'a tokio::sync::Semaphore,
}

/// One text's vector, or the failure of the call that was to give it.
pub(crate) type EmbedAnswer = Result<Vec<f32>, Arc<EmbedTextsError>>;

/// [`embed_texts`], in smaller batches when the upstream refuses `texts` in
/// one: how many inputs, and how many tokens together, an embeddings service
/// takes per request differs by service and is not known here. The batch is
/// halved until one is accepted and the rest is sent in batches of that size.
///
/// Returns one answer per text, in order. A text refused on its own for its
/// length fails alone ([`input_too_long`]). After any other failure no further
/// call is made, and the texts not embedded by then share it.
pub(crate) async fn embed_each(call: &EmbedCall<'_>, texts: &[String]) -> Vec<EmbedAnswer> {
    embed_part(call, texts, &std::sync::OnceLock::new()).await
}

fn embed_part<'a>(
    call: &'a EmbedCall<'a>,
    texts: &'a [String],
    // The failure after which no further call is made.
    failed: &'a std::sync::OnceLock<Arc<EmbedTextsError>>,
) -> futures::future::BoxFuture<'a, Vec<EmbedAnswer>> {
    Box::pin(async move {
        let mut out: Vec<EmbedAnswer> = Vec::with_capacity(texts.len());
        let mut size = texts.len();
        while out.len() < texts.len() {
            let rest = &texts[out.len()..];
            let batch = &rest[..size.min(rest.len())];
            let answered = {
                let _permit = call.open.acquire().await;
                match failed.get() {
                    Some(e) => Err(Arc::clone(e)),
                    None => embed_texts(
                        call.hub,
                        call.snapshot,
                        call.embed_entry,
                        call.timeout,
                        call.request_id,
                        call.purpose,
                        batch.to_vec(),
                    )
                    .await
                    .map_err(Arc::new),
                }
            };
            let part = match answered {
                Ok(vectors) => {
                    out.extend(vectors.into_iter().map(Ok));
                    batch.len()
                }
                Err(e) if batch.len() > 1 && refuses_request(&e) => {
                    size = batch.len().div_ceil(2);
                    continue;
                }
                Err(e) if input_too_long(&e) => {
                    out.push(Err(e));
                    // It may have been what the larger batches were refused
                    // for, so the rest starts over, in parts at a time: each
                    // can hold another such text.
                    (rest.len() - 1).div_ceil(aisix_guardrails::MAX_CONCURRENT_CALLS)
                }
                Err(e) => {
                    let _ = failed.set(Arc::clone(&e));
                    out.resize_with(texts.len(), || Err(Arc::clone(&e)));
                    break;
                }
            };
            let parts: Vec<_> = texts[out.len()..]
                .chunks(part.max(1))
                .map(|part| embed_part(call, part, failed))
                .collect();
            let mut answers =
                futures::stream::iter(parts).buffered(aisix_guardrails::MAX_CONCURRENT_CALLS);
            while let Some(part) = answers.next().await {
                out.extend(part);
            }
        }
        out
    })
}

/// The status and body text of an error the upstream answered with.
fn upstream_refusal(err: &EmbedTextsError) -> Option<(u16, &str)> {
    use aisix_gateway::BridgeError;
    match err {
        EmbedTextsError::Dispatch(ProxyError::Bridge(BridgeError::UpstreamStatus {
            status,
            message,
            ..
        })) => Some((*status, message)),
        _ => None,
    }
}

/// Whether the upstream turned the request down for what is in it, which a
/// batch that is too large is one case of. Services word it too differently to
/// tell it from the others.
fn refuses_request(err: &EmbedTextsError) -> bool {
    matches!(upstream_refusal(err), Some((400 | 413 | 422, _)))
}

/// Whether the upstream refused a text sent on its own for its length.
pub(crate) fn input_too_long(err: &EmbedTextsError) -> bool {
    match upstream_refusal(err) {
        Some((413, _)) => true,
        Some((400 | 422, message)) => aisix_guardrails::says_input_too_long(message),
        _ => false,
    }
}

/// Embed `texts` through the embedding model's bridge in one batched call,
/// returning one float vector per input in input order. The semantic cache
/// calls it directly with its one text; the semantic router and the semantic
/// guardrail through [`embed_each`].
pub(crate) async fn embed_texts(
    hub: &aisix_gateway::Hub,
    snapshot: &AisixSnapshot,
    embed_entry: &ResourceEntry<Model>,
    timeout: Option<std::time::Duration>,
    request_id: &str,
    purpose: InternalCallPurpose,
    texts: Vec<String>,
) -> Result<Vec<Vec<f32>>, EmbedTextsError> {
    // Detached: this is a dispatch the GATEWAY decided to make — for a
    // semantic guardrail, a semantic route, or the semantic cache — not one
    // the caller addressed. Two of its three callers run after the winning
    // attempt has already settled, so letting it commit the embedding model
    // to the request's attribution cell would put that model on the
    // request's own access-log line and usage event
    // (see `attribution::detached`).
    crate::attribution::detached(embed_texts_inner(
        hub,
        snapshot,
        embed_entry,
        timeout,
        request_id,
        purpose,
        texts,
    ))
    .await
}

async fn embed_texts_inner(
    hub: &aisix_gateway::Hub,
    snapshot: &AisixSnapshot,
    embed_entry: &ResourceEntry<Model>,
    timeout: Option<std::time::Duration>,
    request_id: &str,
    purpose: InternalCallPurpose,
    texts: Vec<String>,
) -> Result<Vec<Vec<f32>>, EmbedTextsError> {
    let model = &embed_entry.value;
    crate::dispatch::require_provider(model)?;
    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
    let bridge = crate::dispatch::resolve_bridge(hub, &pk_entry.value)
        .ok_or(ProxyError::ProviderUnavailable)?;
    let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();
    let dimensions = model.embedding.as_ref().map(|e| e.dimensions);
    let expected_count = texts.len();

    let req = EmbeddingRequest {
        extra: Default::default(),
        token_input: None,
        model: upstream_model,
        input_was_single: texts.len() == 1,
        input: texts,
        encoding_format: Some("float".to_string()),
        dimensions,
        input_type: None,
        embedding_types: None,
        // A vector of a text's front alone answers for text it never read. A
        // router keeps deciding by the front.
        reject_truncation: purpose != InternalCallPurpose::SemanticRouteEmbedding,
    };
    let ctx = {
        let base = crate::dispatch::bridge_ctx(
            request_id,
            &embed_entry.id,
            Arc::new(model.clone()),
            &pk_entry.id,
            Arc::new(pk_entry.value.clone()),
            None,
        );
        match timeout {
            Some(d) => base.with_deadline(d),
            None => base,
        }
    };

    // Keep this guard alive across the bridge await: if the downstream client
    // cancels the parent request while the bridge is pending, its Drop
    // records the child as cancelled before the cancel emitter takes the
    // ledger into the terminal 499 event.
    let mut child = crate::attribution::begin_internal_call(internal_call(
        purpose,
        crate::operation::EMBEDDINGS.operation,
        Some(embed_entry),
        &pk_entry,
    ));
    let response = bridge.embed(&req, &ctx).await;
    child.mark_returned(crate::attribution::observed_upstream_response());
    // Counted the way `/v1/embeddings` counts the same answer: the
    // upstream's prompt count, else its total, else a local estimate.
    let counted = match &response {
        Ok(resp) => Some(
            match crate::embeddings::reported_prompt_tokens(&resp.usage) {
                Some(reported) => (reported, false),
                None => {
                    let estimated = estimate_embedding_tokens(model, req.input).await;
                    (estimated, estimated > 0)
                }
            },
        ),
        Err(_) => None,
    };
    let mut call = child.settle();
    let resp = match response {
        Ok(resp) => {
            let (prompt_tokens, usage_estimated) = counted.unwrap_or_default();
            call.status_code = 200;
            call.prompt_tokens = prompt_tokens;
            call.usage_estimated = usage_estimated;
            call.total_tokens = resp.usage.upstream_total_tokens;
            call.provider_model_version = crate::chat::sanitize_tag(resp.model.clone());
            child.record(call);
            resp
        }
        Err(err) => {
            let err = EmbedTextsError::from(ProxyError::Bridge(err));
            if let EmbedTextsError::Dispatch(proxy_err) = &err {
                call.status_code = proxy_err.status().as_u16();
                call.error_class = crate::attempt::error_class(proxy_err).to_string();
            }
            call.error_message = crate::attempt::sanitize_error_message(&embed_failure_text(&err));
            child.record(call);
            return Err(err);
        }
    };
    let mut data = resp.data;
    data.sort_by_key(|d| d.index);
    let expected_dims = dimensions.map(|d| d as usize);
    let mut out = Vec::with_capacity(data.len());
    for obj in data {
        match obj.embedding {
            EmbeddingVector::Float(v) => {
                // Surface a wrong-dimension response explicitly instead of
                // letting cosine similarity fold the length mismatch into
                // 0.0 (which would silently route every request to default).
                if let Some(expected) = expected_dims {
                    if v.len() != expected {
                        return Err(EmbedTextsError::UnusableResponse(format!(
                            "embedding endpoint returned a vector of length {}; expected {expected}",
                            v.len(),
                        )));
                    }
                }
                out.push(v);
            }
            EmbeddingVector::Base64(_) => {
                return Err(EmbedTextsError::UnusableResponse(
                    "embedding endpoint returned base64 vectors; float vectors are required".into(),
                ));
            }
        }
    }
    if out.len() != expected_count {
        return Err(EmbedTextsError::UnusableResponse(format!(
            "embedding endpoint returned {} vectors for {} inputs",
            out.len(),
            expected_count,
        )));
    }
    Ok(out)
}

/// The local token estimate of an embedding batch the upstream reported no
/// usage for, counted off the request worker unless the input is small.
async fn estimate_embedding_tokens(model: &Model, texts: Vec<String>) -> u32 {
    let upstream_model = model.upstream_model().unwrap_or("unknown").to_owned();
    let bytes = texts
        .iter()
        .fold(0usize, |n, s| n.saturating_add(s.len()).saturating_add(3));
    crate::estimate_pool::run(bytes, move || {
        crate::token_estimate::count_texts(&upstream_model, texts.iter().map(String::as_str))
    })
    .await
}

/// One internal call as known before it goes out: what it is for, and the
/// model it calls — `None` for an inline classifier, which names no model
/// resource.
fn internal_call(
    purpose: InternalCallPurpose,
    operation: &'static str,
    model: Option<&ResourceEntry<Model>>,
    provider_key: &ResourceEntry<aisix_core::ProviderKey>,
) -> crate::attribution::InternalCall {
    let (model_id, model_name) = model
        .map(|m| (m.id.clone(), m.value.display_name.clone()))
        .unwrap_or_default();
    crate::attribution::InternalCall {
        purpose: Some(purpose),
        operation,
        model_id,
        model_name,
        model_tags: model
            .map(|entry| entry.value.tags.clone())
            .unwrap_or_default(),
        provider_key_tags: provider_key.value.tags.clone(),
        provider_key_id: provider_key.id.clone(),
        ..Default::default()
    }
}

/// What a failed [`embed_texts`] call may say on a log line.
///
/// The text embedded is a caller's prompt or a guardrail's screened input,
/// and an upstream response can quote it back, so nothing a response said
/// is kept: an error envelope keeps only its status, and a decode failure
/// only the position serde reported (its message quotes the offending
/// value). Everything else — transport, timeout, configuration — keeps
/// its full error chain.
pub(crate) fn embed_failure_text(err: &EmbedTextsError) -> String {
    use aisix_gateway::BridgeError;
    let err = match err {
        EmbedTextsError::Dispatch(err) => err,
        EmbedTextsError::UnusableResponse(message) => return message.clone(),
    };
    match err {
        ProxyError::Bridge(BridgeError::UpstreamStatus { status, .. }) => {
            format!("upstream returned HTTP {status}")
        }
        ProxyError::Bridge(BridgeError::UpstreamInBand { status, .. }) => match status {
            Some(status) => format!("upstream reported an in-band error (status {status})"),
            None => "upstream reported an in-band error".to_owned(),
        },
        ProxyError::Bridge(BridgeError::UpstreamDecode(message)) => {
            match decode_position(message) {
                Some((line, column)) => {
                    format!("upstream response could not be decoded (line {line} column {column})")
                }
                None => "upstream response could not be decoded".to_owned(),
            }
        }
        _ => aisix_guardrails::error_chain(err),
    }
}

/// The `line N column M` suffix serde_json appends to its messages. Only
/// the two numbers are taken, so nothing of the message itself survives.
fn decode_position(message: &str) -> Option<(u64, u64)> {
    let (_, position) = message.rsplit_once(" at line ")?;
    let (line, column) = position.split_once(" column ")?;
    Some((line.parse().ok()?, column.parse().ok()?))
}

#[cfg(test)]
mod embed_failure_text_tests {
    use super::*;
    use aisix_gateway::BridgeError;

    fn logged(err: BridgeError) -> String {
        embed_failure_text(&EmbedTextsError::Dispatch(ProxyError::Bridge(err)))
    }

    #[test]
    fn an_error_envelope_keeps_only_its_status() {
        let err = BridgeError::upstream_status(400, "invalid input: screened text");
        assert_eq!(logged(err), "upstream returned HTTP 400");
    }

    #[test]
    fn a_decode_failure_keeps_only_its_position() {
        let serde = serde_json::from_str::<Vec<f32>>(r#""screened text""#).unwrap_err();
        let message = format!("upstream body: {serde}");
        assert!(message.contains("screened text"), "{message}");
        assert_eq!(
            logged(BridgeError::UpstreamDecode(message)),
            "upstream response could not be decoded (line 1 column 15)"
        );
        assert_eq!(
            logged(BridgeError::UpstreamDecode(
                "error decoding response body".into()
            )),
            "upstream response could not be decoded"
        );
    }

    #[test]
    fn transport_and_configuration_errors_keep_their_text() {
        assert!(logged(BridgeError::Transport("connection refused".into()))
            .contains("connection refused"));
        let config =
            BridgeError::Config("token mint upstream returned HTTP 400: invalid_grant".into());
        assert!(logged(config).contains("invalid_grant"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::resource::ResourceEntry;

    fn semantic(json: &str) -> Semantic {
        serde_json::from_str(json).unwrap()
    }

    fn arc(v: Vec<f32>) -> Arc<Vec<f32>> {
        Arc::new(v)
    }

    fn router() -> Semantic {
        semantic(
            r#"{
                "embedding_model": "bge-m3",
                "routes": [
                    {"name": "legal", "target": "opus", "examples": ["a"], "threshold": 0.8},
                    {"name": "code",  "target": "sonnet", "examples": ["b"]}
                ],
                "default": "gpt-4o",
                "match": {"threshold": 0.5}
            }"#,
        )
    }

    /// Embedding is a dispatch the GATEWAY decides to make, and two of its
    /// three callers — a semantic guardrail's OUTPUT hook, and the semantic
    /// cache's write — run after the winning attempt has already settled.
    ///
    /// The request's attribution cell records the last target
    /// `resolve_provider_key` committed to, and the access-log line and the
    /// cancelled-request usage event both read it. So without a cell of its
    /// own, an ordinary request that happens to run a semantic guardrail
    /// would report the EMBEDDING model as the upstream it dispatched to —
    /// on the very line an operator reads to find out which member of a
    /// routing group served them (AISIX-Cloud#1571). Wrong, not merely
    /// absent, which is the worse of the two.
    #[tokio::test]
    async fn embedding_does_not_overwrite_the_caller_s_target() {
        use aisix_core::snapshot::ResourceTable;

        let embed_model: Model = serde_json::from_value(serde_json::json!({
            "display_name": "bge-m3",
            "provider": "openai",
            "model_name": "text-embedding-3-small",
            "provider_key_id": "pk-embed",
        }))
        .unwrap();
        let pk: aisix_core::ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "embed-key",
            "api_key": "sk-embed",
            "api_base": "http://127.0.0.1:1",
            "provider": "openai",
            "adapter": "openai",
        }))
        .unwrap();
        let provider_keys = ResourceTable::default();
        provider_keys.insert(ResourceEntry::new("pk-embed", pk, 1));
        let snapshot = AisixSnapshot {
            provider_keys: provider_keys.into(),
            ..Default::default()
        };
        let embed_entry = ResourceEntry::new("m-embed", embed_model, 1);

        let cell = std::sync::Arc::new(crate::attribution::RequestAttribution::default());
        crate::attribution::scope(cell.clone(), async {
            // What the CALLER addressed and the gateway dispatched to.
            let served: Model = serde_json::from_value(serde_json::json!({
                "display_name": "served-by",
                "provider": "anthropic",
                "model_name": "claude-sonnet-4",
                "provider_key_id": "pk-chat",
            }))
            .unwrap();
            crate::attribution::note_target(&served, "pk-chat");

            // An empty `Hub` means no bridge, so this fails — but only
            // AFTER `resolve_provider_key` has committed the embedding
            // target, which is the write under test.
            let err = embed_texts(
                &aisix_gateway::Hub::new(),
                &snapshot,
                &embed_entry,
                None,
                "req-embed",
                InternalCallPurpose::SemanticRouteEmbedding,
                vec!["scan me".to_string()],
            )
            .await
            .expect_err("premise: no bridge is registered, so this must fail");
            assert!(
                matches!(
                    err,
                    EmbedTextsError::Dispatch(ProxyError::ProviderUnavailable)
                ),
                "premise: it must fail at bridge resolution, i.e. after the \
                 provider key was resolved — got {err:?}",
            );

            let resolved = crate::attribution::current().expect("in scope");
            assert_eq!(resolved.upstream_model, "claude-sonnet-4");
            assert_eq!(resolved.provider, "anthropic");
            assert_eq!(resolved.provider_key_id, "pk-chat");
        })
        .await;
    }

    #[test]
    fn decide_picks_highest_route_clearing_its_threshold() {
        let s = router();
        let req = vec![1.0, 0.0];
        // legal example == request (cos 1.0 ≥ 0.8 ✓); code example orthogonal (0.0 < 0.5).
        let route_vecs = vec![vec![arc(vec![1.0, 0.0])], vec![arc(vec![0.0, 1.0])]];
        let d = decide(&s, &s.routes.iter().collect::<Vec<_>>(), &req, &route_vecs);
        assert_eq!(d.winner, Some(0));
        assert!((d.scores[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn decide_falls_through_to_default_when_none_clear() {
        let s = router();
        let req = vec![1.0, 0.0];
        // Both examples weakly aligned: legal 0.6 (< 0.8 own threshold),
        // code 0.4 (< 0.5 router threshold) → no winner.
        let route_vecs = vec![
            vec![arc(vec![0.6, 0.8])],   // cos ≈ 0.6
            vec![arc(vec![0.4, 0.917])], // cos ≈ 0.4
        ];
        let d = decide(&s, &s.routes.iter().collect::<Vec<_>>(), &req, &route_vecs);
        assert_eq!(d.winner, None);
    }

    #[test]
    fn decide_uses_router_threshold_when_route_has_no_override() {
        let s = router();
        let req = vec![1.0, 0.0];
        // code route (no override → 0.5): give it cos ≈ 0.71 (clears 0.5).
        // legal route (0.8): give it cos ≈ 0.71 (does NOT clear 0.8).
        let route_vecs = vec![vec![arc(vec![1.0, 1.0])], vec![arc(vec![1.0, 1.0])]];
        let d = decide(&s, &s.routes.iter().collect::<Vec<_>>(), &req, &route_vecs);
        assert_eq!(
            d.winner,
            Some(1),
            "only the code route clears its threshold"
        );
    }

    #[test]
    fn decide_max_aggregation_takes_best_example() {
        let s = router();
        let req = vec![1.0, 0.0];
        // legal has two examples: one orthogonal (0.0), one identical (1.0).
        // max → 1.0 clears 0.8.
        let route_vecs = vec![
            vec![arc(vec![0.0, 1.0]), arc(vec![1.0, 0.0])],
            vec![arc(vec![0.0, 1.0])],
        ];
        let d = decide(&s, &s.routes.iter().collect::<Vec<_>>(), &req, &route_vecs);
        assert_eq!(d.winner, Some(0));
        assert!((d.scores[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn failure_target_maps_each_policy() {
        let snap = AisixSnapshot::default();
        let default_policy = router();
        assert_eq!(
            failure_target(&snap, &default_policy).as_deref(),
            Some("gpt-4o")
        );

        let fail = semantic(
            r#"{"embedding_model":"e","routes":[{"name":"a","target":"m","examples":["x"]}],
                "default":"d","match":{"threshold":0.5},"on_embedding_failure":"fail"}"#,
        );
        assert!(failure_target(&snap, &fail).is_none());

        let target = semantic(
            r#"{"embedding_model":"e","routes":[{"name":"a","target":"m","examples":["x"]}],
                "default":"d","match":{"threshold":0.5},"on_embedding_failure":{"target":"safe"}}"#,
        );
        assert_eq!(failure_target(&snap, &target).as_deref(), Some("safe"));
    }

    /// The id spelling decides at both `on_embedding_failure` shapes, and
    /// resolves against the live table — so a rename of the fallback model
    /// needs no edit to the router.
    #[test]
    fn failure_target_follows_the_id_spelling() {
        let snap = AisixSnapshot::default();
        snap.models.insert(ResourceEntry::new(
            "m-safe",
            serde_json::from_str::<Model>(
                r#"{"display_name":"safe-v2","provider":"openai","model_name":"gpt-4o",
                    "provider_key_id":"11111111-1111-1111-1111-111111111111"}"#,
            )
            .unwrap(),
            1,
        ));

        let explicit = semantic(
            r#"{"embedding_model":"e","routes":[{"name":"a","target":"m","examples":["x"]}],
                "default":"d","match":{"threshold":0.5},
                "on_embedding_failure":{"target":"stale","target_id":"m-safe"}}"#,
        );
        assert_eq!(failure_target(&snap, &explicit).as_deref(), Some("safe-v2"));

        let by_default = semantic(
            r#"{"embedding_model":"e","routes":[{"name":"a","target":"m","examples":["x"]}],
                "default":"stale","default_id":"m-safe","match":{"threshold":0.5}}"#,
        );
        assert_eq!(
            failure_target(&snap, &by_default).as_deref(),
            Some("safe-v2")
        );

        // An id that resolves to nothing stands in as its own name, which
        // dispatches nowhere — what a dangling alias already does.
        let dangling = semantic(
            r#"{"embedding_model":"e","routes":[{"name":"a","target":"m","examples":["x"]}],
                "default":"d","default_id":"m-gone","match":{"threshold":0.5}}"#,
        );
        let resolved = failure_target(&snap, &dangling).unwrap();
        assert_eq!(resolved, "m-gone");
        assert!(snap.models.get_by_name(&resolved).is_none());
    }

    const GENERIC: InjectedBlocks = InjectedBlocks(&[REMINDER]);
    const CODEX: InjectedBlocks = InjectedBlocks(&CODEX_BLOCKS);

    fn strip_reminders(text: &str) -> String {
        strip_blocks(text, GENERIC)
    }

    #[test]
    fn reminder_blocks_are_removed_and_the_text_around_them_kept() {
        assert_eq!(
            strip_reminders("<system-reminder>ctx</system-reminder>\nfix the bug"),
            "fix the bug"
        );
        assert_eq!(
            strip_reminders("before <SYSTEM-REMINDER>a</System-Reminder> mid <system-reminder>b</system-reminder> after"),
            "before mid after"
        );
        assert_eq!(
            strip_reminders("<system-reminder>only</system-reminder>"),
            ""
        );
        // An opening tag nothing closes is not a block.
        assert_eq!(
            strip_reminders("<system-reminder>a</system-reminder> x <system-reminder> y"),
            "x <system-reminder> y"
        );
    }

    #[test]
    fn codex_blocks_are_removed_for_codex_callers_only() {
        let cases = [
            "<environment_context>\n  <cwd>/repo</cwd>\n</environment_context>",
            "<recommended_plugins>p</recommended_plugins>",
            "<skill>\n<name>demo</name>\n<path>skills/demo/SKILL.md</path>\nbody\n</skill>",
            "<user_instructions>u</user_instructions>",
            "<environments_instructions>e</environments_instructions>",
            "# AGENTS.md instructions for /repo\n\n<INSTRUCTIONS>\nbe terse\n</INSTRUCTIONS>",
            // The AGENTS.md opening matches whatever its case.
            "# agents.md Instructions For /repo <instructions>x</instructions>",
        ];
        for block in cases {
            let text = format!("before {block} after");
            assert_eq!(strip_blocks(&text, CODEX), "before after", "{block}");
            assert_eq!(strip_reminders(&text), text, "{block}");
        }
        // Unclosed blocks are text, and do not stop a later block from
        // being removed.
        assert_eq!(
            strip_blocks(
                "<environment_context> a <user_instructions>u</user_instructions> b",
                CODEX
            ),
            "<environment_context> a b"
        );
        assert_eq!(
            strip_blocks("# AGENTS.md instructions for /repo no end", CODEX),
            "# AGENTS.md instructions for /repo no end"
        );
        assert_eq!(
            strip_blocks(
                "<system-reminder>r</system-reminder> ask <environment_context>e</environment_context>",
                CODEX
            ),
            "ask"
        );
    }

    #[test]
    fn classification_walks_back_past_turns_without_human_text() {
        let turns: Vec<Vec<&str>> = vec![
            vec![],
            vec!["<system-reminder>r</system-reminder>"],
            vec![
                "<system-reminder>r</system-reminder>",
                "review the",
                "contract",
            ],
            vec!["older ask"],
        ];
        assert_eq!(classification_text(turns, GENERIC), "review the contract");
        assert_eq!(classification_text(Vec::<Vec<&str>>::new(), GENERIC), "");

        // A block that opens in one part does not close in another.
        let quoted: Vec<Vec<&str>> = vec![vec![
            "what does <system-reminder> do",
            "<system-reminder>r</system-reminder>",
        ]];
        assert_eq!(
            classification_text(quoted, GENERIC),
            "what does <system-reminder> do"
        );

        // A Codex turn holding only what Codex injected is skipped.
        let codex_turns: Vec<Vec<&str>> = vec![
            vec!["<environment_context>e</environment_context>"],
            vec!["the ask"],
        ];
        assert_eq!(classification_text(codex_turns.clone(), CODEX), "the ask");
        assert_eq!(
            classification_text(codex_turns, GENERIC),
            "<environment_context>e</environment_context>"
        );
    }

    #[test]
    fn injected_blocks_follow_the_caller() {
        let mut headers = HeaderMap::new();
        assert_eq!(InjectedBlocks::of(Some(&headers)).0.len(), 1);
        assert_eq!(InjectedBlocks::of(None).0.len(), 1);
        headers.insert(
            "user-agent",
            "codex_cli_rs/0.167.0 (Linux)".parse().unwrap(),
        );
        assert_eq!(InjectedBlocks::of(Some(&headers)).0, &CODEX_BLOCKS);
    }

    #[test]
    fn side_requests_are_recognized_by_header_or_phrase() {
        let mut headers = HeaderMap::new();
        assert!(!is_side_request(Some(&headers), "fix the login bug"));
        for phrase in [
            "Write the title in the predominant language of the session",
            "You are coming up with a succinct title for a coding session",
            "Describe your most recent action in 3-5 words using present tense",
            "[SUGGESTION MODE: Suggest what the user might naturally type next into Claude Code.]",
            "Generate a concise, single-line task title",
        ] {
            assert!(
                is_side_request(None, &format!("<session>\nhi\n</session>\n\n{phrase} —")),
                "{phrase}"
            );
        }
        // Case-sensitive.
        assert!(!is_side_request(
            None,
            "generate a concise, single-line task title"
        ));
        headers.insert("x-claude-code-request-class", "main".parse().unwrap());
        assert!(!is_side_request(Some(&headers), "fix the login bug"));
        headers.insert("x-claude-code-request-class", "auxiliary".parse().unwrap());
        assert!(is_side_request(Some(&headers), "fix the login bug"));
    }

    #[test]
    fn each_protocol_reads_its_user_turns() {
        let messages = serde_json::json!({
            "system": "system text is never classified",
            "messages": [
                {"role": "user", "content": "the real ask"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t", "content": "tool output"},
                    {"type": "text", "text": "<system-reminder>r</system-reminder>"}
                ]}
            ]
        });
        assert_eq!(anthropic_prompt(&messages, GENERIC), "the real ask");

        let responses = serde_json::json!({
            "instructions": "never classified",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "first ask"}]},
                {"role": "user", "content": "second ask"},
                {"type": "function_call", "call_id": "c", "name": "x", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c", "output": "tool output"}
            ]
        });
        assert_eq!(responses_prompt(&responses, GENERIC), "second ask");
        assert_eq!(
            responses_prompt(&serde_json::json!({"input": "plain string"}), GENERIC),
            "plain string"
        );
    }

    #[test]
    fn cached_vectors_belong_to_one_vector_space() {
        let space = |id: &str, dimensions: u32, upstream: &str, pk: &str, base: &str| {
            let snapshot = AisixSnapshot::new();
            let key = serde_json::from_value(serde_json::json!({
                "display_name": pk, "api_key": "sk", "api_base": base, "provider": "openai",
            }))
            .unwrap();
            snapshot
                .provider_keys
                .insert(ResourceEntry::new(pk, key, 1));
            let model = serde_json::from_value(serde_json::json!({
                "display_name": "embedder", "provider": "openai", "model_name": upstream,
                "provider_key_id": pk, "embedding": { "dimensions": dimensions },
            }))
            .unwrap();
            VectorSpace::of(&snapshot, &ResourceEntry::new(id, model, 1)).unwrap()
        };
        let cache = SemanticVectorCache::default();
        let bge = || space("bge", 1024, "bge-m3", "pk-1", "http://one/v1");
        assert!(cache.get(&bge(), "hello").is_none());
        cache.insert(&bge(), "hello", arc(vec![1.0, 2.0]));
        assert_eq!(cache.get(&bge(), "hello").unwrap().as_slice(), &[1.0, 2.0]);
        for other in [
            space("bge", 512, "bge-m3", "pk-1", "http://one/v1"),
            space("other", 1024, "bge-m3", "pk-1", "http://one/v1"),
            // The same Model, pointed somewhere else.
            space("bge", 1024, "bge-large", "pk-1", "http://one/v1"),
            space("bge", 1024, "bge-m3", "pk-2", "http://one/v1"),
            space("bge", 1024, "bge-m3", "pk-1", "http://two/v1"),
        ] {
            assert!(cache.get(&other, "hello").is_none(), "{other:?}");
        }
    }
}
