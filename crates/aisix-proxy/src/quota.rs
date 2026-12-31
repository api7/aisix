//! Pre-dispatch quota gate shared by every LLM endpoint.
//!
//! Applies budget + multi-layer rate limiting:
//! 1. Budget pre-check (`budget::enforce_key`, from the pushed budget documents)
//! 2. API-key inline rate limit (`auth.entry.id`)
//! 3. Model inline rate limit (`model:<name>`) — when the resolved Model has one
//! 4. MCP-server rate limit (`mcp:<api_key_id>:<server>`) — on an MCP
//!    `tools/call`, the key's `mcp_rate_limits` entry for the server the
//!    call targets
//! 5. Policy-based rate limits — looked up from the snapshot's
//!    `rate_limit_policies` table. Classic rows match by scope
//!    (api_key/model/team/member/team_member); `team_member` is a
//!    per-member default for a team: it matches every key in the team
//!    but buckets the counter per `user_id`, so each member gets an
//!    independent identical quota (vs. `team`, one shared bucket).
//!    Conditional rows (AISIX-Cloud#892) match by their `conditions`
//!    tree and bucket by `group_by` — see [`match_policy_layer`] for
//!    the phase split that decides whether a row reserves at the
//!    request gate or per routing target.
//!
//! All layers use AND logic — every layer must pass or the request gets
//! 429. The returned [`MultiReservation`] commits token usage to all
//! layers and releases all concurrency permits on drop.
//!
//! Counting: the request gate ([`enforce`] / [`enforce_rate_limit`])
//! counts once per downstream request; a Model Group's per-target layers
//! count through [`TargetGate`] (per upstream attempt, except the
//! caller-facing policies a group satisfies, which count once per
//! request — see [`is_caller_facing`]). A request this gateway's own limiter refuses consumes
//! nothing: a refused pass refunds what it counted, and a routed request
//! whose every target was refused refunds the request gate too. Counts of
//! an attempt that went upstream are never given back.

use aisix_core::models::{
    ConditionInput, GroupByDimension, PolicyScope, PolicyWindow, RateLimitPolicy,
};
use std::collections::HashSet;

use aisix_core::{ProviderKey, RateLimit, ResourceEntry, Tags};
use aisix_ratelimit::MultiReservation;

use crate::auth::AuthenticatedKey;
use crate::error::ProxyError;
use crate::state::ProxyState;

/// Optional model rate-limit info resolved by the caller before enforce.
pub(crate) struct ModelRateLimit {
    pub name: String,
    /// The resolved entry's `display_name` — the bucket identity. Equal
    /// to `name` everywhere except a wildcard-served alias, where every
    /// caller-minted concrete name must land in the wildcard row's ONE
    /// bucket: keying on `name` there let any caller mint fresh
    /// full-size buckets per suffix, unbounded-multiplying the declared
    /// cap (the passthrough gate already keyed on `display_name`).
    pub bucket_name: String,
    pub entry_id: String,
    pub limits: Option<RateLimit>,
    /// The model's `provider` — the value of the `provider` condition
    /// dimension. `None` on routing/ensemble/semantic parents.
    pub provider: Option<String>,
    pub tags: Tags,
    /// Whether the entry is a virtual parent (routing / ensemble /
    /// semantic): its concrete targets reserve their own model layers
    /// per attempt, so the request gate defers model-property
    /// conditional policies to the per-target phase.
    pub routing_parent: bool,
}

impl ModelRateLimit {
    /// Build from a resolved model entry. Always returns a
    /// `ModelRateLimit` carrying the model identity (name + entry ID)
    /// needed for model-scope policy matching. The inline rate limit
    /// is `None` when the model has no configured limit.
    pub fn from_model(model_name: &str, model_entry_id: &str, model: &aisix_core::Model) -> Self {
        let limits = model
            .rate_limit
            .as_ref()
            .filter(|rl| !rl.is_unrestricted())
            .cloned();
        Self {
            name: model_name.to_owned(),
            bucket_name: model.display_name.clone(),
            entry_id: model_entry_id.to_owned(),
            limits,
            provider: model.provider.clone(),
            tags: model.tags.clone(),
            routing_parent: model.is_routing() || model.is_ensemble() || model.is_semantic(),
        }
    }
}

/// Identity of the caller-addressed virtual parent (routing group /
/// ensemble / semantic router), forwarded by the dispatch loops into the
/// per-target condition input so `model` / `model_name` leaves match the
/// parent as well as the concrete target (AISIX-Cloud#1267).
#[derive(Clone, Copy)]
pub(crate) struct RoutingParent<'a> {
    /// The parent Model's `display_name` (the alias the caller sent).
    pub name: &'a str,
    /// The parent's resource entry id.
    pub entry_id: &'a str,
    pub tags: Option<&'a Tags>,
    /// The model group a semantic router's chosen target is, when it is
    /// one: its members' policies match the group as well as the router.
    pub group: Option<RoutingGroup<'a>>,
}

/// The model group between a semantic router and the member it dispatched
/// to, in the same two spellings as [`RoutingParent`].
#[derive(Clone, Copy)]
pub(crate) struct RoutingGroup<'a> {
    pub name: &'a str,
    pub entry_id: &'a str,
    pub tags: Option<&'a Tags>,
}

/// The request's condition-dimension values at this gate point. Model
/// dimensions are absent when no model is resolved (MCP, A2A) — leaves
/// on them evaluate false while OR siblings can still match.
/// `routing_parent` is set only at the per-target gate of a routing
/// dispatch; the request gate passes `None` (there the primary values
/// already ARE the requested entry).
fn condition_input<'a>(
    auth: &'a AuthenticatedKey,
    model_rl: Option<&'a ModelRateLimit>,
    routing_parent: Option<RoutingParent<'a>>,
) -> ConditionInput<'a> {
    ConditionInput {
        team: auth.key().team_id.as_deref(),
        member: auth.key().user_id.as_deref(),
        api_key: Some(&auth.entry.id),
        model: model_rl.map(|m| m.entry_id.as_str()),
        model_name: model_rl.map(|m| m.name.as_str()),
        provider: model_rl.and_then(|m| m.provider.as_deref()),
        routing_parent_model: routing_parent.map(|p| p.entry_id),
        routing_parent_model_name: routing_parent.map(|p| p.name),
        routing_group_model: routing_parent.and_then(|p| p.group).map(|g| g.entry_id),
        routing_group_model_name: routing_parent.and_then(|p| p.group).map(|g| g.name),
        tags: Some(&auth.tags),
        model_tags: model_rl.map(|m| &m.tags),
        routing_parent_model_tags: routing_parent.and_then(|p| p.tags),
        routing_group_model_tags: routing_parent.and_then(|p| p.group).and_then(|g| g.tags),
        ..Default::default()
    }
}

fn note_sse_condition_input(input: &ConditionInput<'_>) {
    aisix_gateway::response_tap::note_sse_model_scope(|| {
        aisix_gateway::response_tap::SseModelScope {
            api_key: input.api_key.map(str::to_owned),
            model: input.model.map(str::to_owned),
            model_name: input.model_name.map(str::to_owned),
            provider: input.provider.map(str::to_owned),
            parent: input.routing_parent_model.map(str::to_owned),
            parent_name: input.routing_parent_model_name.map(str::to_owned),
            group: input.routing_group_model.map(str::to_owned),
            group_name: input.routing_group_model_name.map(str::to_owned),
        }
    });
}

fn with_provider_key<'a>(
    mut input: ConditionInput<'a>,
    key: Option<&'a ResourceEntry<ProviderKey>>,
) -> ConditionInput<'a> {
    if let Some(key) = key {
        input.provider_key_id = Some(&key.id);
        input.provider_key_tags = Some(&key.value.tags);
    }
    input
}

#[derive(Clone, Copy)]
enum RequestDispatch {
    Routed,
    Credential,
}

/// Which scan of the policy table this is. Every policy reserves at
/// exactly one phase per attempt:
///
/// - classic rows: `model` scope rows follow the model (per target on a
///   routing dispatch), every other scope reserves at the request gate;
/// - conditional rows: rows referencing a model property reserve where
///   the concrete model is known — the request gate for a direct
///   dispatch, the per-target gate when the request entry is a
///   routing/ensemble parent (`defer_model_properties`); rows touching
///   no model property reserve once at the request gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PolicyPhase {
    Request {
        defer_model_properties: bool,
    },
    ModelTarget,
    DirectTarget,
    ModelSubcall,
    EnsembleAttempt,
    CredentialRequest,
    CredentialAttempt,
    /// A model group a semantic router chose: only the classic `model`
    /// scope naming the group, which its own request gate would have
    /// reserved had the caller addressed it.
    GroupTarget,
}

impl PolicyPhase {
    /// Whether a refusal rules out one candidate of a request another may
    /// still serve, rather than the request.
    fn picks_a_target(self) -> bool {
        matches!(
            self,
            Self::ModelTarget | Self::ModelSubcall | Self::EnsembleAttempt
        )
    }
}

/// One policy layer this request must reserve at the current phase.
struct PolicyLayer {
    bucket_key: String,
    limits: RateLimit,
}

/// Decide whether `policy` applies at this phase and build its bucket
/// key + effective limits. `None` = not applicable here (wrong phase,
/// unmatched, suspended is checked by the caller, or a `group_by`
/// dimension the request does not carry).
fn match_policy_layer(
    policy: &RateLimitPolicy,
    policy_entry_id: &str,
    input: &ConditionInput<'_>,
    phase: PolicyPhase,
) -> Option<PolicyLayer> {
    if policy.is_conditional() {
        return match_conditional_layer(policy, policy_entry_id, input, phase);
    }
    // —— classic form ——
    if matches!(
        phase,
        PolicyPhase::DirectTarget | PolicyPhase::EnsembleAttempt | PolicyPhase::CredentialAttempt
    ) {
        return None;
    }
    let (Some(scope), Some(scope_ref)) = (policy.scope, policy.scope_ref.as_deref()) else {
        // Load-time validation rejects formless rows; nothing to enforce.
        return None;
    };
    if matches!(
        phase,
        PolicyPhase::ModelTarget | PolicyPhase::ModelSubcall | PolicyPhase::GroupTarget
    ) && scope != PolicyScope::Model
    {
        // Request-level scopes were reserved at the request gate; only
        // the model scope follows the target.
        return None;
    }
    let applies = match scope {
        PolicyScope::ApiKey => input.api_key == Some(scope_ref),
        PolicyScope::Model => input.model == Some(scope_ref),
        PolicyScope::Team => input.team == Some(scope_ref),
        PolicyScope::Member => input.member == Some(scope_ref),
        // Per-member default for a team: matches every key whose
        // team_id == scope_ref, but only when the key carries a
        // user_id (the bucket is keyed per member below).
        PolicyScope::TeamMember => input.team == Some(scope_ref) && input.member.is_some(),
    };
    if !applies {
        return None;
    }
    let limits = classic_rate_limit(policy)?;
    if limits.is_unrestricted() {
        return None;
    }
    // Most scopes share one counter across every key the policy matches
    // (`policy:<scope>:<scope_ref>:<id>`). `team_member` appends the
    // request's `user_id` so each member of the team counts against an
    // independent identical bucket (LiteLLM's `{team_id}:{user_id}`).
    let mut bucket_key = format!("policy:{scope}:{scope_ref}:{policy_entry_id}");
    if scope == PolicyScope::TeamMember {
        if let Some(member) = input.member {
            bucket_key = format!("{bucket_key}:{member}");
        }
    }
    Some(PolicyLayer { bucket_key, limits })
}

fn match_conditional_layer(
    policy: &RateLimitPolicy,
    policy_entry_id: &str,
    input: &ConditionInput<'_>,
    phase: PolicyPhase,
) -> Option<PolicyLayer> {
    let follows_model = policy.references_model_property();
    let due_here = if policy.references_resource_tags() {
        match phase {
            PolicyPhase::Request {
                defer_model_properties,
            } if input.model.is_some() => {
                resource_policy_matches_entry(policy, input, defer_model_properties)
            }
            PolicyPhase::ModelTarget | PolicyPhase::EnsembleAttempt => {
                let entry = ConditionInput {
                    model: input.routing_parent_model,
                    model_name: input.routing_parent_model_name,
                    model_tags: input.routing_parent_model_tags,
                    ..*input
                };
                !resource_policy_matches_entry(policy, &entry, true)
            }
            PolicyPhase::DirectTarget | PolicyPhase::CredentialAttempt => {
                !resource_policy_matches_entry(policy, input, false)
            }
            PolicyPhase::CredentialRequest => resource_policy_matches_entry(policy, input, false),
            PolicyPhase::GroupTarget | PolicyPhase::ModelSubcall => false,
            PolicyPhase::Request { .. } => true,
        }
    } else {
        match phase {
            PolicyPhase::Request {
                defer_model_properties,
            } => !(follows_model && defer_model_properties),
            PolicyPhase::ModelTarget | PolicyPhase::ModelSubcall => follows_model,
            PolicyPhase::DirectTarget
            | PolicyPhase::GroupTarget
            | PolicyPhase::CredentialAttempt
            | PolicyPhase::EnsembleAttempt => false,
            PolicyPhase::CredentialRequest => true,
        }
    };
    if !due_here {
        return None;
    }
    if !aisix_core::models::eval_condition_nodes(
        policy.conditions.as_deref().unwrap_or_default(),
        input,
    ) {
        return None;
    }
    // Bucket: `policy:v2:<policy_id>` plus one `:<dim>=<value>` segment
    // per `group_by` dimension, in canonical order so the declared
    // order never changes the bucket identity. A matched request
    // missing a split dimension is not subject to the policy (mirrors
    // `team_member` only applying to keys carrying a `user_id`).
    let mut group_by: Vec<&GroupByDimension> = policy
        .group_by
        .as_deref()
        .unwrap_or_default()
        .iter()
        .collect();
    group_by.sort_by_key(|dim| dim.canonical_rank());
    let mut bucket_key = format!("policy:v2:{policy_entry_id}");
    for dim in group_by {
        let value = input.get_group_by(dim)?;
        bucket_key = format!("{bucket_key}:{dim}={}", escape_bucket_segment(value));
    }
    let limits = policy.limits.clone()?;
    if limits.is_unrestricted() {
        return None;
    }
    Some(PolicyLayer { bucket_key, limits })
}

fn resource_policy_matches_entry(
    policy: &RateLimitPolicy,
    input: &ConditionInput<'_>,
    distinct_target: bool,
) -> bool {
    !splits_by_target(policy)
        && aisix_core::models::eval_condition_nodes_for_entry(
            policy.conditions.as_deref().unwrap_or_default(),
            input,
            distinct_target,
        ) == Some(true)
}

fn splits_by_target(policy: &RateLimitPolicy) -> bool {
    policy.group_by.iter().flatten().any(|dim| {
        matches!(
            dim,
            GroupByDimension::Model | GroupByDimension::Provider | GroupByDimension::ProviderKey
        )
    })
}

/// Escape a `group_by` segment value for the bucket key. CP-written
/// values are UUIDs/catalog ids and pass through untouched; the file
/// source lets operators pick arbitrary team/member id strings, where
/// an embedded `:` or `=` could otherwise alias two distinct value
/// tuples onto one bucket (`team="t:member=x"` vs `member="x"`).
fn escape_bucket_segment(value: &str) -> std::borrow::Cow<'_, str> {
    if value.contains([':', '=', '%']) {
        std::borrow::Cow::Owned(
            value
                .replace('%', "%25")
                .replace(':', "%3A")
                .replace('=', "%3D"),
        )
    } else {
        std::borrow::Cow::Borrowed(value)
    }
}

/// Convert a classic row's `window` + `max_*` into the 7-field
/// [`RateLimit`]. A `max_tokens` a window cannot enforce is reported when the
/// policies load ([`crate::policy_index`]). `None` when the row carries no window (formless rows
/// are rejected at load; this is the total fallback).
fn classic_rate_limit(policy: &RateLimitPolicy) -> Option<RateLimit> {
    let mut rl = RateLimit::default();
    match policy.window? {
        PolicyWindow::Second => {
            // Pre-fix (api7/AISIX-Cloud#426): `rl.rpm = max * 60` — a
            // 5/second policy was upscaled to 300/minute, allowing
            // 60× bursts past the operator-declared cap inside any
            // single 1-second window.
            // Post-fix: native rps via `FixedWindowCounter::new(1)`.
            //
            // Tokens (`tps`) intentionally NOT wired — at a 1s window
            // the post-deduct add pattern races the window roll-over
            // and silently grants freebies on every cross-boundary
            // request. Tracked separately in api7/ai-gateway#396.
            rl.rps = policy.max_requests;
        }
        PolicyWindow::Minute => {
            rl.rpm = policy.max_requests;
            rl.tpm = policy.max_tokens;
        }
        PolicyWindow::Hour => {
            // Pre-fix (api7/AISIX-Cloud#426): `rl.rpd = max * 24` —
            // a 1000/hour policy was upscaled to 24000/day, allowing
            // the entire hourly cap to be burned in any single hour
            // with no enforcement (24× exploit shape, slower-window
            // counterpart of the "second" bug).
            // Post-fix: native rph via `FixedWindowCounter::new(3600)`.
            //
            // Tokens (`tph`) intentionally NOT wired — see ai-gateway#396.
            rl.rph = policy.max_requests;
        }
        PolicyWindow::Day => {
            // Both counters are native (`token_dims`, `KeyState`, and
            // the Redis scripts handle `tpd` already) — day is the one
            // window where a token cap on a team-capable policy was
            // previously inexpressible (#771).
            rl.rpd = policy.max_requests;
            rl.tpd = policy.max_tokens;
        }
    }
    Some(rl)
}

/// Reserve across all applicable rate-limit layers (api_key, model,
/// mcp_server, policies). `mcp_server` is the MCP server an in-flight
/// `tools/call` targets; `None` for every non-MCP endpoint.
///
/// All or nothing: when any layer refuses, every layer this call already
/// counted is refunded ([`MultiReservation::refund`]), so a request the
/// gate turns away has consumed no quota at any layer.
async fn reserve_layers(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_rl: Option<&ModelRateLimit>,
    mcp_server: Option<&str>,
    dispatch: RequestDispatch,
) -> Result<MultiReservation, ProxyError> {
    let mut reservations = MultiReservation::default();
    match reserve_request_layers(
        state,
        snapshot,
        auth,
        model_rl,
        mcp_server,
        dispatch,
        &mut reservations,
    )
    .await
    {
        Ok(()) => Ok(reservations),
        Err(e) => {
            reservations.refund().await;
            Err(e)
        }
    }
}

async fn reserve_request_layers(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_rl: Option<&ModelRateLimit>,
    mcp_server: Option<&str>,
    dispatch: RequestDispatch,
    reservations: &mut MultiReservation,
) -> Result<(), ProxyError> {
    // Layer 1: API key inline rate limit.
    let key_limits = auth.key().rate_limit.clone().unwrap_or_default();
    if !key_limits.is_unrestricted() {
        let r = pre_commit(state, snapshot, &auth.entry.id, &key_limits)
            .await
            .map_err(|e| reject(state, e, "api_key", None))?;
        reservations.push(r.for_limit("api_key", None));
    }

    // Layer 2: Model inline rate limit.
    if let Some(mrl) = model_rl {
        if let Some(ref limits) = mrl.limits {
            let key = format!("model:{}", mrl.bucket_name);
            let r = pre_commit(state, snapshot, &key, limits)
                .await
                .map_err(|e| reject(state, e, "model", None))?;
            reservations.push(r.for_limit("model", None));
        }
    }

    // Layer 3: per-MCP-server limit carried by this key. Bucketed on
    // `mcp:<api_key_id>:<server>` so each server the key reaches counts
    // independently — of the other servers, and of every other key. The
    // `<server>` half is whichever identity selected the limit (see
    // `McpServerLimit`), so a rename does not silently hand the key a
    // fresh window on a limit that was attached by id.
    if let Some(server) = mcp_server {
        // Through the same registered-server index the tool ACL resolves
        // against, so a key that names its limits by server id and its
        // grants by server id sees one rename take effect at one instant.
        let servers = state.mcp_servers.for_snapshot(snapshot);
        if let Some(limit) = auth.key().mcp_rate_limit(&servers, server) {
            let rl = RateLimit::from(limit.limits);
            if !rl.is_unrestricted() {
                let key = format!("mcp:{}:{}", auth.entry.id, limit.bucket);
                let r = pre_commit(state, snapshot, &key, &rl)
                    .await
                    .map_err(|e| reject(state, e, "mcp", None))?;
                reservations.push(r.for_limit("mcp", None));
            }
        }
    }

    // Layer 4+: Rate limit policies from snapshot.
    let input = condition_input(auth, model_rl, None);
    let phase = match dispatch {
        RequestDispatch::Routed => PolicyPhase::Request {
            defer_model_properties: model_rl.is_some_and(|m| m.routing_parent),
        },
        RequestDispatch::Credential => PolicyPhase::CredentialRequest,
    };
    reserve_policy_layers(state, snapshot, &input, phase, reservations, None).await
}

/// The caller-facing half of a routing target pass: the conditional
/// policies [`is_caller_facing`] classifies as about the entry the caller
/// addressed, which count at most once per downstream request however many
/// attempts run.
struct CallerScoped<'a> {
    /// Policy entry ids an earlier pass of this request already reserved.
    held: &'a HashSet<String>,
    /// What this pass reserved, keyed by policy entry id.
    taken: Vec<(String, aisix_ratelimit::Reservation)>,
}

/// Select policy candidates for the given phase and reserve every
/// applicable layer. Shared by the request gate ([`reserve_layers`])
/// and the per-target gate ([`reserve_ensemble`]) so the two paths
/// cannot drift (the schedules gate had to be patched into both loops
/// once already — AISIX-Cloud#1104).
async fn reserve_policy_layers(
    state: &ProxyState,
    // The caller's request snapshot (#941). This gate used to load its
    // own, which on a zero-policy deployment was the entire cost of the
    // call — the emptiness check below is O(1).
    snap: &aisix_core::AisixSnapshot,
    input: &ConditionInput<'_>,
    phase: PolicyPhase,
    reservations: &mut MultiReservation,
    mut caller_scoped: Option<&mut CallerScoped<'_>>,
) -> Result<(), ProxyError> {
    // O(1) empty check before anything else: deployments with no
    // rate-limit policies (the default) skip the wall-clock read and
    // candidate lookup below entirely. Covers both callers —
    // the request gate and the per-target gate.
    if snap.rate_limit_policies.is_empty() {
        return Ok(());
    }
    let now = chrono::Utc::now();
    let index = state.policy_index.for_table(&snap.rate_limit_policies);
    if matches!(
        phase,
        PolicyPhase::EnsembleAttempt | PolicyPhase::CredentialAttempt
    ) && !index.has_resource_policy()
    {
        return Ok(());
    }
    for entry in index.candidates(input) {
        let policy = &entry.value;
        // Inside a scheduled suspension window the policy reserves
        // nothing; enforcement resumes automatically when the window
        // closes, on the unchanged bucket (AISIX-Cloud#1104).
        if policy.suspended_at(now) {
            continue;
        }
        let Some(layer) = match_policy_layer(policy, &entry.id, input, phase) else {
            continue;
        };
        // Held means an earlier pass classified it caller-facing, and that
        // classification does not change across the request's attempts.
        if caller_scoped
            .as_deref()
            .is_some_and(|cs| cs.held.contains(&entry.id))
        {
            continue;
        }
        let caller_facing = caller_scoped
            .as_deref_mut()
            .filter(|_| is_caller_facing(policy, input));
        let r = pre_commit(state, snap, &layer.bucket_key, &layer.limits)
            .await
            .map_err(|e| {
                let policy = Some((entry.id.as_str(), policy.name.as_str()));
                if phase.picks_a_target() {
                    reject_target(state, e, "policy", policy)
                } else {
                    reject(state, e, "policy", policy)
                }
            })?
            .for_limit("policy", Some(std::sync::Arc::clone(entry)));
        match caller_facing {
            Some(cs) => cs.taken.push((entry.id.clone(), r)),
            None => reservations.push(r),
        }
    }
    Ok(())
}

/// Whether a conditional policy that matched a routing target pass is about
/// the entry or the model group it selected, and so counts once per
/// downstream request instead of once per attempt. It is when both hold:
///
/// - its conditions are true for the group's identity whatever the member
///   holds — evaluated with every member-only value (`provider`, the
///   member's `model` / `model_name`) unknown under three-valued logic,
///   where `NOT unknown` is unknown, and only a definite true counts
///   ([`aisix_core::models::eval_condition_nodes_for_any_member`]). So
///   `model == G AND NOT provider == X` counts per attempt: whether it
///   matches depends on the member's provider;
/// - its bucket does not split on a member property — a `group_by` on
///   `model`, `provider`, or `provider_key` keeps one counter per target, which only a
///   per-attempt count can keep honest.
///
/// Keys on both identities: the caller-addressed entry is known, the
/// dispatched target is not. Only a [`TargetGate`] with a parent asks —
/// a routing group or semantic router on the chat, messages and responses
/// loops and [`crate::routing::dispatch_with_failover`].
/// Ensemble panel and judge calls reserve through [`reserve_ensemble`].
fn is_caller_facing(policy: &RateLimitPolicy, input: &ConditionInput<'_>) -> bool {
    policy.is_conditional()
        && !splits_by_target(policy)
        && aisix_core::models::eval_condition_nodes_for_any_member(
            policy.conditions.as_deref().unwrap_or_default(),
            input,
        ) == Some(true)
}

/// [`aisix_ratelimit::Limiter::pre_commit`] under the environment's
/// `usage_accounting`, which decides whether the reservation later counts an
/// estimated token charge. Every layer reserves through here.
async fn pre_commit(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    key: &str,
    limits: &RateLimit,
) -> Result<aisix_ratelimit::Reservation, aisix_ratelimit::RateLimitError> {
    Ok(state
        .limiter
        .pre_commit(key, limits)
        .await?
        .excluding_estimated(snapshot.excludes_estimated_usage()))
}

/// Refuse, as the request gate would, when a token window a running session
/// reserved under is spent. Counts no request.
pub(crate) async fn check_session_tokens(
    state: &ProxyState,
    reservation: &MultiReservation,
) -> Result<(), ProxyError> {
    reservation.check_tokens().await.map_err(|(err, limit)| {
        reject(
            state,
            err,
            limit.layer(),
            limit
                .policy()
                .map(|p| (p.id.as_str(), p.value.name.as_str())),
        )
    })
}

/// Convert a store-level rejection into the surfaced [`ProxyError`],
/// counting it under `aisix_ratelimit_rejections_total{scope,layer}` —
/// the gate is the one point every endpoint funnels through, so the
/// counter covers them all. Policy-layer rejections carry the policy
/// identity for 429 attribution (`error.policy`, AISIX-Cloud#892).
///
/// The caller must end the request with this refusal. One that only rules
/// out a target goes through [`reject_target`].
fn reject(
    state: &ProxyState,
    err: aisix_ratelimit::RateLimitError,
    layer: &'static str,
    policy: Option<(&str, &str)>,
) -> ProxyError {
    state
        .metrics
        .record_ratelimit_rejection(&err.scope().to_string(), layer, policy);
    refusal(err, policy)
}

/// [`reject`] for one candidate of a request that another candidate may still
/// serve: counted when the request itself ends as a 429, once however many
/// candidates were refused.
fn reject_target(
    state: &ProxyState,
    err: aisix_ratelimit::RateLimitError,
    layer: &'static str,
    policy: Option<(&str, &str)>,
) -> ProxyError {
    if crate::attribution::note_target_refusal(&err, layer, policy) {
        refusal(err, policy)
    } else {
        reject(state, err, layer, policy)
    }
}

fn refusal(err: aisix_ratelimit::RateLimitError, policy: Option<(&str, &str)>) -> ProxyError {
    match policy {
        Some((id, name)) => ProxyError::PolicyRateLimit {
            source: err,
            policy_id: id.to_string(),
            policy_name: name.to_string(),
        },
        None => ProxyError::from(err),
    }
}

/// Apply budget + multi-layer rate-limit checks for one request.
/// `model_rl` carries the resolved model identity for policy matching
/// and optional inline limits. Pass `None` only for endpoints that
/// don't resolve a model (e.g. passthrough).
pub(crate) async fn enforce(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_rl: Option<&ModelRateLimit>,
) -> Result<MultiReservation, ProxyError> {
    crate::budget::enforce_key(state, snapshot, auth)?;
    let reserved = reserve_layers(
        state,
        snapshot,
        auth,
        model_rl,
        None,
        RequestDispatch::Routed,
    )
    .await;
    refresh_remaining(state, snapshot, auth, model_rl);
    reserved
}

/// [`enforce`] for a request that only counts tokens: key budgets are
/// checked, and no rate limit is checked or consumed at any layer. The
/// remaining-quota gauges are refreshed as on every other model route.
pub(crate) fn enforce_uncounted(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_rl: &ModelRateLimit,
) -> Result<(), ProxyError> {
    crate::budget::enforce_key(state, snapshot, auth)?;
    refresh_remaining(state, snapshot, auth, Some(model_rl));
    Ok(())
}

/// The budget half of [`TargetGate::reserve`], for the same request: refuse
/// one attempt whose budgets are exhausted, reserving nothing.
pub(crate) fn check_attempt_budget(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    parent: Option<RoutingParent<'_>>,
    surface: crate::dispatch::CredentialSurface,
    target: &aisix_core::Model,
    client: &crate::client_ip::ClientContext,
) -> Result<(), ProxyError> {
    let Some(budget) = crate::budget::current_resource_gate(state) else {
        return Ok(());
    };
    let key = budget
        .checks_selected_provider_key()
        .then(|| crate::dispatch::selected_provider_key(snapshot, target, Some(client), surface))
        .flatten();
    check_target_budget(&budget, auth, parent, target, key.as_deref())
}

fn check_target_budget(
    budget: &crate::budget::BudgetGate,
    auth: &AuthenticatedKey,
    parent: Option<RoutingParent<'_>>,
    target: &aisix_core::Model,
    key: Option<&ResourceEntry<ProviderKey>>,
) -> Result<(), ProxyError> {
    budget.check_attempt(
        auth,
        parent.and_then(|p| p.tags),
        parent.and_then(|p| p.group).and_then(|g| g.tags),
        Some(&target.tags),
        key,
        parent.is_some(),
    )
}

/// Give the request's reservation back when choosing its targets ended in a
/// refusal, since no upstream was called for it. A semantic router that asked
/// the model that decides keeps it.
pub(crate) async fn refund_unplanned<T>(
    result: Result<T, ProxyError>,
    request: &mut MultiReservation,
) -> Result<T, ProxyError> {
    if result.is_err() && !crate::attribution::semantic_decision_called() {
        std::mem::take(request).refund().await;
    }
    result
}

/// The refusal to answer with once every target is over its own limits: the
/// one that ends first, since any target with room again serves the request.
/// Any other failure gives way to `refusal`.
pub(crate) fn sooner_refusal(last: Option<ProxyError>, refusal: ProxyError) -> ProxyError {
    let reset = |err: &ProxyError| match err {
        ProxyError::RateLimit(source) | ProxyError::PolicyRateLimit { source, .. } => {
            Some(source.detail().reset_secs)
        }
        _ => None,
    };
    match last {
        Some(last)
            if reset(&last)
                .zip(reset(&refusal))
                .is_some_and(|(a, b)| a <= b) =>
        {
            last
        }
        _ => refusal,
    }
}

/// Reserve caller layers for a model-exempt request that may make several
/// credential attempts, as in the video follow-up routes.
pub(crate) async fn enforce_credential_request(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
) -> Result<MultiReservation, ProxyError> {
    crate::budget::enforce_key(state, snapshot, auth)?;
    reserve_layers(
        state,
        snapshot,
        auth,
        None,
        None,
        RequestDispatch::Credential,
    )
    .await
}

pub(crate) async fn reserve_credential_attempt(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    provider_key: Option<&ResourceEntry<ProviderKey>>,
    model_tags: Option<&Tags>,
) -> Result<MultiReservation, ProxyError> {
    if let Some(budget) = crate::budget::current_resource_gate(state) {
        budget.check_attempt(auth, None, None, model_tags, provider_key, false)?;
    }
    let input = with_provider_key(condition_input(auth, None, None), provider_key);
    reserve_target_layers(
        state,
        snapshot,
        None,
        &input,
        PolicyPhase::CredentialAttempt,
        None,
    )
    .await
}

/// A single-shot route with the upstream credential already selected.
/// Passthrough routes can borrow a named model's existing quota layers.
/// Conditional budgets take tags from the model selected for dispatch.
pub(crate) async fn enforce_single_attempt(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_rl: Option<&ModelRateLimit>,
    dispatched_model_tags: Option<&Tags>,
    provider_key: Option<&ResourceEntry<ProviderKey>>,
    configured_key_id: Option<&str>,
) -> Result<MultiReservation, ProxyError> {
    crate::budget::enforce_key(state, snapshot, auth)?;
    let budget = crate::budget::gate(state, snapshot);
    let scoped = model_rl.map_or(Ok(()), |model| budget.check_entry_model(&model.tags, &[]));
    let scoped = crate::budget::prefer_exhausted(scoped, || {
        crate::budget::current_resource_gate(state).map_or(Ok(()), |live| {
            live.check_attempt(auth, None, None, dispatched_model_tags, provider_key, false)
        })
    });
    crate::budget::prefer_exhausted(scoped, || {
        configured_key_id.map_or(Ok(()), |id| budget.check_provider_key(id))
    })?;
    let reserved = reserve_layers(
        state,
        snapshot,
        auth,
        model_rl,
        None,
        RequestDispatch::Credential,
    )
    .await;
    refresh_remaining(state, snapshot, auth, model_rl);
    let mut reserved = reserved?;
    let input = with_provider_key(condition_input(auth, model_rl, None), provider_key);
    note_sse_condition_input(&input);
    match reserve_target_layers(
        state,
        snapshot,
        None,
        &input,
        PolicyPhase::CredentialAttempt,
        None,
    )
    .await
    {
        Ok(attempt) => {
            reserved.merge(attempt);
            Ok(reserved)
        }
        Err(err) => {
            reserved.refund().await;
            Err(err)
        }
    }
}

/// Refresh `aisix_ratelimit_remaining_{requests,tokens}` for the caller's
/// key from its window as this gate left it — the one point every model
/// route reserves through. A route that resolved no model (MCP, A2A, a
/// video poll) has no `model` to label the gauge with and leaves it alone.
fn refresh_remaining(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_rl: Option<&ModelRateLimit>,
) {
    let Some(model_rl) = model_rl else {
        return;
    };
    let key_limits = auth.key().rate_limit.clone().unwrap_or_default();
    if key_limits.is_unrestricted() {
        return;
    }
    // Off the request's path: on a shared store the peek is a round trip,
    // and a gauge has no reason to delay the upstream call.
    let limiter = state.limiter.clone();
    let metrics = state.metrics.clone();
    let api_key_id = auth.entry.id.clone();
    let api_key_name = auth
        .api_key_name()
        .unwrap_or(crate::request_metrics::UNKNOWN)
        .to_owned();
    let model = crate::usage_attr::metric_model_label(snapshot, &model_rl.name).into_owned();
    let refresh = async move {
        if let Some(status) = limiter.peek(&api_key_id, &key_limits).await {
            metrics.set_rate_limit_remaining(
                &api_key_id,
                &api_key_name,
                &model,
                status.rpm_remaining(),
                status.tpm_remaining(),
            );
        }
    };
    tokio::spawn(tracing::Instrument::instrument(
        refresh,
        tracing::Span::current(),
    ));
}

/// Apply budget + multi-layer rate-limit checks for one MCP `tools/call`
/// against `mcp_server`, the server the called tool belongs to. Same gate
/// as [`enforce`] plus the key's per-server layer; MCP resolves no model,
/// so the model layers are never engaged.
pub(crate) async fn enforce_mcp(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    mcp_server: &str,
) -> Result<MultiReservation, ProxyError> {
    crate::budget::enforce_key(state, snapshot, auth)?;
    reserve_layers(
        state,
        snapshot,
        auth,
        None,
        Some(mcp_server),
        RequestDispatch::Routed,
    )
    .await
}

/// The budget gauge labels of `auth`, shared by every emit site so the
/// gauge-liveness sweep (`gauge_series_is_live` in the server) can judge
/// them against one resolution rule.
pub(crate) fn budget_labels(auth: &AuthenticatedKey) -> aisix_obs::BudgetLabels<'_> {
    let caller = crate::request_metrics::Caller::new(auth);
    aisix_obs::BudgetLabels {
        api_key_id: caller.api_key_id,
        api_key_name: caller.api_key_name,
        team_id: caller.team_id,
        team_name: caller.team_name,
        user_id: caller.user_id,
        user_name: caller.user_name,
    }
}

/// Rate-limit-only enforcement (no budget check). Used by `chat.rs`
/// which handles budget separately.
///
/// Refreshes the remaining-quota gauges only on a rejection: `chat.rs`
/// refreshes them itself once the request's tokens are committed.
pub(crate) async fn enforce_rate_limit(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_rl: Option<&ModelRateLimit>,
) -> Result<MultiReservation, ProxyError> {
    let reserved = reserve_layers(
        state,
        snapshot,
        auth,
        model_rl,
        None,
        RequestDispatch::Routed,
    )
    .await;
    if reserved.is_err() {
        refresh_remaining(state, snapshot, auth, model_rl);
    }
    reserved
}

/// An ensemble sub-call holds its inline limit and legacy target policies
/// across retries. Resource policies that follow the target or credential
/// reserve per attempt. The streamed judge opens one attempt.
pub(crate) enum EnsembleQuota {
    Subcall,
    Attempt,
    SingleAttempt,
}

pub(crate) async fn reserve_ensemble(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model: &ModelRateLimit,
    routing_parent: Option<RoutingParent<'_>>,
    provider_key: Option<&ResourceEntry<ProviderKey>>,
    layer: EnsembleQuota,
) -> Result<MultiReservation, ProxyError> {
    let input = with_provider_key(
        condition_input(auth, Some(model), routing_parent),
        provider_key,
    );
    note_sse_condition_input(&input);
    let phase = match layer {
        EnsembleQuota::Subcall => PolicyPhase::ModelSubcall,
        EnsembleQuota::Attempt => PolicyPhase::EnsembleAttempt,
        EnsembleQuota::SingleAttempt => PolicyPhase::ModelTarget,
    };
    reserve_target_layers(state, snapshot, Some(model), &input, phase, None).await
}

/// Reserve what binds a model group a semantic router chose as its target,
/// as the group's own request gate reserves it when a caller addresses the
/// group directly: its inline `rate_limit` and the classic `model`-scope
/// policies naming it. Everything else is reserved elsewhere — the
/// request-level layers at the router's gate, and per attempt the member
/// layers through [`TargetGate`], whose condition input carries the group
/// beside the router ([`RoutingParent::group`]).
///
/// Like a request gate, all or nothing: a refusal refunds what this call
/// counted.
pub(crate) async fn reserve_semantic_group(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    group_entry_id: &str,
    group: &aisix_core::Model,
) -> Result<MultiReservation, ProxyError> {
    let mut reservations = MultiReservation::default();
    let mrl = ModelRateLimit::from_model(&group.display_name, group_entry_id, group);
    let reserved = async {
        if let Some(ref limits) = mrl.limits {
            let key = format!("model:{}", mrl.bucket_name);
            let r = pre_commit(state, snapshot, &key, limits)
                .await
                .map_err(|e| reject(state, e, "model", None))?;
            reservations.push(r.for_limit("model", None));
        }
        let input = condition_input(auth, Some(&mrl), None);
        reserve_policy_layers(
            state,
            snapshot,
            &input,
            PolicyPhase::GroupTarget,
            &mut reservations,
            None,
        )
        .await
    }
    .await;
    match reserved {
        Ok(()) => Ok(reservations),
        Err(e) => {
            reservations.refund().await;
            Err(e)
        }
    }
}

/// The target pass shared by [`reserve_ensemble`] and [`TargetGate`].
/// On a refusal every layer counted in this pass — `caller_scoped.taken`
/// included — is refunded.
async fn reserve_target_layers(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    mrl: Option<&ModelRateLimit>,
    input: &ConditionInput<'_>,
    phase: PolicyPhase,
    mut caller_scoped: Option<&mut CallerScoped<'_>>,
) -> Result<MultiReservation, ProxyError> {
    let mut reservations = MultiReservation::default();
    let reserved = async {
        // Inline model rate limit.
        if matches!(phase, PolicyPhase::ModelTarget | PolicyPhase::ModelSubcall) {
            if let Some((mrl, limits)) =
                mrl.and_then(|model| model.limits.as_ref().map(|limits| (model, limits)))
            {
                let key = format!("model:{}", mrl.bucket_name);
                let reservation = pre_commit(state, snapshot, &key, limits)
                    .await
                    .map_err(|e| reject_target(state, e, "model", None))?;
                reservations.push(reservation);
            }
        }
        // Policies that follow the model to this target. The condition
        // input carries the {target, caller-addressed parent} pair so a
        // policy pinning the parent's id or alias matches here too
        // (AISIX-Cloud#1267).
        reserve_policy_layers(
            state,
            snapshot,
            input,
            phase,
            &mut reservations,
            caller_scoped.as_deref_mut(),
        )
        .await
    }
    .await;
    match reserved {
        Ok(()) => Ok(reservations),
        Err(e) => {
            reservations.refund().await;
            if let Some(cs) = caller_scoped {
                for (_, r) in cs.taken.drain(..) {
                    r.refund().await;
                }
            }
            Err(e)
        }
    }
}

/// The per-target rate-limit gate of one downstream request, shared by
/// every loop that walks a Model Group's targets (chat, messages, responses,
/// and [`crate::routing::dispatch_with_failover`] for the single-shot family)
/// so they count identically; token counting consumes no limit and has no
/// gate. Call
/// [`Self::reserve`] once per upstream ATTEMPT — every same-target retry
/// included — [`Self::settle_failed`] when that attempt fails, and
/// [`Self::refund_unserved`] on the request's failure path.
///
/// Per-layer counting for a request routed through a group (the request
/// gate, [`enforce`] / [`enforce_rate_limit`], is unchanged: once per
/// downstream request):
///
/// - member layers — the target's inline model `rate_limit`, classic
///   `model`-scope policies on the target, and conditional policies whose
///   match depends on the member (its `model` / `model_name` or
///   `provider`, see [`is_caller_facing`]) — count once per attempt,
///   failed attempts and same-target retries included, unless the attempt
///   failed before it reached the upstream;
/// - conditional policies the caller-addressed group satisfies whatever
///   the member holds (its id or alias standing in for the model,
///   AISIX-Cloud#1267; see [`is_caller_facing`]) count at most once per
///   downstream request: reserved on the first attempt they match,
///   held in the request's reservation from then on (so its tokens are
///   committed once, with the winning attempt's usage), skipped on later
///   attempts;
/// - a pass refused by any layer refunds what it counted and the target is
///   skipped; when no attempt reached an upstream, the request was turned
///   away by the gateway alone, and [`Self::refund_unserved`] refunds the
///   request gate's layers too.
///
/// A direct dispatch reserves only resource-tag policies that require a
/// concrete attempt. Its inline and legacy model layers were reserved at
/// the request gate (AISIX-Cloud#1087).
pub(crate) struct TargetGate<'a> {
    parent: Option<RoutingParent<'a>>,
    requested_model: &'a str,
    surface: crate::dispatch::CredentialSurface,
    caller_held: HashSet<String>,
    dispatched: bool,
}

pub(crate) struct RedriveQuota {
    layers: Vec<(
        PolicyLayer,
        Option<std::sync::Arc<ResourceEntry<RateLimitPolicy>>>,
    )>,
}

impl RedriveQuota {
    pub(crate) async fn reserve(
        &self,
        state: &ProxyState,
    ) -> Result<(), aisix_gateway::BridgeError> {
        let now = chrono::Utc::now();
        let mut reserved = MultiReservation::default();
        for (layer, policy) in &self.layers {
            if policy
                .as_ref()
                .is_some_and(|policy| policy.value.suspended_at(now))
            {
                continue;
            }
            match state
                .limiter
                .pre_commit(&layer.bucket_key, &layer.limits)
                .await
            {
                Ok(reservation) => reserved.push(reservation),
                Err(error) => {
                    reserved.refund().await;
                    let identity = policy
                        .as_ref()
                        .map(|policy| (policy.id.as_str(), policy.value.name.as_str()));
                    let detail = error.detail();
                    let refusal = reject(
                        state,
                        error,
                        if identity.is_some() {
                            "policy"
                        } else {
                            "model"
                        },
                        identity,
                    );
                    return Err(aisix_gateway::BridgeError::RedriveRateLimited {
                        message: refusal.to_string(),
                        dimension: detail.dimension,
                        limit: detail.limit,
                        remaining: detail.remaining,
                        reset_secs: detail.reset_secs,
                        policy: identity
                            .map(|(id, name)| Box::new((id.to_owned(), name.to_owned()))),
                    });
                }
            }
        }
        // These reservations only count requests. The original attempt
        // handles token costs and holds its concurrency slots for the turn.
        Ok(())
    }
}

impl PolicyLayer {
    fn request_windows(mut self) -> Option<Self> {
        self.limits.tpm = None;
        self.limits.tpd = None;
        self.limits.concurrency = None;
        (!self.limits.is_unrestricted()).then_some(self)
    }
}

impl<'a> TargetGate<'a> {
    /// `routing_parent` is the caller-addressed group; `None` for a direct
    /// dispatch.
    pub(crate) fn new(
        routing_parent: Option<RoutingParent<'a>>,
        requested_model: &'a str,
        surface: crate::dispatch::CredentialSurface,
    ) -> Self {
        Self {
            parent: routing_parent,
            requested_model,
            surface,
            caller_held: HashSet::new(),
            dispatched: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn redrive_quota(
        &self,
        state: &ProxyState,
        snapshot: &aisix_core::AisixSnapshot,
        auth: &AuthenticatedKey,
        target: &aisix_core::Model,
        target_id: &str,
        client: &crate::client_ip::ClientContext,
    ) -> RedriveQuota {
        let direct = self.parent.is_none();
        let model_name = if direct {
            self.requested_model
        } else {
            &target.display_name
        };
        let model = ModelRateLimit::from_model(model_name, target_id, target);
        let mut quota = RedriveQuota { layers: Vec::new() };
        if let Some(layer) = model.limits.as_ref().and_then(|limits| {
            PolicyLayer {
                bucket_key: format!("model:{}", model.bucket_name),
                limits: limits.clone(),
            }
            .request_windows()
        }) {
            quota.layers.push((layer, None));
        }
        if snapshot.rate_limit_policies.is_empty() {
            return quota;
        }
        let key =
            crate::dispatch::selected_provider_key(snapshot, target, Some(client), self.surface);
        let input = with_provider_key(
            condition_input(auth, Some(&model), self.parent),
            key.as_deref(),
        );
        let index = state.policy_index.for_table(&snapshot.rate_limit_policies);
        for entry in index.candidates(&input) {
            let policy = &entry.value;
            let phase = if direct {
                // DirectTarget already separates resource policies that
                // depend on the actual dispatch from resolved entry policies.
                if !policy.references_resource_tags()
                    && (policy.scope == Some(PolicyScope::Model) || splits_by_target(policy))
                {
                    PolicyPhase::Request {
                        defer_model_properties: false,
                    }
                } else {
                    PolicyPhase::DirectTarget
                }
            } else if is_caller_facing(policy, &input) {
                continue;
            } else {
                PolicyPhase::ModelTarget
            };
            if let Some(layer) = match_policy_layer(policy, &entry.id, &input, phase)
                .and_then(PolicyLayer::request_windows)
            {
                quota
                    .layers
                    .push((layer, Some(std::sync::Arc::clone(entry))));
            }
        }
        quota
    }

    /// Reserve one attempt's target layers. `Ok(None)` for a direct dispatch
    /// with no resource policies. Caller-facing layers go into `request`. An `Err`
    /// means the target is over one of its own limits right now — the
    /// loops record a 429 attempt (`dispatched: false`) and move to the
    /// next target, which is how a rate-limited deployment leaves the
    /// candidate set.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn reserve(
        &mut self,
        state: &ProxyState,
        snapshot: &aisix_core::AisixSnapshot,
        auth: &AuthenticatedKey,
        request: &mut MultiReservation,
        target_name: &str,
        target_entry_id: &str,
        target: &aisix_core::Model,
        client: &crate::client_ip::ClientContext,
    ) -> Result<Option<MultiReservation>, ProxyError> {
        let direct = self.parent.is_none();
        let has_resource_policy = !snapshot.rate_limit_policies.is_empty()
            && state
                .policy_index
                .for_table(&snapshot.rate_limit_policies)
                .has_resource_policy();
        let budget = crate::budget::current_resource_gate(state);
        let key = (has_resource_policy
            || budget
                .as_ref()
                .is_some_and(crate::budget::BudgetGate::checks_selected_provider_key))
        .then(|| {
            crate::dispatch::selected_provider_key(snapshot, target, Some(client), self.surface)
        })
        .flatten();
        if let Some(budget) = budget {
            check_target_budget(&budget, auth, self.parent, target, key.as_deref())?;
        }
        let name = if direct {
            self.requested_model
        } else {
            target_name
        };
        if aisix_gateway::response_tap::observes_sse() {
            let parent = self.parent;
            note_sse_condition_input(&ConditionInput {
                api_key: Some(&auth.entry.id),
                model: Some(target_entry_id),
                model_name: Some(name),
                provider: target.provider.as_deref(),
                routing_parent_model: parent.map(|p| p.entry_id),
                routing_parent_model_name: parent.map(|p| p.name),
                routing_group_model: parent.and_then(|p| p.group).map(|g| g.entry_id),
                routing_group_model_name: parent.and_then(|p| p.group).map(|g| g.name),
                ..Default::default()
            });
        }
        if direct && !has_resource_policy {
            return Ok(None);
        }
        let mrl = ModelRateLimit::from_model(name, target_entry_id, target);
        let input = with_provider_key(
            condition_input(auth, Some(&mrl), self.parent),
            key.as_deref(),
        );
        let mut caller_scoped = CallerScoped {
            held: &self.caller_held,
            taken: Vec::new(),
        };
        let phase = if direct {
            PolicyPhase::DirectTarget
        } else {
            PolicyPhase::ModelTarget
        };
        let reserved = Box::pin(reserve_target_layers(
            state,
            snapshot,
            Some(&mrl),
            &input,
            phase,
            Some(&mut caller_scoped),
        ))
        .await;
        let taken = caller_scoped.taken;
        match reserved {
            Ok(member) => {
                for (policy_id, r) in taken {
                    self.caller_held.insert(policy_id);
                    request.push(r);
                }
                Ok(Some(member))
            }
            Err(e) => Err(e),
        }
    }

    /// Settle a failed attempt's target layers before the loop waits, retries
    /// or fails over, and wait for the concurrency slot to be returned: the
    /// next attempt may need that very slot. The attempt keeps the request it
    /// counted when it reached the upstream, and is refunded otherwise.
    ///
    /// Tokens the upstream had already reported count against its target's
    /// layers and those of `request`, as any usage does.
    pub(crate) async fn settle_failed(
        &mut self,
        request: &MultiReservation,
        member: Option<MultiReservation>,
        dispatched: bool,
    ) {
        let reported = failed_attempt_tokens();
        let charge = aisix_ratelimit::TokenCharge::reported(reported);
        request.add_tokens(charge);
        let dispatched = dispatched || reported > 0;
        self.dispatched |= dispatched;
        match member {
            Some(member) if dispatched => member.commit_tokens(charge).await,
            Some(member) => member.refund().await,
            None => {}
        }
    }

    /// On the request's failure path: refund `request` (the request gate's
    /// layers and the caller-facing policies held in it) when no attempt
    /// reached an upstream.
    pub(crate) async fn refund_unserved(&self, request: &mut MultiReservation) {
        if !self.dispatched {
            std::mem::take(request).refund().await;
        }
    }
}

/// The tokens the upstream reported in the attempt that just failed: by the
/// calls that came before the failing one, or at the start of a stream that
/// broke off before its first chunk.
fn failed_attempt_tokens() -> u64 {
    let started = aisix_gateway::response_tap::started_usage().map_or(0, |usage| {
        crate::usage_attr::total_tokens_with_cache(
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.cache_creation_tokens,
            usage.cache_read_tokens,
        )
    });
    started.max(u64::from(
        aisix_gateway::response_tap::billed_prompt_tokens(),
    ))
}

/// Commit a buffered attempt's token cost to the request's reservation,
/// with the winning target's model layers folded in (AISIX-Cloud#1087), and
/// leave both `None` so no later site commits them again.
///
/// `/v1/messages` and `/v1/responses` call this as soon as the attempt's
/// usage is known, before the output guardrail is awaited, as chat does:
/// the upstream already spent the tokens, and a caller that hangs up during
/// the check drops the handler before it could commit, so the reservation
/// would be released uncounted. Their handlers call it again on success,
/// which is a no-op once the attempt committed here.
pub(crate) async fn commit_answered_attempt(
    reservation: &mut Option<MultiReservation>,
    member_reservation: &mut Option<MultiReservation>,
    charge: aisix_ratelimit::TokenCharge,
) {
    if let Some(mut r) = reservation.take() {
        if let Some(member) = member_reservation.take() {
            r.merge(member);
        }
        r.commit_tokens(charge).await;
    }
}

/// Seconds until the offending window reopens, for a
/// [`TargetGate::reserve`] rejection. `chat.rs` funnels its rejection
/// through a `BridgeError`, which would otherwise drop the hint the
/// `/v1/messages` and `/v1/responses` loops keep by carrying the
/// `ProxyError::RateLimit` itself — so every endpoint's all-targets-exhausted
/// 429 lands with the same `Retry-After`.
pub(crate) fn retry_after_of(err: &ProxyError) -> Option<u64> {
    err.retry_after_secs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_live_budget_refusal_refunds_only_when_no_attempt_was_dispatched() {
        use std::sync::Arc;

        use aisix_core::{snapshot::SnapshotHandle, AisixSnapshot, Model};
        use serde_json::json;

        let target: Model = serde_json::from_value(json!({
            "display_name": "target",
            "provider": "openai",
            "model_name": "gpt-4o-mini",
            "tags": {"site": "west", "pool": "premium"},
        }))
        .unwrap();
        let client = crate::client_ip::ClientContext::default();
        let config = serde_json::from_value(json!({"addr": "127.0.0.1:0"})).unwrap();
        for dispatched in [false, true] {
            let state = ProxyState::new(
                SnapshotHandle::new(AisixSnapshot::new()),
                Arc::new(aisix_gateway::Hub::new()),
                &config,
            );
            let original = state.snapshot.load();
            let mut auth = make_auth(None, None);
            Arc::get_mut(&mut auth.entry).unwrap().value.rate_limit =
                Some(serde_json::from_value(json!({"rpm": 1})).unwrap());
            let mut request = enforce_rate_limit(&state, &original, &auth, None)
                .await
                .unwrap();
            let mut gate = TargetGate::new(None, "target", Default::default());
            gate.settle_failed(&request, None, dispatched).await;

            let live = AisixSnapshot::new();
            live.budgets.insert(ResourceEntry::new(
                "budget",
                serde_json::from_value(json!({
                    "scope": "org",
                    "period": "month",
                    "conditional": {
                        "conditions": [
                            {"dimension": "model_tag:site", "operator": "==", "value": "west"},
                            {"dimension": "model_tag:pool", "operator": "==", "value": "premium"},
                        ],
                        "exhausted": {"reason": {}},
                    },
                }))
                .unwrap(),
                1,
            ));
            state.snapshot.store(live);
            assert!(matches!(
                gate.reserve(
                    &state,
                    &original,
                    &auth,
                    &mut request,
                    "target",
                    "m",
                    &target,
                    &client
                )
                .await,
                Err(ProxyError::BudgetExceeded(_))
            ));
            gate.refund_unserved(&mut request).await;
            assert_eq!(
                enforce_rate_limit(&state, &original, &auth, None)
                    .await
                    .is_ok(),
                !dispatched,
                "earlier attempt dispatched: {dispatched}",
            );
        }
    }

    fn make_policy(window: &str, max_req: Option<u64>, max_tok: Option<u64>) -> RateLimitPolicy {
        serde_json::from_value(serde_json::json!({
            "name": "test",
            "scope": "team",
            "scope_ref": "ref",
            "window": window,
            "max_requests": max_req,
            "max_tokens": max_tok,
        }))
        .unwrap()
    }

    fn make_scoped_policy(scope: &str, scope_ref: &str) -> RateLimitPolicy {
        serde_json::from_value(serde_json::json!({
            "name": "test",
            "scope": scope,
            "scope_ref": scope_ref,
            "window": "minute",
            "max_requests": 10,
        }))
        .unwrap()
    }

    fn make_auth(team_id: Option<&str>, user_id: Option<&str>) -> AuthenticatedKey {
        let key: aisix_core::ApiKey = serde_json::from_value(serde_json::json!({
            "key_hash": "h",
            "allowed_models": [],
            "team_id": team_id,
            "user_id": user_id,
        }))
        .unwrap();
        AuthenticatedKey {
            anonymous: false,
            entry: std::sync::Arc::new(aisix_core::resource::ResourceEntry::new(
                "key-entry-1",
                key,
                1,
            )),
            jwt: None,
            owner: Default::default(),
            tags: Default::default(),
        }
    }

    fn make_conditional_policy(body: serde_json::Value) -> RateLimitPolicy {
        serde_json::from_value(body).unwrap()
    }

    fn make_model_rl(name: &str, entry_id: &str, provider: Option<&str>) -> ModelRateLimit {
        ModelRateLimit {
            name: name.to_owned(),
            bucket_name: name.to_owned(),
            entry_id: entry_id.to_owned(),
            limits: None,
            provider: provider.map(str::to_owned),
            tags: Tags::new(),
            routing_parent: false,
        }
    }

    const REQUEST: PolicyPhase = PolicyPhase::Request {
        defer_model_properties: false,
    };
    const REQUEST_DEFERRING: PolicyPhase = PolicyPhase::Request {
        defer_model_properties: true,
    };

    /// Classic-row bucket key via the unified matcher, at the request
    /// phase with no model resolved.
    fn classic_layer_key(
        policy: &RateLimitPolicy,
        entry_id: &str,
        auth: &AuthenticatedKey,
    ) -> String {
        match_policy_layer(
            policy,
            entry_id,
            &condition_input(auth, None, None),
            REQUEST,
        )
        .expect("policy applies")
        .bucket_key
    }

    #[test]
    fn policy_candidates_preserve_all_matching_layers() {
        use aisix_core::{resource::ResourceEntry, snapshot::ResourceTable};
        use serde_json::json;
        let table = ResourceTable::new();
        let mut id = 0;
        let mut add = |policy| {
            id += 1;
            table.insert(ResourceEntry::new(format!("p{id}"), policy, 1));
        };
        for scope in ["api_key", "model", "team", "member", "team_member"] {
            for value in ["selected", "parent", "other"] {
                add(make_scoped_policy(scope, value));
            }
        }
        for dim in [
            "team",
            "member",
            "api_key",
            "model",
            "model_name",
            "provider",
        ] {
            for (op, value) in [
                ("==", json!("selected")),
                ("~=", json!("selected")),
                ("in", json!(["selected", "parent", "selected"])),
                ("~~", json!("^selected$")),
            ] {
                for negate in [false, true] {
                    let leaf = json!({"dimension":dim,"operator":op,"value":value,"negate":negate});
                    let other = json!({"dimension":"member","operator":"==","value":"other"});
                    for conditions in [
                        json!([leaf]),
                        json!([other, leaf]),
                        json!([{"logic":"and","children":[leaf,other]}]),
                        json!([{"logic":"or","children":[leaf,other]}]),
                        json!([{"logic":"and","negate":true,"children":[leaf,other]}]),
                        json!([{"logic":"or","negate":true,"children":[leaf,other]}]),
                        json!([{"logic":"and","children":[{"logic":"or","children":[other]},leaf]}]),
                    ] {
                        add(make_conditional_policy(json!({
                            "name":"conditional", "conditions":conditions,
                            "group_by":["member","model"], "limits":{"rpm":10}
                        })));
                    }
                }
            }
        }
        add(make_conditional_policy(
            json!({"name":"global","limits":{"rpm":10}}),
        ));
        let index = crate::policy_index::LivePolicyIndex::default().for_table(&table);
        for value in [None, Some("selected"), Some("other")] {
            for parent in [None, Some("parent"), Some("selected")] {
                let input = ConditionInput {
                    team: value,
                    member: value,
                    api_key: value,
                    model: value,
                    model_name: value,
                    provider: value,
                    routing_parent_model: parent,
                    routing_parent_model_name: parent,
                    routing_group_model: None,
                    routing_group_model_name: None,
                    tags: None,
                    ..Default::default()
                };
                for phase in [REQUEST, REQUEST_DEFERRING, PolicyPhase::ModelTarget] {
                    let layer = |entry: &ResourceEntry<RateLimitPolicy>| {
                        match_policy_layer(&entry.value, &entry.id, &input, phase).map(|layer| {
                            (
                                layer.bucket_key,
                                serde_json::to_value(layer.limits).unwrap(),
                            )
                        })
                    };
                    let expected: Vec<_> = table
                        .entries()
                        .into_iter()
                        .filter_map(|e| layer(&e))
                        .collect();
                    let actual: Vec<_> =
                        index.candidates(&input).filter_map(|e| layer(e)).collect();
                    assert_eq!(actual, expected, "input={input:?}");
                }
            }
        }
    }

    #[test]
    fn team_member_bucket_key_is_per_user() {
        let policy = make_scoped_policy("team_member", "team-1");
        let auth_a = make_auth(Some("team-1"), Some("user-a"));
        let auth_b = make_auth(Some("team-1"), Some("user-b"));

        let key_a = classic_layer_key(&policy, "pol-1", &auth_a);
        let key_b = classic_layer_key(&policy, "pol-1", &auth_b);

        // Same team + same policy, but distinct members → distinct buckets,
        // so member A exhausting the default never throttles member B.
        assert_eq!(key_a, "policy:team_member:team-1:pol-1:user-a");
        assert_eq!(key_b, "policy:team_member:team-1:pol-1:user-b");
        assert_ne!(key_a, key_b);
    }

    #[test]
    fn team_bucket_key_is_shared_across_members() {
        // Contrast with `team`: one bucket for the whole team regardless
        // of which member sends the request (pooled quota).
        let policy = make_scoped_policy("team", "team-1");
        let key_a = classic_layer_key(&policy, "pol-1", &make_auth(Some("team-1"), Some("user-a")));
        let key_b = classic_layer_key(&policy, "pol-1", &make_auth(Some("team-1"), Some("user-b")));
        assert_eq!(key_a, "policy:team:team-1:pol-1");
        assert_eq!(key_a, key_b);
    }

    #[test]
    fn minute_maps_to_rpm_tpm() {
        let rl = classic_rate_limit(&make_policy("minute", Some(100), Some(50000))).unwrap();
        assert_eq!(rl.rpm, Some(100));
        assert_eq!(rl.tpm, Some(50000));
        assert!(rl.rpd.is_none());
        assert!(rl.tpd.is_none());
    }

    // Regression guard for api7/AISIX-Cloud#426. Pre-fix these tests
    // asserted the BUG: `second` → `rpm = max * 60` and `hour` →
    // `rpd = max * 24`. The upscaling allowed 60× and 24× bursts past
    // the operator-declared cap. Post-fix asserts the new contract:
    // `second` produces a native rps and `hour` produces a native rph.
    #[test]
    fn second_maps_to_rps_not_rpm_times_sixty() {
        let rl = classic_rate_limit(&make_policy("second", Some(10), Some(1000))).unwrap();
        assert_eq!(
            rl.rps,
            Some(10),
            "second window must populate rps natively, not rpm*60"
        );
        // No upscale into rpm/tpm — that was the #426 bug.
        assert!(
            rl.rpm.is_none(),
            "second window MUST NOT populate rpm (would 60× the cap)"
        );
        assert!(
            rl.tpm.is_none(),
            "second window MUST NOT populate tpm (would 60× the cap)"
        );
        // tps intentionally deferred — see ai-gateway#396.
    }

    #[test]
    fn hour_maps_to_rph_not_rpd_times_twentyfour() {
        let rl = classic_rate_limit(&make_policy("hour", Some(1000), Some(500000))).unwrap();
        assert_eq!(
            rl.rph,
            Some(1000),
            "hour window must populate rph natively, not rpd*24"
        );
        // No upscale into rpd/tpd — that was the parallel #426 bug.
        assert!(
            rl.rpd.is_none(),
            "hour window MUST NOT populate rpd (would 24× the cap)"
        );
        assert!(
            rl.tpd.is_none(),
            "hour window MUST NOT populate tpd (would 24× the cap)"
        );
        // tph intentionally deferred — see ai-gateway#396.
    }

    #[test]
    fn day_maps_to_rpd_tpd() {
        // #771: day is the one window whose token counter (`tpd`) is
        // already native end to end, so both limits wire through.
        let rl = classic_rate_limit(&make_policy("day", Some(10000), Some(2000000))).unwrap();
        assert_eq!(rl.rpd, Some(10000));
        assert_eq!(rl.tpd, Some(2000000));
        assert!(rl.rpm.is_none());
        assert!(rl.tpm.is_none());
        assert!(rl.rps.is_none());
        assert!(rl.rph.is_none());
    }

    #[test]
    fn minute_window_unchanged_by_426() {
        // Regression guard: the minute branch was always correct
        // (rpm/tpm map 1:1). #426 must not have touched it.
        let rl = classic_rate_limit(&make_policy("minute", Some(60), Some(30000))).unwrap();
        assert_eq!(rl.rpm, Some(60));
        assert_eq!(rl.tpm, Some(30000));
        assert!(rl.rps.is_none());
        assert!(rl.rph.is_none());
        assert!(rl.rpd.is_none());
    }

    #[test]
    fn unknown_window_is_rejected_at_deserialize() {
        // `PolicyWindow` is a closed enum, so an unknown window is rejected at
        // deserialize rather than silently producing an unrestricted limit.
        let r: Result<RateLimitPolicy, _> = serde_json::from_value(serde_json::json!({
            "name": "test",
            "scope": "team",
            "scope_ref": "ref",
            "window": "week",
            "max_requests": 100,
        }));
        assert!(r.is_err());
    }

    #[test]
    fn partial_fields_only_set_relevant_dimension() {
        let rl = classic_rate_limit(&make_policy("minute", Some(60), None)).unwrap();
        assert_eq!(rl.rpm, Some(60));
        assert!(rl.tpm.is_none());
    }

    // ---- conditional form (AISIX-Cloud#892) ----

    #[test]
    fn conditional_shared_bucket_and_limits() {
        let policy = make_conditional_policy(serde_json::json!({
            "name": "team-pool",
            "conditions": [
                { "dimension": "team", "operator": "in", "value": ["team-1"] }
            ],
            "limits": { "rpm": 100 },
        }));
        let auth = make_auth(Some("team-1"), Some("user-a"));
        let layer = match_policy_layer(
            &policy,
            "pol-1",
            &condition_input(&auth, None, None),
            REQUEST,
        )
        .expect("matches");
        // No group_by → one shared bucket for every matched request.
        assert_eq!(layer.bucket_key, "policy:v2:pol-1");
        assert_eq!(layer.limits.rpm, Some(100));
    }

    #[test]
    fn group_by_segments_follow_canonical_order() {
        // Declared [model, team]; the bucket key must order team before
        // model so declaration order never changes the bucket identity.
        let policy = make_conditional_policy(serde_json::json!({
            "name": "per-team-per-model",
            "conditions": [],
            "group_by": ["model", "team"],
            "limits": { "rpm": 5 },
        }));
        let auth = make_auth(Some("team-1"), None);
        let mrl = make_model_rl("gpt-4.1-prod", "model-1", Some("openai"));
        let layer = match_policy_layer(
            &policy,
            "pol-2",
            &condition_input(&auth, Some(&mrl), None),
            REQUEST,
        )
        .expect("matches");
        assert_eq!(
            layer.bucket_key,
            "policy:v2:pol-2:team=team-1:model=model-1"
        );
    }

    #[test]
    fn tag_conditions_and_group_by_follow_the_effective_tags() {
        let policy = make_conditional_policy(serde_json::json!({
            "name": "per-department",
            "conditions": [
                { "dimension": "tag:bg", "operator": "==", "value": "cloud" }
            ],
            "group_by": ["tag:department", "team"],
            "limits": { "rpm": 20 },
        }));
        let mut auth = make_auth(Some("team-1"), None);
        auth.tags = std::sync::Arc::new(
            [
                ("bg".to_string(), "cloud".to_string()),
                ("department".to_string(), "r:d".to_string()),
            ]
            .into(),
        );
        let layer = match_policy_layer(
            &policy,
            "pol-t",
            &condition_input(&auth, None, None),
            REQUEST,
        )
        .expect("matches");
        assert_eq!(
            layer.bucket_key,
            "policy:v2:pol-t:team=team-1:tag:department=r%3Ad"
        );

        // No value for a group_by tag: not subject to the policy.
        auth.tags = std::sync::Arc::new([("bg".to_string(), "cloud".to_string())].into());
        assert!(match_policy_layer(
            &policy,
            "pol-t",
            &condition_input(&auth, None, None),
            REQUEST
        )
        .is_none());
        // No value for the condition tag: unmatched.
        auth.tags = Default::default();
        assert!(match_policy_layer(
            &policy,
            "pol-t",
            &condition_input(&auth, None, None),
            REQUEST
        )
        .is_none());
    }

    #[test]
    fn group_by_missing_dimension_skips_policy() {
        // Mirrors team_member semantics: a per-member split cannot apply
        // to a key that carries no user_id.
        let policy = make_conditional_policy(serde_json::json!({
            "name": "per-member",
            "conditions": [
                { "dimension": "team", "operator": "==", "value": "team-1" }
            ],
            "group_by": ["member"],
            "limits": { "rpm": 20 },
        }));
        let auth = make_auth(Some("team-1"), None);
        assert!(match_policy_layer(
            &policy,
            "pol-3",
            &condition_input(&auth, None, None),
            REQUEST
        )
        .is_none());
    }

    #[test]
    fn model_property_policy_defers_to_target_phase_on_routing() {
        let policy = make_conditional_policy(serde_json::json!({
            "name": "gpt4-family",
            "conditions": [
                { "dimension": "model_name", "operator": "~~", "value": "^gpt-4" }
            ],
            "limits": { "rpm": 10 },
        }));
        let auth = make_auth(Some("team-1"), None);
        let parent = make_model_rl("gpt4-group", "group-1", None);
        let input = condition_input(&auth, Some(&parent), None);
        // Request gate of a routing dispatch: deferred even though the
        // parent's name would match — the concrete target decides.
        assert!(match_policy_layer(&policy, "pol-4", &input, REQUEST_DEFERRING).is_none());
        // Per-target gate: matches the concrete target.
        let target = make_model_rl("gpt-4.1-prod", "model-1", Some("openai"));
        let target_input = condition_input(&auth, Some(&target), None);
        let layer = match_policy_layer(&policy, "pol-4", &target_input, PolicyPhase::ModelTarget)
            .expect("target matches");
        assert_eq!(layer.bucket_key, "policy:v2:pol-4");
    }

    #[test]
    fn group_referencing_policy_matches_at_target_phase_via_parent() {
        // AISIX-Cloud#1267: `model in [group uuid]` reserves at the
        // per-target gate because the condition input carries the
        // {target, parent} pair — previously the parent id was compared
        // nowhere and the policy never fired.
        let policy = make_conditional_policy(serde_json::json!({
            "name": "group-cap",
            "conditions": [
                { "dimension": "model", "operator": "in", "value": ["group-1"] }
            ],
            "group_by": ["member"],
            "limits": { "rph": 3 },
        }));
        let auth = make_auth(Some("team-1"), Some("user-a"));
        // Request gate of the routing dispatch: still deferred.
        let gate = make_model_rl("chat-group", "group-1", None);
        let gate_input = condition_input(&auth, Some(&gate), None);
        assert!(match_policy_layer(&policy, "pol-9", &gate_input, REQUEST_DEFERRING).is_none());
        // Per-target gate: the parent pair makes it match, bucketed per
        // member.
        let target = make_model_rl("gpt-4.1-prod", "model-1", Some("openai"));
        let parent = RoutingParent {
            name: "chat-group",
            entry_id: "group-1",
            tags: None,
            group: None,
        };
        let input = condition_input(&auth, Some(&target), Some(parent));
        let layer = match_policy_layer(&policy, "pol-9", &input, PolicyPhase::ModelTarget)
            .expect("group-referencing policy matches via the parent");
        assert_eq!(layer.bucket_key, "policy:v2:pol-9:member=user-a");
        // Direct dispatch to the member (no parent): must NOT match.
        let direct = condition_input(&auth, Some(&target), None);
        assert!(match_policy_layer(&policy, "pol-9", &direct, REQUEST).is_none());
    }

    #[test]
    fn group_by_model_buckets_on_target_not_parent() {
        // The pair extends MATCHING only: a group-referencing policy
        // splitting by model still buckets on the dispatched target id,
        // so per-member counters stay per concrete model.
        let policy = make_conditional_policy(serde_json::json!({
            "name": "group-per-model",
            "conditions": [
                { "dimension": "model", "operator": "in", "value": ["group-1"] }
            ],
            "group_by": ["model"],
            "limits": { "rpm": 1 },
        }));
        let auth = make_auth(Some("team-1"), None);
        let target = make_model_rl("gpt-4.1-prod", "model-1", Some("openai"));
        let parent = RoutingParent {
            name: "chat-group",
            entry_id: "group-1",
            tags: None,
            group: None,
        };
        let input = condition_input(&auth, Some(&target), Some(parent));
        let layer = match_policy_layer(&policy, "pol-10", &input, PolicyPhase::ModelTarget)
            .expect("matches via parent");
        assert_eq!(layer.bucket_key, "policy:v2:pol-10:model=model-1");
    }

    #[test]
    fn caller_facing_only_for_group_policies_that_do_not_split_per_member() {
        let auth = make_auth(Some("team-1"), None);
        let target = make_model_rl("gpt-4.1-prod", "model-1", Some("openai"));
        let parent = RoutingParent {
            name: "chat-group",
            entry_id: "group-1",
            tags: None,
            group: None,
        };
        let input = condition_input(&auth, Some(&target), Some(parent));
        let facing = |policy: serde_json::Value| {
            let policy = make_conditional_policy(policy);
            assert!(
                match_policy_layer(&policy, "pol", &input, PolicyPhase::ModelTarget).is_some(),
                "the target pass must match {:?}",
                policy.name
            );
            is_caller_facing(&policy, &input)
        };
        let group_leaf =
            serde_json::json!({ "dimension": "model", "operator": "in", "value": ["group-1"] });
        assert!(facing(serde_json::json!({
            "name": "group-pinned", "conditions": [group_leaf], "limits": { "rpm": 1 },
        })));
        assert!(facing(serde_json::json!({
            "name": "group-alias",
            "conditions": [{ "dimension": "model_name", "operator": "==", "value": "chat-group" }],
            "limits": { "rpm": 1 },
        })));
        assert!(!facing(serde_json::json!({
            "name": "member-pinned",
            "conditions": [{ "dimension": "model", "operator": "in", "value": ["model-1"] }],
            "limits": { "rpm": 1 },
        })));
        // One counter per member: counted per attempt in that member's bucket.
        assert!(!facing(serde_json::json!({
            "name": "group-per-model", "conditions": [group_leaf],
            "group_by": ["model"], "limits": { "rpm": 1 },
        })));
        assert!(!facing(serde_json::json!({
            "name": "group-per-provider", "conditions": [group_leaf],
            "group_by": ["provider"], "limits": { "rpm": 1 },
        })));
        // The provider is the member's: a group has none.
        assert!(!facing(serde_json::json!({
            "name": "group-openai",
            "conditions": [group_leaf, { "dimension": "provider", "operator": "==", "value": "openai" }],
            "limits": { "rpm": 1 },
        })));
        // The group alone settles an OR whatever the provider.
        assert!(facing(serde_json::json!({
            "name": "group-or-openai",
            "conditions": [{ "logic": "or", "children": [
                group_leaf, { "dimension": "provider", "operator": "==", "value": "openai" }
            ]}],
            "limits": { "rpm": 1 },
        })));
        // A negated provider condition depends on the member's provider
        // however it is negated.
        for not_anthropic in [
            serde_json::json!({ "dimension": "provider", "operator": "==", "negate": true, "value": "anthropic" }),
            serde_json::json!({ "logic": "and", "negate": true, "children": [
                { "dimension": "provider", "operator": "==", "value": "anthropic" }
            ]}),
            serde_json::json!({ "dimension": "provider", "operator": "~=", "value": "anthropic" }),
        ] {
            assert!(!facing(serde_json::json!({
                "name": "group-not-anthropic",
                "conditions": [group_leaf, not_anthropic],
                "limits": { "rpm": 1 },
            })));
        }
        // So does a condition only the member half of the model pair can
        // settle: the group differs from `model-2`, a sibling member may not.
        assert!(!facing(serde_json::json!({
            "name": "group-not-model-2",
            "conditions": [group_leaf, { "dimension": "model", "operator": "~=", "value": "model-2" }],
            "limits": { "rpm": 1 },
        })));
    }

    #[test]
    fn under_a_semantic_router_the_router_and_its_group_are_both_caller_facing() {
        let auth = make_auth(None, None);
        let target = make_model_rl("gpt-4.1-prod", "model-1", Some("openai"));
        let parent = RoutingParent {
            name: "router",
            entry_id: "router-1",
            tags: None,
            group: Some(RoutingGroup {
                name: "chat-group",
                entry_id: "group-1",
                tags: None,
            }),
        };
        let input = condition_input(&auth, Some(&target), Some(parent));
        let facing = |ids: &[&str]| {
            let policy = make_conditional_policy(serde_json::json!({
                "name": "p",
                "conditions": [{ "dimension": "model", "operator": "in", "value": ids }],
                "limits": { "rpm": 1 },
            }));
            assert!(match_policy_layer(&policy, "pol", &input, PolicyPhase::ModelTarget).is_some());
            is_caller_facing(&policy, &input)
        };
        assert!(facing(&["group-1"]));
        assert!(facing(&["router-1"]));
        assert!(!facing(&["model-1"]));
    }

    #[test]
    fn non_model_policy_not_rereserved_at_target_phase() {
        let policy = make_conditional_policy(serde_json::json!({
            "name": "team-pool",
            "conditions": [
                { "dimension": "team", "operator": "in", "value": ["team-1"] }
            ],
            "limits": { "rpm": 100 },
        }));
        let auth = make_auth(Some("team-1"), None);
        let target = make_model_rl("gpt-4.1-prod", "model-1", Some("openai"));
        let input = condition_input(&auth, Some(&target), None);
        // Reserved once at the request gate; the per-target scan must
        // not double-count it.
        assert!(match_policy_layer(&policy, "pol-5", &input, PolicyPhase::ModelTarget).is_none());
    }

    #[test]
    fn or_branch_matches_model_less_request() {
        // §3.3 rule 3: a missing dimension only fails its own leaf. An
        // MCP/A2A request (no model) still matches through the team
        // branch of an OR group — and, carrying a model-property leaf,
        // the policy is evaluated at the request gate because a
        // model-less request has no target phase.
        let policy = make_conditional_policy(serde_json::json!({
            "name": "team-or-provider",
            "conditions": [
                { "logic": "or", "children": [
                    { "dimension": "team", "operator": "==", "value": "team-1" },
                    { "dimension": "provider", "operator": "==", "value": "anthropic" }
                ]}
            ],
            "limits": { "rpm": 50 },
        }));
        let auth = make_auth(Some("team-1"), None);
        let layer = match_policy_layer(
            &policy,
            "pol-6",
            &condition_input(&auth, None, None),
            REQUEST,
        )
        .expect("matches via team branch");
        assert_eq!(layer.bucket_key, "policy:v2:pol-6");
    }

    #[test]
    fn classic_scope_rows_ignored_at_target_phase_except_model() {
        let team_policy = make_scoped_policy("team", "team-1");
        let auth = make_auth(Some("team-1"), Some("user-a"));
        let target = make_model_rl("gpt-4.1-prod", "model-1", Some("openai"));
        let input = condition_input(&auth, Some(&target), None);
        assert!(
            match_policy_layer(&team_policy, "pol-7", &input, PolicyPhase::ModelTarget).is_none()
        );

        let model_policy = make_scoped_policy("model", "model-1");
        let layer = match_policy_layer(&model_policy, "pol-8", &input, PolicyPhase::ModelTarget)
            .expect("model scope follows the target");
        assert_eq!(layer.bucket_key, "policy:model:model-1:pol-8");
    }
}
