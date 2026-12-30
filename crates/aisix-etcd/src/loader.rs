//! Turn raw etcd entries into a typed [`AisixSnapshot`].
//!
//! Flow:
//! 1. parse the key → `(kind, id)`
//! 2. validate the value against the kind's **lenient** JSON Schema —
//!    types, required fields, ranges and closed enums are enforced;
//!    unknown fields are not
//! 3. deserialise into the typed struct via `serde_ignored`, collecting
//!    the paths of any fields serde had to ignore
//! 4. insert into the appropriate [`ResourceTable`]
//!
//! Every row lands in one of three compatibility states (issue #871):
//!
//! - **incompatible** (RED): step 2 or 3 fails — the row is skipped and
//!   logged at ERROR, as today's contract genuinely cannot represent it;
//! - **partially compatible** (YELLOW): the row loaded but carried fields
//!   this build does not know — typically written by a newer control
//!   plane. It serves with those fields ignored, and the ignored paths
//!   are reported through [`BuildStats::partially_compatible`];
//! - fully compatible (GREEN): exact match, no signal.
//!
//! Rejected payloads are skipped, not fatal — this matches spec §2:
//! "the gateway does not abort on a single bad entry; it serves the
//! rest."

use aisix_core::credential::trim_fields;
use aisix_core::models::guardrail::HeadroomConfig;
use aisix_core::models::{
    validate_a2a_agent_lenient, validate_apikey_lenient, validate_cache_policy_lenient,
    validate_claim_mapping_lenient, validate_guardrail_attachment_lenient,
    validate_guardrail_lenient, validate_mcp_auth_settings_lenient, validate_mcp_policy_lenient,
    validate_mcp_server_lenient, validate_model_lenient, validate_observability_exporter_lenient,
    validate_oidc_provider_lenient, validate_passthrough_route_lenient,
    validate_provider_key_lenient, validate_rate_limit_policy_lenient, A2aAgent, ApiKey, AppliesTo,
    CachePolicy, ClaimMapping, Guardrail, GuardrailAttachment, GuardrailHookPoint, GuardrailKind,
    McpAuthSettings, McpPolicy, McpServer, Model, ObservabilityExporter, OidcProvider,
    PassthroughRoute, ProviderKey, RateLimitPolicy, SchemaError,
};
use aisix_core::models::{
    validate_budget_lenient, validate_budget_policy_lenient, validate_id_signing_key_lenient,
    validate_pricing_lenient, validate_secret_store_lenient, validate_team_lenient,
    validate_usage_accounting_lenient, validate_user_lenient, Budget, BudgetPolicy, IdSigningKey,
    Pricing, SecretStore, Team, UsageAccounting, User,
};
use aisix_core::resource::ResourceEntry;
use aisix_core::AisixSnapshot;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BinaryHeap};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::key::{PrefixScope, PrefixSet, ScopedKey};
use crate::provider::RawEntry;

/// Why the loader skipped an entry. Surfaced in [`RejectedEntry`] so
/// the heartbeat / health surface can tell operators what kind of
/// problem hit each row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectionKind {
    /// Key didn't match the `<prefix>/<kind>/<id>` shape.
    BadKey,
    /// Value bytes didn't parse as JSON.
    NonJson,
    /// JSON parsed but failed the kind's JSON Schema.
    SchemaFailed,
    /// JSON Schema passed but serde deserialization refused — e.g. a
    /// duplicate field via a rename alias, or an unknown field inside a
    /// tagged enum whose shape stays closed.
    ParseFailed,
    /// Key referenced a `kind` segment we don't know about. Logged at
    /// debug normally but counted here so unknown kinds show up too.
    UnknownKind,
}

impl RejectionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BadKey => "bad_key",
            Self::NonJson => "non_json",
            Self::SchemaFailed => "schema_failed",
            Self::ParseFailed => "parse_failed",
            Self::UnknownKind => "unknown_kind",
        }
    }
}

/// One rejected etcd entry. Captured by the loader on every skip path
/// so the data plane can report back to the control plane via heartbeat
/// — without this signal a user who saved an invalid row in the
/// dashboard sees "Saved successfully" but has no way to learn the DP
/// dropped it. See issue #115.
///
/// `timestamp_unix_secs` is wall-clock seconds-since-epoch so the
/// heartbeat / dashboard can age-out old rejections without parsing
/// a [`SystemTime`] across the wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectedEntry {
    pub key: String,
    pub kind: RejectionKind,
    pub error: String,
    pub timestamp_unix_secs: u64,
    /// Unix seconds since when this key has been serving its last known
    /// good value instead of the rejected bytes (#871). Always `None` as
    /// produced by the loader — the supervisor joins its retained
    /// stale-serving state in on read, so the heartbeat reports the
    /// staleness age next to the rejection.
    pub stale_serving_since_unix_secs: Option<u64>,
}

impl RejectedEntry {
    fn new(key: impl Into<String>, kind: RejectionKind, error: impl Into<String>) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            key: key.into(),
            kind,
            error: error.into(),
            timestamp_unix_secs: now,
            stale_serving_since_unix_secs: None,
        }
    }
}

/// One unknown-field observation from a row that still loaded — the
/// YELLOW ("partially compatible") state of issue #871. One entry per
/// (kind, field path), so a fleet-wide additive CP change produces one
/// entry per field instead of one per resource; the rows carrying it are
/// counted in full and named up to a bound. Kept apart from
/// [`RejectedEntry`] so YELLOW volume can never evict RED entries from the
/// retained rejection buffer.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct PartialCompatEntry {
    /// Resource kind segment as it appears in the etcd key
    /// (e.g. `api_keys`).
    pub kind: String,
    /// Dotted path of the ignored field inside the document
    /// (e.g. `quota_profile` or `rate_limit.burst`). Array indices are
    /// normalized to a `[]` segment (`routing.targets.[].priority`) so the
    /// entry count is bounded by the document shape, not the data volume.
    pub field: String,
    /// Number of rows of this kind carrying this unknown field in the
    /// build.
    pub count: usize,
    /// Ids of those rows, sorted. Shorter than `count` when a cap of
    /// [`aggregate_partial_compat`] cut it, down to empty.
    pub resource_ids: Vec<String>,
}

/// The unknown fields one loaded row carried, keyed by its full etcd
/// key. This is the per-row form the supervisor merges into its
/// retained YELLOW state on incremental watch events (a re-put of the
/// same key replaces its entry; a delete removes it); the aggregated
/// [`PartialCompatEntry`] form is derived from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialCompatRow {
    /// Full etcd key of the row.
    pub key: String,
    /// Resource kind segment (e.g. `api_keys`).
    pub kind: String,
    /// The key's part after `/<kind>/`.
    pub id: String,
    /// Ignored field paths, index-normalized and deduplicated, sorted.
    pub fields: Vec<String>,
}

/// Cap on the ids one [`PartialCompatEntry`] lists.
const MAX_RESOURCE_IDS_PER_ENTRY: usize = 50;

/// Cap on the ids one resource kind lists over all its entries, so a kind
/// with a field path per map key (`exhausted_members.<member>.…`) cannot use
/// up the total before the kinds sorting after it are reached.
const MAX_RESOURCE_IDS_PER_KIND: usize = 512;

/// Cap on the ids one aggregate lists over all its entries. The control
/// plane drops a heartbeat body above 1 MiB whole, and one row can appear
/// under [`MAX_REPORTED_FIELDS_PER_ROW`] fields, so the per-entry cap alone
/// does not bound the body.
const MAX_RESOURCE_IDS_TOTAL: usize = 2048;

/// Aggregate per-row unknown-field observations into the reporting form:
/// one entry per (kind, field path) with the number of rows carrying it and
/// their ids, sorted by kind then field.
///
/// The output does not depend on the order of `rows`: each entry lists its
/// smallest ids, and entries take from their kind's cap and the total cap in
/// output order.
pub fn aggregate_partial_compat(rows: &[PartialCompatRow]) -> Vec<PartialCompatEntry> {
    let mut entries: BTreeMap<(&str, &str), (usize, BinaryHeap<&str>)> = BTreeMap::new();
    for row in rows {
        for field in &row.fields {
            let (count, ids) = entries.entry((&row.kind, field)).or_default();
            *count += 1;
            ids.push(&row.id);
            if ids.len() > MAX_RESOURCE_IDS_PER_ENTRY {
                ids.pop();
            }
        }
    }
    let mut total_left = MAX_RESOURCE_IDS_TOTAL;
    let mut kind_left = MAX_RESOURCE_IDS_PER_KIND;
    let mut current_kind = "";
    entries
        .into_iter()
        .map(|((kind, field), (count, ids))| {
            if kind != current_kind {
                current_kind = kind;
                kind_left = MAX_RESOURCE_IDS_PER_KIND;
            }
            let mut ids = ids.into_sorted_vec();
            ids.truncate(kind_left.min(total_left));
            kind_left -= ids.len();
            total_left -= ids.len();
            PartialCompatEntry {
                kind: kind.to_string(),
                field: field.to_string(),
                count,
                resource_ids: ids.into_iter().map(str::to_string).collect(),
            }
        })
        .collect()
}

/// Counts of rejected entries during a build, plus the rejection
/// list itself. The counts stay handy for metrics; the list is what
/// the heartbeat sends upstream so the dashboard can show "your DP
/// rejected these resources, here's why."
///
/// `Copy` is dropped because the rejections vec can be large; existing
/// call sites that took `BuildStats` by value continue to work via
/// the auto-derived `Clone` (only invoked explicitly when needed).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BuildStats {
    pub accepted: usize,
    pub schema_rejected: usize,
    pub parse_rejected: usize,
    pub unknown_kind: usize,
    pub key_rejected: usize,
    /// Detailed reject list. One entry per skipped row, in the order
    /// the loader processed them. Capacity is whatever the caller's
    /// upstream provider feeds in; the supervisor caps its retained
    /// buffer separately.
    pub rejections: Vec<RejectedEntry>,
    /// Unknown-field observations from rows that loaded anyway,
    /// aggregated per (kind, field path). Empty when every row matched
    /// its schema exactly.
    pub partially_compatible: Vec<PartialCompatEntry>,
    /// The same observations in per-row form (etcd key → ignored
    /// fields), for the supervisor's incremental watch-event merging.
    pub partial_rows: Vec<PartialCompatRow>,
}

/// Build a fresh snapshot from raw entries. Never fails — bad rows are
/// counted in [`BuildStats`] and skipped. The prefix set both strips the
/// prefix before key parsing and decides which prefix a key came from,
/// which is what selects the table a `pricing` row lands in.
pub fn build_snapshot(prefixes: &PrefixSet, entries: &[RawEntry]) -> (AisixSnapshot, BuildStats) {
    let snapshot = AisixSnapshot::new();
    let mut stats = BuildStats::default();

    for raw in entries {
        let parsed = match prefixes.resolve(&raw.key) {
            Ok(k) => k,
            Err(err) => {
                tracing::warn!(key = %raw.key, error = %err, "skipping etcd entry with bad key");
                stats.key_rejected += 1;
                stats.rejections.push(RejectedEntry::new(
                    raw.key.clone(),
                    RejectionKind::BadKey,
                    err.to_string(),
                ));
                continue;
            }
        };

        let value: Value = match serde_json::from_slice(&raw.value) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(key = %raw.key, error = %err, "skipping non-JSON etcd entry");
                stats.parse_rejected += 1;
                stats.rejections.push(RejectedEntry::new(
                    raw.key.clone(),
                    RejectionKind::NonJson,
                    err.to_string(),
                ));
                continue;
            }
        };

        // The shared catalog carries prices and nothing else. Anything
        // else written there is refused outright rather than loaded into
        // the environment's tables: the global prefix is written by a
        // different authority, and every other kind is environment-scoped
        // by definition.
        //
        // This reports `UnknownKind`, which since #1207 the status handle
        // treats as forward compatibility: the row lands in `unknown_kinds[]`
        // and does NOT flip `aisix_config_last_reload_successful`, even when
        // the kind is one this build knows perfectly well and is merely
        // misplaced. Deliberate, and the divergence it creates is bounded:
        // the control plane's own filter only suppresses a kind no released
        // gateway reads (`dpfloor.UnreadByEveryRelease`), so a misplaced
        // KNOWN kind is still stored and shown red on the environment
        // overview — an operator learns about it there, from the plane that
        // wrote it. Splitting the two apart here would need a new rejection
        // reason on the heartbeat wire, whose vocabulary the control plane
        // pins in a closed enum, and only the control plane writes this
        // prefix (today: `pricing` alone), so the case needs a projection
        // bug or a hand-written key to occur at all.
        if parsed.scope == PrefixScope::Global && parsed.kind != "pricing" {
            tracing::warn!(
                key = %raw.key,
                kind = %parsed.kind,
                "rejecting etcd entry: the global prefix carries `pricing` documents only",
            );
            stats.unknown_kind += 1;
            stats.rejections.push(RejectedEntry::new(
                raw.key.clone(),
                RejectionKind::UnknownKind,
                format!(
                    "kind {:?} is not accepted under the global prefix, which carries \
                     `pricing` documents only",
                    parsed.kind
                ),
            ));
            continue;
        }

        match parsed.kind {
            "models" => {
                if let Some(mut entry) = validate_and_parse::<Model>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_model_lenient,
                    &mut stats,
                ) {
                    // Known-but-kind-inapplicable knobs load stripped and
                    // report through the same partially-compatible channel
                    // as unknown fields — the strict write path rejects
                    // these shapes, stored rows must keep loading.
                    let stripped = entry.value.strip_kind_inapplicable();
                    if !stripped.is_empty() {
                        let fields: Vec<String> = stripped
                            .iter()
                            .map(|f| format!("inapplicable:{f}"))
                            .collect();
                        warn_partial_compat_deduped(&raw.key, parsed.kind, &fields);
                        // MERGE into this key's existing partial-compat
                        // row rather than pushing a second one: a row can
                        // carry BOTH unknown fields (pushed inside
                        // validate_and_parse) and inapplicable knobs, and
                        // the supervisor keys its retained report by etcd
                        // key — two rows for one key would drop one half
                        // (resync overwrites, watch takes the first).
                        merge_partial_compat_fields(&mut stats, &raw.key, parsed, fields);
                    }
                    snapshot.models.insert(entry);
                }
            }
            "api_keys" => {
                if let Some(entry) = validate_and_parse::<ApiKey>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_apikey_lenient,
                    &mut stats,
                ) {
                    snapshot.apikeys.insert(entry);
                }
            }
            "provider_keys" => {
                if let Some(mut entry) = validate_and_parse::<ProviderKey>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_provider_key_lenient,
                    &mut stats,
                ) {
                    trim_fields(&mut entry.value);
                    snapshot.provider_keys.insert(entry);
                }
            }
            "guardrails" => {
                if let Some(mut entry) = validate_and_parse::<Guardrail>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_guardrail_lenient,
                    &mut stats,
                ) {
                    // Older gateways can load the disabled PII row without enforcing it.
                    if !entry.value.enabled
                        && entry.value.hook_point == GuardrailHookPoint::Input
                        && matches!(entry.value.config, GuardrailKind::Pii(_))
                    {
                        if let Some(config) = value
                            .get("headroom")
                            .and_then(|config| HeadroomConfig::deserialize(config).ok())
                        {
                            entry.value.config = GuardrailKind::Headroom(config);
                            entry.value.enabled = true;
                        }
                    }
                    trim_fields(&mut entry.value);
                    snapshot.guardrails.insert(entry);
                }
            }
            "guardrail_attachments" => {
                if let Some(entry) = validate_and_parse::<GuardrailAttachment>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_guardrail_attachment_lenient,
                    &mut stats,
                ) {
                    snapshot.guardrail_attachments.insert(entry);
                }
            }
            "cache_policies" => {
                if let Some(entry) = validate_and_parse::<CachePolicy>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_cache_policy_lenient,
                    &mut stats,
                ) {
                    if entry.value.applies_to_model_id.is_none()
                        && entry.value.parsed_applies_to(&snapshot) == AppliesTo::Unknown
                    {
                        tracing::warn!(
                            key = %raw.key,
                            policy = %entry.value.name,
                            applies_to = %entry.value.applies_to,
                            "cache policy matches no request: applies_to is not \"all\", \
                             \"model:<name>\" or \"api_key:<id>\""
                        );
                    }
                    snapshot.cache_policies.insert(entry);
                }
            }
            "observability_exporters" => {
                if let Some(mut entry) = validate_and_parse::<ObservabilityExporter>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_observability_exporter_lenient,
                    &mut stats,
                ) {
                    trim_fields(&mut entry.value);
                    snapshot.observability_exporters.insert(entry);
                }
            }
            "rate_limit_policies" => {
                // The condition-tree caps, operator×dimension matrix and
                // regex compilability are beyond the JSON Schema — the
                // semantic hook rejects such rows inside
                // `validate_and_parse`, BEFORE any accept accounting, so a
                // failing row is indistinguishable from a schema failure
                // everywhere downstream (`apply_put` gates success on
                // `stats.accepted`, partial-compat state is never
                // recorded for a row that does not serve).
                if let Some(entry) = validate_and_parse_with_semantics::<RateLimitPolicy>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_rate_limit_policy_lenient,
                    |p| p.validate_semantics(),
                    &mut stats,
                ) {
                    snapshot.rate_limit_policies.insert(entry);
                }
            }
            "mcp_servers" => {
                // An OpenAPI document that yields no tool would register a
                // server serving nothing — rejected like a schema failure.
                if let Some(mut entry) = validate_and_parse_with_semantics::<McpServer>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_mcp_server_lenient,
                    |s| s.validate_semantics(),
                    &mut stats,
                ) {
                    trim_fields(&mut entry.value);
                    snapshot.mcp_servers.insert(entry);
                }
            }
            "mcp_policies" => {
                if let Some(entry) = validate_and_parse::<McpPolicy>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_mcp_policy_lenient,
                    &mut stats,
                ) {
                    snapshot.mcp_policies.insert(entry);
                }
            }
            "passthrough_routes" => {
                if let Some(entry) = validate_and_parse::<PassthroughRoute>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_passthrough_route_lenient,
                    &mut stats,
                ) {
                    snapshot.passthrough_routes.insert(entry);
                }
            }
            "a2a_agents" => {
                if let Some(mut entry) = validate_and_parse::<A2aAgent>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_a2a_agent_lenient,
                    &mut stats,
                ) {
                    trim_fields(&mut entry.value);
                    snapshot.a2a_agents.insert(entry);
                }
            }
            "oidc_providers" => {
                // Which fields a provider requires depends on its
                // verification mode, which the schema cannot express
                // (`issuer`/`audiences` for JWKS mode, no `jwks_uri` and
                // a 32-byte floor for HMAC mode) — the semantic hook
                // rejects such rows the same way a schema failure is
                // rejected, so a provider that could not verify anything
                // never enters the snapshot.
                if let Some(mut entry) = validate_and_parse_with_semantics::<OidcProvider>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_oidc_provider_lenient,
                    |p| p.validate_semantics(),
                    &mut stats,
                ) {
                    trim_fields(&mut entry.value);
                    snapshot.oidc_providers.insert(entry);
                }
            }
            "claim_mappings" => {
                if let Some(entry) = validate_and_parse::<ClaimMapping>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_claim_mapping_lenient,
                    &mut stats,
                ) {
                    snapshot.claim_mappings.insert(entry);
                }
            }
            "mcp_auth_settings" => {
                if let Some(entry) = validate_and_parse::<McpAuthSettings>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_mcp_auth_settings_lenient,
                    &mut stats,
                ) {
                    snapshot.mcp_auth_settings.insert(entry);
                }
            }
            "teams" => {
                if let Some(entry) = validate_and_parse::<Team>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_team_lenient,
                    &mut stats,
                ) {
                    snapshot.teams.insert(entry);
                }
            }
            "users" => {
                if let Some(entry) = validate_and_parse::<User>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_user_lenient,
                    &mut stats,
                ) {
                    snapshot.users.insert(entry);
                }
            }
            "budgets" => {
                if let Some(entry) = validate_and_parse_with_semantics::<Budget>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_budget_lenient,
                    Budget::validate_semantics,
                    &mut stats,
                ) {
                    snapshot.budgets.insert(entry);
                }
            }
            "budget_policy" => {
                if let Some(entry) = validate_and_parse_with_semantics::<BudgetPolicy>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_budget_policy_lenient,
                    BudgetPolicy::validate_semantics,
                    &mut stats,
                ) {
                    snapshot.budget_policy.insert(entry);
                }
            }
            "id_signing_key" => {
                // A secret too short to sign with is rejected like a
                // schema failure, so the jobs surface answers 503 instead
                // of signing with it.
                if let Some(entry) = validate_and_parse_with_semantics::<IdSigningKey>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_id_signing_key_lenient,
                    |k| k.validate_semantics(),
                    &mut stats,
                ) {
                    snapshot.id_signing_key.insert(entry);
                }
            }
            "secret_stores" => {
                if let Some(mut entry) = validate_and_parse::<SecretStore>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_secret_store_lenient,
                    &mut stats,
                ) {
                    trim_fields(&mut entry.value);
                    snapshot.secret_stores.insert(entry);
                }
            }
            "usage_accounting" => {
                if let Some(entry) = validate_and_parse::<UsageAccounting>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_usage_accounting_lenient,
                    &mut stats,
                ) {
                    snapshot.usage_accounting.insert(entry);
                }
            }
            "pricing" => {
                if let Some(entry) = validate_and_parse::<Pricing>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_pricing_lenient,
                    &mut stats,
                ) {
                    // Which table follows from the prefix, not the kind:
                    // an environment document overrides the catalog entry
                    // carrying the same `key`.
                    match parsed.scope {
                        PrefixScope::Environment => snapshot.pricing.insert(entry),
                        PrefixScope::Global => snapshot.global_pricing.insert(entry),
                    }
                }
            }
            other => {
                tracing::debug!(key = %raw.key, kind = %other, "unknown etcd kind; skipping");
                stats.unknown_kind += 1;
                stats.rejections.push(RejectedEntry::new(
                    raw.key.clone(),
                    RejectionKind::UnknownKind,
                    format!("unknown kind {other:?}"),
                ));
            }
        }
    }

    stats.partially_compatible = aggregate_partial_compat(&stats.partial_rows);
    (snapshot, stats)
}

fn validate_and_parse<T>(
    key: &str,
    revision: i64,
    parsed: ScopedKey<'_>,
    value: &Value,
    validate: fn(&Value) -> Result<(), SchemaError>,
    stats: &mut BuildStats,
) -> Option<ResourceEntry<T>>
where
    T: DeserializeOwned,
{
    validate_and_parse_with_semantics(key, revision, parsed, value, validate, |_| Ok(()), stats)
}

/// [`validate_and_parse`] plus a typed semantic hook, run after serde
/// succeeds but BEFORE any accept accounting. A semantic failure is
/// recorded exactly like a schema failure (RED, `schema_rejected`,
/// [`RejectionKind::SchemaFailed`]) and the row contributes nothing to
/// `accepted`/`partial_rows` — so `Supervisor::apply_put`, which gates
/// success on `stats.accepted`, retains the last-good value and
/// surfaces the rejection, instead of reporting a silent no-op apply.
fn validate_and_parse_with_semantics<T>(
    key: &str,
    revision: i64,
    parsed: ScopedKey<'_>,
    value: &Value,
    validate: fn(&Value) -> Result<(), SchemaError>,
    semantic: fn(&T) -> Result<(), String>,
    stats: &mut BuildStats,
) -> Option<ResourceEntry<T>>
where
    T: DeserializeOwned,
{
    // RED: the lenient schema still enforces types, required fields,
    // ranges and closed enums — a failure here means this build cannot
    // represent the row at all, so it is skipped. ERROR, not warn: under
    // the supported CP-before-DP upgrade order this is the signal that a
    // resource stopped applying on this instance.
    if let Err(err) = validate(value) {
        tracing::error!(key = %key, error = %err, "schema validation failed; skipping (incompatible row)");
        stats.schema_rejected += 1;
        stats.rejections.push(RejectedEntry::new(
            key,
            RejectionKind::SchemaFailed,
            err.to_string(),
        ));
        return None;
    }

    let mut ignored: Vec<String> = Vec::new();
    match serde_ignored::deserialize::<_, _, T>(value, |path| {
        ignored.push(normalize_ignored_path(&path.to_string()));
    }) {
        Ok(t) => {
            if let Err(err) = semantic(&t) {
                tracing::error!(key = %key, error = %err, "semantic validation failed; skipping (incompatible row)");
                stats.schema_rejected += 1;
                stats
                    .rejections
                    .push(RejectedEntry::new(key, RejectionKind::SchemaFailed, err));
                return None;
            }
            stats.accepted += 1;
            // `serde_ignored` is blind inside serde-buffered content, which
            // for some kinds is the whole config subtree; those take their
            // unknown-field paths off the schema instead.
            if let Some(resource) = schema_reported_resource(parsed.kind) {
                ignored.extend(
                    aisix_core::models::unknown_field_paths(resource, value)
                        .iter()
                        .map(|path| normalize_ignored_path(path)),
                );
            }
            if !ignored.is_empty() {
                // YELLOW: loaded, but fields this build does not know were
                // ignored. Which side is ahead is not knowable here — see
                // `warn_partial_compat_deduped`.
                ignored.sort_unstable();
                ignored.dedup();
                // A single document can carry an arbitrary number of
                // unknown fields with arbitrary-length names; everything
                // captured here flows into logs, the retained map, the
                // status JSON and the heartbeat body. Cap per row — the
                // sentinel keeps the truncation visible in every report.
                if ignored.len() > MAX_REPORTED_FIELDS_PER_ROW {
                    ignored.truncate(MAX_REPORTED_FIELDS_PER_ROW);
                    ignored.push("...truncated".to_string());
                }
                warn_partial_compat_deduped(key, parsed.kind, &ignored);
                stats.partial_rows.push(PartialCompatRow {
                    key: key.to_string(),
                    kind: parsed.kind.to_string(),
                    id: parsed.id.to_string(),
                    fields: ignored,
                });
            }
            Some(ResourceEntry::new(parsed.id, t, revision))
        }
        Err(err) => {
            // RED: schema passed but serde refused — a duplicate field via
            // a rename alias, or an unknown field inside a tagged enum
            // whose shape stays closed.
            tracing::error!(key = %key, error = %err, "serde parse failed after schema pass (incompatible row)");
            stats.parse_rejected += 1;
            stats.rejections.push(RejectedEntry::new(
                key,
                RejectionKind::ParseFailed,
                err.to_string(),
            ));
            None
        }
    }
}

/// The schema resource name behind an etcd row kind, for the kinds whose
/// unknown fields `serde_ignored` cannot see: `guardrails` and
/// `observability_exporters` deserialise their entire config through a
/// `#[serde(flatten)]`ed tagged enum, `models` and `rate_limit_policies`
/// through untagged variants (`OnEmbeddingFailure`, `ConditionNode`). Serde
/// buffers all of it, so the ignored-field callback never fires there and
/// the row would load silently. Every other kind is fully covered by
/// `serde_ignored`; the two sources overlap harmlessly, since the paths are
/// normalized the same way and deduped.
fn schema_reported_resource(row_kind: &str) -> Option<&'static str> {
    match row_kind {
        "guardrails" => Some("guardrail"),
        "observability_exporters" => Some("observability_exporter"),
        "models" => Some("model"),
        "rate_limit_policies" => Some("rate_limit_policy"),
        "secret_stores" => Some("secret_store"),
        _ => None,
    }
}

/// Cap on ignored-field paths reported per row. A row over the cap keeps
/// its first entries (sorted) plus a `...truncated` sentinel, so the
/// truncation shows up in every downstream report instead of silently
/// under-counting.
const MAX_REPORTED_FIELDS_PER_ROW: usize = 64;

/// Normalize a `serde_ignored` path into document terms: array indices
/// become `[]` so the aggregated report stays bounded by the document
/// shape (`targets.0.x` and `targets.1.x` are one field, not two), and
/// the `?` segments serde_ignored emits for `Option` wrapping layers —
/// invisible in the JSON — are dropped (`rate_limit.?.burst` →
/// `rate_limit.burst`).
///
/// Lossy by design: a map key that is itself all digits (or literally
/// `?`) aliases with the normalized forms and merges counts, in the
/// aggregate and in the WARN line alike. The actionable signal is the
/// field name per kind, not which array element carried it.
fn normalize_ignored_path(path: &str) -> String {
    path.split('.')
        .filter(|seg| *seg != "?")
        .map(|seg| {
            if seg.parse::<usize>().is_ok() {
                "[]"
            } else {
                seg
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Add `fields` to the partial-compat row already recorded for `key`
/// this build, or start one if none exists. Exactly one row per etcd key
/// so the supervisor's key-addressed retained report never drops a half
/// (a row with both unknown AND inapplicable fields). `rfind` because
/// `validate_and_parse` pushes the unknown-fields row for this same key
/// moments earlier — it is at or near the tail.
fn merge_partial_compat_fields(
    stats: &mut BuildStats,
    key: &str,
    parsed: ScopedKey<'_>,
    fields: Vec<String>,
) {
    match stats.partial_rows.iter_mut().rfind(|r| r.key == key) {
        Some(row) => {
            row.fields.extend(fields);
            row.fields.sort_unstable();
            row.fields.dedup();
        }
        None => stats.partial_rows.push(PartialCompatRow {
            key: key.to_string(),
            kind: parsed.kind.to_string(),
            id: parsed.id.to_string(),
            fields,
        }),
    }
}

/// WARN once per (kind, field-set) for the process lifetime. Resyncs
/// rebuild the whole snapshot on a cadence; without dedup every cycle
/// would re-log every YELLOW row. The set is capped: past the cap new
/// combinations keep logging (never silently dropped) but are no longer
/// remembered, so a pathological fleet re-logs on each resync instead
/// of growing memory without bound.
///
/// The message names what this build knows and stops there. It used to
/// add "likely written by a newer control plane", which is wrong exactly
/// half the time and wrong in the situation that produces most of these
/// lines: an UPGRADE, where the new data plane meets rows an OLDER
/// control plane wrote with a field this build has since dropped
/// (AISIX-Cloud#1435 saw `ignored_fields=mandatory` reported that way).
/// A misdirected diagnostic on the one path where unknown fields are
/// expected sends the reader looking at the wrong side of the fleet.
///
/// The direction is not merely unreported, it is unobservable from here:
/// a retired field leaves no trace in this build — no tombstone, no
/// "must not exist" list — so "unknown" cannot be split into "added
/// since" and "removed since". Naming the field and its consequence is
/// the whole of what this side can say.
fn warn_partial_compat_deduped(key: &str, kind: &str, fields: &[String]) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};

    const MAX_REMEMBERED: usize = 1024;
    static WARNED: OnceLock<Mutex<HashSet<(String, String)>>> = OnceLock::new();

    let fields_joined = fields.join(",");
    let entry = (kind.to_string(), fields_joined);
    // Poison-tolerant: this set only dedupes log lines, so a panic while
    // the lock was held (e.g. inside a tracing subscriber) must not wedge
    // every subsequent snapshot build in the supervisor task.
    let mut warned = WARNED
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if warned.contains(&entry) {
        return;
    }
    tracing::warn!(
        key = %key,
        kind = %kind,
        ignored_fields = %entry.1,
        "row loaded with unknown fields ignored (partially compatible); this \
         build does not define them, so whatever they configure is not \
         enforced here"
    );
    if warned.len() < MAX_REMEMBERED {
        warned.insert(entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::models::CredentialFields;

    /// The environment prefix alone — what every case below that says
    /// nothing about scopes is built on.
    fn env_prefixes() -> PrefixSet {
        PrefixSet::single("/aisix")
    }

    /// Environment `/aisix/<env>/` plus the shared catalog
    /// `/aisix/global/`, the shape a managed gateway watches.
    fn scoped_prefixes() -> PrefixSet {
        PrefixSet::new(vec![
            crate::key::WatchedPrefix::environment("/aisix/env-1/"),
            crate::key::WatchedPrefix::global("/aisix/global/"),
        ])
    }

    fn raw(key: &str, value: &[u8], rev: i64) -> RawEntry {
        RawEntry {
            key: key.into(),
            value: value.to_vec(),
            revision: rev,
        }
    }

    const VALID_MODEL: &[u8] = br#"{
        "display_name": "my-gpt4",
        "provider": "openai",
        "model_name": "gpt-4o",
        "provider_key_id": "11111111-1111-1111-1111-111111111111"
    }"#;

    const VALID_APIKEY: &[u8] = br#"{
        "key_hash": "1460db1b6902f8b1fc2a40d9381a24d0fd22c3bc1b2c6f999c521da73776fbe0",
        "allowed_models": ["my-gpt4"]
    }"#;

    #[test]
    fn builds_snapshot_for_happy_entries() {
        let entries = vec![
            raw("/aisix/models/m-1", VALID_MODEL, 2),
            raw("/aisix/api_keys/k-1", VALID_APIKEY, 3),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);

        assert_eq!(stats.accepted, 2);
        assert_eq!(snap.models.len(), 1);
        assert_eq!(snap.apikeys.len(), 1);
        assert_eq!(snap.models.get_by_name("my-gpt4").unwrap().id, "m-1");
        // by_name index for ApiKey is keyed by key_hash (§9A.7B.4).
        assert_eq!(
            snap.apikeys
                .get_by_name("1460db1b6902f8b1fc2a40d9381a24d0fd22c3bc1b2c6f999c521da73776fbe0")
                .unwrap()
                .id,
            "k-1"
        );
    }

    #[test]
    fn malformed_json_is_skipped_not_fatal() {
        let entries = vec![
            raw("/aisix/models/bad", b"not-json", 1),
            raw("/aisix/models/good", VALID_MODEL, 2),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.parse_rejected, 1);
        assert_eq!(stats.accepted, 1);
        assert_eq!(snap.models.len(), 1);
    }

    #[test]
    fn schema_failure_is_counted() {
        // After #302 Phase A `provider` is a free-form string. Use a
        // genuine schema violation (empty `display_name`) to keep the
        // rejection-path test meaningful.
        let entries = vec![raw(
            "/aisix/models/bad-shape",
            br#"{"display_name":"","provider":"openai","model_name":"large","provider_key_id":"pk-1"}"#,
            1,
        )];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.schema_rejected, 1);
        assert_eq!(stats.accepted, 0);
    }

    const PRICE: &[u8] = br#"{"key":"openai/gpt-4o","input_per_1k":0.005,"output_per_1k":0.015}"#;

    #[test]
    fn a_pricing_document_lands_in_the_table_its_prefix_selects() {
        let entries = vec![
            raw("/aisix/env-1/pricing/env-p", PRICE, 1),
            raw("/aisix/global/pricing/global-p", PRICE, 2),
        ];
        let (snap, stats) = build_snapshot(&scoped_prefixes(), &entries);
        assert_eq!(stats.accepted, 2);
        assert!(stats.rejections.is_empty(), "{:?}", stats.rejections);
        // Two tables, not one: the whole point of the split is that an
        // environment document can win over the catalog document carrying
        // the same `key`.
        assert_eq!(snap.pricing.len(), 1);
        assert_eq!(snap.global_pricing.len(), 1);
        assert!(snap.pricing.get_by_id("env-p").is_some());
        assert!(snap.global_pricing.get_by_id("global-p").is_some());
        // Indexed by `key`, which is what `pricing_key` resolves through.
        assert_eq!(
            snap.global_pricing.get_by_name("openai/gpt-4o").unwrap().id,
            "global-p"
        );
    }

    #[test]
    fn the_global_prefix_refuses_every_kind_but_pricing() {
        // A well-formed model document — it would load without complaint
        // under the environment prefix. Written under the global one it
        // must not reach the snapshot at all: that prefix is written by a
        // different authority, and every other kind is environment-scoped.
        let model = br#"{"display_name":"m","provider":"openai","model_name":"gpt-4o","provider_key_id":"11111111-1111-1111-1111-111111111111"}"#;
        let entries = vec![
            raw("/aisix/global/models/smuggled", model, 1),
            raw("/aisix/global/api_keys/smuggled-key", br#"{"key_hash":"91ed2dbc407561556f3e7be98ba0bd2a57986d6a868c482d867d19c6d40d201c"}"#, 2),
            raw("/aisix/global/pricing/ok", PRICE, 3),
        ];
        let (snap, stats) = build_snapshot(&scoped_prefixes(), &entries);
        assert_eq!(snap.models.len(), 0);
        assert_eq!(snap.apikeys.len(), 0);
        assert_eq!(snap.global_pricing.len(), 1);
        assert_eq!(stats.accepted, 1);
        assert_eq!(stats.unknown_kind, 2);
        assert_eq!(stats.rejections.len(), 2);
        for r in &stats.rejections {
            assert_eq!(r.kind, RejectionKind::UnknownKind);
            assert!(
                r.error.contains("global prefix"),
                "rejection should say why, got {:?}",
                r.error
            );
        }
    }

    #[test]
    fn the_same_kinds_still_load_under_the_environment_prefix() {
        // The mirror of the case above: the gate is scoped to the global
        // prefix and must not have narrowed the environment's kinds.
        let model = br#"{"display_name":"m","provider":"openai","model_name":"gpt-4o","provider_key_id":"11111111-1111-1111-1111-111111111111"}"#;
        let entries = vec![raw("/aisix/env-1/models/m-1", model, 1)];
        let (snap, stats) = build_snapshot(&scoped_prefixes(), &entries);
        assert_eq!(stats.accepted, 1);
        assert_eq!(snap.models.len(), 1);
    }

    #[test]
    fn a_pricing_document_missing_a_price_is_rejected() {
        // All three fields ARE the document; a row missing one prices
        // nothing, so the read path refuses it rather than defaulting.
        let entries = vec![
            raw(
                "/aisix/global/pricing/no-out",
                br#"{"key":"k","input_per_1k":1.0}"#,
                1,
            ),
            raw(
                "/aisix/global/pricing/no-key",
                br#"{"input_per_1k":1.0,"output_per_1k":2.0}"#,
                2,
            ),
        ];
        let (snap, stats) = build_snapshot(&scoped_prefixes(), &entries);
        assert_eq!(snap.global_pricing.len(), 0);
        assert_eq!(stats.schema_rejected, 2);
    }

    #[test]
    fn unknown_kinds_are_skipped() {
        let entries = vec![raw("/aisix/unknown_kind/x-1", b"{}", 1)];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.unknown_kind, 1);
        assert!(snap.models.is_empty());
        assert!(snap.apikeys.is_empty());
    }

    #[test]
    fn bad_key_shape_is_counted_separately() {
        let entries = vec![raw("/other/models/a", VALID_MODEL, 1)];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.key_rejected, 1);
    }

    // ---- regression coverage for issue #115 -------------------------
    // The loader used to log a warning and silently skip invalid rows.
    // Customers who saved an invalid resource in the dashboard saw
    // "Saved" but the DP dropped the row — no signal back. The fix
    // attaches a `RejectedEntry` per skip path so the heartbeat can
    // surface the failure to cp-api.

    #[test]
    fn rejection_records_bad_key_with_kind_and_error_message() {
        let entries = vec![raw("/wrong/models/x", VALID_MODEL, 1)];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.rejections.len(), 1);
        assert_eq!(stats.rejections[0].kind, RejectionKind::BadKey);
        assert_eq!(stats.rejections[0].key, "/wrong/models/x");
        assert!(!stats.rejections[0].error.is_empty());
    }

    #[test]
    fn rejection_records_non_json_payload() {
        let entries = vec![raw("/aisix/models/m1", b"not-json", 1)];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.rejections.len(), 1);
        assert_eq!(stats.rejections[0].kind, RejectionKind::NonJson);
    }

    #[test]
    fn rejection_records_schema_failure() {
        let entries = vec![raw(
            "/aisix/models/bad",
            br#"{"display_name":"","provider":"openai","model_name":"l","provider_key_id":"pk"}"#,
            1,
        )];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.rejections.len(), 1);
        assert_eq!(stats.rejections[0].kind, RejectionKind::SchemaFailed);
    }

    #[test]
    fn rejection_records_unknown_kind() {
        let entries = vec![raw("/aisix/unknown_kind/x-1", b"{}", 1)];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.rejections.len(), 1);
        assert_eq!(stats.rejections[0].kind, RejectionKind::UnknownKind);
    }

    #[test]
    fn happy_entries_have_no_rejections() {
        let entries = vec![raw("/aisix/models/m-1", VALID_MODEL, 1)];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert!(stats.rejections.is_empty());
    }

    // ---- provider_key schema coverage (issue api7/AISIX-Cloud#398
    //      Tier 3 "DP loader schema check") ----------------------
    //
    // Pins the ProviderKey loader path. The existing tests above
    // cover only `models` and `api_keys` shapes — the
    // `provider_keys` branch at L175 was unverified for either
    // happy-path acceptance or for Adapter family extra-config
    // rejection (the gap the audit on #398 originally flagged).

    const VALID_PROVIDER_KEY: &[u8] = br#"{
        "display_name": "openai-mock",
        "api_key": "sk-test-not-real",
        "api_base": "http://mock-llm:8000/v1",
        "provider": "openai"
    }"#;

    #[test]
    fn provider_key_happy_path_accepts() {
        let entries = vec![raw("/aisix/provider_keys/pk-1", VALID_PROVIDER_KEY, 1)];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1);
        assert_eq!(snap.provider_keys.len(), 1);
        assert!(stats.rejections.is_empty());
    }

    /// Every kind with a credential, so that a value written straight into
    /// `resources.yaml` works like one the control plane has saved.
    #[test]
    fn credentials_load_without_what_surrounds_them() {
        let secret = "\u{feff}s-1\n";
        let rows = [
            (
                "provider_keys",
                serde_json::json!({"display_name": "k", "api_key": secret}),
            ),
            (
                "guardrails",
                serde_json::json!({"name": "g", "hook_point": "input", "kind": "lakera", "api_key": secret}),
            ),
            (
                "guardrails",
                serde_json::json!({
                    "name": "h", "enabled": false, "hook_point": "input", "kind": "pii",
                    "headroom": {"api_base": "http://h.test", "api_key": secret},
                }),
            ),
            (
                "observability_exporters",
                serde_json::json!({
                    "name": "o", "kind": "otlp_http", "endpoint": "http://o.test",
                    "headers": {"x-key": secret},
                }),
            ),
            (
                "mcp_servers",
                serde_json::json!({"name": "m", "url": "http://m.test", "auth_type": "bearer", "secret": secret}),
            ),
            (
                "a2a_agents",
                serde_json::json!({"name": "a", "url": "http://a.test", "auth_type": "bearer", "secret": secret}),
            ),
            (
                "oidc_providers",
                serde_json::json!({
                    "name": "i", "issuer": "https://i.test", "audiences": ["x"],
                    "login": {"client_id": "c", "client_secret": secret},
                }),
            ),
            (
                "secret_stores",
                serde_json::json!({
                    "name": "v", "type": "vault",
                    "vault": {"address": "http://v.test", "auth": {"type": "token", "token": secret}},
                }),
            ),
        ];
        let entries: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, (kind, row))| {
                raw(
                    &format!("/aisix/{kind}/r-{i}"),
                    row.to_string().as_bytes(),
                    1,
                )
            })
            .collect();
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, rows.len(), "{:?}", stats.rejections);

        let mut found = Vec::new();
        fn credentials<T: CredentialFields>(entry: &ResourceEntry<T>, found: &mut Vec<String>) {
            let mut row = entry.value.clone();
            row.visit_credentials(&mut |_, value| found.push(value.clone()));
        }
        credentials(&snap.provider_keys.get_by_id("r-0").unwrap(), &mut found);
        credentials(&snap.guardrails.get_by_id("r-1").unwrap(), &mut found);
        credentials(&snap.guardrails.get_by_id("r-2").unwrap(), &mut found);
        credentials(
            &snap.observability_exporters.get_by_id("r-3").unwrap(),
            &mut found,
        );
        credentials(&snap.mcp_servers.get_by_id("r-4").unwrap(), &mut found);
        credentials(&snap.a2a_agents.get_by_id("r-5").unwrap(), &mut found);
        credentials(&snap.oidc_providers.get_by_id("r-6").unwrap(), &mut found);
        credentials(&snap.secret_stores.get_by_id("r-7").unwrap(), &mut found);
        assert_eq!(found, vec!["s-1"; rows.len()]);
    }

    #[test]
    fn provider_key_aws_region_payload_loads_partially_compatible() {
        // Flip of the pre-#871 `*_currently_rejected` pin. cp-api's
        // adapter_map admits Bedrock provider_key payloads carrying a
        // top-level `aws_region`; the DP adapter never reads that field
        // — the Bedrock bridge takes its region from the credential JSON
        // inside `api_key` (`aisix-provider-bedrock/src/bridge.rs`,
        // `BedrockSecret.region`). So the field stays off the model
        // (a struct field nothing consumes would be dead config) and the
        // row loads with the field ignored and reported, instead of the
        // pre-#871 whole-row rejection that silently kept the key from
        // ever reaching dispatch.
        let entries = vec![raw(
            "/aisix/provider_keys/pk-bedrock",
            br#"{"display_name":"bedrock-pk","api_key":"x","provider":"amazon-bedrock","aws_region":"us-east-1"}"#,
            1,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        assert!(stats.rejections.is_empty());
        assert!(snap.provider_keys.get_by_id("pk-bedrock").is_some());
        assert_eq!(
            stats.partially_compatible,
            vec![PartialCompatEntry {
                kind: "provider_keys".into(),
                field: "aws_region".into(),
                count: 1,
                resource_ids: vec!["pk-bedrock".into()],
            }]
        );
    }

    #[test]
    fn provider_key_gcp_project_payload_loads_partially_compatible() {
        // Same decision as aws_region: the Vertex bridge reads project
        // and region from the credential JSON inside `api_key`
        // (`VertexSecret.project` / `.region`), never from top-level
        // fields — YELLOW load, fields reported.
        let entries = vec![raw(
            "/aisix/provider_keys/pk-vertex",
            br#"{"display_name":"vertex-pk","api_key":"x","provider":"google-vertex","gcp_project":"my-proj","gcp_region":"us-central1"}"#,
            1,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        assert!(snap.provider_keys.get_by_id("pk-vertex").is_some());
        assert_eq!(
            stats.partially_compatible,
            vec![
                PartialCompatEntry {
                    kind: "provider_keys".into(),
                    field: "gcp_project".into(),
                    count: 1,
                    resource_ids: vec!["pk-vertex".into()],
                },
                PartialCompatEntry {
                    kind: "provider_keys".into(),
                    field: "gcp_region".into(),
                    count: 1,
                    resource_ids: vec!["pk-vertex".into()],
                },
            ]
        );
    }

    #[test]
    fn provider_key_azure_resource_payload_loads_partially_compatible() {
        // Same decision as aws_region: the Azure bridge derives the
        // resource name from `api_base`, so `azure_resource_name` is not
        // consumed — YELLOW load, field reported. `api_version` is a
        // Provider Key field and is not reported.
        let entries = vec![raw(
            "/aisix/provider_keys/pk-azure",
            br#"{"display_name":"azure-pk","api_key":"x","provider":"azure","azure_resource_name":"my-azure","api_version":"2024-02-01"}"#,
            1,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        let pk = snap.provider_keys.get_by_id("pk-azure").unwrap();
        assert_eq!(pk.value.api_version.as_deref(), Some("2024-02-01"));
        assert_eq!(
            stats.partially_compatible,
            vec![PartialCompatEntry {
                kind: "provider_keys".into(),
                field: "azure_resource_name".into(),
                count: 1,
                resource_ids: vec!["pk-azure".into()],
            }]
        );
    }

    // ---- forward-compat: lenient parse + tri-state (issue #871) ----
    //
    // Under the supported rolling-upgrade order (CP first, DPs
    // behind), an upgraded CP adds a field to a resource and an older
    // DP receives the document. The DP must load the row with the
    // unknown field ignored (YELLOW / partially compatible) and report
    // exactly which field it ignored — not whole-row reject, which
    // silently drops the resource on the next resync/restart.

    #[test]
    fn api_key_unknown_field_is_accepted_and_reported_partially_compatible() {
        let entries = vec![raw(
            "/aisix/api_keys/k-forward",
            br#"{
                "key_hash": "1460db1b6902f8b1fc2a40d9381a24d0fd22c3bc1b2c6f999c521da73776fbe0",
                "allowed_models": ["my-gpt4"],
                "quota_profile": "gold"
            }"#,
            1,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);

        // YELLOW: the row loads and serves with the unknown field ignored.
        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        assert_eq!(stats.schema_rejected, 0);
        assert_eq!(stats.parse_rejected, 0);
        assert!(stats.rejections.is_empty());
        assert_eq!(snap.apikeys.len(), 1);
        let entry = snap.apikeys.get_by_id("k-forward").unwrap();
        assert_eq!(entry.value.allowed_models, vec!["my-gpt4"]);

        // ...and the ignored field is reported, aggregated per
        // (kind, field path) with a row count.
        assert_eq!(
            stats.partially_compatible,
            vec![PartialCompatEntry {
                kind: "api_keys".into(),
                field: "quota_profile".into(),
                count: 1,
                resource_ids: vec!["k-forward".into()],
            }]
        );
    }

    #[test]
    fn guardrail_unknown_field_inside_a_nested_config_object_loads_and_is_reported() {
        // The shape that used to take the whole row down: a control plane
        // one release ahead adds an optional field inside a nested guardrail
        // config object (this is what `custom_patterns[].replacement` did to
        // a 0.10.0 data plane). The row must load with the field ignored —
        // a skipped guardrail row is a content policy that silently stops
        // enforcing — and the field must still be named in the report,
        // which `serde_ignored` cannot do inside the flattened tagged kind.
        let entries = vec![raw(
            "/aisix/guardrails/g-forward",
            br#"{
                "name": "redact-versions",
                "kind": "pii",
                "custom_patterns": [{
                    "name": "eda_version",
                    "regex": "version\\s*:\\s*(\\d+)",
                    "action": "mask",
                    "future_knob": "from-a-newer-cp"
                }]
            }"#,
            1,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);

        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        assert!(stats.rejections.is_empty());
        assert_eq!(snap.guardrails.len(), 1);
        let entry = snap.guardrails.get_by_id("g-forward").unwrap();
        assert_eq!(entry.value.name, "redact-versions");

        assert_eq!(
            stats.partially_compatible,
            vec![PartialCompatEntry {
                kind: "guardrails".into(),
                field: "custom_patterns.[].future_knob".into(),
                count: 1,
                resource_ids: vec!["g-forward".into()],
            }]
        );
    }

    #[test]
    fn observability_exporter_unknown_field_loads_and_is_reported() {
        // Same shape one resource over: the exporter kind block is
        // flattened and tagged too, so its closure lived on the read path
        // and its report was impossible. An exporter that stops exporting
        // is a fleet going dark on telemetry for the length of the window.
        let entries = vec![raw(
            "/aisix/observability_exporters/o-forward",
            br#"{
                "name": "otlp",
                "kind": "otlp_http",
                "endpoint": "https://otel.example/v1/traces",
                "future_knob": true
            }"#,
            1,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);

        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        assert_eq!(snap.observability_exporters.len(), 1);
        assert_eq!(
            stats.partially_compatible,
            vec![PartialCompatEntry {
                kind: "observability_exporters".into(),
                field: "future_knob".into(),
                count: 1,
                resource_ids: vec!["o-forward".into()],
            }]
        );
    }

    #[test]
    fn api_key_retired_mcp_access_mode_selector_is_an_unknown_field() {
        // `mcp_access.mode` is no longer consumed by the typed struct, so a
        // document a pre-0.10.0 control plane wrote takes the ordinary
        // unknown-field path: the api_key row still LOADS — a skipped row
        // would stop the key authenticating every kind of traffic, not just
        // MCP — with its own half read and the retired selector reported
        // through the partial-compat channel.
        let entries = vec![raw(
            "/aisix/api_keys/k-tombstone",
            br#"{
                "key_hash": "1460db1b6902f8b1fc2a40d9381a24d0fd22c3bc1b2c6f999c521da73776fbe0",
                "allowed_models": ["m"],
                "mcp_access": {"mode": "deny", "allow": ["github__*"], "deny": ["x__y"]}
            }"#,
            1,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        assert_eq!(
            stats.partially_compatible,
            vec![PartialCompatEntry {
                kind: "api_keys".into(),
                field: "mcp_access.mode".into(),
                count: 1,
                resource_ids: vec!["k-tombstone".into()],
            }]
        );
        let entry = snap.apikeys.get_by_id("k-tombstone").unwrap();
        let access = entry.value.mcp_access.as_ref().unwrap();
        assert_eq!(access.allow, vec!["github__*"]);
        assert_eq!(access.deny, vec!["x__y"]);
    }

    #[test]
    fn nested_unknown_field_reports_dotted_path() {
        let entries = vec![raw(
            "/aisix/api_keys/k-nested",
            br#"{
                "key_hash": "1460db1b6902f8b1fc2a40d9381a24d0fd22c3bc1b2c6f999c521da73776fbe0",
                "allowed_models": ["m"],
                "rate_limit": {"rpm": 60, "burst": 10}
            }"#,
            1,
        )];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        assert_eq!(
            stats.partially_compatible,
            vec![PartialCompatEntry {
                kind: "api_keys".into(),
                field: "rate_limit.burst".into(),
                count: 1,
                resource_ids: vec!["k-nested".into()],
            }]
        );
    }

    #[test]
    fn unknown_enum_value_stays_incompatible() {
        // A value this build cannot interpret has no lenient fallback:
        // a routing strategy from a newer CP is RED, not YELLOW.
        let entries = vec![raw(
            "/aisix/models/m-newstrat",
            br#"{"display_name":"r","routing":{"strategy":"quantum","targets":[{"model":"a"}]}}"#,
            1,
        )];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 0);
        assert_eq!(stats.schema_rejected, 1);
        assert_eq!(stats.rejections[0].kind, RejectionKind::SchemaFailed);
        assert!(stats.partially_compatible.is_empty());
    }

    #[test]
    fn partial_compat_aggregates_across_rows_of_a_kind() {
        let doc = br#"{
            "key_hash": "1460db1b6902f8b1fc2a40d9381a24d0fd22c3bc1b2c6f999c521da73776fbe0",
            "allowed_models": ["m"],
            "quota_profile": "gold"
        }"#;
        let entries = vec![
            raw("/aisix/api_keys/k-1", doc, 1),
            raw("/aisix/api_keys/k-2", doc, 2),
        ];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 2);
        assert_eq!(
            stats.partially_compatible,
            vec![PartialCompatEntry {
                kind: "api_keys".into(),
                field: "quota_profile".into(),
                count: 2,
                resource_ids: vec!["k-1".into(), "k-2".into()],
            }]
        );
        // The per-row form keeps one record per etcd key.
        assert_eq!(stats.partial_rows.len(), 2);
        assert_eq!(stats.partial_rows[0].key, "/aisix/api_keys/k-1");
        assert_eq!(stats.partial_rows[1].key, "/aisix/api_keys/k-2");
    }

    fn ids(range: std::ops::Range<usize>) -> Vec<String> {
        range.map(|i| format!("k-{i:02}")).collect()
    }

    #[test]
    fn partial_compat_ids_are_sorted_and_capped_per_entry() {
        // Rows arrive in descending order; the smallest ids are reported.
        let doc = serde_json::json!({
            "key_hash": "ab".repeat(32),
            "allowed_models": ["m"],
            "future_knob": true,
        })
        .to_string();
        let entries: Vec<RawEntry> = ids(0..51)
            .iter()
            .rev()
            .map(|id| raw(&format!("/aisix/api_keys/{id}"), doc.as_bytes(), 1))
            .collect();
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(
            stats.partially_compatible,
            vec![PartialCompatEntry {
                kind: "api_keys".into(),
                field: "future_knob".into(),
                count: 51,
                resource_ids: ids(0..50),
            }]
        );
    }

    fn partial_row(kind: &str, id: &str, fields: Vec<String>) -> PartialCompatRow {
        PartialCompatRow {
            key: format!("/aisix/{kind}/{id}"),
            kind: kind.into(),
            id: id.into(),
            fields,
        }
    }

    #[test]
    fn partial_compat_ids_of_one_kind_leave_room_for_later_kinds() {
        // 35 budgets with 20 over-budget members each: 2100 entries of one
        // id, more than the total cap, all sorting before `models`.
        let mut rows: Vec<PartialCompatRow> = (0..35)
            .map(|b| {
                let fields = (0..20)
                    .flat_map(|m| {
                        ["limit_usd", "remaining_usd", "spent_usd"]
                            .map(|f| format!("exhausted_members.m-{b:02}-{m:02}.reason.{f}"))
                    })
                    .collect();
                partial_row("budgets", &format!("b-{b:02}"), fields)
            })
            .collect();
        rows.push(partial_row("models", "m-1", vec!["future_knob".into()]));

        let report = aggregate_partial_compat(&rows);
        let (models, budgets) = report.split_last().unwrap();
        assert_eq!(models.kind, "models");
        assert_eq!(models.resource_ids, ["m-1"]);
        assert_eq!(budgets.len(), 2100);
        assert!(budgets[..512].iter().all(|e| e.resource_ids.len() == 1));
        assert!(budgets[512..]
            .iter()
            .all(|e| e.count == 1 && e.resource_ids.is_empty()));
    }

    #[test]
    fn partial_compat_ids_are_capped_over_all_entries() {
        // Every kind could list 11 x 50 ids, so each takes its full 512 and
        // four of them use up the 2048.
        let fields: Vec<String> = (0..11).map(|f| format!("future_{f:02}")).collect();
        let rows: Vec<PartialCompatRow> = ["kind_a", "kind_b", "kind_c", "kind_d", "kind_e"]
            .iter()
            .flat_map(|kind| ids(0..50).into_iter().rev().map(move |id| (kind, id)))
            .map(|(kind, id)| partial_row(kind, &id, fields.clone()))
            .collect();

        let report = aggregate_partial_compat(&rows);
        assert_eq!(report.len(), 55);
        assert!(report.iter().all(|e| e.count == 50), "counts stay full");
        for kind in report[..44].chunks(11) {
            assert!(kind[..10].iter().all(|e| e.resource_ids == ids(0..50)));
            assert_eq!(kind[10].resource_ids, ids(0..12));
        }
        assert!(report[44..].iter().all(|e| e.resource_ids.is_empty()));
    }

    #[test]
    fn guardrail_attachment_in_cp_projection_shape_is_fully_compatible() {
        // The managed control plane writes `env_id` on every attachment
        // document (its own tenancy scoping; the gateway does not read
        // it). The field is declared on the model as known-and-ignored,
        // so a same-version managed fleet reports ZERO partially
        // compatible rows — a standing false version-skew alarm here
        // would train operators to ignore the YELLOW signal entirely.
        let entries = vec![raw(
            "/aisix/guardrail_attachments/ga-1",
            br#"{
                "guardrail_id": "11111111-1111-1111-1111-111111111111",
                "scope_type": "env",
                "scope_id": null,
                "priority": 0,
                "enabled": true,
                "env_id": "22222222-2222-2222-2222-222222222222"
            }"#,
            1,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        assert_eq!(snap.guardrail_attachments.len(), 1);
        assert!(
            stats.partially_compatible.is_empty(),
            "env_id is a registered cross-plane field, not version skew: {:?}",
            stats.partially_compatible
        );
    }

    #[test]
    fn model_dead_knob_strips_and_reports_inapplicable() {
        // A routing group with a top-level `retries` (dead — the group
        // slot is routing.retries) loads with the field stripped and
        // reports it via the partial-compat channel.
        let entries = vec![raw(
            "/aisix/models/m-dead",
            br#"{
                "display_name": "grp",
                "routing": {"targets": [{"model": "m"}]},
                "retries": 3
            }"#,
            1,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        let m = snap.models.get_by_name("grp").expect("row loaded");
        assert!(m.value.retries.is_none(), "dead knob stripped from struct");
        assert_eq!(
            stats.partial_rows[0].fields,
            vec!["inapplicable:retries".to_string()]
        );
    }

    #[test]
    fn model_unknown_and_inapplicable_fields_merge_into_one_row() {
        // A row carrying BOTH an unknown field (future CP) and a dead
        // knob must report BOTH under ONE key — two rows would let the
        // supervisor's key-addressed retained map drop a half (M1).
        let entries = vec![raw(
            "/aisix/models/m-both",
            br#"{
                "display_name": "grp2",
                "routing": {"targets": [{"model": "m"}]},
                "retries": 3,
                "zz_future_field": true
            }"#,
            1,
        )];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1, "rejections: {:?}", stats.rejections);
        let rows: Vec<_> = stats
            .partial_rows
            .iter()
            .filter(|r| r.key == "/aisix/models/m-both")
            .collect();
        assert_eq!(rows.len(), 1, "one row per key: {:?}", stats.partial_rows);
        assert_eq!(
            rows[0].fields,
            vec![
                "inapplicable:retries".to_string(),
                "zz_future_field".to_string()
            ],
            "both signals present and sorted"
        );
    }

    #[test]
    fn per_row_unknown_field_report_is_capped_with_a_visible_sentinel() {
        // One document can carry arbitrarily many unknown fields with
        // arbitrary-length names; everything captured flows into logs,
        // the retained map, the status JSON and the heartbeat body.
        let mut doc = serde_json::json!({
            "key_hash": "1460db1b6902f8b1fc2a40d9381a24d0fd22c3bc1b2c6f999c521da73776fbe0",
            "allowed_models": ["m"]
        });
        for i in 0..200 {
            doc.as_object_mut()
                .unwrap()
                .insert(format!("unknown_field_{i:03}"), serde_json::json!(1));
        }
        let entries = vec![raw(
            "/aisix/api_keys/k-flood",
            doc.to_string().as_bytes(),
            1,
        )];
        let (_snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1);
        let fields = &stats.partial_rows[0].fields;
        assert_eq!(fields.len(), 65, "64 fields + the truncation sentinel");
        assert_eq!(fields.last().map(String::as_str), Some("...truncated"));
    }

    // ---- retired field names (#1375) ----
    //
    // provider_key `secret` (now `api_key`) and `display_name` on
    // mcp_server, a2a_agent and passthrough_route (now `name`) are no
    // longer read: a document carrying only the old name is missing a
    // required field and is rejected whole, while its canonical twin in
    // the same batch still loads.

    #[test]
    fn documents_under_retired_field_names_are_rejected() {
        let route = |name_key: &str| {
            serde_json::json!({
                name_key: "route",
                "path_prefix": "/passthrough/x",
                "target_url": "https://erp.internal",
                "provider_key_id": "11111111-1111-1111-1111-111111111111"
            })
            .to_string()
        };
        let entries = vec![
            raw(
                "/aisix/provider_keys/pk-former",
                br#"{"display_name":"pk-former","secret":"sk-x"}"#,
                1,
            ),
            raw(
                "/aisix/provider_keys/pk-canonical",
                br#"{"display_name":"pk-canonical","api_key":"sk-x"}"#,
                2,
            ),
            raw(
                "/aisix/mcp_servers/mcp-former",
                br#"{"display_name":"gh-former","url":"https://x/mcp"}"#,
                3,
            ),
            raw(
                "/aisix/mcp_servers/mcp-canonical",
                br#"{"name":"gh-canonical","url":"https://x/mcp"}"#,
                4,
            ),
            raw(
                "/aisix/a2a_agents/a2a-former",
                br#"{"display_name":"agent-former","url":"https://x/a2a"}"#,
                5,
            ),
            raw(
                "/aisix/a2a_agents/a2a-canonical",
                br#"{"name":"agent-canonical","url":"https://x/a2a"}"#,
                6,
            ),
            raw(
                "/aisix/passthrough_routes/pr-former",
                route("display_name").as_bytes(),
                7,
            ),
            raw(
                "/aisix/passthrough_routes/pr-canonical",
                route("name").as_bytes(),
                8,
            ),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 4, "rejections: {:?}", stats.rejections);
        let mut rejected: Vec<&str> = stats.rejections.iter().map(|r| r.key.as_str()).collect();
        rejected.sort_unstable();
        assert_eq!(
            rejected,
            [
                "/aisix/a2a_agents/a2a-former",
                "/aisix/mcp_servers/mcp-former",
                "/aisix/passthrough_routes/pr-former",
                "/aisix/provider_keys/pk-former",
            ]
        );
        assert!(stats
            .rejections
            .iter()
            .all(|r| r.kind == RejectionKind::SchemaFailed));
        assert!(snap.provider_keys.get_by_id("pk-canonical").is_some());
        assert!(snap.mcp_servers.get_by_name("gh-canonical").is_some());
        assert!(snap.a2a_agents.get_by_name("agent-canonical").is_some());
        assert!(snap.passthrough_routes.get_by_id("pr-canonical").is_some());
    }

    #[test]
    fn one_bad_entry_does_not_abort_the_batch() {
        let entries = vec![
            raw("/aisix/models/m-1", VALID_MODEL, 1),
            raw("/aisix/models/bad", b"not-json", 2),
            raw("/aisix/models/m-2", VALID_MODEL, 3), // same name -> update in place
            raw("/aisix/api_keys/k-1", VALID_APIKEY, 4),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 3);
        assert_eq!(stats.parse_rejected, 1);
        // m-1 and m-2 share the same name; the second insert rebinds the
        // name to m-2, but both id entries are present in the table.
        assert_eq!(snap.models.len(), 2);
        assert_eq!(snap.apikeys.len(), 1);
    }

    const VALID_RATE_LIMIT_POLICY: &[u8] = br#"{
        "name": "team-quota",
        "scope": "team",
        "scope_ref": "team-uuid-1",
        "window": "minute",
        "max_requests": 100
    }"#;

    #[test]
    fn rate_limit_policy_loads_into_snapshot() {
        let entries = vec![raw(
            "/aisix/rate_limit_policies/rlp-1",
            VALID_RATE_LIMIT_POLICY,
            5,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1);
        assert_eq!(snap.rate_limit_policies.len(), 1);
        let entry = snap.rate_limit_policies.get_by_id("rlp-1").unwrap();
        assert_eq!(entry.value.name, "team-quota");
        assert_eq!(
            entry.value.scope,
            Some(aisix_core::models::PolicyScope::Team)
        );
        assert_eq!(entry.value.scope_ref.as_deref(), Some("team-uuid-1"));
        assert_eq!(entry.value.max_requests, Some(100));
    }

    #[test]
    fn conditional_rate_limit_policy_loads_into_snapshot() {
        let entries = vec![raw(
            "/aisix/rate_limit_policies/rlp-2",
            br#"{
                "name": "premium-family",
                "conditions": [
                    { "dimension": "team", "operator": "in", "value": ["t-1"] },
                    { "logic": "or", "children": [
                        { "dimension": "model_name", "operator": "~~", "value": "^gpt-4" },
                        { "dimension": "provider", "operator": "==", "value": "anthropic" }
                    ]}
                ],
                "group_by": ["member"],
                "limits": { "rpm": 20 }
            }"#,
            6,
        )];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1);
        let entry = snap.rate_limit_policies.get_by_id("rlp-2").unwrap();
        assert!(entry.value.is_conditional());
    }

    #[test]
    fn semantically_invalid_policy_is_rejected_like_a_schema_failure() {
        // Passes the JSON Schema (shape is fine) but fails the semantic
        // gate: the regex does not compile. The row must contribute to
        // schema_rejected — NOT accepted — so `Supervisor::apply_put`
        // (which gates success on `stats.accepted`) retains the
        // last-good value and surfaces the rejection; and no
        // partial-compat state may be recorded for a row that does not
        // serve.
        let bad = raw(
            "/aisix/rate_limit_policies/rlp-bad",
            br#"{
                "name": "bad-regex",
                "conditions": [
                    { "dimension": "model_name", "operator": "~~", "value": "(unclosed" }
                ],
                "limits": { "rpm": 5 },
                "future_field": true
            }"#,
            7,
        );
        let (snap, stats) = build_snapshot(&env_prefixes(), std::slice::from_ref(&bad));
        assert_eq!(stats.accepted, 0);
        assert_eq!(stats.schema_rejected, 1);
        assert_eq!(snap.rate_limit_policies.len(), 0);
        assert!(
            stats.partial_rows.is_empty(),
            "a rejected row must not leave partial-compat state behind"
        );
        let rej = &stats.rejections[0];
        assert_eq!(rej.key, "/aisix/rate_limit_policies/rlp-bad");
        assert_eq!(rej.kind, RejectionKind::SchemaFailed);
        assert!(rej.error.contains("does not compile"), "{}", rej.error);
    }

    #[test]
    fn an_openapi_mcp_server_serving_no_tools_is_rejected_and_collisions_still_load() {
        // AISIX-Cloud#1272: an OpenAPI document the gateway turns into zero
        // tools, and a header name no HTTP request can carry, are rejected
        // like a schema failure. Colliding operationIds are not: the runtime
        // suffixes them and every tool stays callable.
        let server = |name: &str, extra: &str| {
            format!(
                r#"{{"name":"{name}","type":"openapi","url":"https://api.test",
                    "auth_type":"api_key","secret":"s"{extra}}}"#
            )
        };
        let entries = vec![
            raw(
                "/aisix/mcp_servers/no-paths",
                server("no-paths", r#","spec":{"openapi":"3.0.0"}"#).as_bytes(),
                1,
            ),
            raw(
                "/aisix/mcp_servers/multipart-only",
                server(
                    "multipart-only",
                    r#","spec":{"openapi":"3.0.0","paths":{"/upload":{"post":{
                        "operationId":"up",
                        "requestBody":{"content":{"multipart/form-data":{}}}}}}}"#,
                )
                .as_bytes(),
                2,
            ),
            raw(
                "/aisix/mcp_servers/bad-header",
                server(
                    "bad-header",
                    r#","api_key_header":"X Key","spec":{"paths":{"/a":{"get":{}}}}"#,
                )
                .as_bytes(),
                3,
            ),
            raw(
                "/aisix/mcp_servers/collisions",
                server(
                    "collisions",
                    r#","spec":{"paths":{
                        "/a":{"get":{"operationId":"foo/list"}},
                        "/b":{"get":{"operationId":"foo.list"}}}}"#,
                )
                .as_bytes(),
                4,
            ),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 1, "{:?}", stats.rejections);
        assert_eq!(stats.schema_rejected, 3);
        assert!(snap.mcp_servers.get_by_id("collisions").is_some());
        assert_eq!(snap.mcp_servers.len(), 1);

        let reason = |key: &str| {
            stats
                .rejections
                .iter()
                .find(|r| r.key == key)
                .map(|r| (r.kind, r.error.as_str()))
                .unwrap_or_else(|| panic!("{key} not rejected: {:?}", stats.rejections))
        };
        let (kind, err) = reason("/aisix/mcp_servers/no-paths");
        assert_eq!(kind, RejectionKind::SchemaFailed);
        assert!(err.contains("no `paths` object"), "{err}");
        let (_, err) = reason("/aisix/mcp_servers/multipart-only");
        assert!(err.contains("no operations that can become tools"), "{err}");
        assert!(err.contains("POST /upload"), "{err}");
        reason("/aisix/mcp_servers/bad-header");
    }

    #[test]
    fn budget_documents_load_by_their_key_id() {
        let entries = vec![
            raw(
                "/aisix/budgets/b-1",
                br#"{"scope":"api_key","scope_ref":"k-1","period":"month","exhausted":{"reason":{"message":"m"}}}"#,
                1,
            ),
            raw(
                "/aisix/budget_policy/env-1",
                br#"{"fail_mode":"closed","closed_grace_seconds":120}"#,
                2,
            ),
            // A scope this build does not know drops the row.
            raw("/aisix/budgets/b-2", br#"{"scope":"project","scope_ref":"p","period":"day"}"#, 3),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 2, "{:?}", stats.rejections);
        assert_eq!(stats.unknown_kind, 0);
        assert!(snap.budgets.get_by_id("b-1").is_some());
        assert!(snap.budgets.get_by_id("b-2").is_none());
        assert_eq!(
            snap.budget_policy
                .get_by_id("env-1")
                .unwrap()
                .value
                .closed_grace_seconds,
            120
        );
    }

    #[test]
    fn budget_policy_rejects_invalid_timezone_and_accepts_valid_ones() {
        let entries = vec![
            raw(
                "/aisix/budget_policy/valid-shanghai",
                br#"{"fail_mode":"sticky","closed_grace_seconds":300,"timezone":"Asia/Shanghai"}"#,
                1,
            ),
            raw(
                "/aisix/budget_policy/valid-utc",
                br#"{"fail_mode":"sticky","closed_grace_seconds":300,"timezone":"UTC"}"#,
                2,
            ),
            raw(
                "/aisix/budget_policy/valid-absent",
                br#"{"fail_mode":"sticky","closed_grace_seconds":300}"#,
                3,
            ),
            raw(
                "/aisix/budget_policy/bad-empty",
                br#"{"fail_mode":"sticky","closed_grace_seconds":300,"timezone":""}"#,
                4,
            ),
            raw(
                "/aisix/budget_policy/bad-local",
                br#"{"fail_mode":"sticky","closed_grace_seconds":300,"timezone":"Local"}"#,
                5,
            ),
            raw(
                "/aisix/budget_policy/bad-unknown",
                br#"{"fail_mode":"sticky","closed_grace_seconds":300,"timezone":"Mars/Olympus"}"#,
                6,
            ),
            raw(
                "/aisix/budget_policy/bad-padded",
                br#"{"fail_mode":"sticky","closed_grace_seconds":300,"timezone":" Asia/Shanghai"}"#,
                7,
            ),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 3, "{:?}", stats.rejections);
        assert_eq!(stats.schema_rejected, 4);
        assert_eq!(
            snap.budget_policy
                .get_by_id("valid-shanghai")
                .unwrap()
                .value
                .timezone
                .as_deref(),
            Some("Asia/Shanghai")
        );
        assert_eq!(
            snap.budget_policy
                .get_by_id("valid-utc")
                .unwrap()
                .value
                .timezone
                .as_deref(),
            Some("UTC")
        );
        assert_eq!(
            snap.budget_policy
                .get_by_id("valid-absent")
                .unwrap()
                .value
                .timezone,
            None
        );
        for bad in ["bad-empty", "bad-local", "bad-unknown", "bad-padded"] {
            assert!(snap.budget_policy.get_by_id(bad).is_none());
            let key = format!("/aisix/budget_policy/{bad}");
            let r = stats
                .rejections
                .iter()
                .find(|r| r.key == key)
                .unwrap_or_else(|| panic!("missing rejection for {key}"));
            assert_eq!(r.kind, RejectionKind::SchemaFailed);
            assert!(r.error.contains("IANA timezone"), "{}", r.error);
        }
    }

    #[test]
    fn usage_accounting_loads_by_its_key_id() {
        let entries = vec![
            raw(
                "/aisix/usage_accounting/env-1",
                br#"{"exclude_estimated_usage":true}"#,
                1,
            ),
            // Required on write only: a stored document without the field
            // loads with the switch off.
            raw("/aisix/usage_accounting/env-2", br#"{}"#, 2),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 2, "{:?}", stats.rejections);
        assert_eq!(stats.unknown_kind, 0);
        assert!(
            snap.usage_accounting
                .get_by_id("env-1")
                .unwrap()
                .value
                .exclude_estimated_usage
        );
        assert!(
            !snap
                .usage_accounting
                .get_by_id("env-2")
                .unwrap()
                .value
                .exclude_estimated_usage
        );
        assert!(snap.excludes_estimated_usage());
    }

    #[test]
    fn team_and_user_documents_load_by_their_key_id() {
        let entries = vec![
            raw("/aisix/teams/team-1", br#"{"name":"Platform"}"#, 1),
            raw("/aisix/users/user-1", br#"{"name":"Alice"}"#, 2),
            // An unknown field is tolerated on read, like every kind.
            raw("/aisix/users/user-2", br#"{"name":"Bob","email":"b@x"}"#, 3),
            // `name` is the document; without it the row is rejected.
            raw("/aisix/teams/team-2", br#"{}"#, 4),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 3, "{:?}", stats.rejections);
        assert_eq!(
            snap.teams.get_by_id("team-1").unwrap().value.name,
            "Platform"
        );
        assert_eq!(snap.users.get_by_id("user-1").unwrap().value.name, "Alice");
        assert!(snap.users.get_by_id("user-2").is_some());
        assert!(snap.teams.get_by_id("team-2").is_none());
    }

    #[test]
    fn semantically_invalid_oidc_providers_are_rejected_and_the_valid_rows_still_load() {
        // Each of the three mode rules the JSON Schema cannot express,
        // alongside one row of each mode that is fine. A rejected
        // provider must not enter the snapshot — one that could not
        // verify anything would otherwise sit there claiming an issuer.
        let secret = "shared-secret-that-is-long-enough-32";
        let entries = vec![
            raw(
                "/aisix/oidc_providers/ok-jwks",
                br#"{"name":"ok-jwks","issuer":"https://idp.test","audiences":["aisix"]}"#,
                1,
            ),
            raw(
                "/aisix/oidc_providers/ok-hmac",
                format!(r#"{{"name":"ok-hmac","hmac_secret":"{secret}"}}"#).as_bytes(),
                2,
            ),
            raw(
                "/aisix/oidc_providers/bad-hmac-with-jwks-uri",
                format!(
                    r#"{{"name":"bad-1","hmac_secret":"{secret}","jwks_uri":"https://x/jwks"}}"#
                )
                .as_bytes(),
                3,
            ),
            raw(
                "/aisix/oidc_providers/bad-jwks-no-issuer",
                br#"{"name":"bad-2","audiences":["aisix"]}"#,
                4,
            ),
            raw(
                "/aisix/oidc_providers/bad-jwks-no-audiences",
                br#"{"name":"bad-3","issuer":"https://idp.test"}"#,
                5,
            ),
            raw(
                "/aisix/oidc_providers/bad-short-secret",
                br#"{"name":"bad-4","hmac_secret":"too-short"}"#,
                6,
            ),
        ];
        let (snap, stats) = build_snapshot(&env_prefixes(), &entries);
        assert_eq!(stats.accepted, 2);
        assert_eq!(stats.schema_rejected, 4);
        assert_eq!(snap.oidc_providers.len(), 2);
        assert!(snap.oidc_providers.get_by_id("ok-jwks").is_some());
        assert!(snap.oidc_providers.get_by_id("ok-hmac").is_some());

        let reasons: Vec<&str> = stats.rejections.iter().map(|r| r.error.as_str()).collect();
        for expected in [
            "`jwks_uri` must be absent",
            "`issuer` is required",
            "`audiences` is required",
            "at least 32 bytes",
        ] {
            assert!(
                reasons.iter().any(|r| r.contains(expected)),
                "no rejection mentioned {expected:?}: {reasons:?}"
            );
        }
        // The rejection message is surfaced on /status/config and in the
        // control plane's rejected-resources view; it must never carry
        // the secret that made the row invalid.
        assert!(
            !reasons.iter().any(|r| r.contains("too-short")),
            "a rejection must not echo the secret: {reasons:?}"
        );
        for r in &stats.rejections {
            assert_eq!(r.kind, RejectionKind::SchemaFailed);
        }
    }
}
