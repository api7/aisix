//! Per-ProviderKey telemetry attribution shared by every request handler's
//! usage-event emitter (AISIX-Cloud#867 + non-chat parity follow-up).
//!
//! The five attribution fields — `provider_kind` / `provider_featured` /
//! `branded_provider` / `pk_label` / `byo_label` — are sourced from the
//! resolved ProviderKey's `telemetry_tags` at emit time. Centralising the
//! snapshot lookup AND the wire-field mapping here keeps the handler family
//! (chat / messages / responses / completions / embeddings / rerank / audio /
//! images) from drifting apart again — the exact bug #867 fixed for
//! `/v1/responses` after it had already been fixed for chat + messages.
//!
//! [`ResolvedPk`] is the second half of that anti-drift move (#941): the
//! attempt's ProviderKey row is looked up ONCE per completion and the
//! result is handed to every terminal emitter, so the metric label and
//! the usage-event attribution can neither disagree nor pay for the same
//! `DashMap` read three times.

use std::borrow::Cow;
use std::sync::Arc;

use aisix_core::{AisixSnapshot, ProviderKey, ResourceEntry};
use aisix_obs::{UsageEvent, UsageEventLabels};

use crate::chat::sanitize_tag;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::operation::Surface;
use crate::state::ProxyState;

/// The request's ENFORCE-mode guardrail audit handle (AISIX-Cloud#1330),
/// cloned off the resolved chain with
/// [`GuardrailChain::audit_log`](aisix_guardrails::GuardrailChain::audit_log)
/// at the point the chain is resolved.
///
/// Threaded rather than re-derived because the read has to happen at
/// terminal-event time, which is routinely a different frame from the
/// chain's: a streaming emitter runs from a `move` closure after the
/// handler returned, and `chat.rs` erases its chain to `Arc<dyn Guardrail>`
/// before the output hook even runs. `None` — no chain resolved, the
/// dominant guardrail-free deployment — reads identically to an empty
/// snapshot, so no call site needs to branch on it.
pub(crate) type GuardrailAudit = Option<Arc<aisix_guardrails::GuardrailAuditLog>>;

/// Snapshot `audit` into a terminal `UsageEvent`'s
/// `guardrail_enforced_hits`.
///
/// Terminal events only: guardrails run once per request, not once per
/// attempt, so stamping a per-attempt event would report the same hit
/// once per retry.
///
/// Reading does not consume the log, and that is load-bearing rather than
/// incidental: the retrying families call this from emitters that also
/// serve superseded attempts, and a destructive read would leave whichever
/// event happened to go out first holding the only copy.
pub(crate) fn enforced_hits(audit: &GuardrailAudit) -> Vec<aisix_core::GuardrailEnforcedHit> {
    audit.as_ref().map(|a| a.snapshot()).unwrap_or_default()
}

/// Snapshot `audit` into the `guardrail_monitor_hits` of a terminal event
/// that reports a failure. Same handle and same terminal-only rule as
/// [`enforced_hits`].
///
/// A failure event reads the hits here because the checks returned them to a
/// dispatch frame the `Err` has already left.
pub(crate) fn monitor_hits(audit: &GuardrailAudit) -> Vec<aisix_core::GuardrailMonitorHit> {
    audit
        .as_ref()
        .map(|a| a.monitor_hit_snapshot())
        .unwrap_or_default()
}

/// The `redacted_entity_counts` that agree with `enforced`, for a terminal
/// event that reports a failure: what the applied masks counted, by detector.
pub(crate) fn redaction_counts(
    enforced: &[aisix_core::GuardrailEnforcedHit],
) -> crate::redact::RedactionCounts {
    let mut counts = crate::redact::RedactionCounts::new();
    for hit in enforced.iter().filter(|hit| hit.action == "masked") {
        crate::redact::merge_counts(&mut counts, hit.counts.clone());
    }
    counts
}

/// Snapshot `audit` into a `UsageEvent`'s `applied_guardrails`: the
/// `{kind, hook}` set of the chain the request resolved.
///
/// The failure path reads it here rather than off the chain because the
/// chain is resolved inside a dispatch frame the `Err` has already left,
/// and a guardrail refusal — the one failure whose row an operator is
/// certain to open — would otherwise claim that no guardrail governed it.
pub(crate) fn applied_guardrails(audit: &GuardrailAudit) -> Vec<aisix_core::AppliedGuardrail> {
    audit
        .as_ref()
        .map(|a| a.applied().to_vec())
        .unwrap_or_default()
}

/// Snapshot `audit` into a `UsageEvent`'s `guardrail_bypassed_reason`:
/// the bounded tag of the first guardrail this request failed OPEN on,
/// empty when none did.
///
/// Not terminal-only, unlike [`enforced_hits`]. A bypass says the request
/// went upstream unscreened, which is true of every attempt the request
/// made, and `chat.rs` has stamped it on its per-attempt events since the
/// field existed — a retry that dropped it would read as a screened
/// attempt.
///
/// `chat.rs` keeps threading its own copy instead of calling this: it
/// hands the value to per-attempt and ensemble sub-call emitters at
/// points where the value is deliberately the one captured EARLIER in the
/// request, which a request-scoped snapshot cannot express.
pub(crate) fn bypass_reason(audit: &GuardrailAudit) -> String {
    audit
        .as_ref()
        .and_then(|a| a.bypass_reason())
        .unwrap_or_default()
}

/// Snapshot `audit` into a terminal `UsageEvent`'s `guardrail_scores`
/// (AISIX-Cloud#1467). Same handle, same terminal-only rule and same
/// non-destructive read as [`enforced_hits`] — a scoring guardrail runs
/// once per request, so a per-attempt event would repeat its numbers once
/// per retry and make a single screening look like several.
pub(crate) fn guardrail_scores(audit: &GuardrailAudit) -> Vec<aisix_core::GuardrailScore> {
    audit
        .as_ref()
        .map(|a| a.score_snapshot())
        .unwrap_or_default()
}

/// [`guardrail_scores`] for the retrying families — see
/// [`terminal_enforced_hits`].
pub(crate) fn terminal_guardrail_scores(
    terminal: bool,
    audit: &GuardrailAudit,
) -> Vec<aisix_core::GuardrailScore> {
    if terminal {
        guardrail_scores(audit)
    } else {
        Vec::new()
    }
}

/// [`enforced_hits`] for the retrying families (chat / messages /
/// responses), whose emitters serve both the terminal event and the
/// superseded per-attempt ones and are told which they are building.
///
/// Written as one helper rather than an `if` at each emitter so the rule
/// — request-scoped attribution rides the terminal event only — is stated
/// once and cannot be applied inconsistently across the three.
pub(crate) fn terminal_enforced_hits(
    terminal: bool,
    audit: &GuardrailAudit,
) -> Vec<aisix_core::GuardrailEnforcedHit> {
    if terminal {
        enforced_hits(audit)
    } else {
        Vec::new()
    }
}

/// [`monitor_hits`] for the retrying families — see
/// [`terminal_enforced_hits`].
pub(crate) fn terminal_monitor_hits(
    terminal: bool,
    audit: &GuardrailAudit,
) -> Vec<aisix_core::GuardrailMonitorHit> {
    if terminal {
        monitor_hits(audit)
    } else {
        Vec::new()
    }
}

/// Make a request's terminal event report every finding its checks recorded.
///
/// A handler fills `guardrail_monitor_hits` and `redacted_entity_counts` from
/// what the checks returned to it. A refusal, an upstream failure or a caller
/// that leaves mid-check ends the request before some of that is returned,
/// while `audit` holds each finding from the moment it was made. When every
/// check returned, the two name the same findings. Called by every emitter on
/// the event it built, whatever its status: a caller that leaves while a
/// finished answer is being checked ends on a `200`. The mask counts of a
/// request that succeeded are the handler's.
pub(crate) fn report_findings(event: &mut UsageEvent, terminal: bool, audit: &GuardrailAudit) {
    if audit.is_none() || !terminal {
        return;
    }
    event.guardrail_monitor_hits = monitor_hits(audit);
    if !is_failure_row(event) && !event.guardrail_blocked {
        return;
    }
    // The handler dropped the counts of the pass that refused, whose masks the
    // log has. On any other failure its own count stands where it has one: a
    // stream that restates its text masks it again, which only the log sums.
    let refused = event.guardrail_blocked;
    for (detector, n) in redaction_counts(&event.guardrail_enforced_hits) {
        let count = event.redacted_entity_counts.entry(detector).or_insert(n);
        if refused {
            *count = (*count).max(n);
        }
    }
}

/// Stamp how the caller established its principal onto a usage event.
///
/// The ordinary credential path leaves the field empty (the shape on the
/// wire for the overwhelming majority of events); a principal inherited
/// from an entry's anonymous configuration is marked, so a key that
/// doubles as an anonymous principal can still be told apart in the
/// usage record. Every handler that can serve an anonymous caller —
/// today `/mcp` and the passthrough routes — calls this on its emitter.
pub(crate) fn apply_auth_type(event: &mut UsageEvent, auth: &crate::auth::AuthenticatedKey) {
    if auth.anonymous {
        event.auth_type = "anonymous".to_string();
    }
}

/// The provider's own response object `id`, read off a JSON response body —
/// OpenAI's `chat.completion.id`, a Responses-API `resp_…`, a legacy
/// completions `cmpl-…`, a Cohere rerank `id`.
///
/// AISIX-Cloud#1289 keeps three ids strictly separate: this one, the
/// gateway's own `request_id`, and the provider's HTTP transport header id.
/// None of them may stand in for another, and an absent id stays absent — a
/// synthesised value would send an operator hunting in the provider's console
/// for a call that never happened there. Empty is a normal outcome:
/// embeddings / audio / images carry no id in their response shape at all, an
/// errored call has no response object, and a cache hit never reached a
/// provider.
///
/// The value is upstream-controlled and reaches both a log line and cp-api's
/// `dpmgr_usage_events`, so it goes through [`sanitize_tag`] (control chars
/// stripped, 256-char cap) — an unescaped newline in an id would otherwise
/// let an upstream forge whole log records.
pub(crate) fn provider_response_id(body: &serde_json::Value) -> String {
    sanitize_provider_response_id(body.get("id").and_then(|v| v.as_str()).unwrap_or_default())
}

/// [`provider_response_id`] for a value already decoded into a typed struct
/// (a bridge `Response.id`, a stream chunk `id`). Every producer must route
/// through one of the two, or the cap and control-char stripping the field's
/// consumers assume are not actually applied to that path.
pub(crate) fn sanitize_provider_response_id(id: &str) -> String {
    if id.is_empty() {
        return String::new();
    }
    sanitize_tag(id.to_string())
}

/// Label value the `provider_key_id` / `provider_key_name` pair falls back
/// to when the request never resolved a ProviderKey. Matches
/// `request_metrics::UNKNOWN` and [`PkLabels::default`].
pub(crate) const UNKNOWN_PK: &str = "unknown";

/// The attempt's ProviderKey, resolved ONCE per completion.
///
/// Three terminal emitters want something off the same row: `record` and
/// `record_usage` want the readable `provider_key_name` label (#890 req-3),
/// and the usage-event emitters want `telemetry_tags` (AISIX-Cloud#867).
/// Each used to look the row up itself — three `DashMap` reads and two
/// `display_name` clones for one request (#941). Resolving here and passing
/// the result down replaces them with one read, and makes the two emits
/// provably agree: they now read the same row observation, not two lookups
/// that a concurrent snapshot swap can separate.
///
/// The borrow is the anti-drift device: [`crate::request_metrics::Upstream`]
/// takes [`PkLabels`], not a bare id, so a new call site cannot reintroduce
/// a per-emit lookup without saying so.
pub(crate) struct ResolvedPk<'a> {
    id: &'a str,
    usage_key_known: bool,
    /// `display_name`, control-char stripped and length-capped via
    /// [`sanitize_tag`]; [`UNKNOWN_PK`] when the id is empty, unresolved
    /// or names a row with a blank display name. Borrowed in the
    /// fallback case so the common pre-dispatch failure allocates nothing.
    name: Cow<'a, str>,
    /// The wire protocol recorded for the upstream attempt, or the
    /// resolved key's default bridge protocol.
    protocol: &'static str,
    entry: Option<Arc<ResourceEntry<ProviderKey>>>,
}

impl<'a> ResolvedPk<'a> {
    /// Look the row up once. `id` reaches the metric label verbatim —
    /// including the empty string the pre-dispatch failure paths pass —
    /// so the emitted series is byte-identical to the per-emitter lookups
    /// this replaced.
    pub(crate) fn resolve(snap: &AisixSnapshot, id: &'a str) -> Self {
        let entry = if id.is_empty() {
            None
        } else {
            snap.provider_keys.get_by_id(id)
        };
        let name = match entry.as_ref() {
            Some(e) => {
                let name = sanitize_tag(e.value.display_name.clone());
                if name.is_empty() {
                    Cow::Borrowed(UNKNOWN_PK)
                } else {
                    Cow::Owned(name)
                }
            }
            None => Cow::Borrowed(UNKNOWN_PK),
        };
        let protocol = entry
            .as_ref()
            .map(|e| aisix_gateway::upstream_protocol(&e.value))
            .unwrap_or(aisix_gateway::UPSTREAM_PROTOCOL_UNKNOWN);
        Self {
            id,
            usage_key_known: true,
            name,
            protocol,
            entry,
        }
    }

    pub(crate) fn with_egress_protocol(mut self, protocol: Option<&'static str>) -> Self {
        if let Some(protocol) = protocol {
            self.protocol = protocol;
        }
        self
    }

    pub(crate) fn for_attempt(self, model_id: &str) -> Self {
        let protocol = crate::attribution::egress_protocol(model_id, self.id);
        self.with_egress_protocol(protocol)
    }

    /// A completion that never reached a ProviderKey — the pre-dispatch
    /// rejections and the endpoints that have no upstream key at all.
    /// Same labels the per-emitter lookup produced for an empty id, with
    /// no snapshot read.
    pub(crate) fn unresolved() -> ResolvedPk<'static> {
        ResolvedPk {
            id: "",
            usage_key_known: false,
            name: Cow::Borrowed(UNKNOWN_PK),
            protocol: aisix_gateway::UPSTREAM_PROTOCOL_UNKNOWN,
            entry: None,
        }
    }

    pub(crate) fn with_usage_key_if(mut self, known: bool) -> Self {
        self.usage_key_known &= known;
        self
    }

    /// The ProviderKey dimensions of the metric label set.
    pub(crate) fn labels(&self) -> PkLabels<'_> {
        PkLabels {
            id: self.id,
            name: &self.name,
            protocol: self.protocol,
        }
    }

    /// Attribution tags for the usage event. Cloned on demand: the tag
    /// strings only reach the wire on the paths that emit an event, so a
    /// bare metric emit pays nothing for them. An unresolved key yields
    /// the default (all-empty) tags, which skip-serialize to wire NULL.
    pub(crate) fn telemetry_tags(&self) -> aisix_core::TelemetryTags {
        self.entry
            .as_ref()
            .map(|e| e.value.telemetry_tags.clone())
            .unwrap_or_default()
    }
}

/// The ProviderKey dimensions of a metric label set: the id, the
/// readable name, and the upstream wire protocol for the selected target.
///
/// The fields are private on purpose. [`ResolvedPk::labels`] and
/// [`PkLabels::default`] are the only ways to build one, so a name or a
/// protocol can never be paired with an id it was not read off — which
/// is the whole reason `Upstream` takes this type instead of a bare id.
#[derive(Clone, Copy)]
pub(crate) struct PkLabels<'a> {
    id: &'a str,
    name: &'a str,
    protocol: &'static str,
}

impl<'a> PkLabels<'a> {
    /// Rebuild the labels from their parts, for a sample recorded after the
    /// `ResolvedPk` that produced them is gone (a parked stream sample).
    pub(crate) fn from_parts(id: &'a str, name: &'a str, protocol: &'static str) -> Self {
        Self { id, name, protocol }
    }

    pub(crate) fn id(self) -> &'a str {
        self.id
    }

    pub(crate) fn name(self) -> &'a str {
        self.name
    }

    /// The `upstream_protocol` label (AISIX-Cloud#1403).
    pub(crate) fn protocol(self) -> &'static str {
        self.protocol
    }
}

impl Default for PkLabels<'_> {
    fn default() -> Self {
        Self {
            id: UNKNOWN_PK,
            name: UNKNOWN_PK,
            protocol: aisix_gateway::UPSTREAM_PROTOCOL_UNKNOWN,
        }
    }
}

/// The exporter set a terminal emit fans out to.
///
/// Deliberately NOT read off the request's frozen snapshot (#941 audit
/// M1). Exporter membership is a delivery-authorization decision, not a
/// label: an operator who deletes an exporter — say one configured for
/// full content capture, pointed at the wrong tenant — must stop it
/// receiving events, including captured prompt and response text, from
/// requests that are still in flight. A frozen list would keep feeding it
/// for as long as the longest request runs.
///
/// The zero-config fast path still pays nothing: the emptiness check is
/// one relaxed atomic load on the request's own snapshot
/// (`ResourceTable::is_empty`), so a deployment with no exporters
/// configured never reaches the reload.
pub(crate) fn live_exporters(
    state: &ProxyState,
    snap: &AisixSnapshot,
) -> aisix_core::Rows<aisix_core::ObservabilityExporter> {
    if snap.observability_exporters.is_empty() {
        return aisix_core::Rows::default();
    }
    state.snapshot.load().observability_exporters.rows()
}

/// Decide which exporters record the request `trace` belongs to, now that it
/// has arrived. `None` when no exporter is enabled.
pub(crate) fn decide_sampling(
    snap: &AisixSnapshot,
    request_id: &str,
    trace: Option<&aisix_obs::RequestTraceBundle>,
) -> Option<Arc<aisix_obs::RequestSampling>> {
    let exporters = snap.observability_exporters.rows();
    let sampling = Arc::new(aisix_obs::RequestSampling::at_arrival(
        request_id, exporters,
    )?);
    if let Some(trace) = trace {
        trace.set_sampling(Arc::clone(&sampling));
    }
    Some(sampling)
}

/// The [`live_exporters`], or none of them when no enabled one records the
/// request `sampling` was decided for: it is then served as if no exporter
/// were configured.
fn recording_exporters(
    state: &ProxyState,
    snap: &AisixSnapshot,
    sampling: Option<&aisix_obs::RequestSampling>,
) -> aisix_core::Rows<aisix_core::ObservabilityExporter> {
    let exporters = live_exporters(state, snap);
    if recorded_by(&exporters, sampling).any(|e| e.enabled) {
        exporters
    } else {
        aisix_core::Rows::default()
    }
}

/// The exporters that record the request `sampling` was decided for, every
/// one of them without a decision.
fn recorded_by<'a>(
    exporters: &'a [Arc<ResourceEntry<aisix_core::ObservabilityExporter>>],
    sampling: Option<&'a aisix_obs::RequestSampling>,
) -> impl Iterator<Item = &'a aisix_core::ObservabilityExporter> {
    exporters
        .iter()
        .filter(move |e| sampling.is_none_or(|sampling| sampling.records(e)))
        .map(|e| &e.value)
}

/// Total token cost of a request as committed against TPM/TPD rate limits
/// (and reported as the prometheus usage total): prompt + completion +
/// Anthropic cache creation/read. Anthropic reports cache tokens as counters
/// SEPARATE from `input_tokens`, so a prompt+completion sum silently
/// undercounts cached traffic — the OpenAI bridge already folds them into
/// `total_tokens` (#679) and the CP display total includes them (#906); this
/// keeps the native `/v1/messages` and `/v1/responses` commits consistent
/// (AISIX-Cloud#995). OpenAI's `cached_tokens` is a subset of
/// `prompt_tokens` and is deliberately NOT an input here.
pub(crate) fn total_tokens_with_cache(
    prompt_tokens: u32,
    completion_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
) -> u64 {
    u64::from(prompt_tokens)
        + u64::from(completion_tokens)
        + u64::from(cache_creation_tokens)
        + u64::from(cache_read_tokens)
}

/// The `total_tokens` a JSON `usage` object reports, verbatim — the value
/// `UsageEvent::total_tokens` records (`UsageStats::upstream_total_tokens`).
/// `None` when the object carries none: the event leaves the field unset
/// then, and is never given a total summed here.
pub(crate) fn reported_total_tokens(usage: Option<&serde_json::Value>) -> Option<u32> {
    usage
        .and_then(|u| u.get("total_tokens"))
        .and_then(serde_json::Value::as_u64)
        .map(|n| n.min(u64::from(u32::MAX)) as u32)
}

/// The upstream total of a usage record built from several reports (a
/// realtime session's frames, a batch's output lines): their sum, standing
/// only while every report that counted tokens carried a total.
#[derive(Debug, Default)]
pub(crate) struct ReportedTotalSum {
    sum: u64,
    unreported: bool,
}

impl ReportedTotalSum {
    /// Fold one report in. A report that counted no tokens (a cancelled
    /// response's empty usage) neither adds nor breaks the total.
    pub(crate) fn add(&mut self, usage: &serde_json::Value, counted_tokens: bool) {
        match reported_total_tokens(Some(usage)) {
            Some(total) => self.sum += u64::from(total),
            None if counted_tokens => self.unreported = true,
            None => {}
        }
    }

    /// The value the usage event records; 0 (unset) without a total.
    pub(crate) fn recorded(&self) -> u32 {
        if self.unreported {
            0
        } else {
            self.sum.min(u64::from(u32::MAX)) as u32
        }
    }
}

/// The `model` metric label for a request whose client-supplied `model`
/// field never resolved to a configured model (e.g. model-not-found). See
/// [`metric_model_label`].
pub const UNRESOLVED_MODEL_LABEL: &str = "unresolved";

/// Bound the `model` metric label to the configured set. A request's `model`
/// field is arbitrary caller-controlled text until it resolves against the
/// snapshot; feeding the raw value into a Prometheus label lets a caller
/// explode metric cardinality. Three outcomes:
/// - an exact configured name (direct or virtual router — both live in
///   `models`) labels as itself;
/// - a name only a WILDCARD row serves labels as that row's `display_name`
///   (`openai/*`) — the caller can mint unlimited concrete suffixes, so the
///   configured row is the only bounded identity, and it keeps success and
///   failure series for one row under one label;
/// - anything else is the fixed [`UNRESOLVED_MODEL_LABEL`] sentinel.
///
/// This is the typed-endpoint analogue of passthrough's
/// `PASSTHROUGH_MODEL_LABEL` guard (#451); `request_metrics::record` /
/// `record_usage` apply it at the emit chokepoint so no handler family
/// member can drift.
pub(crate) fn metric_model_label<'a>(snap: &AisixSnapshot, model_name: &'a str) -> Cow<'a, str> {
    if snap.models.get_by_name(model_name).is_some() {
        return Cow::Borrowed(model_name);
    }
    match crate::model_resolve::wildcard_row_name(snap, model_name) {
        Some(row) => Cow::Owned(row),
        None => Cow::Borrowed(UNRESOLVED_MODEL_LABEL),
    }
}

/// Fixed non-model surface labels the emit chokepoint must pass through
/// byte-identical: rewriting any of these would silently split every
/// series that carries it (the `unknown` note below) and merge distinct
/// surfaces into the `unresolved` bucket. Also an O(1) short-circuit so
/// the tunnel hot paths (passthrough / MCP / A2A / jobs) never pay the
/// wildcard scan.
const FIXED_SURFACE_MODEL_LABELS: &[&str] = &[
    UNRESOLVED_MODEL_LABEL,
    "passthrough",
    "mcp",
    "a2a",
    "unknown",
    "files",
    "batches",
    "fine_tuning",
];

/// The `(model, upstream_model)` label pair for the emit chokepoint —
/// COLLAPSE-ONLY: a name only a wildcard row serves folds to the row's
/// `(display_name, model_name template)` (both halves of a wildcard hit
/// are caller-derived); every other value passes through verbatim.
/// Sentinel fallbacks stay a HANDLER decision (`metric_model_label` on
/// the pre-resolution error paths) — the chokepoint must never rewrite
/// a caller's fixed surface label.
pub(crate) fn metric_model_label_pair<'a>(
    snap: &AisixSnapshot,
    model_name: &'a str,
    upstream_model: &'a str,
) -> (Cow<'a, str>, Cow<'a, str>) {
    if FIXED_SURFACE_MODEL_LABELS.contains(&model_name)
        || snap.models.get_by_name(model_name).is_some()
    {
        return (Cow::Borrowed(model_name), Cow::Borrowed(upstream_model));
    }
    match crate::model_resolve::wildcard_row_identity(snap, model_name) {
        Some((row, template)) => (Cow::Owned(row), Cow::Owned(template)),
        None => (Cow::Borrowed(model_name), Cow::Borrowed(upstream_model)),
    }
}

/// Stamp the five per-PK attribution fields onto an in-progress UsageEvent,
/// sanitising the operator-controlled tag strings (control-char strip + length
/// cap) before they hit the wire. One source of truth for the mapping so the
/// non-chat handlers can't diverge from chat / messages.
pub(crate) fn apply_pk_telemetry(event: &mut UsageEvent, pk: &ResolvedPk<'_>) {
    let tags = pk.telemetry_tags();
    event.provider_kind =
        sanitize_tag(tags.kind.map(|k| k.as_str().to_owned()).unwrap_or_default());
    event.provider_featured = tags.featured;
    event.branded_provider = sanitize_tag(tags.branded_provider.unwrap_or_default());
    event.pk_label = sanitize_tag(tags.pk_label.unwrap_or_default());
    event.byo_label = sanitize_tag(tags.byo_label.unwrap_or_default());
}

/// Stamp the caller-identity attribution fields onto an in-progress
/// UsageEvent: the JWT identity (AISIX-Cloud#564), the org member and team
/// the authenticating key belongs to (AISIX-Cloud#1389), and the request's
/// effective cost-attribution tags. An absent value leaves its field empty,
/// which skip-serializes to wire NULL. One source of truth for the mapping
/// so the handler family can't drift — same rationale as
/// [`apply_pk_telemetry`]. The ids are sanitised like every other
/// externally-influenced tag: the subject is a claim from a verified token,
/// but the identity provider is still not a trusted emitter of control
/// characters or unbounded strings.
///
/// `caller` is one ApiKey row's identity, resolved once against the
/// snapshot the request authenticated on, so every event of a request
/// carries the same member, team and tags, and a name can never sit beside
/// another member's id. A JWT request runs AS a key, so the same identity
/// covers both auth surfaces and the member filter sees every credential a
/// member calls through.
pub(crate) fn apply_caller_identity(
    event: &mut UsageEvent,
    jwt: Option<&std::sync::Arc<crate::auth::JwtIdentity>>,
    caller: &aisix_gateway::CallerIdentity,
) {
    if let Some(name) = caller.api_key_name.as_deref().filter(|n| !n.is_empty()) {
        event.api_key_name = sanitize_tag(name.to_string());
    }
    if let Some(user_id) = caller.user_id.as_deref() {
        event.user_id = sanitize_tag(user_id.to_string());
    }
    if let Some(team_id) = caller.team_id.as_deref() {
        event.team_id = sanitize_tag(team_id.to_string());
    }
    // Request-scoped, like the member pair: resolved once from the
    // snapshot the request authenticated on, so every event of the request
    // carries the same set. Values are operator-typed or identity-provider
    // text bound for line-oriented sinks, so they get the same treatment as
    // the ids above.
    event.tags = caller
        .tags
        .iter()
        .map(|(k, v)| (k.clone(), sanitize_tag(v.clone())))
        .collect();
    if let Some(user_name) = caller.user_name.as_deref() {
        // NOT `sanitize_tag`, unlike the id above. That call exists to keep
        // operator-typed text safe on the cp-api wire and in the log line;
        // `user_name` reaches neither (`#[serde(skip)]`, and
        // `log_provider_call` does not render it). Its only destination is
        // the `user_name` metric label, which the four #890 families
        // already stamp raw off the same ApiKey row — sanitising this one
        // copy would make a long or odd name read differently on
        // `aisix_usage_event*` than on `aisix_llm_*`, and break the
        // cross-family join on the pair for exactly that member. The
        // prometheus exporter escapes exposition characters itself.
        event.user_name = user_name.to_string();
    }
    let Some(jwt) = jwt else {
        return;
    };
    apply_jwt_identity(
        event,
        &jwt.subject,
        &jwt.provider,
        jwt.claim_mapping.as_deref(),
    );
}

/// The JWT half of [`apply_caller_identity`], for a row whose token identity
/// was recorded earlier rather than presented on this request (a batch's
/// creator).
pub(crate) fn apply_jwt_identity(
    event: &mut UsageEvent,
    subject: &str,
    provider: &str,
    claim_mapping: Option<&str>,
) {
    event.jwt_subject = sanitize_tag(subject.to_string());
    event.jwt_provider = sanitize_tag(provider.to_string());
    event.jwt_claim_mapping = sanitize_tag(claim_mapping.unwrap_or_default().to_string());
}

/// The content cap the snapshot's enabled exporters ask for, `None` when none
/// of them runs at `content_mode: full` and records the current request.
pub(crate) fn content_cap(snap: &AisixSnapshot) -> Option<u32> {
    content_cap_for(snap, crate::attribution::sampling().as_deref())
}

/// [`content_cap`] for a request whose cell is out of reach, or without
/// `sampling` whatever request it is.
pub(crate) fn content_cap_for(
    snap: &AisixSnapshot,
    sampling: Option<&aisix_obs::RequestSampling>,
) -> Option<u32> {
    let exporters = snap.observability_exporters.rows();
    aisix_obs::content_capture_cap(recorded_by(&exporters, sampling))
}

/// The request side of a content capture, held while the upstream answers.
/// Cut to the cap at once: a request body can be far larger than what is
/// exported of it.
#[derive(Clone)]
pub(crate) struct CapturedRequest {
    content: aisix_obs::CapturedContent,
    pub(crate) cap: usize,
}

impl CapturedRequest {
    /// `prompt` runs only under a full-content export.
    pub(crate) fn new(content_cap: Option<u32>, prompt: impl FnOnce() -> String) -> Option<Self> {
        let cap = content_cap? as usize;
        Some(Self {
            content: aisix_obs::CapturedContent::new(&prompt(), "", cap),
            cap,
        })
    }

    /// The capture once `response` is known.
    pub(crate) fn answered(self, response: &str) -> aisix_obs::CapturedContent {
        self.content.with_response(response, self.cap)
    }

    /// Hold this request for the failure rows, as [`note_failure_request`]
    /// does.
    pub(crate) fn note_for_failure(&self) {
        crate::attribution::note_failure_request(self.content.clone());
    }
}

/// Hold the request body every failure row of this request reports, in the
/// representation the endpoint's success path captures. `prompt` runs only
/// under a full-content export. Call again once a guardrail has masked the
/// request: the latest note is the one reported.
pub(crate) fn note_failure_request(snap: &AisixSnapshot, prompt: impl FnOnce() -> String) {
    if let Some(request) = CapturedRequest::new(content_cap(snap), prompt) {
        request.note_for_failure();
    }
}

/// Mask a request refused because no guardrail could parse it, before its
/// failure rows report it: every string of the body, since where its text
/// sits is what could not be told.
pub(crate) fn mask_unparsed_request(
    chain: &aisix_guardrails::GuardrailChain,
    body: &mut serde_json::Value,
) {
    let chain = chain.without_audit();
    for (_, value) in body
        .as_object_mut()
        .into_iter()
        .flatten()
        .filter(|(name, _)| *name != "model")
    {
        crate::redact::redact_value_strings(
            &chain,
            crate::redact::Direction::Input,
            value,
            &mut crate::redact::RedactionCounts::new(),
        );
    }
}

/// A route can already know its rejection before it needs the request body.
/// Under full export, keep the available prefix without letting the read or
/// its result change that rejection. The access log reports the size of what
/// was read, so whether it is read does not depend on the request's sampling.
pub(crate) async fn note_rejected_request_body(
    snap: &AisixSnapshot,
    body: axum::body::Body,
    request_body_limit: usize,
) {
    let Some(cap) = content_cap_for(snap, None).map(|cap| cap as usize) else {
        return;
    };
    let captured = capture_rejected_request_body(body, cap, request_body_limit).await;
    if let Some(captured) = captured.filter(|_| content_cap(snap).is_some()) {
        crate::attribution::note_failure_request(captured);
    }
}

async fn capture_rejected_request_body(
    mut body: axum::body::Body,
    export_cap: usize,
    request_body_limit: usize,
) -> Option<aisix_obs::CapturedContent> {
    use http_body_util::BodyExt;

    let cap = export_cap.min(crate::error::body_read_cap(request_body_limit));
    let mut prefix = Vec::new();
    let complete = tokio::time::timeout(crate::REJECTED_BODY_READ_TIMEOUT, async {
        while let Some(frame) = body.frame().await {
            let Ok(frame) = frame else { return false };
            if let Ok(data) = frame.into_data() {
                let available = cap - prefix.len();
                prefix.extend_from_slice(&data[..data.len().min(available)]);
                if data.len() > available {
                    return false;
                }
            }
        }
        true
    })
    .await
    .unwrap_or(false);
    if prefix.is_empty() {
        return None;
    }
    let mut captured = aisix_obs::CapturedContent::new(&String::from_utf8_lossy(&prefix), "", cap);
    captured.prompt_truncated |= !complete;
    captured.truncated = captured.prompt_truncated;
    Some(captured)
}

/// Hold the error body the caller is about to be sent, for the terminal
/// failure row. Only a full-content export reads it.
pub(crate) fn note_client_error(snap: &AisixSnapshot, err: &ProxyError) {
    note_client_error_body(snap, || {
        serde_json::to_string(&err.envelope()).unwrap_or_default()
    });
}

/// [`note_client_error`] for a route that does not answer with the OpenAI
/// envelope.
pub(crate) fn note_client_error_body(snap: &AisixSnapshot, body: impl FnOnce() -> String) {
    if content_cap(snap).is_some() {
        crate::attribution::note_client_error_body(body());
    }
}

/// Whether `event` reports a failure, whatever its status told the caller.
fn is_failure_row(event: &UsageEvent) -> bool {
    event.status_code >= 400 || !event.error_class.is_empty()
}

/// A failure's own upstream body takes precedence over assembled output and
/// over the gateway's actual reply. A 499 was never sent to the caller.
fn failure_row_content(
    event: &UsageEvent,
    content: Option<&aisix_obs::CapturedContent>,
    upstream_body: Option<&aisix_gateway::CapturedUpstreamBody>,
    terminal: bool,
    cap: usize,
) -> Option<aisix_obs::CapturedContent> {
    if !is_failure_row(event) {
        return None;
    }
    let (noted_request, noted_error) = crate::attribution::failure_notes();
    let mut row = content
        .cloned()
        .unwrap_or_else(|| aisix_obs::CapturedContent::new("", "", cap));
    if let (true, Some(request)) = (row.prompt.is_empty(), noted_request) {
        row.prompt = request.prompt;
        row.prompt_truncated = request.prompt_truncated;
        row.truncated |= request.prompt_truncated;
    }
    if let Some((text, format)) = upstream_body
        .and_then(|body| exportable_upstream_text(body).map(|text| (text, body.format)))
    {
        row = if format == aisix_gateway::UpstreamBodyFormat::Sse {
            row.with_sse_response(&text, cap)
        } else {
            row.with_response(&text, cap)
        };
    } else if row.response.is_empty() {
        // A failed stream may have delivered parts without a finish reason.
        let delivered = row
            .output
            .as_deref()
            .and_then(aisix_obs::OutputCapture::parts_json)
            .map(|parts| serde_json::Value::Array(parts).to_string());
        let response = delivered
            .or(noted_error
                .filter(|_| terminal && event.status_code != crate::CLIENT_CLOSED_REQUEST));
        if let Some(response) = response {
            row = row.with_response(&response, cap);
        }
    }
    let truncated = upstream_body.is_some_and(|body| body.truncated);
    row.response_truncated |= truncated;
    row.truncated |= truncated;
    Some(row)
}

fn exportable_upstream_text(
    body: &aisix_gateway::CapturedUpstreamBody,
) -> Option<std::borrow::Cow<'_, str>> {
    let text = match std::str::from_utf8(&body.bytes) {
        Ok(text) => text,
        // The cap or a failed read can stop in the middle of a character.
        Err(err) if err.error_len().is_none() => {
            std::str::from_utf8(&body.bytes[..err.valid_up_to()]).ok()?
        }
        Err(_) => return None,
    };
    if text.is_empty()
        || text
            .bytes()
            .any(|byte| byte.is_ascii_control() && !b"\t\r\n".contains(&byte))
    {
        return None;
    }
    use aisix_gateway::UpstreamBodyFormat;
    Some(match body.format {
        UpstreamBodyFormat::Sse => aisix_obs::sink::omit_base64_media_in_sse(text),
        UpstreamBodyFormat::JsonLines => aisix_obs::sink::omit_base64_media_in_json_lines(text),
        UpstreamBodyFormat::Text if text.lines().any(|line| line.starts_with("data:")) => {
            aisix_obs::sink::omit_base64_media_in_sse(text)
        }
        UpstreamBodyFormat::Text => aisix_obs::sink::omit_base64_media_in_response_json(text),
    })
}

/// Emit ONE zero-token `UsageEvent` for a FAILED request on a non-chat handler
/// (completions / embeddings / rerank / audio / images / passthrough / jobs /
/// realtime), so the dashboard Logs and budget ledger surface the failure
/// (status and bounded error class) instead of dropping it. Mirrors the #655
/// behavior chat / messages / responses already have: those endpoints emit a
/// zero-token event per failed attempt; the single-attempt non-chat handlers
/// emit one terminal event here.
///
/// `model_id` follows [`crate::attribution::unattempted_model_id`]: the
/// target that settled, else the addressed entry when it is a direct model,
/// else empty (a group that failed before selecting a target).
/// `label` is the usage_sink bucket (#408).
/// `inbound_protocol` must match what the caller's success path emits (e.g.
/// `"passthrough"` for `/passthrough/...`, `"realtime"` for `/v1/realtime`,
/// `"openai"` for the OpenAI-shaped handlers) so Logs protocol filtering sees
/// failures and successes under the same tag.
///
/// A guardrail refusal reaches this function like any other failure, so
/// `guardrail_blocked` is a REQUIRED argument rather than a default: a
/// handler that forgets it produces a 422 the "Guardrail blocks" view
/// cannot find, which reads to an operator as "the gateway logged no
/// guardrail activity at all" (AISIX-Cloud#1428).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_error_usage_event(
    state: &ProxyState,
    snap: &AisixSnapshot,
    surface: Surface,
    inbound_protocol: &'static str,
    request_id: &str,
    requested_model: &str,
    api_key_id: &str,
    status_code: u16,
    error: EventError,
    // Whether this failure IS a guardrail refusal, from
    // [`ProxyError::is_guardrail_block`]. Every caller but the realtime
    // connect failure — which synthesizes its class without a `ProxyError`
    // — reads it off the error it is reporting.
    guardrail_blocked: bool,
    client: &ClientContext,
    // The request's applied guardrail set, from [`applied_guardrails`].
    // Required for the same reason as `guardrail_blocked`: a refusal whose
    // row names no governing guardrail contradicts its own enforced hit.
    applied: Vec<aisix_core::AppliedGuardrail>,
    // The request's enforced guardrail hits. The failure path is where a
    // `blocked` hit lands — a guardrail refusal IS the error — so the
    // error event is the one that must not drop it. Drained by the caller
    // (`enforced_hits(&audit)`) rather than taken as a handle: the jobs
    // surface accumulates across two separately resolved chains. The event's
    // `redacted_entity_counts` are these hits' own mask counts.
    enforced: Vec<aisix_core::GuardrailEnforcedHit>,
    // The request's monitor-mode hits, drained the same way: the checks ran
    // before the failure, whatever failed after them.
    monitor: Vec<aisix_core::GuardrailMonitorHit>,
    // The request's similarity scores (AISIX-Cloud#1467), drained the same
    // way. A refusal by a `kind: semantic` row lands HERE, so an error
    // event without them would leave the block — the one outcome an
    // operator is certain to look at — as the only execution with no
    // number attached.
    scores: Vec<aisix_core::GuardrailScore>,
    // The request's fail-open bypass tag, drained the same way. A request
    // that went upstream unscreened and THEN failed is still a request
    // that went upstream unscreened, so dropping the tag here would make
    // the field answerable only for the requests that succeeded.
    bypass: String,
) {
    // The failed request's own attribution, off the same cell
    // `request_metrics::LastTarget` reads — so the usage-event counters and
    // the request counters agree on which key a failure belongs to
    // (AISIX-Cloud#1317 / #1325).
    let attributed = crate::attribution::current().unwrap_or_default();
    // Some surfaces read the caller's `model` only inside dispatch.
    let requested_model = if requested_model.is_empty() && error.model.is_none() {
        attributed.requested_model.as_str()
    } else {
        requested_model
    };
    let mut event = build_error_usage_event(
        inbound_protocol,
        request_id,
        requested_model,
        api_key_id,
        status_code,
        error,
        guardrail_blocked,
        client,
        applied,
        enforced,
        monitor,
        scores,
        bypass,
    );
    let pk = ResolvedPk::resolve(snap, &attributed.provider_key_id)
        .with_egress_protocol(attributed.upstream_protocol);
    apply_pk_telemetry(&mut event, &pk);
    let model = usage_event_model_label(snap, requested_model);
    emit_prepared_usage_event(
        state,
        snap,
        surface,
        event,
        usage_attribution(&model, &pk),
        client.trace.as_ref(),
    );
}

/// The failure a request's terminal error event names: its
/// [`crate::attempt::error_class`] and
/// [`crate::attempt::gateway_error_message`].
pub(crate) struct EventError {
    class: &'static str,
    message: String,
    /// The model an unknown- or forbidden-model refusal names. Some
    /// surfaces read the caller's `model` only inside dispatch and emit
    /// with an empty `requested_model`; the event records it there, so
    /// the message never carries a name the event does not.
    model: Option<String>,
}

impl EventError {
    pub(crate) fn of(err: &ProxyError) -> Self {
        let model = match err {
            ProxyError::ModelNotFound(model)
            | ProxyError::ModelForbidden(model)
            | ProxyError::BatchLineModelForbidden { model, .. } => Some(model.clone()),
            _ => None,
        };
        Self {
            class: crate::attempt::error_class(err),
            message: crate::attempt::gateway_error_message(err),
            model,
        }
    }
}

/// Emit one zero-token `UsageEvent` per FAILED attempt a single-shot
/// dispatch recorded (`routing::dispatch_with_failover`) — the #655 shape
/// chat / messages / responses already have, for completions, embeddings,
/// rerank, images, audio and video submits.
///
/// Every event names the target it actually hit (`model_id`, ProviderKey,
/// `attempt_*`) and carries no tokens of its own: [`emit_usage`] adds what
/// the upstream had reported before the attempt failed. The winner, if any,
/// is the handler's own event. When there is none, pass `terminal_last` and
/// the LAST failed attempt in `attempts` becomes the request's terminal event
/// — the one carrying the request-scoped guardrail attribution
/// (`guardrail_blocked`, the enforced and monitor hits, mask counts, scores),
/// read off `audit`, which the superseded attempts never repeat. No-op when
/// nothing failed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_failed_attempts(
    state: &ProxyState,
    snap: &AisixSnapshot,
    surface: Surface,
    request_id: &str,
    requested_model: &str,
    api_key_id: &str,
    client: &ClientContext,
    applied_guardrails: &[aisix_core::AppliedGuardrail],
    attempts: &[crate::attempt::AttemptRecord],
    terminal_last: bool,
    guardrail_blocked: bool,
    audit: &GuardrailAudit,
) {
    emit_failed_attempts_as(
        state,
        snap,
        surface,
        "openai",
        request_id,
        requested_model,
        api_key_id,
        client,
        applied_guardrails,
        attempts,
        terminal_last,
        guardrail_blocked,
        audit,
    );
}

/// [`emit_failed_attempts`] for a route whose callers speak a protocol
/// other than OpenAI's, which a token count takes from its endpoint.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_failed_attempts_as(
    state: &ProxyState,
    snap: &AisixSnapshot,
    surface: Surface,
    inbound_protocol: &str,
    request_id: &str,
    requested_model: &str,
    api_key_id: &str,
    client: &ClientContext,
    applied_guardrails: &[aisix_core::AppliedGuardrail],
    attempts: &[crate::attempt::AttemptRecord],
    terminal_last: bool,
    guardrail_blocked: bool,
    audit: &GuardrailAudit,
) {
    let last_failed = attempts.iter().rposition(|a| !a.success);
    let usage_model = usage_event_model_label(snap, requested_model).into_owned();
    for (i, rec) in attempts.iter().enumerate().filter(|(_, a)| !a.success) {
        let terminal = terminal_last && Some(i) == last_failed;
        let enforced = terminal_enforced_hits(terminal, audit);
        let mut event = UsageEvent {
            request_id: request_id.to_string(),
            occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
            model_id: rec.target_model_id.clone(),
            api_key_id: api_key_id.to_string(),
            requested_model: requested_model.to_string(),
            upstream_latency_ms: rec.latency_ms,
            status_code: rec.status,
            inbound_protocol: inbound_protocol.to_string(),
            applied_guardrails: applied_guardrails.to_vec(),
            client_source_ip: client.source_ip.clone(),
            client_user_agent: client.user_agent.value.clone(),
            request_headers: client.request_headers.clone(),
            guardrail_blocked: terminal && guardrail_blocked,
            guardrail_monitor_hits: terminal_monitor_hits(terminal, audit),
            redacted_entity_counts: redaction_counts(&enforced),
            guardrail_enforced_hits: enforced,
            guardrail_scores: terminal_guardrail_scores(terminal, audit),
            // Request-scoped, and every attempt of a request that failed
            // open went upstream unscreened — the same rule chat applies.
            guardrail_bypassed_reason: bypass_reason(audit),
            attempt_index: rec.index,
            attempt_kind: rec.kind.to_string(),
            attempt_model: rec.target_model.clone(),
            error_class: rec.error_class.clone(),
            error_message: rec.error_message.clone(),
            ..Default::default()
        };
        let pk = ResolvedPk::resolve(snap, &rec.provider_key_id).for_attempt(&rec.target_model_id);
        apply_pk_telemetry(&mut event, &pk);
        apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
        emit_usage(
            state,
            snap,
            surface,
            event,
            usage_attribution(&usage_model, &pk),
            None,
            client.trace.as_ref(),
            terminal,
            // The record's own network-boundary fact: a rate-limit-refused
            // attempt, or a route's own 501, never reached an upstream.
            rec.dispatched,
        );
    }
}

/// Whether a single-shot request's attempts already produced its terminal
/// usage event: some attempt was made and none succeeded, so
/// [`emit_failed_attempts`] marks the last one terminal and the handler must
/// not emit another.
pub(crate) fn failed_attempts_are_terminal(routing: &crate::attempt::RoutingTelemetry) -> bool {
    !routing.attempts.is_empty() && routing.winner().is_none()
}

/// A single-shot success branch's attempts that [`emit_failed_attempts`]
/// owns. When the request was answered by the route's own 501 for a
/// provider lacking the capability — the LAST record, failed and never
/// dispatched — that refusal is the handler's own terminal event, so it is
/// left out of the slice.
pub(crate) fn split_route_refusal(
    routing: &crate::attempt::RoutingTelemetry,
) -> &[crate::attempt::AttemptRecord] {
    if failed_attempts_are_terminal(routing) {
        &routing.attempts[..routing.attempts.len() - 1]
    } else {
        &routing.attempts
    }
}

/// Stamp the attempt that answered onto a single-shot handler's success
/// event: its index / kind / target, and its own upstream latency — the
/// failed attempts before it emitted their own events, so the whole
/// request's elapsed time would count them twice. `None` (nothing was
/// dispatched) leaves the event as built. The route's own 501 answers through
/// the same event, so a failed record also names the failure on it.
pub(crate) fn apply_winning_attempt(
    event: &mut UsageEvent,
    winner: Option<&crate::attempt::AttemptRecord>,
) {
    if let Some(w) = winner {
        event.attempt_index = w.index;
        event.attempt_kind = w.kind.to_string();
        event.attempt_model = w.target_model.clone();
        event.upstream_latency_ms = w.latency_ms;
        if !w.success {
            event.error_class = w.error_class.clone();
            event.error_message = w.error_message.clone();
        }
    }
}

/// The [`emit_error_usage_event`] event without the emission, for a caller
/// that attributes handler-specific fields (e.g. the passthrough route name)
/// before handing it to [`emit_prepared_usage_event`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_error_usage_event(
    inbound_protocol: &'static str,
    request_id: &str,
    requested_model: &str,
    api_key_id: &str,
    status_code: u16,
    error: EventError,
    // See [`emit_error_usage_event`].
    guardrail_blocked: bool,
    client: &ClientContext,
    applied: Vec<aisix_core::AppliedGuardrail>,
    enforced: Vec<aisix_core::GuardrailEnforcedHit>,
    monitor: Vec<aisix_core::GuardrailMonitorHit>,
    scores: Vec<aisix_core::GuardrailScore>,
    // See [`emit_error_usage_event`].
    bypass: String,
) -> UsageEvent {
    let requested_model = match error.model {
        Some(model) if requested_model.is_empty() => model,
        _ => requested_model.to_string(),
    };
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        api_key_id: api_key_id.to_string(),
        model_id: crate::attribution::unattempted_model_id(&requested_model),
        requested_model,
        status_code,
        inbound_protocol: inbound_protocol.to_string(),
        error_class: error.class.to_string(),
        error_message: error.message,
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        guardrail_blocked,
        applied_guardrails: applied,
        redacted_entity_counts: redaction_counts(&enforced),
        guardrail_enforced_hits: enforced,
        guardrail_monitor_hits: monitor,
        guardrail_scores: scores,
        guardrail_bypassed_reason: bypass,
        ..Default::default()
    };
    apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    event
}

/// The `model` label for the usage-event counters (AISIX-Cloud#1317).
///
/// `unknown` when the request carried no model at all — the MCP, A2A and
/// passthrough tunnels, and every path that failed before resolution —
/// otherwise collapsed to the configured set exactly like the request
/// families do, because `UsageEvent::requested_model` is caller-controlled
/// text and would otherwise mint one series per made-up name (#451).
pub(crate) fn usage_event_model_label<'a>(
    snap: &AisixSnapshot,
    requested_model: &'a str,
) -> Cow<'a, str> {
    if requested_model.is_empty() {
        Cow::Borrowed(crate::request_metrics::UNKNOWN)
    } else {
        metric_model_label(snap, requested_model)
    }
}

/// Pair that label with the ProviderKey the event is attributed to.
///
/// Takes the resolved key rather than an id for the same reason
/// `request_metrics::Upstream` does: the readable name and the upstream
/// protocol can only come off the row its id names.
pub(crate) fn usage_event_labels<'a>(
    model: &'a str,
    pk: &'a ResolvedPk<'_>,
) -> UsageEventLabels<'a> {
    let labels = pk.labels();
    UsageEventLabels {
        model,
        // `ResolvedPk` reports an unresolved id verbatim, including the
        // empty string the pre-dispatch paths pass. An empty label value
        // would sit next to `unknown` as a second "nothing resolved"
        // series, so collapse it here.
        provider_key_id: if labels.id().is_empty() {
            UNKNOWN_PK
        } else {
            labels.id()
        },
        provider_key_name: labels.name(),
        // Both overwritten by `UsageSink::try_emit` from the event's own
        // member pair (AISIX-Cloud#1389, #1455) — one place, so no handler
        // in this family can build a label set that disagrees with the row.
        user_id: "unknown",
        user_name: "unknown",
        // Same `PkLabels` the request families read (AISIX-Cloud#1403), so
        // `aisix_usage_events_emitted_total` joins with them on
        // `upstream_protocol` instead of dropping out of the aggregation.
        upstream_protocol: labels.protocol(),
    }
}

#[derive(Default)]
pub(crate) struct UsageAttribution<'a> {
    labels: UsageEventLabels<'a>,
    provider_key_id: &'a str,
}

/// Keep the attempt's resource ID separate from the metric label, which
/// can also name a key on a cache hit or refusal and has a sentinel value.
pub(crate) fn usage_attribution<'a>(
    model: &'a str,
    pk: &'a ResolvedPk<'_>,
) -> UsageAttribution<'a> {
    UsageAttribution {
        labels: usage_event_labels(model, pk),
        provider_key_id: if pk.usage_key_known && pk.id != UNKNOWN_PK {
            pk.id
        } else {
            ""
        },
    }
}

pub(crate) fn emit_prepared_usage_event(
    state: &ProxyState,
    snap: &AisixSnapshot,
    surface: Surface,
    mut event: UsageEvent,
    attribution: UsageAttribution<'_>,
    trace: Option<&std::sync::Arc<aisix_obs::RequestTraceBundle>>,
) {
    event.provider_key_id = crate::attribution::confirmed_provider_key_id();
    // Follow any failed attempt rows the handler already emitted.
    event.attempt_index = event
        .attempt_index
        .max(crate::attribution::next_attempt_index());
    // The error builder carries no attempt timing, even for a direct
    // relay with a known Provider Key.
    emit_usage(
        state,
        snap,
        surface,
        event,
        attribution,
        None,
        trace,
        true,
        false,
    );
}

/// Fill `requested_model_id` from the request's attribution cell, where
/// `resolve_model` recorded the entry the caller's name resolved to. Read
/// here, at the one point every usage event passes through, so every
/// attempt, ensemble member and judge event of a group request carries the
/// group's id beside its own target's `model_id`, and no family can miss it.
///
/// Only taken when the event's `requested_model` is the name that resolved:
/// a name the request never resolved (an unknown model, the passthrough
/// namespace's body `model`) borrows no entry's id. An emitter that runs
/// outside the request scope (the realtime session end, the batch poll)
/// sets the field itself.
fn stamp_requested_model_id(event: &mut UsageEvent) {
    if !event.requested_model_id.is_empty() || event.requested_model.is_empty() {
        return;
    }
    if let Some(id) = crate::attribution::requested_model_id(&event.requested_model) {
        event.requested_model_id = id;
    }
}

/// A request retains only the model and credential tags of its dispatch
/// generation. Streams may use a newer snapshot for exporters and metrics.
pub(crate) struct ResourceTagSnapshot {
    generations: (u64, u64),
    models: std::collections::HashMap<String, (aisix_core::Tags, bool)>,
    provider_keys: std::collections::HashMap<String, aisix_core::Tags>,
}

fn concrete_model(model: &aisix_core::Model) -> bool {
    !(model.is_routing() || model.is_semantic() || model.is_ensemble())
}

impl ResourceTagSnapshot {
    pub(crate) fn stamp(&self, event: &mut UsageEvent) {
        let model = |id: &str, concrete: bool| {
            self.models
                .get(id)
                .filter(|(_, dispatchable)| !concrete || *dispatchable)
                .map(|(tags, _)| tags.clone())
                .unwrap_or_default()
        };
        event.resource_tags.requested_model = model(&event.requested_model_id, false);
        event.resource_tags.route_target_model = model(&event.route_target_model_id, false);
        event.resource_tags.model = model(&event.model_id, true);
        event.resource_tags.provider_key = self
            .provider_keys
            .get(&event.provider_key_id)
            .cloned()
            .unwrap_or_default();
    }
}

#[derive(Default)]
pub(crate) struct LiveResourceTags {
    index: arc_swap::ArcSwapOption<ResourceTagSnapshot>,
}

impl LiveResourceTags {
    pub(crate) fn for_snapshot(&self, snap: &AisixSnapshot) -> Arc<ResourceTagSnapshot> {
        let generations = (snap.models.generation(), snap.provider_keys.generation());
        if let Some(index) = self.index.load_full() {
            if index.generations == generations {
                return index;
            }
        }
        let index = Arc::new(ResourceTagSnapshot {
            generations,
            models: snap
                .models
                .entries()
                .into_iter()
                .filter_map(|entry| {
                    (!entry.value.tags.is_empty()).then(|| {
                        (
                            entry.id.clone(),
                            (entry.value.tags.clone(), concrete_model(&entry.value)),
                        )
                    })
                })
                .collect(),
            provider_keys: snap
                .provider_keys
                .entries()
                .into_iter()
                .filter_map(|entry| {
                    (!entry.value.tags.is_empty())
                        .then(|| (entry.id.clone(), entry.value.tags.clone()))
                })
                .collect(),
        });
        self.index.store(Some(index.clone()));
        index
    }
}

tokio::task_local! {
    static DETACHED_RESOURCE_TAGS: Arc<ResourceTagSnapshot>;
}

pub(crate) async fn with_detached_resource_tags<T>(
    tags: Arc<ResourceTagSnapshot>,
    future: impl std::future::Future<Output = T>,
) -> T {
    DETACHED_RESOURCE_TAGS.scope(tags, future).await
}

/// Stamp the resolved identities of this row. The dispatchable filter
/// keeps a legacy ensemble summary's group id out of its concrete model tags.
fn stamp_resource_tags(state: &ProxyState, snap: &AisixSnapshot, event: &mut UsageEvent) {
    if event.requested_model_id.is_empty()
        && event.route_target_model_id.is_empty()
        && event.model_id.is_empty()
        && event.provider_key_id.is_empty()
    {
        return;
    }
    DETACHED_RESOURCE_TAGS
        .try_with(Arc::clone)
        .ok()
        .or_else(crate::attribution::resource_tags)
        .unwrap_or_else(|| state.resource_tags.for_snapshot(snap))
        .stamp(event);
}

/// THE emission chokepoint (AISIX-Cloud#1279): every usage event leaves
/// through here, so the CP telemetry leg and the exporter fan-out cannot
/// drift, and the trace snapshot is taken in exactly one place.
///
/// A usage event is the observability record of a request, not a billing
/// line: every request that reaches dispatch emits one, at zero tokens when
/// the upstream reported none or nothing was billable. Never skip it for
/// lack of usage. The one exception is by design: polling a video job
/// (`GET /v1/videos/:id`) and retrieving its content emit none.
///
/// `trace` is the request's bundle (`ClientContext::trace`); `terminal`
/// says whether this event ends the request — the terminal event carries
/// the SERVER + logical spans (ending the SERVER span at NOW, the real
/// body EOF/drop), a non-terminal one carries its own attempt span alone.
/// It is also the wire's `is_final_attempt`, so an emitter owes exactly one
/// `true` per request, on the last row it writes.
/// `dispatched` is the caller's statement that this event describes work
/// that actually reached an upstream — a cache hit and a pre-dispatch
/// error pass `false`, which zeroes the event's `upstream_*` latencies and
/// keeps an upstream CLIENT span from being fabricated. The event's public
/// `trace_id` is stamped here so the CP row and the exported spans always
/// agree.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_usage(
    state: &ProxyState,
    snap: &AisixSnapshot,
    surface: Surface,
    mut event: UsageEvent,
    attribution: UsageAttribution<'_>,
    content: Option<&aisix_obs::CapturedContent>,
    trace: Option<&std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    terminal: bool,
    dispatched: bool,
) {
    // Stamped here rather than at each construction site: this is the one
    // point every usage event passes through, so the operation cannot be
    // present on a family's success path and missing from its error or
    // streaming one (AISIX-Cloud#1461).
    event.operation = surface.operation.to_string();
    // Detached emitters carry their classification in the event. The
    // request scope supplies it for every other attempt and terminal row.
    if event.client_type.is_empty() {
        event.client_type = crate::attribution::client_type();
    }
    event.is_final_attempt = terminal;
    if terminal && crate::attribution::headroom_compression_started() {
        event.applied_guardrails.push(aisix_core::AppliedGuardrail {
            kind: "headroom".to_owned(),
            hook: "input".to_owned(),
        });
    }
    event.drop_total_beside_estimate();
    stamp_requested_model_id(&mut event);
    if event.route_target_model_id.is_empty() {
        if let Some(id) = crate::attribution::route_target_model_id(&event.requested_model) {
            event.route_target_model_id = id;
        }
    }
    // Upstream-supplied text bound for line-oriented stores: the same
    // control-character strip and cap as the provider's response id.
    event.service_tier = event
        .service_tier
        .take()
        .map(crate::chat::sanitize_tag)
        .filter(|t| !t.is_empty());
    // Same reasoning, for the other shape of a caller walking away
    // (AISIX-Cloud#1571). A stream the consumer abandoned is reported as
    // 499 by six different families, each through its own emit helper and
    // none of them naming the outcome; a head-phase cancel names it
    // explicitly and would otherwise be the only 499 an operator could
    // filter on. Filling it only when the class is still empty keeps this
    // from overwriting a more specific one, and leaves the head-phase
    // event's own message alone.
    stamp_client_disconnect(
        event.status_code,
        &mut event.error_class,
        &mut event.error_message,
    );
    // A route names its own failures; this is for the one that did not.
    if is_failure_row(&event) && event.error_message.trim().is_empty() {
        event.error_message = aisix_obs::request_failed_message(event.status_code);
    }
    // Some error rows are deliberately emitted without an upstream span.
    // Their attempt may still have consumed a body before the read failed.
    let keeps_failure_body = is_failure_row(&event) && !event.guardrail_blocked;
    let mut response = if dispatched || keeps_failure_body {
        crate::attribution::take_attempt_upstream_response(event.attempt_index)
    } else {
        Default::default()
    };
    let sse_request = crate::attribution::sse_request();
    let upstream_sse = response.sse.take().or_else(|| {
        sse_request.as_ref()?;
        if !dispatched && !keeps_failure_body {
            crate::attribution::take_attempt_upstream_response(event.attempt_index).sse
        } else {
            crate::attribution::take_in_flight_sse(event.attempt_index)
        }
    });
    let upstream_body = if keeps_failure_body {
        response.take_body()
    } else {
        None
    };
    if is_failure_row(&event) && event.prompt_tokens == 0 {
        event.prompt_tokens = response.billed_prompt_tokens;
        if let Some(usage) = response.started_usage.take() {
            crate::token_estimate::CancelledUsage {
                usage,
                ..Default::default()
            }
            .apply(&mut event);
        }
    }
    if response.caller_credential {
        event.provider_key_id.clear();
    }
    if dispatched {
        if event.provider_key_id.is_empty() && response.received && !response.caller_credential {
            event.provider_key_id = attribution.provider_key_id.to_owned();
        }
        // A surface that runs detached from the request scope (`/v1/realtime`)
        // read its own off the upgrade response.
        if event.upstream_response_headers.is_empty() {
            event.upstream_response_headers = response.headers;
        }
        // The response object's id when it had one; otherwise — a failed
        // attempt, a token count, an embedding, an image, a Bedrock answer —
        // the provider's request-id header, which is what its support traces
        // the call by.
        if event.provider_request_id.is_empty() {
            event.provider_request_id = sanitize_provider_response_id(&response.request_id);
        }
    } else {
        // The `upstream_*` latencies time one upstream attempt. An event that
        // reached no upstream has none, whatever duration its builder had at
        // hand (a cache hit's or a refusal's handler time).
        event.upstream_latency_ms = 0;
        event.upstream_ttft_ms = 0;
    }
    stamp_resource_tags(state, snap, &mut event);
    // A failure's caller waited until now, for whatever refused or ended the
    // request. One that left (`499`) was answered nothing.
    if terminal
        && event.downstream_latency_ms == 0
        && event.status_code != 499
        && is_failure_row(&event)
    {
        event.downstream_latency_ms = crate::attribution::request_elapsed()
            .map(crate::attempt::measured_ms)
            .unwrap_or_default();
    }
    // The request's access-log line, for the families that deferred it to
    // their stream (AISIX-Cloud#1571). Here, and after the stamping above,
    // so the line and the event cannot disagree about the outcome: one
    // status, one error class, one message, whichever of a stream's three
    // endings this is. A request that wrote its line inline — everything
    // non-streamed — parked nothing, and this is a no-op for it.
    if terminal {
        crate::attribution::note_terminal_event(
            &event,
            // Only an upstream's own id: a cache hit's stored one is not this
            // request's call.
            if dispatched {
                &event.provider_request_id
            } else {
                ""
            },
        );
        crate::attribution::emit_deferred_access_log(&event);
    }
    // The `upstream` side of the request's end-to-end latency is the
    // terminal attempt's own upstream duration — this figure, so the metric
    // and the row cannot disagree — and only when that attempt reached an
    // upstream at all.
    if terminal && dispatched {
        crate::attribution::record_image_tool_usage(
            attribution.provider_key_id,
            response.caller_credential,
            &event.resource_tags.provider_key,
        );
        crate::attribution::note_terminal_upstream(std::time::Duration::from_millis(u64::from(
            event.upstream_latency_ms,
        )));
    }
    // Request-level guardrail blocks are recorded from the terminal event,
    // not from an individual timed execution. Some fail-closed paths (for
    // example a streamed-output buffer overflow) reject before a guardrail
    // member runs, while retries and ensembles can emit several non-terminal
    // events for one request.
    if terminal && event.guardrail_blocked {
        state.metrics.record_guardrail_blocked_request();
    }
    stamp_latency_breakdown(&mut event, terminal);
    // A Responses result carries no finish reason of its own; it is derived
    // from what the caller received, native or bridged alike.
    if terminal && surface.operation == crate::operation::RESPONSES.operation {
        if let Some(finish) = crate::attribution::take_responses_finish() {
            event.finish_reason = finish.to_string();
        }
    }
    let emission = trace.map(|bundle| {
        event.trace_id = bundle.trace_id_hex();
        bundle.emission(
            terminal,
            event.attempt_index,
            event.upstream_latency_ms,
            dispatched,
            crate::attribution::response_over(),
        )
    });
    // Tell the request's own cell that an event has gone out, so a cancel
    // landing in the moments after cannot double it (AISIX-Cloud#1571). A
    // no-op outside a request scope, which is where the detached stream
    // emitters and the cancel guard itself both run.
    crate::attribution::note_usage_emitted(terminal, event.attempt_index);
    let labels = attribution.labels;
    let provider_key_id = labels.provider_key_id;
    if state.usage_sink.is_enabled() {
        event.usage_request = Some(crate::attribution::usage_request());
    }
    let sampling = trace.and_then(|trace| trace.sampling());
    let exporters = recording_exporters(state, snap, sampling.map(Arc::as_ref));
    if exporters.is_empty() && !(terminal && crate::attribution::has_internal_calls()) {
        // The sink is the event's only reader.
        state.usage_sink.try_emit(surface.handler, event, labels);
        return;
    }
    state
        .usage_sink
        .try_emit(surface.handler, event.clone(), labels);
    if exporters.is_empty() {
        if terminal {
            emit_internal_calls(state, snap, surface, &event, trace, false);
        }
        return;
    }
    // Shared by the records of every exporter.
    let event = Arc::new(event);
    // A streamed response's parts were read off the frames the caller got;
    // they belong to the event that ends the request.
    let streamed;
    let content = match content {
        Some(c) if terminal && c.output.is_none() => match crate::attribution::take_stream_output()
        {
            Some(output) => {
                streamed = c.clone().with_output(Some(output));
                Some(&streamed)
            }
            None => Some(c),
        },
        other => other,
    };
    let recorded = || recorded_by(&exporters, sampling.map(Arc::as_ref));
    let failure_content = aisix_obs::content_capture_cap(recorded()).and_then(|cap| {
        failure_row_content(
            &event,
            content,
            upstream_body.as_ref(),
            terminal,
            cap as usize,
        )
    });
    let content = failure_content.as_ref().or(content);
    // Export-only span facts: the request-scoped ones the bundle holds, and
    // this event's own upstream, read off the request's snapshot. Only the
    // OTLP encoder reads them, so nothing is resolved without one.
    let facts = recorded()
        .any(|e| e.enabled && matches!(e.kind, aisix_core::ExporterKind::OtlpHttp(_)))
        .then(|| {
            let mut upstream = crate::span_facts::upstream_facts(
                snap,
                &event,
                provider_key_id,
                trace.is_some_and(|t| t.declares_additional_tools()),
            );
            // An event that never reached its upstream (a cache hit, a
            // refusal) names the model it addressed but no server it called.
            if !dispatched {
                if let Some(u) = upstream.as_mut() {
                    u.server_address.clear();
                    u.server_port = None;
                }
            }
            std::sync::Arc::new(match trace {
                Some(bundle) => bundle.span_facts(upstream),
                None => aisix_obs::SpanFacts {
                    upstream,
                    ..Default::default()
                },
            })
        });
    let protected = aisix_gateway::response_tap::upstream_output_is_protected();
    if let Some(sse_request) = sse_request.filter(|_| terminal || upstream_sse.is_some()) {
        if terminal {
            let children = emit_internal_calls(state, snap, surface, &event, trace, true);
            let fan_out = state.otlp_fan_out.clone();
            let live = state.snapshot.clone();
            let exported = Arc::clone(&event);
            let exported_content = content.cloned();
            let sampling = sampling.cloned();
            sse_request.deliver_at_end(Box::new(move |request, downstream| {
                let diagnostics = request.export(
                    upstream_sse.as_deref(),
                    downstream,
                    exported.guardrail_blocked,
                    protected,
                );
                let exporters = live.load().observability_exporters.rows();
                fan_out.fan_out_with_sse(
                    &exported,
                    exported_content.as_ref(),
                    emission.as_ref(),
                    facts.as_ref(),
                    diagnostics.as_ref(),
                    sampling.as_deref(),
                    exporters.iter().map(Arc::as_ref),
                );
                for child in children {
                    child.deliver(&fan_out, &exporters);
                }
            }));
            return;
        } else {
            let diagnostics = sse_request.export(
                upstream_sse.as_deref(),
                None,
                event.guardrail_blocked,
                protected,
            );
            state.otlp_fan_out.fan_out_with_sse(
                &event,
                content,
                emission.as_ref(),
                facts.as_ref(),
                diagnostics.as_ref(),
                sampling.map(Arc::as_ref),
                exporters.iter().map(Arc::as_ref),
            );
        }
    } else {
        state.otlp_fan_out.fan_out_with_sse(
            &event,
            content,
            emission.as_ref(),
            facts.as_ref(),
            None,
            sampling.map(Arc::as_ref),
            exporters.iter().map(Arc::as_ref),
        );
    }
    // The gateway's own model calls for this request go out after its one
    // terminal event, once every attempt and the stream have settled, and
    // inherit that event's caller identity.
    if terminal {
        emit_internal_calls(state, snap, surface, &event, trace, false);
    }
}

/// `gateway_overhead_ms` on the event that carries `downstream_latency_ms`,
/// and `upstream_tpot_ms` on a successful streamed attempt. Here, at the
/// chokepoint, so no family can carry the latency it reports without them.
///
/// The overhead's subtrahend is the request's upstream wait, measured from
/// monotonic timestamps at the attempt boundaries and the winner's first
/// streamed frame ([`crate::attribution::upstream_wait`]); its window is the
/// same one `downstream_latency_ms` reports.
fn stamp_latency_breakdown(event: &mut UsageEvent, terminal: bool) {
    if terminal && event.downstream_latency_ms > 0 {
        if let Some(waited) = crate::attribution::upstream_wait() {
            let window = std::time::Duration::from_millis(u64::from(event.downstream_latency_ms));
            let overhead = window.saturating_sub(waited).as_millis();
            event.gateway_overhead_ms = Some(u32::try_from(overhead).unwrap_or(u32::MAX));
        }
    }
    let output_tokens = event.genai_output_tokens();
    let succeeded = (200..300).contains(&event.status_code) && event.error_class.is_empty();
    if succeeded && event.upstream_ttft_ms > 0 && output_tokens >= 2 {
        let generating = event
            .upstream_latency_ms
            .saturating_sub(event.upstream_ttft_ms);
        event.upstream_tpot_ms = Some(f64::from(generating) / f64::from(output_tokens - 1));
    }
}

/// Name a `499` that nothing else named: a stream the caller abandoned.
/// [`emit_usage`] applies it to every event; a surface that writes its
/// access-log line before handing the event over applies it first, so the
/// line carries the same class.
pub(crate) fn stamp_client_disconnect(status: u16, class: &mut String, message: &mut String) {
    if status == crate::CLIENT_CLOSED_REQUEST && class.is_empty() {
        *class = crate::CLIENT_DISCONNECTED_KIND.to_string();
        *message = crate::cancel::CANCELLED_MID_STREAM.to_string();
    }
}

struct InternalCallExport {
    event: Arc<UsageEvent>,
    emission: Option<aisix_obs::trace::TraceEmission>,
    facts: Option<Arc<aisix_obs::SpanFacts>>,
    sampling: Option<Arc<aisix_obs::RequestSampling>>,
}

impl InternalCallExport {
    fn deliver(
        self,
        fan_out: &aisix_obs::OtlpHttpFanOut,
        exporters: &[Arc<ResourceEntry<aisix_core::ObservabilityExporter>>],
    ) {
        fan_out.fan_out_with_sse(
            &self.event,
            None,
            self.emission.as_ref(),
            self.facts.as_ref(),
            None,
            self.sampling.as_deref(),
            exporters.iter().map(Arc::as_ref),
        );
    }
}

/// Emit the child usage events of the internal calls this request made
/// ([`crate::attribution::InternalCall`]), each carrying `parent`'s request
/// id, trace id and caller identity.
///
/// They leave through the sink and the exporters directly, not through
/// [`emit_usage`]: a child is not an attempt of the request, so it must not
/// touch what that chokepoint keeps per request — the terminal flag, the
/// attempt index, the access-log line, the cancel interlock, the latency
/// breakdown or the captured content of a failure row.
fn emit_internal_calls(
    state: &ProxyState,
    snap: &AisixSnapshot,
    surface: Surface,
    parent: &UsageEvent,
    trace: Option<&std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    defer_export: bool,
) -> Vec<InternalCallExport> {
    let calls = crate::attribution::take_internal_calls();
    let mut deferred = Vec::new();
    if calls.is_empty() {
        return deferred;
    }
    let sampling = trace.and_then(|trace| trace.sampling());
    let exporters = recording_exporters(state, snap, sampling.map(Arc::as_ref));
    for mut call in calls {
        let provider_key_id = std::mem::take(&mut call.provider_key_id);
        let attributable = call.dispatched && !call.caller_credential;
        // Each child is a span of the request's own trace, under its SERVER span.
        let emission = trace.map(|bundle| {
            bundle.internal_call_emission(
                call.settled_at.unwrap_or_else(std::time::Instant::now),
                call.latency_ms,
            )
        });
        let pk = ResolvedPk::resolve(snap, &provider_key_id);
        let mut event = internal_call_event(call, parent);
        if attributable {
            event.provider_key_id = provider_key_id.clone();
        } else {
            event.resource_tags.provider_key.clear();
        }
        if event.internal_call_purpose == Some(aisix_obs::InternalCallPurpose::HeadroomRedrive) {
            event.drop_total_beside_estimate();
            stamp_resource_tags(state, snap, &mut event);
        }
        apply_pk_telemetry(&mut event, &pk);
        let model = usage_event_model_label(snap, &event.requested_model);
        state.usage_sink.try_emit(
            surface.handler,
            event.clone(),
            usage_event_labels(&model, &pk),
        );
        if exporters.is_empty() {
            continue;
        }
        let facts = recorded_by(&exporters, sampling.map(Arc::as_ref))
            .any(|e| e.enabled && matches!(e.kind, aisix_core::ExporterKind::OtlpHttp(_)))
            .then(|| {
                std::sync::Arc::new(aisix_obs::SpanFacts {
                    upstream: crate::span_facts::upstream_facts(
                        snap,
                        &event,
                        pk.labels().id(),
                        false,
                    ),
                    ..Default::default()
                })
            });
        let export = InternalCallExport {
            event: Arc::new(event),
            emission,
            facts,
            sampling: sampling.cloned(),
        };
        if defer_export {
            deferred.push(export);
        } else {
            export.deliver(&state.otlp_fan_out, &exporters);
        }
    }
    deferred
}

/// The child event of `call`: the call's own model, tokens and outcome,
/// and what it shares with `parent`, the request it was made for — its id,
/// trace and caller.
fn internal_call_event(
    mut call: crate::attribution::InternalCall,
    parent: &UsageEvent,
) -> UsageEvent {
    // Stamped by `UsageEvent::occurred_at_now` when the call settled.
    let completed_at = std::mem::take(&mut call.completed_at);
    if call.abandoned {
        // The call's future was dropped before it returned. If the caller
        // left, the request ends 499 and so does the call; otherwise the
        // gateway stopped waiting for it (a custom guardrail's time budget).
        if parent.status_code == crate::CLIENT_CLOSED_REQUEST {
            call.status_code = crate::CLIENT_CLOSED_REQUEST;
            stamp_client_disconnect(
                call.status_code,
                &mut call.error_class,
                &mut call.error_message,
            );
        } else {
            call.status_code = 504;
            call.error_class = "timeout".to_owned();
            call.error_message =
                "the gateway stopped waiting for this call before it returned".to_owned();
        }
    }
    let mut event = UsageEvent {
        // NO-GUARDRAIL-CHAIN: the gateway's own call; the guardrails that
        // governed the request are reported on the request's own events.
        // NO-CALLER-IDENTITY: copied from `parent`, whose emitter stamped it
        // with `apply_caller_identity`, so the child cannot disagree with it.
        internal_call_purpose: call.purpose,
        operation: call.operation.to_string(),
        request_id: parent.request_id.clone(),
        usage_request: parent.usage_request.clone(),
        trace_id: parent.trace_id.clone(),
        requested_model_id: call.model_id.clone(),
        model_id: call.model_id,
        requested_model: call.model_name,
        prompt_tokens: call.prompt_tokens,
        completion_tokens: call.completion_tokens,
        total_tokens: call.total_tokens,
        modality_tokens: call.modality,
        usage_estimated: call.usage_estimated,
        upstream_latency_ms: call.latency_ms,
        status_code: call.status_code,
        error_class: call.error_class,
        error_message: call.error_message,
        provider_request_id: call.provider_request_id,
        provider_model_version: call.provider_model_version,
        api_key_id: parent.api_key_id.clone(),
        api_key_name: parent.api_key_name.clone(),
        user_id: parent.user_id.clone(),
        user_name: parent.user_name.clone(),
        team_id: parent.team_id.clone(),
        tags: parent.tags.clone(),
        auth_type: parent.auth_type.clone(),
        jwt_subject: parent.jwt_subject.clone(),
        jwt_provider: parent.jwt_provider.clone(),
        jwt_claim_mapping: parent.jwt_claim_mapping.clone(),
        client_identity: parent.client_identity.clone(),
        client_source_ip: parent.client_source_ip.clone(),
        client_user_agent: parent.client_user_agent.clone(),
        client_type: parent.client_type.clone(),
        request_headers: parent.request_headers.clone(),
        inbound_protocol: parent.inbound_protocol.clone(),
        ..Default::default()
    };
    event.occurred_at = completed_at;
    event.resource_tags.requested_model = call.model_tags.clone();
    event.resource_tags.model = call.model_tags;
    event.resource_tags.provider_key = call.provider_key_tags;
    if let Some(headroom) = call.headroom {
        event.requested_model_id = headroom.requested_model_id;
        event.route_target_model_id = headroom.route_target_model_id;
        event.service_tier = headroom.service_tier;
        headroom.accounting.apply(&mut event);
    }
    event
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{Body, Bytes};

    #[tokio::test]
    async fn rejected_request_capture_stops_at_the_smaller_cap() {
        for (export_cap, body_limit) in [(4, 8), (8, 4)] {
            let frames = [
                Ok::<_, std::io::Error>(Bytes::from_static(b"abc")),
                Ok(Bytes::from_static(b"def")),
            ];
            let body = Body::from_stream(futures::stream::iter(frames));
            let captured = capture_rejected_request_body(body, export_cap, body_limit)
                .await
                .unwrap();
            assert_eq!(&*captured.prompt, "abcd");
            assert!(captured.prompt_truncated);
            assert!(captured.truncated);
        }
    }

    #[tokio::test]
    async fn rejected_request_capture_distinguishes_end_from_a_read_failure() {
        let complete = capture_rejected_request_body(Body::from("abcd"), 4, 8)
            .await
            .unwrap();
        assert_eq!(&*complete.prompt, "abcd");
        assert!(!complete.prompt_truncated);
        assert!(!complete.truncated);

        let frames = [
            Ok(Bytes::from_static(b"ab")),
            Err(std::io::Error::other("request body interrupted")),
        ];
        let body = Body::from_stream(futures::stream::iter(frames));
        let partial = capture_rejected_request_body(body, 4, 8).await.unwrap();
        assert_eq!(&*partial.prompt, "ab");
        assert!(partial.prompt_truncated);
        assert!(partial.truncated);
        assert!(capture_rejected_request_body(Body::empty(), 4, 8)
            .await
            .is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn rejected_request_capture_keeps_a_prefix_when_the_body_stalls() {
        use futures::StreamExt;

        let frames = futures::stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(b"ab"))])
            .chain(futures::stream::pending());
        let body = Body::from_stream(frames);
        let captured = tokio::time::timeout(
            crate::REJECTED_BODY_READ_TIMEOUT + std::time::Duration::from_secs(1),
            capture_rejected_request_body(body, 4, 8),
        )
        .await
        .expect("capture ends within its read deadline")
        .expect("capture keeps the bytes it has read");
        assert_eq!(&*captured.prompt, "ab");
        assert!(captured.prompt_truncated);
        assert!(captured.truncated);
    }

    /// Routes name their failures, so no request drives this fallback. It is
    /// the chokepoint's own guarantee for one that forgets, read at the sink
    /// every consumer of the event reads.
    #[tokio::test]
    #[allow(clippy::field_reassign_with_default)]
    async fn emit_usage_names_a_failure_row_nothing_named() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = crate::ProxyState::new(
            aisix_core::snapshot::SnapshotHandle::new(AisixSnapshot::new()),
            std::sync::Arc::new(aisix_gateway::Hub::new()),
            &aisix_core::ProxyConfig {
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
            },
        )
        .without_cache()
        .with_usage_sink(aisix_obs::UsageSink::new(tx));
        let snap = state.snapshot.load();
        let mut emit = |status_code: u16, class: &str, message: &str| {
            let mut event = UsageEvent::default();
            event.status_code = status_code;
            event.error_class = class.to_string();
            event.error_message = message.to_string();
            emit_usage(
                &state,
                &snap,
                crate::operation::CHAT,
                event,
                usage_attribution("m", &ResolvedPk::unresolved()),
                None,
                None,
                true,
                false,
            );
            rx.try_recv()
                .expect("the event reaches the sink")
                .error_message
        };
        assert_eq!(emit(500, "", ""), "request failed with status 500");
        assert_eq!(
            emit(422, "some_class", ""),
            "request failed with status 422"
        );
        assert_eq!(
            emit(200, "some_class", ""),
            "request failed with status 200"
        );
        assert_eq!(emit(500, "", " "), "request failed with status 500");
        assert_eq!(emit(502, "some_class", "named"), "named");
        assert_eq!(emit(200, "", ""), "");
    }

    /// The internal calls a request recorded go out once, beside its one
    /// terminal event, as children that inherit the caller and are never
    /// the terminal row; the parent carries the route target and the
    /// children do not.
    #[tokio::test]
    #[allow(clippy::field_reassign_with_default)]
    async fn internal_calls_go_out_once_as_children_of_the_terminal_event() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let state = crate::ProxyState::new(
            aisix_core::snapshot::SnapshotHandle::new(AisixSnapshot::new()),
            std::sync::Arc::new(aisix_gateway::Hub::new()),
            &aisix_core::ProxyConfig {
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
            },
        )
        .without_cache()
        .with_usage_sink(aisix_obs::UsageSink::new(tx));
        let snap = state.snapshot.load();
        let cell = std::sync::Arc::new(crate::attribution::RequestAttribution::default());
        crate::attribution::scope(cell, async {
            crate::attribution::note_requested_model("router", "m-router");
            crate::attribution::note_route_target("m-target");
            let mut guard =
                crate::attribution::begin_internal_call(crate::attribution::InternalCall {
                    purpose: Some(aisix_obs::InternalCallPurpose::SemanticRouteEmbedding),
                    operation: "embeddings",
                    model_id: "m-embed".into(),
                    model_name: "embed".into(),
                    provider_key_id: "pk-embed".into(),
                    ..Default::default()
                });
            let mut call = guard.settle();
            call.dispatched = true;
            call.status_code = 200;
            call.prompt_tokens = 7;
            guard.record(call);

            let parent = |attempt_index| {
                let mut event = UsageEvent::default();
                event.request_id = "req-1".into();
                event.requested_model = "router".into();
                event.model_id = "m-target".into();
                event.api_key_id = "ak-1".into();
                event.team_id = "team-1".into();
                event.client_type = "codex".into();
                event.status_code = 200;
                event.attempt_index = attempt_index;
                event
            };
            let emit = |event, terminal| {
                emit_usage(
                    &state,
                    &snap,
                    crate::operation::CHAT,
                    event,
                    usage_attribution("router", &ResolvedPk::unresolved()),
                    None,
                    None,
                    terminal,
                    false,
                )
            };
            emit(parent(0), false);
            let attempt = rx.try_recv().expect("the attempt row");
            assert!(attempt.internal_call_purpose.is_none());
            assert!(
                rx.try_recv().is_err(),
                "a non-terminal row flushes no child"
            );

            emit(parent(1), true);
            // The request's own row first, then its children.
            let terminal = rx.try_recv().expect("the terminal row");
            let child = rx.try_recv().expect("the child row");
            assert!(rx.try_recv().is_err());
            assert_eq!(
                child.internal_call_purpose,
                Some(aisix_obs::InternalCallPurpose::SemanticRouteEmbedding)
            );
            assert!(!child.is_final_attempt);
            assert_eq!(child.request_id, "req-1");
            assert_eq!(child.api_key_id, "ak-1");
            assert_eq!(child.team_id, "team-1");
            assert_eq!(child.client_type, "codex");
            assert_eq!(child.model_id, "m-embed");
            assert_eq!(child.provider_key_id, "pk-embed");
            assert_eq!(child.requested_model, "embed");
            assert_eq!(child.requested_model_id, "m-embed");
            assert_eq!(child.operation, "embeddings");
            assert_eq!(child.prompt_tokens, 7);
            assert_eq!(child.route_target_model_id, "");
            assert!(!child.occurred_at.is_empty());

            assert!(terminal.is_final_attempt);
            assert_eq!(terminal.route_target_model_id, "m-target");
            assert_eq!(attempt.route_target_model_id, "m-target");

            emit(parent(2), true);
            let duplicate = rx.try_recv().expect("the duplicate terminal row");
            assert!(duplicate.internal_call_purpose.is_none());
            assert!(rx.try_recv().is_err(), "a child is emitted once");
        })
        .await;
    }

    #[test]
    fn summed_upstream_total_stands_only_while_every_counting_report_carried_one() {
        let with = |n: u64| serde_json::json!({ "input_tokens": 1, "total_tokens": n });
        let without = serde_json::json!({ "input_tokens": 1 });

        let mut all = ReportedTotalSum::default();
        all.add(&with(4), true);
        all.add(&with(6), true);
        // A cancelled response's empty usage counted nothing.
        all.add(&serde_json::Value::Null, false);
        assert_eq!(all.recorded(), 10);

        let mut gap = ReportedTotalSum::default();
        gap.add(&with(4), true);
        gap.add(&without, true);
        gap.add(&with(6), true);
        assert_eq!(gap.recorded(), 0);
    }

    #[test]
    fn metric_model_label_three_outcomes() {
        use aisix_core::resource::ResourceEntry;
        use aisix_core::snapshot::ResourceTable;
        let table = ResourceTable::default();
        let wildcard: aisix_core::Model = serde_json::from_value(serde_json::json!({
            "display_name": "openai/*",
            "provider": "openai",
            "model_name": "*",
            "provider_key_id": "pk-1",
        }))
        .unwrap();
        table.insert(ResourceEntry::new("m-star", wildcard, 1));
        let snap = AisixSnapshot {
            models: table.into(),
            ..Default::default()
        };
        // Exact configured name labels as itself (the wildcard row's own
        // name IS an exact name).
        assert_eq!(metric_model_label(&snap, "openai/*"), "openai/*");
        // A caller-minted suffix a wildcard row serves labels as the ROW,
        // not the unbounded concrete string (#451 class on the success
        // path).
        assert_eq!(metric_model_label(&snap, "openai/gpt-4o"), "openai/*");
        assert_eq!(
            metric_model_label(&snap, "openai/anything-else"),
            "openai/*"
        );
        // Unservable text stays the sentinel.
        assert_eq!(
            metric_model_label(&snap, "no-such/model"),
            UNRESOLVED_MODEL_LABEL
        );

        // The emit-chokepoint pair is COLLAPSE-ONLY: a wildcard hit folds
        // BOTH halves to the row's configured identities…
        let (m, u) = metric_model_label_pair(&snap, "openai/gpt-4o", "gpt-4o");
        assert_eq!((m.as_ref(), u.as_ref()), ("openai/*", "*"));
        // …an exact hit passes both through…
        let (m, u) = metric_model_label_pair(&snap, "openai/*", "somemodel");
        assert_eq!((m.as_ref(), u.as_ref()), ("openai/*", "somemodel"));
        // …and fixed surface sentinels and unresolvable values are NEVER
        // rewritten (rewriting `mcp`/`passthrough`/`unknown` would split
        // every series that carries them).
        for sentinel in ["passthrough", "mcp", "a2a", "unknown"] {
            let (m, u) = metric_model_label_pair(&snap, sentinel, "x");
            assert_eq!((m.as_ref(), u.as_ref()), (sentinel, "x"));
        }
        let (m, u) = metric_model_label_pair(&snap, "no-such/model", "raw-upstream");
        assert_eq!((m.as_ref(), u.as_ref()), ("no-such/model", "raw-upstream"));
    }

    /// AISIX-Cloud#1289: the id is upstream-controlled and reaches a log line
    /// and cp-api's `dpmgr_usage_events`. A newline in it would break the
    /// one-record-per-line shape every log consumer relies on, and an
    /// unbounded id would ride every line for the request. Both entry points
    /// must normalise, because producers use whichever fits their decode:
    /// JSON bodies take the `Value` form, bridge/stream structs the `&str`.
    #[test]
    fn both_entry_points_strip_control_chars_and_cap_length() {
        let injected = "chatcmpl-1\nfake-log-line status=200";
        assert_eq!(
            sanitize_provider_response_id(injected),
            "chatcmpl-1fake-log-line status=200",
        );
        assert_eq!(
            provider_response_id(&serde_json::json!({ "id": injected })),
            "chatcmpl-1fake-log-line status=200",
        );

        let long = "x".repeat(1000);
        assert_eq!(sanitize_provider_response_id(&long).chars().count(), 256);
        assert_eq!(
            provider_response_id(&serde_json::json!({ "id": long }))
                .chars()
                .count(),
            256,
        );
    }

    /// A response with no id — the normal case on several endpoints — must
    /// stay empty rather than becoming a placeholder, and a non-string `id`
    /// must not be coerced into one.
    #[test]
    fn absent_or_non_string_id_stays_empty() {
        assert_eq!(sanitize_provider_response_id(""), "");
        assert_eq!(provider_response_id(&serde_json::json!({})), "");
        assert_eq!(provider_response_id(&serde_json::json!({ "id": 42 })), "");
        assert_eq!(provider_response_id(&serde_json::json!({ "id": null })), "");
    }

    const PK_ID: &str = "22222222-2222-2222-2222-222222222222";

    fn snap_with_pk(display_name: &str, tags: &str) -> AisixSnapshot {
        let json = format!(
            r#"{{"display_name":{},"api_key":"sk-up","api_base":"http://up","provider":"openai","adapter":"openai"{}}}"#,
            serde_json::to_string(display_name).unwrap(),
            tags,
        );
        let pk: ProviderKey = serde_json::from_str(&json).unwrap();
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        snap
    }

    /// The `provider_key_id` / `provider_key_name` pair is a metric label
    /// set — a changed fallback would silently split every series that
    /// carries it. Both halves report `"unknown"` when nothing resolved,
    /// which is what `Upstream::default()` and the pre-dispatch rejection
    /// paths rely on.
    #[test]
    fn unresolved_key_labels_both_halves_unknown() {
        let snap = AisixSnapshot::new();
        for pk in [
            ResolvedPk::unresolved(),
            ResolvedPk::resolve(&snap, ""),
            ResolvedPk::resolve(&snap, UNKNOWN_PK),
            ResolvedPk::resolve(&snap, PK_ID),
        ] {
            assert_eq!(pk.labels().name, "unknown");
            // AISIX-Cloud#1403: same fallback, same reason — a request
            // that reached no key reached no protocol either.
            assert_eq!(pk.labels().protocol, "unknown");
            assert_eq!(pk.telemetry_tags(), aisix_core::TelemetryTags::default());
        }
        assert_eq!(PkLabels::default().id, "unknown");
        assert_eq!(PkLabels::default().name, "unknown");
        assert_eq!(PkLabels::default().protocol, "unknown");
    }

    /// AISIX-Cloud#1403: the protocol is read off the SAME row as the id
    /// and the name, on the one lookup this type exists to make, so the
    /// three can never describe different keys.
    #[test]
    fn resolved_key_carries_its_upstream_protocol() {
        let snap = snap_with_pk("prod-openai", "");
        let pk = ResolvedPk::resolve(&snap, PK_ID);
        assert_eq!(pk.labels().id, PK_ID);
        assert_eq!(pk.labels().protocol, "openai");

        // A key whose vendor has no specialized bridge takes its
        // adapter's wire value.
        let json = r#"{"display_name":"byo-anthropic","api_key":"sk","provider":"byo","adapter":"anthropic"}"#;
        let byo: ProviderKey = serde_json::from_str(json).unwrap();
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, byo, 1));
        assert_eq!(
            ResolvedPk::resolve(&snap, PK_ID).labels().protocol,
            "anthropic",
            "an open vendor string cannot stand in for the adapter"
        );
    }

    /// …and the usage-event counter's label set is built off that same
    /// resolved key, so `aisix_usage_events_emitted_total` reports the
    /// protocol of the key its `provider_key_id` names.
    ///
    /// It was the one family carrying `inbound_protocol` that had the
    /// value in hand and did not emit it (found in 0.11.0-rc.2 QA), which
    /// left it unjoinable with the families that did:
    /// `sum by (upstream_protocol)` returned an aggregate with this
    /// counter silently missing from it.
    #[test]
    fn usage_event_labels_carry_the_resolved_upstream_protocol() {
        let snap = snap_with_pk("prod-openai", "");
        let pk = ResolvedPk::resolve(&snap, PK_ID);
        let labels = usage_event_labels("gpt-4o", &pk);
        assert_eq!(labels.provider_key_id, PK_ID);
        assert_eq!(labels.provider_key_name, "prod-openai");
        // The UPSTREAM's protocol. An Anthropic-protocol caller served by
        // this key must still read `openai` here — the inbound protocol
        // travels on its own label.
        assert_eq!(labels.upstream_protocol, "openai");

        // Nothing resolved: `unknown`, matching the id/name fallback
        // beside it and the value the request families use for a
        // pre-dispatch rejection.
        let unresolved = ResolvedPk::unresolved();
        let labels = usage_event_labels("unknown", &unresolved);
        assert_eq!(labels.provider_key_id, UNKNOWN_PK);
        assert_eq!(labels.upstream_protocol, "unknown");

        // A deleted id keeps reaching the label verbatim, but there is no
        // row left to read a protocol off.
        let empty = AisixSnapshot::new();
        let gone = ResolvedPk::resolve(&empty, "pk-deleted");
        let labels = usage_event_labels("gpt-4o", &gone);
        assert_eq!(labels.provider_key_id, "pk-deleted");
        assert_eq!(labels.upstream_protocol, "unknown");
    }

    /// The id reaches the label verbatim even when it resolves to nothing —
    /// an id the operator deleted mid-request still names which key the
    /// request tried to use, and rewriting it to `"unknown"` would merge
    /// those samples with the never-resolved ones.
    #[test]
    fn unresolvable_id_still_reaches_the_label() {
        let snap = AisixSnapshot::new();
        assert_eq!(
            ResolvedPk::resolve(&snap, "pk-deleted").labels().id,
            "pk-deleted"
        );
        assert_eq!(ResolvedPk::resolve(&snap, "").labels().id, "");
    }

    /// One lookup now feeds the metric label AND the wire attribution tags,
    /// so both have to come off the same row.
    #[test]
    fn one_resolve_serves_both_the_label_and_the_tags() {
        let snap = snap_with_pk(
            "prod-openai",
            r#","telemetry_tags":{"kind":"catalog","featured":true,"branded_provider":"openai","pk_label":"prod"}"#,
        );
        let pk = ResolvedPk::resolve(&snap, PK_ID);
        assert_eq!(pk.labels().id, PK_ID);
        assert_eq!(pk.labels().name, "prod-openai");
        let tags = pk.telemetry_tags();
        assert!(tags.featured);
        assert_eq!(tags.branded_provider.as_deref(), Some("openai"));
        assert_eq!(tags.pk_label.as_deref(), Some("prod"));
    }

    /// `display_name` is operator-controlled and reaches a Prometheus label,
    /// so it keeps the `sanitize_tag` treatment the per-emit lookup applied:
    /// control characters stripped, 256 chars max. A name that sanitises
    /// away entirely falls back to `"unknown"` rather than emitting a blank
    /// label value.
    #[test]
    fn display_name_is_sanitised_and_blank_falls_back() {
        let snap = snap_with_pk("prod\nopenai", "");
        assert_eq!(
            ResolvedPk::resolve(&snap, PK_ID).labels().name,
            "prodopenai"
        );

        let long = "x".repeat(1000);
        let snap = snap_with_pk(&long, "");
        let pk = ResolvedPk::resolve(&snap, PK_ID);
        assert_eq!(pk.labels().name.chars().count(), 256);

        let snap = snap_with_pk("\u{1}\u{2}", "");
        assert_eq!(ResolvedPk::resolve(&snap, PK_ID).labels().name, "unknown");
    }

    /// Every `UsageEvent` this crate builds must set
    /// `guardrail_bypassed_reason`, `applied_guardrails` and
    /// `guardrail_monitor_hits`, and an emitter
    /// that genuinely has no chain behind it must say so where it is
    /// written.
    ///
    /// All three default to empty, so an emitter that forgets one reports
    /// "nothing was bypassed" for a request that went upstream unscreened,
    /// or "no guardrail governed this" for one a guardrail refused — and no
    /// behavioural test can see the omission, because an unset field and an
    /// unguarded request produce the same row. That is exactly how the
    /// bypass reason spent its whole life written on
    /// `/v1/chat/completions` and nowhere else, and how every
    /// single-attempt failure row lost its applied set (api7/aisix#1030).
    ///
    /// A parse of the source rather than a list of emitters, for the reason
    /// `guardrail_coverage` parses the router instead of listing routes: a
    /// hand-written list nobody updates agrees with itself forever, and the
    /// emitter family here has sixteen members that keep gaining a
    /// seventeenth.
    #[test]
    fn every_usage_event_this_crate_builds_answers_the_guardrail_questions() {
        /// Written inside an emitter that has no guardrail chain behind it
        /// at all, followed by why.
        const EXEMPT: &str = "NO-GUARDRAIL-CHAIN:";

        let literals = usage_event_literals();
        let blocks = literals.len();
        let mut missing = Vec::new();
        for (site, block) in &literals {
            if block.contains(EXEMPT) {
                continue;
            }
            for field in [
                "guardrail_bypassed_reason",
                "applied_guardrails",
                "guardrail_monitor_hits",
            ] {
                // The cancel emitter's literals spread `base_event`, which is
                // itself a literal this scan reads.
                let inherited = block.contains("..base_event(");
                if !inherited && !sets_field(block, field) {
                    missing.push(format!("{site} ({field})"));
                }
            }
        }

        // The parse must actually find the emitters, not silently yield an
        // empty set that makes the assertion below vacuous.
        // The crate's real count. A floor rather than an equality so
        // adding an emitter does not fail here (the `missing` check
        // already governs a new one) — but losing four to a parse that
        // quietly stopped matching is the drift this exists to catch.
        assert!(
            blocks >= 18,
            "the UsageEvent literal scan found only {blocks} — it has stopped tracking the \
             emitter family",
        );
        assert!(
            missing.is_empty(),
            "these UsageEvent emitters neither set the named field nor carry a \
             `{EXEMPT} <why>` comment saying they have no guardrail chain: {missing:?}\n\
             An unset field reads as an unguarded request, so an emitter that skips it makes \
             the field unusable as a negative answer.",
        );
    }

    /// The counts of a refused request include the pass that refused it, for a
    /// detector the handler had counted on the input too; a stream that broke
    /// off keeps the handler's count, and a served one is left alone.
    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn mask_counts_come_off_the_log_only_where_the_handler_lost_them() {
        let counted = |pairs: &[(&str, u32)]| -> crate::redact::RedactionCounts {
            pairs.iter().map(|(k, n)| (k.to_string(), *n)).collect()
        };
        let log = Arc::new(aisix_guardrails::GuardrailAuditLog::new());
        for (hook, detector, n) in [
            ("input", "email", 1),
            ("output", "email", 2),
            ("output", "ip", 1),
        ] {
            let counts = counted(&[(detector, n)]);
            log.record(
                "g",
                hook,
                "masked",
                None,
                std::time::Duration::ZERO,
                &counts,
            );
        }
        let audit = Some(log);
        for (status_code, guardrail_blocked, want) in [
            // An MCP refusal answers 200.
            (200, true, counted(&[("email", 3), ("ip", 1)])),
            (499, false, counted(&[("email", 1), ("ip", 1)])),
            (200, false, counted(&[("email", 1)])),
        ] {
            let mut event = UsageEvent::default();
            event.status_code = status_code;
            event.guardrail_blocked = guardrail_blocked;
            event.redacted_entity_counts = counted(&[("email", 1)]);
            event.guardrail_enforced_hits = enforced_hits(&audit);
            report_findings(&mut event, true, &audit);
            assert_eq!(event.redacted_entity_counts, want, "{status_code}");
        }
    }

    /// Every emitter that threads its findings from the handler hands the
    /// event to [`report_findings`]: one that forgot it loses what a
    /// check found before a refusal or a disconnect.
    #[test]
    fn every_emitter_reports_what_the_audit_log_holds() {
        // These read the findings off the audit logs they were handed.
        const READS_THE_LOG: [&str; 3] = ["cancel.rs:", "jobs.rs:", "usage_attr.rs:"];
        let literals = usage_event_literals_in_context();
        let checked: Vec<_> = literals
            .iter()
            .filter(|(site, block, _)| {
                !READS_THE_LOG.iter().any(|f| site.starts_with(f))
                    && !block.contains("NO-GUARDRAIL-CHAIN:")
            })
            .collect();
        assert!(checked.len() >= 15, "the scan found only {}", checked.len());
        let missing: Vec<&str> = checked
            .iter()
            .filter(|(_, _, rest)| !rest.contains("report_findings("))
            .map(|(site, _, _)| site.as_str())
            .collect();
        assert!(
            missing.is_empty(),
            "these UsageEvent literals are never handed to report_findings: {missing:?}"
        );
    }

    /// Every `UsageEvent` this crate builds carries the request's
    /// `request_headers`, so the operator-selected headers reach every
    /// event of every family — success, failure, per-attempt, cancel, and
    /// the after-the-fact batch rows alike. An emitter that forgot it would
    /// export rows silently missing the attribution, which no test of
    /// another family can see.
    #[test]
    fn every_usage_event_this_crate_builds_carries_the_request_headers() {
        let literals = usage_event_literals();
        assert!(
            literals.len() >= 18,
            "the UsageEvent literal scan found only {}",
            literals.len()
        );
        // The cancel emitter's literals spread a base event that sets it.
        let missing: Vec<&str> = literals
            .iter()
            .filter(|(_, block)| {
                !sets_field(block, "request_headers") && !block.contains("..base_event(")
            })
            .map(|(site, _)| site.as_str())
            .collect();
        assert!(
            missing.is_empty(),
            "these UsageEvent literals do not set request_headers: {missing:?}"
        );
    }

    /// Every `UsageEvent` this crate builds carries the caller identity —
    /// the member, the team and the request's effective cost-attribution
    /// tags — so every row of a request (each attempt, the terminal and
    /// cancel rows, the after-the-fact batch rows) is attributed alike. The
    /// fields default to empty, which reads as "no team, no tags" rather
    /// than as a missing stamp, so no behavioural test of another family
    /// can see an emitter that forgot it.
    ///
    /// The stamp is `apply_caller_identity`, called on the built event in
    /// the rest of the block the literal sits in; the cancel emitter's
    /// literals spread a base event that calls it. An emitter with no
    /// authenticated caller behind it says so with a `NO-CALLER-IDENTITY:`
    /// comment.
    #[test]
    fn every_usage_event_this_crate_builds_carries_the_caller_identity() {
        const EXEMPT: &str = "NO-CALLER-IDENTITY:";
        let literals = usage_event_literals_in_context();
        assert!(
            literals.len() >= 18,
            "the UsageEvent literal scan found only {}",
            literals.len()
        );
        let missing: Vec<&str> = literals
            .iter()
            .filter(|(_, block, rest)| {
                !block.contains("..base_event(")
                    && !block.contains(EXEMPT)
                    && !rest.contains("apply_caller_identity(")
            })
            .map(|(site, _, _)| site.as_str())
            .collect();
        assert!(
            missing.is_empty(),
            "these UsageEvent literals are never handed to apply_caller_identity: {missing:?}"
        );
    }

    /// [`usage_event_literals`] with, for each, the rest of the innermost
    /// block the literal sits in — where the event it builds is stamped.
    fn usage_event_literals_in_context() -> Vec<(String, String, String)> {
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut out = Vec::new();
        for path in crate_rs_files(&src_dir) {
            let src = std::fs::read_to_string(&path).expect("source must read");
            let name = path
                .strip_prefix(&src_dir)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            let code = code_mask(&src);
            for (idx, _) in src.match_indices("UsageEvent {") {
                if !code[idx] {
                    continue;
                }
                let before = src[..idx]
                    .trim_end()
                    .trim_end_matches(|c: char| c.is_alphanumeric() || c == '_' || c == ':')
                    .trim_end();
                if before.ends_with("->") {
                    continue;
                }
                let open = idx + "UsageEvent ".len();
                let block = braced_block(&src, &code, open).expect("balanced literal");
                let after = open + block.len();
                let b = src.as_bytes();
                let mut depth = 0i64;
                let mut end = b.len();
                for i in after..b.len() {
                    if !code[i] {
                        continue;
                    }
                    match b[i] {
                        b'{' => depth += 1,
                        b'}' if depth == 0 => {
                            end = i;
                            break;
                        }
                        b'}' => depth -= 1,
                        _ => {}
                    }
                }
                let line = src[..idx].lines().count();
                out.push((
                    format!("{name}:{line}"),
                    block.to_string(),
                    src[after..end].to_string(),
                ));
            }
        }
        out
    }

    /// Every `UsageEvent { .. }` literal in this crate's source, as
    /// `("<file>:<line>", block)`. A parse of the source rather than a list
    /// of emitters — see the guardrail census above for why.
    fn usage_event_literals() -> Vec<(String, String)> {
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut out = Vec::new();
        for path in crate_rs_files(&src_dir) {
            let src = std::fs::read_to_string(&path).expect("source must read");
            let name = path
                .strip_prefix(&src_dir)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            let code = code_mask(&src);
            for (idx, _) in src.match_indices("UsageEvent {") {
                // Skip anything that is not Rust code: this file writes the
                // token it searches for in a string literal and in a
                // comment, and both would otherwise be counted as emitters
                // — a check inflating its own coverage.
                if !code[idx] {
                    continue;
                }
                // `-> UsageEvent {` (optionally path-qualified) is a
                // return type followed by a function body, not a literal.
                let before = src[..idx]
                    .trim_end()
                    .trim_end_matches(|c: char| c.is_alphanumeric() || c == '_' || c == ':')
                    .trim_end();
                if before.ends_with("->") {
                    continue;
                }
                let open = idx + "UsageEvent ".len();
                let Some(block) = braced_block(&src, &code, open) else {
                    panic!("{name}: unbalanced UsageEvent literal at byte {idx}");
                };
                let line = src[..idx].lines().count();
                out.push((format!("{name}:{line}"), block.to_string()));
            }
        }
        out
    }

    /// Every `.rs` file under `dir`, sorted. Recursive: `src/` is flat
    /// today, and a refactor that moved a handler into a subdirectory would
    /// otherwise take its emitter out of scope while a scan stayed green.
    fn crate_rs_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            let entries = std::fs::read_dir(dir).expect("the crate's own src/ must be readable");
            for path in entries.filter_map(|e| e.ok().map(|e| e.path())) {
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        let mut files = Vec::new();
        walk(dir, &mut files);
        files.sort();
        files
    }

    /// Every `occurred_at` this crate stamps goes through
    /// `UsageEvent::occurred_at_now`, so the whole emitter family writes one
    /// format (millisecond RFC 3339, AISIX-Cloud#1368). A hand-rolled
    /// `to_rfc3339_opts` at one site would put a second-precision stamp back
    /// on that surface, and nothing downstream rejects it: it still parses,
    /// it just ties with every other row of the same second.
    #[test]
    fn every_occurred_at_is_stamped_by_the_shared_helper() {
        const HELPER: &str = "occurred_at: aisix_obs::UsageEvent::occurred_at_now()";
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut stamped = 0usize;
        let mut hand_rolled = Vec::new();
        for path in crate_rs_files(&src_dir) {
            let src = std::fs::read_to_string(&path).expect("source must read");
            let code = code_mask(&src);
            for (idx, _) in src.match_indices("occurred_at:") {
                if !code[idx] {
                    continue;
                }
                if src[idx..].starts_with(HELPER) {
                    stamped += 1;
                } else {
                    let line = src[..idx].lines().count();
                    hand_rolled.push(format!("{}:{line}", path.display()));
                }
            }
        }
        // The crate's real count is twenty; a floor keeps the scan from
        // passing vacuously if it stops matching.
        assert!(
            stamped >= 20,
            "the occurred_at scan found only {stamped} stamps"
        );
        assert!(
            hand_rolled.is_empty(),
            "these sites set occurred_at without UsageEvent::occurred_at_now: {hand_rolled:?}",
        );
    }

    /// A byte mask over `src` marking the bytes that are Rust CODE —
    /// false inside string literals (raw ones included), char literals,
    /// line comments and nestable block comments.
    ///
    /// A real lexer pass rather than a per-line heuristic. The heuristic
    /// this replaces judged a match by whether its line prefix held a `//`
    /// or an odd number of quotes, which gets two things wrong that occur
    /// in ordinary code: a literal after a completed string on the same
    /// line (`let u = "https://x"; ... UsageEvent {`) reads as commented
    /// out, and an escaped quote miscounts the parity.
    fn code_mask(src: &str) -> Vec<bool> {
        #[derive(Clone, Copy)]
        enum St {
            Code,
            Str,
            Raw(usize),
            Char,
            Line,
            Block(usize),
        }
        let b = src.as_bytes();
        let mut mask = vec![false; b.len()];
        let mut st = St::Code;
        let mut i = 0;
        while i < b.len() {
            match st {
                St::Code => {
                    mask[i] = true;
                    match b[i] {
                        b'/' if b.get(i + 1) == Some(&b'/') => {
                            st = St::Line;
                            mask[i] = false;
                        }
                        b'/' if b.get(i + 1) == Some(&b'*') => {
                            st = St::Block(1);
                            mask[i] = false;
                            i += 2;
                            continue;
                        }
                        b'"' => st = St::Str,
                        // A char literal is `'x'` or `'\\n'`; anything
                        // else starting with a quote is a LIFETIME
                        // (`&'a str`), and treating one as a literal
                        // swallows every byte up to the next apostrophe.
                        b'\'' if b.get(i + 1) == Some(&b'\\') || b.get(i + 2) == Some(&b'\'') => {
                            st = St::Char
                        }
                        b'r' => {
                            // `r"…"` / `r#"…"#`, but not an identifier
                            // ending in `r`, and not a lifetime.
                            let prev_ident =
                                i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
                            let mut j = i + 1;
                            while b.get(j) == Some(&b'#') {
                                j += 1;
                            }
                            if !prev_ident && b.get(j) == Some(&b'"') {
                                st = St::Raw(j - i - 1);
                                i = j + 1;
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                St::Str => {
                    if b[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if b[i] == b'"' {
                        st = St::Code;
                    }
                }
                St::Raw(hashes) => {
                    if b[i] == b'"' && b[i + 1..].iter().take(hashes).all(|c| *c == b'#') {
                        st = St::Code;
                        i += hashes + 1;
                        continue;
                    }
                }
                St::Char => {
                    if b[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if b[i] == b'\'' {
                        st = St::Code;
                    }
                }
                St::Line => {
                    if b[i] == b'\n' {
                        st = St::Code;
                    }
                }
                St::Block(depth) => {
                    if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                        st = St::Block(depth + 1);
                        i += 2;
                        continue;
                    }
                    if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                        st = if depth == 1 {
                            St::Code
                        } else {
                            St::Block(depth - 1)
                        };
                        i += 2;
                        continue;
                    }
                }
            }
            i += 1;
        }
        mask
    }

    /// Whether an emitter block ASSIGNS `field`, rather than merely
    /// mentioning it.
    ///
    /// `block.contains(field)` would be satisfied by a comment, and by
    /// `guardrail_bypassed_reason: String::new()` — which is exactly the
    /// shape of a reverted fix, so the check would have been unfalsifiable
    /// in the one dimension it is here to guard.
    fn sets_field(block: &str, field: &str) -> bool {
        let Some(at) = block
            .find(&format!("{field}:"))
            .or_else(|| block.find(&format!("{field},")))
        else {
            return false;
        };
        let rest = &block[at + field.len()..];
        // Field-init shorthand (`guardrail_bypassed_reason,`) takes its
        // value from a binding, which cannot be an inline empty literal.
        let Some(rest) = rest.strip_prefix(':') else {
            return rest.starts_with(',');
        };
        // Values run to the end of their line, except the one that wraps
        // onto continuation lines — whose first line is a receiver, which
        // is non-empty and passes for the right reason.
        let value = rest
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .trim_end_matches(',')
            .trim();
        !matches!(
            value,
            "" | "\"\""
                | "String::new()"
                | "String::default()"
                | "Default::default()"
                | "Vec::new()"
                | "vec![]"
        )
    }

    /// The `{ … }` at `open`, skipping braces the mask says are not code.
    fn braced_block<'a>(src: &'a str, code: &[bool], open: usize) -> Option<&'a str> {
        let b = src.as_bytes();
        assert_eq!(b[open], b'{');
        let mut depth = 0usize;
        for i in open..b.len() {
            if !code[i] {
                continue;
            }
            match b[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(&src[open..=i]);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// The mask is load-bearing for the guard above, so it is pinned
    /// directly: every one of these would be a false positive or a false
    /// negative under the line-prefix heuristic it replaces.
    #[test]
    fn the_code_mask_excludes_strings_comments_and_raw_strings() {
        let at = |src: &str, needle: &str| {
            let m = code_mask(src);
            m[src.find(needle).expect("needle must appear")]
        };
        assert!(at("let x = 1; UsageEvent {}", "UsageEvent"));
        assert!(!at("let s = \"UsageEvent {\";", "UsageEvent"));
        assert!(!at("// UsageEvent {", "UsageEvent"));
        assert!(!at("/* a /* b */ UsageEvent */", "UsageEvent"));
        assert!(!at("let s = r#\"UsageEvent {\"#;", "UsageEvent"));
        // The two the heuristic got wrong: a completed string earlier on
        // the line, and an escaped quote inside one.
        assert!(at("let u = \"https://x\"; UsageEvent {}", "UsageEvent"));
        assert!(at("let e = \"a\\\"b\"; UsageEvent {}", "UsageEvent"));
        // A char literal must not open a string, and an identifier ending
        // in `r` must not open a raw string.
        assert!(at("let c = '\"'; UsageEvent {}", "UsageEvent"));
        assert!(at("let var = 1; UsageEvent {}", "UsageEvent"));
    }
}
