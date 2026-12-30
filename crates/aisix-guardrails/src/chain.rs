//! Compose multiple guardrails into one. First [`GuardrailVerdict::Block`]
//! short-circuits the chain; subsequent guardrails are not consulted.
//! The chain attributes each `Block` to the member that fired: it carries
//! the member's configured name in `GuardrailVerdict::Block::guardrail_name`
//! and prefixes the operator-facing `reason` with it (#519 B.4b), so both
//! the wire envelope and the ops logs say WHICH rule blocked.
//! Useful for building a single `Arc<dyn Guardrail>` to hand to the
//! proxy from a config-driven list.

use std::sync::Arc;
use std::time::Instant;

use aisix_core::AppliedGuardrail;
use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;

use aisix_core::models::{
    GuardrailEnforcedHit, GuardrailExecution, GuardrailInputMessages, GuardrailMetricsSink,
    GuardrailMonitorHit,
};

use crate::audit::GuardrailAuditLog;
use crate::{
    Guardrail, GuardrailVerdict, Redaction, ScanSegment, SegmentMark, SegmentsOutcome,
    StreamOutputPolicy, StreamWindowMember, WindowVouch,
};

/// One chain member: the runtime guardrail plus the operator-facing name
/// and `kind` of the row it was built from. The name is what `Block`
/// verdicts are attributed to; chains built without row context
/// ([`GuardrailChain::new`]) fall back to the impl's static
/// [`Guardrail::name`] for both.
#[derive(Clone)]
struct ChainMember {
    name: String,
    kind: String,
    guardrail: Arc<dyn Guardrail>,
    /// The row's `input_messages`. Lives on the member rather than the
    /// guardrail because it is common to all twelve kinds and none of them
    /// needs to know its own window — the chain narrows what it hands over.
    input_messages: GuardrailInputMessages,
}

impl ChainMember {
    /// Whether this member takes part in the given phase at all. The chain
    /// asks once, here, and skips a member that does not apply — no call
    /// and no execution record — so a single-hook row leaves no trace on
    /// the hook it is not attached to. `runs_on_*` is each kind's own
    /// statement of its hook point, the same one its checks gate on.
    fn applies(&self, input: bool) -> bool {
        if input {
            self.guardrail.runs_on_input()
        } else {
            self.guardrail.runs_on_output()
        }
    }

    /// Where a step runs this member ([`Guardrail::steps`]): the whole-text
    /// checks first, then the local segment checks, then the remote pass.
    fn pass(&self) -> u8 {
        if self.guardrail.moderates_segments() {
            2
        } else if self.guardrail.checks_local_segments() {
            1
        } else {
            0
        }
    }

    /// Whether what follows this member may have to read another text than it
    /// was given.
    fn may_rewrite(&self, input: bool) -> bool {
        self.guardrail.moderates_segments()
            || if input {
                self.guardrail.redacts_input()
            } else {
                self.guardrail.redacts_output()
            }
    }
}

#[derive(Clone)]
pub struct GuardrailChain {
    members: Vec<ChainMember>,
    headroom: Option<Arc<aisix_gateway::headroom::Policy>>,
    /// The `{kind, hook}` of each guardrail that materialised into this
    /// chain, captured at build time. Carried onto the telemetry
    /// `UsageEvent` so the dashboard can show which guardrails governed a
    /// request (#379). Empty for chains built via [`GuardrailChain::new`]
    /// (the in-memory test path); populated by the snapshot build points
    /// (`build_chain_from_snapshot` and `GuardrailIndex::resolve`).
    applied: Vec<AppliedGuardrail>,
    /// Per-execution telemetry receiver (AISIX-Cloud#1076). `None` (the
    /// default) records nothing; `LiveGuardrailIndex::resolve` attaches
    /// the metrics layer's sink so every fold below reports each member's
    /// phase/result/duration.
    sink: Option<Arc<dyn GuardrailMetricsSink>>,
    /// Per-REQUEST accumulator of enforcing hits (AISIX-Cloud#1330).
    /// `None` (the default) records nothing; `LiveGuardrailIndex::resolve`
    /// mints a fresh log on every resolve, and a chain is resolved once
    /// per request, so the log never spans two requests. Unlike `sink` —
    /// a process-global metrics receiver — this one is read back by the
    /// handler that emits the request's usage event.
    audit: Option<Arc<GuardrailAuditLog>>,
    /// See [`GuardrailChain::for_unread_content`].
    unread: bool,
}

/// How a check fold asks its members.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Asked {
    Plain,
    /// At a call site with no channel to write a mask back: what a mask is
    /// asked for is recorded as `mask_unsupported`.
    Unmaskable,
}

/// The message window each member reads, resolved once per fold.
///
/// `None` when no member narrows — the common case, and the one that must
/// stay allocation-free: `latest_turn_view` clones the request's messages.
fn latest_turn_view_if_needed(members: &[ChainMember], req: &ChatFormat) -> Option<ChatFormat> {
    members
        .iter()
        .any(|m| m.input_messages == GuardrailInputMessages::LatestTurn)
        .then(|| crate::latest_turn_view(req))
}

/// What `m` is allowed to read of `req`.
fn member_input<'a>(
    m: &ChainMember,
    req: &'a ChatFormat,
    narrowed: &'a Option<ChatFormat>,
) -> &'a ChatFormat {
    match m.input_messages {
        GuardrailInputMessages::All => req,
        // `narrowed` is `Some` whenever any member asks for it, so the
        // fallback is unreachable rather than a silent widening.
        GuardrailInputMessages::LatestTurn => narrowed.as_ref().unwrap_or(req),
    }
}

impl std::fmt::Debug for GuardrailChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuardrailChain")
            .field("guardrails", &self.member_names())
            .finish()
    }
}

impl GuardrailChain {
    pub fn new(guardrails: Vec<Arc<dyn Guardrail>>) -> Self {
        Self {
            members: guardrails
                .into_iter()
                .map(|g| ChainMember {
                    name: g.name().to_owned(),
                    kind: g.name().to_owned(),
                    guardrail: g,
                    input_messages: GuardrailInputMessages::All,
                })
                .collect(),
            applied: Vec::new(),
            headroom: None,
            sink: None,
            audit: None,
            unread: false,
        }
    }

    /// Build a chain that also carries each member's configured (row) name
    /// — used for `Block` attribution (#519 B.4b) — and the `{kind, hook}`
    /// of each member for applied-guardrail telemetry (#379). Used by the
    /// snapshot build points; `applied` is expected to line up 1:1 with
    /// `members` (each member's `kind` label is taken from it), but the
    /// chain's runtime behaviour does not depend on that — `applied` is
    /// telemetry-only.
    pub fn new_with_applied(
        members: Vec<(String, Arc<dyn Guardrail>, GuardrailInputMessages)>,
        applied: Vec<AppliedGuardrail>,
    ) -> Self {
        Self {
            members: members
                .into_iter()
                .enumerate()
                .map(|(i, (name, guardrail, input_messages))| ChainMember {
                    kind: applied
                        .get(i)
                        .map(|a| a.kind.clone())
                        .unwrap_or_else(|| guardrail.name().to_owned()),
                    name,
                    guardrail,
                    input_messages,
                })
                .collect(),
            applied,
            headroom: None,
            sink: None,
            audit: None,
            unread: false,
        }
    }

    pub(crate) fn with_headroom(
        mut self,
        policy: Option<Arc<aisix_gateway::headroom::Policy>>,
    ) -> Self {
        self.headroom = policy;
        self
    }

    pub fn headroom(&self) -> Option<&Arc<aisix_gateway::headroom::Policy>> {
        self.headroom.as_ref()
    }

    /// Test shorthand for a chain whose every member is left on
    /// `input_messages: all` — the default, and what the folds behave like
    /// when nothing narrows.
    #[cfg(test)]
    pub fn new_with_applied_all(
        members: Vec<(String, Arc<dyn Guardrail>)>,
        applied: Vec<AppliedGuardrail>,
    ) -> Self {
        Self::new_with_applied(
            members
                .into_iter()
                .map(|(name, g)| (name, g, GuardrailInputMessages::All))
                .collect(),
            applied,
        )
    }

    /// Attach a per-execution telemetry sink (AISIX-Cloud#1076). Called by
    /// `LiveGuardrailIndex::resolve` on every resolved chain; `None`
    /// disables recording (the default for test-built chains).
    pub fn with_metrics_sink(mut self, sink: Option<Arc<dyn GuardrailMetricsSink>>) -> Self {
        self.sink = sink;
        self
    }

    /// Attach the request's enforced-hit and score log
    /// (AISIX-Cloud#1330, #1467). Called by `LiveGuardrailIndex::resolve`
    /// with a freshly minted log; `None` (the default for test-built
    /// chains) records nothing.
    ///
    /// Members that report similarity scores are rebound to the log here.
    /// This is the only point that has both — the index's members are
    /// shared by every request and the log is minted per request — so a
    /// chain that skips it scores nothing, which is why the two are one
    /// call rather than two.
    pub fn with_audit_log(mut self, audit: Option<Arc<GuardrailAuditLog>>) -> Self {
        if let Some(log) = audit.as_ref() {
            for m in &mut self.members {
                if let Some(bound) = m.guardrail.bind_score_log(log) {
                    m.guardrail = bound;
                }
            }
        }
        self.audit = audit;
        self
    }

    /// This chain with no audit log, for masking a copy of the request that
    /// only an export reads: what a request's row says the guardrails did must
    /// not depend on which exporters are configured.
    pub fn without_audit(&self) -> Self {
        Self {
            audit: None,
            ..self.clone()
        }
    }

    /// This chain for a check of content the gateway could not read. Its
    /// members still decide, since a rule may block whatever the text, but a
    /// member that lets it pass has allowed nothing and is not recorded so.
    pub fn for_unread_content(&self) -> Self {
        Self {
            unread: true,
            ..self.clone()
        }
    }

    /// Whether an enforced member masks response text by asking a script or a
    /// service, which the chain's local [`Guardrail::redact_output_text`]
    /// does not reproduce.
    pub fn masks_output_remotely(&self) -> bool {
        self.members.iter().any(|m| {
            m.applies(false)
                && m.guardrail.moderates_segments()
                && m.guardrail.stream_output_policy().holds_back()
        })
    }

    /// The similarity scores recorded on this request so far
    /// (AISIX-Cloud#1467). Empty when no scoring guardrail ran or when the
    /// chain carries no log. Non-destructive — see
    /// [`GuardrailAuditLog::score_snapshot`].
    pub fn scores(&self) -> Vec<aisix_core::GuardrailScore> {
        self.audit
            .as_ref()
            .map(|a| a.score_snapshot())
            .unwrap_or_default()
    }

    /// The ENFORCE-mode hits recorded on this request so far: which
    /// configured guardrail masked or blocked, on which hook, with what
    /// per-detector counts. Empty when no guardrail enforced anything (the
    /// dominant case) or when the chain carries no audit log.
    ///
    /// Non-destructive — see [`GuardrailAuditLog::snapshot`].
    pub fn enforced_hits(&self) -> Vec<GuardrailEnforcedHit> {
        self.audit
            .as_ref()
            .map(|a| a.snapshot())
            .unwrap_or_default()
    }

    /// The request's fail-open bypass tag, or `None` when nothing was
    /// bypassed (the dominant case) or the chain carries no audit log.
    /// Non-destructive — see [`GuardrailAuditLog::bypass_reason`].
    pub fn bypass_reason(&self) -> Option<String> {
        self.audit.as_ref().and_then(|a| a.bypass_reason())
    }

    /// Record a bypass the PROXY performed on the chain's behalf, rather
    /// than one a member returned.
    ///
    /// Two caller shapes: a body the scanner cannot read, which the
    /// handler passes through when nothing attached both reads that side
    /// and refuses when it cannot evaluate (#1115); and a held-back stream
    /// that outgrew its cap under `on_buffer_exceeded: fail_open`, released
    /// without an output scan (`output_buffer_exceeded`). No member ran, so
    /// no member can report it, yet the content was screened by nothing —
    /// exactly what the field is read to rule out.
    ///
    /// Reported to BOTH receivers, and they answer different questions.
    /// The audit log keeps the first tag only — it feeds a single
    /// per-request field. The metrics sink counts every call, matching
    /// `aisix_guardrail_bypasses_total`'s per-event meaning on the
    /// execution-driven path, where a chain with three bypassed members
    /// already increments three times.
    ///
    /// No event is counted twice: a bypass recorded here had no execution
    /// to report, and `record_execution` reaches the counter through the
    /// sink's execution method instead. One REQUEST can still produce
    /// both, and legitimately — `audio.rs` records an undecodable
    /// transcript tail here and then scans the decodable remainder, whose
    /// members may themselves fail open. Those are two things that went
    /// unscreened, not one counted twice.
    ///
    /// Counting here rather than only auditing is what keeps
    /// `aisix_guardrail_bypasses_total` symmetric with
    /// `aisix_guardrail_blocks_total`, which already counts the
    /// pre-execution refusals. Without it the SAME unscannable body was
    /// counted when the chain refused and counted nowhere when it let the
    /// request through — the direction an operator is reading the counter
    /// to find.
    ///
    /// The tag is clamped once here so both receivers carry the identical
    /// value; [`GuardrailAuditLog::record_bypass`] clamps too, and the
    /// clamp is idempotent.
    ///
    /// A no-op for whichever receiver the chain does not carry.
    pub fn record_bypass(&self, reason: &str) {
        if self.audit.is_none() && self.sink.is_none() {
            return;
        }
        let tag = crate::bounded_failure_tag(reason);
        if let Some(audit) = self.audit.as_ref() {
            audit.record_bypass(&tag);
        }
        if let Some(sink) = self.sink.as_ref() {
            sink.record_guardrail_bypass(&tag);
        }
    }

    /// Record the proxy's pass-through of a REQUEST body it could not scan
    /// — but only when that pass-through is a bypass.
    ///
    /// The pass-through has two causes and only one of them is one. A chain
    /// where every member that reads the request is fail-open let an
    /// unscreened request through: that is a bypass. A chain where NO member
    /// reads the request never offered to screen it, so nothing was
    /// bypassed and the request left exactly as it would with no guardrail
    /// configured — tagging it would make the field fire on requests that
    /// were never going to be screened, which is the way to make a
    /// negative answer untrustworthy in the other direction.
    ///
    /// Both halves are read off the same member set the refusal gate uses
    /// (#1115), so the two cannot disagree about which chain refuses.
    pub fn record_unevaluable_input_bypass(&self, reason: &str) {
        if Guardrail::runs_on_input(self) && !Guardrail::refuses_unevaluable_input(self) {
            self.record_bypass(reason);
        }
    }

    /// Response-side counterpart of
    /// [`Self::record_unevaluable_input_bypass`].
    pub fn record_unevaluable_output_bypass(&self, reason: &str) {
        if Guardrail::runs_on_output(self) && !Guardrail::refuses_unevaluable_output(self) {
            self.record_bypass(reason);
        }
    }

    /// The request's audit log handle, for a caller that outlives the
    /// chain value: a streaming emitter running inside a `move` closure
    /// after the handler frame is gone, or a handler whose chain is
    /// erased to `Arc<dyn Guardrail>` (the trait carries no `enforced_hits`).
    /// Clone it at the same point `applied()` is snapshotted and read it
    /// with [`GuardrailAuditLog::snapshot`] when the usage event is built.
    ///
    /// `None` for a chain resolved with nothing attached — that request
    /// can never produce an enforced hit, so the absent log and an empty
    /// snapshot mean the same thing.
    pub fn audit_log(&self) -> Option<Arc<GuardrailAuditLog>> {
        self.audit.clone()
    }

    /// The observed input fold, asking the members `asked` says.
    async fn fold_input_observed(
        &self,
        req: &ChatFormat,
        asked: Asked,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let mut bypass: Option<String> = None;
        let mut hits: Vec<GuardrailMonitorHit> = Vec::new();
        let narrowed = latest_turn_view_if_needed(&self.members, req);
        for m in self.members.iter().filter(|m| m.applies(true)) {
            let started = Instant::now();
            let input = member_input(m, req, &narrowed);
            let (verdict, member_hits, unplaced) = if asked == Asked::Unmaskable {
                let outcome = m.guardrail.check_input_unmaskable(input).await;
                (outcome.verdict, outcome.monitor_hits, outcome.unplaced)
            } else {
                let (verdict, hits) = m.guardrail.check_input_observed(input).await;
                (verdict, hits, None)
            };
            record_execution(
                self.recorders(),
                m,
                "input",
                started,
                &verdict,
                false,
                &member_hits,
                None,
            );
            hits.extend(member_hits);
            if let Some(unplaced) = &unplaced {
                record_unplaced(self.recorders(), m, "input", started, unplaced);
            }
            if asked == Asked::Unmaskable && !verdict.is_block() && m.guardrail.redacts_input() {
                let text = input
                    .messages
                    .iter()
                    .map(crate::message_rule_text)
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                self.record_mask_unsupported(m, "input", || m.guardrail.redact_input_text(&text));
            }
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => {
                    return (
                        attribute_block(&m.name, reason, guardrail_name, unavailable),
                        hits,
                    )
                }
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        let verdict = match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        };
        (verdict, hits)
    }

    /// The observed output fold; `asked` as in
    /// [`Self::fold_input_observed`].
    async fn fold_output_observed(
        &self,
        resp: &ChatResponse,
        asked: Asked,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let mut bypass: Option<String> = None;
        let mut hits: Vec<GuardrailMonitorHit> = Vec::new();
        for m in self.members.iter().filter(|m| m.applies(false)) {
            let started = Instant::now();
            let (verdict, member_hits, unplaced) = if asked == Asked::Unmaskable {
                let outcome = m.guardrail.check_output_unmaskable(resp).await;
                (outcome.verdict, outcome.monitor_hits, outcome.unplaced)
            } else {
                let (verdict, hits) = m.guardrail.check_output_observed(resp).await;
                (verdict, hits, None)
            };
            record_execution(
                self.recorders(),
                m,
                "output",
                started,
                &verdict,
                false,
                &member_hits,
                None,
            );
            hits.extend(member_hits);
            if let Some(unplaced) = &unplaced {
                record_unplaced(self.recorders(), m, "output", started, unplaced);
            }
            if asked == Asked::Unmaskable && !verdict.is_block() && m.guardrail.redacts_output() {
                let text = resp.guardrail_output_text();
                self.record_mask_unsupported(m, "output", || m.guardrail.redact_output_text(&text));
            }
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => {
                    return (
                        attribute_block(&m.name, reason, guardrail_name, unavailable),
                        hits,
                    )
                }
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        let verdict = match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        };
        (verdict, hits)
    }

    /// Record what an enforcing mask member matched at a call site that
    /// forwards the content unmodified. Nothing was redacted, so this is
    /// an enforced hit of its own and never a `masked` one, and
    /// `redacted_entity_counts` stays untouched.
    fn record_mask_unsupported(
        &self,
        m: &ChainMember,
        phase: &'static str,
        redact: impl FnOnce() -> Option<Redaction>,
    ) {
        let Some(audit) = self.audit.as_deref() else {
            return;
        };
        let started = Instant::now();
        if let Some(r) = redact() {
            audit.record(
                &m.name,
                phase,
                ACTION_MASK_UNSUPPORTED,
                None,
                started.elapsed(),
                &r.counts,
            );
        }
    }

    /// Borrow both execution receivers for one fold.
    fn recorders(&self) -> Recorders<'_> {
        Recorders {
            sink: self.sink.as_deref(),
            audit: self.audit.as_deref(),
            unread: self.unread,
        }
    }

    /// The `{kind, hook}` set of guardrails that governed this request,
    /// in chain order. Empty when the chain was built without applied
    /// metadata (e.g. [`GuardrailChain::new`]).
    pub fn applied(&self) -> &[AppliedGuardrail] {
        &self.applied
    }

    /// The members' configured names, in evaluation order. The snapshot
    /// build points sort rows `created_at`-ascending (id-tiebreak) before
    /// building, so this order is deterministic and matches the dashboard
    /// listing (#519 B.4a).
    pub fn member_names(&self) -> Vec<&str> {
        self.members.iter().map(|m| m.name.as_str()).collect()
    }

    pub fn empty() -> Self {
        Self::new(Vec::new())
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }
}

/// Classify one member execution for the metrics sink (AISIX-Cloud#1076).
///
/// The result is the ENFORCED outcome: a monitor-mode member's downgraded
/// Block surfaces as `would_block` (via its hits), not `blocked`. `masked`
/// only arises on the segment pass — the sync per-field redactors are not
/// timed here. The `error_type` is the bounded per-kind failure tag a
/// `Bypass` carries (e.g. `lakera_timeout`) — and, since AISIX-Cloud#1365,
/// the same tag on a fail-CLOSED block, which is an availability failure
/// wearing a block's clothes.
///
/// `result` deliberately stays `blocked` for that case. It is a shipped
/// Prometheus label (AISIX-Cloud#1076) with operator alerting attached, and
/// splitting its value domain would silently stop an existing
/// `result="blocked"` alert from counting outages. Populating `error_type`
/// only widens an existing label instead, so `sum by (result)` is unchanged
/// while `error_type != "none"` separates the two. The audit event, which
/// is unreleased, does split them — see [`record_execution`].
fn classify_execution<'v>(
    verdict: &'v GuardrailVerdict,
    masked: bool,
    hits: &'v [GuardrailMonitorHit],
) -> (&'static str, Option<&'v str>) {
    match verdict {
        GuardrailVerdict::Block { unavailable, .. } => ("blocked", unavailable.as_deref()),
        GuardrailVerdict::Bypass { reason } => ("bypassed", Some(reason.as_str())),
        GuardrailVerdict::Allow => {
            if masked {
                ("masked", None)
            } else if hits.iter().any(|h| h.action == "would_block") {
                let error_type = hits
                    .iter()
                    .find(|h| h.action == "would_block" && !h.error_type.is_empty())
                    .map(|h| h.error_type.as_str());
                ("would_block", error_type)
            } else if hits.iter().any(|h| h.action == "would_mask") {
                ("would_mask", None)
            } else if hits.iter().any(|h| h.action == "would_mask_unsupported") {
                ("would_mask_unsupported", None)
            } else {
                ("allowed", None)
            }
        }
    }
}

/// `action` of the enforced hit a fail-closed buffer-cap refusal records
/// (#1029): the check never ran, so it is neither `blocked` nor
/// `blocked_unavailable`.
const ACTION_BLOCKED_BUFFER_EXCEEDED: &str = "blocked_buffer_exceeded";

/// `action` of the enforced hit an enforcing guardrail records for a mask
/// that cannot be applied, at a call site that has no channel to write it
/// back or on a text that cannot be rewritten: the content was forwarded
/// unmodified there.
const ACTION_MASK_UNSUPPORTED: &str = "mask_unsupported";

/// The two receivers a fold reports each member execution to: the
/// process-global metrics sink (AISIX-Cloud#1076) and the request's
/// enforced-hit log (AISIX-Cloud#1330). Either may be absent — a
/// test-built chain has neither — and they are gated independently, so a
/// deployment without the metrics layer still produces audit entries.
#[derive(Clone, Copy, Default)]
struct Recorders<'a> {
    sink: Option<&'a dyn GuardrailMetricsSink>,
    audit: Option<&'a GuardrailAuditLog>,
    unread: bool,
}

/// Report one member execution. `hits` are the MEMBER's own hits from
/// this call, not the fold's accumulator. `counts` are the member's
/// per-entity mask counts, and only the segment pass has any — the check
/// folds pass `None`.
///
/// [`GuardrailAuditLog::record`] takes only the two ENFORCED outcomes the
/// hit array exists to record: `masked` and `blocked`. `allowed` is not an
/// event, and the two `would_*` results belong to
/// `guardrail_monitor_hits` — routing them into that array would make an
/// enforcing hit indistinguishable from a staged one. They go to the log's
/// separate monitor-hit list, from this one point every fold passes.
///
/// `bypassed` is recorded too, but onto the log's separate `bypass` slot
/// rather than as a hit: it is what `guardrail_bypassed_reason` is built
/// from, and a bypass enforced nothing, so folding it into an array whose
/// whole meaning is "a policy acted here" would widen that field silently.
///
/// The two are told apart on the audit event (AISIX-Cloud#1365): a member
/// with `fail_open: false` whose upstream is
/// unreachable returns `Block`, not `Bypass`, and records
/// `blocked_unavailable` plus the bounded failure tag rather than
/// `blocked`. That matters because the naive read of `action = "blocked"`
/// is "this content violated policy X" — which, for a provider outage on a
/// fail-closed row, is a wrong answer rather than a missing one, and one a
/// compliance review would act on.
// Five of the eight describe one member execution (verdict, masked, hits,
// counts) plus where to report it; splitting them into a struct would put a
// name on a grouping that exists only here.
#[allow(clippy::too_many_arguments)]
fn record_execution(
    to: Recorders<'_>,
    member: &ChainMember,
    phase: &'static str,
    started: Instant,
    verdict: &GuardrailVerdict,
    masked: bool,
    hits: &[GuardrailMonitorHit],
    counts: Option<&std::collections::BTreeMap<String, u32>>,
) {
    if to.sink.is_none() && to.audit.is_none() {
        return;
    }
    let (result, error_type) = classify_execution(verdict, masked, hits);
    if to.unread && result == "allowed" {
        return;
    }
    let elapsed = started.elapsed();
    if let Some(sink) = to.sink {
        sink.record_guardrail_execution(&GuardrailExecution {
            guardrail_name: &member.name,
            kind: &member.kind,
            phase,
            result,
            error_type,
            elapsed,
        });
    }
    // A fail-open bypass is not an enforced hit — nothing was masked or
    // refused — but it IS the fact `guardrail_bypassed_reason` exists to
    // report, and every handler already threads this log to its usage
    // event. Recording it here is what makes the field reach the non-chat
    // routes: they read the log, not a hand-threaded out-param.
    if let (Some(audit), Some(tag)) = (to.audit, verdict.bypass_reason()) {
        audit.record_bypass(tag);
    }
    if let Some(audit) = to.audit {
        audit.record_monitor_hits(hits);
    }
    if let (Some(audit), "blocked" | "masked") = (to.audit, result) {
        // A `blocked` member reports no counts: the block short-circuits
        // before any span is rewritten, and the reason stays off the event
        // (#153 no-leak). Counts ride an APPLIED mask only — the same
        // invariant `redacted_entity_counts` upholds in `fold_segments`,
        // so the two attributions on one event cannot disagree.
        let empty = std::collections::BTreeMap::new();
        let counts = match (result, counts) {
            ("masked", Some(counts)) => counts,
            _ => &empty,
        };
        // A tagged block is an outage, not a policy decision. Splitting it
        // into its own action — rather than leaving it to a reader who
        // remembers to also check `error_type` — is what makes the naive
        // query `action = 'blocked'` correct by construction
        // (AISIX-Cloud#1365).
        let action = match (result, error_type) {
            ("blocked", Some(_)) => "blocked_unavailable",
            _ => result,
        };
        audit.record(&member.name, phase, action, error_type, elapsed, counts);
    }
    // A member that could not check one text still masks the others.
    if let (Some(audit), "bypassed", true, Some(counts)) = (to.audit, result, masked, counts) {
        audit.record(&member.name, phase, "masked", None, elapsed, counts);
    }
}

/// What the sync mask rules of `guardrail` match in the segments that are
/// forwarded as they are ([`SegmentRole::Unwritable`]), each distinct one
/// once, since a stream restates its tool calls; `None` when nothing.
pub(crate) fn unwritable_mask_counts(
    guardrail: &dyn Guardrail,
    segments: &[ScanSegment],
    input: bool,
) -> Option<std::collections::BTreeMap<String, u32>> {
    let redacts = if input {
        guardrail.redacts_input()
    } else {
        guardrail.redacts_output()
    };
    if !redacts {
        return None;
    }
    let mut counts = std::collections::BTreeMap::new();
    let mut seen = std::collections::HashSet::new();
    for seg in segments {
        if seg.role != crate::SegmentRole::Unwritable || !seen.insert(seg.text.as_str()) {
            continue;
        }
        let r = if input {
            guardrail.redact_input_text(&seg.text)
        } else {
            guardrail.redact_output_text(&seg.text)
        };
        if let Some(r) = r {
            Redaction::merge_counts(&mut counts, &r.counts);
        }
    }
    (!counts.is_empty()).then_some(counts)
}

/// Record the part of a member's mask that was not applied: an enforced hit
/// of its own, beside the `masked` one of the part that was.
fn record_unplaced(
    to: Recorders<'_>,
    member: &ChainMember,
    phase: &'static str,
    started: Instant,
    counts: &std::collections::BTreeMap<String, u32>,
) {
    tracing::warn!(
        guardrail_name = %member.name,
        guardrail_hook = phase,
        ?counts,
        "guardrail asked for a mask that cannot be placed; releasing that text as it was",
    );
    if let Some(audit) = to.audit {
        audit.record(
            &member.name,
            phase,
            ACTION_MASK_UNSUPPORTED,
            None,
            started.elapsed(),
            counts,
        );
    }
}

/// Attribute a member's `Block` verdict to its configured name: fill
/// `guardrail_name` and prefix the ops-log `reason`. A verdict that is
/// already attributed (a nested chain) passes through untouched so the
/// innermost — most specific — name wins and the reason isn't
/// double-prefixed.
fn attribute_block(
    member_name: &str,
    reason: String,
    guardrail_name: Option<String>,
    // Carried through untouched: whether the block was a content decision
    // or a fail-closed availability failure is the member's fact, not the
    // chain's, and re-attributing the name must not lose it
    // (AISIX-Cloud#1365).
    unavailable: Option<String>,
) -> GuardrailVerdict {
    match guardrail_name {
        Some(_) => GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        },
        None => GuardrailVerdict::Block {
            reason: format!("guardrail '{member_name}': {reason}"),
            guardrail_name: Some(member_name.to_owned()),
            unavailable,
        },
    }
}

#[async_trait]
impl Guardrail for GuardrailChain {
    fn name(&self) -> &'static str {
        "chain"
    }

    fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// The strictest streamed-output policy across the chain's
    /// **output-hook** members. Only guardrails that actually inspect the
    /// output influence hold-back; an input-only member must not force the
    /// response to buffer (#466). A `BufferFull` member holds the whole
    /// stream back for the full chain's `check_output`; a chain of `Window`
    /// members releases it window by window ([`Self::stream_window_members`]).
    fn stream_output_policy(&self) -> StreamOutputPolicy {
        self.members
            .iter()
            .filter(|m| m.guardrail.runs_on_output())
            .map(|m| m.guardrail.stream_output_policy())
            .fold(
                StreamOutputPolicy::EndOfStreamCheck,
                StreamOutputPolicy::stricter,
            )
    }

    /// Each output member on its own window; a member that holds nothing
    /// (monitor mode) observes on its own window, or on the window the
    /// members fold to when it has none. Each is
    /// handed out as a chain of that member alone, so its checks record and
    /// attribute as this chain's do.
    fn stream_window_members(&self) -> Vec<StreamWindowMember> {
        let StreamOutputPolicy::Window {
            size_chars,
            overlap_chars,
            ..
        } = self.stream_output_policy()
        else {
            return Vec::new();
        };
        self.members
            .iter()
            .filter(|m| m.applies(false))
            .map(|m| {
                let (size_chars, overlap_chars, vouch) = match m.guardrail.stream_output_policy() {
                    StreamOutputPolicy::Window {
                        size_chars,
                        overlap_chars,
                        hold_tail,
                        ..
                    } => (
                        size_chars,
                        overlap_chars,
                        if hold_tail {
                            WindowVouch::ReleasePoint
                        } else if m.guardrail.rewrites_stream_window() {
                            WindowVouch::Rewrites
                        } else {
                            WindowVouch::Scanned
                        },
                    ),
                    _ => {
                        let (size_chars, overlap_chars) = m
                            .guardrail
                            .stream_observe_window()
                            .unwrap_or((size_chars, overlap_chars));
                        (size_chars, overlap_chars, WindowVouch::Observes)
                    }
                };
                StreamWindowMember {
                    guardrail: Arc::new(GuardrailChain {
                        members: vec![m.clone()],
                        headroom: None,
                        applied: Vec::new(),
                        sink: self.sink.clone(),
                        audit: self.audit.clone(),
                        unread: self.unread,
                    }),
                    size_chars,
                    overlap_chars,
                    vouch,
                }
            })
            .collect()
    }

    fn judges_whole_text(&self, input: bool) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.judges_whole_text(input))
    }

    fn steps(&self, input: bool) -> Vec<Arc<dyn Guardrail>> {
        let mut steps: Vec<Vec<ChainMember>> = Vec::new();
        let mut last: Option<&ChainMember> = None;
        for m in self.members.iter().filter(|m| m.applies(input)) {
            match (last, steps.last_mut()) {
                (Some(before), Some(step))
                    if !before.may_rewrite(input) && before.pass() <= m.pass() =>
                {
                    step.push(m.clone())
                }
                _ => steps.push(vec![m.clone()]),
            }
            last = Some(m);
        }
        if steps.len() < 2 {
            return Vec::new();
        }
        steps
            .into_iter()
            .map(|members| {
                Arc::new(GuardrailChain {
                    members,
                    headroom: None,
                    applied: Vec::new(),
                    sink: self.sink.clone(),
                    audit: self.audit.clone(),
                    unread: self.unread,
                }) as Arc<dyn Guardrail>
            })
            .collect()
    }

    /// The earliest release point among the output members.
    fn stream_release_point(&self, text: &str, upto: usize) -> usize {
        self.members
            .iter()
            .filter(|m| m.guardrail.runs_on_output())
            .map(|m| m.guardrail.stream_release_point(text, upto))
            .fold(upto, usize::min)
    }

    fn runs_on_output(&self) -> bool {
        self.members.iter().any(|m| m.guardrail.runs_on_output())
    }

    fn record_output_bypass(&self, reason: &str) {
        self.record_bypass(reason);
    }

    /// The member whose cap is the one [`Self::stream_output_policy`]
    /// folded to: the smallest `max_buffer_bytes` among output members of
    /// the chain policy's own rank (a `window` member does not set a chain
    /// that has a `buffer_full` member), the first in chain order on a tie —
    /// the row an operator raises, not the chain.
    fn output_buffer_owner(&self) -> Option<&str> {
        let chain_policy = std::mem::discriminant(&self.stream_output_policy());
        let mut owner: Option<(&str, usize)> = None;
        for m in self.members.iter().filter(|m| m.guardrail.runs_on_output()) {
            let policy = m.guardrail.stream_output_policy();
            if std::mem::discriminant(&policy) != chain_policy {
                continue;
            }
            if let Some((max_buffer_bytes, _)) = policy.hold_cap() {
                if owner.is_none_or(|(_, cap)| max_buffer_bytes < cap) {
                    owner = Some((&m.name, max_buffer_bytes));
                }
            }
        }
        owner.map(|(name, _)| name)
    }

    /// Audits the refusal against [`Self::output_buffer_owner`].
    fn record_output_buffer_exceeded(&self) {
        let Some(audit) = self.audit.as_deref() else {
            return;
        };
        if let Some(name) = self.output_buffer_owner() {
            audit.record(
                name,
                "output",
                ACTION_BLOCKED_BUFFER_EXCEEDED,
                None,
                std::time::Duration::ZERO,
                &std::collections::BTreeMap::new(),
            );
        }
    }

    /// `true` when at least one member inspects the request. An empty
    /// chain — and a chain whose every member is attached on the output
    /// hook alone — reports `false`, so a caller can tell "guardrails are
    /// attached" apart from "a guardrail will read this request".
    fn runs_on_input(&self) -> bool {
        self.members.iter().any(|m| m.guardrail.runs_on_input())
    }

    fn fails_closed_on_input(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.fails_closed_on_input())
    }

    fn fails_closed_on_output(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.fails_closed_on_output())
    }

    /// The strictest member decides — but both halves must hold on the
    /// SAME member. A chain of [output-only fail-closed, input-only
    /// fail-open] reads the request and contains a fail-closed row, yet
    /// no single member both reads the request AND refuses when it
    /// cannot, so nothing there justifies refusing one. Folding the two
    /// predicates separately would get that case wrong.
    fn refuses_unevaluable_input(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.refuses_unevaluable_input())
    }

    fn refuses_unevaluable_output(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.refuses_unevaluable_output())
    }

    /// A nested chain binds its own members and answers `Some` only when
    /// one of them took the bind — so an outer chain replaces this member
    /// exactly when doing so changes anything.
    fn bind_score_log(&self, log: &Arc<GuardrailAuditLog>) -> Option<Arc<dyn Guardrail>> {
        let mut bound = self.clone();
        let mut any = false;
        for m in &mut bound.members {
            if let Some(g) = m.guardrail.bind_score_log(log) {
                m.guardrail = g;
                any = true;
            }
        }
        any.then(|| Arc::new(bound) as Arc<dyn Guardrail>)
    }

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        let mut bypass: Option<String> = None;
        let narrowed = latest_turn_view_if_needed(&self.members, req);
        for m in self.members.iter().filter(|m| m.applies(true)) {
            let started = Instant::now();
            let verdict = m
                .guardrail
                .check_input(member_input(m, req, &narrowed))
                .await;
            record_execution(
                self.recorders(),
                m,
                "input",
                started,
                &verdict,
                false,
                &[],
                None,
            );
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => return attribute_block(&m.name, reason, guardrail_name, unavailable),
                GuardrailVerdict::Bypass { reason } => {
                    // First bypass sticks; downstream guardrails still
                    // get to inspect the request (they may Block).
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        }
    }

    async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
        let mut bypass: Option<String> = None;
        for m in self.members.iter().filter(|m| m.applies(false)) {
            let started = Instant::now();
            let verdict = m.guardrail.check_output(resp).await;
            record_execution(
                self.recorders(),
                m,
                "output",
                started,
                &verdict,
                false,
                &[],
                None,
            );
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => return attribute_block(&m.name, reason, guardrail_name, unavailable),
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        }
    }

    // Observed folds (AISIX-Cloud#562): same short-circuit semantics as the
    // plain folds, but every member's monitor-mode observations are
    // collected — including the ones made before an enforcing member
    // blocks, so a monitored rule's hit isn't erased by a peer's Block.
    async fn check_input_observed(
        &self,
        req: &ChatFormat,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        self.fold_input_observed(req, Asked::Plain).await
    }

    async fn check_output_observed(
        &self,
        resp: &ChatResponse,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        self.fold_output_observed(resp, Asked::Plain).await
    }

    async fn check_input_unmaskable(&self, req: &ChatFormat) -> SegmentsOutcome {
        let (verdict, monitor_hits) = self.fold_input_observed(req, Asked::Unmaskable).await;
        SegmentsOutcome {
            monitor_hits,
            ..SegmentsOutcome::from_verdict(verdict)
        }
    }

    async fn check_output_unmaskable(&self, resp: &ChatResponse) -> SegmentsOutcome {
        let (verdict, monitor_hits) = self.fold_output_observed(resp, Asked::Unmaskable).await;
        SegmentsOutcome {
            monitor_hits,
            ..SegmentsOutcome::from_verdict(verdict)
        }
    }

    async fn check_input_non_segment_observed(
        &self,
        req: &ChatFormat,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let mut bypass: Option<String> = None;
        let mut hits: Vec<GuardrailMonitorHit> = Vec::new();
        let narrowed = latest_turn_view_if_needed(&self.members, req);
        for m in self.members.iter().filter(|m| m.applies(true)) {
            let started = Instant::now();
            let (verdict, member_hits) = m
                .guardrail
                .check_input_non_segment_observed(member_input(m, req, &narrowed))
                .await;
            // A segment-moderating member answers via the segment pass —
            // this call is an instant Allow, not an execution; recording
            // it would pollute the member's series with zero-length
            // "allowed" samples.
            if !m.guardrail.judged_by_segments() {
                record_execution(
                    self.recorders(),
                    m,
                    "input",
                    started,
                    &verdict,
                    false,
                    &member_hits,
                    None,
                );
            }
            hits.extend(member_hits);
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => {
                    return (
                        attribute_block(&m.name, reason, guardrail_name, unavailable),
                        hits,
                    )
                }
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        let verdict = match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        };
        (verdict, hits)
    }

    async fn check_output_non_segment_observed(
        &self,
        resp: &ChatResponse,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let mut bypass: Option<String> = None;
        let mut hits: Vec<GuardrailMonitorHit> = Vec::new();
        for m in self.members.iter().filter(|m| m.applies(false)) {
            let started = Instant::now();
            let (verdict, member_hits) = m.guardrail.check_output_non_segment_observed(resp).await;
            if !m.guardrail.judged_by_segments() {
                record_execution(
                    self.recorders(),
                    m,
                    "output",
                    started,
                    &verdict,
                    false,
                    &member_hits,
                    None,
                );
            }
            hits.extend(member_hits);
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => {
                    return (
                        attribute_block(&m.name, reason, guardrail_name, unavailable),
                        hits,
                    )
                }
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        let verdict = match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        };
        (verdict, hits)
    }

    fn refuses_output_without_text(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.refuses_output_without_text())
    }

    fn moderates_segments(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.moderates_segments())
    }

    fn checks_local_segments(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.checks_local_segments())
    }

    /// Fold over the local-segment members. Mirrors the check folds: the
    /// first Block short-circuits with attribution, the first Bypass
    /// sticks, and every member's monitor observations are kept. A
    /// `latest_turn` member is offered only the in-window input segments.
    fn check_local_segments(
        &self,
        segments: &[ScanSegment],
        input: bool,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        self.check_local_segments_besides(segments, &[], input)
    }

    /// Each member leaves out its own, so what is recorded is what is returned.
    fn check_local_segments_besides(
        &self,
        segments: &[ScanSegment],
        counted: &[ScanSegment],
        input: bool,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let phase = if input { "input" } else { "output" };
        let mut bypass: Option<String> = None;
        let mut hits: Vec<GuardrailMonitorHit> = Vec::new();
        let mut in_window: Option<Vec<ScanSegment>> = None;
        for m in &self.members {
            if !m.guardrail.checks_local_segments() || !m.applies(input) {
                continue;
            }
            let view: &[ScanSegment] =
                if input && m.input_messages == GuardrailInputMessages::LatestTurn {
                    in_window.get_or_insert_with(|| {
                        segments
                            .iter()
                            .filter(|s| s.in_latest_turn)
                            .cloned()
                            .collect()
                    })
                } else {
                    segments
                };
            let started = Instant::now();
            let (verdict, member_hits) =
                (m.guardrail).check_local_segments_besides(view, counted, input);
            if !verdict.is_block() {
                if let Some(counts) = unwritable_mask_counts(m.guardrail.as_ref(), view, input) {
                    record_unplaced(self.recorders(), m, phase, started, &counts);
                }
            }
            record_execution(
                self.recorders(),
                m,
                phase,
                started,
                &verdict,
                false,
                &member_hits,
                None,
            );
            hits.extend(member_hits);
            match verdict {
                GuardrailVerdict::Allow => {}
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => {
                    return (
                        attribute_block(&m.name, reason, guardrail_name, unavailable),
                        hits,
                    )
                }
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        let verdict = match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        };
        (verdict, hits)
    }

    /// Fold over segment-moderating members only. A Block short-circuits
    /// (attributed like the check folds); masked texts COMPOSE — each
    /// member moderates the previous member's masked output, mirroring
    /// `fold_redactions`; the first Bypass reason sticks. Counts merge.
    async fn moderate_input_segments(&self, texts: &[String]) -> SegmentsOutcome {
        fold_segments(
            &self.members,
            self.recorders(),
            texts,
            true,
            None,
            SegmentPass::Plain,
        )
        .await
    }

    async fn moderate_input_segments_for_model(
        &self,
        texts: &[String],
        model: Option<&str>,
    ) -> SegmentsOutcome {
        fold_segments(
            &self.members,
            self.recorders(),
            texts,
            true,
            model,
            SegmentPass::Plain,
        )
        .await
    }

    async fn moderate_marked_segments(
        &self,
        texts: &[String],
        marks: &[SegmentMark],
        input: bool,
        model: Option<&str>,
    ) -> SegmentsOutcome {
        fold_segments(
            &self.members,
            self.recorders(),
            texts,
            input,
            model,
            SegmentPass::Marked(marks),
        )
        .await
    }

    async fn moderate_joined_segments(
        &self,
        texts: &[String],
        marks: &[SegmentMark],
        input: bool,
        model: Option<&str>,
    ) -> SegmentsOutcome {
        fold_segments(
            &self.members,
            self.recorders(),
            texts,
            input,
            model,
            SegmentPass::Joined(marks),
        )
        .await
    }

    async fn moderate_output_segments(&self, texts: &[String]) -> SegmentsOutcome {
        fold_segments(
            &self.members,
            self.recorders(),
            texts,
            false,
            None,
            SegmentPass::Plain,
        )
        .await
    }

    async fn moderate_output_window(&self, texts: &[String], stream_id: &str) -> SegmentsOutcome {
        fold_segments(
            &self.members,
            self.recorders(),
            texts,
            false,
            None,
            SegmentPass::Window(stream_id),
        )
        .await
    }

    fn rewrites_stream_window(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.applies(false) && m.guardrail.rewrites_stream_window())
    }

    /// The check fold minus segment-moderating members — the pass those
    /// members are consulted through is `moderate_*_segments`, run by the
    /// same call sites. Recurses via the member's own
    /// `check_input_non_segment` so a nested chain filters its own members
    /// rather than being skipped wholesale.
    async fn check_input_non_segment(&self, req: &ChatFormat) -> GuardrailVerdict {
        let mut bypass: Option<String> = None;
        let narrowed = latest_turn_view_if_needed(&self.members, req);
        for m in self.members.iter().filter(|m| m.applies(true)) {
            let started = Instant::now();
            let verdict = m
                .guardrail
                .check_input_non_segment(member_input(m, req, &narrowed))
                .await;
            if !m.guardrail.judged_by_segments() {
                record_execution(
                    self.recorders(),
                    m,
                    "input",
                    started,
                    &verdict,
                    false,
                    &[],
                    None,
                );
            }
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => return attribute_block(&m.name, reason, guardrail_name, unavailable),
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        }
    }

    async fn check_output_non_segment(&self, resp: &ChatResponse) -> GuardrailVerdict {
        let mut bypass: Option<String> = None;
        for m in self.members.iter().filter(|m| m.applies(false)) {
            let started = Instant::now();
            let verdict = m.guardrail.check_output_non_segment(resp).await;
            if !m.guardrail.judged_by_segments() {
                record_execution(
                    self.recorders(),
                    m,
                    "output",
                    started,
                    &verdict,
                    false,
                    &[],
                    None,
                );
            }
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => return attribute_block(&m.name, reason, guardrail_name, unavailable),
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        }
    }

    fn redacts_input(&self) -> bool {
        self.members.iter().any(|m| m.guardrail.redacts_input())
    }

    fn redacts_output(&self) -> bool {
        self.members.iter().any(|m| m.guardrail.redacts_output())
    }

    /// Members apply in chain order, each rewriting the previous member's
    /// output, so stacked redacting guardrails compose. Counts merge across
    /// members.
    fn redact_input_text(&self, text: &str) -> Option<Redaction> {
        self.redact_input_text_in_turn(text, true)
    }

    fn redact_input_text_in_turn(&self, text: &str, in_latest_turn: bool) -> Option<Redaction> {
        fold_redactions(
            text,
            self.members.iter().filter(|m| {
                m.guardrail.redacts_input()
                    && (in_latest_turn || m.input_messages == GuardrailInputMessages::All)
            }),
            true,
            self.audit.as_deref(),
        )
    }

    fn redact_output_text(&self, text: &str) -> Option<Redaction> {
        fold_redactions(
            text,
            self.members.iter().filter(|m| m.guardrail.redacts_output()),
            false,
            self.audit.as_deref(),
        )
    }

    /// The text was masked, and its hits recorded, where it first appeared.
    fn redact_output_echo(&self, text: &str) -> Option<Redaction> {
        fold_redactions(
            text,
            self.members.iter().filter(|m| m.guardrail.redacts_output()),
            false,
            None,
        )
    }
}

/// Which of the segment hooks [`fold_segments`] asks its members through.
#[derive(Clone, Copy)]
enum SegmentPass<'a> {
    /// [`Guardrail::moderate_input_segments_for_model`] /
    /// [`Guardrail::moderate_output_segments`].
    Plain,
    /// [`Guardrail::moderate_marked_segments`].
    Marked(&'a [SegmentMark]),
    /// [`Guardrail::moderate_joined_segments`].
    Joined(&'a [SegmentMark]),
    /// [`Guardrail::moderate_output_window`].
    Window(&'a str),
}

/// Fold the texts through each segment-moderating member. Mirrors the
/// check folds (first Block short-circuits with attribution, first Bypass
/// reason sticks) plus mask composition: each member moderates the
/// previous member's masked output. Counts merge across members.
///
/// The marks of `pass` say what can be done with each of `texts`
/// ([`Guardrail::moderate_marked_segments`]), and on the input side which of
/// them sit inside the latest-turn window; a member configured
/// `input_messages: latest_turn` is offered only those slots and its masked
/// reply is spliced back onto the positions it was given, so the slots it
/// never saw keep the caller's text verbatim. Without marks every slot is
/// writable and offered to everyone.
async fn fold_segments(
    members: &[ChainMember],
    to: Recorders<'_>,
    texts: &[String],
    input: bool,
    model: Option<&str>,
    pass: SegmentPass<'_>,
) -> SegmentsOutcome {
    let marks = match pass {
        SegmentPass::Marked(marks) | SegmentPass::Joined(marks) => Some(marks),
        SegmentPass::Plain | SegmentPass::Window(_) => None,
    };
    let phase = if input { "input" } else { "output" };
    let mut masked: Option<Vec<String>> = None;
    let mut counts = std::collections::BTreeMap::new();
    let mut bypass: Option<String> = None;
    let mut monitor_hits: Vec<GuardrailMonitorHit> = Vec::new();
    for m in members {
        if !m.guardrail.moderates_segments() || !m.applies(input) {
            continue;
        }
        let full: &[String] = masked.as_deref().unwrap_or(texts);
        // Slots this member may read, as indices into `full`. `None` = all
        // of them. A mark missing for a slot counts as in-window: the
        // walker and the collector enumerate the same body, so a short
        // mark vector is a bug, and erring toward scanning MORE keeps a
        // block rule firing rather than silently going quiet.
        let window: Option<Vec<usize>> = match (m.input_messages, marks) {
            (GuardrailInputMessages::LatestTurn, Some(marks)) if input => {
                let idx: Vec<usize> = (0..full.len())
                    .filter(|i| marks.get(*i).is_none_or(|m| m.in_latest_turn))
                    .collect();
                (idx.len() != full.len()).then_some(idx)
            }
            _ => None,
        };
        let narrowed: Option<Vec<String>> = window
            .as_ref()
            .map(|idx| idx.iter().map(|&i| full[i].clone()).collect());
        let src: &[String] = narrowed.as_deref().unwrap_or(full);
        let started = Instant::now();
        let mut outcome = if let Some(marks) = marks {
            let narrowed: Option<Vec<SegmentMark>> = window
                .as_ref()
                .map(|idx| idx.iter().filter_map(|&i| marks.get(i).copied()).collect());
            let marks = narrowed.as_deref().unwrap_or(marks);
            if let SegmentPass::Joined(_) = pass {
                m.guardrail
                    .moderate_joined_segments(src, marks, input, model)
                    .await
            } else {
                m.guardrail
                    .moderate_marked_segments(src, marks, input, model)
                    .await
            }
        } else if let SegmentPass::Window(id) = pass {
            settle_window(m.guardrail.moderate_output_window(src, id).await, src)
        } else if input {
            m.guardrail
                .moderate_input_segments_for_model(src, model)
                .await
        } else {
            m.guardrail.moderate_output_segments(src).await
        };
        if outcome.masked.as_deref() == Some(src) {
            // Nothing was masked, whatever the member says.
            outcome.masked = None;
            outcome.counts.clear();
        }
        // Report the mask the fold will ACCEPT, not the one the member
        // returned: a drifted-length mask is refused below and the
        // originals are kept, so recording it as applied would put
        // `action: "masked"` on a request where nothing was rewritten.
        let accepted_mask = outcome
            .masked
            .as_ref()
            .is_some_and(|new| new.len() == src.len());
        record_execution(
            to,
            m,
            phase,
            started,
            &outcome.verdict,
            accepted_mask,
            &outcome.monitor_hits,
            Some(&outcome.counts),
        );
        if let Some(unplaced) = &outcome.unplaced {
            record_unplaced(to, m, phase, started, unplaced);
        }
        monitor_hits.append(&mut outcome.monitor_hits);
        match outcome.verdict {
            GuardrailVerdict::Allow => {}
            GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } => {
                return SegmentsOutcome {
                    verdict: attribute_block(&m.name, reason, guardrail_name, unavailable),
                    masked: None,
                    counts: std::collections::BTreeMap::new(),
                    slot_counts: Vec::new(),
                    unplaced: None,
                    monitor_hits,
                }
            }
            GuardrailVerdict::Bypass { reason } => {
                if bypass.is_none() {
                    bypass = Some(reason);
                }
            }
        }
        if let Some(new_masked) = outcome.masked {
            // Implementations uphold alignment with THEIR input; refuse a
            // drifted length here so a broken member can't desync slots.
            // Counts merge ONLY with an accepted mask — they describe
            // APPLIED anonymization (`redacted_entity_counts`), so a
            // refused mask must not inflate them.
            if new_masked.len() == src.len() {
                masked = Some(match window {
                    // Splice the member's window back into the full slot
                    // list; everything outside it keeps the text the
                    // previous member left.
                    Some(idx) => {
                        let mut spliced = full.to_vec();
                        for (k, &i) in idx.iter().enumerate() {
                            spliced[i] = new_masked[k].clone();
                        }
                        spliced
                    }
                    None => new_masked,
                });
                Redaction::merge_counts(&mut counts, &outcome.counts);
            } else {
                tracing::warn!(
                    guardrail_name = %m.name,
                    expected = src.len(),
                    got = new_masked.len(),
                    "segment moderation returned misaligned mask; keeping originals",
                );
            }
        }
    }
    SegmentsOutcome {
        verdict: match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        },
        masked,
        counts,
        slot_counts: Vec::new(),
        unplaced: None,
        monitor_hits,
    }
}

/// `outcome` of one window of a streamed response, `texts`, as the relay can
/// apply it ([`SegmentsOutcome::release_unaligned`]). A mask with a slot count
/// other than the texts' says nothing about them: the check did not work, and
/// the window is refused. No kind hands one on: `custom` turns it into a failure
/// of its own, under its fail policy, and the others answer text by text.
pub(crate) fn settle_window(outcome: SegmentsOutcome, texts: &[String]) -> SegmentsOutcome {
    let drifted = outcome
        .masked
        .as_ref()
        .is_some_and(|m| m.len() != texts.len());
    if drifted && !outcome.verdict.is_block() {
        tracing::warn!("streamed-output mask has another number of texts than were sent; blocking");
        return SegmentsOutcome {
            monitor_hits: outcome.monitor_hits,
            ..SegmentsOutcome::from_verdict(GuardrailVerdict::block(
                "mask cannot be written back (slot count)",
            ))
        };
    }
    outcome.release_unaligned(texts)
}

/// Fold `text` through each member's redactor, merging counts. `None`
/// when no member changed anything.
fn fold_redactions<'a>(
    text: &str,
    members: impl Iterator<Item = &'a ChainMember>,
    input: bool,
    audit: Option<&GuardrailAuditLog>,
) -> Option<Redaction> {
    let phase = if input { "input" } else { "output" };
    let mut current: Option<Redaction> = None;
    for m in members {
        let g = &m.guardrail;
        let src = current.as_ref().map_or(text, |r| r.text.as_str());
        let started = Instant::now();
        let next = if input {
            g.redact_input_text(src)
        } else {
            g.redact_output_text(src)
        };
        // The sync per-field redactors bypass `record_execution` entirely
        // (they are not verdicts), so this is the ONLY place an in-process
        // mask can be attributed to the row that applied it — the
        // `kind: "pii"` MCP path the audit chain exists for. Recorded only
        // when this member actually rewrote something.
        if let (Some(audit), Some(r)) = (audit, next.as_ref()) {
            audit.record(
                &m.name,
                phase,
                "masked",
                /* error_type */ None,
                started.elapsed(),
                &r.counts,
            );
        }
        if let Some(r) = next {
            current = Some(match current.take() {
                None => r,
                Some(mut acc) => {
                    acc.text = r.text;
                    Redaction::merge_counts(&mut acc.counts, &r.counts);
                    acc
                }
            });
        }
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KeywordBlocklist, KeywordRule};
    use aisix_gateway::{ChatMessage, FinishReason, Role, UsageStats};

    /// A window's text with a rewrite that does not align goes out as it was
    /// beside one that does; another number of texts is no answer at all.
    #[test]
    fn a_window_mask_is_settled_text_by_text() {
        let texts = ["ask jane", "ask bob"].map(str::to_owned);
        let count = |name: &str| std::collections::BTreeMap::from([(name.to_owned(), 1)]);
        let outcome = |masked: &[&str]| SegmentsOutcome {
            masked: Some(masked.iter().map(|m| (*m).to_owned()).collect()),
            counts: [("A".to_owned(), 1), ("B".to_owned(), 1)].into(),
            slot_counts: vec![count("A"), count("B")],
            ..SegmentsOutcome::allow()
        };
        let out = settle_window(outcome(&["ask [X]", "[checked] ask bob"]), &texts);
        assert_eq!(out.verdict, GuardrailVerdict::Allow);
        assert_eq!(out.masked.unwrap(), ["ask [X]", "ask bob"]);
        assert_eq!((out.counts, out.unplaced), (count("A"), Some(count("B"))));
        let out = settle_window(outcome(&["ask [X]"]), &texts);
        assert!(out.verdict.is_block() && out.masked.is_none());
    }

    /// Each output member of a window chain keeps its own window; one that
    /// holds nothing observes on the folded window and vouches for nothing.
    #[test]
    fn window_members_keep_their_own_windows() {
        struct Policy(StreamOutputPolicy);
        #[async_trait]
        impl Guardrail for Policy {
            fn name(&self) -> &'static str {
                "policy"
            }
            fn stream_output_policy(&self) -> StreamOutputPolicy {
                self.0.clone()
            }
        }
        let window = |size_chars, overlap_chars, hold_tail| {
            Arc::new(Policy(StreamOutputPolicy::Window {
                size_chars,
                overlap_chars,
                max_buffer_bytes: 4_096,
                on_exceeded_fail_open: false,
                hold_tail,
            })) as Arc<dyn Guardrail>
        };
        let chain = GuardrailChain::new(vec![
            window(256, 64, true),
            window(2_000, 128, false),
            Arc::new(Policy(StreamOutputPolicy::EndOfStreamCheck)),
        ]);
        let members: Vec<_> = chain
            .stream_window_members()
            .into_iter()
            .map(|m| (m.size_chars, m.overlap_chars, m.vouch))
            .collect();
        assert_eq!(
            members,
            vec![
                (256, 64, WindowVouch::ReleasePoint),
                (2_000, 128, WindowVouch::Scanned),
                (256, 128, WindowVouch::Observes),
            ]
        );
        let full = GuardrailChain::new(vec![
            window(256, 64, true),
            Arc::new(Policy(StreamOutputPolicy::BufferFull {
                max_buffer_bytes: 4_096,
                on_exceeded_fail_open: false,
            })),
        ]);
        assert!(full.stream_window_members().is_empty());
    }

    /// #1029: on an equal cap the entry names the member that runs first,
    /// and a windowed member never set the cap, so it is never named.
    #[test]
    fn a_buffer_cap_refusal_names_the_first_member_on_a_tied_cap() {
        struct Policy(StreamOutputPolicy);
        #[async_trait]
        impl Guardrail for Policy {
            fn name(&self) -> &'static str {
                "policy"
            }
            async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
                GuardrailVerdict::Allow
            }
            fn stream_output_policy(&self) -> StreamOutputPolicy {
                self.0.clone()
            }
        }
        let full = || StreamOutputPolicy::BufferFull {
            max_buffer_bytes: 4_096,
            on_exceeded_fail_open: false,
        };
        let member = |name: &str, policy| {
            (
                name.to_owned(),
                Arc::new(Policy(policy)) as Arc<dyn Guardrail>,
            )
        };
        let audit = Arc::new(GuardrailAuditLog::new());
        let chain = GuardrailChain::new_with_applied_all(
            vec![
                member(
                    "windowed",
                    StreamOutputPolicy::Window {
                        size_chars: 10,
                        overlap_chars: 2,
                        max_buffer_bytes: 8_192,
                        on_exceeded_fail_open: false,
                        hold_tail: false,
                    },
                ),
                member("tied-first", full()),
                member("tied-second", full()),
            ],
            Vec::new(),
        )
        .with_audit_log(Some(Arc::clone(&audit)));

        chain.record_output_buffer_exceeded();

        let hits = chain.enforced_hits();
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!(hits[0].guardrail_name, "tied-first");
        assert_eq!(hits[0].hook, "output");
        assert_eq!(hits[0].action, "blocked_buffer_exceeded");
    }

    /// AISIX-Cloud#1330: the audit log and the metrics sink are gated
    /// independently. `record_execution` used to bail the moment the sink
    /// was absent — a chain built without the metrics layer (every
    /// test-built chain, and any deployment that has not wired it) would
    /// then silently record no audit entry at all.
    #[tokio::test]
    async fn a_block_is_audited_even_with_no_metrics_sink_attached() {
        let audit = Arc::new(GuardrailAuditLog::new());
        let chain = GuardrailChain::new_with_applied_all(
            vec![(
                "deny-secrets".to_owned(),
                Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("nope")]))
                    as Arc<dyn Guardrail>,
            )],
            vec![AppliedGuardrail {
                kind: "keyword".to_owned(),
                hook: "both".to_owned(),
            }],
        )
        .with_audit_log(Some(Arc::clone(&audit)));
        assert!(chain.sink.is_none(), "no metrics sink for this chain");

        assert!(matches!(
            chain.check_input(&req("nope")).await,
            GuardrailVerdict::Block { .. }
        ));

        let hits = chain.enforced_hits();
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!(hits[0].guardrail_name, "deny-secrets");
        assert_eq!(hits[0].hook, "input");
        assert_eq!(hits[0].action, "blocked");
    }

    /// A fail-OPEN bypass is the outcome nobody sees: no refusal reaches
    /// the caller, and the request's usage row is otherwise identical to a
    /// screened one. It rides the same per-request log the enforced hits do
    /// so every handler that already threads that handle reports it — the
    /// alternative was one hand-threaded out-param per handler, which is
    /// how `guardrail_bypassed_reason` came to exist on chat and nowhere
    /// else.
    #[tokio::test]
    async fn a_fold_records_the_first_bypass_on_the_audit_log() {
        struct FailsOpen(&'static str);
        #[async_trait]
        impl Guardrail for FailsOpen {
            fn name(&self) -> &'static str {
                "fails-open"
            }
            async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
                GuardrailVerdict::Bypass {
                    reason: self.0.to_owned(),
                }
            }
        }

        let audit = Arc::new(GuardrailAuditLog::new());
        let chain = GuardrailChain::new(vec![
            Arc::new(FailsOpen("lakera_timeout")) as Arc<dyn Guardrail>,
            Arc::new(FailsOpen("bedrock_5xx")) as Arc<dyn Guardrail>,
        ])
        .with_audit_log(Some(Arc::clone(&audit)));

        assert!(chain.check_input(&req("anything")).await.is_bypass());
        assert_eq!(
            chain.bypass_reason().as_deref(),
            Some("lakera_timeout"),
            "the policy that failed FIRST is the one that explains the request",
        );
        assert!(
            chain.enforced_hits().is_empty(),
            "a bypass enforced nothing, so it must not appear as an enforced hit",
        );
    }

    /// A refusal by one member does not erase another member's bypass.
    ///
    /// The fold does not short-circuit on `Bypass`, so a chain of
    /// [fail-open remote row, blocking row] refuses the request while the
    /// first row screened nothing. Both facts ride the event: this is the
    /// same pair `chat.rs` has always emitted on a billed-then-blocked
    /// response, where an input hook failed open on a prompt the provider
    /// had already answered. Suppressing the tag whenever
    /// `guardrail_blocked` is set would discard exactly that case, which is
    /// the more compliance-relevant of the two.
    #[tokio::test]
    async fn a_block_by_one_member_does_not_erase_another_member_bypass() {
        struct FailsOpen;
        #[async_trait]
        impl Guardrail for FailsOpen {
            fn name(&self) -> &'static str {
                "fails-open"
            }
            async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
                GuardrailVerdict::Bypass {
                    reason: "lakera_timeout".to_owned(),
                }
            }
        }

        let audit = Arc::new(GuardrailAuditLog::new());
        let chain = GuardrailChain::new_with_applied_all(
            vec![
                (
                    "open-row".to_owned(),
                    Arc::new(FailsOpen) as Arc<dyn Guardrail>,
                ),
                (
                    "deny-secrets".to_owned(),
                    Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("nope")]))
                        as Arc<dyn Guardrail>,
                ),
            ],
            vec![
                AppliedGuardrail {
                    kind: "lakera".to_owned(),
                    hook: "input".to_owned(),
                },
                AppliedGuardrail {
                    kind: "keyword".to_owned(),
                    hook: "input".to_owned(),
                },
            ],
        )
        .with_audit_log(Some(Arc::clone(&audit)));

        // The refusal still happens — recording must not weaken it.
        assert!(chain.check_input(&req("nope")).await.is_block());
        assert_eq!(
            chain.bypass_reason().as_deref(),
            Some("lakera_timeout"),
            "the first row screened nothing; the second one refusing does not change that",
        );
    }

    /// The pass-through the proxy performs on a body it could not scan is a
    /// bypass only when something would have read that side. An output-only
    /// chain never offered to screen the request, so tagging it would fire
    /// the field on requests that were never going to be screened.
    ///
    /// Both sinks are asserted from the one member-set decision:
    /// `guardrail_bypassed_reason` on the usage event and the
    /// `aisix_guardrail_bypasses_total` increment must agree about which
    /// pass-through was a bypass, which is only true while they read the
    /// same predicate rather than each deriving its own.
    #[test]
    fn an_unevaluable_pass_is_a_bypass_only_when_a_member_reads_that_side() {
        let rule = || vec![KeywordRule::literal("x")];
        let log = || Some(Arc::new(GuardrailAuditLog::new()));
        let sinked = |g: Arc<dyn Guardrail>| {
            let sink = Arc::new(RecordingSink::default());
            let chain = GuardrailChain::new(vec![g])
                .with_audit_log(log())
                .with_metrics_sink(Some(Arc::clone(&sink) as Arc<dyn GuardrailMetricsSink>));
            (chain, sink)
        };

        let (open_in, open_in_sink) = sinked(Arc::new(
            KeywordBlocklist::input_only(rule()).with_fail_open(true),
        ));
        open_in.record_unevaluable_input_bypass("unscannable_body");
        assert_eq!(
            open_in.bypass_reason().as_deref(),
            Some("unscannable_body"),
            "a fail-open row that reads the request WAS bypassed",
        );
        assert_eq!(
            open_in_sink.bypasses(),
            ["unscannable_body"],
            "the same bypass has to reach the counter: no member executed, \
             so nothing else will count it",
        );

        let (output_only, output_only_sink) =
            sinked(Arc::new(KeywordBlocklist::output_only(rule())));
        output_only.record_unevaluable_input_bypass("unscannable_body");
        assert_eq!(
            output_only.bypass_reason(),
            None,
            "nothing here reads the request, so nothing was bypassed",
        );
        assert!(
            output_only_sink.bypasses().is_empty(),
            "counting this would make the counter fire on requests that were \
             never going to be screened",
        );

        // The fail-closed direction never reaches the call at all, but the
        // predicate must agree with the refusal gate if it ever does.
        let (closed_in, closed_in_sink) = sinked(Arc::new(KeywordBlocklist::input_only(rule())));
        closed_in.record_unevaluable_input_bypass("unscannable_body");
        assert_eq!(closed_in.bypass_reason(), None);
        assert!(closed_in_sink.bypasses().is_empty());
    }

    /// AISIX-Cloud#1365: a fail-CLOSED refusal is an outage, not a policy
    /// decision, and the audit trail has to say which. Before this the two
    /// were the same `action: "blocked"` entry, so a provider outage on a
    /// `fail_open: false` row stamped every request in the window as a
    /// content violation — a wrong answer for a compliance review, not a
    /// missing one.
    #[tokio::test]
    async fn a_fail_closed_block_is_audited_apart_from_a_policy_block() {
        struct Unavailable;
        #[async_trait]
        impl Guardrail for Unavailable {
            fn name(&self) -> &'static str {
                "unavailable"
            }
            async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
                // What every remote guardrail's `handle_failure` returns
                // when it cannot reach its upstream and `fail_open` is off.
                GuardrailVerdict::block_unavailable(
                    "lakera guard unavailable (lakera_timeout)",
                    "lakera_timeout",
                )
            }
        }

        let audit = Arc::new(GuardrailAuditLog::new());
        let chain = GuardrailChain::new_with_applied_all(
            vec![(
                "lakera-prod".to_owned(),
                Arc::new(Unavailable) as Arc<dyn Guardrail>,
            )],
            vec![AppliedGuardrail {
                kind: "lakera".to_owned(),
                hook: "input".to_owned(),
            }],
        )
        .with_audit_log(Some(Arc::clone(&audit)));

        // The REQUEST still gets refused — separating the two must not
        // weaken the fail-closed guarantee itself.
        assert!(chain.check_input(&req("anything")).await.is_block());

        let hits = chain.enforced_hits();
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!(hits[0].guardrail_name, "lakera-prod");
        assert_eq!(hits[0].action, "blocked_unavailable");
        assert_eq!(hits[0].error_type, "lakera_timeout");

        // ...and the ordinary content block is untouched: it keeps the
        // bare `blocked` action and gains no cause, so `action =
        // "blocked"` still means exactly "this content violated policy".
        let audit = Arc::new(GuardrailAuditLog::new());
        let policy = GuardrailChain::new(vec![Arc::new(KeywordBlocklist::new(vec![
            KeywordRule::literal("nope"),
        ])) as Arc<dyn Guardrail>])
        .with_audit_log(Some(Arc::clone(&audit)));
        assert!(policy.check_input(&req("nope")).await.is_block());
        let hits = policy.enforced_hits();
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!(hits[0].action, "blocked");
        assert!(hits[0].error_type.is_empty());
    }

    /// The Prometheus `result` label deliberately does NOT split
    /// (AISIX-Cloud#1365): it is a shipped label with operator alerting
    /// attached, so an existing `result="blocked"` alert must keep
    /// counting outages. The cause rides `error_type`, which was already
    /// a label and merely gains values.
    #[tokio::test]
    async fn the_metrics_result_label_keeps_counting_fail_closed_as_blocked() {
        #[derive(Default)]
        struct Recorder(std::sync::Mutex<Vec<(String, String)>>);
        impl GuardrailMetricsSink for Recorder {
            fn record_guardrail_execution(&self, exec: &GuardrailExecution<'_>) {
                self.0.lock().unwrap().push((
                    exec.result.to_owned(),
                    exec.error_type.unwrap_or("none").to_owned(),
                ));
            }
            fn record_guardrail_bypass(&self, _reason: &str) {}
        }
        struct Unavailable;
        #[async_trait]
        impl Guardrail for Unavailable {
            fn name(&self) -> &'static str {
                "unavailable"
            }
            async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
                GuardrailVerdict::block_unavailable("presidio unavailable", "presidio_5xx")
            }
        }

        let sink = Arc::new(Recorder::default());
        let chain = GuardrailChain::new(vec![Arc::new(Unavailable) as Arc<dyn Guardrail>])
            .with_metrics_sink(Some(Arc::clone(&sink) as Arc<dyn GuardrailMetricsSink>));
        assert!(chain.check_input(&req("hi")).await.is_block());

        assert_eq!(
            sink.0.lock().unwrap().as_slice(),
            [("blocked".to_owned(), "presidio_5xx".to_owned())],
        );
    }

    /// An allowed request records nothing: `allowed` and `bypassed` are
    /// not enforcement events, and the two monitor-mode results belong to
    /// `guardrail_monitor_hits` instead.
    #[tokio::test]
    async fn an_allowed_request_records_no_enforced_hit() {
        let audit = Arc::new(GuardrailAuditLog::new());
        let chain = GuardrailChain::new(vec![Arc::new(KeywordBlocklist::new(vec![
            KeywordRule::literal("nope"),
        ])) as Arc<dyn Guardrail>])
        .with_audit_log(Some(Arc::clone(&audit)));

        assert!(matches!(
            chain.check_input(&req("fine")).await,
            GuardrailVerdict::Allow
        ));
        assert!(chain.enforced_hits().is_empty());
    }

    fn req(msg: &str) -> ChatFormat {
        ChatFormat::new("m", vec![ChatMessage::user(msg)])
    }

    fn resp(content: &str) -> ChatResponse {
        ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "r".into(),
            model: "m".into(),
            message: ChatMessage::assistant(content),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(0, 0),
            service_tier: None,
        }
    }

    #[tokio::test]
    async fn empty_chain_allows_everything() {
        let chain = GuardrailChain::empty();
        assert_eq!(chain.check_input(&req("hi")).await, GuardrailVerdict::Allow);
        assert_eq!(
            chain.check_output(&resp("hi")).await,
            GuardrailVerdict::Allow,
        );
    }

    #[tokio::test]
    async fn first_block_short_circuits_subsequent_guardrails() {
        // Both would block on the same input; the first wins so the
        // reason is deterministic.
        let chain = GuardrailChain::new(vec![
            Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("alpha")])),
            Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("beta")])),
        ]);
        let v = chain.check_input(&req("alpha and beta")).await;
        if let GuardrailVerdict::Block { reason, .. } = v {
            assert!(reason.contains("alpha"));
        } else {
            panic!("expected Block");
        }
    }

    #[tokio::test]
    async fn allow_falls_through_to_next_guardrail() {
        // First guardrail allows everything; second blocks on its literal.
        let chain = GuardrailChain::new(vec![
            Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal(
                "nope-not-here",
            )])),
            Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("long")])),
        ]);
        let v = chain.check_input(&req("this is way too long")).await;
        assert!(v.is_block());
    }

    /// #519 B.4b: a chain Block carries the firing member's configured
    /// name — both as the structured `guardrail_name` (for the wire
    /// envelope) and as a `guardrail '<name>': ` prefix on the ops-log
    /// reason.
    #[tokio::test]
    async fn block_is_attributed_to_the_firing_member_by_name() {
        let chain = GuardrailChain::new_with_applied_all(
            vec![
                (
                    "pass-through".to_owned(),
                    Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal(
                        "never-matches",
                    )])) as Arc<dyn Guardrail>,
                ),
                (
                    "block-secrets".to_owned(),
                    Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("AKIA")])),
                ),
            ],
            Vec::new(),
        );

        match chain.check_input(&req("here is AKIAEXAMPLE")).await {
            GuardrailVerdict::Block {
                reason,
                guardrail_name,
                ..
            } => {
                assert_eq!(guardrail_name.as_deref(), Some("block-secrets"));
                assert!(
                    reason.starts_with("guardrail 'block-secrets': "),
                    "reason must be prefixed with the firing member's name: {reason}",
                );
            }
            other => panic!("expected Block, got {other:?}"),
        }

        // Output side uses the same attribution path.
        match chain.check_output(&resp("the AKIA secret")).await {
            GuardrailVerdict::Block { guardrail_name, .. } => {
                assert_eq!(guardrail_name.as_deref(), Some("block-secrets"));
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    /// A nested chain's Block is already attributed; the outer chain must
    /// pass it through (innermost name wins, no double prefix).
    #[tokio::test]
    async fn nested_chain_block_keeps_innermost_attribution() {
        let inner = GuardrailChain::new_with_applied_all(
            vec![(
                "inner-rule".to_owned(),
                Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("AKIA")]))
                    as Arc<dyn Guardrail>,
            )],
            Vec::new(),
        );
        let outer = GuardrailChain::new_with_applied_all(
            vec![(
                "outer-chain".to_owned(),
                Arc::new(inner) as Arc<dyn Guardrail>,
            )],
            Vec::new(),
        );

        match outer.check_input(&req("AKIA")).await {
            GuardrailVerdict::Block {
                reason,
                guardrail_name,
                ..
            } => {
                assert_eq!(guardrail_name.as_deref(), Some("inner-rule"));
                assert!(
                    reason.starts_with("guardrail 'inner-rule': "),
                    "no double prefix expected: {reason}",
                );
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    /// Bypass doesn't short-circuit: a downstream Block must still
    /// fire. This is the failure mode that matters when an operator
    /// stacks a Bedrock guardrail (which can bypass on AWS 5xx) on
    /// top of a keyword guardrail (which is local + always available).
    #[tokio::test]
    async fn bypass_does_not_short_circuit_keyword_block() {
        struct AlwaysBypass;
        #[async_trait]
        impl Guardrail for AlwaysBypass {
            fn name(&self) -> &'static str {
                "always-bypass"
            }
            async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
                GuardrailVerdict::Bypass {
                    reason: "test".into(),
                }
            }
        }
        let chain = GuardrailChain::new(vec![
            Arc::new(AlwaysBypass),
            Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("AKIA")])),
        ]);
        // Bypass first, then a keyword Block — Block must win.
        let v = chain.check_input(&req("here is AKIAEXAMPLE")).await;
        assert!(v.is_block(), "expected Block, got {v:?}");
    }

    /// When no guardrail blocks but at least one bypassed, the chain's
    /// verdict is the first bypass reason — chat handler attaches
    /// it to the telemetry event.
    #[tokio::test]
    async fn bypass_propagates_when_no_block_fires() {
        struct AlwaysBypass(&'static str);
        #[async_trait]
        impl Guardrail for AlwaysBypass {
            fn name(&self) -> &'static str {
                "always-bypass"
            }
            async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
                GuardrailVerdict::Bypass {
                    reason: self.0.into(),
                }
            }
        }
        let chain = GuardrailChain::new(vec![
            Arc::new(AlwaysBypass("first")),
            Arc::new(AlwaysBypass("second")),
        ]);
        let v = chain.check_input(&req("hello")).await;
        match v {
            GuardrailVerdict::Bypass { reason } => assert_eq!(reason, "first"),
            other => panic!("expected Bypass, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn output_check_short_circuits_on_first_block() {
        let chain = GuardrailChain::new(vec![
            Arc::new(KeywordBlocklist::output_only(vec![KeywordRule::literal(
                "secret",
            )])),
            Arc::new(KeywordBlocklist::output_only(vec![KeywordRule::literal(
                "answer",
            )])),
        ]);
        // The first keyword guardrail fires before the second.
        let v = chain.check_output(&resp("the secret answer")).await;
        if let GuardrailVerdict::Block { reason, .. } = v {
            assert!(reason.contains("secret"));
        } else {
            panic!("expected Block");
        }
    }

    #[test]
    fn input_only_member_does_not_force_streamed_output_holdback() {
        // #466 regression: the trait default stream policy is now BufferFull
        // (secure-by-default), but a chain whose only member is input-only must
        // NOT buffer the response stream — it never inspects output.
        let input_only = GuardrailChain::new(vec![Arc::new(KeywordBlocklist::input_only(vec![
            KeywordRule::literal("x"),
        ]))]);
        assert!(!input_only.runs_on_output());
        assert!(
            !input_only.stream_output_policy().holds_back(),
            "input-only chain must fold to a non-holding policy"
        );

        // An output guardrail folds to the default hold-back policy.
        let output = GuardrailChain::new(vec![Arc::new(KeywordBlocklist::output_only(vec![
            KeywordRule::literal("x"),
        ]))]);
        assert!(output.runs_on_output());
        assert!(
            output.stream_output_policy().holds_back(),
            "output chain must fold to a holding policy"
        );

        // A mixed chain (input-only + output) still holds back because of the
        // output member; the input-only member is skipped, not the driver.
        let mixed = GuardrailChain::new(vec![
            Arc::new(KeywordBlocklist::input_only(vec![KeywordRule::literal(
                "x",
            )])),
            Arc::new(KeywordBlocklist::output_only(vec![KeywordRule::literal(
                "y",
            )])),
        ]);
        assert!(mixed.runs_on_output());
        assert!(mixed.stream_output_policy().holds_back());

        // Empty chain → nothing runs on output, no hold-back.
        let empty = GuardrailChain::new(vec![]);
        assert!(!empty.runs_on_output());
        assert!(!empty.stream_output_policy().holds_back());
    }

    /// `runs_on_input` is the mirror of `runs_on_output`, and callers that
    /// refuse a request the scanner cannot read key on it: "a guardrail is
    /// attached" is not the same question as "a guardrail will read this
    /// request" (#1113 / #1114 follow-up).
    #[test]
    fn runs_on_input_reports_only_input_side_members() {
        let output_only = GuardrailChain::new(vec![Arc::new(KeywordBlocklist::output_only(vec![
            KeywordRule::literal("x"),
        ]))]);
        assert!(
            !output_only.runs_on_input(),
            "an output-only chain never reads the request"
        );
        assert!(output_only.runs_on_output());
        // The distinction the gate needs: non-empty, yet nothing reads input.
        assert!(!output_only.is_empty());

        let input_only = GuardrailChain::new(vec![Arc::new(KeywordBlocklist::input_only(vec![
            KeywordRule::literal("x"),
        ]))]);
        assert!(input_only.runs_on_input());

        let both = GuardrailChain::new(vec![Arc::new(KeywordBlocklist::new(vec![
            KeywordRule::literal("x"),
        ]))]);
        assert!(both.runs_on_input());
        assert!(both.runs_on_output());

        let mixed = GuardrailChain::new(vec![
            Arc::new(KeywordBlocklist::output_only(vec![KeywordRule::literal(
                "x",
            )])),
            Arc::new(KeywordBlocklist::input_only(vec![KeywordRule::literal(
                "y",
            )])),
        ]);
        assert!(mixed.runs_on_input(), "one input-side member is enough");

        assert!(!GuardrailChain::new(vec![]).runs_on_input());
    }

    /// The gate on the proxy-raised `unscannable_body` refusals: a member
    /// must BOTH read that side and fail closed. The cross case in the
    /// middle is the one that separates this from folding the two halves
    /// independently — that chain reads the request and contains a
    /// fail-closed row, but not in the same member.
    #[test]
    fn refuses_unevaluable_needs_both_halves_on_one_member() {
        let rule = || vec![KeywordRule::literal("x")];

        let closed_in = GuardrailChain::new(vec![Arc::new(KeywordBlocklist::input_only(rule()))]);
        assert!(closed_in.refuses_unevaluable_input());
        assert!(!closed_in.refuses_unevaluable_output());

        // `fail_open: true` opts the row out of the refusal entirely.
        let open_in = GuardrailChain::new(vec![Arc::new(
            KeywordBlocklist::input_only(rule()).with_fail_open(true),
        )]);
        assert!(open_in.runs_on_input(), "it still SCANS");
        assert!(
            !open_in.refuses_unevaluable_input(),
            "but it must not refuse a body it could not be given"
        );

        // The cross case: reads the request (member 2), has a fail-closed
        // row (member 1), yet neither member is both.
        let cross = GuardrailChain::new(vec![
            Arc::new(KeywordBlocklist::output_only(rule())),
            Arc::new(KeywordBlocklist::input_only(rule()).with_fail_open(true)),
        ]);
        assert!(cross.runs_on_input());
        assert!(cross.fails_closed_on_input());
        assert!(
            !cross.refuses_unevaluable_input(),
            "folding the two predicates separately would refuse here"
        );
        assert!(
            cross.refuses_unevaluable_output(),
            "the output-only row left fail_open at its default"
        );

        // Strictest wins among members that DO read the request.
        let mixed = GuardrailChain::new(vec![
            Arc::new(KeywordBlocklist::input_only(rule()).with_fail_open(true)),
            Arc::new(KeywordBlocklist::input_only(rule())),
        ]);
        assert!(mixed.refuses_unevaluable_input());

        let empty = GuardrailChain::new(vec![]);
        assert!(!empty.refuses_unevaluable_input());
        assert!(!empty.refuses_unevaluable_output());
    }

    // --- segment moderation folds (#932 bedrock follow-up) ---------------

    /// A blob-check member: blocks when the joined request text contains
    /// `needle`. Neither a segment moderator nor a local-segment kind, so
    /// the non-segment folds consult it.
    struct BlobBlocks(&'static str);
    #[async_trait]
    impl Guardrail for BlobBlocks {
        fn name(&self) -> &'static str {
            "blob-blocks"
        }
        async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
            if req
                .messages
                .iter()
                .any(|m| m.content_str().contains(self.0))
            {
                GuardrailVerdict::block("blob matched")
            } else {
                GuardrailVerdict::Allow
            }
        }
    }

    /// A stub segment moderator: uppercases every slot and reports a
    /// fixed count key, or blocks/bypasses on demand.
    struct StubSegments {
        verdict: GuardrailVerdict,
        mask: bool,
    }
    #[async_trait]
    impl Guardrail for StubSegments {
        fn name(&self) -> &'static str {
            "stub-segments"
        }
        fn moderates_segments(&self) -> bool {
            true
        }
        async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
            panic!("segment member must not be consulted via check_input_non_segment");
        }
        async fn moderate_input_segments(&self, texts: &[String]) -> crate::SegmentsOutcome {
            let mut counts = std::collections::BTreeMap::new();
            counts.insert("STUB".to_owned(), texts.len() as u32);
            crate::SegmentsOutcome {
                verdict: self.verdict.clone(),
                masked: self
                    .mask
                    .then(|| texts.iter().map(|t| t.to_uppercase()).collect()),
                counts,
                slot_counts: Vec::new(),
                unplaced: None,
                monitor_hits: Vec::new(),
            }
        }
    }

    // ── input_messages: latest_turn (AISIX-Cloud#1558) ───────────────────

    fn conversation() -> ChatFormat {
        ChatFormat::new(
            "m",
            vec![
                ChatMessage::system("system AKIA"),
                ChatMessage::user("old AKIA"),
                ChatMessage::assistant("sure"),
                ChatMessage::user("fresh"),
                ChatMessage::tool("tool result"),
            ],
        )
    }

    fn member(
        name: &str,
        g: Arc<dyn Guardrail>,
        scope: GuardrailInputMessages,
    ) -> (String, Arc<dyn Guardrail>, GuardrailInputMessages) {
        (name.to_owned(), g, scope)
    }

    fn windowed(in_latest_turn: &[bool]) -> Vec<SegmentMark> {
        in_latest_turn
            .iter()
            .map(|&in_latest_turn| SegmentMark {
                signed: false,
                role: crate::SegmentRole::Rewritable,
                in_latest_turn,
                message: crate::MessageRef::default(),
            })
            .collect()
    }

    fn applied(n: usize) -> Vec<AppliedGuardrail> {
        (0..n)
            .map(|_| AppliedGuardrail {
                kind: "keyword".to_owned(),
                hook: "both".to_owned(),
            })
            .collect()
    }

    #[test]
    fn latest_turn_view_starts_after_the_last_assistant_and_drops_system() {
        let view = crate::latest_turn_view(&conversation());
        let seen: Vec<_> = view
            .messages
            .iter()
            .map(|m| (m.role, m.content_str().into_owned()))
            .collect();
        assert_eq!(
            seen,
            vec![
                (Role::User, "fresh".to_owned()),
                (Role::Tool, "tool result".to_owned()),
            ],
        );
    }

    /// A trailing assistant message is a prefill, not an answered turn.
    /// If it closed the window the window would be EMPTY, and appending
    /// one would be a one-line bypass of every `latest_turn` rule.
    #[test]
    fn a_trailing_assistant_prefill_does_not_close_the_window() {
        let req = ChatFormat::new(
            "m",
            vec![
                ChatMessage::system("sys"),
                ChatMessage::user("old AKIA"),
                ChatMessage::assistant("answered"),
                ChatMessage::user("fresh"),
                ChatMessage::assistant("Sure, here is"),
            ],
        );
        let seen: Vec<_> = crate::latest_turn_view(&req)
            .messages
            .iter()
            .map(|m| (m.role, m.content_str().into_owned()))
            .collect();
        assert_eq!(
            seen,
            vec![
                (Role::User, "fresh".to_owned()),
                (Role::Assistant, "Sure, here is".to_owned()),
            ],
        );
    }

    /// The prefill rule is measured against the last NON-SYSTEM message.
    /// Otherwise appending a system message after the prefill makes the
    /// prefill look answered, and the window is left holding system
    /// messages alone — which, since system messages are excluded, is an
    /// empty window and the same bypass one step further out. A developer
    /// message is a system message by another name and must not reopen it
    /// either.
    #[tokio::test]
    async fn a_system_message_after_a_prefill_does_not_reopen_the_bypass() {
        let chain = GuardrailChain::new_with_applied(
            vec![member(
                "narrow",
                Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("AKIA")]))
                    as Arc<dyn Guardrail>,
                GuardrailInputMessages::LatestTurn,
            )],
            applied(1),
        );
        for trailing in [
            ChatMessage::system("trailing policy"),
            ChatMessage::developer("trailing policy"),
        ] {
            let role = trailing.role;
            let req = ChatFormat::new(
                "m",
                vec![
                    ChatMessage::user("please handle AKIA"),
                    ChatMessage::assistant("Sure, here is"),
                    trailing,
                ],
            );
            assert!(
                chain.check_input(&req).await.is_block(),
                "the window must still hold the user message after a trailing {role:?}",
            );
        }
    }

    #[tokio::test]
    async fn a_trailing_assistant_message_cannot_silence_a_narrowed_row() {
        let chain = GuardrailChain::new_with_applied(
            vec![member(
                "narrow",
                Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("AKIA")]))
                    as Arc<dyn Guardrail>,
                GuardrailInputMessages::LatestTurn,
            )],
            applied(1),
        );
        let req = ChatFormat::new(
            "m",
            vec![
                ChatMessage::user("please handle AKIA"),
                ChatMessage::assistant("Sure, here is"),
            ],
        );
        assert!(
            chain.check_input(&req).await.is_block(),
            "appending an assistant message must not empty the window",
        );
    }

    #[test]
    fn latest_turn_view_with_no_assistant_keeps_every_non_system_message() {
        let req = ChatFormat::new(
            "m",
            vec![
                ChatMessage::system("sys"),
                ChatMessage::user("a"),
                ChatMessage::tool("b"),
            ],
        );
        let roles: Vec<_> = crate::latest_turn_view(&req)
            .messages
            .iter()
            .map(|m| m.role)
            .collect();
        assert_eq!(roles, vec![Role::User, Role::Tool]);
    }

    /// The customer report: the pattern sits in replayed history and the
    /// new prompt is clean. A `latest_turn` row must let it through while
    /// an `all` row on the same wording still refuses it.
    #[tokio::test]
    async fn latest_turn_member_does_not_see_history_but_an_all_member_does() {
        let kw = || {
            Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("AKIA")]))
                as Arc<dyn Guardrail>
        };
        let narrowed = GuardrailChain::new_with_applied(
            vec![member("narrow", kw(), GuardrailInputMessages::LatestTurn)],
            applied(1),
        );
        assert_eq!(
            narrowed.check_input(&conversation()).await,
            GuardrailVerdict::Allow,
        );

        let whole = GuardrailChain::new_with_applied(
            vec![member("whole", kw(), GuardrailInputMessages::All)],
            applied(1),
        );
        assert!(
            whole.check_input(&conversation()).await.is_block(),
            "an `all` row still reads the replayed history",
        );
    }

    /// The window is per member, so one narrowed row must not narrow its
    /// peers — the same fold hands each member a different view.
    #[tokio::test]
    async fn a_narrowed_member_does_not_narrow_its_peers() {
        let chain = GuardrailChain::new_with_applied(
            vec![
                // Matches history only. It is FIRST in the chain, so if
                // the fold handed it the whole request it would block and
                // take the attribution below.
                member(
                    "narrow",
                    Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("AKIA")]))
                        as Arc<dyn Guardrail>,
                    GuardrailInputMessages::LatestTurn,
                ),
                // Matches the current turn.
                member(
                    "whole",
                    Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("fresh")]))
                        as Arc<dyn Guardrail>,
                    GuardrailInputMessages::All,
                ),
            ],
            applied(2),
        );
        let verdict = chain.check_input(&conversation()).await;
        match verdict {
            GuardrailVerdict::Block { guardrail_name, .. } => {
                assert_eq!(guardrail_name.as_deref(), Some("whole"));
            }
            other => panic!("expected the `all` member to block, got {other:?}"),
        }
    }

    /// A masking row on `latest_turn` rewrites only the slots inside the
    /// window; the history keeps the caller's bytes.
    #[tokio::test]
    async fn a_narrowed_segment_member_masks_only_in_window_slots() {
        let chain = GuardrailChain::new_with_applied(
            vec![member(
                "seg",
                Arc::new(StubSegments {
                    verdict: GuardrailVerdict::Allow,
                    mask: true,
                }) as Arc<dyn Guardrail>,
                GuardrailInputMessages::LatestTurn,
            )],
            applied(1),
        );
        let texts = vec!["history".to_owned(), "current".to_owned()];
        let out = chain
            .moderate_marked_segments(&texts, &windowed(&[false, true]), true, None)
            .await;
        assert_eq!(
            out.masked.expect("mask applied"),
            vec!["history".to_owned(), "CURRENT".to_owned()],
        );
    }

    /// Two members with DIFFERENT windows compose on one slot list: the
    /// `all` member rewrites everything, then the `latest_turn` member
    /// rewrites its window ON TOP of that. A history slot must carry the
    /// first member's mark and only that; a window slot must carry both.
    /// Nothing else covers this — the check fold has
    /// `a_narrowed_member_does_not_narrow_its_peers`, the segment fold had
    /// no equivalent, and each e2e lane carries a single row.
    #[tokio::test]
    async fn members_with_different_windows_compose_on_the_same_slots() {
        struct Suffix(&'static str);
        #[async_trait]
        impl Guardrail for Suffix {
            fn name(&self) -> &'static str {
                "suffix"
            }
            fn moderates_segments(&self) -> bool {
                true
            }
            async fn moderate_input_segments(&self, texts: &[String]) -> crate::SegmentsOutcome {
                crate::SegmentsOutcome {
                    verdict: GuardrailVerdict::Allow,
                    masked: Some(texts.iter().map(|t| format!("{t}{}", self.0)).collect()),
                    counts: std::collections::BTreeMap::new(),
                    slot_counts: Vec::new(),
                    unplaced: None,
                    monitor_hits: Vec::new(),
                }
            }
        }

        let chain = GuardrailChain::new_with_applied(
            vec![
                member(
                    "whole",
                    Arc::new(Suffix("+A")) as Arc<dyn Guardrail>,
                    GuardrailInputMessages::All,
                ),
                member(
                    "narrow",
                    Arc::new(Suffix("+L")) as Arc<dyn Guardrail>,
                    GuardrailInputMessages::LatestTurn,
                ),
            ],
            applied(2),
        );
        let texts = vec!["history".to_owned(), "current".to_owned()];
        let out = chain
            .moderate_marked_segments(&texts, &windowed(&[false, true]), true, None)
            .await;
        assert_eq!(
            out.masked.expect("mask applied"),
            vec!["history+A".to_owned(), "current+A+L".to_owned()],
        );
    }

    /// The same member on `all` still rewrites everything — the assertion
    /// above must be pinning the window, not the stub.
    #[tokio::test]
    async fn an_unnarrowed_segment_member_masks_every_slot() {
        let chain = GuardrailChain::new_with_applied(
            vec![member(
                "seg",
                Arc::new(StubSegments {
                    verdict: GuardrailVerdict::Allow,
                    mask: true,
                }) as Arc<dyn Guardrail>,
                GuardrailInputMessages::All,
            )],
            applied(1),
        );
        let texts = vec!["history".to_owned(), "current".to_owned()];
        let out = chain
            .moderate_marked_segments(&texts, &windowed(&[false, true]), true, None)
            .await;
        assert_eq!(
            out.masked.expect("mask applied"),
            vec!["HISTORY".to_owned(), "CURRENT".to_owned()],
        );
    }

    /// The sync mask channel (`pii`) takes the window through the same
    /// per-member filter.
    #[test]
    fn the_sync_mask_channel_skips_a_narrowed_member_outside_the_window() {
        let chain = GuardrailChain::new_with_applied(
            vec![member(
                "pii",
                Arc::new(crate::PiiGuardrail::new(
                    vec![crate::builtin_rule("email", crate::PiiAction::Mask)
                        .expect("builtin email rule")],
                    aisix_core::models::GuardrailHookPoint::Both,
                    0,
                    false,
                )) as Arc<dyn Guardrail>,
                GuardrailInputMessages::LatestTurn,
            )],
            applied(1),
        );
        assert!(
            chain
                .redact_input_text_in_turn("mail alice@example.com", false)
                .is_none(),
            "history is forwarded byte-identical",
        );
        assert!(
            chain
                .redact_input_text_in_turn("mail alice@example.com", true)
                .is_some(),
            "the current turn is still masked",
        );
    }

    /// The non-segment check fold skips segment members (they're consulted
    /// via the segment pass) while normal members still run — the panic in
    /// the stub's `check_input` proves the skip.
    #[tokio::test]
    async fn check_input_non_segment_skips_segment_members_but_not_others() {
        let chain = GuardrailChain::new(vec![
            Arc::new(StubSegments {
                verdict: GuardrailVerdict::Allow,
                mask: false,
            }),
            Arc::new(BlobBlocks("AKIA")),
        ]);
        // The blob member still blocks...
        assert!(chain
            .check_input_non_segment(&req("here is AKIAEXAMPLE"))
            .await
            .is_block());
        // ...and a clean request is Allow (the stub's check_input would
        // have panicked if consulted).
        assert_eq!(
            chain.check_input_non_segment(&req("clean")).await,
            GuardrailVerdict::Allow,
        );
        // The FULL fold still consults every member (unconverted call
        // sites keep blob-mode coverage) — the stub panics to prove it
        // WOULD be consulted there; assert via catch_unwind-free route:
        // moderates_segments visibility.
        assert!(chain.moderates_segments());
    }

    /// Segment masks compose across members in chain order, counts merge,
    /// and a Block short-circuits with attribution.
    #[tokio::test]
    async fn segment_fold_composes_masks_and_attributes_blocks() {
        // Two maskers: uppercase then uppercase again, which finds the texts
        // already so and masks nothing, whatever it reports.
        let chain = GuardrailChain::new_with_applied_all(
            vec![
                (
                    "mask-a".to_owned(),
                    Arc::new(StubSegments {
                        verdict: GuardrailVerdict::Allow,
                        mask: true,
                    }) as Arc<dyn Guardrail>,
                ),
                (
                    "mask-b".to_owned(),
                    Arc::new(StubSegments {
                        verdict: GuardrailVerdict::Allow,
                        mask: true,
                    }),
                ),
            ],
            Vec::new(),
        );
        let texts = vec!["hello".to_owned(), "world".to_owned()];
        let out = chain.moderate_input_segments(&texts).await;
        assert_eq!(out.verdict, GuardrailVerdict::Allow);
        assert_eq!(
            out.masked,
            Some(vec!["HELLO".to_owned(), "WORLD".to_owned()]),
        );
        assert_eq!(out.counts.get("STUB"), Some(&2), "one member × 2 slots");

        // Block short-circuits and is attributed to the firing member.
        let blocking = GuardrailChain::new_with_applied_all(
            vec![(
                "seg-blocker".to_owned(),
                Arc::new(StubSegments {
                    verdict: GuardrailVerdict::block("pii blocked"),
                    mask: false,
                }) as Arc<dyn Guardrail>,
            )],
            Vec::new(),
        );
        match blocking.moderate_input_segments(&texts).await.verdict {
            GuardrailVerdict::Block { guardrail_name, .. } => {
                assert_eq!(guardrail_name.as_deref(), Some("seg-blocker"))
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    /// A member returning a mask whose length drifted from ITS input is
    /// refused (originals kept) — the chain-level alignment guard.
    #[tokio::test]
    async fn segment_fold_refuses_misaligned_member_mask() {
        struct Drifting;
        #[async_trait]
        impl Guardrail for Drifting {
            fn name(&self) -> &'static str {
                "drifting"
            }
            fn moderates_segments(&self) -> bool {
                true
            }
            async fn moderate_input_segments(&self, _texts: &[String]) -> crate::SegmentsOutcome {
                let mut counts = std::collections::BTreeMap::new();
                counts.insert("EMAIL".to_owned(), 3);
                crate::SegmentsOutcome {
                    verdict: GuardrailVerdict::Allow,
                    masked: Some(vec!["only-one".to_owned()]),
                    counts,
                    slot_counts: Vec::new(),
                    unplaced: None,
                    monitor_hits: Vec::new(),
                }
            }
        }
        let chain = GuardrailChain::new(vec![Arc::new(Drifting)]);
        let texts = vec!["a".to_owned(), "b".to_owned()];
        let out = chain.moderate_input_segments(&texts).await;
        assert_eq!(out.masked, None, "drifted mask must be refused");
        assert!(
            out.counts.is_empty(),
            "a refused mask's counts describe anonymization that was NOT \
             applied — they must not reach redacted_entity_counts",
        );
        assert_eq!(out.verdict, GuardrailVerdict::Allow);
    }

    #[test]
    fn new_has_empty_applied_and_new_with_applied_reports_it() {
        // `new` (the in-memory/test constructor) carries no applied metadata;
        // `new_with_applied` (the snapshot build points) reports it verbatim.
        assert!(GuardrailChain::new(vec![]).applied().is_empty());

        let applied = vec![
            AppliedGuardrail {
                kind: "keyword".to_owned(),
                hook: "input".to_owned(),
            },
            AppliedGuardrail {
                kind: "aliyun_text_moderation".to_owned(),
                hook: "both".to_owned(),
            },
        ];
        let chain = GuardrailChain::new_with_applied_all(vec![], applied.clone());
        assert_eq!(chain.applied(), applied.as_slice());
    }

    // --- per-execution metrics sink (AISIX-Cloud#1076) --------------------

    /// Owned copy of one recorded execution, captured by [`RecordingSink`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Recorded {
        guardrail: String,
        kind: String,
        phase: &'static str,
        result: &'static str,
        error_type: Option<String>,
    }

    #[derive(Default)]
    struct RecordingSink {
        execs: std::sync::Mutex<Vec<Recorded>>,
        /// Pre-execution bypasses, the `aisix_guardrail_bypasses_total`
        /// increments that carry no execution record.
        bypasses: std::sync::Mutex<Vec<String>>,
    }

    impl GuardrailMetricsSink for RecordingSink {
        fn record_guardrail_execution(&self, exec: &GuardrailExecution<'_>) {
            self.execs.lock().unwrap().push(Recorded {
                guardrail: exec.guardrail_name.to_owned(),
                kind: exec.kind.to_owned(),
                phase: exec.phase,
                result: exec.result,
                error_type: exec.error_type.map(str::to_owned),
            });
        }
        fn record_guardrail_bypass(&self, reason: &str) {
            self.bypasses.lock().unwrap().push(reason.to_owned());
        }
    }

    impl RecordingSink {
        fn take(&self) -> Vec<Recorded> {
            std::mem::take(&mut self.execs.lock().unwrap())
        }

        fn bypasses(&self) -> Vec<String> {
            self.bypasses.lock().unwrap().clone()
        }
    }

    fn sinked_chain(
        members: Vec<(String, Arc<dyn Guardrail>)>,
        applied: Vec<AppliedGuardrail>,
    ) -> (GuardrailChain, Arc<RecordingSink>) {
        let sink = Arc::new(RecordingSink::default());
        let chain = GuardrailChain::new_with_applied_all(members, applied)
            .with_metrics_sink(Some(sink.clone()));
        (chain, sink)
    }

    fn applied_kw() -> AppliedGuardrail {
        AppliedGuardrail {
            kind: "keyword".to_owned(),
            hook: "both".to_owned(),
        }
    }

    #[test]
    fn monitor_metric_keeps_a_later_failure_tag() {
        let hits = vec![
            GuardrailMonitorHit {
                guardrail_name: "policy".to_owned(),
                hook: "input".to_owned(),
                action: "would_block".to_owned(),
                reason: "keyword_would_block".to_owned(),
                error_type: String::new(),
                counts: Default::default(),
            },
            GuardrailMonitorHit {
                guardrail_name: "runtime".to_owned(),
                hook: "input".to_owned(),
                action: "would_block".to_owned(),
                reason: "custom_would_block:custom_timeout".to_owned(),
                error_type: "custom_timeout".to_owned(),
                counts: Default::default(),
            },
        ];

        assert_eq!(
            classify_execution(&GuardrailVerdict::Allow, false, &hits),
            ("would_block", Some("custom_timeout")),
        );
    }

    /// Every member consulted by a fold is recorded with its row name, the
    /// `kind` from the 1:1 applied metadata, the fold's phase, and the
    /// enforced result — including the member that short-circuits and the
    /// members before it.
    #[tokio::test]
    async fn sink_records_each_member_with_name_kind_phase_result() {
        let (chain, sink) = sinked_chain(
            vec![
                (
                    "pass-through".to_owned(),
                    Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal(
                        "never-matches",
                    )])) as Arc<dyn Guardrail>,
                ),
                (
                    "block-secrets".to_owned(),
                    Arc::new(KeywordBlocklist::new(vec![KeywordRule::literal("AKIA")])),
                ),
            ],
            vec![applied_kw(), applied_kw()],
        );

        assert!(chain
            .check_input_observed(&req("here is AKIAEXAMPLE"))
            .await
            .0
            .is_block());
        assert_eq!(
            sink.take(),
            vec![
                Recorded {
                    guardrail: "pass-through".to_owned(),
                    kind: "keyword".to_owned(),
                    phase: "input",
                    result: "allowed",
                    error_type: None,
                },
                Recorded {
                    guardrail: "block-secrets".to_owned(),
                    kind: "keyword".to_owned(),
                    phase: "input",
                    result: "blocked",
                    error_type: None,
                },
            ],
        );

        // Output fold records phase="output"; a member AFTER the block is
        // not consulted, so it must not be recorded.
        assert!(chain
            .check_output_observed(&resp("the AKIA"))
            .await
            .0
            .is_block());
        let records = sink.take();
        assert_eq!(records.len(), 2);
        assert!(records.iter().all(|r| r.phase == "output"));
    }

    /// A fail-open member's `Bypass` records `result=bypassed` with the
    /// bounded failure tag as `error_type`.
    #[tokio::test]
    async fn sink_records_bypass_with_error_type() {
        struct AlwaysBypass;
        #[async_trait]
        impl Guardrail for AlwaysBypass {
            fn name(&self) -> &'static str {
                "always-bypass"
            }
            async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
                GuardrailVerdict::Bypass {
                    reason: "lakera_timeout".into(),
                }
            }
        }
        let (chain, sink) = sinked_chain(
            vec![("remote".to_owned(), Arc::new(AlwaysBypass) as _)],
            vec![AppliedGuardrail {
                kind: "lakera".to_owned(),
                hook: "both".to_owned(),
            }],
        );
        assert!(chain.check_input_observed(&req("hi")).await.0.is_bypass());
        assert_eq!(
            sink.take(),
            vec![Recorded {
                guardrail: "remote".to_owned(),
                kind: "lakera".to_owned(),
                phase: "input",
                result: "bypassed",
                error_type: Some("lakera_timeout".to_owned()),
            }],
        );
    }

    /// The segment pass records its members too: a mask records
    /// `result=masked`; the non-segment fold must NOT also record a
    /// zero-length "allowed" execution for the same member.
    #[tokio::test]
    async fn sink_records_segment_mask_and_skips_segment_members_in_non_segment_fold() {
        let (chain, sink) = sinked_chain(
            vec![
                (
                    "seg-masker".to_owned(),
                    Arc::new(StubSegments {
                        verdict: GuardrailVerdict::Allow,
                        mask: true,
                    }) as Arc<dyn Guardrail>,
                ),
                ("kw".to_owned(), Arc::new(BlobBlocks("never-matches"))),
            ],
            vec![
                AppliedGuardrail {
                    kind: "bedrock".to_owned(),
                    hook: "both".to_owned(),
                },
                applied_kw(),
            ],
        );

        // Non-segment pass: only the blob member records.
        let (v, _) = chain.check_input_non_segment_observed(&req("clean")).await;
        assert_eq!(v, GuardrailVerdict::Allow);
        assert_eq!(
            sink.take(),
            vec![Recorded {
                guardrail: "kw".to_owned(),
                kind: "keyword".to_owned(),
                phase: "input",
                result: "allowed",
                error_type: None,
            }],
        );

        // Segment pass: only the segment member records, as masked.
        let out = chain.moderate_input_segments(&["hello".to_owned()]).await;
        assert_eq!(out.verdict, GuardrailVerdict::Allow);
        assert_eq!(
            sink.take(),
            vec![Recorded {
                guardrail: "seg-masker".to_owned(),
                kind: "bedrock".to_owned(),
                phase: "input",
                result: "masked",
                error_type: None,
            }],
        );
    }

    /// A chain with no sink attached records nothing and behaves
    /// identically — the default for test-built chains.
    #[tokio::test]
    async fn no_sink_is_a_no_op() {
        let chain = GuardrailChain::new(vec![Arc::new(KeywordBlocklist::new(vec![
            KeywordRule::literal("AKIA"),
        ]))]);
        assert!(chain.check_input(&req("AKIA")).await.is_block());
    }

    /// A member attached to one hook, answering Allow everywhere — what
    /// every kind returns on a hook it is not attached to.
    struct Hooked {
        input: bool,
        output: bool,
        segments: bool,
        local: bool,
    }

    #[async_trait]
    impl Guardrail for Hooked {
        fn name(&self) -> &'static str {
            "hooked"
        }
        fn runs_on_input(&self) -> bool {
            self.input
        }
        fn runs_on_output(&self) -> bool {
            self.output
        }
        fn moderates_segments(&self) -> bool {
            self.segments
        }
        fn checks_local_segments(&self) -> bool {
            self.local
        }
        async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
            GuardrailVerdict::Allow
        }
    }

    /// A member leaves an execution record only on the hooks it is attached
    /// to, through every fold that records one: a single-hook row must not
    /// put zero-length `allowed` samples on the other phase's series.
    #[tokio::test]
    async fn a_member_records_only_on_the_hooks_it_is_attached_to() {
        let hooked = |name: &str, input, output, segments, local| {
            (
                name.to_owned(),
                Arc::new(Hooked {
                    input,
                    output,
                    segments,
                    local,
                }) as Arc<dyn Guardrail>,
            )
        };
        let (chain, sink) = sinked_chain(
            vec![
                hooked("in", true, false, false, false),
                hooked("out", false, true, false, false),
                hooked("both", true, true, false, false),
                hooked("seg-in", true, false, true, false),
                hooked("local-out", false, true, false, true),
            ],
            Vec::new(),
        );
        let seen = |phase: &str| {
            sink.take()
                .into_iter()
                .map(|r| {
                    assert_eq!(r.phase, phase, "{r:?}");
                    r.guardrail
                })
                .collect::<Vec<_>>()
        };
        let (r, o) = (req("clean"), resp("clean"));
        let segs = [ScanSegment {
            text: "clean".to_owned(),
            role: crate::SegmentRole::Rewritable,
            in_latest_turn: true,
            message: crate::MessageRef::default(),
        }];
        let texts = ["clean".to_owned()];

        chain.check_input(&r).await;
        assert_eq!(seen("input"), ["in", "both", "seg-in"]);
        chain.check_input_observed(&r).await;
        assert_eq!(seen("input"), ["in", "both", "seg-in"]);
        chain.check_input_unmaskable_observed(&r).await;
        assert_eq!(seen("input"), ["in", "both", "seg-in"]);
        chain.check_input_non_segment(&r).await;
        assert_eq!(seen("input"), ["in", "both"]);
        chain.check_input_non_segment_observed(&r).await;
        assert_eq!(seen("input"), ["in", "both"]);
        chain.moderate_input_segments(&texts).await;
        assert_eq!(seen("input"), ["seg-in"]);
        chain.check_local_segments(&segs, true);
        assert!(seen("input").is_empty());

        chain.check_output(&o).await;
        assert_eq!(seen("output"), ["out", "both", "local-out"]);
        chain.check_output_observed(&o).await;
        assert_eq!(seen("output"), ["out", "both", "local-out"]);
        chain.check_output_unmaskable_observed(&o).await;
        assert_eq!(seen("output"), ["out", "both", "local-out"]);
        chain.check_output_non_segment(&o).await;
        assert_eq!(seen("output"), ["out", "both"]);
        chain.check_output_non_segment_observed(&o).await;
        assert_eq!(seen("output"), ["out", "both"]);
        chain.moderate_output_segments(&texts).await;
        assert!(seen("output").is_empty());
        chain.check_local_segments(&segs, false);
        assert_eq!(seen("output"), ["local-out"]);
    }
}
