//! Application helpers for PII redaction (#932 / AISIX-Cloud#932).
//!
//! `aisix-guardrails` owns detection and the text→text rewrite
//! ([`Guardrail::redact_input_text`] / [`Guardrail::redact_output_text`]);
//! this module owns WHERE the rewrite is applied on each wire shape:
//!
//! - request side: the normalised [`ChatFormat`] (chat/completions), the
//!   Anthropic-native `/v1/messages` body, the `/v1/responses` body, the
//!   legacy completions `prompt`, and embeddings `input` — message text
//!   only, mirroring the scan surface of `check_input`;
//! - response side: [`ChatResponse`] content + tool-call arguments, the
//!   Anthropic-native response JSON, and buffered streamed chunks
//!   (channel-reassembly: a masked span can cross chunk boundaries, so
//!   each content channel is concatenated, rewritten once, and the full
//!   rewritten text re-emitted on the channel's first chunk).
//!
//! Every helper returns per-detector match counts (detector names only,
//! never values) which callers merge into `usage_events
//! .redacted_entity_counts`.
//!
//! The walkers are also the scan surface of the local guardrail kinds
//! (`keyword`, `pii` — #1027): [`moderate_body`] collects what a walker
//! offers and those kinds judge each slot on its own. A slot a walker does
//! not offer is a slot they never judge, so a new scanned field is offered
//! here — rewritable, or through `Guardrail::observe_unrewritable` when it
//! cannot be rewritten.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::ops::Range;

use aisix_gateway::{ChatChunk, ChatFormat, ChatResponse, Logprobs, Role};
use aisix_guardrails::Guardrail;
use futures::future::Either;
use serde_json::Value;

/// detector name → masked-span count. Mirrors
/// `UsageEvent::redacted_entity_counts`.
pub type RedactionCounts = BTreeMap<String, u32>;

/// Merge `from` into `into` (repeated small helper; counts are tiny maps).
pub fn merge_counts(into: &mut RedactionCounts, from: RedactionCounts) {
    for (k, v) in from {
        *into.entry(k).or_insert(0) += v;
    }
}

/// Which side's redactor to run, and — on the request side — which part of
/// the conversation the text belongs to. The two sides can be configured
/// independently (`hook_point`), so every JSON-walking helper takes this
/// rather than hardcoding one.
///
/// The request side splits because a guardrail row may carry
/// `input_messages: latest_turn`, which narrows it to the part of the
/// conversation the model has not answered yet. Carrying the split in this
/// type rather than in a parallel argument is what makes it total: every
/// slot a walker offers has to name which half it is in, and the compiler
/// asks the question at each new one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Request text inside the latest-turn window: this turn's user
    /// message and the tool results answering it. Every input guardrail
    /// reads it. Also the direction a caller names for a whole-request
    /// pass, and the only one the single-input surfaces ever use.
    Input,
    /// Request text the model has already replied to, plus every system
    /// message. Only rows left on `input_messages: all` read it.
    InputHistory,
    Output,
    /// Response text restating a slot the walk already offered — a
    /// Responses stream's aggregate events repeat its deltas. Rewritten
    /// like [`Direction::Output`]; a collector records it as
    /// [`aisix_guardrails::SegmentRole::Echo`] so it is counted once.
    OutputEcho,
}

impl Direction {
    /// Request side, either window.
    pub fn is_input(self) -> bool {
        matches!(self, Direction::Input | Direction::InputHistory)
    }

    /// The request-side direction for a slot, given whether it sits inside
    /// the latest-turn window.
    fn input_window(in_latest_turn: bool) -> Self {
        if in_latest_turn {
            Direction::Input
        } else {
            Direction::InputHistory
        }
    }
}

fn redact_str(
    chain: &dyn Guardrail,
    dir: Direction,
    text: &str,
) -> Option<aisix_guardrails::Redaction> {
    match dir {
        Direction::Input => chain.redact_input_text_in_turn(text, true),
        Direction::InputHistory => chain.redact_input_text_in_turn(text, false),
        Direction::Output => chain.redact_output_text(text),
        Direction::OutputEcho => chain.redact_output_echo(text),
    }
}

// ─── Remote segment moderation (kind=bedrock mask write-back) ────────────────
//
// A Bedrock guardrail whose PII action is ANONYMIZE returns the masked
// replacement text from the SAME `ApplyGuardrail` call that yields the
// verdict — an async, whole-request rewrite that can't implement the sync
// per-field redact contract above. The bridge works in three walker
// passes over one wire body, all using the SAME wire-shape walker so slot
// enumeration order is identical by construction:
//
//   1. collect: a probe guardrail records every text slot the walker
//      offers (rewriting nothing);
//   2. one remote call: the chain's segment fold sends the slots as one
//      content block each and returns verdict + positionally-aligned
//      masked texts;
//   3. apply: a second probe guardrail replaces slot i with masked[i].
//
// Call sites pair this with `check_*_non_segment` so a segment-moderating
// member is consulted exactly once per hook. The endpoints whose texts are
// no conversation (embeddings, rerank, images, audio) run the same passes
// through [`screen_request_body`]. A call site with nothing to write a mask back to
// (passthrough, jobs, realtime, videos) asks `check_*_unmaskable_observed`,
// which releases the content and records the mask.

/// Marker count key [`SegmentApplier`] attaches to each rewritten slot.
/// Several walkers discard a rewrite whose counts are empty (their
/// "did anything change" gate); the marker makes those gates fire. It is
/// never surfaced: [`moderate_body`] discards the apply-walk's returned
/// counts and reports the provider's entity counts instead.
const SEGMENT_APPLY_MARKER: &str = "__segment_apply__";

/// Pass-1 probe: records every text slot the walker offers, with the
/// latest-turn window each one belongs to, plus the slots the walker
/// judges without rewriting (object keys, tool names). Never rewrites, so
/// the body is bit-identical after the collect walk.
#[derive(Default)]
struct SegmentCollector {
    segments: std::sync::Mutex<Vec<aisix_guardrails::ScanSegment>>,
    message: std::sync::Mutex<aisix_guardrails::MessageRef>,
}

impl SegmentCollector {
    /// Everything collected, in walk order.
    fn take(&self) -> Vec<aisix_guardrails::ScanSegment> {
        std::mem::take(&mut *self.segments.lock().expect("collector poisoned"))
    }

    fn push(&self, text: &str, role: aisix_guardrails::SegmentRole, in_latest_turn: bool) {
        self.segments
            .lock()
            .expect("collector poisoned")
            .push(aisix_guardrails::ScanSegment {
                text: text.to_owned(),
                role,
                in_latest_turn,
                message: *self.message.lock().expect("collector poisoned"),
            });
    }

    fn record(&self, text: &str, in_latest_turn: bool) -> Option<aisix_guardrails::Redaction> {
        self.push(
            text,
            aisix_guardrails::SegmentRole::Rewritable,
            in_latest_turn,
        );
        None
    }
}

impl Guardrail for SegmentCollector {
    fn name(&self) -> &'static str {
        "segment-collector"
    }
    fn redacts_input(&self) -> bool {
        true
    }
    fn redacts_output(&self) -> bool {
        true
    }
    fn redact_input_text(&self, text: &str) -> Option<aisix_guardrails::Redaction> {
        self.record(text, true)
    }
    // The window arrives here and nowhere else: `redact_str` routes every
    // request-side slot through this method, so overriding the plain one
    // alone would collect the text and lose which half it came from.
    fn redact_input_text_in_turn(
        &self,
        text: &str,
        in_latest_turn: bool,
    ) -> Option<aisix_guardrails::Redaction> {
        self.record(text, in_latest_turn)
    }
    fn redact_output_text(&self, text: &str) -> Option<aisix_guardrails::Redaction> {
        self.record(text, true)
    }
    fn observe_unrewritable(
        &self,
        text: &str,
        role: aisix_guardrails::SegmentRole,
        in_latest_turn: bool,
    ) {
        self.push(text, role, in_latest_turn);
    }
    fn redact_output_echo(&self, text: &str) -> Option<aisix_guardrails::Redaction> {
        self.push(text, aisix_guardrails::SegmentRole::Echo, true);
        None
    }
    fn enter_message(&self, message: aisix_guardrails::MessageRef) {
        *self.message.lock().expect("collector poisoned") = message;
    }
}

/// The segments `walk` offers, collected without rewriting anything — for
/// a call site with no held body to hand [`moderate_body`], which builds
/// the slots itself ([`moderate_body_local_given`]).
pub fn collect_segments(walk: impl FnOnce(&dyn Guardrail)) -> Vec<aisix_guardrails::ScanSegment> {
    let collector = SegmentCollector::default();
    walk(&collector);
    collector.take()
}

/// Offer a slot the walker judges but never rewrites. Empty text is
/// skipped, like an empty rewritable slot.
pub(crate) fn offer_unrewritable(
    chain: &dyn Guardrail,
    dir: Direction,
    text: &str,
    role: aisix_guardrails::SegmentRole,
) {
    if !text.is_empty() {
        chain.observe_unrewritable(text, role, dir != Direction::InputHistory);
    }
}

/// A tool name is structural — masking it would break the call it
/// identifies — so it is judged and forwarded: a block rule refuses, a
/// mask hit passes and is reported.
pub(crate) fn offer_tool_name(chain: &dyn Guardrail, dir: Direction, name: Option<&Value>) {
    if let Some(name) = name.and_then(Value::as_str) {
        offer_unrewritable(chain, dir, name, aisix_guardrails::SegmentRole::Unwritable);
    }
}

/// A parameter name or number of structured arguments the walker reads
/// apart from the document that carries it: judged as a
/// [`aisix_guardrails::SegmentRole::Unwritable`], never rewritten.
pub(crate) fn offer_label(chain: &dyn Guardrail, dir: Direction, text: &str) {
    offer_unrewritable(chain, dir, text, aisix_guardrails::SegmentRole::Unwritable);
}

/// Pass-3 probe: replaces the i-th offered slot with `masked[i]`.
/// Positional by construction — the walker offers slots in the same
/// order the collector recorded them (same walker, same body state).
struct SegmentApplier {
    state: std::sync::Mutex<ApplierState>,
}

struct ApplierState {
    masked: Vec<String>,
    cursor: usize,
}

impl SegmentApplier {
    fn new(masked: Vec<String>) -> Self {
        Self {
            state: std::sync::Mutex::new(ApplierState { masked, cursor: 0 }),
        }
    }

    fn apply(&self, original: &str) -> Option<aisix_guardrails::Redaction> {
        let mut st = self.state.lock().expect("applier poisoned");
        let i = st.cursor;
        st.cursor += 1;
        match st.masked.get(i) {
            Some(m) if m != original => Some(aisix_guardrails::Redaction {
                text: m.clone(),
                counts: std::iter::once((SEGMENT_APPLY_MARKER.to_owned(), 1)).collect(),
            }),
            _ => None,
        }
    }

    /// Warn when the apply walk offered a different slot count than the
    /// mask carries — the extra/missing slots kept their originals (the
    /// per-slot `get` above never misassigns), this is diagnostics only.
    fn warn_if_misaligned(&self) {
        let st = self.state.lock().expect("applier poisoned");
        if st.cursor != st.masked.len() {
            tracing::warn!(
                offered = st.cursor,
                masked = st.masked.len(),
                "segment apply walk drifted from collect walk; \
                 unmatched slots kept their original text",
            );
        }
    }
}

impl Guardrail for SegmentApplier {
    fn name(&self) -> &'static str {
        "segment-applier"
    }
    fn redacts_input(&self) -> bool {
        true
    }
    fn redacts_output(&self) -> bool {
        true
    }
    fn redact_input_text(&self, text: &str) -> Option<aisix_guardrails::Redaction> {
        self.apply(text)
    }
    fn redact_output_text(&self, text: &str) -> Option<aisix_guardrails::Redaction> {
        self.apply(text)
    }
}

/// Complete one hook's moderation over a wire body, for a streamed relay that
/// has run the `check_*_non_segment` fold itself (every other call site goes
/// through [`Screening::run`]): fold the already-run
/// `check_*_non_segment` verdict with the two segment passes, both fed by
/// ONE collect walk of `walk`:
///
/// - the local pass (`keyword`, `pii`, #1027) judges each collected slot on
///   its own — the same slots the sync mask pass rewrites, so a block, a
///   monitor `would_mask` and an enforced mask cannot disagree;
/// - the remote segment pass (Bedrock, Presidio, Lakera, Aliyun AI,
///   custom) moderates the same slots and its masked replacements are
///   written back through `walk`; the provider's entity counts merge into
///   `counts_out` (names only — #932 no-leak). The rewritable slots come
///   first, then what is judged but never rewritten: signed thinking text,
///   and the parameter names, numbers and tool names of tool calls
///   ([`Guardrail::moderate_marked_segments`] settles a mask on those).
///
/// Nothing runs when the check already blocked (the request is dead —
/// don't burn a provider call), and each pass is skipped when the chain
/// has no member for it.
///
/// `model` is the model the request addressed, exactly as the check pass
/// saw it in `ChatFormat::model`, so a segment member that exposes it (a
/// `custom` script's `ctx.model`) reads the same value on either pass.
/// Input only: the output hook passes `None`.
pub async fn moderate_body(
    chain: &dyn Guardrail,
    dir: Direction,
    model: Option<&str>,
    non_segment_verdict: aisix_guardrails::GuardrailVerdict,
    counts_out: &mut RedactionCounts,
    monitor_hits_out: &mut Vec<aisix_core::models::GuardrailMonitorHit>,
    walk: impl FnMut(&dyn Guardrail) -> RedactionCounts,
) -> aisix_guardrails::GuardrailVerdict {
    moderate_body_inner(
        chain,
        dir,
        model,
        non_segment_verdict,
        counts_out,
        monitor_hits_out,
        Vec::new(),
        LocalSegments::Walk(Vec::new()),
        false,
        walk,
    )
    .await
}

/// [`moderate_body`] judging `segments`, when given, INSTEAD of what
/// `walk` offers — for a live-forwarded stream, where the walk can only
/// offer the flattened text, while the call site can rebuild the slots the
/// buffered branch's mask walker would rewrite. Nothing is written back
/// then: the body is already sent.
#[allow(clippy::too_many_arguments)]
pub async fn moderate_body_local_given(
    chain: &dyn Guardrail,
    dir: Direction,
    model: Option<&str>,
    non_segment_verdict: aisix_guardrails::GuardrailVerdict,
    counts_out: &mut RedactionCounts,
    monitor_hits_out: &mut Vec<aisix_core::models::GuardrailMonitorHit>,
    segments: Option<Vec<aisix_guardrails::ScanSegment>>,
    walk: impl FnMut(&dyn Guardrail) -> RedactionCounts,
) -> aisix_guardrails::GuardrailVerdict {
    moderate_body_inner(
        chain,
        dir,
        model,
        non_segment_verdict,
        counts_out,
        monitor_hits_out,
        Vec::new(),
        segments.map_or(LocalSegments::Walk(Vec::new()), LocalSegments::Given),
        false,
        walk,
    )
    .await
}

/// Where the passes take their segments from.
enum LocalSegments {
    /// The collect walk, plus these for the local pass.
    Walk(Vec<aisix_guardrails::ScanSegment>),
    /// These alone, for both passes.
    Given(Vec<aisix_guardrails::ScanSegment>),
}

/// A body as the members that read it as one text are given it.
// Lives for one check, and is borrowed in the usual case.
#[allow(clippy::large_enum_variant)]
pub(crate) enum WholeText<'a> {
    Request(Cow<'a, ChatFormat>),
    Response(Cow<'a, ChatResponse>),
}

impl WholeText<'static> {
    /// A request body no longer read as its protocol, whole.
    pub(crate) fn raw_request(model: &str, body: &Value) -> Self {
        Self::Request(Cow::Owned(ChatFormat::new(
            model,
            vec![aisix_gateway::ChatMessage::user(body.to_string())],
        )))
    }
}

/// The whole-text view of a Messages request: `parsed` until a mask has
/// changed `body`.
pub(crate) fn anthropic_whole_text<'a>(
    body: &Value,
    parsed: &'a ChatFormat,
    rewritten: bool,
) -> WholeText<'a> {
    if !rewritten {
        return WholeText::Request(Cow::Borrowed(parsed));
    }
    match aisix_provider_anthropic::parse_inbound_request_for_scan(body) {
        Ok(chat) => WholeText::Request(Cow::Owned(chat)),
        Err(_) => WholeText::raw_request(&parsed.model, body),
    }
}

pub(crate) fn chat_response_whole_text(resp: &ChatResponse, _rewritten: bool) -> WholeText<'_> {
    WholeText::Response(Cow::Borrowed(resp))
}

/// A signed reasoning text of a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedText {
    pub text: String,
    /// See [`aisix_guardrails::ScanSegment::in_latest_turn`].
    pub in_latest_turn: bool,
    /// The place of its message, as the walk over the same body gives it to
    /// [`Guardrail::enter_message`].
    pub at: usize,
}

/// What a chain run by [`Screening::run`] decided.
pub(crate) struct Screened {
    pub verdict: aisix_guardrails::GuardrailVerdict,
    /// A mask was written into the body. Not to be read off the counts: a
    /// service may rewrite without naming anything.
    pub rewritten: bool,
}

/// One hook of a chain over a body it can rewrite.
pub(crate) struct Screening<'a> {
    pub chain: &'a dyn Guardrail,
    pub dir: Direction,
    /// See [`moderate_body`].
    pub model: Option<&'a str>,
    /// Signed reasoning texts: judged like a slot the walk offers, and never
    /// rewritten, since the signature covers them. The walk cannot carry
    /// them, because it is also what writes a mask back.
    pub signed: Vec<SignedText>,
    /// Texts only the local kinds judge here, because no frame of the body
    /// carries them: what a held stream excised and will never release. The
    /// whole text carries them for the kinds that read it.
    pub unreleased: Vec<aisix_guardrails::ScanSegment>,
    /// The body's texts are no conversation and may be thousands
    /// ([`Guardrail::moderate_joined_segments`]).
    pub joined: bool,
    pub redactions: &'a mut RedactionCounts,
    pub monitor_hits: &'a mut Vec<aisix_core::models::GuardrailMonitorHit>,
}

impl<'a> Screening<'a> {
    /// Run the chain's members over `body` in chain order: a block ends it, so
    /// no later member runs or calls its service, and a mask is written into
    /// `body` before the next member reads it.
    ///
    /// `whole` renders `body` as one text, told whether a mask has changed it
    /// since the call. `walk` rewrites the body's text slots with the
    /// guardrail it is given and returns the counts.
    pub(crate) fn run<'s, B, W, M>(
        self,
        body: &'s mut B,
        whole: W,
        walk: M,
    ) -> impl Future<Output = Screened> + use<'a, 's, B, W, M>
    where
        W: for<'b> FnMut(&'b B, bool) -> WholeText<'b>,
        M: FnMut(&dyn Guardrail, &mut B) -> RedactionCounts,
    {
        if self.chain.is_empty() {
            return Either::Left(std::future::ready(Screened {
                verdict: aisix_guardrails::GuardrailVerdict::Allow,
                rewritten: false,
            }));
        }
        Either::Right(Box::pin(self.run_steps(body, whole, walk)))
    }

    async fn run_steps<B>(
        self,
        body: &mut B,
        mut whole: impl for<'b> FnMut(&'b B, bool) -> WholeText<'b>,
        mut walk: impl FnMut(&dyn Guardrail, &mut B) -> RedactionCounts,
    ) -> Screened {
        let input = self.dir.is_input();
        let mut screened = Screened {
            verdict: aisix_guardrails::GuardrailVerdict::Allow,
            rewritten: false,
        };
        let steps = self.chain.steps(input);
        for step in in_steps(self.chain, &steps) {
            let verdict = if step.judges_whole_text(input) {
                let (verdict, hits) = match whole(body, screened.rewritten) {
                    WholeText::Request(req) => step.check_input_non_segment_observed(&req).await,
                    WholeText::Response(resp) => {
                        step.check_output_non_segment_observed(&resp).await
                    }
                };
                self.monitor_hits.extend(hits);
                verdict
            } else {
                aisix_guardrails::GuardrailVerdict::Allow
            };
            let mut write = |g: &dyn Guardrail| {
                let counts = walk(g, body);
                screened.rewritten |= !counts.is_empty();
                counts
            };
            let verdict = moderate_body_inner(
                step,
                self.dir,
                self.model,
                verdict,
                self.redactions,
                self.monitor_hits,
                self.signed.clone(),
                LocalSegments::Walk(self.unreleased.clone()),
                self.joined,
                &mut write,
            )
            .await;
            let blocked = verdict.is_block();
            let redacts = if input {
                step.redacts_input()
            } else {
                step.redacts_output()
            };
            if redacts && !blocked {
                merge_counts(self.redactions, write(step));
            }
            screened.verdict = std::mem::replace(
                &mut screened.verdict,
                aisix_guardrails::GuardrailVerdict::Allow,
            )
            .merged_with(verdict);
            if blocked {
                break;
            }
        }
        screened
    }
}

/// The steps of `chain` to run one after the other, `steps` being
/// [`Guardrail::steps`] of it.
pub(crate) fn in_steps<'a>(
    chain: &'a dyn Guardrail,
    steps: &'a [std::sync::Arc<dyn Guardrail>],
) -> impl Iterator<Item = &'a dyn Guardrail> {
    steps
        .is_empty()
        .then_some(chain)
        .into_iter()
        .chain(steps.iter().map(|step| step.as_ref()))
}

/// Run a chain over the request of an endpoint that is no conversation
/// (embeddings, rerank, images, audio). `whole` must carry the texts `walk`
/// offers.
pub(crate) async fn screen_request_body<B>(
    chain: &aisix_guardrails::GuardrailChain,
    model: &str,
    body: &mut B,
    redactions: &mut RedactionCounts,
    monitor_hits: &mut Vec<aisix_core::models::GuardrailMonitorHit>,
    whole: impl Fn(&B) -> ChatFormat,
    walk: impl FnMut(&dyn Guardrail, &mut B) -> RedactionCounts,
) -> aisix_guardrails::GuardrailVerdict {
    Screening {
        chain,
        dir: Direction::Input,
        model: Some(model),
        signed: Vec::new(),
        unreleased: Vec::new(),
        joined: true,
        redactions,
        monitor_hits,
    }
    .run(
        body,
        |body, _| WholeText::Request(Cow::Owned(whole(body))),
        walk,
    )
    .await
    .verdict
}

/// Run a chain's output hook over a response held whole.
pub(crate) async fn screen_response<B>(
    chain: &dyn Guardrail,
    body: &mut B,
    redactions: &mut RedactionCounts,
    monitor_hits: &mut Vec<aisix_core::models::GuardrailMonitorHit>,
    whole: impl for<'b> FnMut(&'b B, bool) -> WholeText<'b>,
    walk: impl FnMut(&dyn Guardrail, &mut B) -> RedactionCounts,
) -> Screened {
    Screening {
        chain,
        dir: Direction::Output,
        model: None,
        signed: Vec::new(),
        unreleased: Vec::new(),
        joined: false,
        redactions,
        monitor_hits,
    }
    .run(body, whole, walk)
    .await
}

#[allow(clippy::too_many_arguments)]
async fn moderate_body_inner(
    chain: &dyn Guardrail,
    dir: Direction,
    model: Option<&str>,
    non_segment_verdict: aisix_guardrails::GuardrailVerdict,
    counts_out: &mut RedactionCounts,
    monitor_hits_out: &mut Vec<aisix_core::models::GuardrailMonitorHit>,
    scan_only: Vec<SignedText>,
    local: LocalSegments,
    joined: bool,
    mut walk: impl FnMut(&dyn Guardrail) -> RedactionCounts,
) -> aisix_guardrails::GuardrailVerdict {
    use aisix_guardrails::{ScanSegment, SegmentMark, SegmentRole};

    let runs = if dir.is_input() {
        chain.runs_on_input()
    } else {
        chain.runs_on_output()
    };
    if !runs {
        return non_segment_verdict;
    }
    let has_local = chain.checks_local_segments();
    let remote = chain.moderates_segments();
    if non_segment_verdict.is_block() || !(has_local || remote) {
        return non_segment_verdict;
    }
    let mut verdict = non_segment_verdict;
    // Both passes run even with zero collected slots. "Nothing to scan" is
    // not "nothing to decide": a segment-moderating member may hold a
    // verdict that does not depend on the text (a `kind: custom` policy
    // script), and skipping the pass turned an operator's block rule into
    // a silent allow on any request whose scannable slots were all empty.
    // Every member that needs a remote call short-circuits empty input
    // itself (bedrock/lakera/presidio/aliyun all refuse empty content), so
    // consulting the chain here costs no provider round-trip.
    let (mut collected, local_extra) = match local {
        LocalSegments::Given(segments) => (segments, None),
        LocalSegments::Walk(extra) => (collect_segments(|g| drop(walk(g))), Some(extra)),
    };
    // Given segments describe a body already sent, which no mask reaches.
    let writes_back = local_extra.is_some();
    if has_local {
        // The remote pass below is the only other reader.
        let mut segments = if remote {
            collected.clone()
        } else {
            std::mem::take(&mut collected)
        };
        if let Some(extra) = local_extra {
            segments.extend(scan_only.iter().map(|signed| ScanSegment {
                text: signed.text.clone(),
                role: SegmentRole::Unwritable,
                in_latest_turn: signed.in_latest_turn,
                message: aisix_guardrails::MessageRef::default(),
            }));
            segments.extend(extra);
        }
        let (local_verdict, mut hits) = chain.check_local_segments(&segments, dir.is_input());
        monitor_hits_out.append(&mut hits);
        verdict = verdict.merged_with(local_verdict);
        if verdict.is_block() {
            return verdict;
        }
    }
    if !remote {
        return verdict;
    }
    let mark = |s: &ScanSegment| SegmentMark {
        signed: false,
        role: s.role,
        in_latest_turn: s.in_latest_turn,
        message: s.message,
    };
    let mut texts: Vec<String> = Vec::with_capacity(collected.len());
    let mut marks: Vec<SegmentMark> = Vec::with_capacity(collected.len());
    let mut unwritable = Vec::new();
    let mut offered = std::collections::HashSet::new();
    // Which of `texts` each writable slot is judged as. An echo of a text
    // already there is judged once and takes that text's rewrite.
    let mut slots: Vec<usize> = Vec::with_capacity(collected.len());
    let mut sent: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for s in collected {
        // Nothing is written back, so a text the stream restates (its deltas,
        // then each event repeating them whole) is read once.
        if !writes_back {
            let seen = !offered.insert(s.text.clone());
            if seen && s.role == SegmentRole::Echo {
                continue;
            }
        }
        match s.role {
            SegmentRole::Rewritable | SegmentRole::Echo => {
                if writes_back && !dir.is_input() {
                    if s.role == SegmentRole::Echo {
                        if let Some(&at) = sent.get(&s.text) {
                            slots.push(at);
                            continue;
                        }
                    }
                    sent.entry(s.text.clone()).or_insert(texts.len());
                }
                slots.push(texts.len());
                marks.push(mark(&s));
                texts.push(s.text);
            }
            SegmentRole::Unwritable | SegmentRole::ScanOnly => unwritable.push(s),
        }
    }
    // Everything past here is judged but unwritable, and follows the
    // writable texts so none of them moves; the apply walk only ever offers
    // the first `writable` texts back.
    let writable = texts.len();
    for signed in scan_only {
        texts.push(signed.text);
        marks.push(SegmentMark {
            signed: true,
            role: SegmentRole::Rewritable,
            in_latest_turn: signed.in_latest_turn,
            message: aisix_guardrails::MessageRef {
                role: Role::Assistant,
                at: signed.at,
            },
        });
    }
    // Arguments repeat their parameter names call after call, and a kind may
    // pay a provider call per text: each distinct one is read once, as of the
    // last message that has it.
    let mut seen: std::collections::HashMap<(String, bool), usize> =
        std::collections::HashMap::new();
    for s in unwritable {
        let m = mark(&s);
        match seen.entry((s.text, s.in_latest_turn)) {
            std::collections::hash_map::Entry::Occupied(at) => {
                marks[*at.get()].message = m.message;
            }
            std::collections::hash_map::Entry::Vacant(at) => {
                texts.push(at.key().0.clone());
                marks.push(m);
                at.insert(texts.len() - 1);
            }
        }
    }
    let mut outcome = if joined {
        chain
            .moderate_joined_segments(&texts, &marks, dir.is_input(), model)
            .await
    } else {
        chain
            .moderate_marked_segments(&texts, &marks, dir.is_input(), model)
            .await
    };
    monitor_hits_out.append(&mut outcome.monitor_hits);
    if !outcome.verdict.is_block() {
        if let Some(mut masked) = outcome.masked {
            // Drop the scan-only tail. The applier is positional and the
            // walk offers only the writable slots, so slots 0..n
            // land correctly either way — this is not what keeps the signed
            // block unwritten (the walk never offering it is). What it
            // buys: without it `warn_if_misaligned` fires on every request
            // that carries a thinking block, reporting a drift that did not
            // happen and training operators to ignore a real one.
            masked.truncate(writable);
            if writes_back {
                let masked = slots
                    .iter()
                    .map_while(|&at| masked.get(at).cloned())
                    .collect();
                let applier = SegmentApplier::new(masked);
                // Marker counts are plumbing (see SEGMENT_APPLY_MARKER) —
                // discard them; the provider counts below are the real ones.
                let _ = walk(&applier);
                applier.warn_if_misaligned();
            }
            merge_counts(counts_out, outcome.counts);
        }
    }
    verdict.merged_with(outcome.verdict)
}

/// Rewrite one owned text field in place. No-op (and no allocation) when
/// nothing matches.
fn apply_to_string(
    chain: &dyn Guardrail,
    dir: Direction,
    field: &mut String,
    counts: &mut RedactionCounts,
) {
    if field.is_empty() {
        return;
    }
    if let Some(r) = redact_str(chain, dir, field) {
        *field = r.text;
        merge_counts(counts, r.counts);
    }
}

/// Replace the token log probabilities an object carries beside a text an
/// output rewrite changed, so a masked value does not come back through
/// them: `empty` is the wire's empty value (`null` where the field is
/// nullable, `[]` where it is an array). An absent or `null` field is left
/// as it is.
pub(crate) fn drop_logprobs_beside(obj: &mut Value, empty: Value) {
    if let Some(slot) = obj.get_mut("logprobs").filter(|v| !v.is_null()) {
        *slot = empty;
    }
}

/// [`apply_to_value_string`] on `obj[key]`, then [`drop_logprobs_beside`]
/// when it changed the text.
fn apply_to_text_beside_logprobs(
    chain: &dyn Guardrail,
    dir: Direction,
    obj: &mut Value,
    key: &str,
    empty: Value,
    counts: &mut RedactionCounts,
) {
    let Some(text) = obj.get_mut(key) else {
        return;
    };
    let before = text.as_str().map(str::to_owned);
    apply_to_value_string(chain, dir, text, counts);
    if before.as_deref() != text.as_str() {
        drop_logprobs_beside(obj, empty);
    }
}

/// Rewrite a `Value::String` in place (helper for JSON-tree walking).
fn apply_to_value_string(
    chain: &dyn Guardrail,
    dir: Direction,
    v: &mut Value,
    counts: &mut RedactionCounts,
) {
    if let Value::String(s) = v {
        if !s.is_empty() {
            if let Some(r) = redact_str(chain, dir, s) {
                *s = r.text;
                merge_counts(counts, r.counts);
            }
        }
    }
}

/// Recursively rewrite every string VALUE in a JSON tree (object values,
/// array elements). Keys and non-string scalars are untouched, so the
/// tree stays structurally valid — a phone number stored as a JSON number
/// is out of scope by design (rewriting it to a mask token would corrupt
/// the document). Each object key and each number is offered as a
/// [`aisix_guardrails::SegmentRole::Unwritable`]: judged, never rewritten.
pub fn redact_value_strings(
    chain: &dyn Guardrail,
    dir: Direction,
    v: &mut Value,
    counts: &mut RedactionCounts,
) {
    match v {
        Value::String(_) => apply_to_value_string(chain, dir, v, counts),
        Value::Array(items) => {
            for item in items {
                redact_value_strings(chain, dir, item, counts);
            }
        }
        Value::Object(map) => {
            for (key, val) in map.iter_mut() {
                offer_unrewritable(chain, dir, key, aisix_guardrails::SegmentRole::Unwritable);
                redact_value_strings(chain, dir, val, counts);
            }
        }
        Value::Number(n) => {
            offer_unrewritable(
                chain,
                dir,
                &n.to_string(),
                aisix_guardrails::SegmentRole::Unwritable,
            );
        }
        _ => {}
    }
}

/// Mask-rewrite an already-assembled OUTPUT text buffer in place — the
/// content-capture accumulator a streaming hold-back path hands to
/// content-capturing exporters (#932 × AISIX-Cloud#947). The wire-side
/// SSE/chunk redaction rewrites only the held bytes released to the client;
/// the capture accumulator collects raw deltas, so without this the exported
/// content would carry PII the client never saw. Counts are deliberately
/// discarded — the wire-side redaction already tallied them, and tallying
/// the same matches again would double-count.
pub fn redact_captured_output(chain: &dyn Guardrail, text: &mut String) {
    let mut discard = RedactionCounts::new();
    apply_to_string(chain, Direction::Output, text, &mut discard);
}

/// Rewrite a JSON-*encoded* string (OpenAI `function.arguments`): parse,
/// walk the string values, splice the masked ones back — so a mask token can't corrupt
/// the embedded document (e.g. a phone number as a JSON number value
/// stays untouched rather than becoming invalid JSON). Falls back to a
/// raw text rewrite when the payload doesn't parse (a provider emitted
/// malformed/partial args — best effort beats leaking).
pub fn redact_json_encoded(
    chain: &dyn Guardrail,
    dir: Direction,
    encoded: &mut String,
    counts: &mut RedactionCounts,
) {
    if encoded.is_empty() {
        return;
    }
    match serde_json::from_str::<Value>(encoded) {
        Ok(mut v) => {
            let mut local = RedactionCounts::new();
            redact_value_strings(chain, dir, &mut v, &mut local);
            if !local.is_empty() {
                let masked = crate::json_splice::apply_edits(encoded.as_bytes(), &v);
                *encoded = String::from_utf8(masked).unwrap_or_else(|_| v.to_string());
                merge_counts(counts, local);
            }
        }
        Err(_) => apply_to_string(chain, dir, encoded, counts),
    }
}

// ─── Request side ────────────────────────────────────────────────────────────

/// Mask the request messages of a normalised [`ChatFormat`] in place:
/// the flat `content` string and the `text` field of typed content
/// blocks — the same surface `check_input` scans (`message_scan_text`).
/// Tool-call arguments and replayed `reasoning_content` are covered too
/// (both reach the upstream verbatim through `extra`), and so are
/// unsigned reasoning content parts (a signed one is judged through
/// [`chat_signed_reasoning_texts`] instead and forwarded unchanged).
/// Returns the merged counts (empty = untouched).
///
/// This list and `message_scan_text`'s must stay equal: a slot the scan
/// reads but this does not is a Mask rule that reports a hit and then
/// dispatches the match unmasked.
pub fn redact_chat_format(chain: &dyn Guardrail, req: &mut ChatFormat) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    let window_from = chat_latest_turn_start(&req.messages);
    for (i, msg) in req.messages.iter_mut().enumerate() {
        let dir = Direction::input_window(i >= window_from && !msg.role.is_instruction());
        chain.enter_message(aisix_guardrails::MessageRef {
            role: msg.role,
            at: i,
        });
        if let Some(content) = msg.content.as_mut() {
            apply_to_string(chain, dir, content, &mut counts);
        }
        if let Some(blocks) = msg.content_blocks.as_mut() {
            for block in blocks {
                if aisix_gateway::chat::text_part_slot(block).is_some() {
                    apply_to_value_string(chain, dir, &mut block["text"], &mut counts);
                }
                // Replayed reasoning written as a content part is masked
                // like `reasoning_content` below — unless a signature
                // covers it: that slot must reach the upstream
                // byte-identical, as a signed Anthropic `thinking` block
                // does (#1104), so it is judged through
                // `chat_signed_reasoning_texts` and never offered here.
                for slot in aisix_gateway::chat::reasoning_part_slots_mut(block) {
                    if !slot.signed {
                        apply_to_value_string(chain, dir, slot.text, &mut counts);
                    }
                }
            }
        }
        // History-replay tool calls: arguments travel to the upstream
        // verbatim through `extra`, so mask them like fresh content.
        if let Some(tool_calls) = msg.extra.get_mut("tool_calls") {
            redact_tool_call_arguments(chain, dir, tool_calls, &mut counts);
        }
        // The legacy spelling of one call, `{name, arguments}` on the message
        // itself.
        if let Some(call) = msg.extra.get_mut("function_call") {
            offer_tool_name(chain, dir, call.get("name"));
            redact_call_arguments(chain, dir, call, &mut counts);
        }
        // Same reason for replayed reasoning: `reasoning_content` is the
        // canonical slot the provider overrides normalise every vendor
        // spelling onto, and it rides `extra` to the upstream untouched.
        // Nothing signs it on this wire, so masking it is safe.
        if let Some(reasoning @ Value::String(_)) = msg.extra.get_mut("reasoning_content") {
            apply_to_value_string(chain, dir, reasoning, &mut counts);
        }
    }
    counts
}

/// Index of the first message inside the latest-turn window: one past the
/// last assistant message, or 0 when the request carries none.
///
/// The wire-level half of `aisix_guardrails::latest_turn_view`, which
/// answers the same question for the CHECK pass over the parsed
/// `ChatFormat`. Both are pinned per protocol by the e2e cases — this one
/// has to exist separately because the mask walkers rewrite raw slots and
/// have no parsed view to index against.
fn chat_latest_turn_start(messages: &[aisix_gateway::ChatMessage]) -> usize {
    let answered = messages
        .iter()
        .rposition(|m| !m.role.is_instruction())
        .unwrap_or(0);
    messages[..answered]
        .iter()
        .rposition(|m| m.role == Role::Assistant)
        .map_or(0, |i| i + 1)
}

/// Mask `function.arguments` (JSON-encoded string) and a custom tool's
/// `custom.input` (free text) on each element of an OpenAI-shaped
/// `tool_calls` array. Names/ids are structural, not content, and stay
/// untouched; the name is still judged (scan-only).
fn redact_tool_call_arguments(
    chain: &dyn Guardrail,
    dir: Direction,
    tool_calls: &mut Value,
    counts: &mut RedactionCounts,
) {
    let Some(items) = tool_calls.as_array_mut() else {
        return;
    };
    for tc in items {
        offer_tool_name(chain, dir, tc.get("function").and_then(|f| f.get("name")));
        if let Some(function) = tc.get_mut("function") {
            redact_call_arguments(chain, dir, function, counts);
        }
        offer_tool_name(chain, dir, tc.get("custom").and_then(|c| c.get("name")));
        if let Some(input) = tc.get_mut("custom").and_then(|c| c.get_mut("input")) {
            apply_to_value_string(chain, dir, input, counts);
        }
    }
}

/// Mask the JSON-encoded `arguments` string of one `{name, arguments}` call.
fn redact_call_arguments(
    chain: &dyn Guardrail,
    dir: Direction,
    call: &mut Value,
    counts: &mut RedactionCounts,
) {
    // Only the bridge sets the mark, on a reply; on a request it would be the
    // caller's own.
    let wrapped = !dir.is_input() && call.get(WRAPPED_INPUT).is_some();
    if let Some(Value::String(s)) = call.get_mut("arguments") {
        let mut owned = std::mem::take(s);
        redact_call_encoded(chain, dir, wrapped, &mut owned, counts);
        *s = owned;
    }
}

/// Set on a chat call's `function` whose arguments are a Responses `custom`
/// tool's freeform input inside the bridge's own wrapper object: the caller
/// receives the input alone, so the wrapper's parameter name is not read.
pub(crate) const WRAPPED_INPUT: &str = "aisix_wrapped_input";

fn redact_call_encoded(
    chain: &dyn Guardrail,
    dir: Direction,
    wrapped: bool,
    encoded: &mut String,
    counts: &mut RedactionCounts,
) {
    use crate::responses_bridge::{
        cut_custom_tool_input, wrap_custom_tool_input, wrapped_custom_tool_input,
    };
    let whole = wrapped
        .then(|| wrapped_custom_tool_input(encoded))
        .flatten();
    let cut = || wrapped.then(|| cut_custom_tool_input(encoded)).flatten();
    let is_whole = whole.is_some();
    let Some(mut input) = whole.or_else(cut) else {
        return redact_json_encoded(chain, dir, encoded, counts);
    };
    let mut local = RedactionCounts::new();
    apply_to_string(chain, dir, &mut input, &mut local);
    if !is_whole {
        // A call that is broken rather than cut short reaches the caller as
        // it is written. Offered either way: every walk offers the same slots.
        let mut raw = encoded.clone();
        let mut echo = RedactionCounts::new();
        apply_to_string(chain, Direction::OutputEcho, &mut raw, &mut echo);
        if local.is_empty() && !echo.is_empty() {
            *encoded = raw;
            merge_counts(counts, echo);
        }
    }
    if !local.is_empty() {
        *encoded = wrap_custom_tool_input(&input);
        merge_counts(counts, local);
    }
}

/// Mask an Anthropic-native `/v1/messages` request body in place:
/// `system` (string or text blocks) and `messages[].content` (string or
/// blocks — `text` and `document` blocks and nested `tool_result` content).
/// `tool_use` input objects in history are walked as JSON strings, and
/// `mcp_tool_use` / `mcp_tool_result` blocks as `tool_use` / `tool_result`.
pub fn redact_anthropic_request(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    // The top-level `system` prompt is never in the window.
    if let Some(system) = body.get_mut("system") {
        chain.enter_message(aisix_guardrails::MessageRef {
            role: Role::System,
            at: 0,
        });
        redact_anthropic_content(chain, Direction::InputHistory, system, &mut counts);
    }
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
        let window_from = anthropic_latest_turn_start(messages);
        for (i, msg) in messages.iter_mut().enumerate() {
            // A `role: "system"` entry is not in the Anthropic spec but
            // Claude Code sends it (#597); it is a system message wherever
            // it sits, so it stays out of the window like the field above.
            let is_system = msg.get("role").and_then(Value::as_str) == Some("system");
            let dir = Direction::input_window(i >= window_from && !is_system);
            let role = match msg.get("role").and_then(Value::as_str) {
                Some("system") => Role::System,
                Some("assistant") => Role::Assistant,
                _ => Role::User,
            };
            let at = i + 1;
            chain.enter_message(aisix_guardrails::MessageRef { role, at });
            match msg.get_mut("content") {
                Some(Value::Array(blocks)) => {
                    for block in blocks {
                        // A tool's answer rides the caller's message here.
                        let role = match block.get("type").and_then(Value::as_str) {
                            Some("tool_result" | "mcp_tool_result") => Role::Tool,
                            _ => role,
                        };
                        chain.enter_message(aisix_guardrails::MessageRef { role, at });
                        redact_anthropic_block(chain, dir, block, &mut counts);
                    }
                }
                Some(content) => redact_anthropic_content(chain, dir, content, &mut counts),
                None => {}
            }
        }
    }
    counts
}

/// Index of the first `messages[]` entry inside the latest-turn window on
/// the Anthropic wire: one past the last `role: "assistant"` entry.
///
/// A tool-loop turn is an assistant message carrying `tool_use` blocks,
/// so the boundary lands where the parsed view puts it — the `tool_result`
/// blocks answering it ride the FINAL user message, which is in the window
/// whole. A TRAILING assistant message is a prefill and never closes the
/// window; see `aisix_guardrails::latest_turn_view`.
fn anthropic_latest_turn_start(messages: &[Value]) -> usize {
    let answered = messages
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) != Some("system"))
        .unwrap_or(0);
    messages[..answered]
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .map_or(0, |i| i + 1)
}

/// Anthropic `content` is either a bare string or an array of typed
/// blocks. Rewrites `text` blocks, `tool_result` nested content,
/// `tool_use` and `mcp_tool_use` input objects, and, on the request, a
/// `document`'s `title`, `context` and inline text, `mcp_tool_result`
/// content and the text of an unsigned `thinking` block, which no upstream
/// verifies. A `server_tool_use` input is walked on the response only.
/// Image blocks and the bytes or address of a document are left alone.
///
/// **A mask never reaches signed reasoning.** A
/// signed `thinking` block (a non-empty `signature`) or a
/// `redacted_thinking` block is signed by the provider, so it
/// can be neither rewritten (the signature would no longer verify and the
/// upstream rejects the replayed turn) nor, per the ruling on #1104,
/// blocked. A mask-action hit inside one is FORWARDED UNCHANGED, for every
/// guardrail kind, and reported as `mask_unsupported`.
///
/// Why refusing it buys nothing: the same bytes already left the gateway.
/// Generated reasoning is out of the OUTPUT scope by design, so this block
/// is one the gateway itself handed to the client, unmasked, on the
/// previous turn. Blocking the replay protects nothing that was not already
/// disclosed, and it denies service permanently, because a client following
/// Anthropic's extended-thinking protocol re-sends the block every turn.
///
/// BLOCK-action rules are unaffected and still fire on thinking content —
/// the scan reads it (`parse_inbound_request_for_scan`); only the mask has
/// nowhere to write.
fn redact_anthropic_content(
    chain: &dyn Guardrail,
    dir: Direction,
    content: &mut Value,
    counts: &mut RedactionCounts,
) {
    match content {
        Value::String(_) => apply_to_value_string(chain, dir, content, counts),
        Value::Array(blocks) => {
            for block in blocks {
                redact_anthropic_block(chain, dir, block, counts);
            }
        }
        _ => {}
    }
}

/// One block of [`redact_anthropic_content`].
fn redact_anthropic_block(
    chain: &dyn Guardrail,
    dir: Direction,
    block: &mut Value,
    counts: &mut RedactionCounts,
) {
    match block.get("type").and_then(Value::as_str) {
        Some("text") => {
            if let Some(text) = block.get_mut("text") {
                apply_to_value_string(chain, dir, text, counts);
            }
        }
        Some("tool_result") => {
            if let Some(inner) = block.get_mut("content") {
                redact_anthropic_content(chain, dir, inner, counts);
            }
        }
        // A hosted tool's result is out of the output scope.
        Some("mcp_tool_result") if dir.is_input() => {
            if let Some(inner) = block.get_mut("content") {
                redact_anthropic_content(chain, dir, inner, counts);
            }
        }
        Some("document") if dir.is_input() => {
            redact_anthropic_document(chain, dir, block, counts);
        }
        Some("search_result") if dir.is_input() => {
            if let Some(title) = block.get_mut("title") {
                apply_to_value_string(chain, dir, title, counts);
            }
            if let Some(inner) = block.get_mut("content") {
                redact_anthropic_content(chain, dir, inner, counts);
            }
        }
        Some(ty @ ("tool_use" | "mcp_tool_use" | "server_tool_use"))
            if ty != "server_tool_use" || !dir.is_input() =>
        {
            offer_tool_name(chain, dir, block.get("name"));
            if let Some(input) = block.get_mut("input") {
                redact_value_strings(chain, dir, input, counts);
            }
        }
        // Generated reasoning is out of the output scope.
        Some("thinking") if dir.is_input() && !is_signed_thinking(block) => {
            if let Some(text) = block.get_mut("thinking") {
                apply_to_value_string(chain, dir, text, counts);
            }
        }
        _ => {}
    }
}

/// A request's `document` block: `title`, `context`, and the text its source
/// holds inline — `source.data` of a `text` source, `source.content` of a
/// `content` one. The same slots, in the same order, as the parsed view the
/// other kinds read (`parse_inbound_request_for_scan`).
fn redact_anthropic_document(
    chain: &dyn Guardrail,
    dir: Direction,
    block: &mut Value,
    counts: &mut RedactionCounts,
) {
    for key in ["title", "context"] {
        if let Some(text) = block.get_mut(key) {
            apply_to_value_string(chain, dir, text, counts);
        }
    }
    let Some(source) = block.get_mut("source") else {
        return;
    };
    match source.get("type").and_then(Value::as_str) {
        Some("text") => {
            if let Some(data) = source.get_mut("data") {
                apply_to_value_string(chain, dir, data, counts);
            }
        }
        Some("content") => {
            if let Some(content) = source.get_mut("content") {
                redact_anthropic_content(chain, dir, content, counts);
            }
        }
        _ => {}
    }
}

/// The text of every signed reasoning content part in a chat request, for
/// SCAN-ONLY submission to the segment pass ([`Screening::signed`]) —
/// the chat-wire counterpart of [`anthropic_signed_reasoning_texts`], and
/// the slots [`redact_chat_format`] leaves unoffered.
///
/// Each text carries whether its message sits in the latest-turn window,
/// judged as [`redact_chat_format`] judges the slots it does offer.
pub fn chat_signed_reasoning_texts(req: &ChatFormat) -> Vec<SignedText> {
    let window_from = chat_latest_turn_start(&req.messages);
    req.messages
        .iter()
        .enumerate()
        .flat_map(|(i, m)| {
            let in_turn = i >= window_from && !m.role.is_instruction();
            let parts = m
                .content_blocks
                .iter()
                .flatten()
                .flat_map(aisix_gateway::chat::reasoning_part_slots)
                .filter(|slot| slot.signed && !slot.text.is_empty())
                .map(|slot| slot.text.to_owned());
            // Replayed thinking blocks (`thinking_blocks`) are reasoning
            // state, which no mask walk touches; their signed text is
            // judged here. Signatures, redacted data and raw blocks are
            // never offered.
            let state = m
                .reasoning_blocks
                .iter()
                .filter_map(|item| match &item.block {
                    aisix_gateway::reasoning_state::ReasoningBlock::Thinking {
                        text,
                        signature: Some(signature),
                    } if !signature.is_empty() && !text.is_empty() => Some(text.clone()),
                    _ => None,
                });
            parts.chain(state).map(move |text| SignedText {
                text,
                in_latest_turn: in_turn,
                at: i,
            })
        })
        .collect()
}

/// Whether an Anthropic `thinking` block carries a provider signature, so
/// the upstream verifies its text and it must be forwarded byte-identical.
fn is_signed_thinking(block: &Value) -> bool {
    block
        .get("signature")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
}

/// The plaintext of every signed reasoning block in an Anthropic request,
/// for SCAN-ONLY submission to the segment pass
/// ([`Screening::signed`]).
///
/// Deliberately not part of `redact_anthropic_content`'s walk: that walk is
/// also the write-back path, and a signed `thinking` block must be
/// forwarded byte-identical (#1104). Collecting it here is what lets a
/// segment-moderating kind — `bedrock`, `presidio`, `lakera`,
/// `aliyun_ai_guardrail`, `custom` — judge the text without being handed a
/// slot it could rewrite.
///
/// `redacted_thinking` carries only provider ciphertext under `data`, so
/// there is no plaintext in it to screen.
///
/// Each text carries whether its message sits in the latest-turn window,
/// judged as [`redact_anthropic_request`] judges the slots it does offer.
pub fn anthropic_signed_reasoning_texts(body: &Value) -> Vec<SignedText> {
    body.get("messages")
        .and_then(Value::as_array)
        .map(|msgs| {
            let window_from = anthropic_latest_turn_start(msgs);
            msgs.iter()
                .enumerate()
                .filter_map(|(i, m)| {
                    let is_system = m.get("role").and_then(Value::as_str) == Some("system");
                    let blocks = m.get("content").and_then(Value::as_array)?;
                    Some((i, i >= window_from && !is_system, blocks))
                })
                .flat_map(|(i, in_turn, blocks)| blocks.iter().map(move |b| (i, in_turn, b)))
                .filter(|(.., b)| b.get("type").and_then(Value::as_str) == Some("thinking"))
                .filter(|(.., b)| is_signed_thinking(b))
                .filter_map(|(i, in_turn, b)| Some((i, in_turn, b.get("thinking")?.as_str()?)))
                .filter(|(.., t)| !t.is_empty())
                .map(|(i, in_turn, t)| SignedText {
                    text: t.to_owned(),
                    in_latest_turn: in_turn,
                    at: i + 1,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Mask an Anthropic-native `/v1/messages` RESPONSE body in place (the
/// non-streaming passthrough JSON): top-level `content` blocks — `text`, and
/// the name and input of `tool_use`, `server_tool_use` and `mcp_tool_use`,
/// as on the stream ([`redact_anthropic_sse`]). A hosted tool's result (the
/// `*_tool_result` blocks) is not walked, so the kinds judged by this walk
/// (`keyword`, `pii`, and the segment-moderating kinds) neither scan nor
/// mask it; the block-only kinds that read the serialized content in
/// `messages.rs` still see it.
pub fn redact_anthropic_response(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_output() {
        return counts;
    }
    if let Some(content) = body.get_mut("content") {
        redact_anthropic_content(chain, Direction::Output, content, &mut counts);
    }
    counts
}

/// Mask a `/v1/responses` request body in place: `instructions` and
/// `input` (bare string, or item list whose `message` items carry
/// `content` as a string or `input_text` parts). Function-call outputs
/// replayed as `function_call_output` items are walked too.
pub fn redact_responses_request(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    // `instructions` is this API's system prompt — never in the window.
    if let Some(instructions) = body.get_mut("instructions") {
        chain.enter_message(aisix_guardrails::MessageRef {
            role: Role::System,
            at: 0,
        });
        apply_to_value_string(chain, Direction::InputHistory, instructions, &mut counts);
    }
    match body.get_mut("input") {
        // A bare-string `input` is the whole current turn.
        Some(v @ Value::String(_)) => {
            chain.enter_message(aisix_guardrails::MessageRef {
                role: Role::User,
                at: 1,
            });
            apply_to_value_string(chain, Direction::Input, v, &mut counts)
        }
        Some(Value::Array(items)) => {
            let window_from = responses_latest_turn_start(items);
            for (i, item) in items.iter_mut().enumerate() {
                let dir =
                    Direction::input_window(i >= window_from && !responses_item_is_system(item));
                chain.enter_message(aisix_guardrails::MessageRef {
                    role: crate::responses::responses_item_role(item),
                    at: i + 1,
                });
                redact_responses_item(chain, dir, item, &mut counts);
            }
        }
        _ => {}
    }
    counts
}

/// Index of the first `input[]` item inside the latest-turn window on the
/// Responses wire: one past the last assistant-side item.
///
/// Assistant-side is broader than `role: "assistant"` here, because this
/// API spells a model turn as a typed item with no role at all — see
/// [`responses_item_is_assistant`].
fn responses_latest_turn_start(items: &[Value]) -> usize {
    let answered = items
        .iter()
        .rposition(|i| !responses_item_is_system(i))
        .unwrap_or(0);
    items[..answered]
        .iter()
        .rposition(responses_item_is_assistant)
        .map_or(0, |i| i + 1)
}

/// Whether one `input[]` item is something the MODEL produced, and so a
/// boundary for the latest-turn window.
///
/// This API does not spell a model turn as a role: a tool call the model
/// asked for is a bare `function_call` item, and so is a `reasoning`
/// item. A tool RESULT is the caller answering that call and is not a
/// boundary.
///
/// Asks `responses::responses_item_role` rather than re-deriving the
/// answer, so this protocol has ONE role mapping and not two. Two of them
/// disagreed on `{"role": "user", "type": "reasoning"}` — nothing sends
/// that, but the whole point of the design is that the check pass and
/// these walkers cannot drift, and a second copy is where drift comes
/// from.
fn responses_item_is_assistant(item: &Value) -> bool {
    crate::responses::responses_item_role(item) == Role::Assistant
}

/// Whether one `input[]` item is a system-side message. `developer` is
/// this API's spelling of the same thing.
fn responses_item_is_system(item: &Value) -> bool {
    crate::responses::responses_item_role(item) == Role::System
}

/// One `/v1/responses` input/output item. `message` items carry
/// string-or-parts content (`input_text` / `output_text` / plain `text` /
/// `refusal`);
/// `function_call` carries JSON-encoded `arguments`;
/// `function_call_output` carries the tool's result ([`redact_tool_output`]).
fn redact_responses_item(
    chain: &dyn Guardrail,
    dir: Direction,
    item: &mut Value,
    counts: &mut RedactionCounts,
) {
    match item.get("type").and_then(Value::as_str) {
        // An item without a `type` defaults to `message` on this API.
        Some("message") | None => match item.get_mut("content") {
            Some(v @ Value::String(_)) => apply_to_value_string(chain, dir, v, counts),
            Some(Value::Array(parts)) => {
                for part in parts {
                    let field = match part.get("type").and_then(Value::as_str) {
                        Some("input_text" | "output_text" | "text") => Some("text"),
                        Some("refusal") => Some("refusal"),
                        _ => None,
                    };
                    match field {
                        // A response part whose text this rewrites loses the
                        // log probabilities of that text.
                        Some(field) if !dir.is_input() => apply_to_text_beside_logprobs(
                            chain,
                            dir,
                            part,
                            field,
                            Value::Array(Vec::new()),
                            counts,
                        ),
                        Some(field) => {
                            if let Some(slot) = part.get_mut(field) {
                                apply_to_value_string(chain, dir, slot, counts);
                            }
                        }
                        None => {}
                    }
                }
            }
            _ => {}
        },
        Some("function_call") => {
            offer_tool_name(chain, dir, item.get("name"));
            if let Some(Value::String(args)) = item.get_mut("arguments") {
                let mut owned = std::mem::take(args);
                redact_json_encoded(chain, dir, &mut owned, counts);
                *args = owned;
            }
        }
        // The custom-tool spelling of the same pair. Its argument slot is
        // `input` and it is free-form text rather than JSON-encoded, so it
        // is rewritten directly. Both are read by the scan
        // (`responses::responses_item_text`), and a slot the scan reads
        // and this walk does not is a Mask rule that reports a hit and
        // then forwards the match unmasked.
        Some("custom_tool_call") => {
            offer_tool_name(chain, dir, item.get("name"));
            if let Some(input) = item.get_mut("input") {
                apply_to_value_string(chain, dir, input, counts);
            }
        }
        Some("function_call_output" | "custom_tool_call_output") => {
            if let Some(output) = item.get_mut("output") {
                redact_tool_output(chain, dir, output, counts);
            }
        }
        // A `reasoning` item replayed on the REQUEST. Its `content[].text`
        // and `summary[].text` are both read by the scan
        // (`responses::responses_item_text`), so a Mask rule matching there
        // reported a hit, returned Allow, and dispatched the body with the
        // match still in it — the mask has to reach the same slots the scan
        // does. Neither slot carries a provider signature, so rewriting one
        // is not replay-breaking; the Anthropic `thinking` block is the
        // signed case and is forwarded unchanged instead (see
        // `redact_anthropic_content`).
        //
        // NOT closed here: a reasoning item's `encrypted_content` is
        // forwarded verbatim and is neither scanned nor rewritten, so on a
        // request that replays one the masked `text` is a readable copy
        // while the provider still receives the original. Masking it is not
        // possible (it is provider ciphertext) and refusing on it is the
        // open question this arm's Anthropic sibling raises — do not read
        // this arm as closing the `/v1/responses` side.
        //
        // Input only. Reasoning the model GENERATES is out of
        // output-guardrail scope, so this arm must not fire on
        // `redact_responses_response`.
        Some("reasoning") if dir.is_input() => {
            for key in ["content", "summary"] {
                if let Some(Value::Array(parts)) = item.get_mut(key) {
                    for part in parts {
                        if let Some(text) = part.get_mut("text") {
                            apply_to_value_string(chain, dir, text, counts);
                        }
                    }
                }
            }
        }
        _ => {}
    }
    // Every other slot the scan reads on this item — the scan reads a fixed
    // set of keys on ANY item type (`responses::responses_item_text` on the
    // request, `responses::responses_output_text` on the response), while
    // the arms above know only the common types. Walking the rest here is
    // what keeps the mask surface equal to the scan surface for items like
    // `mcp_call` / `mcp_approval_response` (#1027).
    let ty = item.get("type").and_then(Value::as_str).map(str::to_owned);
    let covered: &[&str] = match ty.as_deref() {
        Some("message") | None => &["content"],
        Some("function_call") => &["name", "arguments"],
        Some("custom_tool_call") => &["name", "input"],
        Some("function_call_output" | "custom_tool_call_output") => &["output"],
        // Generated reasoning is out of the output scope; replayed
        // reasoning is walked above.
        Some("reasoning") => return,
        _ => &[],
    };
    // On the response side `output` is not in the list: a hosted tool's
    // result (`mcp_call.output`) is neither scanned nor masked there.
    let scanned: &[&str] = if dir.is_input() {
        &[
            "content",
            "output",
            "reason",
            "summary",
            "name",
            "arguments",
            "input",
        ]
    } else {
        &["content", "name", "arguments", "input"]
    };
    for key in scanned.iter().filter(|k| !covered.contains(k)) {
        match *key {
            "name" => offer_tool_name(chain, dir, item.get("name")),
            "arguments" => match item.get_mut("arguments") {
                Some(Value::String(args)) => {
                    let mut owned = std::mem::take(args);
                    redact_json_encoded(chain, dir, &mut owned, counts);
                    *args = owned;
                }
                // A client-run search's arguments are the JSON object itself.
                Some(args) if ty.as_deref() == Some("tool_search_call") => {
                    redact_value_strings(chain, dir, args, counts);
                }
                _ => {}
            },
            key => {
                if let Some(slot) = item.get_mut(key) {
                    apply_to_text_slot(chain, dir, slot, counts);
                }
            }
        }
    }
}

/// The result a `function_call_output` or `custom_tool_call_output` item
/// carries, read as `responses::tool_output_scan_text` reads it.
fn redact_tool_output(
    chain: &dyn Guardrail,
    dir: Direction,
    output: &mut Value,
    counts: &mut RedactionCounts,
) {
    let Value::Array(items) = output else {
        return redact_value_strings(chain, dir, output, counts);
    };
    for item in items {
        if !crate::responses::is_tool_output_part(item) {
            redact_value_strings(chain, dir, item, counts);
        } else if let Some(text) = item.get_mut("text") {
            apply_to_value_string(chain, dir, text, counts);
        }
    }
}

/// A Responses text slot: a bare string, or an array of typed parts whose
/// `text` fields are rewritten — the two shapes `responses_value_text`
/// reads.
fn apply_to_text_slot(
    chain: &dyn Guardrail,
    dir: Direction,
    slot: &mut Value,
    counts: &mut RedactionCounts,
) {
    match slot {
        Value::String(_) => apply_to_value_string(chain, dir, slot, counts),
        Value::Array(parts) => {
            for part in parts {
                if let Some(text) = part.get_mut("text") {
                    apply_to_value_string(chain, dir, text, counts);
                }
            }
        }
        _ => {}
    }
}

/// Mask a `/v1/responses` non-streaming RESPONSE body in place — the same
/// surface the output check scans: message `output_text`, `text`,
/// `input_text`, and `refusal` parts, and each item's tool-call `name`
/// (scan-only) / `arguments` / `input`. Hosted-tool results
/// (`mcp_call.output`, `file_search_call` results, `code_interpreter_call`
/// logs) and hosted-tool code or action text are neither scanned nor masked.
pub fn redact_responses_response(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_output() {
        return counts;
    }
    if let Some(Value::Array(items)) = body.get_mut("output") {
        for item in items {
            redact_responses_item(chain, Direction::Output, item, &mut counts);
        }
    }
    counts
}

/// Mask a legacy `/v1/completions` request body in place: `prompt` as a
/// bare string or an array of strings (token-id arrays carry no text), then
/// `suffix`.
pub fn redact_completions_request(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    match body.get_mut("prompt") {
        Some(v @ Value::String(_)) => {
            apply_to_value_string(chain, Direction::Input, v, &mut counts)
        }
        Some(Value::Array(items)) => {
            for item in items {
                if item.is_string() {
                    apply_to_value_string(chain, Direction::Input, item, &mut counts);
                }
            }
        }
        _ => {}
    }
    if let Some(suffix) = body.get_mut("suffix") {
        apply_to_value_string(chain, Direction::Input, suffix, &mut counts);
    }
    counts
}

/// Mask a `/v1/rerank` request body in place: the same strings
/// `check_input` scans via `rerank_input_to_chat` (#696).
pub fn redact_rerank_request(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    for key in ["query", "instruction"] {
        if let Some(text) = body.get_mut(key) {
            let text = match text {
                Value::Object(fields) if key == "query" => fields.get_mut("text"),
                text => Some(text),
            };
            if let Some(text) = text {
                apply_to_value_string(chain, Direction::Input, text, &mut counts);
            }
        }
    }
    if let Some(Value::Array(docs)) = body.get_mut("documents") {
        for doc in docs {
            match doc {
                Value::String(_) => {
                    apply_to_value_string(chain, Direction::Input, doc, &mut counts)
                }
                Value::Object(_) => {
                    if let Some(text) = doc.get_mut("text") {
                        apply_to_value_string(chain, Direction::Input, text, &mut counts);
                    }
                }
                _ => {}
            }
        }
    }
    counts
}

/// Mask a `/v1/images/generations` request body in place: the `prompt`
/// field — the same surface `check_input` scans via `images_input_to_chat`
/// (#696).
pub fn redact_images_request(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    if let Some(p) = body.get_mut("prompt") {
        apply_to_value_string(chain, Direction::Input, p, &mut counts);
    }
    counts
}

/// Mask a `/v1/audio/speech` request body in place: the `input` field (the
/// text to synthesize) and `instructions` (how to say it) — the same surface `check_input` scans via
/// `speech_input_to_chat` (#696).
pub fn redact_speech_request(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    for key in ["input", "instructions"] {
        if let Some(text) = body.get_mut(key) {
            apply_to_value_string(chain, Direction::Input, text, &mut counts);
        }
    }
    counts
}

/// Mask an audio transcription/translation RESPONSE in place (#696). The
/// wire body is either JSON (`json` / `verbose_json` response_format:
/// top-level `text` + per-segment `segments[].text`, and the word list and
/// tokens, which follow them: [`crate::transcript_words`]) or raw text
/// (`text` / `srt` / `vtt` formats). Returns the rewritten bytes + counts,
/// or `None` when nothing matched (caller keeps the original body). A
/// non-UTF-8 body is left untouched.
pub fn redact_transcription_response(
    chain: &dyn Guardrail,
    body: &[u8],
) -> Option<(Vec<u8>, RedactionCounts)> {
    if !chain.redacts_output() {
        return None;
    }
    let mut counts = RedactionCounts::new();
    // A plain-text transcript of digits alone is JSON too, a number.
    let json = serde_json::from_slice::<Value>(body).ok();
    if let Some(mut json) = json.filter(Value::is_object) {
        let before = crate::transcript_words::Texts::of(&json);
        apply_to_text_beside_logprobs(
            chain,
            Direction::Output,
            &mut json,
            "text",
            Value::Array(Vec::new()),
            &mut counts,
        );
        if let Some(Value::Array(segments)) = json.get_mut("segments") {
            for seg in segments {
                if let Some(text) = seg.get_mut("text") {
                    apply_to_value_string(chain, Direction::Output, text, &mut counts);
                }
            }
        }
        if counts.is_empty() {
            return None;
        }
        crate::transcript_words::follow(&mut json, &before);
        return Some((crate::json_splice::apply_edits(body, &json), counts));
    }
    let Ok(text) = std::str::from_utf8(body) else {
        offer_unrewritable(
            chain,
            Direction::Output,
            &String::from_utf8_lossy(body),
            aisix_guardrails::SegmentRole::Unwritable,
        );
        return None;
    };
    let r = chain.redact_output_text(text)?;
    Some((r.text.into_bytes(), r.counts))
}

/// Mask a legacy `/v1/completions` RESPONSE body in place: `choices[].text`.
pub fn redact_completions_response(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_output() {
        return counts;
    }
    if let Some(Value::Array(choices)) = body.get_mut("choices") {
        for choice in choices {
            let text = choice.get("text").cloned();
            apply_to_text_beside_logprobs(
                chain,
                Direction::Output,
                choice,
                "text",
                Value::Null,
                &mut counts,
            );
            let rewritten = choice.get("text") != text.as_ref();
            if let Some(choice) = choice.as_object_mut() {
                redact_raw_output(chain, choice);
                if rewritten {
                    drop_text_echoes(choice);
                }
            }
        }
    }
    counts
}

// ─── Response side (non-streaming) ───────────────────────────────────────────

/// Mask a normalised [`ChatResponse`] in place: assistant `content` plus
/// `tool_calls` function arguments (the same surface
/// `guardrail_output_text` scans). Reasoning content is excluded from
/// guardrail scope by design and stays untouched.
pub fn redact_chat_response(chain: &dyn Guardrail, resp: &mut ChatResponse) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_output() {
        return counts;
    }
    // A choice whose text or tool-call input this rewrites loses the log
    // probabilities of the tokens it was made of, and what else repeats it.
    let choices = std::iter::once((
        &mut resp.message,
        &mut resp.logprobs,
        &mut resp.provider_fields.choice,
    ))
    .chain(
        resp.more_choices
            .iter_mut()
            .map(|c| (&mut c.message, &mut c.logprobs, &mut c.provider_fields)),
    );
    for (message, logprobs, fields) in choices {
        let mut local = RedactionCounts::new();
        if let Some(content) = message.content.as_mut() {
            apply_to_string(chain, Direction::Output, content, &mut local);
        } else if let Some(parts) = message.content_blocks.as_mut() {
            for part in parts.iter_mut() {
                if part.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(text) = part.get_mut("text") {
                        apply_to_value_string(chain, Direction::Output, text, &mut local);
                    }
                }
            }
        }
        if let Some(refusal) = message.extra.get_mut("refusal") {
            apply_to_value_string(chain, Direction::Output, refusal, &mut local);
        }
        if let Some(tool_calls) = message.extra.get_mut("tool_calls") {
            redact_tool_call_arguments(chain, Direction::Output, tool_calls, &mut local);
        }
        if let Some(call) = message.extra.get_mut("function_call") {
            offer_tool_name(chain, Direction::Output, call.get("name"));
            if let Some(Value::String(s)) = call.get_mut("arguments") {
                let mut owned = std::mem::take(s);
                redact_json_encoded(chain, Direction::Output, &mut owned, &mut local);
                *s = owned;
            }
        }
        let rewritten = !local.is_empty();
        redact_provider_fields(chain, fields, &mut local);
        if rewritten {
            if logprobs.as_ref().is_some_and(|v| !v.is_null()) {
                *logprobs = Some(Logprobs::null());
            }
            drop_text_echoes(fields);
        }
        merge_counts(&mut counts, local);
    }
    redact_provider_fields(chain, &mut resp.provider_fields.response, &mut counts);
    counts
}

/// The choice fields that repeat the text beside them
/// ([`drop_text_echoes`]).
const TEXT_ECHOES: [&str; 2] = ["raw_output", "token_ids"];

/// A choice whose text an output rewrite changed loses the fields that carry
/// that text as the model wrote it.
fn drop_text_echoes(choice: &mut serde_json::Map<String, Value>) {
    for key in TEXT_ECHOES {
        choice.shift_remove(key);
    }
}

/// Mask the upstream's own fields: a guardrail trace quotes the model's
/// text. [`TEXT_ECHOES`] go or stay with the text they repeat, and go when
/// the one that is readable says something to mask itself.
fn redact_provider_fields(
    chain: &dyn Guardrail,
    fields: &mut serde_json::Map<String, Value>,
    counts: &mut RedactionCounts,
) {
    for (key, value) in fields.iter_mut() {
        if !TEXT_ECHOES.contains(&key.as_str()) {
            redact_value_strings(chain, Direction::Output, value, counts);
        }
    }
    redact_raw_output(chain, fields);
}

/// Drop [`TEXT_ECHOES`] when `raw_output` says something to mask. A walk
/// that rewrites offers every slot the collecting walk did, so this runs
/// before anything else drops the field.
fn redact_raw_output(chain: &dyn Guardrail, fields: &mut serde_json::Map<String, Value>) {
    if let Some(raw) = fields.get("raw_output") {
        let mut found = RedactionCounts::new();
        redact_value_strings(chain, Direction::OutputEcho, &mut raw.clone(), &mut found);
        if !found.is_empty() {
            drop_text_echoes(fields);
        }
    }
}

/// Mask the upstream's own fields on one stream chunk, before the chunk is
/// held or sent. The `message` or `text` some upstreams put on a streamed
/// choice repeats the answer so far, cut wherever the chunk ends, where a
/// value to mask may not read as one yet; it is left out.
pub(crate) fn redact_chunk_fields(
    chain: &dyn Guardrail,
    chunk: &mut ChatChunk,
    counts: &mut RedactionCounts,
) {
    if !chain.redacts_output() {
        return;
    }
    let fields = &mut chunk.provider_fields;
    for key in ["message", "text"] {
        fields.choice.shift_remove(key);
    }
    redact_provider_fields(chain, &mut fields.choice, counts);
    redact_provider_fields(chain, &mut fields.response, counts);
}

// ─── Response side (streamed, buffered) ──────────────────────────────────────

/// A chunk whose text an output rewrite changed loses the log probabilities
/// of that text: `null` on the chunk, and what else repeats it.
pub(crate) fn drop_chunk_logprobs(chunk: &mut ChatChunk) {
    drop_text_echoes(&mut chunk.provider_fields.choice);
    if chunk.logprobs.as_ref().is_some_and(|v| !v.is_null()) {
        chunk.logprobs = Some(Logprobs::null());
    }
}

/// [`drop_chunk_logprobs`] on every chunk of `choice`, as a buffered answer
/// loses them for the whole choice.
fn drop_choice_logprobs(chunks: &mut [ChatChunk], choice: u32) {
    for chunk in chunks.iter_mut().filter(|c| c.choice_index == choice) {
        drop_chunk_logprobs(chunk);
    }
}

/// Mask a fully-buffered stream of normalised [`ChatChunk`]s in place —
/// the hold-back release path (BufferFull), where the whole response is
/// available before any byte reaches the wire.
///
/// A masked span can cross chunk boundaries, so per-chunk rewriting would
/// miss it. Instead each content channel (delta content, and each
/// tool-call's streamed `arguments`) is concatenated across the buffered
/// chunks, rewritten once, and the FULL rewritten text re-emitted on the
/// channel's first carrying chunk; later chunks in that channel become
/// empty deltas. The stream is already released en bloc at this point, so
/// chunk-size distribution is not client-observable. Non-content fields
/// (ids, usage, finish_reason, reasoning) are untouched.
pub fn redact_chat_chunks(chain: &dyn Guardrail, chunks: &mut [ChatChunk]) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_output() {
        return counts;
    }

    for chunk in chunks.iter_mut() {
        redact_provider_fields(chain, &mut chunk.provider_fields.response, &mut counts);
        redact_provider_fields(chain, &mut chunk.provider_fields.choice, &mut counts);
    }
    let fields_only = counts.clone();

    // Content channels: each choice streams one assistant message.
    let mut content_channels: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, c) in chunks.iter().enumerate() {
        if c.delta.content.as_deref().is_some_and(|t| !t.is_empty()) {
            content_channels.entry(c.choice_index).or_default().push(i);
        }
    }
    for content_sites in content_channels.values() {
        let joined: String = content_sites
            .iter()
            .map(|&i| chunks[i].delta.content.as_deref().unwrap_or(""))
            .collect();
        if let Some(r) = chain.redact_output_text(&joined) {
            let mut first = true;
            for &i in content_sites {
                chunks[i].delta.content = Some(if first {
                    first = false;
                    r.text.clone()
                } else {
                    String::new()
                });
                drop_chunk_logprobs(&mut chunks[i]);
            }
            merge_counts(&mut counts, r.counts);
        }
    }

    // Refusal channels: a choice streams its refusal text beside its content.
    let mut refusal_channels: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, c) in chunks.iter().enumerate() {
        if c.delta
            .extra
            .get("refusal")
            .and_then(Value::as_str)
            .is_some_and(|t| !t.is_empty())
        {
            refusal_channels.entry(c.choice_index).or_default().push(i);
        }
    }
    for refusal_sites in refusal_channels.values() {
        let joined: String = refusal_sites
            .iter()
            .filter_map(|&i| chunks[i].delta.extra.get("refusal").and_then(Value::as_str))
            .collect();
        if let Some(r) = chain.redact_output_text(&joined) {
            let mut first = true;
            for &i in refusal_sites {
                let text = if first {
                    first = false;
                    r.text.clone()
                } else {
                    String::new()
                };
                chunks[i]
                    .delta
                    .extra
                    .insert("refusal".into(), Value::String(text));
                drop_chunk_logprobs(&mut chunks[i]);
            }
            merge_counts(&mut counts, r.counts);
        }
    }

    // Tool-call channels: fragments carry an `index` discriminator within
    // their choice; the concatenation of each channel's
    // `function.arguments` strings is the complete JSON-encoded argument
    // document. A legacy `delta.function_call` is one more channel per
    // choice.
    // Keyed by (choice, tool-call index — `None` for the legacy call); each
    // site is (chunk, position in its `tool_calls` — `None` likewise).
    type Channels = BTreeMap<(u32, Option<u64>), Vec<(usize, Option<usize>)>>;
    let mut channels = Channels::new();
    // A custom tool's `custom.input` is free text, joined per call the same way.
    let mut custom_channels: BTreeMap<(u32, u64), Vec<(usize, usize)>> = BTreeMap::new();
    for (ci, chunk) in chunks.iter().enumerate() {
        if let Some(tcs) = chunk.delta.tool_calls.as_ref() {
            for (ti, tc) in tcs.iter().enumerate() {
                offer_tool_name(
                    chain,
                    Direction::Output,
                    tc.get("function").and_then(|f| f.get("name")),
                );
                offer_tool_name(
                    chain,
                    Direction::Output,
                    tc.get("custom").and_then(|c| c.get("name")),
                );
                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
                if tc
                    .get("custom")
                    .and_then(|c| c.get("input"))
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
                {
                    custom_channels
                        .entry((chunk.choice_index, idx))
                        .or_default()
                        .push((ci, ti));
                }
                if tc
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
                {
                    channels
                        .entry((chunk.choice_index, Some(idx)))
                        .or_default()
                        .push((ci, Some(ti)));
                }
            }
        }
        if let Some(call) = chunk.delta.extra.get("function_call") {
            offer_tool_name(chain, Direction::Output, call.get("name"));
            if call
                .get("arguments")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
            {
                channels
                    .entry((chunk.choice_index, None))
                    .or_default()
                    .push((ci, None));
            }
        }
    }
    fn function_of(chunk: &ChatChunk, ti: Option<usize>) -> Option<&Value> {
        match ti {
            Some(ti) => chunk.delta.tool_calls.as_ref()?.get(ti)?.get("function"),
            None => chunk.delta.extra.get("function_call"),
        }
    }
    fn arguments_slot(chunk: &mut ChatChunk, ti: Option<usize>) -> Option<&mut Value> {
        let function = match ti {
            Some(ti) => chunk
                .delta
                .tool_calls
                .as_mut()?
                .get_mut(ti)?
                .get_mut("function")?,
            None => chunk.delta.extra.get_mut("function_call")?,
        };
        function.get_mut("arguments")
    }
    for (&(choice, _), sites) in &channels {
        let wrapped = sites.iter().any(|&(ci, ti)| {
            function_of(&chunks[ci], ti).is_some_and(|f| f.get(WRAPPED_INPUT).is_some())
        });
        let joined: String = sites
            .iter()
            .filter_map(|&(ci, ti)| {
                function_of(&chunks[ci], ti)?
                    .get("arguments")
                    .and_then(Value::as_str)
            })
            .collect();
        let mut rewritten = joined.clone();
        let mut local = RedactionCounts::new();
        redact_call_encoded(
            chain,
            Direction::Output,
            wrapped,
            &mut rewritten,
            &mut local,
        );
        if local.is_empty() {
            continue;
        }
        let mut first = true;
        for &(ci, ti) in sites {
            if let Some(args) = arguments_slot(&mut chunks[ci], ti) {
                *args = Value::String(if first {
                    first = false;
                    rewritten.clone()
                } else {
                    String::new()
                });
            }
        }
        drop_choice_logprobs(chunks, choice);
        merge_counts(&mut counts, local);
    }
    fn custom_input_slot(chunk: &mut ChatChunk, ti: usize) -> Option<&mut Value> {
        chunk
            .delta
            .tool_calls
            .as_mut()?
            .get_mut(ti)?
            .get_mut("custom")?
            .get_mut("input")
    }
    for (&(choice, _), sites) in &custom_channels {
        let mut joined: String = sites
            .iter()
            .filter_map(|&(ci, ti)| {
                chunks[ci]
                    .delta
                    .tool_calls
                    .as_ref()?
                    .get(ti)?
                    .get("custom")?
                    .get("input")?
                    .as_str()
            })
            .collect();
        let mut local = RedactionCounts::new();
        apply_to_string(chain, Direction::Output, &mut joined, &mut local);
        if local.is_empty() {
            continue;
        }
        let mut first = true;
        for &(ci, ti) in sites {
            if let Some(input) = custom_input_slot(&mut chunks[ci], ti) {
                *input = Value::String(if first {
                    first = false;
                    std::mem::take(&mut joined)
                } else {
                    String::new()
                });
            }
        }
        drop_choice_logprobs(chunks, choice);
        merge_counts(&mut counts, local);
    }

    if counts != fields_only {
        for chunk in chunks {
            drop_text_echoes(&mut chunk.provider_fields.choice);
        }
    }
    counts
}

// ─── Anthropic-native SSE (passthrough) rewrite ──────────────────────────────

/// One SSE frame of a buffered byte stream. Its payload is parsed when it is
/// read ([`SseFrame::data`]) and never kept: a long answer arrives in
/// thousands of frames, whose parsed documents take many times their bytes.
struct SseFrame<'a> {
    /// The frame's bytes, without its separator.
    raw: &'a [u8],
    /// The blank line that ended this frame, re-emitted as the upstream
    /// wrote it — a masked CRLF document must not come back LF-framed.
    term: &'a [u8],
}

impl SseFrame<'_> {
    /// The parsed `data:` payload, when the frame carries one.
    fn data(&self) -> Option<Value> {
        frame_payload(self.raw).and_then(|l| serde_json::from_str(l.trim()).ok())
    }

    /// The frame with its payload changed to `data`: the values that differ
    /// are written into it, every other byte passes through untouched.
    fn render(&self, data: &Value) -> Vec<u8> {
        crate::model_echo::splice_sse_frame(self.raw, |payload| {
            Some(crate::json_splice::apply_edits(payload, data))
        })
        .unwrap_or_else(|| self.raw.to_vec())
    }
}

/// The text one delta channel streamed, and the frames that carried it.
struct DeltaChannel<S> {
    text: String,
    sites: Vec<S>,
}

impl<S> Default for DeltaChannel<S> {
    fn default() -> Self {
        Self {
            text: String::new(),
            sites: Vec::new(),
        }
    }
}

impl<S: Copy> DeltaChannel<S> {
    fn push(&mut self, site: S, text: &str) {
        self.text.push_str(text);
        self.sites.push(site);
    }

    /// What each site carries once the channel reads `text`: all of it at
    /// the first, nothing at the rest.
    fn rewritten(&self, text: String) -> impl Iterator<Item = (S, String)> + '_ {
        let rest = std::iter::repeat_with(String::new);
        self.sites
            .iter()
            .copied()
            .zip(std::iter::once(text).chain(rest))
    }
}

/// Offset and length of the first frame's separator in `raw`: the last
/// line's terminator plus the blank line after it, as the upstream wrote
/// them.
///
/// The ONE place this crate decides where an SSE frame ends. Everything
/// below derives from it, so the frame-based redaction pass and the
/// line-based scan passes cannot end up with two notions of framing —
/// which is exactly how an unterminated final frame slipped past one pass
/// while the other read it (#1091). It is the gateway's shared splitter,
/// the same one every streaming relay drains with, so a frame the relay
/// forwarded is a frame the scans read.
fn frame_terminator(raw: &[u8]) -> Option<(usize, usize)> {
    let (content_end, frame_end) = aisix_gateway::sse::split_frame_end(raw)?;
    Some((content_end, frame_end - content_end))
}

/// Byte offset just past the LAST complete frame terminator in `raw`
/// (`0` when there is none, `raw.len()` when the body ends on one).
/// `raw[end..]` is therefore the unterminated trailing fragment.
pub(crate) fn last_frame_end(raw: &[u8]) -> usize {
    let mut end = 0usize;
    let mut rest = raw;
    while let Some((pos, len)) = frame_terminator(rest) {
        end += pos + len;
        rest = &rest[pos + len..];
    }
    end
}

/// A frame's `data:` payload, un-parsed (`None` = the frame carries no
/// `data:` line at all — a comment or keepalive).
///
/// A frame may carry SEVERAL `data:` lines, and the payload is all of them
/// joined with `\n`; one leading space after the colon belongs to the
/// framing, not the payload
/// (<https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation>).
/// Reading only the first line truncates the payload silently, which is
/// how such a frame used to be invisible to the scan and rendered down to
/// its first line by the redactor (#1100).
///
/// Borrowed from the frame when it has one `data:` line of valid UTF-8.
pub(crate) fn frame_payload(frame_raw: &[u8]) -> Option<Cow<'_, str>> {
    let ranges = data_line_ranges(frame_raw);
    let (first, rest) = ranges.split_first()?;
    let mut payload = aisix_gateway::sse::utf8_lossy(&frame_raw[first.clone()]);
    for r in rest {
        let payload = payload.to_mut();
        payload.push('\n');
        payload.push_str(&aisix_gateway::sse::utf8_lossy(&frame_raw[r.clone()]));
    }
    Some(payload)
}

/// Each `data:` line's payload, as a byte range into `frame_raw`, in order.
///
/// The same scan [`frame_payload`] joins, kept as offsets for the one
/// consumer that must write BACK into the frame rather than only read it:
/// `model_echo::restamp_sse_frame` splices the caller's alias in place and
/// needs to know which bytes to replace. Two readers of the same framing
/// would be free to disagree about where a payload starts, which is how
/// the restamp came to see only the first line of a multi-line frame
/// (#1105) while every other consumer saw all of it (#1100).
pub(crate) fn data_line_ranges(frame_raw: &[u8]) -> Vec<Range<usize>> {
    aisix_gateway::sse::data_ranges(frame_raw)
}

/// The `data:` payload of every frame in a buffered SSE body, in order,
/// plus a trailing unterminated fragment's if there is one. Frames with no
/// `data:` line are skipped.
///
/// The line-based block scans read this rather than raw lines, so the
/// payload they scan is the payload the redaction pass rewrites — the two
/// cannot disagree about what a frame carries (#1100).
pub(crate) fn sse_frame_payloads(raw: &[u8]) -> Vec<Cow<'_, str>> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some((pos, len)) = frame_terminator(rest) {
        if let Some(p) = frame_payload(&rest[..pos]) {
            out.push(p);
        }
        rest = &rest[pos + len..];
    }
    if let Some(p) = frame_payload(rest) {
        out.push(p);
    }
    out
}

/// Whether a payload is one the passes can read: one JSON document, or
/// nothing to read at all (empty, or the `[DONE]` sentinel — both are
/// skipped by every scan).
fn payload_scannable(payload: &str) -> bool {
    let t = payload.trim();
    t.is_empty() || t == "[DONE]" || serde_json::from_str::<Value>(t).is_ok()
}

/// Split a buffered SSE byte stream into frames on the blank-line
/// separator. Returns `(frames, trailing)` where `trailing` is a
/// partial frame with no terminator yet (forwarded verbatim). Call
/// [`seal_buffered_sse`] first on anything a guardrail will scan, and
/// `trailing` is empty by construction.
fn split_sse_frames(raw: &[u8]) -> (Vec<SseFrame<'_>>, &[u8]) {
    let mut frames = Vec::new();
    let mut rest = raw;
    while let Some((pos, len)) = frame_terminator(rest) {
        frames.push(SseFrame {
            raw: &rest[..pos],
            term: &rest[pos..pos + len],
        });
        rest = &rest[pos + len..];
    }
    (frames, rest)
}

/// What [`seal_buffered_sse`] did with a buffered body's trailing bytes.
#[derive(Debug, PartialEq, Eq)]
pub enum SseTailSeal {
    /// The body already ended on a frame terminator; nothing to do.
    Terminated,
    /// A final frame the upstream never terminated, but which parses:
    /// the missing terminator bytes were appended.
    Completed { padded: usize },
    /// A final frame that cannot be parsed, and so cannot be scanned:
    /// it was cut from the buffer.
    Dropped { dropped: usize },
}

/// What [`seal_buffered_sse`] did to a buffered body.
#[derive(Debug)]
pub struct BufferedSseSeal {
    /// The trailing, unterminated fragment's disposition (#1091).
    pub tail: SseTailSeal,
    /// The payloads of terminated frames excised because they are not one
    /// JSON document (#1100) — plain text, or several `data:` lines that
    /// do not join into one.
    ///
    /// They are gone from the buffer, and the caller MUST fold them into
    /// the text it hands the block scan: nothing can mask such a payload,
    /// but a forbidden literal in one still has to block the response.
    pub excised: Vec<String>,
    /// How many bytes that excision removed (log detail).
    pub excised_bytes: usize,
}

impl BufferedSseSeal {
    /// Whether anything was removed from the buffer. A buffer left empty
    /// by a cut has nothing scanned in it and must be refused; one that
    /// was empty to begin with is just an empty upstream response.
    pub fn cut_anything(&self) -> bool {
        matches!(self.tail, SseTailSeal::Dropped { .. }) || !self.excised.is_empty()
    }
}

/// Seal a fully-buffered SSE body so a guardrail scan and the redaction
/// pass read the SAME frames, and so no frame reaches the client whose
/// payload neither of them could parse (#1091, #1100).
///
/// Two passes run over such a buffer and they used to disagree about what
/// it contains: the line-based block scan reads whatever `data:` lines it
/// finds and parses each one, while the frame-based redactor walks
/// terminator-delimited frames. Wherever they disagreed, something
/// unscanned reached the client. Both shapes of disagreement are resolved
/// here, BEFORE either pass runs:
///
/// - **The trailing fragment** (#1091) — a non-conformant upstream can end
///   mid-frame. If it parses, or carries nothing a scan could read (no
///   `data:` line at all, an empty payload, or the `[DONE]` sentinel), the
///   terminator it left off is completed and it becomes an ordinary frame
///   to both passes. If it does not, it is cut.
/// - **A terminated frame whose payload is not one JSON document** (#1100)
///   — plain text, or `data:` lines that do not join into one document.
///   Neither pass could read it: the scan `continue`s past a line it
///   cannot parse, and the redactor skips a frame with no parsed payload,
///   so it was released byte-for-byte having been seen by nothing. Nothing
///   can mask such a payload structurally, so it is excised and returned
///   in [`BufferedSseSeal::excised`] for the caller's block scan to read.
///
/// A caller whose buffer is left empty by either cut has nothing scanned
/// at all and must refuse (`unscannable_body`) rather than answer with an
/// empty 200.
///
/// What this does NOT establish, and must not be read as establishing:
/// that everything released was *understood*. The test here is whether a
/// payload PARSES, because that is the most this layer can decide without
/// knowing the route's event vocabulary. A frame carrying valid JSON of a
/// `type` no pass models still travels through unread; that predates #1100
/// and closing it would cut responses that reach clients today, so it is
/// deliberately left (see #1100 for the reasoning). Do not build on a
/// stronger invariant than the one stated above.
///
/// A 200 body that is not SSE at all — what an upstream ignoring
/// `stream: true` returns — used to reach here too, and was released with
/// a `\n\n` appended to it. It no longer does: `/v1/responses` and
/// `/v1/messages` choose their relay branch from the upstream's own
/// content type (`dispatch::upstream_body_is_sse`), so such a body takes
/// the non-streaming buffered scan+mask path instead of this one.
///
/// Note what is NOT cut: a frame carrying several `data:` lines that join
/// into one JSON document is a well-formed frame, and is scanned and
/// masked like any other. The payload is the lines joined with `\n` —
/// reading only the first is the truncation #1100 is about, not a reason
/// to drop the frame.
pub fn seal_buffered_sse(buf: &mut Vec<u8>) -> BufferedSseSeal {
    let tail = seal_sse_tail(buf);
    let (excised, excised_bytes) = excise_unscannable_frames(buf);
    BufferedSseSeal {
        tail,
        excised,
        excised_bytes,
    }
}

/// Resolve the unterminated trailing fragment (#1091). See
/// [`seal_buffered_sse`].
///
/// Pads by what is MISSING, not a fixed `\n\n`: a fragment that already
/// ends in half its terminator needs only the other half, and a full pad
/// would leave a stray blank line in the released bytes. The upstream's own
/// line ending is matched, so a CRLF (or CR) stream stays one.
fn seal_sse_tail(buf: &mut Vec<u8>) -> SseTailSeal {
    let end = last_frame_end(buf);
    if end == buf.len() {
        // A CRLF stream cut between the `\r` and the `\n` of its last blank
        // line: that `\r` already ends the frame, but a client that frames on
        // `\r\n\r\n` alone would never see it end.
        if buf.ends_with(b"\r\n\r") {
            buf.push(b'\n');
            return SseTailSeal::Completed { padded: 1 };
        }
        return SseTailSeal::Terminated;
    }
    // An empty payload and the `[DONE]` sentinel carry no text (the scan
    // passes skip both), so cutting one protects nothing and takes the
    // terminal event the client is waiting for with it.
    let scannable = frame_payload(&buf[end..]).is_none_or(|p| payload_scannable(&p));
    if !scannable {
        let dropped = buf.len() - end;
        buf.truncate(end);
        return SseTailSeal::Dropped { dropped };
    }
    // How much of its terminator the FRAGMENT wrote — read `buf` here and a
    // one-byte fragment borrows the previous frame's terminator to match a
    // longer pattern, so the pad comes up short and the seal leaves a tail
    // behind. A fragment that stopped part-way through its terminator says
    // which style it was writing; one that stopped right after its payload
    // says nothing, so the frames before it are the only evidence.
    let frag = &buf[end..];
    let crlf_stream = buf[..end].ends_with(b"\r\n\r\n");
    let cr_stream = buf[..end].ends_with(b"\r\r");
    let pad: &[u8] = if frag.ends_with(b"\r\n") {
        b"\r\n"
    } else if frag.ends_with(b"\r") && crlf_stream {
        b"\n\r\n"
    } else if frag.ends_with(b"\r") {
        b"\r"
    } else if frag.ends_with(b"\n") {
        b"\n"
    } else if crlf_stream {
        b"\r\n\r\n"
    } else if cr_stream {
        b"\r\r"
    } else {
        b"\n\n"
    };
    buf.extend_from_slice(pad);
    SseTailSeal::Completed { padded: pad.len() }
}

/// Cut every terminated frame whose payload is not one JSON document
/// (#1100), returning those payloads and the bytes removed. See
/// [`seal_buffered_sse`].
///
/// Runs AFTER the tail seal, so a fragment that was padded into a frame is
/// judged by the same rule as the frames before it.
fn excise_unscannable_frames(buf: &mut Vec<u8>) -> (Vec<String>, usize) {
    // A frame with no `data:` line at all is a comment or a keepalive:
    // there is nothing in it for a scan to read and nothing for a mask to
    // rewrite, so it is not a bypass.
    let unscannable =
        |frame: &[u8]| matches!(frame_payload(frame), Some(p) if !payload_scannable(&p));
    // Look before copying. Every buffered response reaches this, and almost
    // none of them has a frame to cut, so the common path must not rebuild
    // the buffer to discover that.
    let mut rest: &[u8] = buf;
    let mut any = false;
    while let Some((pos, len)) = frame_terminator(rest) {
        if unscannable(&rest[..pos]) {
            any = true;
            break;
        }
        rest = &rest[pos + len..];
    }
    if !any {
        return (Vec::new(), 0);
    }

    let mut excised: Vec<String> = Vec::new();
    let mut excised_bytes = 0usize;
    let mut kept: Vec<u8> = Vec::with_capacity(buf.len());
    let mut rest: &[u8] = buf;
    while let Some((pos, len)) = frame_terminator(rest) {
        match frame_payload(&rest[..pos]) {
            Some(p) if !payload_scannable(&p) => {
                excised.push(p.into_owned());
                excised_bytes += pos + len;
            }
            _ => kept.extend_from_slice(&rest[..pos + len]),
        }
        rest = &rest[pos + len..];
    }
    // Empty after the tail seal, but appending it keeps this function
    // correct on its own terms rather than on its caller's.
    kept.extend_from_slice(rest);
    *buf = kept;
    (excised, excised_bytes)
}

fn is_tool_use(block: &Value) -> bool {
    matches!(
        block.get("type").and_then(Value::as_str),
        Some("tool_use" | "mcp_tool_use" | "server_tool_use")
    )
}

/// Mask a fully-buffered Anthropic-native SSE response (the `/v1/messages`
/// passthrough hold-back). Text deltas are reassembled per content-block
/// `index` (a masked span can cross frame boundaries), masked once, and
/// the full masked text re-emitted on the channel's first frame;
/// `input_json_delta` channels are masked as complete JSON documents — for
/// every block that streams one, `server_tool_use` and `mcp_tool_use`
/// included, as [`redact_anthropic_response`] does. Tool-result blocks
/// arriving in `content_block_start` are not scanned or masked. `None` =
/// nothing matched, forward the original bytes byte-identical.
pub fn redact_anthropic_sse(
    chain: &dyn Guardrail,
    raw: &[u8],
) -> Option<(Vec<u8>, RedactionCounts)> {
    if !chain.redacts_output() {
        return None;
    }
    let (frames, trailing) = split_sse_frames(raw);
    let mut counts = RedactionCounts::new();
    // Where in its frame's payload a rewritten value goes.
    #[derive(Clone, Copy)]
    enum Site {
        DeltaText,
        DeltaPartialJson,
        BlockStartText,
        BlockStartInput,
    }
    let path = |site: Site| match site {
        Site::DeltaText => ("delta", "text"),
        Site::DeltaPartialJson => ("delta", "partial_json"),
        Site::BlockStartText => ("content_block", "text"),
        Site::BlockStartInput => ("content_block", "input"),
    };
    let mut text_channels: BTreeMap<u64, DeltaChannel<(usize, Site)>> = BTreeMap::new();
    let mut whole_inputs: Vec<usize> = Vec::new();
    let mut json_channels: BTreeMap<u64, DeltaChannel<(usize, Site)>> = BTreeMap::new();

    for (fi, frame) in frames.iter().enumerate() {
        let Some(data) = frame.data() else {
            continue;
        };
        let index = data.get("index").and_then(Value::as_u64).unwrap_or(0);
        let text_at = |site: Site| {
            let (outer, inner) = path(site);
            data.get(outer)
                .and_then(|o| o.get(inner))
                .and_then(Value::as_str)
                .filter(|t| !t.is_empty())
        };
        match data.get("type").and_then(Value::as_str) {
            Some("content_block_delta") => {
                let (channels, site) = match data
                    .get("delta")
                    .and_then(|d| d.get("type"))
                    .and_then(Value::as_str)
                {
                    Some("text_delta") => (&mut text_channels, Site::DeltaText),
                    Some("input_json_delta") => (&mut json_channels, Site::DeltaPartialJson),
                    _ => continue,
                };
                if let Some(text) = text_at(site) {
                    channels.entry(index).or_default().push((fi, site), text);
                }
            }
            Some("content_block_start") => {
                if let Some(block) = data.get("content_block").filter(|b| is_tool_use(b)) {
                    offer_tool_name(chain, Direction::Output, block.get("name"));
                    if block.get("input").is_some_and(|i| !i.is_null()) {
                        whole_inputs.push(fi);
                    }
                }
                // A `text` block may open with non-empty initial text; it
                // belongs at the head of the same channel as its deltas.
                let site = Site::BlockStartText;
                if let Some(text) = text_at(site) {
                    text_channels
                        .entry(index)
                        .or_default()
                        .push((fi, site), text);
                }
            }
            _ => {}
        }
    }

    let mut edits: Vec<(usize, Site, Value)> = Vec::new();

    // Arguments a block opens with whole, instead of streaming them.
    for fi in whole_inputs {
        let input = frames[fi]
            .data()
            .and_then(|mut d| Some(d.get_mut("content_block")?.get_mut("input")?.take()));
        if let Some(mut input) = input {
            let mut local = RedactionCounts::new();
            redact_value_strings(chain, Direction::Output, &mut input, &mut local);
            if !local.is_empty() {
                edits.push((fi, Site::BlockStartInput, input));
                merge_counts(&mut counts, local);
            }
        }
    }
    let mut rewrite = |channel: &DeltaChannel<(usize, Site)>, text: String| {
        edits.extend(
            channel
                .rewritten(text)
                .map(|((fi, site), text)| (fi, site, Value::String(text))),
        );
    };
    for channel in text_channels.values() {
        if let Some(r) = chain.redact_output_text(&channel.text) {
            rewrite(channel, r.text);
            merge_counts(&mut counts, r.counts);
        }
    }
    for channel in json_channels.values() {
        let mut rewritten = channel.text.clone();
        let mut local = RedactionCounts::new();
        redact_json_encoded(chain, Direction::Output, &mut rewritten, &mut local);
        if !local.is_empty() {
            rewrite(channel, rewritten);
            merge_counts(&mut counts, local);
        }
    }

    if counts.is_empty() {
        return None;
    }
    edits.sort_by_key(|(fi, ..)| *fi);
    let mut edits = edits.into_iter().peekable();
    let mut out = Vec::with_capacity(raw.len());
    for (fi, frame) in frames.iter().enumerate() {
        let mut changed = None;
        while let Some((_, site, value)) = edits.next_if(|(at, ..)| *at == fi) {
            let (outer, inner) = path(site);
            if changed.is_none() {
                changed = frame.data();
            }
            let slot = changed
                .as_mut()
                .and_then(|d| d.get_mut(outer)?.get_mut(inner));
            if let Some(slot) = slot {
                *slot = value;
            }
        }
        match changed {
            Some(data) => out.extend_from_slice(&frame.render(&data)),
            None => out.extend_from_slice(frame.raw),
        }
        out.extend_from_slice(frame.term);
    }
    out.extend_from_slice(trailing);
    Some((out, counts))
}

/// The concatenated TEXT-channel content of a buffered Anthropic-native
/// SSE stream (per content-block `index` order, `content_block_start`
/// head text included). Used to rebuild the content-capture accumulator
/// after a segment (provider-side) mask rewrote the held bytes — the
/// sync redactor can't reproduce a provider mask (#932 × AISIX-Cloud#947).
pub fn anthropic_sse_text(raw: &[u8]) -> String {
    let (frames, _) = split_sse_frames(raw);
    let mut channels: BTreeMap<u64, String> = BTreeMap::new();
    for frame in &frames {
        let Some(data) = frame.data() else {
            continue;
        };
        let index = data.get("index").and_then(Value::as_u64).unwrap_or(0);
        let text = match data.get("type").and_then(Value::as_str) {
            Some("content_block_delta") => data
                .get("delta")
                .filter(|d| d.get("type").and_then(Value::as_str) == Some("text_delta"))
                .and_then(|d| d.get("text"))
                .and_then(Value::as_str),
            Some("content_block_start") => data
                .get("content_block")
                .and_then(|b| b.get("text"))
                .and_then(Value::as_str),
            _ => None,
        };
        if let Some(t) = text {
            channels.entry(index).or_default().push_str(t);
        }
    }
    channels.into_values().collect()
}

/// The concatenated client-visible delta content of a buffered `/v1/responses`
/// SSE stream (channel order). Same capture-rebuild role as
/// [`anthropic_sse_text`].
pub fn responses_sse_text(raw: &[u8]) -> String {
    let (frames, _) = split_sse_frames(raw);
    // First-seen channel order (NOT key order): the rebuilt capture must
    // read in the order the client saw the channels emitted.
    let mut channels: Vec<(String, String)> = Vec::new();
    for frame in &frames {
        let Some(data) = frame.data() else {
            continue;
        };
        let kind = match data.get("type").and_then(Value::as_str) {
            Some(kind @ ("response.output_text.delta" | "response.refusal.delta")) => kind,
            _ => continue,
        };
        let Some(t) = data.get("delta").and_then(Value::as_str) else {
            continue;
        };
        let key = match data.get("item_id").and_then(Value::as_str) {
            Some(id) => format!(
                "{kind}/{id}/{}",
                data.get("content_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            ),
            None => format!(
                "{kind}/{}/{}",
                data.get("output_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                data.get("content_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            ),
        };
        match channels.iter_mut().find(|(k, _)| *k == key) {
            Some((_, buf)) => buf.push_str(t),
            None => channels.push((key, t.to_owned())),
        }
    }
    channels.into_iter().map(|(_, text)| text).collect()
}

// ─── Responses-API SSE rewrite ───────────────────────────────────────────────

/// Mask a fully-buffered Responses-API SSE byte stream (the `/v1/responses`
/// verbatim hold-back and the cross-provider bridge release). Delta events
/// are reassembled per channel (`output_text.delta`, `refusal.delta`,
/// `function_call_arguments.delta`, `mcp_call_arguments.delta`,
/// `custom_tool_call_input.delta`, each by item), masked once, and
/// re-emitted on the channel's first frame; the aggregate events carry
/// complete texts and are masked directly — each channel's own `*.done`
/// event by its own arm, and `output_item.done` / `response.completed`
/// (`.incomplete`, `.failed`) through [`redact_responses_item`], so the
/// latter cover the same slots as [`redact_responses_response`] and no
/// more. Both `*.added` and `*.done` aggregate forms are authoritative;
/// deterministic masking keeps them consistent with the delta channels.
/// `None` = nothing matched, forward the original bytes byte-identical.
pub fn redact_responses_sse(
    chain: &dyn Guardrail,
    raw: &[u8],
) -> Option<(Vec<u8>, RedactionCounts)> {
    redact_responses_sse_with(chain, raw, None)
}

/// [`redact_responses_sse`] over the frames a window relay still holds at the
/// end of a stream, whose deltas before them went out (and were counted) as
/// their windows cleared. A frame that repeats only texts of `held_whole`
/// (each channel's whole text, as the relay received it) is left for the
/// relay to rewrite to what the client received; any other text repeating
/// one of them is masked as an echo and not counted again.
pub(crate) fn redact_responses_sse_after_deltas(
    chain: &dyn Guardrail,
    raw: &[u8],
    held_whole: &std::collections::BTreeSet<String>,
) -> Option<(Vec<u8>, RedactionCounts)> {
    redact_responses_sse_with(chain, raw, Some(held_whole))
}

fn redact_responses_sse_with(
    chain: &dyn Guardrail,
    raw: &[u8],
    echoes_of: Option<&std::collections::BTreeSet<String>>,
) -> Option<(Vec<u8>, RedactionCounts)> {
    if !chain.redacts_output() {
        return None;
    }
    let (frames, trailing) = split_sse_frames(raw);
    let mut counts = RedactionCounts::new();

    // Delta channels, by event-type discriminant and channel key.
    let mut text_channels: BTreeMap<String, DeltaChannel<usize>> = BTreeMap::new();
    let mut args_channels: BTreeMap<String, DeltaChannel<usize>> = BTreeMap::new();
    // The frames that are not deltas, which may carry a complete text.
    let mut aggregates: Vec<usize> = Vec::new();

    fn channel_key(data: &Value) -> String {
        // item_id is the stable discriminator; fall back to output_index +
        // content_index for encoders that omit it.
        match data.get("item_id").and_then(Value::as_str) {
            Some(id) => format!(
                "{id}/{}",
                data.get("content_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            ),
            None => format!(
                "{}/{}",
                data.get("output_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                data.get("content_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            ),
        }
    }

    for (fi, frame) in frames.iter().enumerate() {
        let Some(data) = frame.data() else {
            continue;
        };
        let ty = data.get("type").and_then(Value::as_str).unwrap_or("");
        let (channels, key) = match ty {
            "response.output_text.delta" | "response.refusal.delta" => {
                (&mut text_channels, format!("{ty}/{}", channel_key(&data)))
            }
            // MCP tool calls stream their JSON-encoded arguments on their
            // own event; the scan reads it, so the mask has to (#1027).
            "response.function_call_arguments.delta" | "response.mcp_call_arguments.delta" => {
                (&mut args_channels, channel_key(&data))
            }
            // A custom tool's input is free-form text, not a JSON-encoded
            // argument object, so it masks through the plain text channel
            // rather than the args one. It needs a channel at all because
            // `redact_responses_item` masks the same string on the
            // terminal item: without this the caller is handed the masked
            // text on `output_item.done` and the unmasked text on the
            // delta it assembled the input from.
            "response.custom_tool_call_input.delta" => (&mut text_channels, channel_key(&data)),
            _ => {
                if !ty.ends_with(".delta") {
                    aggregates.push(fi);
                }
                continue;
            }
        };
        if let Some(text) = data.get("delta").and_then(Value::as_str) {
            if !text.is_empty() {
                channels.entry(key).or_default().push(fi, text);
            }
        }
    }

    // Rewrite the delta channels (first frame gets the full masked text).
    let mut deltas: Vec<(usize, String)> = Vec::new();
    for channel in text_channels.values() {
        if let Some(r) = chain.redact_output_text(&channel.text) {
            deltas.extend(channel.rewritten(r.text));
            merge_counts(&mut counts, r.counts);
        }
    }
    for channel in args_channels.values() {
        let mut rewritten = channel.text.clone();
        let mut local = RedactionCounts::new();
        redact_json_encoded(chain, Direction::Output, &mut rewritten, &mut local);
        if !local.is_empty() {
            deltas.extend(channel.rewritten(rewritten));
            merge_counts(&mut counts, local);
        }
    }

    // Aggregate events carry complete texts — mask them in place. One that
    // repeats a delta channel or an earlier aggregate is an echo: its matches
    // are counted where the text first appeared (the count is per span
    // served, not per wire occurrence). A collector is told the same thing,
    // so a monitor preview counts what this pass counts.
    let argument_texts = |encoded: &str| {
        let collector = SegmentCollector::default();
        redact_json_encoded(
            &collector,
            Direction::Output,
            &mut encoded.to_owned(),
            &mut RedactionCounts::new(),
        );
        collector.take().into_iter().map(|s| s.text)
    };
    let mut seen: std::collections::HashSet<String> = text_channels
        .values()
        .map(|channel| channel.text.clone())
        .chain(args_channels.values().flat_map(|c| argument_texts(&c.text)))
        .chain(
            echoes_of
                .into_iter()
                .flatten()
                .flat_map(|known| std::iter::once(known.clone()).chain(argument_texts(known))),
        )
        .collect();
    let mut rendered: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for fi in aggregates {
        let Some(mut data) = frames[fi].data() else {
            continue;
        };
        let collector = SegmentCollector::default();
        redact_responses_aggregate(
            &collector,
            Direction::Output,
            &mut data.clone(),
            &mut RedactionCounts::new(),
        );
        let texts = collector.take();
        // A frame that only repeats message texts the relay already holds
        // whole is left as it is: the relay rewrites each to what the client
        // received, and scanning it again would rescan the whole response
        // once per such frame and count each value again. A frame carrying a
        // tool call is masked here, since that rewrite cannot reach a text
        // inside its encoded arguments.
        if let Some(known) = echoes_of {
            if repeats_only_message_text(&data) && texts.iter().all(|s| known.contains(&s.text)) {
                continue;
            }
        }
        let new_texts: Vec<String> = texts
            .into_iter()
            .filter(|s| s.role == aisix_guardrails::SegmentRole::Rewritable)
            .map(|s| s.text)
            .filter(|text| !seen.contains(text))
            .collect();
        let aggregate = if new_texts.is_empty() {
            Direction::OutputEcho
        } else {
            Direction::Output
        };
        seen.extend(new_texts);
        let mut local = RedactionCounts::new();
        redact_responses_aggregate(chain, aggregate, &mut data, &mut local);
        if !local.is_empty() {
            rendered.insert(fi, frames[fi].render(&data));
            if !matches!(aggregate, Direction::OutputEcho) {
                merge_counts(&mut counts, local);
            }
        }
    }

    if deltas.is_empty() && rendered.is_empty() {
        return None;
    }
    let mut deltas: HashMap<usize, String> = deltas.into_iter().collect();
    let mut out = Vec::with_capacity(raw.len());
    for (fi, frame) in frames.iter().enumerate() {
        let delta = deltas
            .remove(&fi)
            .and_then(|text| Some((text, frame.data()?)));
        if let Some((text, mut data)) = delta {
            data["delta"] = Value::String(text);
            drop_logprobs_beside(&mut data, Value::Array(Vec::new()));
            out.extend_from_slice(&frame.render(&data));
        } else {
            out.extend_from_slice(rendered.get(&fi).map_or(frame.raw, Vec::as_slice));
        }
        out.extend_from_slice(frame.term);
    }
    out.extend_from_slice(trailing);
    Some((out, counts))
}

/// Whether a Responses aggregate event carries text only where a message
/// does (its text and refusal parts), never inside a tool call's input or
/// encoded arguments.
fn repeats_only_message_text(data: &Value) -> bool {
    let is_message = |item: &Value| {
        matches!(
            item.get("type").and_then(Value::as_str),
            Some("message" | "reasoning")
        )
    };
    match data.get("type").and_then(Value::as_str).unwrap_or("") {
        "response.output_text.done"
        | "response.refusal.done"
        | "response.content_part.added"
        | "response.content_part.done" => true,
        "response.output_item.added" | "response.output_item.done" => {
            data.get("item").is_some_and(is_message)
        }
        "response.completed" | "response.incomplete" | "response.failed" => data
            .get("response")
            .and_then(|r| r.get("output"))
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().all(is_message)),
        _ => false,
    }
}

/// Mask the complete texts a Responses aggregate event (`*.done`, a part,
/// an item, the terminal response) carries.
pub(crate) fn redact_responses_aggregate(
    chain: &dyn Guardrail,
    aggregate: Direction,
    data: &mut Value,
    local: &mut RedactionCounts,
) {
    let ty = data
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    match ty.as_str() {
        "response.output_text.done" => {
            apply_to_text_beside_logprobs(
                chain,
                aggregate,
                data,
                "text",
                Value::Array(Vec::new()),
                local,
            );
        }
        "response.refusal.done" => {
            if let Some(refusal) = data.get_mut("refusal") {
                apply_to_value_string(chain, aggregate, refusal, local);
            }
        }
        // The part union also carries `reasoning_text` (a reasoning
        // item's content), which is generated reasoning and out of the
        // output scope — the same part types `redact_responses_item`
        // walks on a message, and no others.
        "response.content_part.added" | "response.content_part.done" => {
            let part = data.get_mut("part");
            let field = part
                .as_deref()
                .and_then(|part| part.get("type"))
                .and_then(Value::as_str)
                .and_then(|kind| match kind {
                    "output_text" | "text" | "input_text" => Some("text"),
                    "refusal" => Some("refusal"),
                    _ => None,
                });
            if let (Some(field), Some(part)) = (field, part) {
                apply_to_text_beside_logprobs(
                    chain,
                    aggregate,
                    part,
                    field,
                    Value::Array(Vec::new()),
                    local,
                );
            }
        }
        "response.function_call_arguments.done" | "response.mcp_call_arguments.done" => {
            if let Some(Value::String(args)) = data.get_mut("arguments") {
                let mut owned = std::mem::take(args);
                redact_json_encoded(chain, aggregate, &mut owned, local);
                *args = owned;
            }
        }
        "response.custom_tool_call_input.done" => {
            if let Some(input) = data.get_mut("input") {
                apply_to_value_string(chain, aggregate, input, local);
            }
        }
        "response.output_item.added" | "response.output_item.done" => {
            if let Some(item) = data.get_mut("item") {
                redact_responses_item(chain, aggregate, item, local);
            }
        }
        "response.completed" | "response.incomplete" | "response.failed" => {
            if let Some(Value::Array(items)) =
                data.get_mut("response").and_then(|r| r.get_mut("output"))
            {
                for item in items {
                    redact_responses_item(chain, aggregate, item, local);
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run `chain`'s input hook over a Messages body as the endpoint does.
    async fn screen_anthropic(
        chain: &dyn Guardrail,
        body: &mut Value,
        counts: &mut RedactionCounts,
        hits: &mut Vec<aisix_core::models::GuardrailMonitorHit>,
    ) -> aisix_guardrails::GuardrailVerdict {
        let parsed = aisix_provider_anthropic::parse_inbound_request_for_scan(body).unwrap();
        Screening {
            chain,
            dir: Direction::Input,
            model: None,
            signed: anthropic_signed_reasoning_texts(body),
            unreleased: Vec::new(),
            joined: false,
            redactions: counts,
            monitor_hits: hits,
        }
        .run(
            &mut (body, parsed),
            |(body, parsed), rewritten| anthropic_whole_text(body, parsed, rewritten),
            |g, (body, _)| redact_anthropic_request(g, body),
        )
        .await
        .verdict
    }
    use aisix_gateway::{ChatDelta, ChatMessage};
    use aisix_guardrails::{builtin_rule, GuardrailChain, PiiAction, PiiGuardrail};
    use serde_json::json;
    use std::sync::Arc;

    fn mask_chain(hook: aisix_core::models::GuardrailHookPoint) -> Arc<dyn Guardrail> {
        let g = PiiGuardrail::new(
            vec![
                builtin_rule("email", PiiAction::Mask).unwrap(),
                builtin_rule("china_mobile", PiiAction::Mask).unwrap(),
            ],
            hook,
            262_144,
            false,
        );
        Arc::new(GuardrailChain::new(vec![Arc::new(g)]))
    }

    fn both() -> Arc<dyn Guardrail> {
        mask_chain(aisix_core::models::GuardrailHookPoint::Both)
    }

    /// Everything `walk` is offered, in order.
    fn offered(walk: impl FnOnce(&dyn Guardrail)) -> Vec<String> {
        collect_segments(walk).into_iter().map(|s| s.text).collect()
    }

    fn document_request() -> Value {
        let doc = |n: u32, source: Value| {
            json!({"type": "document", "title": format!("title{n}@corp.example"),
                   "context": format!("context{n}@corp.example"), "source": source})
        };
        let search_result = |n: u32| {
            json!({"type": "search_result", "source": "https://kb.example/1",
                   "title": format!("title{n}@corp.example"),
                   "content": [{"type": "text", "text": format!("data{n}@corp.example")}]})
        };
        json!({
            "model": "claude",
            "messages": [
                {"role": "user", "content": [
                    doc(1, json!({"type": "text", "media_type": "text/plain", "data": "data1@corp.example"})),
                    doc(2, json!({"type": "content", "content": "data2@corp.example"})),
                    doc(3, json!({"type": "content", "content": [
                        {"type": "text", "text": "data3@corp.example"}
                    ]})),
                    doc(4, json!({"type": "base64", "media_type": "application/pdf", "data": "QUJD"})),
                    search_result(7),
                ]},
                {"role": "assistant", "content": [
                    {"type": "mcp_tool_use", "id": "m1", "server_name": "crm", "name": "crm_lookup",
                     "input": {"q": "data4@corp.example"}},
                    {"type": "mcp_tool_result", "tool_use_id": "m1", "is_error": false,
                     "content": [{"type": "text", "text": "data5@corp.example"}]},
                    {"type": "server_tool_use", "id": "s1", "name": "web_search",
                     "input": {"query": "left@corp.example"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [
                        doc(6, json!({"type": "text", "media_type": "text/plain", "data": "data6@corp.example"})),
                        search_result(8),
                    ]},
                ]},
            ]
        })
    }

    /// Both readers of a `/v1/messages` request see the same document and
    /// MCP-block text, and a mask rewrites all of it.
    #[test]
    fn documents_search_results_and_replayed_mcp_blocks_are_read_by_both_views_and_masked() {
        let mut body = document_request();
        let walked = offered(|g| {
            redact_anthropic_request(g, &mut body);
        });
        let parsed = serde_json::to_string(
            &aisix_provider_anthropic::parse_inbound_request_for_scan(&body).unwrap(),
        )
        .unwrap();
        let mut wanted: Vec<String> = (1..=8).map(|n| format!("data{n}@corp.example")).collect();
        for n in [1, 2, 3, 4, 6] {
            wanted.push(format!("title{n}@corp.example"));
            wanted.push(format!("context{n}@corp.example"));
        }
        wanted.extend([7, 8].map(|n| format!("title{n}@corp.example")));
        wanted.push("crm_lookup".into());
        for text in &wanted {
            assert!(walked.contains(text), "walker: {text}");
            assert!(parsed.contains(text.as_str()), "parsed view: {text}");
        }
        assert!(!walked.iter().any(|t| t.contains("QUJD")));
        assert!(!parsed.contains("left@corp.example") && !parsed.contains("QUJD"));

        redact_anthropic_request(both().as_ref(), &mut body);
        let sent = body.to_string();
        assert_eq!(sent.matches("@corp.example").count(), 1, "{sent}");
        assert!(sent.contains("left@corp.example"));
        // A conversion forwards the text of documents and search results,
        // and drops a replayed MCP call.
        let dispatched = serde_json::to_string(
            &aisix_provider_anthropic::parse_inbound_request(&document_request()).unwrap(),
        )
        .unwrap();
        for n in [1, 2, 3, 6, 7, 8] {
            for field in ["title", "data"] {
                assert!(
                    dispatched.contains(&format!("{field}{n}@")),
                    "{field}{n}: {dispatched}"
                );
            }
        }
        assert!(!dispatched.contains("data5@"), "{dispatched}");
    }

    #[test]
    fn a_legacy_function_call_is_masked_like_a_tool_call() {
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "assistant", "content": null,
                 "function_call": {"name": "send_mail", "arguments": "{\"to\":\"a@corp.example\"}"}},
            ],
        }))
        .unwrap();
        let walked = offered(|g| {
            redact_chat_format(g, &mut req);
        });
        assert_eq!(walked, ["send_mail", "to", "a@corp.example"]);
        let counts = redact_chat_format(both().as_ref(), &mut req);
        assert_eq!(counts.get("email"), Some(&1));
        assert!(!req.messages[0].extra["function_call"]
            .to_string()
            .contains("a@corp.example"));
    }

    #[test]
    fn completions_suffix_and_speech_instructions_are_masked() {
        let mut body =
            json!({"model": "m", "prompt": "a@corp.example", "suffix": "b@corp.example"});
        redact_completions_request(both().as_ref(), &mut body);
        assert!(!body.to_string().contains("@corp.example"), "{body}");
        let mut body =
            json!({"model": "m", "input": "a@corp.example", "instructions": "b@corp.example"});
        redact_speech_request(both().as_ref(), &mut body);
        assert!(!body.to_string().contains("@corp.example"), "{body}");
        // A value of another type is left to the upstream.
        let mut body = json!({"model": "m", "input": "hi", "instructions": ["b@corp.example"]});
        redact_speech_request(both().as_ref(), &mut body);
        assert_eq!(body["instructions"], json!(["b@corp.example"]));
    }

    #[test]
    fn a_response_masks_hosted_tool_inputs_and_leaves_their_results() {
        let mut body = json!({"content": [
            {"type": "server_tool_use", "id": "s1", "name": "web_search",
             "input": {"query": "a@corp.example"}},
            {"type": "mcp_tool_use", "id": "m1", "server_name": "crm", "name": "lookup",
             "input": {"q": "b@corp.example"}},
            {"type": "mcp_tool_result", "tool_use_id": "m1", "is_error": false,
             "content": [{"type": "text", "text": "kept@corp.example"}]},
        ]});
        let walked = offered(|g| {
            redact_anthropic_response(g, &mut body);
        });
        assert_eq!(
            walked,
            [
                "web_search",
                "query",
                "a@corp.example",
                "lookup",
                "q",
                "b@corp.example"
            ]
        );
        let counts = redact_anthropic_response(both().as_ref(), &mut body);
        assert_eq!(counts.get("email"), Some(&2));
        let sent = body.to_string();
        assert!(
            !sent.contains("a@corp") && !sent.contains("b@corp"),
            "{sent}"
        );
        assert!(sent.contains("kept@corp.example"));
    }

    // ── latest-turn window, wire level (AISIX-Cloud#1558) ────────────────
    //
    // The mask walkers rewrite raw slots and have no parsed `ChatFormat` to
    // index against, so each wire shape answers the boundary question for
    // itself. These pin the three answers against the one
    // `aisix_guardrails::latest_turn_view` gives the check pass.

    #[test]
    fn chat_window_starts_after_the_last_assistant_message() {
        let req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "fresh"},
                {"role": "tool", "content": "result", "tool_call_id": "c1"},
            ],
        }))
        .unwrap();
        assert_eq!(chat_latest_turn_start(&req.messages), 3);
    }

    /// The wire-level twin of
    /// `chain::tests::a_trailing_assistant_prefill_does_not_close_the_window`.
    #[test]
    fn a_trailing_assistant_message_does_not_close_the_window_on_any_wire() {
        let chat: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "answered"},
                {"role": "user", "content": "fresh"},
                {"role": "assistant", "content": "Sure, here is"},
            ],
        }))
        .unwrap();
        assert_eq!(chat_latest_turn_start(&chat.messages), 2);

        let anthropic = json!([
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "answered"},
            {"role": "user", "content": "fresh"},
            {"role": "assistant", "content": "Sure, here is"},
        ]);
        assert_eq!(
            anthropic_latest_turn_start(anthropic.as_array().unwrap()),
            2,
        );

        let responses = json!([
            {"role": "user", "content": "old"},
            {"role": "assistant", "type": "message",
             "content": [{"type": "output_text", "text": "answered"}]},
            {"role": "user", "content": "fresh"},
            {"type": "reasoning", "encrypted_content": "opaque"},
        ]);
        assert_eq!(
            responses_latest_turn_start(responses.as_array().unwrap()),
            2,
        );
    }

    /// The wire-level twin of
    /// `chain::tests::a_system_message_after_a_prefill_does_not_reopen_the_bypass`:
    /// a system message trailing the prefill must not make the prefill
    /// look answered on any of the three shapes.
    #[test]
    fn a_system_message_after_a_prefill_does_not_close_the_window() {
        let chat: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "secret"},
                {"role": "assistant", "content": "Sure, here is"},
                {"role": "system", "content": "trailing policy"},
            ],
        }))
        .unwrap();
        assert_eq!(chat_latest_turn_start(&chat.messages), 0);

        let chat_developer: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "secret"},
                {"role": "assistant", "content": "Sure, here is"},
                {"role": "developer", "content": "trailing policy"},
            ],
        }))
        .unwrap();
        assert_eq!(chat_latest_turn_start(&chat_developer.messages), 0);

        // The non-spec `role: "system"` entry Claude Code sends (#597).
        let anthropic = json!([
            {"role": "user", "content": "secret"},
            {"role": "assistant", "content": "Sure, here is"},
            {"role": "system", "content": "trailing policy"},
        ]);
        assert_eq!(
            anthropic_latest_turn_start(anthropic.as_array().unwrap()),
            0,
        );

        let responses = json!([
            {"role": "user", "content": "secret"},
            {"role": "assistant", "type": "message",
             "content": [{"type": "output_text", "text": "Sure, here is"}]},
            {"role": "developer", "content": "trailing policy"},
        ]);
        assert_eq!(
            responses_latest_turn_start(responses.as_array().unwrap()),
            0,
        );
    }

    /// A request that is nothing but one assistant prefill still has a
    /// window — the whole request.
    #[test]
    fn a_request_of_one_assistant_message_is_entirely_in_the_window() {
        let chat: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "assistant", "content": "Sure, here is"}],
        }))
        .unwrap();
        assert_eq!(chat_latest_turn_start(&chat.messages), 0);
    }

    #[test]
    fn chat_window_with_no_assistant_message_is_the_whole_request() {
        let req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "only"},
            ],
        }))
        .unwrap();
        assert_eq!(chat_latest_turn_start(&req.messages), 0);
    }

    /// An Anthropic tool loop: the assistant turn carrying `tool_use` is
    /// the boundary, and the `tool_result` answering it rides the final
    /// user message, which is inside the window whole.
    #[test]
    fn anthropic_window_starts_after_the_tool_use_turn() {
        let messages = json!([
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
            {"role": "user", "content": "call it"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "f", "input": {}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "result"}
            ]},
        ]);
        assert_eq!(anthropic_latest_turn_start(messages.as_array().unwrap()), 4,);
    }

    /// The Responses API spells a model turn as a typed item with no role
    /// at all, so `role: "assistant"` alone would put a whole agent tool
    /// loop inside the window.
    #[test]
    fn responses_window_treats_typed_model_items_as_the_boundary() {
        let items = json!([
            {"role": "user", "content": "old"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "result"},
        ]);
        // The tool RESULT is the caller answering, not a boundary — the
        // window opens right after the call.
        assert_eq!(responses_latest_turn_start(items.as_array().unwrap()), 2);
    }

    #[test]
    fn responses_window_opens_after_a_replayed_assistant_message() {
        let items = json!([
            {"role": "user", "content": "old"},
            {"role": "assistant", "type": "message",
             "content": [{"type": "output_text", "text": "reply"}]},
            {"role": "user", "content": "fresh"},
        ]);
        assert_eq!(responses_latest_turn_start(items.as_array().unwrap()), 2);
    }

    /// The window is what a `latest_turn` row reads; a row left on `all`
    /// must keep rewriting the history, so the walkers cannot simply skip
    /// out-of-window slots.
    #[test]
    fn an_all_row_still_masks_history_after_the_window_split() {
        let chain = both();
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "old alice@example.com"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "fresh bob@example.com"},
            ],
        }))
        .unwrap();
        let counts = redact_chat_format(chain.as_ref(), &mut req);
        assert_eq!(counts.get("email"), Some(&2), "{counts:?}");
        assert!(!req.messages[0].content_str().contains("alice@example.com"));
    }

    /// `message_scan_text` reads `extra["reasoning_content"]`, so this
    /// must rewrite it or a Mask rule reports a hit on reasoning it then
    /// forwards to the upstream verbatim. Nothing on the OpenAI wire signs
    /// this slot, so rewriting it is safe — unlike the Anthropic `thinking`
    /// block below.
    #[test]
    fn chat_format_masks_replayed_reasoning_content() {
        let chain = both();
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "who?"},
                {
                    "role": "assistant",
                    "content": "checking",
                    "reasoning_content": "the user meant a@x.com I think"
                }
            ]
        }))
        .unwrap();
        let counts = redact_chat_format(chain.as_ref(), &mut req);
        assert_eq!(
            req.messages[1]
                .extra
                .get("reasoning_content")
                .and_then(Value::as_str),
            Some("the user meant [EMAIL_REDACTED] I think"),
        );
        assert!(!counts.is_empty());
    }

    /// Reasoning content parts are masked like `reasoning_content` when
    /// unsigned, and left byte-identical (but handed to the scan-only
    /// tail) when a signature covers them.
    #[test]
    fn chat_format_masks_unsigned_reasoning_parts_only() {
        let chain = both();
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "who?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": [{"type": "text", "text": "mistral a@x.com"}]},
                        {"type": "thinking", "signature": "sig", "thinking": [{"type": "text", "text": "signed b@x.com"}]},
                        {"type": "thinking", "thinking": "anthropic e@x.com"},
                        {"type": "thinking", "thinking": "signed f@x.com", "signature": "sig"},
                        {"type": "reasoning", "summary": [
                            {"type": "summary_text", "text": "unsigned c@x.com", "signature": ""},
                            {"type": "summary_text", "text": "signed d@x.com", "signature": "sig"}
                        ]},
                        {"type": "text", "text": "answer"}
                    ]
                },
                {"role": "user", "content": "go on"}
            ]
        }))
        .unwrap();
        assert_eq!(
            chat_signed_reasoning_texts(&req)
                .into_iter()
                .map(|s| (s.text, s.in_latest_turn))
                .collect::<Vec<_>>(),
            vec![
                ("signed b@x.com".to_string(), false),
                ("signed f@x.com".to_string(), false),
                ("signed d@x.com".to_string(), false)
            ],
        );
        let counts = redact_chat_format(chain.as_ref(), &mut req);
        assert!(!counts.is_empty());
        let blocks = req.messages[1].content_blocks.as_ref().unwrap();
        assert_eq!(blocks[0]["thinking"][0]["text"], "mistral [EMAIL_REDACTED]");
        assert_eq!(blocks[1]["thinking"][0]["text"], "signed b@x.com");
        assert_eq!(blocks[2]["thinking"], "anthropic [EMAIL_REDACTED]");
        assert_eq!(blocks[3]["thinking"], "signed f@x.com");
        assert_eq!(blocks[4]["summary"][0]["text"], "unsigned [EMAIL_REDACTED]");
        assert_eq!(blocks[4]["summary"][1]["text"], "signed d@x.com");
    }

    /// C1: the `/v1/responses` scan reads a `reasoning` item's
    /// `content[].text` AND `summary[].text`, so the request mask has to
    /// reach both — otherwise a Mask rule matching there reported a hit,
    /// returned Allow, and dispatched the body with the match intact.
    #[test]
    fn responses_request_masks_reasoning_content_and_summary() {
        let chain = both();
        let mut body = json!({
            "model": "m",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "ask a@x.com"}],
                    "content": [{"type": "reasoning_text", "text": "or call 13800138000"}]
                }
            ]
        });
        let counts = redact_responses_request(chain.as_ref(), &mut body);
        let item = &body["input"][1];
        assert_eq!(
            item["summary"][0]["text"].as_str(),
            Some("ask [EMAIL_REDACTED]")
        );
        assert_eq!(
            item["content"][0]["text"].as_str(),
            Some("or call [CHINA_MOBILE_REDACTED]")
        );
        assert!(!counts.is_empty());
    }

    /// The mirror of the test above, and the reason the arm is gated on
    /// `Direction::Input`: reasoning the model GENERATED is out of the
    /// output-guardrail scope, so the response mask must leave a
    /// `reasoning` item in `output[]` byte-identical.
    #[test]
    fn responses_response_leaves_generated_reasoning_alone() {
        let chain = both();
        let mut body = json!({
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "ask a@x.com"}],
                    "content": [{"type": "reasoning_text", "text": "or call 13800138000"}]
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "reply to b@y.org"}]
                }
            ]
        });
        let before = body["output"][0].clone();
        redact_responses_response(chain.as_ref(), &mut body);
        assert_eq!(
            body["output"][0], before,
            "generated reasoning is untouched"
        );
        assert_eq!(
            body["output"][1]["content"][0]["text"].as_str(),
            Some("reply to [EMAIL_REDACTED]"),
            "the message item is still masked",
        );
    }

    /// A mask-action hit inside a signed `thinking` / `redacted_thinking`
    /// block is FORWARDED UNCHANGED — the deliberate exception to "no
    /// write-back channel means block" (#1104). The block is byte-identical
    /// afterwards, and the ordinary block beside it still masks, so this
    /// pins an exception for the signed block rather than an exemption for
    /// the whole message.
    #[test]
    fn signed_reasoning_is_forwarded_unchanged_while_its_neighbours_mask() {
        let chain = both();
        let mut body = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "mail a@x.com", "signature": "sig-abc"},
                    {"type": "redacted_thinking", "data": "opaque a@x.com blob"},
                    {"type": "text", "text": "also mail a@x.com"}
                ]}
            ]
        });
        let before = body["messages"][1]["content"].clone();
        redact_anthropic_request(chain.as_ref(), &mut body);

        assert_eq!(
            body["messages"][1]["content"][0], before[0],
            "the signed thinking block is byte-identical",
        );
        assert_eq!(
            body["messages"][1]["content"][1], before[1],
            "so is the redacted_thinking block",
        );
        assert_eq!(
            body["messages"][1]["content"][2]["text"].as_str(),
            Some("also mail [EMAIL_REDACTED]"),
            "the mask is demonstrably running on this very request",
        );
    }

    /// The exception is for the MASK only. A block-action rule still fires
    /// on thinking content, because the scan reads it — otherwise the
    /// exception would have turned a signed block into a channel any
    /// forbidden text could travel through.
    #[test]
    fn a_block_rule_still_fires_on_thinking_content() {
        use aisix_guardrails::{KeywordBlocklist, KeywordRule};

        let chain: Arc<dyn Guardrail> = Arc::new(GuardrailChain::new(vec![Arc::new(
            KeywordBlocklist::input_only(vec![KeywordRule::literal("FORBIDDENTHOUGHT")]),
        )]));

        let body = json!({
            "model": "claude",
            "messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "I will FORBIDDENTHOUGHT now", "signature": "s"}
            ]}]
        });
        let chat = aisix_provider_anthropic::parse_inbound_request_for_scan(&body).unwrap();
        let verdict = futures::executor::block_on(aisix_guardrails::Guardrail::check_input(
            chain.as_ref(),
            &chat,
        ));
        assert!(
            matches!(verdict, aisix_guardrails::GuardrailVerdict::Block { .. }),
            "a block rule must still reach thinking text, got {verdict:?}",
        );
    }

    /// The FIVE segment-moderating kinds — `bedrock`, `presidio`, `lakera`,
    /// `aliyun_ai_guardrail`, `custom` — answer `Allow` from
    /// `check_input_non_segment` by design and take their real verdict from
    /// the segment pass. That pass walks the redactor, which never offers a
    /// signed `thinking` block, so before the scan-only channel existed a
    /// block policy on any of those kinds was bypassable by moving the text
    /// into a thinking block. The keyword test above cannot see this: keyword
    /// is not a segment moderator.
    #[tokio::test]
    async fn a_segment_kind_sees_thinking_text_and_can_block_on_it() {
        use aisix_guardrails::{GuardrailVerdict, SegmentsOutcome};
        use std::sync::Mutex;

        /// Records what the segment pass was offered, and blocks on a
        /// literal — the shape a Presidio/Bedrock/custom block policy has.
        struct RecordingSegmenter {
            seen: Mutex<Vec<String>>,
        }
        #[async_trait::async_trait]
        impl Guardrail for RecordingSegmenter {
            fn name(&self) -> &'static str {
                "recording-segmenter"
            }
            fn moderates_segments(&self) -> bool {
                true
            }
            async fn moderate_input_segments(&self, texts: &[String]) -> SegmentsOutcome {
                *self.seen.lock().unwrap() = texts.to_vec();
                let hit = texts.iter().any(|t| t.contains("FORBIDDENTHOUGHT"));
                SegmentsOutcome {
                    verdict: if hit {
                        GuardrailVerdict::block("segment block".to_string())
                    } else {
                        GuardrailVerdict::Allow
                    },
                    masked: None,
                    counts: Default::default(),
                    slot_counts: Vec::new(),
                    unplaced: None,
                    monitor_hits: Vec::new(),
                }
            }
        }

        let seg = Arc::new(RecordingSegmenter {
            seen: Mutex::new(Vec::new()),
        });
        let chain: Arc<dyn Guardrail> = Arc::new(GuardrailChain::new(vec![seg.clone()]));

        let mut body = json!({
            "model": "claude",
            "messages": [
                {"role": "user", "content": "benign question"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "I will FORBIDDENTHOUGHT now", "signature": "s"}
                ]}
            ]
        });
        let before = body.clone();

        let mut counts = RedactionCounts::new();
        let mut hits = Vec::new();
        let verdict = screen_anthropic(chain.as_ref(), &mut body, &mut counts, &mut hits).await;

        let seen = seg.seen.lock().unwrap().clone();
        assert!(
            seen.iter().any(|t| t.contains("FORBIDDENTHOUGHT")),
            "the segment pass must be offered the thinking text, got {seen:?}",
        );
        assert!(
            matches!(verdict, GuardrailVerdict::Block { .. }),
            "a segment kind's block rule must fire on thinking content, got {verdict:?}",
        );
        assert_eq!(body, before, "and the body is never rewritten");
    }

    /// The scan-only text is judged but never written back: a segment kind
    /// that masks every slot it was offered must not have that mask land on
    /// the signed block, and must still land on the ordinary ones. (What
    /// enforces that is the walk not offering the block — see the note on
    /// `masked.truncate`, which is about log truthfulness, not this.)
    #[tokio::test]
    async fn a_segment_masks_ordinary_slots_but_never_the_signed_block() {
        use aisix_guardrails::{GuardrailVerdict, SegmentsOutcome};

        struct MaskEverything;
        #[async_trait::async_trait]
        impl Guardrail for MaskEverything {
            fn name(&self) -> &'static str {
                "mask-everything"
            }
            fn moderates_segments(&self) -> bool {
                true
            }
            async fn moderate_input_segments(&self, texts: &[String]) -> SegmentsOutcome {
                SegmentsOutcome {
                    verdict: GuardrailVerdict::Allow,
                    masked: Some(texts.iter().map(|_| "MASKED".to_owned()).collect()),
                    counts: std::collections::BTreeMap::from([("X".to_owned(), 1)]),
                    slot_counts: Vec::new(),
                    unplaced: None,
                    monitor_hits: Vec::new(),
                }
            }
        }

        let chain: Arc<dyn Guardrail> =
            Arc::new(GuardrailChain::new(vec![Arc::new(MaskEverything)]));
        let mut body = json!({
            "model": "claude",
            "messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "secret chain", "signature": "s"},
                {"type": "text", "text": "ordinary text"}
            ]}]
        });

        let mut counts = RedactionCounts::new();
        let mut hits = Vec::new();
        screen_anthropic(chain.as_ref(), &mut body, &mut counts, &mut hits).await;

        let blocks = &body["messages"][0]["content"];
        assert_eq!(
            blocks[0]["thinking"].as_str(),
            Some("secret chain"),
            "the signed block is byte-identical even under a mask-everything segmenter",
        );
        assert_eq!(
            blocks[1]["text"].as_str(),
            Some("MASKED"),
            "…while the ordinary slot beside it is rewritten",
        );
    }

    #[test]
    fn a_text_block_array_message_counts_each_entity_once() {
        // The text of a block array is held once, in its blocks, so a
        // number in it is masked — and counted — once.
        let chain = both();
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "call 13800138000"},
                {"type": "image_url", "image_url": {"url": "http://x"}}
            ]}]
        }))
        .unwrap();
        let counts = redact_chat_format(chain.as_ref(), &mut req);
        assert_eq!(counts.get("china_mobile"), Some(&1));
        assert_eq!(
            req.messages[0].content_str(),
            "call [CHINA_MOBILE_REDACTED]"
        );
    }

    #[test]
    fn a_text_only_bridge_reads_the_blocks_masked_one_by_one_then_joined() {
        // A bridge that reads only the message text sees the blocks as the
        // block-forwarding bridges send them: each masked on its own, then
        // joined. A number split across two blocks is therefore not a match
        // on either path.
        let chain = both();
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "mail a@x.com"},
                {"type": "text", "text": "call 138001"},
                {"type": "text", "text": "38000"}
            ]}]
        }))
        .unwrap();
        let counts = redact_chat_format(chain.as_ref(), &mut req);
        assert_eq!(counts.get("email"), Some(&1));
        assert_eq!(counts.get("china_mobile"), None);
        assert_eq!(
            req.messages[0].content_str(),
            "mail [EMAIL_REDACTED]\ncall 138001\n38000"
        );
    }

    #[test]
    fn chat_format_masks_content_blocks_and_history_tool_args() {
        let chain = both();
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "mail a@x.com"},
                {"role": "user", "content": [
                    {"type": "text", "text": "call 13800138000"},
                    {"type": "image_url", "image_url": {"url": "http://x"}}
                ]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"index": 0, "function": {"name": "send", "arguments": "{\"to\":\"b@y.org\"}"}}
                ]}
            ]
        }))
        .unwrap();
        let counts = redact_chat_format(chain.as_ref(), &mut req);
        assert_eq!(
            req.messages[0].content.as_deref(),
            Some("mail [EMAIL_REDACTED]")
        );
        let blocks = req.messages[1].content_blocks.as_ref().unwrap();
        assert_eq!(
            blocks[0].get("text").unwrap().as_str().unwrap(),
            "call [CHINA_MOBILE_REDACTED]",
        );
        let args = req.messages[2].extra["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap();
        assert_eq!(args, "{\"to\":\"[EMAIL_REDACTED]\"}");
        assert_eq!(counts.get("email"), Some(&2));
        assert_eq!(counts.get("china_mobile"), Some(&1));
    }

    #[test]
    fn input_only_chain_skips_output_and_vice_versa() {
        let input_only = mask_chain(aisix_core::models::GuardrailHookPoint::Input);
        let mut resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "r".into(),
            model: "m".into(),
            message: ChatMessage::assistant("mail a@x.com"),
            finish_reason: aisix_gateway::FinishReason::Stop,
            usage: aisix_gateway::UsageStats::new(0, 0),
            service_tier: None,
        };
        assert!(redact_chat_response(input_only.as_ref(), &mut resp).is_empty());
        assert_eq!(resp.message.content.as_deref(), Some("mail a@x.com"));

        let output_only = mask_chain(aisix_core::models::GuardrailHookPoint::Output);
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "mail a@x.com"}]
        }))
        .unwrap();
        assert!(redact_chat_format(output_only.as_ref(), &mut req).is_empty());
        assert_eq!(req.messages[0].content.as_deref(), Some("mail a@x.com"));
    }

    #[test]
    fn chat_response_masks_content_and_tool_args_json_safely() {
        let chain = both();
        let mut msg = ChatMessage::assistant("reach me at a@x.com");
        msg.extra.insert(
            "tool_calls".into(),
            json!([{
                "id": "call_1", "type": "function",
                // A number-typed phone stays untouched (JSON preserved);
                // the string email is masked.
                "function": {"name": "f", "arguments": "{\"phone\":13800138000,\"mail\":\"b@y.org\"}"}
            }]),
        );
        let mut resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "r".into(),
            model: "m".into(),
            message: msg,
            finish_reason: aisix_gateway::FinishReason::Stop,
            usage: aisix_gateway::UsageStats::new(0, 0),
            service_tier: None,
        };
        let counts = redact_chat_response(chain.as_ref(), &mut resp);
        assert_eq!(
            resp.message.content.as_deref(),
            Some("reach me at [EMAIL_REDACTED]")
        );
        let args = resp.message.extra["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap();
        let parsed: Value = serde_json::from_str(args).expect("args stay valid JSON");
        assert_eq!(parsed["phone"], json!(13800138000u64));
        assert_eq!(parsed["mail"], json!("[EMAIL_REDACTED]"));
        assert_eq!(counts.get("email"), Some(&2));
    }

    #[test]
    fn anthropic_request_masks_system_text_blocks_and_tool_result() {
        let chain = both();
        let mut body = json!({
            "model": "claude",
            "system": [{"type": "text", "text": "user email a@x.com"}],
            "messages": [
                {"role": "user", "content": "call 13800138000"},
                {"role": "user", "content": [
                    {"type": "text", "text": "and b@y.org"},
                    {"type": "tool_result", "tool_use_id": "t1", "content": [
                        {"type": "text", "text": "result c@z.io"}
                    ]}
                ]}
            ]
        });
        let counts = redact_anthropic_request(chain.as_ref(), &mut body);
        assert_eq!(body["system"][0]["text"], "user email [EMAIL_REDACTED]");
        assert_eq!(
            body["messages"][0]["content"],
            "call [CHINA_MOBILE_REDACTED]"
        );
        assert_eq!(
            body["messages"][1]["content"][0]["text"],
            "and [EMAIL_REDACTED]"
        );
        assert_eq!(
            body["messages"][1]["content"][1]["content"][0]["text"],
            "result [EMAIL_REDACTED]",
        );
        assert_eq!(counts.get("email"), Some(&3));
    }

    #[test]
    fn anthropic_response_masks_text_and_tool_use_input() {
        let chain = both();
        let mut body = json!({
            "content": [
                {"type": "text", "text": "email a@x.com"},
                {"type": "tool_use", "id": "t", "name": "send",
                 "input": {"to": "b@y.org", "count": 3}}
            ]
        });
        let counts = redact_anthropic_response(chain.as_ref(), &mut body);
        assert_eq!(body["content"][0]["text"], "email [EMAIL_REDACTED]");
        assert_eq!(body["content"][1]["input"]["to"], "[EMAIL_REDACTED]");
        assert_eq!(body["content"][1]["input"]["count"], 3);
        assert_eq!(counts.get("email"), Some(&2));
    }

    #[test]
    fn responses_request_masks_string_and_item_forms() {
        let chain = both();
        let mut body = json!({
            "model": "m",
            "instructions": "never leak a@x.com",
            "input": [
                {"type": "message", "role": "user", "content": "call 13800138000"},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "mail b@y.org"}
                ]},
                {"type": "function_call_output", "call_id": "c", "output": "from c@z.io"}
            ]
        });
        let counts = redact_responses_request(chain.as_ref(), &mut body);
        assert_eq!(body["instructions"], "never leak [EMAIL_REDACTED]");
        assert_eq!(body["input"][0]["content"], "call [CHINA_MOBILE_REDACTED]");
        assert_eq!(
            body["input"][1]["content"][0]["text"],
            "mail [EMAIL_REDACTED]"
        );
        assert_eq!(body["input"][2]["output"], "from [EMAIL_REDACTED]");
        assert_eq!(counts.get("email"), Some(&3));

        let mut simple = json!({"model": "m", "input": "mail a@x.com"});
        redact_responses_request(chain.as_ref(), &mut simple);
        assert_eq!(simple["input"], "mail [EMAIL_REDACTED]");
    }

    fn content_chunk(text: &str) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                content: Some(text.to_string()),
                ..ChatDelta::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }
    }

    #[test]
    fn stream_chunks_mask_span_split_across_chunk_boundary() {
        let chain = both();
        // "a@x.com" split across three chunks — per-chunk masking would miss it.
        let mut chunks = vec![
            content_chunk("mail a@"),
            content_chunk("x.c"),
            content_chunk("om now"),
        ];
        let counts = redact_chat_chunks(chain.as_ref(), &mut chunks);
        assert_eq!(counts.get("email"), Some(&1));
        let reassembled: String = chunks
            .iter()
            .map(|c| c.delta.content.as_deref().unwrap_or(""))
            .collect();
        assert_eq!(reassembled, "mail [EMAIL_REDACTED] now");
        // Full text lands on the first content chunk; the rest are empty.
        assert_eq!(
            chunks[0].delta.content.as_deref(),
            Some("mail [EMAIL_REDACTED] now")
        );
        assert_eq!(chunks[1].delta.content.as_deref(), Some(""));
    }

    #[test]
    fn stream_chunks_mask_tool_call_arguments_channel() {
        let chain = both();
        let mut chunks = vec![
            ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: "c".into(),
                model: "m".into(),
                delta: ChatDelta {
                    tool_calls: Some(vec![json!({
                        "index": 0, "id": "call_1", "type": "function",
                        "function": {"name": "send", "arguments": "{\"to\":\"a@"}
                    })]),
                    ..ChatDelta::default()
                },
                finish_reason: None,
                usage: None,
                service_tier: None,
                accounting_usage: None,
            },
            ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: "c".into(),
                model: "m".into(),
                delta: ChatDelta {
                    tool_calls: Some(vec![json!({
                        "index": 0,
                        "function": {"arguments": "x.com\"}"}
                    })]),
                    ..ChatDelta::default()
                },
                finish_reason: None,
                usage: None,
                service_tier: None,
                accounting_usage: None,
            },
        ];
        let counts = redact_chat_chunks(chain.as_ref(), &mut chunks);
        assert_eq!(counts.get("email"), Some(&1));
        let first_args = chunks[0].delta.tool_calls.as_ref().unwrap()[0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .to_string();
        let second_args = chunks[1].delta.tool_calls.as_ref().unwrap()[0]["function"]["arguments"]
            .as_str()
            .unwrap();
        assert_eq!(first_args, "{\"to\":\"[EMAIL_REDACTED]\"}");
        assert_eq!(second_args, "");
    }

    #[test]
    fn stream_chunks_untouched_when_nothing_matches() {
        let chain = both();
        let mut chunks = vec![content_chunk("hello "), content_chunk("world")];
        assert!(redact_chat_chunks(chain.as_ref(), &mut chunks).is_empty());
        assert_eq!(chunks[0].delta.content.as_deref(), Some("hello "));
        assert_eq!(chunks[1].delta.content.as_deref(), Some("world"));
    }

    #[test]
    fn anthropic_sse_masks_text_delta_across_frames() {
        let chain = both();
        let raw = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"mail a@\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"x.com ok\"}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        let (out, counts) = redact_anthropic_sse(chain.as_ref(), raw.as_bytes()).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains("mail [EMAIL_REDACTED] ok"), "out: {out}");
        assert!(!out.contains("a@x.com"));
        // Second delta emptied; frame structure + unrelated frames intact.
        assert!(
            out.contains("{\"type\":\"text_delta\",\"text\":\"\"}")
                || out.contains("\"text\":\"\"")
        );
        assert!(out.contains("message_start"));
        assert!(out.contains("message_stop"));
        assert_eq!(counts.get("email"), Some(&1));
    }

    #[test]
    fn anthropic_sse_masks_tool_use_input_json_channel() {
        let chain = both();
        let raw = concat!(
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"send\",\"input\":{}}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"to\\\":\\\"a@\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"x.com\\\"}\"}}\n\n",
        );
        let (out, counts) = redact_anthropic_sse(chain.as_ref(), raw.as_bytes()).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains("[EMAIL_REDACTED]"), "out: {out}");
        assert!(!out.contains("a@"), "no split original fragments: {out}");
        assert_eq!(counts.get("email"), Some(&1));
    }

    #[test]
    fn held_responses_frames_mask_tool_arguments_that_repeat_a_held_text() {
        let chain = both();
        let raw = concat!(
            "event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_1\",\"arguments\":\"\\\"mail a@x.com ok\\\"\"}\n\n",
            "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"msg_1\",\"text\":\"mail a@x.com ok\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"mail a@x.com ok\"}]},{\"type\":\"function_call\",\"name\":\"q\",\"arguments\":\"{\\\"q\\\":\\\"mail a@x.com ok\\\"}\"}]}}\n\n",
        );
        // The tool name joins the held texts too: every string the completed
        // event carries is then known, and only its item type keeps it in.
        let known =
            std::collections::BTreeSet::from(["mail a@x.com ok".to_owned(), "q".to_owned()]);
        let (out, _) =
            redact_responses_sse_after_deltas(chain.as_ref(), raw.as_bytes(), &known).unwrap();
        let out = String::from_utf8(out).unwrap();
        let (args, rest) = out.split_once("response.output_text.done").unwrap();
        let (text, completed) = rest.split_once("response.completed").unwrap();
        assert!(!args.contains("a@x.com"), "the arguments are masked: {out}");
        assert!(
            !completed.contains("a@x.com"),
            "the completed tool call is masked: {out}"
        );
        // The repeated message text is left for the relay to rewrite.
        assert!(text.contains("mail a@x.com ok"), "{out}");
    }

    #[test]
    fn responses_sse_masks_delta_channel_and_aggregate_events() {
        let chain = both();
        let raw = concat!(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"mail a@\"}\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"x.com ok\"}\n\n",
            "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"msg_1\",\"text\":\"mail a@x.com ok\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"mail a@x.com ok\"}]}]}}\n\n",
        );
        let (out, counts) = redact_responses_sse(chain.as_ref(), raw.as_bytes()).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "original must be gone: {out}");
        // Delta channel: full masked text on the first delta; done +
        // completed events masked consistently.
        assert!(
            out.contains("\"delta\":\"mail [EMAIL_REDACTED] ok\""),
            "out: {out}"
        );
        assert!(
            out.contains("\"text\":\"mail [EMAIL_REDACTED] ok\""),
            "out: {out}"
        );
        // Aggregate events don't double-count the same span.
        assert_eq!(counts.get("email"), Some(&1));
    }

    #[test]
    fn responses_sse_masks_refusal_delta_and_aggregate_events() {
        let chain = both();
        let raw = concat!(
            "event: response.refusal.delta\ndata: {\"type\":\"response.refusal.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"mail a@\"}\n\n",
            "event: response.refusal.delta\ndata: {\"type\":\"response.refusal.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"x.com now\"}\n\n",
            "event: response.refusal.done\ndata: {\"type\":\"response.refusal.done\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"refusal\":\"mail a@x.com now\"}\n\n",
            "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"part\":{\"type\":\"refusal\",\"refusal\":\"mail a@x.com now\"}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"refusal\",\"refusal\":\"mail a@x.com now\"}]}]}}\n\n",
        );
        let (out, counts) = redact_responses_sse(chain.as_ref(), raw.as_bytes()).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "original must be gone: {out}");
        assert!(
            out.contains("\"delta\":\"mail [EMAIL_REDACTED] now\""),
            "out: {out}"
        );
        assert!(
            out.contains("\"refusal\":\"mail [EMAIL_REDACTED] now\""),
            "out: {out}"
        );
        assert_eq!(
            responses_sse_text(out.as_bytes()),
            "mail [EMAIL_REDACTED] now"
        );
        assert_eq!(counts.get("email"), Some(&1));
    }

    /// #1027: a Responses stream restates each delta channel on its
    /// aggregate events. The mask pass counts a span once, so a collector
    /// must tell the restatements apart — or a monitor preview counts the
    /// same span three times.
    #[test]
    fn responses_sse_aggregates_are_collected_as_echoes() {
        use aisix_guardrails::SegmentRole;
        let raw = concat!(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\"mail a@x.com ok\"}\n\n",
            "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"msg_1\",\"text\":\"mail a@x.com ok\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"mail a@x.com ok\"}]}]}}\n\n",
        );
        let segments = collect_segments(|g| {
            let _ = redact_responses_sse(g, raw.as_bytes());
        });
        let counted: Vec<&str> = segments
            .iter()
            .filter(|s| s.role == SegmentRole::Rewritable)
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(counted, vec!["mail a@x.com ok"]);
        assert_eq!(
            segments
                .iter()
                .filter(|s| s.role == SegmentRole::Echo)
                .count(),
            2
        );
    }

    /// #1027: a tool call's arguments are offered value by value, each key
    /// number and the tool name as unwritable.
    #[test]
    fn chat_tool_call_arguments_are_offered_as_values_keys_and_a_name() {
        use aisix_guardrails::SegmentRole;
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [{
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "unlock", "arguments": "{\"pin\":\"1234\",\"door\":{\"side\":\"front\",\"floor\":2}}"}
                }]
            }]
        }))
        .unwrap();
        let segments = collect_segments(|g| {
            let _ = redact_chat_format(g, &mut req);
        });
        let got: Vec<(&str, SegmentRole)> =
            segments.iter().map(|s| (s.text.as_str(), s.role)).collect();
        for want in [
            ("unlock", SegmentRole::Unwritable),
            ("pin", SegmentRole::Unwritable),
            ("1234", SegmentRole::Rewritable),
            ("door", SegmentRole::Unwritable),
            ("side", SegmentRole::Unwritable),
            ("front", SegmentRole::Rewritable),
            ("floor", SegmentRole::Unwritable),
            ("2", SegmentRole::Unwritable),
        ] {
            assert!(got.contains(&want), "missing {want:?} in {got:?}");
        }
        assert_eq!(got.len(), 8, "{got:?}");
    }

    /// The bridge's own mark on a call, sent by a caller, hides nothing.
    #[test]
    fn a_caller_cannot_hide_a_parameter_name() {
        let function = json!({
            "name": "unlock",
            "arguments": crate::responses_bridge::wrap_custom_tool_input("x"),
            WRAPPED_INPUT: true,
        });
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "assistant", "content": null, "function_call": function},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": function},
                ]},
            ],
        }))
        .unwrap();
        let names = collect_segments(|g| {
            let _ = redact_chat_format(g, &mut req);
        });
        let names = names.iter().filter(|s| s.text == "content").count();
        assert_eq!(names, 2);
    }

    /// A freeform input cut short is judged as the caller reads it, with its
    /// escapes decoded, and a mask leaves it a whole wrapper object.
    #[test]
    fn a_cut_wrapped_input_is_masked_decoded() {
        let chain = both();
        for (arguments, masked) in [
            (
                r#"{"content":"ask \u0061@x.com now"#,
                r#"{"content":"ask [EMAIL_REDACTED] now"}"#,
            ),
            (r#"{"content":"ask no one"#, r#"{"content":"ask no one"#),
            // Broken rather than cut short, so delivered as written.
            (
                r#"{"content":"hi \ub@x.com"#,
                r#"{"content":"hi \[EMAIL_REDACTED]"#,
            ),
            (
                r#"{"content":"hi","to":"a@x.com"#,
                r#"{"content":"hi","to":"[EMAIL_REDACTED]"#,
            ),
        ] {
            let mut encoded = arguments.to_owned();
            let mut counts = RedactionCounts::new();
            redact_call_encoded(
                chain.as_ref(),
                Direction::Output,
                true,
                &mut encoded,
                &mut counts,
            );
            assert_eq!(encoded, masked);
        }
    }

    /// The bridged encoder now emits reasoning-summary frames alongside the
    /// message frames it always did. Generated reasoning is out of
    /// output-guardrail scope, so an output mask that rewrites the held
    /// stream has to leave those frames byte-identical while still masking
    /// the message beside them — the mirror of
    /// `responses_response_leaves_generated_reasoning_alone` at the wire
    /// level, which is the layer the hold-back release actually goes through.
    #[test]
    fn responses_sse_leaves_reasoning_summary_frames_alone() {
        let chain = both();
        let reasoning = concat!(
            "event: response.reasoning_summary_text.delta\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"item_id\":\"rs_1\",\"output_index\":0,\"summary_index\":0,\"delta\":\"ask a@x.com\"}\n\n",
            "event: response.reasoning_summary_text.done\ndata: {\"type\":\"response.reasoning_summary_text.done\",\"item_id\":\"rs_1\",\"output_index\":0,\"summary_index\":0,\"text\":\"ask a@x.com\"}\n\n",
            "event: response.reasoning_summary_part.done\ndata: {\"type\":\"response.reasoning_summary_part.done\",\"item_id\":\"rs_1\",\"output_index\":0,\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":\"ask a@x.com\"}}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"id\":\"rs_1\",\"status\":\"completed\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"ask a@x.com\"}]}}\n\n",
        );
        let raw = format!(
            "{reasoning}{}",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":1,\"content_index\":0,\"delta\":\"reply to b@y.org\"}\n\n",
        );
        let (out, _) = redact_responses_sse(chain.as_ref(), raw.as_bytes()).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(
            out.starts_with(reasoning),
            "every reasoning frame must survive byte-identical: {out}"
        );
        assert!(
            out.contains("\"delta\":\"reply to [EMAIL_REDACTED]\""),
            "…and the message beside them is still masked: {out}"
        );
    }

    #[test]
    fn responses_sse_masks_function_call_args_channel() {
        let chain = both();
        let raw = concat!(
            "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"delta\":\"{\\\"to\\\":\\\"a@\"}\n\n",
            "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"delta\":\"x.com\\\"}\"}\n\n",
            "event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_1\",\"arguments\":\"{\\\"to\\\":\\\"a@x.com\\\"}\"}\n\n",
        );
        let (out, counts) = redact_responses_sse(chain.as_ref(), raw.as_bytes()).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@"), "original fragments gone: {out}");
        assert!(out.contains("[EMAIL_REDACTED]"), "out: {out}");
        assert_eq!(counts.get("email"), Some(&1));
    }

    /// Generated reasoning is out of the output scope. A native upstream
    /// that streams raw reasoning (gpt-oss behind a Responses endpoint)
    /// closes the reasoning item's `reasoning_text` part with a
    /// `response.content_part.done`, the same event a message's
    /// `output_text` part closes with — only the message part is masked.
    #[test]
    fn responses_sse_leaves_a_reasoning_text_content_part_alone() {
        let chain = both();
        let raw = concat!(
            "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"rs_1\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"reasoning_text\",\"text\":\"think a@x.com\"}}\n\n",
            "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"msg_1\",\"output_index\":1,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"mail b@y.org\",\"annotations\":[]}}\n\n",
        );
        let (out, counts) = redact_responses_sse(chain.as_ref(), raw.as_bytes()).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(
            out.contains("think a@x.com"),
            "reasoning part was rewritten: {out}"
        );
        assert!(out.contains("mail [EMAIL_REDACTED]"), "{out}");
        assert_eq!(counts.get("email"), Some(&1));
    }

    /// AISIX-Cloud#1621: an `mcp_call`'s arguments stream on their own
    /// event pair, and `redact_responses_item` masks the same string on the
    /// terminal item — so the pair must be masked too, or one stream
    /// carries the raw value beside its masked copy.
    #[test]
    fn responses_sse_masks_the_mcp_call_arguments_channel() {
        let chain = both();
        let raw = concat!(
            "event: response.mcp_call_arguments.delta\ndata: {\"type\":\"response.mcp_call_arguments.delta\",\"item_id\":\"mcp_1\",\"output_index\":0,\"delta\":\"{\\\"to\\\":\\\"a@\"}\n\n",
            "event: response.mcp_call_arguments.delta\ndata: {\"type\":\"response.mcp_call_arguments.delta\",\"item_id\":\"mcp_1\",\"output_index\":0,\"delta\":\"x.com\\\"}\"}\n\n",
            "event: response.mcp_call_arguments.done\ndata: {\"type\":\"response.mcp_call_arguments.done\",\"item_id\":\"mcp_1\",\"output_index\":0,\"arguments\":\"{\\\"to\\\":\\\"a@x.com\\\"}\"}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"mcp_call\",\"id\":\"mcp_1\",\"server_label\":\"s\",\"name\":\"send\",\"arguments\":\"{\\\"to\\\":\\\"a@x.com\\\"}\"}}\n\n",
        );
        let (out, counts) = redact_responses_sse(chain.as_ref(), raw.as_bytes()).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(
            !out.contains("a@"),
            "an mcp_call argument fragment reached the client unmasked: {out}"
        );
        assert_eq!(out.matches("[EMAIL_REDACTED]").count(), 3, "out: {out}");
        assert_eq!(counts.get("email"), Some(&1));
    }

    /// A custom tool's input streams on its own event pair, and the same
    /// string is masked on the terminal item by `redact_responses_item`.
    /// Leave the pair out of this walk and the caller reads the masked
    /// text on `output_item.done` and the raw match on the delta it
    /// assembled the input from — one stream carrying both.
    #[test]
    fn responses_sse_masks_the_custom_tool_input_channel() {
        let chain = both();
        let raw = concat!(
            "event: response.custom_tool_call_input.delta\ndata: {\"type\":\"response.custom_tool_call_input.delta\",\"item_id\":\"ctc_1\",\"output_index\":0,\"delta\":\"mail a@x.com now\"}\n\n",
            "event: response.custom_tool_call_input.done\ndata: {\"type\":\"response.custom_tool_call_input.done\",\"item_id\":\"ctc_1\",\"output_index\":0,\"input\":\"mail a@x.com now\"}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"custom_tool_call\",\"id\":\"ctc_1\",\"call_id\":\"c1\",\"name\":\"apply_patch\",\"input\":\"mail a@x.com now\",\"status\":\"completed\"}}\n\n",
        );
        let (out, counts) = redact_responses_sse(chain.as_ref(), raw.as_bytes()).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(
            !out.contains("a@x.com"),
            "the custom tool input reached the client unmasked: {out}"
        );
        assert_eq!(out.matches("[EMAIL_REDACTED]").count(), 3, "out: {out}");
        assert_eq!(counts.get("email"), Some(&1));
    }

    // #1091: an upstream that ends mid-frame used to leave the two passes
    // reading different bytes — the line-based block scan saw the fragment,
    // the frame-based redactor appended it verbatim without masking it. The
    // seal is what makes both read the same frames, so these assert the
    // masking THROUGH it: drop the `seal_buffered_sse` call and the PII
    // literal comes back.
    #[test]
    fn responses_sse_masks_a_final_frame_the_upstream_never_terminated() {
        let chain = both();
        let mut raw = concat!(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"hello \"}\n\n",
            // Complete JSON, only the terminating blank line missing.
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"mail a@x.com\"}",
        )
        .as_bytes()
        .to_vec();
        assert_eq!(
            seal_buffered_sse(&mut raw).tail,
            SseTailSeal::Completed { padded: 2 }
        );
        let (out, counts) = redact_responses_sse(chain.as_ref(), &raw)
            .expect("the sealed tail must reach the redactor");
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "tail left unmasked: {out}");
        assert!(out.contains("[EMAIL_REDACTED]"), "out: {out}");
        assert_eq!(counts.get("email"), Some(&1));
        // And the client gets a frame it can actually parse.
        assert!(out.ends_with("\n\n"), "out: {out}");
    }

    #[test]
    fn anthropic_sse_masks_a_final_frame_the_upstream_never_terminated() {
        let chain = both();
        let mut raw = concat!(
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello \"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"mail a@x.com\"}}",
        )
        .as_bytes()
        .to_vec();
        assert_eq!(
            seal_buffered_sse(&mut raw).tail,
            SseTailSeal::Completed { padded: 2 }
        );
        let (out, counts) = redact_anthropic_sse(chain.as_ref(), &raw)
            .expect("the sealed tail must reach the redactor");
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "tail left unmasked: {out}");
        assert!(out.contains("[EMAIL_REDACTED]"), "out: {out}");
        assert_eq!(counts.get("email"), Some(&1));
        assert!(out.ends_with("\n\n"), "out: {out}");
    }

    #[test]
    fn seal_leaves_a_terminated_body_byte_identical() {
        let raw = b"event: x\ndata: {\"a\":1}\n\n".to_vec();
        let mut sealed = raw.clone();
        assert_eq!(seal_buffered_sse(&mut sealed).tail, SseTailSeal::Terminated);
        assert_eq!(sealed, raw);
    }

    #[test]
    fn seal_pads_by_what_the_upstream_left_off() {
        // Nothing of the terminator written.
        let mut none = b"data: {\"a\":1}".to_vec();
        assert_eq!(
            seal_buffered_sse(&mut none).tail,
            SseTailSeal::Completed { padded: 2 }
        );
        assert_eq!(none, b"data: {\"a\":1}\n\n");
        // Half of it written: one newline is what is missing, and padding a
        // fixed `\n\n` here would leave a stray blank line in the frames.
        let mut half = b"data: {\"a\":1}\n".to_vec();
        assert_eq!(
            seal_buffered_sse(&mut half).tail,
            SseTailSeal::Completed { padded: 1 }
        );
        assert_eq!(half, b"data: {\"a\":1}\n\n");
        // A comment / keepalive carries nothing to scan, so it is kept.
        let mut comment = b"data: {\"a\":1}\n\n: ping".to_vec();
        assert_eq!(
            seal_buffered_sse(&mut comment).tail,
            SseTailSeal::Completed { padded: 2 }
        );
    }

    #[test]
    fn crlf_framed_bodies_are_framed_and_masked_like_any_other() {
        let chain = both();
        // A CRLF-framed stream is ordinary text to the line-based scan, so
        // the redactor has to read the same frames out of it. Reading none
        // would leave it unmasked; reading ONE would drop every `data:` line
        // after the first when that frame is rewritten.
        let raw = concat!(
            "event: response.output_text.delta\r\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"mail a@\"}\r\n\r\n",
            "event: response.output_text.delta\r\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"x.com ok\"}\r\n\r\n",
            "event: response.completed\r\ndata: {\"type\":\"response.completed\",\"response\":{}}\r\n\r\n",
        )
        .as_bytes()
        .to_vec();
        let mut sealed = raw.clone();
        assert_eq!(seal_buffered_sse(&mut sealed).tail, SseTailSeal::Terminated);
        assert_eq!(sealed, raw, "a terminated CRLF body must not be repadded");
        let (out, counts) = redact_responses_sse(chain.as_ref(), &sealed).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "out: {out}");
        assert!(out.contains("[EMAIL_REDACTED]"), "out: {out}");
        assert_eq!(counts.get("email"), Some(&1));
        // Every frame survives the rewrite.
        assert_eq!(out.matches("data:").count(), 3, "out: {out}");
        assert!(out.contains("response.completed"), "out: {out}");
    }

    #[test]
    fn seal_matches_the_upstreams_own_line_ending() {
        let mut crlf = b"data: {\"a\":1}\r\n".to_vec();
        assert_eq!(
            seal_buffered_sse(&mut crlf).tail,
            SseTailSeal::Completed { padded: 2 }
        );
        assert_eq!(crlf, b"data: {\"a\":1}\r\n\r\n");
        // Three quarters of a CRLF terminator written.
        let mut partial = b"data: {\"a\":1}\r\n\r".to_vec();
        assert_eq!(
            seal_buffered_sse(&mut partial).tail,
            SseTailSeal::Completed { padded: 1 }
        );
        assert_eq!(partial, b"data: {\"a\":1}\r\n\r\n");
    }

    #[test]
    fn seal_keeps_a_crlf_stream_crlf_when_the_tail_has_no_terminator_bytes() {
        // The fragment itself carries no clue — it stops right after its
        // payload — so the completed frames before it settle the style.
        let mut raw = concat!(
            "event: response.output_text.delta\r\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"hello \"}\r\n\r\n",
            "event: response.output_text.delta\r\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"mail a@x.com\"}",
        )
        .as_bytes()
        .to_vec();
        assert_eq!(
            seal_buffered_sse(&mut raw).tail,
            SseTailSeal::Completed { padded: 4 }
        );
        assert!(raw.ends_with(b"\r\n\r\n"));
        // And the sealed frame is a frame to the redactor, like the first.
        let (out, _) = redact_responses_sse(both().as_ref(), &raw).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "out: {out}");
        assert_eq!(out.matches("data:").count(), 2, "out: {out}");
        // Half a payload line written: the CR is there, its LF is not.
        let mut half_line = b"data: {\"a\":1}\r\n\r\ndata: {\"b\":2}\r".to_vec();
        assert_eq!(
            seal_buffered_sse(&mut half_line).tail,
            SseTailSeal::Completed { padded: 3 }
        );
        assert!(half_line.ends_with(b"data: {\"b\":2}\r\n\r\n"));
    }

    #[test]
    fn seal_cuts_a_fragment_that_is_several_frames_run_together() {
        // An upstream that never wrote its blank lines. Padding this into
        // ONE frame would be worse than leaving it: the redactor writes only
        // the first `data:` line of a frame it rewrites, so a mask would
        // delete `KEEPME` and the terminal event with it.
        let mut raw = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"mail a@x.com\"}\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\" and KEEPME\"}\n",
            "data: {\"type\":\"response.completed\",\"response\":{}}",
        )
        .as_bytes()
        .to_vec();
        assert!(matches!(
            seal_buffered_sse(&mut raw).tail,
            SseTailSeal::Dropped { .. }
        ));
        // Nothing was scanned, so nothing is released — the caller refuses.
        assert!(raw.is_empty());
    }

    #[test]
    fn a_masked_crlf_document_stays_crlf_framed() {
        let chain = both();
        let raw = concat!(
            "event: response.output_text.delta\r\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"mail a@x.com\"}\r\n\r\n",
            "event: response.completed\r\ndata: {\"type\":\"response.completed\",\"response\":{}}\r\n\r\n",
        )
        .as_bytes()
        .to_vec();
        let (out, _) = redact_responses_sse(chain.as_ref(), &raw).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains("[EMAIL_REDACTED]"), "out: {out}");
        // The mask must not re-frame the document it passed through: every
        // terminator, and the rewritten line's own ending, stay CRLF.
        assert!(!out.contains("\n\n"), "LF-framed after masking: {out:?}");
        assert_eq!(out.matches("\r\n\r\n").count(), 2, "out: {out:?}");
        // `split`, not `lines`: the latter strips the very `\r` under test.
        let masked = out
            .split('\n')
            .find(|l| l.contains("[EMAIL_REDACTED]"))
            .expect("the masked line");
        assert!(
            masked.ends_with('\r'),
            "rewritten line lost its CR: {masked:?}"
        );
    }

    #[test]
    fn seal_always_leaves_the_buffer_ending_on_a_terminator() {
        // The invariant the whole fix rests on, and the one `split_sse_frames`
        // documents: after a seal there is no trailing fragment left for the
        // two passes to read differently. Exhaustive over the bytes that can
        // form a terminator plus one payload byte, so the boundary cases
        // (a fragment that is a lone `\r` after a CRLF frame, a `\n\n\n`
        // run, an empty buffer) are covered by construction rather than by
        // imagination.
        let alphabet = [b'a', b'\n', b'\r'];
        let mut words: Vec<Vec<u8>> = vec![Vec::new()];
        for _ in 0..7 {
            let mut next = Vec::new();
            for w in &words {
                for b in alphabet {
                    let mut w = w.clone();
                    w.push(b);
                    next.push(w);
                }
            }
            for w in &words {
                let mut buf = w.clone();
                let before = buf.clone();
                seal_buffered_sse(&mut buf);
                assert_eq!(
                    last_frame_end(&buf),
                    buf.len(),
                    "sealed {before:?} into {buf:?}, which still has a tail",
                );
                // And sealing is settled: a second pass changes nothing.
                let once = buf.clone();
                assert_eq!(seal_buffered_sse(&mut buf).tail, SseTailSeal::Terminated);
                assert_eq!(buf, once, "seal is not idempotent on {before:?}");
            }
            words = next;
        }
    }

    #[test]
    fn seal_keeps_a_final_frame_with_nothing_to_scan() {
        // Neither payload is JSON, and neither carries text any pass reads —
        // cutting them would only cost the client its terminal event.
        for tail in ["data: [DONE]", "data:"] {
            let mut raw = format!("data: {{\"a\":1}}\n\n{tail}").into_bytes();
            assert!(
                matches!(
                    seal_buffered_sse(&mut raw).tail,
                    SseTailSeal::Completed { .. }
                ),
                "cut {tail}",
            );
            assert!(String::from_utf8(raw)
                .unwrap()
                .ends_with(&format!("{tail}\n\n")));
        }
    }

    #[test]
    fn seal_cuts_a_final_frame_that_cannot_be_parsed() {
        // Truncated mid-JSON: nothing can extract its text, so nothing can
        // scan it, so it must not be released.
        let mut raw = b"data: {\"a\":1}\n\ndata: {\"text\":\"SECRET".to_vec();
        assert_eq!(
            seal_buffered_sse(&mut raw).tail,
            SseTailSeal::Dropped { dropped: 21 },
        );
        assert_eq!(raw, b"data: {\"a\":1}\n\n");
        // When it is the WHOLE body the buffer is left empty — the caller
        // refuses rather than answering with an empty 200.
        let mut only = b"data: {\"text\":\"SECRET".to_vec();
        assert!(matches!(
            seal_buffered_sse(&mut only).tail,
            SseTailSeal::Dropped { .. }
        ));
        assert!(only.is_empty());
    }

    // #1100: the sibling of the fragment above, in the frames BEFORE it. A
    // terminated frame whose payload is not one JSON document was read by
    // neither pass — the scan `continue`d past a line it could not parse and
    // the redactor skipped a frame with no parsed payload — so it went out
    // byte-for-byte, seen by nothing. And a frame whose payload legitimately
    // spans several `data:` lines lost every line after the first when the
    // redactor rewrote it.

    #[test]
    fn a_frames_payload_is_all_of_its_data_lines_joined() {
        // Split mid-document, which is exactly what the spec's `\n` join is
        // for. Reading only the first line leaves neither half parseable.
        let frame = b"event: x\ndata: {\"type\":\"content_block_delta\",\ndata: \"index\":0}";
        assert_eq!(
            frame_payload(frame).as_deref(),
            Some("{\"type\":\"content_block_delta\",\n\"index\":0}"),
        );
        // One leading space belongs to the framing, the rest to the payload.
        assert_eq!(frame_payload(b"data:  x").as_deref(), Some(" x"));
        // So does the CR of a CRLF line ending — the payload is the text
        // between them. Only a continued payload can carry one: a frame's
        // last line hands its CR to the terminator.
        assert_eq!(
            frame_payload(b"data: one\r\ndata: two").as_deref(),
            Some("one\ntwo"),
        );
        // No `data:` line at all: a comment or keepalive, nothing to read.
        assert_eq!(frame_payload(b": ping"), None);
    }

    /// `data_line_ranges` is what the model restamp splices into, so an
    /// off-by-one in its arithmetic would rewrite the wrong bytes. The
    /// ranges are checked against the payload lines they must select on
    /// every framing variant a provider is allowed to emit.
    #[test]
    fn data_line_ranges_select_exactly_the_payload_lines() {
        for (frame, want) in [
            // Canonical: labelled event, LF terminators, one space after the colon.
            (
                &b"event: message_start\ndata: {\"a\":1}\n\n"[..],
                vec![&b"{\"a\":1}"[..]],
            ),
            // CRLF: the `\r` belongs to the framing, not the payload.
            (
                &b"event: x\r\ndata: {\"a\":1}\r\n\r\n"[..],
                vec![&b"{\"a\":1}"[..]],
            ),
            // No space after the colon — the spec makes it optional.
            (&b"data:{\"a\":1}\n\n"[..], vec![&b"{\"a\":1}"[..]]),
            // A comment/keepalive line ahead of the data line.
            (&b": ping\ndata: {\"a\":1}\n\n"[..], vec![&b"{\"a\":1}"[..]]),
            // Terminal sentinel.
            (&b"data: [DONE]\n\n"[..], vec![&b"[DONE]"[..]]),
            // Empty payload: a zero-width range, not a panic and not the tail.
            (&b"data:\n\n"[..], vec![&b""[..]]),
            // No data line at all.
            (&b"event: ping\n\n"[..], vec![]),
            // A value containing the delimiter bytes must not confuse the scan.
            (
                &b"event: e\ndata: {\"t\":\"a: b\"}\n\n"[..],
                vec![&b"{\"t\":\"a: b\"}"[..]],
            ),
            // One document over several lines: every line is selected, and a
            // non-data line between two of them is not (#1105).
            (
                &b"event: e\ndata: {\"a\":1,\nid: 7\ndata: \"b\":2}\n\n"[..],
                vec![&b"{\"a\":1,"[..], &b"\"b\":2}"[..]],
            ),
        ] {
            let ranges = data_line_ranges(frame);
            let got: Vec<&[u8]> = ranges.iter().map(|r| &frame[r.clone()]).collect();
            assert_eq!(
                got,
                want,
                "ranges select the payload lines for {:?}",
                String::from_utf8_lossy(frame),
            );
        }
    }

    #[test]
    fn anthropic_sse_masks_a_frame_whose_payload_spans_several_data_lines() {
        let chain = both();
        let mut raw = concat!(
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello \"}}\n\n",
            // One frame, one JSON document, written over two `data:` lines.
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\n",
            "data: \"delta\":{\"type\":\"text_delta\",\"text\":\"mail a@x.com\"}}\n\n",
        )
        .as_bytes()
        .to_vec();
        // Nothing to seal — every frame here is terminated — and nothing to
        // excise either: the joined payload IS one JSON document.
        let seal = seal_buffered_sse(&mut raw);
        assert_eq!(seal.tail, SseTailSeal::Terminated);
        assert!(seal.excised.is_empty(), "excised: {:?}", seal.excised);
        let (out, counts) = redact_anthropic_sse(chain.as_ref(), &raw)
            .expect("the whole payload must reach the redactor");
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "left unmasked: {out}");
        assert!(out.contains("[EMAIL_REDACTED]"), "out: {out}");
        assert_eq!(counts.get("email"), Some(&1));
        // The rewritten frame carries the whole document, re-serialised onto
        // one `data:` line — the payload is preserved, not truncated to its
        // first line.
        assert!(out.contains("\"index\":0"), "second line dropped: {out}");
        assert!(out.contains("\"text_delta\""), "second line dropped: {out}");
    }

    #[test]
    fn responses_sse_masks_a_frame_whose_payload_spans_several_data_lines() {
        let chain = both();
        let mut raw = concat!(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"hello \"}\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\n",
            "data: \"item_id\":\"m\",\"delta\":\"mail a@x.com\"}\n\n",
        )
        .as_bytes()
        .to_vec();
        let seal = seal_buffered_sse(&mut raw);
        assert!(seal.excised.is_empty(), "excised: {:?}", seal.excised);
        let (out, counts) = redact_responses_sse(chain.as_ref(), &raw)
            .expect("the whole payload must reach the redactor");
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "left unmasked: {out}");
        assert!(out.contains("[EMAIL_REDACTED]"), "out: {out}");
        assert_eq!(counts.get("email"), Some(&1));
        assert!(
            out.contains("\"item_id\":\"m\""),
            "second line dropped: {out}"
        );
    }

    #[test]
    fn seal_excises_a_terminated_frame_whose_payload_is_not_json() {
        // Plain text in the middle of an otherwise well-formed stream. No
        // pass could read it, so it used to be released having been scanned
        // by nothing.
        let mut raw = b"data: {\"a\":1}\n\ndata: my mail is a@x.com\n\ndata: [DONE]\n\n".to_vec();
        let seal = seal_buffered_sse(&mut raw);
        assert_eq!(seal.tail, SseTailSeal::Terminated);
        // Handed back for the caller's block scan: nothing can mask it, but
        // a forbidden literal in it still has to block the response.
        assert_eq!(seal.excised, vec!["my mail is a@x.com".to_string()]);
        assert_eq!(seal.excised_bytes, "data: my mail is a@x.com\n\n".len());
        assert!(seal.cut_anything());
        // ...and it is gone from what will be released, while its neighbours
        // — including the frames with nothing to scan — are untouched.
        assert_eq!(raw, b"data: {\"a\":1}\n\ndata: [DONE]\n\n");
    }

    #[test]
    fn seal_excises_a_terminated_frame_whose_data_lines_do_not_join_into_one_document() {
        // Two complete events run together with no blank line between them:
        // not one frame, and the join is not one document either. Same rule
        // as the tail shape, now applied wherever it appears.
        let mut raw =
            b"data: {\"a\":1}\n\ndata: {\"b\":2}\ndata: {\"c\":3}\n\ndata: [DONE]\n\n".to_vec();
        let seal = seal_buffered_sse(&mut raw);
        assert_eq!(
            seal.excised,
            vec!["{\"b\":2}\n{\"c\":3}".to_string()],
            "raw: {}",
            String::from_utf8_lossy(&raw),
        );
        assert_eq!(raw, b"data: {\"a\":1}\n\ndata: [DONE]\n\n");
    }

    #[test]
    fn seal_can_excise_the_whole_buffer() {
        // The caller refuses with `unscannable_body` rather than answering
        // with an empty 200 — `cut_anything` is what tells it apart from an
        // upstream that simply sent nothing.
        let mut raw = b"data: not json at all\n\n".to_vec();
        let seal = seal_buffered_sse(&mut raw);
        assert!(raw.is_empty());
        assert!(seal.cut_anything());

        let mut empty = Vec::new();
        let seal = seal_buffered_sse(&mut empty);
        assert!(!seal.cut_anything(), "an empty body is not a cut");
    }

    #[test]
    fn seal_keeps_frames_with_nothing_to_scan_and_crlf_frames() {
        // A comment, a keepalive and an empty payload carry no text any pass
        // reads, so excising them would cost the client its events and
        // protect nothing. Framed CRLF, since that is the form the splitter
        // used to miss entirely.
        let raw = b": ping\r\n\r\ndata:\r\n\r\ndata: [DONE]\r\n\r\n".to_vec();
        let mut sealed = raw.clone();
        let seal = seal_buffered_sse(&mut sealed);
        assert!(seal.excised.is_empty(), "excised: {:?}", seal.excised);
        assert_eq!(sealed, raw);
        // `sealed == raw` alone would hold even if the splitter saw one
        // unframed blob, since an empty excision returns the buffer
        // untouched. Assert the framing itself: three CRLF frames, and the
        // `\r` stripped from each payload rather than left in it.
        assert_eq!(
            sse_frame_payloads(&raw),
            vec![String::new(), "[DONE]".to_string()],
        );
    }

    #[test]
    fn seal_excises_a_crlf_frame_and_leaves_its_neighbours_crlf() {
        let mut crlf =
            b"data: {\"a\":1}\r\n\r\ndata: not json\r\n\r\ndata: [DONE]\r\n\r\n".to_vec();
        let seal = seal_buffered_sse(&mut crlf);
        assert_eq!(seal.excised, vec!["not json".to_string()]);
        assert_eq!(crlf, b"data: {\"a\":1}\r\n\r\ndata: [DONE]\r\n\r\n");
    }

    #[test]
    fn anthropic_sse_masks_a_crlf_frame_whose_payload_spans_several_data_lines() {
        // The CRLF half of the LF case above. The dropped `data:` line takes
        // its line ending with it, so without care the CR of the line BEFORE
        // the separator is left stranded and the client reads `...}\r` as
        // the payload.
        let chain = both();
        let mut raw = concat!(
            "event: content_block_delta\r\ndata: {\"type\":\"content_block_delta\",\"index\":0,\r\n",
            "data: \"delta\":{\"type\":\"text_delta\",\"text\":\"mail a@x.com\"}}\r\n\r\n",
        )
        .as_bytes()
        .to_vec();
        let seal = seal_buffered_sse(&mut raw);
        assert!(seal.excised.is_empty(), "excised: {:?}", seal.excised);
        let (out, _) = redact_anthropic_sse(chain.as_ref(), &raw)
            .expect("the whole payload must reach the redactor");
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "left unmasked: {out}");
        assert!(out.contains("[EMAIL_REDACTED]"), "out: {out}");
        // A masked CRLF frame stays a well-formed CRLF frame: the payload
        // ends at `}`, not at a stray CR.
        assert!(out.ends_with("}\r\n\r\n"), "stray CR: {out:?}");
        assert!(!out.contains("\r\r"), "stray CR: {out:?}");
    }

    /// The event-stream spec lets a line end in a bare `\r` too. A body
    /// framed that way is framed, scanned and masked like any other, and
    /// comes back framed the way it arrived.
    #[test]
    fn a_cr_framed_body_is_read_masked_and_left_cr_framed() {
        let chain = both();
        let raw = concat!(
            "event: response.output_text.delta\rdata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"mail a@x.com\"}\r\r",
            "event: response.completed\rdata: {\"type\":\"response.completed\",\"response\":{}}\r\r",
        )
        .as_bytes()
        .to_vec();
        assert_eq!(sse_frame_payloads(&raw).len(), 2);
        let mut sealed = raw.clone();
        assert_eq!(seal_buffered_sse(&mut sealed).tail, SseTailSeal::Terminated);
        assert_eq!(sealed, raw);
        let (out, counts) = redact_responses_sse(chain.as_ref(), &sealed).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "out: {out:?}");
        assert_eq!(counts.get("email"), Some(&1));
        assert!(!out.contains('\n'), "re-framed with LF: {out:?}");
        assert_eq!(out.matches("\r\r").count(), 2, "out: {out:?}");
    }

    #[test]
    fn a_masked_cr_frame_spanning_several_data_lines_keeps_its_framing() {
        let chain = both();
        let raw = concat!(
            "event: content_block_delta\rdata: {\"type\":\"content_block_delta\",\"index\":0,\r",
            "data: \"delta\":{\"type\":\"text_delta\",\"text\":\"mail a@x.com\"}}\r\r",
        );
        let raw_payload = sse_frame_payloads(raw.as_bytes()).remove(0);
        let (out, _) = redact_anthropic_sse(chain.as_ref(), raw.as_bytes())
            .expect("the whole payload must reach the redactor");
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("a@x.com"), "left unmasked: {out:?}");
        assert!(
            out.starts_with("event: content_block_delta\rdata: {"),
            "out: {out:?}"
        );
        assert_eq!(
            sse_frame_payloads(out.as_bytes()),
            [raw_payload.replace("a@x.com", "[EMAIL_REDACTED]")]
        );
        assert!(out.ends_with("}\r\r"), "out: {out:?}");
    }

    /// A mask changes the masked value only: a number wider than 64 bits, the
    /// spelling of the others, the key order and the spacing stay as sent.
    #[test]
    fn a_mask_leaves_the_rest_of_the_document_as_sent() {
        const DOC: &str =
            r#"{"to": "a@x.com", "id":12345678901234567890123, "at":1.50e3, "a":["é", null]}"#;
        let chain = both();
        let masked = DOC.replace("a@x.com", "[EMAIL_REDACTED]");
        let encode = |s: &str| serde_json::to_string(s).unwrap();

        let mut encoded = DOC.to_owned();
        redact_json_encoded(
            chain.as_ref(),
            Direction::Output,
            &mut encoded,
            &mut RedactionCounts::new(),
        );
        assert_eq!(encoded, masked);

        let frame = |doc: &str| {
            format!(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"mcp_tool_use\",\"id\":\"t\",\"name\":\"n\",\"input\":{doc}}}}}\n\n"
            )
        };
        let (out, _) = redact_anthropic_sse(chain.as_ref(), frame(DOC).as_bytes()).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), frame(&masked));

        let frame = |doc: &str| {
            format!(
                "data: {{\"type\":\"response.function_call_arguments.done\", \"n\":{WIDE},\"arguments\":{}}}\n\n",
                encode(doc)
            )
        };
        let (out, _) = redact_responses_sse(chain.as_ref(), frame(DOC).as_bytes()).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), frame(&masked));

        let body = |text: &str| format!(r#"{{"text": "{text}", "n":{WIDE}, "duration": 2.0}}"#);
        let (out, _) =
            redact_transcription_response(chain.as_ref(), body("a@x.com").as_bytes()).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), body("[EMAIL_REDACTED]"));
    }
    const WIDE: &str = "12345678901234567890123";

    /// The masking reads one value of a repeated key, so the document is
    /// written out from what it read: the other value never goes out.
    #[test]
    fn a_repeated_key_is_dropped_when_its_document_is_masked() {
        let mut encoded = r#"{"a":"b@x.com","a":"ok","to":"a@x.com"}"#.to_owned();
        redact_json_encoded(
            both().as_ref(),
            Direction::Output,
            &mut encoded,
            &mut RedactionCounts::new(),
        );
        assert_eq!(encoded, r#"{"a":"ok","to":"[EMAIL_REDACTED]"}"#);
    }

    #[test]
    fn seal_pads_a_cr_stream_with_cr() {
        let mut raw = b"data: {\"a\":1}\r\rdata: {\"b\":2}".to_vec();
        assert_eq!(
            seal_buffered_sse(&mut raw).tail,
            SseTailSeal::Completed { padded: 2 }
        );
        assert_eq!(raw, b"data: {\"a\":1}\r\rdata: {\"b\":2}\r\r");
        let mut raw = b"data: {\"a\":1}\r".to_vec();
        assert_eq!(
            seal_buffered_sse(&mut raw).tail,
            SseTailSeal::Completed { padded: 1 }
        );
        assert_eq!(raw, b"data: {\"a\":1}\r\r");
    }

    #[test]
    fn responses_sse_returns_none_when_clean() {
        let chain = both();
        let raw = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m\",\"delta\":\"hello\"}\n\n";
        assert!(redact_responses_sse(chain.as_ref(), raw.as_bytes()).is_none());
    }

    #[test]
    fn responses_response_json_masks_output_items() {
        let chain = both();
        let mut body = json!({
            "id": "resp_1",
            "output": [
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "mail a@x.com"},
                    {"type": "refusal", "refusal": "mail c@z.io"}
                ]},
                {"type": "function_call", "call_id": "c", "name": "send",
                 "arguments": "{\"to\":\"b@y.org\"}"}
            ]
        });
        let counts = redact_responses_response(chain.as_ref(), &mut body);
        assert_eq!(
            body["output"][0]["content"][0]["text"],
            "mail [EMAIL_REDACTED]"
        );
        assert_eq!(
            body["output"][0]["content"][1]["refusal"],
            "mail [EMAIL_REDACTED]"
        );
        assert_eq!(
            body["output"][1]["arguments"],
            "{\"to\":\"[EMAIL_REDACTED]\"}"
        );
        assert_eq!(counts.get("email"), Some(&3));
    }

    #[test]
    fn anthropic_sse_returns_none_when_clean() {
        let chain = both();
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n";
        assert!(redact_anthropic_sse(chain.as_ref(), raw.as_bytes()).is_none());
    }

    #[test]
    fn malformed_tool_args_fall_back_to_raw_text_masking() {
        let chain = both();
        let mut encoded = String::from("not json but has a@x.com inside");
        let mut counts = RedactionCounts::new();
        redact_json_encoded(chain.as_ref(), Direction::Output, &mut encoded, &mut counts);
        assert_eq!(encoded, "not json but has [EMAIL_REDACTED] inside");
        assert_eq!(counts.get("email"), Some(&1));
    }

    /// #696: rerank request masking covers `query` + both document shapes.
    #[test]
    fn rerank_request_masks_query_and_documents() {
        let chain = both();
        let mut body = json!({
            "model": "m",
            "query": "who is a@x.com",
            "documents": ["contact b@y.org", {"text": "reach c@z.io"}, 42]
        });
        let counts = redact_rerank_request(chain.as_ref(), &mut body);
        assert_eq!(body["query"], "who is [EMAIL_REDACTED]");
        assert_eq!(body["documents"][0], "contact [EMAIL_REDACTED]");
        assert_eq!(body["documents"][1]["text"], "reach [EMAIL_REDACTED]");
        assert_eq!(counts.get("email"), Some(&3));
    }

    /// Fields beside a `text`, and documents without one, are the caller's
    /// data, not its input.
    #[test]
    fn rerank_request_masks_only_the_text_of_an_object_and_the_instruction() {
        let chain = both();
        let mut body = json!({
            "query": {"text": "who is a@x.com", "note": "b@y.org"},
            "instruction": "prefer c@z.io",
            "documents": [
                {"text": "d@w.net", "title": "e@x.com", "id": 13800138000_u64},
                {"title": "f@x.com"},
            ]
        });
        let counts = redact_rerank_request(chain.as_ref(), &mut body);
        assert_eq!(
            body,
            json!({
                "query": {"text": "who is [EMAIL_REDACTED]", "note": "b@y.org"},
                "instruction": "prefer [EMAIL_REDACTED]",
                "documents": [
                    {"text": "[EMAIL_REDACTED]", "title": "e@x.com", "id": 13800138000_u64},
                    {"title": "f@x.com"},
                ]
            })
        );
        assert_eq!(counts.get("email"), Some(&3));
    }

    /// #696: images request masking covers `prompt`.
    #[test]
    fn images_request_masks_prompt() {
        let chain = both();
        let mut body = json!({"model": "m", "prompt": "portrait of a@x.com"});
        let counts = redact_images_request(chain.as_ref(), &mut body);
        assert_eq!(body["prompt"], "portrait of [EMAIL_REDACTED]");
        assert_eq!(counts.get("email"), Some(&1));
    }

    /// #696: speech (TTS) request masking covers `input`.
    #[test]
    fn speech_request_masks_input() {
        let chain = both();
        let mut body = json!({"model": "m", "input": "read a@x.com aloud", "voice": "alloy"});
        let counts = redact_speech_request(chain.as_ref(), &mut body);
        assert_eq!(body["input"], "read [EMAIL_REDACTED] aloud");
        assert_eq!(counts.get("email"), Some(&1));
    }

    /// #696: transcription response masking rewrites the JSON `text` +
    /// `segments[].text` (verbose_json) and reports counts.
    #[test]
    fn transcription_response_masks_json_text_and_segments() {
        let chain = both();
        let body = json!({
            "text": "mail a@x.com",
            "segments": [{"id": 0, "text": "mail a@x.com"}]
        });
        let (rewritten, counts) =
            redact_transcription_response(chain.as_ref(), &serde_json::to_vec(&body).unwrap())
                .expect("must rewrite");
        let v: Value = serde_json::from_slice(&rewritten).unwrap();
        assert_eq!(v["text"], "mail [EMAIL_REDACTED]");
        assert_eq!(v["segments"][0]["text"], "mail [EMAIL_REDACTED]");
        assert_eq!(counts.get("email"), Some(&2));
    }

    /// #696: the raw-text response formats (`text` / `srt` / `vtt`) are
    /// masked as plain text; a clean body returns None (kept as-is).
    #[test]
    fn transcription_response_masks_raw_text_formats() {
        let chain = both();
        let (rewritten, counts) =
            redact_transcription_response(chain.as_ref(), b"speaker: a@x.com\n").expect("rewrite");
        assert_eq!(rewritten, b"speaker: [EMAIL_REDACTED]\n");
        assert_eq!(counts.get("email"), Some(&1));
        assert!(redact_transcription_response(chain.as_ref(), b"all clean\n").is_none());
        // Digits alone are a JSON document too.
        let phone = aisix_guardrails::PiiGuardrail::new(
            vec![
                aisix_guardrails::builtin_rule("china_mobile", aisix_guardrails::PiiAction::Mask)
                    .unwrap(),
            ],
            aisix_core::models::GuardrailHookPoint::Output,
            1 << 20,
            false,
        );
        let (rewritten, _) =
            redact_transcription_response(&phone, b"13812345678").expect("rewrite");
        assert_eq!(rewritten, b"[CHINA_MOBILE_REDACTED]");
    }

    // ── remote segment moderation (#932 bedrock follow-up) ──────────────

    use aisix_guardrails::{GuardrailVerdict, SegmentsOutcome};

    /// Stub of a Bedrock-style segment moderator: masks slot i to
    /// `"<M{i}:UPPER(text)>"` — index-stamped so a positional mix-up is
    /// unmissable — and reports a fixed entity count. `verdict` lets the
    /// block/bypass paths be exercised; `panic_if_called` pins the
    /// skip-when-already-blocked contract.
    struct StubSegments {
        verdict: GuardrailVerdict,
        mask: bool,
        panic_if_called: bool,
        seen: Arc<std::sync::Mutex<Vec<Vec<String>>>>,
    }

    impl StubSegments {
        fn masker() -> Self {
            Self {
                verdict: GuardrailVerdict::Allow,
                mask: true,
                panic_if_called: false,
                seen: Default::default(),
            }
        }
    }

    #[async_trait::async_trait]
    impl Guardrail for StubSegments {
        fn name(&self) -> &'static str {
            "stub-segments"
        }
        fn moderates_segments(&self) -> bool {
            true
        }
        async fn moderate_input_segments(&self, texts: &[String]) -> SegmentsOutcome {
            self.moderate(texts)
        }
        async fn moderate_output_segments(&self, texts: &[String]) -> SegmentsOutcome {
            self.moderate(texts)
        }
    }

    impl StubSegments {
        fn moderate(&self, texts: &[String]) -> SegmentsOutcome {
            if self.panic_if_called {
                panic!("segment moderator must not be called on this path");
            }
            self.seen.lock().unwrap().push(texts.to_vec());
            let mut counts = RedactionCounts::new();
            counts.insert("EMAIL".to_owned(), 1);
            SegmentsOutcome {
                verdict: self.verdict.clone(),
                masked: self.mask.then(|| {
                    texts
                        .iter()
                        .enumerate()
                        .map(|(i, t)| match t.as_str() {
                            // The fixtures' tool and parameter names, which a
                            // mask cannot rewrite.
                            "send" | "to" => t.clone(),
                            _ => format!("<M{i}:{}>", t.to_uppercase()),
                        })
                        .collect()
                }),
                counts,
                slot_counts: Vec::new(),
                unplaced: None,
                monitor_hits: Vec::new(),
            }
        }
    }

    fn seg_chain(stub: StubSegments) -> GuardrailChain {
        GuardrailChain::new(vec![Arc::new(stub)])
    }

    /// A live check writes nothing back, so a text the stream restates is
    /// judged once; the same text in two slots of its own is not a restated
    /// one.
    #[tokio::test]
    async fn a_live_check_judges_a_restated_text_once() {
        use aisix_guardrails::SegmentRole::{Echo, Rewritable};
        let segment = |text: &str, role| aisix_guardrails::ScanSegment {
            text: text.to_owned(),
            role,
            in_latest_turn: true,
            message: aisix_guardrails::MessageRef::default(),
        };
        let stub = StubSegments::masker();
        let seen = stub.seen.clone();
        let chain = seg_chain(stub);
        moderate_body_local_given(
            &chain,
            Direction::Output,
            None,
            GuardrailVerdict::Allow,
            &mut RedactionCounts::new(),
            &mut Vec::new(),
            Some(vec![
                segment("one", Rewritable),
                segment("one", Rewritable),
                segment("one", Echo),
                segment("only at the end", Echo),
                segment("only at the end", Echo),
            ]),
            |_| RedactionCounts::new(),
        )
        .await;
        assert_eq!(
            *seen.lock().unwrap(),
            vec![vec!["one", "one", "only at the end"]]
        );
    }

    /// The collect→call→apply round trip over the chat walker: every slot
    /// kind (flat content, text block, tool-call JSON argument) gets its
    /// OWN positionally-matched mask, and the provider counts — not the
    /// applier's plumbing marker — land in `counts_out`.
    #[tokio::test]
    async fn moderate_body_masks_chat_slots_positionally() {
        let chain = seg_chain(StubSegments::masker());
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "first slot"},
                {"role": "user", "content": [
                    {"type": "text", "text": "second slot"}
                ]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"index": 0, "function": {"name": "send", "arguments": "{\"to\":\"third slot\"}"}}
                ]}
            ]
        }))
        .unwrap();
        let mut counts = RedactionCounts::new();
        let verdict = moderate_body(
            &chain,
            Direction::Input,
            None,
            GuardrailVerdict::Allow,
            &mut counts,
            &mut Vec::new(),
            |g| redact_chat_format(g, &mut req),
        )
        .await;
        assert_eq!(verdict, GuardrailVerdict::Allow);
        assert_eq!(
            req.messages[0].content.as_deref(),
            Some("<M0:FIRST SLOT>"),
            "flat content = slot 0",
        );
        assert_eq!(
            req.messages[1].content_blocks.as_ref().unwrap()[0]["text"],
            "<M1:SECOND SLOT>",
            "text block = slot 1",
        );
        assert_eq!(
            req.messages[2].extra["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
            "{\"to\":\"<M2:THIRD SLOT>\"}",
            "tool-arg inner string = slot 2 (marker counts must fire the \
             json-encoded rewrite gate)",
        );
        assert_eq!(counts.get("EMAIL"), Some(&1), "provider counts merged");
        assert!(
            !counts.keys().any(|k| k.starts_with("__")),
            "the applier's plumbing marker must never leak into telemetry counts",
        );
    }

    /// A cut freeform input is offered decoded and as written, rewritten or
    /// not, so the call after it gets its own mask.
    #[tokio::test]
    async fn moderate_body_keeps_its_place_past_a_cut_wrapped_input() {
        let chain = seg_chain(StubSegments::masker());
        let mut calls = json!([
            {"function": {"arguments": r#"{"content":"one"#, WRAPPED_INPUT: true}},
            {"function": {"arguments": r#"{"content":"two"}"#, WRAPPED_INPUT: true}},
        ]);
        moderate_body(
            &chain,
            Direction::Output,
            None,
            GuardrailVerdict::Allow,
            &mut RedactionCounts::new(),
            &mut Vec::new(),
            |g| {
                let mut counts = RedactionCounts::new();
                redact_tool_call_arguments(g, Direction::Output, &mut calls, &mut counts);
                counts
            },
        )
        .await;
        let input = |i: usize| {
            let arguments = calls[i]["function"]["arguments"].as_str().unwrap();
            crate::responses_bridge::wrapped_custom_tool_input(arguments).unwrap()
        };
        assert_eq!(input(0), "<M0:ONE>");
        assert!(input(1).ends_with(":TWO>"), "{}", input(1));
    }

    /// A choice that loses its `raw_output` to a mask leaves the texts after
    /// it on their own masks.
    #[tokio::test]
    async fn moderate_body_keeps_its_place_past_a_dropped_raw_output() {
        let chain = seg_chain(StubSegments::masker());
        let mut resp = ChatResponse {
            provider_fields: Default::default(),
            id: "c".into(),
            model: "m".into(),
            message: aisix_gateway::ChatMessage::assistant("one"),
            finish_reason: aisix_gateway::FinishReason::Stop,
            usage: Default::default(),
            logprobs: None,
            service_tier: None,
            more_choices: Vec::new(),
        };
        let fields = &mut resp.provider_fields;
        fields.choice.insert("raw_output".into(), json!("one"));
        fields.response.insert("citations".into(), json!(["two"]));
        moderate_body(
            &chain,
            Direction::Output,
            None,
            GuardrailVerdict::Allow,
            &mut RedactionCounts::new(),
            &mut Vec::new(),
            |g| redact_chat_response(g, &mut resp),
        )
        .await;
        assert_eq!(resp.message.content.as_deref(), Some("<M0:ONE>"));
        assert!(!resp.provider_fields.choice.contains_key("raw_output"));
        let cited = resp.provider_fields.response["citations"][0].as_str();
        assert!(cited.unwrap().ends_with(":TWO>"), "{cited:?}");

        let mut body = json!({"choices": [
            {"text": "one", "raw_output": "one"}, {"text": "two"},
        ]});
        moderate_body(
            &chain,
            Direction::Output,
            None,
            GuardrailVerdict::Allow,
            &mut RedactionCounts::new(),
            &mut Vec::new(),
            |g| redact_completions_response(g, &mut body),
        )
        .await;
        assert_eq!(body["choices"][0], json!({"text": "<M0:ONE>"}));
        let second = body["choices"][1]["text"].as_str().unwrap();
        assert!(second.ends_with(":TWO>"), "{second}");
    }

    /// A Block from the segment pass leaves the body untouched (no mask
    /// write-back on a dead request) and propagates the verdict.
    #[tokio::test]
    async fn moderate_body_block_leaves_body_untouched() {
        let chain = seg_chain(StubSegments {
            verdict: GuardrailVerdict::block("pii blocked"),
            mask: true,
            panic_if_called: false,
            seen: Default::default(),
        });
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "original"}]
        }))
        .unwrap();
        let mut counts = RedactionCounts::new();
        let verdict = moderate_body(
            &chain,
            Direction::Input,
            None,
            GuardrailVerdict::Allow,
            &mut counts,
            &mut Vec::new(),
            |g| redact_chat_format(g, &mut req),
        )
        .await;
        assert!(verdict.is_block());
        assert_eq!(req.messages[0].content.as_deref(), Some("original"));
        assert!(counts.is_empty(), "no counts on a blocked request");
    }

    /// An already-blocked prior verdict skips the remote call entirely
    /// (the request is dead — don't burn a provider call), and a chain
    /// with no segment or local member is a no-op.
    #[tokio::test]
    async fn moderate_body_skips_remote_when_blocked_or_absent() {
        let chain = seg_chain(StubSegments {
            verdict: GuardrailVerdict::Allow,
            mask: false,
            panic_if_called: true,
            seen: Default::default(),
        });
        let mut req: ChatFormat = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x"}]
        }))
        .unwrap();
        let mut counts = RedactionCounts::new();
        let verdict = moderate_body(
            &chain,
            Direction::Input,
            None,
            GuardrailVerdict::block("already blocked"),
            &mut counts,
            &mut Vec::new(),
            |g| redact_chat_format(g, &mut req),
        )
        .await;
        assert!(verdict.is_block(), "prior Block passes through");

        // A chain with neither a segment nor a local member never enters
        // the pass.
        let sync_only = aisix_guardrails::GuardrailChain::new(vec![]);
        let verdict = moderate_body(
            &sync_only,
            Direction::Input,
            None,
            GuardrailVerdict::Allow,
            &mut counts,
            &mut Vec::new(),
            |_| panic!("walk must not run when no segment member exists"),
        )
        .await;
        assert_eq!(verdict, GuardrailVerdict::Allow);
    }

    /// The round trip through the Anthropic SSE walker: the masked
    /// channel text lands on the channel's first frame (later frames
    /// empty) even though the applier only returns marker counts — the
    /// gate that discards count-less SSE rewrites must fire on them.
    #[tokio::test]
    async fn moderate_body_masks_anthropic_sse_channels() {
        let chain = seg_chain(StubSegments::masker());
        let mut held: Vec<u8> = concat!(
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello \"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"world\"}}\n\n",
        )
        .as_bytes()
        .to_vec();
        let mut counts = RedactionCounts::new();
        let verdict = moderate_body(
            &chain,
            Direction::Output,
            None,
            GuardrailVerdict::Allow,
            &mut counts,
            &mut Vec::new(),
            |g| match redact_anthropic_sse(g, &held) {
                Some((rewritten, c)) => {
                    held = rewritten;
                    c
                }
                None => RedactionCounts::new(),
            },
        )
        .await;
        assert_eq!(verdict, GuardrailVerdict::Allow);
        let out = String::from_utf8(held.clone()).unwrap();
        assert!(
            out.contains("<M0:HELLO WORLD>"),
            "channel text masked as one positional slot: {out}",
        );
        assert_eq!(counts.get("EMAIL"), Some(&1));
        // The capture-rebuild helper reads the masked channel back.
        assert_eq!(anthropic_sse_text(&held), "<M0:HELLO WORLD>");
    }

    /// `responses_sse_text` assembles `output_text` deltas per channel —
    /// the capture-rebuild source after a segment mask.
    #[test]
    fn responses_sse_text_assembles_channels() {
        let raw = concat!(
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"i1\",\"content_index\":0,\"delta\":\"foo \"}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"i1\",\"content_index\":0,\"delta\":\"bar\"}\n\n",
        );
        assert_eq!(responses_sse_text(raw.as_bytes()), "foo bar");
    }

    /// Channels concatenate in first-seen (emission) order, not item-id
    /// lexicographic order — the rebuilt capture must read like the
    /// stream the client saw.
    #[test]
    fn responses_sse_text_preserves_emission_order() {
        let raw = concat!(
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"zzz\",\"content_index\":0,\"delta\":\"first \"}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"aaa\",\"content_index\":0,\"delta\":\"second\"}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"zzz\",\"content_index\":0,\"delta\":\"more\"}\n\n",
        );
        assert_eq!(responses_sse_text(raw.as_bytes()), "first moresecond");
    }
}
