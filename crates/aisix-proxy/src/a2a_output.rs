//! Screening the content of an A2A call: the caller's message on the input
//! hook, and the agent's answer, unary or streamed, on the output hook.
//!
//! [`aisix_a2a::content`] says where an envelope carries content. What is
//! whole in one envelope is screened there and then ([`screen`]) and masked in
//! place. The one text a stream delivers in pieces is an artifact's, which
//! later events may append to; [`OutputRelay`] holds those events the way the
//! chain's streamed-output policy asks: under a window, through the shared
//! [`FrameWindow`]; under a full buffer, until the artifact is complete.
//! Events go out in the order they came, so one with nothing to screen waits
//! only behind a held one.
//!
//! An artifact is complete once its last chunk or its replacement arrives, when
//! its update carries neither flag, and at every event that ends the stream: a client reads no further than that,
//! and an agent may leave the connection open behind it.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use aisix_a2a::{result_content, ArtifactChunk, Content};
use aisix_core::GuardrailMonitorHit;
use aisix_guardrails::{
    Guardrail, GuardrailChain, GuardrailVerdict, ScanSegment, SegmentRole, StreamOutputPolicy,
};
use serde_json::Value;

use crate::error::ProxyError;
use crate::guardrail_stream::{guardrail_name_field, synth_chat_response};
use crate::held_content::{HeldBuffer, HeldBytes};
use crate::json_splice::PathSeg;
use crate::redact::{collect_segments, merge_counts, Direction, RedactionCounts, WholeText};
use crate::sse_window::{distribute, FrameClass, FrameEnd, FrameWindow, Logprobs, TextSlot};

/// The `model` an A2A scan names: the endpoint resolves none.
const SCAN_MODEL: &str = "a2a";

/// Text of a flushed artifact kept as context for a chunk that still
/// continues it, in chars, when the policy names no longer overlap.
const RESUME_CHARS: usize = 1024;

/// What screening recorded, for the call's usage event.
#[derive(Default)]
pub(crate) struct Findings {
    pub(crate) hits: Vec<GuardrailMonitorHit>,
    pub(crate) redactions: RedactionCounts,
}

/// A chain's refusal.
struct Block {
    reason: String,
    guardrail_name: Option<String>,
    unavailable: Option<String>,
}

impl Block {
    fn of(verdict: GuardrailVerdict) -> Option<Self> {
        match verdict {
            GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } => Some(Self {
                reason,
                guardrail_name,
                unavailable,
            }),
            _ => None,
        }
    }

    fn into_error(self, input: bool, agent: &str) -> ProxyError {
        let (hook, what) = if input {
            ("input", "request")
        } else {
            ("output", "response")
        };
        tracing::warn!(
            guardrail_name = guardrail_name_field(self.guardrail_name.as_deref()),
            guardrail_hook = hook,
            agent = %agent,
            reason = %self.reason,
            "guardrail blocked A2A {what}",
        );
        crate::error::guardrail_block_error(
            what,
            self.guardrail_name.as_deref(),
            self.unavailable.as_deref(),
        )
    }
}

/// Offer `contents` of `envelope` to `chain` and write its rewrites back in
/// place. A text delivered in pieces is offered whole.
fn walk(
    chain: &dyn Guardrail,
    dir: Direction,
    envelope: &mut Value,
    contents: &[Content],
) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    for content in contents {
        match content {
            Content::Text(pieces) if pieces.len() > 1 => {
                let texts = pieces_of(envelope, pieces);
                let mut joined = Value::String(texts.concat());
                let mut own = RedactionCounts::new();
                crate::redact::redact_value_strings(chain, dir, &mut joined, &mut own);
                if own.is_empty() {
                    continue;
                }
                let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                let masked = distribute(&texts, joined.as_str().unwrap_or_default());
                for (pointer, text) in pieces.iter().zip(masked) {
                    if let Some(slot) = envelope.pointer_mut(pointer) {
                        *slot = Value::String(text);
                    }
                }
                merge_counts(&mut counts, own);
            }
            Content::Text(pieces) => {
                for pointer in pieces {
                    if let Some(slot) = envelope.pointer_mut(pointer) {
                        crate::redact::redact_value_strings(chain, dir, slot, &mut counts);
                    }
                }
            }
            Content::Data(pointer) => {
                if let Some(data) = envelope.pointer_mut(pointer) {
                    crate::redact::redact_value_strings(chain, dir, data, &mut counts);
                }
            }
        }
    }
    counts
}

fn pieces_of(envelope: &Value, pointers: &[String]) -> Vec<String> {
    pointers
        .iter()
        .map(|p| envelope.pointer(p).and_then(Value::as_str).unwrap_or(""))
        .map(str::to_owned)
        .collect()
}

/// Each piece of a text delivered in several, on its own: a match a neighbour
/// hides when the pieces are read joined.
fn separate_pieces(contents: &[Content]) -> Vec<Content> {
    contents
        .iter()
        .filter_map(|c| match c {
            Content::Text(pieces) if pieces.len() > 1 => Some(pieces),
            _ => None,
        })
        .flatten()
        .map(|p| Content::Text(vec![p.clone()]))
        .collect()
}

/// The chain's local masks over `contents`, in place.
pub(crate) fn mask(
    chain: &dyn Guardrail,
    dir: Direction,
    envelope: &mut Value,
    contents: &[Content],
) -> RedactionCounts {
    let mut counts = walk(chain, dir, envelope, contents);
    merge_counts(
        &mut counts,
        walk(chain, dir, envelope, &separate_pieces(contents)),
    );
    counts
}

/// The text the kinds that read one blob are given: each text on a line of its
/// own, a data part by its names and values.
fn scan_text(envelope: &Value, contents: &[Content]) -> String {
    let lines: Vec<String> = contents
        .iter()
        .map(|c| match c {
            Content::Text(pieces) => pieces_of(envelope, pieces).concat(),
            Content::Data(pointer) => envelope
                .pointer(pointer)
                .map(aisix_gateway::tool_calls::arguments_value_scan_text)
                .unwrap_or_default(),
        })
        .filter(|line| !line.is_empty())
        .collect();
    lines.join("\n")
}

/// Run `chain`'s hook for `dir` over `contents` of `envelope`: refuse, or mask
/// in place. The chain runs with nothing to read too, for a guardrail that
/// decides about the call rather than its words.
async fn screen(
    chain: &GuardrailChain,
    dir: Direction,
    envelope: &mut Value,
    contents: &[Content],
    found: &mut Findings,
) -> Option<Block> {
    let steps = chain.steps(dir.is_input());
    let mut settled = GuardrailVerdict::Allow;
    for step in crate::redact::in_steps(chain, &steps) {
        let pieces = separate_pieces(contents);
        let apart = pieces
            .iter()
            .map(|piece| scan_text(envelope, std::slice::from_ref(piece)))
            .filter(|text| !text.is_empty())
            .map(|text| ScanSegment {
                text,
                role: SegmentRole::ScanOnly,
                in_latest_turn: true,
                message: aisix_guardrails::MessageRef::default(),
            })
            .collect();
        let verdict = crate::redact::Screening {
            chain: step,
            dir,
            model: dir.is_input().then_some(SCAN_MODEL),
            signed: Vec::new(),
            unreleased: apart,
            joined: false,
            redactions: &mut found.redactions,
            monitor_hits: &mut found.hits,
        }
        .run(
            envelope,
            |envelope, _| {
                let text = scan_text(envelope, contents);
                if dir.is_input() {
                    WholeText::Request(Cow::Owned(aisix_gateway::ChatFormat::new(
                        SCAN_MODEL,
                        vec![aisix_gateway::ChatMessage::user(text)],
                    )))
                } else {
                    WholeText::Response(Cow::Owned(synth_chat_response(SCAN_MODEL, text)))
                }
            },
            |g, envelope| walk(g, dir, envelope, contents),
        )
        .await
        .verdict;
        settled = settled.merged_with(verdict);
        if settled.is_block() {
            break;
        }
        merge_counts(&mut found.redactions, walk(step, dir, envelope, &pieces));
    }
    Block::of(settled)
}

/// Screen the caller's message. A refused request is left as the content
/// capture may export it: masked by the chain's local rules.
pub(crate) async fn screen_request(
    chain: &GuardrailChain,
    request: &mut Value,
    agent: &str,
    found: &mut Findings,
) -> Result<(), ProxyError> {
    let contents = aisix_a2a::request_content(request);
    match screen(chain, Direction::Input, request, &contents, found).await {
        None => Ok(()),
        Some(block) => {
            merge_counts(
                &mut found.redactions,
                mask(&chain.without_audit(), Direction::Input, request, &contents),
            );
            Err(block.into_error(true, agent))
        }
    }
}

/// Everything `response` carries, an artifact update's text included.
fn whole_content(response: &Value) -> Vec<Content> {
    let content = result_content(response);
    let mut whole = content.whole;
    if let Some(chunk) = content.chunk.filter(|c| !c.texts.is_empty()) {
        whole.push(Content::Text(chunk.texts));
    }
    whole
}

/// Whether `response` carries anything an agent said.
pub(crate) fn has_content(response: &Value) -> bool {
    !whole_content(response).is_empty()
}

/// Screen the one envelope a unary call answers with. A refused one is left
/// as [`screen_request`] leaves a request.
pub(crate) async fn screen_response(
    chain: &GuardrailChain,
    response: &mut Value,
    agent: &str,
    found: &mut Findings,
) -> Result<(), ProxyError> {
    let contents = whole_content(response);
    match screen(chain, Direction::Output, response, &contents, found).await {
        None => Ok(()),
        Some(block) => {
            mask(
                &chain.without_audit(),
                Direction::Output,
                response,
                &contents,
            );
            Err(block.into_error(false, agent))
        }
    }
}

/// An artifact a later event may still append to.
struct OpenArtifact {
    /// The window's key for its text. An artifact replaced is another text.
    channel: String,
    /// The end of the text the client has received.
    tail: String,
    /// None of its text is held: it was released at the end of the stream, or
    /// arrived whole. A chunk that continues it is read behind `tail`.
    resumes: bool,
    /// Its last chunk arrived, so nothing waits for more of it. An agent may
    /// append to it all the same.
    complete: bool,
}

impl OpenArtifact {
    fn trim_tail(&mut self, keep: usize) {
        let extra = self.tail.chars().count().saturating_sub(keep);
        if let Some((cut, _)) = self.tail.char_indices().nth(extra) {
            self.tail.drain(..cut);
        }
    }
}

enum Mode {
    Window(Box<FrameWindow>),
    /// Frames ([`frame`]) held until every open artifact is complete.
    Buffer {
        raw: Vec<u8>,
        held: HeldBuffer,
        share: HeldBytes,
    },
    /// No guardrail can refuse or mask: relayed live and scanned once.
    Observe(Observed),
    /// Relayed as is: past a fail-open cap, or observed already.
    Live,
}

/// What a live relay carried, all of it: the end-of-stream scans of the model
/// endpoints read the whole answer too.
#[derive(Default)]
struct Observed {
    segments: Vec<ScanSegment>,
    /// Which segment holds the text of each artifact.
    artifacts: BTreeMap<String, usize>,
}

impl Observed {
    fn push(&mut self, event: &mut Value) {
        let content = result_content(event);
        for item in &content.whole {
            let first = self.segments.len();
            for segment in collect_segments(|g| {
                walk(g, Direction::Output, event, std::slice::from_ref(item));
            }) {
                self.segments.push(segment);
            }
            // A later event may append to what a task carries of an artifact.
            let Content::Text(pieces) = item else {
                continue;
            };
            let of = content
                .artifacts
                .iter()
                .find(|(_, texts)| texts.last().is_some() && texts.last() == pieces.last());
            if let Some((id, _)) = of {
                if self.segments.len() > first {
                    self.artifacts.insert(id.clone(), first);
                } else {
                    self.artifacts.remove(id);
                }
            }
        }
        let Some(chunk) = content.chunk.filter(|c| !c.texts.is_empty()) else {
            return;
        };
        let text = pieces_of(event, &chunk.texts).concat();
        match self.artifacts.get(&chunk.artifact_id) {
            Some(&i) if chunk.append => self.segments[i].text.push_str(&text),
            _ => {
                self.artifacts
                    .insert(chunk.artifact_id, self.segments.len());
                self.segments.push(ScanSegment {
                    text,
                    role: SegmentRole::Rewritable,
                    in_latest_turn: true,
                    message: aisix_guardrails::MessageRef::default(),
                });
            }
        }
    }
}

/// What the relay decided about the event it was offered.
#[derive(Default)]
pub(crate) struct Step {
    /// Go out now, in order.
    pub(crate) events: Vec<Value>,
    pub(crate) refusal: Option<Refused>,
}

pub(crate) struct Refused {
    pub(crate) error: ProxyError,
    /// The events that never go out, masked by the chain's local rules, for
    /// the content capture.
    pub(crate) withheld: Vec<Value>,
}

/// The output hook over a streamed A2A answer.
pub(crate) struct OutputRelay {
    chain: Arc<GuardrailChain>,
    agent: String,
    policy: StreamOutputPolicy,
    mode: Mode,
    open: BTreeMap<String, OpenArtifact>,
    channels: usize,
    /// The chain has judged something.
    ran: bool,
    found: Findings,
}

impl OutputRelay {
    /// `None` when `chain` has no output hook.
    pub(crate) fn new(chain: &Arc<GuardrailChain>, agent: &str) -> Option<Self> {
        if !chain.runs_on_output() {
            return None;
        }
        let policy = chain.stream_output_policy();
        let mut relay = Self {
            chain: Arc::clone(chain),
            agent: agent.to_owned(),
            mode: Mode::Live,
            policy,
            open: BTreeMap::new(),
            channels: 0,
            ran: false,
            found: Findings::default(),
        };
        relay.mode = if relay.policy.holds_back() {
            relay.fresh_hold()
        } else {
            Mode::Observe(Observed::default())
        };
        Some(relay)
    }

    fn fresh_hold(&self) -> Mode {
        let chain: Arc<dyn Guardrail> = self.chain.clone();
        match FrameWindow::new(&chain, &self.policy, classify) {
            Some(window) => Mode::Window(Box::new(window)),
            None => Mode::Buffer {
                raw: Vec::new(),
                held: HeldBuffer::default(),
                share: HeldBytes::default(),
            },
        }
    }

    /// Whether some event still waits for its check.
    pub(crate) fn holds_back(&self) -> bool {
        match &self.mode {
            Mode::Window(window) => window.holds_frames(),
            Mode::Buffer { raw, .. } => !raw.is_empty(),
            Mode::Observe(_) | Mode::Live => false,
        }
    }

    /// Whether the output hook has judged anything of this answer.
    pub(crate) fn ran(&self) -> bool {
        self.ran || matches!(&self.mode, Mode::Window(w) if w.scanned())
    }

    /// What screening recorded since the last call.
    pub(crate) fn take_findings(&mut self) -> Findings {
        std::mem::take(&mut self.found)
    }

    /// Take the agent's next event. `ends` when a client reads no further than
    /// this one, `failed` when it is an error rather than an answer.
    pub(crate) async fn offer(&mut self, mut event: Value, ends: bool, failed: bool) -> Step {
        match &mut self.mode {
            Mode::Live => return Step::out(vec![event]),
            Mode::Observe(observed) => {
                observed.push(&mut event);
                // A Message is the whole answer. The check cannot change it, so
                // the caller has it first and the check runs as the stream
                // closes.
                if ends && !event.get("result").is_some_and(aisix_a2a::is_message) {
                    self.observe().await;
                }
                return Step::out(vec![event]);
            }
            _ => {}
        }
        let mut out = Vec::new();
        let content = result_content(&event);
        let mut whole = content.whole;
        let mut complete = content.artifacts;
        let mut channel = None;
        if let Some(chunk) = content.chunk {
            let replaced = !chunk.append && self.open.remove(&chunk.artifact_id).is_some();
            if replaced && !self.holds_text() {
                if let Some(block) = self.settle(&mut out).await {
                    return self.refuse(out, block, Some(event));
                }
            }
            match self.channel_of(&chunk) {
                Some(open) => channel = Some((open, chunk)),
                None if !chunk.texts.is_empty() => {
                    complete.push((chunk.artifact_id, chunk.texts.clone()));
                    whole.push(Content::Text(chunk.texts));
                }
                None => {}
            }
        }
        if !whole.is_empty() {
            if let Some(block) = self.screen(&mut event, &whole).await {
                return self.refuse(out, block, Some(event));
            }
        }
        for (id, texts) in complete {
            self.adopt(id, pieces_of(&event, &texts).concat());
        }
        let frame_channel = channel.as_ref().map(|(name, _)| name.as_str());
        if let Some((name, chunk)) = &channel {
            if let Some(context) = self.context(name, chunk) {
                if let Some(block) = self.hold(context, &mut out).await {
                    return self.refuse(out, block, Some(event));
                }
            }
        }
        if let Some(block) = self.hold(frame(frame_channel, event), &mut out).await {
            return self.refuse(out, block, None);
        }
        if let Some((_, chunk)) = channel {
            if let Some(open) = self.open.get_mut(&chunk.artifact_id) {
                open.complete = chunk.last;
            }
        }
        if ends {
            return self.end(out, failed).await;
        }
        if !self.holds_text() {
            if let Some(block) = self.settle(&mut out).await {
                return self.refuse(out, block, None);
            }
        }
        Step::out(out)
    }

    /// The agent has nothing more to send. `failed` when it broke off or
    /// answered with an error, which is no answer to judge.
    pub(crate) async fn finish(&mut self, failed: bool) -> Step {
        match self.mode {
            Mode::Live => Step::default(),
            Mode::Observe(_) => {
                self.observe().await;
                Step::default()
            }
            _ => self.end(Vec::new(), failed).await,
        }
    }

    /// Judge and release everything held, and run the chain once on nothing
    /// when the answer carried nothing to judge.
    async fn end(&mut self, mut out: Vec<Value>, failed: bool) -> Step {
        if let Some(block) = self.settle(&mut out).await {
            return self.refuse(out, block, None);
        }
        self.all_released();
        if !self.ran && !failed && !matches!(self.mode, Mode::Live) {
            if let Some(block) = self.screen(&mut Value::Null, &[]).await {
                let mut step = self.refuse(Vec::new(), block, None);
                if let Some(refused) = &mut step.refusal {
                    refused.withheld = out;
                }
                return step;
            }
        }
        Step::out(out)
    }

    async fn screen(&mut self, event: &mut Value, contents: &[Content]) -> Option<Block> {
        self.ran = true;
        screen(
            &self.chain,
            Direction::Output,
            event,
            contents,
            &mut self.found,
        )
        .await
    }

    async fn observe(&mut self) {
        let Mode::Observe(observed) = std::mem::replace(&mut self.mode, Mode::Live) else {
            return;
        };
        self.ran = true;
        let texts: Vec<&str> = observed.segments.iter().map(|s| s.text.as_str()).collect();
        let text = texts.join("\n");
        let scan = crate::guardrail_stream::EosOutputScan::new(
            Arc::clone(&self.chain),
            SCAN_MODEL.to_owned(),
        );
        let hits = scan.observe(&text, Some(observed.segments)).await;
        self.found.hits.extend(hits);
    }

    /// Whether an artifact is still being received whose text is held.
    fn holds_text(&self) -> bool {
        self.open
            .values()
            .any(|open| !open.resumes && !open.complete)
    }

    /// The hold is empty: what continues an artifact is read behind its tail.
    fn all_released(&mut self) {
        for open in self.open.values_mut() {
            open.resumes = true;
        }
    }

    /// `text` is what the event about to go out carries whole of the
    /// artifact `id`, which a later event may append to. It replaces whatever
    /// the artifact held so far.
    fn adopt(&mut self, id: String, text: String) {
        if text.is_empty() {
            self.open.remove(&id);
            return;
        }
        self.channels += 1;
        let mut open = OpenArtifact {
            channel: self.channels.to_string(),
            tail: text,
            resumes: true,
            complete: true,
        };
        open.trim_tail(self.tail_chars());
        self.open.insert(id, open);
    }

    fn tail_chars(&self) -> usize {
        match self.policy {
            StreamOutputPolicy::Window { overlap_chars, .. } => overlap_chars.max(RESUME_CHARS),
            _ => RESUME_CHARS,
        }
    }

    /// The channel `chunk`'s text accumulates on, or `None` when the text is
    /// whole in this one event.
    fn channel_of(&mut self, chunk: &ArtifactChunk) -> Option<String> {
        if let Some(open) = self.open.get(&chunk.artifact_id) {
            return Some(open.channel.clone());
        }
        if chunk.last || chunk.texts.is_empty() {
            return None;
        }
        self.channels += 1;
        let channel = self.channels.to_string();
        self.open.insert(
            chunk.artifact_id.clone(),
            OpenArtifact {
                channel: channel.clone(),
                tail: String::new(),
                resumes: false,
                complete: false,
            },
        );
        Some(channel)
    }

    /// The end of the text a client already has of the artifact `chunk`
    /// continues, to be read ahead of it, once the relay that held that text
    /// has been flushed.
    fn context(&mut self, channel: &str, chunk: &ArtifactChunk) -> Option<Vec<u8>> {
        let open = self.open.get_mut(&chunk.artifact_id)?;
        if !open.resumes || chunk.texts.is_empty() {
            return None;
        }
        open.resumes = false;
        (!open.tail.is_empty()).then(|| {
            let event =
                serde_json::json!({"result": {"artifact": {"parts": [{"text": open.tail}]}}});
            let mut wrapped = envelope(Some(channel), event);
            wrapped["context"] = Value::Bool(true);
            sse(&wrapped)
        })
    }

    /// Hold `raw`, and release into `out` what need not wait.
    async fn hold(&mut self, raw: Vec<u8>, out: &mut Vec<Value>) -> Option<Block> {
        match &mut self.mode {
            Mode::Window(window) => {
                let mut bypass = String::new();
                let synth = |text| synth_chat_response(SCAN_MODEL, text);
                let (bytes, end) = window
                    .offer_all(&raw, synth, &mut self.found.hits, &mut bypass)
                    .await;
                merge_counts(&mut self.found.redactions, window.take_counts());
                window.take_wire_text();
                let end = match end {
                    None => None,
                    Some(FrameEnd::Blocked {
                        reason,
                        guardrail_name,
                        unavailable,
                    }) => Some(Ok(Block {
                        reason,
                        guardrail_name,
                        unavailable,
                    })),
                    Some(FrameEnd::OverCap {
                        fail_open: false, ..
                    }) => Some(Ok(self.over_cap())),
                    Some(FrameEnd::OverCap { rest, .. }) => {
                        Some(Err(window.release_unscanned(&rest)))
                    }
                };
                self.unwrap(&bytes, out);
                match end? {
                    Ok(block) => Some(block),
                    Err(unscanned) => {
                        self.go_live(&unscanned, out);
                        None
                    }
                }
            }
            Mode::Buffer {
                raw: buffer,
                held,
                share,
            } => {
                let text: usize = frame_texts(&raw).iter().map(String::len).sum();
                if buffer.is_empty() && text == 0 {
                    self.unwrap(&raw, out);
                    return None;
                }
                held.hold(text, raw.len());
                share.add(raw.len());
                buffer.extend_from_slice(&raw);
                let (cap, fail_open) = self
                    .policy
                    .hold_cap()
                    .unwrap_or((aisix_guardrails::DEFAULT_STREAM_OUTPUT_BUFFER_BYTES, false));
                if !held.exceeds(cap) {
                    return None;
                }
                if !fail_open {
                    return Some(self.over_cap());
                }
                let buffer = std::mem::take(buffer);
                self.go_live(&buffer, out);
                None
            }
            Mode::Observe(_) | Mode::Live => {
                self.unwrap(&raw, out);
                None
            }
        }
    }

    fn over_cap(&self) -> Block {
        self.chain.record_output_buffer_exceeded();
        Block {
            reason: "streamed output exceeded the guardrail buffer cap".to_owned(),
            guardrail_name: None,
            unavailable: Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned()),
        }
    }

    /// Past a fail-open cap: `unscanned` goes out, and the rest of the stream
    /// after it.
    fn go_live(&mut self, unscanned: &[u8], out: &mut Vec<Value>) {
        crate::guardrail_stream::release_output_buffer_unscanned(self.chain.as_ref());
        self.unwrap(unscanned, out);
        self.ran = true;
        self.mode = Mode::Live;
    }

    /// Judge what is held as complete text, release it, and hold afresh.
    async fn settle(&mut self, out: &mut Vec<Value>) -> Option<Block> {
        let synth = |text| synth_chat_response(SCAN_MODEL, text);
        let fresh = self.fresh_hold();
        let (raw, verdict, _share) = match &mut self.mode {
            Mode::Window(window) => {
                if !window.saw_output() {
                    return None;
                }
                let rest = window.scan_rest(synth).await;
                merge_counts(&mut self.found.redactions, window.take_counts());
                let (mut raw, share) = window.take_held_counted();
                let (verdict, hits) = rest.unwrap_or((GuardrailVerdict::Allow, Vec::new()));
                self.found.hits.extend(hits);
                let Mode::Window(mut window) = std::mem::replace(&mut self.mode, fresh) else {
                    unreachable!("matched above")
                };
                let mut redact = |g: &dyn Guardrail| {
                    let rewritten = window.redact_frames(&raw, g);
                    rewritten.map_or_else(RedactionCounts::new, |(bytes, counts)| {
                        raw = bytes;
                        counts
                    })
                };
                let verdict = crate::redact::moderate_body(
                    self.chain.as_ref(),
                    Direction::Output,
                    None,
                    verdict,
                    &mut self.found.redactions,
                    &mut self.found.hits,
                    &mut redact,
                )
                .await;
                if !verdict.is_block() {
                    let counts = redact(self.chain.as_ref());
                    merge_counts(&mut self.found.redactions, counts);
                }
                (raw, verdict, share)
            }
            Mode::Buffer { raw, share, .. } => {
                if raw.is_empty() {
                    return None;
                }
                let mut raw = std::mem::take(raw);
                let share = std::mem::take(share);
                self.mode = fresh;
                let verdict = crate::redact::screen_response(
                    self.chain.as_ref(),
                    &mut raw,
                    &mut self.found.redactions,
                    &mut self.found.hits,
                    |raw, _| {
                        let text = crate::sse_window::read_held(raw, classify).scan_text();
                        WholeText::Response(Cow::Owned(synth(text)))
                    },
                    |g, raw| {
                        let rewritten = crate::sse_window::redact_frames(raw, classify, g);
                        rewritten.map_or_else(RedactionCounts::new, |(bytes, counts)| {
                            *raw = bytes;
                            counts
                        })
                    },
                )
                .await
                .verdict;
                (raw, verdict, share)
            }
            Mode::Observe(_) | Mode::Live => return None,
        };
        self.ran = true;
        if let Some(block) = Block::of(verdict) {
            // Back where a refusal reads what never went out.
            self.mode = Mode::Buffer {
                raw,
                held: HeldBuffer::default(),
                share: HeldBytes::default(),
            };
            return Some(block);
        }
        self.unwrap(&raw, out);
        self.all_released();
        None
    }

    /// End the stream on `block`, `events` having passed and `event` (whole)
    /// not.
    fn refuse(&mut self, events: Vec<Value>, block: Block, event: Option<Value>) -> Step {
        self.ran = true;
        let mut withheld = self.take_held();
        if let Some(mut event) = event {
            let contents = whole_content(&event);
            mask(
                &self.chain.without_audit(),
                Direction::Output,
                &mut event,
                &contents,
            );
            withheld.push(event);
        }
        Step {
            events,
            refusal: Some(Refused {
                error: block.into_error(false, &self.agent),
                withheld,
            }),
        }
    }

    /// Take the events held back, masked by the chain's local rules.
    fn take_held(&mut self) -> Vec<Value> {
        let mut raw = match std::mem::replace(&mut self.mode, Mode::Live) {
            Mode::Window(mut window) => {
                window.place_held_rewrites();
                window.take_held()
            }
            Mode::Buffer { raw, .. } => raw,
            Mode::Observe(_) | Mode::Live => Vec::new(),
        };
        let quiet = self.chain.without_audit();
        if let Some((masked, _)) = crate::sse_window::redact_frames(&raw, classify, &quiet) {
            raw = masked;
        }
        let mut held = Vec::new();
        self.unwrap(&raw, &mut held);
        held
    }

    /// The events `raw`'s frames carry, noting what the client now has of each
    /// open artifact.
    fn unwrap(&mut self, raw: &[u8], out: &mut Vec<Value>) {
        let keep = self.tail_chars();
        for frame in crate::sse_window::split_frames(raw) {
            let Some(mut wrapped) = parse(&frame) else {
                continue;
            };
            if wrapped.get("context").is_some() {
                continue;
            }
            let open = wrapped["channel"]
                .as_str()
                .and_then(|c| self.open.values_mut().find(|open| open.channel == c));
            if let Some(open) = open {
                for slot in slots(&wrapped) {
                    open.tail.push_str(&slot.text);
                }
                open.trim_tail(keep);
            }
            out.push(wrapped["event"].take());
        }
    }
}

impl Step {
    fn out(events: Vec<Value>) -> Self {
        Self {
            events,
            refusal: None,
        }
    }
}

/// `event` as the frame the hold keeps: with the channel its artifact text
/// accumulates on, when it has one.
fn frame(channel: Option<&str>, event: Value) -> Vec<u8> {
    sse(&envelope(channel, event))
}

fn envelope(channel: Option<&str>, event: Value) -> Value {
    let mut wrapped = serde_json::Map::new();
    wrapped.insert("channel".into(), channel.into());
    wrapped.insert("event".into(), event);
    Value::Object(wrapped)
}

fn sse(wrapped: &Value) -> Vec<u8> {
    format!("data: {wrapped}\n\n").into_bytes()
}

fn parse(frame: &[u8]) -> Option<Value> {
    serde_json::from_str(crate::redact::frame_payload(frame)?.trim()).ok()
}

fn frame_texts(raw: &[u8]) -> Vec<String> {
    parse(raw)
        .map(|wrapped| slots(&wrapped).into_iter().map(|s| s.text).collect())
        .unwrap_or_default()
}

/// The artifact text a held frame carries.
fn slots(wrapped: &Value) -> Vec<TextSlot> {
    let Some(channel) = wrapped["channel"].as_str() else {
        return Vec::new();
    };
    let event = &wrapped["event"];
    let texts = result_content(event).chunk.map(|c| c.texts);
    texts
        .into_iter()
        .flatten()
        .filter_map(|pointer| {
            let text = event.pointer(&pointer)?.as_str()?.to_owned();
            let mut path = vec![PathSeg::Key("event".into())];
            path.extend(pointer.split('/').skip(1).map(|seg| {
                seg.parse()
                    .map_or_else(|_| PathSeg::Key(seg.to_owned()), PathSeg::Index)
            }));
            Some(TextSlot {
                key: channel.to_owned(),
                text,
                path,
                logprobs: Logprobs::Members {
                    at: Vec::new(),
                    keys: &[],
                },
                part: None,
            })
        })
        .collect()
}

fn classify(wrapped: &Value) -> FrameClass {
    let slots = slots(wrapped);
    if slots.is_empty() {
        return FrameClass::Other;
    }
    FrameClass::Text {
        slots,
        tool: Vec::new(),
        reasoning: 0,
        echo: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::models::GuardrailHookPoint;
    use aisix_guardrails::{builtin_rule, KeywordBlocklist, KeywordRule, PiiAction, PiiGuardrail};
    use serde_json::json;

    fn pii(cap: usize, fail_open: bool) -> PiiGuardrail {
        let rules = vec![builtin_rule("email", PiiAction::Mask).unwrap()];
        PiiGuardrail::new(rules, GuardrailHookPoint::Both, cap, fail_open)
    }

    fn chain(guardrail: impl Guardrail) -> Arc<GuardrailChain> {
        Arc::new(GuardrailChain::new(vec![Arc::new(guardrail)]))
    }

    fn windowed() -> Arc<GuardrailChain> {
        chain(pii(262_144, false).with_stream_window(200, 40))
    }

    fn chunk(id: &str, text: &str, append: bool, last: bool) -> Value {
        json!({"result": {"artifactUpdate": {
            "artifact": {"artifactId": id, "parts": [{"text": text}]},
            "append": append, "lastChunk": last,
        }}})
    }

    fn status(state: &str, text: &str) -> Value {
        json!({"result": {"statusUpdate": {"status": {
            "state": state, "message": {"role": "ROLE_AGENT", "parts": [{"text": text}]},
        }}}})
    }

    /// The events each offer released.
    async fn run(relay: &mut OutputRelay, events: &[Value]) -> Vec<Vec<Value>> {
        let mut out = Vec::new();
        for event in events {
            let ends = aisix_a2a::is_stream_end(event);
            let step = relay.offer(event.clone(), ends, false).await;
            assert!(step.refusal.is_none());
            out.push(step.events);
        }
        out
    }

    fn texts(events: &[Value]) -> String {
        events
            .iter()
            .map(|e| scan_text(e, &whole_content(e)))
            .collect::<Vec<_>>()
            .concat()
    }

    #[tokio::test]
    async fn a_match_split_over_chunks_is_masked_and_order_is_kept() {
        for chain in [windowed(), chain(pii(262_144, false))] {
            let mut relay = OutputRelay::new(&chain, "a").unwrap();
            let out = run(
                &mut relay,
                &[
                    status("working", "started"),
                    chunk("r", "write to ali", false, false),
                    status("working", "halfway"),
                    chunk("r", "ce@corp.exa", true, false),
                    chunk("r", "mple now", true, true),
                    status("working", "finishing"),
                ],
            )
            .await;
            assert_eq!(texts(&out[0]), "started", "a whole text waits for nothing");
            assert_eq!(texts(&out[5]), "finishing");
            let middle: Vec<Value> = out[1..5].concat();
            assert_eq!(middle.len(), 4);
            assert_eq!(texts(&middle[1..2]), "halfway", "order is kept");
            let artifact = texts(&middle[..1]) + &texts(&middle[2..]);
            assert!(
                !artifact.contains("@") && !artifact.contains("ali"),
                "{artifact}"
            );
            assert!(artifact.starts_with("write to ") && artifact.ends_with(" now"));
            assert_eq!(relay.take_findings().redactions.get("email"), Some(&1));
        }
    }

    #[tokio::test]
    async fn a_window_releases_a_long_artifact_as_it_streams() {
        let mut relay = OutputRelay::new(&windowed(), "a").unwrap();
        let events: Vec<Value> = (0..40)
            .map(|i| chunk("r", "plain words go on ", i > 0, false))
            .collect();
        let out = run(&mut relay, &events).await.concat();
        assert!(!out.is_empty() && out.len() < events.len(), "{}", out.len());
    }

    #[tokio::test]
    async fn events_with_nothing_to_screen_wait_only_behind_a_held_one() {
        let mut relay = OutputRelay::new(&windowed(), "a").unwrap();
        let bare = json!({"result": {"id": "t", "status": {"state": "working"}}});
        let out = run(
            &mut relay,
            &[bare.clone(), chunk("r", "held", false, false), bare.clone()],
        )
        .await;
        assert_eq!(out, [vec![bare], vec![], vec![]]);
        let done = relay
            .offer(json!({"result": {"final": true}}), true, false)
            .await;
        assert_eq!(done.events.len(), 3);
    }

    #[tokio::test]
    async fn an_answer_is_held_back_only_while_an_event_waits() {
        let bare = json!({"result": {"id": "t", "status": {"state": "submitted"}}});
        for chain in [windowed(), chain(pii(262_144, false))] {
            let mut relay = OutputRelay::new(&chain, "a").unwrap();
            run(&mut relay, std::slice::from_ref(&bare)).await;
            assert!(!relay.holds_back(), "the caller has everything so far");
            let held = chunk("r", "held", false, false);
            run(&mut relay, std::slice::from_ref(&held)).await;
            assert!(relay.holds_back());
            let step = relay.finish(false).await;
            assert!(step.refusal.is_none());
            assert_eq!(step.events, [held]);
            assert!(!relay.holds_back());
        }
    }

    #[tokio::test]
    async fn a_chunk_after_the_end_is_read_with_what_the_client_already_has() {
        for chain in [windowed(), chain(pii(262_144, false))] {
            let mut relay = OutputRelay::new(&chain, "a").unwrap();
            let out = run(
                &mut relay,
                &[
                    chunk("r", "to alice", false, false),
                    status("completed", "done"),
                    chunk("r", "@corp.example!", true, true),
                ],
            )
            .await;
            assert_eq!(out[1].len(), 2, "the end releases everything held");
            let late = texts(&out[2]);
            assert!(!late.contains("corp"), "{late}");
        }
    }

    #[tokio::test]
    async fn a_chunk_after_the_last_one_is_read_with_what_came_before() {
        for chain in [windowed(), chain(pii(262_144, false))] {
            // With another artifact still open, the closed one's text is held.
            for other in [false, true] {
                let mut relay = OutputRelay::new(&chain, "a").unwrap();
                let mut events = vec![
                    chunk("r", "to ", false, false),
                    chunk("r", "alice", true, true),
                    chunk("r", "@corp.example!", true, true),
                    status("completed", "done"),
                ];
                if other {
                    events.insert(1, chunk("o", "open", false, false));
                }
                let out = run(&mut relay, &events).await.concat();
                assert_eq!(out.len(), events.len());
                let all = texts(&out);
                assert!(!all.contains("corp"), "{all}");
            }
        }
    }

    #[tokio::test]
    async fn an_artifact_replaced_by_an_empty_one_is_forgotten() {
        for chain in [windowed(), chain(pii(262_144, false))] {
            let mut relay = OutputRelay::new(&chain, "a").unwrap();
            let task = json!({"result": {"task": {"id": "t", "artifacts": [
                {"artifactId": "r", "parts": [{"text": ""}]},
            ]}}});
            let out = run(
                &mut relay,
                &[
                    chunk("r", "to alice", false, false),
                    task,
                    chunk("r", "@corp.example!", true, true),
                ],
            )
            .await;
            assert_eq!(out[1].len(), 2, "nothing held waits for more");
            assert_eq!(texts(&out[2]), "@corp.example!");
        }
    }

    #[tokio::test]
    async fn a_monitor_reads_a_long_answer_to_its_end() {
        let row = serde_json::from_value(json!({
            "name": "m", "enabled": true, "hook_point": "output", "enforcement_mode": "monitor",
            "kind": "keyword", "patterns": [{"kind": "literal", "value": "secret"}],
        }))
        .unwrap();
        let rows = aisix_core::snapshot::ResourceTable::new();
        rows.insert(aisix_core::ResourceEntry::new("g", row, 1));
        let chain = Arc::new(aisix_guardrails::build_chain_from_snapshot(
            &rows,
            None,
            &Default::default(),
        ));
        let mut relay = OutputRelay::new(&chain, "a").unwrap();
        let long = "a ".repeat(crate::token_estimate::OUTPUT_ACCUMULATION_CAP / 2);
        run(
            &mut relay,
            &[
                status("working", &long),
                status("working", "a secret"),
                status("completed", "done"),
            ],
        )
        .await;
        assert_eq!(relay.take_findings().hits.len(), 1);
    }

    /// A resubscribed stream opens with the task so far.
    #[tokio::test]
    async fn a_chunk_is_read_behind_what_a_task_already_carried() {
        for chain in [windowed(), chain(pii(262_144, false))] {
            let mut relay = OutputRelay::new(&chain, "a").unwrap();
            let task = json!({"result": {"task": {"id": "t", "artifacts": [
                {"artifactId": "r", "parts": [{"text": "to alice"}]},
            ]}}});
            let out = run(
                &mut relay,
                &[
                    task.clone(),
                    chunk("other", "fine", false, false),
                    chunk("other", " too", true, true),
                    chunk("r", "@corp.example!", true, true),
                ],
            )
            .await;
            assert_eq!(out[0], [task], "a task with whole texts waits for nothing");
            assert_eq!(texts(&out[2]), "fine too", "nor holds up another artifact");
            assert!(!texts(&out[3]).contains("corp"), "{:?}", out[3]);
        }
    }

    #[tokio::test]
    async fn a_block_ends_the_stream_and_withholds_what_was_held() {
        let secret = KeywordBlocklist::new(vec![KeywordRule::literal("topsecret")]);
        let mut relay = OutputRelay::new(&chain(secret), "a").unwrap();
        run(&mut relay, &[chunk("r", "it is top", false, false)]).await;
        let step = relay
            .offer(chunk("r", "secret stuff", true, true), false, false)
            .await;
        assert!(step.events.is_empty());
        let refused = step.refusal.expect("blocked");
        assert!(refused.error.is_guardrail_block());
        assert_eq!(texts(&refused.withheld), "it is topsecret stuff");
        assert!(relay.ran());
    }

    /// The plain form: neither `append` nor `lastChunk`.
    fn plain(id: &str, text: &str) -> Value {
        json!({"result": {"kind": "artifact-update", "artifact": {
            "artifactId": id, "parts": [{"kind": "text", "text": text}],
        }}})
    }

    #[tokio::test]
    async fn an_artifact_sent_in_one_plain_update_holds_nothing_up() {
        let secret = || KeywordBlocklist::new(vec![KeywordRule::literal("topsecret")]);
        for chain in [windowed(), chain(pii(262_144, false)), chain(secret())] {
            let mut relay = OutputRelay::new(&chain, "a").unwrap();
            let events = [
                plain("r", "to alice"),
                status("working", "one"),
                plain("s", "it is top"),
                status("working", "two"),
            ];
            let out = run(&mut relay, &events).await;
            for (event, sent) in events.iter().zip(&out) {
                assert_eq!(sent, std::slice::from_ref(event), "sent as it came");
            }
        }
    }

    #[tokio::test]
    async fn what_is_appended_to_a_plain_update_is_read_behind_it() {
        for chain in [windowed(), chain(pii(262_144, false))] {
            let mut relay = OutputRelay::new(&chain, "a").unwrap();
            let out = run(
                &mut relay,
                &[
                    plain("r", "to alice"),
                    chunk("r", "@corp.example!", true, true),
                ],
            )
            .await;
            assert!(!texts(&out[1]).contains("corp"), "{:?}", out[1]);
        }
        let secret = KeywordBlocklist::new(vec![KeywordRule::literal("topsecret")]);
        let mut relay = OutputRelay::new(&chain(secret), "a").unwrap();
        run(&mut relay, &[plain("r", "it is top")]).await;
        let step = relay
            .offer(chunk("r", "secret stuff", true, true), false, false)
            .await;
        assert!(step.events.is_empty() && step.refusal.is_some());
    }

    #[tokio::test]
    async fn a_task_that_overtakes_a_held_artifact_replaces_it() {
        for chain in [windowed(), chain(pii(262_144, false))] {
            let mut relay = OutputRelay::new(&chain, "a").unwrap();
            let task = json!({"result": {"id": "t", "artifacts": [
                {"artifactId": "r", "parts": [{"text": "to alice"}]},
            ]}});
            let out = run(
                &mut relay,
                &[
                    chunk("r", "to ", false, false),
                    task,
                    chunk("r", "@corp.example!", true, true),
                ],
            )
            .await;
            assert_eq!(out[1].len(), 2);
            assert!(!texts(&out[2]).contains("corp"), "{:?}", out[2]);
        }
    }

    #[tokio::test]
    async fn a_task_releases_no_other_artifact_early() {
        for chain in [windowed(), chain(pii(262_144, false))] {
            let mut relay = OutputRelay::new(&chain, "a").unwrap();
            let task = json!({"result": {"id": "t", "artifacts": [
                {"artifactId": "r", "parts": [{"text": "short"}]},
            ]}});
            let out = run(
                &mut relay,
                &[
                    chunk("r", "sh", false, false),
                    chunk("q", "to alice", false, false),
                    task,
                    chunk("q", "@corp.example!", true, true),
                ],
            )
            .await;
            assert!(out[2].is_empty(), "{:?}", out[2]);
            let sent = texts(&out[3]);
            assert!(!sent.contains("alice") && !sent.contains("corp"), "{sent}");
        }
    }

    #[test]
    fn a_live_relay_reads_an_artifact_on_from_the_task_that_carried_it() {
        let mut observed = Observed::default();
        observed.push(&mut json!({"result": {"id": "t",
            "artifacts": [{"artifactId": "r", "parts": [{"text": "to alice"}]}],
            "status": {"message": {"role": "agent", "parts": [{"text": "working"}]}},
        }}));
        observed.push(&mut chunk("r", "@corp.example", true, true));
        let texts: Vec<_> = observed.segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, ["working", "to alice@corp.example"]);

        let mut observed = Observed::default();
        observed.push(&mut json!({"result": {"id": "t",
            "artifacts": [{"artifactId": "r", "parts": [{"text": ""}]}],
            "status": {"message": {"role": "agent", "parts": [{"text": "working"}]}},
        }}));
        observed.push(&mut chunk("r", "later", true, true));
        let texts: Vec<_> = observed.segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, ["working", "later"]);
    }

    #[tokio::test]
    async fn past_the_cap_the_policy_decides() {
        let big = [
            chunk("r", "0123456789", false, false),
            chunk("r", "a@corp.example", true, false),
        ];
        let mut relay = OutputRelay::new(&chain(pii(16, false)), "a").unwrap();
        run(&mut relay, &big[..1]).await;
        let step = relay.offer(big[1].clone(), false, false).await;
        let error = step.refusal.expect("fails closed").error;
        assert!(matches!(
            error,
            ProxyError::ContentFiltered { unavailable: Some(tag), .. }
                if tag == crate::error::TAG_OUTPUT_BUFFER_EXCEEDED
        ));

        let mut relay = OutputRelay::new(&chain(pii(16, true)), "a").unwrap();
        let out = run(&mut relay, &big).await;
        assert_eq!(out[1], big, "fails open");
    }

    /// An agent that streamed an artifact in small pieces hands back all of
    /// them in the finished task.
    #[tokio::test]
    async fn a_unary_answer_is_masked_wherever_a_text_is_repeated() {
        let mut response = json!({"result": {
            "status": {"state": "completed", "message": {"parts": [{"text": "mail a@corp.example"}]}},
            "artifacts": [{"parts": [
                {"text": "b@co"}, {"text": "rp.example"},
                {"data": {"to": "c@corp.example"}},
                {"file": {"uri": "mailto:kept@corp.example"}},
            ]}],
            "history": [
                {"role": "agent", "parts": [{"text": "d@corp.example"}]},
                {"role": "user", "parts": [{"text": "mine@corp.example"}]},
            ],
        }});
        let mut found = Findings::default();
        screen_response(&windowed(), &mut response, "a", &mut found)
            .await
            .unwrap();
        let sent = response.to_string();
        for gone in ["a@corp", "b@co", "\"rp.example", "c@corp", "d@corp"] {
            assert!(!sent.contains(gone), "{gone} in {sent}");
        }
        assert!(sent.contains("kept@corp.example") && sent.contains("mine@corp.example"));
        assert_eq!(found.redactions.get("email"), Some(&4));
    }

    #[tokio::test]
    async fn a_request_masks_its_texts_and_data_in_place() {
        let mut request = json!({"id": 1, "params": {"message": {"parts": [
            {"kind": "text", "text": "a@corp.example"},
            {"kind": "data", "data": {"to": ["b@corp.example", 7]}},
            {"kind": "file", "file": {"bytes": "kept@corp.example"}},
        ]}}});
        let mut found = Findings::default();
        screen_request(&windowed(), &mut request, "a", &mut found)
            .await
            .unwrap();
        let sent = request.to_string();
        assert_eq!(sent.matches("@corp.example").count(), 1, "{sent}");
        assert!(sent.contains("kept@corp.example"));

        // A parameter name cannot be masked, so a match on one goes out.
        let mut request = json!({"params": {"message": {"parts": [
            {"data": {"a@corp.example": 1}},
        ]}}});
        let mut found = Findings::default();
        screen_request(&windowed(), &mut request, "a", &mut found)
            .await
            .unwrap();
        assert!(request.to_string().contains("a@corp.example"));
        assert!(found.redactions.is_empty());
    }
}
