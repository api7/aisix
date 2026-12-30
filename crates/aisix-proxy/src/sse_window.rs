//! Window-by-window release of a relay that forwards an upstream's own SSE
//! frames: the native `/v1/messages` passthrough, the `/v1/responses`
//! verbatim relay and the streamed audio transcription. [`FrameWindow`]
//! holds the frames whole and drives [`WindowHold`] over the text the relay's
//! [`Classify`] finds in them, so these relays release, mask, refuse and pass
//! reasoning the same way.
//!
//! A frame goes out byte for byte unless a mask changes its text: a release
//! ends on a frame boundary (never splitting a frame), and a masked value is
//! spliced into the frame(s) that carried it, every other byte kept. A frame
//! that repeats a channel's whole text (`response.output_text.done`,
//! `response.completed`, `transcript.text.done`) reads, once a mask changed
//! that channel, as the client received it.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use aisix_core::models::GuardrailMonitorHit;
use aisix_gateway::ChatResponse;
use aisix_guardrails::{Guardrail, GuardrailVerdict, ScanSegment, SegmentRole, StreamOutputPolicy};

use crate::held_content::HeldBuffer;
use crate::json_splice::PathSeg;
use crate::redact::RedactionCounts;
use crate::stream_window::{Released, WindowHold};

/// Text a guardrail reads, assembled from pieces in arrival order. A piece
/// of the same text as the one before it (the same `key`) joins it as sent,
/// so a value split across frames is read whole; any other piece starts a
/// new line, so a match never spans two distinct texts and `\b` holds at
/// their edges. A piece with no key is a text of its own.
///
/// A tool call's JSON-encoded arguments ([`Self::push_arguments`]) join per
/// call wherever their pieces arrive, and are read by
/// `aisix_gateway::tool_calls::arguments_scan_text` once whole. A window
/// scan ([`Self::window_scan`]) reads a streamed call only once its
/// arguments parse; at the end of the response ([`Self::text`]) every call
/// is complete, and arguments that still do not parse are read as sent.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct ScanText {
    text: String,
    /// Where each piece of `text` starts that does not continue the one
    /// before it, with its key.
    runs: Vec<(Option<String>, usize)>,
    /// Tool names: judged, never rewritten.
    names: Vec<String>,
    arguments: Vec<(Option<String>, StreamedArguments)>,
    /// Bytes pushed, as received.
    len: usize,
}

impl ScanText {
    pub(crate) fn push(&mut self, key: Option<&str>, piece: &str) {
        if piece.is_empty() {
            return;
        }
        self.len += piece.len();
        let last = self.runs.last().map(|(k, _)| k.as_deref());
        if key.is_none() || last != Some(key) {
            if !self.text.is_empty() {
                self.text.push('\n');
            }
            self.runs.push((key.map(str::to_owned), self.text.len()));
        }
        self.text.push_str(piece);
    }

    /// [`Self::push`] the name of the call `key`; one that repeats what it was
    /// named is no more of the name: some upstreams name the call in every
    /// delta.
    pub(crate) fn push_call_name(&mut self, key: &str, name: &str) {
        let run = self
            .runs
            .iter()
            .rposition(|(k, _)| k.as_deref() == Some(key));
        let named = run.map(|at| {
            let end = self.runs.get(at + 1).map_or(self.text.len(), |r| r.1 - 1);
            &self.text[self.runs[at].1..end]
        });
        if named != Some(name) {
            self.push(Some(key), name);
        }
    }

    /// A tool call's name, whole.
    pub(crate) fn push_name(&mut self, name: &str) {
        if !name.is_empty() {
            self.len += name.len();
            self.names.push(name.to_owned());
        }
    }

    /// A piece of the JSON-encoded arguments of call `key`; with no key, a
    /// call's arguments whole.
    pub(crate) fn push_arguments(&mut self, key: Option<&str>, piece: &str) {
        if piece.is_empty() {
            return;
        }
        self.len += piece.len();
        if let Some(key) = key {
            if let Some((_, args)) = self
                .arguments
                .iter_mut()
                .rev()
                .find(|(k, _)| k.as_deref() == Some(key))
            {
                args.push(piece);
                return;
            }
        }
        let mut args = StreamedArguments::default();
        args.push(piece);
        self.arguments.push((key.map(str::to_owned), args));
    }

    /// The text of the pieces [`Self::push`] took, for a text that holds no
    /// call arguments (a capture of what the client receives).
    pub(crate) fn plain(&self) -> &str {
        &self.text
    }

    /// The text to scan once the response has ended: every call's
    /// arguments are complete.
    pub(crate) fn text(&self) -> Cow<'_, str> {
        if self.arguments.is_empty() && self.names.is_empty() {
            return Cow::Borrowed(&self.text);
        }
        Cow::Owned(self.scan(false).0)
    }

    /// Offer the response's text, tool names and each call's arguments to
    /// `chain`: for a check of a response already sent whose frames were not
    /// kept.
    pub(crate) fn offer(&self, chain: &dyn aisix_guardrails::Guardrail) {
        for text in self.channel_texts() {
            let _ = chain.redact_output_text(&text);
        }
        for name in &self.names {
            crate::redact::offer_unrewritable(
                chain,
                crate::redact::Direction::Output,
                name,
                aisix_guardrails::SegmentRole::Unwritable,
            );
        }
        for (_, args) in &self.arguments {
            crate::redact::redact_json_encoded(
                chain,
                crate::redact::Direction::Output,
                &mut args.raw().to_owned(),
                &mut crate::redact::RedactionCounts::new(),
            );
        }
    }

    /// Each run of `text` with its key, in order.
    fn runs(&self) -> impl Iterator<Item = (Option<&str>, &str)> {
        self.runs.iter().enumerate().map(|(i, (key, start))| {
            // Less the line break before the next run.
            let end = self
                .runs
                .get(i + 1)
                .map_or(self.text.len(), |(_, next)| next - 1);
            (key.as_deref(), &self.text[*start..end])
        })
    }

    /// Each key's text, joined; a text pushed with no key on its own.
    fn channel_texts(&self) -> Vec<String> {
        let mut texts: Vec<(Option<&str>, String)> = Vec::new();
        for (key, run) in self.runs() {
            match texts.iter_mut().find(|(k, _)| key.is_some() && *k == key) {
                Some((_, text)) => text.push_str(run),
                None => texts.push((key, run.to_owned())),
            }
        }
        texts.into_iter().map(|(_, text)| text).collect()
    }

    /// The text a window scan reads while the response streams, and the
    /// bytes received ([`Self::len`]) it covers. A call whose arguments are
    /// still streaming (they do not parse yet) adds nothing, and its bytes
    /// are not covered, so the events carrying them stay held until a scan
    /// reads them whole. Arguments pushed whole (with no key) are complete.
    pub(crate) fn window_scan(&self) -> (String, usize) {
        self.scan(true)
    }

    /// Each call whose arguments are still streaming, with the bytes of
    /// them received: what [`Self::window_scan`] does not read.
    pub(crate) fn streaming_arguments(&self) -> impl Iterator<Item = (&str, usize)> {
        self.arguments.iter().filter_map(|(key, args)| {
            let key = key.as_deref()?;
            (!args.complete()).then_some((key, args.raw().len()))
        })
    }

    fn scan(&self, window: bool) -> (String, usize) {
        let mut out = self.text.clone();
        for name in &self.names {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(name);
        }
        let mut covered = self.len;
        for (i, (key, args)) in self.arguments.iter().enumerate() {
            let raw = args.raw();
            if window && key.is_some() && !args.complete() {
                covered -= raw.len();
                continue;
            }
            let text = aisix_gateway::tool_calls::arguments_scan_text(raw);
            // The same arguments read twice (a carrier's two branches)
            // add nothing to the scan.
            let cut = aisix_gateway::tool_calls::cut_arguments_scan_text(raw);
            if text.is_empty()
                || self.arguments[..i]
                    .iter()
                    .any(|(_, earlier)| earlier.raw() == raw)
            {
                continue;
            }
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&text);
            if !cut.is_empty() {
                out.push('\n');
                out.push_str(&cut);
            }
        }
        (out, covered)
    }

    /// Bytes of the arguments pushed under `key` so far.
    pub(crate) fn arguments_len(&self, key: &str) -> usize {
        self.arguments
            .iter()
            .rev()
            .find(|(k, _)| k.as_deref() == Some(key))
            .map_or(0, |(_, args)| args.raw().len())
    }

    /// Whether the arguments pushed under `key` so far repeat exactly
    /// another part whose key starts with `call`, the same call's: a
    /// duplicate branch, or a final snapshot of arguments its deltas
    /// already carried.
    pub(crate) fn repeats_arguments(&self, key: &str, call: &str) -> bool {
        let Some(i) = self
            .arguments
            .iter()
            .rposition(|(k, _)| k.as_deref() == Some(key))
        else {
            return false;
        };
        let raw = self.arguments[i].1.raw();
        self.arguments.iter().enumerate().any(|(j, (k, other))| {
            j != i && other.raw() == raw && k.as_deref().is_some_and(|k| k.starts_with(call))
        })
    }

    /// Whether a piece pushed so far, or a call's or channel's pieces
    /// joined, is exactly the text of `piece`.
    pub(crate) fn carries(&self, piece: &ToolPiece) -> bool {
        if piece.arguments {
            return self.arguments.iter().any(|(_, a)| a.raw() == piece.text);
        }
        // What of the text each channel's runs have matched so far; `None`
        // once one did not.
        let mut left: BTreeMap<&str, Option<&str>> = BTreeMap::new();
        for (key, run) in self.runs() {
            match key {
                Some(key) => {
                    let left = left.entry(key).or_insert(Some(&piece.text));
                    *left = left.and_then(|text| text.strip_prefix(run));
                }
                None if run == piece.text => return true,
                None => {}
            }
        }
        left.values().any(|left| *left == Some(""))
    }

    /// Bytes pushed, as received: what a cap counts, and grows with every
    /// piece.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Whether a streamed call's JSON-encoded arguments are whole: a call's
/// arguments are one JSON object, which parses only once it is closed.
pub(crate) fn arguments_complete(raw: &str) -> bool {
    serde_json::from_str::<serde::de::IgnoredAny>(raw).is_ok()
}

/// A streamed call's JSON-encoded arguments as received, and whether they
/// are whole ([`arguments_complete`]). Tracked piece by piece so that a
/// long call streamed in small deltas is not reparsed on every one: a value
/// still open (inside a string, object or array) cannot parse, a closed
/// one is parsed once as it closes, and anything but whitespace after it
/// can never parse. A bare literal (a number, `true`, ...) has no close to
/// wait for, so it is reparsed on every piece up to
/// [`BARE_LITERAL_MAX`] bytes; past that it counts as never whole, and the
/// events carrying it wait for the end of the response or the cap.
const BARE_LITERAL_MAX: usize = 64;

#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct StreamedArguments {
    raw: String,
    depth: usize,
    in_string: bool,
    escape: bool,
    /// A top-level value has begun: `Some(true)` an object, array or
    /// string, whose close is seen; `Some(false)` a bare literal.
    started: Option<bool>,
    closed: bool,
    broken: bool,
    complete: bool,
}

impl StreamedArguments {
    pub(crate) fn push(&mut self, piece: &str) {
        self.raw.push_str(piece);
        if self.broken {
            return;
        }
        let mut closes = false;
        for b in piece.bytes() {
            if self.in_string {
                if self.escape {
                    self.escape = false;
                } else if b == b'\\' {
                    self.escape = true;
                } else if b == b'"' {
                    self.in_string = false;
                    if self.depth == 0 {
                        self.closed = true;
                        closes = true;
                    }
                }
                continue;
            }
            if matches!(b, b' ' | b'\n' | b'\t' | b'\r') {
                continue;
            }
            if self.closed {
                self.broken = true;
                self.complete = false;
                return;
            }
            match b {
                b'"' => {
                    self.in_string = true;
                    self.started.get_or_insert(true);
                }
                b'{' | b'[' => {
                    self.depth += 1;
                    self.started.get_or_insert(true);
                }
                b'}' | b']' => {
                    if self.depth == 0 {
                        self.broken = true;
                        self.complete = false;
                        return;
                    }
                    self.depth -= 1;
                    if self.depth == 0 {
                        self.closed = true;
                        closes = true;
                    }
                }
                _ => {
                    self.started.get_or_insert(false);
                }
            }
        }
        if self.started == Some(false) && self.raw.len() > BARE_LITERAL_MAX {
            self.broken = true;
            self.complete = false;
        } else if closes || self.started == Some(false) {
            self.complete = arguments_complete(&self.raw);
            if closes && !self.complete {
                self.broken = true;
            }
        }
    }

    pub(crate) fn raw(&self) -> &str {
        &self.raw
    }

    pub(crate) fn complete(&self) -> bool {
        self.complete
    }
}

/// A piece of tool-call text a frame carries: part of call `call`'s text,
/// joined with that call's previous piece, or with no `call` a text of its
/// own; `arguments` when it is a piece of the call's JSON-encoded arguments
/// (see [`ScanText`]).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToolPiece {
    pub(crate) call: Option<String>,
    pub(crate) text: String,
    pub(crate) arguments: bool,
    /// What enforcement can do with it; the values inside `arguments` have
    /// their own.
    pub(crate) role: SegmentRole,
}

impl ToolPiece {
    pub(crate) fn of(call: impl Into<Option<String>>, text: String) -> Self {
        Self {
            call: call.into(),
            text,
            arguments: false,
            role: SegmentRole::Rewritable,
        }
    }

    /// A tool's name.
    pub(crate) fn name(call: impl Into<Option<String>>, text: String) -> Self {
        Self {
            role: SegmentRole::Unwritable,
            ..Self::of(call, text)
        }
    }

    /// A parameter name or number carried apart from the arguments.
    pub(crate) fn label(text: String) -> Self {
        Self {
            role: SegmentRole::Unwritable,
            ..Self::of(None, text)
        }
    }

    pub(crate) fn arguments(call: impl Into<Option<String>>, text: String) -> Self {
        Self {
            call: call.into(),
            text,
            arguments: true,
            role: SegmentRole::Rewritable,
        }
    }

    pub(crate) fn push_to(&self, text: &mut ScanText) {
        if self.arguments {
            text.push_arguments(self.call.as_deref(), &self.text);
        } else {
            text.push(self.call.as_deref(), &self.text);
        }
    }
}

/// The texts of `pieces` as the end-of-stream segment pass reads them: a
/// call's pieces joined, each text in its role.
fn call_segments<'a>(pieces: impl Iterator<Item = &'a ToolPiece>) -> Vec<ScanSegment> {
    let mut whole: Vec<ToolPiece> = Vec::new();
    for piece in pieces {
        let same = |w: &&mut ToolPiece| w.call == piece.call && w.arguments == piece.arguments;
        match whole.iter_mut().find(same).filter(|w| w.call.is_some()) {
            Some(w) => w.text.push_str(&piece.text),
            None => whole.push(piece.clone()),
        }
    }
    let out = crate::redact::Direction::Output;
    crate::redact::collect_segments(|g| {
        for mut w in whole {
            if w.arguments {
                let mut counts = RedactionCounts::new();
                crate::redact::redact_json_encoded(g, out, &mut w.text, &mut counts);
            } else if w.role == SegmentRole::Rewritable {
                let _ = g.redact_output_text(&w.text);
            } else {
                crate::redact::offer_unrewritable(g, out, &w.text, w.role);
            }
        }
    })
}

/// One text a frame carries: on channel `key`, at the string `path` selects
/// in the payload.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TextSlot {
    pub(crate) key: String,
    pub(crate) text: String,
    pub(crate) path: Vec<PathSeg>,
    /// What describes this text's tokens, dropped once a mask rewrites it.
    pub(crate) logprobs: Logprobs,
    /// The part of channel `key`'s text this slot belongs to, which a
    /// [`FrameClass::Repeat`] frame may repeat whole.
    pub(crate) part: Option<String>,
}

/// Where a frame carries the log probabilities of a text.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Logprobs {
    /// A `logprobs` array beside the text, which goes out empty.
    Beside,
    /// Members `keys` of the object at `at`, which go out removed.
    Members {
        at: Vec<PathSeg>,
        keys: &'static [&'static str],
    },
}

/// What a frame carries, as the relay's [`Classify`] reads it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FrameClass {
    /// Text, possibly on several channels, the text of a tool call the
    /// same frame carries, if any, and the bytes of reasoning it carries.
    /// `echo`: an aggregate frame (a [`Self::Repeat`] with text of its
    /// own), whose other texts repeat what the stream carried and go out as
    /// the client received them.
    Text {
        slots: Vec<TextSlot>,
        tool: Vec<ToolPiece>,
        reasoning: usize,
        echo: bool,
    },
    /// Reasoning (thinking) of this many bytes, which no output guardrail
    /// reads: it waits for nothing but what is held ahead of it, and counts
    /// toward the cap while held.
    Reasoning(usize),
    /// Tool-call text, scanned whole with every window; the frame goes out
    /// once every member has scanned it, or at the end of the response when
    /// the window holds its tail.
    Tool(Vec<ToolPiece>),
    /// A frame repeating whole the part `of.1` of channel `of.0` (a diarized
    /// transcript's segment repeats the deltas tagged with its id), or, with
    /// no `of`, the whole text of a channel per slot (`transcript.text.done`,
    /// a Responses `response.output_text.done` or `response.completed`).
    /// `tool` is the whole text of tool calls the frame carries, each read
    /// the same way against the tool-call text the stream carried.
    /// A slot whose text was that text (exactly, or with surrounding
    /// whitespace the repeat trims) is a repeat: it goes out in order,
    /// rewritten to what the client received. Any other slot is text of its
    /// own, held and scanned on its key, so a repeat that does not match
    /// never goes out unread.
    Repeat {
        of: Option<(String, String)>,
        slots: Vec<TextSlot>,
        tool: Vec<ToolPiece>,
    },
    /// Anything else: no text, goes out in order.
    Other,
}

/// The text channel that frame `v` ends, as the protocol's [`Classify`] keys
/// it: an Anthropic content block, or a part of a Responses message.
fn ended_channel(v: &serde_json::Value) -> Option<String> {
    let ty = v.get("type")?.as_str()?;
    if ty == "content_block_stop" {
        return Some(crate::messages::block_channel(v));
    }
    let part = ty
        .strip_suffix(".done")
        .filter(|t| matches!(*t, "response.output_text" | "response.refusal"))?;
    Some(crate::responses::text_channel(&format!("{part}.delta"), v))
}

impl FrameClass {
    /// A frame carrying one text, on channel `key` at `path`, with its
    /// `logprobs` beside it.
    pub(crate) fn text(key: String, text: String, path: &[&str]) -> Self {
        Self::Text {
            slots: vec![TextSlot {
                key,
                text,
                path: path_of(path),
                logprobs: Logprobs::Beside,
                part: None,
            }],
            tool: Vec::new(),
            reasoning: 0,
            echo: false,
        }
    }

    /// A frame repeating whole part `of.1` of channel `of.0` with `text`
    /// at `path`, scanned on channel `key` when it is not that repeat.
    pub(crate) fn repeat(of: (String, String), key: String, text: String, path: &[&str]) -> Self {
        Self::Repeat {
            of: Some(of),
            slots: vec![TextSlot {
                key,
                text,
                path: path_of(path),
                logprobs: Logprobs::Beside,
                part: None,
            }],
            tool: Vec::new(),
        }
    }

    /// A frame repeating whole the text of a channel with `text` at `path`,
    /// scanned on channel `key` when it is not that repeat.
    pub(crate) fn summary(key: String, text: String, path: &[&str]) -> Self {
        Self::summaries(vec![(key, text, path_of(path))])
    }

    /// A frame repeating whole texts of channels: each `(key, text, path)`
    /// is scanned on channel `key` when it is not such a repeat.
    pub(crate) fn summaries(slots: Vec<(String, String, Vec<PathSeg>)>) -> Self {
        Self::summaries_and_calls(slots, Vec::new())
    }

    /// [`Self::summaries`] of a frame that also carries `tool`, the whole
    /// text of tool calls, each scanned when the stream has not carried it.
    pub(crate) fn summaries_and_calls(
        slots: Vec<(String, String, Vec<PathSeg>)>,
        tool: Vec<ToolPiece>,
    ) -> Self {
        Self::Repeat {
            of: None,
            tool,
            slots: slots
                .into_iter()
                .map(|(key, text, path)| TextSlot {
                    key,
                    text,
                    path,
                    logprobs: Logprobs::Beside,
                    part: None,
                })
                .collect(),
        }
    }

    /// [`Self::text`], the text belonging to part `part` of the channel.
    pub(crate) fn in_part(mut self, part: Option<String>) -> Self {
        if let Self::Text { slots, .. } = &mut self {
            for s in slots {
                s.part.clone_from(&part);
            }
        }
        self
    }

    /// A [`Self::Repeat`] read without the parts the relay has seen: its
    /// text is scanned as its own.
    fn unresolved(self) -> Self {
        match self {
            Self::Repeat { slots, tool, .. } => Self::Text {
                slots,
                tool,
                reasoning: 0,
                echo: false,
            },
            class => class,
        }
    }

    fn slots(&self) -> &[TextSlot] {
        match self {
            Self::Text { slots, .. } => slots,
            _ => &[],
        }
    }

    /// The reasoning bytes the frame carries.
    fn reasoning(&self) -> usize {
        match self {
            Self::Reasoning(n) | Self::Text { reasoning: n, .. } => *n,
            _ => 0,
        }
    }

    /// Whether the frame repeats texts the stream carried, rewritten to
    /// what the client received when it goes out.
    fn echoes(&self) -> bool {
        matches!(self, Self::Other | Self::Text { echo: true, .. })
    }

    fn tool(&self) -> &[ToolPiece] {
        match self {
            Self::Tool(t) | Self::Text { tool: t, .. } => t,
            _ => &[],
        }
    }
}

/// Count what `held` carries of each call's arguments into `calls`.
fn hold_calls(calls: &mut BTreeMap<String, (usize, usize)>, held: &Held) {
    for t in held.class.tool() {
        if let (true, Some(call)) = (t.arguments, t.call.as_deref()) {
            let c = calls.entry(call.to_owned()).or_default();
            c.0 += t.text.len();
            c.1 += held.raw.len();
        }
    }
}

/// A frame whose payload is not one JSON document: nothing can mask it, so
/// it never goes out, but its text is scanned with every window.
fn unscannable(raw: &[u8]) -> Option<String> {
    let payload = crate::redact::frame_payload(raw)?;
    let p = payload.trim();
    (!p.is_empty() && p != "[DONE]" && serde_json::from_str::<serde_json::Value>(p).is_err())
        .then(|| p.to_owned())
}

/// Reads a frame's parsed payload.
pub(crate) type Classify = fn(&serde_json::Value) -> FrameClass;

/// The chain's local mask of a whole text, `None` when nothing matched.
pub(crate) type Mask<'a> = &'a dyn Fn(&str) -> Option<String>;

struct Held {
    raw: Vec<u8>,
    class: FrameClass,
}

impl Held {
    /// The generated content this frame holds, as `max_buffer_bytes` counts it.
    fn content_len(&self) -> usize {
        self.slots().iter().map(|s| s.text.len()).sum::<usize>()
            + self
                .class
                .tool()
                .iter()
                .map(|t| t.text.len())
                .sum::<usize>()
            + self.class.reasoning()
    }

    fn slots(&self) -> &[TextSlot] {
        self.class.slots()
    }

    /// Each text slot on channel `key` of `frames`, as (frame, slot).
    fn sites(frames: &[Held], key: &str) -> Vec<(usize, usize)> {
        let mut at = Vec::new();
        for (i, h) in frames.iter().enumerate() {
            for (j, slot) in h.slots().iter().enumerate() {
                if slot.key == key {
                    at.push((i, j));
                }
            }
        }
        at
    }

    /// The channels of `frames`, in the order they first appear.
    fn keys(frames: &[Held]) -> Vec<String> {
        let mut keys: Vec<String> = Vec::new();
        for slot in frames.iter().flat_map(Held::slots) {
            if !keys.contains(&slot.key) {
                keys.push(slot.key.clone());
            }
        }
        keys
    }
}

/// Spread `masked`, the rewrite of channel `key`'s text over `frames`, back
/// over the slots that carried it. Whether that changed any.
fn place(frames: &mut [Held], key: &str, masked: &str) -> bool {
    let at = Held::sites(frames, key);
    let texts: Vec<&str> = at
        .iter()
        .map(|&(i, j)| frames[i].slots()[j].text.as_str())
        .collect();
    if texts.concat() == masked {
        return false;
    }
    let parts = distribute(&texts, masked);
    for ((i, j), part) in at.into_iter().zip(parts) {
        set_text(&mut frames[i], j, part);
    }
    true
}

/// A channel's text as the upstream sent it and as the client received it.
#[derive(Default)]
struct Sent {
    upstream: String,
    client: String,
    /// How much of `upstream` has gone out, as `client`: the rest is held.
    released: usize,
}

/// The text of a stream's channels and their parts, as the upstream sent
/// it and as the client received it, and how each repeat of one was read.
#[derive(Default)]
struct Seen {
    sent: BTreeMap<String, Sent>,
    /// Each part of a channel, as [`Self::sent`] is each channel.
    parts: BTreeMap<(String, String), Sent>,
    /// How each slot of a [`FrameClass::Repeat`] frame was read (a repeat
    /// or text of its own), by the frame's bytes: decided when the relay is
    /// handed the frame, so every later reading of it agrees.
    repeats: BTreeMap<u64, Read>,
}

/// How a [`FrameClass::Repeat`] frame was read: whether each slot repeats
/// text the stream carried, and whether a slot that does not is a text
/// apart from the frame's other such slots ([`Seen::read_repeat`]).
#[derive(Clone, Default)]
struct Read {
    repeats: Vec<bool>,
    /// The same of each tool-call text.
    calls: Vec<bool>,
    apart: bool,
}

/// The key [`Seen::repeats`] files a frame under.
fn frame_key(raw: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    raw.hash(&mut h);
    h.finish()
}

impl Seen {
    /// Read a [`FrameClass::Repeat`] frame (`raw`) against the text seen so
    /// far: as already decided for it, else each slot by whether its part
    /// (or, for a whole text, any channel) carried its text. The slots that
    /// are not repeats are text of their own. When the channel a repeat of
    /// a part names carried text, such a slot is a text apart, on a channel
    /// of its own keyed by the part: a diarized segment its deltas did not
    /// carry is read on its own, not run into the next such segment. With no
    /// text on that channel (segments streamed alone) they are the text.
    /// `calls` is the tool-call text the stream carried.
    fn resolve(&self, raw: &[u8], class: FrameClass, calls: &ScanText) -> FrameClass {
        self.read_repeat(raw, class, calls).0
    }

    fn read_repeat(&self, raw: &[u8], class: FrameClass, calls: &ScanText) -> (FrameClass, Read) {
        let FrameClass::Repeat { of, slots, tool } = class else {
            return (class, Read::default());
        };
        let read = self
            .repeats
            .get(&frame_key(raw))
            .filter(|r| r.repeats.len() == slots.len() && r.calls.len() == tool.len())
            .cloned()
            .unwrap_or_else(|| Read {
                repeats: slots
                    .iter()
                    .map(|slot| {
                        let carried =
                            |p: &Sent| p.upstream == slot.text || p.upstream.trim() == slot.text;
                        slot.text.is_empty()
                            || match &of {
                                Some(of) => self.parts.get(of).is_some_and(carried),
                                None => self.sent.values().any(carried),
                            }
                    })
                    .collect(),
                calls: tool.iter().map(|piece| calls.carries(piece)).collect(),
                apart: of
                    .as_ref()
                    .and_then(|(channel, _)| self.sent.get(channel))
                    .is_some_and(|sent| !sent.upstream.is_empty()),
            });
        let own: Vec<TextSlot> = slots
            .into_iter()
            .zip(&read.repeats)
            .filter(|(_, repeats)| !**repeats)
            .map(|(mut slot, _)| {
                if let (true, Some((_, part))) = (read.apart, &of) {
                    slot.key = format!("{}/{part}", slot.key);
                }
                slot
            })
            .collect();
        let tool: Vec<ToolPiece> = tool
            .into_iter()
            .zip(&read.calls)
            .filter(|(_, repeats)| !**repeats)
            .map(|(piece, _)| piece)
            .collect();
        let class = if own.is_empty() && tool.is_empty() {
            FrameClass::Other
        } else {
            FrameClass::Text {
                slots: own,
                tool,
                reasoning: 0,
                echo: true,
            }
        };
        (class, read)
    }

    /// Read frame `to`, a rewrite of frame `from`, as `from` was read.
    fn carry_repeat(&mut self, from: &[u8], to: &[u8]) {
        if let Some(read) = self.repeats.get(&frame_key(from)).cloned() {
            self.repeats.entry(frame_key(to)).or_insert(read);
        }
    }

    /// `classify` of a frame (`raw`) the relay is handed, recording how a
    /// repeat was read so every later reading agrees.
    fn classify_new(
        &mut self,
        classify: Classify,
        raw: &[u8],
        parsed: Option<&serde_json::Value>,
        calls: &ScanText,
    ) -> FrameClass {
        let class = parsed.map_or(FrameClass::Other, classify);
        if matches!(class, FrameClass::Repeat { .. }) {
            let (class, read) = self.read_repeat(raw, class, calls);
            self.repeats.entry(frame_key(raw)).or_insert(read);
            return class;
        }
        class
    }

    /// Record `slot`'s text as the upstream sent it.
    fn note_upstream(&mut self, slot: &TextSlot) {
        self.sent
            .entry(slot.key.clone())
            .or_default()
            .upstream
            .push_str(&slot.text);
        if let Some(part) = &slot.part {
            self.parts
                .entry((slot.key.clone(), part.clone()))
                .or_default()
                .upstream
                .push_str(&slot.text);
        }
    }

    /// Record `slot`'s text as the client received it, in place of
    /// `upstream_len` bytes of the upstream's.
    fn note_client(&mut self, slot: &TextSlot, upstream_len: usize) {
        let note = |sent: &mut Sent| {
            sent.client.push_str(&slot.text);
            sent.released += upstream_len;
        };
        note(self.sent.entry(slot.key.clone()).or_default());
        if let Some(part) = &slot.part {
            note(
                self.parts
                    .entry((slot.key.clone(), part.clone()))
                    .or_default(),
            );
        }
    }

    /// The stream is over and everything held went out.
    fn note_all_released(&mut self) {
        for s in self.sent.values_mut().chain(self.parts.values_mut()) {
            s.released = s.upstream.len();
        }
    }

    /// Each channel and part a mask changed in what went out: its upstream
    /// text (and that text as `mask` rewrites it, when given) → the text the
    /// client received. Text still held is not a change.
    fn changed(&self, mask: Option<Mask<'_>>) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        let changed: Vec<(&str, &str)> = self
            .sent
            .values()
            .chain(self.parts.values())
            .filter_map(|s| Some((s.upstream.get(..s.released)?, s.client.as_str())))
            .filter(|(upstream, client)| !upstream.is_empty() && upstream != client)
            .collect();
        for (upstream, client) in &changed {
            if let Some(m) = mask.and_then(|mask| mask(upstream)) {
                out.insert(m, (*client).to_owned());
            }
            out.insert((*upstream).to_owned(), (*client).to_owned());
        }
        // A repeat may trim its surrounding whitespace.
        for (upstream, client) in changed {
            if !upstream.trim().is_empty() {
                out.entry(upstream.trim().to_owned())
                    .or_insert_with(|| client.trim().to_owned());
            }
        }
        out
    }
}

/// What [`FrameWindow::offer`] decided for the frame it was handed.
enum FrameStep {
    /// These frames go out now, in order (possibly none).
    Send(Vec<u8>),
    /// A window was refused: end the stream with the wire's refusal frame.
    Blocked {
        reason: String,
        guardrail_name: Option<String>,
        unavailable: Option<String>,
    },
    /// The held content outgrew the policy's `max_buffer_bytes`.
    OverCap {
        max_buffer_bytes: usize,
        fail_open: bool,
    },
}

/// How [`FrameWindow::offer_all`] ended a stream.
pub(crate) enum FrameEnd {
    Blocked {
        reason: String,
        guardrail_name: Option<String>,
        unavailable: Option<String>,
    },
    OverCap {
        max_buffer_bytes: usize,
        fail_open: bool,
        rest: Vec<u8>,
    },
}

/// The frames a relay holds under a [`StreamOutputPolicy::Window`] chain.
pub(crate) struct FrameWindow {
    hold: WindowHold<String>,
    chain: Arc<dyn Guardrail>,
    hold_tools: bool,
    cap: Option<(usize, bool)>,
    classify: Classify,
    pending: Vec<Held>,
    held: HeldBuffer,
    /// `pending`'s share of the process-wide hold-back gauge.
    gauge: crate::held_content::HeldBytes,
    tool_text: ScanText,
    tool_text_cap: Option<(usize, bool)>,
    /// What the held frames carry of each call's arguments: the argument
    /// bytes and the raw bytes of the frames carrying them.
    held_calls: BTreeMap<String, (usize, usize)>,
    /// The scan at the tool-call text's fail-open cut has run.
    cut_read: bool,
    /// Held frames whose tool calls an observing member still reads once
    /// `cut_read`: those of the cut. Later ones go out unread.
    cut_pending: usize,
    seen: Seen,
    /// The channels a mask rewrote text of.
    rewritten: std::collections::BTreeSet<String>,
    /// Masks applied by releases, not yet taken by the relay.
    counts: RedactionCounts,
    /// Text of the frames that went out, not yet taken by the relay.
    wire_text: String,
}

impl FrameWindow {
    /// `None` unless `policy` — `chain`'s — is a window.
    pub(crate) fn new(
        chain: &Arc<dyn Guardrail>,
        policy: &StreamOutputPolicy,
        classify: Classify,
    ) -> Option<Self> {
        let hold = WindowHold::new(chain, policy)?;
        Some(Self {
            hold_tools: hold.holds_tail(),
            hold,
            chain: Arc::clone(chain),
            cap: policy.hold_cap(),
            classify,
            pending: Vec::new(),
            held: HeldBuffer::default(),
            gauge: crate::held_content::HeldBytes::default(),
            tool_text: ScanText::default(),
            tool_text_cap: policy.hold_cap(),
            held_calls: BTreeMap::new(),
            cut_read: false,
            cut_pending: 0,
            seen: Seen::default(),
            rewritten: Default::default(),
            counts: RedactionCounts::new(),
            wire_text: String::new(),
        })
    }

    /// Masks applied to what went out since the last call.
    pub(crate) fn take_counts(&mut self) -> RedactionCounts {
        std::mem::take(&mut self.counts)
    }

    /// Whether a mask rewrote text of channel `key` in a frame that went out
    /// or in one still held.
    pub(crate) fn rewrote(&self, key: &str) -> bool {
        self.rewritten.contains(key)
    }

    /// The text of the frames that went out since the last call, for the
    /// content capture.
    pub(crate) fn take_wire_text(&mut self) -> String {
        std::mem::take(&mut self.wire_text)
    }

    /// Classify one complete frame (`raw`, with its terminator).
    pub(crate) fn classify(&self, raw: &[u8]) -> FrameClass {
        parse_frame(raw).map_or(FrameClass::Other, |v| {
            self.seen.resolve(raw, (self.classify)(&v), &self.tool_text)
        })
    }

    /// [`Seen::classify_new`] of a frame the relay is handed.
    fn classify_new(&mut self, raw: &[u8], parsed: Option<&serde_json::Value>) -> FrameClass {
        self.seen
            .classify_new(self.classify, raw, parsed, &self.tool_text)
    }

    fn note_upstream(&mut self, slot: &TextSlot) {
        self.seen.note_upstream(slot);
    }

    /// Collect tool-call text for the window and end-of-stream scans, within
    /// the cap. Past a fail-closed cap the stream is refused; past a fail-open
    /// one collecting stops, the text already collected is still scanned,
    /// and the skipped scan is recorded.
    fn push_tool_text(&mut self, piece: &ToolPiece, bypass: &mut String) -> Option<FrameStep> {
        let (max_buffer_bytes, fail_open) = self.tool_text_cap?;
        if self.tool_text.len() + piece.text.len() <= max_buffer_bytes {
            piece.push_to(&mut self.tool_text);
            return None;
        }
        if !fail_open {
            return Some(FrameStep::OverCap {
                max_buffer_bytes,
                fail_open,
            });
        }
        self.cut_tool_text(bypass);
        None
    }

    /// Past a fail-open cap: stop collecting tool-call text, so what is not
    /// collected yet goes out unscanned, on the record.
    fn cut_tool_text(&mut self, bypass: &mut String) {
        self.tool_text_cap = None;
        crate::guardrail_stream::release_output_buffer_unscanned(self.chain.as_ref());
        if bypass.is_empty() {
            *bypass = crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned();
        }
    }

    /// Name the response's own id when the frames offered carry another, one
    /// written for the caller. The first id noted wins.
    pub(crate) fn note_upstream_id(&mut self, id: &str) {
        self.hold.note_upstream_id(id);
    }

    /// Hold the complete frame `raw` and scan whatever window is now due.
    /// `synth` builds the response a scan reads; monitor observations go to
    /// `hits`, a bypass reason to `bypass` (when empty). A frame that need
    /// not wait goes out at once, with whatever a release frees.
    async fn offer(
        &mut self,
        raw: Vec<u8>,
        synth: impl Fn(String) -> ChatResponse,
        hits: &mut Vec<GuardrailMonitorHit>,
        bypass: &mut String,
    ) -> FrameStep {
        if let Some(text) = unscannable(&raw) {
            tracing::warn!(
                guardrail_hook = "output",
                dropped = raw.len(),
                "streamed response carried an SSE frame whose payload is not one JSON \
                 document; dropping it rather than releasing it past the output guardrail \
                 (its text is still scanned)",
            );
            if let Some(over) = self.push_tool_text(&ToolPiece::of(None, text), bypass) {
                return over;
            }
            if self.stopped() && !self.cut_read {
                return self.scan_and_release(false, synth, hits, bypass).await;
            }
            return FrameStep::Send(Vec::new());
        }
        let parsed = parse_frame(&raw);
        if let Some(id) = parsed.as_ref().and_then(upstream_response_id) {
            self.hold.note_upstream_id(id);
        }
        let class = self.classify_new(&raw, parsed.as_ref());
        let ended = parsed.as_ref().and_then(ended_channel);
        let passes = self.pending.is_empty()
            && match &class {
                FrameClass::Reasoning(_) | FrameClass::Other => true,
                FrameClass::Text { slots, tool, .. } => {
                    tool.is_empty() && slots.iter().all(|s| s.text.is_empty())
                }
                FrameClass::Tool(_) | FrameClass::Repeat { .. } => false,
            };
        for slot in class.slots() {
            self.hold.push(slot.key.clone(), &slot.text);
            self.note_upstream(slot);
        }
        if let Some(ended) = ended {
            self.hold.end(|key| *key == ended);
        }
        for piece in class.tool() {
            if let Some(over) = self.push_tool_text(piece, bypass) {
                return over;
            }
        }
        if passes {
            let mut out = raw;
            if class.echoes() {
                self.fix_aggregate(&mut out);
            }
            for slot in class.slots() {
                self.seen.note_client(slot, slot.text.len());
            }
            return FrameStep::Send(out);
        }
        let held = Held { raw, class };
        self.held.hold(held.content_len(), held.raw.len());
        hold_calls(&mut self.held_calls, &held);
        self.gauge.add(held.raw.len());
        self.pending.push(held);
        let mut cut_now = false;
        if let Some((max_buffer_bytes, fail_open)) =
            self.cap.filter(|(cap, _)| self.held.exceeds(*cap))
        {
            if self.hold_tools {
                return FrameStep::OverCap {
                    max_buffer_bytes,
                    fail_open,
                };
            }
            // Behind a call whose arguments are still streaming, what is
            // held waits for the call to complete, however many windows
            // pass meanwhile, so it counts against the cap too, less that
            // call's own held pieces: the tool-call text cap bounds those.
            if let Some((args, args_raw)) = self.held_streaming_arguments() {
                if self.held.exceeds_besides(args, args_raw, max_buffer_bytes) {
                    if !fail_open {
                        return FrameStep::OverCap {
                            max_buffer_bytes,
                            fail_open,
                        };
                    }
                    // Fail-open: the call is taken as read, its arguments
                    // past the cap going out unscanned as on the tool-call
                    // text cap, and the text goes on by window. Every call
                    // already whole is scanned before anything is released.
                    self.cut_tool_text(bypass);
                    cut_now = true;
                }
            }
        }
        self.scan_and_release(cut_now, synth, hits, bypass).await
    }

    /// Whether tool-call text stopped collecting past a fail-open cap, on a
    /// window that does not hold tool calls to the end anyway.
    fn stopped(&self) -> bool {
        self.cap.is_some() && self.tool_text_cap.is_none() && !self.hold_tools
    }

    /// Scan whatever window is due (every member at once when `cut_now`),
    /// and release what that vouches for.
    async fn scan_and_release(
        &mut self,
        mut cut_now: bool,
        synth: impl Fn(String) -> ChatResponse,
        hits: &mut Vec<GuardrailMonitorHit>,
        bypass: &mut String,
    ) -> FrameStep {
        // However tool-call text stopped collecting past a fail-open cap
        // (its own cap, or what a streaming call held back), the calls
        // already whole are scanned once, at once.
        let stopped = self.stopped();
        if stopped && !self.cut_read {
            self.cut_read = true;
            self.cut_pending = self.pending.len();
            cut_now = true;
        }
        if !cut_now && !self.hold.due() {
            // Once tool-call text has stopped collecting past a fail-open
            // cap, a call's events need no further scan: they go out as
            // they arrive, behind whatever text still waits for its window.
            if stopped {
                return FrameStep::Send(self.release());
            }
            return FrameStep::Send(Vec::new());
        }
        let (tool_text, covered) = crate::chunk_window::window_tool_scan(
            self.tool_text_cap.is_none(),
            self.tool_text.len(),
            || self.tool_text.text().into_owned(),
            || self.tool_text.window_scan(),
        );
        let scanned = if cut_now {
            self.hold.scan_for_extra(&tool_text, covered, synth).await
        } else {
            self.hold.scan_due(&tool_text, covered, synth).await
        };
        let (verdict, h) = scanned.unwrap_or((GuardrailVerdict::Allow, Vec::new()));
        hits.extend(h);
        match verdict {
            GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } => {
                return FrameStep::Blocked {
                    reason,
                    guardrail_name,
                    unavailable,
                }
            }
            GuardrailVerdict::Bypass { reason } if bypass.is_empty() => *bypass = reason,
            _ => {}
        }
        FrameStep::Send(self.release())
    }

    /// [`Self::offer`] each complete frame of `raw` in turn. Returns what
    /// goes out, and how the stream ends if a frame ended it: after a
    /// block, nothing more; past the cap, the frames not yet offered
    /// (`rest`) with it.
    pub(crate) async fn offer_all(
        &mut self,
        raw: &[u8],
        synth: impl Fn(String) -> ChatResponse,
        hits: &mut Vec<GuardrailMonitorHit>,
        bypass: &mut String,
    ) -> (Vec<u8>, Option<FrameEnd>) {
        let mut out = Vec::new();
        let mut frames = split_frames(raw).into_iter();
        while let Some(frame) = frames.next() {
            match self.offer(frame, &synth, hits, bypass).await {
                FrameStep::Send(b) => out.extend_from_slice(&b),
                FrameStep::Blocked {
                    reason,
                    guardrail_name,
                    unavailable,
                } => {
                    return (
                        out,
                        Some(FrameEnd::Blocked {
                            reason,
                            guardrail_name,
                            unavailable,
                        }),
                    )
                }
                FrameStep::OverCap {
                    max_buffer_bytes,
                    fail_open,
                } => {
                    return (
                        out,
                        Some(FrameEnd::OverCap {
                            max_buffer_bytes,
                            fail_open,
                            rest: frames.flatten().collect(),
                        }),
                    )
                }
            }
        }
        (out, None)
    }

    /// Release what every member has vouched for, whole frames only.
    fn release(&mut self) -> Vec<u8> {
        let hold_calls = self.hold_tools || !self.hold.vouches_for_extra(self.tool_text.len());
        let pending = &self.pending;
        let walk = |limits: &BTreeMap<String, usize>| {
            let mut used: BTreeMap<String, usize> = BTreeMap::new();
            let mut whole = 0;
            'frames: for h in pending {
                if hold_calls && !h.class.tool().is_empty() {
                    break;
                }
                let mut next = used.clone();
                for slot in h.slots() {
                    let key = &slot.key;
                    let room =
                        limits.get(key).copied().unwrap_or(0) - next.get(key).copied().unwrap_or(0);
                    if slot.text.len() > room {
                        break 'frames;
                    }
                    *next.entry(key.to_owned()).or_default() += slot.text.len();
                }
                used = next;
                whole += 1;
            }
            (whole, used)
        };
        let (released, counts) = self.hold.release(|limits| walk(limits).1);
        crate::redact::merge_counts(&mut self.counts, counts);
        let limits = released.iter().map(|(k, r)| (k.clone(), r.bytes)).collect();
        let (whole, _) = walk(&limits);
        let frames: Vec<Held> = self.pending.drain(..whole).collect();
        if self.hold.observes_calls() {
            let read = if self.cut_read {
                self.cut_pending
            } else {
                whole
            };
            let sent = call_segments(frames.iter().take(read).flat_map(|h| h.class.tool()));
            self.hold.note_sent_calls(&sent);
        }
        self.cut_pending = self.cut_pending.saturating_sub(whole);
        self.sync_gauge();
        self.sync_held();
        self.emit(frames, &released)
    }

    /// The released `frames` as the client receives them: each channel's
    /// masked text spliced into the frames that carried it.
    fn emit(&mut self, mut frames: Vec<Held>, released: &BTreeMap<String, Released>) -> Vec<u8> {
        let upstream_lens: Vec<Vec<usize>> = frames
            .iter()
            .map(|h| h.slots().iter().map(|s| s.text.len()).collect())
            .collect();
        for (key, r) in released {
            if let Some(masked) = r.masked.as_deref() {
                if place(&mut frames, key, masked) {
                    self.rewritten.insert(key.clone());
                }
            }
        }
        let mut out = Vec::new();
        for (mut h, lens) in frames.into_iter().zip(upstream_lens) {
            for (slot, len) in h.slots().iter().zip(lens) {
                self.seen.note_client(slot, len);
                self.wire_text.push_str(&slot.text);
            }
            if h.class.echoes() {
                self.fix_aggregate(&mut h.raw);
            }
            out.extend_from_slice(&h.raw);
        }
        out
    }

    fn changed(&self, mask: Option<Mask<'_>>) -> BTreeMap<String, String> {
        self.seen.changed(mask)
    }

    /// Rewrite a frame that repeats a channel's whole text to the text the
    /// client received, for each channel a mask changed.
    fn fix_aggregate(&self, raw: &mut Vec<u8>) {
        fix_aggregate(raw, &self.changed(None));
    }

    /// The text of the held frames, as the client's capture would read it
    /// before any end-of-stream mask: for the content capture of a stream
    /// that ends on a block or an error.
    pub(crate) fn held_text(&mut self) -> String {
        self.place_held_rewrites();
        self.pending
            .iter()
            .flat_map(Held::slots)
            .map(|s| s.text.as_str())
            .collect()
    }

    /// The text the frames of `raw` carry, for the content capture of
    /// frames that go out unscanned.
    pub(crate) fn text_of(&self, raw: &[u8]) -> String {
        split_frames(raw)
            .iter()
            .flat_map(|f| match self.classify(f) {
                FrameClass::Text { slots, .. } => slots.into_iter().map(|s| s.text).collect(),
                _ => Vec::new(),
            })
            .collect()
    }

    /// Write what a rewriting member masked and is still held over the held
    /// frames.
    pub(crate) fn place_held_rewrites(&mut self) {
        let (views, counts) = self.hold.held_rewrites();
        crate::redact::merge_counts(&mut self.counts, counts);
        for (key, view) in views {
            if place(&mut self.pending, &key, &view) {
                self.rewritten.insert(key);
            }
        }
        self.sync_gauge();
    }

    /// The held argument bytes of calls still streaming, and the raw bytes
    /// of the frames carrying them, when such a call holds back what
    /// follows it: collecting has not stopped past a fail-open cap.
    fn held_streaming_arguments(&self) -> Option<(usize, usize)> {
        self.tool_text_cap.as_ref()?;
        let mut streaming = self.tool_text.streaming_arguments().peekable();
        streaming.peek()?;
        Some(
            streaming
                .filter_map(|(key, _)| self.held_calls.get(key))
                .fold((0, 0), |(a, r), &(args, raw)| {
                    (a + args, r + crate::held_content::args_raw(raw, args))
                }),
        )
    }

    /// The cap counts what is still held, not what has gone out.
    fn sync_held(&mut self) {
        self.held = HeldBuffer::default();
        self.held_calls.clear();
        for h in &self.pending {
            self.held.hold(h.content_len(), h.raw.len());
            hold_calls(&mut self.held_calls, h);
        }
    }

    fn sync_gauge(&mut self) {
        self.gauge
            .set(self.pending.iter().map(|h| h.raw.len()).sum());
    }

    /// End of stream: write the held rewrites over the held frames, then
    /// each member scans what it has not. `None` when no member had
    /// anything to scan.
    pub(crate) async fn scan_rest(
        &mut self,
        synth: impl Fn(String) -> ChatResponse,
    ) -> Option<(GuardrailVerdict, Vec<GuardrailMonitorHit>)> {
        self.place_held_rewrites();
        self.hold.scan_rest(&self.tool_text.text(), synth).await
    }

    /// Each channel's whole text as the upstream sent it. A frame that only
    /// repeats these needs no scan of its own: [`Self::finish`] rewrites it
    /// to what the client received.
    pub(crate) fn channel_texts(&self) -> std::collections::BTreeSet<String> {
        self.seen
            .sent
            .values()
            .map(|s| s.upstream.clone())
            .collect()
    }

    /// Whether a held frame carries text, which the end-of-stream segment
    /// pass reads even when no member had anything left to scan.
    pub(crate) fn holds_text(&self) -> bool {
        self.pending
            .iter()
            .any(|h| h.slots().iter().any(|s| !s.text.is_empty()) || !h.class.tool().is_empty())
    }

    /// Whether any frame is still held back, with or without text.
    pub(crate) fn holds_frames(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Whether any window has been scanned.
    pub(crate) fn scanned(&self) -> bool {
        self.hold.scanned_any()
    }

    /// Whether the stream carried any text or tool call, held or sent.
    pub(crate) fn saw_output(&self) -> bool {
        self.holds_text() || !self.seen.sent.is_empty() || !self.tool_text.is_empty()
    }

    /// Past a fail-open cap: the held frames with the masks already decided
    /// for them, then `rest` unscanned, each frame repeating a channel's
    /// whole text reading as the client receives that channel.
    pub(crate) fn release_unscanned(&mut self, rest: &[u8]) -> Vec<u8> {
        if !self.pending.is_empty() {
            self.place_held_rewrites();
        }
        for frame in split_frames(rest) {
            if let FrameClass::Text { slots, .. } =
                self.classify_new(&frame, parse_frame(&frame).as_ref())
            {
                for slot in &slots {
                    self.note_upstream(slot);
                }
            }
        }
        let mut raw = self.take_held();
        raw.extend_from_slice(rest);
        self.finish(&raw, &|_| None).0
    }

    /// The held frames, for the end-of-stream segment pass to rewrite.
    pub(crate) fn take_held(&mut self) -> Vec<u8> {
        self.gauge.clear();
        self.pending.drain(..).flat_map(|h| h.raw).collect()
    }

    /// [`Self::take_held`] for the end-of-stream pass, with the held bytes'
    /// share of the hold-back gauge: the caller keeps the frames until the
    /// pass ends, and gives the share back when it drops it.
    pub(crate) fn take_held_counted(&mut self) -> (Vec<u8>, crate::held_content::HeldBytes) {
        let gauge = std::mem::take(&mut self.gauge);
        (self.pending.drain(..).flat_map(|h| h.raw).collect(), gauge)
    }

    /// The held frames `raw`, as the end-of-stream pass left them, ready to
    /// go out: each frame repeating a channel's whole text reads as the
    /// client received that channel, whether that pass left it as the
    /// upstream sent it or rewrote it with `mask` (the chain's local mask).
    /// Also returns the text frames' text, for the content capture.
    /// Keep the bytes a wire redactor need not have changed: each text
    /// channel's masked text goes back over the frames of `original` that
    /// carried it, and reasoning frames stay as they were; every other frame
    /// is taken from `rewritten`. `rewritten` as is when the frames no
    /// longer line up.
    pub(crate) fn keep_frames(&mut self, original: &[u8], rewritten: Vec<u8>) -> Vec<u8> {
        let mut was: Vec<Held> = split_frames(original)
            .into_iter()
            .map(|f| Held {
                class: self.classify(&f),
                raw: f,
            })
            .collect();
        let now_raw = split_frames(&rewritten);
        if was.len() != now_raw.len() {
            return rewritten;
        }
        // A wire redactor may have rewritten an aggregate frame: it is still
        // read as the frame it was.
        for (a, b) in was.iter().zip(&now_raw) {
            self.seen.carry_repeat(&a.raw, b);
        }
        let now: Vec<Held> = now_raw
            .into_iter()
            .map(|f| Held {
                class: self.classify(&f),
                raw: f,
            })
            .collect();
        let keys_of = |h: &Held| h.slots().iter().map(|s| s.key.clone()).collect::<Vec<_>>();
        if was.iter().zip(&now).any(|(a, b)| keys_of(a) != keys_of(b)) {
            return rewritten;
        }
        let originals: Vec<Vec<u8>> = was.iter().map(|h| h.raw.clone()).collect();
        for key in Held::keys(&was) {
            let masked: String = Held::sites(&now, &key)
                .into_iter()
                .map(|(i, j)| now[i].slots()[j].text.as_str())
                .collect();
            place(&mut was, &key, &masked);
        }
        let mut out = Vec::with_capacity(rewritten.len());
        for ((a, b), original) in was.into_iter().zip(now).zip(&originals) {
            // An aggregate carries more than its own text slots (a tool
            // call's arguments in `response.completed`), which only the
            // rewritten frame has masked.
            let frame = match a.class {
                FrameClass::Text {
                    ref tool,
                    echo: false,
                    ..
                } if tool.is_empty() => a.raw,
                FrameClass::Reasoning(_) => a.raw,
                _ => b.raw,
            };
            self.seen.carry_repeat(original, &frame);
            out.extend(frame);
        }
        out
    }

    pub(crate) fn finish(&mut self, raw: &[u8], mask: Mask<'_>) -> (Vec<u8>, String) {
        let held: Vec<Held> = split_frames(raw)
            .into_iter()
            .map(|f| Held {
                class: self.classify(&f),
                raw: f,
            })
            .collect();
        let mut text = String::new();
        for slot in held.iter().flat_map(Held::slots) {
            self.seen.note_client(slot, 0);
            text.push_str(&slot.text);
        }
        self.seen.note_all_released();
        let changed = if held.iter().any(|h| h.class.echoes()) {
            self.changed(Some(mask))
        } else {
            BTreeMap::new()
        };
        let mut out = Vec::with_capacity(raw.len());
        for mut h in held {
            if h.class.echoes() {
                fix_aggregate(&mut h.raw, &changed);
            }
            out.extend_from_slice(&h.raw);
        }
        (out, text)
    }
}

fn parse_frame(raw: &[u8]) -> Option<serde_json::Value> {
    crate::redact::frame_payload(raw)
        .and_then(|p| serde_json::from_str::<serde_json::Value>(p.trim()).ok())
}

/// The upstream's id for the response a frame opens: an Anthropic
/// `message_start`, a Responses `response.created`, or a Gemini chunk's
/// `responseId`.
fn upstream_response_id(v: &serde_json::Value) -> Option<&str> {
    let id = match v.get("type").and_then(serde_json::Value::as_str) {
        Some("message_start") => v.get("message")?.get("id"),
        Some("response.created") => v.get("response")?.get("id"),
        _ => v.get("responseId"),
    };
    id.and_then(serde_json::Value::as_str)
        .filter(|id| !id.is_empty())
}

/// Rewrite every string of a frame's payload that `changed` names, and drop
/// the log probabilities beside each one it rewrote.
fn fix_aggregate(raw: &mut Vec<u8>, changed: &BTreeMap<String, String>) {
    if changed.is_empty() {
        return;
    }
    let mut parents: Vec<Vec<PathSeg>> = Vec::new();
    let rewritten = crate::model_echo::splice_sse_frame(raw, |payload| {
        let at = std::cell::RefCell::new(Vec::new());
        crate::json_splice::rewrite_string_values(
            payload,
            |p| {
                *at.borrow_mut() = p.to_vec();
                true
            },
            |s| {
                let new = changed.get(s).cloned();
                if new.is_some() {
                    let at = at.borrow();
                    parents.push(at[..at.len().saturating_sub(1)].to_vec());
                }
                new
            },
        )
        .ok()
        .flatten()
    });
    if let Some(r) = rewritten {
        *raw = drop_frame_logprobs(r, &parents);
    }
}

fn path_of(keys: &[&str]) -> Vec<PathSeg> {
    keys.iter().map(|k| PathSeg::Key((*k).to_owned())).collect()
}

/// Replace with `[]` the `logprobs` member of each object at `parents` in a
/// frame's payload: they describe a text an output rewrite changed, and the
/// wires that stream them (Responses text events, transcript events) type
/// the field as an array.
fn drop_frame_logprobs(raw: Vec<u8>, parents: &[Vec<PathSeg>]) -> Vec<u8> {
    if parents.is_empty() {
        return raw;
    }
    crate::model_echo::splice_sse_frame(&raw, |payload| {
        crate::json_splice::replace_values(payload, |p| {
            let (last, parent) = p.split_last()?;
            (last.is_key("logprobs") && parents.iter().any(|q| q.as_slice() == parent))
                .then(|| "[]".to_owned())
        })
        .ok()
        .flatten()
    })
    .unwrap_or(raw)
}

/// Split `raw` into its SSE frames, each with its terminator; a trailing
/// fragment is a frame of its own.
pub(crate) fn split_frames(raw: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(end) = aisix_gateway::sse::find_frame_end(rest) {
        out.push(rest[..end].to_vec());
        rest = &rest[end..];
    }
    if !rest.is_empty() {
        out.push(rest.to_vec());
    }
    out
}

/// Mask each text channel of `raw` whole with `chain`'s output mask rules,
/// the masked text spread back over the frames that carried it. For a wire
/// with no redactor of its own; `None` when nothing was masked.
pub(crate) fn redact_frames(
    raw: &[u8],
    classify: Classify,
    chain: &dyn aisix_guardrails::Guardrail,
) -> Option<(Vec<u8>, crate::redact::RedactionCounts)> {
    redact_classified(
        raw,
        &|f| parse_frame(f).map_or(FrameClass::Other, |v| classify(&v).unresolved()),
        chain,
    )
}

impl FrameWindow {
    /// [`redact_frames`] of frames this window held, a repeat of a part
    /// read as the window read it.
    pub(crate) fn redact_frames(
        &mut self,
        raw: &[u8],
        chain: &dyn aisix_guardrails::Guardrail,
    ) -> Option<(Vec<u8>, crate::redact::RedactionCounts)> {
        let out = redact_classified(raw, &|f| self.classify(f), chain)?;
        self.carry_rewrites(raw, &out.0);
        Some(out)
    }

    /// Read each frame of `to`, a rewrite of the frames of `from`, as its
    /// counterpart in `from` was read.
    pub(crate) fn carry_rewrites(&mut self, from: &[u8], to: &[u8]) {
        let (from, to) = (split_frames(from), split_frames(to));
        if from.len() == to.len() {
            for (a, b) in from.iter().zip(&to) {
                self.seen.carry_repeat(a, b);
            }
        }
    }
}

fn redact_classified(
    raw: &[u8],
    classify: &dyn Fn(&[u8]) -> FrameClass,
    chain: &dyn aisix_guardrails::Guardrail,
) -> Option<(Vec<u8>, crate::redact::RedactionCounts)> {
    if !chain.redacts_output() {
        return None;
    }
    let mut frames: Vec<Held> = split_frames(raw)
        .into_iter()
        .map(|f| Held {
            class: classify(&f),
            raw: f,
        })
        .collect();
    let mut counts = crate::redact::RedactionCounts::new();
    for key in Held::keys(&frames) {
        let text: String = Held::sites(&frames, &key)
            .into_iter()
            .map(|(i, j)| frames[i].slots()[j].text.as_str())
            .collect();
        let Some(r) = chain.redact_output_text(&text) else {
            continue;
        };
        place(&mut frames, &key, &r.text);
        crate::redact::merge_counts(&mut counts, r.counts);
    }
    if counts.is_empty() {
        return None;
    }
    Some((frames.into_iter().flat_map(|h| h.raw).collect(), counts))
}

/// A whole stream held for one scan, masked by its text.
pub(crate) struct HeldStream {
    /// The frames as the client receives them.
    pub(crate) bytes: Vec<u8>,
    /// The text the frames carry as the client receives it, each repeat
    /// read once, for the content capture.
    pub(crate) text: String,
}

/// A stream held whole, its frames read as one pass reads them: the scan
/// reads [`Self::scan_text`], [`Self::mask`] masks the same text, and
/// [`Self::finish`] gives the frames as the client receives them.
pub(crate) struct HeldFrames {
    frames: Vec<Held>,
    seen: Seen,
    /// Whether `classify` read text in any frame.
    recognised: bool,
}

/// Read a stream held whole by its text, not its bytes: each frame
/// classified in order, a frame repeating a part or a whole text the stream
/// carried read as that repeat, and one that does not as text of its own.
pub(crate) fn read_held(raw: &[u8], classify: Classify) -> HeldFrames {
    let mut seen = Seen::default();
    let mut recognised = false;
    let frames = split_frames(raw)
        .into_iter()
        .map(|f| {
            let parsed = parse_frame(&f);
            recognised |= parsed
                .as_ref()
                .is_some_and(|v| classify(v) != FrameClass::Other);
            let class = seen.classify_new(classify, &f, parsed.as_ref(), &ScanText::default());
            for slot in class.slots() {
                seen.note_upstream(slot);
            }
            Held { raw: f, class }
        })
        .collect();
    HeldFrames {
        frames,
        seen,
        recognised,
    }
}

impl HeldFrames {
    /// Whether any frame carried text `classify` reads: a stream of some
    /// other shape is none of its business.
    pub(crate) fn recognised(&self) -> bool {
        self.recognised
    }

    /// The text an output scan reads: each channel's text assembled from
    /// the frames that carry it, then the payload of each frame that is not
    /// one JSON document, one per line. A repeat adds nothing its channel
    /// does not already carry.
    pub(crate) fn scan_text(&self) -> String {
        let mut parts: Vec<String> = Held::keys(&self.frames)
            .iter()
            .map(|key| {
                Held::sites(&self.frames, key)
                    .into_iter()
                    .map(|(i, j)| self.frames[i].slots()[j].text.as_str())
                    .collect()
            })
            .collect();
        parts.extend(self.frames.iter().filter_map(|h| unscannable(&h.raw)));
        parts.join("\n")
    }

    /// Mask each channel's text whole with `chain`'s output mask rules and
    /// spread it back over the frames that carried it. A frame whose
    /// payload is not one JSON document is masked as raw text, and one that
    /// is no text at all is offered as one that cannot be rewritten.
    pub(crate) fn mask(&mut self, chain: &dyn Guardrail) -> RedactionCounts {
        let frames = &mut self.frames;
        let mut counts = RedactionCounts::new();
        if !chain.redacts_output() {
            return counts;
        }
        for h in frames.iter_mut() {
            let Some(payload) = unscannable(&h.raw) else {
                continue;
            };
            let Ok(text) = std::str::from_utf8(&h.raw) else {
                chain.observe_unrewritable(
                    &payload,
                    aisix_guardrails::SegmentRole::Unwritable,
                    true,
                );
                continue;
            };
            if let Some(r) = chain.redact_output_text(text) {
                h.raw = r.text.into_bytes();
                crate::redact::merge_counts(&mut counts, r.counts);
            }
        }
        for key in Held::keys(frames) {
            let text: String = Held::sites(frames, &key)
                .into_iter()
                .map(|(i, j)| frames[i].slots()[j].text.as_str())
                .collect();
            if let Some(r) = chain.redact_output_text(&text) {
                place(frames, &key, &r.text);
                crate::redact::merge_counts(&mut counts, r.counts);
            }
        }
        counts
    }

    /// The frames as the client receives them: one repeating a part or a
    /// whole text reads as that part does now, so a masked value is masked
    /// in every frame and counted once. Other frames go out as they came.
    pub(crate) fn finish(self) -> HeldStream {
        let Self {
            frames, mut seen, ..
        } = self;
        let mut text = String::new();
        for slot in frames.iter().flat_map(Held::slots) {
            seen.note_client(slot, 0);
            text.push_str(&slot.text);
        }
        seen.note_all_released();
        let changed = seen.changed(None);
        let mut bytes = Vec::new();
        for mut h in frames {
            if h.class.echoes() {
                fix_aggregate(&mut h.raw, &changed);
            }
            bytes.extend_from_slice(&h.raw);
        }
        HeldStream { bytes, text }
    }
}

/// Set text slot `slot` of a frame to `new`, splicing it into the frame's
/// bytes.
fn set_text(h: &mut Held, slot: usize, new: String) {
    let FrameClass::Text { slots, .. } = &mut h.class else {
        return;
    };
    let Some(s) = slots.get_mut(slot) else {
        return;
    };
    if s.text == new {
        return;
    }
    let spliced = crate::model_echo::splice_sse_frame(&h.raw, |payload| {
        crate::json_splice::rewrite_string_values(
            payload,
            |p| p == s.path.as_slice(),
            |_| Some(new.clone()),
        )
        .ok()
        .flatten()
    });
    match spliced {
        Some(raw) => {
            h.raw = match &s.logprobs {
                Logprobs::Beside => {
                    drop_frame_logprobs(raw, &[s.path[..s.path.len() - 1].to_vec()])
                }
                Logprobs::Members { at, keys } => drop_members(raw, at, keys),
            };
            s.text = new;
        }
        // A payload the splice cannot read: no text of it goes out.
        None => {
            h.raw.clear();
            for s in slots {
                s.text.clear();
            }
        }
    }
}

/// Remove members `keys` of the object at `at` in a frame's payload.
fn drop_members(raw: Vec<u8>, at: &[PathSeg], keys: &[&str]) -> Vec<u8> {
    crate::model_echo::splice_sse_frame(&raw, |payload| {
        crate::json_splice::remove_members(payload, |p| {
            p.split_last()
                .is_some_and(|(last, parent)| parent == at && keys.iter().any(|k| last.is_key(k)))
        })
        .ok()
        .flatten()
    })
    .unwrap_or(raw)
}

/// Split `masked`, the rewrite of `texts` joined, back over the texts: each
/// rewritten span goes to the text it starts in, and the rest of every text
/// is kept as it was. Unaligned, the whole rewrite goes on the first text.
pub(crate) fn distribute(texts: &[&str], masked: &str) -> Vec<String> {
    let joined: String = texts.concat();
    let Some(spans) = aisix_guardrails::align_rewrite(&joined, masked) else {
        return texts
            .iter()
            .enumerate()
            .map(|(i, _)| {
                if i == 0 {
                    masked.to_owned()
                } else {
                    String::new()
                }
            })
            .collect();
    };
    let mut out = Vec::with_capacity(texts.len());
    let mut start = 0;
    for t in texts {
        let end = start + t.len();
        let mut s = String::new();
        let mut at = start;
        for span in &spans {
            if span.from.end <= start {
                continue;
            }
            if span.from.start >= end {
                break;
            }
            if span.from.start < start {
                // Begun in an earlier text, which carries its rewrite.
                at = at.max(span.from.end.min(end));
                continue;
            }
            s.push_str(&joined[at..span.from.start]);
            s.push_str(&masked[span.to.clone()]);
            at = span.from.end.min(end);
        }
        s.push_str(&joined[at..end]);
        out.push(s);
        start = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A check of a response already sent reads each channel on its own, as
    /// the pass over its frames does.
    #[test]
    fn channels_are_offered_apart() {
        let mut text = ScanText::default();
        text.push(Some("a"), "le");
        text.push(Some("b"), "right");
        text.push(Some("a"), "ft");
        text.push(None, "x");
        text.push(None, "y");
        assert_eq!(text.plain(), "le\nright\nft\nx\ny");
        let offered = crate::redact::collect_segments(|g| text.offer(g));
        let offered: Vec<_> = offered.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(offered, ["left", "right", "x", "y"]);
    }

    #[test]
    fn streamed_arguments_are_whole_exactly_when_they_parse() {
        let cases = [
            r#"{"q":"a}\"{[","n":[1,{"x":null}]}"#,
            r#"{"a":1}{"a":1}"#,
            r#"{"a":1} "#,
            r#"{"a" 1}"#,
            r#"}{"a":1}"#,
            r#""text""#,
            "12",
            "true",
            "",
            r#"{"q":"\u00e9\\"}"#,
            "{\"a\":1}\u{0C}",
            "{\"a\":1}\n\t\r ",
        ];
        for raw in cases {
            let mut whole = StreamedArguments::default();
            whole.push(raw);
            assert_eq!(whole.complete(), arguments_complete(raw), "{raw}");
            for i in 0..raw.len() {
                let mut args = StreamedArguments::default();
                for (j, c) in raw.char_indices() {
                    if j == i {
                        assert_eq!(
                            args.complete(),
                            arguments_complete(&raw[..i]),
                            "{raw} at {i}"
                        );
                    }
                    args.push(&c.to_string());
                }
                assert_eq!(args.complete(), arguments_complete(raw), "{raw} by chars");
            }
        }
    }

    #[test]
    fn a_mask_goes_to_the_text_it_starts_in_and_the_rest_stay() {
        let texts = ["Mail jane.d", "oe@example.com", " now", " ok"];
        let masked = "Mail [EMAIL] now ok";
        assert_eq!(
            distribute(&texts, masked),
            vec!["Mail [EMAIL]", "", " now", " ok"]
        );
        assert_eq!(distribute(&["a", "b"], "ab"), vec!["a", "b"]);
        let texts = ["x a@b.co y ", "z c@d.io"];
        assert_eq!(
            distribute(&texts, "x [E] y z [E]"),
            vec!["x [E] y ", "z [E]"]
        );
    }

    fn text_class(v: &serde_json::Value) -> FrameClass {
        match v.get("t").and_then(serde_json::Value::as_str) {
            Some(t) => FrameClass::text("0".to_owned(), t.to_owned(), &["t"]),
            None => FrameClass::Other,
        }
    }

    fn synth(text: String) -> ChatResponse {
        ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: String::new(),
            model: String::new(),
            message: aisix_gateway::ChatMessage::assistant(text),
            finish_reason: aisix_gateway::FinishReason::Stop,
            usage: aisix_gateway::UsageStats::new(0, 0),
            service_tier: None,
        }
    }

    /// Under a `hold_tail` window the cap bounds what is still held, so a
    /// response many times the cap streams through when each window
    /// releases.
    #[tokio::test]
    async fn the_cap_counts_what_is_still_held_not_what_went_out() {
        use aisix_core::models::GuardrailHookPoint;
        use aisix_guardrails::{builtin_rule, PiiAction, PiiGuardrail};
        let cap = 64;
        let chain: Arc<dyn Guardrail> = Arc::new(
            PiiGuardrail::new(
                vec![builtin_rule("email", PiiAction::Mask).unwrap()],
                GuardrailHookPoint::Output,
                cap,
                false,
            )
            .with_stream_window(16, 4),
        );
        let policy = chain.stream_output_policy();
        let mut w = FrameWindow::new(&chain, &policy, text_class).unwrap();
        let (mut hits, mut bypass) = (Vec::new(), String::new());
        let mut sent = 0;
        for _ in 0..40 {
            let frame = format!("data: {}\n\n", serde_json::json!({"t": "hello world "}));
            let (out, end) = w
                .offer_all(frame.as_bytes(), synth, &mut hits, &mut bypass)
                .await;
            assert!(end.is_none(), "refused after {sent} bytes went out");
            sent += out.len();
        }
        assert!(sent > cap * 4, "only {sent} bytes went out");
    }
}
