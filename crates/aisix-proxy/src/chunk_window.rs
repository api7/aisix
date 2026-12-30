//! Window-by-window release of a relay that holds normalised
//! [`ChatChunk`]s before rendering them for its wire: the chat relay (and
//! the Gemini ingresses on it), the translated `/v1/messages` relay and the
//! Responses bridge. [`ChunkWindow`] keeps the held chunks and drives
//! [`WindowHold`] over their text, so every such relay releases, masks,
//! refuses and passes reasoning the same way; the relay renders what it is
//! handed and owns its wire's frames.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use aisix_core::models::GuardrailMonitorHit;
use aisix_gateway::{ChatChunk, ChatResponse};
use aisix_guardrails::{Guardrail, GuardrailVerdict, StreamOutputPolicy};
use serde_json::Value;

use crate::held_content::HeldBuffer;
use crate::redact::RedactionCounts;
use crate::stream_window::{Released, WindowHold};

/// Output-guardrail scan text kept per choice and channel, so a
/// multi-choice stream's interleaved deltas never splice one choice's text
/// into another's: a literal split across one choice's deltas reassembles,
/// and none forms across two. A scan reads one channel per line.
#[derive(Default)]
pub(crate) struct ChoiceTexts {
    pub(crate) texts: BTreeMap<(u32, u64), String>,
    /// A tool call's JSON-encoded arguments as received, per channel.
    arguments: BTreeMap<(u32, u64), crate::sse_window::StreamedArguments>,
    /// A custom tool call's free-text input as received, per channel.
    inputs: BTreeMap<(u32, u64), String>,
}

impl ChoiceTexts {
    pub(crate) const CONTENT: u64 = 0;
    pub(crate) const REFUSAL: u64 = 1;

    pub(crate) fn push(&mut self, choice: u32, channel: u64, text: &str) {
        if !text.is_empty() {
            self.texts
                .entry((choice, channel))
                .or_default()
                .push_str(text);
        }
    }

    /// The answer text of `chunk`. A streamed `refusal` reaches the caller
    /// beside the content, so it is scanned with it.
    pub(crate) fn push_answer(&mut self, chunk: &ChatChunk) {
        let refusal = chunk.delta.extra.get("refusal").and_then(|r| r.as_str());
        for (channel, text) in [
            (Self::CONTENT, chunk.delta.content.as_deref()),
            (Self::REFUSAL, refusal),
        ] {
            self.push(chunk.choice_index, channel, text.unwrap_or_default());
        }
    }

    /// A tool-call delta on `channel` ([`tool_call_parts`]): its name on a
    /// line of its own, then its arguments, which join across deltas and are
    /// read by `aisix_gateway::tool_calls::arguments_scan_text`, or a custom
    /// tool's input, which joins across deltas and is read as sent.
    pub(crate) fn push_call(&mut self, choice: u32, channel: u64, call: ToolCallParts<'_>) {
        let ToolCallParts { name, args, input } = call;
        if !input.is_empty() {
            self.inputs
                .entry((choice, channel))
                .or_default()
                .push_str(input);
        }
        if !name.is_empty() {
            let text = self.texts.entry((choice, channel)).or_default();
            // Some upstreams name the call in every delta.
            if text.lines().next_back() != Some(name) {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(name);
            }
        }
        if !args.is_empty() {
            self.arguments
                .entry((choice, channel))
                .or_default()
                .push(args);
        }
    }

    /// The text to scan once the response has ended: every call's
    /// arguments are complete, and those that do not parse are read as sent.
    pub(crate) fn joined(&self) -> String {
        self.scan(false, None).0
    }

    /// The same, a text per choice: its `content`, then its tool `calls`.
    pub(crate) fn joined_by_choice(content: &Self, calls: &Self) -> Vec<String> {
        let choices: std::collections::BTreeSet<u32> = [content, calls]
            .into_iter()
            .flat_map(Self::keys)
            .map(|(choice, _)| *choice)
            .collect();
        choices
            .into_iter()
            .map(|choice| {
                let mut lines = [content, calls]
                    .map(|t| t.scan(false, Some(choice)).0)
                    .to_vec();
                lines.retain(|line| !line.is_empty());
                lines.join("\n")
            })
            .collect()
    }

    fn keys(&self) -> impl Iterator<Item = &(u32, u64)> {
        self.texts
            .keys()
            .chain(self.arguments.keys())
            .chain(self.inputs.keys())
    }

    /// The text a window scan reads while the response streams, and the
    /// bytes received ([`Self::len`]) it covers: a call whose arguments are
    /// still streaming (they do not parse yet) adds nothing and is not
    /// covered, so the chunks carrying it stay held.
    pub(crate) fn window_scan(&self) -> (String, usize) {
        self.scan(true, None)
    }

    /// The (choice, call) of each call whose arguments are still streaming.
    pub(crate) fn streaming_calls(&self) -> Vec<WindowKey> {
        self.arguments
            .iter()
            .filter(|(_, args)| !args.complete())
            .map(|(key, _)| *key)
            .collect()
    }

    fn scan(&self, window: bool, choice: Option<u32>) -> (String, usize) {
        let keys: std::collections::BTreeSet<&(u32, u64)> = self
            .keys()
            .filter(|(of, _)| choice.is_none_or(|choice| choice == *of))
            .collect();
        let mut lines: Vec<std::borrow::Cow<'_, str>> = Vec::new();
        let mut covered = self.len();
        for k in keys {
            if let Some(text) = self.texts.get(k).filter(|t| !t.is_empty()) {
                lines.push(text.as_str().into());
            }
            if let Some(input) = self.inputs.get(k).filter(|t| !t.is_empty()) {
                lines.push(input.as_str().into());
            }
            if let Some(args) = self.arguments.get(k) {
                if window && !args.complete() {
                    covered -= args.raw().len();
                    continue;
                }
                let cut = aisix_gateway::tool_calls::cut_arguments_scan_text(args.raw());
                let args = aisix_gateway::tool_calls::arguments_scan_text(args.raw());
                lines.extend(
                    [args, cut.into()]
                        .into_iter()
                        .filter(|text| !text.is_empty()),
                );
            }
        }
        (lines.join("\n"), covered)
    }

    /// Offer a whole response's `content` and tool `calls`, each text in the
    /// role [`crate::redact::redact_chat_chunks`] gives it.
    pub(crate) fn offer(content: &Self, calls: &Self, chain: &dyn Guardrail) {
        let dir = crate::redact::Direction::Output;
        for text in content.texts.values().chain(calls.inputs.values()) {
            let _ = chain.redact_output_text(text);
        }
        for name in calls.texts.values().flat_map(|names| names.lines()) {
            crate::redact::offer_unrewritable(
                chain,
                dir,
                name,
                aisix_guardrails::SegmentRole::Unwritable,
            );
        }
        for args in calls.arguments.values() {
            crate::redact::redact_json_encoded(
                chain,
                dir,
                &mut args.raw().to_owned(),
                &mut RedactionCounts::new(),
            );
        }
    }

    /// Bytes pushed, as received.
    pub(crate) fn len(&self) -> usize {
        self.texts.values().map(String::len).sum::<usize>()
            + self.inputs.values().map(String::len).sum::<usize>()
            + self
                .arguments
                .values()
                .map(|a| a.raw().len())
                .sum::<usize>()
    }
}

/// A window's tool-call scan (`(text, covered)`, of `len` bytes collected):
/// once collecting stopped past a fail-open cap, what was collected is all
/// there will be, so it is read as at the end of the response, a call cut
/// off mid-way as sent, and every byte collected counts as covered; the
/// calls go out once scanned, unscanned past the cap. `whole` renders that
/// reading, `window` the one while collecting goes on.
pub(crate) fn window_tool_scan(
    stopped: bool,
    len: usize,
    whole: impl FnOnce() -> String,
    window: impl FnOnce() -> (String, usize),
) -> (String, usize) {
    if stopped {
        (whole(), len)
    } else {
        window()
    }
}

/// The calls of a single-choice relay's [`push_tool_call_text`] buffer whose
/// arguments are still streaming, as (choice, call); none once collecting
/// `stopped` past a fail-open cap.
pub(crate) fn streaming_calls(buf: &crate::sse_window::ScanText, stopped: bool) -> Vec<WindowKey> {
    if stopped {
        return Vec::new();
    }
    buf.streaming_arguments()
        .filter_map(|(key, _)| Some((0, key.parse().ok()?)))
        .collect()
}

/// The text a guardrail reads in one tool-call delta: a function call's
/// name and JSON-encoded arguments, or a custom tool call's name and
/// free-text input. Absent pieces are empty.
#[derive(Clone, Copy, Default)]
pub(crate) struct ToolCallParts<'a> {
    pub(crate) name: &'a str,
    pub(crate) args: &'a str,
    pub(crate) input: &'a str,
}

impl ToolCallParts<'_> {
    pub(crate) fn len(&self) -> usize {
        self.name.len() + self.args.len() + self.input.len()
    }
}

/// [`ToolCallParts`] of a Chat tool-call delta (`tc`) or of a legacy
/// `function_call` object wrapped as `{"function": ...}`.
pub(crate) fn tool_call_parts(tc: &Value) -> ToolCallParts<'_> {
    let field = |obj: &str, key: &str| {
        tc.get(obj)
            .and_then(|o| o.get(key))
            .and_then(Value::as_str)
            .unwrap_or("")
    };
    let name = match field("function", "name") {
        "" => field("custom", "name"),
        name => name,
    };
    ToolCallParts {
        name,
        args: field("function", "arguments"),
        input: field("custom", "input"),
    }
}

/// The tool-call deltas of `chunk`, each with its channel. A legacy
/// `delta.function_call` is one more call, in the shape of a tool-call delta.
pub(crate) fn chunk_calls(chunk: &ChatChunk) -> Vec<(u64, std::borrow::Cow<'_, Value>)> {
    use std::borrow::Cow;
    let legacy = chunk.delta.extra.get("function_call");
    chunk
        .delta
        .tool_calls
        .iter()
        .flatten()
        .map(|tc| {
            let channel = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
            (channel, Cow::Borrowed(tc))
        })
        .chain(legacy.map(|f| (u64::MAX, Cow::Owned(serde_json::json!({ "function": f })))))
        .collect()
}

/// The answer text and the tool calls of `chunks`, as a scan of the whole
/// response reads them.
pub(crate) fn held_texts<'a>(
    chunks: impl IntoIterator<Item = &'a ChatChunk>,
) -> (ChoiceTexts, ChoiceTexts) {
    let (mut content, mut calls) = (ChoiceTexts::default(), ChoiceTexts::default());
    for chunk in chunks {
        content.push_answer(chunk);
        for (channel, tc) in chunk_calls(chunk) {
            calls.push_call(chunk.choice_index, channel, tool_call_parts(&tc));
        }
    }
    (content, calls)
}

/// Add the tool-call deltas of one chunk to `buf`: each call's arguments,
/// or a custom call's input, join across chunks, apart from its name and
/// from every other call.
pub(crate) fn push_tool_call_text(buf: &mut crate::sse_window::ScanText, tool_calls: &[Value]) {
    for tc in tool_calls {
        let call = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
        if let Some(function) = tc.get("function") {
            if let Some(name) = function.get("name").and_then(Value::as_str) {
                buf.push_call_name(&format!("{call}/name"), name);
            }
            if let Some(args) = function.get("arguments").and_then(Value::as_str) {
                buf.push_arguments(Some(&call.to_string()), args);
            }
        }
        if let Some(custom) = tc.get("custom") {
            if let Some(name) = custom.get("name").and_then(Value::as_str) {
                buf.push_call_name(&format!("{call}/name"), name);
            }
            if let Some(input) = custom.get("input").and_then(Value::as_str) {
                buf.push(Some(&format!("{call}/input")), input);
            }
        }
    }
}

/// A window-hold channel: a choice and its [`ChoiceTexts`] channel.
pub(crate) type WindowKey = (u32, u64);

/// A held chunk's text on each [`ChoiceTexts`] channel the window hold reads.
pub(crate) fn window_channels(chunk: &ChatChunk) -> [(WindowKey, &str); 2] {
    let refusal = chunk.delta.extra.get("refusal").and_then(|r| r.as_str());
    [
        (
            (chunk.choice_index, ChoiceTexts::CONTENT),
            chunk.delta.content.as_deref().unwrap_or(""),
        ),
        (
            (chunk.choice_index, ChoiceTexts::REFUSAL),
            refusal.unwrap_or(""),
        ),
    ]
}

/// Append `chunk`'s content and refusal text to a content capture bounded by
/// `cap`, as the relay's capture does chunk by chunk.
pub(crate) fn push_captured(capture: &mut String, chunk: &ChatChunk, cap: usize) {
    for (_, text) in window_channels(chunk) {
        if !text.is_empty() && capture.len() < cap {
            capture.push_str(text);
        }
    }
}

/// Append the text `pending` still holds to a content capture bounded by
/// `cap`, each channel masked whole by `chain`'s mask rules.
pub(crate) fn capture_held(
    capture: &mut String,
    pending: &[ChatChunk],
    chain: &dyn Guardrail,
    cap: usize,
) {
    let mut held = ChoiceTexts::default();
    for chunk in pending {
        for ((choice, channel), text) in window_channels(chunk) {
            held.push(choice, channel, text);
        }
    }
    for mut text in held.texts.into_values() {
        if capture.len() >= cap {
            break;
        }
        crate::redact::redact_captured_output(chain, &mut text);
        capture.push_str(&text);
    }
}

/// Whether a chunk carries nothing an output guardrail reads (text, a refusal,
/// a tool call and the log probabilities that repeat them), and no finish or
/// usage, which must follow the answer. Reasoning, audio and images qualify,
/// reasoning also beside the running usage some upstreams put on every chunk.
pub(crate) fn carries_no_scanned_output(chunk: &ChatChunk) -> bool {
    chunk.finish_reason.is_none()
        && (chunk.usage.is_none()
            || chunk
                .delta
                .reasoning_content
                .as_deref()
                .is_some_and(|r| !r.is_empty()))
        && chunk.logprobs.is_none()
        && window_channels(chunk).iter().all(|(_, t)| t.is_empty())
        && !carries_tool_call(chunk)
}

/// Whether a chunk carries audio, an image or a field no guardrail knows.
fn carries_unread_output(chunk: &ChatChunk) -> bool {
    chunk.delta.audio.is_some()
        || (chunk.delta.extra.iter()).any(|(name, value)| {
            !value.is_null()
                && !matches!(name.as_str(), "refusal" | "function_call")
                && !REASONING_FIELDS.contains(&name.as_str())
        })
}

/// Whether a held chunk carries a tool call, which a `hold_tail` window holds
/// until the response ends so its arguments are masked whole.
fn carries_tool_call(chunk: &ChatChunk) -> bool {
    chunk
        .delta
        .tool_calls
        .as_ref()
        .is_some_and(|calls| !calls.is_empty())
        || chunk
            .delta
            .extra
            .get("function_call")
            .is_some_and(|call| !call.is_null())
}

/// Walk `pending` in order within `limits` (bytes per channel): how many
/// chunks go out whole, and the bytes per channel of the one after them that
/// goes out in part, if any. Stops at a tool call when `hold_tools`.
fn walk_window_release(
    pending: &[ChatChunk],
    limits: &BTreeMap<WindowKey, usize>,
    hold_tools: bool,
) -> (usize, Option<[(WindowKey, usize); 2]>) {
    let mut used: BTreeMap<WindowKey, usize> = BTreeMap::new();
    for (i, chunk) in pending.iter().enumerate() {
        if hold_tools && carries_tool_call(chunk) {
            return (i, None);
        }
        let channels = window_channels(chunk);
        let room = |k: &WindowKey, used: &BTreeMap<_, usize>| {
            limits.get(k).copied().unwrap_or(0) - used.get(k).copied().unwrap_or(0)
        };
        if channels.iter().all(|(k, t)| t.len() <= room(k, &used)) {
            for (k, t) in channels {
                *used.entry(k).or_default() += t.len();
            }
            continue;
        }
        let part = channels.map(|(k, t)| (k, t.len().min(room(&k, &used))));
        let any = part.iter().any(|(_, n)| *n > 0);
        return (i, any.then_some(part));
    }
    (pending.len(), None)
}

/// The names other upstreams give reasoning in a delta.
const REASONING_FIELDS: [&str; 3] = ["reasoning", "reasoning_details", "reasoning_text"];

/// Take what a window release gives out from the front of `pending`: the
/// chunks it covers whole, then the front part of the chunk it splits. A
/// masked channel's text is written over the released chunks
/// ([`place_channel_texts`]).
fn take_window_release(
    pending: &mut Vec<ChatChunk>,
    release: &BTreeMap<WindowKey, Released>,
    hold_tools: bool,
) -> Vec<ChatChunk> {
    let limits = release.iter().map(|(k, r)| (*k, r.bytes)).collect();
    let (whole, split) = walk_window_release(pending, &limits, hold_tools);
    let mut out: Vec<_> = pending.drain(..whole).collect();
    if let Some(part) = split {
        let rest = &mut pending[0];
        let mut front = ChatChunk {
            provider_fields: Default::default(),
            id: rest.id.clone(),
            model: rest.model.clone(),
            choice_index: rest.choice_index,
            delta: aisix_gateway::ChatDelta {
                role: rest.delta.role.take(),
                // Reasoning comes before the text beside it.
                reasoning_content: rest.delta.reasoning_content.take(),
                reasoning_blocks: std::mem::take(&mut rest.delta.reasoning_blocks),
                extra: REASONING_FIELDS
                    .iter()
                    .filter_map(|field| rest.delta.extra.remove_entry(*field))
                    .collect(),
                ..Default::default()
            },
            finish_reason: None,
            logprobs: None,
            usage: None,
            service_tier: rest.service_tier.clone(),
            accounting_usage: None,
        };
        // The rest keeps the log probabilities of the whole chunk, so they
        // go once its front is released rewritten.
        if part
            .iter()
            .any(|(k, n)| *n > 0 && release.get(k).is_some_and(|r| r.masked.is_some()))
        {
            crate::redact::drop_chunk_logprobs(rest);
        }
        for ((_, channel), n) in part {
            if channel == ChoiceTexts::CONTENT {
                if let Some(text) = rest.delta.content.as_mut().filter(|_| n > 0) {
                    front.delta.content = Some(text.drain(..n).collect());
                }
            } else if let Some(serde_json::Value::String(text)) =
                rest.delta.extra.get_mut("refusal").filter(|_| n > 0)
            {
                front
                    .delta
                    .extra
                    .insert("refusal".into(), text.drain(..n).collect::<String>().into());
            }
        }
        out.push(front);
    }
    let masked = release
        .iter()
        .filter_map(|(k, r)| Some((*k, r.masked.clone()?)))
        .collect();
    place_channel_texts(&mut out, &masked);
    out
}

/// Write each channel's `texts` entry, the rewrite of its text in `chunks`,
/// over the chunks carrying that text, each keeping its share
/// ([`crate::sse_window::distribute`]), so it stays in place among what else
/// they carry.
pub(crate) fn place_channel_texts(chunks: &mut [ChatChunk], texts: &BTreeMap<WindowKey, String>) {
    for (key, new) in texts {
        let mut slots: Vec<(usize, &str)> = Vec::new();
        for (at, chunk) in chunks.iter().enumerate() {
            let on_key = window_channels(chunk).into_iter().find(|(k, _)| k == key);
            slots.extend(on_key.filter(|(_, t)| !t.is_empty()).map(|(_, t)| (at, t)));
        }
        let old: Vec<&str> = slots.iter().map(|(_, t)| *t).collect();
        let shares: Vec<(usize, String)> = crate::sse_window::distribute(&old, new)
            .into_iter()
            .zip(&slots)
            .filter(|(share, (_, old))| share != old)
            .map(|(share, (at, _))| (*at, share))
            .collect();
        for (at, share) in shares {
            let chunk = &mut chunks[at];
            if key.1 == ChoiceTexts::CONTENT {
                chunk.delta.content = Some(share);
            } else {
                chunk.delta.extra.insert("refusal".into(), share.into());
            }
            crate::redact::drop_chunk_logprobs(chunk);
        }
    }
}

/// What [`ChunkWindow::hold`] decided for the chunk it was handed.
pub(crate) enum WindowStep {
    /// Held; nothing to send.
    Held,
    /// A window scanned clean: send these, in order.
    Released(Vec<ChatChunk>),
    /// A window was refused: end the stream with the wire's refusal frame.
    Blocked {
        reason: String,
        guardrail_name: Option<String>,
        unavailable: Option<String>,
    },
    /// The held text outgrew the policy's `max_buffer_bytes`.
    OverCap {
        max_buffer_bytes: usize,
        fail_open: bool,
    },
}

/// The window hold over the chunks a relay holds under a
/// [`StreamOutputPolicy::Window`] chain. The relay keeps the held chunks
/// (`pending`, shared with its `BufferFull` hold), feeds every chunk's text
/// ([`Self::push_text`]), sends a chunk that [`Self::passes`]
/// at once, [`Self::hold`]s the rest and sends what a release hands back. At
/// the end of the stream it writes [`Self::held_rewrites`] over what is held
/// before its end-of-stream pass ([`Self::scan_rest`]) reads it.
pub(crate) struct ChunkWindow {
    chain: Arc<dyn Guardrail>,
    hold: WindowHold<WindowKey>,
    hold_tools: bool,
    cap: Option<(usize, bool)>,
    held: HeldBuffer,
    /// What each chunk of `pending` counts for in `held`, in the same order,
    /// so a release subtracts what went out instead of measuring what stays.
    sizes: VecDeque<HeldSize>,
    /// Serialized bytes of the held chunks, images included.
    raw: usize,
    held_calls: HeldCalls,
    /// The scan at the tool-call text's fail-open cut has run.
    cut_read: bool,
    /// Held chunks whose tool calls an observing member still reads once
    /// `cut_read`: those of the cut. Later ones go out unread.
    cut_pending: usize,
}

/// A relay's collection of tool-call text for the window scans: its own
/// cap, taken once a fail-open cut is recorded, and whether it `stopped`.
pub(crate) struct ToolTextCut<'a> {
    pub(crate) cap: &'a mut Option<(usize, bool)>,
    pub(crate) stopped: &'a mut bool,
}

/// What one held chunk counts for: its generated content, and its serialized
/// bytes with and without its images.
#[derive(Clone, Copy)]
struct HeldSize {
    content: usize,
    raw: usize,
    bounded_raw: usize,
}

impl HeldSize {
    fn of(chunk: &ChatChunk) -> Self {
        let raw = crate::held_content::chat_chunk_raw(chunk);
        Self {
            content: crate::held_content::chat_delta(&chunk.delta),
            raw,
            bounded_raw: raw.saturating_sub(crate::held_content::chat_chunk_images_raw(chunk)),
        }
    }
}

/// Each tool-call arguments piece of `chunk`, with its call's index.
fn held_arguments(chunk: &ChatChunk) -> impl Iterator<Item = (u64, &str)> {
    chunk.delta.tool_calls.iter().flatten().filter_map(|tc| {
        let args = tc.get("function")?.get("arguments")?.as_str()?;
        Some((tc.get("index").and_then(Value::as_u64).unwrap_or(0), args))
    })
}

/// What the held chunks carry of each call's arguments: the argument bytes
/// and the raw bytes of the chunks carrying them, per (choice, call).
#[derive(Default)]
struct HeldCalls(BTreeMap<WindowKey, (usize, usize)>);

impl HeldCalls {
    fn hold(&mut self, chunk: &ChatChunk, raw: usize) {
        for (index, args) in held_arguments(chunk) {
            let held = self.0.entry((chunk.choice_index, index)).or_default();
            held.0 += args.len();
            held.1 += raw;
        }
    }

    /// Undo [`Self::hold`] of a chunk that is no longer held.
    fn release(&mut self, chunk: &ChatChunk, raw: usize) {
        for (index, args) in held_arguments(chunk) {
            if let Some(held) = self.0.get_mut(&(chunk.choice_index, index)) {
                held.0 = held.0.saturating_sub(args.len());
                held.1 = held.1.saturating_sub(raw);
            }
        }
    }

    /// The held argument bytes of `calls`, and the raw bytes the raw-byte
    /// guard leaves out for them ([`crate::held_content::args_raw`]).
    fn of(&self, calls: &[WindowKey]) -> (usize, usize) {
        calls
            .iter()
            .filter_map(|k| self.0.get(k))
            .fold((0, 0), |(a, r), &(args, raw)| {
                (a + args, r + crate::held_content::args_raw(raw, args))
            })
    }
}

impl ChunkWindow {
    /// `None` unless `policy` — `chain`'s — is a window.
    pub(crate) fn new(chain: &Arc<dyn Guardrail>, policy: &StreamOutputPolicy) -> Option<Self> {
        let hold = WindowHold::new(chain, policy)?;
        Some(Self {
            chain: Arc::clone(chain),
            hold_tools: hold.holds_tail(),
            hold,
            cap: policy.hold_cap(),
            held: HeldBuffer::default(),
            sizes: VecDeque::new(),
            raw: 0,
            held_calls: HeldCalls::default(),
            cut_read: false,
            cut_pending: 0,
        })
    }

    /// Feed a chunk's text to the window scans, whether it is then held or
    /// sent.
    pub(crate) fn push_text(&mut self, chunk: &ChatChunk) {
        for (key, text) in window_channels(chunk) {
            self.hold.push(key, text);
        }
        // Some servers put a finish reason on every chunk: one that adds text
        // ends nothing.
        let adds = window_channels(chunk).iter().any(|(_, t)| !t.is_empty());
        if chunk.finish_reason.is_some() && !adds {
            self.hold.end(|(choice, _)| *choice == chunk.choice_index);
        }
    }

    /// Whether `chunk` carries nothing the guardrails read and nothing of its
    /// choice is held ahead of it in `pending`, so it goes out as it arrives.
    /// Audio and images do not while a rule may refuse them for themselves.
    pub(crate) fn passes(&self, pending: &[ChatChunk], chunk: &ChatChunk) -> bool {
        carries_no_scanned_output(chunk)
            && !(self.chain.refuses_output_without_text() && carries_unread_output(chunk))
            && self
                .hold
                .passes_unscanned(pending.iter().any(|c| c.choice_index == chunk.choice_index))
    }

    /// Serialized bytes of the chunks held right now, images included.
    pub(crate) fn held_raw(&self) -> usize {
        self.raw
    }

    fn count(&mut self, chunk: &ChatChunk, push: impl FnOnce(&mut VecDeque<HeldSize>, HeldSize)) {
        let size = HeldSize::of(chunk);
        self.raw += size.raw;
        self.held.hold(size.content, size.bounded_raw);
        self.held_calls.hold(chunk, size.bounded_raw);
        push(&mut self.sizes, size);
    }

    /// Stop counting the front chunk, whose tool calls `chunk` still carries.
    fn uncount_front(&mut self, chunk: &ChatChunk) {
        if let Some(size) = self.sizes.pop_front() {
            self.raw -= size.raw;
            self.held.release(size.content, size.bounded_raw);
            self.held_calls.release(chunk, size.bounded_raw);
        }
    }

    /// Hold `chunk` in `pending` (counted against the cap when tool calls
    /// are held too, or held behind a call still streaming), and scan
    /// whatever window is now due over the held text plus the relay's
    /// whole-scanned tool-call text, as `tool_text(stopped)` renders it for
    /// a window with the bytes of it covered (`ScanText::window_scan`), out
    /// of `tool_text_len` bytes collected as received. It is rendered only
    /// when a window is due: it reparses every call's arguments.
    /// `streaming_calls(stopped)` names the calls whose arguments are still
    /// streaming. `cut` is the relay's collection of that text. Mask counts
    /// of a release go to `counts`, monitor observations to `hits`, a bypass
    /// reason to `bypass` (when empty).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn hold(
        &mut self,
        pending: &mut Vec<ChatChunk>,
        chunk: ChatChunk,
        tool_text: impl FnOnce(bool) -> (String, usize),
        tool_text_len: usize,
        streaming_calls: impl FnOnce(bool) -> Vec<WindowKey>,
        cut: ToolTextCut<'_>,
        synth: impl Fn(String) -> ChatResponse,
        counts: &mut RedactionCounts,
        hits: &mut Vec<GuardrailMonitorHit>,
        bypass: &mut String,
    ) -> WindowStep {
        self.count(&chunk, |sizes, size| sizes.push_back(size));
        pending.push(chunk);
        let mut cut_now = false;
        if let Some((max_buffer_bytes, fail_open)) =
            self.cap.filter(|(cap, _)| self.held.exceeds(*cap))
        {
            if self.hold_tools {
                return WindowStep::OverCap {
                    max_buffer_bytes,
                    fail_open,
                };
            }
            // Behind a call whose arguments are still streaming, what is
            // held waits for the call to complete, however many windows
            // pass meanwhile, so it counts against the cap too, less that
            // call's own held pieces: the tool-call text cap bounds those.
            let calls = streaming_calls(*cut.stopped);
            let (args, args_raw) = self.held_calls.of(&calls);
            if !calls.is_empty() && self.held.exceeds_besides(args, args_raw, max_buffer_bytes) {
                if !fail_open {
                    return WindowStep::OverCap {
                        max_buffer_bytes,
                        fail_open,
                    };
                }
                // Fail-open: the call is taken as read, its arguments
                // past the cap going out unscanned as on the tool-call text
                // cap, and the text goes on by window. Every call already
                // whole is scanned before anything is released.
                *cut.stopped = true;
                *cut.cap = None;
                crate::guardrail_stream::release_output_buffer_unscanned(self.chain.as_ref());
                if bypass.is_empty() {
                    *bypass = crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned();
                }
                cut_now = true;
            }
        }
        // However tool-call text stopped collecting past a fail-open cap
        // (its own cap, or what a streaming call held back), the calls
        // already whole are scanned once, at once.
        if *cut.stopped && !self.hold_tools && !self.cut_read {
            self.cut_read = true;
            self.cut_pending = pending.len();
            cut_now = true;
        }
        if !cut_now && !self.hold.due() {
            // Once tool-call text has stopped collecting past a fail-open
            // cap, a call's events need no further scan: they go out as
            // they arrive, behind whatever text still waits for its window.
            if *cut.stopped && !self.hold_tools {
                return WindowStep::Released(self.release(pending, tool_text_len, counts));
            }
            return WindowStep::Held;
        }
        let (tool_text, covered) = tool_text(*cut.stopped);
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
                return WindowStep::Blocked {
                    reason,
                    guardrail_name,
                    unavailable,
                }
            }
            GuardrailVerdict::Bypass { reason } if bypass.is_empty() => *bypass = reason,
            _ => {}
        }
        WindowStep::Released(self.release(pending, tool_text_len, counts))
    }

    /// Release what every member has vouched for, masked, and keep the rest
    /// (and each member's overlap) for the next windows. Tool calls wait
    /// until every member has scanned their arguments.
    fn release(
        &mut self,
        pending: &mut Vec<ChatChunk>,
        tool_text_len: usize,
        counts: &mut RedactionCounts,
    ) -> Vec<ChatChunk> {
        let hold_calls = self.hold_tools || !self.hold.vouches_for_extra(tool_text_len);
        let (released, c) = self.hold.release(|limits| {
            let (whole, split) = walk_window_release(pending, limits, hold_calls);
            let mut got: BTreeMap<WindowKey, usize> = BTreeMap::new();
            for c in &pending[..whole] {
                for (k, t) in window_channels(c) {
                    *got.entry(k).or_default() += t.len();
                }
            }
            for (k, n) in split.into_iter().flatten() {
                *got.entry(k).or_default() += n;
            }
            got
        });
        crate::redact::merge_counts(counts, c);
        let held = pending.len();
        let out = take_window_release(pending, &released, hold_calls);
        if self.hold.observes_calls() {
            let read = if self.cut_read {
                self.cut_pending.min(out.len())
            } else {
                out.len()
            };
            self.hold.note_sent_calls(&call_segments(&out[..read]));
        }
        self.cut_pending = self
            .cut_pending
            .saturating_sub(held.saturating_sub(pending.len()));
        let whole = held - pending.len();
        for c in &out[..whole] {
            self.uncount_front(c);
        }
        // The next chunk went out in part: what is left of it is smaller.
        if out.len() > whole {
            self.uncount_front(&pending[0]);
            self.count(&pending[0], |sizes, size| sizes.push_front(size));
        }
        out
    }

    /// Write what a rewriting member masked and is still held over the held
    /// chunks, returning the masks applied to it, which no release reported.
    pub(crate) fn held_rewrites(&mut self, pending: &mut [ChatChunk]) -> RedactionCounts {
        let (rewritten, counts) = self.hold.held_rewrites();
        place_channel_texts(pending, &rewritten);
        counts
    }

    /// End of stream: each member scans what it has not, over the held text
    /// plus `tool_text`. `None` when no member had anything to scan.
    pub(crate) async fn scan_rest(
        &mut self,
        tool_text: &str,
        synth: impl Fn(String) -> ChatResponse,
    ) -> Option<(GuardrailVerdict, Vec<GuardrailMonitorHit>)> {
        self.hold.scan_rest(tool_text, synth).await
    }
}

/// The texts of the tool calls in `chunks`, as the end-of-stream segment
/// pass reads them.
fn call_segments(chunks: &[ChatChunk]) -> Vec<aisix_guardrails::ScanSegment> {
    let mut calls: Vec<ChatChunk> = chunks
        .iter()
        .filter(|c| c.delta.tool_calls.is_some() || c.delta.extra.contains_key("function_call"))
        .cloned()
        .collect();
    for c in &mut calls {
        c.delta.content = None;
        c.delta.extra.shift_remove("refusal");
    }
    crate::redact::collect_segments(|g| {
        crate::redact::redact_chat_chunks(g, &mut calls);
    })
}

/// Whether a held chunk carries text, which the end-of-stream segment pass
/// reads even when no window member had anything left to scan.
pub(crate) fn holds_text(pending: &[ChatChunk]) -> bool {
    pending
        .iter()
        .any(|c| window_channels(c).iter().any(|(_, t)| !t.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(delta: serde_json::Value) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            id: String::new(),
            model: String::new(),
            choice_index: 0,
            delta: serde_json::from_value(delta).unwrap(),
            finish_reason: None,
            logprobs: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }
    }

    /// Deltas of the choices interleave; each choice's text is its own.
    #[test]
    fn each_choice_has_its_content_and_calls_in_one_text() {
        let (mut content, mut calls) = (ChoiceTexts::default(), ChoiceTexts::default());
        content.push(0, ChoiceTexts::CONTENT, "hel");
        content.push(1, ChoiceTexts::CONTENT, "good");
        content.push(0, ChoiceTexts::CONTENT, "lo");
        content.push(1, ChoiceTexts::CONTENT, "bye");
        let call = |name, args| ToolCallParts {
            name,
            args,
            input: "",
        };
        calls.push_call(0, 2, call("look_up", ""));
        calls.push_call(2, 2, call("send", ""));
        calls.push_call(0, 2, call("", r#"{"q":"x"}"#));
        let texts = ChoiceTexts::joined_by_choice(&content, &calls);
        assert_eq!(texts.len(), 3);
        assert!(texts[0].starts_with("hello\nlook_up\n"), "{texts:?}");
        assert_eq!(texts[1..], ["goodbye", "send"]);
    }

    #[test]
    fn only_chunks_without_scanned_output_go_ahead_of_a_window() {
        for delta in [
            serde_json::json!({"role": "assistant"}),
            serde_json::json!({"role": "assistant", "content": "", "refusal": ""}),
            serde_json::json!({"reasoning_content": "think"}),
            serde_json::json!({"reasoning": "think", "reasoning_details": [{"text": "think"}]}),
            serde_json::json!({"reasoning_content": "think", "content": null, "refusal": null, "function_call": null}),
            serde_json::json!({"images": [{"type": "image_url"}]}),
            serde_json::json!({"audio": {"data": "AAAA"}}),
            serde_json::json!({"reasoning_content": "think", "tool_calls": []}),
        ] {
            assert!(carries_no_scanned_output(&chunk(delta.clone())), "{delta}");
        }
        for delta in [
            serde_json::json!({"content": "a"}),
            serde_json::json!({"content": "a", "audio": {"data": "AAAA"}}),
            serde_json::json!({"refusal": "no"}),
            serde_json::json!({"tool_calls": [{"index": 0}]}),
            serde_json::json!({"function_call": {"name": "f"}}),
        ] {
            assert!(!carries_no_scanned_output(&chunk(delta.clone())), "{delta}");
        }
    }

    /// Some upstreams count their tokens on every chunk; on one that carries
    /// nothing else the count follows the answer.
    #[test]
    fn reasoning_beside_running_usage_goes_ahead_of_a_window() {
        for (delta, passes) in [
            (serde_json::json!({"reasoning_content": "think"}), true),
            (serde_json::json!({}), false),
        ] {
            let mut chunk = chunk(delta);
            chunk.usage = Some(aisix_gateway::UsageStats::new(1, 2));
            assert_eq!(carries_no_scanned_output(&chunk), passes);
        }
    }

    fn released(bytes: usize, masked: Option<&str>) -> BTreeMap<WindowKey, Released> {
        let masked = masked.map(str::to_owned);
        [((0, ChoiceTexts::CONTENT), Released { bytes, masked })].into()
    }

    #[test]
    fn a_chunk_released_in_part_gives_its_reasoning_first() {
        let mut pending = vec![chunk(serde_json::json!({
            "reasoning_content": "think", "reasoning": "think", "content": "one two",
        }))];
        let out = take_window_release(&mut pending, &released(4, None), true);
        let (front, rest) = (&out[0].delta, &pending[0].delta);
        assert_eq!(front.content.as_deref(), Some("one "));
        assert_eq!(front.reasoning_content.as_deref(), Some("think"));
        assert!(front.extra.contains_key("reasoning"));
        assert_eq!(rest.content.as_deref(), Some("two"));
        assert!(rest.reasoning_content.is_none() && rest.extra.is_empty());
    }

    #[test]
    fn masked_text_stays_around_what_came_between() {
        let mut pending = vec![
            chunk(serde_json::json!({"content": "ask jane@"})),
            chunk(serde_json::json!({"content": "x.io or"})),
            chunk(serde_json::json!({"reasoning_content": "think"})),
            chunk(serde_json::json!({"content": " Bob"})),
        ];
        let out = take_window_release(&mut pending, &released(20, Some("ask [MAIL] or Bob")), true);
        let content: Vec<_> = out
            .iter()
            .filter_map(|c| c.delta.content.as_deref())
            .collect();
        assert_eq!(content, ["ask [MAIL]", " or", " Bob"]);
    }

    /// A name repeated in every delta is one name.
    #[test]
    fn a_repeated_tool_name_counts_once() {
        let mut texts = ChoiceTexts::default();
        let mut buf = crate::sse_window::ScanText::default();
        for args in ["{\"q\":", "\"x\"}"] {
            let call =
                serde_json::json!({"index": 0, "function": {"name": "look_up", "arguments": args}});
            texts.push_call(0, 2, tool_call_parts(&call));
            push_tool_call_text(&mut buf, &[call]);
        }
        let len = "look_up".len() + "{\"q\":\"x\"}".len();
        assert_eq!((texts.len(), buf.len()), (len, len));
    }
}
