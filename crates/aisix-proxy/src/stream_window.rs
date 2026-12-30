//! Window-by-window release of a streamed response under an output guardrail
//! chain whose policy is [`StreamOutputPolicy::Window`].
//!
//! [`WindowHold`] keeps the scan text per output channel (a choice's content,
//! an Anthropic content block, a Responses output part — whatever the relay
//! keys it by) and scans it member by member: each output member of the chain
//! ([`Guardrail::stream_window_members`]) scans on its own `window_size` and
//! `window_overlap_size`, so a remote member is called once per its own
//! window whatever the other members' windows are. Text goes out only once
//! every member that can refuse it has vouched for it, so a chain releases
//! at the cadence of its largest window. The relay keeps its own held events
//! and maps the decision back onto them:
//!
//! 1. [`WindowHold::push`] each channel's new text as its event is held;
//! 2. when [`WindowHold::due`], [`WindowHold::scan_due`]; a block ends the
//!    stream with nothing more released;
//! 3. otherwise [`WindowHold::release`] with a `fit` callback that says how
//!    many bytes of each channel the relay's held events can give out in
//!    order within the given limits — an event that crosses a limit is split
//!    there, one that must stay held (a tool call under `hold_tail`) stops
//!    the walk;
//! 4. emit exactly the returned byte counts per channel, the channel's text
//!    replaced by `masked` when set;
//! 5. at the end of the stream, write [`WindowHold::held_rewrites`] over the
//!    held events, then [`WindowHold::scan_rest`].
//!
//! A member vouches for what it scanned clean, a `hold_tail` member (`pii`)
//! only up to its [`Guardrail::stream_release_point`]: what follows may be a
//! value cut short, so it stays held, unjudged, and is read with the member's
//! next window, or when the response ends. A channel the relay says has ended
//! ([`WindowHold::end`]) grows no more and is judged to its end. A member
//! that cannot refuse (monitor mode) vouches for nothing and is not waited
//! for. Each member keeps its trailing `overlap` chars as context for its
//! next scan. Under `hold_tail` the relay caps what its events still hold by
//! the policy's `max_buffer_bytes` (`crate::held_content::HeldBuffer`), as
//! for `BufferFull`. An event carrying only what no output
//! guardrail reads (reasoning, audio, images) need not wait for a window ([`WindowHold::passes_unscanned`]).
//!
//! A [`WindowVouch::Rewrites`] member (a remote kind that masks) vouches short
//! of its trailing `overlap` chars as well, so all it scans is still held,
//! and its mask is kept as a rewrite of the channel's held text: offsets stay
//! those of the text as received, a release never ends inside a rewrite, and
//! the released bytes go out as rewritten. It scans the text as rewritten,
//! and only what every rewriting member before it in the chain has vouched
//! for, so rewrites compose in chain order as at the end of the stream; the
//! local masks (`pii`) apply after them, when the text is released. It does
//! not read the relay's whole-scanned text (tool-call arguments): having one
//! holds tool calls until the response ends, where the relay's segment pass
//! masks them.
//!
//! A monitored member judged by text (`WindowHold::observes_segments`) reads
//! the same way, so it reports a mask as a mask: each channel's text on its
//! own and tool calls in their parts. The relay's segment pass has it read
//! what is held when the response ends, so its windows, and a last look at
//! the end, read only what has gone out. A `keyword` or `pii` row costs no
//! call and reads the text still held with its windows too, so it sees a match
//! that is released in part when the response ends.

use std::collections::BTreeMap;
use std::sync::Arc;

use aisix_core::models::GuardrailMonitorHit;
use aisix_gateway::ChatResponse;
use aisix_guardrails::{
    Guardrail, GuardrailVerdict, RewriteSpan, ScanSegment, SegmentRole, StreamOutputPolicy,
    StreamWindowMember, WindowVouch,
};

use crate::redact::RedactionCounts;

/// One channel's part of a [`WindowHold::release`].
#[derive(Debug, PartialEq)]
pub(crate) struct Released {
    /// Bytes of the channel's held text released, from its start.
    pub(crate) bytes: usize,
    /// What those bytes read as once masked; `None` when nothing was masked
    /// and the relay emits its events' text as is.
    pub(crate) masked: Option<String>,
}

/// Bytes `start..end` of a channel's text (as received) read as `text`.
struct Rewrite {
    start: usize,
    end: usize,
    text: String,
}

/// A channel's text from `base` on; offsets elsewhere count from the
/// channel's first byte.
#[derive(Default)]
struct Channel {
    text: String,
    base: usize,
    /// End of what has been released.
    released: usize,
    /// In order, none overlapping, none released or partly released.
    rewrites: Vec<Rewrite>,
    /// Nothing more is to come on it.
    ended: bool,
}

impl Channel {
    fn end(&self) -> usize {
        self.base + self.text.len()
    }

    /// `at`, or the start of the rewrite it falls inside.
    fn snap(&self, at: usize) -> usize {
        self.rewrites
            .iter()
            .find(|r| r.start < at && at < r.end)
            .map_or(at, |r| r.start)
    }

    fn rewrites_in(&self, from: usize, to: usize) -> impl Iterator<Item = &Rewrite> {
        self.rewrites
            .iter()
            .filter(move |r| r.start >= from && r.end <= to)
    }

    /// `from..to` (neither inside a rewrite) as rewritten.
    fn view(&self, from: usize, to: usize) -> String {
        let mut out = String::with_capacity(to - from);
        let mut at = from;
        for r in self.rewrites_in(from, to) {
            out.push_str(&self.text[at - self.base..r.start - self.base]);
            out.push_str(&r.text);
            at = r.end;
        }
        out.push_str(&self.text[at - self.base..to - self.base]);
        out
    }

    /// Record that `from..to`, which read as `seen`, reads as `new`, `spans`
    /// aligning the two.
    fn rewrite(&mut self, from: usize, to: usize, spans: &[RewriteSpan], new: &str) {
        // `seen` in pieces: (raw range, view range, rewritten).
        let mut pieces: Vec<(usize, usize, usize, usize, bool)> = Vec::new();
        let (mut raw, mut at) = (from, 0);
        for r in self.rewrites_in(from, to) {
            if r.start > raw {
                pieces.push((raw, r.start, at, at + r.start - raw, false));
                at += r.start - raw;
            }
            pieces.push((r.start, r.end, at, at + r.text.len(), true));
            at += r.text.len();
            raw = r.end;
        }
        if to > raw {
            pieces.push((raw, to, at, at + to - raw, false));
        }
        // Each span widened to the earlier rewrites it touches, which it
        // replaces whole; spans that then meet join.
        let mut clusters: Vec<(usize, usize)> = Vec::new();
        for s in spans {
            let (mut vs, mut ve) = (s.from.start, s.from.end);
            for p in pieces.iter().filter(|p| p.4) {
                let touches = (p.2 < ve && p.3 > vs) || (p.2 == p.3 && vs < p.2 && p.2 < ve);
                if touches {
                    vs = vs.min(p.2);
                    ve = ve.max(p.3);
                }
            }
            match clusters.last_mut() {
                Some(last) if vs <= last.1 => last.1 = last.1.max(ve),
                _ => clusters.push((vs, ve)),
            }
        }
        // Where a view offset outside every span lands in `new`.
        let shifted = |x: usize| {
            spans
                .iter()
                .filter(|s| s.from.end <= x)
                .fold(x as isize, |acc, s| {
                    acc + s.to.len() as isize - s.from.len() as isize
                }) as usize
        };
        let raw_from = |x: usize| {
            pieces
                .iter()
                .find_map(|p| match p.4 {
                    false if p.2 <= x && x <= p.3 => Some(p.0 + x - p.2),
                    true if x == p.2 => Some(p.0),
                    _ => None,
                })
                .unwrap_or(to)
        };
        let raw_to = |x: usize| {
            pieces
                .iter()
                .rev()
                .find_map(|p| match p.4 {
                    false if p.2 <= x && x <= p.3 => Some(p.0 + x - p.2),
                    true if x == p.3 => Some(p.1),
                    _ => None,
                })
                .unwrap_or(from)
        };
        for (vs, ve) in clusters {
            let (start, end) = (raw_from(vs), raw_to(ve));
            let text = new[shifted(vs)..shifted(ve)].to_owned();
            self.rewrites.retain(|r| r.end <= start || r.start >= end);
            if text != self.text[start - self.base..end - self.base] {
                let at = self.rewrites.partition_point(|r| r.end <= start);
                self.rewrites.insert(at, Rewrite { start, end, text });
            }
        }
    }
}

/// One member's scanning state. What it scanned but not every member has
/// vouched for is still held, so a verdict it returns on that text could
/// still be applied to it before it goes out.
struct Member<K> {
    guardrail: Arc<dyn Guardrail>,
    size: usize,
    /// Scanned text kept as context for its next scan: the overlap, or half a
    /// window where the overlap is no shorter than the window, which would
    /// leave no room for new text and be due with every delta.
    keep: usize,
    vouch: WindowVouch,
    /// Per channel: where its next scan starts, where the text ended at its
    /// last one, and how far it judged that text and vouched for it.
    from: BTreeMap<K, usize>,
    scanned: BTreeMap<K, usize>,
    vouched: BTreeMap<K, usize>,
    /// Chars pushed since its last scan.
    fresh: usize,
    /// Most chars any channel kept for its next scan.
    kept: usize,
    /// Set when its last scan vouched for nothing new: its next window waits
    /// for as much new text as it keeps, so text held for long is not
    /// rescanned every window.
    backoff: usize,
    scans: usize,
    /// Bytes of the relay's whole-scanned text (`extra`) its last scan read.
    extra: usize,
    /// Texts of tool calls that went out and it has yet to read
    /// ([`WindowHold::note_sent_calls`]).
    calls: Vec<ScanSegment>,
}

impl<K: Ord + Clone> Member<K> {
    fn due(&self) -> bool {
        self.fresh
            >= self
                .size
                .saturating_sub(self.kept.min(self.keep))
                .max(self.backoff)
    }
}

pub(crate) struct WindowHold<K> {
    chain: Arc<dyn Guardrail>,
    members: Vec<Member<K>>,
    hold_tail: bool,
    channels: BTreeMap<K, Channel>,
    /// Masks a rewriting member applied, reported with the next release.
    rewritten: RedactionCounts,
    /// Set for a relay that forwards what it releases unmodified: see
    /// [`WindowHold::unmaskable`].
    unmaskable: bool,
    /// The upstream's id for this response, once the relay has seen it.
    upstream_id: String,
    /// The id every window scan of this response carries, fixed by the
    /// first one: the upstream's id when known by then, else a fresh one.
    stream_id: Option<String>,
}

impl<K: Ord + Clone> WindowHold<K> {
    /// `None` unless `policy` — `chain`'s — is a window.
    pub(crate) fn new(chain: &Arc<dyn Guardrail>, policy: &StreamOutputPolicy) -> Option<Self> {
        let StreamOutputPolicy::Window {
            size_chars,
            overlap_chars,
            hold_tail,
            ..
        } = *policy
        else {
            return None;
        };
        let mut members = chain.stream_window_members();
        if members.is_empty() {
            members.push(StreamWindowMember {
                guardrail: Arc::clone(chain),
                size_chars,
                overlap_chars,
                vouch: if hold_tail {
                    WindowVouch::ReleasePoint
                } else if chain.rewrites_stream_window() {
                    WindowVouch::Rewrites
                } else {
                    WindowVouch::Scanned
                },
            });
        }
        let hold_tail = hold_tail || members.iter().any(|m| m.vouch == WindowVouch::Rewrites);
        Some(Self {
            chain: Arc::clone(chain),
            members: members
                .into_iter()
                .map(|m| Member {
                    guardrail: m.guardrail,
                    size: m.size_chars,
                    keep: if m.overlap_chars < m.size_chars {
                        m.overlap_chars
                    } else {
                        m.size_chars / 2
                    },
                    vouch: m.vouch,
                    from: BTreeMap::new(),
                    scanned: BTreeMap::new(),
                    vouched: BTreeMap::new(),
                    fresh: 0,
                    kept: 0,
                    backoff: 0,
                    scans: 0,
                    extra: 0,
                    calls: Vec::new(),
                })
                .collect(),
            hold_tail,
            channels: BTreeMap::new(),
            rewritten: RedactionCounts::new(),
            unmaskable: false,
            upstream_id: String::new(),
            stream_id: None,
        })
    }

    /// Note the upstream's id for this response, for a relay whose scans
    /// do not carry it.
    pub(crate) fn note_upstream_id(&mut self, id: &str) {
        if self.upstream_id.is_empty() {
            self.upstream_id = id.to_owned();
        }
    }

    /// The id the window scans of this response share (a remote guardrail
    /// groups them into one session by it).
    fn stream_id(&mut self, synth: &impl Fn(String) -> ChatResponse) -> String {
        self.stream_id
            .get_or_insert_with(|| {
                let id = synth(String::new()).id;
                if !id.is_empty() {
                    id
                } else if !self.upstream_id.is_empty() {
                    self.upstream_id.clone()
                } else {
                    uuid::Uuid::new_v4().to_string()
                }
            })
            .clone()
    }

    /// For a relay that forwards the frames it releases unmodified: nothing
    /// is masked (a matching mask rule is reported as unsupported, as
    /// [`Guardrail::check_output_unmaskable_observed`] does), and each
    /// channel is scanned on its own, so text from unrelated carriers never
    /// forms one guardrail input.
    pub(crate) fn unmaskable(mut self) -> Self {
        for m in &mut self.members {
            if m.vouch == WindowVouch::Rewrites {
                m.vouch = WindowVouch::Scanned;
            }
        }
        self.hold_tail = self
            .members
            .iter()
            .any(|m| m.vouch == WindowVouch::ReleasePoint);
        self.unmaskable = true;
        self
    }

    /// Scan `guardrail` unmaskably over each of member `i`'s channel texts up
    /// to `judged` and `extra` on its own (once over nothing when all are
    /// empty).
    async fn scan_apart(
        &self,
        i: usize,
        guardrail: &Arc<dyn Guardrail>,
        judged: &BTreeMap<K, usize>,
        extra: &str,
        synth: &impl Fn(String) -> ChatResponse,
        hits: &mut Vec<GuardrailMonitorHit>,
    ) -> GuardrailVerdict {
        let m = &self.members[i];
        let mut texts: Vec<&str> = self
            .channels
            .iter()
            // One with nothing new was read by an earlier scan.
            .filter(|(k, _)| judged[*k] > m.vouched.get(k).copied().unwrap_or(0))
            .map(|(k, c)| {
                &c.text[m.from.get(k).copied().unwrap_or(0) - c.base..judged[k] - c.base]
            })
            .filter(|t| !t.is_empty())
            .collect();
        if !extra.is_empty() {
            texts.push(extra);
        }
        if texts.is_empty() {
            texts.push("");
        }
        // Readings of one carrier that agree are one guardrail input.
        let mut seen = std::collections::HashSet::new();
        texts.retain(|t| seen.insert(*t));
        let mut verdict = GuardrailVerdict::Allow;
        for t in texts {
            let (v, h) = guardrail
                .check_output_unmaskable_observed(&synth(t.to_owned()))
                .await;
            hits.extend(h);
            if v.is_block() {
                return v;
            }
            verdict = verdict.merged_with(v);
        }
        verdict
    }

    /// Whether text is held past a clean scan, and so tool-call arguments
    /// until the response ends.
    pub(crate) fn holds_tail(&self) -> bool {
        self.hold_tail
    }

    /// Whether an event carrying only reasoning, audio or images goes out as
    /// it arrives. Output guardrails neither scan nor mask those, so holding
    /// it protects nothing; it waits only behind text of its own choice (or
    /// message) still held, `held_ahead`, so the order within it holds.
    pub(crate) fn passes_unscanned(&self, held_ahead: bool) -> bool {
        !held_ahead
    }

    pub(crate) fn push(&mut self, key: K, text: &str) {
        if !text.is_empty() {
            let chars = text.chars().count();
            for m in &mut self.members {
                m.fresh += chars;
            }
            self.append(key, text);
        }
    }

    fn append(&mut self, key: K, text: &str) {
        let channel = self.channels.entry(key).or_default();
        channel.text.push_str(text);
        channel.ended = false;
    }

    /// Note that the channels `ended` names grow no more: once a member has
    /// read such a channel to its end, none of it is held for what might
    /// follow.
    pub(crate) fn end(&mut self, ended: impl Fn(&K) -> bool) {
        for (k, c) in &mut self.channels {
            c.ended |= ended(k);
        }
    }

    /// [`Self::push`] text that is another reading of text already pushed
    /// for this event: held and scanned, but not counted toward a window.
    pub(crate) fn push_again(&mut self, key: K, text: &str) {
        if !text.is_empty() {
            self.append(key, text);
        }
    }

    /// Drop the channels `ended` names whose text every member has scanned and
    /// the relay has released: nothing more continues them, so they are not
    /// kept as context.
    pub(crate) fn retire(&mut self, ended: impl Fn(&K) -> bool) {
        let members = &mut self.members;
        self.channels.retain(|k, c| {
            let settled = ended(k)
                && c.released == c.end()
                && members
                    .iter()
                    .all(|m| m.vouched.get(k).copied().unwrap_or(0) == c.end());
            if settled {
                for m in members.iter_mut() {
                    m.from.remove(k);
                    m.scanned.remove(k);
                    m.vouched.remove(k);
                }
            }
            !settled
        });
    }

    /// Whether a channel `named` matches is still kept.
    pub(crate) fn holds(&self, named: impl Fn(&K) -> bool) -> bool {
        self.channels.keys().any(named)
    }

    /// Whether some member's window is due: as much new text as its window
    /// holds beyond the context it kept from its last scan.
    pub(crate) fn due(&self) -> bool {
        (0..self.members.len()).any(|i| self.member_due(i))
    }

    fn member_due(&self, i: usize) -> bool {
        let m = &self.members[i];
        if self.observes_segments(i) && !m.guardrail.moderates_segments() {
            return !m.calls.is_empty() || m.due();
        }
        if self.observes_segments(i) {
            let gone: usize = self
                .channels
                .iter()
                .map(|(k, c)| {
                    let from = m.scanned.get(k).copied().unwrap_or(0).max(c.base);
                    c.text[from - c.base..c.released.max(from) - c.base]
                        .chars()
                        .count()
                })
                .sum();
            return !m.calls.is_empty()
                || gone > 0 && gone >= m.size.saturating_sub(m.kept.min(m.keep));
        }
        m.due()
            && (m.vouch != WindowVouch::Rewrites
                || self
                    .channels
                    .keys()
                    .any(|k| self.scan_end(i, k) > m.scanned.get(k).copied().unwrap_or(0)))
    }

    /// Where member `i`'s scan of channel `k` ends: the channel's end, and
    /// for a rewriting member no further than every rewriting member before
    /// it has vouched.
    fn scan_end(&self, i: usize, k: &K) -> usize {
        let end = self.channels[k].end();
        if self.members[i].vouch != WindowVouch::Rewrites {
            return end;
        }
        self.members[..i]
            .iter()
            .filter(|m| m.vouch == WindowVouch::Rewrites)
            .map(|m| m.vouched.get(k).copied().unwrap_or(0))
            .fold(end, usize::min)
    }

    /// Whether member `i` only observes and is judged text by text: the
    /// joined text does not say which part of it a mask can be placed on.
    fn observes_segments(&self, i: usize) -> bool {
        let m = &self.members[i];
        let g = &m.guardrail;
        let by_text = g.moderates_segments() || g.checks_local_segments();
        !self.unmaskable && m.vouch == WindowVouch::Observes && by_text
    }

    /// Whether member `i` is a local kind that [`Self::observes_segments`].
    fn observes_sent_text(&self, i: usize) -> bool {
        self.observes_segments(i) && !self.members[i].guardrail.moderates_segments()
    }

    /// The text member `i` judged before and reads again as context, of the
    /// channels `read` names: a match within it is counted already.
    fn context(&self, i: usize, read: impl Fn(&K, &Channel) -> bool) -> Vec<String> {
        let m = &self.members[i];
        (self.channels.iter())
            .filter(|(k, c)| read(k, c))
            .filter_map(|(k, c)| {
                let (from, vouched) = (*m.from.get(k)?, *m.vouched.get(k)?);
                (from < vouched).then(|| c.text[from - c.base..vouched - c.base].to_owned())
            })
            .collect()
    }

    /// How far member `i` can judge each channel's text: to its end, but for
    /// text a `pii` match could still grow into, where a number cut short
    /// reads as another. A local kind that only observes text by text judges
    /// what has gone out: the relay's segment pass reads what is held when the
    /// response ends, and would count it again.
    fn judged(&self, i: usize) -> BTreeMap<K, usize> {
        let m = &self.members[i];
        let grows = matches!(m.vouch, WindowVouch::ReleasePoint | WindowVouch::Observes);
        let sent_only = self.observes_sent_text(i);
        self.channels
            .iter()
            .map(|(k, c)| {
                let upto = if sent_only {
                    c.released - c.base
                } else {
                    c.text.len()
                };
                let point = if grows && !(c.ended && upto == c.text.len()) {
                    m.guardrail.stream_release_point(&c.text, upto)
                } else {
                    upto
                };
                (k.clone(), c.base + point)
            })
            .collect()
    }

    fn ends(&self) -> BTreeMap<K, usize> {
        self.channels
            .iter()
            .map(|(k, c)| (k.clone(), c.end()))
            .collect()
    }

    /// What member `i` scans next: each channel's text from where its next
    /// scan starts up to `judged`, one per line, then `extra`.
    fn member_text(&self, i: usize, judged: &BTreeMap<K, usize>, extra: &str) -> String {
        let m = &self.members[i];
        let mut parts: Vec<&str> = self
            .channels
            .iter()
            .map(|(k, c)| {
                let from = m.from.get(k).copied().unwrap_or(0);
                &c.text[from - c.base..judged[k].max(from) - c.base]
            })
            .filter(|t| !t.is_empty())
            .collect();
        if !extra.is_empty() {
            parts.push(extra);
        }
        parts.join("\n")
    }

    /// Scan every member whose window is due, in chain order, on its own
    /// text plus `extra` (text the relay scans whole on every window, such
    /// as tool-call arguments), `synth` building the response it reads.
    /// `extra_len` counts the bytes, of those the relay collected for
    /// `extra` as received, that `extra` covers ([`Self::vouches_for_extra`]
    /// compares it with all of them): a call still streaming is not read
    /// yet, so the events carrying it wait for a scan that reads it whole.
    /// Stops at the first block; otherwise a bypass, if any, is the
    /// verdict. `None` when no member was due.
    pub(crate) async fn scan_due(
        &mut self,
        extra: &str,
        extra_len: usize,
        synth: impl Fn(String) -> ChatResponse,
    ) -> Option<(GuardrailVerdict, Vec<GuardrailMonitorHit>)> {
        self.scan(extra, extra_len, synth, false).await
    }

    /// [`Self::scan_due`], and every member that can refuse and has not
    /// read `extra_len` bytes of `extra` scans now, due or not: the relay
    /// is about to release the events carrying them.
    pub(crate) async fn scan_for_extra(
        &mut self,
        extra: &str,
        extra_len: usize,
        synth: impl Fn(String) -> ChatResponse,
    ) -> Option<(GuardrailVerdict, Vec<GuardrailMonitorHit>)> {
        self.scan(extra, extra_len, synth, true).await
    }

    async fn scan(
        &mut self,
        extra: &str,
        extra_len: usize,
        synth: impl Fn(String) -> ChatResponse,
        for_extra: bool,
    ) -> Option<(GuardrailVerdict, Vec<GuardrailMonitorHit>)> {
        let due: Vec<usize> = (0..self.members.len())
            .filter(|&i| {
                let m = &self.members[i];
                self.member_due(i)
                    || (for_extra
                        && m.extra < extra_len
                        && !matches!(m.vouch, WindowVouch::Observes | WindowVouch::Rewrites))
            })
            .collect();
        if due.is_empty() {
            return None;
        }
        let stream_id = self.stream_id(&synth);
        let synth = |text: String| ChatResponse {
            id: stream_id.clone(),
            ..synth(text)
        };
        let mut verdict = GuardrailVerdict::Allow;
        let mut hits = Vec::new();
        for i in due {
            let guardrail = Arc::clone(&self.members[i].guardrail);
            if self.members[i].vouch == WindowVouch::Rewrites {
                let v = self
                    .scan_rewriting(i, &guardrail, &stream_id, &mut hits)
                    .await;
                if v.is_block() {
                    return Some((v, hits));
                }
                verdict = verdict.merged_with(v);
                continue;
            }
            let judged = self.judged(i);
            let v = if self.unmaskable {
                self.scan_apart(i, &guardrail, &judged, extra, &synth, &mut hits)
                    .await
            } else if self.observes_segments(i) {
                if !guardrail.moderates_segments() {
                    let v = self.observe_window(i, judged, &mut hits);
                    verdict = verdict.merged_with(v);
                }
                let v = self.observe_sent(i, &stream_id, false, &mut hits).await;
                verdict = verdict.merged_with(v);
                continue;
            } else {
                let resp = synth(self.member_text(i, &judged, extra));
                let (v, h) = guardrail.check_output_observed(&resp).await;
                hits.extend(h);
                v
            };
            if v.is_block() {
                return Some((v, hits));
            }
            verdict = verdict.merged_with(v);
            let ends = self.ends();
            self.scanned(i, ends, judged);
            self.members[i].extra = extra_len;
        }
        Some((verdict, hits))
    }

    /// Each channel's text that has gone out and member `i` has not judged,
    /// with the context it keeps. A local kind reads on into the text still
    /// held, so a match released in part reads whole.
    fn unread(&self, i: usize) -> Vec<String> {
        let m = &self.members[i];
        self.channels
            .iter()
            .filter(|(k, c)| self.is_unread(i, k, c))
            .map(|(k, c)| {
                let to = if m.guardrail.moderates_segments() {
                    c.released
                } else {
                    c.end()
                };
                c.text[m.from.get(k).copied().unwrap_or(0) - c.base..to - c.base].to_owned()
            })
            .collect()
    }

    /// Whether text of channel `k` has gone out that member `i` has not
    /// judged, or a local kind has judged only without the held text after it.
    fn is_unread(&self, i: usize, k: &K, c: &Channel) -> bool {
        let m = &self.members[i];
        let at = |points: &BTreeMap<K, usize>| points.get(k).copied().unwrap_or(0);
        c.released > at(&m.vouched)
            || !m.guardrail.moderates_segments() && c.end() > c.released && c.released > at(&m.from)
    }

    /// Whether something has gone out that member `i` has not read.
    fn member_unread(&self, i: usize) -> bool {
        !self.members[i].calls.is_empty() || !self.unread(i).is_empty()
    }

    /// Whether a member reads the tool calls that go out before the response
    /// ends ([`Self::note_sent_calls`]).
    pub(crate) fn observes_calls(&self) -> bool {
        !self.hold_tail && (0..self.members.len()).any(|i| self.observes_segments(i))
    }

    /// The texts of the tool calls that just went out, each in its role.
    pub(crate) fn note_sent_calls(&mut self, calls: &[ScanSegment]) {
        for i in 0..self.members.len() {
            if self.observes_segments(i) {
                self.members[i].calls.extend_from_slice(calls);
            }
        }
    }

    /// Have member `i`, a local kind that [`Self::observes_segments`], read
    /// each channel's text up to `judged` when its window is due.
    fn observe_window(
        &mut self,
        i: usize,
        judged: BTreeMap<K, usize>,
        hits: &mut Vec<GuardrailMonitorHit>,
    ) -> GuardrailVerdict {
        let m = &self.members[i];
        if !m.due() {
            return GuardrailVerdict::Allow;
        }
        let texts = self
            .channels
            .iter()
            .map(|(k, c)| {
                let from = m.from.get(k).copied().unwrap_or(0);
                c.text[from - c.base..judged[k].max(from) - c.base].to_owned()
            })
            .filter(|t| !t.is_empty())
            .collect();
        let context = self.context(i, |_, _| true);
        let (v, mut h) = check_local_texts(m.guardrail.as_ref(), texts, context);
        hits.append(&mut h);
        let ends = self.ends();
        self.scanned(i, ends, judged);
        v
    }

    /// Have member `i`, which [`Self::observes_segments`], read what has gone
    /// out and it has not read: tool calls, and text, which a local kind reads
    /// with its windows and only the `last` of here.
    async fn observe_sent(
        &mut self,
        i: usize,
        stream_id: &str,
        last: bool,
        hits: &mut Vec<GuardrailMonitorHit>,
    ) -> GuardrailVerdict {
        let guardrail = Arc::clone(&self.members[i].guardrail);
        let mut verdict = GuardrailVerdict::Allow;
        // The relay's segment pass counts the text still held.
        let held = (self.channels.iter())
            .filter(|(k, c)| self.is_unread(i, k, c) && c.end() > c.released)
            .map(|(_, c)| c.text[c.released - c.base..].to_owned());
        let counted: Vec<String> = held
            .chain(self.context(i, |k, c| self.is_unread(i, k, c)))
            .collect();
        let texts = if last || guardrail.moderates_segments() {
            self.unread(i)
        } else {
            Vec::new()
        };
        if !texts.is_empty() {
            if guardrail.moderates_segments() {
                let mut outcome = guardrail.moderate_output_window(&texts, stream_id).await;
                hits.append(&mut outcome.monitor_hits);
                verdict = outcome.verdict;
            } else {
                let (v, mut h) = check_local_texts(guardrail.as_ref(), texts, counted);
                hits.append(&mut h);
                verdict = v;
            }
            let ends: BTreeMap<K, usize> = self
                .channels
                .iter()
                .map(|(k, c)| (k.clone(), c.released))
                .collect();
            self.scanned(i, ends.clone(), ends);
        }
        let calls = std::mem::take(&mut self.members[i].calls);
        if !calls.is_empty() {
            let v = crate::redact::moderate_body_local_given(
                guardrail.as_ref(),
                crate::redact::Direction::Output,
                None,
                GuardrailVerdict::Allow,
                &mut RedactionCounts::new(),
                hits,
                Some(calls),
                |_| RedactionCounts::new(),
            )
            .await;
            verdict = verdict.merged_with(v);
        }
        verdict
    }

    /// Scan rewriting member `i` over each channel's text as rewritten, and
    /// keep its mask as a rewrite of it.
    async fn scan_rewriting(
        &mut self,
        i: usize,
        guardrail: &Arc<dyn Guardrail>,
        stream_id: &str,
        hits: &mut Vec<GuardrailMonitorHit>,
    ) -> GuardrailVerdict {
        let mut spans: Vec<(K, usize, usize)> = Vec::new();
        let mut ends = BTreeMap::new();
        for (k, c) in &self.channels {
            let to = self.scan_end(i, k);
            let from = c.snap(
                self.members[i]
                    .from
                    .get(k)
                    .copied()
                    .unwrap_or(0)
                    .max(c.base),
            );
            ends.insert(k.clone(), to.max(from));
            if to > from {
                spans.push((k.clone(), from, to));
            }
        }
        let texts: Vec<String> = spans
            .iter()
            .map(|(k, from, to)| self.channels[k].view(*from, *to))
            .collect();
        let mut verdict = GuardrailVerdict::Allow;
        if !texts.is_empty() {
            let mut outcome = guardrail
                .moderate_output_window(&texts, stream_id)
                .await
                .release_unaligned(&texts);
            hits.append(&mut outcome.monitor_hits);
            if outcome.verdict.is_block() {
                return outcome.verdict;
            }
            if let Some(masked) = outcome.masked {
                // The chain refuses this; a guardrail handed out on its own
                // is held to the same.
                if masked.len() != texts.len() {
                    return GuardrailVerdict::block("mask cannot be written back");
                }
                for ((k, from, to), (seen, new)) in spans.iter().zip(texts.iter().zip(&masked)) {
                    // `release_unaligned` left only rewrites that align.
                    let aligned = aisix_guardrails::align_rewrite(seen, new).unwrap_or_default();
                    if !aligned.is_empty() {
                        self.channels
                            .get_mut(k)
                            .expect("scanned channel")
                            .rewrite(*from, *to, &aligned, new);
                    }
                }
                crate::redact::merge_counts(&mut self.rewritten, outcome.counts);
            }
            verdict = outcome.verdict;
        }
        self.scanned(i, ends, BTreeMap::new());
        verdict
    }

    /// End of stream: every member scans what it has not, as
    /// [`Guardrail::check_output_non_segment_observed`] (the relay's segment
    /// pass covers the rest). A member that has scanned before and has
    /// nothing new is not consulted. `None` when no member was.
    pub(crate) async fn scan_rest(
        &mut self,
        extra: &str,
        synth: impl Fn(String) -> ChatResponse,
    ) -> Option<(GuardrailVerdict, Vec<GuardrailMonitorHit>)> {
        // A guardrail that sends a session id on this pass sends the one
        // the windows shared.
        let stream_id = self.stream_id.clone();
        let synth = |text: String| {
            let resp = synth(text);
            match &stream_id {
                Some(id) => ChatResponse {
                    id: id.clone(),
                    ..resp
                },
                None => resp,
            }
        };
        let mut consulted = false;
        let mut verdict = GuardrailVerdict::Allow;
        let mut hits = Vec::new();
        for i in 0..self.members.len() {
            if self.observes_segments(i) {
                let id = stream_id.as_deref().unwrap_or_default();
                consulted |= self.member_unread(i);
                let v = self.observe_sent(i, id, true, &mut hits).await;
                verdict = verdict.merged_with(v);
            }
            let ends = self.ends();
            let m = &self.members[i];
            // What a mask rule held unjudged: no segment pass reads it for a
            // relay that cannot mask.
            let unjudged = self.unmaskable
                && ends
                    .iter()
                    .any(|(k, end)| *end > m.vouched.get(k).copied().unwrap_or(0));
            if m.scans > 0 && m.fresh == 0 && extra.is_empty() && !unjudged {
                continue;
            }
            consulted = true;
            let v = if self.unmaskable {
                let guardrail = Arc::clone(&m.guardrail);
                self.scan_apart(i, &guardrail, &ends, extra, &synth, &mut hits)
                    .await
            } else {
                let resp = synth(self.member_text(i, &ends, extra));
                let (v, h) = m.guardrail.check_output_non_segment_observed(&resp).await;
                hits.extend(h);
                v
            };
            if v.is_block() {
                return Some((v, hits));
            }
            verdict = verdict.merged_with(v);
        }
        consulted.then_some((verdict, hits))
    }

    /// Whether any member has scanned a window.
    pub(crate) fn scanned_any(&self) -> bool {
        self.members.iter().any(|m| m.scans > 0)
    }

    /// Whether every member that can refuse has scanned `extra_len` bytes of
    /// the relay's whole-scanned text — the events carrying it (tool calls)
    /// may go out only then, since a member scans it on its own window.
    pub(crate) fn vouches_for_extra(&self, extra_len: usize) -> bool {
        self.members
            .iter()
            .filter(|m| m.vouch != WindowVouch::Observes)
            .all(|m| m.extra >= extra_len)
    }

    /// The held text of each channel a rewriting member masked, as
    /// rewritten, for the relay to write over its held events at the end of
    /// the stream; and the masks applied to it, which no release reported.
    pub(crate) fn held_rewrites(&mut self) -> (BTreeMap<K, String>, RedactionCounts) {
        let views = self
            .channels
            .iter()
            .filter(|(_, c)| !c.rewrites.is_empty())
            .map(|(k, c)| (k.clone(), c.view(c.released, c.end())))
            .collect();
        (views, std::mem::take(&mut self.rewritten))
    }

    /// Record a clean scan of member `i` over each channel's text up to
    /// `ends`, of which it `judged` the text up to there.
    fn scanned(&mut self, i: usize, ends: BTreeMap<K, usize>, judged: BTreeMap<K, usize>) {
        let sent_only = self.observes_sent_text(i);
        let m = &mut self.members[i];
        let mut advanced = false;
        let mut kept = 0;
        let mut unscanned = 0;
        for (k, c) in &self.channels {
            let end = ends.get(k).copied().unwrap_or(c.base);
            let seen = &c.text[..end - c.base];
            let vouched = match m.vouch {
                WindowVouch::Rewrites if c.ended && end == c.end() => end,
                WindowVouch::Rewrites => c.snap(c.base + tail_start(seen, m.keep)),
                _ => judged.get(k).copied().unwrap_or(end),
            };
            advanced |= vouched > m.vouched.get(k).copied().unwrap_or(0);
            // What has ended needs no context, and one cut anywhere would show
            // a value's tail as a value.
            let from = if c.ended && vouched == c.end() {
                vouched
            } else if sent_only {
                // Its next scan starts where this one stopped judging, which
                // can be within a match.
                c.base + tail_start(&c.text[..vouched - c.base], m.keep)
            } else {
                vouched.min(c.base + tail_start(seen, m.keep))
            };
            kept = kept.max(c.text[from - c.base..end - c.base].chars().count());
            unscanned += c.text[end - c.base..].chars().count();
            m.vouched.insert(k.clone(), vouched);
            m.scanned.insert(k.clone(), end);
            m.from.insert(k.clone(), from);
        }
        m.kept = kept;
        m.fresh = unscanned;
        m.backoff = if advanced { 0 } else { kept };
        m.scans += 1;
    }

    /// How far channel `k` may go out, at most `upto` bytes of its held
    /// text: no further than every vouching member scanned, as far as each
    /// rewriting member vouched, at a point each `hold_tail` member clears
    /// within what it scanned, and never inside a rewrite; all of a channel
    /// that has ended, once every member has read it to its end.
    fn allowed(&self, k: &K, upto: usize) -> usize {
        let c = &self.channels[k];
        let mut p = self
            .members
            .iter()
            .filter(|m| m.vouch != WindowVouch::Observes)
            .map(|m| match m.vouch {
                WindowVouch::Rewrites => m.vouched.get(k).copied().unwrap_or(0),
                _ => m.scanned.get(k).copied().unwrap_or(0),
            })
            .fold(c.released + upto, usize::min);
        // A point one member clears may split another's match: settle on one
        // every member clears. Points only move back, so this ends.
        loop {
            let before = p;
            p = c.snap(p);
            for m in self
                .members
                .iter()
                .filter(|m| m.vouch == WindowVouch::ReleasePoint)
            {
                if p <= c.released {
                    return 0;
                }
                let end = c.end();
                if c.ended && p == end && m.vouched.get(k) == Some(&end) {
                    continue;
                }
                let seen = &c.text[..m.scanned.get(k).copied().unwrap_or(0) - c.base];
                p = p.min(c.base + m.guardrail.stream_release_point(seen, p - c.base));
            }
            if p == before {
                return p.saturating_sub(c.released);
            }
        }
    }

    /// Release what every member has vouched for; see the module docs for
    /// `fit`. Returns the bytes to emit per channel and the mask counts.
    pub(crate) fn release(
        &mut self,
        mut fit: impl FnMut(&BTreeMap<K, usize>) -> BTreeMap<K, usize>,
    ) -> (BTreeMap<K, Released>, RedactionCounts) {
        let mut limits: BTreeMap<K, usize> = self
            .channels
            .iter()
            .map(|(k, c)| (k.clone(), self.allowed(k, c.end() - c.released)))
            .collect();
        // What the relay can give out in order may stop short of a limit —
        // at a point the members did not clear. Pull that channel back to a
        // point they do clear and ask again; limits only shrink, so this
        // ends, at worst with nothing released.
        loop {
            let got = fit(&limits);
            let mut settled = true;
            for (k, limit) in limits.iter_mut() {
                let g = got.get(k).copied().unwrap_or(0);
                if g < *limit {
                    *limit = self.allowed(k, g);
                    settled = false;
                }
            }
            if settled {
                break;
            }
        }
        let redacts = !self.unmaskable && self.chain.redacts_output();
        let mut counts = std::mem::take(&mut self.rewritten);
        let mut out = BTreeMap::new();
        for (k, bytes) in limits {
            let c = self.channels.get_mut(&k).expect("limit per channel");
            let (from, to) = (c.released, c.released + bytes);
            let rewritten = c.rewrites_in(from, to).next().is_some();
            let text = c.view(from, to);
            let masked = match (redacts && bytes > 0)
                .then(|| self.chain.redact_output_text(&text))
                .flatten()
            {
                Some(r) => {
                    crate::redact::merge_counts(&mut counts, r.counts);
                    Some(r.text)
                }
                None => rewritten.then_some(text),
            };
            c.released = to;
            c.rewrites.retain(|r| r.start >= to);
            // Drop what is out and no member reads again.
            let base = self
                .members
                .iter()
                .map(|m| m.from.get(&k).copied().unwrap_or(0))
                .fold(c.released, usize::min);
            c.text.drain(..base - c.base);
            c.base = base;
            out.insert(k, Released { bytes, masked });
        }
        (out, counts)
    }
}

/// Check each of `texts` on its own; what `counted` holds is counted elsewhere.
fn check_local_texts(
    guardrail: &dyn Guardrail,
    texts: Vec<String>,
    counted: Vec<String>,
) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
    let segments = |texts: Vec<String>| -> Vec<ScanSegment> {
        (texts.into_iter())
            .map(|text| ScanSegment {
                text,
                role: SegmentRole::Rewritable,
                in_latest_turn: true,
                message: aisix_guardrails::MessageRef::default(),
            })
            .collect()
    };
    guardrail.check_local_segments_besides(&segments(texts), &segments(counted), false)
}

/// Byte offset of the last `chars` chars of `text` (0 when shorter).
fn tail_start(text: &str, chars: usize) -> usize {
    if chars == 0 {
        return text.len();
    }
    text.char_indices()
        .rev()
        .nth(chars - 1)
        .map_or(0, |(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use aisix_core::models::GuardrailHookPoint;
    use aisix_guardrails::{
        builtin_rule, GuardrailChain, PiiAction, PiiGuardrail, SegmentsOutcome,
    };
    use async_trait::async_trait;

    /// A remote-style member: block-only, on its own window, counting calls.
    struct Remote {
        size: usize,
        overlap: usize,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Guardrail for Remote {
        fn name(&self) -> &'static str {
            "remote"
        }
        fn stream_output_policy(&self) -> StreamOutputPolicy {
            StreamOutputPolicy::Window {
                size_chars: self.size,
                overlap_chars: self.overlap,
                max_buffer_bytes: 1 << 20,
                on_exceeded_fail_open: false,
                hold_tail: false,
            }
        }
        async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if resp.guardrail_output_text().contains("bomb") {
                GuardrailVerdict::block("bomb")
            } else {
                GuardrailVerdict::Allow
            }
        }
    }

    fn remote(size: usize, overlap: usize) -> (Arc<dyn Guardrail>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let g = Remote {
            size,
            overlap,
            calls: Arc::clone(&calls),
        };
        (Arc::new(g), calls)
    }

    /// A remote-style member that masks on its own window, rewriting `from`
    /// as `to`; `None` for `to` answers a rewrite that adds text ahead of
    /// what it was given.
    struct Masker {
        size: usize,
        overlap: usize,
        from: &'static str,
        to: Option<&'static str>,
        seen: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl Guardrail for Masker {
        fn name(&self) -> &'static str {
            "masker"
        }
        fn stream_output_policy(&self) -> StreamOutputPolicy {
            StreamOutputPolicy::Window {
                size_chars: self.size,
                overlap_chars: self.overlap,
                max_buffer_bytes: 1 << 20,
                on_exceeded_fail_open: false,
                hold_tail: false,
            }
        }
        async fn check_output(&self, _resp: &ChatResponse) -> GuardrailVerdict {
            GuardrailVerdict::Allow
        }
        fn moderates_segments(&self) -> bool {
            true
        }
        fn rewrites_stream_window(&self) -> bool {
            true
        }
        async fn moderate_output_segments(&self, texts: &[String]) -> SegmentsOutcome {
            self.seen.lock().unwrap().extend(texts.iter().cloned());
            if !texts.iter().any(|t| t.contains(self.from)) {
                return SegmentsOutcome::allow();
            }
            let masked = texts
                .iter()
                .map(|t| match self.to {
                    Some(to) => t.replace(self.from, to),
                    None => format!("earlier text {t}"),
                })
                .collect();
            SegmentsOutcome {
                verdict: GuardrailVerdict::Allow,
                masked: Some(masked),
                counts: [(self.name().to_owned(), 1)].into(),
                slot_counts: Vec::new(),
                unplaced: None,
                monitor_hits: Vec::new(),
            }
        }
    }

    fn masker(
        size: usize,
        overlap: usize,
        from: &'static str,
        to: Option<&'static str>,
    ) -> (Arc<dyn Guardrail>, Arc<std::sync::Mutex<Vec<String>>>) {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let g = Masker {
            size,
            overlap,
            from,
            to,
            seen: Arc::clone(&seen),
        };
        (Arc::new(g), seen)
    }

    /// The client's text: each release's masked text, or the held text's
    /// bytes as received.
    fn emitted(received: &str, released: &[Released]) -> String {
        let mut at = 0;
        let mut out = String::new();
        for r in released {
            match &r.masked {
                Some(m) => out.push_str(m),
                None => out.push_str(&received[at..at + r.bytes]),
            }
            at += r.bytes;
        }
        out
    }

    fn pii(size: usize, overlap: usize) -> Arc<dyn Guardrail> {
        Arc::new(
            PiiGuardrail::new(
                vec![builtin_rule("email", PiiAction::Mask).unwrap()],
                GuardrailHookPoint::Output,
                1 << 20,
                false,
            )
            .with_stream_window(size, overlap),
        )
    }

    fn hold(chain: Arc<dyn Guardrail>) -> WindowHold<u32> {
        let policy = chain.stream_output_policy();
        WindowHold::new(&chain, &policy).unwrap()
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

    /// What the first member scans next.
    fn unread(w: &WindowHold<u32>) -> String {
        w.member_text(0, &w.ends(), "")
    }

    /// Scan what is due and release all the relay can give out.
    async fn step(w: &mut WindowHold<u32>) -> BTreeMap<u32, Released> {
        let (verdict, _) = w.scan_due("", 0, synth).await.expect("a member is due");
        assert!(!verdict.is_block());
        w.release(|l| l.clone()).0
    }

    #[tokio::test]
    async fn without_hold_tail_everything_scanned_goes_and_the_overlap_stays_as_context() {
        let (g, _) = remote(10, 3);
        let mut w = hold(g);
        w.push(0, "abcdefghij");
        assert!(w.due());
        let out = step(&mut w).await;
        assert_eq!(
            out[&0],
            Released {
                bytes: 10,
                masked: None
            }
        );
        assert_eq!(unread(&w), "hij");
        w.push(0, "klmnop");
        assert!(!w.due());
        w.push(0, "q");
        assert!(w.due());
    }

    #[tokio::test]
    async fn a_short_channel_keeps_its_text_across_a_window_another_filled() {
        let (g, _) = remote(10, 4);
        let mut w = hold(g);
        w.push(0, "b");
        w.push(1, &"x".repeat(10));
        step(&mut w).await;
        w.push(0, "omb");
        assert!(unread(&w).contains("bomb"), "{}", unread(&w));
    }

    /// Apart scans: a carrier that ended is neither scanned again nor kept,
    /// and one still held or unscanned stays.
    #[tokio::test]
    async fn an_ended_channel_is_scanned_once_and_then_dropped() {
        let (g, calls) = remote(10, 4);
        let mut w = hold(g).unmaskable();
        for key in 0..3 {
            w.push(key, "0123456789");
            step(&mut w).await;
            w.retire(|k| *k < 2);
            // One call per window: the carriers already read are not re-sent.
            assert_eq!(calls.load(Ordering::SeqCst), key as usize + 1);
            assert_eq!(w.holds(|k| *k == key), key == 2);
        }
        w.push(0, "bo");
        w.retire(|_| true);
        assert!(w.holds(|k| *k == 0), "unscanned text is kept");
        w.push(0, "mb");
        let (verdict, _) = w.scan_rest("", synth).await.expect("text is left");
        assert!(verdict.is_block());
    }

    #[tokio::test]
    async fn hold_tail_masks_a_match_split_across_windows_whole() {
        let mut w = hold(pii(16, 4));
        w.push(0, "write to jane.doe@exa");
        let (out, counts) = {
            w.scan_due("", 0, synth).await.unwrap();
            w.release(|l| l.clone())
        };
        // The unfinished address is held, not released in part.
        assert_eq!(
            out[&0],
            Released {
                bytes: "write to ".len(),
                masked: None
            }
        );
        assert!(counts.is_empty());
        assert_eq!(unread(&w), "jane.doe@exa");
        w.push(0, "mple.com, thanks a lot");
        w.scan_due("", 0, synth).await.unwrap();
        let (out, counts) = w.release(|l| l.clone());
        assert_eq!(
            out[&0],
            Released {
                bytes: "jane.doe@example.com, thanks a".len(),
                masked: Some("[EMAIL_REDACTED], thanks a".into()),
            }
        );
        assert_eq!(counts.get("email"), Some(&1));
    }

    #[tokio::test]
    async fn a_window_that_vouches_for_nothing_waits_for_as_much_new_text_as_is_held() {
        let mut w = hold(pii(16, 4));
        w.push(0, &"t".repeat(40));
        assert_eq!(step(&mut w).await[&0].bytes, 0);
        w.push(0, &"t".repeat(39));
        assert!(!w.due());
        w.push(0, "t");
        assert!(w.due());
    }

    #[tokio::test]
    async fn a_channel_the_relay_cannot_reach_is_pulled_back_to_a_point_the_members_clear() {
        let mut w = hold(pii(16, 0));
        w.push(0, "aa bb@cc.dd ee ");
        w.push(1, "x");
        w.scan_due("", 0, synth).await.unwrap();
        // The relay stops channel 0 inside the address: nothing of it goes.
        let (out, _) = w.release(|l| {
            l.iter()
                .map(|(k, v)| (*k, if *k == 0 { (*v).min(5) } else { *v }))
                .collect()
        });
        assert_eq!(out[&0].bytes, 3);
    }

    #[tokio::test]
    async fn each_member_scans_on_its_own_window_and_text_waits_for_both() {
        let (r, calls) = remote(40, 0);
        let chain: Arc<dyn Guardrail> = Arc::new(GuardrailChain::new(vec![pii(16, 4), r]));
        let mut w = hold(chain);
        w.push(0, "one two three four five ");
        // pii's window is due, the remote one's is not: nothing goes yet.
        assert_eq!(step(&mut w).await[&0].bytes, 0);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        w.push(0, "six seven eight nine ten ");
        // 49 chars: the remote member's first window; pii holds its overlap.
        let out = step(&mut w).await;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(out[&0].bytes > 0 && out[&0].bytes <= 49 - 4, "{out:?}");
    }

    #[tokio::test]
    async fn two_remote_members_are_called_at_their_own_cadence() {
        let (small, small_calls) = remote(10, 0);
        let (large, large_calls) = remote(25, 0);
        let chain: Arc<dyn Guardrail> = Arc::new(GuardrailChain::new(vec![small, large]));
        let mut w = hold(chain);
        let mut released = 0;
        for _ in 0..10 {
            w.push(0, "abcde");
            if w.due() {
                released += step(&mut w).await.get(&0).map_or(0, |r| r.bytes);
            }
        }
        assert_eq!(small_calls.load(Ordering::SeqCst), 5);
        assert_eq!(large_calls.load(Ordering::SeqCst), 2);
        // Released only as far as the larger window has scanned.
        assert_eq!(released, 50);
    }

    #[tokio::test]
    async fn a_block_from_either_member_stops_the_release() {
        let (r, _) = remote(8, 0);
        let chain: Arc<dyn Guardrail> = Arc::new(GuardrailChain::new(vec![pii(64, 4), r]));
        let mut w = hold(chain);
        w.push(0, "a bomb!!");
        let (verdict, _) = w.scan_due("", 0, synth).await.unwrap();
        assert!(verdict.is_block());
    }

    /// Push `text` in `piece`-char chunks, scanning and releasing as windows
    /// fall due; then release what is left as the end of the stream would.
    async fn stream(
        w: &mut WindowHold<u32>,
        text: &str,
        piece: usize,
    ) -> (Vec<Released>, Option<GuardrailVerdict>) {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        for c in chars.chunks(piece) {
            w.push(0, &c.iter().collect::<String>());
            if w.due() {
                let (v, _) = w.scan_due("", 0, synth).await.unwrap();
                if v.is_block() {
                    return (out, Some(v));
                }
                out.extend(w.release(|l| l.clone()).0.remove(&0));
            }
        }
        (out, None)
    }

    #[tokio::test]
    async fn a_rewriting_member_masks_mid_stream_and_holds_its_overlap() {
        let (g, _) = masker(20, 6, "SECRET", Some("[X]"));
        let mut w = hold(g);
        assert!(w.holds_tail());
        let text = "abcdefgh SECRET ijklmnopqrstuvwxyz0123456789";
        let (out, block) = stream(&mut w, text, 4).await;
        assert!(block.is_none());
        let released: usize = out.iter().map(|r| r.bytes).sum();
        assert!(released > "abcdefgh SECRET".len(), "{out:?}");
        // Its trailing overlap is still held.
        assert!(released <= text.len() - 6, "{out:?}");
        let sent = emitted(text, &out);
        assert!(sent.starts_with("abcdefgh [X] "), "{sent}");
        assert!(!sent.contains("SECRET"));
        // The rest, as the end of the stream sees it.
        let (held, counts) = w.held_rewrites();
        assert!(held.is_empty(), "nothing rewritten is still held");
        assert!(counts.is_empty(), "counted on release");
    }

    #[tokio::test]
    async fn a_value_straddling_the_window_boundary_is_masked_whole() {
        let (g, seen) = masker(16, 8, "SECRET", Some("[X]"));
        let mut w = hold(g);
        // The first window ends inside the value.
        let text = "0123456789 SECRET tail text goes on and on";
        let (out, block) = stream(&mut w, text, 1).await;
        assert!(block.is_none());
        let windows = seen.lock().unwrap().clone();
        assert!(
            windows[0].contains("SEC") && !windows[0].contains("SECRET"),
            "{windows:?}"
        );
        let sent = emitted(text, &out);
        assert!(sent.starts_with("0123456789 [X] "), "{sent}");
    }

    #[tokio::test]
    async fn rewrites_compose_in_chain_order_and_local_masks_apply_after() {
        // The second member masks what the first one's mask reads as, though
        // its window is the smaller.
        let (first, _) = masker(30, 4, "SECRET", Some("[X] a@b.io"));
        let (second, seen) = masker(8, 2, "[X]", Some("[Y]"));
        let chain: Arc<dyn Guardrail> =
            Arc::new(GuardrailChain::new(vec![first, second, pii(10, 4)]));
        let mut w = hold(chain);
        let text = "lead SECRET and then a long enough tail for every window to scan";
        let (out, block) = stream(&mut w, text, 3).await;
        assert!(block.is_none());
        assert!(
            seen.lock().unwrap().iter().all(|t| !t.contains("SECRET")),
            "the second member reads the first one's mask"
        );
        let sent = emitted(text, &out);
        assert!(sent.starts_with("lead [Y] [EMAIL_REDACTED] and"), "{sent}");
    }

    #[tokio::test]
    async fn a_rewrite_that_does_not_align_with_the_window_is_released() {
        let (g, _) = masker(16, 4, "SECRET", None);
        let log = Arc::new(aisix_guardrails::GuardrailAuditLog::new());
        let chain = GuardrailChain::new(vec![g]).with_audit_log(Some(log.clone()));
        let mut w = hold(Arc::new(chain));
        let text = "clean text here. SECRET then more";
        let (out, block) = stream(&mut w, text, 4).await;
        assert!(block.is_none(), "{block:?}");
        let sent = emitted(text, &out);
        assert!(sent.contains("SECRET") && text.starts_with(&sent), "{sent}");
        let actions: Vec<_> = log.snapshot().into_iter().map(|h| h.action).collect();
        assert_eq!(actions, ["mask_unsupported"]);
    }

    #[tokio::test]
    async fn the_held_rewritten_text_goes_to_the_end_of_the_stream_rewritten() {
        let (g, _) = masker(16, 8, "SECRET", Some("[X]"));
        let mut w = hold(g);
        // Its second window ends on the value: scanned and masked, but in
        // its overlap, so still held.
        let text = "0123456789abcdefxxSECRET";
        let (out, _) = stream(&mut w, text, 1).await;
        assert_eq!(emitted(text, &out), "0123456789abcdef");
        let (held, counts) = w.held_rewrites();
        assert_eq!(held[&0], "xx[X]");
        assert!(
            counts.is_empty(),
            "reported with the release after the scan"
        );
    }

    /// Wherever the last release falls: inside the phrase too, of which the
    /// response's end then holds the rest only.
    #[tokio::test]
    async fn a_monitored_local_match_released_in_part_is_reported() {
        let phrase = "project falcon";
        for (size, overlap) in [(40, 16), (256, 64), (400, 16)] {
            let table = aisix_core::ResourceTable::new();
            for (i, row) in [
            serde_json::json!({"name": "enforcing", "kind": "pii", "hook_point": "output",
                "detectors": [{"type": "email", "action": "mask"}],
                "stream_processing_mode": "window", "window_size": size, "window_overlap_size": overlap}),
            serde_json::json!({"name": "monitored", "kind": "keyword", "hook_point": "output",
                "enforcement_mode": "monitor",
                "patterns": [{"kind": "literal", "value": phrase}]}),
        ]
        .into_iter()
        .enumerate()
        {
            let row: aisix_core::Guardrail = serde_json::from_value(row).unwrap();
            table.insert(aisix_core::ResourceEntry::new(format!("g{i}"), row, 1));
        }
            let chain: Arc<dyn Guardrail> = Arc::new(aisix_guardrails::build_chain_from_snapshot(
                &table,
                None,
                &aisix_guardrails::GuardrailEmbedderSlot::none(),
            ));
            for (at, tail) in (0..size).flat_map(|at| [0, 5, 11, size].map(move |tail| (at, tail)))
            {
                let text = format!("{}{phrase} {}", "a ".repeat(at), "b ".repeat(tail));
                let mut w = hold(Arc::clone(&chain));
                let (mut hits, mut sent) = (Vec::new(), 0);
                for c in text.chars() {
                    w.push(0, &c.to_string());
                    if w.due() {
                        if let Some((_, h)) = w.scan_due("", 0, synth).await {
                            hits.extend(h);
                        }
                        sent += w.release(|l| l.clone()).0[&0].bytes;
                    }
                }
                if let Some((_, h)) = w.scan_rest("", synth).await {
                    hits.extend(h);
                }
                // What the relay's segment pass reads: the text still held.
                hits.extend(
                    check_local_texts(chain.as_ref(), vec![text[sent..].to_owned()], Vec::new()).1,
                );
                assert!(
                    !hits.is_empty(),
                    "{size}: missed at {at}/{tail}, {sent} bytes sent"
                );
            }
        }
    }

    /// `chain` writing to a request's log, which the usage event is built from.
    fn audited(
        chain: &aisix_guardrails::GuardrailChain,
    ) -> (Arc<dyn Guardrail>, Arc<aisix_guardrails::GuardrailAuditLog>) {
        let log = Arc::new(aisix_guardrails::GuardrailAuditLog::new());
        let chain = chain.clone().with_audit_log(Some(Arc::clone(&log)));
        (Arc::new(chain), log)
    }

    /// Nor does a wider window beside the enforcing one hide a match, or a
    /// value in one channel take another's off the count.
    #[tokio::test]
    async fn a_monitored_match_is_reported_beside_other_windows_and_channels() {
        let pii = |name: &str, size: usize, overlap: usize| {
            serde_json::json!({"name": name, "kind": "pii", "hook_point": "output",
                "detectors": [{"type": "us_ssn", "action": "block"}],
                "stream_processing_mode": "window",
                "window_size": size, "window_overlap_size": overlap})
        };
        let chain = |rows: [serde_json::Value; 3]| -> aisix_guardrails::GuardrailChain {
            let table = aisix_core::ResourceTable::new();
            for (i, row) in rows.into_iter().enumerate() {
                let row: aisix_core::Guardrail = serde_json::from_value(row).unwrap();
                table.insert(aisix_core::ResourceEntry::new(format!("g{i}"), row, 1));
            }
            aisix_guardrails::build_chain_from_snapshot(
                &table,
                None,
                &aisix_guardrails::GuardrailEmbedderSlot::none(),
            )
        };
        let words = chain([
            pii("narrow", 100, 48),
            pii("wide", 240, 64),
            serde_json::json!({"name": "monitored", "kind": "keyword", "hook_point": "output",
                "enforcement_mode": "monitor",
                "patterns": [{"kind": "literal", "value": "project falcon"}]}),
        ]);
        let emails = chain([
            pii("narrow", 256, 64),
            pii("same", 256, 64),
            serde_json::json!({"name": "monitored", "kind": "pii", "hook_point": "output",
                "enforcement_mode": "monitor",
                "detectors": [{"type": "email", "action": "mask"}]}),
        ]);
        let text = |at, value, tail| format!("{}{value} {}", "a ".repeat(at), "b ".repeat(tail));
        let word = (0..250).flat_map(|at| {
            (0..100)
                .step_by(7)
                .map(move |tail| vec![text(at, "project falcon", tail)])
        });
        let email = (0..150).flat_map(|at| {
            let text = move |at, tail| text(at, "ann@example.com", tail);
            (0..30).map(move |tail| vec![text(at, 3 * tail), text(150, 5 * tail)])
        });
        let cases = word.map(|t| (&words, t)).chain(email.map(|t| (&emails, t)));
        for (chain, texts) in cases {
            let (chain, log) = audited(chain);
            let mut w = hold(Arc::clone(&chain));
            let mut hits = Vec::new();
            let mut sent = vec![0; texts.len()];
            for (channel, text) in texts.iter().enumerate() {
                for part in text.as_bytes().chunks(4) {
                    w.push(channel as u32, std::str::from_utf8(part).unwrap());
                    if w.due() {
                        if let Some((_, h)) = w.scan_due("", 0, synth).await {
                            hits.extend(h);
                        }
                        for (k, out) in w.release(|l| l.clone()).0 {
                            sent[k as usize] += out.bytes;
                        }
                    }
                }
            }
            if let Some((_, h)) = w.scan_rest("", synth).await {
                hits.extend(h);
            }
            let held = texts
                .iter()
                .zip(&sent)
                .map(|(t, sent)| t[*sent..].to_owned());
            hits.extend(check_local_texts(chain.as_ref(), held.collect(), Vec::new()).1);
            // The log sums what the scans found apart.
            let summed = aisix_guardrails::GuardrailAuditLog::new();
            summed.record_monitor_hits(&hits);
            assert_eq!(log.monitor_hit_snapshot(), summed.monitor_hit_snapshot());
            assert!(!hits.is_empty(), "missed, {sent:?} bytes sent: {texts:?}");
            if texts.len() == 2 {
                let counted: u32 = log
                    .monitor_hit_snapshot()
                    .iter()
                    .flat_map(|h| h.counts.values())
                    .sum();
                assert_eq!(counted, 2, "{sent:?} bytes sent: {texts:?}");
            }
        }
    }

    /// Wherever a window ends: a custom pattern's label and the value it
    /// names are judged, and masked, together.
    #[tokio::test]
    async fn a_labelled_value_is_found_wherever_a_window_ends() {
        for action in ["block", "mask"] {
            let table = aisix_core::ResourceTable::new();
            let row: aisix_core::Guardrail = serde_json::from_value(serde_json::json!({
                "name": "g", "kind": "pii", "hook_point": "output",
                "custom_patterns": [{"name": "id", "regex": r"employee id (\d{6})", "action": action}],
            }))
            .unwrap();
            table.insert(aisix_core::ResourceEntry::new("g", row, 1));
            let chain: Arc<dyn Guardrail> = Arc::new(aisix_guardrails::build_chain_from_snapshot(
                &table,
                None,
                &aisix_guardrails::GuardrailEmbedderSlot::none(),
            ));
            for at in 0..256 {
                let text = format!(
                    "{}employee id 123456 {}",
                    "a".repeat(at) + " ",
                    "b ".repeat(200)
                );
                let mut w = hold(Arc::clone(&chain));
                let (mut sent, mut blocked) = (0, false);
                for c in text.as_bytes().chunks(4) {
                    w.push(0, std::str::from_utf8(c).unwrap());
                    if w.due() {
                        let scanned = w.scan_due("", 0, synth).await;
                        blocked = scanned.is_some_and(|(v, _)| v.is_block());
                        if blocked {
                            break;
                        }
                        let to = sent + w.release(|l| l.clone()).0[&0].bytes;
                        // Released text is masked on its own.
                        let cut = |i: usize| sent.max(i).min(to);
                        let part = &text[cut(at + 1)..cut(at + 19)];
                        assert!(
                            part.is_empty() || part.len() == 18,
                            "{action} at {at}: {part}"
                        );
                        sent = to;
                    }
                }
                assert_eq!(blocked, action == "block", "{at}");
            }
        }
    }

    /// Wherever the releases fall, against the text and in it, whether or not
    /// the monitored rule has a window of its own.
    #[tokio::test]
    async fn a_monitored_value_is_counted_once_at_the_end_of_the_response() {
        let sizes = [(40, 16), (256, 64), (400, 16)];
        for (own_window, (size, overlap)) in [true, false]
            .into_iter()
            .flat_map(|w| sizes.map(|s| (w, s)))
        {
            let mut monitored = serde_json::json!({
                "name": "monitored", "kind": "pii", "hook_point": "output",
                "enforcement_mode": "monitor",
                "detectors": [{"type": "email", "action": "mask"}],
                "custom_patterns": [{"name": "id", "regex": r"employee id (\d{6})", "action": "mask"}],
            });
            if own_window {
                monitored["stream_processing_mode"] = "window".into();
                monitored["window_size"] = 64.into();
                monitored["window_overlap_size"] = 16.into();
            }
            let enforcing = serde_json::json!({
                "name": "enforcing", "kind": "pii", "hook_point": "output",
                "detectors": [{"type": "us_ssn", "action": "block"}],
                "stream_processing_mode": "window",
                "window_size": size, "window_overlap_size": overlap,
            });
            let table = aisix_core::ResourceTable::new();
            for (id, row) in [("g0", enforcing), ("g1", monitored)] {
                let row: aisix_core::Guardrail = serde_json::from_value(row).unwrap();
                table.insert(aisix_core::ResourceEntry::new(id, row, 1));
            }
            let chain = aisix_guardrails::build_chain_from_snapshot(
                &table,
                None,
                &aisix_guardrails::GuardrailEmbedderSlot::none(),
            );
            for (at, tail, value) in (0..size).flat_map(|at| {
                [0, 7, 19, size]
                    .map(move |tail| (at, tail, ["ann@example.com", "employee id 123456"][at % 2]))
            }) {
                let text = format!("{}{value} {}", "a ".repeat(at), "b ".repeat(tail));
                let (chain, log) = audited(&chain);
                let mut w = hold(Arc::clone(&chain));
                let (mut hits, mut sent) = (Vec::new(), 0);
                for c in text.chars() {
                    w.push(0, &c.to_string());
                    if w.due() {
                        if let Some((_, h)) = w.scan_due("", 0, synth).await {
                            hits.extend(h);
                        }
                        sent += w.release(|l| l.clone()).0[&0].bytes;
                    }
                }
                if let Some((_, h)) = w.scan_rest("", synth).await {
                    hits.extend(h);
                }
                // What the relay's segment pass reads: the text still held.
                hits.extend(
                    check_local_texts(chain.as_ref(), vec![text[sent..].to_owned()], Vec::new()).1,
                );
                assert_eq!(log.monitor_hit_snapshot(), hits);
                let counted: u32 = hits.iter().flat_map(|h| h.counts.values()).sum();
                assert_eq!(
                    counted, 1,
                    "{size}, {own_window}: at {at}/{tail}, {sent} bytes sent: {hits:?}"
                );
            }
        }
    }

    #[test]
    fn rewrites_meeting_at_an_earlier_deletion_both_stay() {
        // "D" deleted and "NN" rewritten by an earlier scan: "ab[N]cd".
        let mut c = Channel {
            text: "abDNNcd".into(),
            rewrites: vec![
                Rewrite {
                    start: 2,
                    end: 3,
                    text: String::new(),
                },
                Rewrite {
                    start: 3,
                    end: 5,
                    text: "[N]".into(),
                },
            ],
            ..Channel::default()
        };
        assert_eq!(c.view(0, 7), "ab[N]cd");
        // The next scan masks "b" and rewrites "[N]": spans that meet where
        // "D" was.
        let spans = [
            RewriteSpan {
                from: 1..2,
                to: 1..2,
            },
            RewriteSpan {
                from: 3..4,
                to: 3..4,
            },
        ];
        c.rewrite(0, 7, &spans, "a*[M]cd");
        assert_eq!(c.view(0, 7), "a*[M]cd");
    }

    fn phone_block(size: usize) -> Arc<dyn Guardrail> {
        Arc::new(
            PiiGuardrail::new(
                vec![builtin_rule("china_mobile", PiiAction::Block).unwrap()],
                GuardrailHookPoint::Output,
                1 << 20,
                false,
            )
            .with_stream_window(size, 4),
        )
    }

    /// A window ends wherever the upstream cut its deltas: digits at its end
    /// are a phone number only if the next delta does not go on.
    #[tokio::test]
    async fn digits_cut_by_a_window_are_judged_once_whole() {
        for unmaskable in [false, true] {
            let hold = || {
                let w = hold(phone_block(16));
                if unmaskable {
                    w.unmaskable()
                } else {
                    w
                }
            };
            // An order number that starts as a phone number does.
            let mut w = hold();
            w.push(0, "order 13812345678");
            step(&mut w).await;
            w.push(0, "90123 shipped today");
            step(&mut w).await;
            let rest = w.scan_rest("", synth).await;
            assert!(rest.is_none_or(|(v, _)| !v.is_block()));

            let mut w = hold();
            w.push(0, "phone 13812345678");
            step(&mut w).await;
            w.push(0, " is hers, call today");
            let (verdict, _) = w.scan_due("", 0, synth).await.unwrap();
            assert!(verdict.is_block());

            // The response ends on them: for a relay that cannot mask no other
            // pass reads what is held.
            let mut w = hold();
            w.push(0, "phone 13812345678");
            step(&mut w).await;
            let rest = w.scan_rest("", synth).await;
            assert_eq!(rest.is_some_and(|(v, _)| v.is_block()), unmaskable);
        }
    }

    /// Text that grows no more is not held for what could follow it, once it
    /// has been read whole.
    #[tokio::test]
    async fn an_ended_channel_goes_out_whole() {
        let text = "Let me look, jane.doe@example.com";
        for ended in [false, true] {
            let mut w = hold(pii(40, 8));
            w.push(0, text);
            if ended {
                w.end(|k| *k == 0);
            }
            assert!(!w.due());
            w.push(1, "and then more of it");
            let out = step(&mut w).await;
            assert_eq!(out[&0].bytes == text.len(), ended);
            if ended {
                assert_eq!(
                    out[&0].masked.as_deref(),
                    Some("Let me look, [EMAIL_REDACTED]")
                );
            }
        }
        // One read before it ended is judged to its end with the next window.
        let mut w = hold(phone_block(16));
        w.push(0, "phone 13812345678");
        step(&mut w).await;
        w.end(|k| *k == 0);
        assert_eq!(w.release(|l| l.clone()).0[&0].bytes, 0);
        w.push(1, "another block of text");
        let (verdict, _) = w.scan_due("", 0, synth).await.unwrap();
        assert!(verdict.is_block());
    }

    /// An overlap as long as the window would be due with every delta.
    #[tokio::test]
    async fn an_overlap_as_long_as_the_window_leaves_room_for_new_text() {
        let (g, _) = remote(100, 100);
        let mut w = hold(g);
        let mut scans = 0;
        for _ in 0..100 {
            w.push(0, "ten chars.");
            if w.due() {
                scans += 1;
                step(&mut w).await;
            }
        }
        assert!(scans <= 20, "{scans}");
    }
}
