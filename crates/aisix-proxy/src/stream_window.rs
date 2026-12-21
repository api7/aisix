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
//! 5. at the end of the stream, [`WindowHold::scan_rest`].
//!
//! A member vouches for what it scanned clean, a `hold_tail` member (`pii`)
//! only up to its [`Guardrail::stream_release_point`]; that member's text
//! past it stays held and is scanned again with its next window. A member
//! that cannot refuse (monitor mode) vouches for nothing and is not waited
//! for. Each member keeps its trailing `overlap` chars as context for its
//! next scan. Under `hold_tail` the relay caps what its events still hold by
//! the policy's `max_buffer_bytes` (`crate::held_content::HeldBuffer`), as
//! for `BufferFull`. An event carrying only reasoning, which no output
//! guardrail reads, need not wait for a window ([`WindowHold::passes_reasoning`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use aisix_core::models::GuardrailMonitorHit;
use aisix_gateway::ChatResponse;
use aisix_guardrails::{
    Guardrail, GuardrailVerdict, StreamOutputPolicy, StreamWindowMember, WindowVouch,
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

/// A channel's text from `base` on; offsets elsewhere count from the
/// channel's first byte.
#[derive(Default)]
struct Channel {
    text: String,
    base: usize,
    /// End of what has been released.
    released: usize,
}

impl Channel {
    fn end(&self) -> usize {
        self.base + self.text.len()
    }
}

/// One member's scanning state. What it scanned but not every member has
/// vouched for is still held, so a verdict it returns on that text could
/// still be applied to it before it goes out.
struct Member<K> {
    guardrail: Arc<dyn Guardrail>,
    size: usize,
    /// Scanned text kept as context for its next scan: the overlap, short of
    /// a whole window so the scanned text stays bounded.
    keep: usize,
    vouch: WindowVouch,
    /// Per channel: where its next scan starts, where its last one ended, and
    /// how far it vouched.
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
                } else {
                    WindowVouch::Scanned
                },
            });
        }
        Some(Self {
            chain: Arc::clone(chain),
            members: members
                .into_iter()
                .map(|m| Member {
                    guardrail: m.guardrail,
                    size: m.size_chars,
                    keep: m.overlap_chars.min(m.size_chars.saturating_sub(1)),
                    vouch: m.vouch,
                    from: BTreeMap::new(),
                    scanned: BTreeMap::new(),
                    vouched: BTreeMap::new(),
                    fresh: 0,
                    kept: 0,
                    backoff: 0,
                    scans: 0,
                    extra: 0,
                })
                .collect(),
            hold_tail,
            channels: BTreeMap::new(),
        })
    }

    /// Whether text is held past a clean scan, and so tool-call arguments
    /// until the response ends.
    pub(crate) fn holds_tail(&self) -> bool {
        self.hold_tail
    }

    /// Whether an event carrying only reasoning goes out as it arrives.
    /// Output guardrails neither scan nor mask reasoning, so holding it
    /// protects nothing; it waits only behind text of its own choice (or
    /// message) still held, `held_ahead`, so the order within it holds.
    pub(crate) fn passes_reasoning(&self, held_ahead: bool) -> bool {
        !held_ahead
    }

    pub(crate) fn push(&mut self, key: K, text: &str) {
        if !text.is_empty() {
            let chars = text.chars().count();
            for m in &mut self.members {
                m.fresh += chars;
            }
            self.channels.entry(key).or_default().text.push_str(text);
        }
    }

    /// Whether some member's window is due: as much new text as its window
    /// holds beyond the context it kept from its last scan.
    pub(crate) fn due(&self) -> bool {
        self.members.iter().any(Member::due)
    }

    /// What member `i` scans next: each channel's text from where its next
    /// scan starts, one per line, then `extra`.
    fn member_text(&self, i: usize, extra: &str) -> String {
        let m = &self.members[i];
        let mut parts: Vec<&str> = self
            .channels
            .iter()
            .map(|(k, c)| &c.text[m.from.get(k).copied().unwrap_or(0) - c.base..])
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
    /// Stops at the first block; otherwise a bypass, if any, is the
    /// verdict. `None` when no member was due.
    pub(crate) async fn scan_due(
        &mut self,
        extra: &str,
        synth: impl Fn(String) -> ChatResponse,
    ) -> Option<(GuardrailVerdict, Vec<GuardrailMonitorHit>)> {
        let due: Vec<usize> = (0..self.members.len())
            .filter(|&i| self.members[i].due())
            .collect();
        if due.is_empty() {
            return None;
        }
        let mut verdict = GuardrailVerdict::Allow;
        let mut hits = Vec::new();
        for i in due {
            let resp = synth(self.member_text(i, extra));
            let guardrail = Arc::clone(&self.members[i].guardrail);
            let (v, h) = guardrail.check_output_observed(&resp).await;
            hits.extend(h);
            if v.is_block() {
                return Some((v, hits));
            }
            verdict = verdict.merged_with(v);
            self.scanned(i);
            self.members[i].extra = extra.len();
        }
        Some((verdict, hits))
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
        let mut consulted = false;
        let mut verdict = GuardrailVerdict::Allow;
        let mut hits = Vec::new();
        for i in 0..self.members.len() {
            let m = &self.members[i];
            if m.scans > 0 && m.fresh == 0 && extra.is_empty() {
                continue;
            }
            consulted = true;
            let resp = synth(self.member_text(i, extra));
            let (v, h) = m.guardrail.check_output_non_segment_observed(&resp).await;
            hits.extend(h);
            if v.is_block() {
                return Some((v, hits));
            }
            verdict = verdict.merged_with(v);
        }
        consulted.then_some((verdict, hits))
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

    /// Record a clean scan of member `i` over all the text held.
    fn scanned(&mut self, i: usize) {
        let m = &mut self.members[i];
        let mut advanced = false;
        let mut kept = 0;
        for (k, c) in &self.channels {
            let end = c.end();
            let vouched = match m.vouch {
                WindowVouch::ReleasePoint => {
                    c.base + m.guardrail.stream_release_point(&c.text, c.text.len())
                }
                WindowVouch::Scanned | WindowVouch::Observes => end,
            };
            advanced |= vouched > m.vouched.get(k).copied().unwrap_or(0);
            let from = vouched.min(c.base + tail_start(&c.text, m.keep));
            kept = kept.max(c.text[from - c.base..].chars().count());
            m.vouched.insert(k.clone(), vouched);
            m.scanned.insert(k.clone(), end);
            m.from.insert(k.clone(), from);
        }
        m.kept = kept;
        m.fresh = 0;
        m.backoff = if advanced { 0 } else { kept };
        m.scans += 1;
    }

    /// How far channel `k` may go out, at most `upto` bytes of its held
    /// text: no further than every vouching member scanned, and at a point
    /// each `hold_tail` member clears within what it scanned.
    fn allowed(&self, k: &K, upto: usize) -> usize {
        let c = &self.channels[k];
        let mut p = self
            .members
            .iter()
            .filter(|m| m.vouch != WindowVouch::Observes)
            .map(|m| m.scanned.get(k).copied().unwrap_or(0))
            .fold(c.released + upto, usize::min);
        // A point one member clears may split another's match: settle on one
        // every member clears. Points only move back, so this ends.
        loop {
            let before = p;
            for m in self
                .members
                .iter()
                .filter(|m| m.vouch == WindowVouch::ReleasePoint)
            {
                if p <= c.released {
                    return 0;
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
        let redacts = self.chain.redacts_output();
        let mut counts = RedactionCounts::new();
        let mut out = BTreeMap::new();
        for (k, bytes) in limits {
            let c = self.channels.get_mut(&k).expect("limit per channel");
            let at = c.released - c.base;
            let masked = (redacts && bytes > 0)
                .then(|| self.chain.redact_output_text(&c.text[at..at + bytes]))
                .flatten()
                .map(|r| {
                    crate::redact::merge_counts(&mut counts, r.counts);
                    r.text
                });
            c.released += bytes;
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
    use aisix_guardrails::{builtin_rule, GuardrailChain, PiiAction, PiiGuardrail};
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

    /// Scan what is due and release all the relay can give out.
    async fn step(w: &mut WindowHold<u32>) -> BTreeMap<u32, Released> {
        let (verdict, _) = w.scan_due("", synth).await.expect("a member is due");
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
        assert_eq!(w.member_text(0, ""), "hij");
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
        assert!(
            w.member_text(0, "").contains("bomb"),
            "{}",
            w.member_text(0, "")
        );
    }

    #[tokio::test]
    async fn hold_tail_masks_a_match_split_across_windows_whole() {
        let mut w = hold(pii(16, 4));
        w.push(0, "write to jane.doe@exa");
        let (out, counts) = {
            w.scan_due("", synth).await.unwrap();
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
        assert_eq!(w.member_text(0, ""), "jane.doe@exa");
        w.push(0, "mple.com, thanks a lot");
        w.scan_due("", synth).await.unwrap();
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
        w.scan_due("", synth).await.unwrap();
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
        let (verdict, _) = w.scan_due("", synth).await.unwrap();
        assert!(verdict.is_block());
    }
}
