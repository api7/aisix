//! Window-by-window release of a streamed response under an output guardrail
//! chain whose policy is [`StreamOutputPolicy::Window`].
//!
//! [`WindowHold`] keeps the scan text per output channel (a choice's content,
//! an Anthropic content block, a Responses output part — whatever the relay
//! keys it by) and decides, after a window scans clean, how much of each
//! channel goes out and what it reads as once masked. The relay keeps its own
//! held events and maps the decision back onto them:
//!
//! 1. [`WindowHold::push`] each channel's new text as its event is held;
//! 2. when [`WindowHold::due`], scan [`WindowHold::scan_text`]; a block ends
//!    the stream with nothing of the window released;
//! 3. on a clean scan, [`WindowHold::release`] with a `fit` callback that
//!    says how many bytes of each channel the relay's held events can give
//!    out in order within the given limits — an event that crosses a limit
//!    is split there, one that must stay held (a tool call under
//!    `hold_tail`) stops the walk;
//! 4. emit exactly the returned byte counts per channel, the channel's text
//!    replaced by `masked` when set.
//!
//! Under `hold_tail` each channel is released only up to the chain's
//! [`Guardrail::stream_release_point`]; the rest stays held and is scanned
//! again with the next window. Otherwise every channel is released whole and
//! the trailing `overlap` chars are kept as scan context only. Under
//! `hold_tail` the relay caps what its events still hold by the policy's
//! `max_buffer_bytes` (`crate::held_content::HeldBuffer`), as for
//! `BufferFull`.

use std::collections::BTreeMap;

use aisix_guardrails::{Guardrail, StreamOutputPolicy};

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

#[derive(Default)]
struct Channel {
    /// Scan context already released, then the held text.
    text: String,
    /// Bytes of `text` already released.
    released: usize,
}

pub(crate) struct WindowHold<K> {
    size: usize,
    overlap: usize,
    hold_tail: bool,
    channels: BTreeMap<K, Channel>,
    /// Chars pushed since the last release.
    fresh: usize,
    /// Most chars any channel kept at the last release.
    kept: usize,
    /// Set when the last release gave out nothing: the next window waits for
    /// as much new text as is held, so text held for long is not rescanned
    /// every window.
    backoff: usize,
}

impl<K: Ord + Clone> WindowHold<K> {
    /// `None` unless `policy` is a window.
    pub(crate) fn new(policy: &StreamOutputPolicy) -> Option<Self> {
        match *policy {
            StreamOutputPolicy::Window {
                size_chars,
                overlap_chars,
                hold_tail,
                ..
            } => Some(Self {
                size: size_chars,
                overlap: overlap_chars,
                hold_tail,
                channels: BTreeMap::new(),
                fresh: 0,
                kept: 0,
                backoff: 0,
            }),
            _ => None,
        }
    }

    /// Whether text is held past a clean scan, and so tool-call arguments
    /// until the response ends.
    pub(crate) fn holds_tail(&self) -> bool {
        self.hold_tail
    }

    pub(crate) fn push(&mut self, key: K, text: &str) {
        if !text.is_empty() {
            self.fresh += text.chars().count();
            self.channels.entry(key).or_default().text.push_str(text);
        }
    }

    /// Whether a window is due: as much new text as the window holds beyond
    /// the context kept from the last one (at most the overlap of it).
    pub(crate) fn due(&self) -> bool {
        self.fresh
            >= self
                .size
                .saturating_sub(self.kept.min(self.keep()))
                .max(self.backoff)
    }

    /// Every channel's text — released context and held — one per line.
    pub(crate) fn scan_text(&self) -> String {
        self.channels
            .values()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Release what a clean window allows; see the module docs for `fit`.
    /// Returns the bytes to emit per channel and the mask counts.
    pub(crate) fn release(
        &mut self,
        chain: &dyn Guardrail,
        mut fit: impl FnMut(&BTreeMap<K, usize>) -> BTreeMap<K, usize>,
    ) -> (BTreeMap<K, Released>, RedactionCounts) {
        let hold_tail = self.hold_tail;
        // How much of `c` may go out, at most `upto` bytes of its held text.
        let allowed = |c: &Channel, upto: usize| {
            if hold_tail {
                chain
                    .stream_release_point(&c.text, c.released + upto)
                    .max(c.released)
                    - c.released
            } else {
                upto
            }
        };
        let mut limits: BTreeMap<K, usize> = self
            .channels
            .iter()
            .map(|(k, c)| (k.clone(), allowed(c, c.text.len() - c.released)))
            .collect();
        // What the relay can give out in order may stop short of a limit —
        // at a point the chain did not clear. Pull that channel back to a
        // point it does clear and ask again; limits only shrink, so this
        // ends, at worst with nothing released.
        loop {
            let got = fit(&limits);
            let mut settled = true;
            for (k, limit) in limits.iter_mut() {
                let g = got.get(k).copied().unwrap_or(0);
                if g < *limit {
                    *limit = allowed(&self.channels[k], g);
                    settled = false;
                }
            }
            if settled {
                break;
            }
        }
        let redacts = chain.redacts_output();
        let keep = self.keep();
        let mut counts = RedactionCounts::new();
        let mut out = BTreeMap::new();
        for (k, bytes) in limits {
            let c = self.channels.get_mut(&k).expect("limit per channel");
            let segment = &c.text[c.released..c.released + bytes];
            let masked = (redacts && bytes > 0)
                .then(|| chain.redact_output_text(segment))
                .flatten()
                .map(|r| {
                    crate::redact::merge_counts(&mut counts, r.counts);
                    r.text
                });
            c.released += bytes;
            let start = c.released.min(tail_start(&c.text, keep));
            c.text.drain(..start);
            c.released -= start;
            out.insert(k, Released { bytes, masked });
        }
        self.channels.retain(|_, c| !c.text.is_empty());
        self.kept = self
            .channels
            .values()
            .map(|c| c.text.chars().count())
            .max()
            .unwrap_or(0);
        self.fresh = 0;
        self.backoff = if out.values().all(|r| r.bytes == 0) {
            self.kept
        } else {
            0
        };
        (out, counts)
    }

    /// Released context kept for the next scan: the overlap, short of a whole
    /// window so the scanned text stays bounded.
    fn keep(&self) -> usize {
        self.overlap.min(self.size.saturating_sub(1))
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
    use aisix_core::models::GuardrailHookPoint;
    use aisix_guardrails::{builtin_rule, PiiAction, PiiGuardrail};

    fn window(size: usize, overlap: usize, hold_tail: bool) -> WindowHold<u32> {
        WindowHold::new(&StreamOutputPolicy::Window {
            size_chars: size,
            overlap_chars: overlap,
            max_buffer_bytes: 1 << 20,
            on_exceeded_fail_open: false,
            hold_tail,
        })
        .unwrap()
    }

    fn pii() -> PiiGuardrail {
        PiiGuardrail::new(
            vec![builtin_rule("email", PiiAction::Mask).unwrap()],
            GuardrailHookPoint::Output,
            1 << 20,
            false,
        )
        .with_stream_window(16, 4)
    }

    #[test]
    fn without_hold_tail_everything_goes_and_the_overlap_stays_as_context() {
        let mut w = window(10, 3, false);
        w.push(0, "abcdefghij");
        assert!(w.due());
        let (out, _) = w.release(&pii(), |l| l.clone());
        assert_eq!(
            out[&0],
            Released {
                bytes: 10,
                masked: None
            }
        );
        assert_eq!(w.scan_text(), "hij");
        w.push(0, "klmnop");
        assert!(!w.due());
        w.push(0, "q");
        assert!(w.due());
    }

    #[test]
    fn a_short_channel_keeps_its_text_across_a_window_another_filled() {
        let mut w = window(10, 4, false);
        w.push(0, "b");
        w.push(1, &"x".repeat(10));
        assert!(w.due());
        w.release(&pii(), |l| l.clone());
        w.push(0, "omb");
        assert!(w.scan_text().contains("bomb"), "{}", w.scan_text());
    }

    #[test]
    fn hold_tail_masks_a_match_split_across_windows_whole() {
        let g = pii();
        let mut w = window(16, 4, true);
        w.push(0, "write to jane.doe@exa");
        let (out, counts) = w.release(&g, |l| l.clone());
        // The unfinished address is held, not released in part.
        assert_eq!(
            out[&0],
            Released {
                bytes: "write to ".len(),
                masked: None
            }
        );
        assert!(counts.is_empty());
        assert_eq!(w.scan_text(), "jane.doe@exa");
        w.push(0, "mple.com, thanks a lot");
        let (out, counts) = w.release(&g, |l| l.clone());
        assert_eq!(
            out[&0],
            Released {
                bytes: "jane.doe@example.com, thanks a".len(),
                masked: Some("[EMAIL_REDACTED], thanks a".into()),
            }
        );
        assert_eq!(counts.get("email"), Some(&1));
    }

    #[test]
    fn a_window_that_releases_nothing_waits_for_as_much_new_text_as_is_held() {
        let g = pii();
        let mut w = window(16, 4, true);
        w.push(0, &"t".repeat(40));
        assert!(w.due());
        let (out, _) = w.release(&g, |l| l.clone());
        assert_eq!(out[&0].bytes, 0);
        w.push(0, &"t".repeat(39));
        assert!(!w.due());
        w.push(0, "t");
        assert!(w.due());
    }

    #[test]
    fn a_channel_the_relay_cannot_reach_is_pulled_back_to_a_point_the_chain_clears() {
        let g = pii();
        let mut w = window(16, 0, true);
        w.push(0, "aa bb@cc.dd ee ");
        w.push(1, "x");
        // The relay stops channel 0 inside the address: nothing of it goes.
        let (out, _) = w.release(&g, |l| {
            l.iter()
                .map(|(k, v)| (*k, if *k == 0 { (*v).min(5) } else { *v }))
                .collect()
        });
        assert_eq!(out[&0].bytes, 3);
    }
}
