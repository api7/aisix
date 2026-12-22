//! In-process sensitive-data detection + redaction guardrail (#932).
//!
//! Two detector sources mix in one rule list:
//! - built-in detectors (`BUILTIN_DETECTORS`): curated regexes for common
//!   PII/secret shapes, several backed by a checksum validator (Luhn for
//!   bank cards, ISO 7064 MOD 11-2 for Chinese national IDs) so a random
//!   digit run doesn't false-positive;
//! - custom patterns: operator-supplied regexes.
//!
//! Each rule carries an action:
//! - `Block`: the request/response is rejected (422 content-filter) —
//!   same enforcement path as the keyword blocklist.
//! - `Mask`: each matched span is rewritten to the rule's replacement
//!   text (`[<DETECTOR>_REDACTED]` by default, or an operator-configured
//!   `replacement`) and processing continues. Callers apply the rewrite
//!   through [`crate::Guardrail::redact_input_text`] /
//!   [`crate::Guardrail::redact_output_text`].
//!
//! Capture-group scoping (AISIX-Cloud#1334): a rule whose regex declares
//! at least one capture group replaces (and checksum-validates) ONLY
//! group 1 of each match; the rest of the match is kept verbatim. This is
//! how a rule expresses "replace the value, keep the key" for shapes like
//! `"version": "12.1"` — the `regex` crate has no lookaround, so context
//! can only be consumed by the match and preserved via the group split.
//! A regex without capture groups keeps the original whole-match
//! semantics.
//!
//! The detector NAME is the only thing that ever leaves this module —
//! block reasons, telemetry counts, and mask tokens all carry the name,
//! never the matched value (#153 anti-leak rule, and the #932 acceptance
//! criterion that redacted values must not appear in gateway logs). An
//! operator-configured `replacement` is config, not matched content, so
//! it may appear in rewritten payloads by design.

use std::borrow::Cow;
use std::collections::BTreeMap;

use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use regex::Regex;

use aisix_core::models::GuardrailMonitorHit;

use crate::{Guardrail, GuardrailVerdict, Redaction, ScanSegment, SegmentRole, StreamOutputPolicy};

/// What to do when a detector matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiiAction {
    /// Rewrite the matched span to the rule's replacement text
    /// (`[<DETECTOR>_REDACTED]` by default) and continue.
    Mask,
    /// Reject the request/response (422 content-filter).
    Block,
}

impl PiiAction {
    /// Parse the wire string. `None` for anything unrecognised — the
    /// build layer decides whether to fall back or reject.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "mask" => Some(PiiAction::Mask),
            "block" => Some(PiiAction::Block),
            _ => None,
        }
    }
}

/// Secondary validator applied to each regex match before it counts as a
/// detection. Cuts false positives on digit-run detectors where the regex
/// alone is too permissive.
type MatchValidator = fn(&str) -> bool;

/// One compiled detector rule.
pub struct PiiRule {
    /// Detector id (built-in) or operator-assigned custom-pattern name.
    /// Surfaced in mask tokens / reasons / counts.
    name: String,
    regex: Regex,
    action: PiiAction,
    validate: Option<MatchValidator>,
    /// The literal text a masked span is rewritten to: the pre-computed
    /// `[<NAME>_REDACTED]` token, or the operator-configured
    /// `replacement` override (see [`PiiRule::with_replacement`]).
    mask_token: String,
    /// `true` when the regex declares at least one capture group — the
    /// rule then replaces and validates ONLY group 1 of each match,
    /// keeping the rest of the match verbatim (module docs).
    group_scoped: bool,
}

impl PiiRule {
    pub fn new(
        name: impl Into<String>,
        pattern: &str,
        action: PiiAction,
        validate: Option<MatchValidator>,
    ) -> Result<Self, regex::Error> {
        let name = name.into();
        let mask_token = mask_token(&name);
        let regex = Regex::new(pattern)?;
        // captures_len() counts group 0 (the whole match), so > 1 means
        // the pattern declares explicit groups. `(?:…)` doesn't count.
        let group_scoped = regex.captures_len() > 1;
        Ok(Self {
            regex,
            name,
            action,
            validate,
            mask_token,
            group_scoped,
        })
    }

    /// Override the default `[<NAME>_REDACTED]` mask token with an
    /// operator-configured literal replacement (AISIX-Cloud#1334).
    /// `None` keeps the default; an empty string deletes the span.
    /// The text is used verbatim — no `$n` group expansion.
    pub fn with_replacement(mut self, replacement: Option<String>) -> Self {
        if let Some(r) = replacement {
            self.mask_token = r;
        }
        self
    }

    /// `true` when `candidate` is a real detection (regex already matched;
    /// this applies the optional checksum validator).
    fn accepts(&self, candidate: &str) -> bool {
        self.validate.is_none_or(|v| v(candidate))
    }

    /// The span of `caps` this rule replaces and validates: group 1 for a
    /// group-scoped rule, the whole match otherwise. `None` when group 1
    /// did not participate in this match (an alternation branch without
    /// it) — the match is then not a detection and stays untouched.
    fn target_span<'t>(&self, caps: &regex::Captures<'t>) -> Option<regex::Match<'t>> {
        caps.get(if self.group_scoped { 1 } else { 0 })
    }

    /// First validated match in `text`, or `None`.
    fn detects(&self, text: &str) -> bool {
        if self.group_scoped {
            // Group-scoped rules validate group 1, so the (slower)
            // captures iterator is required; the built-in detectors have
            // no groups and stay on the find_iter fast path below.
            self.regex.captures_iter(text).any(|caps| {
                self.target_span(&caps)
                    .is_some_and(|g| self.accepts(g.as_str()))
            })
        } else {
            self.regex.find_iter(text).any(|m| self.accepts(m.as_str()))
        }
    }

    /// Rewrite every validated match in `text` to the rule's mask token —
    /// only group 1 of the match for a group-scoped rule. Returns the
    /// match count (0 = `text` returned unchanged).
    fn mask_all<'t>(&self, text: &'t str) -> (Cow<'t, str>, u32) {
        let mut count = 0u32;
        let out = self.regex.replace_all(text, |caps: &regex::Captures<'_>| {
            let whole = caps.get(0).expect("group 0 always participates");
            match self.target_span(caps) {
                Some(target) if self.accepts(target.as_str()) => {
                    count += 1;
                    if self.group_scoped {
                        // Keep the match's bytes outside group 1 verbatim.
                        let m = whole.as_str();
                        let mut out =
                            String::with_capacity(m.len() - target.len() + self.mask_token.len());
                        out.push_str(&m[..target.start() - whole.start()]);
                        out.push_str(&self.mask_token);
                        out.push_str(&m[target.end() - whole.start()..]);
                        out
                    } else {
                        self.mask_token.clone()
                    }
                }
                _ => whole.as_str().to_string(),
            }
        });
        (out, count)
    }
}

/// `[<NAME>_REDACTED]`, uppercased, non-alphanumerics folded to `_` so an
/// operator-assigned custom name can't inject brackets/spaces into the token.
fn mask_token(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect();
    format!("[{cleaned}_REDACTED]")
}

/// One built-in detector: `(id, pattern, validator)`.
///
/// Patterns lean conservative — word boundaries and checksum validators —
/// because a mask false-positive corrupts user content (worse than a
/// keyword-blocklist false positive, which merely rejects). The boundaries
/// are ASCII (`(?-u:\b)`): a Unicode `\b` counts a CJK character as a word
/// character, so a value written straight after Chinese text would not match.
/// IDs are wire contract: cp-api's validator and the dashboard's detector list
/// carry the same set.
pub const BUILTIN_DETECTORS: &[(&str, &str, Option<MatchValidator>)] = &[
    (
        "email",
        r"(?-u:\b)[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?-u:\b)",
        None,
    ),
    // Chinese mainland mobile: 1[3-9] + 9 digits, standalone digit run.
    ("china_mobile", r"(?-u:\b)1[3-9]\d{9}(?-u:\b)", None),
    // 18-char Chinese national ID (17 digits + check char), verified with
    // the ISO 7064 MOD 11-2 checksum.
    (
        "china_id_card",
        r"(?-u:\b)\d{17}[0-9Xx](?-u:\b)",
        Some(china_id_checksum),
    ),
    // 13–19 digit PAN (bank/credit card), Luhn-verified: an unbroken run of any
    // prefix, or the 4-4-4-4(-3), 4-6-5 and 4-6-4 groups separated by spaces or
    // hyphens. A grouped number must start like a card (2[2-7]xx or 3, 4, 5, 6,
    // 8, 9), because the match cannot be retried from a later group: a leading
    // 4-digit number such as a year would otherwise swallow the card after it
    // and fail Luhn. A leading number with a card's prefix still does.
    (
        "bank_card",
        r"(?-u:\b)(?:\d{13,19}|(?:2[2-7]\d{2}|[3-689]\d{3})(?:[ -]\d{4}){3}(?:[ -]\d{3})?|(?:2[2-7]\d{2}|[3-689]\d{3})[ -]\d{6}[ -]\d{4,5})(?-u:\b)",
        Some(bank_card_checksum),
    ),
    ("us_ssn", r"(?-u:\b)\d{3}-\d{2}-\d{4}(?-u:\b)", None),
    (
        "ip_address",
        r"(?-u:\b)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?-u:\b)",
        None,
    ),
    // Well-known credential signatures: OpenAI, AWS access key id, GitHub
    // (classic + fine-grained), Slack, Google API key.
    (
        "api_key",
        r"(?-u:\b)(?:sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})(?-u:\b)",
        None,
    ),
    (
        "jwt",
        r"(?-u:\b)eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?-u:\b)",
        None,
    ),
    (
        "private_key",
        r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        None,
    ),
];

/// Look up a built-in detector by id and compile it with `action`.
pub fn builtin_rule(id: &str, action: PiiAction) -> Option<PiiRule> {
    BUILTIN_DETECTORS
        .iter()
        .find(|(name, _, _)| *name == id)
        .map(|(name, pattern, validate)| {
            PiiRule::new(*name, pattern, action, *validate)
                .expect("built-in PII detector pattern must compile")
        })
}

/// ISO 7064 MOD 11-2 check for the 18-char Chinese national ID.
fn china_id_checksum(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 18 {
        return false;
    }
    const WEIGHTS: [u32; 17] = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2];
    const CHECK: [u8; 11] = *b"10X98765432";
    let mut sum = 0u32;
    for (i, b) in bytes[..17].iter().enumerate() {
        if !b.is_ascii_digit() {
            return false;
        }
        sum += u32::from(b - b'0') * WEIGHTS[i];
    }
    let expected = CHECK[(sum % 11) as usize];
    bytes[17].to_ascii_uppercase() == expected
}

/// Whether a `bank_card` match is a card. A grouped 19-digit match may be a
/// 16-digit card followed by three more digits, so its first 16 digits count
/// on their own. An unbroken run has no such boundary to read.
fn bank_card_checksum(s: &str) -> bool {
    if luhn_checksum(s) {
        return true;
    }
    let digits = s.bytes().filter(u8::is_ascii_digit).count();
    if digits != 19 || !s.contains([' ', '-']) {
        return false;
    }
    s.char_indices()
        .filter(|(_, c)| c.is_ascii_digit())
        .nth(15)
        .is_some_and(|(end, _)| luhn_checksum(&s[..=end]))
}

/// Luhn check for payment-card numbers, reading through the separators a
/// grouped number is printed with.
fn luhn_checksum(s: &str) -> bool {
    let mut sum = 0u32;
    let mut double = false;
    for b in s.bytes().rev().filter(|b| !matches!(b, b' ' | b'-')) {
        if !b.is_ascii_digit() {
            return false;
        }
        let mut d = u32::from(b - b'0');
        if double {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
        double = !double;
    }
    sum.is_multiple_of(10)
}

/// Characters the whitespace-free built-in detectors match (email, keys,
/// JWT, digit runs, addresses): ASCII alphanumerics, `._%+-@`, and any
/// digit `\d` matches.
fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c.is_numeric() || matches!(c, '.' | '_' | '%' | '+' | '-' | '@')
}

/// Byte offset of the last `chars` chars of `text`.
fn tail_start(text: &str, chars: usize) -> usize {
    if chars == 0 {
        return text.len();
    }
    text.char_indices()
        .rev()
        .nth(chars - 1)
        .map_or(0, |(i, _)| i)
}

/// Move `cut` back so it does not fall between two token characters — the
/// end of `text` counts as one, since more may follow — and before any digit
/// groups joined by single spaces or hyphens that a further group could still
/// turn into a grouped card number.
fn token_boundary(text: &str, mut cut: usize) -> usize {
    let continues = |cut: usize| text[cut..].chars().next().is_none_or(is_token_char);
    while continues(cut) {
        match text[..cut].chars().next_back() {
            Some(c) if is_token_char(c) => cut -= c.len_utf8(),
            _ => break,
        }
    }
    // More digits may follow `at`: it is the end of the text or a digit.
    let digit_at = |at: usize| text[at..].chars().next().is_none_or(char::is_numeric);
    // Card groups are at most six digits, separated by one space or hyphen.
    loop {
        // The digit group to step back over ends either before a separator
        // the cut follows, or right at the cut when a separator follows it.
        let end = if digit_at(cut) && text[..cut].ends_with([' ', '-']) {
            cut - 1
        } else if text[cut..].starts_with([' ', '-']) && digit_at(cut + 1) {
            cut
        } else {
            break;
        };
        let head = &text[..end];
        let group = &head[head.trim_end_matches(char::is_numeric).len()..];
        if group.is_empty() || group.chars().count() > 6 {
            break;
        }
        let start = end - group.len();
        if head[..start]
            .chars()
            .next_back()
            .is_some_and(|c| is_token_char(c) && c != '-')
        {
            break;
        }
        cut = start;
    }
    cut
}

/// Offset of the first `-----BEGIN` that starts a private-key block not yet
/// closed, or whose header is not complete yet; `text.len()` when none.
fn open_private_key(text: &str) -> usize {
    use std::sync::LazyLock;
    static CLOSED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?s)\A-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----")
            .expect("valid")
    });
    static OPEN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\A-----BEGIN [A-Z ]*PRIVATE KEY-----|\A-----BEGIN[A-Z ]*-*\z").expect("valid")
    });
    text.match_indices("-----BEGIN")
        .map(|(i, _)| i)
        .find(|&i| !CLOSED.is_match(&text[i..]) && OPEN.is_match(&text[i..]))
        .unwrap_or(text.len())
}

/// The runtime guardrail for `kind: "pii"`.
pub struct PiiGuardrail {
    rules: Vec<PiiRule>,
    check_input_enabled: bool,
    check_output_enabled: bool,
    max_buffer_bytes: usize,
    on_buffer_exceeded_fail_open: bool,
    /// `stream_processing_mode: window` as `(window_size, window_overlap_size)`
    /// in chars; `None` holds a streamed response whole (`buffer_full`).
    stream_window: Option<(usize, usize)>,
    /// The row's `fail_open` — see the same field on `KeywordBlocklist`.
    /// `on_buffer_exceeded_fail_open` is a different, narrower knob: it
    /// governs an oversized streamed response, not an unreadable body.
    fail_open: bool,
}

impl PiiGuardrail {
    pub fn new(
        rules: Vec<PiiRule>,
        hook_point: aisix_core::models::GuardrailHookPoint,
        max_buffer_bytes: usize,
        on_buffer_exceeded_fail_open: bool,
    ) -> Self {
        use aisix_core::models::GuardrailHookPoint as HP;
        Self {
            rules,
            check_input_enabled: matches!(hook_point, HP::Input | HP::Both),
            check_output_enabled: matches!(hook_point, HP::Output | HP::Both),
            max_buffer_bytes,
            on_buffer_exceeded_fail_open,
            stream_window: None,
            fail_open: false,
        }
    }

    /// Release streamed output by window (`stream_processing_mode: window`)
    /// instead of holding it whole.
    pub fn with_stream_window(mut self, size_chars: usize, overlap_chars: usize) -> Self {
        self.stream_window = Some((size_chars, overlap_chars));
        self
    }

    /// Apply the row's `fail_open` policy. This kind has no per-hook
    /// split, so the one value governs both.
    pub fn with_fail_open(mut self, fail_open: bool) -> Self {
        self.fail_open = fail_open;
        self
    }

    /// First block-action rule that detects in `text`, for the verdict
    /// reason. Mask-action rules never block.
    fn first_block_match(&self, text: &str) -> Option<&PiiRule> {
        self.rules
            .iter()
            .find(|r| r.action == PiiAction::Block && r.detects(text))
    }

    /// Apply every mask-action rule to `text`, in rule order. `None` when
    /// nothing matched (caller keeps the original untouched).
    fn mask_text(&self, text: &str) -> Option<Redaction> {
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        let mut current = Cow::Borrowed(text);
        for rule in self.rules.iter().filter(|r| r.action == PiiAction::Mask) {
            let (next, count) = rule.mask_all(&current);
            if count > 0 {
                *counts.entry(rule.name.clone()).or_insert(0) += count;
                current = Cow::Owned(next.into_owned());
            }
        }
        if counts.is_empty() {
            None
        } else {
            Some(Redaction {
                text: current.into_owned(),
                counts,
            })
        }
    }
}

#[async_trait]
impl Guardrail for PiiGuardrail {
    fn name(&self) -> &'static str {
        "pii"
    }

    fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    fn runs_on_output(&self) -> bool {
        self.check_output_enabled
    }

    fn runs_on_input(&self) -> bool {
        self.check_input_enabled
    }

    fn fails_closed_on_input(&self) -> bool {
        !self.fail_open
    }

    /// This kind has no `output_fail_open` of its own — the remote kinds
    /// split the policy per hook because only they can have a provider
    /// fail on one side. Here the row-level `fail_open` is the only policy
    /// the operator can express, so it governs both hooks.
    fn fails_closed_on_output(&self) -> bool {
        !self.fail_open
    }

    /// A mask can't be applied retroactively to bytes already on the wire,
    /// so window mode holds back whatever may still be part of a match
    /// ([`Self::stream_release_point`]); `buffer_full` holds the whole
    /// response. Cap + overflow policy come from the row config.
    fn stream_output_policy(&self) -> StreamOutputPolicy {
        match self.stream_window {
            Some((size_chars, overlap_chars)) => StreamOutputPolicy::Window {
                size_chars,
                overlap_chars,
                max_buffer_bytes: self.max_buffer_bytes,
                on_exceeded_fail_open: self.on_buffer_exceeded_fail_open,
                hold_tail: true,
            },
            None => StreamOutputPolicy::BufferFull {
                max_buffer_bytes: self.max_buffer_bytes,
                on_exceeded_fail_open: self.on_buffer_exceeded_fail_open,
            },
        }
    }

    /// Holds back the last `window_overlap_size` chars, a trailing run that
    /// a built-in detector could still extend (a token of the characters
    /// the whitespace-free detectors match, with any digit groups a card
    /// number spaces out before it), and an unfinished private-key block.
    /// The cut never splits a match of any rule, nor two characters a
    /// whitespace-free detector could match together, so the text before it
    /// masks the same on its own as within the whole.
    fn stream_release_point(&self, text: &str, upto: usize) -> usize {
        let Some((_, overlap)) = self.stream_window.filter(|_| self.check_output_enabled) else {
            return upto;
        };
        let mut cut = upto
            .min(tail_start(text, overlap))
            .min(open_private_key(text));
        loop {
            cut = token_boundary(text, cut);
            let crossing = self
                .rules
                .iter()
                .flat_map(|r| r.regex.find_iter(text))
                .filter(|m| m.start() < cut && cut < m.end())
                .map(|m| m.start())
                .min();
            match crossing {
                Some(start) => cut = start,
                None => return cut,
            }
        }
    }

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        if !self.check_input_enabled {
            return GuardrailVerdict::Allow;
        }
        let combined: String = req
            .messages
            .iter()
            .map(crate::message_scan_text)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        match self.first_block_match(&combined) {
            // Reason carries the detector NAME only — never the matched
            // value (#153 + #932 no-leak criterion).
            Some(rule) => {
                GuardrailVerdict::block(format!("input blocked by pii detector '{}'", rule.name))
            }
            None => GuardrailVerdict::Allow,
        }
    }

    async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
        if !self.check_output_enabled {
            return GuardrailVerdict::Allow;
        }
        let text = resp.guardrail_output_text();
        match self.first_block_match(&text) {
            Some(rule) => {
                GuardrailVerdict::block(format!("output blocked by pii detector '{}'", rule.name))
            }
            None => GuardrailVerdict::Allow,
        }
    }

    fn checks_local_segments(&self) -> bool {
        true
    }

    /// Each segment on its own, the way the mask pass rewrites them. A
    /// mask-action hit blocks on a [`SegmentRole::Label`] — an object key
    /// has no rewrite channel, and forwarding it unmasked would defeat the
    /// rule. Reasons carry the detector NAME only (#153).
    fn check_local_segments(
        &self,
        segments: &[ScanSegment],
        input: bool,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let (enabled, side) = if input {
            (self.check_input_enabled, "input")
        } else {
            (self.check_output_enabled, "output")
        };
        if !enabled {
            return (GuardrailVerdict::Allow, Vec::new());
        }
        for seg in segments {
            if let Some(rule) = self.first_block_match(&seg.text) {
                return (
                    GuardrailVerdict::block(format!(
                        "{side} blocked by pii detector '{}'",
                        rule.name
                    )),
                    Vec::new(),
                );
            }
        }
        let unmaskable = segments
            .iter()
            .filter(|seg| seg.role == SegmentRole::Label)
            .find_map(|seg| {
                self.rules
                    .iter()
                    .find(|r| r.action == PiiAction::Mask && r.detects(&seg.text))
            });
        let verdict = unmaskable.map_or(GuardrailVerdict::Allow, |rule| {
            GuardrailVerdict::block(format!(
                "{side} blocked by pii detector '{}' on a field that cannot be masked",
                rule.name
            ))
        });
        (verdict, Vec::new())
    }

    fn redacts_input(&self) -> bool {
        self.check_input_enabled && self.rules.iter().any(|r| r.action == PiiAction::Mask)
    }

    fn redacts_output(&self) -> bool {
        self.check_output_enabled && self.rules.iter().any(|r| r.action == PiiAction::Mask)
    }

    fn redact_input_text(&self, text: &str) -> Option<Redaction> {
        if !self.redacts_input() {
            return None;
        }
        self.mask_text(text)
    }

    fn redact_output_text(&self, text: &str) -> Option<Redaction> {
        if !self.redacts_output() {
            return None;
        }
        self.mask_text(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::models::GuardrailHookPoint;
    use aisix_gateway::{ChatMessage, FinishReason, UsageStats};

    fn guardrail(rules: Vec<PiiRule>) -> PiiGuardrail {
        PiiGuardrail::new(rules, GuardrailHookPoint::Both, 262_144, false)
    }

    fn builtin(id: &str, action: PiiAction) -> PiiRule {
        builtin_rule(id, action).expect("known builtin")
    }

    fn req(msg: &str) -> ChatFormat {
        ChatFormat::new("m", vec![ChatMessage::user(msg)])
    }

    fn resp(content: &str) -> ChatResponse {
        ChatResponse {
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

    #[test]
    fn email_masks_span_only() {
        let g = guardrail(vec![builtin("email", PiiAction::Mask)]);
        let r = g
            .redact_input_text("contact me at alice@example.com please")
            .unwrap();
        assert_eq!(r.text, "contact me at [EMAIL_REDACTED] please");
        assert_eq!(r.counts.get("email"), Some(&1));
    }

    #[test]
    fn china_mobile_masks_standalone_number_only() {
        let g = guardrail(vec![builtin("china_mobile", PiiAction::Mask)]);
        let r = g
            .redact_input_text("我的手机号是 13800138000，请回电")
            .unwrap();
        assert_eq!(r.text, "我的手机号是 [CHINA_MOBILE_REDACTED]，请回电");
        // Embedded in a longer digit run → not a phone → untouched.
        assert!(g.redact_input_text("订单号 913800138000123").is_none());
    }

    #[test]
    fn china_id_card_requires_checksum() {
        let g = guardrail(vec![builtin("china_id_card", PiiAction::Mask)]);
        // Valid checksum (11010519491231002X is the canonical example).
        let r = g
            .redact_input_text("身份证 11010519491231002X 已登记")
            .unwrap();
        assert_eq!(r.text, "身份证 [CHINA_ID_CARD_REDACTED] 已登记");
        // Same shape, broken check digit → untouched.
        assert!(g
            .redact_input_text("身份证 110105194912310021 已登记")
            .is_none());
    }

    #[test]
    fn bank_card_requires_luhn() {
        let g = guardrail(vec![builtin("bank_card", PiiAction::Mask)]);
        // 4111111111111111 passes Luhn.
        let r = g.redact_input_text("card 4111111111111111 ok").unwrap();
        assert_eq!(r.text, "card [BANK_CARD_REDACTED] ok");
        assert!(g.redact_input_text("card 4111111111111112 ok").is_none());
    }

    #[test]
    fn bank_card_matches_the_printed_groupings() {
        let g = guardrail(vec![builtin("bank_card", PiiAction::Mask)]);
        for card in [
            "4111 1111 1111 1111",
            "4111-1111-1111-1111",
            "4111111111111111",
            "3782 822463 10005",
            "3782-822463-10005",
            "3056 930902 5904",
        ] {
            let r = g
                .redact_input_text(&format!("card {card}, thanks"))
                .unwrap_or_else(|| panic!("{card} not detected"));
            assert_eq!(r.text, "card [BANK_CARD_REDACTED], thanks", "{card}");
        }
        for not_a_card in [
            "2026110700123450",
            "2026 1107 0012 3450",
            "4111 1111 1111 1112",
            "3782 822463 10006",
            // A partial number and other groupings stay out of the shape.
            "4111 1111 1111",
            "411 1111 1111 1111",
            // Other separators are not card groupings.
            "4111.1111.1111.1111",
            "4111\n1111\n1111\n1111",
        ] {
            assert!(
                g.redact_input_text(not_a_card).is_none(),
                "{not_a_card} must not be masked"
            );
        }
        // Luhn cannot tell a reference number from a card: this one passes.
        assert!(g.redact_input_text("2026110700123451").is_some());
    }

    fn masked_card(text: &str) -> String {
        guardrail(vec![builtin("bank_card", PiiAction::Mask)])
            .redact_input_text(text)
            .map_or_else(|| text.to_string(), |r| r.text)
    }

    /// Grouped digits only count as a card under a card's prefix, whichever
    /// checksum they would pass.
    #[test]
    fn a_grouped_number_needs_a_card_prefix() {
        for unmasked in [
            "2026 1107 0012 3450",
            "2026 1107 0012 3451",
            "1234 5678 9012 3452",
            // A leading number with a card's prefix hides the card behind it.
            "ref 4026 4111 1111 1111 1111",
        ] {
            assert_eq!(masked_card(unmasked), unmasked);
        }
        assert_eq!(masked_card("2026110700123451"), "[BANK_CARD_REDACTED]");
    }

    #[test]
    fn a_card_after_a_leading_year_keeps_the_year() {
        assert_eq!(
            masked_card("ref 2026 4111 1111 1111 1111"),
            "ref 2026 [BANK_CARD_REDACTED]"
        );
    }

    #[test]
    fn a_grouped_nineteen_digit_number_masks_whole() {
        // Passes Luhn across all 19 digits; its first 16 do not.
        assert_eq!(
            masked_card("card 6222 0212 3456 7890 128 end"),
            "card [BANK_CARD_REDACTED] end"
        );
        // A 16-digit card followed by three digits passes on its first 16.
        assert_eq!(
            masked_card("card 4111 1111 1111 1111 123 end"),
            "card [BANK_CARD_REDACTED] end"
        );
        // Four trailing digits are not part of the grouping.
        assert_eq!(
            masked_card("card 4111 1111 1111 1111 1234 end"),
            "card [BANK_CARD_REDACTED] 1234 end"
        );
        // Neither reading passes.
        assert_eq!(
            masked_card("card 6222 0212 3456 7890 129 end"),
            "card 6222 0212 3456 7890 129 end"
        );
        // An unbroken run is checked whole: the first 16 passing is not enough.
        assert_eq!(masked_card("4111111111111111123"), "4111111111111111123");
    }

    /// A value written straight after, or before, Chinese text is still that
    /// value; an ASCII word character next to it still means a longer token.
    #[test]
    fn builtin_detectors_match_values_touching_cjk_text() {
        let cases = [
            ("email", "邮箱alice@example.com。", "邮箱[EMAIL_REDACTED]。"),
            (
                "china_mobile",
                "手机号13812345678请回电",
                "手机号[CHINA_MOBILE_REDACTED]请回电",
            ),
            (
                "china_id_card",
                "身份证11010519491231002X已登记",
                "身份证[CHINA_ID_CARD_REDACTED]已登记",
            ),
            (
                "bank_card",
                "卡號4111111111111111。",
                "卡號[BANK_CARD_REDACTED]。",
            ),
            (
                "bank_card",
                "卡號4111 1111 1111 1111。",
                "卡號[BANK_CARD_REDACTED]。",
            ),
            ("us_ssn", "号码123-45-6789的", "号码[US_SSN_REDACTED]的"),
            (
                "ip_address",
                "地址192.168.1.100的",
                "地址[IP_ADDRESS_REDACTED]的",
            ),
            (
                "api_key",
                "密钥sk-abcdefghijklmnopqrstuv的",
                "密钥[API_KEY_REDACTED]的",
            ),
            (
                "jwt",
                "令牌eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.dGVzdHNpZ25hdHVyZQ的",
                "令牌[JWT_REDACTED]的",
            ),
        ];
        for (id, text, masked) in cases {
            let g = guardrail(vec![builtin(id, PiiAction::Mask)]);
            let r = g
                .redact_input_text(text)
                .unwrap_or_else(|| panic!("{id} missed {text}"));
            assert_eq!(r.text, masked, "{id}");
        }
        for (id, text) in [
            ("china_mobile", "x13812345678"),
            ("china_mobile", "138123456789"),
            ("china_mobile", "13812345678_1"),
            ("bank_card", "x4111111111111111"),
            ("bank_card", "4111111111111111x"),
            ("us_ssn", "1123-45-6789"),
            ("email", "alice@example.com_x"),
        ] {
            let g = guardrail(vec![builtin(id, PiiAction::Mask)]);
            assert!(g.redact_input_text(text).is_none(), "{id} matched {text}");
        }
    }

    #[test]
    fn api_key_and_jwt_signatures_mask() {
        let g = guardrail(vec![
            builtin("api_key", PiiAction::Mask),
            builtin("jwt", PiiAction::Mask),
        ]);
        let r = g
            .redact_input_text(
                "key sk-abcdefghijklmnopqrstuv and token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.dGVzdHNpZ25hdHVyZQ",
            )
            .unwrap();
        assert_eq!(r.text, "key [API_KEY_REDACTED] and token [JWT_REDACTED]");
        assert_eq!(r.counts.len(), 2);
    }

    #[test]
    fn private_key_block_masks_across_lines() {
        let g = guardrail(vec![builtin("private_key", PiiAction::Mask)]);
        let text = "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----";
        let r = g.redact_input_text(text).unwrap();
        assert_eq!(r.text, "[PRIVATE_KEY_REDACTED]");
    }

    #[test]
    fn custom_pattern_masks_with_sanitised_token() {
        let rule = PiiRule::new("employee id", r"\bEMP-\d{6}\b", PiiAction::Mask, None).unwrap();
        let g = guardrail(vec![rule]);
        let r = g.redact_input_text("badge EMP-123456").unwrap();
        assert_eq!(r.text, "badge [EMPLOYEE_ID_REDACTED]");
        assert_eq!(r.counts.get("employee id"), Some(&1));
    }

    #[tokio::test]
    async fn block_action_blocks_and_names_detector_only() {
        let g = guardrail(vec![builtin("china_id_card", PiiAction::Block)]);
        let v = g.check_input(&req("id 11010519491231002X")).await;
        match v {
            GuardrailVerdict::Block { reason, .. } => {
                assert!(reason.contains("china_id_card"), "reason: {reason}");
                assert!(
                    !reason.contains("11010519491231002X"),
                    "matched value must never appear in the reason: {reason}",
                );
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn mask_action_does_not_block() {
        let g = guardrail(vec![builtin("email", PiiAction::Mask)]);
        assert_eq!(
            g.check_input(&req("mail alice@example.com")).await,
            GuardrailVerdict::Allow,
        );
        assert_eq!(
            g.check_output(&resp("mail alice@example.com")).await,
            GuardrailVerdict::Allow,
        );
    }

    #[tokio::test]
    async fn block_action_checks_output_tool_calls() {
        let g = guardrail(vec![builtin("email", PiiAction::Block)]);
        let mut msg = ChatMessage::assistant("");
        msg.extra.insert(
            "tool_calls".into(),
            serde_json::json!([{
                "function": { "name": "send", "arguments": "{\"to\":\"bob@example.com\"}" }
            }]),
        );
        let r = ChatResponse {
            logprobs: None,
            more_choices: Vec::new(),
            id: "r".into(),
            model: "m".into(),
            message: msg,
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(0, 0),
            service_tier: None,
        };
        assert!(g.check_output(&r).await.is_block());
    }

    #[test]
    fn hook_point_gates_redaction_sides() {
        use aisix_core::models::GuardrailHookPoint as HP;
        let input_only = PiiGuardrail::new(
            vec![builtin("email", PiiAction::Mask)],
            HP::Input,
            262_144,
            false,
        );
        assert!(input_only.redacts_input());
        assert!(!input_only.redacts_output());
        assert!(input_only.redact_output_text("a@b.co").is_none());
        assert!(!input_only.runs_on_output());

        let output_only = PiiGuardrail::new(
            vec![builtin("email", PiiAction::Mask)],
            HP::Output,
            262_144,
            false,
        );
        assert!(!output_only.redacts_input());
        assert!(output_only.redacts_output());
        assert!(output_only.redact_input_text("a@b.co").is_none());
    }

    #[test]
    fn stream_policy_uses_row_buffer_config() {
        let g = PiiGuardrail::new(
            vec![builtin("email", PiiAction::Mask)],
            GuardrailHookPoint::Both,
            1_024,
            true,
        );
        assert_eq!(
            g.stream_output_policy(),
            StreamOutputPolicy::BufferFull {
                max_buffer_bytes: 1_024,
                on_exceeded_fail_open: true,
            },
        );
    }

    #[test]
    fn stream_window_policy_holds_tail() {
        let g = guardrail(vec![builtin("email", PiiAction::Mask)]).with_stream_window(256, 64);
        assert_eq!(
            g.stream_output_policy(),
            StreamOutputPolicy::Window {
                size_chars: 256,
                overlap_chars: 64,
                max_buffer_bytes: 262_144,
                on_exceeded_fail_open: false,
                hold_tail: true,
            },
        );
    }

    /// What window mode releases of `text` now, with an overlap of `overlap`.
    fn released(rules: Vec<PiiRule>, overlap: usize, text: &str) -> &str {
        let g = guardrail(rules).with_stream_window(256, overlap);
        &text[..g.stream_release_point(text, text.len())]
    }

    #[test]
    fn release_point_holds_overlap_and_unfinished_tokens() {
        let email = || vec![builtin("email", PiiAction::Mask)];
        // The overlap is held even when it is clean prose.
        assert_eq!(released(email(), 4, "hello brave world"), "hello brave ");
        // A trailing token is held whole, however long, past the overlap.
        assert_eq!(released(email(), 0, "write to jane.doe@exam"), "write to ");
        assert_eq!(
            released(
                vec![builtin("api_key", PiiAction::Block)],
                0,
                "key sk-abcdefghijklmnopqrstuvwxyz0123"
            ),
            "key ",
        );
        // A finished token followed by a separator is released.
        assert_eq!(released(email(), 0, "mail a@b.co now "), "mail a@b.co now ");
        // CJK text is not a token: it is released up to the trailing token.
        assert_eq!(released(email(), 0, "邮箱是jane@ex"), "邮箱是");
        // A grouped card's earlier groups stay with the unfinished last one.
        assert_eq!(
            released(
                vec![builtin("bank_card", PiiAction::Mask)],
                0,
                "card 4111 1111 1111 11"
            ),
            "card ",
        );
        assert_eq!(
            released(
                vec![builtin("bank_card", PiiAction::Mask)],
                0,
                "card 4111 1111 "
            ),
            "card ",
        );
        assert_eq!(
            released(
                vec![builtin("bank_card", PiiAction::Mask)],
                0,
                "pay 4111-1111-1111 11"
            ),
            "pay ",
        );
        // A cut right before the separator that a last group would follow.
        assert_eq!(
            released(
                vec![builtin("bank_card", PiiAction::Mask)],
                1,
                "card 4111 1111 1111 "
            ),
            "card ",
        );
        // Digits `\d` matches beyond ASCII are held like ASCII ones.
        assert_eq!(
            released(vec![builtin("us_ssn", PiiAction::Mask)], 0, "ssn 123-４"),
            "ssn "
        );
    }

    #[test]
    fn release_point_holds_an_open_private_key() {
        let rules = || vec![builtin("private_key", PiiAction::Mask)];
        assert_eq!(released(rules(), 0, "key: -----BEGIN RSA PRIV"), "key: ");
        assert_eq!(
            released(
                rules(),
                0,
                "key: -----BEGIN RSA PRIVATE KEY-----\nMIIEabc\nxyz "
            ),
            "key: ",
        );
        // Closed, or not a private key: released.
        let closed = "k -----BEGIN PRIVATE KEY-----\nAAA\n-----END PRIVATE KEY----- ok ";
        assert_eq!(released(rules(), 0, closed), closed);
        let cert = "c -----BEGIN CERTIFICATE-----\nAAA ";
        assert_eq!(released(rules(), 0, cert), cert);
    }

    #[test]
    fn release_point_never_splits_a_match() {
        // A custom pattern spanning a space, cut by the overlap.
        let rule = PiiRule::new("emp", r"EMP \d{4}", PiiAction::Mask, None).unwrap();
        assert_eq!(released(vec![rule], 10, "id EMP 1234 done."), "id ");
    }

    #[test]
    fn release_point_releases_everything_in_buffer_full_or_input_only() {
        let g = guardrail(vec![builtin("email", PiiAction::Mask)]);
        assert_eq!(g.stream_release_point("a@b.co", 6), 6);
        let g = PiiGuardrail::new(
            vec![builtin("email", PiiAction::Mask)],
            GuardrailHookPoint::Input,
            1,
            false,
        )
        .with_stream_window(256, 64);
        assert_eq!(g.stream_release_point("a@b.co", 6), 6);
    }

    #[test]
    fn multiple_matches_count_per_detector() {
        let g = guardrail(vec![builtin("email", PiiAction::Mask)]);
        let r = g.redact_input_text("a@x.com then b@y.org").unwrap();
        assert_eq!(r.text, "[EMAIL_REDACTED] then [EMAIL_REDACTED]");
        assert_eq!(r.counts.get("email"), Some(&2));
    }

    #[test]
    fn no_match_returns_none() {
        let g = guardrail(vec![builtin("email", PiiAction::Mask)]);
        assert!(g.redact_input_text("nothing sensitive here").is_none());
    }

    #[test]
    fn ssn_and_ip_mask() {
        let g = guardrail(vec![
            builtin("us_ssn", PiiAction::Mask),
            builtin("ip_address", PiiAction::Mask),
        ]);
        let r = g
            .redact_input_text("ssn 123-45-6789 from 192.168.1.100")
            .unwrap();
        assert_eq!(r.text, "ssn [US_SSN_REDACTED] from [IP_ADDRESS_REDACTED]");
    }

    // ---- capture-group scoping + replacement (AISIX-Cloud#1334) ----

    #[test]
    fn group_scoped_rule_replaces_group_1_only() {
        let rule = PiiRule::new(
            "eda_version",
            r"version\s*:\s*(\d+(?:\.\d+)+)",
            PiiAction::Mask,
            None,
        )
        .unwrap()
        .with_replacement(Some("***".into()));
        let g = guardrail(vec![rule]);
        let r = g.redact_input_text("tool version: 12.1 loaded").unwrap();
        assert_eq!(r.text, "tool version: *** loaded");
        assert_eq!(r.counts.get("eda_version"), Some(&1));
    }

    #[test]
    fn group_scoped_rule_keeps_json_parseable() {
        let rule = PiiRule::new(
            "eda_version",
            r#""version"\s*:\s*"([^"]*)""#,
            PiiAction::Mask,
            None,
        )
        .unwrap()
        .with_replacement(Some("***".into()));
        let g = guardrail(vec![rule]);
        let doc = r#"{"tool":"eda","version": "12.1","cells":42}"#;
        let r = g.redact_input_text(doc).unwrap();
        assert_eq!(r.text, r#"{"tool":"eda","version": "***","cells":42}"#);
        // The acceptance criterion is structural, not textual: the
        // rewritten document must still parse.
        let v: serde_json::Value = serde_json::from_str(&r.text).unwrap();
        assert_eq!(v["version"], "***");
        assert_eq!(v["cells"], 42);
    }

    #[test]
    fn group_scoped_rule_skips_hard_negatives_byte_for_byte() {
        let rule = PiiRule::new(
            "eda_version",
            r"(?:version|版本)\s*[:：]\s*(\d+(?:\.\d+)+)",
            PiiAction::Mask,
            None,
        )
        .unwrap()
        .with_replacement(Some("***".into()));
        let g = guardrail(vec![rule]);
        // Dot-separated numbers everywhere, none anchored by the keyword:
        // zero hits, and None means the caller keeps the original bytes.
        let log = "Elapsed: 12.345s Memory: 4.2 GB node 0.13um top.v:12:1 at 10.2.255.1";
        assert!(g.redact_input_text(log).is_none());
        // Mixed hit + negatives: only the anchored value is rewritten,
        // every other byte survives verbatim (exact-string assertion).
        let mixed = "Elapsed: 12.345s 版本：12.1 at 10.2.255.1";
        let r = g.redact_input_text(mixed).unwrap();
        assert_eq!(r.text, "Elapsed: 12.345s 版本：*** at 10.2.255.1");
    }

    #[test]
    fn group_scoped_validator_checks_group_not_whole_match() {
        // A prefixed card-number rule: the whole match includes "card "
        // which can never pass Luhn. The validator must run on group 1 —
        // otherwise a prefixed pattern silently disables its checksum.
        let rule = PiiRule::new(
            "prefixed_card",
            r"card (\d{13,19})",
            PiiAction::Mask,
            Some(luhn_checksum),
        )
        .unwrap()
        .with_replacement(Some("####".into()));
        let g = guardrail(vec![rule]);
        // 4111111111111111 passes Luhn → masked, prefix kept.
        let r = g.redact_input_text("card 4111111111111111 ok").unwrap();
        assert_eq!(r.text, "card #### ok");
        // Same shape, broken check digit → untouched.
        assert!(g.redact_input_text("card 4111111111111112 ok").is_none());
    }

    #[test]
    fn group_scoped_block_rule_validates_group_too() {
        let rule = PiiRule::new(
            "prefixed_card",
            r"card (\d{13,19})",
            PiiAction::Block,
            Some(luhn_checksum),
        )
        .unwrap();
        let g = guardrail(vec![rule]);
        assert!(g.first_block_match("card 4111111111111111").is_some());
        assert!(g.first_block_match("card 4111111111111112").is_none());
    }

    #[test]
    fn group_not_participating_leaves_match_untouched() {
        // Alternation where only one branch carries group 1: the other
        // branch has no sensitive segment to replace, so it stays as-is.
        let rule = PiiRule::new("opt_group", r"ver=(\d+)|verless", PiiAction::Mask, None)
            .unwrap()
            .with_replacement(Some("***".into()));
        let g = guardrail(vec![rule]);
        let r = g.redact_input_text("ver=42 and verless mode").unwrap();
        assert_eq!(r.text, "ver=*** and verless mode");
        assert_eq!(r.counts.get("opt_group"), Some(&1));
        assert!(g.redact_input_text("verless only").is_none());
    }

    #[test]
    fn replacement_defaults_to_name_token_and_supports_empty() {
        // No replacement → the [<NAME>_REDACTED] default, group-scoped.
        let rule = PiiRule::new("ver", r"version: (\S+)", PiiAction::Mask, None).unwrap();
        let g = guardrail(vec![rule]);
        let r = g.redact_input_text("version: 12.1").unwrap();
        assert_eq!(r.text, "version: [VER_REDACTED]");
        // Empty replacement deletes the span.
        let rule = PiiRule::new("ver", r"version: (\S+)", PiiAction::Mask, None)
            .unwrap()
            .with_replacement(Some(String::new()));
        let g = guardrail(vec![rule]);
        let r = g.redact_input_text("version: 12.1 end").unwrap();
        assert_eq!(r.text, "version:  end");
    }

    #[test]
    fn replacement_without_groups_replaces_whole_match() {
        // Back-compat: no capture group + custom replacement still swaps
        // the entire match.
        let rule = PiiRule::new("ver", r"\bv\d+\.\d+\b", PiiAction::Mask, None)
            .unwrap()
            .with_replacement(Some("vX.Y".into()));
        let g = guardrail(vec![rule]);
        let r = g.redact_input_text("running v12.1 now").unwrap();
        assert_eq!(r.text, "running vX.Y now");
    }

    #[test]
    fn replacement_dollar_is_literal_not_group_expansion() {
        let rule = PiiRule::new("ver", r"version: (\S+)", PiiAction::Mask, None)
            .unwrap()
            .with_replacement(Some("$1".into()));
        let g = guardrail(vec![rule]);
        let r = g.redact_input_text("version: 12.1").unwrap();
        assert_eq!(r.text, "version: $1");
    }

    #[test]
    fn every_builtin_detector_compiles() {
        for (id, _, _) in BUILTIN_DETECTORS {
            let rule = builtin_rule(id, PiiAction::Mask)
                .unwrap_or_else(|| panic!("builtin {id} must compile"));
            // group_scoped is auto-detected from the pattern, so an
            // accidental capturing `(...)` in a builtin would silently
            // narrow its replacement to group 1. Builtins must stay
            // whole-match: use `(?:…)` for grouping.
            assert_eq!(
                rule.regex.captures_len(),
                1,
                "builtin {id} must not declare capture groups",
            );
            assert!(!rule.group_scoped);
        }
        assert!(builtin_rule("no_such_detector", PiiAction::Mask).is_none());
    }
}
