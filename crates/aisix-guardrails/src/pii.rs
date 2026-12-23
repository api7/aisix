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

/// The length of the leading part of a match that is a real value.
type MatchExtent = fn(&str) -> Option<usize>;

/// A keyword that must sit near a match for it to count: the value is only
/// recognised where the text names it.
#[derive(Clone, Copy)]
pub struct KeywordContext {
    /// Case-insensitive regular expression for the keywords.
    keywords: &'static str,
    /// Most characters allowed between a keyword and the value, on either
    /// side.
    within: usize,
}

/// How far a keyword may sit from the value it names.
const KEYWORD_WINDOW: usize = 32;

const fn near(keywords: &'static str) -> Option<KeywordContext> {
    Some(KeywordContext {
        keywords,
        within: KEYWORD_WINDOW,
    })
}

/// One regular expression of a rule. A regex that declares a capture group
/// replaces and validates only group 1 of each match (module docs).
struct Matcher {
    regex: Regex,
    group_scoped: bool,
    context: Option<(Regex, usize)>,
    /// The match does not count inside a longer run of base64: after `/`
    /// or `+`, or followed by a base64 character.
    standalone: bool,
    /// Resume the search at the end of group 1 rather than the whole match,
    /// for a built-in regex whose context after group 1 is one boundary
    /// character the next value may need.
    resume_after_group: bool,
}

impl Matcher {
    fn new(pattern: &str, context: Option<KeywordContext>) -> Result<Self, regex::Error> {
        let regex = regex::RegexBuilder::new(pattern)
            .size_limit(1 << 26)
            .build()?;
        // captures_len() counts group 0 (the whole match), so > 1 means
        // the pattern declares explicit groups. `(?:…)` doesn't count.
        let group_scoped = regex.captures_len() > 1;
        let context = context
            .map(|c| Regex::new(&format!("(?i:{})", c.keywords)).map(|re| (re, c.within)))
            .transpose()?;
        Ok(Self {
            regex,
            group_scoped,
            context,
            standalone: false,
            resume_after_group: false,
        })
    }

    /// The spans this matcher replaces and validates, in order: whole
    /// matches, or group 1 of each match for a group-scoped regex. After a
    /// group-scoped match the search resumes at the end of group 1, so the
    /// boundary character it consumed after one value can open the next.
    fn targets<'t>(&self, text: &'t str) -> Vec<regex::Match<'t>> {
        if !self.group_scoped {
            return self.regex.find_iter(text).collect();
        }
        let mut out = Vec::new();
        let mut at = 0;
        while at <= text.len() {
            let Some(caps) = self.regex.captures_at(text, at) else {
                break;
            };
            let whole = caps.get(0).expect("group 0 always participates");
            let next = match self.target_span(&caps) {
                Some(g) => {
                    out.push(g);
                    if self.resume_after_group {
                        g.end()
                    } else {
                        whole.end()
                    }
                }
                None => whole.end(),
            };
            at = if next > at {
                next
            } else {
                match text[at..].chars().next() {
                    Some(c) => at + c.len_utf8(),
                    None => break,
                }
            };
        }
        out
    }

    /// Whether `text[start..end]` stands on its own rather than inside a
    /// longer run of base64.
    fn stands_alone(&self, text: &str, start: usize, end: usize) -> bool {
        !self.standalone
            || (!text[..start].ends_with(['/', '+'])
                && !text[end..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=')))
    }

    /// Byte ranges the stream window must not cut inside: every raw match,
    /// and for a keyword-scoped matcher every keyword and value close
    /// enough to pair, a value that text still to come could pair with, and
    /// the last stretch of `text`. A range open to text still to come ends at
    /// `usize::MAX`.
    fn hold_ranges(&self, text: &str, out: &mut Vec<(usize, usize)>) {
        let Some((keywords, within)) = &self.context else {
            out.extend(self.regex.find_iter(text).map(|m| (m.start(), m.end())));
            return;
        };
        let reach = within + 64;
        // Whether fewer than `n` chars follow `at`.
        let near_end = |at: usize, n: usize| text[at..].chars().nth(n).is_none();
        let gap = |a: usize, b: usize| text[a..b].chars().count();
        let found: Vec<_> = keywords.find_iter(text).collect();
        // A char is at most four bytes, so a keyword further than this many
        // bytes away is further than `within` chars. `found` does not
        // overlap, so it is ordered by both start and end.
        let bytes = within.saturating_mul(4);
        for m in self.regex.find_iter(text) {
            if near_end(m.end(), *within) {
                out.push((m.start(), usize::MAX));
            }
            let lo = found.partition_point(|k| k.end().saturating_add(bytes) < m.start());
            let hi = found.partition_point(|k| k.start() <= m.end().saturating_add(bytes));
            for k in &found[lo..hi.max(lo)] {
                let paired = if k.end() <= m.start() {
                    gap(k.end(), m.start()) <= *within
                } else if k.start() >= m.end() {
                    gap(m.end(), k.start()) <= *within
                } else {
                    true
                };
                if paired {
                    out.push((k.start().min(m.start()), k.end().max(m.end())));
                }
            }
        }
        // Covers a keyword close enough to the end to pair with a value
        // still to come, and one only partly written.
        out.push((back_chars(text, text.len(), reach), usize::MAX));
    }

    /// The span of `caps` this matcher replaces and validates: group 1 for a
    /// group-scoped regex, the whole match otherwise. `None` when group 1
    /// did not participate in this match (an alternation branch without
    /// it) — the match is then not a detection and stays untouched.
    fn target_span<'t>(&self, caps: &regex::Captures<'t>) -> Option<regex::Match<'t>> {
        caps.get(if self.group_scoped { 1 } else { 0 })
    }

    /// Whether a keyword ends or starts within the allowed distance of
    /// `text[start..end]`, or overlaps it.
    fn keyword_near(&self, text: &str, start: usize, end: usize) -> bool {
        let Some((keywords, within)) = &self.context else {
            return true;
        };
        // Search a little wider than `within` so a keyword that starts
        // outside the window but ends inside it is still found whole.
        let reach = within + 64;
        let lo = back_chars(text, start, reach);
        let hi = text[end..]
            .char_indices()
            .nth(reach)
            .map_or(text.len(), |(i, _)| end + i);
        keywords.find_iter(&text[lo..hi]).any(|k| {
            let (ks, ke) = (lo + k.start(), lo + k.end());
            let gap = if ke <= start {
                text[ke..start].chars().count()
            } else if ks >= end {
                text[end..ks].chars().count()
            } else {
                0
            };
            gap <= *within
        })
    }
}

/// One compiled detector rule.
pub struct PiiRule {
    /// Detector id (built-in) or operator-assigned custom-pattern name.
    /// Surfaced in mask tokens / reasons / counts.
    name: String,
    matchers: Vec<Matcher>,
    action: PiiAction,
    validate: Option<MatchValidator>,
    /// For a format whose regex may run past the value: the length of the
    /// leading part of a match that is the value, or `None` when none is.
    extent: Option<MatchExtent>,
    /// The literal text a masked span is rewritten to: the pre-computed
    /// `[<NAME>_REDACTED]` token, or the operator-configured
    /// `replacement` override (see [`PiiRule::with_replacement`]).
    mask_token: String,
    /// The `api_key` detector, which every `secret_*` detector's format is
    /// part of: it runs after the other rules, so a span both match is
    /// masked once, under the more specific name.
    umbrella: bool,
}

impl PiiRule {
    pub fn new(
        name: impl Into<String>,
        pattern: &str,
        action: PiiAction,
        validate: Option<MatchValidator>,
    ) -> Result<Self, regex::Error> {
        Self::with_matchers(name, &[(pattern, None)], action, validate)
    }

    fn with_matchers(
        name: impl Into<String>,
        patterns: &[(&str, Option<KeywordContext>)],
        action: PiiAction,
        validate: Option<MatchValidator>,
    ) -> Result<Self, regex::Error> {
        let name = name.into();
        let mask_token = mask_token(&name);
        let matchers = patterns
            .iter()
            .map(|(pattern, context)| Matcher::new(pattern, *context))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            name,
            matchers,
            action,
            validate,
            extent: None,
            mask_token,
            umbrella: false,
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

    /// `true` when `target`, a span of `text` a matcher's regex matched, is
    /// a real detection: it passes the checksum validator, and a keyword
    /// sits near it when the matcher needs one.
    ///
    /// Returns the byte range to mask: the target, or for a rule with an
    /// `extent` the leading part of it that is the value.
    fn accepts(
        &self,
        matcher: &Matcher,
        text: &str,
        target: regex::Match<'_>,
    ) -> Option<(usize, usize)> {
        let end = match self.extent {
            Some(extent) => target.start() + extent(target.as_str())?,
            None => target.end(),
        };
        let value = &text[target.start()..end];
        (self.validate.is_none_or(|v| v(value))
            && matcher.stands_alone(text, target.start(), end)
            && matcher.keyword_near(text, target.start(), end))
        .then_some((target.start(), end))
    }

    /// Byte ranges of every validated match in `text`, each matcher's
    /// ranges in order — only group 1 of the match for a group-scoped
    /// matcher, the value's extent for a rule with one. The search resumes
    /// at the end of what was accepted, so a value right after an extent
    /// is still found.
    fn spans(&self, text: &str) -> Vec<(usize, usize)> {
        self.walk(text, None)
    }

    /// [`Self::spans`], also collecting into `raw` the raw match of each
    /// accepted span of a non-group-scoped matcher, and a rejected one
    /// that reaches the end of `text`.
    fn walk(&self, text: &str, mut raw: Option<&mut Vec<(usize, usize)>>) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for m in &self.matchers {
            if m.group_scoped {
                let mut last = 0;
                for g in m.targets(text) {
                    if g.start() < last {
                        continue;
                    }
                    if let Some(span) = self.accepts(m, text, g) {
                        last = span.1;
                        out.push(span);
                    }
                }
                continue;
            }
            let mut at = 0;
            let mut prev_end = None;
            while let Some(g) = m.regex.find_at(text, at) {
                // Like `find_iter`, an empty match right where the previous
                // one ended is not a match.
                let skip = g.is_empty() && prev_end == Some(g.start());
                let accepted = if skip { None } else { self.accepts(m, text, g) };
                // A rejected match that more text cannot extend holds
                // nothing: a shorter value inside it would have been
                // accepted.
                if accepted.is_some() || (!skip && g.end() == text.len()) {
                    if let Some(raw) = raw.as_deref_mut() {
                        raw.push((g.start(), g.end()));
                    }
                }
                let next = match accepted {
                    Some(span) => {
                        out.push(span);
                        span.1
                    }
                    // A rejected match of a rule with an extent may have
                    // taken in the start of a value right after it.
                    None if self.extent.is_some() => text[g.start()..]
                        .chars()
                        .next()
                        .map_or(g.end(), |c| g.start() + c.len_utf8()),
                    None => g.end(),
                };
                prev_end = Some(next);
                at = if next > g.start() {
                    next
                } else {
                    match text[g.start()..].chars().next() {
                        Some(c) => g.start() + c.len_utf8(),
                        None => break,
                    }
                };
            }
        }
        out
    }

    /// Whether any validated match is in `text`.
    fn detects(&self, text: &str) -> bool {
        !self.spans(text).is_empty()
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

/// One regular expression of a built-in detector. A detector may have
/// several, each with its own keyword requirement; they share the id and
/// the validator.
pub struct BuiltinDetector {
    pub id: &'static str,
    pattern: &'static str,
    validate: Option<MatchValidator>,
    extent: Option<MatchExtent>,
    context: Option<KeywordContext>,
}

const fn d(id: &'static str, pattern: &'static str) -> BuiltinDetector {
    BuiltinDetector {
        id,
        pattern,
        validate: None,
        extent: None,
        context: None,
    }
}

const fn checked(
    id: &'static str,
    pattern: &'static str,
    validate: MatchValidator,
) -> BuiltinDetector {
    BuiltinDetector {
        id,
        pattern,
        validate: Some(validate),
        extent: None,
        context: None,
    }
}

impl BuiltinDetector {
    const fn near(mut self, keywords: &'static str) -> Self {
        self.context = near(keywords);
        self
    }
}

/// Built-in detectors other than `api_key` and the `secret_*` ids, whose
/// formats live in [`aisix_core::models::pii_detectors::SECRET_DETECTORS`].
///
/// Patterns lean conservative — word boundaries, checksum validators and,
/// for values that look like any other number, a keyword that names them —
/// because a mask false-positive corrupts user content (worse than a
/// keyword-blocklist false positive, which merely rejects). The boundaries
/// are ASCII (`(?-u:\b)`): a Unicode `\b` counts a CJK character as a word
/// character, so a value written straight after Chinese text would not match.
/// The ids are wire contract, listed in
/// [`aisix_core::models::pii_detectors::PII_DETECTOR_IDS`].
pub const BUILTIN_DETECTORS: &[BuiltinDetector] = &[
    d(
        "email",
        r"(?-u:\b)[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?-u:\b)",
    ),
    // Chinese mainland mobile: 1[3-9] + 9 digits, standalone digit run.
    d("china_mobile", r"(?-u:\b)1[3-9]\d{9}(?-u:\b)"),
    // 18-char Chinese national ID (17 digits + check char), verified with
    // the ISO 7064 MOD 11-2 checksum.
    checked(
        "china_id_card",
        r"(?-u:\b)\d{17}[0-9Xx](?-u:\b)",
        china_id_checksum,
    ),
    // 13–19 digit PAN (bank/credit card), Luhn-verified: an unbroken run of any
    // prefix, or the 4-4-4-4(-3), 4-6-5 and 4-6-4 groups separated by spaces or
    // hyphens. A grouped number must start like a card (2[2-7]xx or 3, 4, 5, 6,
    // 8, 9), because the match cannot be retried from a later group: a leading
    // 4-digit number such as a year would otherwise swallow the card after it
    // and fail Luhn. A leading number with a card's prefix still does.
    checked(
        "bank_card",
        r"(?-u:\b)(?:\d{13,19}|(?:2[2-7]\d{2}|[3-689]\d{3})(?:[ -]\d{4}){3}(?:[ -]\d{3})?|(?:2[2-7]\d{2}|[3-689]\d{3})[ -]\d{6}[ -]\d{4,5})(?-u:\b)",
        bank_card_checksum,
    ),
    d("us_ssn", r"(?-u:\b)\d{3}-\d{2}-\d{4}(?-u:\b)"),
    checked(
        "ip_address",
        r"(?-u:\b)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?-u:\b)",
        plausible_ip,
    ),
    // IPv6, all eight groups.
    d(
        "ip_address",
        r"(?-u:\b)(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?-u:\b)",
    ),
    // IPv6 with `::`. Group 1 is the address; the characters around it keep
    // it from starting or ending inside a longer run of hex digits and colons.
    d(
        "ip_address",
        r"(?:^|[^0-9A-Za-z_:])((?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,5}|(?:[0-9A-Fa-f]{1,4}:){1,7}:|::(?:[0-9A-Fa-f]{1,4}:){0,6}[0-9A-Fa-f]{1,4})(?:$|[^0-9A-Za-z_:])",
    ),
    d(
        "jwt",
        r"(?-u:\b)eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?-u:\b)",
    ),
    d(
        "private_key",
        r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    ),
    // ISO 13616 IBAN, unbroken or in groups of four, verified with ISO 7064
    // MOD 97-10.
    BuiltinDetector {
        id: "iban",
        pattern: r"(?-u:\b)[A-Z]{2}\d{2}(?:[A-Z0-9]{11,30}|(?: [A-Z0-9]{4}){2,7}(?: [A-Z0-9]{1,3})?)(?-u:\b)",
        validate: None,
        extent: Some(iban_extent),
        context: None,
    },
    // IRS ITIN: 9XX-(50-65 | 70-88 | 90-92 | 94-99)-XXXX.
    d(
        "us_itin",
        r"(?-u:\b)9\d{2}-(?:5\d|6[0-5]|7\d|8[0-8]|9[0-24-9])-\d{4}(?-u:\b)",
    ),
    // SSN written without dashes, outside the ranges never issued.
    checked("us_ssn_no_dash", r"(?-u:\b)\d{9}(?-u:\b)", ssn_issuable),
    // HMRC National Insurance number: the first letter is not D, F, I, Q, U
    // or V, the second not D, F, I, O, Q, U or V, and the prefix is not BG,
    // GB, KN, NK, NT, TN or ZZ.
    d(
        "uk_nino",
        r"(?-u:\b)(?:[ACEHJLMOPRSW-Y][A-CEGHJ-NPR-TW-Z]|B[A-CEHJ-NPR-TW-Z]|G[ACEGHJ-NPR-TW-Z]|[KT][A-CEGHJ-MPR-TW-Z]|N[A-CEGHJL-NPRSW-Z]|Z[A-CEGHJ-NPR-TW-Y])(?: ?\d{2} ?\d{2} ?\d{2} ?|-\d{2}-\d{2}-\d{2}-)[A-D](?-u:\b)",
    ),
    // Each EU member state's VAT number format.
    d(
        "eu_vat_id",
        r"(?-u:\b)(?:ATU\d{8}|BE[01]\d{9}|BG\d{9,10}|CY\d{8}[A-Z]|CZ\d{8,10}|(?:DK|FI|HU|LU|MT|SI)\d{8}|(?:DE|EE|EL|PT)\d{9}|ES(?:[A-Z]\d{7}[A-Z0-9]|\d{8}[A-Z])|FR[A-HJ-NP-Z0-9]{2}\d{9}|(?:HR|IT|LV)\d{11}|IE(?:\d[A-Z0-9+*]\d{5}[A-Z]|\d{7}[A-Z]{1,2})|LT(?:\d{9}|\d{12})|NL\d{9}B\d{2}|(?:PL|SK)\d{10}|RO\d{6,10}|SE\d{10}01)(?-u:\b)",
    ),
    // Any member-state prefix and 8–12 characters, near a VAT keyword.
    d(
        "eu_vat_id",
        r"(?-u:\b)(?:AT|BE|BG|CY|CZ|DE|DK|EE|EL|ES|FI|FR|HR|HU|IE|IT|LT|LU|LV|MT|NL|PL|PT|RO|SE|SI|SK)[0-9A-Z]{8,12}(?-u:\b)",
    )
    .near(r"(?-u:\b)(?:vat|v\.a\.t|tva|iva|btw|mwst|value\s*added\s*tax|tax\s*number|tax\s*id|fiscal\s*number|fiscal\s*code)(?-u:\b)"),
    // German tax identification number (Steuer-ID): 11 digits with the
    // ISO 7064 MOD 11,10 check digit, near a keyword.
    checked(
        "de_tax_id",
        r"(?-u:\b)(?:[1-9]\d{10}|[1-9]\d \d{3} \d{3} \d{3}|[1-9]\d-\d{3}-\d{3}-\d{3})(?-u:\b)",
        de_tax_id_checksum,
    )
    .near(r"(?-u:\b)(?:steuer[ -]?(?:id|identifikationsnummer)|steuerliche\s*identifikationsnummer|identifikationsnummer|id[ ._-]?nr|idnr|tax[ -]?id|tin)(?-u:\b)"),
    // International number with a leading `+` and country code (8–15
    // digits). Group 1 is the number; the characters around it keep it from
    // starting or ending inside a longer token.
    d(
        "phone_number",
        r"(?:^|[^A-Za-z0-9_+.-])(\+[1-9](?:\d{7,14}|\d{0,2}(?:(?:[ .-]\(0\))?[ .-](?:\(\d{1,4}\)[ .-]?|\d{1,4}[ .-])\d{3,4}[ .-]\d{4}|(?:[ .-]\(0\))?[ .-](?:\(\d{2,5}\)[ .-]?|\d{2,5}[ .-])\d{5,10}|[ .-]\d{1,3}(?:[ .-]\d{2}){4}|[ .-]\d{2}[ .-]\d{3}(?:[ .-]\d{2}){2}|[ -]\d{7,12})))(?:$|\.(?:$|[^A-Za-z0-9_])|[^A-Za-z0-9_.-])",
    ),
    // Indian Permanent Account Number: the fourth letter is the holder type.
    d(
        "india_pan",
        r"(?-u:\b)[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z](?-u:\b)",
    ),
    // Aadhaar, Verhoeff-verified: 4-4-4 groups not joined to further digit
    // groups (group 1), or 12 digits near an Aadhaar keyword.
    checked(
        "india_aadhaar",
        r"(?:^|[^0-9A-Za-z_ .+-]|(?:^|[^0-9.+-]) )([2-9]\d{3} \d{4} \d{4}|[2-9]\d{3}-\d{4}-\d{4})(?:$|\.(?:$|[^0-9A-Za-z_])|[^0-9A-Za-z_ .-]|[ -](?:$|[^0-9]))",
        aadhaar_checksum,
    ),
    checked("india_aadhaar", r"(?-u:\b)[2-9]\d{11}(?-u:\b)", aadhaar_checksum)
        .near(r"(?-u:\b)(?:aadhaar|aadhar|uidai)(?-u:\b)"),
    // Dutch citizen service number (BSN), 11-proof, near a keyword.
    checked("nl_bsn", r"(?-u:\b)\d{9}(?-u:\b)", bsn_checksum).near(
        r"(?-u:\b)(?:bsn|b\.s\.n|burgerservicenummer|burger\s*service\s*nummer|sofi\s*nummer|sofinummer|persoonsnummer|identificatienummer|citizen\s*service\s*number)(?-u:\b)",
    ),
    // Brazilian CPF, formatted or 11 digits, with both check digits.
    checked(
        "br_cpf",
        r"(?-u:\b)(?:\d{3}\.\d{3}\.\d{3}[-/]\d{2}|\d{11})(?-u:\b)",
        cpf_checksum,
    ),
    // Brazilian CNPJ, formatted, with both check digits: numeric, or
    // alphanumeric (issued since July 2026) with an uppercase base.
    checked(
        "br_cnpj",
        r"(?-u:\b)[0-9A-Z]{2}\.[0-9A-Z]{3}\.[0-9A-Z]{3}/[0-9A-Z]{4}-\d{2}(?-u:\b)",
        cnpj_checksum,
    ),
    // Brazilian RG, formatted. States compute its check digit differently,
    // so none is verified.
    d("br_rg", r"(?-u:\b)\d{1,2}\.\d{3}\.\d{3}-[\dXx](?-u:\b)"),
    // Australian tax file number, 8 or 9 digits with the ATO check, near a
    // keyword.
    checked("au_tfn", r"(?-u:\b)\d{3} ?\d{3} ?\d{2,3}(?-u:\b)", tfn_checksum).near(
        r"(?-u:\b)(?:tfn|t\.f\.n|tax\s*file\s*(?:number|no)|tax\s*file|ato\s*number)(?-u:\b)",
    ),
    // Australian Business Number with its modulus-89 check.
    checked(
        "au_abn",
        r"(?-u:\b)\d{2} ?\d{3} ?\d{3} ?\d{3}(?-u:\b)",
        abn_checksum,
    ),
    // Medicare card number (10 digits, or 11 with the individual reference
    // number) with its check digit.
    checked(
        "au_medicare",
        r"(?-u:\b)[2-6]\d{3} ?\d{5} ?\d(?: ?\d)?(?-u:\b)",
        medicare_checksum,
    ),
    // French social security number (NIR) with its key.
    checked(
        "fr_nir",
        r"(?-u:\b)[12]\d{2}(?:0[1-9]|1[0-2])\d{10}(?-u:\b)",
        nir_checksum,
    ),
    // UAE Emirates ID: 784, birth year, serial, check digit. The check digit's
    // algorithm is not published, so none is verified.
    d("uae_emirates_id", r"(?-u:\b)784-?\d{4}-?\d{7}-?\d(?-u:\b)"),
    // Singapore NRIC/FIN with its check letter (the M series, whose
    // algorithm is not published, by format only).
    checked("sg_nric", r"(?-u:\b)[STFGM][0-9]{7}[A-Z](?-u:\b)", nric_checksum),
    // Canadian Social Insurance Number, Luhn-verified, near a keyword.
    checked(
        "ca_sin",
        r"(?-u:\b)[1-9]\d{2}[ -]\d{3}[ -]\d{3}(?-u:\b)",
        luhn_checksum,
    )
    .near(r"(?-u:\b)(?:social\s*insurance\s*number|social\s*insurance|sin|nas)(?-u:\b)|num[ée]ro\s*d'assurance\s*sociale"),
    // Ontario health card number, Luhn-verified, near a keyword.
    checked(
        "ca_ohip",
        r"(?-u:\b)\d{4}[ -]?\d{3}[ -]?\d{3}[ -]?[A-Z]{2}(?-u:\b)",
        ohip_checksum,
    )
    .near(r"(?-u:\b)(?:ohip(?:\s*number)?|health\s*card(?:\s*number)?|health\s*insurance(?:\s*number)?|ontario\s*health|health\s*number)(?-u:\b)|carte\s*sant[ée]"),
    // Ontario driver's licence, near a keyword.
    d(
        "ca_on_drivers_licence",
        r"(?-u:\b)[A-Z]\d{4}[ -]\d{5}[ -]\d{5}(?-u:\b)",
    )
    .near(r"(?-u:\b)(?:driver'?s?\s*licen[cs]e(?:\s*number)?|ontario\s*licen[cs]e(?:\s*number)?|licen[cs]e\s*number|dl\s*number|permis\s*de\s*conduire)(?-u:\b)|num[ée]ro\s*de\s*permis"),
    // Passport numbers of the US, UK, Germany, France and other EU states,
    // the Netherlands, Canada, India, Australia, China, Japan and Singapore,
    // near a passport keyword.
    d(
        "passport_number",
        r"(?-u:\b)(?:[A-Z]{1,2}\d{6,8}|\d{2}[A-Z]{2}\d{5}|[A-Z]\d{6}[A-Z]{2}|[A-Z]{2}[A-Z0-9]{6}\d|[CFGHJKLMNPRTVWXYZ0-9]{9}|[EeGg]\d{8})(?-u:\b)",
    )
    .near(r"(?-u:\b)(?:passports?|passeport|reisepass|paspoort|pasaporte|passaporto|paszport|travel\s*document)(?-u:\b)|护照|護照|旅券|パスポート"),
    d("sg_bank_account", r"(?-u:\b)\d{3}-\d{5,6}-\d{1,3}(?-u:\b)").near(
        r"(?-u:\b)(?:bank\s*account|account\s*number|dbs|ocbc|uob|posb|savings|current\s*account|bank\s*statement)(?-u:\b)",
    ),
    d("ca_bank_account", r"(?-u:\b)\d{5}[ -]\d{3}[ -]\d{7,12}(?-u:\b)").near(
        r"(?-u:\b)(?:bank\s*account|account\s*number|transit\s*number|institution\s*number|branch\s*number|routing\s*number|direct\s*deposit|void\s*cheque|chequing|savings\s*account)(?-u:\b)|num[ée]ro\s*de\s*compte|d[ée]p[ôo]t\s*direct",
    ),
    // Canadian immigration documents: UCI, study or work permit, IMM forms.
    d(
        "ca_immigration_doc",
        r"(?-u:\b)(?:\d{4}[ -]\d{4}[ -]\d{2}|[TUFW]\d{8,10}|IMM[ -]?\d{4,5})(?-u:\b)",
    )
    .near(r"(?-u:\b)(?:unique\s*client\s*identifier|study\s*permit(?:\s*number)?|work\s*permit(?:\s*number)?|uci|immigration|ircc|permanent\s*resident|pr\s*card|permis\s*de\s*travail|landed\s*immigrant|temporary\s*resident)(?-u:\b)|permis\s*d'[ée]tudes"),
    d("fr_postal_code", r"(?-u:\b)\d{5}(?-u:\b)").near(
        r"(?-u:\b)(?:code\s*postal|postal\s*code|cp|zip\s*code|postcode)(?-u:\b)",
    ),
    d("sg_postal_code", r"(?-u:\b)[0-8]\d{5}(?-u:\b)").near(
        r"(?-u:\b)(?:postal\s*code|postcode|zip\s*code|singapore|blk|block|address|hdb|flat|unit)(?-u:\b)",
    ),
    d(
        "ca_postal_code",
        r"(?-u:\b)[ABCEGHJ-NPRSTVXY]\d[ABCEGHJ-NPRSTV-Z][ -]?\d[ABCEGHJ-NPRSTV-Z]\d(?-u:\b)",
    )
    .near(r"(?-u:\b)(?:postal\s*code|zip\s*code|mailing\s*address|street\s*address|shipping\s*address|home\s*address|code\s*postal|postcode)(?-u:\b)"),
];

/// Look up a built-in detector by id and compile it with `action`.
pub fn builtin_rule(id: &str, action: PiiAction) -> Option<PiiRule> {
    use aisix_core::models::pii_detectors::{API_KEY_DETECTOR, SECRET_DETECTORS};
    let compile = |name: &str, patterns: &[(&str, Option<KeywordContext>)], validate| {
        PiiRule::with_matchers(name, patterns, action, validate)
            .expect("built-in PII detector pattern must compile")
    };
    if id == API_KEY_DETECTOR {
        // One alternation per `standalone` setting, so every format is
        // still scanned in a single pass of each.
        let any = |standalone: bool| {
            SECRET_DETECTORS
                .iter()
                .filter(|s| s.standalone == standalone)
                .map(|s| format!("(?:{})", s.pattern))
                .collect::<Vec<_>>()
                .join("|")
        };
        let (plain, standalone) = (any(false), any(true));
        let mut rule = compile(
            API_KEY_DETECTOR,
            &[(&plain, None), (&standalone, None)],
            None,
        );
        rule.matchers[1].standalone = true;
        rule.umbrella = true;
        return Some(rule);
    }
    if let Some(secret) = SECRET_DETECTORS.iter().find(|s| s.id == Some(id)) {
        let mut rule = compile(id, &[(secret.pattern, None)], None);
        rule.matchers[0].standalone = secret.standalone;
        return Some(rule);
    }
    let rows: Vec<&BuiltinDetector> = BUILTIN_DETECTORS.iter().filter(|d| d.id == id).collect();
    let first = rows.first()?;
    let patterns: Vec<_> = rows.iter().map(|d| (d.pattern, d.context)).collect();
    let mut rule = compile(first.id, &patterns, first.validate);
    rule.extent = first.extent;
    for m in &mut rule.matchers {
        m.resume_after_group = true;
    }
    Some(rule)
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

/// The ASCII digits of `s`, as numbers.
fn digits(s: &str) -> Vec<u32> {
    s.bytes()
        .filter(u8::is_ascii_digit)
        .map(|b| u32::from(b - b'0'))
        .collect()
}

/// Whether `weights` · `digits` is a multiple of `modulus`.
fn weighted_multiple(digits: &[u32], weights: &[u32], modulus: u32) -> bool {
    digits.len() == weights.len()
        && digits
            .iter()
            .zip(weights)
            .map(|(d, w)| d * w)
            .sum::<u32>()
            .is_multiple_of(modulus)
}

/// The longest leading run of whole groups of an IBAN match, unbroken or
/// grouped by four, whose length is in range and passes ISO 7064 MOD 97-10:
/// a grouped match can take in words that follow the IBAN.
fn iban_extent(s: &str) -> Option<usize> {
    let valid = |s: &str| {
        let compact: Vec<u8> = s.bytes().filter(|b| *b != b' ').collect();
        if !(15..=34).contains(&compact.len()) {
            return false;
        }
        let (head, tail) = compact.split_at(4);
        let mut rem = 0u32;
        for b in tail.iter().chain(head) {
            let v = match b {
                b'0'..=b'9' => u32::from(b - b'0'),
                b'A'..=b'Z' => u32::from(b - b'A') + 10,
                _ => return false,
            };
            rem = if v < 10 { rem * 10 + v } else { rem * 100 + v } % 97;
        }
        rem == 1
    };
    let mut end = s.len();
    loop {
        if valid(&s[..end]) {
            return Some(end);
        }
        end = s[..end].rfind(' ')?;
    }
}

/// Not one of the Social Security numbers never issued: area 000, 666 or
/// 900–999, group 00, serial 0000.
fn ssn_issuable(s: &str) -> bool {
    let d = digits(s);
    let n = |r: std::ops::Range<usize>| d[r].iter().fold(0, |a, x| a * 10 + x);
    d.len() == 9 && !matches!(n(0..3), 0 | 666 | 900..) && n(3..5) != 0 && n(5..9) != 0
}

/// German tax ID: in the first ten digits exactly one digit appears twice
/// or three times (never three times in a row) and the others at most
/// once; the eleventh is the ISO 7064 MOD 11,10 check digit.
fn de_tax_id_checksum(s: &str) -> bool {
    let d = digits(s);
    if d.len() != 11 || d[0] == 0 {
        return false;
    }
    let mut counts = [0u8; 10];
    for &x in &d[..10] {
        counts[x as usize] += 1;
    }
    let repeated: Vec<usize> = (0..10).filter(|&i| counts[i] > 1).collect();
    let [digit] = repeated[..] else {
        return false;
    };
    if counts[digit] > 3
        || (counts[digit] == 3
            && d[..10]
                .windows(3)
                .any(|w| w.iter().all(|&x| x as usize == digit)))
    {
        return false;
    }
    let mut product = 10;
    for &x in &d[..10] {
        let mut sum = (x + product) % 10;
        if sum == 0 {
            sum = 10;
        }
        product = (sum * 2) % 11;
    }
    let check = (11 - product) % 10;
    check == d[10]
}

/// Verhoeff check over an Aadhaar number.
fn aadhaar_checksum(s: &str) -> bool {
    const MUL: [[u8; 10]; 10] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
        [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
        [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
        [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
        [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
        [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
        [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
        [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ];
    const PERM: [[u8; 10]; 8] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
        [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
        [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
        [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
        [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
        [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
        [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
    ];
    let d = digits(s);
    d.len() == 12
        && d.iter().rev().enumerate().fold(0u8, |c, (i, &x)| {
            MUL[c as usize][PERM[i % 8][x as usize] as usize]
        }) == 0
}

/// An IPv4 address, or an IPv6 address with a digit and a group of at
/// least three hex digits, so `a[1::2]` and `Foo::Bar` in code are not
/// addresses.
fn plausible_ip(s: &str) -> bool {
    !s.contains(':')
        || (s.bytes().any(|b| b.is_ascii_digit()) && s.split(':').any(|g| g.len() >= 3))
}

/// Dutch BSN 11-proof: weights 9..2 and −1 for the last digit.
fn bsn_checksum(s: &str) -> bool {
    let d = digits(s);
    if d.len() != 9 || d.iter().all(|&x| x == 0) {
        return false;
    }
    let sum: i64 = d[..8]
        .iter()
        .zip((2..=9).rev())
        .map(|(&x, w)| i64::from(x) * w)
        .sum::<i64>()
        - i64::from(d[8]);
    sum % 11 == 0
}

/// Brazilian CPF: two mod-11 check digits, not all digits equal.
fn cpf_checksum(s: &str) -> bool {
    let d = digits(s);
    if d.len() != 11 || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    let check = |n: usize| {
        let sum: u32 = d[..n]
            .iter()
            .zip((2..=n as u32 + 1).rev())
            .map(|(x, w)| x * w)
            .sum();
        (sum * 10 % 11) % 10
    };
    check(9) == d[9] && check(10) == d[10]
}

/// Brazilian CNPJ: two mod-11 check digits over the 12 base characters,
/// each valued at its ASCII code minus 48 (a digit is itself, `A` is 17),
/// which is the original numeric algorithm extended to letters.
fn cnpj_checksum(s: &str) -> bool {
    const W: [u32; 13] = [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2];
    let d: Vec<u32> = s
        .bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|b| u32::from(b) - 48)
        .collect();
    if d.len() != 14 || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    let check = |n: usize| {
        let sum: u32 = d[..n].iter().zip(&W[13 - n..]).map(|(x, w)| x * w).sum();
        match sum % 11 {
            0..=1 => 0,
            r => 11 - r,
        }
    };
    check(12) == d[12] && check(13) == d[13]
}

/// Australian TFN: weighted sum divisible by 11.
fn tfn_checksum(s: &str) -> bool {
    let d = digits(s);
    match d.len() {
        9 => weighted_multiple(&d, &[1, 4, 3, 7, 5, 8, 6, 9, 10], 11),
        8 => weighted_multiple(&d, &[10, 7, 8, 4, 6, 3, 5, 1], 11),
        _ => false,
    }
}

/// Australian ABN: subtract 1 from the first digit, weighted sum divisible
/// by 89.
fn abn_checksum(s: &str) -> bool {
    let mut d = digits(s);
    if d.len() != 11 || d[0] == 0 {
        return false;
    }
    d[0] -= 1;
    weighted_multiple(&d, &[10, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19], 89)
}

/// Australian Medicare: the ninth digit is the weighted sum of the first
/// eight, mod 10.
fn medicare_checksum(s: &str) -> bool {
    let d = digits(s);
    if !(10..=11).contains(&d.len()) {
        return false;
    }
    let sum: u32 = d[..8]
        .iter()
        .zip([1, 3, 7, 9, 1, 3, 7, 9])
        .map(|(x, w)| x * w)
        .sum();
    sum % 10 == d[8]
}

/// French NIR: the two-digit key is 97 minus the first 13 digits mod 97.
fn nir_checksum(s: &str) -> bool {
    let d = digits(s);
    if d.len() != 15 {
        return false;
    }
    let number = d[..13].iter().fold(0u64, |a, &x| a * 10 + u64::from(x));
    let key = u64::from(d[13] * 10 + d[14]);
    97 - number % 97 == key
}

/// Singapore NRIC/FIN check letter for the S, T, F and G series. The M
/// series has no published algorithm and passes on its format.
fn nric_checksum(s: &str) -> bool {
    if !s.is_ascii() {
        return false;
    }
    let b = s.as_bytes();
    let d = digits(&s[1..8]);
    let sum: u32 = d
        .iter()
        .zip([2, 7, 6, 5, 4, 3, 2])
        .map(|(x, w)| x * w)
        .sum();
    let (offset, letters): (u32, &[u8; 11]) = match b[0] {
        b'S' => (0, b"JZIHGFEDCBA"),
        b'T' => (4, b"JZIHGFEDCBA"),
        b'F' => (0, b"XWUTRQPNMLK"),
        b'G' => (4, b"XWUTRQPNMLK"),
        _ => return true,
    };
    letters[((sum + offset) % 11) as usize] == b[8]
}

/// Ontario health number: Luhn over its ten digits; the version code
/// letters are not part of it.
fn ohip_checksum(s: &str) -> bool {
    let number: String = s.chars().filter(char::is_ascii_digit).collect();
    luhn_checksum(&number)
}

/// Characters the whitespace-free built-in detectors match (email, keys,
/// JWT, digit runs, addresses, credential URLs): ASCII alphanumerics,
/// `._%+-@/=~:`, and any digit `\d` matches.
fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || c.is_numeric()
        || matches!(c, '.' | '_' | '%' | '+' | '-' | '@' | '/' | '=' | '~' | ':')
}

/// Byte offset `n` chars before `at` in `text`, or 0.
fn back_chars(text: &str, at: usize, n: usize) -> usize {
    if n == 0 {
        return at;
    }
    text[..at]
        .char_indices()
        .rev()
        .nth(n - 1)
        .map_or(0, |(i, _)| i)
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
            .is_some_and(|c| is_token_char(c) && !matches!(c, '-' | '+' | '/' | '=' | '~' | ':'))
        {
            break;
        }
        cut = start;
    }
    // A leading `+` belongs to the international number after it.
    if text[cut..].starts_with(|c: char| c.is_ascii_digit()) && text[..cut].ends_with('+') {
        cut -= 1;
    }
    cut
}

/// Start of a grouped IBAN or spaced UK National Insurance number that may
/// still be being written at the end of `text`, whose first groups alone
/// match no detector and do not look like one token; `text.len()` when none.
fn open_grouped_value(text: &str) -> usize {
    use std::sync::LazyLock;
    static OPEN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?-u:\b)(?:[A-Z]{2}[0-9]{2}(?: [A-Z0-9]{1,4}){0,8}|[A-Z]{2}(?: ?[0-9]{2}){0,3}(?: ?[0-9])?) ?$",
        )
        .expect("static regex")
    });
    OPEN.find(text).map_or(text.len(), |m| m.start())
}

/// Start of an international phone number that may still be being written
/// at the end of `text` — a `+` and country code followed by the digits,
/// separators and parentheses of its grouping, which alone match no
/// detector and need not look like one token; `text.len()` when none.
fn open_phone_number(text: &str) -> usize {
    use std::sync::LazyLock;
    static OPEN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?:^|[^A-Za-z0-9_+.-])(\+[1-9][\d .()-]{0,32})$").expect("static regex")
    });
    OPEN.captures(text)
        .and_then(|c| c.get(1))
        .map_or(text.len(), |m| m.start())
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
        mut rules: Vec<PiiRule>,
        hook_point: aisix_core::models::GuardrailHookPoint,
        max_buffer_bytes: usize,
        on_buffer_exceeded_fail_open: bool,
    ) -> Self {
        use aisix_core::models::GuardrailHookPoint as HP;
        // `api_key` yields to the specific ids whatever its position.
        rules.sort_by_key(|r| r.umbrella);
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
        // Every rule reads the original text, so one rule's mask never
        // changes what another sees. A span overlapping spans taken earlier
        // merges with them and stays under the earliest rule among them.
        let rules: Vec<&PiiRule> = self
            .rules
            .iter()
            .filter(|r| r.action == PiiAction::Mask)
            .collect();
        let mut taken: Vec<(usize, usize, usize)> = Vec::new();
        for (idx, rule) in rules.iter().enumerate() {
            for (mut start, mut end) in rule.spans(text) {
                let mut owner = idx;
                taken.retain(|&(s, e, o)| {
                    let overlaps = s < end && start < e;
                    if overlaps {
                        start = start.min(s);
                        end = end.max(e);
                        owner = owner.min(o);
                    }
                    !overlaps
                });
                taken.push((start, end, owner));
            }
        }
        if taken.is_empty() {
            return None;
        }
        // An empty span sorts before a span starting at the same byte.
        taken.sort_unstable_by_key(|&(s, e, _)| (s, e));
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        let mut out = String::with_capacity(text.len());
        let mut last = 0;
        for (s, e, owner) in taken {
            *counts.entry(rules[owner].name.clone()).or_insert(0) += 1;
            out.push_str(&text[last..s]);
            out.push_str(&rules[owner].mask_token);
            last = e;
        }
        out.push_str(&text[last..]);
        Some(Redaction { text: out, counts })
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
            .min(open_private_key(text))
            .min(open_grouped_value(text))
            .min(open_phone_number(text));
        let mut holds = Vec::new();
        for rule in &self.rules {
            for m in &rule.matchers {
                m.hold_ranges(text, &mut holds);
            }
            // The walk resumes inside a raw match that ran past a value,
            // so it finds matches `find_iter` does not.
            if rule.extent.is_some() {
                rule.walk(text, Some(&mut holds));
            }
        }
        loop {
            cut = token_boundary(text, cut);
            let crossing = holds
                .iter()
                .filter(|(start, end)| *start < cut && cut < *end)
                .map(|(start, _)| *start)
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
        use aisix_core::models::pii_detectors::builtin_detector_ids;
        for id in builtin_detector_ids() {
            let rule = builtin_rule(id, PiiAction::Mask)
                .unwrap_or_else(|| panic!("builtin {id} must compile"));
            // group_scoped is auto-detected from the pattern, so an
            // accidental capturing `(...)` would silently narrow the
            // replacement. A built-in regex declares at most the one group
            // it masks: use `(?:…)` for any other grouping.
            for m in &rule.matchers {
                assert!(
                    m.regex.captures_len() <= 2,
                    "builtin {id} declares more than one capture group",
                );
            }
        }
        assert!(builtin_rule("no_such_detector", PiiAction::Mask).is_none());
    }

    /// The detector table and the resource schema's enum name the same ids.
    #[test]
    fn detector_table_matches_the_wire_ids() {
        use aisix_core::models::pii_detectors::{PII_DETECTOR_IDS, SECRET_DETECTORS};
        let table: std::collections::BTreeSet<&str> =
            BUILTIN_DETECTORS.iter().map(|d| d.id).collect();
        let wire: std::collections::BTreeSet<&str> = PII_DETECTOR_IDS.iter().copied().collect();
        assert_eq!(table, wire);
        for s in SECRET_DETECTORS {
            let re = Regex::new(s.pattern).expect("secret pattern compiles");
            assert_eq!(re.captures_len(), 1, "{:?} must not capture", s.id);
            if let Some(id) = s.id {
                assert!(id.starts_with("secret_"), "{id}");
                assert!(!PII_DETECTOR_IDS.contains(&id), "{id}");
            }
        }
    }

    /// `n` alphanumerics of mixed case, built at run time so no fixture
    /// below is a literal credential.
    fn alnum(n: usize) -> String {
        "aB3dE5fG7hJ9kL2mN4pQ6rS8tU"
            .chars()
            .cycle()
            .take(n)
            .collect()
    }

    fn hex(n: usize) -> String {
        "0123456789abcdef".chars().cycle().take(n).collect()
    }

    fn upper(n: usize) -> String {
        "A1B2C3D4E5F6G7H8J9K0".chars().cycle().take(n).collect()
    }

    fn uuid() -> String {
        format!("{}-{}-{}-{}-{}", hex(8), hex(4), hex(4), hex(4), hex(12))
    }

    /// A value each `secret_*` detector matches, and a near miss it does not.
    fn secret_fixtures() -> Vec<(&'static str, String, String)> {
        let a = alnum;
        let h = hex;
        let u = upper;
        let bech32: String = "QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7L"
            .chars()
            .cycle()
            .take(58)
            .collect();
        vec![
            (
                "secret_1password_secret_key",
                format!("A3-{}-{}-{}-{}-{}", u(6), u(11), u(5), u(5), u(5)),
                format!("A3-{}-{}-{}-{}-{}", a(6), a(11), a(5), a(5), a(5)),
            ),
            (
                "secret_1password_service_account_token",
                format!("ops_eyJ{}", a(260)),
                format!("ops_eyJ{}", a(100)),
            ),
            (
                "secret_adobe_client_secret",
                format!("p8e-{}", a(32)),
                format!("p8e-{}", a(20)),
            ),
            (
                "secret_age_secret_key",
                format!("AGE-SECRET-KEY-1{bech32}"),
                format!("AGE-SECRET-KEY-1{}", "B".repeat(58)),
            ),
            (
                "secret_airtable_token",
                format!("pat{}.{}", a(14), h(64)),
                format!("pat{}.{}", a(14), h(10)),
            ),
            (
                "secret_alibaba_access_key_id",
                format!("LTAI{}", a(20)),
                format!("LTAI{}", a(10)),
            ),
            (
                "secret_anthropic_api_key",
                format!("sk-ant-api03-{}", a(40)),
                format!("sk-ant-{}", a(5)),
            ),
            (
                "secret_artifactory_token",
                format!("AKCp{}", a(69)),
                format!("AKCp{}", a(20)),
            ),
            (
                "secret_atlassian_api_token",
                format!("ATATT3{}", a(30)),
                format!("ATATT3{}", a(5)),
            ),
            (
                "secret_authress_access_key",
                format!("sc_{}.{}.acc_{}.{}", a(10), a(5), a(12), a(40)),
                format!("sc_{}.{}.{}.{}", a(10), a(5), a(12), a(40)),
            ),
            (
                "secret_aws_access_key_id",
                format!("AKIA{}", u(16)),
                format!("AKIA{}", u(10)),
            ),
            (
                "secret_aws_bedrock_api_key",
                format!("ABSK{}", a(120)),
                format!("ABSK{}", a(50)),
            ),
            (
                "secret_azure_ad_client_secret",
                format!("abc1Q~{}", a(32)),
                format!("abc1Q-{}", a(32)),
            ),
            (
                "secret_brevo_api_key",
                format!("xkeysib-{}-{}", h(64), a(16)),
                format!("xkeysib-{}", h(10)),
            ),
            (
                "secret_clickhouse_api_secret",
                format!("4b1d{}", a(38)),
                format!("4b1d{}", a(10)),
            ),
            (
                "secret_clojars_token",
                format!("CLOJARS_{}", a(60)),
                format!("CLOJARS_{}", a(10)),
            ),
            (
                "secret_cloudflare_origin_ca_key",
                format!("v1.0-{}-{}", h(24), h(146)),
                format!("v1.0-{}-{}", h(24), h(10)),
            ),
            (
                "secret_database_connection_string",
                format!("postgres://app:{}@db.internal:5432/main", a(12)),
                "postgres://db.internal:5432/main".to_owned(),
            ),
            (
                "secret_databricks_token",
                format!("dapi{}", h(32)),
                format!("dapi{}", h(10)),
            ),
            (
                "secret_defined_networking_token",
                format!("dnkey-{}-{}", a(26), a(52)),
                format!("dnkey-{}", a(10)),
            ),
            (
                "secret_digitalocean_token",
                format!("dop_v1_{}", h(64)),
                format!("dop_v1_{}", h(20)),
            ),
            (
                "secret_doppler_token",
                format!("dp.pt.{}", a(43)),
                format!("dp.xx.{}", a(43)),
            ),
            (
                "secret_duffel_token",
                format!("duffel_test_{}", a(43)),
                format!("duffel_prod_{}", a(43)),
            ),
            (
                "secret_dynatrace_token",
                format!("dt0c01.{}.{}", u(24), a(64)),
                format!("dt0c01.{}", a(10)),
            ),
            (
                "secret_easypost_api_key",
                format!("EZAK{}", a(54)),
                format!("EZAK{}", a(10)),
            ),
            (
                "secret_facebook_access_token",
                format!("EAAM{}", a(110)),
                format!("EAAM{}", a(20)),
            ),
            (
                "secret_flutterwave_key",
                format!(
                    "FLWSECK_TEST-{}-X",
                    "abcdefgh0123".repeat(3).get(..32).unwrap()
                ),
                format!("FLWSECK_TEST-{}-X", "z".repeat(32)),
            ),
            (
                "secret_flyio_token",
                format!("fo1_{}", a(43)),
                format!("fo1_{}", a(10)),
            ),
            (
                "secret_frameio_token",
                format!("fio-u-{}", a(64)),
                format!("fio-u-{}", a(10)),
            ),
            (
                "secret_github_token",
                format!("ghp_{}", a(36)),
                format!("ghx_{}", a(36)),
            ),
            (
                "secret_gitlab_token",
                format!("glpat-{}", a(20)),
                format!("glpat-{}", a(5)),
            ),
            (
                "secret_google_api_key",
                format!("AIza{}", a(35)),
                format!("AIza{}", a(10)),
            ),
            (
                "secret_google_oauth_client_secret",
                format!("GOCSPX-{}", a(28)),
                format!("GOCSPX-{}", a(5)),
            ),
            (
                "secret_grafana_token",
                format!("glsa_{}_{}", a(32), h(8)),
                format!("glsa_{}", a(10)),
            ),
            (
                "secret_harness_token",
                format!("pat.{}.{}.{}", a(22), a(24), a(20)),
                format!("pat.{}.{}", a(22), a(24)),
            ),
            (
                "secret_hashicorp_terraform_token",
                format!("{}.atlasv1.{}", a(14), a(65)),
                format!("{}.atlasv2.{}", a(14), a(65)),
            ),
            (
                "secret_hashicorp_vault_token",
                format!("hvs.{}", a(95)),
                format!("hvs.{}", a(20)),
            ),
            (
                "secret_heroku_api_key",
                format!("HRKU-AA{}", a(58)),
                format!("HRKU-AA{}", a(10)),
            ),
            (
                "secret_huggingface_token",
                format!("hf_{}", a(34)),
                format!("hf_{}", a(10)),
            ),
            (
                "secret_infracost_token",
                format!("ico-{}", a(32)),
                format!("ico-{}", a(10)),
            ),
            (
                "secret_intra42_client_secret",
                format!("s-s4t2ud-{}", h(64)),
                format!("s-s4t2xx-{}", h(64)),
            ),
            (
                "secret_langfuse_api_key",
                format!("sk-lf-{}", a(20)),
                format!("sk-lf-{}", a(5)),
            ),
            (
                "secret_linear_api_key",
                format!("lin_api_{}", a(40)),
                format!("lin_api_{}", a(10)),
            ),
            (
                "secret_mapbox_token",
                format!("pk.eyJ{}.{}", a(60), a(22)),
                format!("pk.abc{}.{}", a(60), a(22)),
            ),
            (
                "secret_maxmind_license_key",
                format!("{}_{}_mmk", a(6), a(29)),
                format!("{}_{}_mmx", a(6), a(29)),
            ),
            (
                "secret_microsoft_teams_webhook_url",
                format!(
                    "https://acme.webhook.office.com/webhookb2/{}@{}/IncomingWebhook/{}/{}",
                    uuid(),
                    uuid(),
                    h(32),
                    uuid()
                ),
                format!(
                    "https://acme.webhook.office.com/webhookb3/{}@{}",
                    uuid(),
                    uuid()
                ),
            ),
            (
                "secret_new_relic_api_key",
                format!("NRAK-{}", u(27)),
                format!("NRAK-{}", u(10)),
            ),
            (
                "secret_notion_token",
                format!("ntn_{}{}", "12345678901", a(35)),
                format!("ntn_{}", a(20)),
            ),
            (
                "secret_npm_token",
                format!("npm_{}", a(36)),
                format!("npm_{}", a(20)),
            ),
            (
                "secret_octopus_deploy_api_key",
                format!("API-{}", u(26)),
                format!("API-{}", u(10)),
            ),
            (
                "secret_openai_api_key",
                format!("sk-proj-{}", a(40)),
                format!("sk-{}", a(40)),
            ),
            (
                "secret_openrouter_api_key",
                format!("sk-or-v1-{}", h(64)),
                format!("sk-or-v1-{}", h(10)),
            ),
            (
                "secret_openshift_token",
                format!("sha256~{}", a(43)),
                format!("sha256~{}", a(10)),
            ),
            (
                "secret_perplexity_api_key",
                format!("pplx-{}", a(48)),
                format!("pplx-{}", a(10)),
            ),
            (
                "secret_planetscale_token",
                format!("pscale_tkn_{}", a(40)),
                format!("pscale_tkn_{}", a(10)),
            ),
            (
                "secret_plaid_access_token",
                format!("access-sandbox-{}", uuid()),
                format!("access-staging-{}", uuid()),
            ),
            (
                "secret_postman_api_key",
                format!("PMAK-{}-{}", h(24), h(34)),
                format!("PMAK-{}", h(10)),
            ),
            (
                "secret_prefect_token",
                format!("pnu_{}", a(36)),
                format!("pnu_{}", a(10)),
            ),
            (
                "secret_pulumi_token",
                format!("pul-{}", h(40)),
                format!("pul-{}", h(10)),
            ),
            (
                "secret_pypi_token",
                format!("pypi-AgEIcHlwaS5vcmc{}", a(60)),
                format!("pypi-AgEIcHlwaS5vcmc{}", a(10)),
            ),
            (
                "secret_readme_api_key",
                format!("rdme_{}", h(70)),
                format!("rdme_{}", h(10)),
            ),
            (
                "secret_rubygems_token",
                format!("rubygems_{}", h(48)),
                format!("rubygems_{}", h(10)),
            ),
            (
                "secret_scalingo_token",
                format!("tk-us-{}", a(48)),
                format!("tk-us-{}", a(10)),
            ),
            (
                "secret_sendgrid_api_key",
                format!("SG.{}.{}", a(22), a(43)),
                format!("SG.{}.{}", a(5), a(5)),
            ),
            (
                "secret_sentry_token",
                format!("sntryu_{}", h(64)),
                format!("sntryu_{}", h(10)),
            ),
            (
                "secret_settlemint_token",
                format!("sm_pat_{}", a(16)),
                format!("sm_pat_{}", a(5)),
            ),
            (
                "secret_shippo_token",
                format!("shippo_live_{}", h(40)),
                format!("shippo_live_{}", h(10)),
            ),
            (
                "secret_shopify_token",
                format!("shpat_{}", h(32)),
                format!("shpat_{}", h(10)),
            ),
            (
                "secret_sidekiq_credential_url",
                format!("https://{}:{}@gems.contribsys.com", h(8), h(8)),
                "https://gems.contribsys.com".to_owned(),
            ),
            (
                "secret_slack_token",
                format!("xoxb-1234567890-{}", a(20)),
                format!("xoxz-{}", a(20)),
            ),
            (
                "secret_slack_webhook_url",
                format!("https://hooks.slack.com/services/T0000/B0000/{}", a(24)),
                "https://hooks.slack.com/help".to_owned(),
            ),
            (
                "secret_sonarqube_token",
                format!("squ_{}", h(40)),
                format!("squ_{}", h(10)),
            ),
            (
                "secret_sourcegraph_token",
                format!("sgp_{}", h(40)),
                format!("sgp_{}", h(10)),
            ),
            (
                "secret_square_token",
                format!("sq0atp-{}", a(30)),
                format!("sq0atp-{}", a(5)),
            ),
            (
                "secret_stripe_api_key",
                format!("sk_{}_{}", "live", a(24)),
                format!("sk_{}_{}", "dev", a(24)),
            ),
            (
                "secret_twilio_api_key",
                format!("SK{}", h(32)),
                format!("SK{}", h(10)),
            ),
            (
                "secret_twitter_bearer_token",
                format!("{}{}", "A".repeat(22), a(90)),
                format!("{}{}", "A".repeat(10), a(90)),
            ),
            (
                "secret_typeform_token",
                format!("tfp_{}", a(59)),
                format!("tfp_{}", a(10)),
            ),
            (
                "secret_yandex_api_key",
                format!("AQVN{}", a(36)),
                format!("AQVN{}", a(10)),
            ),
            (
                "secret_yandex_iam_token",
                format!("t1.{}.{}", a(20), a(86)),
                format!("t1.{}.{}", a(20), a(10)),
            ),
        ]
    }

    #[test]
    fn every_secret_detector_masks_its_format_and_skips_a_near_miss() {
        use aisix_core::models::pii_detectors::SECRET_DETECTORS;
        let fixtures = secret_fixtures();
        let covered: std::collections::BTreeSet<&str> =
            fixtures.iter().map(|(id, _, _)| *id).collect();
        let ids: std::collections::BTreeSet<&str> =
            SECRET_DETECTORS.iter().filter_map(|s| s.id).collect();
        assert_eq!(covered, ids, "every secret_* id needs a fixture");
        for (id, positive, negative) in &fixtures {
            let g = guardrail(vec![builtin(id, PiiAction::Mask)]);
            let r = g
                .redact_input_text(&format!("token {positive} end"))
                .unwrap_or_else(|| panic!("{id} must match its format"));
            assert_eq!(r.text, format!("token {} end", mask_token(id)), "{id}");
            assert_eq!(r.counts.get(*id), Some(&1), "{id}");
            assert!(
                g.redact_input_text(&format!("token {negative} end"))
                    .is_none(),
                "{id} must not match {negative}",
            );
        }
    }

    #[test]
    fn api_key_matches_every_secret_format_under_its_own_name() {
        let g = guardrail(vec![builtin("api_key", PiiAction::Mask)]);
        let mut formats: Vec<String> = secret_fixtures().into_iter().map(|(_, p, _)| p).collect();
        // An `sk-` key with no service marker, which only `api_key` names.
        formats.push(format!("sk-{}", alnum(32)));
        for positive in formats {
            let r = g
                .redact_input_text(&format!("token {positive} end"))
                .unwrap_or_else(|| panic!("api_key must match {positive}"));
            assert_eq!(r.text, "token [API_KEY_REDACTED] end", "{positive}");
            assert_eq!(r.counts.get("api_key"), Some(&1));
        }
    }

    #[test]
    fn a_span_matched_by_api_key_and_a_secret_id_is_masked_once_under_the_secret_id() {
        let github = format!("ghp_{}", alnum(36));
        let other = format!("sk-{}", alnum(32));
        let text = format!("a {github} b {other} c");
        // `api_key` listed first still yields to the specific id.
        let g = guardrail(vec![
            builtin("api_key", PiiAction::Mask),
            builtin("secret_github_token", PiiAction::Mask),
        ]);
        let r = g.redact_input_text(&text).unwrap();
        assert_eq!(
            r.text,
            "a [SECRET_GITHUB_TOKEN_REDACTED] b [API_KEY_REDACTED] c"
        );
        assert_eq!(r.counts.get("secret_github_token"), Some(&1));
        assert_eq!(r.counts.get("api_key"), Some(&1));
        // The same holds for blocking: the reason names the specific id.
        let g = guardrail(vec![
            builtin("api_key", PiiAction::Block),
            builtin("secret_github_token", PiiAction::Block),
        ]);
        assert_eq!(
            g.first_block_match(&github).unwrap().name,
            "secret_github_token"
        );
        assert_eq!(g.first_block_match(&other).unwrap().name, "api_key");
        // Two specific ids never both report one span.
        let g = guardrail(vec![
            builtin("secret_openai_api_key", PiiAction::Mask),
            builtin("secret_anthropic_api_key", PiiAction::Mask),
            builtin("api_key", PiiAction::Mask),
        ]);
        let ant = format!("sk-ant-api03-{}", alnum(40));
        let r = g.redact_input_text(&format!("{ant} {other}")).unwrap();
        assert_eq!(
            r.text,
            "[SECRET_ANTHROPIC_API_KEY_REDACTED] [API_KEY_REDACTED]"
        );
        assert_eq!(r.counts.values().sum::<u32>(), 2);
    }

    /// A value each new detector matches, and one it does not.
    const PII_FIXTURES: &[(&str, &str, &str)] = &[
        (
            "iban",
            "IBAN DE89 3704 0044 0532 0130 00 ok",
            "IBAN DE89 3704 0044 0532 0130 01 ok",
        ),
        (
            "iban",
            "to GB82WEST12345698765432 now",
            "to GB82WEST12345698765433 now",
        ),
        (
            "iban",
            "pay DE89 3704 0044 0532 0130 00 AB now",
            "pay DE00 3704 0044 0532 0130 00 now",
        ),
        ("us_itin", "ITIN 912-70-1234.", "ITIN 912-40-1234."),
        ("us_ssn_no_dash", "ssn 123456789 ok", "ssn 666123456 ok"),
        ("uk_nino", "NI AB 12 34 56 C ok", "NI BG 12 34 56 C ok"),
        ("eu_vat_id", "VAT DE123456789 ok", "ref DE12345 ok"),
        ("eu_vat_id", "VAT no. AT12345678901", "Order AT12345678901"),
        (
            "de_tax_id",
            "Steuer-ID: 86095742719",
            "Steuer-ID: 86095742718",
        ),
        ("de_tax_id", "IdNr 86 095 742 719", "Rechnung 86095742719"),
        (
            "phone_number",
            "call +44 20 7946 0958 now",
            "call 020 7946 0958 now",
        ),
        ("phone_number", "call +14155552671.", "call 14155552671."),
        ("india_pan", "PAN ABCPE1234F", "PAN ABCXE1234F"),
        (
            "india_aadhaar",
            "id 2345 6789 0124 ok",
            "id 2345 6789 0125 ok",
        ),
        (
            "india_aadhaar",
            "Aadhaar: 234567890124",
            "Ref: 234567890124",
        ),
        ("nl_bsn", "BSN: 111222333", "nummer 111222333"),
        ("br_cpf", "CPF 529.982.247-25", "CPF 529.982.247-26"),
        ("br_cpf", "CPF 52998224725", "CPF 52998224726"),
        (
            "br_cnpj",
            "CNPJ 11.222.333/0001-81",
            "CNPJ 11.222.333/0001-82",
        ),
        (
            "br_cnpj",
            "CNPJ 12.ABC.345/01DE-35",
            "CNPJ 12.ABC.345/01DE-36",
        ),
        ("br_rg", "RG 12.345.678-9", "RG 12.345.678"),
        ("au_tfn", "TFN 123 456 782", "ref 123 456 782"),
        ("au_abn", "ABN 51 824 753 556", "ABN 51 824 753 557"),
        ("au_medicare", "card 2123 45670 1", "card 2123 45671 1"),
        ("fr_nir", "NIR 184127645108946", "NIR 184127645108947"),
        (
            "uae_emirates_id",
            "EID 784-1990-1234567-1",
            "EID 785-1990-1234567-1",
        ),
        ("sg_nric", "NRIC S1234567D", "NRIC S1234567A"),
        ("ca_sin", "SIN: 130-692-544", "SIN: 130-692-545"),
        ("ca_sin", "SIN 130 692 544", "single 130 692 544"),
        ("ca_ohip", "OHIP 1234-567-897-AB", "OHIP 1234-567-898-AB"),
        (
            "ca_on_drivers_licence",
            "driver's licence: A1234-56789-01234",
            "ref A1234-56789-01234",
        ),
        ("passport_number", "Reisepass C01X00T47", "Order C01X00T47"),
        (
            "passport_number",
            "passport no. 123456789",
            "invoice 123456789",
        ),
        (
            "passport_number",
            "护照号码：E12345678",
            "订单号：E12345678",
        ),
        (
            "sg_bank_account",
            "DBS account 123-456789-001",
            "ref 123-456789-001",
        ),
        (
            "ca_bank_account",
            "direct deposit 12345-003-1234567",
            "ref 12345-003-1234567",
        ),
        ("ca_immigration_doc", "UCI 1234-5678-90", "ref 1234-5678-90"),
        ("fr_postal_code", "code postal 75008", "total 75008"),
        ("sg_postal_code", "postal code 238823", "total 238823"),
        ("ca_postal_code", "postal code K1A 0B1", "ref K1A 0B1"),
        ("ip_address", "host 2001:db8::1 up", "use std::vector here"),
        (
            "ip_address",
            "host 2001:0db8:85a3:0000:0000:8a2e:0370:7334 up",
            "time 12:30:45 up",
        ),
    ];

    #[test]
    fn every_new_pii_detector_masks_its_format_and_skips_a_near_miss() {
        for (id, positive, negative) in PII_FIXTURES {
            let g = guardrail(vec![builtin(id, PiiAction::Mask)]);
            let r = g
                .redact_input_text(positive)
                .unwrap_or_else(|| panic!("{id} must match {positive:?}"));
            assert_eq!(
                r.counts.get(*id),
                Some(&1),
                "{id} in {positive:?}: {}",
                r.text
            );
            assert!(r.text.contains(&mask_token(id)), "{id}: {}", r.text);
            assert!(
                g.redact_input_text(negative).is_none(),
                "{id} must not match {negative:?}",
            );
        }
        let covered: std::collections::BTreeSet<&str> =
            PII_FIXTURES.iter().map(|(id, _, _)| *id).collect();
        for id in aisix_core::models::pii_detectors::PII_DETECTOR_IDS {
            let existing = [
                "email",
                "china_mobile",
                "china_id_card",
                "bank_card",
                "us_ssn",
                "jwt",
                "private_key",
            ];
            assert!(
                covered.contains(id) || existing.contains(id),
                "{id} needs a fixture"
            );
        }
    }

    #[test]
    fn keyword_must_sit_within_the_window_on_either_side() {
        let g = guardrail(vec![builtin("nl_bsn", PiiAction::Mask)]);
        // After the value.
        assert!(g.redact_input_text("111222333 is my BSN").is_some());
        // Too far away on both sides.
        let far = format!("BSN{}111222333", " ".repeat(KEYWORD_WINDOW + 1));
        assert!(g.redact_input_text(&far).is_none());
        let edge = format!("BSN{}111222333", " ".repeat(KEYWORD_WINDOW));
        assert!(g.redact_input_text(&edge).is_some());
        // A keyword inside a longer word does not count.
        assert!(g.redact_input_text("subsnet 111222333").is_none());
    }

    #[test]
    fn non_ascii_digits_never_reach_a_byte_indexed_checksum() {
        let g = guardrail(vec![builtin("sg_nric", PiiAction::Mask)]);
        assert!(g
            .redact_input_text("NRIC S\u{ff11}\u{ff12}\u{ff13}\u{ff14}\u{ff15}\u{ff16}\u{ff17}D")
            .is_none());
    }

    #[test]
    fn values_sharing_a_separator_are_all_masked() {
        let g = guardrail(vec![
            builtin("phone_number", PiiAction::Mask),
            builtin("ip_address", PiiAction::Mask),
        ]);
        let r = g
            .redact_input_text("+14155552671\n+14155552672,+14155552673 fe80::1 2001:db8::2")
            .unwrap();
        assert_eq!(
            r.text,
            "[PHONE_NUMBER_REDACTED]\n[PHONE_NUMBER_REDACTED],[PHONE_NUMBER_REDACTED] [IP_ADDRESS_REDACTED] [IP_ADDRESS_REDACTED]"
        );
    }

    #[test]
    fn code_that_looks_like_ipv6_is_left_alone() {
        let g = guardrail(vec![builtin("ip_address", PiiAction::Mask)]);
        for code in [
            "arr[::2]",
            "x[1::2]",
            "Add::Face",
            "use ::abc;",
            "a::b",
            "12:30::",
        ] {
            assert!(g.redact_input_text(code).is_none(), "{code}");
        }
    }

    #[test]
    fn base64_prone_formats_do_not_match_inside_base64() {
        let g = guardrail(vec![builtin("api_key", PiiAction::Mask)]);
        let blob = format!("data Q8/EAAA{}AB+cmVmd{}xyz", "A".repeat(40), alnum(70));
        assert!(g.redact_input_text(&blob).is_none(), "{blob}");
        let token = format!("token EAAA{} end", alnum(40));
        assert!(g.redact_input_text(&token).is_some());
    }

    #[test]
    fn stream_window_never_cuts_between_a_keyword_and_its_value() {
        let g = guardrail(vec![builtin("nl_bsn", PiiAction::Mask)]).with_stream_window(16, 0);
        // The keyword is out, the value is still arriving.
        let text = "filler text then BSN: 1112";
        assert!(g.stream_release_point(text, text.len()) <= text.find("BSN").unwrap());
        // The value is out, its keyword may still follow.
        let text = "filler text then 111222333 is my";
        assert!(g.stream_release_point(text, text.len()) <= text.find("111").unwrap());
        // Far from any keyword, text is released.
        let text = format!("{} plain words", "x ".repeat(80));
        assert!(g.stream_release_point(&text, text.len()) >= text.len() - (KEYWORD_WINDOW + 66));
    }

    #[test]
    fn stream_window_holds_only_what_a_keyword_could_still_pair_with() {
        let g = guardrail(vec![builtin("nl_bsn", PiiAction::Mask)]).with_stream_window(16, 0);
        // Many keyword-less nine-digit ids do not hold the stream back.
        let csv: String = (0..40)
            .map(|i| format!("row {i},{}\n", 100000000 + i))
            .collect();
        assert!(g.stream_release_point(&csv, csv.len()) > csv.len() - 200);
        // A value at the widest gap after its keyword is held with it.
        let text = format!("BSN:{}1112", " ".repeat(KEYWORD_WINDOW));
        assert_eq!(g.stream_release_point(&text, text.len()), 0);
        // A keyword still being written is held.
        let g =
            guardrail(vec![builtin("sg_bank_account", PiiAction::Mask)]).with_stream_window(16, 0);
        let text = format!("{} my bank acc", "word ".repeat(40));
        assert!(g.stream_release_point(&text, text.len()) <= text.find("bank").unwrap());
    }

    #[test]
    fn stream_window_keeps_the_plus_with_its_phone_number() {
        let g = guardrail(vec![builtin("phone_number", PiiAction::Mask)]).with_stream_window(16, 0);
        let text = "call +1 415 555 26";
        assert!(g.stream_release_point(text, text.len()) <= text.find('+').unwrap());
        for text in [
            "call +1 (",
            "call +1 (415",
            "call +1 (415) ",
            "call +44 (0) 20",
            "call +1 (\u{ff14}",
        ] {
            assert!(
                g.stream_release_point(text, text.len()) <= text.find('+').unwrap(),
                "{text}"
            );
        }
        // Streamed one char at a time, every format is masked whole.
        for text in [
            "call +1 (415) 555 2671 now",
            "call +44 (0) 20 7946 0958 now",
            "call +49 (030) 1234567 now",
        ] {
            let mut out = String::new();
            let mut pending = String::new();
            for c in text.chars() {
                pending.push(c);
                let cut = g.stream_release_point(&pending, pending.len());
                let released: String = pending.drain(..cut).collect();
                out.push_str(&g.redact_output_text(&released).map_or(released, |r| r.text));
            }
            out.push_str(&g.redact_output_text(&pending).map_or(pending, |r| r.text));
            assert_eq!(out, "call [PHONE_NUMBER_REDACTED] now", "{text}");
        }
    }

    #[test]
    fn a_custom_group_pattern_resumes_after_its_whole_match() {
        let rule = PiiRule::new("blk", r"(\d{4})-\d{4}-\d{4}", PiiAction::Mask, None).unwrap();
        let g = guardrail(vec![rule]);
        let r = g.redact_input_text("1111-2222-3333-4444").unwrap();
        assert_eq!(r.text, "[BLK_REDACTED]-2222-3333-4444");
    }

    #[test]
    fn iban_masks_only_the_iban_out_of_a_grouped_match() {
        let g = guardrail(vec![builtin("iban", PiiAction::Mask)]);
        let r = g
            .redact_input_text("IBAN ES91 2100 0418 4502 0005 1332 AB")
            .unwrap();
        assert_eq!(r.text, "IBAN [IBAN_REDACTED] AB");
        let r = g
            .redact_input_text("ES91 2100 0418 4502 0005 1332 THEN PAY")
            .unwrap();
        assert_eq!(r.text, "[IBAN_REDACTED] THEN PAY");
        let r = g.redact_input_text("ES9121000418450200051332").unwrap();
        assert_eq!(r.text, "[IBAN_REDACTED]");
    }

    #[test]
    fn an_earlier_mask_does_not_push_a_keyword_out_of_reach() {
        let g = guardrail(vec![
            builtin("email", PiiAction::Mask),
            builtin("nl_bsn", PiiAction::Mask),
        ]);
        let text = format!("BSN a@b.co{}111222333", " ".repeat(20));
        let r = g.redact_input_text(&text).unwrap();
        assert!(r.text.contains("[NL_BSN_REDACTED]"), "{}", r.text);
        assert!(r.text.contains("[EMAIL_REDACTED]"), "{}", r.text);
    }

    #[test]
    fn adjacent_values_after_a_rejected_candidate_are_masked() {
        let g = guardrail(vec![
            builtin("india_aadhaar", PiiAction::Mask),
            builtin("ip_address", PiiAction::Mask),
        ]);
        let r = g
            .redact_input_text("2345 6789 0125,2345 6789 0124, 2001:db8::1,2001:db8::2")
            .unwrap();
        assert_eq!(
            r.text,
            "2345 6789 0125,[INDIA_AADHAAR_REDACTED], [IP_ADDRESS_REDACTED],[IP_ADDRESS_REDACTED]"
        );
    }

    #[test]
    fn a_keyword_detector_does_not_split_a_value_another_detector_owns() {
        for postal in ["fr_postal_code", "sg_postal_code"] {
            let g = guardrail(vec![
                builtin("bank_card", PiiAction::Mask),
                builtin(postal, PiiAction::Mask),
            ]);
            let r = g
                .redact_input_text("card 3782 822463 10005, zip code 75001 postal code 238823")
                .unwrap();
            assert!(
                r.text.starts_with("card [BANK_CARD_REDACTED],"),
                "{postal}: {}",
                r.text
            );
            assert!(!r.text.contains("3782"), "{postal}: {}", r.text);
        }
    }

    #[test]
    fn a_grouped_iban_right_after_another_is_masked() {
        let g = guardrail(vec![builtin("iban", PiiAction::Mask)]);
        let r = g
            .redact_input_text("ES91 2100 0418 4502 0005 1332 DE89 3704 0044 0532 0130 00")
            .unwrap();
        assert_eq!(r.text, "[IBAN_REDACTED] [IBAN_REDACTED]");
    }

    #[test]
    fn an_empty_custom_span_beside_a_detector_span_does_not_panic() {
        let custom = PiiRule::new("id", r"id=(\d*)", PiiAction::Mask, None).unwrap();
        let g = guardrail(vec![builtin("email", PiiAction::Mask), custom]);
        let r = g.redact_input_text("id=alice@example.com").unwrap();
        assert!(r.text.contains("[EMAIL_REDACTED]"), "{}", r.text);
        assert!(!r.text.contains("alice"), "{}", r.text);
    }

    #[test]
    fn stream_window_holds_a_grouped_iban_right_after_another() {
        let g = guardrail(vec![builtin("iban", PiiAction::Mask)]).with_stream_window(16, 0);
        let text = "Pay ES91 2100 0418 4502 0005 1332 FR14 2004 1010 0505 0001 3M02 606 then";
        let cut = g.stream_release_point(text, text.find("606").unwrap());
        assert!(cut <= text.find("FR14").unwrap(), "cut at {cut}");
    }

    #[test]
    fn a_word_shaped_like_an_iban_start_does_not_hide_the_iban_after_it() {
        let g = guardrail(vec![builtin("iban", PiiAction::Mask)]);
        let r = g
            .redact_input_text("Ref AB12 DE89 3704 0044 0532 0130 00 end")
            .unwrap();
        assert_eq!(r.text, "Ref AB12 [IBAN_REDACTED] end");
    }

    #[test]
    fn a_grouped_value_streamed_with_no_overlap_is_masked_whole() {
        let g = guardrail(vec![
            builtin("iban", PiiAction::Mask),
            builtin("uk_nino", PiiAction::Mask),
        ])
        .with_stream_window(8, 0);
        for text in [
            "Pay ES91 2100 0418 4502 0005 1332 FR14 2004 1010 0505 0001 3M02 606 then ok",
            "Pay GB29 NWBK 6016 1331 9268 19 now",
        ]
        .into_iter()
        .map(str::to_owned)
        .chain((0..16).map(|spaces: u32| {
            // Every spacing of a UK National Insurance number.
            let sep = |bit: u32| if spaces & (1 << bit) != 0 { " " } else { "" };
            format!(
                "my nino is AB{}12{}34{}56{}C ok",
                sep(0),
                sep(1),
                sep(2),
                sep(3)
            )
        })) {
            let text = text.as_str();
            // Feed one char at a time, releasing what the window allows.
            let mut out = String::new();
            let mut pending = String::new();
            for c in text.chars() {
                pending.push(c);
                let cut = g.stream_release_point(&pending, pending.len());
                let released: String = pending.drain(..cut).collect();
                out.push_str(&g.redact_output_text(&released).map_or(released, |r| r.text));
            }
            out.push_str(&g.redact_output_text(&pending).map_or(pending, |r| r.text));
            let whole = g.redact_output_text(text).unwrap().text;
            assert_eq!(out, whole, "{text}");
        }
    }

    #[test]
    fn a_run_of_short_uppercase_groups_is_held_only_near_its_end() {
        let g = guardrail(vec![builtin("iban", PiiAction::Mask)]).with_stream_window(8, 0);
        let text = "AB12 ".repeat(800);
        let cut = g.stream_release_point(&text, text.len());
        assert!(cut > text.len() - 128, "{cut} of {}", text.len());
    }
}
