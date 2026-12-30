//! The detector rules: built-in detectors, custom patterns, their checksum
//! validators and keyword gating, and the overlap merge that decides what
//! one complete text is masked to.

use std::collections::BTreeMap;

use regex::Regex;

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
pub const KEYWORD_WINDOW: usize = 32;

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
    /// boundary character it consumed after one value can open the next; for
    /// an operator's regex only when the next value starts past the whole
    /// match, as what it matched after group 1 is text it meant to leave.
    fn targets<'t>(&self, text: &'t str) -> Vec<regex::Match<'t>> {
        (self.matches(text).into_iter())
            .map(|(target, _)| target)
            .collect()
    }

    /// [`Self::targets`], each with the whole match it is in.
    fn matches<'t>(&self, text: &'t str) -> Vec<(regex::Match<'t>, regex::Match<'t>)> {
        if !self.group_scoped {
            return self.regex.find_iter(text).map(|m| (m, m)).collect();
        }
        let mut out = Vec::new();
        let mut at = 0;
        // Where the last whole match ended, while the search is back at the end
        // of its group 1.
        let mut floor = 0;
        while at <= text.len() {
            let caps = self.regex.captures_at(text, at);
            if at < floor {
                let next = caps.as_ref().and_then(|c| self.target_span(c));
                if next.is_none_or(|g| g.start() < floor) {
                    at = floor;
                    continue;
                }
            }
            let Some(caps) = caps else {
                break;
            };
            let whole = caps.get(0).expect("group 0 always participates");
            let next = match self.target_span(&caps) {
                Some(g) => {
                    out.push((g, whole));
                    if !self.resume_after_group {
                        floor = whole.end();
                    }
                    g.end()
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

    /// Byte ranges the stream window must not cut inside: every raw match
    /// (those [`Self::targets`] yields a span of, so a value whose leading
    /// boundary the previous match consumed is held too),
    /// and for a keyword-scoped matcher every keyword and value close
    /// enough to pair, a value that text still to come could pair with, and
    /// the last stretch of `text`. A range open to text still to come ends at
    /// `usize::MAX`.
    fn hold_ranges(&self, text: &str, out: &mut Vec<(usize, usize)>) {
        let Some((keywords, within)) = &self.context else {
            // An operator's regex finds the value by all it matches, so a cut
            // between the value and its label would hide it.
            out.extend((self.matches(text).iter()).map(|(target, whole)| {
                let held = if self.resume_after_group {
                    target
                } else {
                    whole
                };
                (held.start(), held.end())
            }));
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
        for m in self.targets(text) {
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
    /// `text[start..end]`, or overlaps it. `found` caches the keyword
    /// matches of the whole of `text`, so a keyword is always matched whole
    /// however far back it starts.
    fn keyword_near<'t>(
        &self,
        text: &'t str,
        found: &std::cell::OnceCell<Vec<regex::Match<'t>>>,
        start: usize,
        end: usize,
    ) -> bool {
        let Some((keywords, within)) = &self.context else {
            return true;
        };
        let found = found.get_or_init(|| keywords.find_iter(text).collect());
        // A char is at most four bytes, so a keyword further than this many
        // bytes away is further than `within` chars. `found` does not
        // overlap, so it is ordered by both start and end.
        let bytes = within.saturating_mul(4);
        let lo = found.partition_point(|k| k.end().saturating_add(bytes) < start);
        let hi = found.partition_point(|k| k.start() <= end.saturating_add(bytes));
        found[lo..hi.max(lo)].iter().any(|k| {
            let (ks, ke) = (k.start(), k.end());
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

    /// Whether the rule's expression spells `word`, lower case, out in any
    /// case.
    pub fn pattern_contains(&self, word: &str) -> bool {
        (self.matchers.iter()).any(|m| m.regex.as_str().to_ascii_lowercase().contains(word))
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

    /// Detector id (built-in) or custom-pattern name.
    pub fn name(&self) -> &str {
        &self.name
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
    fn accepts<'t>(
        &self,
        matcher: &Matcher,
        text: &'t str,
        keywords: &std::cell::OnceCell<Vec<regex::Match<'t>>>,
        target: regex::Match<'_>,
    ) -> Option<(usize, usize)> {
        let end = match self.extent {
            Some(extent) => target.start() + extent(target.as_str())?,
            None => target.end(),
        };
        let value = &text[target.start()..end];
        (self.validate.is_none_or(|v| v(value))
            && matcher.stands_alone(text, target.start(), end)
            && matcher.keyword_near(text, keywords, target.start(), end))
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
            let keywords = std::cell::OnceCell::new();
            if m.group_scoped {
                let mut last = 0;
                for g in m.targets(text) {
                    if g.start() < last {
                        continue;
                    }
                    if let Some(span) = self.accepts(m, text, &keywords, g) {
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
                let accepted = if skip {
                    None
                } else {
                    self.accepts(m, text, &keywords, g)
                };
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
    pub fn detects(&self, text: &str) -> bool {
        !self.spans(text).is_empty()
    }
}

/// `[<NAME>_REDACTED]`, uppercased, non-alphanumerics folded to `_` so an
/// operator-assigned custom name can't inject brackets/spaces into the token.
pub fn mask_token(name: &str) -> String {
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
/// formats live in [`crate::detectors::SECRET_DETECTORS`].
///
/// Patterns lean conservative — word boundaries, checksum validators and,
/// for values that look like any other number, a keyword that names them —
/// because a mask false-positive corrupts user content (worse than a
/// keyword-blocklist false positive, which merely rejects). The boundaries
/// are ASCII (`(?-u:\b)`): a Unicode `\b` counts a CJK character as a word
/// character, so a value written straight after Chinese text would not match.
/// The ids are wire contract, listed in
/// [`crate::detectors::PII_DETECTOR_IDS`].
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
    // 13–19 digit PAN (bank/credit card), Luhn-verified: an unbroken run, or the
    // 4-4-4-4(-3), 4-6-5 and 4-6-4 groups separated by spaces or hyphens. No
    // card network issues numbers starting with 0, and those starting with 1
    // are UATP's (airline travel accounts) only: a run starting with either is
    // left alone, because a millisecond timestamp starts with 1 and one in ten
    // passes Luhn. A grouped number must start like a card (2[2-7]xx or 3, 4,
    // 5, 6, 8, 9), because the match cannot be retried from a later group: a leading
    // 4-digit number such as a year would otherwise swallow the card after it
    // and fail Luhn. A leading number with a card's prefix still does.
    checked(
        "bank_card",
        r"(?-u:\b)(?:[2-9]\d{12,18}|(?:2[2-7]\d{2}|[3-689]\d{3})(?:[ -]\d{4}){3}(?:[ -]\d{3})?|(?:2[2-7]\d{2}|[3-689]\d{3})[ -]\d{6}[ -]\d{4,5})(?-u:\b)",
        bank_card_checksum,
    ),
    d("us_ssn", r"(?-u:\b)\d{3}-\d{2}-\d{4}(?-u:\b)"),
    checked(
        "ip_address",
        r"(?-u:\b)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?-u:\b)",
        plausible_ip,
    ),
    // IPv6, all eight groups. Group 1 is the address; the characters around
    // it keep it from starting or ending inside a longer colon-separated run.
    d(
        "ip_address",
        r"(?:^|[^0-9A-Za-z_:])((?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4})(?:$|[^0-9A-Za-z_:])",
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
    use crate::detectors::{API_KEY_DETECTOR, SECRET_DETECTORS};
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
pub fn luhn_checksum(s: &str) -> bool {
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
/// addresses, whose `::` stands for at least one group.
fn plausible_ip(s: &str) -> bool {
    if !s.contains(':') {
        return true;
    }
    let groups = s.split(':').filter(|g| !g.is_empty()).count();
    (!s.contains("::") || groups <= 7)
        && s.bytes().any(|b| b.is_ascii_digit())
        && s.split(':').any(|g| g.len() >= 3)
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

/// A detected span of a text: byte offsets, and the index of the rule it is
/// credited to in [`PiiRules`] order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub rule: usize,
}

/// A text with every masked span rewritten, and how many spans each
/// detector masked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Masked {
    pub text: String,
    pub counts: BTreeMap<String, u32>,
}

/// The compiled rules of one `kind: "pii"` guardrail, in the order they are
/// credited: configuration order, except that `api_key` yields to the
/// specific ids whatever its position.
pub struct PiiRules {
    rules: Vec<PiiRule>,
}

impl PiiRules {
    pub fn new(mut rules: Vec<PiiRule>) -> Self {
        rules.sort_by_key(|r| r.umbrella);
        Self { rules }
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &PiiRule> {
        self.rules.iter()
    }

    pub fn get(&self, idx: usize) -> &PiiRule {
        &self.rules[idx]
    }

    pub fn has_mask_rules(&self) -> bool {
        self.rules.iter().any(|r| r.action == PiiAction::Mask)
    }

    /// First block-action rule that detects in `text`. Mask-action rules
    /// never block.
    pub fn first_block_match(&self, text: &str) -> Option<&PiiRule> {
        self.rules
            .iter()
            .find(|r| r.action == PiiAction::Block && r.detects(text))
    }

    /// The spans the rules `include` detect in `text`, sorted by position.
    ///
    /// Every rule reads the original text, so one rule's mask never changes
    /// what another sees. A span overlapping spans taken earlier merges with
    /// them and stays under the earliest rule among them.
    pub fn spans(&self, text: &str, include: impl Fn(&PiiRule) -> bool) -> Vec<Span> {
        let mut taken: Vec<Span> = Vec::new();
        for (idx, rule) in self.rules.iter().enumerate() {
            if !include(rule) {
                continue;
            }
            for (mut start, mut end) in rule.spans(text) {
                let mut owner = idx;
                taken.retain(|t| {
                    let overlaps = t.start < end && start < t.end;
                    if overlaps {
                        start = start.min(t.start);
                        end = end.max(t.end);
                        owner = owner.min(t.rule);
                    }
                    !overlaps
                });
                taken.push(Span {
                    start,
                    end,
                    rule: owner,
                });
            }
        }
        // An empty span sorts before a span starting at the same byte.
        taken.sort_unstable_by_key(|t| (t.start, t.end));
        taken
    }

    /// Apply every mask-action rule to `text`. `None` when nothing matched
    /// (the caller keeps the original untouched).
    pub fn mask_text(&self, text: &str) -> Option<Masked> {
        let taken = self.spans(text, |r| r.action == PiiAction::Mask);
        if taken.is_empty() {
            return None;
        }
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        let mut out = String::with_capacity(text.len());
        let mut last = 0;
        for t in taken {
            let rule = &self.rules[t.rule];
            *counts.entry(rule.name.clone()).or_insert(0) += 1;
            out.push_str(&text[last..t.start]);
            out.push_str(&rule.mask_token);
            last = t.end;
        }
        out.push_str(&text[last..]);
        Some(Masked { text: out, counts })
    }

    /// Byte ranges a stream window must not cut inside (see
    /// `Matcher::hold_ranges`), for every rule.
    pub fn hold_ranges(&self, text: &str, out: &mut Vec<(usize, usize)>) {
        for rule in &self.rules {
            for m in &rule.matchers {
                m.hold_ranges(text, out);
            }
            // The walk resumes inside a raw match that ran past a value,
            // so it finds matches `find_iter` does not.
            if rule.extent.is_some() {
                rule.walk(text, Some(&mut *out));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_builtin_detector_compiles() {
        use crate::detectors::builtin_detector_ids;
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
}
