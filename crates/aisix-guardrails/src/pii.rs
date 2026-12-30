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

use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use regex::Regex;

use aisix_core::models::GuardrailMonitorHit;

use crate::{Guardrail, GuardrailVerdict, Redaction, ScanSegment, StreamOutputPolicy};

pub use aisix_pii_core::{builtin_rule, PiiAction, PiiRule, PiiRules, BUILTIN_DETECTORS};

/// Characters the whitespace-free built-in detectors match (email, keys,
/// JWT, digit runs, addresses, credential URLs): ASCII alphanumerics,
/// `._%+-@/=~:`, and any digit `\d` matches.
fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || c.is_numeric()
        || matches!(c, '.' | '_' | '%' | '+' | '-' | '@' | '/' | '=' | '~' | ':')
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
/// The National Insurance branch takes any digit `\d` matches, as the
/// detector does.
fn open_grouped_value(text: &str) -> usize {
    use std::sync::LazyLock;
    static OPEN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?-u:\b)(?:[A-Z]{2}[0-9]{2}(?: [A-Z0-9]{1,4}){0,8}|[A-Z]{2}(?: ?\d{2}){0,3}(?: ?\d)?) ?$",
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
    rules: PiiRules,
    /// Whether a rule matches private keys: only then does one still open hold
    /// a stream back.
    finds_private_keys: bool,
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
        Self::from_rules(
            PiiRules::new(rules),
            hook_point,
            max_buffer_bytes,
            on_buffer_exceeded_fail_open,
        )
    }

    pub fn from_rules(
        rules: PiiRules,
        hook_point: aisix_core::models::GuardrailHookPoint,
        max_buffer_bytes: usize,
        on_buffer_exceeded_fail_open: bool,
    ) -> Self {
        use aisix_core::models::GuardrailHookPoint as HP;
        // An operator's expression can write the dashes and the spaces of the
        // header in many ways, but not its words.
        let finds_private_keys = (rules.iter()).any(|r| {
            ["begin", "private", "key"]
                .iter()
                .any(|w| r.pattern_contains(w))
        });
        Self {
            finds_private_keys,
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
        self.rules.first_block_match(text)
    }

    /// Apply every mask-action rule to `text`. `None` when nothing matched
    /// (caller keeps the original untouched).
    fn mask_text(&self, text: &str) -> Option<Redaction> {
        self.rules.mask_text(text).map(|m| Redaction {
            text: m.text,
            counts: m.counts,
        })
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
            .min(open_grouped_value(text))
            .min(open_phone_number(text));
        if self.finds_private_keys {
            cut = cut.min(open_private_key(text));
        }
        let mut holds = Vec::new();
        self.rules.hold_ranges(text, &mut holds);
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
            .map(crate::message_rule_text)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        match self.first_block_match(&combined) {
            // Reason carries the detector NAME only — never the matched
            // value (#153 + #932 no-leak criterion).
            Some(rule) => {
                GuardrailVerdict::block(format!("input blocked by pii detector '{}'", rule.name()))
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
                GuardrailVerdict::block(format!("output blocked by pii detector '{}'", rule.name()))
            }
            None => GuardrailVerdict::Allow,
        }
    }

    fn checks_local_segments(&self) -> bool {
        true
    }

    /// Each segment on its own, the way the mask pass rewrites them. Only a
    /// block-action hit decides here. Reasons carry the detector NAME only
    /// (#153).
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
                        rule.name()
                    )),
                    Vec::new(),
                );
            }
        }
        (GuardrailVerdict::Allow, Vec::new())
    }

    fn redacts_input(&self) -> bool {
        self.check_input_enabled && self.rules.has_mask_rules()
    }

    fn redacts_output(&self) -> bool {
        self.check_output_enabled && self.rules.has_mask_rules()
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
    use aisix_pii_core::{luhn_checksum, mask_token, KEYWORD_WINDOW};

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
            provider_fields: Default::default(),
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
            // No card starts with 0; one in ten millisecond timestamps, which
            // start with 1, passes Luhn.
            "1798502400003",
            "0000001798502405",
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
            provider_fields: Default::default(),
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
        // An operator's rule for them, whatever its name and spelling.
        for pem in [
            r"(?s)-----BEGIN PRIVATE KEY-----.*?-----END PRIVATE KEY-----",
            r"-----[A-Z ]+ KEY-----[\s\S]*?-----[A-Z ]+ KEY-----",
            r"(?s)-{5}BEGIN\s+PRIVATE\s+KEY-{5}.*?-{5}END\s+PRIVATE\s+KEY-{5}",
        ] {
            let custom = PiiRule::new("pem", pem, PiiAction::Mask, None).unwrap();
            assert_eq!(
                released(vec![custom], 0, "key: -----BEGIN PRIVATE KEY-----\nMIIE "),
                "key: ",
            );
        }
        // Closed, or not a private key: released.
        let closed = "k -----BEGIN PRIVATE KEY-----\nAAA\n-----END PRIVATE KEY----- ok ";
        assert_eq!(released(rules(), 0, closed), closed);
        let cert = "c -----BEGIN CERTIFICATE-----\nAAA ";
        assert_eq!(released(rules(), 0, cert), cert);
        // Nor does it hold back a stream no rule reads for keys.
        let guide = "it starts with -----BEGIN PRIVATE KEY----- and then ";
        let email = vec![builtin("email", PiiAction::Mask)];
        assert_eq!(released(email, 0, guide), guide);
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
            g.first_block_match(&github).unwrap().name(),
            "secret_github_token"
        );
        assert_eq!(g.first_block_match(&other).unwrap().name(), "api_key");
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

    /// The detectors the fixture tables above leave to their own tests.
    const OLDER_PII_FIXTURES: &[(&str, &str, &str)] = &[
        ("email", "mail a@b.io now", "mail a@b now"),
        (
            "china_mobile",
            "我的手机号是 13800138000，请回电",
            "订单号 913800138000123",
        ),
        (
            "china_id_card",
            "身份证 11010519491231002X 已登记",
            "身份证 110105194912310021 已登记",
        ),
        (
            "bank_card",
            "card 4111111111111111 ok",
            "card 4111111111111112 ok",
        ),
        ("us_ssn", "ssn 123-45-6789 ok", "ssn 123-45-678 ok"),
        (
            "jwt",
            "token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.dGVzdHNpZ25hdHVyZQ",
            "token eyJhbGciOiJIUzI1NiJ9",
        ),
        (
            "private_key",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----",
            "-----BEGIN PUBLIC KEY-----\nMIIE...\n-----END PUBLIC KEY-----",
        ),
    ];

    /// The inputs the console's WebAssembly build of the detection engine is
    /// checked against: every built-in detector on a value it matches and a
    /// near miss, keyword gating, overlaps, masking, non-ASCII text and
    /// configs that do not build. Each must decide here as the guardrail
    /// does; with `AISIX_PII_PARITY_OUT` set, the inputs and the native
    /// outputs are written there as JSON lines for
    /// `crates/aisix-pii-wasm/tests/parity.mjs`.
    #[tokio::test]
    async fn wasm_parity_fixtures() {
        use serde_json::{json, Value};
        let one = |id: &str, action: &str| json!({"detectors": [{"type": id, "action": action}]});
        let mut cases: Vec<(Value, String)> = Vec::new();
        let pii = PII_FIXTURES.iter().chain(OLDER_PII_FIXTURES);
        for (id, positive, negative) in pii {
            for action in ["mask", "block"] {
                cases.push((one(id, action), (*positive).to_owned()));
            }
            cases.push((one(id, "mask"), (*negative).to_owned()));
        }
        let secrets = secret_fixtures();
        for (id, positive, negative) in &secrets {
            for action in ["mask", "block"] {
                cases.push((one(id, action), format!("token {positive} end")));
            }
            cases.push((one(id, "mask"), format!("token {negative} end")));
        }
        let every_secret = secrets
            .iter()
            .map(|(_, p, _)| p.as_str())
            .chain([format!("sk-{}", alnum(32)).as_str()])
            .collect::<Vec<_>>()
            .join(" | ");
        cases.push((one("api_key", "mask"), every_secret.clone()));
        cases.push((
            json!({"detectors": [{"type": "api_key"}, {"type": "secret_github_token"}]}),
            every_secret,
        ));
        // Keyword gating, at the edge of the window and past it.
        for gap in [KEYWORD_WINDOW, KEYWORD_WINDOW + 1] {
            cases.push((
                one("nl_bsn", "mask"),
                format!("BSN{}111222333", " ".repeat(gap)),
            ));
        }
        // Overlaps: a custom pattern over a built-in, in both orders, and a
        // block rule beside a mask rule.
        let text = "x my.user.name@corp.example and 4111 1111 1111 1111 y".to_owned();
        let custom = json!([{"name": "acct", "regex": r"user\.name@\w+"}]);
        cases.push((
            json!({"detectors": [{"type": "email"}, {"type": "bank_card"}], "custom_patterns": custom}),
            text.clone(),
        ));
        cases.push((
            json!({"custom_patterns": custom, "detectors": [{"type": "bank_card", "action": "block"}]}),
            text.clone(),
        ));
        cases.push((
            json!({"custom_patterns": custom, "default_action": "block"}),
            text,
        ));
        // Masking with a replacement, a capture group and an empty match.
        cases.push((
            json!({"custom_patterns": [
                {"name": "ver", "regex": r#""version"\s*:\s*"([^"]*)""#, "replacement": "***"},
                {"name": "maybe", "regex": "z*"},
            ]}),
            r#"{"version": "12.1", "b": 1}"#.to_owned(),
        ));
        // Non-ASCII text around and between values: CJK, an emoji outside
        // the BMP, combining marks, full-width digits.
        cases.push((
            json!({"detectors": [
                {"type": "email"}, {"type": "china_mobile"}, {"type": "china_id_card"},
                {"type": "passport_number"}, {"type": "sg_nric"},
            ]}),
            "联系😀 a@b.io，手机13800138000；身份证11010519491231002X é\u{301} 护照号码：E12345678 \
             NRIC S\u{ff11}\u{ff12}\u{ff13}\u{ff14}\u{ff15}\u{ff16}\u{ff17}D 🇨🇳 end"
                .to_owned(),
        ));
        // Configs that do not build.
        for cfg in [
            json!({"custom_patterns": [{"name": "x", "regex": "("}]}),
            json!({"detectors": [{"type": "no_such_detector"}]}),
            json!({"detectors": [{"type": "email", "action": "drop"}]}),
            json!({"detectors": [{"type": "email"}], "default_action": "drop"}),
            json!({"custom_patterns": [{"name": "x", "regex": "a", "action": "block", "replacement": "*"}]}),
            json!({"detectors": "email"}),
        ] {
            cases.push((cfg, "a@b.io".to_owned()));
        }
        cases.push((json!({}), "a@b.io".to_owned()));

        let mut lines = String::new();
        let mut named = std::collections::BTreeSet::new();
        for (config, text) in cases {
            for side in ["input", "output"] {
                let input = json!({"config": config, "text": text, "side": side}).to_string();
                let native = aisix_pii_core::evaluate(&input);
                let out: Value = serde_json::from_str(&native).unwrap();
                assert_gateway_agrees(&config, &text, &out).await;
                for span in out["spans"].as_array().unwrap() {
                    named.insert(span["detector"].as_str().unwrap().to_owned());
                }
                lines.push_str(&json!({"input": input, "native": native}).to_string());
                lines.push('\n');
            }
        }
        for id in aisix_core::models::pii_detectors::builtin_detector_ids() {
            assert!(named.contains(id), "no fixture detects {id}");
        }
        if let Ok(path) = std::env::var("AISIX_PII_PARITY_OUT") {
            std::fs::write(path, lines).unwrap();
        }
    }

    /// `out`, an evaluation of `text` under `config`, decides what the
    /// guardrail built from the same row does.
    async fn assert_gateway_agrees(
        config: &serde_json::Value,
        text: &str,
        out: &serde_json::Value,
    ) {
        let mut row = serde_json::json!({"name": "g", "kind": "pii"});
        if let Some(fields) = config.as_object() {
            row.as_object_mut().unwrap().extend(fields.clone());
        }
        let Ok(row) = serde_json::from_value::<aisix_core::models::Guardrail>(row) else {
            // Not a row the gateway loads at all.
            assert!(!out["errors"].as_array().unwrap().is_empty(), "{config}");
            assert!(out.get("result").is_none(), "{config}");
            return;
        };
        let built = crate::build::build_one(&row, None, &crate::GuardrailEmbedderSlot::none());
        let g = match built {
            Err(e) => {
                assert_eq!(
                    out["errors"],
                    serde_json::json!([e.to_string()]),
                    "{config}"
                );
                assert!(out.get("result").is_none(), "{config}");
                return;
            }
            Ok(None) => {
                assert_eq!(out["result"], "allow", "{config}");
                return;
            }
            Ok(Some(g)) => g,
        };
        let blocked = g.check_input(&req(text)).await.is_block();
        let masked = g.redact_input_text(text);
        let expected = if blocked {
            "block"
        } else if masked.is_some() {
            "mask"
        } else {
            "allow"
        };
        assert_eq!(out["result"], expected, "{config} on {text:?}");
        assert_eq!(out["errors"], serde_json::json!([]), "{config}");
        match masked {
            Some(m) if !blocked => assert_eq!(out["masked_text"], m.text, "{config}"),
            _ => assert!(out.get("masked_text").is_none(), "{config}"),
        }
        assert_eq!(
            out["spans"].as_array().unwrap().is_empty(),
            expected == "allow",
            "{config} on {text:?}"
        );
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
    fn an_ipv6_address_is_masked_only_with_a_valid_group_count() {
        let g = guardrail(vec![builtin("ip_address", PiiAction::Mask)]);
        for addr in [
            "2001:db8::1",
            "2001:db8:0:0:0:0:0:1",
            "2001:db8:1:2:3::4:5",
            "::ffff:a00:1",
            "fe80::",
        ] {
            assert_eq!(
                g.redact_input_text(&format!("host {addr} up"))
                    .map(|r| r.text),
                Some("host [IP_ADDRESS_REDACTED] up".to_string()),
                "{addr}"
            );
        }
        // `::` must stand for at least one group, and eight groups are not
        // the start of a longer colon-separated run.
        for text in [
            "host 2001:db8:1:2:3:4::5:6 up",
            "host 2001:db8:1:2:3:4:5:6:7 up",
            "host 7:2001:db8:1:2:3:4:5:6 up",
        ] {
            assert!(g.redact_input_text(text).is_none(), "{text}");
        }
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

    /// Releases `chunks` through the stream window as they arrive, masking
    /// each released slice on its own, then flushes the rest.
    fn stream_through(g: &PiiGuardrail, chunks: &[&str]) -> String {
        let mut out = String::new();
        let mut pending = String::new();
        for chunk in chunks {
            pending.push_str(chunk);
            let cut = g.stream_release_point(&pending, pending.len());
            let released: String = pending.drain(..cut).collect();
            out.push_str(&g.redact_output_text(&released).map_or(released, |r| r.text));
        }
        out.push_str(&g.redact_output_text(&pending).map_or(pending, |r| r.text));
        out
    }

    #[test]
    fn stream_window_holds_a_phone_number_right_after_another() {
        let g = guardrail(vec![builtin("phone_number", PiiAction::Mask)]).with_stream_window(16, 8);
        let want = "Call [PHONE_NUMBER_REDACTED] [PHONE_NUMBER_REDACTED] now";
        assert_eq!(
            stream_through(&g, &["Call +1 415 555 2671 ", "+44 20 7946 0958 now"]),
            want
        );
        // The first match consumes the space before the second `+`.
        for second in ["+44 20 7946 0958", "+49 (030) 1234567", "+4930123456789"] {
            for first in ["+1 415 555 2671", "+49 (030) 1234567"] {
                let text = format!("Call {first} {second} now");
                for overlap in 0..=12 {
                    let g = guardrail(vec![builtin("phone_number", PiiAction::Mask)])
                        .with_stream_window(16, overlap);
                    for split in 1..text.len() {
                        let got = stream_through(&g, &[&text[..split], &text[split..]]);
                        assert_eq!(got, want, "{text}: overlap {overlap} split {split}");
                    }
                }
            }
        }
    }

    #[test]
    fn stream_window_holds_a_nino_written_in_full_width_digits() {
        let g = guardrail(vec![builtin("uk_nino", PiiAction::Mask)]).with_stream_window(8, 0);
        for text in [
            "my nino is AB \u{ff11}\u{ff12} \u{ff13}\u{ff14} \u{ff15}\u{ff16} C ok",
            "my nino is AB\u{ff11}\u{ff12}\u{ff13}\u{ff14}\u{ff15}\u{ff16}C ok",
        ] {
            assert_eq!(
                g.redact_output_text(text).unwrap().text,
                "my nino is [UK_NINO_REDACTED] ok"
            );
            let chars: Vec<String> = text.chars().map(String::from).collect();
            let chars: Vec<&str> = chars.iter().map(String::as_str).collect();
            assert_eq!(
                stream_through(&g, &chars),
                "my nino is [UK_NINO_REDACTED] ok",
                "{text}"
            );
        }
    }

    #[test]
    fn a_long_keyword_pairs_however_far_back_it_starts() {
        let g = guardrail(vec![builtin("passport_number", PiiAction::Mask)]);
        let text = format!("travel{}document: X1234567", " ".repeat(100));
        let r = g
            .redact_input_text(&text)
            .expect("the passport number is masked");
        assert!(
            r.text.ends_with("document: [PASSPORT_NUMBER_REDACTED]"),
            "{}",
            r.text
        );
        // A keyword beyond the allowed distance still does not pair.
        let far = format!("passport{}X1234567", " ".repeat(KEYWORD_WINDOW + 1));
        assert!(g.redact_input_text(&far).is_none());
    }

    #[test]
    fn a_custom_group_pattern_resumes_after_its_whole_match() {
        let rule = PiiRule::new("blk", r"(\d{4})-\d{4}-\d{4}", PiiAction::Mask, None).unwrap();
        let g = guardrail(vec![rule]);
        let r = g.redact_input_text("1111-2222-3333-4444").unwrap();
        assert_eq!(r.text, "[BLK_REDACTED]-2222-3333-4444");
    }

    /// Values one delimiter apart share it, for a pattern that reads the
    /// delimiter on both sides.
    #[test]
    fn a_custom_group_pattern_finds_values_one_delimiter_apart() {
        let rule = |pattern| PiiRule::new("staff", pattern, PiiAction::Mask, None).unwrap();
        let mask = |pattern, text| {
            guardrail(vec![rule(pattern)])
                .redact_input_text(text)
                .unwrap()
        };
        let r = mask(r"(?:^|\D)(\d{6})(?:\D|$)", "123456,234567,345678 9");
        assert_eq!(
            r.text,
            "[STAFF_REDACTED],[STAFF_REDACTED],[STAFF_REDACTED] 9"
        );
        assert_eq!(r.counts["staff"], 3);
        // Text a pattern matched after the value is text it leaves.
        let r = mask(r"(\d{6})\d+", "123456789012345 1234567");
        assert_eq!(r.text, "[STAFF_REDACTED]789012345 [STAFF_REDACTED]7");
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
