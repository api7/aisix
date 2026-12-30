//! Keyword + regex blocklist guardrail.
//!
//! Two pattern flavours mix freely in the same blocklist:
//! - `Literal(s)`: case-insensitive substring match.
//! - `Regex(re)`: compiled once at construction; case-sensitivity is
//!   the caller's responsibility (use `(?i)` in the regex if needed).
//!
//! Applies to both input messages (concatenated content of every
//! message) and output content. Whichever side a request triggers, the
//! verdict carries the matching pattern text in `reason` so operators
//! can debug from the access log.

use aho_corasick::AhoCorasick;
use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use regex::Regex;

use aisix_core::models::GuardrailMonitorHit;

use crate::{Guardrail, GuardrailVerdict, ScanSegment};

#[derive(Debug, Clone)]
pub enum KeywordRule {
    Literal(String),
    Regex(Regex),
}

impl KeywordRule {
    pub fn literal(s: impl Into<String>) -> Self {
        Self::Literal(s.into())
    }

    pub fn regex(pattern: &str) -> Result<Self, regex::Error> {
        Regex::new(pattern).map(Self::Regex)
    }

    fn description(&self) -> String {
        match self {
            KeywordRule::Literal(s) => format!("literal {s:?}"),
            KeywordRule::Regex(r) => format!("regex /{}/", r.as_str()),
        }
    }
}

/// The literal rules of a list, looked for in one pass over the lowercased
/// text however many there are.
#[derive(Debug, Clone)]
struct Literals {
    matcher: AhoCorasick,
    /// The rule each pattern is, in list order.
    rules: Vec<usize>,
}

impl Literals {
    /// `None` without a literal to look for; an empty one matches nothing.
    fn of(rules: &[KeywordRule]) -> Option<Self> {
        let (rules, needles): (Vec<usize>, Vec<String>) = rules
            .iter()
            .enumerate()
            .filter_map(|(i, rule)| match rule {
                KeywordRule::Literal(s) if !s.is_empty() => Some((i, s.to_lowercase())),
                _ => None,
            })
            .unzip();
        (!needles.is_empty()).then(|| Self {
            matcher: AhoCorasick::new(needles).expect("literals of a keyword list compile"),
            rules,
        })
    }

    /// The first rule in list order whose literal `text` has.
    fn first_match(&self, text: &str) -> Option<usize> {
        let mut first: Option<usize> = None;
        for found in self.matcher.find_overlapping_iter(&text.to_lowercase()) {
            let pattern = found.pattern().as_usize();
            if first.is_none_or(|f| pattern < f) {
                first = Some(pattern);
            }
            if first == Some(0) {
                break;
            }
        }
        first.map(|pattern| self.rules[pattern])
    }
}

#[derive(Debug, Clone)]
pub struct KeywordBlocklist {
    rules: Vec<KeywordRule>,
    literals: Option<Literals>,
    /// Apply on input messages.
    pub check_input_enabled: bool,
    /// Apply on output content.
    pub check_output_enabled: bool,
    /// The row's `fail_open`, governing BOTH hooks — see
    /// `fails_closed_on_output`. A local rule never calls out, so it has
    /// no provider outage to survive; but it still cannot evaluate a body
    /// the gateway could not decode, and this says what the operator
    /// wants done about that. Defaults to the row default (fail-closed);
    /// `with_fail_open` is how the snapshot build sets it.
    fail_open: bool,
}

impl KeywordBlocklist {
    pub fn new(rules: Vec<KeywordRule>) -> Self {
        Self {
            literals: Literals::of(&rules),
            rules,
            check_input_enabled: true,
            check_output_enabled: true,
            fail_open: false,
        }
    }

    /// Apply the row's `fail_open` policy. This kind has no per-hook
    /// split, so the one value governs both.
    pub fn with_fail_open(mut self, fail_open: bool) -> Self {
        self.fail_open = fail_open;
        self
    }

    pub fn input_only(rules: Vec<KeywordRule>) -> Self {
        Self {
            literals: Literals::of(&rules),
            rules,
            check_input_enabled: true,
            check_output_enabled: false,
            fail_open: false,
        }
    }

    pub fn output_only(rules: Vec<KeywordRule>) -> Self {
        Self {
            literals: Literals::of(&rules),
            rules,
            check_input_enabled: false,
            check_output_enabled: true,
            fail_open: false,
        }
    }

    fn first_match<'a>(&'a self, text: &str) -> Option<&'a KeywordRule> {
        let literal = self.literals.as_ref().and_then(|l| l.first_match(text));
        // The first in list order decides, so only the regexes listed before
        // that literal are still open.
        let regex = self.rules[..literal.unwrap_or(self.rules.len())]
            .iter()
            .position(|rule| matches!(rule, KeywordRule::Regex(re) if re.is_match(text)));
        regex.or(literal).map(|i| &self.rules[i])
    }
}

#[async_trait]
impl Guardrail for KeywordBlocklist {
    fn name(&self) -> &'static str {
        "keyword_blocklist"
    }

    /// Only force streamed-output hold-back when this blocklist actually
    /// checks output (#466). An input-only keyword guard must not buffer.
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

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        if !self.check_input_enabled {
            return GuardrailVerdict::Allow;
        }
        // Concatenate the message contents — checking each message
        // separately would cost the same and never catch any extra
        // hits since rules don't span messages.
        let combined: String = req
            .messages
            .iter()
            .map(crate::message_rule_text)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        match self.first_match(&combined) {
            Some(rule) => {
                GuardrailVerdict::block(format!("input blocked by {}", rule.description()))
            }
            None => GuardrailVerdict::Allow,
        }
    }

    fn checks_local_segments(&self) -> bool {
        true
    }

    /// Each segment on its own: `^`/`$` anchor to one slot, and no rule
    /// matches across two of them. A key or tool name blocks like any
    /// other text — this kind never rewrites.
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
        let verdict = segments
            .iter()
            .find_map(|seg| self.first_match(&seg.text))
            .map_or(GuardrailVerdict::Allow, |rule| {
                GuardrailVerdict::block(format!("{side} blocked by {}", rule.description()))
            });
        (verdict, Vec::new())
    }

    async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
        if !self.check_output_enabled {
            return GuardrailVerdict::Allow;
        }
        // Inspect content + tool-call output (#448), not just content.
        let text = resp.guardrail_output_text();
        match self.first_match(&text) {
            Some(rule) => {
                GuardrailVerdict::block(format!("output blocked by {}", rule.description()))
            }
            None => GuardrailVerdict::Allow,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_gateway::{ChatMessage, FinishReason, UsageStats};

    fn req(messages: &[(&str, &str)]) -> ChatFormat {
        let msgs = messages
            .iter()
            .map(|(role, content)| match *role {
                "system" => ChatMessage::system(*content),
                "user" => ChatMessage::user(*content),
                _ => ChatMessage::assistant(*content),
            })
            .collect();
        ChatFormat::new("m", msgs)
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

    #[tokio::test]
    async fn literal_match_is_case_insensitive() {
        let g = KeywordBlocklist::new(vec![KeywordRule::literal("Forbidden")]);
        let v = g
            .check_input(&req(&[("user", "say the FORBIDDEN word")]))
            .await;
        assert!(v.is_block());
    }

    #[tokio::test]
    async fn matches_text_in_an_array_content() {
        // #465: a message whose text lives only in content parts must
        // still be scanned.
        let msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [{"type": "text", "text": "the FORBIDDEN word"}]
        }))
        .unwrap();
        let g = KeywordBlocklist::new(vec![KeywordRule::literal("Forbidden")]);
        let v = g.check_input(&ChatFormat::new("m", vec![msg])).await;
        assert!(v.is_block(), "content-block text must be scanned");
    }

    #[tokio::test]
    async fn blocks_keyword_hidden_in_tool_call_arguments() {
        // Same bypass via `extra["tool_calls"]`: a history-replay tool
        // call carries the banned keyword in its arguments, which the
        // bridges forward upstream. Must be scanned and blocked.
        let msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "lookup",
                    "arguments": "{\"q\":\"the FORBIDDEN word\"}"
                }
            }]
        }))
        .unwrap();
        let g = KeywordBlocklist::new(vec![KeywordRule::literal("Forbidden")]);
        let v = g.check_input(&ChatFormat::new("m", vec![msg])).await;
        assert!(
            v.is_block(),
            "keyword hidden in tool_call arguments must be blocked"
        );
    }

    #[tokio::test]
    async fn empty_literal_pattern_never_matches() {
        let g = KeywordBlocklist::new(vec![KeywordRule::literal("")]);
        let v = g.check_input(&req(&[("user", "anything")])).await;
        assert_eq!(v, GuardrailVerdict::Allow);
    }

    #[tokio::test]
    async fn regex_pattern_matches_when_provided() {
        let g = KeywordBlocklist::new(vec![
            KeywordRule::regex(r"\bssn:\s*\d{3}-\d{2}-\d{4}").unwrap()
        ]);
        let v = g
            .check_input(&req(&[("user", "the user's ssn: 123-45-6789 is")]))
            .await;
        assert!(v.is_block());
    }

    #[tokio::test]
    async fn no_match_returns_allow() {
        let g = KeywordBlocklist::new(vec![KeywordRule::literal("nothing here")]);
        let v = g.check_input(&req(&[("user", "hello world")])).await;
        assert_eq!(v, GuardrailVerdict::Allow);
    }

    #[tokio::test]
    async fn output_check_runs_against_response_content() {
        let g = KeywordBlocklist::new(vec![KeywordRule::literal("dangerous")]);
        let v = g.check_output(&resp("here is a dangerous answer")).await;
        assert!(v.is_block());
    }

    #[tokio::test]
    async fn output_check_inspects_tool_call_arguments() {
        // A forbidden word that appears ONLY inside tool_call arguments
        // (message.content is empty) must still be blocked — tool-call
        // output is client-visible and must not bypass guardrails (#448).
        let g = KeywordBlocklist::new(vec![KeywordRule::literal("dangerous")]);
        let mut msg = ChatMessage::assistant("");
        msg.extra.insert(
            "tool_calls".into(),
            serde_json::json!([{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "run",
                    "arguments": "{\"cmd\":\"do something dangerous\"}"
                }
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

    #[tokio::test]
    async fn input_only_skips_output_checks() {
        let g = KeywordBlocklist::input_only(vec![KeywordRule::literal("zeta")]);
        let v = g.check_output(&resp("zeta zeta zeta")).await;
        assert_eq!(v, GuardrailVerdict::Allow);
    }

    #[tokio::test]
    async fn output_only_skips_input_checks() {
        let g = KeywordBlocklist::output_only(vec![KeywordRule::literal("zeta")]);
        let v = g.check_input(&req(&[("user", "zeta zeta")])).await;
        assert_eq!(v, GuardrailVerdict::Allow);
    }

    #[tokio::test]
    async fn first_matching_rule_wins_so_reason_is_deterministic() {
        let g = KeywordBlocklist::new(vec![
            KeywordRule::literal("alpha"),
            KeywordRule::literal("beta"),
        ]);
        let v = g.check_input(&req(&[("user", "alpha and beta")])).await;
        if let GuardrailVerdict::Block { reason, .. } = v {
            assert!(reason.contains("alpha"));
        } else {
            panic!("expected Block");
        }
    }

    #[test]
    fn invalid_regex_is_a_clean_error_not_a_panic() {
        assert!(KeywordRule::regex("[unclosed").is_err());
    }

    /// Overlapping, nested and mixed rules: the first in list order is the
    /// one reported, wherever in the text it is.
    #[test]
    fn the_first_rule_in_list_order_is_reported() {
        let list = KeywordBlocklist::new(vec![
            KeywordRule::literal(""),
            KeywordRule::literal("Forbidden Fruit"),
            KeywordRule::regex(r"\d{4}").unwrap(),
            KeywordRule::literal("bidden"),
            KeywordRule::literal("违禁词"),
            KeywordRule::regex("FRUIT").unwrap(),
        ]);
        let first = |text: &str| list.first_match(text).map(KeywordRule::description);
        for (text, rule) in [
            (
                "1234 bidden, forbidden FRUIT",
                r#"literal "Forbidden Fruit""#,
            ),
            ("forBIDDEN 违禁词 1234", r"regex /\d{4}/"),
            ("违禁词 forBIDDEN", r#"literal "bidden""#),
            ("FRUIT 违禁词", r#"literal "违禁词""#),
            ("a FRUIT", "regex /FRUIT/"),
        ] {
            assert_eq!(first(text).as_deref(), Some(rule), "{text}");
        }
        assert_eq!(first("a fruit 违 禁词"), None);
    }
}
