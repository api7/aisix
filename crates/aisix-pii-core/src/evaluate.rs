//! One complete text through a `kind: "pii"` guardrail's config, JSON in and
//! JSON out: the interface of the console's in-browser test.
//!
//! Input: `{"config": <the guardrail's config object>, "text": "…",
//! "side": "input" | "output"}`. Output: `{"errors": […], "result":
//! "allow" | "block" | "mask", "spans": [{"start", "end", "detector"}…],
//! "masked_text": "…"}`, where `start` and `end` are UTF-16 code-unit
//! offsets into `text`, `masked_text` is present only for `mask`, and a
//! config that does not build returns its error with no `result`.
//!
//! `result` is what the gateway decides on the text: `block` when a
//! block-action rule detects in it, else `mask` when a mask-action rule
//! does, else `allow`. `spans` lists what every rule detects, overlaps
//! merged and credited as for masking; for `mask` they are exactly the
//! spans `masked_text` rewrites. A streamed response's hold-back is not
//! modelled.

use serde::{Deserialize, Serialize};

use crate::config::{PiiCustomPattern, PiiDetectorConfig};
use crate::policy::{build_rules, DEFAULT_ACTION};

#[derive(Deserialize)]
struct Input {
    config: Policy,
    text: String,
    /// A `kind: "pii"` config carries no side-specific setting (the row's
    /// `hook_point` is outside it), so the side only has to be valid.
    #[serde(rename = "side")]
    _side: Side,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Side {
    Input,
    Output,
}

/// The fields of the guardrail config that decide a verdict; the rest
/// (stream and buffer settings) are ignored.
#[derive(Deserialize)]
struct Policy {
    #[serde(default)]
    detectors: Vec<PiiDetectorConfig>,
    #[serde(default)]
    custom_patterns: Vec<PiiCustomPattern>,
    #[serde(default = "default_action")]
    default_action: String,
}

fn default_action() -> String {
    DEFAULT_ACTION.to_owned()
}

#[derive(Serialize, Default)]
struct Output {
    errors: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Verdict>,
    spans: Vec<OutSpan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    masked_text: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum Verdict {
    Allow,
    Block,
    Mask,
}

#[derive(Serialize)]
struct OutSpan {
    start: usize,
    end: usize,
    detector: String,
}

/// Evaluate one JSON input (module docs) and return the JSON output.
pub fn evaluate(input: &str) -> String {
    let out = match run(input) {
        Ok(out) => out,
        Err(e) => Output {
            errors: vec![e],
            ..Output::default()
        },
    };
    serde_json::to_string(&out).expect("output serializes")
}

fn run(input: &str) -> Result<Output, String> {
    let input: Input = serde_json::from_str(input).map_err(|e| format!("invalid input: {e}"))?;
    let policy = input.config;
    let rules = build_rules(
        &policy.detectors,
        &policy.custom_patterns,
        &policy.default_action,
    )
    .map_err(|e| e.to_string())?;
    let Some(rules) = rules else {
        return Ok(Output {
            result: Some(Verdict::Allow),
            ..Output::default()
        });
    };
    let text = input.text.as_str();
    let mut utf16 = Utf16Offsets::new(text);
    let spans = rules
        .spans(text, |_| true)
        .into_iter()
        .map(|s| OutSpan {
            start: utf16.at(s.start),
            end: utf16.at(s.end),
            detector: rules.get(s.rule).name().to_owned(),
        })
        .collect();
    let (result, masked_text) = if rules.first_block_match(text).is_some() {
        (Verdict::Block, None)
    } else {
        match rules.mask_text(text) {
            Some(m) => (Verdict::Mask, Some(m.text)),
            None => (Verdict::Allow, None),
        }
    };
    Ok(Output {
        errors: Vec::new(),
        result: Some(result),
        spans,
        masked_text,
    })
}

/// Converts byte offsets of `text`, asked for in non-decreasing order, to
/// UTF-16 code-unit offsets.
struct Utf16Offsets<'t> {
    text: &'t str,
    byte: usize,
    unit: usize,
}

impl<'t> Utf16Offsets<'t> {
    fn new(text: &'t str) -> Self {
        Self {
            text,
            byte: 0,
            unit: 0,
        }
    }

    fn at(&mut self, byte: usize) -> usize {
        if byte < self.byte {
            (self.byte, self.unit) = (0, 0);
        }
        self.unit += self.text[self.byte..byte].encode_utf16().count();
        self.byte = byte;
        self.unit
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    fn eval(config: Value, text: &str) -> Value {
        let input = json!({"config": config, "text": text, "side": "input"});
        serde_json::from_str(&super::evaluate(&input.to_string())).unwrap()
    }

    #[test]
    fn offsets_count_utf16_code_units() {
        // "电话" is 2 units (6 bytes in UTF-8), the emoji 2 (a surrogate
        // pair; 4 bytes), the space 1: the address starts at unit 5, byte 11.
        let text = "电话😀 a@b.io 后";
        let out = eval(json!({"detectors": [{"type": "email"}]}), text);
        assert_eq!(
            out,
            json!({
                "errors": [],
                "result": "mask",
                "spans": [{"start": 5, "end": 11, "detector": "email"}],
                "masked_text": "电话😀 [EMAIL_REDACTED] 后",
            })
        );
        let units: Vec<u16> = text.encode_utf16().collect();
        assert_eq!(String::from_utf16(&units[5..11]).unwrap(), "a@b.io");
    }

    #[test]
    fn block_wins_and_reports_every_detection() {
        let out = eval(
            json!({
                "detectors": [{"type": "email"}, {"type": "us_ssn", "action": "block"}],
            }),
            "a@b.io 123-45-6789",
        );
        assert_eq!(
            out,
            json!({
                "errors": [],
                "result": "block",
                "spans": [
                    {"start": 0, "end": 6, "detector": "email"},
                    {"start": 7, "end": 18, "detector": "us_ssn"},
                ],
            })
        );
    }

    #[test]
    fn an_overlap_merges_under_the_earlier_rule() {
        let out = eval(
            json!({
                "detectors": [{"type": "email"}],
                "custom_patterns": [{"name": "acct", "regex": r"user\.name@\w+"}],
            }),
            "x my.user.name@corp.example y",
        );
        assert_eq!(out["result"], "mask");
        assert_eq!(
            out["spans"],
            json!([{"start": 2, "end": 27, "detector": "email"}])
        );
        assert_eq!(out["masked_text"], "x [EMAIL_REDACTED] y");
    }

    #[test]
    fn a_keyword_gated_detector_needs_its_keyword() {
        let cfg = json!({"detectors": [{"type": "nl_bsn"}]});
        assert_eq!(eval(cfg.clone(), "BSN: 111222333")["result"], "mask");
        let out = eval(cfg, "nummer 111222333");
        assert_eq!(out, json!({"errors": [], "result": "allow", "spans": []}));
    }

    #[test]
    fn a_config_that_does_not_build_returns_errors_and_no_verdict() {
        for (cfg, error) in [
            (
                json!({"custom_patterns": [{"name": "x", "regex": "("}]}),
                "invalid regex \"(\"",
            ),
            (
                json!({"detectors": [{"type": "no_such_detector"}]}),
                "invalid detectors[].type value \"no_such_detector\"",
            ),
            (
                json!({"detectors": [{"type": "email"}], "default_action": "drop"}),
                "invalid default_action value \"drop\"",
            ),
            (
                json!({"custom_patterns": [
                    {"name": "x", "regex": "a", "action": "block", "replacement": "*"}
                ]}),
                "custom_patterns[].replacement requires action=mask",
            ),
            (json!({"detectors": "email"}), "invalid input"),
        ] {
            let out = eval(cfg.clone(), "a");
            let errors = out["errors"].as_array().unwrap();
            assert_eq!(errors.len(), 1, "{cfg}");
            assert!(
                errors[0].as_str().unwrap().starts_with(error),
                "{cfg}: {}",
                errors[0]
            );
            assert!(out.get("result").is_none(), "{cfg}");
        }
    }

    #[test]
    fn input_that_is_not_the_interface_is_an_error() {
        let out: Value = serde_json::from_str(&super::evaluate(
            &json!({"config": {}, "text": "a", "side": "both"}).to_string(),
        ))
        .unwrap();
        assert!(out["errors"][0]
            .as_str()
            .unwrap()
            .contains("unknown variant"));
        let out: Value = serde_json::from_str(&super::evaluate("not json")).unwrap();
        assert_eq!(out["errors"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn a_config_with_nothing_selected_allows() {
        // As on the gateway, where such a row builds no guardrail: its
        // `default_action` is never read.
        let out = eval(json!({"default_action": "drop"}), "a@b.io");
        assert_eq!(out, json!({"errors": [], "result": "allow", "spans": []}));
    }
}
