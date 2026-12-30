//! The detector and custom-pattern entries of a `kind: "pii"` guardrail's
//! config, as the control plane projects them.

use serde::{Deserialize, Serialize};

/// One built-in detector selection for `kind: "pii"`. The `type` names the
/// detector to enable; `action` optionally overrides the guardrail-level
/// `default_action` for this detector only.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PiiDetectorConfig {
    /// Built-in detector to enable for this PII guardrail entry.
    ///
    /// `api_key` matches every credential format that a `secret_*` detector
    /// matches, plus API keys with an `sk-` prefix and no service-specific
    /// marker. Text that more than one enabled detector matches is masked
    /// once and counted under the first of them in this order: the `secret_*`
    /// detectors before `api_key`, and otherwise the order of `detectors`.
    ///
    /// Several detectors match a value only near a keyword that names it,
    /// within a few characters before or after the value: `de_tax_id`,
    /// `nl_bsn`, `au_tfn`, `ca_sin`, `ca_ohip`, `ca_on_drivers_licence`,
    /// `ca_immigration_doc`, `ca_bank_account`, `sg_bank_account`,
    /// `passport_number`, `eu_vat_id` in its generic form, `india_aadhaar`
    /// written as 12 digits without separators, and the postal-code
    /// detectors. `us_ssn_no_dash` matches any nine-digit number outside the
    /// ranges never issued as a Social Security number.
    #[serde(rename = "type")]
    #[cfg_attr(feature = "schema", schemars(length(min = 1)))]
    pub detector_type: String,
    /// Per-detector action override. Falls back to the guardrail's
    /// `default_action` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
}

/// One operator-supplied regex detector for `kind: "pii"`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PiiCustomPattern {
    /// Detector name surfaced in the mask token (`[<NAME>_REDACTED]`),
    /// telemetry counts, and block reasons. Never the matched value.
    #[cfg_attr(feature = "schema", schemars(length(min = 1, max = 64)))]
    pub name: String,
    /// Regular expression AISIX compiles when building the guardrail chain.
    /// With an invalid pattern, AISIX logs a warning and keeps the guardrail's
    /// last valid configuration in force. A guardrail that has none, because
    /// it is new or the gateway restarted, does not run.
    ///
    /// When the expression declares at least one capture group, a `mask`
    /// action rewrites only the first capture group of each match and keeps
    /// the rest of the match unchanged. Use this to replace a value while
    /// preserving its surrounding key or label, for example
    /// `"version"\s*:\s*"([^"]*)"`. Without capture groups, the whole match
    /// is rewritten.
    #[cfg_attr(feature = "schema", schemars(length(min = 1)))]
    pub regex: String,
    /// Per-pattern action override. Falls back to the guardrail's
    /// `default_action` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    /// Literal text that replaces the masked span, such as `***`. When
    /// omitted, the span is rewritten to `[<NAME>_REDACTED]`. An empty
    /// string removes the span. Only valid when the pattern's effective
    /// action is `mask`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(length(max = 256)))]
    pub replacement: Option<String>,
}
