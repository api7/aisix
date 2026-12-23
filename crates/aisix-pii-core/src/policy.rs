//! Building a guardrail's rules from its config.

use std::fmt;

use crate::config::{PiiCustomPattern, PiiDetectorConfig};
use crate::rules::{builtin_rule, PiiAction, PiiRule, PiiRules};

/// The action of an entry that sets none, when the config sets no
/// `default_action` either.
pub const DEFAULT_ACTION: &str = "mask";

/// Why a config does not build. Carries config values (a pattern, an
/// unknown id), never text that was scanned.
#[derive(Debug)]
pub enum BuildError {
    InvalidRegex {
        field: &'static str,
        pattern: String,
        source: regex::Error,
    },
    /// An unknown built-in detector id or action.
    InvalidValue { field: &'static str, value: String },
    /// A `custom_patterns[].replacement` on a pattern whose effective action
    /// is `block`, where it would never be read.
    ReplacementOnBlock { name: String },
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRegex {
                pattern, source, ..
            } => write!(f, "invalid regex {pattern:?}: {source}"),
            Self::InvalidValue { field, value } => write!(f, "invalid {field} value {value:?}"),
            Self::ReplacementOnBlock { name } => write!(
                f,
                "custom_patterns[].replacement requires action=mask (pattern {name:?} resolves to block)"
            ),
        }
    }
}

impl std::error::Error for BuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidRegex { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Compile a guardrail's built-in detectors and custom patterns, in that
/// order. `None` when it selects neither: the guardrail has nothing to run.
pub fn build_rules(
    detectors: &[PiiDetectorConfig],
    custom_patterns: &[PiiCustomPattern],
    default_action: &str,
) -> Result<Option<PiiRules>, BuildError> {
    if detectors.is_empty() && custom_patterns.is_empty() {
        return Ok(None);
    }
    let default_action =
        PiiAction::parse(default_action).ok_or_else(|| BuildError::InvalidValue {
            field: "default_action",
            value: default_action.to_owned(),
        })?;
    let mut rules: Vec<PiiRule> = Vec::with_capacity(detectors.len() + custom_patterns.len());
    for d in detectors {
        let action = match d.action.as_deref() {
            None => default_action,
            Some(s) => PiiAction::parse(s).ok_or_else(|| BuildError::InvalidValue {
                field: "detectors[].action",
                value: s.to_owned(),
            })?,
        };
        let rule =
            builtin_rule(&d.detector_type, action).ok_or_else(|| BuildError::InvalidValue {
                field: "detectors[].type",
                value: d.detector_type.clone(),
            })?;
        rules.push(rule);
    }
    for p in custom_patterns {
        let action = match p.action.as_deref() {
            None => default_action,
            Some(s) => PiiAction::parse(s).ok_or_else(|| BuildError::InvalidValue {
                field: "custom_patterns[].action",
                value: s.to_owned(),
            })?,
        };
        // `replacement` only means something to a mask rewrite; on a
        // block-action pattern it would be accepted-but-unread config
        // (the #962 class), so the row is rejected instead. cp-api
        // validates the same combination at write time; this covers
        // the declarative-file source and defends the invariant.
        if p.replacement.is_some() && action == PiiAction::Block {
            return Err(BuildError::ReplacementOnBlock {
                name: p.name.clone(),
            });
        }
        let rule = PiiRule::new(p.name.clone(), &p.regex, action, None)
            .map_err(|e| BuildError::InvalidRegex {
                field: "custom_patterns[].regex",
                pattern: p.regex.clone(),
                source: e,
            })?
            .with_replacement(p.replacement.clone());
        rules.push(rule);
    }
    Ok(Some(PiiRules::new(rules)))
}
