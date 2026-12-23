//! The detection engine of `kind: "pii"` guardrails: everything that decides
//! a verdict on one complete text — the built-in detectors and their
//! checksum validators and keyword gating, custom patterns, the overlap
//! merge, and the block / mask decision.
//!
//! The gateway runs it through `aisix-guardrails`, which adds the request
//! and stream handling; the console runs it in the browser through
//! `aisix-pii-wasm`. Synchronous and free of any runtime, so it builds for
//! `wasm32-unknown-unknown`.

pub mod config;
pub mod detectors;
pub mod evaluate;
pub mod policy;
pub mod rules;

pub use evaluate::evaluate;
pub use policy::{build_rules, BuildError, DEFAULT_ACTION};
pub use rules::{
    builtin_rule, luhn_checksum, mask_token, BuiltinDetector, KeywordContext, Masked, PiiAction,
    PiiRule, PiiRules, Span, BUILTIN_DETECTORS, KEYWORD_WINDOW,
};
