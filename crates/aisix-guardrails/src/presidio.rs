//! kind=presidio guardrail dispatcher (#52) — PII detection +
//! anonymization by a customer-run Presidio.
//!
//! Two-step API (customer-run containers, no vendor secret):
//! - `POST {analyzer_url}/analyze` `{ text, language, entities?,
//!   score_threshold? }` → `[{ entity_type, start, end, score }]`
//! - `POST {anonymizer_url}/anonymize` `{ text, analyzer_results,
//!   anonymizers }` → `{ text, items: [{ entity_type, ... }] }`
//!
//! Source: <https://presidio.dataprivacystack.org/api-docs/api-docs.html>
//!
//! Decision rule (per-entity actions, same shape as `kind: "pii"`):
//! - any detected entity whose effective action is `block` → Block;
//! - otherwise detected entities (action `mask`) → anonymize the text
//!   with the configured operator and continue on the segment path
//!   (`moderate_*_segments`); the blob path (`check_*`) has no mask
//!   write-back channel, so the text is released there and the mask reported;
//! - nothing detected → Allow.
//!
//! vs. the built-in `kind: "pii"`: Presidio adds NER/ML entities a regex
//! cannot express (`PERSON`, `LOCATION`, `NRP`, …) and selectable
//! anonymize operators (`replace`, `mask`, `hash`, `redact`). LiteLLM's
//! `presidio` guardrail is the behavior baseline (per-entity MASK/BLOCK,
//! `language`, skip-empty-text); operator selection is our superset —
//! LiteLLM always uses Presidio's default replace.
//!
//! Block reasons and telemetry counts carry entity type NAMES only, never
//! matched values (#153 / #932 no-leak criterion).
//!
//! Behavior matrix (failure modes). The effective `fail_open` is the outer
//! `Guardrail::fail_open` on the INPUT hook and the independent
//! `PresidioConfig::output_fail_open` (default fail-closed) on the OUTPUT
//! hook:
//!
//! | API response                    | `fail_open` | Verdict                            |
//! |---------------------------------|-------------|------------------------------------|
//! | no entities                     | n/a         | Allow                              |
//! | entity with action=block        | n/a         | Block { reason }                   |
//! | entities, all action=mask       | n/a         | mask write-back, or released       |
//! | timeout                         | true        | Bypass { "presidio_timeout" }      |
//! | 429 Throttling                  | true        | Bypass { "presidio_throttled" }    |
//! | 5xx / IO error                  | true        | Bypass { "presidio_5xx" }          |
//! | 413, or spaCy's E088 in the body | true       | Bypass { "presidio_too_large" }    |
//! | 4xx (non-429, e.g. 400/404)     | true        | Bypass { "presidio_config_error" } |
//! | any failure                     | false       | Block { "presidio unavailable …" } |
//!
//! A failure under `fail_open: true` leaves only the text whose call failed
//! unchecked: a blocking entity found in another text still blocks, and what
//! was found in the others is masked beside the Bypass.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use aisix_core::models::{GuardrailHookPoint, PresidioConfig};
use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use futures::StreamExt;
use serde::{Deserialize, Serialize};

use crate::call_error::{CallClock, CallFailure};
use crate::joined::Joined;
use crate::pii::PiiAction;
use crate::{
    Guardrail, GuardrailVerdict, SegmentMark, SegmentsOutcome, StreamOutputPolicy,
    MAX_CONCURRENT_CALLS,
};

/// One Presidio row, materialised into a request-time dispatcher. Built
/// once per snapshot from [`PresidioConfig`] + the outer `Guardrail`
/// fields.
pub struct PresidioGuardrail {
    /// Operator-facing row name. Kept for log labels; the trait's static
    /// `name()` returns "presidio" so metric cardinality stays bounded.
    row_name: String,
    /// Analyzer base URL with trailing slash stripped.
    analyzer_url: String,
    /// Anonymizer base URL with trailing slash stripped.
    anonymizer_url: String,
    /// Entities to analyze for; empty → Presidio's full recognizer set.
    entities: Vec<String>,
    /// Per-entity action overrides (uppercased entity type → action).
    entity_actions: BTreeMap<String, PiiAction>,
    default_action: PiiAction,
    /// Anonymizer operator config for masked entities, pre-serialised.
    anonymizers: serde_json::Value,
    language: String,
    score_threshold: Option<f64>,
    hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (the outer `Guardrail::fail_open`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook (default fail-closed).
    output_fail_open: bool,
    timeout: Duration,
    max_buffer_bytes: usize,
    on_buffer_exceeded_fail_open: bool,
    client: Arc<reqwest::Client>,
}

/// The anonymizer operator payload for one operator name. Presidio's
/// `/anonymize` takes `{"anonymizers": {"DEFAULT": { "type": ... }}}`;
/// unknown names are rejected at build time (`BuildError::InvalidValue`).
/// `hash` with no `salt` has Presidio make up one per entity, so equal values
/// get different hashes; with one, they get the same.
/// Source: <https://presidio.dataprivacystack.org/anonymizer/>
pub fn operator_config(operator: &str, salt: Option<&str>) -> Option<serde_json::Value> {
    match operator {
        // Presidio's default: replace the span with `<ENTITY_TYPE>`.
        "replace" => Some(serde_json::json!({ "type": "replace" })),
        "mask" => Some(serde_json::json!({
            "type": "mask",
            "masking_char": "*",
            // Presidio masks no more than the entity has.
            "chars_to_mask": i32::MAX,
            "from_end": false,
        })),
        "hash" => {
            let mut config = serde_json::json!({ "type": "hash", "hash_type": "sha256" });
            if let Some(salt) = salt {
                config["salt"] = salt.into();
            }
            Some(config)
        }
        "redact" => Some(serde_json::json!({ "type": "redact" })),
        _ => None,
    }
}

/// The entity types to ask the analyzer for. It compares names exactly, and
/// while its own are uppercase a custom recognizer may declare any spelling:
/// one that is not uppercase is asked for both as written and in uppercase.
fn requested_entities(cfg: &PresidioConfig) -> Vec<String> {
    let mut names: Vec<String> = Vec::with_capacity(cfg.entities.len());
    for entity in &cfg.entities {
        for name in [
            entity.entity_type.clone(),
            entity.entity_type.to_uppercase(),
        ] {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

impl PresidioGuardrail {
    /// Build the dispatcher from a parsed [`PresidioConfig`]. Caller owns
    /// `row_name`, `hook_point`, and `fail_open`, and has already
    /// validated `default_action`, per-entity actions, and `operator`
    /// (build.rs maps bad values to `BuildError::InvalidValue`).
    /// `operator` is the [`operator_config`] payload; it applies to every
    /// masked entity via the anonymizer's `DEFAULT` slot.
    pub fn new(
        row_name: impl Into<String>,
        cfg: &PresidioConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
        default_action: PiiAction,
        entity_actions: BTreeMap<String, PiiAction>,
        operator: serde_json::Value,
    ) -> Result<Self, reqwest::Error> {
        // Same connection-layer settings as every provider call: a bound
        // connect phase, TCP keepalive on, and pooled connections expired
        // before a hop in front of the guardrail service reaps them.
        let client = crate::http_client()?;
        Ok(Self {
            row_name: row_name.into(),
            analyzer_url: cfg.analyzer_url.trim_end_matches('/').to_owned(),
            anonymizer_url: cfg.anonymizer_url.trim_end_matches('/').to_owned(),
            entities: requested_entities(cfg),
            entity_actions,
            default_action,
            anonymizers: serde_json::json!({ "DEFAULT": operator }),
            language: cfg.language.clone(),
            score_threshold: cfg.score_threshold,
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            timeout: Duration::from_millis(cfg.timeout_ms as u64),
            max_buffer_bytes: usize::try_from(cfg.max_buffer_bytes).unwrap_or(usize::MAX),
            on_buffer_exceeded_fail_open: cfg.on_buffer_exceeded == "fail_open",
            client: Arc::new(client),
        })
    }

    fn hook_enabled(&self, hook: GuardrailHookPoint) -> bool {
        self.hook_point == GuardrailHookPoint::Both || self.hook_point == hook
    }

    fn action_for(&self, entity_type: &str) -> PiiAction {
        self.entity_actions
            .get(&entity_type.to_uppercase())
            .copied()
            .unwrap_or(self.default_action)
    }

    /// `POST {analyzer_url}/analyze` for one text. Empty/whitespace-only
    /// text short-circuits to no results (Presidio 500s on it; LiteLLM
    /// skips it the same way).
    async fn analyze(
        &self,
        text: &str,
    ) -> Result<Vec<AnalyzerResult>, CallFailure<PresidioFailure>> {
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let url = format!("{}/analyze", self.analyzer_url);
        let body = AnalyzeRequest {
            text,
            language: &self.language,
            entities: (!self.entities.is_empty()).then_some(&self.entities),
            score_threshold: self.score_threshold,
        };
        let parsed: Vec<AnalyzerResult> = self.post_json(&url, &body).await?;
        Ok(parsed)
    }

    /// `POST {anonymizer_url}/anonymize` — rewrite `text` per
    /// `analyzer_results` with the configured operator.
    async fn anonymize(
        &self,
        text: &str,
        results: &[AnalyzerResult],
    ) -> Result<AnonymizeResponse, CallFailure<PresidioFailure>> {
        let url = format!("{}/anonymize", self.anonymizer_url);
        let body = AnonymizeRequest {
            text,
            analyzer_results: results,
            anonymizers: &self.anonymizers,
        };
        self.post_json(&url, &body).await
    }

    async fn post_json<B: Serialize, T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: &B,
    ) -> Result<T, CallFailure<PresidioFailure>> {
        let mut clock = CallClock::start(self.timeout);
        let future = crate::request_client(&self.client)
            .post(url)
            .json(body)
            .send();
        let resp = match clock.within(future).await {
            Err(_elapsed) => return Err(clock.fail(PresidioFailure::Timeout)),
            Ok(Err(e)) => return Err(clock.fail_with(PresidioFailure::IoError, &e)),
            Ok(Ok(r)) => r,
        };
        clock.responded(resp.status());
        let status = resp.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(clock.fail(PresidioFailure::Throttled));
        }
        if status == reqwest::StatusCode::PAYLOAD_TOO_LARGE {
            return Err(clock.fail(PresidioFailure::TooLarge));
        }
        if status.is_server_error() {
            // A 5xx is normally an outage, but a Presidio-style analyzer
            // surfaces its NLP pipeline's own length ceiling as an
            // unhandled error here — read the body before deciding which
            // it was, so the operator is not sent after an outage that
            // is really a payload the deployment cannot take.
            let Ok(response_body) = clock
                .within(crate::read_error_body_capped(resp, &self.row_name))
                .await
            else {
                return Err(clock.fail(PresidioFailure::Timeout));
            };
            if crate::too_large::body_says_too_large(&response_body) {
                tracing::error!(
                    guardrail_name = %self.row_name,
                    http_status = status.as_u16(),
                    response_body = %response_body,
                    "presidio refused the payload for its size",
                );
                return Err(clock.fail(PresidioFailure::TooLarge));
            }
            return Err(clock.fail(PresidioFailure::ServerError));
        }
        if !status.is_success() {
            // 4xx other than 429 — almost always a misconfiguration
            // (bad URL path, unsupported language, malformed entity list).
            let Ok(response_body) = clock
                .within(crate::read_error_body_capped(resp, &self.row_name))
                .await
            else {
                return Err(clock.fail(PresidioFailure::Timeout));
            };
            tracing::error!(
                guardrail_name = %self.row_name,
                http_status = status.as_u16(),
                url = %url,
                response_body = %response_body,
                "presidio returned 4xx — check analyzer_url/anonymizer_url, language, and entities configuration",
            );
            if crate::too_large::body_says_too_large(&response_body) {
                return Err(clock.fail(PresidioFailure::TooLarge));
            }
            return Err(clock.fail(PresidioFailure::ConfigError));
        }
        match clock.within(resp.json()).await {
            Ok(r) => r.map_err(|e| clock.fail_with(PresidioFailure::ServerError, &e)),
            Err(_) => Err(clock.fail(PresidioFailure::Timeout)),
        }
    }

    /// Analyze one text and fold the entity hits into a decision.
    async fn decide(&self, text: &str) -> Result<TextDecision, CallFailure<PresidioFailure>> {
        let results = self.analyze(text).await?;
        if results.is_empty() {
            return Ok(TextDecision::Clean);
        }
        let blocking: Vec<&str> = results
            .iter()
            .filter(|r| self.action_for(&r.entity_type) == PiiAction::Block)
            .map(|r| r.entity_type.as_str())
            .collect();
        if !blocking.is_empty() {
            let mut names: Vec<&str> = blocking;
            names.sort_unstable();
            names.dedup();
            return Ok(TextDecision::Block(
                names.iter().map(|s| s.to_string()).collect(),
            ));
        }
        Ok(TextDecision::Mask(results))
    }

    /// Blob-mode check, where the content goes out as it is: what is to be
    /// masked is released and named, with no call to rewrite it.
    async fn check_blob(&self, text: &str, fail_open: bool) -> SegmentsOutcome {
        match self.decide(text).await {
            Ok(TextDecision::Clean) => SegmentsOutcome::allow(),
            Ok(TextDecision::Block(entities)) => {
                SegmentsOutcome::from_verdict(self.block_verdict(&entities))
            }
            Ok(TextDecision::Mask(results)) => SegmentsOutcome::released(entity_counts(&results)),
            Err(failure) => SegmentsOutcome::from_verdict(self.handle_failure(failure, fail_open)),
        }
    }

    /// One analyzer call over all of `texts` joined, as the blob check makes,
    /// then the anonymizer for each text an entity is in. An entity that runs
    /// over from one text into the next is masked in both.
    async fn moderate_joined(&self, texts: &[String], fail_open: bool) -> SegmentsOutcome {
        let joined = Joined::of(texts);
        let results = match self.decide(&joined.text).await {
            Ok(TextDecision::Clean) => return SegmentsOutcome::allow(),
            Ok(TextDecision::Block(entities)) => {
                return SegmentsOutcome::from_verdict(self.block_verdict(&entities))
            }
            Ok(TextDecision::Mask(results)) => results,
            // Text by text, only what is too large by itself goes unchecked.
            Err(failure)
                if fail_open
                    && texts.len() > 1
                    && matches!(failure.failure, PresidioFailure::TooLarge) =>
            {
                return self.moderate_segments(texts, fail_open).await;
            }
            Err(failure) => {
                return SegmentsOutcome::from_verdict(self.handle_failure(failure, fail_open))
            }
        };
        let mut hits: BTreeMap<usize, Vec<AnalyzerResult>> = BTreeMap::new();
        let mut nowhere: Vec<AnalyzerResult> = Vec::new();
        for result in results {
            let mut parts = joined.parts(result.start, result.end).peekable();
            if parts.peek().is_none() {
                nowhere.push(result);
                continue;
            }
            for (i, start, end) in parts {
                hits.entry(i).or_default().push(AnalyzerResult {
                    start,
                    end,
                    ..result.clone()
                });
            }
        }
        let mut outcome = self
            .anonymize_texts(texts, hits.into_iter().collect(), fail_open)
            .await;
        if !nowhere.is_empty() && !outcome.verdict.is_block() {
            let unplaced = outcome.unplaced.get_or_insert_default();
            crate::Redaction::merge_counts(unplaced, &entity_counts(&nowhere));
        }
        outcome
    }

    /// Segment-mode moderation: analyze every slot, at most
    /// [`MAX_CONCURRENT_CALLS`] at a time, block if any slot has a blocking
    /// entity, else anonymize the slots that had hits and return the
    /// positionally-aligned masked vec. Answers are read in slot order, so
    /// the first slot that blocks decides, whichever answers first; calls
    /// still open then are dropped. A failed call decides the same way under
    /// `fail_open: false`; under `fail_open: true` its slot goes unchecked and
    /// the others count.
    async fn moderate_segments(&self, texts: &[String], fail_open: bool) -> SegmentsOutcome {
        let mut hits: Vec<(usize, Vec<AnalyzerResult>)> = Vec::new();
        let mut bypass: Option<GuardrailVerdict> = None;
        let stalled = AtomicBool::new(false);
        // Not collected: a body can have very many slots, and only the calls
        // that are open are worth their memory.
        let calls = (0..texts.len()).map(|i| unless_stalled(&stalled, self.decide(&texts[i])));
        let mut answers = futures::stream::iter(calls)
            .buffered(MAX_CONCURRENT_CALLS)
            .enumerate();
        while let Some((i, answer)) = answers.next().await {
            match answer {
                None | Some(Ok(TextDecision::Clean)) => {}
                Some(Ok(TextDecision::Block(entities))) => {
                    return SegmentsOutcome::from_verdict(self.block_verdict(&entities));
                }
                Some(Ok(TextDecision::Mask(results))) => hits.push((i, results)),
                Some(Err(failure)) => {
                    let verdict = self.handle_failure(failure, fail_open);
                    if verdict.is_block() {
                        return SegmentsOutcome::from_verdict(verdict);
                    }
                    bypass.get_or_insert(verdict);
                }
            }
        }
        let mut outcome = self.anonymize_texts(texts, hits, fail_open).await;
        if let (Some(bypass), false) = (bypass, outcome.verdict.is_block()) {
            outcome.verdict = bypass;
        }
        outcome
    }

    /// `texts` with the entities of each hit, by text index, rewritten. An
    /// entity the anonymizer leaves in place is `unplaced`. A text it fails on
    /// refuses the request under `fail_open: false` and is released as it is
    /// under `fail_open: true`, the others keeping their masks.
    async fn anonymize_texts(
        &self,
        texts: &[String],
        hits: Vec<(usize, Vec<AnalyzerResult>)>,
        fail_open: bool,
    ) -> SegmentsOutcome {
        let mut masked: Vec<String> = texts.to_vec();
        let mut counts: Vec<BTreeMap<String, u32>> = vec![BTreeMap::new(); texts.len()];
        let mut unplaced: Option<BTreeMap<String, u32>> = None;
        let mut verdict = GuardrailVerdict::Allow;
        let stalled = AtomicBool::new(false);
        let calls = (0..hits.len()).map(|n| {
            let (i, results) = &hits[n];
            unless_stalled(&stalled, self.anonymize(&texts[*i], results))
        });
        let mut answers = futures::stream::iter(calls).buffered(MAX_CONCURRENT_CALLS);
        for (i, results) in &hits {
            match answers.next().await {
                Some(Some(Ok(resp))) if resp.text == texts[*i] => {
                    let into = unplaced.get_or_insert_default();
                    crate::Redaction::merge_counts(into, &entity_counts(results));
                }
                Some(Some(Ok(resp))) => {
                    for item in &resp.items {
                        *counts[*i].entry(item.entity_type.clone()).or_insert(0) += 1;
                    }
                    // `redact` can leave nothing of a text, and an upstream
                    // refuses a message with nothing in it.
                    masked[*i] = if crate::chunk::is_blank(&resp.text) {
                        "[REDACTED]".to_owned()
                    } else {
                        resp.text
                    };
                }
                Some(Some(Err(failure))) => {
                    let failed = self.handle_failure(failure, fail_open);
                    if failed.is_block() {
                        return SegmentsOutcome::from_verdict(failed);
                    }
                    if verdict == GuardrailVerdict::Allow {
                        verdict = failed;
                    }
                }
                Some(None) => {}
                None => break,
            }
        }
        SegmentsOutcome {
            verdict,
            unplaced,
            ..SegmentsOutcome::masked(texts, masked, counts)
        }
    }

    fn block_verdict(&self, entities: &[String]) -> GuardrailVerdict {
        GuardrailVerdict::block(format!(
            "presidio blocked on entity ({}) (row: {})",
            entities.join(", "),
            self.row_name
        ))
    }

    fn handle_failure(
        &self,
        failure: CallFailure<PresidioFailure>,
        fail_open: bool,
    ) -> GuardrailVerdict {
        let tag = failure.failure.bypass_tag();
        // ConfigError is already logged at error level in post_json().
        if !matches!(failure.failure, PresidioFailure::ConfigError) {
            tracing::warn!(
                guardrail_name = %self.row_name,
                failure = ?failure.failure,
                http_status = failure.http_status,
                fail_open = fail_open,
                error = failure.error.as_deref(),
                error_kind = failure.error_kind.map(tracing::field::display),
                elapsed_ms = failure.elapsed_ms,
                "presidio call failed",
            );
        }
        if fail_open {
            GuardrailVerdict::Bypass { reason: tag.into() }
        } else {
            GuardrailVerdict::block_unavailable(format!("presidio unavailable ({tag})"), tag)
        }
    }
}

/// `call`, or `None` without making it once an earlier one failed in a way
/// every other would ([`PresidioFailure::repeats`]).
async fn unless_stalled<T>(
    stalled: &AtomicBool,
    call: impl std::future::Future<Output = Result<T, CallFailure<PresidioFailure>>>,
) -> Option<Result<T, CallFailure<PresidioFailure>>> {
    if stalled.load(Ordering::Relaxed) {
        return None;
    }
    let answer = call.await;
    if let Err(failure) = &answer {
        if failure.failure.repeats() || failure.refuses_caller() {
            stalled.store(true, Ordering::Relaxed);
        }
    }
    Some(answer)
}

/// What one analyzed text resolves to before write-back.
enum TextDecision {
    Clean,
    /// Entity types (deduped) whose action is `block`.
    Block(Vec<String>),
    /// Entities detected, all maskable — the analyzer results feed
    /// `/anonymize`.
    Mask(Vec<AnalyzerResult>),
}

/// How many of each entity type `results` hold.
fn entity_counts(results: &[AnalyzerResult]) -> BTreeMap<String, u32> {
    let mut counts = BTreeMap::new();
    for r in results {
        *counts.entry(r.entity_type.clone()).or_insert(0) += 1;
    }
    counts
}

/// Failure cause buckets. `bypass_tag()` maps to the strings stored in
/// `usage_events.guardrail_bypassed_reason` — changing them is a breaking
/// change for operators who filter on these values.
#[derive(Debug)]
enum PresidioFailure {
    Timeout,
    Throttled,
    IoError,
    ServerError,
    ConfigError,
    /// The provider refused the payload for its size. Distinct from
    /// `ConfigError` and `Throttled` because the operator's fix is
    /// different: neither fixing credentials nor waiting helps — the
    /// request has to get smaller (AISIX-Cloud#1386).
    TooLarge,
}

impl PresidioFailure {
    /// Whether a call with another text would fail the same way: the service
    /// does not answer or takes no more calls. See also
    /// [`CallFailure::refuses_caller`].
    fn repeats(&self) -> bool {
        matches!(self, Self::Timeout | Self::Throttled | Self::IoError)
    }

    fn bypass_tag(&self) -> &'static str {
        match self {
            Self::Timeout => "presidio_timeout",
            Self::Throttled => "presidio_throttled",
            Self::IoError | Self::ServerError => "presidio_5xx",
            Self::ConfigError => "presidio_config_error",
            Self::TooLarge => "presidio_too_large",
        }
    }
}

// --- serde shapes for the wire protocol ------------------------------------

#[derive(Serialize)]
struct AnalyzeRequest<'a> {
    text: &'a str,
    language: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    entities: Option<&'a Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    score_threshold: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AnalyzerResult {
    entity_type: String,
    start: usize,
    end: usize,
    score: f64,
}

#[derive(Serialize)]
struct AnonymizeRequest<'a> {
    text: &'a str,
    analyzer_results: &'a [AnalyzerResult],
    anonymizers: &'a serde_json::Value,
}

#[derive(Deserialize)]
struct AnonymizeResponse {
    text: String,
    #[serde(default)]
    items: Vec<AnonymizedItem>,
}

#[derive(Deserialize)]
struct AnonymizedItem {
    entity_type: String,
}

// --- Guardrail trait impl --------------------------------------------------

#[async_trait]
impl Guardrail for PresidioGuardrail {
    fn name(&self) -> &'static str {
        "presidio"
    }

    fn runs_on_output(&self) -> bool {
        matches!(
            self.hook_point,
            GuardrailHookPoint::Output | GuardrailHookPoint::Both
        )
    }

    fn runs_on_input(&self) -> bool {
        matches!(
            self.hook_point,
            GuardrailHookPoint::Input | GuardrailHookPoint::Both
        )
    }

    fn fails_closed_on_input(&self) -> bool {
        !self.fail_open
    }

    fn fails_closed_on_output(&self) -> bool {
        !self.output_fail_open
    }

    /// This kind does not moderate a stream by window, so it holds the whole
    /// response back. Cap + overflow policy come from the row config.
    fn stream_output_policy(&self) -> StreamOutputPolicy {
        StreamOutputPolicy::BufferFull {
            max_buffer_bytes: self.max_buffer_bytes,
            on_exceeded_fail_open: self.on_buffer_exceeded_fail_open,
        }
    }

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        self.check_input_unmaskable(req).await.verdict
    }

    async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
        self.check_output_unmaskable(resp).await.verdict
    }

    async fn check_input_unmaskable(&self, req: &ChatFormat) -> SegmentsOutcome {
        if !self.hook_enabled(GuardrailHookPoint::Input) {
            return SegmentsOutcome::allow();
        }
        self.check_blob(&collect_input_text(req), self.fail_open)
            .await
    }

    async fn check_output_unmaskable(&self, resp: &ChatResponse) -> SegmentsOutcome {
        if !self.hook_enabled(GuardrailHookPoint::Output) {
            return SegmentsOutcome::allow();
        }
        self.check_blob(&resp.guardrail_output_text(), self.output_fail_open)
            .await
    }

    /// Presidio moderates via the segment pass on call sites that support
    /// mask write-back; those sites pair `moderate_*_segments` with
    /// `check_*_non_segment`, so the guardrail is called exactly once.
    fn moderates_segments(&self) -> bool {
        true
    }

    async fn moderate_input_segments(&self, texts: &[String]) -> SegmentsOutcome {
        if !self.hook_enabled(GuardrailHookPoint::Input) {
            return SegmentsOutcome::allow();
        }
        self.moderate_segments(texts, self.fail_open).await
    }

    async fn moderate_output_segments(&self, texts: &[String]) -> SegmentsOutcome {
        if !self.hook_enabled(GuardrailHookPoint::Output) {
            return SegmentsOutcome::allow();
        }
        self.moderate_segments(texts, self.output_fail_open).await
    }

    async fn moderate_joined_segments(
        &self,
        texts: &[String],
        marks: &[SegmentMark],
        input: bool,
        _model: Option<&str>,
    ) -> SegmentsOutcome {
        let (hook, fail_open) = if input {
            (GuardrailHookPoint::Input, self.fail_open)
        } else {
            (GuardrailHookPoint::Output, self.output_fail_open)
        };
        if !self.hook_enabled(hook) {
            return SegmentsOutcome::allow();
        }
        self.moderate_joined(texts, fail_open)
            .await
            .settle_unwritable(texts, marks)
    }
}

/// Concatenate all message contents into one blob for the blob-path input
/// scan. Mirrors `bedrock::collect_input_text` — same semantic coverage.
fn collect_input_text(req: &ChatFormat) -> String {
    req.messages
        .iter()
        .map(crate::message_scan_text)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use aisix_core::models::{PresidioConfig, PresidioEntityConfig};
    use aisix_gateway::{ChatFormat, ChatMessage};
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn cfg(analyzer: &str, anonymizer: &str) -> PresidioConfig {
        PresidioConfig {
            analyzer_url: analyzer.to_owned(),
            anonymizer_url: anonymizer.to_owned(),
            entities: vec![
                PresidioEntityConfig {
                    entity_type: "EMAIL_ADDRESS".to_owned(),
                    action: None,
                },
                PresidioEntityConfig {
                    entity_type: "US_SSN".to_owned(),
                    action: Some("block".to_owned()),
                },
            ],
            default_action: "mask".to_owned(),
            operator: "replace".to_owned(),
            language: "en".to_owned(),
            score_threshold: Some(0.5),
            timeout_ms: 5_000,
            output_fail_open: false,
            max_buffer_bytes: 262_144,
            on_buffer_exceeded: "fail_closed".to_owned(),
        }
    }

    fn build(analyzer: &str, anonymizer: &str, fail_open: bool) -> PresidioGuardrail {
        let c = cfg(analyzer, anonymizer);
        let mut entity_actions = BTreeMap::new();
        entity_actions.insert("US_SSN".to_owned(), PiiAction::Block);
        PresidioGuardrail::new(
            "wiremock-test",
            &c,
            GuardrailHookPoint::Both,
            fail_open,
            PiiAction::Mask,
            entity_actions,
            operator_config("replace", None).unwrap(),
        )
        .unwrap()
    }

    fn req(msg: &str) -> ChatFormat {
        ChatFormat::new("m", vec![ChatMessage::user(msg)])
    }

    #[tokio::test]
    async fn clean_input_allows_without_anonymizer_call() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .and(body_partial_json(json!({
                "language": "en",
                "entities": ["EMAIL_ADDRESS", "US_SSN"],
                "score_threshold": 0.5
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;
        // No /anonymize mock mounted — a call to it would 404 → ConfigError
        // → Block, so Allow also proves the anonymizer was never consulted.
        let g = build(&server.uri(), &server.uri(), false);
        assert_eq!(g.check_input(&req("hello")).await, GuardrailVerdict::Allow);
    }

    #[tokio::test]
    async fn blocking_entity_blocks() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "entity_type": "US_SSN", "start": 4, "end": 15, "score": 0.9 }
            ])))
            .mount(&server)
            .await;
        let g = build(&server.uri(), &server.uri(), false);
        match g.check_input(&req("ssn 123-45-6789")).await {
            GuardrailVerdict::Block { reason, .. } => {
                assert!(reason.contains("US_SSN"), "reason: {reason}");
                // no-leak criterion: the matched value never appears.
                assert!(!reason.contains("123-45-6789"), "value leaked: {reason}");
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn maskable_blob_path_releases_and_names_it() {
        // No call to the anonymizer: there is nothing to write back to.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "entity_type": "EMAIL_ADDRESS", "start": 0, "end": 5, "score": 0.9 }
            ])))
            .expect(1)
            .mount(&server)
            .await;
        let g = build(&server.uri(), &server.uri(), false);
        let out = g.check_input_unmaskable(&req("a@b.c hello")).await;
        assert_eq!(
            out,
            SegmentsOutcome::released([("EMAIL_ADDRESS".to_owned(), 1)].into())
        );
    }

    /// Many texts cost one analyzer call, and an anonymizer call for each
    /// text that has a hit, with the offsets of that text.
    #[tokio::test]
    async fn joined_texts_are_analyzed_once_and_anonymized_where_hit() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .and(body_partial_json(json!({ "text": "é\nmail a@b.c\nx" })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "entity_type": "EMAIL_ADDRESS", "start": 7, "end": 12, "score": 0.9 }
            ])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/anonymize"))
            .and(body_partial_json(json!({
                "text": "mail a@b.c",
                "analyzer_results": [{ "start": 5, "end": 10 }]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "text": "mail <EMAIL>",
                "items": [{ "entity_type": "EMAIL_ADDRESS" }]
            })))
            .expect(1)
            .mount(&server)
            .await;
        let g = build(&server.uri(), &server.uri(), false);
        let texts = ["é", "", "mail a@b.c", "x"].map(str::to_owned);
        let out = g.moderate_joined(&texts, false).await;
        assert_eq!(out.masked.unwrap(), ["é", "", "mail <EMAIL>", "x"]);
        assert_eq!(out.counts, [("EMAIL_ADDRESS".to_owned(), 1)].into());
    }

    #[tokio::test]
    async fn segment_path_masks_via_anonymizer() {
        let analyzer = MockServer::builder().start().await;
        let anonymizer = MockServer::builder().start().await;
        // Slot 0 is clean, slot 1 carries the email.
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .and(body_partial_json(json!({ "text": "no pii here" })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&analyzer)
            .await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .and(body_partial_json(json!({ "text": "mail a@b.c" })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "entity_type": "EMAIL_ADDRESS", "start": 5, "end": 10, "score": 0.85 }
            ])))
            .mount(&analyzer)
            .await;
        Mock::given(method("POST"))
            .and(path("/anonymize"))
            .and(body_partial_json(json!({
                "text": "mail a@b.c",
                "anonymizers": { "DEFAULT": { "type": "replace" } }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "text": "mail <EMAIL_ADDRESS>",
                "items": [
                    { "operator": "replace", "entity_type": "EMAIL_ADDRESS",
                      "start": 5, "end": 20, "text": "<EMAIL_ADDRESS>" }
                ]
            })))
            .expect(1)
            .mount(&anonymizer)
            .await;

        let g = build(&analyzer.uri(), &anonymizer.uri(), false);
        let texts = vec!["no pii here".to_owned(), "mail a@b.c".to_owned()];
        let out = g.moderate_input_segments(&texts).await;
        assert_eq!(out.verdict, GuardrailVerdict::Allow);
        let masked = out.masked.expect("mask write-back expected");
        assert_eq!(masked[0], "no pii here");
        assert_eq!(masked[1], "mail <EMAIL_ADDRESS>");
        assert_eq!(out.counts.get("EMAIL_ADDRESS"), Some(&1));
    }

    /// A text the anonymizer leaves empty still says something was there.
    #[tokio::test]
    async fn a_text_masked_away_whole_is_not_left_empty() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "entity_type": "EMAIL_ADDRESS", "start": 0, "end": 5, "score": 0.85 }
            ])))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/anonymize"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "text": "",
                "items": [{ "operator": "redact", "entity_type": "EMAIL_ADDRESS" }]
            })))
            .mount(&server)
            .await;
        let g = build(&server.uri(), &server.uri(), false);
        let texts = ["a@b.c".to_owned()];
        let marks = [SegmentMark {
            role: crate::SegmentRole::Rewritable,
            in_latest_turn: true,
            signed: false,
            message: crate::MessageRef::default(),
        }];
        for out in [
            g.moderate_input_segments(&texts).await,
            g.moderate_joined_segments(&texts, &marks, true, None).await,
        ] {
            assert_eq!(out.masked.unwrap(), ["[REDACTED]"]);
            assert_eq!(out.counts.get("EMAIL_ADDRESS"), Some(&1));
        }
    }

    #[tokio::test]
    async fn segment_path_block_entity_short_circuits() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "entity_type": "US_SSN", "start": 0, "end": 11, "score": 0.95 }
            ])))
            .mount(&server)
            .await;
        let g = build(&server.uri(), &server.uri(), false);
        let out = g.moderate_input_segments(&["123-45-6789".to_owned()]).await;
        assert!(out.verdict.is_block(), "got {:?}", out.verdict);
        assert!(out.masked.is_none());
    }

    /// Slots are checked side by side, never more than the bound at a time,
    /// and masks land on their own slot whichever answer comes first.
    #[tokio::test]
    async fn slots_are_checked_concurrently_within_the_bound() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        // (open now, most open at once)
        let open = Arc::new(std::sync::Mutex::new((0usize, 0usize)));
        let seen = open.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let open = open.clone();
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let (path, body) = loop {
                        let mut buf = [0u8; 4096];
                        let n = socket.read(&mut buf).await.unwrap();
                        raw.extend_from_slice(&buf[..n]);
                        let text = String::from_utf8_lossy(&raw).into_owned();
                        if let Some((head, body)) = text.split_once("\r\n\r\n") {
                            if let Ok(body) = serde_json::from_str::<serde_json::Value>(body) {
                                break (head.contains("/analyze"), body);
                            }
                        }
                    };
                    {
                        let mut o = open.lock().unwrap();
                        o.0 += 1;
                        o.1 = o.1.max(o.0);
                    }
                    let text = body["text"].as_str().unwrap().to_owned();
                    // Later slots answer sooner.
                    let slot: u64 = text.parse().unwrap();
                    tokio::time::sleep(Duration::from_millis(60 - slot)).await;
                    let answer = if path {
                        json!([{ "entity_type": "EMAIL_ADDRESS", "start": 0, "end": 1, "score": 0.9 }])
                    } else {
                        json!({ "text": format!("<{text}>"), "items": [{ "entity_type": "EMAIL_ADDRESS" }] })
                    }
                    .to_string();
                    open.lock().unwrap().0 -= 1;
                    let _ = socket
                        .write_all(
                            format!(
                                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                                 content-length: {}\r\nconnection: close\r\n\r\n{answer}",
                                answer.len()
                            )
                            .as_bytes(),
                        )
                        .await;
                });
            }
        });
        let g = build(&url, &url, false);
        let texts: Vec<String> = (0..30).map(|i| i.to_string()).collect();
        let out = g.moderate_input_segments(&texts).await;
        let want: Vec<String> = (0..30).map(|i| format!("<{i}>")).collect();
        assert_eq!(out.masked, Some(want), "{:?}", out.verdict);
        assert_eq!(out.counts.get("EMAIL_ADDRESS"), Some(&30));
        assert_eq!(seen.lock().unwrap().1, MAX_CONCURRENT_CALLS);
    }

    /// Under `fail_open: false` the first slot decides even when a later one
    /// answers sooner. Under `fail_open: true` a failed slot goes unchecked
    /// and a block found elsewhere stands.
    #[tokio::test]
    async fn a_failed_slot_decides_only_when_failing_closed() {
        let server = MockServer::builder().start().await;
        let analyze = |text: &str| {
            Mock::given(method("POST"))
                .and(path("/analyze"))
                .and(body_partial_json(json!({ "text": text })))
        };
        let ssn = json!([{ "entity_type": "US_SSN", "start": 0, "end": 1, "score": 0.9 }]);
        let slow = Duration::from_millis(100);
        analyze("fails")
            .respond_with(ResponseTemplate::new(500).set_delay(slow))
            .mount(&server)
            .await;
        analyze("blocks")
            .respond_with(ResponseTemplate::new(200).set_body_json(&ssn))
            .mount(&server)
            .await;
        let unavailable = |verdict: GuardrailVerdict| match verdict {
            GuardrailVerdict::Block { unavailable, .. } => unavailable,
            other => panic!("expected Block, got {other:?}"),
        };
        for (fail_open, texts, expected) in [
            (false, ["fails", "blocks"], Some("presidio_5xx".to_owned())),
            (false, ["blocks", "fails"], None),
            (true, ["fails", "blocks"], None),
            (true, ["blocks", "fails"], None),
        ] {
            let g = build(&server.uri(), &server.uri(), fail_open);
            let out = g.moderate_input_segments(&texts.map(str::to_owned)).await;
            assert_eq!(unavailable(out.verdict), expected, "{fail_open} {texts:?}");
        }
    }

    /// `fail_open: true`: neither a text the analyzer fails on nor one the
    /// anonymizer fails on takes the masks of the others with it.
    #[tokio::test]
    async fn failing_open_on_one_text_keeps_the_masks_of_the_others() {
        let server = MockServer::builder().start().await;
        let email = json!([{ "entity_type": "EMAIL_ADDRESS", "start": 0, "end": 5, "score": 0.9 }]);
        let on = |at: &str, text: &str, answer: ResponseTemplate| {
            Mock::given(method("POST"))
                .and(path(at))
                .and(body_partial_json(json!({ "text": text })))
                .respond_with(answer)
                .mount(&server)
        };
        let found = || ResponseTemplate::new(200).set_body_json(&email);
        on("/analyze", "too long", ResponseTemplate::new(413)).await;
        on("/analyze", "a@b.c", found()).await;
        on("/analyze", "d@e.f", found()).await;
        on(
            "/anonymize",
            "a@b.c",
            ResponseTemplate::new(200).set_body_json(json!({
                "text": "<EMAIL_ADDRESS>",
                "items": [{ "entity_type": "EMAIL_ADDRESS" }]
            })),
        )
        .await;
        on("/anonymize", "d@e.f", ResponseTemplate::new(500)).await;

        let g = build(&server.uri(), &server.uri(), true);
        let run = |texts: Vec<&str>| {
            let texts: Vec<String> = texts.into_iter().map(str::to_owned).collect();
            let g = &g;
            async move { g.moderate_input_segments(&texts).await }
        };
        let masked = |slots: &[&str]| Some(slots.iter().map(|s| s.to_string()).collect());

        let out = run(vec!["too long", "a@b.c"]).await;
        assert_eq!(out.verdict.bypass_reason(), Some("presidio_too_large"));
        assert_eq!(out.masked, masked(&["too long", "<EMAIL_ADDRESS>"]));
        assert_eq!(out.counts, BTreeMap::from([("EMAIL_ADDRESS".into(), 1)]));

        let out = run(vec!["d@e.f", "a@b.c"]).await;
        assert_eq!(out.verdict.bypass_reason(), Some("presidio_5xx"));
        assert_eq!(out.masked, masked(&["d@e.f", "<EMAIL_ADDRESS>"]));
    }

    /// Texts that are too large only when joined are analyzed one by one.
    #[tokio::test]
    async fn joined_texts_too_large_together_are_analyzed_apart() {
        let server = MockServer::builder().start().await;
        let analyze = |text: &str, answer: ResponseTemplate| {
            Mock::given(method("POST"))
                .and(path("/analyze"))
                .and(body_partial_json(json!({ "text": text })))
                .respond_with(answer)
                .mount(&server)
        };
        let joined = Joined::of(&["clean".to_owned(), "123-45-6789".to_owned()]).text;
        analyze(&joined, ResponseTemplate::new(413)).await;
        analyze("clean", ResponseTemplate::new(200).set_body_json(json!([]))).await;
        analyze(
            "123-45-6789",
            ResponseTemplate::new(200).set_body_json(json!([
                { "entity_type": "US_SSN", "start": 0, "end": 11, "score": 0.9 }
            ])),
        )
        .await;
        let g = build(&server.uri(), &server.uri(), true);
        let texts = ["clean", "123-45-6789"].map(str::to_owned);
        let out = g.moderate_joined_segments(&texts, &[], true, None).await;
        assert!(
            matches!(
                out.verdict,
                GuardrailVerdict::Block {
                    unavailable: None,
                    ..
                }
            ),
            "{:?}",
            out.verdict
        );
    }

    /// A service that stops answering costs a request one timeout.
    #[tokio::test]
    async fn a_timeout_ends_the_calls_not_yet_made() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(30)))
            .mount(&server)
            .await;
        let mut g = build(&server.uri(), &server.uri(), true);
        g.timeout = Duration::from_millis(100);
        let texts: Vec<String> = (0..40).map(|i| format!("text {i}")).collect();
        let out = g.moderate_input_segments(&texts).await;
        assert_eq!(out.verdict.bypass_reason(), Some("presidio_timeout"));
        let calls = server.received_requests().await.unwrap().len();
        assert!(calls <= MAX_CONCURRENT_CALLS, "{calls} calls");
    }

    /// The analyzer matches names exactly: a name that is not uppercase is
    /// asked for in both spellings, and its action applies to either.
    #[tokio::test]
    async fn custom_entity_names_keep_their_case() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .and(body_partial_json(json!({
                "entities": ["Employee_id", "EMPLOYEE_ID", "US_SSN"]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "entity_type": "Employee_id", "start": 0, "end": 1, "score": 0.9 }
            ])))
            .mount(&server)
            .await;
        let mut c = cfg(&server.uri(), &server.uri());
        c.entities[0].entity_type = "Employee_id".to_owned();
        let g = PresidioGuardrail::new(
            "custom-entity",
            &c,
            GuardrailHookPoint::Both,
            false,
            PiiAction::Mask,
            BTreeMap::from([("EMPLOYEE_ID".to_owned(), PiiAction::Block)]),
            operator_config("replace", None).unwrap(),
        )
        .unwrap();
        let verdict = g.check_input(&req("E-1")).await;
        assert!(
            matches!(
                &verdict,
                GuardrailVerdict::Block {
                    unavailable: None,
                    ..
                }
            ),
            "{verdict:?}"
        );
    }

    #[tokio::test]
    async fn anonymizer_failure_does_not_release_unmasked_content() {
        let analyzer = MockServer::builder().start().await;
        let anonymizer = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "entity_type": "EMAIL_ADDRESS", "start": 0, "end": 5, "score": 0.9 }
            ])))
            .mount(&analyzer)
            .await;
        Mock::given(method("POST"))
            .and(path("/anonymize"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&anonymizer)
            .await;
        // fail_open=false: the failure blocks.
        let g = build(&analyzer.uri(), &anonymizer.uri(), false);
        let out = g.moderate_input_segments(&["a@b.c".to_owned()]).await;
        assert!(out.verdict.is_block(), "got {:?}", out.verdict);
        assert!(out.masked.is_none());
    }

    #[tokio::test]
    async fn empty_text_skips_analyzer() {
        // No /analyze mock mounted — a call would 404 → ConfigError → Block,
        // so Allow proves empty slots never reach the analyzer.
        let server = MockServer::builder().start().await;
        let g = build(&server.uri(), &server.uri(), false);
        let out = g
            .moderate_input_segments(&[String::new(), "   ".to_owned()])
            .await;
        assert_eq!(out, SegmentsOutcome::allow());
    }

    #[tokio::test]
    async fn five_xx_fail_open_bypasses_fail_closed_blocks() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;
        let open = build(&server.uri(), &server.uri(), true);
        assert_eq!(
            open.check_input(&req("x")).await,
            GuardrailVerdict::Bypass {
                reason: "presidio_5xx".into()
            }
        );
        let closed = build(&server.uri(), &server.uri(), false);
        assert!(closed.check_input(&req("x")).await.is_block());
    }

    #[tokio::test]
    async fn config_error_4xx_tagged_separately() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/analyze"))
            .respond_with(ResponseTemplate::new(400))
            .mount(&server)
            .await;
        let g = build(&server.uri(), &server.uri(), true);
        assert_eq!(
            g.check_input(&req("x")).await,
            GuardrailVerdict::Bypass {
                reason: "presidio_config_error".into()
            }
        );
    }

    #[test]
    fn operator_configs() {
        assert_eq!(
            operator_config("replace", None).unwrap(),
            json!({ "type": "replace" })
        );
        assert_eq!(
            operator_config("hash", None).unwrap(),
            json!({ "type": "hash", "hash_type": "sha256" })
        );
        assert!(operator_config("rot13", None).is_none());
    }

    #[tokio::test]
    async fn input_only_hook_skips_output() {
        let server = MockServer::builder().start().await;
        let c = cfg(&server.uri(), &server.uri());
        let g = PresidioGuardrail::new(
            "t",
            &c,
            GuardrailHookPoint::Input,
            false,
            PiiAction::Mask,
            BTreeMap::new(),
            operator_config("replace", None).unwrap(),
        )
        .unwrap();
        assert!(!g.runs_on_output());
        let out = g.moderate_output_segments(&["x".to_owned()]).await;
        assert_eq!(out, SegmentsOutcome::allow());
    }

    /// A refused connection is logged with its cause, not just `IoError`
    /// (AISIX-Cloud#1786).
    #[tokio::test]
    async fn refused_connection_logs_the_underlying_error() {
        use crate::call_error::testing::*;
        let endpoint = refused_endpoint();
        let logged = capture_logs(|| async {
            let g = build(&endpoint, &endpoint, true);
            assert!(g.check_input(&req(PROMPT_MARKER)).await.is_bypass());
        })
        .await;
        assert_refusal_logged(&logged, "presidio call failed", &[]);
    }

    /// A response that does not decode is logged with where it failed, and
    /// none of the text it quoted.
    #[tokio::test]
    async fn undecodable_response_logs_the_underlying_error() {
        use crate::call_error::testing::*;
        let server = undecodable_server("DECODE-REQ-1").await;
        let uri = server.uri();
        let logged = capture_logs(|| async {
            let g = build(&uri, &uri, true);
            assert!(g.check_input(&req(PROMPT_MARKER)).await.is_bypass());
        })
        .await;
        assert_decode_logged(&logged, "presidio call failed", "ServerError");
    }

    /// A 5xx is logged with its status (AISIX-Cloud#1786).
    #[tokio::test]
    async fn server_error_logs_the_status() {
        use crate::call_error::testing::*;
        let server = status_server(503).await;
        let uri = server.uri();
        let logged = capture_logs(|| async {
            let g = build(&uri, &uri, true);
            assert!(g.check_input(&req(PROMPT_MARKER)).await.is_bypass());
        })
        .await;
        assert_status_logged(&logged, "presidio call failed", 503);
    }

    /// `timeout_ms` covers the response body, not just its headers: a body
    /// that stalls ends the call as a timeout instead of hanging it.
    #[tokio::test]
    async fn stalled_body_times_out() {
        use crate::call_error::testing::*;
        let uri = stalled_body_server(200).await;
        let logged = capture_logs(|| async {
            let mut g = build(&uri, &uri, true);
            g.timeout = Duration::from_millis(200);
            let verdict =
                tokio::time::timeout(Duration::from_secs(5), g.check_input(&req(PROMPT_MARKER)))
                    .await
                    .expect("the guardrail call must end at its own timeout");
            assert!(verdict.is_bypass());
        })
        .await;
        assert_stall_logged(&logged, "presidio call failed", 200);
    }

    /// A mask of a text that is forwarded as it was is not counted.
    #[tokio::test]
    async fn a_mask_that_is_not_applied_is_not_counted() {
        let server = MockServer::builder().start().await;
        let answer = |at: &str, body: serde_json::Value| {
            Mock::given(method("POST"))
                .and(path(at))
                .respond_with(ResponseTemplate::new(200).set_body_json(body))
        };
        let found =
            json!([{ "entity_type": "EMAIL_ADDRESS", "start": 5, "end": 10, "score": 0.9 }]);
        answer("/analyze", found).mount(&server).await;
        let anonymized = json!({ "text": "[X]", "items": [{ "entity_type": "EMAIL_ADDRESS" }] });
        answer("/anonymize", anonymized).mount(&server).await;
        let g = build(&server.uri(), &server.uri(), false);
        let (texts, marks) = crate::one_writable_of_three();
        for input in [true, false] {
            let out = g
                .moderate_marked_segments(&texts, &marks, input, None)
                .await;
            let masked = out.masked.expect("masked");
            assert_eq!(masked, ["[X]", &texts[1], &texts[2]]);
            assert_eq!(out.counts, [("EMAIL_ADDRESS".to_owned(), 1)].into());
        }
    }
}
