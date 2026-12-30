//! kind=openai_moderation guardrail dispatcher (#52) — calls the OpenAI
//! Moderation API and translates the result into a [`GuardrailVerdict`].
//! Detection-only: it blocks, never rewrites. Monitor-before-enforce comes
//! from the row's `enforcement_mode`.
//!
//! API reference:
//! POST `{endpoint}/moderations`, `Authorization: Bearer <key>`
//! Source: <https://platform.openai.com/docs/guides/moderation>
//!
//! Wire shape:
//! ```json
//! // Request
//! { "model": "omni-moderation-latest", "input": "..." }
//! // Response
//! { "results": [{ "flagged": bool,
//!                 "categories": { "violence": true, ... },
//!                 "category_scores": { "violence": 0.97, ... } }] }
//! ```
//!
//! Decision rule: with `category_thresholds` empty (the default), the
//! API's `flagged` boolean decides — the LiteLLM `openai_moderation`
//! baseline behavior. With thresholds configured, ONLY the listed
//! categories are enforced: a category blocks when its score reaches its
//! threshold, and the API's own `flagged` is ignored (LiteLLM has no
//! equivalent knob).
//!
//! The control plane delivers the `api_key` to the gateway decrypted, so
//! this module only handles plaintext keys. The key is never
//! logged; block reasons carry category NAMES only, never matched content
//! (#153).
//!
//! Behavior matrix (failure modes). The effective `fail_open` is the outer
//! `Guardrail::fail_open` on the INPUT hook and the independent
//! `OpenaiModerationConfig::output_fail_open` (default fail-closed) on the
//! OUTPUT hook:
//!
//! | API response                    | `fail_open` | Verdict                                     |
//! |---------------------------------|-------------|---------------------------------------------|
//! | not flagged / under thresholds  | n/a         | Allow                                       |
//! | flagged / over a threshold      | n/a         | Block { reason }                            |
//! | timeout                         | true        | Bypass { "openai_moderation_timeout" }      |
//! | 429 Throttling                  | true        | Bypass { "openai_moderation_throttled" }    |
//! | 5xx / IO error                  | true        | Bypass { "openai_moderation_5xx" }          |
//! | no `flagged` and no thresholds  | true        | Bypass { "openai_moderation_5xx" }          |
//! | 413, or size wording in the body | true       | Bypass { "openai_moderation_too_large" }    |
//! | 4xx (non-429), 429 out of quota | true        | Bypass { "openai_moderation_config_error" } |
//! | any failure                     | false       | Block { "openai moderation unavailable …" } |

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use aisix_core::models::{GuardrailHookPoint, OpenaiModerationConfig};
use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::call_error::{CallClock, CallFailure};
use crate::{Guardrail, GuardrailVerdict};

/// Default OpenAI API base (the config's `endpoint` overrides it).
const DEFAULT_ENDPOINT: &str = "https://api.openai.com/v1";

/// Path appended to the configured `endpoint`.
const MODERATIONS_PATH: &str = "/moderations";

/// One OpenAI Moderation row, materialised into a request-time dispatcher.
/// Built once per snapshot from [`OpenaiModerationConfig`] + the outer
/// `Guardrail` fields.
pub struct OpenaiModerationGuardrail {
    /// Operator-facing row name. Kept for log labels; the trait's static
    /// `name()` returns "openai_moderation" so metric cardinality stays
    /// bounded.
    row_name: String,
    /// Endpoint with trailing slash stripped.
    endpoint: String,
    /// Plaintext Bearer key, delivered to the gateway decrypted.
    api_key: String,
    model: String,
    category_thresholds: BTreeMap<String, f64>,
    hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (the outer `Guardrail::fail_open`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook (default fail-closed).
    output_fail_open: bool,
    timeout: Duration,
    client: Arc<reqwest::Client>,
}

impl OpenaiModerationGuardrail {
    /// Build the dispatcher from a parsed [`OpenaiModerationConfig`].
    /// Caller owns `row_name`, `hook_point`, and `fail_open` (they live on
    /// the outer `Guardrail` struct, not on the kind config).
    pub fn new(
        row_name: impl Into<String>,
        cfg: &OpenaiModerationConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
    ) -> Result<Self, reqwest::Error> {
        // Same connection-layer settings as every provider call: a bound
        // connect phase, TCP keepalive on, and pooled connections expired
        // before a hop in front of the guardrail service reaps them.
        let client = crate::http_client()?;
        Ok(Self {
            row_name: row_name.into(),
            endpoint: cfg
                .endpoint
                .as_deref()
                .unwrap_or(DEFAULT_ENDPOINT)
                .trim_end_matches('/')
                .to_owned(),
            api_key: cfg.api_key.clone(),
            model: cfg.model.clone(),
            category_thresholds: cfg.category_thresholds.clone(),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            timeout: Duration::from_millis(cfg.timeout_ms as u64),
            client: Arc::new(client),
        })
    }

    fn hook_enabled(&self, hook: GuardrailHookPoint) -> bool {
        self.hook_point == GuardrailHookPoint::Both || self.hook_point == hook
    }

    /// Check `text` against the Moderation API and map the result to a
    /// verdict per the decision rule in the module docs.
    async fn moderate(&self, text: &str, fail_open: bool) -> GuardrailVerdict {
        match self.call_api(text).await {
            Ok(resp) => self.evaluate(&resp),
            Err(failure) => self.handle_failure(failure, fail_open),
        }
    }

    async fn call_api(
        &self,
        input: &str,
    ) -> Result<ModerationResponse, CallFailure<ModerationFailure>> {
        let url = format!("{}{}", self.endpoint, MODERATIONS_PATH);
        let body = ModerationRequest {
            model: &self.model,
            input,
        };

        let mut clock = CallClock::start(self.timeout);
        let future = crate::request_client(&self.client)
            .post(&url)
            .bearer_auth(&self.api_key)
            .json(&body)
            .send();

        let resp = match clock.within(future).await {
            Err(_elapsed) => return Err(clock.fail(ModerationFailure::Timeout)),
            Ok(Err(e)) => return Err(clock.fail_with(ModerationFailure::IoError, &e)),
            Ok(Ok(r)) => r,
        };
        clock.responded(resp.status());

        let status = resp.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            // Also how a spent balance or a text over the per-minute token
            // budget is refused, which waiting does not cure: only the body
            // tells them apart.
            let response_body = clock
                .within(crate::read_error_body_capped(resp, &self.row_name))
                .await
                .unwrap_or_default();
            if response_body.contains("insufficient_quota") {
                tracing::error!(
                    guardrail_name = %self.row_name,
                    http_status = status.as_u16(),
                    response_body = %response_body,
                    "openai moderation refused the call because the account is out of quota",
                );
                return Err(clock.fail(ModerationFailure::ConfigError));
            }
            let mut failure =
                clock.fail(if crate::too_large::body_says_too_large(&response_body) {
                    ModerationFailure::TooLarge
                } else {
                    ModerationFailure::Throttled
                });
            failure.error = (!response_body.is_empty()).then_some(response_body);
            return Err(failure);
        }
        if status == reqwest::StatusCode::PAYLOAD_TOO_LARGE {
            return Err(clock.fail(ModerationFailure::TooLarge));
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
                return Err(clock.fail(ModerationFailure::Timeout));
            };
            if crate::too_large::body_says_too_large(&response_body) {
                tracing::error!(
                    guardrail_name = %self.row_name,
                    http_status = status.as_u16(),
                    response_body = %response_body,
                    "openai_moderation refused the payload for its size",
                );
                return Err(clock.fail(ModerationFailure::TooLarge));
            }
            return Err(clock.fail(ModerationFailure::ServerError));
        }
        if !status.is_success() {
            // 4xx other than 429 — almost always a misconfiguration
            // (bad api_key / endpoint / model). Error level: with
            // fail_open=true this silently bypasses the guardrail on every
            // request until the operator notices.
            let Ok(response_body) = clock
                .within(crate::read_error_body_capped(resp, &self.row_name))
                .await
            else {
                return Err(clock.fail(ModerationFailure::Timeout));
            };
            tracing::error!(
                guardrail_name = %self.row_name,
                http_status = status.as_u16(),
                response_body = %response_body,
                "openai moderation returned 4xx — check endpoint, api_key, and model configuration",
            );
            if crate::too_large::body_says_too_large(&response_body) {
                return Err(clock.fail(ModerationFailure::TooLarge));
            }
            return Err(clock.fail(ModerationFailure::ConfigError));
        }

        let resp: ModerationResponse = match clock.within(resp.json()).await {
            Ok(r) => r.map_err(|e| clock.fail_with(ModerationFailure::ServerError, &e))?,
            Err(_) => return Err(clock.fail(ModerationFailure::Timeout)),
        };
        // A result that says neither yes nor no is no result, unless the
        // rule reads the scores instead.
        let undecided = resp.results.first().is_some_and(|r| r.flagged.is_none());
        if undecided && self.category_thresholds.is_empty() {
            return Err(clock.fail(ModerationFailure::ServerError));
        }
        Ok(resp)
    }

    fn evaluate(&self, resp: &ModerationResponse) -> GuardrailVerdict {
        let Some(result) = resp.results.first() else {
            return GuardrailVerdict::Allow;
        };

        if self.category_thresholds.is_empty() {
            // LiteLLM-baseline behavior: the API's own flagged boolean.
            if result.flagged != Some(true) {
                return GuardrailVerdict::Allow;
            }
            let violated: Vec<&str> = result
                .categories
                .iter()
                .filter(|(_, &v)| v)
                .map(|(k, _)| k.as_str())
                .collect();
            return GuardrailVerdict::block(format!(
                "openai moderation flagged content ({}) (row: {})",
                violated.join(", "),
                self.row_name
            ));
        }

        // Threshold mode: only the configured categories are enforced.
        let over: Vec<String> = self
            .category_thresholds
            .iter()
            .filter_map(|(category, &threshold)| {
                let score = result.category_scores.get(category).copied()?;
                (score >= threshold).then(|| format!("{category}={score:.3}"))
            })
            .collect();
        if over.is_empty() {
            GuardrailVerdict::Allow
        } else {
            GuardrailVerdict::block(format!(
                "openai moderation category threshold exceeded ({}) (row: {})",
                over.join(", "),
                self.row_name
            ))
        }
    }

    fn handle_failure(
        &self,
        failure: CallFailure<ModerationFailure>,
        fail_open: bool,
    ) -> GuardrailVerdict {
        let tag = failure.failure.bypass_tag();
        // ConfigError is already logged at error level in call_api().
        if !matches!(failure.failure, ModerationFailure::ConfigError) {
            tracing::warn!(
                guardrail_name = %self.row_name,
                failure = ?failure.failure,
                http_status = failure.http_status,
                fail_open = fail_open,
                error = failure.error.as_deref(),
                error_kind = failure.error_kind.map(tracing::field::display),
                elapsed_ms = failure.elapsed_ms,
                "openai moderation call failed",
            );
        }
        if fail_open {
            GuardrailVerdict::Bypass { reason: tag.into() }
        } else {
            GuardrailVerdict::block_unavailable(
                format!("openai moderation unavailable ({tag})"),
                tag,
            )
        }
    }
}

/// Failure cause buckets. `bypass_tag()` maps to the strings stored in
/// `usage_events.guardrail_bypassed_reason` — changing them is a breaking
/// change for operators who filter on these values.
#[derive(Debug)]
enum ModerationFailure {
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

impl ModerationFailure {
    fn bypass_tag(&self) -> &'static str {
        match self {
            Self::Timeout => "openai_moderation_timeout",
            Self::Throttled => "openai_moderation_throttled",
            Self::IoError | Self::ServerError => "openai_moderation_5xx",
            Self::ConfigError => "openai_moderation_config_error",
            Self::TooLarge => "openai_moderation_too_large",
        }
    }
}

// --- serde shapes for the wire protocol ------------------------------------

#[derive(Serialize)]
struct ModerationRequest<'a> {
    model: &'a str,
    input: &'a str,
}

#[derive(Deserialize)]
struct ModerationResponse {
    #[serde(default)]
    results: Vec<ModerationResult>,
}

#[derive(Deserialize)]
struct ModerationResult {
    flagged: Option<bool>,
    #[serde(default)]
    categories: BTreeMap<String, bool>,
    #[serde(default)]
    category_scores: BTreeMap<String, f64>,
}

// --- Guardrail trait impl --------------------------------------------------

#[async_trait]
impl Guardrail for OpenaiModerationGuardrail {
    fn name(&self) -> &'static str {
        "openai_moderation"
    }

    /// Its streamed-output hold-back policy applies only when it inspects
    /// output (#466); moderation is normally input-only, so it must not
    /// buffer the response unless attached on the output hook.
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

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        if !self.hook_enabled(GuardrailHookPoint::Input) {
            return GuardrailVerdict::Allow;
        }
        let text = collect_input_text(req);
        if crate::chunk::is_blank(&text) {
            return GuardrailVerdict::Allow;
        }
        self.moderate(&text, self.fail_open).await
    }

    async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
        if !self.hook_enabled(GuardrailHookPoint::Output) {
            return GuardrailVerdict::Allow;
        }
        let text = resp.guardrail_output_text();
        if crate::chunk::is_blank(&text) {
            return GuardrailVerdict::Allow;
        }
        self.moderate(&text, self.output_fail_open).await
    }
}

/// Concatenate all message contents into one blob for input scanning
/// (LiteLLM joins texts with `\n` for its single-string moderation call).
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
    use aisix_gateway::{ChatFormat, ChatMessage};
    use serde_json::json;
    use wiremock::matchers::{bearer_token, body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn cfg(endpoint: &str) -> OpenaiModerationConfig {
        OpenaiModerationConfig {
            api_key: "sk-test-key".to_owned(),
            endpoint: Some(endpoint.to_owned()),
            model: "omni-moderation-latest".to_owned(),
            category_thresholds: BTreeMap::new(),
            timeout_ms: 5_000,
            output_fail_open: false,
        }
    }

    fn build(endpoint: &str, fail_open: bool) -> OpenaiModerationGuardrail {
        OpenaiModerationGuardrail::new(
            "wiremock-test",
            &cfg(endpoint),
            GuardrailHookPoint::Both,
            fail_open,
        )
        .unwrap()
    }

    fn req(msg: &str) -> ChatFormat {
        ChatFormat::new("m", vec![ChatMessage::user(msg)])
    }

    fn flagged_response() -> serde_json::Value {
        json!({
            "id": "modr-1",
            "model": "omni-moderation-latest",
            "results": [{
                "flagged": true,
                "categories": { "violence": true, "hate": false },
                "category_scores": { "violence": 0.97, "hate": 0.01 }
            }]
        })
    }

    fn clean_response() -> serde_json::Value {
        json!({
            "id": "modr-2",
            "model": "omni-moderation-latest",
            "results": [{
                "flagged": false,
                "categories": { "violence": false },
                "category_scores": { "violence": 0.12 }
            }]
        })
    }

    #[tokio::test]
    async fn clean_input_allows() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/moderations"))
            .and(bearer_token("sk-test-key"))
            .and(body_partial_json(
                json!({ "model": "omni-moderation-latest" }),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(clean_response()))
            .expect(1)
            .mount(&server)
            .await;
        let g = build(&server.uri(), false);
        assert_eq!(g.check_input(&req("hello")).await, GuardrailVerdict::Allow);
    }

    #[tokio::test]
    async fn flagged_blocks_with_category_names() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/moderations"))
            .respond_with(ResponseTemplate::new(200).set_body_json(flagged_response()))
            .mount(&server)
            .await;
        let g = build(&server.uri(), false);
        match g.check_input(&req("violent text")).await {
            GuardrailVerdict::Block { reason, .. } => {
                assert!(reason.contains("violence"), "reason: {reason}");
                assert!(
                    !reason.contains("hate"),
                    "unflagged category leaked: {reason}"
                );
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn threshold_mode_overrides_flagged_boolean() {
        // score 0.4: flagged=false from the API, but the operator set a
        // 0.3 threshold — threshold mode blocks anyway.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/moderations"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [{
                    "flagged": false,
                    "categories": { "violence": false },
                    "category_scores": { "violence": 0.4, "hate": 0.9 }
                }]
            })))
            .mount(&server)
            .await;
        let mut c = cfg(&server.uri());
        c.category_thresholds.insert("violence".into(), 0.3);
        let g = OpenaiModerationGuardrail::new("t", &c, GuardrailHookPoint::Both, false).unwrap();
        match g.check_input(&req("x")).await {
            GuardrailVerdict::Block { reason, .. } => {
                assert!(reason.contains("violence=0.400"), "reason: {reason}");
                // hate scored 0.9 but is NOT configured — not enforced.
                assert!(
                    !reason.contains("hate"),
                    "unconfigured category enforced: {reason}"
                );
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn threshold_mode_under_threshold_allows_even_when_flagged() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/moderations"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [{
                    "flagged": true,
                    "categories": { "violence": true },
                    "category_scores": { "violence": 0.4 }
                }]
            })))
            .mount(&server)
            .await;
        let mut c = cfg(&server.uri());
        c.category_thresholds.insert("violence".into(), 0.8);
        let g = OpenaiModerationGuardrail::new("t", &c, GuardrailHookPoint::Both, false).unwrap();
        assert_eq!(g.check_input(&req("x")).await, GuardrailVerdict::Allow);
    }

    #[tokio::test]
    async fn five_xx_fail_open_bypasses_fail_closed_blocks() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/moderations"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;
        let open = build(&server.uri(), true);
        assert_eq!(
            open.check_input(&req("x")).await,
            GuardrailVerdict::Bypass {
                reason: "openai_moderation_5xx".into()
            }
        );
        let closed = build(&server.uri(), false);
        assert!(closed.check_input(&req("x")).await.is_block());
    }

    /// A result without `flagged` decides nothing: it is a failed check,
    /// unless thresholds read the scores. No result at all stays clean.
    #[tokio::test]
    async fn a_result_without_flagged_is_a_failed_check() {
        let server = MockServer::builder().start().await;
        let answers = |body: serde_json::Value| {
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200).set_body_json(body))
                .up_to_n_times(3)
        };
        answers(json!({ "results": [{ "category_scores": { "violence": 0.4 } }] }))
            .mount(&server)
            .await;
        answers(json!({ "results": [] })).mount(&server).await;
        let closed = build(&server.uri(), false);
        assert!(closed.check_input(&req("x")).await.is_block());
        let open = build(&server.uri(), true);
        assert!(open.check_input(&req("x")).await.is_bypass());
        let mut c = cfg(&server.uri());
        c.category_thresholds.insert("violence".into(), 0.8);
        let scored =
            OpenaiModerationGuardrail::new("t", &c, GuardrailHookPoint::Both, false).unwrap();
        assert_eq!(scored.check_input(&req("x")).await, GuardrailVerdict::Allow);
        assert_eq!(closed.check_input(&req("x")).await, GuardrailVerdict::Allow);
    }

    #[tokio::test]
    async fn config_error_4xx_tagged_separately() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/moderations"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&server)
            .await;
        let g = build(&server.uri(), true);
        assert_eq!(
            g.check_input(&req("x")).await,
            GuardrailVerdict::Bypass {
                reason: "openai_moderation_config_error".into()
            }
        );
    }

    #[tokio::test]
    async fn output_hook_uses_its_own_fail_policy() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/moderations"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        // fail_open=true on input, output_fail_open=false (default) — an
        // outage must still block the OUTPUT hook.
        let g = build(&server.uri(), true);
        let resp = aisix_gateway::ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "r".into(),
            model: "m".into(),
            message: ChatMessage::assistant("model output"),
            finish_reason: aisix_gateway::FinishReason::Stop,
            usage: aisix_gateway::UsageStats::new(0, 0),
            service_tier: None,
        };
        assert!(g.check_output(&resp).await.is_block());
    }

    #[tokio::test]
    async fn input_only_hook_skips_output() {
        let server = MockServer::builder().start().await;
        let g = OpenaiModerationGuardrail::new(
            "t",
            &cfg(&server.uri()),
            GuardrailHookPoint::Input,
            false,
        )
        .unwrap();
        assert!(!g.runs_on_output());
    }

    /// A refused connection is logged with its cause, not just `IoError`
    /// (AISIX-Cloud#1786).
    #[tokio::test]
    async fn refused_connection_logs_the_underlying_error() {
        use crate::call_error::testing::*;
        let endpoint = refused_endpoint();
        let logged = capture_logs(|| async {
            let g = build(&endpoint, true);
            assert!(g.check_input(&req(PROMPT_MARKER)).await.is_bypass());
        })
        .await;
        assert_refusal_logged(&logged, "openai moderation call failed", &["sk-test-key"]);
    }

    /// A response that does not decode is logged with where it failed, and
    /// none of the text it quoted.
    #[tokio::test]
    async fn undecodable_response_logs_the_underlying_error() {
        use crate::call_error::testing::*;
        let server = undecodable_server("DECODE-REQ-1").await;
        let uri = server.uri();
        let logged = capture_logs(|| async {
            let g = build(&uri, true);
            assert!(g.check_input(&req(PROMPT_MARKER)).await.is_bypass());
        })
        .await;
        assert_decode_logged(&logged, "openai moderation call failed", "ServerError");
    }

    /// A 5xx is logged with its status (AISIX-Cloud#1786).
    #[tokio::test]
    async fn server_error_logs_the_status() {
        use crate::call_error::testing::*;
        let server = status_server(503).await;
        let uri = server.uri();
        let logged = capture_logs(|| async {
            let g = build(&uri, true);
            assert!(g.check_input(&req(PROMPT_MARKER)).await.is_bypass());
        })
        .await;
        assert_status_logged(&logged, "openai moderation call failed", 503);
    }

    /// `timeout_ms` covers the response body, not just its headers: a body
    /// that stalls ends the call as a timeout instead of hanging it.
    #[tokio::test]
    async fn stalled_body_times_out() {
        use crate::call_error::testing::*;
        let uri = stalled_body_server(200).await;
        let logged = capture_logs(|| async {
            let mut g = build(&uri, true);
            g.timeout = Duration::from_millis(200);
            let verdict =
                tokio::time::timeout(Duration::from_secs(5), g.check_input(&req(PROMPT_MARKER)))
                    .await
                    .expect("the guardrail call must end at its own timeout");
            assert!(verdict.is_bypass());
        })
        .await;
        assert_stall_logged(&logged, "openai moderation call failed", 200);
    }

    /// A 429 is three things: a rate that passes, a balance that does not come
    /// back by waiting, and a text too big to ever fit.
    #[tokio::test]
    async fn a_429_is_told_apart_by_its_body() {
        for (body, want) in [
            (
                json!({ "error": { "code": "rate_limit_exceeded", "message": "Rate limit reached" } }),
                "openai_moderation_throttled",
            ),
            (
                json!({ "error": { "code": "insufficient_quota", "message": "You exceeded your current quota" } }),
                "openai_moderation_config_error",
            ),
            (
                json!({ "error": { "code": "rate_limit_exceeded", "message": "Request too large for m on tokens per min" } }),
                "openai_moderation_too_large",
            ),
        ] {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(429).set_body_json(body))
                .mount(&server)
                .await;
            let g = build(&server.uri(), true);
            assert_eq!(
                g.check_input(&req("x")).await,
                GuardrailVerdict::Bypass {
                    reason: want.into()
                },
            );
        }
    }
}
