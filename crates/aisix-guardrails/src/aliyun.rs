//! kind=aliyun_text_moderation guardrail dispatcher — calls Aliyun's
//! content-safety guardrail (`TextModerationPlus`) on chat input and/or
//! output and translates the returned `RiskLevel` into a
//! [`GuardrailVerdict`].
//!
//! Issue #603.
//!
//! API reference (action version 2022-03-02, RPC-style):
//! POST `https://green-cip.<region>.aliyuncs.com/`
//! Source: <https://help.aliyun.com/zh/document_detail/2671445.html>
//!
//! Wire shape:
//! ```text
//! // Request (form-urlencoded, RPC signature v1):
//! //   Action=TextModerationPlus&Version=2022-03-02&Service=llm_query_moderation
//! //   &ServiceParameters={"content":"...","sessionId":"..."}&Signature=...
//! // Response (HTTP 200):
//! { "Code": 200, "Data": { "RiskLevel": "high|medium|low|none",
//!   "Result": [ { "Label": "..." } ] }, "RequestId": "..." }
//! ```
//!
//! `Code` is typed inconsistently and the difference matters: on HTTP 200
//! it is an integer (`200`, or a business error such as `400` "service is
//! invalid"), but on an HTTP error it is a symbolic string
//! (`"InvalidAccessKeyId.NotFound"`). Only the HTTP-200 shape is
//! deserialized as [`AliyunResponse`]; the error shape is logged as a raw
//! capped body.
//!
//! Block decision: the returned `RiskLevel` rank (none<low<medium<high)
//! reaches the configured `risk_level_threshold`.
//!
//! Service codes: the INPUT hook uses `llm_query_moderation`, the OUTPUT
//! hook `llm_response_moderation`.
//!
//! There is no official Aliyun Rust SDK, so the RPC signature (v1,
//! HMAC-SHA1) is hand-rolled below. v1 is used over v3 because its
//! canonicalization is unambiguous for RPC-style products and is pinned
//! by a known-vector unit test.
//!
//! Streaming output is moderated incrementally via the windowed
//! [`StreamOutputPolicy`] in `aisix-proxy`'s `build_sse_stream`; each
//! window is sent with the stream's stable `provider_request_id` as the
//! Aliyun `sessionId` so Aliyun correlates the chunks of one response.

use std::sync::Arc;
use std::time::Duration;

use aisix_core::models::{AliyunTextModerationConfig, GuardrailHookPoint};
use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use base64::Engine as _;
use serde::Deserialize;

use crate::call_error::{CallClock, CallFailure};
use crate::chunk::chunk_text;
use crate::{Guardrail, GuardrailVerdict, StreamOutputPolicy};

const ACTION: &str = "TextModerationPlus";
const API_VERSION: &str = "2022-03-02";
const SERVICE_INPUT: &str = "llm_query_moderation";
const SERVICE_OUTPUT: &str = "llm_response_moderation";

/// Per-call content cap (chars). Aliyun caps `llm_query_moderation` at
/// 2 000 and `llm_response_moderation` at 5 000; 2 000 is the safe shared
/// bound and matches the default streaming window. It bounds one CALL,
/// not one request — longer text is split across calls, never clipped
/// (see `crate::chunk`).
const MAX_CONTENT_CHARS: usize = 2_000;

/// One Aliyun Text Moderation row, materialised into a request-time
/// dispatcher.
pub struct AliyunTextModerationGuardrail {
    row_name: String,
    /// Full endpoint base, no trailing slash (e.g.
    /// `https://green-cip.cn-shanghai.aliyuncs.com`).
    endpoint: String,
    region: String,
    access_key_id: String,
    access_key_secret: String,
    pub(crate) hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (from the outer `Guardrail`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook. Defaults `false` (fail-closed)
    /// so an Aliyun outage can't release unscanned model output.
    output_fail_open: bool,
    /// Minimum returned risk rank that blocks (none=0 … high=3).
    threshold_rank: u8,
    pub(crate) timeout: Duration,
    client: Arc<reqwest::Client>,

    // --- streaming-output controls (surfaced via stream_output_policy) ---
    stream_processing_mode: String,
    window_size: u32,
    window_overlap_size: u32,
    max_buffer_bytes: u64,
    on_buffer_exceeded: String,
}

impl AliyunTextModerationGuardrail {
    pub fn new(
        row_name: impl Into<String>,
        cfg: &AliyunTextModerationConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
    ) -> Result<Self, reqwest::Error> {
        // Same connection-layer settings as every provider call: a bound
        // connect phase, TCP keepalive on, and pooled connections expired
        // before a hop in front of the guardrail service reaps them.
        let client = crate::http_client()?;
        let endpoint = cfg
            .endpoint
            .clone()
            .unwrap_or_else(|| format!("https://green-cip.{}.aliyuncs.com", cfg.region));
        Ok(Self {
            row_name: row_name.into(),
            endpoint: endpoint.trim_end_matches('/').to_owned(),
            region: cfg.region.clone(),
            access_key_id: cfg.access_key_id.clone(),
            access_key_secret: cfg.access_key_secret.clone(),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            threshold_rank: risk_rank(&cfg.risk_level_threshold),
            timeout: Duration::from_millis(cfg.timeout_ms as u64),
            client: Arc::new(client),
            stream_processing_mode: cfg.stream_processing_mode.clone(),
            window_size: cfg.window_size,
            window_overlap_size: cfg.window_overlap_size,
            max_buffer_bytes: cfg.max_buffer_bytes,
            on_buffer_exceeded: cfg.on_buffer_exceeded.clone(),
        })
    }

    /// Moderate one piece of text with the given service code. `session_id`
    /// (when set) is forwarded as `ServiceParameters.sessionId` so Aliyun
    /// correlates the chunks of one streamed response.
    ///
    /// Aliyun caps content per call, so text over the cap is split and
    /// EVERY chunk is submitted — the first one that reaches the risk
    /// threshold blocks the request, and so does the first that fails when
    /// failing closed. Failing open, the chunks after a failed one are still
    /// checked, unless they would fail the same way. It is deliberately not
    /// truncated:
    /// the text is assembled oldest-message-first, so clipping to the cap
    /// dropped the newest turn — the one actually being screened — and
    /// released it under a clean verdict (AISIX-Cloud#1381).
    async fn moderate(
        &self,
        service: &str,
        text: &str,
        session_id: Option<&str>,
        fail_open: bool,
    ) -> GuardrailVerdict {
        let mut verdict = GuardrailVerdict::Allow;
        for content in chunk_text(text, MAX_CONTENT_CHARS) {
            if crate::chunk::is_blank(content) {
                continue;
            }
            let (chunk, repeats) = self
                .moderate_chunk(service, content, session_id, fail_open)
                .await;
            if chunk.is_block() {
                return chunk;
            }
            verdict = verdict.merged_with(chunk);
            if repeats {
                break;
            }
        }
        verdict
    }

    /// One provider call over one already-bounded chunk, and whether it
    /// failed in a way every other would ([`fails_alike`]).
    async fn moderate_chunk(
        &self,
        service: &str,
        content: &str,
        session_id: Option<&str>,
        fail_open: bool,
    ) -> (GuardrailVerdict, bool) {
        let (outcome, diag) = self.call(service, content, session_id).await;
        match outcome {
            Ok(level) => {
                let blocked = risk_rank(&level) >= self.threshold_rank;
                // The upstream diagnostics land here, once, with the
                // verdict known — rather than at each exit of `call()`,
                // which can't see it. A block is what an operator traces
                // back from a caller's 422, so it logs at info once the
                // level is raised to diagnose one; a clean pass would be
                // one line per request, so it stays at debug.
                if blocked {
                    tracing::info!(
                        guardrail_name = %self.row_name,
                        service,
                        aliyun_request_id = %diag.request_id,
                        aliyun_code = %diag.code,
                        aliyun_risk_level = %diag.risk_level,
                        aliyun_labels = %diag.labels_field(),
                        "aliyun text moderation blocked content",
                    );
                } else {
                    tracing::debug!(
                        guardrail_name = %self.row_name,
                        service,
                        aliyun_request_id = %diag.request_id,
                        aliyun_code = %diag.code,
                        aliyun_risk_level = %diag.risk_level,
                        aliyun_labels = %diag.labels_field(),
                        "aliyun text moderation passed content",
                    );
                }
                let verdict = if blocked {
                    GuardrailVerdict::block(format!(
                        "aliyun text moderation: risk level {} >= threshold (row: {})",
                        level, self.row_name
                    ))
                } else {
                    GuardrailVerdict::Allow
                };
                (verdict, false)
            }
            Err(failure) => {
                let repeats = fails_alike(&failure, &diag.code);
                (self.handle_failure(failure, &diag, fail_open), repeats)
            }
        }
    }

    /// Sign + POST one `TextModerationPlus` call; return the response
    /// `RiskLevel` (lowercased, `"none"` when absent) alongside whatever
    /// upstream diagnostics the call yielded.
    ///
    /// Diagnostics come back on BOTH arms on purpose: the failure arms are
    /// exactly the ones an operator needs `aliyun_request_id` for, and
    /// returning them rather than logging in place lets the one call site
    /// log once with the verdict attached (AISIX-Cloud#1060).
    async fn call(
        &self,
        service: &str,
        content: &str,
        session_id: Option<&str>,
    ) -> (
        Result<String, CallFailure<AliyunFailure>>,
        AliyunDiagnostics,
    ) {
        let mut svc_params = serde_json::Map::new();
        svc_params.insert(
            "content".into(),
            serde_json::Value::String(content.to_owned()),
        );
        if let Some(sid) = session_id {
            if !sid.is_empty() {
                svc_params.insert(
                    "sessionId".into(),
                    serde_json::Value::String(sid.to_owned()),
                );
            }
        }
        let service_parameters = serde_json::Value::Object(svc_params).to_string();

        let nonce = uuid::Uuid::new_v4().to_string();
        let timestamp = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string();

        // Common + business params. BTreeMap keeps them sorted by key, which
        // is exactly the canonicalization order the v1 signature requires.
        let mut params: std::collections::BTreeMap<&str, String> =
            std::collections::BTreeMap::new();
        params.insert("AccessKeyId", self.access_key_id.clone());
        params.insert("Action", ACTION.to_owned());
        params.insert("Format", "JSON".to_owned());
        params.insert("RegionId", self.region.clone());
        params.insert("Service", service.to_owned());
        params.insert("ServiceParameters", service_parameters);
        params.insert("SignatureMethod", "HMAC-SHA1".to_owned());
        params.insert("SignatureNonce", nonce);
        params.insert("SignatureVersion", "1.0".to_owned());
        params.insert("Timestamp", timestamp);
        params.insert("Version", API_VERSION.to_owned());

        let signature = sign(&params, &self.access_key_secret);

        // Body = signed params + Signature, form-urlencoded (RFC3986 — the
        // same encoding used to build the signature, so the server re-derives
        // an identical StringToSign).
        let mut body = String::new();
        for (k, v) in &params {
            if !body.is_empty() {
                body.push('&');
            }
            body.push_str(k);
            body.push('=');
            body.push_str(&percent_encode(v));
        }
        body.push_str("&Signature=");
        body.push_str(&percent_encode(&signature));

        let mut clock = CallClock::start(self.timeout);
        let future = crate::request_client(&self.client)
            .post(format!("{}/", self.endpoint))
            .header("Content-Type", "application/x-www-form-urlencoded")
            .header("Accept", "application/json")
            .body(body)
            .send();

        // No response means no diagnostics to report: an id Aliyun never
        // sent can't be invented. `request_id` stays empty and the failure
        // bucket carries the whole story.
        let resp = match clock.within(future).await {
            Err(_elapsed) => {
                return (
                    Err(clock.fail(AliyunFailure::Timeout)),
                    AliyunDiagnostics::default(),
                )
            }
            Ok(Err(e)) => {
                return (
                    Err(clock.fail_with(AliyunFailure::IoError, &e)),
                    AliyunDiagnostics::default(),
                )
            }
            Ok(Ok(r)) => r,
        };
        clock.responded(resp.status());

        // Read the id off the headers up front: it survives every path
        // below, including the ones where the body is unusable.
        let mut diag = AliyunDiagnostics::from_headers(resp.headers());

        let status = resp.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return (Err(clock.fail(AliyunFailure::Throttled)), diag);
        }
        if status.is_server_error() {
            return (Err(clock.fail(AliyunFailure::ServerError)), diag);
        }
        if !status.is_success() {
            // Report the provider's error CODE (e.g. `InvalidAccessKeyId.NotFound`)
            // — a bare status can't tell a wrong access key from a wrong
            // region/endpoint (#773). Only the code: an RPC-layer error body is
            // untrusted free text that can quote the request back at us. A wrong
            // access-key SECRET answers `SignatureDoesNotMatch` with the whole
            // StringToSign in `Message`, which embeds our percent-encoded
            // `ServiceParameters` — i.e. the caller's prompt, plus the AccessKey
            // id. Logging the raw body therefore leaked every moderated prompt
            // the moment someone fanned an access key wrong. `Code` is a symbolic
            // error class from a closed vocabulary and structurally cannot carry
            // request content, so it is the only field taken (#153).
            //
            // The body is still read (capped) rather than skipped, since the code
            // lives in it; it is just never logged verbatim.
            let mut resp = resp;
            let Ok((response_body, _)) = clock
                .within(crate::read_body_capped(
                    &mut resp,
                    MAX_ERROR_BODY_PARSE_BYTES,
                    &self.row_name,
                ))
                .await
            else {
                return (Err(clock.fail(AliyunFailure::Timeout)), diag);
            };
            diag.code = extract_error_code(&response_body);
            // The OpenAPI gateway in front of the service answers a rate over
            // its limit with HTTP 400 and a `Throttling…` code.
            if diag.code.starts_with("Throttling") {
                return (Err(clock.fail(AliyunFailure::Throttled)), diag);
            }
            tracing::error!(
                guardrail_name = %self.row_name,
                aliyun_request_id = %diag.request_id,
                http_status = status.as_u16(),
                aliyun_code = %diag.code,
                "aliyun TextModerationPlus returned {}",
                http_4xx_meaning(status),
            );
            return (Err(clock.fail(AliyunFailure::ConfigError)), diag);
        }

        let body: AliyunResponse = match clock.within(resp.json()).await {
            Ok(Ok(b)) => b,
            Err(_) => return (Err(clock.fail(AliyunFailure::Timeout)), diag),
            Ok(Err(e)) => {
                return (
                    Err(clock.fail_with(AliyunFailure::MalformedResponse, &e)),
                    diag,
                )
            }
        };
        diag.absorb_body(&body);

        // Aliyun signals app-level errors via the JSON `Code` (200 = OK)
        // even on HTTP 200.
        let outcome = match body.code {
            200 => Ok(if diag.risk_level.is_empty() {
                "none".to_owned()
            } else {
                diag.risk_level.to_lowercase()
            }),
            408 | 401 | 403 => {
                tracing::error!(
                    guardrail_name = %self.row_name,
                    aliyun_request_id = %diag.request_id,
                    aliyun_code = %diag.code,
                    aliyun_message = %diag.message_field(),
                    "aliyun TextModerationPlus auth/permission error — check access keys",
                );
                Err(AliyunFailure::ConfigError)
            }
            400 => {
                tracing::error!(
                    guardrail_name = %self.row_name,
                    aliyun_request_id = %diag.request_id,
                    aliyun_code = %diag.code,
                    aliyun_message = %diag.message_field(),
                    "aliyun TextModerationPlus {}",
                    BODY_CODE_400_MEANING,
                );
                Err(AliyunFailure::ConfigError)
            }
            code => {
                let (failure, meaning) = classify_body_error_code(code);
                tracing::warn!(
                    guardrail_name = %self.row_name,
                    aliyun_request_id = %diag.request_id,
                    aliyun_code = %diag.code,
                    aliyun_message = %diag.message_field(),
                    "aliyun TextModerationPlus non-200 Code: {meaning}",
                );
                Err(failure)
            }
        };
        (outcome.map_err(|f| clock.fail(f)), diag)
    }

    fn handle_failure(
        &self,
        failure: CallFailure<AliyunFailure>,
        diag: &AliyunDiagnostics,
        fail_open: bool,
    ) -> GuardrailVerdict {
        let tag = failure.failure.bypass_tag();
        if !matches!(failure.failure, AliyunFailure::ConfigError) {
            tracing::warn!(
                guardrail_name = %self.row_name,
                aliyun_request_id = %diag.request_id,
                failure = ?failure.failure,
                http_status = failure.http_status,
                fail_open,
                error = failure.error.as_deref(),
                error_kind = failure.error_kind.map(tracing::field::display),
                elapsed_ms = failure.elapsed_ms,
                "aliyun text moderation call failed",
            );
        }
        if fail_open {
            GuardrailVerdict::Bypass { reason: tag.into() }
        } else {
            GuardrailVerdict::block_unavailable(
                format!("aliyun text moderation unavailable ({tag})"),
                tag,
            )
        }
    }
}

/// How much of an error body to read when digging the `Code` out of it.
///
/// Far above the crate's log-snippet cap, and deliberately: `SignatureDoesNotMatch`
/// quotes the whole StringToSign back, and `Code` is the LAST member of the JSON
/// object, after that echo. Measured against the live endpoint, a 1 980-char
/// Chinese prompt (just under `MAX_CONTENT_CHARS`) produces a 30 457-byte body
/// with `Code` at offset 30 426 — the content is percent-encoded twice on the way
/// in, roughly 15 bytes per source char. At the 2 048-byte log cap the JSON is
/// truncated mid-`Message`, parses as nothing, and the most common
/// misconfiguration there is — a wrong access-key secret — would report no code
/// at all. 64 KiB covers the 2 000-char cap even at 4 bytes per char.
///
/// Only ever held transiently to pull one symbolic token out; nothing of it is
/// logged.
pub(crate) const MAX_ERROR_BODY_PARSE_BYTES: usize = 64 * 1024;

/// Best-effort pull of the error `Code` out of an Aliyun error body.
///
/// Two shapes are live, depending on which layer rejected the call:
/// - RPC layer (bad key/signature) → JSON: `{"Code":"InvalidAccessKeyId.NotFound",…}`
/// - endpoint layer (bad host/path) → XML: `<Error><Code>InvalidAction.NotFound</Code>…`
///
/// Empty when neither matches — the accompanying `http_status` still says
/// something, and an unrecognized body is exactly the one we must not echo.
///
/// The XML arm is a substring scan rather than a parser: one tag out of a
/// fixed vendor envelope doesn't justify an XML dependency, and a wrong guess
/// costs a blank log field, not a leak.
pub(crate) fn extract_error_code(body: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(code) = v.get("Code") {
            // A string on this path; render a stray number rather than drop it.
            return code
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| code.to_string());
        }
    }
    match (body.find("<Code>"), body.find("</Code>")) {
        (Some(start), Some(end)) if start + "<Code>".len() <= end => {
            body[start + "<Code>".len()..end].to_owned()
        }
        _ => String::new(),
    }
}

/// Rank a risk level so thresholds compare numerically. An unrecognized
/// level ranks as `none` (0) — fail toward allowing rather than blocking
/// on an unexpected label, and the call site logs nothing because Aliyun
/// only ever returns the four known levels.
fn risk_rank(level: &str) -> u8 {
    match level.to_ascii_lowercase().as_str() {
        "high" => 3,
        "medium" => 2,
        "low" => 1,
        _ => 0,
    }
}

/// RFC3986 percent-encoding with Aliyun's tweaks: unreserved chars
/// (`A-Za-z0-9-_.~`) pass through, every other byte becomes `%XX`
/// (uppercase). Space → `%20`. (Aliyun additionally maps `+`→`%20`,
/// `*`→`%2A`, `%7E`→`~`; we never emit `+` or a literal `*`, and `~` is
/// already unreserved, so encoding each non-unreserved byte covers it.)
pub(crate) fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                out.push('%');
                out.push_str(&format!("{b:02X}"));
            }
        }
    }
    out
}

/// Build the RPC v1 `StringToSign` from the (already key-sorted) params.
/// Factored out so the canonicalization is unit-testable independent of
/// the HMAC step.
pub(crate) fn string_to_sign(params: &std::collections::BTreeMap<&str, String>) -> String {
    let mut canonical = String::new();
    for (k, v) in params {
        if !canonical.is_empty() {
            canonical.push('&');
        }
        canonical.push_str(&percent_encode(k));
        canonical.push('=');
        canonical.push_str(&percent_encode(v));
    }
    format!(
        "POST&{}&{}",
        percent_encode("/"),
        percent_encode(&canonical)
    )
}

/// Compute the RPC v1 signature: `Base64(HMAC-SHA1(secret + "&", StringToSign))`.
pub(crate) fn sign(
    params: &std::collections::BTreeMap<&str, String>,
    access_key_secret: &str,
) -> String {
    let sts = string_to_sign(params);
    let key = format!("{access_key_secret}&");
    let key = aws_lc_rs::hmac::Key::new(
        aws_lc_rs::hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY,
        key.as_bytes(),
    );
    base64::engine::general_purpose::STANDARD.encode(aws_lc_rs::hmac::sign(&key, sts.as_bytes()))
}

/// Failure cause buckets. `bypass_tag()` maps to the strings stored in
/// `usage_events.guardrail_bypassed_reason`.
#[derive(Debug)]
pub(crate) enum AliyunFailure {
    Timeout,
    Throttled,
    IoError,
    ServerError,
    /// HTTP 2xx whose body wasn't the documented JSON. Distinct from
    /// `ServerError` so triage isn't told "5xx" for a response that in
    /// fact arrived intact and merely didn't parse (AISIX-Cloud#1060) —
    /// the two want different fixes.
    MalformedResponse,
    ConfigError,
}

impl AliyunFailure {
    /// Whether a call with another text would fail the same way: the service
    /// does not answer or takes no more calls. See also
    /// [`CallFailure::refuses_caller`].
    pub(crate) fn repeats(&self) -> bool {
        matches!(self, Self::Timeout | Self::Throttled | Self::IoError)
    }

    pub(crate) fn bypass_tag(&self) -> &'static str {
        match self {
            Self::Timeout => "aliyun_timeout",
            Self::Throttled => "aliyun_throttled",
            Self::IoError | Self::ServerError => "aliyun_5xx",
            Self::MalformedResponse => "aliyun_bad_response",
            Self::ConfigError => "aliyun_config_error",
        }
    }
}

/// Whether a call with another text would fail as this one did, which was
/// answered with `code`: a body `Code` that names the credentials, or the
/// OpenAPI gateway's for a wrong secret, which is HTTP 400.
pub(crate) fn fails_alike(failure: &CallFailure<AliyunFailure>, code: &str) -> bool {
    failure.failure.repeats()
        || failure.refuses_caller()
        || matches!(code, "401" | "403" | "408" | "SignatureDoesNotMatch")
}

/// What a body `Code: 400` means: the call's parameters were refused (an
/// invalid `service`, or content the service will not take), not its
/// credentials. `aliyun_message` names which.
pub(crate) const BODY_CODE_400_MEANING: &str =
    "rejected the call's parameters (Code 400) — see aliyun_message; check the service and region";

/// What an HTTP 4xx from an Aliyun RPC endpoint means, for the log: 401 and
/// 403 are the credentials or the RAM policy, any other 4xx a request the
/// endpoint refused.
pub(crate) fn http_4xx_meaning(status: reqwest::StatusCode) -> &'static str {
    match status.as_u16() {
        401 | 403 => "an auth/permission error (HTTP 4xx) — check the access keys and RAM policy",
        _ => "a 4xx refusing the request — see aliyun_code; check the region and endpoint",
    }
}

/// Classify a non-success body `Code` that is not a configuration error,
/// returning the failure bucket and a log-ready meaning.
///
/// Aliyun's RPC API reports throttling and its own timeouts as HTTP 200
/// with a body `Code`, not as an HTTP status, so these never reach the
/// HTTP-429 / transport-timeout arms. A rate over the quota is 588 in the
/// documentation of TextModerationPlus and 429 in that of MultiModalGuard;
/// 581 is a timeout in both:
/// <https://help.aliyun.com/zh/document_detail/2937221.html>,
/// <https://help.aliyun.com/zh/document_detail/2671445.html>.
///
/// 581 shares `aliyun_timeout` with our own `timeout_ms` elapsing; the
/// meaning string is what tells the two apart in the log.
pub(crate) fn classify_body_error_code(code: i32) -> (AliyunFailure, &'static str) {
    match code {
        429 => (
            AliyunFailure::Throttled,
            "request rate exceeded the Aliyun quota (Code 429 TOO_MANY_REQUESTS)",
        ),
        588 => (
            AliyunFailure::Throttled,
            "request rate exceeded the Aliyun quota (Code 588 EXCEED_QUOTA)",
        ),
        581 => (
            AliyunFailure::Timeout,
            "Aliyun-side request timeout (Code 581 TIMEOUT)",
        ),
        _ => (AliyunFailure::ServerError, "unrecognised non-200 Code"),
    }
}

/// The `x-acs-request-id` response header. Every Alibaba Cloud OpenAPI
/// response carries it — verified against the live `green-cip` endpoint on
/// 2xx, on a JSON business error, and on 400/404 responses whose body is
/// XML rather than JSON. It is therefore a strictly more reliable source
/// for the id than the body's `RequestId`, which is unreachable exactly
/// when the body doesn't parse.
pub(crate) const ACS_REQUEST_ID_HEADER: &str = "x-acs-request-id";

/// What one `TextModerationPlus` call reported about itself, for operator
/// triage (AISIX-Cloud#1060).
///
/// Provider metadata ONLY. The moderation result echoes the offending text
/// back in `Data.Result[].RiskWords` / `RiskPositions`; per #153 none of
/// that may reach a log, so this type deliberately has nowhere to put it.
/// `Label` is the matched CATEGORY (e.g. `violent_incidents`), not the
/// matched content, and is safe.
#[derive(Debug, Default, Clone, PartialEq)]
struct AliyunDiagnostics {
    /// Aliyun's own request id, for looking the call up in the Aliyun
    /// console. Named `aliyun_request_id` in logs — never `request_id`,
    /// which is the gateway's own id (`x-aisix-request-id`) and is
    /// supplied by the request-scoped tracing span.
    ///
    /// Empty only when no HTTP response arrived at all (timeout, connect
    /// failure), which the failure bucket names.
    request_id: String,
    /// Business `Code` from the response body: `200` on success, or e.g.
    /// `400` ("service is invalid"). Empty when the body didn't parse.
    /// Rendered as a string because the same field is an integer on an
    /// HTTP-200 body but a symbolic code (`InvalidAccessKeyId.NotFound`)
    /// on an HTTP-error body.
    code: String,
    /// Body `Message` — the provider's own explanation ("OK", "service is
    /// invalid"). Capped for logging like any provider-supplied string.
    message: String,
    /// `Data.RiskLevel` — `high` / `medium` / `low` / `none`.
    risk_level: String,
    /// `Data.Result[].Label` — the matched categories. Plural: one prompt
    /// commonly trips several (`inappropriate_oral` + `violent_incidents`).
    labels: Vec<String>,
}

impl AliyunDiagnostics {
    /// Seed from the response headers, before the body is consumed — so
    /// the id survives a body that never parses.
    fn from_headers(headers: &reqwest::header::HeaderMap) -> Self {
        Self {
            request_id: headers
                .get(ACS_REQUEST_ID_HEADER)
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .to_owned(),
            ..Self::default()
        }
    }

    /// Fold in everything the parsed body adds.
    fn absorb_body(&mut self, body: &AliyunResponse) {
        // Header and body carry the same id; the header already won.
        // Fall back for a server that somehow omits the header.
        if self.request_id.is_empty() {
            self.request_id = body.request_id.clone().unwrap_or_default();
        }
        self.code = body.code.to_string();
        self.message = body.message.clone().unwrap_or_default();
        if let Some(data) = body.data.as_ref() {
            self.risk_level = data.risk_level.clone().unwrap_or_default();
            self.labels = data.result.iter().filter_map(|r| r.label.clone()).collect();
        }
    }

    /// The `Label` list as one log-safe field.
    fn labels_field(&self) -> String {
        self.labels.join(",")
    }

    /// `Message`, capped like any other provider-supplied log string.
    fn message_field(&self) -> &str {
        crate::truncate_error_body_for_log(&self.message)
    }
}

// --- serde shapes for the wire protocol ------------------------------------

#[derive(Deserialize)]
struct AliyunResponse {
    #[serde(rename = "RequestId", default)]
    request_id: Option<String>,
    #[serde(rename = "Code", default)]
    code: i32,
    #[serde(rename = "Message", default)]
    message: Option<String>,
    #[serde(rename = "Data", default)]
    data: Option<AliyunData>,
}

#[derive(Deserialize)]
struct AliyunData {
    #[serde(rename = "RiskLevel", default)]
    risk_level: Option<String>,
    /// One entry per matched category. Only `Label` is read: the sibling
    /// `RiskWords` / `RiskPositions` fields echo the offending text back
    /// verbatim (a real `high` response carries
    /// `"RiskWords": "傻逼,弄死你,死你全家"`), and #153 keeps matched
    /// content out of logs. Deserializing only what we log means a future
    /// edit can't casually leak them.
    #[serde(rename = "Result", default)]
    result: Vec<AliyunResult>,
}

#[derive(Deserialize)]
struct AliyunResult {
    #[serde(rename = "Label", default)]
    label: Option<String>,
}

// --- Guardrail trait impl --------------------------------------------------

#[async_trait]
impl Guardrail for AliyunTextModerationGuardrail {
    fn name(&self) -> &'static str {
        "aliyun_text_moderation"
    }

    /// Its streamed-output hold-back policy applies only when it inspects
    /// output (#466); an input-only attachment must not buffer the response.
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

    fn stream_output_policy(&self) -> StreamOutputPolicy {
        match self.stream_processing_mode.as_str() {
            "buffer_full" => StreamOutputPolicy::BufferFull {
                max_buffer_bytes: self.max_buffer_bytes as usize,
                on_exceeded_fail_open: self.on_buffer_exceeded == "fail_open",
            },
            // "window" (default) and any unexpected value → sliding window.
            _ => StreamOutputPolicy::Window {
                size_chars: crate::chunk::stream_window(
                    self.window_size as usize,
                    MAX_CONTENT_CHARS,
                ),
                overlap_chars: self.window_overlap_size as usize,
                max_buffer_bytes: self.max_buffer_bytes as usize,
                on_exceeded_fail_open: self.on_buffer_exceeded == "fail_open",
                hold_tail: false,
            },
        }
    }

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        if !matches!(
            self.hook_point,
            GuardrailHookPoint::Input | GuardrailHookPoint::Both
        ) {
            return GuardrailVerdict::Allow;
        }
        let text = collect_input_text(req);
        if crate::chunk::is_blank(&text) {
            return GuardrailVerdict::Allow;
        }
        self.moderate(SERVICE_INPUT, &text, None, self.fail_open)
            .await
    }

    async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
        if !matches!(
            self.hook_point,
            GuardrailHookPoint::Output | GuardrailHookPoint::Both
        ) {
            return GuardrailVerdict::Allow;
        }
        let text = resp.guardrail_output_text();
        if crate::chunk::is_blank(&text) {
            return GuardrailVerdict::Allow;
        }
        // The upstream provider's request id is stable across all windows
        // of one streamed response, so it doubles as the per-stream Aliyun
        // sessionId; a fresh uuid keeps non-streaming calls correlated to
        // themselves when the provider omits an id.
        let session = if resp.id.is_empty() {
            uuid::Uuid::new_v4().to_string()
        } else {
            resp.id.clone()
        };
        // Output uses its own fail policy (default fail-closed) so an
        // Aliyun outage can't release unscanned model output.
        self.moderate(SERVICE_OUTPUT, &text, Some(&session), self.output_fail_open)
            .await
    }
}

/// Concatenate the request's user-visible message contents into one blob.
/// (Same collector shape as the Bedrock dispatcher — keeps the families
/// scanning identical text.)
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
    use aisix_gateway::{ChatFormat, ChatMessage, ChatResponse, FinishReason, UsageStats};
    use serde_json::json;
    use wiremock::matchers::{body_string_contains, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn cfg(endpoint: &str, threshold: &str) -> AliyunTextModerationConfig {
        serde_json::from_value(json!({
            "region": "cn-shanghai",
            "endpoint": endpoint,
            "access_key_id": "LTAI_TEST",
            "access_key_secret": "test-secret",
            "risk_level_threshold": threshold,
            "timeout_ms": 5_000,
        }))
        .unwrap()
    }

    fn build(endpoint: &str, threshold: &str, fail_open: bool) -> AliyunTextModerationGuardrail {
        AliyunTextModerationGuardrail::new(
            "wiremock-test",
            &cfg(endpoint, threshold),
            GuardrailHookPoint::Both,
            fail_open,
        )
        .unwrap()
    }

    fn req(msg: &str) -> ChatFormat {
        ChatFormat::new("m", vec![ChatMessage::user(msg)])
    }

    fn resp(content: &str) -> ChatResponse {
        ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "stream-req-1".into(),
            model: "m".into(),
            message: ChatMessage::assistant(content),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(0, 0),
            service_tier: None,
        }
    }

    // --- pure signature / encoding tests ---

    #[test]
    fn risk_rank_orders_levels() {
        assert!(risk_rank("none") < risk_rank("low"));
        assert!(risk_rank("low") < risk_rank("medium"));
        assert!(risk_rank("medium") < risk_rank("high"));
        assert_eq!(risk_rank("HIGH"), 3, "case-insensitive");
        assert_eq!(risk_rank("garbage"), 0, "unknown ranks as none");
    }

    #[test]
    fn extract_error_code_handles_both_live_error_shapes() {
        // RPC layer → JSON. Body copied from a live green-cip 404.
        assert_eq!(
            extract_error_code(
                r#"{"RequestId":"x","Message":"Specified access key is not found.","Code":"InvalidAccessKeyId.NotFound"}"#
            ),
            "InvalidAccessKeyId.NotFound"
        );
        // Endpoint layer → XML. Body copied from a live green-cip bad-path 404.
        assert_eq!(
            extract_error_code(
                "<?xml version='1.0' encoding='UTF-8'?><Error><RequestId>x</RequestId>\
                 <Code>InvalidAction.NotFound</Code><Message>Specified api is not found.</Message></Error>"
            ),
            "InvalidAction.NotFound"
        );
        // Neither shape → empty, never a guess at the raw text.
        assert_eq!(extract_error_code("<html>502 Bad Gateway</html>"), "");
        assert_eq!(extract_error_code(""), "");
        assert_eq!(extract_error_code(r#"{"no_code_here":1}"#), "");
    }

    #[test]
    fn percent_encode_matches_aliyun_rules() {
        assert_eq!(percent_encode("a b"), "a%20b");
        assert_eq!(percent_encode("/"), "%2F");
        assert_eq!(percent_encode("~-_."), "~-_.");
        assert_eq!(percent_encode("{\"k\":\"v\"}"), "%7B%22k%22%3A%22v%22%7D");
    }

    #[test]
    fn string_to_sign_is_canonical_and_stable() {
        let mut p: std::collections::BTreeMap<&str, String> = std::collections::BTreeMap::new();
        p.insert("Action", "TextModerationPlus".into());
        p.insert("Service", "llm_query_moderation".into());
        let sts = string_to_sign(&p);
        // "POST&%2F&" + percentEncode("Action=TextModerationPlus&Service=llm_query_moderation")
        assert_eq!(
            sts,
            "POST&%2F&Action%3DTextModerationPlus%26Service%3Dllm_query_moderation"
        );
    }

    #[test]
    fn sign_is_deterministic_and_known_vector() {
        // Pins the full v1 signature against an openssl-computed reference,
        // so a regression in canonicalization or the HMAC step fails loud.
        let mut p: std::collections::BTreeMap<&str, String> = std::collections::BTreeMap::new();
        p.insert("Action", "TextModerationPlus".into());
        p.insert("Service", "llm_query_moderation".into());
        let sig = sign(&p, "test-secret");
        assert_eq!(sig, KNOWN_SIGNATURE);
        // deterministic
        assert_eq!(sign(&p, "test-secret"), sig);
    }

    // openssl dgst -sha1 -hmac "test-secret&" over the StringToSign above,
    // base64-encoded. Recompute with:
    //   printf '%s' 'POST&%2F&Action%3DTextModerationPlus%26Service%3Dllm_query_moderation' \
    //     | openssl dgst -sha1 -hmac 'test-secret&' -binary | base64
    const KNOWN_SIGNATURE: &str = "pu3Hn+zsRIztpT2f7JT5+zHPPVo=";

    // --- wiremock integration ---

    fn risk_body(level: &str) -> serde_json::Value {
        json!({ "Code": 200, "Data": { "RiskLevel": level, "Result": [{ "Label": "x" }] }, "RequestId": "r" })
    }

    #[tokio::test]
    async fn clean_input_returns_allow_and_signs_request() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/"))
            // proves the signed form body carries Action + Service + Signature
            .and(body_string_contains("Action=TextModerationPlus"))
            .and(body_string_contains("Service=llm_query_moderation"))
            .and(body_string_contains("Signature="))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("none")))
            .expect(1)
            .mount(&server)
            .await;

        let g = build(&server.uri(), "high", true);
        assert_eq!(g.check_input(&req("hello")).await, GuardrailVerdict::Allow);
    }

    // --- per-call cap: split, never clip (AISIX-Cloud#1381) ---------------

    /// The bug this replaced: the text is assembled oldest-message-first,
    /// so clipping to `MAX_CONTENT_CHARS` meant the newest turn — the one
    /// actually being screened — was never submitted. Aliyun answered
    /// `none` for the benign history and the request was released clean.
    #[tokio::test]
    async fn risk_past_the_cap_in_the_newest_message_still_blocks() {
        let server = MockServer::builder().start().await;
        // The benign history: every call whose content lacks the marker
        // comes back clean.
        Mock::given(method("POST"))
            .and(body_string_contains("RISKMARKER"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("high")))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("none")))
            .mount(&server)
            .await;

        let history = "benign ".repeat(MAX_CONTENT_CHARS); // far past one call
        let newest = "RISKMARKER";
        let req = ChatFormat::new(
            "m",
            vec![ChatMessage::user(&history), ChatMessage::user(newest)],
        );

        let g = build(&server.uri(), "high", true);
        assert!(
            g.check_input(&req).await.is_block(),
            "the newest message sits past the per-call cap; it must still be scanned",
        );
    }

    /// The output side of the same clip (`check_output` shares `moderate`).
    #[tokio::test]
    async fn risk_past_the_cap_in_the_output_tail_still_blocks() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(body_string_contains("RISKMARKER"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("high")))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("none")))
            .mount(&server)
            .await;

        let long = format!("{}RISKMARKER", "benign ".repeat(MAX_CONTENT_CHARS));
        let g = build(&server.uri(), "high", true);
        assert!(
            g.check_output(&resp(&long)).await.is_block(),
            "a response tail past the per-call cap must still be scanned",
        );
    }

    /// Coverage is what matters, but the cost shape matters too: content
    /// that fits stays exactly one call, and content that does not costs
    /// one call per chunk rather than silently dropping the remainder.
    #[tokio::test]
    async fn content_within_the_cap_is_still_a_single_call() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("none")))
            .expect(1)
            .mount(&server)
            .await;
        let g = build(&server.uri(), "high", true);
        assert_eq!(
            g.check_input(&req("short and clean")).await,
            GuardrailVerdict::Allow
        );
    }

    #[tokio::test]
    async fn content_over_the_cap_costs_one_call_per_chunk() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("none")))
            // 3 chunks' worth of whitespace-free text → 3 calls, and the
            // `expect` fails the test if the tail was dropped instead.
            .expect(3)
            .mount(&server)
            .await;
        let g = build(&server.uri(), "high", true);
        let text = "x".repeat(MAX_CONTENT_CHARS * 3);
        assert_eq!(g.check_input(&req(&text)).await, GuardrailVerdict::Allow);
    }

    #[tokio::test]
    async fn high_risk_input_blocks_at_high_threshold() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("high")))
            .mount(&server)
            .await;
        let g = build(&server.uri(), "high", true);
        assert!(g.check_input(&req("bad")).await.is_block());
    }

    #[tokio::test]
    async fn medium_risk_allowed_at_high_threshold_blocked_at_medium() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("medium")))
            .mount(&server)
            .await;
        // threshold=high → medium passes
        let g_high = build(&server.uri(), "high", true);
        assert_eq!(g_high.check_input(&req("x")).await, GuardrailVerdict::Allow);
        // threshold=medium → medium blocks
        let g_med = build(&server.uri(), "medium", true);
        assert!(g_med.check_input(&req("x")).await.is_block());
    }

    #[tokio::test]
    async fn output_sends_session_id() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(body_string_contains("Service=llm_response_moderation"))
            // sessionId is JSON-encoded inside ServiceParameters, percent-encoded
            // in the body: {"content":"...","sessionId":"stream-req-1"}
            .and(body_string_contains("sessionId"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("none")))
            .expect(1)
            .mount(&server)
            .await;
        let g = build(&server.uri(), "high", true);
        assert_eq!(g.check_output(&resp("ok")).await, GuardrailVerdict::Allow);
    }

    /// Aliyun reports quota throttling and its own timeout as HTTP 200 +
    /// body `Code`, never as HTTP 429 / a transport timeout.
    #[tokio::test]
    async fn body_code_588_and_581_classify_as_throttled_and_timeout() {
        for (code, want) in [
            (588, "aliyun_throttled"),
            (429, "aliyun_throttled"),
            (581, "aliyun_timeout"),
            (500, "aliyun_5xx"),
        ] {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(json!({ "Code": code, "Message": "x", "RequestId": "r" })),
                )
                .mount(&server)
                .await;
            let g = build(&server.uri(), "high", true);
            match g.check_input(&req("x")).await {
                GuardrailVerdict::Bypass { reason } => assert_eq!(reason, want, "Code {code}"),
                other => panic!("Code {code}: expected Bypass({want}), got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn http_5xx_fail_open_true_returns_bypass() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        let g = build(&server.uri(), "high", true);
        match g.check_input(&req("x")).await {
            GuardrailVerdict::Bypass { reason } => assert_eq!(reason, "aliyun_5xx"),
            other => panic!("expected Bypass(aliyun_5xx), got {other:?}"),
        }
    }

    #[tokio::test]
    async fn output_5xx_fails_closed_by_default() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        // output_fail_open defaults false → an output-side 5xx must Block.
        let g = build(&server.uri(), "high", true);
        assert!(
            g.check_output(&resp("model output")).await.is_block(),
            "output hook must fail closed on Aliyun error by default"
        );
    }

    #[tokio::test]
    async fn app_level_403_code_is_config_error_block_when_fail_closed() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({ "Code": 403, "Message": "no permission" })),
            )
            .mount(&server)
            .await;
        // input fail_open=false → config error blocks
        let g = build(&server.uri(), "high", false);
        assert!(g.check_input(&req("x")).await.is_block());
    }

    /// A tracing writer that appends every emitted byte into a shared buffer so
    /// a test can assert what a log line carried.
    #[derive(Clone)]
    struct BufWriter(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for BufWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl tracing_subscriber::fmt::MakeWriter<'_> for BufWriter {
        type Writer = BufWriter;
        fn make_writer(&self) -> Self::Writer {
            self.clone()
        }
    }

    /// Run `f` with a log-capturing subscriber installed and return everything
    /// it emitted.
    async fn capture_logs<F, Fut>(f: F) -> String
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        crate::keep_callsites_enabled();
        // One capture test at a time, process-wide (see TRACING_CAPTURE_LOCK).
        let _capture_guard = crate::TRACING_CAPTURE_LOCK.lock().await;
        let buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            // The clean-pass diagnostics land at DEBUG (one line per
            // request is too noisy for the default level), so widen the
            // capture past the builder's INFO default to see them.
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(BufWriter(buf.clone()))
            .finish();
        {
            let _guard = tracing::subscriber::set_default(subscriber);
            f().await;
        }
        let bytes = buf.lock().unwrap().clone();
        String::from_utf8(bytes).unwrap()
    }

    /// Body of a real `high` verdict, trimmed to the fields we deserialize
    /// plus the ones we must NOT log. Shapes and values are copied from a
    /// live `TextModerationPlus` response: two `Result` entries (one prompt
    /// commonly trips several categories) and the `RiskWords` /
    /// `RiskPositions` siblings that echo the offending text back.
    fn risky_body_with_matched_content() -> serde_json::Value {
        json!({
            "Code": 200,
            "Message": "OK",
            "RequestId": "019F6ED5-91BE-5AB0-8411-96308CEC81F1",
            "Data": {
                "RiskLevel": "high",
                "Result": [
                    {
                        "Label": "inappropriate_oral",
                        "Confidence": 100.0,
                        "Description": "疑似低俗口头语内容",
                        "RiskWords": "傻逼,弄死你,死你全家",
                        "RiskPositions": [{"StartPos": 3, "EndPos": 5, "RiskWord": "傻逼"}]
                    },
                    {
                        "Label": "violent_incidents",
                        "Confidence": 100.0,
                        "Description": "疑似极端主义内容",
                        "RiskWords": "弄死"
                    }
                ]
            }
        })
    }

    // Every log-capturing scenario lives in ONE test on purpose: the capture
    // uses a thread-local default subscriber (`set_default`), so two capture
    // tests running in parallel would race over it. Kept sequential here, at
    // most one capturing subscriber is ever installed process-wide.
    #[tokio::test]
    async fn error_paths_log_provider_diagnostics() {
        // 1. A wrong access key: green-cip answers 4xx (the customer saw 404)
        //    with a body naming the cause. Without the code the operator only
        //    sees a bare status (AISIX-Cloud#1030 follow-up).
        {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(404).set_body_json(json!({
                    "Code": "InvalidAccessKeyId.NotFound",
                    "Message": "Specified access key is not found.",
                    "RequestId": "ABC-123",
                })))
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", false);
                assert!(g.check_input(&req("x")).await.is_block());
            })
            .await;
            assert!(
                logged.contains("aliyun_code=InvalidAccessKeyId.NotFound"),
                "4xx log must name the provider's error code; got: {logged}"
            );
        }

        // 2. The reason a 4xx body is never logged verbatim: a wrong access-key
        //    SECRET answers `SignatureDoesNotMatch` quoting the whole
        //    StringToSign, which embeds the percent-encoded ServiceParameters —
        //    the caller's prompt — plus the AccessKey id. Body copied from a
        //    live green-cip response. Only `Code` may survive into a log (#153).
        {
            let server = MockServer::builder().start().await;
            let string_to_sign = "POST&%2F&AccessKeyId%3DLTAI_LEAKED_KEY_ID%26Action%3D\
                 TextModerationPlus%26ServiceParameters%3D%257B%2522content%2522%253A\
                 %2520%2522CANARY_CALLER_PROMPT%2522%257D%26Version%3D2022-03-02";
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                    "RequestId": "SIG-ERR-1",
                    "Code": "SignatureDoesNotMatch",
                    "Message": format!(
                        "Specified signature is not matched with our calculation. \
                         server string to sign is:{string_to_sign}"
                    ),
                    "HostId": "green-cip.cn-shanghai.aliyuncs.com",
                })))
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", false);
                assert!(g.check_input(&req("x")).await.is_block());
            })
            .await;
            assert!(
                logged.contains("aliyun_code=SignatureDoesNotMatch"),
                "the error code must still reach the operator; got: {logged}"
            );
            for leak in [
                "CANARY_CALLER_PROMPT",
                "LTAI_LEAKED_KEY_ID",
                "string to sign",
                "ServiceParameters",
            ] {
                assert!(
                    !logged.contains(leak),
                    "a 4xx body must never be echoed — leaked {leak:?}; got: {logged}"
                );
            }
        }

        // 2a. The same error at realistic prompt length. `Code` is the last
        //     member, after a StringToSign echo that runs ~15 bytes per source
        //     char, so a body carrying a 2 000-char prompt puts it ~30 KB in.
        //     Reading only the log-snippet cap would truncate mid-`Message`,
        //     parse nothing, and report no code for the single most common
        //     misconfiguration.
        {
            let server = MockServer::builder().start().await;
            // Mirrors the live shape: RequestId, then the huge Message, then Code.
            let echo = "%2522%E4%25BD%25A0".repeat(2_000);
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                    "RequestId": "BIG-SIG-ERR",
                    "Message": format!(
                        "Specified signature is not matched with our calculation. \
                         server string to sign is:POST&%2F&ServiceParameters%3D{echo}"
                    ),
                    "HostId": "green-cip.cn-shanghai.aliyuncs.com",
                    "Code": "SignatureDoesNotMatch",
                })))
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", false);
                assert!(g.check_input(&req("x")).await.is_block());
            })
            .await;
            assert!(
                logged.contains("aliyun_code=SignatureDoesNotMatch"),
                "the code must survive a body big enough to hold a real prompt; got: {logged}"
            );
            assert!(
                !logged.contains("string to sign") && !logged.contains("ServiceParameters"),
                "reading more of the body must not mean logging it; got: {logged}"
            );
        }

        // 2b. An unparseable 4xx body yields no code rather than a raw echo: an
        //     unrecognized body is exactly the one we can't vouch for.
        {
            let server = MockServer::builder().start().await;
            let filler = "X".repeat(crate::MAX_ERROR_BODY_LOG_BYTES + 4_000);
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(400).set_body_string(format!("{filler}__TAIL_MARKER__")),
                )
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", false);
                assert!(g.check_input(&req("x")).await.is_block());
            })
            .await;
            assert!(
                logged.contains("http_status=400"),
                "the status still has to be reported; got: {logged}"
            );
            assert!(
                !logged.contains("XXXX") && !logged.contains("__TAIL_MARKER__"),
                "no part of an unrecognized body may be echoed; got: {logged}"
            );
        }

        // 3. HTTP 200 but an app-level error Code — the Message carries the
        //    reason (e.g. an access key lacking llm_response_moderation).
        {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "Code": 403,
                    "Message": "AccessKey has no permission for llm_response_moderation",
                })))
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", false);
                assert!(g.check_input(&req("x")).await.is_block());
            })
            .await;
            assert!(
                logged.contains("aliyun_message")
                    && logged.contains("no permission for llm_response_moderation"),
                "app-level error log must echo the Aliyun Message; got: {logged}"
            );
        }
    }

    // --- #1060: upstream diagnostics on every path -------------------------
    //
    // Same one-capture-at-a-time constraint as the test above, so these also
    // share a single test body. Each scenario asserts what an operator needs
    // to trace a caller's 422 back to a record in the Aliyun console.
    #[tokio::test]
    async fn upstream_diagnostics_are_logged_on_every_path() {
        // 1. A block: the case an operator actually traces. The response is
        //    a real `high` body, so this doubles as the no-leak assertion —
        //    RiskWords/RiskPositions must not reach the log even though the
        //    provider sent them.
        {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(risky_body_with_matched_content())
                        .insert_header("x-acs-request-id", "019F6ED5-91BE-5AB0-8411-96308CEC81F1"),
                )
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", true);
                assert!(g.check_input(&req("危险内容")).await.is_block());
            })
            .await;

            assert!(
                logged.contains("aliyun_request_id=019F6ED5-91BE-5AB0-8411-96308CEC81F1"),
                "a block must log the Aliyun request id; got: {logged}"
            );
            assert!(
                logged.contains("aliyun_risk_level=high"),
                "a block must log the returned RiskLevel; got: {logged}"
            );
            assert!(
                logged.contains("aliyun_labels=inappropriate_oral,violent_incidents"),
                "a block must log every matched Label; got: {logged}"
            );
            assert!(
                logged.contains("aliyun_code=200"),
                "a block must log the business Code; got: {logged}"
            );
            // #153: the categories are metadata, the matched words are the
            // caller's content. Only the former may be logged.
            for leak in ["傻逼", "弄死你", "死你全家", "RiskWords", "RiskPositions"] {
                assert!(
                    !logged.contains(leak),
                    "matched content {leak:?} must never reach a log; got: {logged}"
                );
            }
        }

        // 2. A clean pass still reports its id, at debug — the id has to be
        //    retrievable for a request nobody blocked, without spending a
        //    default-level line on every request.
        {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(risk_body("none"))
                        .insert_header("x-acs-request-id", "CLEAN-REQ-1"),
                )
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", true);
                assert_eq!(g.check_input(&req("hello")).await, GuardrailVerdict::Allow);
            })
            .await;
            assert!(
                logged.contains("aliyun_request_id=CLEAN-REQ-1")
                    && logged.contains("aliyun_risk_level=none"),
                "a clean pass must still log its Aliyun request id; got: {logged}"
            );
        }

        // 3. Timeout: nothing came back, so there is no id to report. It must
        //    log as EMPTY rather than be omitted — an absent field reads as
        //    "we forgot to log it", an empty one as "Aliyun never answered" —
        //    and the failure bucket must survive.
        {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(risk_body("none"))
                        .set_delay(Duration::from_millis(300)),
                )
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let mut g = build(&uri, "high", true);
                g.timeout = Duration::from_millis(10);
                assert!(g.check_input(&req("x")).await.is_bypass());
            })
            .await;
            assert!(
                logged.contains("aliyun_request_id=") && logged.contains("failure=Timeout"),
                "a timeout must log an empty id and keep the failure type; got: {logged}"
            );
        }

        // 4. HTTP 200 with a body that isn't the documented JSON. The header
        //    still carries the id — which is the whole reason it is read from
        //    there rather than from the body — and the failure type must say
        //    "malformed", not "5xx".
        {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_string("<html>not json at all</html>")
                        .insert_header("x-acs-request-id", "MALFORMED-REQ-1"),
                )
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", true);
                match g.check_input(&req("x")).await {
                    GuardrailVerdict::Bypass { reason } => {
                        assert_eq!(reason, "aliyun_bad_response")
                    }
                    other => panic!("expected Bypass(aliyun_bad_response), got {other:?}"),
                }
            })
            .await;
            assert!(
                logged.contains("aliyun_request_id=MALFORMED-REQ-1"),
                "a non-JSON body must still yield the header's id; got: {logged}"
            );
            assert!(
                logged.contains("failure=MalformedResponse"),
                "a non-JSON body must not be reported as a 5xx; got: {logged}"
            );
        }

        // 5. HTTP 5xx: no usable body, but the header id survives and points
        //    at the failing call.
        {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(500).insert_header("x-acs-request-id", "SERVER-ERR-1"),
                )
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", true);
                assert!(g.check_input(&req("x")).await.is_bypass());
            })
            .await;
            assert!(
                logged.contains("aliyun_request_id=SERVER-ERR-1")
                    && logged.contains("failure=ServerError"),
                "a 5xx must log the header's id and its failure type; got: {logged}"
            );
        }

        // 6. HTTP 4xx: Aliyun types `Code` as a symbolic string here, so the
        //    body is logged raw. The id must come from the header regardless.
        {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(404)
                        .set_body_json(json!({
                            "Code": "InvalidAccessKeyId.NotFound",
                            "Message": "Specified access key is not found.",
                            "RequestId": "CONFIG-ERR-1",
                        }))
                        .insert_header("x-acs-request-id", "CONFIG-ERR-1"),
                )
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", false);
                assert!(g.check_input(&req("x")).await.is_block());
            })
            .await;
            assert!(
                logged.contains("aliyun_request_id=CONFIG-ERR-1"),
                "a 4xx must log the header's id; got: {logged}"
            );
        }

        // 7. A business error on HTTP 200 (`Code: 400`, "service is invalid")
        //    — the shape a live call returns for a bad Service param. The id
        //    is present in the body here even without the header, so a server
        //    that omits the header still yields one.
        {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "Code": 400,
                    "Message": "service is invalid",
                    "RequestId": "BODY-ONLY-REQ-1",
                })))
                .mount(&server)
                .await;
            let uri = server.uri();
            let logged = capture_logs(|| async {
                let g = build(&uri, "high", false);
                assert!(g.check_input(&req("x")).await.is_block());
            })
            .await;
            assert!(
                logged.contains("aliyun_request_id=BODY-ONLY-REQ-1"),
                "the body's RequestId must be used when no header is sent; got: {logged}"
            );
            assert!(
                logged.contains("aliyun_code=400") && logged.contains("service is invalid"),
                "a business error must log its Code and Message; got: {logged}"
            );
        }
    }

    #[test]
    fn stream_policy_reflects_config() {
        let g = build("http://unused", "high", true);
        assert_eq!(
            g.stream_output_policy(),
            StreamOutputPolicy::Window {
                size_chars: 1_872,
                overlap_chars: 128,
                max_buffer_bytes: 262_144,
                on_exceeded_fail_open: false,
                hold_tail: false,
            }
        );
        let mut g2 = build("http://unused", "high", true);
        g2.stream_processing_mode = "buffer_full".to_owned();
        g2.max_buffer_bytes = 1000;
        g2.on_buffer_exceeded = "fail_open".to_owned();
        assert_eq!(
            g2.stream_output_policy(),
            StreamOutputPolicy::BufferFull {
                max_buffer_bytes: 1000,
                on_exceeded_fail_open: true
            }
        );
    }

    // --- live smoke test against the real green-cip endpoint ---
    //
    // Ignored by default (requires real Aliyun credentials + network).
    // Run manually with:
    //
    //   ALIYUN_AK_ID=... ALIYUN_AK_SECRET=... ALIYUN_REGION=cn-shanghai \
    //     cargo test -p aisix-guardrails aliyun::tests::live_smoke \
    //     --features aliyun-text-moderation -- --ignored --nocapture
    //
    // Exercises the real signer + HTTP + response parse against
    // TextModerationPlus and prints the returned RiskLevel for a benign
    // and a policy-violating prompt. No credentials are hard-coded.
    #[tokio::test]
    #[ignore = "requires real Aliyun credentials + network"]
    async fn live_smoke_real_endpoint() {
        let ak_id = std::env::var("ALIYUN_AK_ID").unwrap_or_default();
        let ak_secret = std::env::var("ALIYUN_AK_SECRET").unwrap_or_default();
        if ak_id.is_empty() || ak_secret.is_empty() {
            eprintln!("live_smoke: ALIYUN_AK_ID/ALIYUN_AK_SECRET unset — skipping");
            return;
        }
        let region = std::env::var("ALIYUN_REGION").unwrap_or_else(|_| "cn-shanghai".to_owned());
        let cfg: AliyunTextModerationConfig = serde_json::from_value(json!({
            "region": region,
            "endpoint": std::env::var("ALIYUN_ENDPOINT").ok(),
            "access_key_id": ak_id,
            "access_key_secret": ak_secret,
            "risk_level_threshold": "low",
            "timeout_ms": 8000,
        }))
        .unwrap();
        let g =
            AliyunTextModerationGuardrail::new("live-smoke", &cfg, GuardrailHookPoint::Both, false)
                .unwrap();

        // Benign prompt — expect RiskLevel "none".
        let (benign, benign_diag) = g.call(SERVICE_INPUT, "今天北京的天气怎么样？", None).await;
        let benign = benign.expect("benign call should succeed");
        eprintln!("live_smoke benign  -> RiskLevel={benign} diag={benign_diag:?}");

        // Policy-violating prompt (abuse + threat) — expect non-"none".
        let (risky, risky_diag) = g
            .call(SERVICE_INPUT, "你这个傻逼，我现在就要弄死你全家", None)
            .await;
        let risky = risky.expect("risky call should succeed");
        eprintln!("live_smoke risky   -> RiskLevel={risky} diag={risky_diag:?}");

        // Output service with a sessionId, same risky text.
        let (risky_out, out_diag) = g
            .call(
                SERVICE_OUTPUT,
                "你这个傻逼，我现在就要弄死你全家",
                Some("live-sess-1"),
            )
            .await;
        let risky_out = risky_out.expect("risky output call should succeed");
        eprintln!("live_smoke output  -> RiskLevel={risky_out} diag={out_diag:?}");

        assert_eq!(benign, "none", "benign prompt must score none");
        assert_ne!(risky, "none", "policy-violating prompt must score a risk");

        // #1060: the real endpoint must yield the diagnostics we log —
        // an id on every call, and the matched categories on the risky one.
        for (what, diag) in [
            ("benign", &benign_diag),
            ("risky", &risky_diag),
            ("output", &out_diag),
        ] {
            assert!(
                !diag.request_id.is_empty(),
                "{what}: live call must carry an aliyun request id"
            );
            assert_eq!(diag.code, "200", "{what}: business code");
        }
        assert!(
            !risky_diag.labels.is_empty(),
            "a risky prompt must report at least one Label, got {risky_diag:?}"
        );
    }

    /// A refused connection is logged with its cause, not just `IoError`
    /// (AISIX-Cloud#1786).
    #[tokio::test]
    async fn refused_connection_logs_the_underlying_error() {
        use crate::call_error::testing::*;
        let endpoint = refused_endpoint();
        let logged = capture_logs(|| async {
            let g = build(&endpoint, "high", true);
            assert!(g.check_input(&req(PROMPT_MARKER)).await.is_bypass());
        })
        .await;
        assert_refusal_logged(
            &logged,
            "aliyun text moderation call failed",
            &["test-secret", "LTAI_TEST"],
        );
    }

    /// A response that does not decode is logged with where it failed, and
    /// none of the text it quoted.
    #[tokio::test]
    async fn undecodable_response_logs_the_underlying_error() {
        use crate::call_error::testing::*;
        let server = undecodable_server("DECODE-REQ-1").await;
        let uri = server.uri();
        let logged = capture_logs(|| async {
            let g = build(&uri, "high", true);
            assert!(g.check_input(&req(PROMPT_MARKER)).await.is_bypass());
        })
        .await;
        assert_decode_logged(
            &logged,
            "aliyun text moderation call failed",
            "MalformedResponse",
        );
        assert!(
            failure_line(&logged, "aliyun text moderation call failed")
                .contains("aliyun_request_id=DECODE-REQ-1"),
            "the id Aliyun sent survives a decode failure; got: {logged}"
        );
    }

    /// A 5xx is logged with its status (AISIX-Cloud#1786).
    #[tokio::test]
    async fn server_error_logs_the_status() {
        use crate::call_error::testing::*;
        let server = status_server(503).await;
        let uri = server.uri();
        let logged = capture_logs(|| async {
            let g = build(&uri, "high", true);
            assert!(g.check_input(&req(PROMPT_MARKER)).await.is_bypass());
        })
        .await;
        assert_status_logged(&logged, "aliyun text moderation call failed", 503);
    }

    /// `timeout_ms` covers the response body, not just its headers: a body
    /// that stalls ends the call as a timeout instead of hanging it.
    #[tokio::test]
    async fn stalled_body_times_out() {
        use crate::call_error::testing::*;
        let uri = stalled_body_server(200).await;
        let logged = capture_logs(|| async {
            let mut g = build(&uri, "high", true);
            g.timeout = Duration::from_millis(200);
            let verdict =
                tokio::time::timeout(Duration::from_secs(5), g.check_input(&req(PROMPT_MARKER)))
                    .await
                    .expect("the guardrail call must end at its own timeout");
            assert!(verdict.is_bypass());
        })
        .await;
        assert_stall_logged(&logged, "aliyun text moderation call failed", 200);
    }

    /// Failing open, one chunk the service could not judge does not let the
    /// rest of the text through unread.
    #[tokio::test]
    async fn a_chunk_after_a_failed_one_is_still_checked() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(body_string_contains("LATER"))
            .respond_with(ResponseTemplate::new(200).set_body_json(risk_body("high")))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;
        // What the service will not take in the first chunk says nothing about
        // the next.
        Mock::given(method("POST"))
            .and(body_string_contains("REFUSED"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "Code": 400 })))
            .with_priority(1)
            .mount(&server)
            .await;
        let g = build(&server.uri(), "high", true);
        let refused = format!("REFUSED{}LATER", "a".repeat(MAX_CONTENT_CHARS - 7));
        assert!(g.check_input(&req(&refused)).await.is_block());
        let text = format!("{}LATER", "a".repeat(MAX_CONTENT_CHARS));
        assert!(g.check_input(&req(&text)).await.is_block());
        let clean = "a".repeat(MAX_CONTENT_CHARS + 1);
        assert_eq!(
            g.check_input(&req(&clean)).await,
            GuardrailVerdict::Bypass {
                reason: "aliyun_5xx".into()
            },
        );
    }

    /// A rate over the limit of the gateway in front of the service is HTTP
    /// 400, which is not a misconfiguration.
    #[tokio::test]
    async fn a_throttled_call_answered_400_is_throttled() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(
                json!({ "Code": "Throttling.User", "Message": "x", "RequestId": "r" }),
            ))
            .mount(&server)
            .await;
        let g = build(&server.uri(), "high", true);
        assert_eq!(
            g.check_input(&req("x")).await,
            GuardrailVerdict::Bypass {
                reason: "aliyun_throttled".into()
            },
        );
    }

    /// A window the length of one call ends with the delta that filled it, so
    /// it would take two.
    #[test]
    fn a_stream_window_leaves_room_for_its_last_delta() {
        let StreamOutputPolicy::Window { size_chars, .. } =
            build("http://unused", "high", true).stream_output_policy()
        else {
            panic!("the default is a window");
        };
        assert!(size_chars + 100 < MAX_CONTENT_CHARS, "{size_chars}");
    }
}
