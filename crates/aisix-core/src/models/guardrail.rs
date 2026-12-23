//! `Guardrail` entity — content-policy hooks the DP runs on every
//! chat request. The control plane (cp-api) writes these to etcd at
//! `/aisix/<env>/guardrails/<uuid>`; the DP loads them on watch and
//! the `aisix-proxy::ProxyState::guardrail_index` resolves the
//! applicable chain per request.
//!
//! P0b added `enforcement_mode` and `direction` columns
//! to the CP `guardrails` table. P0c wires them to the kine payload
//! and adds the `GuardrailAttachment` row type (`/aisix/<env>/guardrail_attachments/<uuid>`).
//! The outer `Guardrail` struct accepts but defaults the three new fields
//! so old kine rows (written before P0c CP lands) still parse.
//!
//! Two run sites per request (matches `aisix-guardrails::Guardrail`):
//!   * `input`  — runs before bridge dispatch; a block here means the
//!     prompt never reaches the upstream.
//!   * `output` — runs after the upstream response lands; a block
//!     here means the response never reaches the caller.
//!
//! Production keeps both sides on by default. The `hook_point` field
//! lets operators narrow a rule to just one side (e.g. a PII regex
//! that's expensive to run on long outputs).
//!
//! Rule kinds:
//!
//!   * `keyword` — literal/regex blocklist; runs entirely in DP
//!     process. Configured via `keyword.patterns` (list of
//!     `{ kind: "literal" | "regex", value: "..." }`).
//!   * `bedrock` — calls AWS Bedrock's `ApplyGuardrail` on input
//!     and/or output. The DP signs the call with SigV4 and maps
//!     `GUARDRAIL_INTERVENED` to a block (PRD-09c §6.7).
//!   * `azure_content_safety` — calls Azure AI Content Safety Prompt
//!     Shield (`/contentsafety/text:shieldPrompt`). Detects jailbreak
//!     and indirect injection attacks. P1 (PRD-09c §6 P1).
//!   * `aliyun_text_moderation` — calls Aliyun's content-safety
//!     guardrail (`TextModerationPlus` on `green-cip.<region>.aliyuncs.com`).
//!     Risk-level moderation on input (`llm_query_moderation`) and output
//!     (`llm_response_moderation`).
//!   * `pii` — in-process sensitive-data detection + redaction
//!     (built-in detectors + custom regex, `mask`/`block`).
//!   * `lakera` — calls Lakera Guard `/v2/guard`; injection/jailbreak
//!     blocks, PII-only detections mask via returned offsets.
//!   * `openai_moderation` — calls the OpenAI Moderation API;
//!     detection-only block.
//!   * `presidio` — self-hosted Presidio analyze→anonymize; per-entity
//!     `mask`/`block` + selectable anonymize operator.
//!   * `custom` — operator-supplied script run in a sandboxed engine in the
//!     DP process; reaches a screening service that speaks its own protocol
//!     without a separate adapter deployment. Detection-only.
//!
//! See `aisix-guardrails/src/keyword.rs` for the runtime semantics
//! the snapshot is parsed into.

use serde::{Deserialize, Serialize};

use crate::resource::Resource;

/// What part of the request lifecycle a guardrail inspects.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum GuardrailHookPoint {
    /// Run on the request payload before the upstream call.
    Input,
    /// Run on the upstream response before the cache write + render.
    Output,
    /// Run on both input and output.
    #[default]
    Both,
}

/// Which messages of a request an input guardrail considers — its window.
/// What the guardrail reads inside the window depends on its kind.
///
/// IDE and agent clients replay the whole conversation on every call, so a
/// rule that matched once keeps matching for the rest of the session even
/// after the offending message is long past. `LatestTurn` narrows every
/// input hook — the block check and the masking pass alike — to the part
/// of the conversation the model has not answered yet.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum GuardrailInputMessages {
    /// The window is the whole request: system, developer, user, assistant
    /// and tool messages alike.
    #[default]
    All,
    /// The window is only the messages after the last assistant message,
    /// with system and developer messages excluded — this turn's user
    /// messages together with the tool results answering them. That
    /// assistant message is looked for only before the request's final
    /// message other than a system or developer one, so a trailing
    /// assistant prefill stays inside the current turn. For a request
    /// carrying no assistant message, the window is the whole request
    /// apart from its system and developer messages. Messages the model has
    /// already replied to are neither screened nor rewritten.
    LatestTurn,
}

/// Literal or regular-expression pattern used by a keyword guardrail.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", content = "value", rename_all = "lowercase")]
pub enum KeywordPattern {
    /// Literal string to match.
    Literal(#[schemars(length(min = 1))] String),
    /// Regular expression pattern to match.
    Regex(#[schemars(length(min = 1))] String),
}

/// Config block for `kind: "keyword"`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct KeywordConfig {
    /// Blocklist patterns. An empty list is valid and allows every
    /// request, equivalent to `enabled: false`.
    pub patterns: Vec<KeywordPattern>,
}

/// AWS credentials for a Bedrock guardrail.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BedrockAWSCredentials {
    Static {
        /// AWS access key ID for static Bedrock guardrail credentials.
        #[schemars(length(min = 1))]
        access_key_id: String,
        /// AWS secret access key used to authenticate requests to Amazon
        /// Bedrock. The gateway does not log the plaintext value.
        #[schemars(length(min = 1))]
        secret_access_key: String,
        /// AWS session token that accompanies temporary access keys. The
        /// gateway does not log the plaintext value.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        session_token: Option<String>,
        /// ARN of an IAM role to assume with these credentials through
        /// `sts:AssumeRole`. The temporary credentials are refreshed before
        /// they expire. When the credentials already belong to this role,
        /// they are used as they are.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_arn: Option<String>,
        /// External ID the role's trust policy requires. Requires `role_arn`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        external_id: Option<String>,
        /// Session name for the assumed role. Requires `role_arn`. When
        /// omitted, the gateway generates one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_session_name: Option<String>,
    },
    /// A Bedrock API key, sent as a bearer token instead of a SigV4
    /// signature.
    ApiKey {
        /// Amazon Bedrock API key. The gateway does not log the plaintext
        /// value.
        #[schemars(length(min = 1))]
        api_key: String,
    },
    /// Credentials from the gateway's own AWS environment: environment
    /// variables, web identity (for example IRSA on EKS), the ECS
    /// container credentials endpoint, or the EC2 instance profile.
    /// Temporary credentials are refreshed before they expire.
    DefaultChain {
        /// ARN of an IAM role to assume with these credentials through
        /// `sts:AssumeRole`. The temporary credentials are refreshed before
        /// they expire. When the credentials already belong to this role,
        /// they are used as they are.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_arn: Option<String>,
        /// External ID the role's trust policy requires. Requires `role_arn`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        external_id: Option<String>,
        /// Session name for the assumed role. Requires `role_arn`. When
        /// omitted, the gateway generates one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_session_name: Option<String>,
    },
}

/// Per-guardrail latency policy for `kind: "bedrock"`. Serial mode waits
/// for the guardrail response; timed mode aborts at `timeout_ms` and applies
/// `fail_open`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum BedrockLatencyMode {
    Serial,
    Timed {
        /// Maximum time in milliseconds to wait for the Bedrock guardrail response.
        #[schemars(range(min = 100, max = 5000))]
        timeout_ms: u32,
    },
}

/// Config block for `kind: "azure_content_safety"`. Calls Azure AI
/// Content Safety Prompt Shield API to detect jailbreak and indirect
/// injection attacks.
///
/// The control plane delivers `api_key` to the gateway decrypted, so the
/// gateway always holds plaintext in memory. The key is never logged.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AzureContentSafetyConfig {
    /// Azure Cognitive Services resource endpoint, e.g.
    /// `https://my-resource.cognitiveservices.azure.com`.
    /// The gateway appends `/contentsafety/text:shieldPrompt?api-version=2024-09-01`.
    #[schemars(length(min = 1))]
    pub endpoint: String,
    /// Azure subscription key sent with the `Ocp-Apim-Subscription-Key` header. Delivered to
    /// the gateway decrypted. Plaintext is held in memory only and is not logged.
    #[schemars(length(min = 1))]
    pub api_key: String,
    /// HTTP call timeout in milliseconds. A value of `0` triggers the timeout immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Fail-open policy for the output hook. When disabled (the default), an
    /// Azure outage blocks model output instead of releasing unscanned content.
    /// The input hook continues to use the top-level `fail_open` policy.
    #[serde(default)]
    pub output_fail_open: bool,
}

fn default_acs_timeout_ms() -> u32 {
    5_000
}

/// Config block for `kind: "azure_content_safety_text_moderation"`. Calls
/// Azure AI Content Safety `text:analyze` for category-severity and blocklist
/// moderation on input and/or output, including streaming output.
///
/// Reuses the P1 connection block (endpoint + api_key + timeout_ms). cp-api
/// projects only operator-set fields (omitempty), so every optional field
/// carries a serde default matching the cp-api validator's documented
/// default. Only `api_key` is a secret (the control plane delivers it
/// to the gateway decrypted). Every other field travels in the clear.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AzureContentSafetyTextModerationConfig {
    /// Azure Cognitive Services resource endpoint. The gateway appends
    /// `/contentsafety/text:analyze?api-version=2024-09-01`.
    #[schemars(length(min = 1))]
    pub endpoint: String,
    /// Azure subscription key sent with the `Ocp-Apim-Subscription-Key` header. Plaintext is held in
    /// memory only and is not logged.
    #[schemars(length(min = 1))]
    pub api_key: String,
    /// HTTP call timeout in milliseconds. `fail_open` and `output_fail_open`
    /// govern the verdict when it elapses. A value of `0` triggers the timeout
    /// immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,

    // --- moderation parameters ---
    /// Severity scale used for Azure category scores. The four-level scale
    /// returns even severities; the eight-level scale returns every integer
    /// severity.
    #[serde(default = "default_acs_output_type")]
    pub output_type: String,
    /// Categories to analyze.
    #[serde(default = "default_acs_categories")]
    pub categories: Vec<String>,
    /// General severity threshold. A category at or above it blocks.
    #[serde(default = "default_acs_severity_threshold")]
    #[schemars(range(max = 7))]
    pub severity_threshold: u8,
    /// Per-category threshold overrides. These take precedence over the general threshold.
    #[serde(default)]
    pub severity_threshold_by_category: std::collections::BTreeMap<String, u8>,
    /// Azure CS blocklist names to match against.
    #[serde(default)]
    pub blocklist_names: Vec<String>,
    /// Forwarded to Azure's `haltOnBlocklistHit`.
    #[serde(default)]
    pub halt_on_blocklist_hit: bool,
    /// Input-hook text selection. The default scans user messages only; the
    /// alternate mode includes all message content. Ignored on the output hook.
    #[serde(default = "default_acs_text_source")]
    pub text_source: String,

    // --- streaming-output controls (consumed by aisix-proxy build_sse_stream) ---
    /// Streaming output moderation mode: sliding-window incremental release
    /// or whole-response hold-back.
    #[serde(default = "default_acs_stream_processing_mode")]
    pub stream_processing_mode: String,
    /// Sliding-window size in characters for window mode.
    #[serde(default = "default_acs_window_size")]
    #[schemars(range(min = 1, max = 10_000))]
    pub window_size: u32,
    /// Chars carried between windows so a span split across a boundary is still caught.
    #[serde(default = "default_acs_window_overlap_size")]
    pub window_overlap_size: u32,
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies. In `buffer_full` mode it caps the
    /// whole response, which is held until it is scanned. In `window` mode it
    /// caps the tool calls' names and arguments, which are kept to the end
    /// of the response so that every window scan reads them, and, when a
    /// `pii` row
    /// or an `aliyun_ai_guardrail` or `custom` row (both can mask) in
    /// `window` mode also applies, everything the relay still holds: text
    /// not yet released, including text still waiting for a window scan,
    /// and the tool calls, which are then held until the response ends.
    /// Text held only for rows that block is otherwise not capped: each such
    /// row scans its own `window_size`, and the text goes out once every row
    /// has scanned it. The exception is while a tool call's arguments are
    /// still streaming (they do not parse yet): the output behind such a call
    /// waits for it to complete, and everything held then counts against the
    /// cap, less the held arguments of the calls still streaming, which the
    /// cap on tool calls bounds. On a passthrough route the cap
    /// applies to everything held, in either mode.
    /// One cap applies per request, taken from the output guardrails that
    /// can block or mask (a row with `enforcement_mode: monitor` sets none):
    /// when any of them holds the whole response — a row in `buffer_full`
    /// mode, or a kind that always does (`lakera`, `presidio`, `semantic`,
    /// and, at a fixed 262,144 bytes and always fail-closed, `keyword`,
    /// `bedrock`, `azure_content_safety` and `openai_moderation`) — the
    /// smallest `max_buffer_bytes` among those
    /// rows applies and the `window` rows' caps do not; otherwise the
    /// smallest among the `window` rows applies. Past the cap the response is
    /// refused, unless every one of those rows sets `on_buffer_exceeded` to
    /// `fail_open`; then what is held and the rest of the response go out
    /// with no further output scan and unmasked — except in `window` mode
    /// with only blocking rows, outside passthrough routes, where the tool
    /// calls already complete and the tool calls' names and arguments within
    /// the cap are scanned at once, text is still scanned by window, and only
    /// the names and arguments past the cap go out unscanned (a call cut off
    /// there is treated as read; its later pieces go out as they arrive,
    /// behind any text still waiting for its window scan).
    /// Counts the assistant text, tool calls and
    /// reasoning that are held; SSE and JSON framing is not counted. Wherever
    /// the cap applies, the raw bytes held, framing included, are bounded as
    /// well, at 128 times the cap (with extra room on some routes for frames
    /// that carry tool-call arguments or generated images), so that frames
    /// carrying little or no content cannot hold memory without limit; crossing
    /// that bound counts as crossing the cap.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
    /// Fail-open policy for the output hook. When disabled, an Azure outage does not release unscanned model output.
    #[serde(default)]
    pub output_fail_open: bool,
}

fn default_acs_output_type() -> String {
    "FourSeverityLevels".to_owned()
}

fn default_acs_categories() -> Vec<String> {
    vec![
        "Hate".to_owned(),
        "Sexual".to_owned(),
        "SelfHarm".to_owned(),
        "Violence".to_owned(),
    ]
}

fn default_acs_severity_threshold() -> u8 {
    2
}

fn default_acs_text_source() -> String {
    "concatenate_user_content".to_owned()
}

fn default_acs_stream_processing_mode() -> String {
    "window".to_owned()
}

fn default_acs_window_size() -> u32 {
    10_000
}

fn default_acs_window_overlap_size() -> u32 {
    256
}

fn default_acs_max_buffer_bytes() -> u64 {
    262_144
}

fn default_acs_on_buffer_exceeded() -> String {
    "fail_closed".to_owned()
}

/// Config block for `kind: "aliyun_text_moderation"`. Calls Aliyun's
/// content-safety guardrail (`TextModerationPlus`, action version
/// `2022-03-02`) on the `green-cip.<region>.aliyuncs.com` endpoint for
/// category-risk moderation on input and/or output (including streaming
/// output.
///
/// The input hook uses the `llm_query_moderation` service code, the
/// output hook `llm_response_moderation`. Aliyun grades each call with a
/// `RiskLevel` (`none`/`low`/`medium`/`high`). The DP blocks when the
/// returned level reaches `risk_level_threshold`.
///
/// Only `access_key_secret` is a secret (the control plane delivers it to the
/// gateway decrypted. It is plaintext in gateway memory only and never logged).
/// Every other field travels in the clear.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AliyunTextModerationConfig {
    /// Aliyun region the guardrail lives in, e.g. `cn-shanghai`. The gateway
    /// builds the endpoint `https://green-cip.<region>.aliyuncs.com`.
    #[schemars(length(min = 1))]
    pub region: String,
    /// Explicit endpoint override as a full URL with no trailing slash. When set, it takes precedence over `region`.
    #[serde(default)]
    #[schemars(length(min = 1))]
    pub endpoint: Option<String>,
    /// Aliyun AccessKey ID.
    #[schemars(length(min = 1))]
    pub access_key_id: String,
    /// Aliyun AccessKey secret. Delivered to the gateway decrypted. Plaintext
    /// is held in memory only and is not logged. Used to sign the request.
    #[schemars(length(min = 1))]
    pub access_key_secret: String,
    /// Minimum risk level that triggers a block. A returned level at or above
    /// this threshold blocks.
    #[serde(default = "default_aliyun_risk_level_threshold")]
    pub risk_level_threshold: String,
    /// HTTP call timeout in milliseconds. `fail_open` and `output_fail_open`
    /// govern the verdict when it elapses. A value of `0` triggers the timeout
    /// immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Fail-open policy for the output hook. When disabled, an Aliyun outage does not release unscanned model output.
    #[serde(default)]
    pub output_fail_open: bool,

    // --- streaming-output controls (consumed by aisix-proxy build_sse_stream) ---
    /// Streaming output moderation mode: sliding-window incremental release
    /// or whole-response hold-back.
    #[serde(default = "default_acs_stream_processing_mode")]
    pub stream_processing_mode: String,
    /// Sliding-window size in characters when window mode is used. Aliyun limits each `llm_response_moderation` call to 2,000 characters.
    #[serde(default = "default_aliyun_window_size")]
    #[schemars(range(min = 1, max = 2_000))]
    pub window_size: u32,
    /// Chars carried between windows so a span split across a boundary is still caught.
    #[serde(default = "default_aliyun_window_overlap_size")]
    pub window_overlap_size: u32,
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies. In `buffer_full` mode it caps the
    /// whole response, which is held until it is scanned. In `window` mode it
    /// caps the tool calls' names and arguments, which are kept to the end
    /// of the response so that every window scan reads them, and, when a
    /// `pii` row
    /// or an `aliyun_ai_guardrail` or `custom` row (both can mask) in
    /// `window` mode also applies, everything the relay still holds: text
    /// not yet released, including text still waiting for a window scan,
    /// and the tool calls, which are then held until the response ends.
    /// Text held only for rows that block is otherwise not capped: each such
    /// row scans its own `window_size`, and the text goes out once every row
    /// has scanned it. The exception is while a tool call's arguments are
    /// still streaming (they do not parse yet): the output behind such a call
    /// waits for it to complete, and everything held then counts against the
    /// cap, less the held arguments of the calls still streaming, which the
    /// cap on tool calls bounds. On a passthrough route the cap
    /// applies to everything held, in either mode.
    /// One cap applies per request, taken from the output guardrails that
    /// can block or mask (a row with `enforcement_mode: monitor` sets none):
    /// when any of them holds the whole response — a row in `buffer_full`
    /// mode, or a kind that always does (`lakera`, `presidio`, `semantic`,
    /// and, at a fixed 262,144 bytes and always fail-closed, `keyword`,
    /// `bedrock`, `azure_content_safety` and `openai_moderation`) — the
    /// smallest `max_buffer_bytes` among those
    /// rows applies and the `window` rows' caps do not; otherwise the
    /// smallest among the `window` rows applies. Past the cap the response is
    /// refused, unless every one of those rows sets `on_buffer_exceeded` to
    /// `fail_open`; then what is held and the rest of the response go out
    /// with no further output scan and unmasked — except in `window` mode
    /// with only blocking rows, outside passthrough routes, where the tool
    /// calls already complete and the tool calls' names and arguments within
    /// the cap are scanned at once, text is still scanned by window, and only
    /// the names and arguments past the cap go out unscanned (a call cut off
    /// there is treated as read; its later pieces go out as they arrive,
    /// behind any text still waiting for its window scan).
    /// Counts the assistant text, tool calls and
    /// reasoning that are held; SSE and JSON framing is not counted. Wherever
    /// the cap applies, the raw bytes held, framing included, are bounded as
    /// well, at 128 times the cap (with extra room on some routes for frames
    /// that carry tool-call arguments or generated images), so that frames
    /// carrying little or no content cannot hold memory without limit; crossing
    /// that bound counts as crossing the cap.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
}

fn default_aliyun_risk_level_threshold() -> String {
    "high".to_owned()
}

/// Config block for `kind: "aliyun_ai_guardrail"`. Calls Aliyun's AI
/// Guardrails product (AI 安全护栏, action `MultiModalGuard`, version
/// `2022-03-02`) on the `green-cip.<region>.aliyuncs.com` endpoint for
/// policy-driven moderation on input and/or output (including streaming
/// output).
///
/// A DIFFERENT Aliyun product from `aliyun_text_moderation`
/// (TextModerationPlus / Content Moderation): AI Guardrails is activated,
/// billed, and policy-configured separately (commodity
/// `lvwang_guardrail_public_cn`), and its calls appear in the AI
/// Guardrails console. The input hook uses the `query_security_check_pro`
/// service code (`query_security_check` at `service_level: "basic"`), the
/// output hook `response_security_check_pro` / `response_security_check`.
///
/// Verdicts follow the returned `Data.Suggestion`, which Aliyun computes
/// from the check/block policies configured in its console — there is no
/// local risk threshold. `block` blocks; anything else passes (detection
/// detail lands in logs/telemetry).
///
/// Only `access_key_secret` is a secret (the control plane delivers it to the
/// gateway decrypted. It is plaintext in gateway memory only and never logged).
/// Every other field travels in the clear.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AliyunAiGuardrailConfig {
    /// Aliyun region the guardrail lives in, e.g. `cn-shanghai`. The gateway
    /// builds the endpoint `https://green-cip.<region>.aliyuncs.com`.
    #[schemars(length(min = 1))]
    pub region: String,
    /// Explicit endpoint override as a full URL with no trailing slash. When set, it takes precedence over `region`.
    #[serde(default)]
    #[schemars(length(min = 1))]
    pub endpoint: Option<String>,
    /// Aliyun AccessKey ID.
    #[schemars(length(min = 1))]
    pub access_key_id: String,
    /// Aliyun AccessKey secret. Delivered to the gateway decrypted. Plaintext
    /// is held in memory only and is not logged. Used to sign the request.
    #[schemars(length(min = 1))]
    pub access_key_secret: String,
    /// Which AI Guardrails service tier to call: `pro` uses
    /// `query_security_check_pro` / `response_security_check_pro`, `basic`
    /// uses `query_security_check` / `response_security_check`. Must match
    /// the tier activated on the Aliyun account.
    #[serde(default = "default_aliyun_aig_service_level")]
    pub service_level: String,
    /// HTTP call timeout in milliseconds. `fail_open` and `output_fail_open`
    /// govern the verdict when it elapses. A value of `0` triggers the timeout
    /// immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Fail-open policy for the output hook. When disabled, an Aliyun outage does not release unscanned model output.
    #[serde(default)]
    pub output_fail_open: bool,

    // --- streaming-output controls (consumed by aisix-proxy build_sse_stream) ---
    /// Streaming output moderation mode: sliding-window incremental release
    /// or whole-response hold-back.
    #[serde(default = "default_acs_stream_processing_mode")]
    pub stream_processing_mode: String,
    /// Sliding-window size in characters when window mode is used. Aliyun limits each MultiModalGuard call to 2,000 characters of text.
    #[serde(default = "default_aliyun_window_size")]
    #[schemars(range(min = 1, max = 2_000))]
    pub window_size: u32,
    /// Chars carried between windows so a span split across a boundary is still caught.
    #[serde(default = "default_aliyun_window_overlap_size")]
    pub window_overlap_size: u32,
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies. In `buffer_full` mode it caps the
    /// whole response, which is held until it is scanned. In `window` mode it
    /// caps everything the relay still holds: text not yet released,
    /// including text still waiting for a window scan (this row also holds
    /// the last `window_overlap_size` characters of each window until its
    /// next window has scanned them, so that its mask can still replace
    /// them), and the tool-call arguments, which are held until the response
    /// ends. On a
    /// passthrough route the cap applies to everything held, in either mode.
    /// One cap applies per request, taken from the output guardrails that
    /// can block or mask (a row with `enforcement_mode: monitor` sets none):
    /// when any of them holds the whole response — a row in `buffer_full`
    /// mode, or a kind that always does (`lakera`, `presidio`, `semantic`,
    /// and, at a fixed 262,144 bytes and always fail-closed, `keyword`,
    /// `bedrock`, `azure_content_safety` and `openai_moderation`) — the
    /// smallest `max_buffer_bytes` among those
    /// rows applies and the `window` rows' caps do not; otherwise the
    /// smallest among the `window` rows applies. Past the cap the response is
    /// refused, unless every one of those rows sets `on_buffer_exceeded` to
    /// `fail_open`; then what is held and the rest of the response go out
    /// with no further output scan and unmasked — except in `window` mode
    /// with only blocking rows, outside passthrough routes, where the tool
    /// calls already complete and the tool calls' names and arguments within
    /// the cap are scanned at once, text is still scanned by window, and only
    /// the names and arguments past the cap go out unscanned (a call cut off
    /// there is treated as read; its later pieces go out as they arrive,
    /// behind any text still waiting for its window scan).
    /// Counts the assistant text, tool calls and
    /// reasoning that are held; SSE and JSON framing is not counted. Wherever
    /// the cap applies, the raw bytes held, framing included, are bounded as
    /// well, at 128 times the cap (with extra room on some routes for frames
    /// that carry tool-call arguments or generated images), so that frames
    /// carrying little or no content cannot hold memory without limit; crossing
    /// that bound counts as crossing the cap.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
}

fn default_aliyun_aig_service_level() -> String {
    "pro".to_owned()
}

/// One built-in detector selection for `kind: "pii"`. The `type` names the
/// detector to enable; `action` optionally overrides the guardrail-level
/// `default_action` for this detector only.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct PiiDetectorConfig {
    /// Built-in detector to enable for this PII guardrail entry.
    ///
    /// `api_key` matches every credential format that a `secret_*` detector
    /// matches, plus API keys with an `sk-` prefix and no service-specific
    /// marker. Text that more than one enabled detector matches is masked
    /// once and counted under the first of them in this order: the detectors
    /// that need a nearby keyword (listed below), then the others in the
    /// order of `detectors`, then custom patterns, and `api_key` last.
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
    #[schemars(length(min = 1))]
    pub detector_type: String,
    /// Per-detector action override. Falls back to the guardrail's
    /// `default_action` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
}

/// One operator-supplied regex detector for `kind: "pii"`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct PiiCustomPattern {
    /// Detector name surfaced in the mask token (`[<NAME>_REDACTED]`),
    /// telemetry counts, and block reasons. Never the matched value.
    #[schemars(length(min = 1, max = 64))]
    pub name: String,
    /// Regular expression AISIX compiles when building the guardrail chain.
    /// An invalid pattern makes AISIX log and skip the guardrail.
    ///
    /// When the expression declares at least one capture group, a `mask`
    /// action rewrites only the first capture group of each match and keeps
    /// the rest of the match unchanged. Use this to replace a value while
    /// preserving its surrounding key or label, for example
    /// `"version"\s*:\s*"([^"]*)"`. Without capture groups, the whole match
    /// is rewritten.
    #[schemars(length(min = 1))]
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
    #[schemars(length(max = 256))]
    pub replacement: Option<String>,
}

/// Config block for `kind: "pii"`. Built-in sensitive-data detection and
/// redaction. AISIX evaluates built-in detectors and custom regex patterns
/// inside the gateway. Each detector can mask the matched span and let traffic
/// continue, or block the request or response according to the row's
/// `hook_point`.
///
/// `mask` rewrites each matched span to `[<DETECTOR>_REDACTED]` and lets the
/// request/response continue; `block` rejects with the standard 422
/// content-filter envelope. Matched values never appear in logs, telemetry,
/// or error envelopes — only detector names and match counts do.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct PiiConfig {
    /// Built-in detectors to enable. The resource schema rejects unknown
    /// detector ids, so a typo cannot silently disable the policy.
    #[serde(default)]
    pub detectors: Vec<PiiDetectorConfig>,
    /// Operator-supplied regex detectors, evaluated after the built-ins.
    #[serde(default)]
    pub custom_patterns: Vec<PiiCustomPattern>,
    /// Action for detectors that do not set their own override.
    #[serde(default = "default_pii_action")]
    pub default_action: String,

    // --- streaming-output controls (consumed by aisix-proxy) ---
    /// Streaming output mode. `window` releases a streamed response in
    /// windows as each scans clean, and holds back the end of each window
    /// that a detector could still match once more text arrives; `buffer_full`
    /// holds the whole response until it is scanned.
    #[serde(default = "default_pii_stream_processing_mode")]
    pub stream_processing_mode: String,
    /// Window size in characters for `window` mode.
    #[serde(default = "default_pii_window_size")]
    #[schemars(range(min = 1))]
    pub window_size: u32,
    /// Characters at the end of each window that are held back and scanned
    /// again with the next window in `window` mode, so a match split across
    /// windows is masked or blocked whole. A custom pattern whose match is
    /// longer than this can be released in part before it is complete.
    #[serde(default = "default_pii_window_overlap_size")]
    pub window_overlap_size: u32,
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies. In `buffer_full` mode it caps the
    /// whole response, which is held until it is scanned. In `window` mode it
    /// caps the text not yet released — text still waiting for its window
    /// scan, and the end of each window, held back and scanned again with
    /// the next one — and the tool-call arguments,
    /// which are held until the response ends.
    /// One cap applies per request, taken from the output guardrails that
    /// can block or mask (a row with `enforcement_mode: monitor` sets none):
    /// when any of them holds the whole response — a row in `buffer_full`
    /// mode, or a kind that always does (`lakera`, `presidio`, `semantic`,
    /// and, at a fixed 262,144 bytes and always fail-closed, `keyword`,
    /// `bedrock`, `azure_content_safety` and `openai_moderation`) — the
    /// smallest `max_buffer_bytes` among those
    /// rows applies and the `window` rows' caps do not; otherwise the
    /// smallest among the `window` rows applies. Past the cap the response is
    /// refused, unless every one of those rows sets `on_buffer_exceeded` to
    /// `fail_open`; then what is held and the rest of the response go out
    /// with no further output scan and unmasked — except in `window` mode
    /// with only blocking rows, outside passthrough routes, where the tool
    /// calls already complete and the tool calls' names and arguments within
    /// the cap are scanned at once, text is still scanned by window, and only
    /// the names and arguments past the cap go out unscanned (a call cut off
    /// there is treated as read; its later pieces go out as they arrive,
    /// behind any text still waiting for its window scan).
    /// Counts the assistant text, tool calls and
    /// reasoning that are held; SSE and JSON framing is not counted. Wherever
    /// the cap applies, the raw bytes held, framing included, are bounded as
    /// well, at 128 times the cap (with extra room on some routes for frames
    /// that carry tool-call arguments or generated images), so that frames
    /// carrying little or no content cannot hold memory without limit; crossing
    /// that bound counts as crossing the cap.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
}

fn default_pii_action() -> String {
    "mask".to_owned()
}

fn default_pii_stream_processing_mode() -> String {
    "window".to_owned()
}

fn default_pii_window_size() -> u32 {
    256
}

fn default_pii_window_overlap_size() -> u32 {
    64
}

fn default_aliyun_window_size() -> u32 {
    2_000
}

fn default_aliyun_window_overlap_size() -> u32 {
    128
}

/// Config block for `kind: "bedrock"`. The DP builds an
/// `aisix-guardrails::BedrockGuardrail` from this and dispatches
/// `ApplyGuardrail` on every governed request.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct BedrockConfig {
    /// Guardrail identifier issued by the AWS console.
    #[schemars(length(min = 1, max = 64))]
    pub guardrail_id: String,
    /// Version label: `DRAFT`, `1`, `2`, ...
    #[schemars(length(min = 1, max = 16))]
    pub guardrail_version: String,
    /// AWS region for the Bedrock endpoint, such as `us-east-1`.
    #[schemars(length(min = 1))]
    pub region: String,
    /// IAM credentials for Bedrock requests.
    pub aws_credentials: BedrockAWSCredentials,
    /// Bedrock guardrail latency policy. Timed mode caps wait time with `timeout_ms`.
    pub latency_mode: BedrockLatencyMode,
    /// Fail-open policy for the output hook. When disabled (the default), a
    /// Bedrock outage blocks model output instead of releasing unscanned content.
    /// The input hook continues to use the top-level `fail_open` policy.
    #[serde(default)]
    pub output_fail_open: bool,
}

/// Config block for `kind: "lakera"`. Calls Lakera Guard
/// (`POST {endpoint}/v2/guard`) with conversation text and translates the
/// screening result into a verdict. Prompt-injection, jailbreak, and content
/// detections block traffic. Detections that involve only PII mask the detected
/// spans using the offsets Lakera returns and let traffic continue.
///
/// The `api_key` is stored encrypted and decrypted only when the
/// configuration is applied; the plaintext is held in memory only and is
/// never logged.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct LakeraConfig {
    /// Lakera API key sent as a `Authorization: Bearer` header. Delivered
    /// to the gateway decrypted. Plaintext is held in memory only and is not logged.
    #[schemars(length(min = 1))]
    pub api_key: String,
    /// Endpoint override, e.g. a regional or self-hosted Lakera deployment.
    /// The gateway appends `/v2/guard`. Defaults to `https://api.lakera.ai`.
    #[serde(default)]
    #[schemars(length(min = 1))]
    pub endpoint: Option<String>,
    /// Lakera project whose policy applies (`project-...`). Omitted → the
    /// account's default policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub project_id: Option<String>,
    /// HTTP call timeout in milliseconds. `fail_open` and `output_fail_open`
    /// govern the verdict when it elapses. A value of `0` triggers the timeout
    /// immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Fail-open policy for the output hook. When disabled (the default), a
    /// Lakera outage blocks model output instead of releasing unscanned content.
    /// The input hook continues to use the top-level `fail_open` policy.
    #[serde(default)]
    pub output_fail_open: bool,

    // --- streaming-output controls (consumed by aisix-proxy) ---
    // kind=lakera does not moderate a stream by window, so it always uses
    // the buffer_full policy on the output hook.
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies. Counts assistant text, reasoning,
    /// and tool calls; SSE and JSON framing is not counted. Wherever the cap
    /// applies, the raw bytes held, framing included, are bounded as well, at
    /// 128 times the cap (with extra room on some routes for frames that carry
    /// tool-call arguments or generated images), so that frames carrying little
    /// or no content cannot hold memory without limit; crossing that bound
    /// counts as crossing the cap.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
}

/// Config block for `kind: "openai_moderation"`. Calls the OpenAI Moderation
/// API (`POST {endpoint}/moderations`) and blocks when the provider flags
/// content or when configured category thresholds are reached. This guardrail
/// is detection-only and never rewrites content. Monitor-before-enforce comes
/// from the row's `enforcement_mode`.
///
/// The `api_key` is stored encrypted and decrypted only when the
/// configuration is applied; the plaintext is held in memory only and is
/// never logged.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct OpenaiModerationConfig {
    /// OpenAI API key sent as a `Authorization: Bearer` header. Delivered
    /// to the gateway decrypted. Plaintext is held in memory only and is not logged.
    #[schemars(length(min = 1))]
    pub api_key: String,
    /// Endpoint override, such as an Azure OpenAI deployment. AISIX appends
    /// `/moderations`. Defaults to `https://api.openai.com/v1`.
    #[serde(default)]
    #[schemars(length(min = 1))]
    pub endpoint: Option<String>,
    /// Moderation model sent to the provider. The default is
    /// `omni-moderation-latest`; provider model names are not restricted by
    /// AISIX.
    #[serde(default = "default_openai_moderation_model")]
    #[schemars(length(min = 1))]
    pub model: String,
    /// Per-category score thresholds, e.g. `{"violence": 0.5}`. When set,
    /// only the listed categories are enforced and a category blocks when
    /// its score reaches the threshold. When empty (the default), the
    /// provider's `flagged` decision determines whether to block.
    #[serde(default)]
    pub category_thresholds: std::collections::BTreeMap<String, f64>,
    /// HTTP call timeout in milliseconds. `fail_open` and `output_fail_open`
    /// govern the verdict when it elapses. A value of `0` triggers the timeout
    /// immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Fail-open policy for the output hook. When disabled (the default), an
    /// OpenAI outage blocks model output instead of releasing unscanned content.
    /// The input hook continues to use the top-level `fail_open` policy.
    #[serde(default)]
    pub output_fail_open: bool,
}

fn default_openai_moderation_model() -> String {
    "omni-moderation-latest".to_owned()
}

/// One entity selection for `kind: "presidio"`. The `type` names a Presidio
/// entity (`EMAIL_ADDRESS`, `PHONE_NUMBER`, `PERSON`, `CREDIT_CARD`, …);
/// `action` optionally overrides the guardrail-level `default_action` for
/// this entity only — the same per-detector shape as `kind: "pii"`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct PresidioEntityConfig {
    /// Presidio entity type, e.g. `EMAIL_ADDRESS`, `PERSON`, `US_SSN`.
    #[serde(rename = "type")]
    #[schemars(length(min = 1))]
    pub entity_type: String,
    /// Per-entity action override. Falls back to the guardrail's
    /// `default_action` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
}

/// Config block for `kind: "presidio"`. Calls a customer-run Presidio
/// analyzer to find PII entities and, when the effective action is
/// `mask`, calls the anonymizer to rewrite text before traffic continues.
/// `block` rejects with the standard 422 content-filter envelope.
///
/// vs. the built-in `kind: "pii"`: Presidio adds NER/ML entities a regex
/// cannot express (`PERSON`, `LOCATION`, `NRP`, …), a self-hosted
/// compliance posture, and selectable anonymize operators. No vendor secret:
/// both URLs point at customer-run containers.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct PresidioConfig {
    /// Presidio analyzer base URL, e.g. `http://presidio-analyzer:3000`.
    /// The gateway appends `/analyze`.
    #[schemars(length(min = 1))]
    pub analyzer_url: String,
    /// Presidio anonymizer base URL, e.g. `http://presidio-anonymizer:3000`.
    /// The gateway appends `/anonymize`. Only called when a detected
    /// entity's effective action is `mask`.
    #[schemars(length(min = 1))]
    pub anonymizer_url: String,
    /// Entities to detect. Empty (the default) analyzes with Presidio's
    /// full recognizer set and applies `default_action` to every hit.
    #[serde(default)]
    pub entities: Vec<PresidioEntityConfig>,
    /// Action for entities that do not set their own override.
    #[serde(default = "default_pii_action")]
    pub default_action: String,
    /// Anonymize operator applied to masked entities.
    #[serde(default = "default_presidio_operator")]
    pub operator: String,
    /// Analyzer language code.
    #[serde(default = "default_presidio_language")]
    #[schemars(length(min = 1))]
    pub language: String,
    /// Minimum analyzer confidence for a hit to count. Omitted → every
    /// result the analyzer returns counts (Presidio's own per-recognizer
    /// defaults apply).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub score_threshold: Option<f64>,
    /// HTTP call timeout in milliseconds, applied per analyzer/anonymizer
    /// call. `fail_open` and `output_fail_open` govern the verdict when it
    /// elapses. A value of `0` triggers the timeout immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Fail-open policy for the output hook. When disabled (the default), a
    /// Presidio outage blocks model output instead of releasing unscanned content.
    /// The input hook continues to use the top-level `fail_open` policy.
    #[serde(default)]
    pub output_fail_open: bool,

    // --- streaming-output controls (consumed by aisix-proxy) ---
    // kind=presidio does not moderate a stream by window, so it always
    // uses the buffer_full policy on the output hook.
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies. Counts assistant text, reasoning,
    /// and tool calls; SSE and JSON framing is not counted. Wherever the cap
    /// applies, the raw bytes held, framing included, are bounded as well, at
    /// 128 times the cap (with extra room on some routes for frames that carry
    /// tool-call arguments or generated images), so that frames carrying little
    /// or no content cannot hold memory without limit; crossing that bound
    /// counts as crossing the cap.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
}

fn default_presidio_operator() -> String {
    "replace".to_owned()
}

fn default_presidio_language() -> String {
    "en".to_owned()
}

/// Config block for `kind: "semantic"`. Embedding-similarity screening
/// against operator-supplied EXAMPLE texts: each candidate text is
/// embedded with `embedding_model` and scored (cosine) against the
/// `deny_examples` and `allow_examples` prototypes. A text that clears
/// `deny_threshold` against any deny example blocks; when
/// `allow_examples` is non-empty, a text that clears NO allow example
/// blocks as well. Deny wins over allow.
///
/// The kind is direction-neutral — `hook_point` decides whether the
/// request, the response, or both are screened, and the same example
/// lists apply to whichever hooks run. Two directions that need
/// DIFFERENT examples are two guardrail rows, not one row with nested
/// per-direction blocks.
///
/// This guardrail calls an `embedding`-kind Model through the gateway's
/// provider bridges, so it is available on every node but costs one
/// upstream embedding call per screened text (example prototypes are
/// embedded once and cached).
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct SemanticConfig {
    /// Alias of an `embedding`-kind Model used to embed both the
    /// examples and the screened text. Must resolve in the same
    /// environment as this guardrail.
    ///
    /// Defaulted at the TYPE level and required by the strict write
    /// schema instead: a row the loader cannot deserialize is skipped
    /// whole, and a screening row that vanishes is a guardrail that
    /// stopped screening. Empty resolves to nothing, so the row degrades
    /// per `fail_open` — fail-closed by default — rather than
    /// disappearing.
    #[serde(default)]
    #[schemars(length(min = 1))]
    pub embedding_model: String,
    /// Resource id of the `embedding`-kind Model used to embed both the
    /// examples and the screened text. Present, it is authoritative and
    /// `embedding_model` is ignored: the id is resolved against the models
    /// in the current configuration, so renaming that model keeps this row
    /// screening with it and needs no edit here. An id resolving to no
    /// model is an embedder that cannot be resolved, exactly as an
    /// `embedding_model` naming no model is — the row degrades per
    /// `fail_open`, fail-closed by default.
    ///
    /// Defaulted at the type level for the same reason `embedding_model`
    /// is: the strict write schema requires one of the two, the read path
    /// requires neither, and a screening row that fails to load is
    /// fail-OPEN.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub embedding_model_id: Option<String>,
    /// Example texts whose meaning must be REFUSED. A screened text
    /// scoring at or above `deny_threshold` against any of them blocks.
    #[serde(default)]
    #[schemars(length(max = 100))]
    pub deny_examples: Vec<String>,
    /// Example texts whose meaning is PERMITTED. When non-empty, a
    /// screened text that clears none of them blocks — an allow-list
    /// narrows traffic to the listed topics. Empty (the default) means
    /// "no allow-list": only `deny_examples` can block.
    #[serde(default)]
    #[schemars(length(max = 100))]
    pub allow_examples: Vec<String>,
    /// Cosine-similarity threshold for `deny_examples`, in `[-1, 1]`.
    /// Lower it to block more. Required whenever `deny_examples` is
    /// non-empty.
    ///
    /// There is no portable value. Cosine scores are not comparable
    /// across embedding models — the same pair of texts can fall on
    /// opposite sides of a fixed threshold depending on which model
    /// produced the vectors, and a threshold carried over from another
    /// model under-screens without any sign that it is doing so. Measure
    /// one against the model named in `embedding_model`, on your own
    /// traffic: a request that emits a usage event reports what it scored
    /// in `guardrail_scores`, including the requests this guardrail
    /// allowed. Not every surface can produce that sample. `/a2a`,
    /// `rerank`, `/v1/embeddings`, `/v1/images/*`, `/v1/videos`,
    /// `/v1/audio/speech` and the token-counting endpoints run the INPUT
    /// hook only, so an output-hook row scores nothing on them (audio
    /// transcription and translation do run both); `/a2a` also resolves no
    /// model and no MCP server, so only a row attached at the
    /// environment, API-key or team scope reaches it at all.
    // Defaulted at the TYPE level only so that a direction with no
    // example list may omit its key; both the write and the read schema
    // require it whenever `deny_examples` is non-empty, so the default is
    // never what an enforced direction screens at.
    #[serde(default = "default_semantic_threshold")]
    #[schemars(range(min = -1.0, max = 1.0))]
    pub deny_threshold: f32,
    /// Cosine-similarity threshold for `allow_examples`, in `[-1, 1]`.
    /// RAISE it to block more — a text must reach it to be admitted.
    /// Required whenever `allow_examples` is non-empty, and only then: a
    /// row with no allow-list has nothing for this number to decide. See
    /// `deny_threshold` for why there is no portable value.
    #[serde(default = "default_semantic_threshold")]
    #[schemars(range(min = -1.0, max = 1.0))]
    pub allow_threshold: f32,
    /// Per-call deadline for the embedding request in milliseconds.
    #[serde(default = "default_semantic_timeout_ms")]
    #[schemars(range(min = 1))]
    pub timeout_ms: u64,
    /// Cap on how many texts ONE request screens, bounding the embedding
    /// tokens a single request can spend. The input hook screens the
    /// MOST RECENT messages first and drops the rest: an earlier turn
    /// was already screened as the latest message of an earlier request,
    /// so the dropped tail is seen history rather than unread content.
    #[serde(default = "default_semantic_max_screened_texts")]
    #[schemars(range(min = 1, max = 64))]
    pub max_screened_texts: u32,
    /// Input-hook text selection. The default screens user messages
    /// only; the alternate mode screens every message. Ignored on the
    /// output hook.
    #[serde(default = "default_semantic_text_source")]
    pub text_source: String,

    // --- streaming-output controls (consumed by aisix-proxy) ---
    // A semantic judgement needs the whole text, so this kind always
    // uses the buffer_full policy on the output hook, like
    // kind=presidio.
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies. Counts assistant text, reasoning,
    /// and tool calls; SSE and JSON framing is not counted. Wherever the cap
    /// applies, the raw bytes held, framing included, are bounded as well, at
    /// 128 times the cap (with extra room on some routes for frames that carry
    /// tool-call arguments or generated images), so that frames carrying little
    /// or no content cannot hold memory without limit; crossing that bound
    /// counts as crossing the cap.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
    /// Fail-open policy for the output hook. When disabled, an embedding
    /// outage does not release unscreened model output.
    #[serde(default)]
    pub output_fail_open: bool,
}

/// Fills only a direction with no example list, where no score is compared
/// against it: both schemas require each threshold beside its own non-empty
/// example list, and reject a row that leaves one out.
fn default_semantic_threshold() -> f32 {
    0.75
}

fn default_semantic_timeout_ms() -> u64 {
    5_000
}

fn default_semantic_max_screened_texts() -> u32 {
    8
}

fn default_semantic_text_source() -> String {
    "user_messages".to_owned()
}

/// Config block for `kind: "custom"`. Runs an operator-supplied script in a
/// sandboxed engine inside the gateway, so a screening service that speaks
/// its own protocol can be reached without deploying a separate adapter.
///
/// The script is an ES module exporting `checkInput` and/or `checkOutput`.
/// Each receives a context object and returns a verdict:
///
/// ```js
/// export async function checkInput(ctx) {
///   const resp = await fetch("https://screening.internal/scan", {
///     method: "POST",
///     headers: { "content-type": "application/json" },
///     body: JSON.stringify({ text: ctx.text }),
///   });
///   const result = await resp.json();
///   return result.verdict === "deny"
///     ? { action: "block", reason_code: "policy" }
///     : { action: "none" };
/// }
/// ```
///
/// A script can allow, block, or rewrite content. Rewriting returns a
/// replacement for each slot in `ctx.segments`; where the call site cannot
/// substitute text back, a rewrite request blocks instead of releasing the
/// original. Scripts also get signing primitives (`crypto`) and access to
/// the environment's embedding model (`aisix.embed`), so a script can
/// express what the built-in kinds express. Applies on input, output, or
/// both, including streamed output.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct CustomConfig {
    /// The script source, as an ES module exporting `checkInput` and/or
    /// `checkOutput`. A hook whose function the module does not export is
    /// skipped, so a script may cover one direction only.
    ///
    /// Required on both the write schema and the read one, so a row that
    /// omits it is refused rather than loaded: unlike the fields that are
    /// write-path-only, a `custom` row with no script screens nothing
    /// either way, and rejecting it is what puts it in `/status/config`'s
    /// `rejected` list where an operator can see it.
    ///
    /// A script that is whitespace-only or does not compile passes the
    /// schema — `minLength` counts characters, so a whitespace-only value is
    /// non-empty — and is refused when the chain is built instead. `aisix
    /// validate` reports that and exits non-zero; a serving gateway reports
    /// the runtime rejection through config status (api7/aisix#1084).
    #[serde(default)]
    #[schemars(length(min = 1))]
    pub script: String,
    /// Values the script reads as `ctx.secrets.<NAME>`, for credentials the
    /// screening service requires. Stored encrypted and delivered to the
    /// gateway decrypted; plaintext is held in memory only and is never logged.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub secrets: std::collections::BTreeMap<String, String>,
    /// Wall-clock budget for one hook invocation, in milliseconds, covering
    /// the script's own execution and every call it makes. `fail_open` and
    /// `output_fail_open` govern the verdict when it elapses. Per-call
    /// timeouts within the budget are the script's own to set.
    #[serde(default = "default_custom_timeout_ms")]
    #[schemars(range(min = 1, max = 300_000))]
    pub timeout_ms: u32,
    /// Memory ceiling for the script engine, in bytes. A script that exceeds
    /// it is terminated and the hook's fail-open policy applies.
    #[serde(default = "default_custom_max_memory_bytes")]
    #[schemars(range(min = 1_048_576, max = 536_870_912u64))]
    pub max_memory_bytes: u64,

    // --- streaming-output controls (consumed by aisix-proxy build_sse_stream) ---
    /// Streaming output moderation mode: sliding-window incremental release
    /// or whole-response hold-back.
    #[serde(default = "default_custom_stream_processing_mode")]
    pub stream_processing_mode: String,
    /// Sliding-window size in characters for window mode.
    #[serde(default = "default_acs_window_size")]
    #[schemars(range(min = 1, max = 10_000))]
    pub window_size: u32,
    /// Chars carried between windows so a span split across a boundary is still caught.
    #[serde(default = "default_acs_window_overlap_size")]
    pub window_overlap_size: u32,
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies. In `buffer_full` mode it caps the
    /// whole response, which is held until it is scanned. In `window` mode it
    /// caps everything the relay still holds: text not yet released,
    /// including text still waiting for a window scan (this row also holds
    /// the last `window_overlap_size` characters of each window until its
    /// next window has scanned them, so that its mask can still replace
    /// them), and the tool-call arguments, which are held until the response
    /// ends. On a
    /// passthrough route the cap applies to everything held, in either mode.
    /// One cap applies per request, taken from the output guardrails that
    /// can block or mask (a row with `enforcement_mode: monitor` sets none):
    /// when any of them holds the whole response — a row in `buffer_full`
    /// mode, or a kind that always does (`lakera`, `presidio`, `semantic`,
    /// and, at a fixed 262,144 bytes and always fail-closed, `keyword`,
    /// `bedrock`, `azure_content_safety` and `openai_moderation`) — the
    /// smallest `max_buffer_bytes` among those
    /// rows applies and the `window` rows' caps do not; otherwise the
    /// smallest among the `window` rows applies. Past the cap the response is
    /// refused, unless every one of those rows sets `on_buffer_exceeded` to
    /// `fail_open`; then what is held and the rest of the response go out
    /// with no further output scan and unmasked — except in `window` mode
    /// with only blocking rows, outside passthrough routes, where the tool
    /// calls already complete and the tool calls' names and arguments within
    /// the cap are scanned at once, text is still scanned by window, and only
    /// the names and arguments past the cap go out unscanned (a call cut off
    /// there is treated as read; its later pieces go out as they arrive,
    /// behind any text still waiting for its window scan).
    /// Counts the assistant text, tool calls and
    /// reasoning that are held; SSE and JSON framing is not counted. Wherever
    /// the cap applies, the raw bytes held, framing included, are bounded as
    /// well, at 128 times the cap (with extra room on some routes for frames
    /// that carry tool-call arguments or generated images), so that frames
    /// carrying little or no content cannot hold memory without limit; crossing
    /// that bound counts as crossing the cap.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
    /// Fail-open policy for the output hook. When disabled (the default), a
    /// script failure blocks model output instead of releasing unscanned
    /// content. The input hook uses the top-level `fail_open` policy.
    #[serde(default)]
    pub output_fail_open: bool,
}

fn default_custom_timeout_ms() -> u32 {
    5_000
}

fn default_custom_max_memory_bytes() -> u64 {
    16 * 1024 * 1024
}

fn default_custom_stream_processing_mode() -> String {
    "window".to_owned()
}

/// Provider discriminator. The kind drives which `*_config` block is
/// expected. Serde's `tag = "kind"` keeps us honest at parse time.
///
/// Connection and retrieval settings for input context compression.
#[derive(Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct HeadroomConfig {
    /// HTTP(S) base URL of the Headroom service.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    #[schemars(regex(pattern = "^[Hh][Tt][Tt][Pp][Ss]?://[^/?#]+(?:/[^?#]*)?$"))]
    pub api_base: String,
    /// Optional bearer token sent to the Headroom service.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub api_key: Option<String>,
    /// Maximum time in milliseconds for each Headroom call.
    #[serde(default = "default_headroom_timeout_ms")]
    #[schemars(range(min = 1, max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Permit the gateway to retrieve compressed context during buffered generation.
    /// Route both halves of each turn to the same Headroom replica. Disable retrieval
    /// when the Headroom deployment cannot guarantee affinity within a turn.
    #[serde(default = "default_enabled")]
    pub ccr_retrieval: bool,
}

impl std::fmt::Debug for HeadroomConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeadroomConfig")
            .field("timeout_ms", &self.timeout_ms)
            .field("ccr_retrieval", &self.ccr_retrieval)
            .finish_non_exhaustive()
    }
}

fn default_headroom_timeout_ms() -> u32 {
    60_000
}

/// The per-kind configs deliberately carry no `#[serde(deny_unknown_fields)]`:
/// `Guardrail` flattens this enum, so a type-level guard here also applies to
/// the etcd loader, which deserialises the same types — and a guardrail row
/// dropped for one unknown field is a content policy that silently stops
/// enforcing. Unknown-field strictness belongs to the write path and lives in
/// the branch and definition closures in
/// [`guardrail_root_schema`](crate::models::schema::guardrail_root_schema).
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GuardrailKind {
    /// In-process literal/regex blocklist. Always available.
    Keyword(KeywordConfig),
    /// AWS Bedrock managed guardrail using `ApplyGuardrail` on input, output, or both.
    Bedrock(BedrockConfig),
    /// Azure AI Content Safety Prompt Shield. Detects jailbreak and
    /// indirect injection attacks via the `/contentsafety/text:shieldPrompt`
    /// API.
    AzureContentSafety(AzureContentSafetyConfig),
    /// Azure AI Content Safety Text Moderation. Category-severity and
    /// blocklist moderation via the `/contentsafety/text:analyze` API, on input
    /// and/or output, including streaming output.
    AzureContentSafetyTextModeration(AzureContentSafetyTextModerationConfig),
    /// Aliyun content-safety guardrail. Risk-level moderation via the
    /// `TextModerationPlus` action on `green-cip.<region>.aliyuncs.com`, on
    /// input and/or output, including streaming output.
    AliyunTextModeration(AliyunTextModerationConfig),
    /// Aliyun AI Guardrails. Policy-driven moderation through the
    /// `MultiModalGuard` action: the verdict follows the policy configured in
    /// the provider's console. Content that policy marks for masking is
    /// released with the provider's desensitized text in place of the
    /// original, and blocked when no desensitized text is returned. Applies
    /// on input and/or output, including streaming output.
    AliyunAiGuardrail(AliyunAiGuardrailConfig),
    /// Built-in sensitive-data detection and redaction inside AISIX. Built-in
    /// detectors and custom regex patterns can mask matched spans or block
    /// traffic on input, output, or both, including streaming output.
    /// Always available and does not call an external service.
    Pii(PiiConfig),
    /// Lakera Guard screening via `POST /v2/guard`. Prompt-injection,
    /// jailbreak, and content-policy detections block traffic. Detections
    /// that involve only PII mask spans using the returned offsets. Applies
    /// on input, output, or both, including buffered streaming output.
    Lakera(LakeraConfig),
    /// OpenAI Moderation API category screening via `POST /moderations`.
    /// Flagged content or configured category thresholds block traffic. This
    /// guardrail is detection-only and never rewrites content. Applies on
    /// input, output, or both, including buffered streaming output.
    OpenaiModeration(OpenaiModerationConfig),
    /// PII detection and anonymization by a customer-run Presidio.
    /// Analyzer entities can mask or block per entity, and masked entities
    /// use the selected anonymize operator. Applies on input, output, or both,
    /// including buffered streaming output.
    Presidio(PresidioConfig),
    /// Embedding-similarity screening against operator-supplied example
    /// texts. Deny examples block on a close match; an allow-list, when
    /// present, blocks everything that matches none of it. Calls an
    /// `embedding`-kind Model through the gateway's provider bridges.
    /// Detection-only — never rewrites content. Applies on input,
    /// output, or both, including buffered streaming output.
    Semantic(SemanticConfig),
    /// Screening by an operator-supplied script the gateway runs in a
    /// sandboxed engine, for a screening service that speaks its own
    /// protocol. The script can allow, block, or rewrite content. Applies
    /// on input, output, or both, including streaming output.
    Custom(CustomConfig),
    /// Input context compression through a customer-operated Headroom service.
    Headroom(HeadroomConfig),
}

impl GuardrailKind {
    /// The wire `kind` discriminator string — matches the cp-api kind enum
    /// and the dashboard. Used for applied-guardrail telemetry.
    pub fn kind_str(&self) -> &'static str {
        match self {
            GuardrailKind::Keyword(_) => "keyword",
            GuardrailKind::Bedrock(_) => "bedrock",
            GuardrailKind::AzureContentSafety(_) => "azure_content_safety",
            GuardrailKind::AzureContentSafetyTextModeration(_) => {
                "azure_content_safety_text_moderation"
            }
            GuardrailKind::AliyunTextModeration(_) => "aliyun_text_moderation",
            GuardrailKind::AliyunAiGuardrail(_) => "aliyun_ai_guardrail",
            GuardrailKind::Pii(_) => "pii",
            GuardrailKind::Lakera(_) => "lakera",
            GuardrailKind::OpenaiModeration(_) => "openai_moderation",
            GuardrailKind::Presidio(_) => "presidio",
            GuardrailKind::Semantic(_) => "semantic",
            GuardrailKind::Custom(_) => "custom",
            GuardrailKind::Headroom(_) => "headroom",
        }
    }
}

impl GuardrailHookPoint {
    /// Lowercase wire string: "input" / "output" / "both".
    pub fn as_str(&self) -> &'static str {
        match self {
            GuardrailHookPoint::Input => "input",
            GuardrailHookPoint::Output => "output",
            GuardrailHookPoint::Both => "both",
        }
    }
}

/// One guardrail that applied to a request, captured at chain-build time:
/// the guardrail `kind` and the `hook` it's configured for. Carried on the
/// telemetry UsageEvent so the dashboard can show which guardrails governed a
/// request. Records the attached set (`kind` + `hook`), not per-guardrail
/// verdicts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedGuardrail {
    pub kind: String,
    pub hook: String,
}

/// One monitor-mode observation: what an `enforcement_mode: monitor`
/// guardrail WOULD have done to this request had it been enforcing
/// (AISIX-Cloud#562). Carried on the telemetry UsageEvent so operators can
/// stage a policy, watch its hit rate in the dashboard, and only then flip
/// it to `block`.
///
/// `reason` is a code-owned kind/outcome summary, never the inner guardrail's
/// dynamic reason. An availability failure may append its bounded, code-owned
/// failure tag. Built-in mask `counts` carry detector/entity/category names;
/// custom masks use the fixed key `custom` and count rewritten segments. No
/// matched content enters this structure (#153 no-leak criterion).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardrailMonitorHit {
    /// The configured (row) name of the monitor-mode guardrail that fired.
    pub guardrail_name: String,
    /// Which side observed the hit: `input` or `output`.
    pub hook: String,
    /// `would_block` (a Block verdict was downgraded), `would_mask`
    /// (maskable spans were observed but not rewritten), or
    /// `would_mask_unsupported` (a mask rule matched on a surface that
    /// cannot rewrite content, such as a passthrough route, so enforcing
    /// the rule would forward the content unmodified too).
    pub action: String,
    /// Code-owned summary of the suppressed Block's kind and outcome
    /// (`would_block` only; empty for both mask actions).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
    /// Bounded failure tag retained only until the execution metrics sink has
    /// recorded this monitor hit. The public usage-event summary carries the
    /// same tag in `reason`, so this internal copy must not change its shape.
    #[doc(hidden)]
    #[serde(skip)]
    pub error_type: String,
    /// detector/entity name → span count the guardrail would have masked
    /// (`would_mask` and `would_mask_unsupported`; empty for
    /// `would_block`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub counts: std::collections::BTreeMap<String, u32>,
}

/// One ENFORCE-mode guardrail hit on this request: which configured
/// guardrail fired, on which side, and what it actually did
/// (AISIX-Cloud#1330 audit chain). The monitor-mode counterpart is
/// [`GuardrailMonitorHit`]; the two never describe the same execution,
/// so a consumer can read `action` without also checking the mode.
///
/// Carried on the telemetry UsageEvent so a compliance audit can answer
/// "which policy rewrote this request, and how much did it rewrite" from
/// the event alone. Names and counts ONLY — the matched value, the block
/// reason, and any upstream detail are never captured (#153 / #932
/// no-leak criterion).
///
/// One entry per `(guardrail_name, hook, action, error_type)`: a guardrail
/// that masks forty string leaves of one tool result reports a single entry
/// whose `counts` and `duration_us` are summed across those leaves.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardrailEnforcedHit {
    /// The configured (row) name of the guardrail that fired.
    pub guardrail_name: String,
    /// Which side it fired on: `input` or `output`.
    pub hook: String,
    /// What it did:
    ///
    /// - `masked` — content was rewritten and the request continued.
    /// - `blocked` — the guardrail's content policy refused the request.
    /// - `blocked_unavailable` — the guardrail could not evaluate the
    ///   request and its configuration refuses what it cannot check
    ///   (`fail_open: false`). The request was
    ///   refused because the check was unavailable, not because the
    ///   content matched a policy.
    /// - `blocked_buffer_exceeded` — a streamed response outgrew the
    ///   hold-back cap (`max_buffer_bytes`) while an output row's
    ///   `on_buffer_exceeded` was `fail_closed`, so it was refused without
    ///   being scanned. `guardrail_name` is the row whose cap was hit —
    ///   the smallest among the output rows — and the refusal policy is
    ///   the chain's folded one (fail-closed when any output row is), so
    ///   the named row may itself be `fail_open`. Raising that cap, not
    ///   tuning the policy, is the remedy.
    /// - `mask_unsupported` — a mask rule matched on a surface that cannot
    ///   rewrite content (a passthrough route, a job body, a realtime
    ///   frame, …), so the content was forwarded unmodified. Nothing was
    ///   redacted: `redacted_entity_counts` does not count these spans.
    pub action: String,
    /// Why the check was unavailable, on `blocked_unavailable` only: a
    /// short, bounded cause such as `lakera_timeout` or
    /// `presidio_5xx`. Empty for every other action.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error_type: String,
    /// detector/rule name → number of spans masked (`masked`), or matched
    /// but left in place (`mask_unsupported`); empty for every refusal
    /// action. Same key space as `redacted_entity_counts`.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub counts: std::collections::BTreeMap<String, u32>,
    /// Wall-clock time this guardrail spent on this hook, in
    /// MICROseconds, summed over every evaluation that contributed to the
    /// entry. Microseconds rather than milliseconds because in-process
    /// rule evaluation is routinely sub-millisecond and would otherwise
    /// always report zero. Saturates at `u32::MAX` (about 71 minutes).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub duration_us: u32,
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

/// One similarity-screening summary from a `kind: "semantic"` guardrail
/// execution (AISIX-Cloud#1467): what the embedding comparison actually
/// scored, on a request it PASSED as well as on one it refused.
///
/// It exists because a similarity policy is untunable without its numbers.
/// The verdict fields answer "did it fire"; nothing answered "how close was
/// it", so an operator whose threshold was slightly too high saw a guardrail
/// that simply never fired and had to bisect the threshold blindly. Monitor
/// mode did not help: [`GuardrailMonitorHit`] records only a SUPPRESSED
/// BLOCK, so a below-threshold pass produced no record at all.
///
/// One entry per `(guardrail_name, hook, direction)` — a SUMMARY, not one
/// entry per screened text. A request screens up to `max_screened_texts`
/// messages, and reporting each would make the array grow with conversation
/// length while burying the only number that matters: the closest call.
/// So `deny` carries the HIGHEST similarity seen across the screened texts
/// and `allow` the LOWEST best-allow similarity, each being the text that
/// came nearest to changing the verdict.
///
/// `embedding_model` is not decoration: cosine scores are not comparable
/// across embedding models, so a score without the model that produced it
/// cannot be read against a threshold, against another deployment, or
/// against a value recorded before the model was switched.
///
/// **Indices only, never text.** `top_example_index` names the example the
/// candidate scored highest against; neither the example text nor the
/// screened text is ever captured here (#153 no-leak criterion). That is
/// deliberate and not an oversight to be corrected later: this event is
/// durable and widely readable, so an echoed example would let anyone with
/// log access enumerate the operator's deny list, and an echoed candidate
/// would make the telemetry a copy of user prompts. An interactive
/// operator-facing dry-run answers with the example text; this does not.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GuardrailScore {
    /// The configured (row) name of the guardrail that scored.
    pub guardrail_name: String,
    /// Which side ran: `input` or `output`. Never `both` — that is a
    /// configuration value, not an execution.
    pub hook: String,
    /// Which example list was scored against:
    ///
    /// - `deny` — similarity to the closest `deny_examples` entry. The
    ///   guardrail refuses at or above `threshold`.
    /// - `allow` — similarity to the closest `allow_examples` entry,
    ///   reported only when that list is non-empty. The guardrail refuses
    ///   BELOW `threshold`.
    pub direction: String,
    /// Cosine similarity, in `[-1, 1]`. For `deny` the highest seen across
    /// the screened texts; for `allow` the lowest best-allow value.
    pub score: f32,
    /// The configured threshold this direction compares against
    /// (`deny_threshold` / `allow_threshold`), recorded alongside the score
    /// so a stored event stays readable after the row is retuned.
    pub threshold: f32,
    /// `score >= threshold`, in BOTH directions — a statement about
    /// similarity only, never about the verdict. Whether crossing the
    /// threshold is good or bad is the direction's business: `deny` refuses
    /// when it is `true`, `allow` refuses when it is `false`. Defining it as
    /// "this caused the block" would invert its meaning between the two.
    ///
    /// Other gateways spell the equivalent flag as "passed", which reads
    /// more naturally but only works where crossing a threshold always
    /// means the same thing. It cannot describe an allow-list gate, whose
    /// whole shape is that falling SHORT is the refusal. The difference is
    /// deliberate.
    pub matched: bool,
    /// Zero-based index, into this direction's example list, of the
    /// HIGHEST-SCORING example — whether or not it crossed the threshold.
    /// On `matched: false` this is the number an operator needs: it names
    /// which example came closest.
    pub top_example_index: u32,
    /// The `embedding_model` the row screened with. See the type doc: a
    /// score is not interpretable without it.
    pub embedding_model: String,
}

/// One guardrail member execution as observed by the chain fold
/// (AISIX-Cloud#1076): identity, phase, enforced outcome, and wall-clock
/// duration. All fields are bounded values safe for metric labels — never
/// matched content (#153 no-leak criterion).
#[derive(Debug, Clone, Copy)]
pub struct GuardrailExecution<'a> {
    /// Configured (row) name of the guardrail.
    pub guardrail_name: &'a str,
    /// The `kind` discriminator (`GuardrailKind::kind_str`). `keyword`
    /// and `pii` run in-process; every other kind calls a remote
    /// service.
    pub kind: &'a str,
    /// Which side ran: `input` or `output`.
    pub phase: &'static str,
    /// Enforced outcome: `allowed` / `blocked` / `masked` / `bypassed`
    /// (remote failure + fail-open) / `would_block` / `would_mask` /
    /// `would_mask_unsupported` (monitor mode; a mask rule that matched
    /// where the content cannot be rewritten).
    pub result: &'static str,
    /// Bounded failure tag (e.g. `lakera_timeout`) when the guardrail could
    /// not evaluate: on `result = bypassed` (it failed OPEN and the request
    /// continued) and, since AISIX-Cloud#1365, on `result = blocked` when
    /// it failed CLOSED and the request was refused instead. `None` for
    /// every outcome the guardrail actually decided.
    ///
    /// `result` deliberately does not distinguish those two blocks — it is
    /// a shipped metric label with alerting attached, and splitting its
    /// value domain would silently stop an existing `result="blocked"`
    /// alert from counting outages. `error_type != None` is the
    /// discriminator on this side; the audit event uses a separate action.
    pub error_type: Option<&'a str>,
    /// Wall-clock time the member call took.
    pub elapsed: std::time::Duration,
}

/// Receiver for per-execution guardrail telemetry. Implemented by the
/// metrics layer (aisix-obs) and injected into the resolved chain at
/// build time, so aisix-guardrails stays free of a metrics dependency.
pub trait GuardrailMetricsSink: Send + Sync + 'static {
    fn record_guardrail_execution(&self, exec: &GuardrailExecution<'_>);

    /// Count one bypass the PROXY performed on the chain's behalf, with
    /// no member execution to carry it: a body the gateway could not give
    /// the guardrails at all, which a fail-open chain lets through (#1115).
    ///
    /// The execution-driven bypasses reach the same counter through
    /// [`Self::record_guardrail_execution`], which is why this is a second
    /// method rather than a synthetic execution — there is no member, no
    /// kind and no duration to report, and inventing them would put a
    /// phantom row in the per-execution latency histogram.
    ///
    /// Required rather than defaulted: a sink that silently dropped these
    /// would under-report exactly the traffic the counter is read to find.
    fn record_guardrail_bypass(&self, reason: &str);
}

/// Content policy evaluated before or after upstream calls.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct Guardrail {
    /// Operator-facing name that surfaces in metric labels and error reasons.
    #[schemars(length(min = 1))]
    pub name: String,

    /// When false, the chain skips this rule entirely. Allows operators
    /// to stage a rule before enabling it.
    #[serde(default = "default_enabled")]
    pub enabled: bool,

    /// Where in the lifecycle this rule runs.
    #[serde(default)]
    pub hook_point: GuardrailHookPoint,

    /// Which messages of a request this rule's input check considers — its
    /// window. What the rule reads inside the window depends on its kind:
    /// some kinds read only its user messages by default.
    ///
    /// `all` (the default) makes the window the whole request: system,
    /// developer, user, assistant and tool messages alike. `latest_turn`
    /// makes it only the messages after the last assistant message, with
    /// system and developer messages excluded — the current user message
    /// plus any tool results answering it. It exists for clients that
    /// resend the whole conversation on every call, where a rule that
    /// matched one earlier message would otherwise keep refusing the rest
    /// of the session.
    ///
    /// A rule reads, and can rewrite, only the messages in its window:
    /// under `latest_turn` a masking rule rewrites only the current turn,
    /// and messages outside it reach the upstream exactly as the caller
    /// sent them. A rule whose job is to mask the whole conversation
    /// belongs on `all`.
    ///
    /// Ignored at the output hook, which always reads the whole response.
    #[serde(default)]
    pub input_messages: GuardrailInputMessages,

    /// Behavior when this guardrail cannot complete its check. Two
    /// causes: a remote provider that is unreachable, timing out,
    /// throttling, or rejecting the call; and a body the gateway could
    /// not give the guardrail at all — one that does not decode as UTF-8
    /// or does not parse, which the proxy would otherwise refuse with
    /// `unscannable_body`. `true` allows the request; `false` (the
    /// default) blocks with 422.
    ///
    /// Both causes apply to EVERY kind: the second one is the gateway
    /// failing to produce scannable text, which happens before any
    /// guardrail runs and so reaches all of them. `keyword` and `pii`
    /// never call out, so only the second can arise for them; a kind
    /// that calls out can meet either.
    ///
    /// The per-hook split follows the same line. A kind that calls out
    /// carries its own `output_fail_open` for the output hook, leaving
    /// this field to govern the input hook. `keyword` and `pii` have no
    /// `output_fail_open`, so this one value governs both of their hooks.
    ///
    /// Defaults to fail-closed so an unchecked request is never released
    /// on the strength of a guardrail that did not run: an operator who
    /// prefers availability over enforcement opts in explicitly. This
    /// matches `output_fail_open` and `on_buffer_exceeded`, which have
    /// always defaulted closed (AISIX-Cloud#1382).
    #[serde(default = "default_fail_open")]
    pub fail_open: bool,

    /// The provider discriminator + its config. Use serde's flattening
    /// so the wire shape is `{ kind: "keyword", patterns: [...] }`
    /// rather than `{ kind: "keyword", keyword: { patterns: [...] }}`.
    #[serde(flatten)]
    pub config: GuardrailKind,

    /// How AISIX handles matching content. Enforcing mode applies the
    /// guardrail verdict; monitor mode records what would have happened
    /// without blocking or redacting the caller-visible response.
    #[serde(default = "default_enforcement_mode")]
    pub enforcement_mode: String,

    /// Attachment direction hint. Guardrail execution still follows
    /// `hook_point`.
    #[serde(default = "default_direction")]
    pub direction: String,

    /// RFC3339 creation timestamp. When present, guardrails are evaluated from oldest to newest. Resources without this timestamp sort after resources that have it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,

    #[serde(skip)]
    pub(crate) runtime_id: String,
}

fn default_enabled() -> bool {
    true
}

fn default_fail_open() -> bool {
    false
}

fn default_enforcement_mode() -> String {
    "block".to_owned()
}

fn default_direction() -> String {
    "both".to_owned()
}

impl Resource for Guardrail {
    fn id(&self) -> &str {
        &self.runtime_id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn kind() -> &'static str {
        "guardrails"
    }
}

// ---------------------------------------------------------------------------
// GuardrailAttachment — P0c
// ---------------------------------------------------------------------------

/// Which dimension of the request a guardrail attachment is scoped to.
///
/// `Env` applies to every request in the environment. The narrower scopes let
/// operators attach a guardrail to only the models, MCP servers, API keys, or
/// teams that need it.
///
/// `Model`, `McpServer` and `PassthroughRoute` select dimensions a request
/// carries only one of: an MCP tool call resolves no model, an LLM request
/// routes to no MCP server, and a passthrough-route request resolves neither.
/// A `Model`-scoped guardrail therefore never inspects MCP or passthrough
/// traffic, an `McpServer`-scoped one never inspects model traffic, and a
/// `PassthroughRoute`-scoped one inspects only the traffic of that route.
///
/// Scope follows the entry the caller addresses: a guardrail attached to a
/// model runs only for requests addressed to that model. When the model is
/// reached as a member of a routing, semantic, or ensemble group, its
/// guardrails do not run — attach the guardrail to the group instead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GuardrailScopeType {
    Env,
    Model,
    McpServer,
    ApiKey,
    Team,
    PassthroughRoute,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct GuardrailModelTag {
    #[schemars(regex(pattern = r"^[a-z][a-z0-9_]{0,62}$"))]
    pub key: String,
    #[schemars(length(min = 1, max = 128))]
    pub value: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GuardrailExclusionScope {
    ApiKey,
    Model,
    ModelTag,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct GuardrailExclusion {
    pub scope_type: GuardrailExclusionScope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub scope_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_tag: Option<GuardrailModelTag>,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

/// Guardrail attachment that scopes one guardrail to an environment, model,
/// MCP server, caller API key, or team. AISIX loads attachments with the
/// guardrail definitions and uses `scope_type` plus `scope_id` to decide which
/// guardrails apply to each request.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct GuardrailAttachment {
    /// UUID of the guardrail definition this attachment points to.
    #[schemars(length(min = 1))]
    pub guardrail_id: String,

    /// What dimension of the request this attachment is scoped to.
    pub scope_type: GuardrailScopeType,

    /// The UUID of the specific resource (model / mcp_server / api_key /
    /// team / passthrough_route). `None` when `scope_type` is `Env`
    /// (applies to all requests).
    pub scope_id: Option<String>,

    /// Apply this guardrail when the addressed model entry has this tag.
    /// The attachment uses the environment scope envelope for compatibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_tag: Option<GuardrailModelTag>,

    /// Exclude matching requests from this guardrail regardless of which
    /// positive attachments match. The enclosing environment attachment is
    /// disabled so gateways that ignore exclusions skip it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclusion: Option<GuardrailExclusion>,

    /// Higher number = higher precedence. When the same guardrail appears
    /// via multiple matching scopes, the highest-priority attachment wins
    /// and duplicates are dropped.
    pub priority: i32,

    /// When `false`, AISIX ignores this attachment.
    #[serde(default = "default_enabled")]
    pub enabled: bool,

    /// Environment the attachment belongs to. Written by the managed
    /// control plane for its own scoping; the gateway does not read it.
    //
    // Declared so the field counts as known instead of being reported
    // as partially compatible on every managed deployment (the CP
    // writes it unconditionally): every attachment in a gateway's
    // snapshot already belongs to its environment, so there is nothing
    // to consume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env_id: Option<String>,

    #[serde(skip)]
    pub(crate) runtime_id: String,
}

impl Resource for GuardrailAttachment {
    fn id(&self) -> &str {
        &self.runtime_id
    }

    /// Keyed by `guardrail_id` in the `ResourceTable` name-index so
    /// callers can look up attachments by guardrail.
    ///
    /// WARNING: the name-index is a flat map and silently overwrites
    /// earlier entries when a guardrail has multiple attachments (e.g.
    /// one Env-scope and one Model-scope attachment share the same key).
    /// Use `ResourceTable::entries()` (not `get_by_name`) to enumerate
    /// all attachments. `build_index_from_snapshot` already does this.
    fn name(&self) -> &str {
        &self.guardrail_id
    }

    fn kind() -> &'static str {
        "guardrail_attachments"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn deserialises_keyword_with_mixed_patterns() {
        let v = json!({
            "name": "block-secrets",
            "enabled": true,
            "hook_point": "input",
            "kind": "keyword",
            "patterns": [
                { "kind": "literal", "value": "AKIA" },
                { "kind": "regex",   "value": "\\bssn:\\s*\\d{3}-\\d{2}-\\d{4}" }
            ]
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        assert_eq!(g.name, "block-secrets");
        assert!(g.enabled);
        assert_eq!(g.hook_point, GuardrailHookPoint::Input);
        match g.config {
            GuardrailKind::Keyword(KeywordConfig { patterns }) => {
                assert_eq!(patterns.len(), 2);
                assert_eq!(patterns[0], KeywordPattern::Literal("AKIA".into()));
                assert_eq!(
                    patterns[1],
                    KeywordPattern::Regex(r"\bssn:\s*\d{3}-\d{2}-\d{4}".into())
                );
            }
            _ => panic!("expected Keyword variant"),
        }
    }

    #[test]
    fn enabled_defaults_to_true_when_omitted() {
        let v = json!({
            "name": "g",
            "kind": "keyword",
            "patterns": []
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        assert!(g.enabled);
        assert_eq!(g.hook_point, GuardrailHookPoint::Both);
        // Fail-closed by default: a guardrail that could not run must not
        // release the request (AISIX-Cloud#1382).
        assert!(!g.fail_open);
    }

    #[test]
    fn fail_open_round_trips() {
        let v = json!({
            "name": "strict-bedrock",
            "kind": "keyword",
            "patterns": [],
            "fail_open": false
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        assert!(!g.fail_open);
    }

    #[test]
    fn unknown_field_is_rejected_on_write_and_kept_on_read() {
        // The typo guard used to be `deny_unknown_fields` on the config
        // structs, which sat in the TYPE — so it also applied to the etcd
        // loader, which deserialises the same types, and killed the whole
        // row. It now lives in the strict schema, the published write
        // contract, while a stored document keeps loading with the field
        // ignored.
        let v = json!({
            "name": "g",
            "kind": "keyword",
            "patterns": [],
            "extra": "nope"
        });
        assert!(crate::models::validate_guardrail(&v).is_err());
        assert!(crate::models::validate_guardrail_lenient(&v).is_ok());
        let g: Guardrail = serde_json::from_value(v).expect("the read path keeps the row");
        assert_eq!(g.name, "g");
    }

    #[test]
    fn p0c_fields_travel_past_the_flattened_kind() {
        // The P0c fields (`enforcement_mode`, `direction`) are
        // declared on the outer `Guardrail` struct with `#[serde(default)]`,
        // so serde absorbs them at the outer level before the flattened
        // inner kind sees the remaining fields. The strict schema owes them
        // the same passage from the other direction: a closed kind branch
        // lists only its own kind's fields, so the root properties are
        // copied in (`guardrail_root_schema`) or every real document fails.
        let v = json!({
            "name": "g",
            "kind": "keyword",
            "patterns": [],
            "enforcement_mode": "monitor",
            "direction": "input"
        });
        assert!(crate::models::validate_guardrail(&v).is_ok());
        let g: Guardrail =
            serde_json::from_value(v).expect("outer fields must not reach the inner kind");
        assert_eq!(g.enforcement_mode, "monitor");
        assert_eq!(g.direction, "input");
    }

    #[test]
    fn bedrock_kind_parses_with_serial_latency() {
        let v = json!({
            "name": "block-pii",
            "kind": "bedrock",
            "guardrail_id": "abcdefgh1234",
            "guardrail_version": "DRAFT",
            "region": "us-east-1",
            "aws_credentials": {
                "kind": "static",
                "access_key_id": "AKIAEXAMPLE",
                "secret_access_key": "PLAINTEXT_FOR_TEST"
            },
            "latency_mode": { "kind": "serial" }
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::Bedrock(b) => {
                assert_eq!(b.guardrail_id, "abcdefgh1234");
                assert_eq!(b.region, "us-east-1");
                assert!(matches!(b.latency_mode, BedrockLatencyMode::Serial));
                match b.aws_credentials {
                    BedrockAWSCredentials::Static {
                        access_key_id,
                        secret_access_key,
                        session_token: None,
                        role_arn: None,
                        ..
                    } => {
                        assert_eq!(access_key_id, "AKIAEXAMPLE");
                        assert_eq!(secret_access_key, "PLAINTEXT_FOR_TEST");
                    }
                    other => panic!("expected static credentials, got {other:?}"),
                }
            }
            _ => panic!("expected Bedrock variant"),
        }
    }

    #[test]
    fn bedrock_kind_parses_with_timed_latency() {
        let v = json!({
            "name": "block-pii",
            "kind": "bedrock",
            "guardrail_id": "id",
            "guardrail_version": "1",
            "region": "us-east-1",
            "aws_credentials": {
                "kind": "static",
                "access_key_id": "AKIA",
                "secret_access_key": "secret"
            },
            "latency_mode": { "kind": "timed", "timeout_ms": 500 }
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::Bedrock(b) => match b.latency_mode {
                BedrockLatencyMode::Timed { timeout_ms } => assert_eq!(timeout_ms, 500),
                _ => panic!("expected Timed"),
            },
            _ => panic!("expected Bedrock variant"),
        }
    }

    #[test]
    fn azure_content_safety_kind_parses() {
        let v = json!({
            "name": "shield",
            "kind": "azure_content_safety",
            "endpoint": "https://my-resource.cognitiveservices.azure.com",
            "api_key": "plaintext-key",
            "timeout_ms": 3000
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        assert_eq!(g.name, "shield");
        match g.config {
            GuardrailKind::AzureContentSafety(ref c) => {
                assert_eq!(
                    c.endpoint,
                    "https://my-resource.cognitiveservices.azure.com"
                );
                assert_eq!(c.api_key, "plaintext-key");
                assert_eq!(c.timeout_ms, 3000);
            }
            _ => panic!("expected AzureContentSafety variant"),
        }
    }

    #[test]
    fn azure_content_safety_timeout_defaults_to_5000() {
        let v = json!({
            "name": "shield",
            "kind": "azure_content_safety",
            "endpoint": "https://my-resource.cognitiveservices.azure.com",
            "api_key": "k"
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::AzureContentSafety(ref c) => assert_eq!(c.timeout_ms, 5_000),
            _ => panic!("expected AzureContentSafety variant"),
        }
    }

    #[test]
    fn azure_text_moderation_kind_parses_with_defaults() {
        // cp-api omits unset fields (omitempty); the DP must apply the
        // documented defaults so a minimal row still moderates correctly.
        let v = json!({
            "name": "moderate",
            "kind": "azure_content_safety_text_moderation",
            "endpoint": "https://my-resource.cognitiveservices.azure.com",
            "api_key": "plaintext-key"
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::AzureContentSafetyTextModeration(ref c) => {
                assert_eq!(c.timeout_ms, 5_000);
                assert_eq!(c.output_type, "FourSeverityLevels");
                assert_eq!(c.severity_threshold, 2);
                assert_eq!(c.categories.len(), 4);
                assert_eq!(c.text_source, "concatenate_user_content");
                assert_eq!(c.stream_processing_mode, "window");
                assert_eq!(c.window_size, 10_000);
                assert_eq!(c.window_overlap_size, 256);
                assert_eq!(c.max_buffer_bytes, 262_144);
                assert_eq!(c.on_buffer_exceeded, "fail_closed");
                assert!(!c.output_fail_open);
            }
            _ => panic!("expected AzureContentSafetyTextModeration variant"),
        }
    }

    #[test]
    fn azure_text_moderation_kind_round_trips_set_fields() {
        let v = json!({
            "name": "moderate",
            "kind": "azure_content_safety_text_moderation",
            "endpoint": "https://e.cognitiveservices.azure.com",
            "api_key": "k",
            "output_type": "EightSeverityLevels",
            "categories": ["Hate", "Violence"],
            "severity_threshold": 0,
            "severity_threshold_by_category": { "Violence": 6 },
            "stream_processing_mode": "buffer_full",
            "window_overlap_size": 0,
            "output_fail_open": true
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::AzureContentSafetyTextModeration(ref c) => {
                assert_eq!(c.output_type, "EightSeverityLevels");
                assert_eq!(
                    c.severity_threshold, 0,
                    "explicit 0 must survive (not defaulted to 2)"
                );
                assert_eq!(c.severity_threshold_by_category.get("Violence"), Some(&6));
                assert_eq!(c.stream_processing_mode, "buffer_full");
                assert_eq!(c.window_overlap_size, 0, "explicit 0 overlap must survive");
                assert!(c.output_fail_open);
            }
            _ => panic!("expected AzureContentSafetyTextModeration variant"),
        }
    }

    #[test]
    fn aliyun_text_moderation_kind_parses_with_defaults() {
        // cp-api omits unset fields (omitempty); the DP must apply the
        // documented defaults so a minimal row still moderates correctly.
        let v = json!({
            "name": "aliyun-guard",
            "kind": "aliyun_text_moderation",
            "region": "cn-shanghai",
            "access_key_id": "LTAI_EXAMPLE",
            "access_key_secret": "PLAINTEXT_FOR_TEST"
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::AliyunTextModeration(ref c) => {
                assert_eq!(c.region, "cn-shanghai");
                assert_eq!(c.access_key_id, "LTAI_EXAMPLE");
                assert_eq!(c.access_key_secret, "PLAINTEXT_FOR_TEST");
                assert_eq!(c.endpoint, None);
                assert_eq!(c.risk_level_threshold, "high");
                assert_eq!(c.timeout_ms, 5_000);
                assert!(!c.output_fail_open);
                assert_eq!(c.stream_processing_mode, "window");
                assert_eq!(c.window_size, 2_000);
                assert_eq!(c.window_overlap_size, 128);
                assert_eq!(c.max_buffer_bytes, 262_144);
                assert_eq!(c.on_buffer_exceeded, "fail_closed");
            }
            _ => panic!("expected AliyunTextModeration variant"),
        }
    }

    #[test]
    fn aliyun_text_moderation_kind_round_trips_set_fields() {
        let v = json!({
            "name": "aliyun-guard",
            "kind": "aliyun_text_moderation",
            "region": "cn-beijing",
            "endpoint": "http://127.0.0.1:8080",
            "access_key_id": "id",
            "access_key_secret": "secret",
            "risk_level_threshold": "medium",
            "timeout_ms": 3000,
            "output_fail_open": true,
            "stream_processing_mode": "buffer_full",
            "window_size": 1000,
            "window_overlap_size": 0
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::AliyunTextModeration(ref c) => {
                assert_eq!(c.endpoint.as_deref(), Some("http://127.0.0.1:8080"));
                assert_eq!(c.risk_level_threshold, "medium");
                assert_eq!(c.timeout_ms, 3000);
                assert!(c.output_fail_open);
                assert_eq!(c.stream_processing_mode, "buffer_full");
                assert_eq!(c.window_size, 1000);
                assert_eq!(c.window_overlap_size, 0, "explicit 0 overlap must survive");
            }
            _ => panic!("expected AliyunTextModeration variant"),
        }
    }

    #[test]
    fn aliyun_ai_guardrail_kind_parses_with_defaults() {
        // cp-api omits unset fields (omitempty); the DP must apply the
        // documented defaults so a minimal row still moderates correctly.
        let v = json!({
            "name": "aig-guard",
            "kind": "aliyun_ai_guardrail",
            "region": "cn-shanghai",
            "access_key_id": "LTAI_EXAMPLE",
            "access_key_secret": "PLAINTEXT_FOR_TEST"
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::AliyunAiGuardrail(ref c) => {
                assert_eq!(c.region, "cn-shanghai");
                assert_eq!(c.access_key_id, "LTAI_EXAMPLE");
                assert_eq!(c.access_key_secret, "PLAINTEXT_FOR_TEST");
                assert_eq!(c.endpoint, None);
                assert_eq!(c.service_level, "pro");
                assert_eq!(c.timeout_ms, 5_000);
                assert!(!c.output_fail_open);
                assert_eq!(c.stream_processing_mode, "window");
                assert_eq!(c.window_size, 2_000);
                assert_eq!(c.window_overlap_size, 128);
                assert_eq!(c.max_buffer_bytes, 262_144);
                assert_eq!(c.on_buffer_exceeded, "fail_closed");
            }
            _ => panic!("expected AliyunAiGuardrail variant"),
        }
    }

    #[test]
    fn aliyun_ai_guardrail_kind_round_trips_set_fields() {
        let v = json!({
            "name": "aig-guard",
            "kind": "aliyun_ai_guardrail",
            "region": "cn-beijing",
            "endpoint": "http://127.0.0.1:8080",
            "access_key_id": "id",
            "access_key_secret": "secret",
            "service_level": "basic",
            "timeout_ms": 3000,
            "output_fail_open": true,
            "stream_processing_mode": "buffer_full",
            "window_size": 1000,
            "window_overlap_size": 0
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::AliyunAiGuardrail(ref c) => {
                assert_eq!(c.endpoint.as_deref(), Some("http://127.0.0.1:8080"));
                assert_eq!(c.service_level, "basic");
                assert_eq!(c.timeout_ms, 3000);
                assert!(c.output_fail_open);
                assert_eq!(c.stream_processing_mode, "buffer_full");
                assert_eq!(c.window_size, 1000);
                assert_eq!(c.window_overlap_size, 0, "explicit 0 overlap must survive");
            }
            _ => panic!("expected AliyunAiGuardrail variant"),
        }
    }

    #[test]
    fn pii_kind_parses_with_defaults() {
        // cp-api omits unset fields (omitempty); the DP must apply the
        // documented defaults so a minimal row still works.
        let v = json!({
            "name": "mask-pii",
            "kind": "pii",
            "detectors": [
                { "type": "email" },
                { "type": "china_id_card", "action": "block" }
            ]
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::Pii(ref c) => {
                assert_eq!(c.detectors.len(), 2);
                assert_eq!(c.detectors[0].detector_type, "email");
                assert_eq!(c.detectors[0].action, None);
                assert_eq!(c.detectors[1].action.as_deref(), Some("block"));
                assert!(c.custom_patterns.is_empty());
                assert_eq!(c.default_action, "mask");
                assert_eq!(c.stream_processing_mode, "window");
                assert_eq!(c.window_size, 256);
                assert_eq!(c.window_overlap_size, 64);
                assert_eq!(c.max_buffer_bytes, 262_144);
                assert_eq!(c.on_buffer_exceeded, "fail_closed");
            }
            _ => panic!("expected Pii variant"),
        }
    }

    #[test]
    fn pii_kind_round_trips_custom_patterns_and_overrides() {
        let v = json!({
            "name": "mask-pii",
            "kind": "pii",
            "default_action": "block",
            "custom_patterns": [
                { "name": "employee_id", "regex": "\\bEMP-\\d{6}\\b", "action": "mask" },
                { "name": "eda_version", "regex": "version: (\\S+)", "action": "mask", "replacement": "***" }
            ],
            "stream_processing_mode": "buffer_full",
            "window_size": 1000,
            "window_overlap_size": 0,
            "max_buffer_bytes": 1024,
            "on_buffer_exceeded": "fail_open"
        });
        let g: Guardrail = serde_json::from_value(v).unwrap();
        match g.config {
            GuardrailKind::Pii(ref c) => {
                assert_eq!(c.stream_processing_mode, "buffer_full");
                assert_eq!(c.window_size, 1000);
                assert_eq!(c.window_overlap_size, 0, "explicit 0 overlap must survive");
                assert!(c.detectors.is_empty());
                assert_eq!(c.custom_patterns.len(), 2);
                assert_eq!(c.custom_patterns[0].name, "employee_id");
                assert_eq!(c.custom_patterns[0].action.as_deref(), Some("mask"));
                assert_eq!(c.custom_patterns[0].replacement, None);
                assert_eq!(c.custom_patterns[1].replacement.as_deref(), Some("***"));
                assert_eq!(c.default_action, "block");
                assert_eq!(c.max_buffer_bytes, 1024);
                assert_eq!(c.on_buffer_exceeded, "fail_open");
            }
            _ => panic!("expected Pii variant"),
        }
        // A row without `replacement` serialises without the key
        // (skip_serializing_if), so older documents round-trip untouched.
        let ser = serde_json::to_value(&g).unwrap();
        let pats = ser["custom_patterns"].as_array().unwrap();
        assert!(pats[0].get("replacement").is_none());
        assert_eq!(pats[1]["replacement"], "***");
    }

    #[test]
    fn resource_trait_uses_name_and_guardrails_kind() {
        let mut g: Guardrail = serde_json::from_value(json!({
            "name": "g1",
            "kind": "keyword",
            "patterns": []
        }))
        .unwrap();
        g.runtime_id = "uuid-1".into();
        assert_eq!(<Guardrail as Resource>::kind(), "guardrails");
        assert_eq!(g.id(), "uuid-1");
        assert_eq!(g.name(), "g1");
    }
}
