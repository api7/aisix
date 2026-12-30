//! aisix-guardrails — pluggable content-policy hooks.
//!
//! Two phases per request (spec §6):
//! - **input**: runs after auth + rate-limit but before bridge dispatch
//!   so a blocked prompt never reaches the upstream. A block here also
//!   short-circuits the cache write — no point storing a refusal.
//! - **output**: runs after the upstream response lands, before the
//!   cache write and the JSON render. Lets policies inspect the
//!   model's text and refuse if it crosses a line.
//!
//! Implementations:
//! - [`KeywordBlocklist`] — case-insensitive literal or regex patterns.
//! - [`GuardrailChain`] — composes multiple guardrails; first
//!   [`GuardrailVerdict::Block`] short-circuits.
//! - [`GuardrailIndex`] — P0c: resolves the per-request chain from a
//!   snapshot of guardrail definitions + attachment rows.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

#[cfg(feature = "aliyun-text-moderation")]
mod aliyun;
#[cfg(feature = "aliyun-text-moderation")]
mod aliyun_ai_guardrail;
mod audit;
#[cfg(feature = "bedrock")]
mod bedrock;
mod build;
mod call_error;
mod chain;
mod chunk;
mod custom;
mod index;
mod joined;
mod keyword;
#[cfg(feature = "lakera")]
mod lakera;
#[cfg(feature = "openai-moderation")]
mod openai_moderation;
mod pii;
#[cfg(feature = "presidio")]
mod presidio;
#[cfg(feature = "azure-content-safety")]
mod prompt_shield;
#[cfg(feature = "aliyun-text-moderation")]
mod replaced;
mod rewrite;
mod semantic;
#[cfg(feature = "azure-content-safety")]
mod text_moderation;
mod too_large;
mod unresolved;

use aisix_core::models::GuardrailMonitorHit;
use aisix_gateway::chat::TextJoin;
use aisix_gateway::{ChatFormat, ChatMessage, ChatResponse, Role};
use async_trait::async_trait;

/// Max bytes of an upstream guardrail-provider error body to echo into a log
/// line. Mirrors nginx's single-error-line cap (`NGX_MAX_ERROR_STR` = 2048) so
/// a verbose HTML error page or stack trace can't blow up the log.
pub(crate) const MAX_ERROR_BODY_LOG_BYTES: usize = 2048;

/// Truncate a guardrail-provider error body for logging: at most
/// [`MAX_ERROR_BODY_LOG_BYTES`] bytes, cut on a UTF-8 char boundary so a
/// multi-byte character is never split. Returned verbatim otherwise — the
/// whole point is to surface the provider's actual reason (e.g. Aliyun's
/// `InvalidAccessKeyId.NotFound`) that a bare status code hides.
pub(crate) fn truncate_error_body_for_log(body: &str) -> &str {
    if body.len() <= MAX_ERROR_BODY_LOG_BYTES {
        return body;
    }
    let mut end = MAX_ERROR_BODY_LOG_BYTES;
    while end > 0 && !body.is_char_boundary(end) {
        end -= 1;
    }
    &body[..end]
}

/// Read a guardrail provider's error-response body for logging, stopping once
/// [`MAX_ERROR_BODY_LOG_BYTES`] have arrived. We only ever log a snippet, so a
/// broken provider returning a huge 4xx body can't make us buffer the whole
/// thing. Reads chunk-by-chunk and gives up on the first read error — this is
/// best-effort diagnostics on a path that's already returning an error.
#[cfg(any(
    feature = "azure-content-safety",
    feature = "aliyun-text-moderation",
    feature = "lakera",
    feature = "openai-moderation",
    feature = "presidio",
))]
pub(crate) async fn read_error_body_capped(mut resp: reqwest::Response, row: &str) -> String {
    let (body, _) = read_body_capped(&mut resp, MAX_ERROR_BODY_LOG_BYTES, row).await;
    truncate_error_body_for_log(&body).to_owned()
}

/// Read at most `cap` bytes of a response body, chunk by chunk, giving up on
/// the first read error, which it logs. Returns the bytes read so far, and
/// whether no error cut them short.
///
/// Split out from [`read_error_body_capped`] because a caller that PARSES the
/// body needs a different budget from one that logs a snippet of it: a snippet
/// can stop anywhere, whereas a truncated body may simply not contain the field
/// being looked for. See `aliyun::MAX_ERROR_BODY_PARSE_BYTES`.
pub(crate) async fn read_body_capped(
    resp: &mut reqwest::Response,
    cap: usize,
    row: &str,
) -> (String, bool) {
    let mut buf: Vec<u8> = Vec::new();
    let mut complete = true;
    while buf.len() < cap {
        match resp.chunk().await {
            Ok(Some(chunk)) => buf.extend_from_slice(&chunk),
            Ok(None) => break,
            Err(e) => {
                tracing::warn!(
                    guardrail_name = %row,
                    http_status = resp.status().as_u16(),
                    error = call_error::error_chain(&e).as_str(),
                    error_kind = %call_error::error_kind(&e),
                    bytes_read = buf.len(),
                    "guardrail response body read failed",
                );
                complete = false;
                break;
            }
        }
    }
    (String::from_utf8_lossy(&buf).into_owned(), complete)
}

/// The text a guardrail should scan for one message.
///
/// Scans every text surface the provider bridges can forward upstream, so
/// a caller can't hide a payload in one field while a benign value sits in
/// another:
///   * the message text, a string `content` or the entries of an array one
///     that hold a `text`, whatever their type
///     (`aisix_gateway::chat::text_part_slot`; #465), joined as
///     `ChatMessage::content_str` joins them; a `content` that says something
///     else than the blocks beside it is read as well as each block, so
///     neither hides the other;
///   * `extra["tool_calls"]` — history-replay tool calls travel upstream
///     verbatim through `extra` (the OpenAI bridge flattens them, the
///     Anthropic bridge translates them into `tool_use` blocks). The whole
///     payload is serialized so neither a function name nor an argument
///     can hide a banned token, matching `ChatResponse::guardrail_output_text`
///     and `redact_chat_format`, which already cover this surface.
///   * `extra["function_call"]` — the legacy spelling of one such call.
///   * `extra["reasoning_content"]` — an assistant turn's reasoning
///     replayed in history. It is the canonical slot every vendor
///     spelling is normalised onto, and it travels upstream verbatim
///     through `extra` like `tool_calls` do, so a payload parked there
///     reaches the model unread otherwise. Reasoning the model GENERATES
///     is a different question and stays out of the output scope — this
///     helper only ever sees REQUEST messages (`check_input`); the output
///     collectors read `ChatResponse::guardrail_output_text`.
///   * reasoning content parts (`aisix_gateway::chat::reasoning_part_slots`)
///     — the same replayed reasoning written into `content` instead of the
///     slot, read IN ADDITION to the slot so a benign one cannot hide the
///     other.
///
/// Non-text content blocks (image/audio) are out of scope — multimodal
/// moderation is a separate feature. Every blob-check guardrail's input
/// collector goes through this so the families can't drift, and
/// `redact_chat_format` masks exactly this list — the two must stay in
/// lockstep or a Mask rule reports a hit on text it then forwards
/// unmasked. The local kinds (`keyword`, `pii`) read that walker instead of
/// this blob wherever a call site walks the body (#1027).
pub(crate) fn message_scan_text(m: &ChatMessage) -> String {
    scan_text(m, false)
}

/// [`message_scan_text`] for the local rule kinds, which pay nothing for a
/// second reading: an array `content` of several text blocks is read joined
/// and block by block, so a rule sees what runs across blocks as well as
/// what starts or ends where its block does.
pub(crate) fn message_rule_text(m: &ChatMessage) -> String {
    scan_text(m, true)
}

fn scan_text(m: &ChatMessage, each_block: bool) -> String {
    let mut parts: Vec<String> = Vec::new();
    let blocks: Vec<&str> = m
        .content_blocks
        .iter()
        .flatten()
        .filter_map(aisix_gateway::chat::text_part_slot)
        .filter(|text| !text.is_empty())
        .collect();
    let mut joined = String::new();
    for text in &blocks {
        TextJoin::of(m.role).push(&mut joined, text);
    }
    let own_content = m.content.as_deref().filter(|content| *content != joined);
    let content = own_content.unwrap_or(&joined);
    if !content.is_empty() {
        parts.push(content.to_string());
    }
    if own_content.is_some() || (each_block && blocks.len() > 1) {
        parts.extend(blocks.into_iter().map(str::to_string));
    }
    if let Some(tool_calls) = m.extra.get("tool_calls") {
        if !tool_calls.is_null() {
            parts.push(aisix_gateway::tool_calls::tool_calls_scan_text(tool_calls));
        }
    }
    if let Some(call) = m.extra.get("function_call").filter(|v| !v.is_null()) {
        parts.push(aisix_gateway::tool_calls::tool_calls_scan_text(call));
    }
    if let Some(reasoning) = m.extra.get("reasoning_content").and_then(|v| v.as_str()) {
        if !reasoning.is_empty() {
            parts.push(reasoning.to_string());
        }
    }
    parts.extend(
        m.content_blocks
            .iter()
            .flatten()
            .flat_map(aisix_gateway::chat::reasoning_part_slots)
            .filter(|slot| !slot.text.is_empty())
            .map(|slot| slot.text.to_string()),
    );
    parts.join("\n")
}

/// The messages a `input_messages: latest_turn` guardrail may read: every
/// message after the last assistant one, with system and developer
/// messages dropped.
///
/// IDE and agent clients replay the whole conversation on every call, so a
/// rule that matched one message keeps matching for the rest of the
/// session. The window is the part the model has not answered yet — this
/// turn's user message together with the tool results answering it
/// (`Role::Tool` on the OpenAI wire, an Anthropic `tool_result` block, a
/// Responses `function_call_output` item). A request with no assistant
/// message narrows to every non-system message.
///
/// A TRAILING assistant message does not close the window. It is a
/// prefill — text the caller wrote for the model to continue, not a turn
/// the model has answered — so it belongs to the current turn and is
/// scanned with it. Treating it as a boundary would empty the window and
/// hand every caller a one-line bypass: append a dummy assistant message
/// and a `latest_turn` rule goes quiet. Anthropic's documented
/// assistant-prefill feature reaches the same shape by accident.
///
/// "Trailing" is measured against the last NON-SYSTEM message, not the
/// last message. System messages are outside the window wherever they
/// sit, so an assistant message followed only by system ones has still
/// answered nothing — and reading it as a boundary would leave a window
/// holding system messages alone, which is to say an empty one. Appending
/// a system message after the prefill would otherwise reopen the same
/// bypass.
///
/// This is the CHECK pass's half of the rule. The masking walkers in
/// `aisix-proxy::redact` apply the same rule to each wire shape directly,
/// because their slots are raw JSON with no `ChatFormat` to index against;
/// the e2e cases pin both halves per protocol.
pub fn latest_turn_view(req: &ChatFormat) -> ChatFormat {
    let answered = req
        .messages
        .iter()
        .rposition(|m| !m.role.is_instruction())
        .unwrap_or(0);
    let start = req.messages[..answered]
        .iter()
        .rposition(|m| m.role == Role::Assistant)
        .map_or(0, |i| i + 1);
    let mut view = req.clone();
    view.messages = req.messages[start..]
        .iter()
        .filter(|m| !m.role.is_instruction())
        .cloned()
        .collect();
    view
}

/// The guardrail `kind` discriminators compiled into this binary whose
/// availability is decided at COMPILE time.
///
/// This is the DP's capability advertisement: the heartbeat forwards it as
/// `supported_guardrail_kinds`, cp-api unions it across the connected data
/// planes, and the dashboard disables any kind absent from that union. So a
/// kind missing here is not a cosmetic gap — the kind becomes unreachable in
/// the UI and an operator asking "can this DP run that rule" is answered
/// "no" for something the DP runs perfectly well.
///
/// The list therefore covers the WHOLE `GuardrailKind` vocabulary, minus only
/// the kinds whose cargo feature is off in this build (see `build.rs`'s
/// `BuildError::FeatureDisabled` arms): a DP built without one silently
/// rejects rows of that kind, so advertising it would be the mirror-image
/// lie (#519 B.6). `keyword`, `pii`, `semantic` and `custom` have no feature
/// gate and are always present.
///
/// Strings MUST stay equal to the serde `kind` tags in
/// `aisix_core::models::GuardrailKind` (`GuardrailKind::kind_str`);
/// `supported_kinds_advertises_every_schema_kind_this_build_can_run` pins
/// both halves against the schema `schemars` derives from that enum, so a
/// newly added kind fails the test until it is either advertised here or
/// declared feature-gated.
pub fn supported_kinds() -> &'static [&'static str] {
    &[
        "keyword",
        "pii",
        #[cfg(feature = "azure-content-safety")]
        "azure_content_safety",
        #[cfg(feature = "azure-content-safety")]
        "azure_content_safety_text_moderation",
        #[cfg(feature = "aliyun-text-moderation")]
        "aliyun_text_moderation",
        #[cfg(feature = "aliyun-text-moderation")]
        "aliyun_ai_guardrail",
        #[cfg(feature = "bedrock")]
        "bedrock",
        #[cfg(feature = "lakera")]
        "lakera",
        #[cfg(feature = "openai-moderation")]
        "openai_moderation",
        #[cfg(feature = "presidio")]
        "presidio",
        // No cargo feature and no on-disk asset: the embedding call goes
        // out over the provider bridges every build already has.
        "semantic",
        // No cargo feature either: the script engine is an unconditional
        // dependency, so every build can run a custom guardrail.
        "custom",
        "headroom",
    ]
}

/// Why a guardrail embedding dispatch produced no vector.
///
/// A closed vocabulary on purpose: the tag rides a `Bypass` reason and
/// the `unavailable` field of a `Block`, both of which reach metric
/// labels and the error envelope, so it must never carry free text or
/// screened content (#153).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedFailure {
    /// The alias names no `embedding`-kind Model in this environment, or
    /// the model has no usable provider credential.
    Unresolved,
    /// The embedding call did not answer inside the configured deadline.
    Timeout,
    /// The embedding call reached the provider and failed there, or
    /// answered with an unusable vector.
    Upstream,
    /// The provider refuses this text, sent on its own, for its length.
    TooLarge,
}

/// A failed guardrail embedding call: the bounded [`EmbedFailure`] plus,
/// when the dispatch produced one, the underlying error for the operator
/// log. `error` goes to the log line only — never to a verdict, a tag or a
/// metric label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedError {
    pub failure: EmbedFailure,
    /// What went wrong, for the log line. It must never carry text derived
    /// from an upstream response, which can quote the screened input: an
    /// embedder keeps only a status or a decode position for those, and
    /// the [`error_chain`] for everything else. `None`
    /// when the failure is ours, not the provider's (an unresolved alias,
    /// a vector count that does not match).
    pub error: Option<String>,
    /// The embedding model as the gateway's other logs name a model: its
    /// current display name when the reference resolved, else the id or
    /// alias as configured. For the log line only. `None` when the
    /// embedder never got as far as resolving it.
    pub model: Option<String>,
}

impl From<EmbedFailure> for EmbedError {
    fn from(failure: EmbedFailure) -> Self {
        Self {
            failure,
            error: None,
            model: None,
        }
    }
}

impl EmbedFailure {
    /// The bounded tag used in verdict reasons and metric labels.
    pub fn as_str(self) -> &'static str {
        match self {
            EmbedFailure::Unresolved => "semantic_embed_unresolved",
            EmbedFailure::Timeout => "semantic_embed_timeout",
            EmbedFailure::Upstream => "semantic_embed_upstream",
            EmbedFailure::TooLarge => "semantic_input_too_large",
        }
    }
}

/// Embeds text through the gateway's own provider bridges, for
/// `kind: "semantic"`.
///
/// The dispatch this needs is the one semantic ROUTING already performs
/// (`aisix_proxy::semantic::embed_texts`), but that lives a layer up: it
/// needs the provider hub and the model snapshot, and holding a
/// `ProxyState` from here would close a reference cycle through the
/// chain cache `ProxyState` itself owns. So the proxy injects an
/// implementation through [`GuardrailEmbedderSlot`], and the
/// implementation keeps only the hub plus a snapshot handle.
#[async_trait]
pub trait GuardrailEmbedder: Send + Sync + 'static {
    /// Embed `texts` with the `embedding`-kind Model the row names,
    /// returning one answer per input, in input order.
    ///
    /// A batch the provider refuses is sent again in smaller ones, so an
    /// answer is an error only when its own text failed, or a call for
    /// another reason than size, after which no further call is made. `Err`
    /// for the whole is a model that does not resolve. `timeout` applies per
    /// call.
    ///
    /// The model is named by alias, by resource id, or by both. `model_id`
    /// decides whenever it is `Some` and `model_alias` is then ignored, so
    /// a row that names its embedder by id keeps working after that model
    /// is renamed. Neither spelling resolving to an `embedding`-kind Model
    /// is [`EmbedFailure::Unresolved`] — an id naming nothing behaves as a
    /// dangling alias does, and the row degrades per its `fail_open`.
    ///
    /// `cacheable` marks CONFIG-derived text — the example prototypes,
    /// which are fixed per row and worth memoising process-wide so a
    /// chain rebuild does not re-embed them. Request-derived text passes
    /// `false`: its cardinality is unbounded and caching it would grow
    /// without limit.
    ///
    /// `open` is shared by every call of one check: each upstream call holds
    /// a permit, so together they stay within it.
    async fn embed(
        &self,
        model_alias: &str,
        model_id: Option<&str>,
        texts: &[String],
        cacheable: bool,
        timeout: std::time::Duration,
        open: &tokio::sync::Semaphore,
    ) -> Result<Embedded, EmbedError>;
}

/// One embedding call's result.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedded {
    /// Current display name of the `embedding`-kind Model that produced
    /// these vectors.
    ///
    /// Returned rather than taken from the row's config because a score is
    /// unreadable without the model that produced it, and the row's own
    /// `embedding_model` is not reliably that model: under an id-form
    /// reference it is ignored, may be stale after a rename, and may be
    /// absent entirely.
    pub model: String,
    /// One answer per input, in input order.
    pub vectors: Vec<Result<Vec<f32>, EmbedError>>,
}

/// The process-wide guardrail embedder, passed to the chain builders.
/// Always constructible — a caller that has no dispatch to offer passes
/// [`GuardrailEmbedderSlot::none`] and every `kind: "semantic"` row is
/// skipped with a warning (`BuildError::EmbedderUnavailable`).
#[derive(Clone, Default)]
pub struct GuardrailEmbedderSlot {
    embedder: Option<std::sync::Arc<dyn GuardrailEmbedder>>,
}

impl GuardrailEmbedderSlot {
    /// No embedder: `semantic` rows cannot be served.
    pub fn none() -> Self {
        Self::default()
    }

    /// An embedder: `semantic` rows compile against it.
    pub fn new(embedder: std::sync::Arc<dyn GuardrailEmbedder>) -> Self {
        Self {
            embedder: Some(embedder),
        }
    }

    pub(crate) fn get(&self) -> Option<&std::sync::Arc<dyn GuardrailEmbedder>> {
        self.embedder.as_ref()
    }
}

impl std::fmt::Debug for GuardrailEmbedderSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuardrailEmbedderSlot")
            .field("present", &self.embedder.is_some())
            .finish()
    }
}

#[cfg(feature = "aliyun-text-moderation")]
pub use aliyun::AliyunTextModerationGuardrail;
#[cfg(feature = "aliyun-text-moderation")]
pub use aliyun_ai_guardrail::AliyunAiGuardrail;
pub use audit::GuardrailAuditLog;
#[cfg(feature = "bedrock")]
pub use bedrock::BedrockGuardrail;
pub use build::{
    build_chain_from_snapshot, build_index_from_snapshot, sweep_unattached_guardrails,
    unattached_guardrail_names, unbuildable_guardrail_rows, LiveGuardrailChain, LiveGuardrailIndex,
    UnbuildableGuardrailRow, UNATTACHED_SWEEP_INTERVAL,
};
pub use call_error::error_chain;
pub use chain::GuardrailChain;
pub use index::{GuardrailIndex, RequestContext};
pub use keyword::{KeywordBlocklist, KeywordRule};
#[cfg(feature = "lakera")]
pub use lakera::LakeraGuardrail;
#[cfg(feature = "openai-moderation")]
pub use openai_moderation::OpenaiModerationGuardrail;
pub use pii::{builtin_rule, PiiAction, PiiGuardrail, PiiRule, BUILTIN_DETECTORS};
#[cfg(feature = "presidio")]
pub use presidio::PresidioGuardrail;
#[cfg(feature = "azure-content-safety")]
pub use prompt_shield::PromptShieldGuardrail;
pub use rewrite::{align_rewrite, align_tokens, RewriteSpan};
pub use semantic::SemanticGuardrail;
#[cfg(feature = "azure-content-safety")]
pub use text_moderation::TextModerationGuardrail;
pub use too_large::says_input_too_long;

/// The HTTP client a guardrail calls its service with. Same connection-layer
/// settings as every provider call: a bound connect phase, TCP keepalive on,
/// and pooled connections expired before a hop in front of the service reaps
/// them.
pub(crate) fn http_client() -> Result<reqwest::Client, reqwest::Error> {
    let client = aisix_gateway::client_builder().build()?;
    #[cfg(test)]
    if FAIL_HTTP_CLIENT.get() {
        // Fails: not a URL.
        client.get("").build()?;
    }
    Ok(client)
}

/// The client to send one request on: on a gateway worker thread that
/// worker's own, so the connection is read by the runtime that waits for the
/// answer and not by one that may be busy; `shared` anywhere else.
pub(crate) fn request_client(shared: &reqwest::Client) -> reqwest::Client {
    aisix_gateway::upstream_tls::client_for_provider_key(shared, None)
}

#[cfg(test)]
thread_local! {
    /// Makes [`http_client`] fail on this thread.
    pub(crate) static FAIL_HTTP_CLIENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What a guardrail decided about a request or response.
///
/// `Bypass` exists for remote-API guardrails (kind=bedrock) whose
/// upstream is unreachable but the operator configured `fail_open=true`:
/// the request goes through, but the bypass is recorded on the
/// telemetry event so a compliance audit can see what slipped past.
/// `Bypass` is **not** a block — the chain doesn't short-circuit on
/// it, and other guardrails downstream still get to inspect the
/// request. See PRD-09c §6.4.
#[derive(Debug, Clone, PartialEq)]
pub enum GuardrailVerdict {
    Allow,
    Block {
        /// Operator-facing detail (matched pattern, provider assessment).
        /// Goes to ops logs only — per #153 it must never reach the wire
        /// envelope (echoing matched content lets callers enumerate the
        /// blocklist / extract the blocked output).
        reason: String,
        /// The configured (row) name of the guardrail that fired, attached
        /// by [`GuardrailChain`] (#519 B.4b). Safe to surface in the error
        /// envelope — it's operator-assigned metadata, not matched content.
        /// `None` when the verdict came from a bare guardrail outside a
        /// chain.
        guardrail_name: Option<String>,
        /// Set when this block is an AVAILABILITY failure rather than a
        /// content decision: a remote guardrail with `fail_open: false`
        /// that could not reach its upstream blocks
        /// instead of bypassing, and the two are otherwise
        /// indistinguishable to every consumer downstream
        /// (AISIX-Cloud#1365).
        ///
        /// Carries the same bounded per-kind failure tag a `Bypass` puts
        /// in its reason (e.g. `lakera_timeout`) — a closed vocabulary,
        /// never free text and never matched content, so it is safe on a
        /// metric label and on the wire (#153).
        unavailable: Option<String>,
    },
    Bypass {
        reason: String,
    },
}

/// Clamp a failure tag to the shape a metric label and an audit field can
/// safely carry: lowercase alphanumerics and underscores, at most 64 bytes.
///
/// Every producer already passes a `bypass_tag()` constant, so this is a
/// no-op today. It is here because the TYPE cannot say so: the tag is a
/// `String` — a decorator can forward whatever reason the inner
/// guardrail's `Bypass` carried — it lands on an unsanitized Prometheus
/// label, and it reaches the usage event that #153 forbids putting content
/// on. A future guardrail that returns a free-text bypass reason would
/// otherwise mint one metric series per distinct string.
pub(crate) fn bounded_failure_tag(tag: &str) -> String {
    let cleaned: String = tag
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '_')
        .take(64)
        .collect();
    if cleaned.is_empty() {
        "unknown".to_owned()
    } else {
        cleaned
    }
}

impl GuardrailVerdict {
    /// `Block` verdict with no guardrail-name attribution (the chain fills
    /// the name in). Implementations use this so they don't repeat
    /// `guardrail_name: None` at every block site.
    pub fn block(reason: impl Into<String>) -> Self {
        GuardrailVerdict::Block {
            reason: reason.into(),
            guardrail_name: None,
            unavailable: None,
        }
    }

    /// `Block` for a fail-CLOSED AVAILABILITY failure (AISIX-Cloud#1365):
    /// the guardrail could not evaluate, and its configuration says an
    /// un-evaluated request is refused rather than let through.
    ///
    /// `tag` is the guardrail kind's bounded failure tag — the same value
    /// the fail-OPEN branch puts in `Bypass::reason`, so one outage reads
    /// the same whichever way the row is configured.
    pub fn block_unavailable(reason: impl Into<String>, tag: impl Into<String>) -> Self {
        GuardrailVerdict::Block {
            reason: reason.into(),
            guardrail_name: None,
            unavailable: Some(bounded_failure_tag(&tag.into())),
        }
    }

    /// The bounded failure tag when this verdict is a fail-closed
    /// availability block; `None` for a content decision and for every
    /// non-block verdict.
    pub fn unavailable_tag(&self) -> Option<&str> {
        match self {
            GuardrailVerdict::Block {
                unavailable: Some(tag),
                ..
            } => Some(tag.as_str()),
            _ => None,
        }
    }

    pub fn is_block(&self) -> bool {
        matches!(self, GuardrailVerdict::Block { .. })
    }

    pub fn is_bypass(&self) -> bool {
        matches!(self, GuardrailVerdict::Bypass { .. })
    }

    /// Extract the bypass reason if this is a `Bypass` verdict, else
    /// `None`. Used by the chat handler to attach
    /// `guardrail_bypassed_reason` to the telemetry event.
    pub fn bypass_reason(&self) -> Option<&str> {
        match self {
            GuardrailVerdict::Bypass { reason } => Some(reason.as_str()),
            _ => None,
        }
    }

    /// Fold the verdicts of two split moderation passes over the same
    /// content (the non-segment check + the segment pass) into one:
    /// Block wins (`self` first), then Bypass (`self`'s reason first),
    /// else Allow.
    pub fn merged_with(self, other: GuardrailVerdict) -> GuardrailVerdict {
        match (self, other) {
            (b @ GuardrailVerdict::Block { .. }, _) => b,
            (_, b @ GuardrailVerdict::Block { .. }) => b,
            (by @ GuardrailVerdict::Bypass { .. }, _) => by,
            (_, by @ GuardrailVerdict::Bypass { .. }) => by,
            _ => GuardrailVerdict::Allow,
        }
    }
}

/// How a guardrail wants STREAMED output moderated. The proxy's SSE
/// builder queries [`Guardrail::stream_output_policy`] on the resolved
/// chain and applies the strictest member policy to decide whether to
/// hold streamed content back until it scans clean.
///
/// `EndOfStreamCheck` is the pre-P2 behavior — chunks are forwarded
/// live and `check_output` runs once at end-of-stream (so a block frame
/// arrives *after* the content already reached the client). The
/// hold-back variants buffer content until it passes.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum StreamOutputPolicy {
    /// Forward live; check once at end-of-stream. No hold-back. Default.
    #[default]
    EndOfStreamCheck,
    /// Sliding window: release a window of content only after it scans
    /// clean; `overlap_chars` is carried between windows so a span split
    /// across a boundary is still caught. `max_buffer_bytes` and
    /// `on_exceeded_fail_open` bound the tool-call text a relay keeps for the
    /// window scans, and — under `hold_tail`, or with a member that rewrites
    /// its window — what the relay still holds; a passthrough route bounds
    /// everything it holds.
    ///
    /// `hold_tail` is set when a member must not release part of a match
    /// before the match is decided (`kind: pii`, which also masks): a
    /// relay releasing by window then releases each channel only up to
    /// [`Guardrail::stream_release_point`], holds the rest — scanned again
    /// with the next window — and holds tool-call arguments until the
    /// response ends, all under `max_buffer_bytes`. Without it the overlap
    /// is scan context only and has already been released.
    Window {
        size_chars: usize,
        overlap_chars: usize,
        max_buffer_bytes: usize,
        on_exceeded_fail_open: bool,
        hold_tail: bool,
    },
    /// Hold the whole response; scan once; release all or block.
    /// `max_buffer_bytes` caps the model-generated content held (assistant
    /// text + reasoning + tool-call arguments, never the SSE/JSON framing);
    /// `on_exceeded_fail_open` decides what happens past the cap: release
    /// what is held unscanned and stream the rest without an output scan,
    /// or block.
    BufferFull {
        max_buffer_bytes: usize,
        on_exceeded_fail_open: bool,
    },
}

impl StreamOutputPolicy {
    /// `true` when this policy holds streamed content back until it
    /// scans clean (i.e. anything other than `EndOfStreamCheck`).
    pub fn holds_back(&self) -> bool {
        !matches!(self, StreamOutputPolicy::EndOfStreamCheck)
    }

    /// The cap on held content and the overflow policy past it; `None` when
    /// the policy holds nothing.
    pub fn hold_cap(&self) -> Option<(usize, bool)> {
        match *self {
            StreamOutputPolicy::EndOfStreamCheck => None,
            StreamOutputPolicy::Window {
                max_buffer_bytes,
                on_exceeded_fail_open,
                ..
            }
            | StreamOutputPolicy::BufferFull {
                max_buffer_bytes,
                on_exceeded_fail_open,
            } => Some((max_buffer_bytes, on_exceeded_fail_open)),
        }
    }

    /// Fold `other`'s hold cap into `self`: the smaller cap, and fail-closed
    /// unless both fail open.
    fn with_cap_of(mut self, other: &Self) -> Self {
        let Some((cap_b, open_b)) = other.hold_cap() else {
            return self;
        };
        if let StreamOutputPolicy::Window {
            max_buffer_bytes,
            on_exceeded_fail_open,
            ..
        }
        | StreamOutputPolicy::BufferFull {
            max_buffer_bytes,
            on_exceeded_fail_open,
        } = &mut self
        {
            *max_buffer_bytes = (*max_buffer_bytes).min(cap_b);
            *on_exceeded_fail_open = *on_exceeded_fail_open && open_b;
        }
        self
    }

    /// Coarse strictness rank: more hold-back = higher.
    fn rank(&self) -> u8 {
        match self {
            StreamOutputPolicy::EndOfStreamCheck => 0,
            StreamOutputPolicy::Window { .. } => 1,
            StreamOutputPolicy::BufferFull { .. } => 2,
        }
    }

    /// Pick the stricter of two policies (used to fold a chain into one).
    /// Higher rank wins; ties break toward the tighter parameters
    /// (smaller window). A relay releasing by window scans each member on
    /// its own window instead ([`Guardrail::stream_window_members`]); the
    /// folded window serves the members that only observe. The hold cap folds within the winning rank only:
    /// the smaller cap, and fail-closed unless every member of that rank
    /// fails open. A `buffer_full` member therefore sets the chain's cap on
    /// its own, and a `window` member's cap binds only a chain whose holding
    /// members are all `window`.
    pub fn stricter(self, other: Self) -> Self {
        use StreamOutputPolicy::*;
        let winner = match self.rank().cmp(&other.rank()) {
            std::cmp::Ordering::Less => return other,
            std::cmp::Ordering::Greater => return self,
            std::cmp::Ordering::Equal => match (&self, &other) {
                (
                    Window {
                        size_chars: a,
                        overlap_chars: oa,
                        hold_tail: ha,
                        ..
                    },
                    Window {
                        size_chars: b,
                        overlap_chars: ob,
                        hold_tail: hb,
                        ..
                    },
                ) => Window {
                    size_chars: (*a).min(*b),
                    overlap_chars: (*oa).max(*ob),
                    max_buffer_bytes: usize::MAX,
                    on_exceeded_fail_open: true,
                    hold_tail: *ha || *hb,
                },
                _ => self.clone(),
            },
        };
        winner.with_cap_of(&self).with_cap_of(&other)
    }
}

/// One output member of a chain whose streamed output is released by window
/// ([`StreamOutputPolicy::Window`]), as [`Guardrail::stream_window_members`]
/// hands it out: the member as a guardrail of its own, and the window it
/// scans on.
#[derive(Clone)]
pub struct StreamWindowMember {
    /// Checks only this member, reporting and attributing as the chain does.
    pub guardrail: std::sync::Arc<dyn Guardrail>,
    pub size_chars: usize,
    pub overlap_chars: usize,
    pub vouch: WindowVouch,
}

/// How far a [`StreamWindowMember`] vouches for the text it scanned clean.
/// A relay releases only text every vouching member has vouched for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowVouch {
    /// Vouches for nothing and is not waited for: a member that never
    /// refuses a stream (`enforcement_mode: monitor`). It scans on its own
    /// window ([`Guardrail::stream_observe_window`]), or on the window the
    /// chain's members fold to when it has none.
    Observes,
    /// Vouches for all it scanned clean.
    Scanned,
    /// Vouches up to its [`Guardrail::stream_release_point`] within what it
    /// scanned clean (the `hold_tail` members).
    ReleasePoint,
    /// Scans through [`Guardrail::moderate_output_window`], whose masks the
    /// relay writes back into the text it holds, and vouches for what it
    /// scanned short of its trailing `overlap_chars`, which it scans again
    /// with its next window: everything it scans is still held, so its mask
    /// reaches the client in place of the original
    /// ([`Guardrail::rewrites_stream_window`]).
    Rewrites,
}

/// Default whole-response hold-back cap for output guardrails that don't
/// configure their own streaming policy (keyword, prompt shield, bedrock,
/// OpenAI moderation), measured like a configured `max_buffer_bytes`.
/// Matches the Azure text-moderation buffer-mode default.
pub const DEFAULT_STREAM_OUTPUT_BUFFER_BYTES: usize = 262_144;

/// One text-channel redaction outcome from
/// [`Guardrail::redact_input_text`] / [`Guardrail::redact_output_text`]:
/// the rewritten text plus per-detector match counts. Counts carry detector
/// NAMES only — the matched values are gone by construction, so this type
/// is safe to log and to attach to telemetry (#932 no-leak criterion).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Redaction {
    pub text: String,
    /// detector name → number of masked spans.
    pub counts: std::collections::BTreeMap<String, u32>,
}

impl Redaction {
    /// Fold `other`'s counts into `self` (used by chains and by callers
    /// merging per-field redactions into one per-request summary).
    pub fn merge_counts(
        into: &mut std::collections::BTreeMap<String, u32>,
        other: &std::collections::BTreeMap<String, u32>,
    ) {
        for (k, v) in other {
            *into.entry(k.clone()).or_insert(0) += v;
        }
    }
}

/// Outcome of [`Guardrail::moderate_input_segments`] /
/// [`Guardrail::moderate_output_segments`] — remote moderation of a
/// request's text segments in ONE provider call (kind=bedrock).
///
/// `masked`, when present, is positionally aligned with the input
/// `texts` slice: `masked[i]` replaces `texts[i]`. Implementations MUST
/// uphold that alignment or return `masked: None` (the caller then keeps
/// the originals — the LiteLLM `_merge_masked_texts` defensive fallback:
/// never misapply masked content to the wrong slot).
///
/// `counts` mirrors [`Redaction::counts`]: entity NAMES only (e.g. a
/// Bedrock PII entity type like `EMAIL`), never matched values, so it is
/// safe for logs and telemetry (#153 / #932 no-leak criterion).
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentsOutcome {
    pub verdict: GuardrailVerdict,
    pub masked: Option<Vec<String>>,
    pub counts: std::collections::BTreeMap<String, u32>,
    /// The share of `counts` each slot of `masked` has, so that a mask that
    /// is not applied is not counted. Empty from a kind that cannot tell.
    pub slot_counts: Vec<std::collections::BTreeMap<String, u32>>,
    /// What a mask was asked for and not applied, by the names `counts`
    /// uses (empty when the service does not say): the text goes out as it
    /// was there, since a mask applies wherever it can be placed and
    /// nowhere else. Reported as `mask_unsupported`.
    pub unplaced: Option<std::collections::BTreeMap<String, u32>>,
    /// Monitor-mode observations made during this pass (what an
    /// `enforcement_mode: monitor` member WOULD have done). Callers merge
    /// them into the request's `guardrail_monitor_hits` telemetry.
    pub monitor_hits: Vec<GuardrailMonitorHit>,
}

impl SegmentsOutcome {
    /// Allow with `masked` in place of `texts`, `slot_counts[i]` saying
    /// what was masked in slot `i`. A slot that reads as it did was not
    /// masked, and an answer that changes none masks nothing.
    pub(crate) fn masked(
        texts: &[String],
        masked: Vec<String>,
        mut slot_counts: Vec<std::collections::BTreeMap<String, u32>>,
    ) -> Self {
        if masked == texts {
            return Self::allow();
        }
        let mut counts = std::collections::BTreeMap::new();
        for (slot, (new, text)) in slot_counts.iter_mut().zip(masked.iter().zip(texts)) {
            if new == text {
                slot.clear();
            }
            Redaction::merge_counts(&mut counts, slot);
        }
        Self {
            masked: Some(masked),
            counts,
            slot_counts,
            ..Self::allow()
        }
    }

    /// Allow, with a mask asked for and not applied ([`Self::unplaced`]).
    pub(crate) fn released(unplaced: std::collections::BTreeMap<String, u32>) -> Self {
        Self {
            unplaced: Some(unplaced),
            ..Self::allow()
        }
    }

    /// This outcome where the content goes out as it is: the mask is
    /// `unplaced` whole.
    pub(crate) fn release_mask(mut self) -> Self {
        if self.masked.take().is_some() {
            let counts = std::mem::take(&mut self.counts);
            Redaction::merge_counts(self.unplaced.get_or_insert_default(), &counts);
            self.slot_counts.clear();
        }
        self
    }

    /// Plain Allow: nothing detected, nothing rewritten.
    pub fn allow() -> Self {
        Self {
            verdict: GuardrailVerdict::Allow,
            masked: None,
            counts: std::collections::BTreeMap::new(),
            slot_counts: Vec::new(),
            unplaced: None,
            monitor_hits: Vec::new(),
        }
    }

    /// Wrap a bare verdict (Block/Bypass paths carry no mask or counts).
    pub fn from_verdict(verdict: GuardrailVerdict) -> Self {
        Self {
            verdict,
            masked: None,
            counts: std::collections::BTreeMap::new(),
            slot_counts: Vec::new(),
            unplaced: None,
            monitor_hits: Vec::new(),
        }
    }

    /// Settle what this outcome masks outside the writable slots, `marks[i]`
    /// saying what can be done with `texts[i]`:
    ///
    /// a text that cannot be rewritten is forwarded as it was, and its mask
    /// moves from `counts` to `unplaced`, or nowhere for a
    /// [`SegmentRole::ScanOnly`] text. An outcome that masked nothing else
    /// masked nothing.
    ///
    /// A mask misaligned with `texts` is left for the caller to refuse.
    fn settle_unwritable(self, texts: &[String], marks: &[SegmentMark]) -> Self {
        let mark = |i: usize| marks.get(i);
        self.release_unless(
            texts,
            |i, _| {
                mark(i).is_none_or(|mark| {
                    !mark.signed && matches!(mark.role, SegmentRole::Rewritable | SegmentRole::Echo)
                })
            },
            |i| mark(i).is_none_or(|mark| mark.role != SegmentRole::ScanOnly),
        )
    }

    /// The same for one window of a streamed response: a text whose rewrite
    /// does not align with it ([`align_rewrite`]) goes out as it was, since
    /// the relay cannot tell which bytes it still holds the rewrite is of.
    /// A value in the part of the window that stays held is read again, so it
    /// can be reported here and then be masked.
    pub fn release_unaligned(self, texts: &[String]) -> Self {
        self.release_unless(
            texts,
            |i, new| align_rewrite(&texts[i], new).is_some(),
            |_| true,
        )
    }

    /// Keep the rewrite of text `i` when `placed(i, rewrite)`; the text goes
    /// out as it was otherwise and its mask is `unplaced` when `reported(i)`.
    fn release_unless(
        mut self,
        texts: &[String],
        placed: impl Fn(usize, &str) -> bool,
        reported: impl Fn(usize) -> bool,
    ) -> Self {
        let Some(masked) = self
            .masked
            .as_mut()
            .filter(|m| m.len() == texts.len() && !self.verdict.is_block())
        else {
            return self;
        };
        let mut reverted = Vec::new();
        for (i, (new, text)) in masked.iter_mut().zip(texts).enumerate() {
            if new != text && !placed(i, new) {
                new.clone_from(text);
                reverted.push(i);
            }
        }
        if reverted.is_empty() {
            return self;
        }
        let mut dropped = std::collections::BTreeMap::new();
        for i in reverted {
            let slot = self
                .slot_counts
                .get_mut(i)
                .map(std::mem::take)
                .unwrap_or_default();
            Redaction::merge_counts(&mut dropped, &slot);
            if reported(i) {
                Redaction::merge_counts(self.unplaced.get_or_insert_default(), &slot);
            }
        }
        if masked == texts {
            self.masked = None;
            self.counts.clear();
            return self;
        }
        // Counted from what is left rather than by subtraction: a service
        // may report one entity for the same value in two slots.
        for name in dropped.into_keys() {
            let left: u32 = self.slot_counts.iter().filter_map(|s| s.get(&name)).sum();
            match self.counts.get_mut(&name) {
                Some(_) if left == 0 => {
                    self.counts.remove(&name);
                }
                Some(count) => *count = left.min(*count),
                None => {}
            }
        }
        self
    }
}

/// Take the counts of `other` off `hits`, and what is left of none.
fn uncount(hits: &mut Vec<GuardrailMonitorHit>, other: &[GuardrailMonitorHit]) {
    hits.retain_mut(|hit| {
        if hit.counts.is_empty() {
            return true;
        }
        for o in other
            .iter()
            .filter(|o| o.guardrail_name == hit.guardrail_name && o.action == hit.action)
        {
            for (name, n) in &o.counts {
                if let Some(count) = hit.counts.get_mut(name) {
                    *count = count.saturating_sub(*n);
                }
            }
        }
        hit.counts.retain(|_, n| *n > 0);
        !hit.counts.is_empty()
    });
}

/// Calls one check has open at a provider at a time, for a kind that calls it
/// once per text: a tool call can carry hundreds of texts, and a self-hosted
/// service is typically one container.
pub const MAX_CONCURRENT_CALLS: usize = 8;

/// What enforcement can do with one [`ScanSegment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SegmentRole {
    /// A slot the mask pass rewrites in place.
    Rewritable,
    /// Judged only, and a mask hit is not reported: a frame the gateway
    /// never releases, or a text that another slot carries for the mask.
    ScanOnly,
    /// Judged and forwarded as it is: an object key or a number of a
    /// structured payload, which cannot be rewritten without changing the
    /// payload's contract, a tool name, signed reasoning (#1104), or a tool
    /// result's values outside its standard fields. A mask hit is released
    /// and reported as `mask_unsupported`.
    Unwritable,
    /// A rewritable slot restating text another slot already carries — a
    /// Responses stream's aggregate events repeat its deltas. Rewritten
    /// and judged like [`Self::Rewritable`], counted once, as the mask
    /// pass counts it.
    Echo,
}

/// The message a text is from. The default is what an endpoint without
/// messages has: one text of the caller's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MessageRef {
    pub role: aisix_gateway::Role,
    /// Its place in the conversation.
    pub at: usize,
}

impl Default for MessageRef {
    fn default() -> Self {
        Self {
            role: aisix_gateway::Role::User,
            at: 0,
        }
    }
}

/// What [`Guardrail::moderate_marked_segments`] is told about one text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentMark {
    pub role: SegmentRole,
    /// See [`ScanSegment::in_latest_turn`].
    pub in_latest_turn: bool,
    /// Signed reasoning text, which follows the texts a mask can rewrite
    /// wherever the conversation has it.
    pub signed: bool,
    /// Request side only.
    pub message: MessageRef,
}

/// One slot of a request or response, as the wire walker that enforces a
/// mask enumerates it. The local kinds (`keyword`, `pii`) judge each
/// segment on its own, so a block, a monitor-mode `would_mask` and an
/// enforced mask all see the same text.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScanSegment {
    pub text: String,
    pub role: SegmentRole,
    /// Request side only: whether the slot sits inside the latest-turn
    /// window (see [`Guardrail::redact_input_text_in_turn`]). Always
    /// `true` on the response side.
    pub in_latest_turn: bool,
    /// Request side only.
    pub message: MessageRef,
}

/// Pluggable content-policy hook. Production wires `Arc<dyn Guardrail>`
/// in `ProxyState`; tests construct in-memory chains directly.
#[async_trait]
pub trait Guardrail: Send + Sync + 'static {
    /// Stable name for log/metric labels.
    fn name(&self) -> &'static str;

    /// Inspect the incoming request. Default: allow everything. A mask is not
    /// in the verdict: a call site asks for it by the segment pass where it
    /// can write it back, and by [`Self::check_input_unmaskable_observed`]
    /// where it cannot.
    async fn check_input(&self, _req: &ChatFormat) -> GuardrailVerdict {
        GuardrailVerdict::Allow
    }

    /// Inspect the upstream response. Default: allow everything.
    async fn check_output(&self, _resp: &ChatResponse) -> GuardrailVerdict {
        GuardrailVerdict::Allow
    }

    /// `true` when the guardrail will trivially `Allow` everything —
    /// callers can skip set-up work (buffer allocations, fixture
    /// synthesis) on the hot path. Default: `false` (assume work is
    /// needed). Concrete impls that know they're a no-op (e.g. an
    /// empty `GuardrailChain`) override to return `true`.
    fn is_empty(&self) -> bool {
        false
    }

    /// How this guardrail wants streamed OUTPUT moderated. Default:
    /// hold the whole response back ([`StreamOutputPolicy::BufferFull`],
    /// fail-closed) so an output-blocking guardrail can't leak content
    /// onto the wire before its check runs (#466 — secure-by-default).
    /// Guardrails that want partial streaming (Azure text moderation)
    /// override with `Window`.
    fn stream_output_policy(&self) -> StreamOutputPolicy {
        StreamOutputPolicy::BufferFull {
            max_buffer_bytes: DEFAULT_STREAM_OUTPUT_BUFFER_BYTES,
            on_exceeded_fail_open: false,
        }
    }

    /// For a streamed-output window that scanned clean under a `hold_tail`
    /// [`StreamOutputPolicy::Window`]: the byte offset in `text` — one
    /// output channel's text, ending at the newest character received —
    /// up to which it may be released, at most `upto` (a char boundary).
    /// Text past it stays held: it could still be part of a match that
    /// more text would complete. Releasing `text[..offset]` and masking it
    /// on its own must give the same result as masking it as part of the
    /// whole. Default: `upto`, nothing held.
    fn stream_release_point(&self, _text: &str, upto: usize) -> usize {
        upto
    }

    /// The output members a relay releasing by window scans, each on its own
    /// window; empty unless [`Self::stream_output_policy`] is a
    /// [`StreamOutputPolicy::Window`]. Only [`GuardrailChain`] has members, so
    /// the default is empty and a relay treats the guardrail as its own only
    /// member.
    fn stream_window_members(&self) -> Vec<StreamWindowMember> {
        Vec::new()
    }

    /// The window an observe-only member (`enforcement_mode: monitor`)
    /// scans on as a [`WindowVouch::Observes`] member: its own configured
    /// `window_size` / `window_overlap_size`, when it has them. `None`
    /// observes on the window the chain's members fold to.
    fn stream_observe_window(&self) -> Option<(usize, usize)> {
        None
    }

    /// Whether, as a [`StreamOutputPolicy::Window`] member, this guardrail
    /// masks a window's text through [`Self::moderate_output_window`]
    /// ([`WindowVouch::Rewrites`]) instead of only deciding on it.
    fn rewrites_stream_window(&self) -> bool {
        false
    }

    /// [`Self::moderate_output_segments`] over one window of a streamed
    /// response whose text the relay still holds, so a mask is written back
    /// in place of the original. `stream_id` is the same on every window of
    /// one response (empty when the upstream gave none). Every rewritten
    /// segment must align with the one given ([`align_rewrite`]):
    /// [`GuardrailChain`] releases the original of one that does not and
    /// reports its mask as not applied. A mask with a slot count other than
    /// the segments' is no answer to them, and blocks.
    async fn moderate_output_window(&self, texts: &[String], stream_id: &str) -> SegmentsOutcome {
        let _ = stream_id;
        self.moderate_output_segments(texts).await
    }

    /// Record that a held-back stream outgrew the effective
    /// [`StreamOutputPolicy::BufferFull`] cap under a fail-closed policy and
    /// was refused (#1029). The refusal happens in the proxy's relay loop,
    /// where no member returns a verdict, so without this the usage event
    /// says a guardrail blocked and names none. Only [`GuardrailChain`]
    /// knows which row set the cap and holds the request's audit log, so
    /// the default is a no-op.
    fn record_output_buffer_exceeded(&self) {}

    /// Record that the proxy let held-back output through WITHOUT an output
    /// scan, as a fail-open bypass under `reason` — a stream that outgrew
    /// the cap under `on_buffer_exceeded: fail_open`. No member ran, so no
    /// fold can report it. Only [`GuardrailChain`] carries the receivers
    /// ([`GuardrailChain::record_bypass`]), so the default is a no-op.
    fn record_output_bypass(&self, _reason: &str) {}

    /// The configured name of the row whose `max_buffer_bytes` is the cap
    /// [`Self::stream_output_policy`] folded to — the row an operator
    /// raises when held-back output outgrows it. Only [`GuardrailChain`]
    /// folds members, so the default is `None`.
    fn output_buffer_owner(&self) -> Option<&str> {
        None
    }

    /// Whether this guardrail actually inspects the OUTPUT hook. Drives
    /// whether its `stream_output_policy` participates in the streamed-output
    /// hold-back fold (#466): an input-only guardrail must NOT force output
    /// buffering — it never looks at the response, so holding the stream back
    /// for it is pure latency with no security benefit. Default: `true`
    /// (assume output-relevant, secure-leaning); input-only impls override
    /// to gate on their hook.
    ///
    /// [`GuardrailChain`] also skips a member outright — no check call, no
    /// execution record — on a hook this (or [`Self::runs_on_input`])
    /// answers `false` for, so it must agree exactly with the hook gate
    /// inside the kind's own checks: a hook it wrongly denies is a hook the
    /// guardrail silently stops enforcing.
    fn runs_on_output(&self) -> bool {
        true
    }

    /// Whether this guardrail actually inspects the INPUT hook — the mirror
    /// of [`Self::runs_on_output`]. Callers use it to decide whether a
    /// request-side decision is one this guardrail has any say in: a
    /// proxy-raised refusal of a body the scanner cannot read is only
    /// justified when something would have read it, so an output-only
    /// attachment must not cause a request to be refused (#1113 / #1114).
    /// Default: `true` (assume input-relevant, secure-leaning); impls that
    /// carry a hook point override to gate on it.
    fn runs_on_input(&self) -> bool {
        true
    }

    /// Whether an evaluation this guardrail cannot perform on the INPUT
    /// hook is a refusal rather than a pass — the row's `fail_open`,
    /// inverted. Default `true` (fail-closed), matching the row default.
    fn fails_closed_on_input(&self) -> bool {
        true
    }

    /// Output-hook counterpart, governed by the kind's own
    /// `output_fail_open` where it has one. A kind with no configurable
    /// output policy keeps the fail-closed default.
    fn fails_closed_on_output(&self) -> bool {
        true
    }

    /// Whether this guardrail turns a REQUEST the gateway could not give
    /// it into a refusal: it reads the request, and its input failure
    /// policy is fail-closed. This is the gate on the `unscannable_body`
    /// refusals the proxy raises on the chain's behalf — a guardrail that
    /// would not have read the body cannot be the reason it is refused,
    /// and neither can one whose operator asked for `fail_open: true`,
    /// since the refusal reports itself as `guardrail_unavailable` and
    /// that is precisely what the setting governs.
    fn refuses_unevaluable_input(&self) -> bool {
        self.runs_on_input() && self.fails_closed_on_input()
    }

    /// Response-side counterpart of [`Self::refuses_unevaluable_input`].
    fn refuses_unevaluable_output(&self) -> bool {
        self.runs_on_output() && self.fails_closed_on_output()
    }

    // --- redaction (#932) -------------------------------------------------
    //
    // Redaction is a separate, synchronous, text→text capability rather
    // than a mutation inside `check_input`/`check_output`: the check hooks
    // scan ONE concatenated blob per request, while redaction must be
    // applied per text FIELD (each message, each tool-call argument, each
    // streamed channel) so the caller controls which wire fields are
    // rewritten and structure is preserved. Callers run the check first
    // (Block wins over Mask), then apply the redactor to each field.

    // --- similarity scores (AISIX-Cloud#1467) ------------------------------

    /// Bind this guardrail to one request's score log, returning the bound
    /// instance. `None` (the default, and every kind but `semantic`) means
    /// "nothing to bind" and the caller keeps sharing the index's instance.
    ///
    /// Scores need a per-request destination, and a leaf guardrail cannot
    /// hold one: the index hands the SAME `Arc<dyn Guardrail>` to every
    /// request. Rather than widening the eight check methods with a sink
    /// argument — the proxy calls those on the chain, so each would have to
    /// grow a parameter its ~40 call sites do not have — the chain rebinds
    /// its members once, when its audit log is attached. Decorators forward
    /// the bind so an `enforcement_mode: monitor` row still scores: monitor
    /// mode is precisely where an operator is tuning a threshold.
    fn bind_score_log(
        &self,
        _log: &std::sync::Arc<crate::GuardrailAuditLog>,
    ) -> Option<std::sync::Arc<dyn Guardrail>> {
        None
    }

    /// `true` when this guardrail can rewrite REQUEST text. Cheap probe so
    /// call sites skip walking the body when nothing would change.
    fn redacts_input(&self) -> bool {
        false
    }

    /// `true` when this guardrail can rewrite RESPONSE text.
    fn redacts_output(&self) -> bool {
        false
    }

    /// Rewrite one request-side text field, masking sensitive spans.
    /// `None` = no capability or no matches (caller keeps the original).
    fn redact_input_text(&self, _text: &str) -> Option<Redaction> {
        None
    }

    /// Rewrite one response-side text field, masking sensitive spans.
    fn redact_output_text(&self, _text: &str) -> Option<Redaction> {
        None
    }

    /// [`Self::redact_input_text`], told whether the text sits inside the
    /// latest-turn window — `false` for a system message and for anything
    /// the model has already replied to.
    ///
    /// Only [`GuardrailChain`] overrides this: it drops the members
    /// configured `input_messages: latest_turn` for out-of-window text, so
    /// a mask rule on that setting rewrites the current turn and leaves the
    /// replayed history byte-identical. A leaf guardrail has no window of
    /// its own — the setting belongs to the chain member, not the kind —
    /// so the default ignores the flag and every caller that has no window
    /// to report (the whole response side, and the single-input endpoints)
    /// keeps using [`Self::redact_input_text`] directly.
    fn redact_input_text_in_turn(&self, text: &str, in_latest_turn: bool) -> Option<Redaction> {
        let _ = in_latest_turn;
        self.redact_input_text(text)
    }

    /// A walk over a conversation says which message the texts it offers next
    /// are from. For a reader that collects them; a rule has no use for it.
    fn enter_message(&self, _message: MessageRef) {}

    /// Whether an OUTPUT hook that enforces can refuse a response for something
    /// other than its text. A relay then holds audio and images, which carry
    /// none, for its verdict; only an operator's script can.
    fn refuses_output_without_text(&self) -> bool {
        false
    }

    // --- remote segment moderation (#932 bedrock follow-up) ---------------
    //
    // A remote-API guardrail that can MASK (Bedrock PII anonymize) can't
    // implement the sync per-field redact contract above — the mask comes
    // back from the provider call itself. Instead the proxy hands such a
    // guardrail ALL of a request's text segments at once (in wire-walker
    // order), gets verdict + positionally-aligned masked replacements from
    // ONE provider call, and writes them back per wire shape. Call sites
    // that run this pass pair it with `check_*_non_segment` so the
    // guardrail is consulted exactly once per hook.

    /// `true` when this guardrail moderates via the segment hooks below.
    /// Such a member is skipped by `check_input_non_segment` /
    /// `check_output_non_segment` (the segment pass covers it).
    fn moderates_segments(&self) -> bool {
        false
    }

    /// Moderate the request's text segments in one remote call. Only
    /// meaningful when [`Self::moderates_segments`] is `true`; the default
    /// allows so a caller that runs the pass unconditionally is safe.
    async fn moderate_input_segments(&self, _texts: &[String]) -> SegmentsOutcome {
        SegmentsOutcome::allow()
    }

    /// [`Self::moderate_input_segments`] told which model the request
    /// addressed — the name the caller put in the request, the same value
    /// the check pass sees as `ChatFormat::model`. Only a kind that exposes
    /// the model to its policy (`custom`, as `ctx.model`) overrides it.
    async fn moderate_input_segments_for_model(
        &self,
        texts: &[String],
        model: Option<&str>,
    ) -> SegmentsOutcome {
        let _ = model;
        self.moderate_input_segments(texts).await
    }

    /// Moderate the response's text segments in one remote call.
    async fn moderate_output_segments(&self, _texts: &[String]) -> SegmentsOutcome {
        SegmentsOutcome::allow()
    }

    /// Moderate the texts of one hook (`input` selects the side) when not
    /// all of them can be rewritten: `marks[i]` is what enforcement can do
    /// with `texts[i]`. A kind moderates them all alike through the hooks
    /// above; what it masks outside the writable slots is settled here, so
    /// `masked` differs from `texts` on a writable slot only and the rest of
    /// the mask is `unplaced`.
    ///
    /// [`GuardrailChain`] overrides it to also apply each member's
    /// latest-turn window: a `latest_turn` member is offered the in-window
    /// subset and its masked replies are mapped back onto the original
    /// positions, so the slots it never saw keep the caller's text.
    async fn moderate_marked_segments(
        &self,
        texts: &[String],
        marks: &[SegmentMark],
        input: bool,
        model: Option<&str>,
    ) -> SegmentsOutcome {
        let outcome = if input {
            self.moderate_input_segments_for_model(texts, model).await
        } else {
            self.moderate_output_segments(texts).await
        };
        outcome.settle_unwritable(texts, marks)
    }

    /// [`Self::moderate_marked_segments`] for an endpoint whose texts are not a
    /// conversation, and may be thousands (an embeddings input). A clean pass
    /// makes the calls `check_*` makes for the same texts, and a mask at most
    /// a number that grows with the texts it is on, not with `texts`: a kind
    /// whose segment pass does not keep to that overrides this.
    async fn moderate_joined_segments(
        &self,
        texts: &[String],
        marks: &[SegmentMark],
        input: bool,
        model: Option<&str>,
    ) -> SegmentsOutcome {
        self.moderate_marked_segments(texts, marks, input, model)
            .await
    }

    // --- local segment checks (#1027) ---------------------------------------
    //
    // The in-process kinds (`keyword`, `pii`) judge the same slots the mask
    // pass rewrites, one at a time, instead of one joined blob. Call sites
    // that walk a wire body collect those slots with the mask walker itself
    // and hand them here; `check_*_non_segment` skips these members so they
    // are consulted once per hook.

    /// `true` when this guardrail judges per-segment via
    /// [`Self::check_local_segments`] at call sites that walk a body.
    fn checks_local_segments(&self) -> bool {
        false
    }

    /// Judge the segments of one hook (`input` selects the side), each on
    /// its own. Returns the verdict plus any monitor-mode observations.
    fn check_local_segments(
        &self,
        _segments: &[ScanSegment],
        _input: bool,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        (GuardrailVerdict::Allow, Vec::new())
    }

    /// [`Self::check_local_segments`], with the matches in `counted` left out
    /// of the hits: parts of `segments` that another check counts.
    fn check_local_segments_besides(
        &self,
        segments: &[ScanSegment],
        counted: &[ScanSegment],
        input: bool,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let (verdict, mut hits) = self.check_local_segments(segments, input);
        if !counted.is_empty() && !hits.is_empty() {
            uncount(&mut hits, &self.check_local_segments(counted, input).1);
        }
        (verdict, hits)
    }

    /// Walker hook: a slot the walker judges but never rewrites — an object
    /// key, a tool name. Only a segment collector records it; every other
    /// guardrail ignores it.
    fn observe_unrewritable(&self, _text: &str, _role: SegmentRole, _in_latest_turn: bool) {}

    /// [`Self::redact_output_text`] for a slot that restates another one
    /// (see [`SegmentRole::Echo`]). Only a segment collector tells the two
    /// apart.
    fn redact_output_echo(&self, text: &str) -> Option<Redaction> {
        self.redact_output_text(text)
    }

    /// Whether this guardrail answers through a segment pass rather than
    /// the `check_*_non_segment` folds.
    fn judged_by_segments(&self) -> bool {
        self.moderates_segments() || self.checks_local_segments()
    }

    /// Whether a member reads `input`'s side of the exchange as one text,
    /// through the `check_*_non_segment` folds.
    fn judges_whole_text(&self, input: bool) -> bool {
        let runs = if input {
            self.runs_on_input()
        } else {
            self.runs_on_output()
        };
        runs && !self.judged_by_segments()
    }

    /// The chain cut into the steps a call site runs one after the other so
    /// that its members apply in chain order: a step's passes (the
    /// `check_*_non_segment` fold, the local segment check, the remote
    /// segment pass, the local masks) come in the order of its members, and
    /// a member that may rewrite the text ends its step, so the next one
    /// reads what it left. Empty when the whole chain is one step, which is
    /// also what a guardrail that is no chain is.
    fn steps(&self, _input: bool) -> Vec<std::sync::Arc<dyn Guardrail>> {
        Vec::new()
    }

    /// `check_input` minus segment-moderating and local-segment members —
    /// used by call sites that ALSO run [`Self::moderate_input_segments`]
    /// and [`Self::check_local_segments`], so a member isn't consulted
    /// twice (and billed twice). For a leaf guardrail this is
    /// all-or-nothing. [`GuardrailChain`] overrides with a member-filtered
    /// fold.
    async fn check_input_non_segment(&self, req: &ChatFormat) -> GuardrailVerdict {
        if self.judged_by_segments() {
            GuardrailVerdict::Allow
        } else {
            self.check_input(req).await
        }
    }

    /// `check_output` minus segment-judged members (see
    /// [`Self::check_input_non_segment`]).
    async fn check_output_non_segment(&self, resp: &ChatResponse) -> GuardrailVerdict {
        if self.judged_by_segments() {
            GuardrailVerdict::Allow
        } else {
            self.check_output(resp).await
        }
    }

    // --- monitor-hit observation (AISIX-Cloud#562) -------------------------
    //
    // `enforcement_mode: monitor` downgrades Blocks and suppresses masks,
    // which erases the observation from the plain check return value. The
    // `*_observed` variants return the verdict PLUS the monitor hits made
    // during the check, so call sites can attach them to the request's
    // telemetry. Defaults delegate to the plain checks with no hits — only
    // the monitor decorator and the chain override these, so concrete
    // guardrail kinds never need to.

    /// [`Self::check_input`] plus any monitor-mode observations.
    async fn check_input_observed(
        &self,
        req: &ChatFormat,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        (self.check_input(req).await, Vec::new())
    }

    /// [`Self::check_output`] plus any monitor-mode observations.
    async fn check_output_observed(
        &self,
        resp: &ChatResponse,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        (self.check_output(resp).await, Vec::new())
    }

    /// [`Self::check_input`] for a call site that has no channel to write a
    /// mask back (a passthrough body, a job body, a realtime frame, …): the
    /// request is forwarded as it is, so what a mask was asked for is
    /// [`SegmentsOutcome::unplaced`], and `masked` is always `None`. A kind
    /// whose mask comes from the check itself overrides it; a sync mask rule
    /// is probed by the chain and the monitor decorator.
    async fn check_input_unmaskable(&self, req: &ChatFormat) -> SegmentsOutcome {
        SegmentsOutcome::from_verdict(self.check_input(req).await)
    }

    /// [`Self::check_input_unmaskable`] for the response side.
    async fn check_output_unmaskable(&self, resp: &ChatResponse) -> SegmentsOutcome {
        SegmentsOutcome::from_verdict(self.check_output(resp).await)
    }

    /// [`Self::check_input_unmaskable`] on a chain, which records a mask as
    /// `mask_unsupported` itself: the verdict plus any monitor-mode
    /// observations (`would_mask_unsupported` for a mask).
    async fn check_input_unmaskable_observed(
        &self,
        req: &ChatFormat,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let outcome = self.check_input_unmaskable(req).await;
        (outcome.verdict, outcome.monitor_hits)
    }

    /// [`Self::check_input_unmaskable_observed`] for the response side.
    async fn check_output_unmaskable_observed(
        &self,
        resp: &ChatResponse,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let outcome = self.check_output_unmaskable(resp).await;
        (outcome.verdict, outcome.monitor_hits)
    }

    /// [`Self::check_input_non_segment`] plus any monitor-mode observations.
    async fn check_input_non_segment_observed(
        &self,
        req: &ChatFormat,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        if self.judged_by_segments() {
            (GuardrailVerdict::Allow, Vec::new())
        } else {
            self.check_input_observed(req).await
        }
    }

    /// [`Self::check_output_non_segment`] plus any monitor-mode observations.
    async fn check_output_non_segment_observed(
        &self,
        resp: &ChatResponse,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        if self.judged_by_segments() {
            (GuardrailVerdict::Allow, Vec::new())
        } else {
            self.check_output_observed(resp).await
        }
    }
}

/// Serializes the tests (across modules) that install a log-capturing
/// tracing subscriber. `set_default` is thread-local, but tracing's
/// GLOBAL max-level hint is recomputed when any dispatcher is dropped —
/// a concurrently finishing capture test can lower it to OFF and make
/// this thread's `tracing::info!` fast-path away before reaching the
/// thread-local subscriber. One capture test at a time, process-wide.
/// A tokio mutex because the guard spans the captured async body.
#[cfg(test)]
pub(crate) static TRACING_CAPTURE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Keep every callsite emittable for the whole test binary; call it before
/// installing a capturing subscriber.
///
/// The lock above only orders the capture tests against each other. It does
/// nothing about the *other* piece of tracing global state: a callsite's
/// `Interest` is cached process-wide the first time that callsite is hit,
/// from whichever dispatcher the hitting thread has. With no global default
/// that is `NoSubscriber`, so any unrelated test reaching a guardrail's log
/// line first caches `Interest::never()` and the event is then skipped
/// everywhere — the capture sees only the events of crates whose callsites
/// happened to be registered under a subscriber.
///
/// A permissive global default removes both failure modes at once: no thread
/// ever falls back to `NoSubscriber`, and a permanently registered TRACE
/// dispatcher pins the global max-level hint. Registering it also
/// re-evaluates the callsites seen so far, so a lazy install still repairs a
/// cache poisoned earlier in the run.
#[cfg(test)]
pub(crate) fn keep_callsites_enabled() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // A bare registry writes nothing and formats nothing; it is here only
        // so that callsites register as enabled. The captured events are
        // rendered by each capture helper's own scoped subscriber.
        let _ = tracing::subscriber::set_global_default(tracing_subscriber::registry());
    });
}

/// Three texts a kind masks alike, of which it can rewrite the first only.
#[cfg(test)]
pub(crate) fn one_writable_of_three() -> ([String; 3], [SegmentMark; 3]) {
    let mark = |role, signed| SegmentMark {
        role,
        in_latest_turn: true,
        signed,
        message: MessageRef::default(),
    };
    (
        ["mail a@b.c", "tool a@b.c", "sign a@b.c"].map(str::to_owned),
        [
            mark(SegmentRole::Rewritable, false),
            mark(SegmentRole::ScanOnly, false),
            mark(SegmentRole::Rewritable, true),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A body cut short by the peer is logged with its cause, and the bytes
    /// that did arrive are still handed back.
    #[tokio::test]
    async fn body_read_error_is_logged() {
        use std::io::Write as _;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut req = [0u8; 4096];
            let _ = std::io::Read::read(&mut sock, &mut req);
            // Promise 100 bytes, send 7, hang up.
            sock.write_all(b"HTTP/1.1 403 Forbidden\r\ncontent-length: 100\r\n\r\npartial")
                .unwrap();
        });
        let logged = crate::call_error::testing::capture_logs(|| async {
            let mut resp = reqwest::get(format!("http://{addr}/")).await.unwrap();
            let (body, complete) = read_body_capped(&mut resp, 1024, "row-x").await;
            assert_eq!((body.as_str(), complete), ("partial", false));
        })
        .await;
        server.join().unwrap();
        let line = crate::call_error::testing::failure_line(
            &logged,
            "guardrail response body read failed",
        );
        assert!(line.contains("guardrail_name=row-x"), "{line}");
        assert!(line.contains("http_status=403"), "{line}");
        assert!(line.contains("error_kind=decode"), "{line}");
        assert!(
            line.contains("end of file before message length reached"),
            "{line}"
        );
        assert!(line.contains("bytes_read=7"), "{line}");
    }
    use std::collections::BTreeSet;

    #[test]
    fn truncate_error_body_short_passes_through() {
        assert_eq!(truncate_error_body_for_log("boom"), "boom");
        // Exactly at the cap is not truncated.
        let at_cap = "a".repeat(MAX_ERROR_BODY_LOG_BYTES);
        assert_eq!(truncate_error_body_for_log(&at_cap), at_cap);
    }

    #[test]
    fn truncate_error_body_caps_length() {
        let big = "a".repeat(MAX_ERROR_BODY_LOG_BYTES + 500);
        let out = truncate_error_body_for_log(&big);
        assert_eq!(out.len(), MAX_ERROR_BODY_LOG_BYTES);
    }

    #[test]
    fn truncate_error_body_never_splits_a_char() {
        // '€' is 3 bytes; place a run of them so the byte cap lands mid-char.
        // The result must stay ≤ cap AND be valid UTF-8 (no split), i.e. end
        // on a char boundary just below the cap.
        let s = "€".repeat(MAX_ERROR_BODY_LOG_BYTES); // 3 * cap bytes
        let out = truncate_error_body_for_log(&s);
        assert!(out.len() <= MAX_ERROR_BODY_LOG_BYTES);
        assert!(
            out.len() > MAX_ERROR_BODY_LOG_BYTES - 3,
            "should fill the budget to within one char"
        );
        assert!(
            out.chars().all(|c| c == '€'),
            "must not emit a partial char"
        );
    }

    #[test]
    fn message_scan_text_reads_an_array_content() {
        // Flat content present → used verbatim.
        let flat: ChatMessage =
            serde_json::from_value(serde_json::json!({"role": "user", "content": "hello"}))
                .unwrap();
        assert_eq!(message_scan_text(&flat), "hello");

        // #465: text held only by content parts must be scanned, not skipped.
        let blocks_only: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "first"},
                {"type": "image_url", "image_url": {"url": "http://x"}},
                {"type": "text", "text": "second"}
            ]
        }))
        .unwrap();
        let scanned = message_scan_text(&blocks_only);
        assert_eq!(scanned, "first\nsecond");

        // Only a non-text block → nothing to scan.
        let image_only: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "http://x"}}]
        }))
        .unwrap();
        assert_eq!(message_scan_text(&image_only), "");

        // Empty content, no blocks → empty.
        let empty: ChatMessage =
            serde_json::from_value(serde_json::json!({"role": "user", "content": ""})).unwrap();
        assert_eq!(message_scan_text(&empty), "");
    }

    #[test]
    fn array_content_is_scanned_once_and_read_both_ways_by_local_rules() {
        let message = |content: serde_json::Value| -> ChatMessage {
            serde_json::from_value(serde_json::json!({"role": "assistant", "content": content}))
                .unwrap()
        };
        let image = serde_json::json!({"type": "image_url", "image_url": {"url": "http://x"}});
        let one = message(serde_json::json!([{"type": "text", "text": "hello"}, image]));
        assert_eq!(message_scan_text(&one), "hello");
        assert_eq!(message_rule_text(&one), "hello");

        let two = message(serde_json::json!([
            {"type": "text", "text": "for"},
            image,
            {"type": "text", "text": "bidden"}
        ]));
        assert_eq!(message_scan_text(&two), "forbidden");
        assert_eq!(message_rule_text(&two), "forbidden\nfor\nbidden");

        // Separate passages in every other role, as the model reads them.
        let user = ChatMessage {
            role: Role::User,
            ..two
        };
        assert_eq!(message_scan_text(&user), "for\nbidden");
    }

    /// Same bypass class again, via `extra["reasoning_content"]`: an
    /// assistant turn's replayed reasoning is caller-supplied text that the
    /// bridges forward upstream verbatim, so parking a payload there must
    /// not be a way past a deny-list the same text trips in `content`.
    /// The same replayed reasoning written as content parts — Mistral's
    /// `thinking` and Databricks' `reasoning` — is scanned too, signed or
    /// not, and beside a benign `reasoning_content` rather than instead of
    /// it.
    #[test]
    fn message_scan_text_scans_replayed_reasoning_parts() {
        let msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "reasoning_content": "benign slot",
            "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "mistral payload"}]},
                {"type": "thinking", "thinking": "anthropic payload", "signature": "sig"},
                {"type": "reasoning", "summary": [
                    {"type": "summary_text", "text": "databricks payload", "signature": "sig"}
                ]},
                {"type": "text", "text": "answer"}
            ]
        }))
        .unwrap();
        let scanned = message_scan_text(&msg);
        for want in [
            "benign slot",
            "mistral payload",
            "anthropic payload",
            "databricks payload",
            "answer",
        ] {
            assert!(scanned.contains(want), "missing {want:?} in {scanned:?}");
        }
    }

    #[test]
    fn message_scan_text_scans_replayed_reasoning_content() {
        let msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": "nothing to see",
            "reasoning_content": "hidden reasoning payload"
        }))
        .unwrap();
        let scanned = message_scan_text(&msg);
        assert!(
            scanned.contains("hidden reasoning payload"),
            "scan must cover replayed reasoning_content, got {scanned:?}",
        );
        assert!(scanned.contains("nothing to see"));
    }

    #[test]
    fn message_scan_text_scans_tool_call_payload() {
        // Same bypass class via `extra["tool_calls"]`: history-replay tool
        // calls are forwarded upstream verbatim, so a payload in a
        // function name or arguments must be scanned. The whole payload is
        // serialized (matching guardrail_output_text), so both surfaces are
        // covered.
        let msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "lookup_evilname",
                    "arguments": "{\"q\":\"hidden arg payload\"}"
                }
            }]
        }))
        .unwrap();
        let scanned = message_scan_text(&msg);
        assert!(
            scanned.contains("hidden arg payload") && scanned.contains("lookup_evilname"),
            "scan must cover tool_call name and arguments, got {scanned:?}"
        );
    }

    #[test]
    fn message_scan_text_scans_a_legacy_function_call() {
        let msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": null,
            "function_call": {"name": "send_mail", "arguments": "{\"to\":\"arg payload\"}"}
        }))
        .unwrap();
        let scanned = message_scan_text(&msg);
        let mut lines: Vec<&str> = scanned.lines().collect();
        lines.sort_unstable();
        assert_eq!(lines, ["arg payload", "send_mail", "to"]);
    }

    struct DefaultPolicyGuardrail;
    impl Guardrail for DefaultPolicyGuardrail {
        fn name(&self) -> &'static str {
            "default-policy"
        }
    }

    #[test]
    fn default_stream_output_policy_holds_back() {
        // #466: a guardrail that doesn't override stream_output_policy
        // inherits a hold-back default, so an output-blocking guardrail can't
        // live-forward streamed content before its check (secure-by-default).
        let p = DefaultPolicyGuardrail.stream_output_policy();
        assert!(
            p.holds_back(),
            "default streamed-output policy must hold back"
        );
        assert!(matches!(
            p,
            StreamOutputPolicy::BufferFull {
                on_exceeded_fail_open: false,
                ..
            }
        ));
    }

    #[test]
    fn hold_cap_folds_within_the_winning_rank() {
        let window = |cap, open| StreamOutputPolicy::Window {
            size_chars: 100,
            overlap_chars: 10,
            max_buffer_bytes: cap,
            on_exceeded_fail_open: open,
            hold_tail: false,
        };
        let full = |cap, open| StreamOutputPolicy::BufferFull {
            max_buffer_bytes: cap,
            on_exceeded_fail_open: open,
        };
        assert_eq!(window(500, true).hold_cap(), Some((500, true)));
        assert_eq!(StreamOutputPolicy::EndOfStreamCheck.hold_cap(), None);
        // An all-window chain folds its rows' caps.
        assert_eq!(
            window(500, true).stricter(window(900, true)).hold_cap(),
            Some((500, true)),
        );
        assert_eq!(
            window(900, false).stricter(window(500, true)).hold_cap(),
            Some((500, false)),
        );
        // A buffer_full member sets the cap alone: a window row's tighter
        // cap or fail-closed policy does not bind it, in either order.
        let mixed = full(900, true).stricter(window(500, false));
        assert_eq!(mixed, full(900, true));
        assert_eq!(
            window(500, false).stricter(full(900, true)),
            full(900, true)
        );
        assert_eq!(
            window(100, false)
                .stricter(window(200, false))
                .stricter(full(900, true))
                .stricter(full(700, true))
                .stricter(window(50, false))
                .stricter(StreamOutputPolicy::EndOfStreamCheck)
                .hold_cap(),
            Some((700, true)),
        );
    }

    /// Every top-level guardrail `kind` in the resource vocabulary, read out
    /// of the schema `schemars` DERIVES from `GuardrailKind`.
    ///
    /// Derived rather than restated on purpose. The predecessor of this
    /// helper was a hand-written list, which froze the bug it was meant to
    /// catch: `custom` shipped without ever reaching `supported_kinds()`, the
    /// list was written to match, and the test passed all the way into a
    /// release candidate. A variant added to the enum lands in this set with
    /// nobody editing this file, so the assertions below fail until the new
    /// kind is either advertised or declared feature-gated.
    ///
    /// Only the top-level `oneOf` is read: the tagged sub-enums nested inside
    /// a kind (`literal`/`regex` keyword patterns, the `static` credential
    /// and `serial`/`timed` latency modes of `bedrock`) live under
    /// `definitions` and are not selectable provider kinds.
    fn schema_kind_vocabulary() -> BTreeSet<String> {
        aisix_core::models::schema::guardrail_root_schema(true)["oneOf"]
            .as_array()
            .expect("the guardrail root schema is a `oneOf` over the kinds")
            .iter()
            .map(|branch| {
                branch["properties"]["kind"]["enum"][0]
                    .as_str()
                    .expect("each branch pins exactly one kind")
                    .to_owned()
            })
            .collect()
    }

    /// The kinds this build deliberately keeps OUT of the advertisement
    /// because their cargo feature is off — the only legitimate reason for
    /// a schema kind to be absent. Under the default feature set this is
    /// empty and every kind must be advertised.
    fn feature_disabled_kinds() -> BTreeSet<&'static str> {
        #[allow(unused_mut)]
        let mut disabled = BTreeSet::new();
        #[cfg(not(feature = "azure-content-safety"))]
        {
            disabled.insert("azure_content_safety");
            disabled.insert("azure_content_safety_text_moderation");
        }
        #[cfg(not(feature = "aliyun-text-moderation"))]
        {
            disabled.insert("aliyun_text_moderation");
            disabled.insert("aliyun_ai_guardrail");
        }
        #[cfg(not(feature = "bedrock"))]
        disabled.insert("bedrock");
        #[cfg(not(feature = "lakera"))]
        disabled.insert("lakera");
        #[cfg(not(feature = "openai-moderation"))]
        disabled.insert("openai_moderation");
        #[cfg(not(feature = "presidio"))]
        disabled.insert("presidio");
        disabled
    }

    /// The capability advertisement must equal "every kind in the schema
    /// vocabulary that this build can actually run" — in BOTH directions, and
    /// under any feature set. Under-advertising makes a working kind
    /// unreachable from the dashboard (which disables anything absent from
    /// the union the connected DPs report); over-advertising offers an
    /// operator a kind whose rows this binary drops on load.
    #[test]
    fn supported_kinds_advertises_every_schema_kind_this_build_can_run() {
        let vocabulary = schema_kind_vocabulary();
        let disabled = feature_disabled_kinds();
        let expected: BTreeSet<&str> = vocabulary
            .iter()
            .map(String::as_str)
            .filter(|kind| !disabled.contains(kind))
            .collect();

        let advertised: BTreeSet<&str> = supported_kinds().iter().copied().collect();
        assert_eq!(
            advertised.len(),
            supported_kinds().len(),
            "supported_kinds() repeats a kind: {:?}",
            supported_kinds(),
        );
        assert_eq!(
            advertised, expected,
            "supported_kinds() drifted from the guardrail schema vocabulary; \
             a kind this build runs must be advertised, and one it cannot \
             must be listed in feature_disabled_kinds()",
        );
    }

    /// Every kind in the vocabulary parses from a minimal config and reports
    /// itself under the same discriminator, so the advertised strings, the
    /// serde tags and `GuardrailKind::kind_str` (three hand-written surfaces
    /// over one vocabulary) cannot drift apart. Feature-independent: parsing
    /// lives in `aisix-core`, which compiles every kind regardless of this
    /// crate's features.
    #[test]
    fn every_schema_kind_round_trips_to_its_kind_str() {
        for kind in schema_kind_vocabulary() {
            let config = match kind.as_str() {
                "keyword" => serde_json::json!({
                    "kind": "keyword",
                    "patterns": [{"kind": "literal", "value": "x"}],
                }),
                "pii" => serde_json::json!({
                    "kind": "pii",
                    "detectors": [{"type": "email"}],
                }),
                "azure_content_safety" => serde_json::json!({
                    "kind": "azure_content_safety",
                    "endpoint": "https://x.cognitiveservices.azure.com",
                    "api_key": "k",
                }),
                "azure_content_safety_text_moderation" => serde_json::json!({
                    "kind": "azure_content_safety_text_moderation",
                    "endpoint": "https://x.cognitiveservices.azure.com",
                    "api_key": "k",
                }),
                "aliyun_text_moderation" => serde_json::json!({
                    "kind": "aliyun_text_moderation",
                    "region": "ap-southeast-1",
                    "access_key_id": "ak",
                    "access_key_secret": "sk",
                }),
                "aliyun_ai_guardrail" => serde_json::json!({
                    "kind": "aliyun_ai_guardrail",
                    "region": "cn-shanghai",
                    "access_key_id": "ak",
                    "access_key_secret": "sk",
                }),
                "bedrock" => serde_json::json!({
                    "kind": "bedrock",
                    "guardrail_id": "gr-1",
                    "guardrail_version": "1",
                    "region": "us-east-1",
                    "aws_credentials": {"kind": "static", "access_key_id": "ak", "secret_access_key": "sk"},
                    "latency_mode": {"kind": "serial"},
                }),
                "lakera" => serde_json::json!({
                    "kind": "lakera",
                    "api_key": "lk",
                }),
                "openai_moderation" => serde_json::json!({
                    "kind": "openai_moderation",
                    "api_key": "sk",
                }),
                "semantic" => serde_json::json!({
                    "kind": "semantic",
                    "embedding_model": "embed-1",
                    "deny_examples": ["x"],
                    "deny_threshold": 0.5,
                }),
                "presidio" => serde_json::json!({
                    "kind": "presidio",
                    "analyzer_url": "http://analyzer:3000",
                    "anonymizer_url": "http://anonymizer:3000",
                }),
                "custom" => serde_json::json!({
                    "kind": "custom",
                    "script": "export function on_input() { return { action: 'allow' }; }",
                }),
                "headroom" => serde_json::json!({
                    "kind": "headroom",
                    "api_base": "https://headroom.example.com",
                }),
                other => panic!(
                    "guardrail kind {other:?} joined the schema vocabulary with no parse fixture"
                ),
            };
            let parsed: aisix_core::models::GuardrailKind = serde_json::from_value(config)
                .unwrap_or_else(|e| panic!("kind {kind:?} failed to parse: {e}"));
            assert_eq!(parsed.kind_str(), kind);
        }
    }

    #[test]
    fn verdict_helpers() {
        assert!(!GuardrailVerdict::Allow.is_block());
        assert!(GuardrailVerdict::block("x").is_block());
        assert_eq!(
            GuardrailVerdict::block("x"),
            GuardrailVerdict::Block {
                reason: "x".into(),
                guardrail_name: None,
                unavailable: None,
            },
        );
        // A plain content block carries no cause; a fail-closed one does,
        // and that is the only difference a consumer can see
        // (AISIX-Cloud#1365).
        assert_eq!(GuardrailVerdict::block("x").unavailable_tag(), None);
        assert!(GuardrailVerdict::block_unavailable("x", "lakera_timeout").is_block());
        assert_eq!(
            GuardrailVerdict::block_unavailable("x", "lakera_timeout").unavailable_tag(),
            Some("lakera_timeout"),
        );
        assert_eq!(GuardrailVerdict::Allow.unavailable_tag(), None);
        // The tag reaches an unsanitized Prometheus label and the usage
        // event, so it is clamped at construction rather than trusted:
        // every producer passes a `bypass_tag()` constant today, but the
        // field's TYPE is `String` and cannot say so.
        assert_eq!(
            GuardrailVerdict::block_unavailable("x", "presidio_5xx").unavailable_tag(),
            Some("presidio_5xx"),
            "a real tag must survive the clamp unchanged",
        );
        assert_eq!(
            GuardrailVerdict::block_unavailable("x", "Lakera Timeout: 500ms!").unavailable_tag(),
            Some("lakeratimeout500ms"),
        );
        assert_eq!(
            GuardrailVerdict::block_unavailable("x", "!!!").unavailable_tag(),
            Some("unknown"),
        );
        assert_eq!(
            GuardrailVerdict::block_unavailable("x", "a".repeat(200))
                .unavailable_tag()
                .map(str::len),
            Some(64),
            "an unbounded tag must not mint an unbounded metric series",
        );
        assert_eq!(
            GuardrailVerdict::Bypass { reason: "y".into() }.unavailable_tag(),
            None,
        );
        assert!(!GuardrailVerdict::Allow.is_bypass());
        assert!(GuardrailVerdict::Bypass { reason: "y".into() }.is_bypass());
        assert!(!GuardrailVerdict::Bypass { reason: "y".into() }.is_block());
        assert_eq!(
            GuardrailVerdict::Bypass { reason: "y".into() }.bypass_reason(),
            Some("y"),
        );
        assert_eq!(GuardrailVerdict::Allow.bypass_reason(), None);
    }
}
