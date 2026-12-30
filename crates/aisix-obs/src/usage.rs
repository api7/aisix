//! Per-request usage events the proxy emits at end-of-request.
//!
//! The billable scalar wire shape mirrors cp-api's `dpmgr_usage_events`
//! table — see `aisix-cloud:internal/dpmgr/api/telemetry.go` and
//! `migrations/009_dpmgr_usage_events.up.sql` for the receiving end.
//! The gateway's own model calls on a request's behalf (semantic routing,
//! the semantic cache, semantic guardrails) are delivered as CHILD events of
//! the same shape, marked by `internal_call_purpose`.
//!
//! Lifecycle:
//!
//! ```text
//! chat_completions handler --emit()--> [ mpsc::channel ] --drain--> sender worker --POST--> /dp/telemetry
//!         (proxy crate)                                                 (server crate)              (cp-api)
//! ```
//!
//! Why split sink + worker:
//!
//! - The PROXY crate (which calls `emit()` from request handlers) only
//!   needs a cheap clonable handle. It can't depend on the SERVER crate
//!   without creating a cycle (server already depends on proxy).
//! - The SERVER crate owns the worker because telemetry batching, the
//!   mTLS reqwest client, and graceful-shutdown wiring naturally live
//!   alongside cert-bundle provisioning and `heartbeat::spawn`.
//! - This module sits in `aisix-obs` (proxy already depends on it for
//!   metrics + access_log + otlp_http_sink), exposes the data type and
//!   the sink wrapper, and lets server-side wire up the consumer.
//!
//! See prd-09a §9A.7B Phase 1 for the upstream protocol; the DP-side
//! batch contract (5s interval / 100-event / 4 MiB ceiling) lives in the worker
//! (aisix-server), not here.

use crate::metrics::UsageEventLabels;
use aisix_core::{AppliedGuardrail, GuardrailEnforcedHit, GuardrailMonitorHit, GuardrailScore};
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageAdmission {
    /// Send the original telemetry format without an admission UUID.
    Legacy,
    Granted,
    Suppressed,
}

/// The identity and first recorded time of a logical request for control-plane usage admission.
#[derive(Debug)]
pub struct UsageRequest {
    pub id: Uuid,
    occurred_at: OnceLock<String>,
    // Keep related rows on the same delivery path across rolling upgrades.
    admission: OnceLock<UsageAdmission>,
}

impl Default for UsageRequest {
    fn default() -> Self {
        Self {
            id: crate::random_uuid(),
            occurred_at: OnceLock::new(),
            admission: OnceLock::new(),
        }
    }
}

impl UsageRequest {
    pub fn occurred_at(&self) -> Option<&str> {
        self.occurred_at.get().map(String::as_str)
    }

    pub fn admission(&self) -> Option<UsageAdmission> {
        self.admission.get().copied()
    }

    pub fn note_admission(&self, decision: UsageAdmission) {
        self.admission.get_or_init(|| decision);
    }
}

/// Which gateway subsystem made an internal model call while serving a
/// caller's request. An event carrying one is a CHILD event: the call the
/// gateway made on the request's behalf, not an attempt of the model the
/// caller addressed.
///
/// `GuardrailEmbedding` covers semantic guardrails and custom guardrails
/// that call the injected embedding dispatcher. The dispatcher receives no
/// policy-kind context, so claiming the narrower semantic kind there would
/// make a real custom-guardrail call misleading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InternalCallPurpose {
    SemanticRouteEmbedding,
    SemanticRouteDecision,
    SemanticCacheEmbedding,
    GuardrailEmbedding,
    HeadroomRedrive,
    /// The images OpenAI's hosted `image_generation` tool made inside a
    /// Responses answer. The upstream made this call, not the gateway: the
    /// event names the image model and its tokens, which the answer's own
    /// usage leaves out.
    ImageGenerationTool,
}

impl InternalCallPurpose {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SemanticRouteEmbedding => "semantic_route_embedding",
            Self::SemanticRouteDecision => "semantic_route_decision",
            Self::SemanticCacheEmbedding => "semantic_cache_embedding",
            Self::GuardrailEmbedding => "guardrail_embedding",
            Self::HeadroomRedrive => "headroom_redrive",
            Self::ImageGenerationTool => "image_generation_tool",
        }
    }
}

/// One usage event. Emitted at end-of-request (success / upstream error /
/// guardrail block) per chat completion. Scalar field shape is pinned to the
/// cp-api wire; additive audit fields also use snake_case via serde.
///
/// Its scalar fields are Copy / String / `Option<String>` so the event is
/// cheap to construct on the request hot path. The event carries no cost:
/// the control plane prices the tokens it records.
///
/// `model_id` and `api_key_id` are optional: a guardrail-rejected
/// request may have neither (rejection runs before model resolution).
/// cp-api stores empty strings as SQL NULL; the field is `Option`
/// here so the JSON serialiser emits `""` (not `null`) — matches what
/// the cp-api parser expects.
#[derive(Debug, Clone, Default, Serialize)]
pub struct UsageEvent {
    /// Request correlation ID, which the caller may supply in an inbound header.
    pub request_id: String,

    // Only the control-plane sender puts this identity on its wire.
    #[serde(skip)]
    pub usage_request: Option<Arc<UsageRequest>>,

    /// The W3C trace id every OTLP span of this request shares, as 32
    /// lowercase-hex chars (AISIX-Cloud#1279). The public correlation key
    /// between a usage row and a trace backend: the dashboard's
    /// `trace_ui_url_template` can substitute it as `{trace_id}` to link a
    /// log row straight to the trace. Deliberately the ONLY trace field on
    /// this wire contract — span ids and boundaries stay on the exporter
    /// path (`SinkRecord::trace`). Empty when the emitting path predates
    /// the trace bundle.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub trace_id: String,

    /// Wall-clock time the upstream call completed: RFC 3339, UTC, with
    /// exactly three fractional digits. Stamp it with
    /// [`UsageEvent::occurred_at_now`], never by hand.
    pub occurred_at: String,

    /// UUID of the Model row this event is attributed to. A direct model
    /// (or the wildcard row an alias resolved to) reports its own id on
    /// every event, a failure before dispatch included; a routing /
    /// semantic group or an ensemble reports the target the event's attempt
    /// selected, and nothing when it failed before selecting one — a
    /// group's own id prices nothing. Empty when the name never resolved.
    /// A response-cache hit selected no target either: a direct model's hit
    /// names it, a group's names none. Not yet on this rule: an ensemble's
    /// aggregate and post-panel failure rows still carry the ensemble's id.
    /// `requested_model_id` names the addressed entry.
    #[serde(default)]
    pub model_id: String,

    /// UUID of the v3 ApiKey row that authenticated this request.
    /// Empty when auth failed before resolution.
    #[serde(default)]
    pub api_key_id: String,

    /// Resource ID of the Provider Key selected for this event's upstream
    /// attempt. Omitted when the event has no attributable upstream call.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub provider_key_id: String,

    /// Display name of the ApiKey `api_key_id` names, snapshotted at request
    /// time so a later rename does not rewrite who made the call.
    /// Control-character-stripped and capped at 256 characters. Omitted when
    /// the key has no name, or when auth failed before resolution.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub api_key_name: String,

    /// UUID of the org member the authenticating ApiKey is owned by
    /// (`ApiKey.user_id`), snapshotted at request time so the Logs
    /// member filter keeps naming who actually made the call
    /// (AISIX-Cloud#1389). Resolving it from `api_key_id` at query time
    /// instead would re-attribute a key's whole history the moment an
    /// operator rebinds it, and lose the attribution entirely once the
    /// key is deleted. Empty when the key is bound to no member, or
    /// when auth failed before resolution; cp-api stores empty as NULL.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub user_id: String,

    /// Display name of the member `user_id` names, for the `user_name`
    /// metric label the usage-event counters carry beside `user_id`
    /// (AISIX-Cloud#1455). Read off the same ApiKey row as `user_id` by
    /// `apply_caller_identity`, which is what keeps the pair from ever
    /// naming a member and someone else's name.
    ///
    /// NOT part of the DP -> cp-api wire contract: cp-api resolves member
    /// names from its own tables, so shipping a second copy would only
    /// give that name a way to disagree with itself. It rides the event
    /// purely so `UsageSink::try_emit` — the one place `user_id` becomes a
    /// label — can stamp both halves together.
    #[serde(skip)]
    pub user_name: String,

    /// UUID of the team the authenticating ApiKey belongs to
    /// (`ApiKey.team_id`), snapshotted at request time like `user_id`.
    /// Omitted when the key belongs to no team, or when auth failed before
    /// resolution.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub team_id: String,

    /// The request's effective cost-attribution tags, tag key to tag value:
    /// per key, on a JWT-authenticated request the value the provider's
    /// `tag_claims` reads from the verified token, else the ApiKey's own
    /// value, else that of the team its `team_id` names, else that of the
    /// member its `user_id` names. Resolved once, from the snapshot the
    /// request authenticated on, so every event of a request — every
    /// attempt, the terminal row, a cancel row — carries the same set; a
    /// batch attribution row resolves it from the caller that observed the
    /// batch complete. Nothing a client merely asserts in the request (its
    /// body, its headers) sets a tag. Omitted when empty.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub tags: std::collections::BTreeMap<String, String>,

    /// Tags on the resolved resources that this event describes.
    #[serde(default, skip_serializing_if = "ResourceTags::is_empty")]
    pub resource_tags: ResourceTags,

    /// The model alias exactly as the client sent it in the request
    /// body (`model` field) — a Model-Group name for routed requests,
    /// a direct model's display name otherwise. `model_id` records the
    /// resolved TARGET model, so without this field the group a caller
    /// asked for appears nowhere in telemetry (AISIX-Cloud#790). Empty
    /// when the request never carried a resolvable model name.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub requested_model: String,

    /// UUID of the Model entry `requested_model` names — the entry the
    /// caller addressed, so a group's rows stay joinable across a rename.
    /// Equals `model_id` for a direct model (a wildcard alias names its
    /// row); for a routing / semantic group or an ensemble it is the
    /// group's id on every event of the request, while `model_id` names
    /// the target each event dispatched to. Empty when the name resolved
    /// to no entry.
    #[serde(default)]
    pub requested_model_id: String,

    pub prompt_tokens: u32,
    pub completion_tokens: u32,

    /// OpenAI prompt-cache hit count. Subset of `prompt_tokens`.
    /// Defaults to 0 for providers that don't expose prompt caching.
    /// Serialised with `omitempty`-equivalent behaviour: cp-api accepts
    /// the absent-or-zero case identically.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub cached_prompt_tokens: u32,
    /// OpenAI-shape prompt-cache writes (`*_tokens_details.cache_write_tokens`):
    /// tokens written to the cache that are counted inside `prompt_tokens` and
    /// not inside `cached_prompt_tokens`. Omitted when the upstream reported
    /// none; a reported `0` is kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,

    /// Reasoning tokens as the upstream reported them. A subset of
    /// `completion_tokens` for OpenAI-shape upstreams; Gemini may report
    /// them BESIDE its completion count, which `total_tokens` tells apart.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub reasoning_tokens: u32,

    /// The upstream's own total token count, verbatim (Gemini
    /// `totalTokenCount`, OpenAI / Responses `usage.total_tokens`, Bedrock
    /// `totalTokens`); omitted when the upstream reported none, and on a
    /// record whose prompt or completion count the gateway estimated
    /// ([`Self::drop_total_beside_estimate`]). Never a sum the gateway
    /// computed: cp-api reads `prompt + completion + reasoning ==
    /// total_tokens` as reasoning counted beside the completion.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub total_tokens: u32,

    /// Set exactly on a CHILD event: one model call the gateway made on
    /// this request's behalf rather than at the caller's direction —
    /// `semantic_route_embedding` and `semantic_route_decision` (a semantic
    /// router's embedding or classifier call), `semantic_cache_embedding`
    /// (the semantic cache's lookup embedding, a cache hit included) or
    /// `guardrail_embedding` (a semantic or custom guardrail's embedding).
    ///
    /// A child shares its parent request's `request_id` and caller
    /// identity, but its `model_id`, `requested_model` and
    /// `requested_model_id` name the model the gateway called, its tokens
    /// are that call's own usage, and its status, error and
    /// `upstream_latency_ms` describe that call. It is never the request's
    /// terminal row (`is_final_attempt` is false) and is not an attempt of
    /// the request, so it is not counted as a request, an error or a
    /// latency sample of one. A failed child carries no captured request
    /// or response content. Absent on every other event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub internal_call_purpose: Option<InternalCallPurpose>,

    /// On every event of a request a semantic router served, the id of the
    /// model the router selected: a direct model, or a model group whose
    /// member then served (`model_id`). Absent when the router selected no
    /// target, and on every request no semantic router decided.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub route_target_model_id: String,

    /// In-process only, never on the wire: the reasoning the record took
    /// back out of the gateway's folded completion count. Consumers that
    /// must keep reporting the gateway's own numbers (the access log) read
    /// [`Self::folded_completion_tokens`].
    #[serde(skip)]
    pub reasoning_unfolded_from_completion: u32,

    /// Anthropic cache_creation_input_tokens. Separate counter on top
    /// of input_tokens; bills at ~1.25× prompt rate (per-model rate
    /// resolved by cp-api from model_pricing).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub cache_creation_tokens: u32,

    /// `cache_creation_5m_tokens`, `cache_creation_1h_tokens`: the part of
    /// `cache_creation_tokens` written with a five-minute and a one-hour
    /// cache lifetime, exactly as the upstream reported them (Anthropic
    /// `usage.cache_creation`, Bedrock Converse `usage.cacheDetails`). A
    /// one-hour write bills above a five-minute one. Present only together,
    /// and only when they add up to a non-zero `cache_creation_tokens`;
    /// absent when the upstream reported no split, or one that does not
    /// account for the whole write. `cache_creation_tokens` stays the total
    /// either way.
    ///
    /// `cache_write_30m_tokens`, `cache_write_12h_tokens`: the part of
    /// `cache_write_tokens` written with OpenAI's 30-minute and 12-hour cache
    /// retention (`cache_write_tokens_details`), each present exactly when
    /// the upstream reported it. Any part of the write they leave uncovered
    /// is still in `cache_write_tokens`. Both are absent when they add up to
    /// more than `cache_write_tokens`, or there is no write.
    #[serde(flatten)]
    pub cache_creation_ttl: aisix_gateway::CacheCreationTtl,

    /// Anthropic cache_read_input_tokens. Separate counter on top of
    /// input_tokens; bills at ~0.10× prompt rate.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub cache_read_tokens: u32,

    /// True when any token counter on this event was locally estimated
    /// with the gateway's tokenizer because the upstream response
    /// carried no usage block (AISIX-Cloud#1074) — e.g. an
    /// OpenAI-compatible relay that ignores `stream_options.include_usage`,
    /// a client disconnect before the terminal usage chunk, or an
    /// upstream error mid-stream. False when every counter came from
    /// the upstream (or the event carries no tokens at all). Estimated
    /// counts approximate the model's real tokenizer; consumers that
    /// need provider-billed exactness can filter on this flag. cp-api
    /// persists it to `dpmgr_usage_events.usage_estimated`; on the wire
    /// false is omitted via `skip_serializing_if`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub usage_estimated: bool,

    /// In-process only, never on the wire: which of the prompt and
    /// completion counts the gateway estimated, for
    /// [`Self::drop_total_beside_estimate`].
    #[serde(skip)]
    pub estimated_counts: EstimatedCounts,

    /// Audio length in seconds — the cost basis for models billed by
    /// duration rather than tokens (AISIX-Cloud#1138, api7/aisix#457).
    /// `whisper-1` reports `usage: {type: "duration", seconds: N}` and no
    /// token counts at all, so without this field its spend is
    /// unpriceable; cp-api multiplies it by the model's per-second rate.
    /// Populated on `/v1/audio/transcriptions` + `/translations`; 0
    /// elsewhere and omitted from the wire, so token-only events are
    /// unchanged and older cp-api builds ignore it.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub audio_duration_seconds: f64,

    /// How long THIS attempt spent on the upstream, in milliseconds:
    /// from the moment the attempt began to the moment it settled —
    /// end-of-stream for a streamed attempt, not first-chunk.
    ///
    /// Attempt-scoped, so it excludes request parsing, guardrail scans,
    /// routing, and the inter-attempt retry backoff. Summing a request's
    /// attempts yields upstream time, NOT what the caller waited — that
    /// is `downstream_latency_ms`.
    ///
    /// 0 ("not measured") on an event that reached no upstream: a cache
    /// hit, or a request refused before its first attempt.
    pub upstream_latency_ms: u32,

    /// Time to the upstream's first streamed frame, in milliseconds —
    /// measured from the start of THIS attempt to the first SSE frame
    /// the upstream delivered, whatever its type (metadata preambles
    /// like `response.created` / `message_start` / a role-only chat
    /// chunk included). This is the industry TTFT convention — LiteLLM
    /// and front-side gateways stamp the same event — so the figure is
    /// directly comparable with what a caller-side proxy reports. A
    /// hidden-reasoning model that streams nothing while it thinks
    /// (AISIX-Cloud#1225) shows the wait in `upstream_latency_ms`, not
    /// here. Same attempt scope as `upstream_latency_ms`, so the two
    /// are directly comparable. 0 on non-streaming, error, and
    /// cache-hit paths (omitted from the wire via skip_serializing_if).
    /// A frame that arrived in under a millisecond reads as 1, so absent
    /// means "no streamed first frame was measured", not "there was no
    /// stream".
    ///
    /// This is what the UPSTREAM delivered on this attempt. What the
    /// caller actually waited for is `downstream_latency_ms`, which also
    /// covers gateway-side work — most visibly an output guardrail that
    /// holds the stream back to mask it — and, when the request retried,
    /// the earlier attempts too.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub upstream_ttft_ms: u32,

    /// What the CALLER waited for, in milliseconds: from the gateway
    /// receiving the request to it handing the client the first thing
    /// it can use —
    ///
    /// - non-streaming: the complete response is written;
    /// - streaming: the first token is forwarded downstream — for a
    ///   passthrough route, which relays an opaque byte stream and has no
    ///   token to recognise, the first relayed frame handed to the client.
    ///
    /// Request-scoped (unlike the two `upstream_*` fields above), so it
    /// spans request parsing, guardrail scans, every failed attempt,
    /// the retry backoff, and any output-guardrail hold-back. Recorded
    /// once per request, on the attempt that produced the terminal
    /// response — including a failing one, so a request that never
    /// succeeded still shows what its caller waited for.
    ///
    /// `downstream_latency_ms - upstream_ttft_ms` is the wait the final
    /// attempt's upstream did NOT account for. On a first-try request
    /// that is gateway-side work (parsing, guardrail scans, hold-back).
    /// On a request that retried or failed over it also contains every
    /// earlier attempt plus the backoff, so it is NOT gateway overhead
    /// there — read it together with `attempt_index` before attributing
    /// the difference to anything.
    ///
    /// Absent (0) on the non-terminal attempts of a request, and on one the
    /// client left before anything was delivered.
    ///
    /// `/a2a` is the one exception to the streaming rule above: it records
    /// the WHOLE stream, because an agent's stream of task updates is the
    /// call's product rather than a delivery mechanism for one. The
    /// subtraction against `upstream_ttft_ms` therefore does not describe
    /// gateway overhead there — it is the rest of the agent's own work.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub downstream_latency_ms: u32,

    /// The part of `downstream_latency_ms` the gateway itself spent, in
    /// milliseconds: the same window (request arrival to the caller's first
    /// usable data) minus the time spent waiting on an upstream inside it —
    /// the whole upstream duration of every earlier failed, retried or
    /// fallback attempt, plus the winning attempt's upstream time up to its
    /// first streamed frame (streaming) or its full upstream latency
    /// (non-streaming). Retry backoff, guardrail calls (external guardrail
    /// services included) and output-guardrail hold-back therefore count
    /// as gateway time. Measured from monotonic timestamps, not derived
    /// from the rounded fields beside it.
    ///
    /// Set on exactly the event that carries `downstream_latency_ms`; absent
    /// on every other one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gateway_overhead_ms: Option<u32>,

    /// Mean time per output token of THIS attempt's stream, in
    /// milliseconds: `(upstream_latency_ms - upstream_ttft_ms) /
    /// (output tokens - 1)`, with output tokens counted the way OTel's
    /// `gen_ai.usage.output_tokens` counts them (reasoning included). Only
    /// on a successful streamed attempt that produced at least two output
    /// tokens; absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_tpot_ms: Option<f64>,

    /// `prompt_audio_tokens`, `prompt_image_tokens`,
    /// `completion_audio_tokens`, `completion_image_tokens`: modality
    /// breakdowns exactly as the upstream reported them — each a subset of
    /// `prompt_tokens` / `completion_tokens` (inclusive of any cached
    /// portion), never added to them. Each is absent when the upstream does
    /// not report it (Anthropic and Bedrock Converse never do).
    #[serde(flatten)]
    pub modality_tokens: aisix_gateway::ModalityTokens,

    /// HTTP status code the proxy returned to the downstream caller.
    pub status_code: u16,

    /// Provider response `id` — OpenAI's `chat.completion.id`, Anthropic's
    /// message `id`, a Responses-API `resp_…`. A call whose response has no
    /// such id — a failed attempt, a `count_tokens` call, an embedding, an
    /// image, a Bedrock answer — records the provider's own request-id header
    /// instead (`aisix_gateway::PROVIDER_REQUEST_ID_HEADERS`).
    ///
    /// Empty does NOT mean the request never reached an upstream. It means
    /// no id was recorded, which happens on all of:
    ///
    /// - the request never reached an upstream (guardrail block,
    ///   pre-dispatch error), or was served from cache;
    /// - the provider's response carried neither an id nor a request-id
    ///   header — or the only id it returns is a resource
    ///   handle rather than a per-call response id (video jobs,
    ///   files/batches/fine-tuning, the passthrough tunnel), which is
    ///   deliberately not recorded here (AISIX-Cloud#1289);
    /// - the upstream simply omitted it.
    ///
    /// So a consumer may not infer "reached an upstream" from a non-empty
    /// value's absence: a successful `/v1/embeddings` call has none.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub provider_request_id: String,

    /// Resolved model the provider actually billed (e.g.
    /// `gpt-4o-2024-08-06` when the request said `gpt-4o`). Differs
    /// from cp-api's `model_id` which points at the dashboard alias.
    ///
    /// On a **cache hit** it names the model that PRODUCED the stored
    /// body, read off the cached response rather than off this request —
    /// the same value the row for the original call carried. That makes it
    /// the one field on a hit that names the producer at all: a Model
    /// Group's hit reports no target, because which of its targets wrote
    /// the entry is recorded nowhere else (AISIX-Cloud#1571). Empty only
    /// when the stored response carried no model name. Unlike
    /// `provider_request_id`, which a hit deliberately leaves empty, this
    /// is not an identifier anything reconciles against.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub provider_model_version: String,

    /// The service tier the upstream response reports it actually served
    /// this attempt on, verbatim: OpenAI-shape `service_tier`, Anthropic
    /// `usage.speed` when it is not `"standard"` and otherwise
    /// `usage.service_tier`, Bedrock `serviceTier.type`, Gemini
    /// `usageMetadata.serviceTier` or else the `x-gemini-service-tier`
    /// response header. On a batch attribution row, the tier every line of
    /// the row agrees on, absent otherwise. Never the tier the
    /// request asked for and never a default — absent when the upstream
    /// reported none, and on a cache hit, which no upstream served. Any
    /// string: tier names differ across providers and change over time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,

    /// finish_reason / stop_reason from the upstream response, raw. Empty
    /// for upstream errors and guardrail blocks.
    ///
    /// A `/v1/responses` result names none, so its terminal event carries
    /// one derived from the result the caller received, in OpenAI chat's
    /// vocabulary: `completed` is `tool_calls` when the output asks for a
    /// tool and `stop` otherwise; `incomplete` is `content_filter` or
    /// `length`; any other status leaves it empty.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub finish_reason: String,

    /// True when a guardrail rejected the request (input or output).
    ///
    /// cp-api indexes this and the dashboard's Logs "Guardrail blocks"
    /// view is the exact predicate `guardrail_blocked = true`, so it is
    /// the ONLY thing that puts a refusal in front of an operator — a
    /// refused request whose event leaves the field at its `false`
    /// default is still in the unfiltered feed, which makes the empty
    /// Blocked view read as "no guardrail activity" rather than as a
    /// missing row (AISIX-Cloud#1428). Every emitter on a failure path
    /// must therefore set it from `ProxyError::is_guardrail_block`,
    /// including a stream refused after its 200 head went out: there the
    /// status stays 200 and this bool is the whole record of the block.
    pub guardrail_blocked: bool,

    /// Set when a guardrail on this request did not evaluate and its
    /// configured failure policy let the request past it: a remote kind
    /// whose upstream was unreachable on a `fail_open: true` row, or a
    /// body the scanner could not read on a chain where nothing that
    /// reads that side fails closed, or a held-back stream that outgrew
    /// its cap under `on_buffer_exceeded: fail_open` and was released
    /// without an output scan. The value is the kind's bounded failure tag
    /// (`bedrock_5xx`, `lakera_timeout`, `custom_script_error`, …),
    /// `unscannable_body` or `output_buffer_exceeded`, clamped to 64
    /// bytes; the first bypass of the request wins.
    ///
    /// NOT mutually exclusive with `guardrail_blocked`. A chain can fail
    /// open on one member and be refused by another, and an input hook
    /// can fail open on a prompt that reached the provider before the
    /// output hook refused the answer — in both cases something really
    /// did go unscreened, and suppressing the tag would discard the more
    /// compliance-relevant half. "Reached a provider unscreened" is the
    /// two fields read together, not this one alone.
    ///
    /// Empty string = nothing was bypassed. cp-api persists this to
    /// `dpmgr_usage_events.guardrail_bypassed_reason`; on the wire empty
    /// maps to NULL via `skip_serializing_if`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub guardrail_bypassed_reason: String,

    /// The guardrails that governed this request, captured at chain-build
    /// time: each entry is the guardrail `kind` (e.g. `keyword`,
    /// `aliyun_text_moderation`) plus the `hook` it's configured for
    /// (`input` / `output` / `both`). Lets the dashboard show *which*
    /// guardrails ran — not just the boolean `guardrail_blocked`. v1 records
    /// the attached set, not per-guardrail verdicts (#379).
    ///
    /// Empty (the dominant guardrail-free deployment, or a request rejected
    /// before guardrail resolution) is omitted from the wire via
    /// `skip_serializing_if`; cp-api stores absent as an empty set. cp-api's
    /// `/dp/telemetry` binds JSON leniently, so older CP images that don't
    /// know this field ignore it — the DP can ship it ahead of the CP.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub applied_guardrails: Vec<AppliedGuardrail>,

    /// Per-detector count of spans a `kind: "pii"` guardrail masked on this
    /// request (input + output merged), e.g. `{"email": 2}`. Detector names
    /// only — masked values are never captured (#932), so a compliance audit
    /// sees THAT redaction happened without the event becoming a PII sink.
    /// Empty (no redaction) is omitted from the wire; cp-api's `/dp/telemetry`
    /// binds JSON leniently, so older CP images ignore the unknown field.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub redacted_entity_counts: std::collections::BTreeMap<String, u32>,

    /// What each `enforcement_mode: monitor` guardrail WOULD have done to
    /// this request (AISIX-Cloud#562), merged to one entry per guardrail,
    /// hook, action and reason with `counts` summed: a suppressed Block
    /// (`would_block`, with a code-owned kind/outcome summary) or suppressed
    /// mask (`would_mask`, with safe per-detector counts; custom scripts use
    /// the fixed key `custom`), or a mask that would not be applied because
    /// it cannot be placed (`would_mask_unsupported`, same counts). Names
    /// only — never matched content (#153). Lets operators stage a
    /// policy and audit its hit rate in the dashboard before flipping it to
    /// `block`. Empty (no monitor-mode guardrail fired) is omitted from the
    /// wire; cp-api's `/dp/telemetry` binds JSON leniently, so older CP images
    /// ignore the unknown field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guardrail_monitor_hits: Vec<GuardrailMonitorHit>,

    /// What each `enforcement_mode` guardrail ACTUALLY did to this request
    /// (AISIX-Cloud#1330): one entry per `(guardrail_name, hook, action)`,
    /// where `action` is `masked` (content rewritten, request continued),
    /// `mask_unsupported` (a mask that could not be applied; forwarded
    /// unmodified there) or `blocked` (request refused), with
    /// the per-detector span counts and
    /// the time the guardrail spent. The enforcing counterpart of
    /// `guardrail_monitor_hits` — until this field, an enforced mask was
    /// invisible in the audit trail and an enforced block recorded only the
    /// boolean `guardrail_blocked`, so no consumer could say WHICH policy
    /// acted. Names and counts only — never matched content, never the
    /// block reason (#153). Empty (no guardrail enforced anything) is
    /// omitted from the wire; cp-api's `/dp/telemetry` binds JSON leniently,
    /// so older CP images ignore the unknown field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guardrail_enforced_hits: Vec<GuardrailEnforcedHit>,

    /// What a `kind: "semantic"` guardrail actually SCORED on this request
    /// (AISIX-Cloud#1467) — on requests it passed as well as ones it
    /// refused, in enforce mode as well as monitor mode.
    ///
    /// This is the only field that reports a guardrail execution which
    /// decided nothing. The three fields above answer "did a policy act";
    /// a similarity policy also has to answer "how close was it", because
    /// its threshold is a number an operator has to tune and a
    /// below-threshold pass is otherwise indistinguishable from a guardrail
    /// that is not running at all.
    ///
    /// One entry per `(guardrail_name, hook, direction)` — a summary of the
    /// closest call, never one entry per screened text. Indices only, never
    /// the example text and never the screened text (#153); see
    /// [`GuardrailScore`]. Empty (no scoring guardrail ran — the dominant
    /// case) is omitted from the wire; cp-api's `/dp/telemetry` binds JSON
    /// leniently, so older CP images ignore the unknown field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guardrail_scores: Vec<GuardrailScore>,

    /// Cache outcome on this request. One of:
    ///
    /// - `"hit"` — cached response served the request without a
    ///   round-trip to the upstream
    /// - `"miss"` — cache was consulted, no entry matched; the
    ///   upstream response was just stored
    /// - `"disabled"` — no enabled `cache_policy` in snapshot for
    ///   this env, the cache gate was closed
    /// - `"bypass"` — the gate was open but the caller sent
    ///   `Cache-Control: no-cache`, so the read path was skipped and
    ///   the upstream served the request (the entry was refreshed)
    ///
    /// Empty string = cache state unknown / not applicable (error
    /// paths that fail before the cache lookup). cp-api persists
    /// this to `dpmgr_usage_events.cache_status`; on the wire empty
    /// maps to NULL via `skip_serializing_if`. Source of truth is
    /// `aisix_proxy::chat::CacheStatus::as_str`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub cache_status: String,

    /// On a cache HIT, the prompt tokens of the cached response — i.e.
    /// the input tokens the request *would* have spent on the upstream
    /// if the cache hadn't served it. Zero on miss / disabled / error.
    ///
    /// The control plane prices these counters into the saved cost, as
    /// it prices every row's tokens — the DP doesn't own the pricing
    /// catalog. Surfacing tokens here keeps pricing changes a
    /// control-plane-only deploy and lets the dashboard show "tokens
    /// saved" too.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub cache_hit_saved_input_tokens: u32,

    /// On a cache HIT, the completion tokens of the cached response.
    /// Zero on miss / disabled / error. See `cache_hit_saved_input_tokens`
    /// for the full pricing-derivation story.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub cache_hit_saved_output_tokens: u32,

    /// On a cache hit, which matching layer served it: `"exact"` (a
    /// byte-identical request) or `"semantic"` (an
    /// embedding-similarity match above the policy's threshold).
    /// Empty on every other outcome — `/dp/telemetry` binds JSON
    /// leniently, so older CP images ignore the unknown field.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub cache_hit_layer: String,

    /// On a semantic cache hit, the cosine similarity between the
    /// request and the stored entry, in `[0, 1]`. `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_similarity: Option<f32>,

    /// Which client-facing protocol the request used:
    ///
    /// - `"openai"` — `/v1/chat/completions` / `/v1/responses` /
    ///   `/v1/embeddings` / `/v1/audio/*` / `/v1/images/*` / `/v1/rerank`
    ///   (every OpenAI-shape endpoint family)
    /// - `"anthropic"` — `/v1/messages` (Anthropic SDK)
    ///
    /// Disambiguates the `provider` label which today reflects the
    /// **upstream** provider only — an Anthropic-SDK call routed at a
    /// non-Anthropic Model used to log `provider=openai` with no
    /// indication the inbound protocol was Anthropic. Empty string on
    /// the wire = legacy DP image; cp-api stores empty as NULL.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub inbound_protocol: String,

    /// What the caller asked the gateway to DO, from a fixed set:
    /// `chat`, `messages`, `count_tokens`, `responses`, `completions`,
    /// `embeddings`, `rerank`, `systemone`, `decisions`, `image_generation`,
    /// `image_edit`, `transcription`, `translation`, `speech`, `video_generation`,
    /// `realtime`, `files`, `batches`, `fine_tuning`, `batch_completion`,
    /// `mcp`, `a2a`, `passthrough`.
    ///
    /// That list is the whole of it, and a consumer building a filter or a
    /// facet should take it verbatim. `aisix_proxy::operation` is where the
    /// values are defined, and its route census fails the build if a mounted
    /// route reports one that is not there. Two entries are easy to get wrong
    /// from the outside: polling or downloading a video job emits NO event at
    /// all (only `POST /v1/videos` does, as `video_generation`), and
    /// `batch_completion` is not a caller request — it is the gateway's own
    /// accounting of a finished batch job, recorded long after the
    /// `/v1/batches` call that submitted it, and it is the row carrying that
    /// batch's real tokens and spend.
    ///
    /// The dimension nothing else on this event carries. `inbound_protocol`
    /// collapses every OpenAI-shaped route onto one value, so a text chat, an
    /// image generation and a video submission are indistinguishable without
    /// this field — an exporter consumer could only tell them apart by
    /// regex-ing a captured prompt, which `content_mode = metadata_only`
    /// never has (AISIX-Cloud#1461).
    ///
    /// Bounded and derived from the route the request matched, never from
    /// caller-supplied text, so it is safe as a metric label or an index key.
    /// Finer than the `handler` metric label wherever one handler family
    /// serves several kinds of work: `/v1/images/generations` and
    /// `/v1/images/edits` share `handler="images"` but not an operation, and
    /// the three `/v1/videos` routes share `handler="videos"` while only the
    /// POST generates a video.
    ///
    /// Request-scoped: every attempt of one `request_id` — retry, fallback,
    /// ensemble member, judge — carries the same value, and a request that
    /// failed or was refused by a guardrail carries it too, because it says
    /// what was ASKED for rather than what came back.
    ///
    /// Empty only on the wire of a gateway older than the field.
    ///
    /// Consumed today by the exporter sinks — SLS and object storage keep the
    /// name verbatim, Datadog maps it to `aisix.operation`, OTLP carries it
    /// as the `aisix.operation` span attribute beside the semconv
    /// `gen_ai.operation.name`, which uses OpenTelemetry's value where one
    /// applies (`chat`, `messages` and `responses` all become `chat`) and
    /// this value verbatim otherwise. cp-api binds
    /// `/dp/telemetry` leniently and currently drops the field; persisting it
    /// and surfacing it in Logs is the control-plane half of
    /// AISIX-Cloud#1461.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub operation: String,

    // ─── Per-attempt telemetry (#655) ───
    //
    // Each UsageEvent now represents ONE upstream attempt. A request
    // that fails over emits multiple events sharing `request_id` (the
    // grouping/trace key); they are ordered by `attempt_index`. This
    // mirrors a per-call logging model — `status_code`,
    // `upstream_latency_ms` and `upstream_ttft_ms` are scoped to THIS
    // attempt. Direct (non-routing) requests emit a single event with
    // attempt_index=0, attempt_kind="initial".
    //
    // The two latency families answer different questions and are
    // deliberately measured against different clocks:
    //
    //   upstream_*   — attempt-scoped. How the upstream behaved on this
    //                  one call. Comparable across attempts.
    //   downstream_* — request-scoped, written once per request. What
    //                  the caller waited for, gateway overhead included.
    //
    // So a request's caller-facing latency is read off the single event
    // carrying `downstream_latency_ms` — never by summing attempts.
    /// 0-based index of this attempt within the request. Together with
    /// `request_id` it uniquely identifies one attempt. A child event
    /// (`internal_call_purpose` set) is not an attempt and leaves it at 0, so
    /// a reader identifying attempts excludes children first.
    #[serde(default)]
    pub attempt_index: u32,

    /// Whether this is the last row of its client request: of all the rows
    /// sharing a `request_id` exactly one is `true`. It is what a reader asks
    /// for to count requests rather than attempts, and neither a status nor
    /// `attempt_index` can answer that, since a failed last attempt looks like
    /// a superseded one. Each row of a retroactive batch attribution stands
    /// alone and is `true`.
    #[serde(default)]
    pub is_final_attempt: bool,

    /// What kind of attempt this is: `"initial"` (first try of the
    /// first target), `"retry"` (same target, after a retryable
    /// failure), or `"fallback"` (a different target than the previous
    /// attempt). Defaults to `"initial"`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attempt_kind: String,

    /// Display name of the routing target this attempt actually used —
    /// the target that served (success) or failed (failure). Empty for
    /// direct-model requests and cache hits, where `model_id` already
    /// identifies the single model. Replaces the old `served_by_model`,
    /// which only carried the winning target.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attempt_model: String,

    /// Error class for a FAILED attempt — a bounded, low-sensitivity
    /// label (e.g. `"upstream_status"`, `"timeout"`, `"transport"`).
    /// Empty on the successful attempt.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error_class: String,

    /// Short human-readable error message for a FAILED attempt
    /// (length-capped). Empty on the successful attempt.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error_message: String,

    // ─── ProviderKey telemetry attribution (#302 M17 / AISIX-Cloud#436) ───
    //
    // Mirrors `aisix_core::models::provider_key::TelemetryTags` 1:1 so
    // cp-api can slice usage events by who-paid-what (catalog vs BYO),
    // featured / community attribution, and operator-defined per-PK
    // labels. Sourced at request dispatch time from the resolved
    // `ProviderKey.telemetry_tags`; all five default to empty / false
    // for backward compat with legacy PK rows that pre-date Phase A.
    //
    // Empty / false on the wire maps to NULL on the cp-api side via
    // `skip_serializing_if` — `dpmgr_usage_events` columns are
    // nullable so legacy events written by older DP images don't
    // require a migration.
    /// `"catalog"` for first-party curated providers, `"byo"` for
    /// bring-your-own. Empty when the resolved ProviderKey predates
    /// telemetry attribution.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub provider_kind: String,

    /// Whether this ProviderKey is in the dashboard's "Featured"
    /// surface. Defaults to false; cp-api treats false as "not
    /// featured OR unknown" — slicing should not rely on this single
    /// bit alone for catalog/community segmentation.
    #[serde(default, skip_serializing_if = "is_false")]
    pub provider_featured: bool,

    /// Branded provider slug for catalog entries (e.g. `"openai"`,
    /// `"anthropic"`). Empty for BYO and legacy rows.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub branded_provider: String,

    /// Operator-defined label for this provider key (e.g.
    /// `"production"`, `"shared-test"`). Catalog-side only — BYO
    /// rows use `byo_label`. Empty when the operator did not set one.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub pk_label: String,

    /// Operator-defined label for BYO entries (e.g. an internal team
    /// name). Empty for catalog rows. Mutually exclusive with
    /// `pk_label` by convention; cp-api projection emits one or the
    /// other based on `provider_kind`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub byo_label: String,

    // ─── Client attribution (#492) ───
    /// Source IP of the downstream caller as resolved by the proxy's
    /// real-ip chain: the TCP peer, or the first untrusted address found
    /// walking the configured forwarded header (default `x-forwarded-for`)
    /// right-to-left when the peer is a trusted proxy (nginx
    /// `set_real_ip_from` + `real_ip_recursive` parity). Empty when the
    /// peer address was unavailable. cp-api stores empty as NULL.
    /// How the caller authenticated, when it was NOT the ordinary
    /// credential path: `anonymous` for a request admitted with no
    /// credential at all by a gateway entry configured for it (the MCP
    /// anonymous entries, AISIX-Cloud#1313). Empty means the request
    /// presented and passed a credential of its own — the overwhelming
    /// majority, so the field stays off the wire for them.
    ///
    /// `api_key_id` names the principal either way; this says whether
    /// the caller PROVED it or inherited it from the entry, which
    /// `api_key_id` alone cannot distinguish once a key doubles as an
    /// anonymous principal. Older cp-api images that predate the field
    /// ignore it (DP-first rollout).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub auth_type: String,

    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub client_source_ip: String,

    /// Inbound `User-Agent` with control characters removed and length capped.
    /// Empty when the client sent none or the operation does not record it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub client_user_agent: String,

    /// Inbound client classification shared with the by-client token metric.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub client_type: String,

    /// Values of the request headers any enabled exporter lists in its
    /// `request_headers`, keyed by the (lowercase) name. A header the
    /// request did not carry has no key; repeated occurrences are joined
    /// with `", "` in arrival order; each value is control-character-stripped
    /// and capped like `client_user_agent`. Every event of a request carries
    /// the same map.
    ///
    /// Exporter-only, never on the control-plane wire: each exporter
    /// receives just the names in its own list ([`crate::SinkRecord`]).
    #[serde(skip)]
    pub request_headers: std::collections::BTreeMap<String, String>,

    /// Values of the upstream RESPONSE headers any enabled exporter lists
    /// in its `upstream_response_headers`, read off THIS attempt's upstream
    /// response, with the same value rules as `request_headers`. Empty on
    /// an attempt that received no response head.
    ///
    /// Exporter-only, never on the control-plane wire, like
    /// `request_headers`.
    #[serde(skip)]
    pub upstream_response_headers: std::collections::BTreeMap<String, String>,

    // ─── MCP gateway attribution ───
    /// Registered name of the upstream MCP server a `tools/call` was routed
    /// to (the namespace prefix of the requested tool). Empty for non-MCP
    /// events; cp-api stores empty as NULL. Older cp-api images that predate
    /// this field ignore it (DP-first rollout).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub mcp_server_name: String,

    /// Name of the MCP tool invoked, without the server prefix. Empty for
    /// non-MCP events; cp-api stores empty as NULL.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub mcp_tool_name: String,

    // ─── A2A gateway attribution ───
    /// Registered name of the upstream A2A agent a request was routed to.
    /// Empty for non-A2A events; cp-api stores empty as NULL. Older cp-api
    /// images that predate this field ignore it (DP-first rollout).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub a2a_agent_name: String,

    /// The JSON-RPC method invoked on the A2A agent, exactly as the caller
    /// wrote it (such as `message/send`, or its 1.0 spelling `SendMessage`).
    /// Empty for non-A2A events; cp-api stores empty as NULL.
    ///
    /// Unbounded by nature — a caller picks the string — so this is the
    /// forensic value only. Aggregate on `a2a_operation`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub a2a_method: String,

    /// The canonical operation `a2a_method` names, collapsing the two wire
    /// vocabularies onto one bounded set (`message/send`, `message/stream`,
    /// `tasks/get`, …) and everything unrecognised onto `unknown`.
    ///
    /// A gateway may front a 0.3 agent and a 1.0 agent at once, and those call
    /// the same operation `message/stream` and `SendStreamingMessage`. This is
    /// the field to group or label by; `a2a_method` keeps the raw value.
    /// Empty for non-A2A events.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub a2a_operation: String,

    /// The A2A wire version this agent is pinned to (`0.3` / `1.0`) — what the
    /// gateway announced to it in the `A2A-Version` header. Empty for non-A2A
    /// events.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub a2a_protocol_version: String,

    /// The A2A task this call created or acted on. Empty when the call names
    /// no task — a first `message/send` whose agent answers with a bare
    /// message never has one.
    ///
    /// High-cardinality by design: it joins a request to a task across the
    /// `message/send` → `tasks/get` → `tasks/resubscribe` sequence, so it
    /// belongs in logs and traces and never in a metric label.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub a2a_task_id: String,

    /// The A2A context (conversation) the call belongs to — the id that ties
    /// a multi-turn interaction's tasks together. Empty when the exchange
    /// carried none. High-cardinality, same as `a2a_task_id`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub a2a_context_id: String,

    /// The last task state the upstream reported on this call, normalized to
    /// the specification's set (`submitted`, `working`, `input-required`,
    /// `completed`, `canceled`, `failed`, `rejected`, `auth-required`) or
    /// `unknown` for anything else.
    ///
    /// For a streamed call this is the state the task was in when the stream
    /// ended — including when the caller walked away mid-task, where no
    /// terminal state is invented. Empty when no response carried a state at
    /// all (the call failed before the upstream answered).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub a2a_task_state: String,

    /// Events the gateway relayed downstream on a streamed A2A call.
    ///
    /// Read together with `upstream_ttft_ms` and `upstream_latency_ms` it
    /// separates the two ways a stream disappoints: nothing arrived for a long
    /// time (high TTFT), or plenty arrived and none of it advanced the task
    /// (high count, no terminal state). 0 for a unary call, and for a stream
    /// whose upstream produced nothing at all.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub a2a_stream_event_count: u32,

    // ─── Passthrough-route attribution (AISIX-Cloud#1312) ───
    /// Registered name of the passthrough route that served the request.
    /// Empty for non-passthrough events; cp-api stores empty as NULL.
    /// Older cp-api images that predate this field ignore it (DP-first
    /// rollout).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub passthrough_route_name: String,

    /// End-user identity injected by the upstream network device via the
    /// route's `identity_header` (forward-proxy deployments, where the
    /// caller carries no gateway credential of its own). Empty when the
    /// route configures no identity header or the client sent none;
    /// cp-api stores empty as NULL.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub client_identity: String,

    // ─── JWT identity attribution (AISIX-Cloud#564) ───
    /// Value of the OIDC trust provider's identity claim (`sub` by
    /// default) when the request authenticated with a JWT. Claim
    /// mappings let many external identities share one API key, so
    /// `api_key_id` alone can no longer name the caller — this field
    /// restores per-identity attribution. Empty for requests
    /// authenticated with the key's plaintext; cp-api stores empty as
    /// NULL. Older cp-api images ignore it (DP-first rollout).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub jwt_subject: String,

    /// Name of the OIDC trust provider that verified the token.
    /// Subjects are only unique per provider, so attribution carries
    /// both. Empty for non-JWT events; cp-api stores empty as NULL.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub jwt_provider: String,

    /// Name of the claim mapping that selected the API key. Empty for
    /// non-JWT events and for identities bound to their key directly
    /// via `jwt_subject`; cp-api stores empty as NULL.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub jwt_claim_mapping: String,
}

#[inline]
fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

/// Which of a record's prompt and completion counts the gateway estimated
/// because the upstream left them out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EstimatedCounts {
    pub prompt: bool,
    pub completion: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ResourceTags {
    #[serde(skip_serializing_if = "aisix_core::models::Tags::is_empty")]
    pub requested_model: aisix_core::models::Tags,
    #[serde(skip_serializing_if = "aisix_core::models::Tags::is_empty")]
    pub route_target_model: aisix_core::models::Tags,
    #[serde(skip_serializing_if = "aisix_core::models::Tags::is_empty")]
    pub model: aisix_core::models::Tags,
    #[serde(skip_serializing_if = "aisix_core::models::Tags::is_empty")]
    pub provider_key: aisix_core::models::Tags,
}

impl ResourceTags {
    fn is_empty(&self) -> bool {
        self.maps().into_iter().all(|(_, tags)| tags.is_empty())
    }

    pub(crate) fn maps(&self) -> [(&'static str, &aisix_core::Tags); 4] {
        [
            ("requested_model", &self.requested_model),
            ("route_target_model", &self.route_target_model),
            ("model", &self.model),
            ("provider_key", &self.provider_key),
        ]
    }
}

impl UsageEvent {
    /// The current time in the one `occurred_at` format every emitter
    /// writes. Millisecond precision because the control plane orders a
    /// request's attempts and its usage rows by this value, and whole
    /// seconds tie for everything a request emits.
    pub fn occurred_at_now() -> String {
        chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
    }

    /// Omit the upstream's total from a record carrying an estimated
    /// counter. That total was reported beside the counter the upstream
    /// left out, so it no longer adds up to the counts the record carries;
    /// an omitted total is one the control plane derives itself.
    ///
    /// Without a total the control plane reads reasoning as inside the
    /// completion, so a completion that counted reasoning beside itself
    /// takes that reasoning in: one the record split against the total is
    /// put back together, and one the upstream reported beside its
    /// reasoning — its total equal to its own prompt + completion +
    /// reasoning, the control plane's rule — absorbs it. An estimated
    /// completion already counts the reasoning text it was counted from.
    pub fn drop_total_beside_estimate(&mut self) {
        if !self.usage_estimated {
            return;
        }
        if self.reasoning_unfolded_from_completion > 0 {
            self.completion_tokens = self.folded_completion_tokens();
            self.reasoning_unfolded_from_completion = 0;
        } else if !self.estimated_counts.completion && self.reasoning_tokens > 0 {
            let upstream_prompt = if self.estimated_counts.prompt {
                0
            } else {
                u64::from(self.prompt_tokens)
            };
            let pc = upstream_prompt + u64::from(self.completion_tokens);
            let total = u64::from(self.total_tokens);
            if pc != total && pc + u64::from(self.reasoning_tokens) == total {
                self.completion_tokens =
                    self.completion_tokens.saturating_add(self.reasoning_tokens);
            }
        }
        self.total_tokens = 0;
    }

    /// The completion count every in-gateway consumer reports — the
    /// record's raw count with any reasoning the record unfolded put back.
    pub fn folded_completion_tokens(&self) -> u32 {
        self.completion_tokens
            .saturating_add(self.reasoning_unfolded_from_completion)
    }

    /// Whether this record counts its reasoning BESIDE its completion rather
    /// than inside it — the control plane's additive-billing rule, stated
    /// once here so every exporter reads the record the way billing does:
    /// an upstream total that equals `prompt + completion + reasoning` and
    /// not `prompt + completion`.
    pub fn reasoning_beside_completion(&self) -> bool {
        let pc = u64::from(self.prompt_tokens) + u64::from(self.completion_tokens);
        let total = u64::from(self.total_tokens);
        total > 0
            && self.reasoning_tokens > 0
            && pc + u64::from(self.reasoning_tokens) == total
            && pc != total
    }

    /// OTel GenAI `gen_ai.usage.output_tokens`, which includes reasoning.
    /// The record keeps the upstream's own completion count; exporters that
    /// speak the GenAI convention report through this instead.
    pub fn genai_output_tokens(&self) -> u32 {
        if self.reasoning_beside_completion() {
            self.completion_tokens.saturating_add(self.reasoning_tokens)
        } else {
            self.completion_tokens
        }
    }

    /// OTel GenAI `gen_ai.usage.input_tokens`, which includes every cached
    /// token. An OpenAI-shape record already counts its cache hits and
    /// writes inside `prompt_tokens`; an Anthropic-shape one keeps
    /// `cache_read_tokens` / `cache_creation_tokens` beside it, so they are
    /// added back — the same fold as `UsageStats::total_input_tokens`.
    pub fn genai_input_tokens(&self) -> u32 {
        self.prompt_tokens
            .saturating_add(self.cache_creation_tokens)
            .saturating_add(self.cache_read_tokens)
    }

    /// The cache-write split as every outlet reports it — see
    /// `CacheCreationTtl::accounting_for`. The two outlets, `UsageSink::try_emit`
    /// and `OtlpHttpFanOut::fan_out`, both apply it.
    pub fn settled_cache_creation_ttl(&self) -> aisix_gateway::CacheCreationTtl {
        self.cache_creation_ttl.accounting_for(
            self.cache_creation_tokens,
            self.cache_write_tokens.unwrap_or(0),
        )
    }

    /// OTel GenAI `gen_ai.usage.cache_read.input_tokens`: the subset-shape
    /// hit count or the additive-shape read count, whichever the upstream
    /// reported (one family is always zero).
    pub fn genai_cache_read_input_tokens(&self) -> u32 {
        self.cached_prompt_tokens
            .saturating_add(self.cache_read_tokens)
    }

    /// OTel GenAI `gen_ai.usage.cache_creation.input_tokens`: Anthropic's
    /// additive write count, or the OpenAI-shape `cache_write_tokens`, which
    /// OpenAI's usage contract places inside `prompt_tokens`. `None` when
    /// the upstream reported neither.
    pub fn genai_cache_creation_input_tokens(&self) -> Option<u32> {
        match (self.cache_creation_tokens, self.cache_write_tokens) {
            (0, None) => None,
            (creation, write) => Some(creation.saturating_add(write.unwrap_or(0))),
        }
    }
}

#[inline]
fn is_false(b: &bool) -> bool {
    !*b
}

#[inline]
fn is_zero_f64(n: &f64) -> bool {
    *n == 0.0
}

/// Cheap clonable handle the proxy hands to request handlers. Backed
/// by an mpsc::Sender; `try_emit` is non-blocking and silently drops
/// the event if the worker's queue is full (avoids back-pressuring
/// the request hot path on a wedged CP). Drops are counted exactly by
/// the `aisix_usage_event_drops_total{reason}` prometheus counter (when
/// a `Metrics` handle is attached) and logged by a rate-limited
/// tracing::warn!, so observers can see a wedge.
///
/// In a deployment without CP-side telemetry (legacy / dev), the
/// handle's `tx` is `None` and `try_emit` is a no-op.
///
/// Issue #408: the sink also bumps `aisix_usage_events_emitted_total
/// {handler, status_code, inbound_protocol}` on every call so e2e
/// can externally assert emission without a cp-api receiver in the
/// loop. Counter is bumped on emission *intent* (i.e. every call to
/// `try_emit`); drops counter is the subset that failed to enqueue.
/// Invariant (audit HIGH-1): `emitted == delivered + dropped`. Every
/// emit increments exactly one of these:
/// - delivered: channel accepted the event
/// - dropped (reason=sink_full): worker overloaded
/// - dropped (reason=sink_closed): worker shut down
/// - dropped (reason=sink_disabled): no sink wired (legacy / dev mode)
///
/// The sender reports `send_failed`, `retry_budget_exhausted` and intentional
/// `quota_suppressed` events on the same counter. These reasons carry only
/// the member pair off the event, so
/// "delivered" reads as "reached the control plane" in aggregate, and the
/// per-model slice of the invariant covers the queue side only.
#[derive(Debug, Clone)]
pub struct UsageSink {
    tx: Option<tokio::sync::mpsc::Sender<UsageEvent>>,
    metrics: Option<crate::metrics::Metrics>,
    drop_log: std::sync::Arc<DropLog>,
}

/// At most one `usage event dropped` line per reason per this window. A
/// sink that has fallen behind drops on every request, so one line per drop
/// would make the overload itself flood the log.
const DROP_LOG_WINDOW_MS: u64 = 10_000;

/// The drop WARN's per-reason rate limits. Atomics only: the drop path runs
/// on every request exactly when the gateway is overloaded.
#[derive(Debug)]
struct DropLog {
    started: std::time::Instant,
    sink_full: DropLogGate,
    sink_closed: DropLogGate,
}

impl Default for DropLog {
    fn default() -> Self {
        Self {
            started: std::time::Instant::now(),
            sink_full: DropLogGate::default(),
            sink_closed: DropLogGate::default(),
        }
    }
}

impl DropLog {
    fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }
}

#[derive(Debug, Default)]
struct DropLogGate {
    /// When the next line may be written; 0 lets the first drop through.
    next_line_at_ms: AtomicU64,
    /// Drops no line has reported yet.
    unlogged: AtomicU64,
}

impl DropLogGate {
    /// Count one drop. `Some(n)` means write a line now, reporting the `n`
    /// drops since the previous one. A racing drop that loses the exchange
    /// stays in `unlogged` for whichever line comes next, so no drop goes
    /// uncounted; drops after the last line wait for the next drop to be
    /// reported, and only the metric is current between lines.
    fn note(&self, now_ms: u64) -> Option<u64> {
        self.unlogged.fetch_add(1, Ordering::Relaxed);
        let next = self.next_line_at_ms.load(Ordering::Relaxed);
        if now_ms < next {
            return None;
        }
        self.next_line_at_ms
            .compare_exchange(
                next,
                now_ms + DROP_LOG_WINDOW_MS,
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .ok()?;
        Some(self.unlogged.swap(0, Ordering::Relaxed))
    }
}

/// Log one line per provider call that came back with a response id
/// (AISIX-Cloud#1289), so `provider_request_id` is greppable in the plain
/// application log and not only in telemetry.
///
/// This lives on the usage-sink path on purpose: per #655 **every** upstream
/// attempt — the winner, an abandoned mid-stream fallover, a retried target —
/// becomes its own `UsageEvent`, and every handler funnels those through
/// [`UsageSink::try_emit`]. That makes this the single point that sees each
/// attempt's id, so no handler can be added later that records an id in
/// telemetry while staying silent in the log. It also covers the two cases the
/// one-line-per-request access log structurally cannot: a **streamed**
/// response (the id arrives in the first frame, after the access-log line is
/// written) and a **mid-stream failover** (two provider calls, two ids, one
/// access-log line).
///
/// `request_id` + `attempt_index` identify the individual call; the line is
/// skipped entirely when there is no id (guardrail block, pre-dispatch error,
/// cache hit, a failed attempt that never got a response body, and the
/// endpoints whose provider response carries no id).
fn log_provider_call(handler: &'static str, event: &UsageEvent) {
    if event.provider_request_id.is_empty() {
        return;
    }
    // Field rendering matches `AccessLog::emit` (plain `&str`, so the fmt
    // layer quotes it) — an operator greps the two lines the same way.
    tracing::info!(
        request_id = event.request_id.as_str(),
        provider_request_id = event.provider_request_id.as_str(),
        attempt_index = event.attempt_index,
        is_final_attempt = event.is_final_attempt,
        // A blank kind reads as `initial` only on the request's first row; a
        // later blank row is a synthesized one that speaks for no attempt.
        attempt_kind = if event.attempt_kind.is_empty() && event.attempt_index == 0 {
            "initial"
        } else {
            event.attempt_kind.as_str()
        },
        handler,
        status = event.status_code,
        requested_model = clip_model_name(&event.requested_model),
        provider_model_version = event.provider_model_version.as_str(),
        "provider call completed",
    );
}

/// One entry per guardrail, hook, action and reason, `counts` summed, as for the
/// enforced hits: a streamed response is checked window by window, and each
/// window with a hit reports one.
fn merge_monitor_hits(hits: &mut Vec<GuardrailMonitorHit>) {
    let mut merged: Vec<GuardrailMonitorHit> = Vec::new();
    for hit in hits.drain(..) {
        let same = merged.iter_mut().find(|m| {
            m.guardrail_name == hit.guardrail_name
                && m.hook == hit.hook
                && m.action == hit.action
                && m.reason == hit.reason
        });
        match same {
            Some(m) => {
                for (name, n) in hit.counts {
                    let sum = m.counts.entry(name).or_insert(0);
                    *sum = sum.saturating_add(n);
                }
            }
            None => merged.push(hit),
        }
    }
    *hits = merged;
}

/// What the control plane stores of `requested_model`, in characters
/// (`MaxRequestedModelLen` on its side). Logs and exporters write no more.
const MODEL_NAME_MAX_CHARS: usize = 256;

/// Ceiling, in UTF-8 bytes, on each string of an event sent to the control
/// plane. The control plane keeps at most 8 KiB of each string's JSON-escaped
/// form, so an escape-heavy string may be clipped further there.
pub const FREE_TEXT_MAX_BYTES: usize = 8 << 10;

/// `name` cut to the length a model name is recorded at. A caller can write
/// one of any length, and matching, billing and limits use it whole.
pub fn clip_model_name(name: &str) -> &str {
    match name.char_indices().nth(MODEL_NAME_MAX_CHARS) {
        Some((end, _)) => &name[..end],
        None => name,
    }
}

impl UsageEvent {
    /// Cut the texts a caller or an upstream wrote to what the control plane
    /// is sent, and free what the event does not send. An event can wait in the
    /// queue for as long as the control plane is unreachable.
    fn clip_for_control_plane(&mut self) {
        self.request_headers.clear();
        self.upstream_response_headers.clear();
        let end = clip_model_name(&self.requested_model).len();
        clip(&mut self.requested_model, end);
        for text in [
            &mut self.request_id,
            &mut self.provider_request_id,
            &mut self.provider_model_version,
            &mut self.finish_reason,
            &mut self.error_message,
            &mut self.client_user_agent,
            &mut self.mcp_tool_name,
            &mut self.a2a_method,
            &mut self.a2a_protocol_version,
            &mut self.a2a_task_id,
            &mut self.a2a_context_id,
            &mut self.a2a_task_state,
            &mut self.client_identity,
            &mut self.jwt_subject,
        ]
        .into_iter()
        .chain(&mut self.service_tier)
        .chain(self.tags.values_mut())
        {
            let end = text.floor_char_boundary(FREE_TEXT_MAX_BYTES);
            clip(text, end);
        }
    }
}

fn clip(text: &mut String, end: usize) {
    if end < text.len() {
        text.truncate(end);
        text.shrink_to_fit();
    }
}

impl UsageSink {
    pub fn is_enabled(&self) -> bool {
        self.tx.is_some()
    }

    /// Events waiting in the queue to the control plane, not counting a
    /// batch the reporter has already taken off it.
    pub fn queued(&self) -> u64 {
        self.tx
            .as_ref()
            .map_or(0, |tx| (tx.max_capacity() - tx.capacity()) as u64)
    }

    /// Build a real sink backed by an mpsc::Sender. The receiving end
    /// is owned by the worker spawned in aisix-server. No prometheus
    /// counter wiring until `with_metrics` is also called.
    pub fn new(tx: tokio::sync::mpsc::Sender<UsageEvent>) -> Self {
        Self {
            tx: Some(tx),
            metrics: None,
            drop_log: std::sync::Arc::default(),
        }
    }

    /// Build a no-op sink. `try_emit` drops events silently — used
    /// when the DP runs without a configured CP (dev / standalone
    /// modes) so handlers don't have to special-case Optional fields.
    pub fn disabled() -> Self {
        Self {
            tx: None,
            metrics: None,
            drop_log: std::sync::Arc::default(),
        }
    }

    /// Attach a Metrics handle so `try_emit` bumps the #408 emission
    /// and drops counters. Optional — without it, the sink behaves
    /// exactly as the pre-#408 sink (channel send only, no counters).
    /// The server bootstrap calls this in managed mode after building
    /// the shared `Metrics` instance.
    pub fn with_metrics(mut self, metrics: crate::metrics::Metrics) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Non-blocking emit. Returns immediately:
    /// - `Ok(())` on enqueue success;
    /// - `Ok(())` and a rate-limited tracing::warn! on `try_send` failure
    ///   (queue full / receiver dropped). We deliberately don't propagate the
    ///   error to the caller — request handlers must NOT fail because
    ///   telemetry can't keep up.
    /// - `Ok(())` no-op on a `disabled()` sink.
    ///
    /// `handler` is a fixed-set label for the prometheus
    /// `aisix_usage_events_emitted_total` counter (#408): `"chat"`,
    /// `"embeddings"`, `"messages"`, `"responses"`, etc. Keep it
    /// `&'static str` so cardinality stays bounded.
    ///
    /// `labels` carries the model and ProviderKey the event is attributed
    /// to (AISIX-Cloud#1317). Both counters below take the SAME set, so
    /// `emitted == delivered + dropped` still holds per model and per key
    /// rather than only in aggregate — which is what makes "whose usage
    /// records did we lose" answerable. The event itself cannot supply
    /// them: its `requested_model` is caller-controlled text (#451) and it
    /// carries no ProviderKey id at all.
    ///
    /// The attribution dimensions that DO come off the event are the
    /// member pair `user_id` / `user_name` (AISIX-Cloud#1389, #1455): both
    /// are resolved ApiKey fields, not caller text, and taking them here
    /// rather than from each handler's label builder is what makes the
    /// counter and the row cp-api persists structurally incapable of
    /// naming different members. They are stamped together for the same
    /// reason `PkLabels` keeps a key's id and name together — a name that
    /// can be sourced separately from its id is a name that will
    /// eventually be wrong.
    pub fn try_emit(
        &self,
        handler: &'static str,
        mut event: UsageEvent,
        labels: UsageEventLabels<'_>,
    ) {
        event.cache_creation_ttl = event.settled_cache_creation_ttl();
        merge_monitor_hits(&mut event.guardrail_monitor_hits);
        log_provider_call(handler, &event);
        // Owned because `event` is moved into the channel below while the
        // drop counter still needs the labels.
        let user_id = event.user_id.clone();
        let user_name = event.user_name.clone();
        let labels = UsageEventLabels {
            user_id: if user_id.is_empty() {
                "unknown"
            } else {
                user_id.as_str()
            },
            user_name: if user_name.is_empty() {
                "unknown"
            } else {
                user_name.as_str()
            },
            ..labels
        };
        // Normalise inbound_protocol to a fixed `&'static str` set at
        // the boundary (audit MEDIUM-3). This both kills the heap
        // alloc per call AND pins prometheus cardinality at the type
        // level: a future caller that sets `event.inbound_protocol`
        // to user-controlled data still produces a bounded label.
        let bounded_protocol: &'static str = match event.inbound_protocol.as_str() {
            "openai" => "openai",
            "anthropic" => "anthropic",
            "gemini" => "gemini",
            "dashscope" => "dashscope",
            "mcp" => "mcp",
            _ => "other",
        };

        // Bump the emit counter on *intent* — handler tried to emit.
        // Audit HIGH-1: paired with a drops counter bump on every
        // failure path (including `sink_disabled`) so the invariant
        // `emitted == delivered + dropped` holds strictly.
        if let Some(m) = &self.metrics {
            m.record_usage_event_emit(handler, event.status_code, bounded_protocol, labels);
        }

        let Some(tx) = &self.tx else {
            // No sink wired (legacy / dev mode). Counted as a drop
            // with reason=sink_disabled so operators can see "DP
            // intended to emit but no sink was wired" — silent
            // zeros would otherwise hide the misconfiguration.
            if let Some(m) = &self.metrics {
                m.record_usage_event_drop("sink_disabled", labels);
            }
            return;
        };

        event
            .usage_request
            .get_or_insert_with(Default::default)
            .occurred_at
            .get_or_init(|| event.occurred_at.clone());
        event.clip_for_control_plane();
        if let Err(err) = tx.try_send(event) {
            // `Full` = worker is overloaded; `Closed` = worker shut
            // down cleanly. Either way the event is gone — record the
            // distinction so the operator knows *why* the wedge.
            let (reason, drop_log) = match err {
                tokio::sync::mpsc::error::TrySendError::Full(_) => {
                    ("sink_full", &self.drop_log.sink_full)
                }
                tokio::sync::mpsc::error::TrySendError::Closed(_) => {
                    ("sink_closed", &self.drop_log.sink_closed)
                }
            };
            if let Some(m) = &self.metrics {
                m.record_usage_event_drop(reason, labels);
            }
            if let Some(dropped) = drop_log.note(self.drop_log.now_ms()) {
                tracing::warn!(reason = reason, dropped, "usage event dropped");
            }
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn an_estimated_record_drops_its_total_and_refolds_its_completion() {
        let mut estimated = UsageEvent {
            prompt_tokens: 8,
            completion_tokens: 20,
            reasoning_tokens: 30,
            reasoning_unfolded_from_completion: 30,
            total_tokens: 58,
            usage_estimated: true,
            ..UsageEvent::default()
        };
        estimated.drop_total_beside_estimate();
        assert_eq!(estimated.total_tokens, 0);
        assert_eq!(estimated.completion_tokens, 50);
        assert_eq!(estimated.reasoning_unfolded_from_completion, 0);
        assert!(!estimated.reasoning_beside_completion());

        let mut reported = UsageEvent {
            prompt_tokens: 8,
            completion_tokens: 20,
            reasoning_tokens: 30,
            reasoning_unfolded_from_completion: 30,
            total_tokens: 58,
            ..UsageEvent::default()
        };
        reported.drop_total_beside_estimate();
        assert_eq!(reported.total_tokens, 58);
        assert_eq!(reported.completion_tokens, 20);
    }

    /// An upstream that counted reasoning beside its completion — its total
    /// equal to its own prompt + completion + reasoning — and left the
    /// prompt out: once the total is dropped the control plane reads
    /// reasoning as inside the completion, so the completion takes it in.
    #[test]
    fn an_estimated_record_folds_reasoning_reported_beside_its_completion() {
        let additive = |estimated_counts| UsageEvent {
            prompt_tokens: 8,
            completion_tokens: 20,
            reasoning_tokens: 30,
            total_tokens: 50,
            usage_estimated: true,
            estimated_counts,
            ..UsageEvent::default()
        };
        let mut prompt_estimated = additive(EstimatedCounts {
            prompt: true,
            completion: false,
        });
        prompt_estimated.drop_total_beside_estimate();
        assert_eq!(prompt_estimated.total_tokens, 0);
        assert_eq!(prompt_estimated.completion_tokens, 50);
        assert_eq!(prompt_estimated.reasoning_tokens, 30);

        // An estimated completion was counted from text that includes the
        // reasoning: nothing to fold.
        let mut completion_estimated = additive(EstimatedCounts {
            prompt: true,
            completion: true,
        });
        completion_estimated.drop_total_beside_estimate();
        assert_eq!(completion_estimated.completion_tokens, 20);

        // Reasoning inside the completion (total = prompt + completion):
        // nothing to fold.
        let mut inclusive = UsageEvent {
            prompt_tokens: 8,
            completion_tokens: 40,
            reasoning_tokens: 30,
            total_tokens: 40,
            usage_estimated: true,
            estimated_counts: EstimatedCounts {
                prompt: true,
                completion: false,
            },
            ..UsageEvent::default()
        };
        inclusive.drop_total_beside_estimate();
        assert_eq!(inclusive.completion_tokens, 40);
        assert_eq!(inclusive.total_tokens, 0);
    }
    /// A Gemini thinking call whose thoughts sit beside the candidates.
    fn gemini_additive() -> UsageEvent {
        UsageEvent {
            prompt_tokens: 100,
            completion_tokens: 20,
            reasoning_tokens: 30,
            total_tokens: 150,
            ..UsageEvent::default()
        }
    }

    /// The exported GenAI output count follows the control plane's additive
    /// rule and nothing looser: only a total that equals prompt + completion
    /// + reasoning (and not prompt + completion) adds the reasoning.
    #[test]
    fn genai_output_tokens_add_reasoning_only_when_it_sits_beside_completion() {
        let additive = gemini_additive();
        assert!(additive.reasoning_beside_completion());
        assert_eq!(additive.genai_output_tokens(), 50);

        // OpenAI shape: reasoning inside the completion.
        let inclusive = UsageEvent {
            prompt_tokens: 40,
            completion_tokens: 25,
            reasoning_tokens: 10,
            total_tokens: 65,
            ..UsageEvent::default()
        };
        assert_eq!(inclusive.genai_output_tokens(), 25);

        // No upstream total: nothing says the reasoning is beside.
        let no_total = UsageEvent {
            total_tokens: 0,
            ..gemini_additive()
        };
        assert_eq!(no_total.genai_output_tokens(), 20);

        // No reasoning: prompt + completion == total, nothing to add.
        let plain = UsageEvent {
            prompt_tokens: 7,
            completion_tokens: 3,
            total_tokens: 10,
            ..UsageEvent::default()
        };
        assert_eq!(plain.genai_output_tokens(), 3);

        // The record itself stays raw.
        let wire = serde_json::to_value(gemini_additive()).unwrap();
        assert_eq!(wire["completion_tokens"], 20);
        assert_eq!(wire["reasoning_tokens"], 30);
        assert_eq!(wire["total_tokens"], 150);
    }

    use super::*;

    #[test]
    fn occurred_at_is_utc_rfc3339_with_exactly_three_fractional_digits() {
        let stamp = UsageEvent::occurred_at_now();
        let (whole, frac) = stamp
            .strip_suffix('Z')
            .and_then(|s| s.split_once('.'))
            .unwrap_or_else(|| panic!("{stamp}: want <seconds>.<millis>Z"));
        assert_eq!(whole.len(), "2026-01-02T03:04:05".len(), "{stamp}");
        assert!(
            frac.len() == 3 && frac.bytes().all(|b| b.is_ascii_digit()),
            "{stamp}"
        );
        chrono::DateTime::parse_from_rfc3339(&stamp).expect("must parse as RFC 3339");
    }

    #[test]
    fn disabled_sink_is_a_noop() {
        let sink = UsageSink::disabled();
        // Doesn't panic; doesn't allocate a worker. Two emits in a
        // row also fine.
        sink.try_emit("test", sample_event("req-1"), UsageEventLabels::default());
        sink.try_emit("test", sample_event("req-2"), UsageEventLabels::default());
    }

    /// Keep every callsite emittable for the whole test binary.
    ///
    /// A callsite's `Interest` is cached process-wide the first time it is
    /// hit, from whichever dispatcher the hitting thread has; with no global
    /// default that is `NoSubscriber`, and a sibling test reaching
    /// `log_provider_call` on another thread would cache `Interest::never()`,
    /// leaving the capture below empty. A permissive global default removes
    /// the outcome (api7/aisix#909).
    fn keep_callsites_enabled() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let _ = tracing::subscriber::set_global_default(tracing_subscriber::registry());
        });
    }

    /// Run `emit` with a capturing subscriber installed; return what it wrote.
    fn capture_logs(emit: impl FnOnce()) -> String {
        #[derive(Clone)]
        struct BufWriter(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for BufWriter {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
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

        keep_callsites_enabled();
        let buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .with_writer(BufWriter(buf.clone()))
            .finish();
        {
            let _guard = tracing::subscriber::set_default(subscriber);
            emit();
        }
        let bytes = buf.lock().unwrap().clone();
        String::from_utf8(bytes).unwrap()
    }

    /// AISIX-Cloud#1289: a provider call that came back with a response id
    /// must be greppable in the plain application log, keyed by the gateway
    /// `request_id` + `attempt_index` so a retried/failed-over request can be
    /// walked call by call. Emitting from `try_emit` is what makes this hold
    /// for a *streamed* response too — its id only exists long after the
    /// one-line-per-request access log was written.
    #[test]
    fn try_emit_logs_the_provider_call_with_its_ids() {
        let mut ev = sample_event("req-1289");
        ev.provider_request_id = "chatcmpl-abc".into();
        ev.provider_model_version = "gpt-4o-2024-08-06".into();
        ev.attempt_index = 2;
        ev.attempt_kind = "fallback".into();
        ev.status_code = 200;

        let out = capture_logs(|| {
            UsageSink::disabled().try_emit("chat", ev, UsageEventLabels::default())
        });

        assert!(out.contains("provider call completed"), "{out}");
        assert!(
            out.contains("provider_request_id=\"chatcmpl-abc\"")
                || out.contains("provider_request_id=chatcmpl-abc"),
            "{out}"
        );
        // The two ids coexist — neither may overwrite the other.
        assert!(
            out.contains("request_id=\"req-1289\"") || out.contains("request_id=req-1289"),
            "{out}"
        );
        assert!(out.contains("attempt_index=2"), "{out}");
        assert!(
            out.contains("attempt_kind=\"fallback\"") || out.contains("attempt_kind=fallback"),
            "{out}"
        );
    }

    /// The line is skipped entirely when the call produced no provider id
    /// (guardrail block, pre-dispatch error, cache hit, an attempt that never
    /// got a response body) — a `provider_request_id=""` on every request
    /// would defeat filtering on the field, and inventing a value would be
    /// worse still.
    #[test]
    fn try_emit_is_silent_when_there_is_no_provider_id() {
        let out = capture_logs(|| {
            UsageSink::disabled().try_emit(
                "chat",
                sample_event("req-none"),
                UsageEventLabels::default(),
            )
        });
        assert!(!out.contains("provider call completed"), "{out}");
    }

    #[test]
    fn monitor_hits_of_one_kind_are_one_entry() {
        let hit = |action: &str, n: Option<u32>| GuardrailMonitorHit {
            guardrail_name: "g".into(),
            hook: "output".into(),
            action: action.into(),
            counts: n.map(|n| ("email".into(), n)).into_iter().collect(),
            ..Default::default()
        };
        let mut hits = vec![
            hit("would_mask", Some(1)),
            hit("would_block", None),
            hit("would_mask", Some(2)),
            hit("would_block", None),
        ];
        merge_monitor_hits(&mut hits);
        assert_eq!(hits, [hit("would_mask", Some(3)), hit("would_block", None)]);
    }

    /// An event that predates `attempt_kind` (or a single-shot endpoint that
    /// never sets it) must still read as a real attempt rather than an empty
    /// string — the wire default is `initial`.
    #[test]
    fn provider_call_log_defaults_a_blank_attempt_kind() {
        let mut ev = sample_event("req-blank");
        ev.provider_request_id = "cmpl-1".into();
        let out = capture_logs(|| {
            UsageSink::disabled().try_emit("completions", ev, UsageEventLabels::default())
        });
        assert!(
            out.contains("attempt_kind=\"initial\"") || out.contains("attempt_kind=initial"),
            "{out}"
        );
    }

    /// A blank kind after the first row belongs to a synthesized row that
    /// follows the request's attempts, so it is not labelled `initial`.
    #[test]
    fn provider_call_log_leaves_a_later_blank_attempt_kind_blank() {
        let mut ev = sample_event("req-later-blank");
        ev.provider_request_id = "cmpl-2".into();
        ev.attempt_index = 3;
        let out = capture_logs(|| {
            UsageSink::disabled().try_emit("chat", ev, UsageEventLabels::default())
        });
        assert!(out.contains("attempt_index=3"), "{out}");
        assert!(out.contains("attempt_kind=\"\""), "{out}");
    }

    #[tokio::test]
    async fn emit_into_real_channel_arrives_in_order() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let sink = UsageSink::new(tx);
        sink.try_emit("test", sample_event("req-a"), UsageEventLabels::default());
        sink.try_emit("test", sample_event("req-b"), UsageEventLabels::default());
        let a = rx.recv().await.unwrap();
        let b = rx.recv().await.unwrap();
        assert_eq!(a.request_id, "req-a");
        assert_eq!(b.request_id, "req-b");
    }

    /// A split that does not account for the write never reaches the
    /// control plane; one that does is sent whole.
    #[tokio::test]
    async fn emit_sends_the_cache_write_split_only_when_it_accounts_for_the_write() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let sink = UsageSink::new(tx);
        let with = |total, five_m, one_h| UsageEvent {
            cache_creation_tokens: total,
            cache_creation_ttl: aisix_gateway::CacheCreationTtl {
                cache_creation_5m_tokens: five_m,
                cache_creation_1h_tokens: one_h,
                ..aisix_gateway::CacheCreationTtl::NONE
            },
            ..sample_event("req")
        };
        sink.try_emit(
            "test",
            with(300, None, Some(300)),
            UsageEventLabels::default(),
        );
        sink.try_emit(
            "test",
            with(300, Some(0), Some(260)),
            UsageEventLabels::default(),
        );
        sink.try_emit(
            "test",
            with(0, Some(0), Some(0)),
            UsageEventLabels::default(),
        );
        let whole = rx.recv().await.unwrap().cache_creation_ttl;
        assert_eq!(whole.cache_creation_5m_tokens, Some(0));
        assert_eq!(whole.cache_creation_1h_tokens, Some(300));
        assert!(rx.recv().await.unwrap().cache_creation_ttl.is_empty());
        assert!(rx.recv().await.unwrap().cache_creation_ttl.is_empty());
    }

    #[test]
    fn full_channel_drop_does_not_panic() {
        // Capacity-1 channel; the second emit can't enqueue. The drop
        // must not propagate — handlers can't tolerate a panic on the
        // hot path.
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let sink = UsageSink::new(tx);
        sink.try_emit("test", sample_event("req-1"), UsageEventLabels::default());
        sink.try_emit("test", sample_event("req-2"), UsageEventLabels::default());
        // dropped, logged
    }

    /// Issue #408: a `try_emit` call with a Metrics handle attached
    /// must bump `aisix_usage_events_emitted_total` exactly once per
    /// call. The status_code label is bucketed (2xx / 4xx / 5xx)
    /// rather than raw to keep prometheus cardinality bounded.
    #[tokio::test]
    async fn emits_counter_increments_per_call() {
        let metrics = crate::metrics::Metrics::new(false);
        let (tx, _rx) = tokio::sync::mpsc::channel(8);
        let sink = UsageSink::new(tx).with_metrics(metrics.clone());

        sink.try_emit(
            "chat",
            UsageEvent {
                status_code: 200,
                inbound_protocol: "openai".into(),
                ..Default::default()
            },
            UsageEventLabels::default(),
        );
        sink.try_emit(
            "embeddings",
            UsageEvent {
                status_code: 200,
                inbound_protocol: "openai".into(),
                ..Default::default()
            },
            UsageEventLabels::default(),
        );

        let rendered = metrics.render();
        // The exact text format is metrics-rs's choice; assert both
        // the metric name and label combinations are present, and
        // value reaches 1 per (handler, status_code, inbound_protocol).
        assert!(
            rendered.contains("aisix_usage_events_emitted_total"),
            "counter must appear in scrape:\n{rendered}",
        );
        assert!(
            rendered.contains("handler=\"chat\"") && rendered.contains("handler=\"embeddings\""),
            "per-handler labels must be present:\n{rendered}",
        );
        assert!(
            rendered.contains("status_code=\"2xx\""),
            "status_code must be bucketed (2xx), not raw 200:\n{rendered}",
        );
        assert!(
            rendered.contains("inbound_protocol=\"openai\""),
            "inbound_protocol label must be present:\n{rendered}",
        );
    }

    /// Issue #408 audit HIGH-2: when `try_send` fails the emit
    /// counter still bumps for *intent* and the drops counter
    /// bumps for *outcome*. Strict numeric invariant pinned:
    /// `emit_total == delivered + drops_total`. After two calls
    /// (one delivered, one dropped on a capacity-1 channel) the
    /// scrape must show `emit_total == 2` and `drops_total == 1`.
    /// A regression that double-bumped emit on drop, or skipped
    /// emit when the channel rejected, would fail here.
    #[tokio::test]
    async fn dropped_event_records_reason_and_keeps_emit_count() {
        let metrics = crate::metrics::Metrics::new(false);
        let (tx, _rx) = tokio::sync::mpsc::channel(1); // capacity 1
        let sink = UsageSink::new(tx).with_metrics(metrics.clone());

        let event = || UsageEvent {
            status_code: 200,
            inbound_protocol: "openai".into(),
            ..Default::default()
        };

        sink.try_emit("chat", event(), UsageEventLabels::default()); // delivered
        sink.try_emit("chat", event(), UsageEventLabels::default()); // dropped (channel full)

        let rendered = metrics.render();
        // Numeric assertions (audit HIGH-2): name-only checks let a
        // double-bump regression through. Pin exact values.
        let emit_value = parse_counter_value(
            &rendered,
            "aisix_usage_events_emitted_total",
            &[("handler", "chat"), ("status_code", "2xx")],
        );
        assert_eq!(emit_value, 2, "emit must be exactly 2:\n{rendered}");

        let drop_value = parse_counter_value(
            &rendered,
            "aisix_usage_event_drops_total",
            &[("reason", "sink_full")],
        );
        assert_eq!(
            drop_value, 1,
            "drops_total{{reason=sink_full}} must be exactly 1:\n{rendered}",
        );
    }

    /// However many events a full queue refuses, the log gets one line per
    /// window while the metric still counts every one of them.
    #[test]
    fn a_burst_of_drops_writes_one_line_and_counts_every_drop() {
        const DROPS: u64 = 5_000;
        let metrics = crate::metrics::Metrics::new(false);
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let sink = UsageSink::new(tx).with_metrics(metrics.clone());
        let event = || UsageEvent {
            status_code: 200,
            inbound_protocol: "openai".into(),
            ..Default::default()
        };

        let out = capture_logs(|| {
            sink.try_emit("chat", event(), UsageEventLabels::default()); // fills the queue
            for _ in 0..DROPS {
                sink.try_emit("chat", event(), UsageEventLabels::default());
            }
        });

        let lines: Vec<&str> = out
            .lines()
            .filter(|l| l.contains("usage event dropped"))
            .collect();
        assert_eq!(lines.len(), 1, "{out}");
        assert!(lines[0].contains("reason=\"sink_full\""), "{out}");
        assert!(
            lines[0].contains("dropped=1"),
            "the first drop reports at once: {out}"
        );
        assert_eq!(
            parse_counter_value(
                &metrics.render(),
                "aisix_usage_event_drops_total",
                &[("reason", "sink_full")],
            ),
            DROPS,
        );
    }

    /// Each reason has its own window: a queue that stays full must not hide
    /// the worker shutting down.
    #[test]
    fn each_drop_reason_writes_its_own_line() {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let sink = UsageSink::new(tx);
        let event = || UsageEvent {
            status_code: 200,
            inbound_protocol: "openai".into(),
            ..Default::default()
        };

        let out = capture_logs(|| {
            for _ in 0..4 {
                sink.try_emit("chat", event(), UsageEventLabels::default());
            }
            drop(rx);
            for _ in 0..3 {
                sink.try_emit("chat", event(), UsageEventLabels::default());
            }
        });

        let lines: Vec<&str> = out
            .lines()
            .filter(|l| l.contains("usage event dropped"))
            .collect();
        assert_eq!(lines.len(), 2, "{out}");
        assert!(lines[0].contains("reason=\"sink_full\""), "{out}");
        assert!(lines[1].contains("reason=\"sink_closed\""), "{out}");
    }

    /// A later window's line reports everything dropped since the previous
    /// line, so the lines add up to the total.
    #[test]
    fn a_later_window_reports_the_drops_since_the_previous_line() {
        let gate = DropLogGate::default();
        assert_eq!(gate.note(0), Some(1));
        for at in [1, 5_000, DROP_LOG_WINDOW_MS - 1] {
            assert_eq!(gate.note(at), None);
        }
        assert_eq!(gate.note(DROP_LOG_WINDOW_MS), Some(4));
        assert_eq!(gate.note(DROP_LOG_WINDOW_MS + 1), None);
        assert_eq!(gate.note(DROP_LOG_WINDOW_MS * 2 - 1), None);
        // An idle gap does not owe a line per window it spanned.
        assert_eq!(gate.note(DROP_LOG_WINDOW_MS * 7), Some(3));
        assert_eq!(gate.note(DROP_LOG_WINDOW_MS * 7 + 1), None);
    }

    /// Issue #408 audit MEDIUM-1: the `sink_closed` reason path must
    /// be covered independently of `sink_full`. A future refactor that
    /// swapped the labels would only be caught by exercising both
    /// arms of the match.
    #[tokio::test]
    async fn dropped_event_with_closed_receiver_records_sink_closed_reason() {
        let metrics = crate::metrics::Metrics::new(false);
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        drop(rx); // close the receiver before any send
        let sink = UsageSink::new(tx).with_metrics(metrics.clone());

        sink.try_emit(
            "chat",
            UsageEvent {
                status_code: 200,
                inbound_protocol: "openai".into(),
                ..Default::default()
            },
            UsageEventLabels::default(),
        );

        let rendered = metrics.render();
        let drop_value = parse_counter_value(
            &rendered,
            "aisix_usage_event_drops_total",
            &[("reason", "sink_closed")],
        );
        assert_eq!(
            drop_value, 1,
            "drops_total{{reason=sink_closed}} must be 1 when receiver was dropped:\n{rendered}",
        );
    }

    /// Issue #408 audit HIGH-1: a `disabled()` sink with metrics
    /// attached must still preserve `emitted == delivered + dropped`.
    /// The drop is recorded with `reason=sink_disabled` so operators
    /// can see "DP intended to emit but no sink was wired" rather
    /// than silent zeros.
    #[tokio::test]
    async fn disabled_sink_with_metrics_records_sink_disabled_drop() {
        let metrics = crate::metrics::Metrics::new(false);
        let sink = UsageSink::disabled().with_metrics(metrics.clone());

        sink.try_emit(
            "chat",
            UsageEvent {
                status_code: 200,
                inbound_protocol: "openai".into(),
                ..Default::default()
            },
            UsageEventLabels::default(),
        );
        sink.try_emit(
            "chat",
            UsageEvent {
                status_code: 200,
                inbound_protocol: "openai".into(),
                ..Default::default()
            },
            UsageEventLabels::default(),
        );

        let rendered = metrics.render();
        // Both calls bump emit; both calls bump drop with sink_disabled.
        // Invariant: emit (2) == delivered (0) + drops (2).
        let emit_value = parse_counter_value(
            &rendered,
            "aisix_usage_events_emitted_total",
            &[("handler", "chat"), ("status_code", "2xx")],
        );
        assert_eq!(
            emit_value, 2,
            "emit must be 2 even on disabled sink:\n{rendered}"
        );

        let drop_value = parse_counter_value(
            &rendered,
            "aisix_usage_event_drops_total",
            &[("reason", "sink_disabled")],
        );
        assert_eq!(
            drop_value, 2,
            "drops_total{{reason=sink_disabled}} must be 2:\n{rendered}",
        );
    }

    /// AISIX-Cloud#1317: the attribution handed to `try_emit` has to reach
    /// BOTH counters. Asserted here rather than on `Metrics` directly
    /// because the wiring is the part that can silently rot: an emit that
    /// carries the model and a drop that does not looks, once you group by
    /// model, exactly like a request whose usage record was delivered.
    #[tokio::test]
    async fn a_dropped_event_is_attributed_like_the_emit_it_came_from() {
        let metrics = crate::metrics::Metrics::new(false);
        let sink = UsageSink::disabled().with_metrics(metrics.clone());

        sink.try_emit(
            "chat",
            UsageEvent {
                status_code: 429,
                inbound_protocol: "openai".into(),
                // Attribution the sink reads off the event itself, not off
                // the label set the handler built.
                user_id: "member-1".into(),
                user_name: "Alice Example".into(),
                ..Default::default()
            },
            UsageEventLabels {
                model: "customer-chat",
                provider_key_id: "pk-1",
                provider_key_name: "openai-prod",
                // Both halves of the member pair are the sink's to fill:
                // whatever a handler puts here has to lose to the event.
                user_id: "unknown",
                user_name: "unknown",
                upstream_protocol: "openai",
            },
        );

        let rendered = metrics.render();
        let emitted = parse_counter_value(
            &rendered,
            "aisix_usage_events_emitted_total",
            &[
                ("handler", "chat"),
                ("model", "customer-chat"),
                ("provider_key_id", "pk-1"),
                ("provider_key_name", "openai-prod"),
                ("user_id", "member-1"),
                ("user_name", "Alice Example"),
                // The raw code sits beside the family, so a query can name
                // one failure mode without giving up the family rollup.
                ("status_code", "4xx"),
                ("status", "429"),
            ],
        );
        let dropped = parse_counter_value(
            &rendered,
            "aisix_usage_event_drops_total",
            &[
                ("reason", "sink_disabled"),
                ("model", "customer-chat"),
                ("provider_key_id", "pk-1"),
                ("provider_key_name", "openai-prod"),
                ("user_id", "member-1"),
                ("user_name", "Alice Example"),
            ],
        );
        assert_eq!(
            (emitted, dropped),
            (1, 1),
            "emit and drop must both carry the request's attribution:\n{rendered}"
        );
    }

    /// Issue #408 audit MEDIUM-3: a wire-level `inbound_protocol`
    /// outside the documented set must be normalised to `"other"`
    /// rather than landing on the metric as a user-controlled
    /// cardinality vector. This pins the boundary defence.
    #[tokio::test]
    async fn unknown_inbound_protocol_buckets_into_other() {
        let metrics = crate::metrics::Metrics::new(false);
        let (tx, _rx) = tokio::sync::mpsc::channel(8);
        let sink = UsageSink::new(tx).with_metrics(metrics.clone());

        sink.try_emit(
            "chat",
            UsageEvent {
                status_code: 200,
                // A future / out-of-spec value that some future
                // caller might set. Must NOT land on the wire as a
                // label value.
                inbound_protocol: "evil-cardinality-bomb".into(),
                ..Default::default()
            },
            UsageEventLabels::default(),
        );

        let rendered = metrics.render();
        assert!(
            !rendered.contains("evil-cardinality-bomb"),
            "user-controlled inbound_protocol must not leak into the label:\n{rendered}",
        );
        assert!(
            rendered.contains("inbound_protocol=\"other\""),
            "unknown inbound_protocol must bucket to \"other\":\n{rendered}",
        );
    }

    /// Helper: pull the integer counter value from a prometheus
    /// scrape, matching by metric name and all required label pairs.
    /// Returns 0 if no matching line. Robust to label ordering in
    /// the scrape output.
    #[cfg(test)]
    fn parse_counter_value(scrape: &str, name: &str, labels: &[(&str, &str)]) -> u64 {
        for line in scrape.lines() {
            if !line.starts_with(&format!("{name}{{")) {
                continue;
            }
            let all_match = labels
                .iter()
                .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")));
            if !all_match {
                continue;
            }
            // Format: `metric{labels} <value>`
            if let Some(value_str) = line.rsplit_once(' ').map(|(_, v)| v.trim()) {
                if let Ok(v) = value_str.parse::<u64>() {
                    return v;
                }
            }
        }
        0
    }

    #[test]
    fn serialises_with_snake_case_field_names() {
        let ev = UsageEvent {
            request_id: "req-1".into(),
            occurred_at: "2026-04-29T12:00:00Z".into(),
            model_id: "mod-uuid".into(),
            api_key_id: "ak-uuid".into(),
            requested_model: "smart-group".into(),
            requested_model_id: "group-uuid".into(),
            service_tier: Some("priority".into()),
            prompt_tokens: 12,
            completion_tokens: 34,
            upstream_latency_ms: 56,
            status_code: 200,
            guardrail_blocked: false,
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains(r#""request_id":"req-1""#));
        assert!(json.contains(r#""api_key_id":"ak-uuid""#));
        // AISIX-Cloud#790: the client-sent alias rides next to model_id
        // so the dashboard can show the group a routed request used.
        assert!(json.contains(r#""requested_model":"smart-group""#));
        assert!(json.contains(r#""requested_model_id":"group-uuid""#));
        assert!(json.contains(r#""service_tier":"priority""#));
        assert!(json.contains(r#""prompt_tokens":12"#));
        assert!(json.contains(r#""completion_tokens":34"#));
        assert!(json.contains(r#""guardrail_blocked":false"#));
        // The control plane prices the tokens, so the event carries no cost;
        // and an organization's amounts are in its own currency, so no
        // field may name one.
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert!(
            !keys.iter().any(|k| *k == "cost_usd" || k.contains("usd")),
            "{keys:?}"
        );
    }

    #[test]
    fn internal_call_fields_ride_the_wire_only_when_set() {
        let empty = serde_json::to_value(UsageEvent::default()).unwrap();
        assert!(empty.get("internal_call_purpose").is_none());
        assert!(empty.get("route_target_model_id").is_none());

        for (purpose, wire) in [
            (
                InternalCallPurpose::SemanticRouteEmbedding,
                "semantic_route_embedding",
            ),
            (
                InternalCallPurpose::SemanticRouteDecision,
                "semantic_route_decision",
            ),
            (
                InternalCallPurpose::SemanticCacheEmbedding,
                "semantic_cache_embedding",
            ),
            (
                InternalCallPurpose::GuardrailEmbedding,
                "guardrail_embedding",
            ),
            (InternalCallPurpose::HeadroomRedrive, "headroom_redrive"),
            (
                InternalCallPurpose::ImageGenerationTool,
                "image_generation_tool",
            ),
        ] {
            assert_eq!(purpose.as_str(), wire);
            let ev = UsageEvent {
                internal_call_purpose: Some(purpose),
                route_target_model_id: "target-uuid".into(),
                ..Default::default()
            };
            let json = serde_json::to_value(ev).unwrap();
            assert_eq!(json["internal_call_purpose"], wire);
            assert_eq!(json["route_target_model_id"], "target-uuid");
        }
    }

    #[test]
    fn cache_and_reasoning_fields_are_omitted_when_zero() {
        // Older DP builds and providers without cache support emit
        // events with these counters at 0. They must NOT appear in
        // the JSON — cp-api treats absent and 0 identically, but a
        // wire-compat regression here would inflate the request size
        // for every event.
        let ev = UsageEvent {
            request_id: "req-1".into(),
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(!json.contains("cached_prompt_tokens"));
        assert!(!json.contains("reasoning_tokens"));
        assert!(!json.contains("cache_creation_tokens"));
        assert!(!json.contains("cache_read_tokens"));
        assert!(!json.contains("provider_request_id"));
        assert!(!json.contains("provider_model_version"));
        assert!(!json.contains("finish_reason"));
        assert!(!json.contains("upstream_ttft_ms"));
        // ProviderKey telemetry tag wire-compat (#302 M17 /
        // AISIX-Cloud#436). Pre-attribution DP images would emit
        // empty / false defaults, which must NOT appear on the wire.
        assert!(!json.contains("provider_kind"));
        assert!(!json.contains("provider_featured"));
        assert!(!json.contains("branded_provider"));
        assert!(!json.contains("pk_label"));
        assert!(!json.contains("byo_label"));
        // Client attribution (#492): absent when the proxy couldn't
        // resolve a peer / the client sent no User-Agent.
        assert!(!json.contains("client_source_ip"));
        assert!(!json.contains("client_user_agent"));
        assert!(!json.contains("client_type"));
        assert!(!json.contains("request_headers"));
        // Requested alias (AISIX-Cloud#790): absent when the request
        // never carried a resolvable model name.
        assert!(!json.contains(r#""requested_model""#));
        // No tier reported by the upstream: no key, never a default.
        assert!(!json.contains("service_tier"));
        // Applied guardrails (#379): absent when no guardrail governed the
        // request (the dominant guardrail-free deployment). Empty must not
        // appear on the wire — cp-api treats absent as the empty set.
        assert!(!json.contains("applied_guardrails"));
    }

    #[test]
    fn applied_guardrails_serialise_when_set() {
        // #379: a request governed by guardrails carries the attached set
        // (kind + hook) so the dashboard can show which guardrails ran.
        let ev = UsageEvent {
            request_id: "req-guarded".into(),
            guardrail_blocked: true,
            applied_guardrails: vec![
                AppliedGuardrail {
                    kind: "keyword".into(),
                    hook: "input".into(),
                },
                AppliedGuardrail {
                    kind: "aliyun_text_moderation".into(),
                    hook: "both".into(),
                },
            ],
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains(r#""applied_guardrails""#));
        assert!(json.contains(r#""kind":"keyword""#));
        assert!(json.contains(r#""hook":"input""#));
        assert!(json.contains(r#""kind":"aliyun_text_moderation""#));
        assert!(json.contains(r#""hook":"both""#));

        // Empty set stays off the wire entirely.
        let empty = serde_json::to_string(&UsageEvent::default()).unwrap();
        assert!(!empty.contains("applied_guardrails"));
    }

    /// AISIX-Cloud#1330: the enforced-hit array reaches the wire under the
    /// key the control plane binds, carries names and counts only, and is
    /// omitted entirely when nothing enforced — so an empty array on a
    /// stored row can only mean "no guardrail acted", never "the DP did
    /// not report".
    #[test]
    fn guardrail_enforced_hits_serialise_when_set_and_are_absent_when_empty() {
        let ev = UsageEvent {
            request_id: "req-enforced".into(),
            guardrail_enforced_hits: vec![
                GuardrailEnforcedHit {
                    guardrail_name: "eda-mask".into(),
                    hook: "output".into(),
                    action: "masked".into(),
                    counts: [("eda_version".to_owned(), 3u32)].into_iter().collect(),
                    duration_us: 87,
                    ..Default::default()
                },
                GuardrailEnforcedHit {
                    guardrail_name: "deny-secrets".into(),
                    hook: "input".into(),
                    action: "blocked".into(),
                    ..Default::default()
                },
                // AISIX-Cloud#1365: a fail-closed refusal is its own
                // action so the naive read of `action = "blocked"` — "this
                // content violated policy" — stays true.
                GuardrailEnforcedHit {
                    guardrail_name: "lakera-prod".into(),
                    hook: "input".into(),
                    action: "blocked_unavailable".into(),
                    error_type: "lakera_timeout".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains(r#""guardrail_enforced_hits""#));
        assert!(json.contains(r#""guardrail_name":"eda-mask""#));
        assert!(json.contains(r#""action":"masked""#));
        assert!(json.contains(r#""eda_version":3"#));
        assert!(json.contains(r#""duration_us":87"#));
        assert!(json.contains(r#""action":"blocked""#));
        assert!(json.contains(r#""action":"blocked_unavailable""#));
        assert!(json.contains(r#""error_type":"lakera_timeout""#));
        // Only the fail-closed entry carries a cause: an ordinary policy
        // block must not acquire one, or the two collapse again.
        assert_eq!(json.matches(r#""error_type""#).count(), 1);
        // A block reports no counts. The fixture leaves its duration at
        // zero so both stay off the wire here; a production block does
        // carry `duration_us` — the member's own evaluation time.
        assert_eq!(json.matches(r#""counts""#).count(), 1);
        assert_eq!(json.matches(r#""duration_us""#).count(), 1);

        let empty = serde_json::to_string(&UsageEvent::default()).unwrap();
        assert!(!empty.contains("guardrail_enforced_hits"));
    }

    /// AISIX-Cloud#1467: the similarity summary reaches the wire under the
    /// key the control plane binds, carries an example INDEX and never the
    /// texts, and is omitted when nothing scored.
    #[test]
    fn guardrail_scores_serialise_when_set_and_are_absent_when_empty() {
        let ev = UsageEvent {
            request_id: "req-scored".into(),
            guardrail_scores: vec![
                GuardrailScore {
                    guardrail_name: "topic-guard".into(),
                    hook: "input".into(),
                    direction: "deny".into(),
                    score: 0.812,
                    threshold: 0.75,
                    matched: true,
                    top_example_index: 2,
                    embedding_model: "text-embedding-3-small".into(),
                },
                GuardrailScore {
                    guardrail_name: "topic-guard".into(),
                    hook: "input".into(),
                    direction: "allow".into(),
                    score: 0.41,
                    threshold: 0.6,
                    matched: false,
                    top_example_index: 0,
                    embedding_model: "text-embedding-3-small".into(),
                },
            ],
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains(r#""guardrail_scores""#));
        assert!(json.contains(r#""guardrail_name":"topic-guard""#));
        assert!(json.contains(r#""direction":"deny""#));
        assert!(json.contains(r#""direction":"allow""#));
        assert!(json.contains(r#""embedding_model":"text-embedding-3-small""#));
        assert!(json.contains(r#""top_example_index":2"#));
        // The float reaches the wire as the operator would read it, not as
        // an f64 widening of an f32 ("0.8119999766349792").
        assert!(json.contains(r#""score":0.812"#), "{json}");
        assert!(json.contains(r#""threshold":0.75"#), "{json}");
        // `matched` is `score >= threshold` in BOTH directions — the allow
        // entry below its threshold is the one that refused, and it reads
        // `false`.
        assert!(json.contains(r#""matched":true"#));
        assert!(json.contains(r#""matched":false"#));

        // A score is emitted on a request nothing acted on, so it must be
        // structurally impossible for it to carry content (#153).
        let ev_json: serde_json::Value = serde_json::from_str(&json).unwrap();
        let keys: Vec<&str> = ev_json["guardrail_scores"][0]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            vec![
                "guardrail_name",
                "hook",
                "direction",
                "score",
                "threshold",
                "matched",
                "top_example_index",
                "embedding_model",
            ],
            "the entry has no field that could hold a text",
        );

        let empty = serde_json::to_string(&UsageEvent::default()).unwrap();
        assert!(!empty.contains("guardrail_scores"));
    }

    #[test]
    fn client_attribution_fields_serialise_when_set() {
        let ev = UsageEvent {
            request_id: "req-client".into(),
            client_source_ip: "203.0.113.7".into(),
            client_user_agent: "codex-cli/1.2".into(),
            client_type: "codex".into(),
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains(r#""client_source_ip":"203.0.113.7""#));
        assert!(json.contains(r#""client_user_agent":"codex-cli/1.2""#));
        assert!(json.contains(r#""client_type":"codex""#));
    }

    /// Captured header values are exporter-only: the control plane's wire
    /// never carries either map, whatever the request recorded.
    #[test]
    fn header_maps_never_reach_the_control_plane_wire() {
        let ev = UsageEvent {
            request_id: "req-headers".into(),
            request_headers: [("x-sub-user".to_string(), "alice".to_string())].into(),
            upstream_response_headers: [("x-upstream-id".to_string(), "u-1".to_string())].into(),
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(!json.contains("request_headers"), "{json}");
        assert!(!json.contains("upstream_response_headers"), "{json}");
        assert!(!json.contains("alice"), "{json}");
    }

    #[test]
    fn telemetry_tag_fields_serialise_when_set() {
        // Catalog PK with operator-defined pk_label. Mirrors the
        // shape cp-api projects via mustMarshalProviderKeyKV (kind +
        // featured + branded_provider + pk_label, byo_label empty).
        let ev = UsageEvent {
            request_id: "req-tags-catalog".into(),
            provider_kind: "catalog".into(),
            provider_featured: true,
            branded_provider: "openai".into(),
            pk_label: "production".into(),
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains("\"provider_kind\":\"catalog\""));
        assert!(json.contains("\"provider_featured\":true"));
        assert!(json.contains("\"branded_provider\":\"openai\""));
        assert!(json.contains("\"pk_label\":\"production\""));
        // byo_label stays out — catalog PK doesn't use it.
        assert!(!json.contains("byo_label"));
    }

    #[test]
    fn telemetry_tag_fields_byo_variant_serialises() {
        // BYO PK with operator-defined byo_label. Per cp-api's
        // mustMarshalProviderKeyKV the catalog/BYO branches are
        // mutually exclusive — pk_label stays empty here.
        let ev = UsageEvent {
            request_id: "req-tags-byo".into(),
            provider_kind: "byo".into(),
            provider_featured: false,
            byo_label: "internal-vllm".into(),
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains("\"provider_kind\":\"byo\""));
        assert!(json.contains("\"byo_label\":\"internal-vllm\""));
        // featured=false skipped, branded_provider+pk_label stay empty.
        assert!(!json.contains("provider_featured"));
        assert!(!json.contains("branded_provider"));
        assert!(!json.contains("pk_label"));
    }

    #[test]
    fn cache_creation_ttl_split_rides_the_wire_only_when_reported() {
        let split = UsageEvent {
            cache_creation_tokens: 300,
            cache_creation_ttl: aisix_gateway::CacheCreationTtl {
                cache_creation_5m_tokens: Some(0),
                cache_creation_1h_tokens: Some(300),
                ..aisix_gateway::CacheCreationTtl::NONE
            },
            ..Default::default()
        };
        let json: serde_json::Value = serde_json::to_value(&split).unwrap();
        assert_eq!(json["cache_creation_tokens"], 300);
        assert_eq!(json["cache_creation_5m_tokens"], 0);
        assert_eq!(json["cache_creation_1h_tokens"], 300);

        let total_only = UsageEvent {
            cache_creation_tokens: 300,
            ..Default::default()
        };
        let json: serde_json::Value = serde_json::to_value(&total_only).unwrap();
        assert!(json.get("cache_creation_5m_tokens").is_none(), "{json}");
        assert!(json.get("cache_creation_1h_tokens").is_none(), "{json}");
    }

    #[test]
    fn cache_and_reasoning_fields_serialise_when_set() {
        let ev = UsageEvent {
            request_id: "req-2".into(),
            prompt_tokens: 1000,
            completion_tokens: 200,
            cached_prompt_tokens: 500,
            reasoning_tokens: 50,
            cache_creation_tokens: 100,
            cache_read_tokens: 80,
            provider_request_id: "chatcmpl-abc".into(),
            provider_model_version: "gpt-4o-2024-08-06".into(),
            finish_reason: "stop".into(),
            upstream_ttft_ms: 123,
            ..Default::default()
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(json.contains(r#""cached_prompt_tokens":500"#));
        assert!(json.contains(r#""reasoning_tokens":50"#));
        assert!(json.contains(r#""cache_creation_tokens":100"#));
        assert!(json.contains(r#""cache_read_tokens":80"#));
        assert!(json.contains(r#""provider_request_id":"chatcmpl-abc""#));
        assert!(json.contains(r#""provider_model_version":"gpt-4o-2024-08-06""#));
        assert!(json.contains(r#""finish_reason":"stop""#));
        assert!(json.contains(r#""upstream_ttft_ms":123"#));
    }

    #[test]
    fn per_attempt_fields_serialise_only_when_present() {
        // A failed fallback attempt: zero tokens, error info, target name.
        let failed = UsageEvent {
            request_id: "req-routing".into(),
            attempt_index: 0,
            attempt_kind: "initial".into(),
            attempt_model: "primary".into(),
            status_code: 502,
            error_class: "upstream_status".into(),
            error_message: "upstream returned 502".into(),
            upstream_latency_ms: 2000,
            ..Default::default()
        };
        let json = serde_json::to_string(&failed).unwrap();
        assert!(json.contains(r#""attempt_index":0"#));
        assert!(json.contains(r#""attempt_kind":"initial""#));
        assert!(json.contains(r#""attempt_model":"primary""#));
        assert!(json.contains(r#""error_class":"upstream_status""#));
        assert!(json.contains(r#""error_message":"upstream returned 502""#));

        // A winning fallback attempt of the same request shares request_id.
        let won = UsageEvent {
            request_id: "req-routing".into(),
            attempt_index: 1,
            is_final_attempt: true,
            attempt_kind: "fallback".into(),
            attempt_model: "secondary".into(),
            status_code: 200,
            ..Default::default()
        };
        let json = serde_json::to_string(&won).unwrap();
        assert!(json.contains(r#""is_final_attempt":true"#));
        assert!(json.contains(r#""attempt_kind":"fallback""#));
        assert!(json.contains(r#""attempt_model":"secondary""#));
        // No error fields on the winner.
        assert!(!json.contains("error_class"));
        assert!(!json.contains("error_message"));

        // A direct (non-routing) request omits the routing-only fields.
        let empty = serde_json::to_string(&UsageEvent::default()).unwrap();
        // `false` is written out: it states something about the row, where an
        // absent field means a gateway that predates it.
        assert!(empty.contains(r#""is_final_attempt":false"#));
        assert!(!empty.contains("attempt_kind"));
        assert!(!empty.contains("attempt_model"));
        assert!(!empty.contains("error_class"));
        assert!(!empty.contains("error_message"));
    }

    fn sample_event(id: &str) -> UsageEvent {
        UsageEvent {
            request_id: id.into(),
            occurred_at: "2026-04-29T12:00:00Z".into(),
            status_code: 200,
            ..Default::default()
        }
    }
}
