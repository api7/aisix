//! `Model` entity — the routing target users reference from API requests.
//!
//! A Model has a user-chosen unique `display_name`, an open vendor
//! string `provider` (e.g. `"openai"`, `"xai"`), an upstream
//! `model_name` (e.g. `"gpt-4o"`), and a `provider_key_id` referencing
//! a [`ProviderKey`] entry that supplies the secret + optional
//! `api_base` override.
//!
//! Routing models — virtual routers that pick a target Model per request
//! — set `routing` instead of `provider`/`model_name`/`provider_key_id`.
//! See [`Model::is_routing`].
//!
//! etcd path: `{prefix}/models/{uuid}`. Secondary index on `display_name`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::embedding::EmbeddingConfig;
use super::ensemble::EnsembleConfig;
use super::rate_limit::RateLimit;
use super::routing::Routing;
use super::semantic::Semantic;
use crate::resource::Resource;

// `Provider` enum removed as part of #302 Phase A clean cut. Vendor
// identity is an open string on `ProviderKey.provider` /
// `Model.provider` — DP no longer enumerates vendors at compile time.
// Code paths that need vendor-aware dispatch (rerank, messages
// cross-provider routing) compare the string directly.

/// Upstream API protocol family used for provider dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Adapter {
    Openai,
    Anthropic,
    Bedrock,
    Vertex,
    AzureOpenai,
}

/// Handling of instructions after the opening messages when translating a request.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum MidConversationSystem {
    /// Keep system-level instructions at their position in the conversation.
    #[default]
    Preserve,
    /// Send each mid-conversation instruction as an annotated user message.
    AsUser,
}

impl MidConversationSystem {
    fn schema_default() -> Option<Self> {
        Some(Self::default())
    }
}

impl Adapter {
    /// Every variant, for the exhaustive sweeps that cannot express
    /// themselves as a `match` — the `upstream_protocol` metric label's
    /// agreement test walks this against the registered bridges. Kept
    /// next to [`Adapter::wire_protocol`] so a new variant, which the
    /// match below refuses to compile without, is added to both.
    pub const ALL: [Adapter; 5] = [
        Self::Openai,
        Self::Anthropic,
        Self::Bedrock,
        Self::Vertex,
        Self::AzureOpenai,
    ];

    /// The adapter's wire value — the serde representation, spelled out
    /// so it can be used where a `&'static str` is needed (Prometheus
    /// label values) without a serialization round-trip.
    pub fn wire_protocol(self) -> &'static str {
        match self {
            Self::Openai => "openai",
            Self::Anthropic => "anthropic",
            Self::Bedrock => "bedrock",
            Self::Vertex => "vertex",
            Self::AzureOpenai => "azure-openai",
        }
    }
}

/// Per-token price, used to rank routing targets by cost. Both values are
/// per 1,000 tokens and must be in the same currency as every other price
/// they are ranked against, including the pricing documents that the
/// environment's models refer to.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct ModelCost {
    /// Prompt token price per 1,000 tokens.
    #[schemars(range(min = 0.0))]
    pub input_per_1k: f64,
    /// Completion token price per 1,000 tokens.
    #[schemars(range(min = 0.0))]
    pub output_per_1k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct BackgroundModelCheck {
    /// Whether background health checks are enabled for this model.
    pub enabled: bool,
    /// Seconds between background health checks. Minimum: 5.
    #[schemars(range(min = 5))]
    pub interval_seconds: u64,
    /// Request timeout in seconds for each background health check. Minimum: 1.
    #[schemars(range(min = 1))]
    pub timeout_seconds: u64,
    /// Prompt sent to the model during each background health check.
    #[schemars(length(min = 1))]
    pub prompt: String,
    /// Maximum completion tokens requested during each background health check.
    #[schemars(range(min = 1))]
    pub max_tokens: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(inner(range(min = 100, max = 599)))]
    /// Upstream status codes to ignore when evaluating background check failures.
    pub ignore_statuses: Vec<u16>,
    /// Seconds after which the last completed background check is considered stale.
    #[schemars(range(min = 1))]
    pub stale_after_seconds: u64,
}

/// Request-path cooldown settings for a direct model after retryable upstream failures. Cooldown is opt-in: it runs only when `enabled` is `true`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq, Default)]
pub struct CooldownConfig {
    /// Whether cooldown is active for this model. Cooldown is off unless this is set to `true`, so a model that omits it stays in rotation regardless of upstream failures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Cooldown TTL in seconds when the upstream did not supply a `Retry-After` header or `honor_retry_after` is `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_seconds: Option<u64>,
    /// Upper bound on cooldown TTL when `Retry-After` is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub max_seconds: Option<u64>,
    /// Whether to use the upstream's `Retry-After` header as the cooldown TTL when it contains seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub honor_retry_after: Option<bool>,
    /// Status codes that trigger cooldown, covering authentication failures, rate limits, transient server errors, and provider overload (`529`). Caller-side validation errors such as `400`, `403`, and `422` are excluded. Default: `401`, `408`, `429`, `500`, `502`, `503`, `504`, `529`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(inner(range(min = 100, max = 599)))]
    pub trigger_statuses: Option<Vec<u16>>,
    /// Whether request-path timeouts trigger cooldown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_on_timeout: Option<bool>,
    /// Whether transport, decode, or stream-abort errors trigger cooldown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_on_transport: Option<bool>,
}

/// Default cooldown trigger statuses applied when the operator does
/// not override `trigger_statuses` on a direct model.
pub const DEFAULT_COOLDOWN_TRIGGER_STATUSES: &[u16] = &[401, 408, 429, 500, 502, 503, 504, 529];

const DEFAULT_COOLDOWN_SECONDS: u64 = 30;
const DEFAULT_COOLDOWN_MAX_SECONDS: u64 = 600;

impl CooldownConfig {
    /// Cooldown is opt-in, so an absent `enabled` reads as `false` — the
    /// same answer a model with no `cooldown` block at all gets. Taking a
    /// direct model out of rotation is a user-visible availability
    /// decision, and the gateway does not make it for an operator who
    /// never asked (AISIX-Cloud#1499).
    pub fn is_enabled(&self) -> bool {
        self.enabled == Some(true)
    }

    pub fn default_seconds_or_default(&self) -> u64 {
        self.default_seconds.unwrap_or(DEFAULT_COOLDOWN_SECONDS)
    }

    pub fn max_seconds_or_default(&self) -> u64 {
        self.max_seconds.unwrap_or(DEFAULT_COOLDOWN_MAX_SECONDS)
    }

    pub fn honor_retry_after_or_default(&self) -> bool {
        self.honor_retry_after.unwrap_or(true)
    }

    /// Effective trigger-status list — operator override OR built-in
    /// default. Returned as `Cow` so callers can avoid copies on the
    /// default path.
    pub fn effective_trigger_statuses(&self) -> std::borrow::Cow<'_, [u16]> {
        match &self.trigger_statuses {
            Some(list) => std::borrow::Cow::Borrowed(list.as_slice()),
            None => std::borrow::Cow::Borrowed(DEFAULT_COOLDOWN_TRIGGER_STATUSES),
        }
    }

    pub fn trigger_on_timeout_or_default(&self) -> bool {
        self.trigger_on_timeout.unwrap_or(true)
    }

    pub fn trigger_on_transport_or_default(&self) -> bool {
        self.trigger_on_transport.unwrap_or(true)
    }
}

/// Cache lifetime for gateway-injected prompt-cache breakpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub enum CacheTtl {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

impl CacheTtl {
    /// The value emitted on the upstream `cache_control.ttl` field.
    pub fn as_wire_str(self) -> &'static str {
        match self {
            CacheTtl::FiveMinutes => "5m",
            CacheTtl::OneHour => "1h",
        }
    }
}

/// Automatic prompt-cache breakpoint injection for a Claude model — on the
/// Anthropic API, on Amazon Bedrock, or on Vertex AI. When enabled, the gateway adds cache-control
/// markers to chat completions and responses requests that carry none of
/// their own, so callers get provider-side prompt-cache discounts without
/// changing their requests. Requests that already set their own
/// cache-control markers are forwarded unchanged. Other models ignore it.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AutoPromptCaching {
    /// Whether automatic prompt-cache injection is active for this model.
    pub enabled: bool,
    /// Cache lifetime for injected breakpoints: `5m` (default when omitted) or `1h`. A `1h` cache write costs 2x the base input rate versus 1.25x for `5m`, so it pays off only when the cached prefix is reused across a longer session. Some Claude models on Amazon Bedrock accept only the 5-minute cache, and Bedrock rejects a request to such a model that asks for `1h`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl: Option<CacheTtl>,
}

impl AutoPromptCaching {
    /// Effective TTL — operator override or the built-in 5-minute default.
    pub fn ttl_or_default(&self) -> CacheTtl {
        self.ttl.unwrap_or(CacheTtl::FiveMinutes)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Model {
    /// Operator-facing unique label. Surfaces on `/v1/models`,
    /// `req.model` on chat completions, `ApiKey.allowed_models`, and
    /// the dashboard model list. `Resource::name()` returns this.
    #[schemars(length(min = 1))]
    pub display_name: String,

    /// Tags on this model, including direct, routing, ensemble, semantic and embedding models. Wildcard requests use the matched model entry’s tags.
    #[serde(
        default,
        deserialize_with = "crate::models::tags::null_as_empty",
        skip_serializing_if = "crate::models::Tags::is_empty"
    )]
    #[schemars(schema_with = "crate::models::tags::tags_schema")]
    pub tags: crate::models::Tags,

    /// Upstream vendor identity used for dispatch, compatibility checks, telemetry, and access logs. Routing and ensemble models leave this field unset.
    //
    // `provider` is the open vendor identity (models.dev catalog id —
    // e.g. `openai`, `xai`, `wafer.ai`). The pattern accepts the dot
    // character because at least one real models.dev id (`wafer.ai`)
    // contains it; rejecting `.` would re-create the #417 bug class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(regex(pattern = "^[a-z0-9][a-z0-9._-]*$"), length(min = 1, max = 64))]
    pub provider: Option<String>,

    /// Upstream model identifier sent in provider requests. Routing and ensemble models leave this field unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub model_name: Option<String>,

    /// Provider key resource ID used to authenticate upstream requests. Routing and ensemble models leave this field unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub provider_key_id: Option<String>,

    /// End-to-end timeout in milliseconds for non-streaming upstream calls. Absent falls back to the group's `timeout`, then to the deployment-wide `upstream.timeout_ms` default. `0` disables the non-streaming timeout for this model. This timeout does not include the time spent on a Headroom compression call, which is bounded by the Headroom guardrail's own `timeout_ms`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<u64>,

    /// Maximum gap in milliseconds between upstream streaming chunks. `0` or absent falls back to the group's `stream_timeout`, then to the model's (or group's) `timeout`, then to the deployment-wide `upstream.stream_timeout_ms` / `timeout_ms` defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_timeout: Option<u64>,

    /// Retry attempts against this model after a retryable upstream failure, before the request gives up (or, inside a model group, fails over to the next target). Absent falls back to the group's `routing.retries`, then to the deployment-wide `upstream.retries` default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retries: Option<u32>,

    /// Request, token, and concurrency limits for this model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_limit: Option<RateLimit>,

    /// Client IP allowlist in CIDR notation. Empty or absent allows all clients.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(inner(length(min = 1)))]
    pub allowed_cidrs: Option<Vec<String>>,

    /// Virtual routing configuration. When set, the gateway selects a target
    /// from `routing.targets` and uses that target model's `provider`,
    /// `model_name`, and `provider_key_id` fields for upstream dispatch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<Routing>,

    /// Ensemble configuration for panel calls and judge synthesis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble: Option<EnsembleConfig>,

    /// Semantic-routing configuration. With `classifier`, a hosted decision
    /// model uses each route's `description` to pick a route. When `classifier`
    /// is omitted, the gateway compares the request embedding with route
    /// `examples` and picks the best match that meets its similarity threshold.
    /// The router can fall back to its default target when the selected route's
    /// target is unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic: Option<Semantic>,

    /// Embedding-modality metadata. Present on direct Models that serve an
    /// OpenAI-compatible `/v1/embeddings` endpoint (and can be referenced
    /// by a semantic router's `embedding_model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingConfig>,

    /// Per-token price used to rank this model as a `least_cost` routing target.
    /// It applies when `pricing_key` is omitted or matches no pricing document.
    /// A target with no price from either source ranks last in its priority tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<ModelCost>,

    /// Name of a shared `pricing` document to take the per-token cost from, instead of setting `cost` on this model. The environment's own pricing documents are searched first and the shared catalog second; when the key matches neither, `cost` applies. Editing the pricing document repricies every model naming it, with no change to the models themselves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1, max = 255))]
    pub pricing_key: Option<String>,

    /// Direct-model-only background health-check configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_model_check: Option<BackgroundModelCheck>,

    /// Direct-model-only request-path cooldown configuration. Cooldown is opt-in: omit this field, or leave `enabled` unset, and the model is never taken out of rotation by request-path failures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown: Option<CooldownConfig>,

    /// Automatic prompt-cache breakpoint injection for Claude models on the Anthropic API, Amazon Bedrock and Vertex AI. Omit to leave injection off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_prompt_caching: Option<AutoPromptCaching>,

    /// How to send mid-conversation system and developer instructions when translating a request to OpenAI-compatible Chat Completions, or to the Anthropic Messages API of Anthropic, Amazon Bedrock (InvokeModel) or Vertex AI. `preserve` keeps each instruction at its position in the conversation (an instruction between tool results follows the whole run of results) — on the Anthropic Messages API where that API accepts one (after a user turn, before an assistant turn or at the end), sending it as an annotated user message elsewhere; `as_user` sends it as an annotated user message. Amazon Bedrock Converse and other Anthropic-compatible endpoints always receive them as annotated user messages. The selected direct model supplies this setting, including when reached through a routing, semantic, or ensemble model or a wildcard alias. Use `as_user` for models that reject system instructions after the start of the conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(default = "MidConversationSystem::schema_default")]
    pub mid_conversation_system: Option<MidConversationSystem>,

    /// Direct-model-only mapping from a client-requested reasoning effort to the value sent upstream. After resolving the final target the gateway looks the requested effort up once — the exact entry first, then the `*` entry — and never looks the result up again. A requested value that matches neither is sent unchanged.
    ///
    /// Three entries are reserved. The empty-string key matches a request that sets no effort at all, meaning the effort field is absent, `null`, or empty, and its value is added to the outbound request. The `*` key matches any other present value that has no entry of its own, and never matches a request that sets no effort. A `null` value removes the effort field from the outbound request so the provider's own default applies; mapping `*` to `null` therefore strips the effort from every request whose value has no entry of its own. The empty-string key may not be mapped to `null`, because a request that sets no effort has nothing to remove, and no entry may be mapped to an empty value.
    ///
    /// On the Anthropic messages and token-counting endpoints only `output_config.effort` is read and rewritten. A `thinking` block is not an effort setting for this mapping, so a request that carries `thinking` but no `output_config.effort` sets no effort and the empty-string entry applies to it. When such a request is dispatched to a provider that does not accept the Anthropic protocol, the upstream reasoning effort is derived from the mapped `output_config.effort` when one is present and from `thinking` otherwise, except that an entry that removed the effort sends no effort at all. A request that sets `thinking.type: disabled` is never given an effort by this mapping: on the Anthropic protocol no entry writes a tier to it, though an entry that removes the effort still removes it, and on any other protocol it always sends the `none` effort.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort_mapping: Option<BTreeMap<String, Option<String>>>,

    /// Non-schema runtime id. Not part of the JSON payload — filled in by
    /// the snapshot loader from the etcd key path. Kept here so `Resource`
    /// can return a `&str` id.
    #[serde(skip)]
    pub(crate) runtime_id: String,
}

/// What a model's `effort_mapping` does to one request's reasoning effort,
/// as resolved by [`Model::mapped_effort`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortAction<'a> {
    /// No entry applies: the request's effort field goes upstream exactly
    /// as it arrived, whether it was set or not.
    Keep,
    /// Send this effort upstream, adding the field when the request set
    /// none.
    Set(&'a str),
    /// Drop the effort field from the outbound request so the provider's
    /// own default applies.
    Remove,
}

/// What a model's `effort_mapping` did to one request, carried alongside
/// the rewritten request so a translation to another wire protocol can
/// tell a request whose effort an entry deliberately removed from one
/// that simply never stated an effort of its own.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MappedEffort {
    /// The outbound request states whatever effort it carries, be that
    /// the caller's own, one an entry wrote in, or none at all.
    #[default]
    AsWritten,
    /// An entry removed the effort field: the outbound request states no
    /// effort on purpose, and nothing may put one back.
    Removed,
}

impl Model {
    /// Whether this Model is a virtual router (proxy walks `routing.targets`
    /// instead of dispatching its own upstream config).
    pub fn is_routing(&self) -> bool {
        self.routing.is_some()
    }

    /// Whether this Model is an ensemble (fans out to a panel + judge
    /// instead of dispatching a single upstream).
    pub fn is_ensemble(&self) -> bool {
        self.ensemble.is_some()
    }

    /// Whether this Model is a semantic router (picks a target by the
    /// meaning of the request instead of dispatching its own upstream).
    pub fn is_semantic(&self) -> bool {
        self.semantic.is_some()
    }

    /// Whether this Model is an embedding-modality model (a direct model
    /// that also carries embedding metadata).
    pub fn is_embedding(&self) -> bool {
        self.embedding.is_some()
    }

    /// Convenience: borrow the upstream model id if this Model is a
    /// direct (non-routing) entry.
    pub fn upstream_model(&self) -> Option<&str> {
        self.model_name.as_deref()
    }

    /// Strip the per-kind DEAD knobs from a loaded document, returning
    /// the stripped field names for the loader's partially-compatible
    /// report. The strict write path rejects these shapes outright
    /// ([`model_one_of_strict`]); rows stored before that keep loading —
    /// minus the field, so no code path can half-honor a knob the shape
    /// never resolved.
    pub fn strip_kind_inapplicable(&mut self) -> Vec<&'static str> {
        let mut stripped = Vec::new();
        if self.is_embedding() {
            if self.effort_mapping.take().is_some() {
                stripped.push("effort_mapping");
            }
            if self.mid_conversation_system.take().is_some() {
                stripped.push("mid_conversation_system");
            }
        }
        if !(self.is_routing() || self.is_ensemble() || self.is_semantic()) {
            return stripped;
        }
        if self.auto_prompt_caching.take().is_some() {
            stripped.push("auto_prompt_caching");
        }
        if self.cost.take().is_some() {
            stripped.push("cost");
        }
        if self.effort_mapping.take().is_some() {
            stripped.push("effort_mapping");
        }
        if self.mid_conversation_system.take().is_some() {
            stripped.push("mid_conversation_system");
        }
        if self.pricing_key.take().is_some() {
            stripped.push("pricing_key");
        }
        if (self.is_routing() || self.is_ensemble()) && self.retries.take().is_some() {
            stripped.push("retries");
        }
        // Pushed in lexicographic order so a pure-strip row's field list
        // is already sorted (the loader's merge path re-sorts a combined
        // unknown+inapplicable list, but a strip-only row bypasses that).
        if self.is_ensemble() {
            if self.stream_timeout.take().is_some() {
                stripped.push("stream_timeout");
            }
            if self.timeout.take().is_some() {
                stripped.push("timeout");
            }
        }
        stripped
    }

    /// Resolve one request's reasoning effort against `effort_mapping`.
    ///
    /// `requested` is `None` when the request sets no effort — its carrier
    /// field is absent, `null`, or an empty string — and `Some` for a
    /// present, non-empty value. The two are distinct lookups: `""` is the
    /// only key that matches the former, and `"*"` only ever matches the
    /// latter.
    ///
    /// A present value resolves by exact key first and `"*"` second. The
    /// result is never looked up again, so a map such as
    /// `low -> high, high -> max` rewrites `low` to `high`, never `max`.
    pub fn mapped_effort(&self, requested: Option<&str>) -> EffortAction<'_> {
        let Some(mapping) = self.effort_mapping.as_ref() else {
            return EffortAction::Keep;
        };
        let rule = match requested {
            None => mapping.get(""),
            Some(effort) => mapping.get(effort).or_else(|| mapping.get("*")),
        };
        match rule {
            None => EffortAction::Keep,
            Some(None) => EffortAction::Remove,
            Some(Some(mapped)) => EffortAction::Set(mapped),
        }
    }

    /// This resource's own non-streaming deadline, as one level of the
    /// model → group → `upstream.timeout_ms` resolution performed by the
    /// proxy's `effective_timeouts`. Tri-state: `None` defers to the next
    /// level, `Some(None)` is an explicit `0` ("no deadline, stop
    /// resolving"), `Some(Some(d))` is a configured deadline.
    pub fn request_timeout_level(&self) -> Option<Option<std::time::Duration>> {
        self.timeout
            .map(|ms| (ms > 0).then(|| std::time::Duration::from_millis(ms)))
    }

    /// This resource's own streaming per-chunk deadline, as one level of
    /// the model → group → `upstream.stream_timeout_ms` → resolved
    /// `timeout` chain. Unlike [`Model::request_timeout_level`], `0` and
    /// absent both defer — `stream_timeout` has always used `0` as "fall
    /// back", not "disable".
    pub fn stream_read_timeout(&self) -> Option<std::time::Duration> {
        self.stream_timeout
            .filter(|&ms| ms > 0)
            .map(std::time::Duration::from_millis)
    }

    /// Whether a client at `source_ip` may access this model (#557).
    ///
    /// Returns `true` when no `allowed_cidrs` restriction is configured (the
    /// common case). When a restriction is set, returns `true` only if
    /// `source_ip` parses as an IP address contained in at least one range.
    /// Malformed CIDR entries are skipped; an empty or unparseable `source_ip`
    /// against a configured restriction returns `false` (fail closed) so an
    /// unattributable request can never slip past an allowlist.
    pub fn ip_allowed(&self, source_ip: &str) -> bool {
        let ranges = match self.allowed_cidrs.as_deref() {
            Some(r) if !r.is_empty() => r,
            _ => return true,
        };
        let ip: std::net::IpAddr = match source_ip.parse() {
            Ok(ip) => ip,
            Err(_) => return false,
        };
        ranges
            .iter()
            .filter_map(|range| parse_ip_range(range))
            .any(|net| net.contains(&ip))
    }
}

/// An entry of an address allow-list: a CIDR, or one address on its own.
pub fn parse_ip_range(range: &str) -> Option<ipnet::IpNet> {
    range
        .parse()
        .or_else(|_| range.parse::<std::net::IpAddr>().map(ipnet::IpNet::from))
        .ok()
}

/// The one cross-field invariant the runtime schema enforces that
/// `schemars` cannot derive from the flat struct: a Model ships EXACTLY
/// one dispatch shape — a `routing` block, an `ensemble` block, a
/// `semantic` block, or the three direct upstream fields
/// (`provider`/`model_name`/`provider_key_id`) together. The `embedding`
/// block is modality metadata on the direct shape, so it is permitted only
/// alongside the direct triple, never on a virtual router.
/// [`crate::models::schema::model_root_schema`] injects this as a top-level
/// `oneOf` into the generated schema, so the published schema and the
/// runtime validator share this single definition.
pub fn model_one_of() -> Value {
    model_one_of_variant(false)
}

/// The write-path variant of [`model_one_of`]: additionally forbids the
/// per-kind DEAD knobs — fields the runtime never reads on that shape,
/// which the lenient read path keeps tolerating (loaded rows strip them
/// with a partially-compatible warning instead of dropping the row; see
/// [`Model::strip_kind_inapplicable`]). Kind policy (project decision):
/// generic call knobs (`timeout`/`stream_timeout`/`retries`) resolve
/// member → group → deployment default wherever a group slot exists;
/// model-specific knobs are direct-only.
pub fn model_one_of_strict() -> Value {
    model_one_of_variant(true)
}

fn model_one_of_variant(strict: bool) -> Value {
    let extend = |base: &mut Value, extra: &[&str]| {
        let list = base["not"]["anyOf"].as_array_mut().expect("anyOf array");
        for field in extra {
            list.push(json!({ "required": [field] }));
        }
    };
    let mut variants = model_one_of_base();
    if strict {
        let arr = variants.as_array_mut().expect("oneOf array");
        // routing: the group slot for timeouts is the top-level pair
        // (api7/aisix#844); retries' group slot is `routing.retries`, so a
        // top-level value is dead — as are the model-specific knobs.
        extend(
            &mut arr[0],
            &[
                "retries",
                "auto_prompt_caching",
                "cost",
                "pricing_key",
                "effort_mapping",
                "mid_conversation_system",
            ],
        );
        // The direct-shaped branch also carries embedding models.
        let embedding_exclusions = arr[1]["not"]["anyOf"]
            .as_array_mut()
            .expect("direct not.anyOf array");
        for field in ["effort_mapping", "mid_conversation_system"] {
            embedding_exclusions.push(json!({ "required": ["embedding", field] }));
        }
        // ensemble: sub-calls resolve member-level knobs only; the
        // parent-level deadline is `ensemble.timeout_ms`.
        extend(
            &mut arr[2],
            &[
                "timeout",
                "stream_timeout",
                "retries",
                "auto_prompt_caching",
                "cost",
                "pricing_key",
                "effort_mapping",
                "mid_conversation_system",
            ],
        );
        // semantic: top-level timeout/stream_timeout/retries ARE the group
        // slots (no routing block to carry them); the model-specific knobs
        // stay direct-only.
        extend(
            &mut arr[3],
            &[
                "auto_prompt_caching",
                "cost",
                "pricing_key",
                "effort_mapping",
                "mid_conversation_system",
            ],
        );
    }
    variants
}

fn model_one_of_base() -> Value {
    json!([
        {
            "required": ["routing"],
            "not": { "anyOf": [
                { "required": ["provider"] },
                { "required": ["model_name"] },
                { "required": ["provider_key_id"] },
                { "required": ["background_model_check"] },
                { "required": ["cooldown"] },
                { "required": ["ensemble"] },
                { "required": ["semantic"] },
                { "required": ["embedding"] }
            ]}
        },
        {
            "required": ["provider", "model_name", "provider_key_id"],
            "not": { "anyOf": [
                { "required": ["routing"] },
                { "required": ["ensemble"] },
                { "required": ["semantic"] }
            ]}
        },
        {
            "required": ["ensemble"],
            "not": { "anyOf": [
                { "required": ["provider"] },
                { "required": ["model_name"] },
                { "required": ["provider_key_id"] },
                { "required": ["routing"] },
                { "required": ["background_model_check"] },
                { "required": ["cooldown"] },
                { "required": ["semantic"] },
                { "required": ["embedding"] }
            ]}
        },
        {
            "required": ["semantic"],
            "not": { "anyOf": [
                { "required": ["provider"] },
                { "required": ["model_name"] },
                { "required": ["provider_key_id"] },
                { "required": ["routing"] },
                { "required": ["ensemble"] },
                { "required": ["background_model_check"] },
                { "required": ["cooldown"] },
                { "required": ["embedding"] }
            ]}
        }
    ])
}

impl Resource for Model {
    fn id(&self) -> &str {
        &self.runtime_id
    }

    fn name(&self) -> &str {
        &self.display_name
    }

    fn kind() -> &'static str {
        "models"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_json() -> &'static str {
        r#"{
          "display_name": "my-gpt4",
          "provider": "openai",
          "model_name": "gpt-4o",
          "provider_key_id": "11111111-1111-1111-1111-111111111111",
          "timeout": 30000,
          "rate_limit": {"rpm": 100, "tpm": 100000}
        }"#
    }

    #[test]
    fn deserialises_spec_sample() {
        let m: Model = serde_json::from_str(sample_json()).unwrap();
        assert_eq!(m.display_name, "my-gpt4");
        assert_eq!(m.provider.as_deref(), Some("openai"));
        assert_eq!(m.model_name.as_deref(), Some("gpt-4o"));
        assert_eq!(
            m.provider_key_id.as_deref(),
            Some("11111111-1111-1111-1111-111111111111")
        );
        assert_eq!(m.timeout, Some(30_000));
        assert_eq!(m.rate_limit.as_ref().unwrap().rpm, Some(100));
    }

    #[test]
    fn deserialises_stream_timeout_and_helpers_fold_zero() {
        let m: Model = serde_json::from_str(
            r#"{
              "display_name": "my-gpt4",
              "provider": "openai",
              "model_name": "gpt-4o",
              "provider_key_id": "pk-1",
              "timeout": 30000,
              "stream_timeout": 2500
            }"#,
        )
        .unwrap();
        assert_eq!(m.stream_timeout, Some(2_500));
        assert_eq!(
            m.request_timeout_level(),
            Some(Some(std::time::Duration::from_millis(30_000)))
        );
        assert_eq!(
            m.stream_read_timeout(),
            Some(std::time::Duration::from_millis(2_500))
        );

        // Absent → defer to the next resolution level.
        let none: Model = serde_json::from_str(
            r#"{"display_name":"x","provider":"openai","model_name":"g","provider_key_id":"pk-1"}"#,
        )
        .unwrap();
        assert_eq!(none.request_timeout_level(), None);
        assert_eq!(none.stream_read_timeout(), None);

        // Explicit `timeout: 0` resolves to "no deadline" and stops the
        // chain; explicit `stream_timeout: 0` defers like absent.
        let zero: Model = serde_json::from_str(
            r#"{"display_name":"x","provider":"openai","model_name":"g","provider_key_id":"pk-1","timeout":0,"stream_timeout":0}"#,
        )
        .unwrap();
        assert_eq!(zero.request_timeout_level(), Some(None));
        assert_eq!(zero.stream_read_timeout(), None);
    }

    #[test]
    fn tolerates_unknown_top_level_fields_for_forward_compat() {
        // cp-api may ship new fields ahead of the DP rolling out; serde must
        // accept them. The write path still rejects them via `validate_model`
        // in models/schema.rs.
        let m: Model = serde_json::from_str(
            r#"{
              "display_name":"x","provider":"openai","model_name":"g",
              "provider_key_id":"pk-1",
              "foo": 1
            }"#,
        )
        .unwrap();
        assert_eq!(m.display_name, "x");
    }

    #[test]
    fn strip_kind_inapplicable_per_kind() {
        let load = |v: serde_json::Value| -> Model { serde_json::from_value(v).unwrap() };
        // Routing parent: model-specific knobs + top-level retries strip;
        // the group-level timeout pair stays (it IS the group slot).
        let mut group = load(serde_json::json!({
            "display_name": "g",
            "routing": {"targets": [{"model": "m"}]},
            "retries": 2,
            "timeout": 1000,
            "cost": {"input_per_1k": 0.0, "output_per_1k": 0.0},
            "auto_prompt_caching": {"enabled": true}
        }));
        let mut stripped = group.strip_kind_inapplicable();
        stripped.sort_unstable();
        assert_eq!(stripped, ["auto_prompt_caching", "cost", "retries"]);
        assert!(group.retries.is_none() && group.cost.is_none());
        assert_eq!(group.timeout, Some(1000));
        // Semantic parent: timeout/retries are the group slots and stay.
        let mut sem = load(serde_json::json!({
            "display_name": "s",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "r", "target": "t", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5}
            },
            "retries": 2,
            "timeout": 1000,
            "cost": {"input_per_1k": 0.0, "output_per_1k": 0.0}
        }));
        assert_eq!(sem.strip_kind_inapplicable(), ["cost"]);
        assert_eq!(sem.retries, Some(2));
        assert_eq!(sem.timeout, Some(1000));
        // Direct: nothing strips.
        let mut direct = load(serde_json::json!({
            "display_name": "m",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "pk-1",
            "retries": 2,
            "cost": {"input_per_1k": 0.0, "output_per_1k": 0.0}
        }));
        assert!(direct.strip_kind_inapplicable().is_empty());
        assert_eq!(direct.retries, Some(2));
        // Ensemble parent: the whole generic set strips (its own
        // deadline knob is `ensemble.timeout_ms`).
        let mut ens = load(serde_json::json!({
            "display_name": "e",
            "ensemble": {"panel": [{"model": "m"}], "judge": {"model": "j"}},
            "timeout": 1000,
            "stream_timeout": 500,
            "retries": 1,
            "cost": {"input_per_1k": 0.0, "output_per_1k": 0.0}
        }));
        // Asserted WITHOUT a pre-sort: the strip output is already
        // lexicographic (a pure-strip loader row keeps the fields
        // "sorted" per PartialCompatRow's contract).
        let ens_stripped = ens.strip_kind_inapplicable();
        assert_eq!(
            ens_stripped,
            ["cost", "retries", "stream_timeout", "timeout"]
        );
    }

    #[test]
    fn ip_allowed_matrix() {
        fn model_with(cidrs: Option<Vec<&str>>) -> Model {
            let mut m: Model = serde_json::from_str(sample_json()).unwrap();
            m.allowed_cidrs = cidrs.map(|c| c.into_iter().map(String::from).collect());
            m
        }

        // No restriction → everything allowed.
        let open = model_with(None);
        assert!(open.ip_allowed("203.0.113.7"));
        assert!(open.ip_allowed("")); // even an unresolved IP

        // Empty list behaves like no restriction.
        assert!(model_with(Some(vec![])).ip_allowed("203.0.113.7"));

        // IPv4 allowlist: in-range allowed, out-of-range denied.
        let v4 = model_with(Some(vec!["10.0.0.0/8", "192.168.1.0/24"]));
        assert!(v4.ip_allowed("10.1.2.3"));
        assert!(v4.ip_allowed("192.168.1.42"));
        assert!(!v4.ip_allowed("114.114.114.114"));
        assert!(!v4.ip_allowed("192.168.2.1"));

        // Fail closed: a restriction set but the client IP is empty/garbage.
        assert!(!v4.ip_allowed(""));
        assert!(!v4.ip_allowed("not-an-ip"));

        // IPv6 allowlist.
        let v6 = model_with(Some(vec!["2001:db8::/32"]));
        assert!(v6.ip_allowed("2001:db8::1"));
        assert!(!v6.ip_allowed("2001:db9::1"));

        // Malformed CIDR entries are skipped, valid ones still apply.
        let mixed = model_with(Some(vec!["garbage", "10.0.0.0/8"]));
        assert!(mixed.ip_allowed("10.0.0.1"));
        assert!(!mixed.ip_allowed("203.0.113.1"));
    }

    #[test]
    fn deserialises_allowed_cidrs() {
        let m: Model = serde_json::from_str(
            r#"{"display_name":"x","provider":"openai","model_name":"g","provider_key_id":"pk-1","allowed_cidrs":["10.0.0.0/8"]}"#,
        )
        .unwrap();
        assert_eq!(
            m.allowed_cidrs.as_deref(),
            Some(&["10.0.0.0/8".to_string()][..])
        );

        // Absent field → None → no restriction.
        let none: Model = serde_json::from_str(
            r#"{"display_name":"x","provider":"openai","model_name":"g","provider_key_id":"pk-1"}"#,
        )
        .unwrap();
        assert!(none.allowed_cidrs.is_none());
        assert!(none.ip_allowed("203.0.113.7"));
    }

    #[test]
    fn effort_mapping_is_a_single_exact_lookup() {
        let model: Model = serde_json::from_value(serde_json::json!({
            "display_name": "glm",
            "provider": "openai",
            "model_name": "glm-5.3",
            "provider_key_id": "pk-1",
            "effort_mapping": {
                "medium": "high",
                "high": "max"
            }
        }))
        .unwrap();

        assert_eq!(
            model.mapped_effort(Some("medium")),
            EffortAction::Set("high")
        );
        assert_eq!(model.mapped_effort(Some("high")), EffortAction::Set("max"));
        assert_eq!(model.mapped_effort(Some("low")), EffortAction::Keep);
        assert_eq!(model.mapped_effort(None), EffortAction::Keep);
    }

    #[test]
    fn effort_mapping_reserved_tokens_resolve_by_precedence() {
        let model: Model = serde_json::from_value(serde_json::json!({
            "display_name": "glm",
            "provider": "openai",
            "model_name": "glm-5.3",
            "provider_key_id": "pk-1",
            "effort_mapping": {
                "": "high",
                "*": "low",
                "medium": serde_json::Value::Null
            }
        }))
        .unwrap();

        // A request that sets no effort takes the `""` entry, never `*`.
        assert_eq!(model.mapped_effort(None), EffortAction::Set("high"));
        // An exact entry wins over `*`, removal included.
        assert_eq!(model.mapped_effort(Some("medium")), EffortAction::Remove);
        assert_eq!(model.mapped_effort(Some("xl")), EffortAction::Set("low"));

        let star_only: Model = serde_json::from_value(serde_json::json!({
            "display_name": "glm",
            "provider": "openai",
            "model_name": "glm-5.3",
            "provider_key_id": "pk-1",
            "effort_mapping": {"*": "low"}
        }))
        .unwrap();
        assert_eq!(star_only.mapped_effort(None), EffortAction::Keep);
    }

    #[test]
    fn routing_form_has_no_provider_or_provider_key_id() {
        let m: Model = serde_json::from_str(
            r#"{
              "display_name": "router-1",
              "routing": {
                "strategy": "round_robin",
                "targets": [{"model": "my-gpt4"}, {"model": "my-claude"}]
              }
            }"#,
        )
        .unwrap();
        assert!(m.is_routing());
        assert!(m.provider.is_none());
        assert!(m.model_name.is_none());
        assert!(m.provider_key_id.is_none());
    }

    #[test]
    fn ensemble_form_has_no_provider_and_reports_is_ensemble() {
        let m: Model = serde_json::from_str(
            r#"{
              "display_name": "council",
              "ensemble": {
                "panel": [{"model": "my-gpt4"}, {"model": "my-claude"}],
                "judge": {"model": "my-opus"}
              }
            }"#,
        )
        .unwrap();
        assert!(m.is_ensemble());
        assert!(!m.is_routing());
        assert!(m.provider.is_none());
        assert!(m.model_name.is_none());
        assert!(m.provider_key_id.is_none());
    }

    #[test]
    fn resource_trait_routes_through_display_name() {
        let mut m: Model = serde_json::from_str(sample_json()).unwrap();
        m.runtime_id = "uuid-1".into();
        assert_eq!(<Model as Resource>::kind(), "models");
        assert_eq!(m.id(), "uuid-1");
        assert_eq!(m.name(), "my-gpt4");
    }

    #[test]
    fn cooldown_config_defaults_via_helpers() {
        let cfg = CooldownConfig::default();
        // Cooldown itself is opt-in; the knobs inside it keep their
        // defaults, because those are parameters of a feature the
        // operator turned on.
        assert!(!cfg.is_enabled());
        assert_eq!(cfg.default_seconds_or_default(), 30);
        assert_eq!(cfg.max_seconds_or_default(), 600);
        assert!(cfg.honor_retry_after_or_default());
        assert_eq!(
            cfg.effective_trigger_statuses().as_ref(),
            DEFAULT_COOLDOWN_TRIGGER_STATUSES,
        );
        assert!(cfg.trigger_on_timeout_or_default());
        assert!(cfg.trigger_on_transport_or_default());
    }

    #[test]
    fn cooldown_default_trigger_statuses_match_advertised_set() {
        // Lock the documented default so a future change has to update
        // both the constant and the test, surfaced as one diff.
        assert_eq!(
            DEFAULT_COOLDOWN_TRIGGER_STATUSES,
            &[401, 408, 429, 500, 502, 503, 504, 529]
        );
    }

    #[test]
    fn cooldown_config_partial_override_keeps_other_defaults() {
        let cfg: CooldownConfig = serde_json::from_str(r#"{"default_seconds": 90}"#).unwrap();
        assert_eq!(cfg.default_seconds_or_default(), 90);
        // Other fields fall back to defaults.
        assert_eq!(cfg.max_seconds_or_default(), 600);
        assert!(cfg.honor_retry_after_or_default());
        // …but tuning a knob is not enabling the feature: a block that
        // never says `enabled: true` leaves cooldown off.
        assert!(!cfg.is_enabled());
    }

    #[test]
    fn cooldown_runs_only_when_the_operator_enables_it() {
        // AISIX-Cloud#1499. Three ways to say "not asked for", one answer.
        let absent: CooldownConfig = serde_json::from_str("{}").unwrap();
        assert!(!absent.is_enabled());
        let off: CooldownConfig = serde_json::from_str(r#"{"enabled": false}"#).unwrap();
        assert!(!off.is_enabled());
        let on: CooldownConfig = serde_json::from_str(r#"{"enabled": true}"#).unwrap();
        assert!(on.is_enabled());
    }

    #[test]
    fn cooldown_config_override_trigger_statuses() {
        let cfg: CooldownConfig = serde_json::from_str(r#"{"trigger_statuses": [503]}"#).unwrap();
        assert_eq!(cfg.effective_trigger_statuses().as_ref(), &[503]);
    }

    #[test]
    fn direct_model_can_deserialize_cooldown_config() {
        let m: Model = serde_json::from_str(
            r#"{
              "display_name": "my-gpt4",
              "provider": "openai",
              "model_name": "gpt-4o",
              "provider_key_id": "11111111-1111-1111-1111-111111111111",
              "cooldown": {
                "enabled": true,
                "default_seconds": 45,
                "trigger_statuses": [429, 503]
              }
            }"#,
        )
        .unwrap();
        let cooldown = m.cooldown.unwrap();
        assert!(cooldown.is_enabled());
        assert_eq!(cooldown.default_seconds_or_default(), 45);
        assert_eq!(cooldown.effective_trigger_statuses().as_ref(), &[429, 503]);
    }

    #[test]
    fn partial_cooldown_block_still_loads_the_row() {
        // AISIX-Cloud#1499 turned an absent `enabled` from ON into OFF.
        // That is a semantic change only: a stored row carrying a
        // cooldown block written before the change must still
        // deserialize, because a model row the loader cannot parse is
        // skipped whole.
        let m: Model = serde_json::from_str(
            r#"{
              "display_name": "my-gpt4",
              "provider": "openai",
              "model_name": "gpt-4o",
              "provider_key_id": "11111111-1111-1111-1111-111111111111",
              "cooldown": {"default_seconds": 60}
            }"#,
        )
        .expect("a cooldown block without `enabled` must still load");
        let cooldown = m.cooldown.expect("cooldown block preserved");
        assert_eq!(cooldown.default_seconds_or_default(), 60);
        assert!(!cooldown.is_enabled());
    }

    #[test]
    fn direct_model_can_deserialize_background_check() {
        let m: Model = serde_json::from_str(
            r#"{
              "display_name": "my-gpt4",
              "provider": "openai",
              "model_name": "gpt-4o",
              "provider_key_id": "11111111-1111-1111-1111-111111111111",
              "background_model_check": {
                "enabled": true,
                "interval_seconds": 30,
                "timeout_seconds": 10,
                "prompt": "Respond with OK",
                "max_tokens": 8,
                "ignore_statuses": [408, 429],
                "stale_after_seconds": 90
              }
            }"#,
        )
        .unwrap();
        let bg = m.background_model_check.unwrap();
        assert!(bg.enabled);
        assert_eq!(bg.ignore_statuses, vec![408, 429]);
    }

    // `adapter_from_provider_covers_every_variant` removed alongside
    // the `From<Provider> for Adapter` impl — both are dead post-#302
    // Phase A. ProviderKey.adapter carries the Adapter directly.

    #[test]
    fn adapter_serializes_to_kebab_case_wire_strings() {
        // Pin each Adapter's wire form. AzureOpenai → "azure-openai"
        // is the load-bearing case for the kebab-case choice; the
        // others are pinned to lock the contract so a future
        // rename_all change is surfaced as a test failure.
        assert_eq!(
            serde_json::to_string(&Adapter::Openai).unwrap(),
            "\"openai\""
        );
        assert_eq!(
            serde_json::to_string(&Adapter::Anthropic).unwrap(),
            "\"anthropic\""
        );
        assert_eq!(
            serde_json::to_string(&Adapter::Bedrock).unwrap(),
            "\"bedrock\""
        );
        assert_eq!(
            serde_json::to_string(&Adapter::Vertex).unwrap(),
            "\"vertex\""
        );
        assert_eq!(
            serde_json::to_string(&Adapter::AzureOpenai).unwrap(),
            "\"azure-openai\""
        );
    }

    /// `wire_protocol()` is the serde wire value handed out as a
    /// `&'static str`. The two must not drift: the `upstream_protocol`
    /// metric label is documented as "the ProviderKey adapter's wire
    /// value", so a divergence would make the label a third spelling
    /// that matches neither the API nor the stored document.
    #[test]
    fn adapter_wire_protocol_matches_serde_wire_value() {
        for adapter in Adapter::ALL {
            let serialized = serde_json::to_string(&adapter).unwrap();
            assert_eq!(
                format!("\"{}\"", adapter.wire_protocol()),
                serialized,
                "{adapter:?}"
            );
        }
    }

    #[test]
    fn adapter_deserializes_from_kebab_case_wire_strings() {
        assert_eq!(
            serde_json::from_str::<Adapter>("\"openai\"").unwrap(),
            Adapter::Openai
        );
        assert_eq!(
            serde_json::from_str::<Adapter>("\"anthropic\"").unwrap(),
            Adapter::Anthropic
        );
        assert_eq!(
            serde_json::from_str::<Adapter>("\"bedrock\"").unwrap(),
            Adapter::Bedrock
        );
        assert_eq!(
            serde_json::from_str::<Adapter>("\"vertex\"").unwrap(),
            Adapter::Vertex
        );
        assert_eq!(
            serde_json::from_str::<Adapter>("\"azure-openai\"").unwrap(),
            Adapter::AzureOpenai
        );
    }

    #[test]
    fn adapter_rejects_unknown_variant_strings() {
        // Closed enum — any string outside the kebab-case wire set
        // must fail to deserialize so callers can't silently smuggle
        // in a typo or a legacy provider name.
        assert!(serde_json::from_str::<Adapter>("\"gemini\"").is_err());
        assert!(serde_json::from_str::<Adapter>("\"azureopenai\"").is_err());
        assert!(serde_json::from_str::<Adapter>("\"azure_openai\"").is_err());
    }

    // `every_provider_variant_has_as_str_and_adapter` removed —
    // the `Provider` enum it pinned no longer exists post-#302
    // Phase A. Vendor identity is now a free-form string on
    // `ProviderKey.provider` / `Model.provider`.
}
