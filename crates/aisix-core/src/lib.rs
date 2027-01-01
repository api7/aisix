//! aisix-core — primitives shared across every other aisix crate.
//!
//! Four responsibilities:
//! 1. **Config** ([`config::Config`]) — bootstrap YAML/TOML/JSON loader.
//! 2. **Resources** ([`resource::Resource`], [`resource::ResourceEntry`]) — trait
//!    and wrapper for every entity stored in etcd.
//! 3. **Snapshot** ([`snapshot::ResourceTable`], [`snapshot::SnapshotHandle`]) —
//!    lock-free read path via `ArcSwap`, O(1) lookup by id or name.
//! 4. **Errors** ([`error::ProxyError`], [`error::AdminError`],
//!    [`error::BootstrapError`]) — the three error envelopes that show up at
//!    the two HTTP surfaces plus startup.
//!
//! This crate is intentionally framework-agnostic — no axum, no reqwest.
//! `IntoResponse` impls live in `aisix-proxy` / `aisix-admin`.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

pub mod config;
pub mod config_status;
pub mod credential;
pub mod error;
pub mod error_redaction;
#[cfg(unix)]
pub mod fd_limit;
pub mod forwarded_headers;
pub mod header_template;
mod hex_lower;
pub mod host;
pub mod json;
pub mod mcp_openapi;
pub mod models;
pub mod resource;
pub mod sched;
pub mod similarity;
pub mod snapshot;
pub mod version;
pub mod wildcard;

pub use config::{
    AdminConfig, AutoDumpConfig, CacheBackend, CacheConfig, ClientTypeRule, Config,
    DebugListenerConfig, DownstreamConfig, EtcdConfig, EtcdTlsConfig, HeapProfilingConfig,
    HistogramBucketsConfig, LogFormat, LogOutput, ManagedConfig, ObservabilityConfig, ProxyConfig,
    ProxyListener, RateLimitBackend, RateLimitConfig, RealIpConfig, RedisConnConfig, RedisMode,
    RequestIdConfig, TlsConfig, TlsMinVersion, UpstreamTlsConfig, UrlRewriteRule,
    CREDENTIAL_HEADERS,
};
pub use config_status::{
    hash_entries, AppliedSnapshot, ConfigMetricsView, ConfigRejectionSnapshot, ConfigState,
    ConfigStatus, ConfigStatusView, IncomingRejection, LazyHash, LoadObservation, RejectedResource,
    SourceKind, UnknownKindResource,
};
pub use error::{
    AdminError, AdminErrorEnvelope, BootstrapError, ProxyError, ProxyErrorEnvelope, RateLimitScope,
};
pub use forwarded_headers::{
    brings_api_credential, client_header_forwardable, displaces_a_gateway_header, exact_match_only,
    exact_match_only_with, forward_pattern_admits, forward_pattern_admits_with,
    header_forward_blocked, resolve_forwarded_client_headers, CREDENTIAL_SLOT_HEADERS,
    GATEWAY_HEADER_PREFIX, NEVER_FORWARD_FROM_CLIENT, NEVER_FORWARD_FROM_CLIENT_PREFIXES,
    NON_FORWARDABLE_HEADERS,
};
pub use header_template::{render_header_template, HeaderVars, HEADER_TEMPLATE_VARS};
pub use hex_lower::hex_lower;
pub use models::{
    validate_a2a_agent, validate_apikey, validate_cache_policy, validate_guardrail,
    validate_mcp_server, validate_model, validate_observability_exporter, validate_provider_key,
    validate_rate_limit_policy, A2aAgent, A2aAuthType, A2aProtocolVersion, Adapter, AisixSnapshot,
    ApiEndpoint, ApiKey, ApiSurface, AppliedGuardrail, CachePolicy, CooldownConfig, EffortAction,
    ExporterKind, Guardrail, GuardrailEnforcedHit, GuardrailExecution, GuardrailHookPoint,
    GuardrailInputMessages, GuardrailKind, GuardrailMetricsSink, GuardrailMonitorHit,
    GuardrailScore, HashOnSource, HashOnType, KeyOwnerNames, KeywordConfig, KeywordPattern,
    MappedEffort, McpAuthType, McpProtocolVersion, McpRateLimit, McpServer, McpServerType,
    McpTokenEndpointAuthMethod, McpTokenExchangeProfile, McpTransport, Model,
    ObservabilityExporter, ParamConstraints, PassthroughAuthMode, PassthroughCredentialMode,
    PassthroughRoute, PolicyScope, PolicyWindow, ProviderApis, ProviderKey, RateLimit,
    RateLimitPolicy, RateLimitWindowType, RequestOverrides, ResponseOverrides, Routing,
    RoutingStrategy, RoutingTarget, SchemaError, Tags, Team, TelemetryKind, TelemetryTags, User,
    WhenAllUnavailablePolicy, DEFAULT_COOLDOWN_TRIGGER_STATUSES,
};
pub use resource::{Resource, ResourceEntry};
pub use sched::{demote_current_thread, run_awaited, run_demoted};
pub use similarity::{best_similarity, best_similarity_by, cosine_similarity};
pub use snapshot::{PrepareSnapshot, ResourceTable, Rows, SnapshotHandle};
pub use version::{BUILD_VERSION, HEARTBEAT_VERSION};
