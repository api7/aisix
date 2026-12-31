//! `ObservabilityExporter` — env-scoped fan-out target the DP ships
//! per-request telemetry to.
//!
//! cp-api writes one row per configured exporter to
//! `/aisix/<env>/observability_exporters/<uuid>`; the DP loads them on
//! the watch and composes a fan-out sink that runs alongside the
//! existing `usage::UsageSink` (which still feeds the cp-api telemetry
//! pipeline). The DP is the authoritative consumer of these configs —
//! cp-api never opens an HTTP connection to the user's exporter
//! endpoint, which is the whole reason for DP-direct egress (sensitive
//! prompt / response content stays on the data plane).
//!
//! Kinds: `otlp_http` (Tempo / Loki / Jaeger / Honeycomb / Grafana Cloud /
//! Langfuse-via-OTLP — anything speaking OTLP/HTTP) and `aliyun_sls`
//! (Aliyun SLS PutLogs). Further targets (Datadog / S3 / …) land as
//! additional kinds.
//!
//! Wire shape on kine — flat object with the kind-tagged config fields
//! at top level, matching the `Guardrail` pattern in this crate:
//!
//! ```json
//! {
//!   "name": "honeycomb-prod",
//!   "enabled": true,
//!   "kind": "otlp_http",
//!   "endpoint": "https://api.honeycomb.io/v1/traces",
//!   "headers": { "x-honeycomb-team": "abc..." }
//! }
//! ```

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::policy_conditions::{
    eval_leaf_values, eval_nodes, validate_nodes, ConditionInput, ConditionNode, PolicyDimension,
};

use crate::resource::Resource;

/// Exporter backend selected by the `kind` discriminator.
///
/// The per-kind configs deliberately carry no `#[serde(deny_unknown_fields)]`:
/// a type-level guard here would also apply to the etcd loader, which
/// deserialises the same types and would drop the whole exporter row the
/// first time a newer control plane added a field. Unknown-field strictness
/// is the write path's, and lives in the branch closures in
/// [`observability_exporter_root_schema`](crate::models::schema::observability_exporter_root_schema).
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExporterKind {
    OtlpHttp(OtlpHttpConfig),
    AliyunSls(AliyunSlsConfig),
    ObjectStore(ObjectStoreConfig),
    Datadog(DatadogConfig),
}

/// OTLP/HTTP trace exporter configuration.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct OtlpHttpConfig {
    /// Full `http://` or `https://` URL of the OTLP/HTTP traces endpoint. Include the receiver's
    /// expected path, such as `/v1/traces`.
    #[schemars(regex(pattern = r"^https?://.+"))]
    pub endpoint: String,

    /// Static headers attached to every export request, such as authorization or vendor-specific API-key headers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,

    /// Fraction of requests exported as traces, from `0.0` to `1.0`. A request that `sample_on_statuses` or `sample_on_min_duration_ms` selects is exported as well.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub sample_rate: Option<f64>,

    /// Final response statuses whose requests are exported whatever `sample_rate` leaves out. Each entry is a status such as `429` or an inclusive range such as `500-599`, from `100` to `599`. A client that disconnects early is recorded as `499`. Set `sample_rate` as well: without it every request is exported.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sample_on_statuses: Vec<String>,

    /// Duration in milliseconds from which requests are exported whatever `sample_rate` leaves out. It runs from the request's arrival to the end of the response, the last byte of a stream included. Set `sample_rate` as well: without it every request is exported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_on_min_duration_ms: Option<u32>,

    /// Controls whether spans include prompt and response content. `metadata_only` omits content. `full` includes content truncated by `content_max_bytes`.
    #[serde(default)]
    pub content_mode: SlsContentMode,

    /// Maximum bytes per captured prompt or response field when `content_mode` is `full`.
    #[serde(default = "default_content_max_bytes")]
    #[schemars(range(min = 1, max = 1_048_576))]
    pub content_max_bytes: u32,
}

impl OtlpHttpConfig {
    /// Whether a request that `sample_rate` leaves out may still be exported,
    /// which shows only when it ends.
    pub fn samples_at_end(&self) -> bool {
        !self.sample_on_statuses.is_empty() || self.sample_on_min_duration_ms.is_some()
    }

    /// Whether a request that ended like this is exported whatever
    /// `sample_rate` leaves out. An entry that is no status range selects
    /// nothing: the write path refuses it, and a stored one must not cost the
    /// exporter.
    pub fn samples_ended(&self, status: u16, duration: std::time::Duration) -> bool {
        self.sample_on_min_duration_ms
            .is_some_and(|min| duration.as_millis() >= u128::from(min))
            || self
                .sample_on_statuses
                .iter()
                .filter_map(|entry| status_range(entry))
                .any(|range| range.contains(&status))
    }

    pub(super) fn validate_sampling(&self) -> Result<(), (&'static str, String)> {
        for entry in &self.sample_on_statuses {
            if status_range(entry).is_none() {
                return Err((
                    "/sample_on_statuses",
                    format!(
                        "{entry:?} is neither a status from 100 to 599 nor a range of them \
                         such as \"500-599\""
                    ),
                ));
            }
        }
        if self.samples_at_end() && self.sample_rate.is_none() {
            return Err((
                "/sample_rate",
                "required with `sample_on_statuses` or `sample_on_min_duration_ms`: without it \
                 every request is exported. Set it to 0 to export only what they select"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

/// `"429"` or `"500-599"`, both ends included.
fn status_range(entry: &str) -> Option<std::ops::RangeInclusive<u16>> {
    let status = |text: &str| {
        let digits = text.len() == 3 && text.bytes().all(|b| b.is_ascii_digit());
        let status = text.parse().ok().filter(|_| digits)?;
        (100..=599).contains(&status).then_some(status)
    };
    let (first, last) = entry.split_once('-').unwrap_or((entry, entry));
    let range = status(first)?..=status(last)?;
    (!range.is_empty()).then_some(range)
}

/// Aliyun SLS PutLogs exporter configuration.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AliyunSlsConfig {
    /// SLS regional endpoint host without a scheme, such as `ap-southeast-3.log.aliyuncs.com`.
    /// Signed requests are sent to this endpoint with the SLS project as the host prefix.
    #[schemars(regex(
        pattern = r"^[a-z0-9][a-z0-9.-]*\.aliyuncs\.com$|^http://(mock-sls|127\.0\.0\.1|localhost)(:[0-9]+)?$"
    ))]
    pub endpoint: String,

    /// SLS project that prefixes the regional endpoint in signed requests.
    #[schemars(length(min = 1))]
    pub project: String,

    /// SLS logstore that receives the request-event logs.
    #[schemars(length(min = 1))]
    pub logstore: String,

    /// Credential reference resolved by the gateway at delivery time. The plaintext AccessKey is not stored in this resource.
    #[schemars(length(min = 1))]
    pub credential_ref: String,

    /// Controls whether logs include prompt and response content. `metadata_only` omits content. `full` includes content truncated by `content_max_bytes`.
    #[serde(default)]
    pub content_mode: SlsContentMode,

    /// Maximum bytes per captured prompt or response field when `content_mode` is `full`.
    #[serde(default = "default_content_max_bytes")]
    #[schemars(range(min = 1, max = 1_048_576))]
    pub content_max_bytes: u32,
}

/// Content-capture mode for an observability exporter.
#[derive(
    Debug, Clone, Copy, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq, Hash,
)]
#[serde(rename_all = "snake_case")]
pub enum SlsContentMode {
    /// Operational metadata only. Prompt and response content are omitted.
    #[default]
    MetadataOnly,
    /// Metadata plus the captured request prompt and assembled response.
    Full,
}

/// Default per-field content cap: 128 KiB.
const fn default_content_max_bytes() -> u32 {
    128 * 1024
}

/// Datadog native Logs HTTP intake exporter configuration.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct DatadogConfig {
    /// Datadog site, such as `datadoghq.com`, `us3.datadoghq.com`, or `datadoghq.eu`.
    #[schemars(regex(
        pattern = r"^(datadoghq\.com|us3\.datadoghq\.com|us5\.datadoghq\.com|datadoghq\.eu|ap1\.datadoghq\.com|ap2\.datadoghq\.com|ddog-gov\.com)$|^(mock-datadog|127\.0\.0\.1|localhost)(:[0-9]+)?$"
    ))]
    pub site: String,

    /// Credential reference resolved by the gateway at delivery time. The plaintext Datadog API key is not stored in this resource.
    #[schemars(length(min = 1))]
    pub credential_ref: String,

    /// Datadog `service` reserved attribute. Every log from this exporter is
    /// tagged with this service name in Datadog Log Explorer.
    #[schemars(length(min = 1))]
    pub service: String,

    /// Datadog `ddsource` reserved attribute. Identifies the integration or source.
    #[serde(default = "default_ddsource")]
    #[schemars(length(min = 1))]
    pub ddsource: String,

    /// Operator-defined tags rendered into Datadog's comma-joined `ddtags`
    /// reserved attribute. For example, `["team:platform", "tier:prod"]`
    /// becomes `team:platform,tier:prod`. Leave empty when no tags should be sent.
    #[serde(default)]
    pub tags: Vec<String>,

    /// Controls whether logs include prompt and response content. `metadata_only` omits content. `full` includes content truncated by `content_max_bytes`.
    #[serde(default)]
    pub content_mode: SlsContentMode,

    /// Maximum bytes per captured prompt or response field when `content_mode` is `full`. Keep this under Datadog intake limits to avoid delivery errors.
    #[serde(default = "default_dd_content_max_bytes")]
    #[schemars(range(min = 1, max = 1_048_576))]
    pub content_max_bytes: u32,
}

/// Default Datadog `ddsource` reserved attribute.
fn default_ddsource() -> String {
    "aisix-ai-gateway".to_string()
}

/// Default per-field content cap for a Datadog exporter: 128 KiB.
const fn default_dd_content_max_bytes() -> u32 {
    128 * 1024
}

/// Object-storage exporter configuration for S3, GCS, Azure Blob, and compatible S3 backends.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct ObjectStoreConfig {
    /// Which object-storage backend the bucket lives in.
    pub provider: ObjectStoreProvider,

    /// Bucket for S3 or GCS, or container for Azure Blob, that receives exported files.
    #[schemars(length(min = 1))]
    pub bucket: String,

    /// Key prefix the partition path is appended to, e.g. `ai-gateway`.
    /// The full key is `<prefix>/dt=…/hh=…/<file>`, so give each deployment
    /// sharing a bucket its own prefix.
    #[schemars(length(min = 1))]
    pub prefix: String,

    /// AWS region for S3 SigV4 signature scope. Set this for S3 buckets outside `us-east-1`. Ignored for GCS and Azure Blob.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub region: Option<String>,

    /// Backend endpoint override, an `http://` or `https://` URL: an S3-compatible host such as MinIO, Aliyun OSS, or Cloudflare R2, a Cloud Storage XML API base URL such as a private endpoint, or an Azure Blob endpoint. A `gcs` endpoint must implement the Cloud Storage XML API and accept the percent-encoded object names the gateway sends; the stock fake-gcs-server image does not, so it cannot receive objects. When omitted, the provider's native endpoint is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(regex(pattern = r"^https?://.+"))]
    pub endpoint: Option<String>,

    /// Compression applied to each NDJSON file before upload.
    #[serde(default)]
    pub compression: ObjectStoreCompression,

    /// How the gateway authenticates to the bucket.
    #[serde(default)]
    pub auth_mode: ObjectStoreAuthMode,

    /// Credential reference resolved by the gateway at delivery time. Required when `auth_mode` is `credential_ref`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    #[schemars(length(min = 1))]
    pub credential_ref: String,
}

/// Object-storage backend selector. The sink builds one backend client per
/// variant. Batching, key layout, and retry behavior are shared.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ObjectStoreProvider {
    S3,
    Gcs,
    AzureBlob,
}

/// File compression for object-storage uploads.
#[derive(
    Debug, Clone, Copy, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq, Hash,
)]
#[serde(rename_all = "snake_case")]
pub enum ObjectStoreCompression {
    /// gzip compression as defined by RFC 1952. Accepted by Snowpipe and Auto Loader.
    #[default]
    Gzip,
    /// No compression. Emits raw NDJSON.
    None,
}

/// How the gateway obtains credentials for the object-storage bucket.
#[derive(
    Debug, Clone, Copy, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq, Hash,
)]
#[serde(rename_all = "snake_case")]
pub enum ObjectStoreAuthMode {
    /// Resolve `credential_ref` to static keys from gateway environment
    /// variables named `OBJSTORE_CRED_<SLUG>_<FIELD>`.
    #[default]
    CredentialRef,
    /// Use the gateway host's attached cloud identity. Supported for S3 and GCS only.
    CloudIdentity,
}

/// Retain the most recent complete SSE frames on each observed side.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq, Hash)]
pub struct SseTail {
    /// Maximum retained frames per side.
    #[serde(default = "sse_tail_events")]
    #[schemars(range(min = 1, max = 32))]
    pub max_events: u32,
    /// Maximum original SSE bytes retained per side.
    #[serde(default = "sse_tail_bytes")]
    #[schemars(range(min = 256, max = 65536))]
    pub max_bytes: u32,
}

const fn sse_tail_events() -> u32 {
    4
}
const fn sse_tail_bytes() -> u32 {
    4096
}
const fn sse_debug_rate() -> f64 {
    1.0
}
const fn sse_debug_requests() -> u32 {
    50
}
const fn sse_debug_bytes() -> u32 {
    65536
}

/// Request properties selectable for temporary SSE debug capture.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SseDebugDimension {
    ApiKey,
    Model,
    ModelName,
    Provider,
    Operation,
    RequestId,
}

impl SseDebugDimension {
    fn name(&self) -> &'static str {
        match self {
            Self::ApiKey => "api_key",
            Self::Model => "model",
            Self::ModelName => "model_name",
            Self::Provider => "provider",
            Self::Operation => "operation",
            Self::RequestId => "request_id",
        }
    }

    fn policy_dimension(&self) -> Option<PolicyDimension> {
        Some(match self {
            Self::ApiKey => PolicyDimension::ApiKey,
            Self::Model => PolicyDimension::Model,
            Self::ModelName => PolicyDimension::ModelName,
            Self::Provider => PolicyDimension::Provider,
            Self::Operation | Self::RequestId => return None,
        })
    }
}

/// Temporarily retain SSE from the beginning of matching requests.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct SseDebug {
    /// RFC3339 timestamp at which temporary capture expires.
    pub expires_at: DateTime<Utc>,
    /// Non-empty condition tree. Top-level conditions are combined with AND.
    #[schemars(length(min = 1, max = 16))]
    pub conditions: Vec<ConditionNode<SseDebugDimension>>,
    /// Fraction of matching requests selected for temporary capture.
    #[serde(default = "sse_debug_rate")]
    #[schemars(range(max = 1))]
    pub sample_rate: f64,
    /// Maximum matching requests with temporary capture per gateway.
    #[serde(default = "sse_debug_requests")]
    #[schemars(range(min = 1, max = 500))]
    pub max_requests: u32,
    /// Maximum original SSE bytes retained per side.
    #[serde(default = "sse_debug_bytes")]
    #[schemars(range(min = 256, max = 262144))]
    pub max_bytes: u32,
}

impl SseDebug {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.conditions.is_empty() {
            return Err("SSE debug conditions must contain a condition".into());
        }
        if !(self.sample_rate > 0.0 && self.sample_rate <= 1.0) {
            return Err("SSE debug sample_rate must be greater than zero and at most one".into());
        }
        validate_nodes(
            &self.conditions,
            &|d| {
                !matches!(
                    d,
                    SseDebugDimension::ModelName | SseDebugDimension::Provider
                )
            },
            |d| d.name().into(),
        )
    }

    pub fn matches(&self, input: &ConditionInput<'_>, operation: &str, request_id: &str) -> bool {
        !self.conditions.is_empty()
            && eval_nodes(&self.conditions, |leaf| {
                let values = if let Some(dim) = leaf.dimension.policy_dimension() {
                    let [parent, group] = input.routing_parents(&dim);
                    [input.get(&dim), parent, group]
                } else {
                    let value = match leaf.dimension {
                        SseDebugDimension::Operation => operation,
                        SseDebugDimension::RequestId => request_id,
                        _ => unreachable!(),
                    };
                    [(!value.is_empty()).then_some(value), None, None]
                };
                eval_leaf_values(leaf, values.into_iter().flatten())
            })
    }
}

/// Telemetry exporter configuration.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct ObservabilityExporter {
    /// Operator-facing label, surfaced in logs and dashboard lists. The etcd
    /// key UUID is the resource identity.
    #[schemars(length(min = 1, max = 120))]
    pub name: String,

    /// Whether this exporter is active. Disabled exporters remain configured but do not receive telemetry.
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// Discriminated kind block — flattened so `kind` and the inner
    /// struct's fields land at the same level on the wire.
    #[serde(flatten)]
    pub kind: ExporterKind,

    /// Request headers whose values this exporter records, by lowercase name. A header the request did not send is left out; a header sent more than once is joined with `, `. Values are stripped of control characters and capped at 256 characters. Credential headers (such as `authorization`, `x-api-key` and `cookie`) and duplicate names are refused. Recording a header never changes what is forwarded upstream. When omitted, no request header is recorded.
    #[serde(
        default,
        deserialize_with = "header_names",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub request_headers: Vec<String>,

    /// Upstream response headers whose values this exporter records for each attempt, by lowercase name, read off that attempt's upstream response. Values follow the same rules as `request_headers`. Credential headers, `set-cookie` and duplicate names are refused. When omitted, no upstream response header is recorded.
    #[serde(
        default,
        deserialize_with = "header_names",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub upstream_response_headers: Vec<String>,

    /// Optional rolling capture of the SSE response frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sse_tail: Option<SseTail>,

    /// Optional, time-limited SSE capture for matching requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sse_debug: Option<SseDebug>,

    /// Set while a credential of this row is a secret reference with no
    /// value. Never part of the document.
    #[serde(skip)]
    pub unresolved_secret: Option<crate::models::UnresolvedSecret>,

    /// etcd-key uuid. Filled by the loader and never included in the JSON payload.
    #[serde(skip)]
    pub(crate) runtime_id: String,
}

const fn default_true() -> bool {
    true
}

/// Header names are matched in lowercase, so that is how they are held,
/// whatever case the document spells them in.
fn header_names<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    let mut names: Vec<String> = Vec::new();
    for name in Vec::<String>::deserialize(d)? {
        let name = name.to_ascii_lowercase();
        if !names.contains(&name) {
            names.push(name);
        }
    }
    Ok(names)
}

impl Resource for ObservabilityExporter {
    fn id(&self) -> &str {
        &self.runtime_id
    }

    /// Name doubles as the secondary index for human lookup. Identity
    /// is the runtime_id UUID. The name is only used for log /
    /// dashboard display.
    fn name(&self) -> &str {
        &self.name
    }

    /// Path segment under `/aisix/<env>/`. Matches the cp-api kine
    /// kind written by the Go-side `mustMarshalObservabilityExporterKV`.
    fn kind() -> &'static str {
        "observability_exporters"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_debug_uses_the_condition_tree_and_keeps_its_dimensions_local() {
        let mut row = serde_json::json!({
            "name": "sse",
            "kind": "object_store",
            "provider": "s3",
            "bucket": "sse-logs",
            "prefix": "test",
            "auth_mode": "cloud_identity",
            "sse_tail": {},
            "sse_debug": {
                "expires_at": "2026-12-03T02:00:00Z",
                "conditions": [
                    {"dimension": "model", "operator": "==", "value": "intermediate"},
                    {"dimension": "operation", "operator": "in", "value": ["responses", "chat"]},
                    {"dimension": "request_id", "operator": "~=", "value": "excluded"}
                ]
            }
        });
        crate::models::validate_observability_exporter(&row).unwrap();
        crate::models::validate_observability_exporter_lenient(&row).unwrap();
        let exp: ObservabilityExporter = serde_json::from_value(row.clone()).unwrap();
        assert_eq!(exp.sse_tail.unwrap().max_events, 4);
        assert_eq!(exp.sse_tail.unwrap().max_bytes, 4096);
        let debug = exp.sse_debug.unwrap();
        assert_eq!(debug.sample_rate, 1.0);
        assert_eq!(debug.max_requests, 50);
        assert_eq!(debug.max_bytes, 65536);
        let input = ConditionInput {
            model: Some("target"),
            routing_parent_model: Some("entry"),
            routing_group_model: Some("intermediate"),
            ..Default::default()
        };
        assert!(debug.matches(&input, "responses", "example"));
        assert!(!debug.matches(&input, "embeddings", "example"));
        assert!(!debug.matches(&input, "responses", ""));
        assert!(!debug.matches(&input, "responses", "excluded"));
        assert!(serde_json::from_value::<ConditionNode>(
            serde_json::json!({"dimension": "operation", "operator": "==", "value": "responses"})
        )
        .is_err());

        row["sse_debug"]["conditions"][2]["operator"] = serde_json::json!("~~");
        assert!(crate::models::validate_observability_exporter(&row).is_err());
        assert!(crate::models::validate_observability_exporter_lenient(&row).is_err());
        row["sse_debug"]["conditions"] = serde_json::json!([]);
        assert!(crate::models::validate_observability_exporter(&row).is_err());
    }

    const VALID_OTLP: &str = r#"{
        "name": "honeycomb-prod",
        "enabled": true,
        "kind": "otlp_http",
        "endpoint": "https://api.honeycomb.io/v1/traces",
        "headers": { "x-honeycomb-team": "abc123" }
    }"#;

    #[test]
    fn deserialises_otlp_http() {
        let e: ObservabilityExporter = serde_json::from_str(VALID_OTLP).unwrap();
        assert_eq!(e.name, "honeycomb-prod");
        assert!(e.enabled);
        match &e.kind {
            ExporterKind::OtlpHttp(c) => {
                assert_eq!(c.endpoint, "https://api.honeycomb.io/v1/traces");
                assert_eq!(
                    c.headers.get("x-honeycomb-team").map(String::as_str),
                    Some("abc123"),
                );
            }
            other => panic!("expected otlp_http, got {other:?}"),
        }
    }

    #[test]
    fn enabled_defaults_to_true() {
        let e: ObservabilityExporter =
            serde_json::from_str(r#"{"name":"x","kind":"otlp_http","endpoint":"https://x"}"#)
                .unwrap();
        assert!(e.enabled);
    }

    #[test]
    fn empty_headers_round_trip() {
        let e: ObservabilityExporter =
            serde_json::from_str(r#"{"name":"x","kind":"otlp_http","endpoint":"https://x"}"#)
                .unwrap();
        match &e.kind {
            ExporterKind::OtlpHttp(c) => assert!(c.headers.is_empty()),
            other => panic!("expected otlp_http, got {other:?}"),
        }
    }

    #[test]
    fn otlp_http_defaults_pin_pre_knob_behaviour() {
        // A CP payload carrying only endpoint+headers (the current kine
        // projection) must parse unchanged: no sampling (rate absent =
        // 1.0) and metadata-only content — the exact pre-knob behaviour.
        let e: ObservabilityExporter = serde_json::from_str(VALID_OTLP).unwrap();
        match &e.kind {
            ExporterKind::OtlpHttp(c) => {
                assert_eq!(c.sample_rate, None);
                assert_eq!(c.content_mode, SlsContentMode::MetadataOnly);
                assert_eq!(c.content_max_bytes, 128 * 1024);
            }
            other => panic!("expected otlp_http, got {other:?}"),
        }
        // Absent knobs stay off the wire on re-serialize, so a round-trip
        // through the DP cannot change what the CP wrote.
        let v = serde_json::to_value(&e).unwrap();
        assert!(v.get("sample_rate").is_none());
    }

    #[test]
    fn a_status_or_a_duration_selects_what_the_rate_leaves_out() {
        let config = |rules: serde_json::Value| {
            let mut row = serde_json::json!({"endpoint": "http://otel/v1/traces"});
            row.as_object_mut()
                .unwrap()
                .extend(rules.as_object().unwrap().clone());
            serde_json::from_value::<OtlpHttpConfig>(row).unwrap()
        };
        let ended = |c: &OtlpHttpConfig, status, ms| {
            c.samples_ended(status, std::time::Duration::from_micros(ms))
        };
        let none = config(serde_json::json!({"sample_rate": 0}));
        assert!(!none.samples_at_end() && !ended(&none, 500, u64::MAX));

        let statuses = config(serde_json::json!({"sample_on_statuses": ["500-599", "429"]}));
        assert!(statuses.samples_at_end());
        for (status, expected) in [
            (200, false),
            (428, false),
            (429, true),
            (430, false),
            (499, false),
            (500, true),
            (599, true),
        ] {
            assert_eq!(ended(&statuses, status, u64::MAX), expected, "{status}");
        }

        let slow = config(serde_json::json!({"sample_on_min_duration_ms": 1000}));
        assert!(slow.samples_at_end());
        assert!(!ended(&slow, 500, 999_999));
        assert!(ended(&slow, 200, 1_000_000));

        // What the write path refuses selects nothing, and hides nothing.
        let odd = config(serde_json::json!({
            "sample_on_statuses": ["599-500", "+50", "5xx", "", "-", "500-", "600", "503"]
        }));
        let selected: Vec<u16> = (0..=999).filter(|s| ended(&odd, *s, 0)).collect();
        assert_eq!(selected, [503]);
    }

    #[test]
    fn otlp_http_opts_into_sampling_and_full_content_capture() {
        let json = r#"{
            "name": "otlp-knobs",
            "kind": "otlp_http",
            "endpoint": "https://api.honeycomb.io/v1/traces",
            "sample_rate": 0.25,
            "content_mode": "full",
            "content_max_bytes": 4096
        }"#;
        let e: ObservabilityExporter = serde_json::from_str(json).unwrap();
        match &e.kind {
            ExporterKind::OtlpHttp(c) => {
                assert_eq!(c.sample_rate, Some(0.25));
                assert_eq!(c.content_mode, SlsContentMode::Full);
                assert_eq!(c.content_max_bytes, 4096);
            }
            other => panic!("expected otlp_http, got {other:?}"),
        }
        // Round-trips flat with the knobs present.
        let v = serde_json::to_value(&e).unwrap();
        assert_eq!(v["kind"], "otlp_http");
        assert_eq!(v["sample_rate"], 0.25);
        assert_eq!(v["content_mode"], "full");
        assert_eq!(v["content_max_bytes"], 4096);
    }

    #[test]
    fn rejects_unknown_kind() {
        // serde rejects unknown discriminator values for the tagged enum.
        let r: Result<ObservabilityExporter, _> =
            serde_json::from_str(r#"{"name":"x","kind":"slack_alert","webhook":"https://x"}"#);
        assert!(r.is_err(), "unknown kind should fail to parse");
    }

    #[test]
    fn rejects_unknown_inner_field_on_write_and_ignores_it_on_read() {
        // The closed kind branch in the strict schema is what refuses a typo
        // at the flattened level. The loader's lenient twin drops that
        // closure, so a stored exporter written by a newer control plane
        // keeps exporting with the field ignored instead of going dark.
        let v: serde_json::Value = serde_json::from_str(
            r#"{"name":"x","kind":"otlp_http","endpoint":"https://x","timeout":5}"#,
        )
        .unwrap();
        assert!(crate::models::validate_observability_exporter(&v).is_err());
        assert!(crate::models::validate_observability_exporter_lenient(&v).is_ok());
        let e: ObservabilityExporter = serde_json::from_value(v).unwrap();
        assert!(matches!(e.kind, ExporterKind::OtlpHttp(_)));
    }

    #[test]
    fn an_endpoint_is_any_http_or_https_url_on_both_paths() {
        let otlp = |endpoint: &str| serde_json::json!({"name": "x", "kind": "otlp_http", "endpoint": endpoint});
        let object_store = |endpoint: &str| {
            serde_json::json!({
                "name": "x", "kind": "object_store", "provider": "s3", "bucket": "b", "prefix": "p",
                "credential_ref": "c", "endpoint": endpoint,
            })
        };
        let both = |v: &serde_json::Value| {
            (
                crate::models::validate_observability_exporter(v).is_ok(),
                crate::models::validate_observability_exporter_lenient(v).is_ok(),
            )
        };
        for (doc, accepted) in [
            (otlp("http://otel-collector-dev:4318/v1/traces"), true),
            (otlp("http://10.0.3.7:4318/v1/traces"), true),
            (
                otlp("http://user:pw@collector.svc.cluster.local/v1/traces"),
                true,
            ),
            (otlp("https://api.honeycomb.io/v1/traces"), true),
            (otlp("grpc://otel-collector:4317"), false),
            (otlp("otel-collector:4318/v1/traces"), false),
            (otlp("http://"), false),
            (object_store("http://minio-prod.internal:9000"), true),
            (object_store("http://ak:sk@10.0.3.8:9000"), true),
            (object_store("https://oss-cn-hangzhou.aliyuncs.com"), true),
            (object_store("s3://bucket"), false),
            (object_store("minio:9000"), false),
        ] {
            assert_eq!(both(&doc), (accepted, accepted), "{doc}");
        }
    }

    /// A stored name is held in the lowercase form it is matched in, once.
    #[test]
    fn header_names_are_held_in_lowercase_without_repeats() {
        let e: ObservabilityExporter = serde_json::from_value(serde_json::json!({
            "name": "x",
            "kind": "otlp_http",
            "endpoint": "https://x",
            "request_headers": ["X-Sub-User", "x-sub-user", "Authorization"],
            "upstream_response_headers": ["X-Region", "Set-Cookie"],
        }))
        .unwrap();
        assert_eq!(e.request_headers, ["x-sub-user", "authorization"]);
        assert_eq!(e.upstream_response_headers, ["x-region", "set-cookie"]);
    }

    /// Both header lists on every kind: lowercase token names only, no
    /// duplicates, never a credential slot — and never `set-cookie` among
    /// the response headers. Refused on the write path only: a stored row
    /// naming one still loads (the gateway drops the name when capturing),
    /// so a later tightening cannot take a whole exporter dark.
    #[test]
    fn header_lists_are_validated_on_every_kind_on_both_paths() {
        let kinds = [
            serde_json::json!({"kind": "otlp_http", "endpoint": "https://x"}),
            serde_json::json!({"kind": "aliyun_sls", "endpoint": "ap-southeast-3.log.aliyuncs.com",
                "project": "p", "logstore": "l", "credential_ref": "r"}),
            serde_json::json!({"kind": "datadog", "site": "datadoghq.com", "credential_ref": "r",
                "service": "s"}),
            serde_json::json!({"kind": "object_store", "provider": "s3", "bucket": "b",
                "prefix": "p", "credential_ref": "r"}),
        ];
        let doc = |kind: &serde_json::Value, field: &str, names: serde_json::Value| {
            let mut v = kind.clone();
            v["name"] = "x".into();
            v[field] = names;
            v
        };
        let both = |v: &serde_json::Value| {
            (
                crate::models::validate_observability_exporter(v).is_ok(),
                crate::models::validate_observability_exporter_lenient(v).is_ok(),
            )
        };
        for kind in &kinds {
            for field in ["request_headers", "upstream_response_headers"] {
                let ok = doc(
                    kind,
                    field,
                    serde_json::json!(["x-sub-user", "x-request-id"]),
                );
                assert_eq!(both(&ok), (true, true), "{ok}");
                let e: ObservabilityExporter = serde_json::from_value(ok).unwrap();
                let list = if field == "request_headers" {
                    &e.request_headers
                } else {
                    &e.upstream_response_headers
                };
                assert_eq!(
                    list,
                    &vec!["x-sub-user".to_string(), "x-request-id".to_string()]
                );
                let mut bad: Vec<serde_json::Value> = vec![
                    serde_json::json!(["X-Sub-User"]),
                    serde_json::json!(["x sub"]),
                    serde_json::json!([""]),
                    serde_json::json!(["x-a", "x-a"]),
                ];
                bad.extend(
                    crate::forwarded_headers::CREDENTIAL_SLOT_HEADERS
                        .iter()
                        .chain([&crate::forwarded_headers::GATEWAY_CREDENTIAL_HEADER])
                        .map(|n| serde_json::json!([n])),
                );
                for names in bad {
                    let v = doc(kind, field, names);
                    assert_eq!(both(&v), (false, true), "{v}");
                }
                let wrong_type = doc(kind, field, serde_json::json!("x-sub-user"));
                assert_eq!(both(&wrong_type), (false, false), "{wrong_type}");
            }
            let cookie = doc(
                kind,
                "upstream_response_headers",
                serde_json::json!(["set-cookie"]),
            );
            assert_eq!(both(&cookie), (false, true));
            let req_cookie = doc(kind, "request_headers", serde_json::json!(["set-cookie"]));
            assert_eq!(both(&req_cookie), (true, true));
        }
        // Absent means nothing captured, and stays off the wire.
        let e: ObservabilityExporter = serde_json::from_str(VALID_OTLP).unwrap();
        assert!(e.request_headers.is_empty() && e.upstream_response_headers.is_empty());
        let v = serde_json::to_value(&e).unwrap();
        assert!(v.get("request_headers").is_none());
    }

    #[test]
    fn resource_trait_kind_matches_cp_api() {
        // The kine kind segment is the contract between cp-api's
        // `mustMarshalObservabilityExporterKV` and this loader. Pin it.
        assert_eq!(
            <ObservabilityExporter as Resource>::kind(),
            "observability_exporters",
        );
    }

    #[test]
    fn round_trips_through_serde() {
        let e: ObservabilityExporter = serde_json::from_str(VALID_OTLP).unwrap();
        let v = serde_json::to_value(&e).unwrap();
        // The wire shape must be flat — `endpoint` and `headers` at
        // the top level, NOT nested under `otlp_http`.
        assert_eq!(v["kind"], "otlp_http");
        assert_eq!(v["endpoint"], "https://api.honeycomb.io/v1/traces");
        assert!(v.get("otlp_http").is_none(), "kind block must not nest");
    }

    const VALID_SLS: &str = r#"{
        "name": "sls-prod",
        "enabled": true,
        "kind": "aliyun_sls",
        "endpoint": "ap-southeast-3.log.aliyuncs.com",
        "project": "aisix-obs",
        "logstore": "request-events",
        "credential_ref": "sls-prod"
    }"#;

    #[test]
    fn deserialises_aliyun_sls() {
        let e: ObservabilityExporter = serde_json::from_str(VALID_SLS).unwrap();
        assert_eq!(e.name, "sls-prod");
        assert!(e.enabled);
        match &e.kind {
            ExporterKind::AliyunSls(c) => {
                assert_eq!(c.endpoint, "ap-southeast-3.log.aliyuncs.com");
                assert_eq!(c.project, "aisix-obs");
                assert_eq!(c.logstore, "request-events");
                assert_eq!(c.credential_ref, "sls-prod");
                // Content capture is off by default (privacy-preserving).
                assert_eq!(c.content_mode, SlsContentMode::MetadataOnly);
                assert_eq!(c.content_max_bytes, 128 * 1024);
            }
            other => panic!("expected aliyun_sls, got {other:?}"),
        }
    }

    #[test]
    fn aliyun_sls_opts_into_full_content_capture() {
        let json = r#"{
            "name": "sls-content",
            "kind": "aliyun_sls",
            "endpoint": "ap-southeast-3.log.aliyuncs.com",
            "project": "p",
            "logstore": "l",
            "credential_ref": "r",
            "content_mode": "full",
            "content_max_bytes": 4096
        }"#;
        let e: ObservabilityExporter = serde_json::from_str(json).unwrap();
        match &e.kind {
            ExporterKind::AliyunSls(c) => {
                assert_eq!(c.content_mode, SlsContentMode::Full);
                assert_eq!(c.content_max_bytes, 4096);
            }
            other => panic!("expected aliyun_sls, got {other:?}"),
        }
    }

    #[test]
    fn aliyun_sls_round_trips_flat() {
        let e: ObservabilityExporter = serde_json::from_str(VALID_SLS).unwrap();
        let v = serde_json::to_value(&e).unwrap();
        assert_eq!(v["kind"], "aliyun_sls");
        assert_eq!(v["project"], "aisix-obs");
        assert_eq!(v["credential_ref"], "sls-prod");
        assert!(v.get("aliyun_sls").is_none(), "kind block must not nest");
    }

    #[test]
    fn rejects_plaintext_credentials_in_config() {
        // The AccessKey must NEVER be a config field — only a
        // `credential_ref`. The closed kind branch in the strict schema
        // rejects any attempt to smuggle a plaintext key in; on the read
        // path the field is ignored, never consumed as a credential.
        for key in ["access_key_secret", "access_key_id", "ak", "sk"] {
            let v: serde_json::Value = serde_json::from_str(&format!(
                r#"{{"name":"x","kind":"aliyun_sls","endpoint":"ap-southeast-3.log.aliyuncs.com","project":"p","logstore":"l","credential_ref":"r","{key}":"AKIASECRET"}}"#
            ))
            .unwrap();
            assert!(
                crate::models::validate_observability_exporter(&v).is_err(),
                "plaintext credential field `{key}` must be rejected"
            );
            let e: ObservabilityExporter = serde_json::from_value(v).unwrap();
            assert!(
                !serde_json::to_string(&e).unwrap().contains("AKIASECRET"),
                "plaintext credential field `{key}` must not be retained"
            );
        }
    }

    const VALID_OBJECT_STORE: &str = r#"{
        "name": "acme-s3-events",
        "enabled": true,
        "kind": "object_store",
        "provider": "s3",
        "bucket": "acme-aisix-events",
        "prefix": "ai-gateway",
        "region": "us-east-1",
        "compression": "gzip",
        "credential_ref": "acme-s3"
    }"#;

    #[test]
    fn deserialises_object_store() {
        let e: ObservabilityExporter = serde_json::from_str(VALID_OBJECT_STORE).unwrap();
        assert_eq!(e.name, "acme-s3-events");
        assert!(e.enabled);
        match &e.kind {
            ExporterKind::ObjectStore(c) => {
                assert_eq!(c.provider, ObjectStoreProvider::S3);
                assert_eq!(c.bucket, "acme-aisix-events");
                assert_eq!(c.prefix, "ai-gateway");
                assert_eq!(c.region.as_deref(), Some("us-east-1"));
                assert_eq!(c.compression, ObjectStoreCompression::Gzip);
                assert_eq!(c.credential_ref, "acme-s3");
            }
            other => panic!("expected object_store, got {other:?}"),
        }
    }

    #[test]
    fn object_store_defaults_compression_to_gzip_and_omits_optionals() {
        // gcs with no region/endpoint/compression — defaults + Options apply.
        let e: ObservabilityExporter = serde_json::from_str(
            r#"{"name":"x","kind":"object_store","provider":"gcs","bucket":"b","prefix":"p","credential_ref":"r"}"#,
        )
        .unwrap();
        match &e.kind {
            ExporterKind::ObjectStore(c) => {
                assert_eq!(c.provider, ObjectStoreProvider::Gcs);
                assert_eq!(c.compression, ObjectStoreCompression::Gzip);
                assert!(c.region.is_none());
                assert!(c.endpoint.is_none());
            }
            other => panic!("expected object_store, got {other:?}"),
        }
    }

    #[test]
    fn object_store_round_trips_flat() {
        let e: ObservabilityExporter = serde_json::from_str(VALID_OBJECT_STORE).unwrap();
        let v = serde_json::to_value(&e).unwrap();
        // Flat wire — kind tag + fields at the top level, never nested.
        assert_eq!(v["kind"], "object_store");
        assert_eq!(v["provider"], "s3");
        assert_eq!(v["bucket"], "acme-aisix-events");
        assert_eq!(v["credential_ref"], "acme-s3");
        assert!(v.get("object_store").is_none(), "kind block must not nest");
    }

    #[test]
    fn object_store_auth_mode_defaults_and_cloud_identity() {
        // Absent auth_mode → credential_ref (back-compat default).
        let e: ObservabilityExporter = serde_json::from_str(VALID_OBJECT_STORE).unwrap();
        match &e.kind {
            ExporterKind::ObjectStore(c) => {
                assert_eq!(c.auth_mode, ObjectStoreAuthMode::CredentialRef);
            }
            other => panic!("expected object_store, got {other:?}"),
        }
        // cloud_identity deserializes and credential_ref may be omitted.
        let e: ObservabilityExporter = serde_json::from_str(
            r#"{"name":"x","kind":"object_store","provider":"s3","bucket":"b","prefix":"p","auth_mode":"cloud_identity"}"#,
        )
        .unwrap();
        match &e.kind {
            ExporterKind::ObjectStore(c) => {
                assert_eq!(c.auth_mode, ObjectStoreAuthMode::CloudIdentity);
                assert_eq!(c.credential_ref, "");
            }
            other => panic!("expected object_store, got {other:?}"),
        }
        // An empty credential_ref is omitted on the wire (skip_serializing_if),
        // so a keyless config never carries an empty key reference.
        let v = serde_json::to_value(&e).unwrap();
        assert_eq!(v["auth_mode"], "cloud_identity");
        assert!(
            v.get("credential_ref").is_none(),
            "empty credential_ref must be omitted under cloud_identity, got {v}"
        );
    }

    #[test]
    fn rejects_plaintext_credentials_in_object_store_config() {
        // Cloud keys must NEVER be config fields — only `credential_ref`.
        // The closed kind branch in the strict schema rejects any smuggled
        // plaintext secret; on the read path it is ignored, never consumed.
        for key in [
            "access_key_id",
            "secret_access_key",
            "sas_token",
            "service_account_json",
        ] {
            let v: serde_json::Value = serde_json::from_str(&format!(
                r#"{{"name":"x","kind":"object_store","provider":"s3","bucket":"b","prefix":"p","credential_ref":"r","{key}":"PLAINTEXT"}}"#
            ))
            .unwrap();
            assert!(
                crate::models::validate_observability_exporter(&v).is_err(),
                "plaintext credential field `{key}` must be rejected"
            );
            let e: ObservabilityExporter = serde_json::from_value(v).unwrap();
            assert!(
                !serde_json::to_string(&e).unwrap().contains("PLAINTEXT"),
                "plaintext credential field `{key}` must not be retained"
            );
        }
    }

    const VALID_DATADOG: &str = r#"{
        "name": "datadog-prod",
        "enabled": true,
        "kind": "datadog",
        "site": "datadoghq.com",
        "credential_ref": "datadog-prod",
        "service": "ai-gateway"
    }"#;

    #[test]
    fn deserialises_datadog() {
        let e: ObservabilityExporter = serde_json::from_str(VALID_DATADOG).unwrap();
        assert_eq!(e.name, "datadog-prod");
        assert!(e.enabled);
        match &e.kind {
            ExporterKind::Datadog(c) => {
                assert_eq!(c.site, "datadoghq.com");
                assert_eq!(c.credential_ref, "datadog-prod");
                assert_eq!(c.service, "ai-gateway");
                // ddsource defaults; tags empty.
                assert_eq!(c.ddsource, "aisix-ai-gateway");
                assert!(c.tags.is_empty());
                // Content capture is off by default (privacy-preserving).
                assert_eq!(c.content_mode, SlsContentMode::MetadataOnly);
                assert_eq!(c.content_max_bytes, 128 * 1024);
            }
            other => panic!("expected datadog, got {other:?}"),
        }
    }

    #[test]
    fn datadog_opts_into_full_content_capture_and_tags() {
        let json = r#"{
            "name": "datadog-content",
            "kind": "datadog",
            "site": "datadoghq.eu",
            "credential_ref": "r",
            "service": "ai-gateway",
            "ddsource": "custom-source",
            "tags": ["team:platform", "tier:prod"],
            "content_mode": "full",
            "content_max_bytes": 4096
        }"#;
        let e: ObservabilityExporter = serde_json::from_str(json).unwrap();
        match &e.kind {
            ExporterKind::Datadog(c) => {
                assert_eq!(c.site, "datadoghq.eu");
                assert_eq!(c.ddsource, "custom-source");
                assert_eq!(c.tags, vec!["team:platform", "tier:prod"]);
                assert_eq!(c.content_mode, SlsContentMode::Full);
                assert_eq!(c.content_max_bytes, 4096);
            }
            other => panic!("expected datadog, got {other:?}"),
        }
    }

    #[test]
    fn datadog_round_trips_flat() {
        let e: ObservabilityExporter = serde_json::from_str(VALID_DATADOG).unwrap();
        let v = serde_json::to_value(&e).unwrap();
        // Flat wire — kind tag + fields at the top level, never nested.
        assert_eq!(v["kind"], "datadog");
        assert_eq!(v["site"], "datadoghq.com");
        assert_eq!(v["credential_ref"], "datadog-prod");
        assert_eq!(v["service"], "ai-gateway");
        assert!(v.get("datadog").is_none(), "kind block must not nest");
    }

    #[test]
    fn rejects_plaintext_api_key_in_datadog_config() {
        // The Datadog API key must NEVER be a config field — only a
        // `credential_ref`. The closed kind branch in the strict schema
        // rejects any attempt to smuggle a plaintext key in; on the read
        // path it is ignored, never consumed as a credential.
        for key in ["api_key", "apikey", "dd_api_key", "key"] {
            let v: serde_json::Value = serde_json::from_str(&format!(
                r#"{{"name":"x","kind":"datadog","site":"datadoghq.com","credential_ref":"r","service":"s","{key}":"DDSECRET"}}"#
            ))
            .unwrap();
            assert!(
                crate::models::validate_observability_exporter(&v).is_err(),
                "plaintext credential field `{key}` must be rejected"
            );
            let e: ObservabilityExporter = serde_json::from_value(v).unwrap();
            assert!(
                !serde_json::to_string(&e).unwrap().contains("DDSECRET"),
                "plaintext credential field `{key}` must not be retained"
            );
        }
    }
}
