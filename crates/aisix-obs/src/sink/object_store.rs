//! Object-storage sink — ONE implementation covering S3 / GCS / Azure Blob
//! (and S3-compatible MinIO / Cloudflare R2) behind the `object_store`
//! crate's single `ObjectStore` trait. The sink is written **once**: only
//! [`build_object_store_sink`] is provider-specific (it picks the right builder,
//! which owns SigV4 / GCS OAuth / Azure shared-key signing). Everything
//! else — NDJSON encoding, gzip, the partitioned object key, error
//! classification — is shared across all three backends.
//!
//! A batch becomes ONE object: the records are serialized to NDJSON (one
//! [`SinkRecord`] per line, metadata only — the fan-out attaches captured
//! content to no object-storage exporter, see `content_record`), optionally
//! gzipped, and `put` under a **content-addressed** key
//! `…/dt=YYYY-MM-DD/hh=HH/<sha256(body)[..32]>.ndjson[.gz]`. The content
//! address makes an *in-process* retry reuse the **same** key (the pipeline
//! retries the same batch on a transient error), so a downstream Snowpipe /
//! Auto Loader dedups that retry by filename and does not double-load — the
//! load-bearing property in AISIX-Cloud#689 §8. This is at-least-once across a
//! DP restart (a re-batch yields a new key); restart-stable `FileSequence`
//! markers and org/env partitioning are tracked as follow-ups.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use object_store::aws::AmazonS3ConfigKey;
use object_store::path::Path as ObjectPath;
// `put` / `get` are on the `ObjectStoreExt` extension trait in object_store
// 0.13; `ObjectStore` itself must also be in scope for `dyn ObjectStore`.
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use sha2::{Digest, Sha256};

use aisix_core::models::observability_exporter::{
    ObjectStoreAuthMode, ObjectStoreCompression, ObjectStoreConfig, ObjectStoreProvider,
};

use super::{
    BatchUnit, ErrorRedactor, EventBatch, IdempotencyMarker, IdempotencyScheme, ObservabilitySink,
    OrderingScope, SinkAck, SinkCapabilities, SinkError, SinkHealth, SinkResult,
};

/// Cap on a masked error-detail string surfaced to logs / health.
// Wide enough that a bucket URL (~180 chars for a partitioned object key)
// leaves room for the error source chain behind it.
const DETAIL_MAX_CHARS: usize = 500;

/// A delivery target for one object-storage bucket (any provider).
pub struct ObjectStoreSink {
    name: String,
    /// Provider-agnostic backend handle, built by [`build_object_store_sink`].
    store: Arc<dyn ObjectStore>,
    sse_store: Option<Arc<dyn ObjectStore>>,
    /// Key prefix the partition path is appended to.
    prefix: String,
    compression: ObjectStoreCompression,
    redactor: ErrorRedactor,
}

impl ObjectStoreSink {
    /// Build a sink over an already-constructed backend. Production goes
    /// through [`build_object_store_sink`] to make the `store`; tests pass an
    /// `InMemory` / `LocalFileSystem` store directly.
    pub fn new(
        name: impl Into<String>,
        store: Arc<dyn ObjectStore>,
        prefix: impl Into<String>,
        compression: ObjectStoreCompression,
    ) -> Self {
        Self {
            name: name.into(),
            store,
            sse_store: None,
            prefix: prefix.into(),
            compression,
            redactor: ErrorRedactor::default(),
        }
    }

    /// Declare the credentials the backend was built with, so
    /// the pipeline keeps them out of this sink's delivery errors.
    pub fn with_error_redactor(mut self, redactor: ErrorRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Serialize a batch to (optionally gzipped) NDJSON bytes — the object
    /// body. One line per record; opt-in `content` rides along when present,
    /// and is absent on the default metadata-only path.
    fn encode(&self, batch: &EventBatch) -> Result<Vec<u8>, SinkError> {
        let mut ndjson = Vec::with_capacity(batch.len() * 512);
        for record in &batch.records {
            serde_json::to_writer(&mut ndjson, record.as_ref())
                .map_err(|e| SinkError::Permanent(format!("object_store: ndjson encode: {e}")))?;
            ndjson.push(b'\n');
        }
        match self.compression {
            ObjectStoreCompression::None => Ok(ndjson),
            ObjectStoreCompression::Gzip => gzip(&ndjson),
        }
    }

    /// Content-addressed object key. Deterministic in `(body, occurred_at)`,
    /// so a retried batch maps to the same key (idempotent put + downstream
    /// filename dedup). The `dt`/`hh` Hive partitions come from the first
    /// record's event time, so they too are stable across a retry.
    fn object_key(&self, body: &[u8], occurred_at: &str) -> String {
        let (date, hour) = partition(occurred_at);
        let digest = sha256_hex16(body);
        let ext = match self.compression {
            ObjectStoreCompression::Gzip => "ndjson.gz",
            ObjectStoreCompression::None => "ndjson",
        };
        // An empty or `.` segment names no level, and the store's own path
        // type refuses both.
        let prefix = self
            .prefix
            .split('/')
            .filter(|segment| !matches!(*segment, "" | "."))
            .collect::<Vec<_>>()
            .join("/");
        if prefix.is_empty() {
            format!("dt={date}/hh={hour}/{digest}.{ext}")
        } else {
            format!("{prefix}/dt={date}/hh={hour}/{digest}.{ext}")
        }
    }

    /// Write one object holding `batch`, whose records share a partition.
    async fn put(&self, batch: &EventBatch) -> Result<(), SinkError> {
        let body = self.encode(batch)?;
        let occurred_at = batch
            .records
            .first()
            .map(|r| r.usage.occurred_at.as_str())
            .unwrap_or("");
        let key = self.object_key(&body, occurred_at);
        let path = ObjectPath::parse(&key)
            .map_err(|e| SinkError::Permanent(format!("object_store: bad key {key}: {e}")))?;

        let store = if batch
            .records
            .iter()
            .any(|record| record.sse_wire_bytes() > 0)
        {
            self.sse_store.as_ref().unwrap_or(&self.store)
        } else {
            &self.store
        };
        match store.put(&path, PutPayload::from(body)).await {
            Ok(_) => Ok(()),
            Err(e) => Err(map_object_store_err(e)),
        }
    }
}

#[async_trait]
impl ObservabilitySink for ObjectStoreSink {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> SinkCapabilities {
        SinkCapabilities {
            // At-least-once. Content-addressed keys let a downstream loader
            // dedup an *in-process* pipeline retry by filename (same batch →
            // same body → same key), but this is NOT a restart-stable monotonic
            // sequence: a re-batch after a DP restart yields a new key. So it
            // declares `None` (like the SLS sink) until real `FileSequence`
            // markers land (follow-up) — don't overstate the guarantee here.
            idempotency: IdempotencyScheme::None,
            // One object per flush; no cross-object ordering requirement.
            ordering: OrderingScope::None,
            batch_unit: BatchUnit::Both,
            // Bounds what one flush encodes and compresses in memory.
            max_batch_bytes: Some(32 * 1024 * 1024),
            // The object uploads whole or is retried whole.
            supports_partial_batch: false,
            supports_streaming_ingest: false,
        }
    }

    async fn append_batch(&self, batch: &EventBatch, _marker: &IdempotencyMarker) -> SinkResult {
        if batch.is_empty() {
            return Ok(SinkAck::default());
        }
        // A batch that crosses the hour is one object per partition. The keys
        // are content-addressed, so a retry after one of them failed writes
        // the others onto themselves.
        let mut partitions: std::collections::BTreeMap<_, Vec<_>> = Default::default();
        for record in &batch.records {
            partitions
                .entry(partition(&record.usage.occurred_at))
                .or_default()
                .push(Arc::clone(record));
        }
        for records in partitions.into_values() {
            self.put(&EventBatch::new(records)).await?;
        }
        Ok(SinkAck {
            accepted: batch.len(),
            ..SinkAck::default()
        })
    }

    async fn healthcheck(&self) -> SinkHealth {
        // A real connectivity probe (and the CP "test connection" affordance)
        // lands with the health surface; until then delivery errors surface
        // via `SinkStats::last_error` (mirrors the other sinks).
        SinkHealth::healthy()
    }

    fn error_redactor(&self) -> ErrorRedactor {
        self.redactor.clone()
    }
}

/// Provider-resolved cloud credentials. The plaintext key never lives in the
/// exporter config / kine path — it is resolved DP-side from a
/// `credential_ref` (see [`resolve_object_store_credential_with`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectStoreCredentials {
    S3 {
        access_key_id: String,
        secret_access_key: String,
        session_token: Option<String>,
    },
    Gcs {
        /// Service-account JSON.
        service_account_key: String,
    },
    Azure {
        account: String,
        access_key: String,
    },
}

/// The one sink family whose client retries underneath the pipeline: the
/// `object_store` builders default to a ladder of their own that runs for
/// three minutes before the error is ever returned. Left alone, one
/// pipeline attempt could outlast most of the pipeline's whole retry
/// budget, so the two ladders would compound into a single slow one.
///
/// Bound it to the pipeline's own backoff ceiling instead: an attempt that
/// cannot get through in 30s hands the failure back, and the pipeline —
/// which is the only layer that knows about the queue behind it, the drop
/// accounting, and shutdown — decides what happens next.
fn export_retry_config() -> object_store::RetryConfig {
    object_store::RetryConfig {
        retry_timeout: Duration::from_secs(30),
        ..Default::default()
    }
}

/// HTTP client options carrying the deployment's `upstream` settings, so
/// the exporters reach an object store on the same trust and connection
/// settings the provider bridges use — an on-prem MinIO or internal
/// S3-compatible host sits behind the same enterprise CA and the same
/// LB/NAT hops the rest of the gateway's outbound traffic crosses.
///
/// Applied first in every builder chain: `with_client_options` replaces
/// the whole options value, so a later `with_allow_http` layers onto
/// this rather than the other way round.
fn upstream_client_options() -> object_store::ClientOptions {
    client_options_for(aisix_gateway::upstream_http::config())
}

/// The options themselves, over an explicit config so a test can watch a
/// value that is not also the default arrive.
///
/// `object_store`'s own defaults leave `pool_idle_timeout` unset, which
/// is reqwest's 90s idle lifetime — the value `upstream_http`'s default
/// guard rejects, because it outlives a typical hop's idle timer and the
/// pool then hands out connections the far end has already closed. Its
/// `connect_timeout` default happens to equal ours today, which is not
/// the same as honouring an operator who changed it.
///
/// `None` is the operator's "off" (config `0`), not "use whatever the
/// library defaults to" — so `connect_timeout` has to be disabled
/// explicitly or `ClientOptions` puts its own 5s back, the same trap the
/// Bedrock stack steps around. `pool_idle_timeout` has no disable entry
/// point here, so `0` leaves reqwest's 90s instead of the never-expire
/// the reqwest clients get; that is the pre-existing behaviour and the
/// conservative direction, but it is a divergence.
///
/// The three `tcp_keepalive_*` settings have no entry point on
/// `ClientOptions` at all, so they stop here — the same shape as the AWS
/// SDK stack, and worth knowing before assuming the whole `upstream`
/// block reaches this client.
fn client_options_for(
    cfg: &aisix_gateway::upstream_http::UpstreamHttpConfig,
) -> object_store::ClientOptions {
    let tls = &cfg.tls;
    let mut options = object_store::ClientOptions::new();
    if let Some(d) = cfg.pool_idle_timeout {
        options = options.with_pool_idle_timeout(d);
    }
    match cfg.connect_timeout {
        Some(d) => options = options.with_connect_timeout(d),
        None => options = options.with_connect_timeout_disabled(),
    }
    if let Some(n) = cfg.pool_max_idle_per_host {
        options = options.with_pool_max_idle_per_host(n);
    }
    // `object_store`'s client trusts the platform store only; the bundled
    // Mozilla set keeps it trusting what the gateway's other clients trust
    // on a host or image without system CA certificates.
    for root in webpki_root_certs::TLS_SERVER_ROOT_CERTS
        .iter()
        .filter_map(|der| object_store::Certificate::from_der(der).ok())
    {
        options = options.with_root_certificate(root);
    }
    if let Some(pem) = &tls.extra_ca_pem {
        // Validated at boot by `TlsSettings::load`.
        match object_store::Certificate::from_pem_bundle(pem) {
            Ok(roots) => {
                for root in roots {
                    options = options.with_root_certificate(root);
                }
            }
            Err(e) => tracing::error!(
                error = %e,
                "upstream.tls.ca_file not applied to object-store exports"
            ),
        }
    }
    if tls.client_identity.is_some() {
        tracing::warn!(
            "upstream.tls.client_cert_file does not apply to object-store exports: \
             object_store::ClientOptions takes no client certificate, so a store that \
             requires one refuses them."
        );
    }
    if !tls.verify {
        options = options.with_allow_invalid_certificates(true);
    }
    if !tls.post_quantum_key_exchange {
        tracing::warn!(
            "upstream.tls.post_quantum_key_exchange=false does not apply to object-store \
             exports: object_store::ClientOptions does not expose custom rustls key-exchange \
             group configuration, so object-store connections keep the default key-exchange groups."
        );
    }
    options
}

/// Build the provider-agnostic [`ObjectStore`] handle for a configured
/// exporter. **This is the only provider-specific code** — each arm picks the
/// matching `object_store` builder, which owns that cloud's signing. An
/// `endpoint` (S3-compatible MinIO / R2, or an emulator) is honored and HTTP
/// is allowed only for explicit `http://` endpoints.
#[cfg(test)]
fn build_object_store(
    provider: ObjectStoreProvider,
    bucket: &str,
    region: Option<&str>,
    endpoint: Option<&str>,
    creds: ObjectStoreCredentials,
) -> Result<Arc<dyn ObjectStore>, SinkError> {
    build_object_store_with_retry(
        provider,
        bucket,
        region,
        endpoint,
        &creds,
        export_retry_config(),
    )
}

/// `endpoint` with the bucket in its host, when it is an Alibaba Cloud OSS
/// endpoint without one: OSS refuses path-style requests. `None` for any other
/// endpoint. One that already names the bucket is used as it always was, which
/// keeps the objects where they are.
fn oss_bucket_endpoint(endpoint: &str, bucket: &str) -> Option<String> {
    let mut url = reqwest::Url::parse(endpoint).ok()?;
    let host = url.host_str()?;
    if !host.ends_with(".aliyuncs.com") || host.starts_with(&format!("{bucket}.")) {
        return None;
    }
    let host = format!("{bucket}.{host}");
    url.set_host(Some(&host)).ok()?;
    Some(url.as_str().trim_end_matches('/').to_string())
}

/// An AWS service's endpoint in a China region, whose DNS suffix the client
/// library does not know.
fn china_endpoint(service: &str, region: Option<&str>) -> Option<String> {
    let region = region.filter(|region| region.starts_with("cn-"))?;
    Some(format!("https://{service}.{region}.amazonaws.com.cn"))
}

fn build_object_store_with_retry(
    provider: ObjectStoreProvider,
    bucket: &str,
    region: Option<&str>,
    endpoint: Option<&str>,
    creds: &ObjectStoreCredentials,
    retry: object_store::RetryConfig,
) -> Result<Arc<dyn ObjectStore>, SinkError> {
    match (provider, creds) {
        (
            ObjectStoreProvider::S3,
            ObjectStoreCredentials::S3 {
                access_key_id,
                secret_access_key,
                session_token,
            },
        ) => {
            let mut b = object_store::aws::AmazonS3Builder::new()
                .with_client_options(upstream_client_options())
                .with_retry(retry)
                .with_bucket_name(bucket)
                .with_access_key_id(access_key_id)
                .with_secret_access_key(secret_access_key);
            if let Some(r) = region {
                b = b.with_region(r);
            }
            if let Some(t) = session_token {
                b = b.with_token(t);
            }
            let china = endpoint
                .is_none()
                .then(|| china_endpoint("s3", region))
                .flatten();
            if let Some(ep) = endpoint.or(china.as_deref()) {
                // S3-compatible servers (MinIO / emulators) are path-style and
                // often served over plain http.
                b = match oss_bucket_endpoint(ep, bucket) {
                    Some(ep) => b.with_endpoint(ep).with_virtual_hosted_style_request(true),
                    None => b.with_endpoint(ep).with_virtual_hosted_style_request(false),
                };
                if ep.starts_with("http://") {
                    b = b.with_allow_http(true);
                }
            }
            let store = b
                .build()
                .map_err(|e| SinkError::Permanent(format!("object_store: build s3: {e}")))?;
            Ok(Arc::new(store))
        }
        (
            ObjectStoreProvider::Gcs,
            ObjectStoreCredentials::Gcs {
                service_account_key,
            },
        ) => {
            let mut b = object_store::gcp::GoogleCloudStorageBuilder::new()
                .with_client_options(upstream_client_options())
                .with_retry(retry)
                .with_bucket_name(bucket)
                .with_service_account_key(service_account_key);
            // `endpoint` is the XML API base URL (a private endpoint) and
            // takes precedence over a `gcs_base_url` in the service-account
            // JSON. object_store uploads through the XML API, which the stock
            // fake-gcs-server image does not implement (fsouza/fake-gcs-server#331):
            // it rejects every upload, encoded object name or not. GCS's builder has no `with_allow_http`,
            // so plaintext http is enabled through its client config.
            if let Some(ep) = endpoint {
                b = b.with_base_url(ep);
                if ep.starts_with("http://") {
                    b = b.with_config(
                        object_store::gcp::GoogleConfigKey::Client(
                            object_store::ClientConfigKey::AllowHttp,
                        ),
                        "true",
                    );
                }
            }
            let store = b
                .build()
                .map_err(|e| SinkError::Permanent(format!("object_store: build gcs: {e}")))?;
            Ok(Arc::new(store))
        }
        (
            ObjectStoreProvider::AzureBlob,
            ObjectStoreCredentials::Azure {
                account,
                access_key,
            },
        ) => {
            let mut b = object_store::azure::MicrosoftAzureBuilder::new()
                .with_client_options(upstream_client_options())
                .with_retry(retry)
                .with_container_name(bucket)
                .with_account(account)
                .with_access_key(access_key);
            if let Some(ep) = endpoint {
                if ep.starts_with("http://") {
                    b = b.with_allow_http(true);
                }
                b = b.with_endpoint(ep.to_string());
            }
            let store = b
                .build()
                .map_err(|e| SinkError::Permanent(format!("object_store: build azure: {e}")))?;
            Ok(Arc::new(store))
        }
        // Provider / credential kind mismatch — a wiring bug at the call site.
        (provider, _) => Err(SinkError::Permanent(format!(
            "object_store: credentials do not match provider {provider:?}"
        ))),
    }
}

/// Build the backend using the DP host's OWN attached cloud identity, with no
/// static keys ("cloud identity" auth). **S3** uses the AWS default credential
/// chain via [`object_store::aws::AmazonS3Builder::from_env`] (env / EKS IRSA
/// web-identity / ECS task role / EC2 instance profile); a custom `endpoint`
/// is rejected for S3, since ambient credentials require the provider's
/// metadata service. **GCS** uses
/// Application Default Credentials (GKE Workload Identity / GCE metadata) by
/// constructing the builder with no service-account key; a custom `endpoint`
/// is rejected for GCS too, as the control plane does. **Azure** is not
/// supported here — its managed identity still needs a non-secret account name
/// the keyless config does not carry; cp-api rejects that combination at create
/// time, and this arm returns a clear permanent error as a backstop.
#[cfg(test)]
fn build_object_store_ambient(
    provider: ObjectStoreProvider,
    bucket: &str,
    region: Option<&str>,
    endpoint: Option<&str>,
) -> Result<Arc<dyn ObjectStore>, SinkError> {
    build_object_store_ambient_with_retry(provider, bucket, region, endpoint, export_retry_config())
}

fn build_object_store_ambient_with_retry(
    provider: ObjectStoreProvider,
    bucket: &str,
    region: Option<&str>,
    endpoint: Option<&str>,
    retry: object_store::RetryConfig,
) -> Result<Arc<dyn ObjectStore>, SinkError> {
    match provider {
        ObjectStoreProvider::S3 => {
            // Ambient AWS credentials come from the instance metadata service
            // (IMDS / IRSA / ECS task role), which only the provider's native
            // endpoint exposes. A custom endpoint means an S3-compatible host
            // (MinIO / R2 / OSS) with no cloud IAM identity, so fail fast with a
            // clear permanent error instead of building a sink that fails soft
            // on every delivery. (cp-api also rejects this at create time.)
            if endpoint.is_some() {
                return Err(SinkError::Permanent(
                    "object_store: cloud_identity for s3 does not support a custom \
                     endpoint (ambient AWS credentials require the provider's \
                     metadata service); use credential_ref for S3-compatible hosts"
                        .to_string(),
                ));
            }
            let mut b = object_store::aws::AmazonS3Builder::from_env()
                .with_client_options(upstream_client_options())
                .with_retry(retry)
                .with_bucket_name(bucket);
            if let Some(r) = region {
                b = b.with_region(r);
            }
            // The environment's own endpoints win.
            for (key, service) in [
                (AmazonS3ConfigKey::Endpoint, "s3"),
                (AmazonS3ConfigKey::StsEndpoint, "sts"),
            ] {
                let region = b.get_config_value(&AmazonS3ConfigKey::Region);
                let china = china_endpoint(service, region.as_deref());
                if let (Some(url), None) = (china, b.get_config_value(&key)) {
                    b = b.with_config(key, url);
                }
            }
            let store = b.build().map_err(|e| {
                SinkError::Permanent(format!("object_store: build s3 (cloud identity): {e}"))
            })?;
            Ok(Arc::new(store))
        }
        ObjectStoreProvider::Gcs => {
            // Refused like S3, and as the control plane refuses it for every
            // provider: a custom base URL is only reachable with a
            // credential_ref service account.
            if endpoint.is_some() {
                return Err(SinkError::Permanent(
                    "object_store: cloud_identity for gcs does not support a custom \
                     endpoint; use credential_ref"
                        .to_string(),
                ));
            }
            // No service-account key set → `object_store` sources Application
            // Default Credentials (GKE Workload Identity / GCE metadata).
            let store = object_store::gcp::GoogleCloudStorageBuilder::new()
                .with_client_options(upstream_client_options())
                .with_retry(retry)
                .with_bucket_name(bucket)
                .build()
                .map_err(|e| {
                    SinkError::Permanent(format!("object_store: build gcs (cloud identity): {e}"))
                })?;
            Ok(Arc::new(store))
        }
        ObjectStoreProvider::AzureBlob => Err(SinkError::Permanent(
            "object_store: cloud_identity auth is not supported for azure_blob \
             (managed identity needs a non-secret account name the keyless config \
             does not carry); use credential_ref"
                .to_string(),
        )),
    }
}

/// Build the ready-to-run sink for a configured `object_store` exporter:
/// resolve credentials from the DP's local env, construct the backend, and
/// wrap it in an [`ObjectStoreSink`]. If credentials are missing or the
/// backend cannot be built, return a sink that reports the reason on every
/// delivery (and as unhealthy), so the failure surfaces on the exporter-health
/// panel rather than silently dropping events — mirroring the SLS path's
/// "missing creds → auth error, not a silent drop" rule.
pub fn build_object_store_sink(
    name: String,
    cfg: &ObjectStoreConfig,
    sse_raw: bool,
) -> Arc<dyn ObservabilitySink> {
    build_object_store_sink_with(name, cfg, sse_raw, |k| std::env::var(k).ok())
}

/// [`build_object_store_sink`], parameterized over the credential source.
fn build_object_store_sink_with(
    name: String,
    cfg: &ObjectStoreConfig,
    sse_raw: bool,
    lookup: impl Fn(&str) -> Option<String>,
) -> Arc<dyn ObservabilitySink> {
    let mut redactor = ErrorRedactor::default();
    let creds = match cfg.auth_mode {
        ObjectStoreAuthMode::CredentialRef => {
            let Some(creds) =
                resolve_object_store_credential_with(cfg.provider, &cfg.credential_ref, lookup)
            else {
                return Arc::new(BrokenSink::new(
                    name,
                    format!(
                        "object_store: no credentials resolved for credential_ref {:?}",
                        cfg.credential_ref
                    ),
                    redactor,
                ));
            };
            redactor = match &creds {
                ObjectStoreCredentials::S3 {
                    secret_access_key,
                    session_token,
                    ..
                } => redactor
                    .secret(secret_access_key)
                    .secret(session_token.as_deref().unwrap_or_default()),
                ObjectStoreCredentials::Gcs {
                    service_account_key,
                } => redactor.secret(service_account_key),
                ObjectStoreCredentials::Azure { access_key, .. } => redactor.secret(access_key),
            };
            Some(creds)
        }
        ObjectStoreAuthMode::CloudIdentity => None,
    };
    let build = |retry| match &creds {
        Some(creds) => build_object_store_with_retry(
            cfg.provider,
            &cfg.bucket,
            cfg.region.as_deref(),
            cfg.endpoint.as_deref(),
            creds,
            retry,
        ),
        None => build_object_store_ambient_with_retry(
            cfg.provider,
            &cfg.bucket,
            cfg.region.as_deref(),
            cfg.endpoint.as_deref(),
            retry,
        ),
    };
    let stores = build(export_retry_config()).and_then(|ordinary| {
        // Every retry of an SSE payload must pass the pipeline's live
        // exporter and expiry check before it encodes the next PUT.
        let sse = sse_raw
            .then(|| {
                build(object_store::RetryConfig {
                    max_retries: 0,
                    ..export_retry_config()
                })
            })
            .transpose()?;
        Ok((ordinary, sse))
    });
    match stores {
        Ok((store, sse_store)) => {
            let mut sink = ObjectStoreSink::new(name, store, cfg.prefix.clone(), cfg.compression)
                .with_error_redactor(redactor);
            sink.sse_store = sse_store;
            Arc::new(sink)
        }
        Err(e) => Arc::new(BrokenSink::new(name, e.to_string(), redactor)),
    }
}

/// A placeholder for an exporter that could not be constructed (missing
/// credentials / un-buildable backend). It never drops silently: every
/// delivery fails permanently with the reason — recorded by the pipeline as
/// `last_error` and shown on the health panel.
struct BrokenSink {
    name: String,
    reason: String,
    redactor: ErrorRedactor,
}

impl BrokenSink {
    fn new(name: impl Into<String>, reason: impl Into<String>, redactor: ErrorRedactor) -> Self {
        Self {
            name: name.into(),
            reason: reason.into(),
            redactor,
        }
    }
}

#[async_trait]
impl ObservabilitySink for BrokenSink {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> SinkCapabilities {
        SinkCapabilities {
            idempotency: IdempotencyScheme::None,
            ordering: OrderingScope::None,
            batch_unit: BatchUnit::Records,
            max_batch_bytes: None,
            supports_partial_batch: false,
            supports_streaming_ingest: false,
        }
    }

    async fn append_batch(&self, _batch: &EventBatch, _marker: &IdempotencyMarker) -> SinkResult {
        Err(SinkError::Permanent(self.reason.clone()))
    }

    async fn healthcheck(&self) -> SinkHealth {
        SinkHealth::unhealthy(self.redactor.redact(&self.reason))
    }

    fn error_redactor(&self) -> ErrorRedactor {
        self.redactor.clone()
    }
}

/// Resolve an exporter's `credential_ref` to provider credentials from the
/// DP's local environment. The plaintext key never travels on the kine path
/// (the control plane stores only the reference), so the DP looks it up where
/// it runs — mirroring `resolve_sls_credential`. Env keys are
/// `OBJSTORE_CRED_<SLUG>_<FIELD>`, where `<SLUG>` upper-cases the ref with
/// non-alphanumerics folded to `_` (the `OBJSTORE_` prefix is deliberately
/// not `AISIX_`, which the config loader owns). Returns `None` when a required
/// field is unset/blank — the caller surfaces a delivery-health auth error
/// rather than building a half-credentialed client.
///
/// Parameterized over the variable source so it is testable without
/// mutating the process environment.
fn resolve_object_store_credential_with(
    provider: ObjectStoreProvider,
    credential_ref: &str,
    lookup: impl Fn(&str) -> Option<String>,
) -> Option<ObjectStoreCredentials> {
    let slug: String = credential_ref
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect();
    let get = |field: &str| -> Option<String> {
        lookup(&format!("OBJSTORE_CRED_{slug}_{field}"))
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    match provider {
        ObjectStoreProvider::S3 => Some(ObjectStoreCredentials::S3 {
            access_key_id: get("AWS_ACCESS_KEY_ID")?,
            secret_access_key: get("AWS_SECRET_ACCESS_KEY")?,
            session_token: get("AWS_SESSION_TOKEN"),
        }),
        ObjectStoreProvider::Gcs => Some(ObjectStoreCredentials::Gcs {
            service_account_key: get("GCS_SERVICE_ACCOUNT_KEY")?,
        }),
        ObjectStoreProvider::AzureBlob => Some(ObjectStoreCredentials::Azure {
            account: get("AZURE_ACCOUNT")?,
            access_key: get("AZURE_ACCESS_KEY")?,
        }),
    }
}

/// gzip a byte slice (RFC 1952). Permanent on the rare encode failure.
fn gzip(data: &[u8]) -> Result<Vec<u8>, SinkError> {
    use std::io::Write as _;
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(data)
        .and_then(|_| enc.finish())
        .map_err(|e| SinkError::Permanent(format!("object_store: gzip: {e}")))
}

/// First 16 bytes of SHA-256, hex-encoded (32 chars) — the content address.
fn sha256_hex16(body: &[u8]) -> String {
    let digest = Sha256::digest(body);
    hex::encode(&digest[..16])
}

/// `(date, hour)` Hive partition from an RFC-3339 timestamp (the record's
/// `occurred_at`), normalised to UTC. Falls back to `unknown` when the
/// timestamp is absent/unparseable, so the key stays deterministic.
fn partition(occurred_at: &str) -> (String, String) {
    match chrono::DateTime::parse_from_rfc3339(occurred_at) {
        Ok(dt) => {
            let utc = dt.with_timezone(&chrono::Utc);
            (
                utc.format("%Y-%m-%d").to_string(),
                utc.format("%H").to_string(),
            )
        }
        Err(_) => ("unknown".to_string(), "00".to_string()),
    }
}

/// Map an `object_store` error to the pipeline's retry/permanent decision.
/// Auth, missing-bucket and unsupported-operation errors are permanent (a
/// retry fails the same way), and so is any other 4xx the store answered
/// except 408 / 429 — the classification every HTTP sink shares — or a
/// redirect to where the bucket really is. Transport
/// failures, 5xx, 408 and 429 are transient. The detail is length-capped; the
/// crate does not echo secrets in error text.
fn map_object_store_err(e: object_store::Error) -> SinkError {
    use object_store::Error as E;
    // The full source chain, not just the outer Display: object_store's
    // retry error stops at "Error performing PUT <url>" and keeps the
    // connect/DNS/TLS cause — and the response status — in `source()`.
    let chain = super::error_chain(&e);
    let detail = truncate(&chain);
    match e {
        E::PermissionDenied { .. }
        | E::Unauthenticated { .. }
        | E::NotFound { .. }
        | E::NotSupported { .. }
        | E::NotImplemented { .. }
        | E::InvalidPath { .. }
        | E::UnknownConfigurationKey { .. } => SinkError::Permanent(detail),
        // The bucket's region or the endpoint is wrong, and the client does not
        // follow the redirect to the right one. A 307 passes: S3 answers it
        // while a new bucket's name is still spreading.
        _ if chain.contains("Received redirect without LOCATION") => SinkError::Permanent(detail),
        _ => match response_status(&chain) {
            Some(status) if matches!(status.as_u16(), 301 | 308) => SinkError::Permanent(detail),
            Some(status)
                if status.is_client_error()
                    && !super::is_retryable_status(status)
                    && !TRANSIENT_4XX_CODES.iter().any(|code| chain.contains(code)) =>
            {
                SinkError::Permanent(detail)
            }
            _ => SinkError::Transient(detail),
        },
    }
}

/// S3 error codes that arrive on a 4xx but clear on retry: the store timed
/// out reading a slow upload (400), or a conflicting operation on the bucket
/// was still in progress (409). The rest come from STS while it exchanges a
/// web identity token: throttling, or an identity provider it could not reach.
const TRANSIENT_4XX_CODES: &[&str] = &[
    "<Code>RequestTimeout</Code>",
    "<Code>OperationAborted</Code>",
    "<Code>IDPCommunicationError</Code>",
    "<Code>Throttling</Code>",
    "<Code>ThrottlingException</Code>",
];

/// How object_store renders a non-2xx response in its error chain.
const RESPONSE_STATUS_MARKER: &str = "Server returned non-2xx status code: ";

/// The HTTP status an object_store error chain reports, if it reports one.
///
/// Read from the text because the status lives in a retry error type that
/// object_store does not export. The `rejected_put_*` tests drive a real store
/// against a receiver answering 400, so an object_store upgrade that renders
/// the status differently fails them rather than silently turning every 4xx
/// back into a retry.
fn response_status(chain: &str) -> Option<reqwest::StatusCode> {
    let rest = &chain[chain.find(RESPONSE_STATUS_MARKER)? + RESPONSE_STATUS_MARKER.len()..];
    let code = rest.get(..3)?.parse::<u16>().ok()?;
    reqwest::StatusCode::from_u16(code).ok()
}

/// Truncate a masked detail string to a bounded length for logs / health.
fn truncate(s: &str) -> String {
    s.chars().take(DETAIL_MAX_CHARS).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sink::{EventBatch, IdempotencyMarker, ObservabilitySink, SinkContent, SinkRecord};
    use crate::usage::UsageEvent;
    use futures::StreamExt;
    use object_store::memory::InMemory;
    use std::sync::Arc;

    fn event(request_id: &str) -> UsageEvent {
        UsageEvent {
            request_id: request_id.into(),
            occurred_at: "2026-05-01T12:34:56Z".into(),
            model_id: "gpt-4o".into(),
            status_code: 200,
            prompt_tokens: 5,
            completion_tokens: 7,
            ..UsageEvent::default()
        }
    }

    fn batch_of(records: Vec<SinkRecord>) -> EventBatch {
        EventBatch::new(records.into_iter().map(Arc::new).collect())
    }

    async fn list_keys(store: &Arc<dyn ObjectStore>) -> Vec<String> {
        store
            .list(None)
            .map(|m| m.unwrap().location.to_string())
            .collect::<Vec<_>>()
            .await
    }

    fn sink(store: Arc<dyn ObjectStore>, compression: ObjectStoreCompression) -> ObjectStoreSink {
        ObjectStoreSink::new("obj-test", store, "ai-gateway", compression)
    }

    /// `object_store::ClientOptions` starts from its OWN defaults, not the
    /// deployment's: it leaves `pool_idle_timeout` unset, which is
    /// reqwest's 90s idle lifetime, and its `connect_timeout` happens to
    /// equal ours today — which is not the same as honouring an operator
    /// who changed either one. Nothing else makes these exporters read
    /// the `upstream` block, and a client on budgets nobody configured
    /// works against every public bucket and fails only where the
    /// settings exist, which is to say in the customer's environment.
    ///
    /// The values below are none of the defaults on either side, so the
    /// comparison cannot pass on a coincidence.
    #[test]
    fn the_configured_upstream_connection_settings_reach_the_exporter_client_options() {
        use object_store::ClientConfigKey;

        let cfg = aisix_gateway::upstream_http::UpstreamHttpConfig {
            pool_idle_timeout: Some(std::time::Duration::from_secs(17)),
            connect_timeout: Some(std::time::Duration::from_secs(11)),
            pool_max_idle_per_host: Some(7),
            ..Default::default()
        };
        let applied = client_options_for(&cfg);
        // `ClientOptions` exposes no getters for these; `get_config_value`
        // is the only readback. Comparing against options built straight
        // from the same values keeps the assertion off its string format.
        let expected = object_store::ClientOptions::new()
            .with_pool_idle_timeout(cfg.pool_idle_timeout.unwrap())
            .with_connect_timeout(cfg.connect_timeout.unwrap())
            .with_pool_max_idle_per_host(cfg.pool_max_idle_per_host.unwrap());
        for key in [
            ClientConfigKey::PoolIdleTimeout,
            ClientConfigKey::ConnectTimeout,
            ClientConfigKey::PoolMaxIdlePerHost,
        ] {
            assert_ne!(
                expected.get_config_value(&key),
                object_store::ClientOptions::new().get_config_value(&key),
                "{key:?} was given the object_store default, so the next assertion \
                 would hold whether or not the setting was applied",
            );
            assert_eq!(
                applied.get_config_value(&key),
                expected.get_config_value(&key),
                "{key:?} did not reach the exporter client options",
            );
        }
    }

    /// The five production chains call `upstream_client_options()`, not
    /// `client_options_for`, so the tests above say nothing about the
    /// one-line join between them. Left unpinned that accessor can be
    /// reduced to a bare `ClientOptions::new()` with every guard here
    /// still green — and it would take the `upstream.tls` trust material
    /// this helper already carried down with it, which is the private-CA
    /// support the TLS matrix in the docs promises for these exporters.
    ///
    /// `PoolIdleTimeout` is the key that can carry this: no test binary
    /// calls `upstream_http::init()`, so `config()` is the 30s default,
    /// while `ClientOptions` leaves the same key unset. `ConnectTimeout`
    /// is 5s on both sides and would pin nothing.
    #[test]
    fn the_production_accessor_reads_the_process_upstream_config() {
        use object_store::ClientConfigKey;

        let key = ClientConfigKey::PoolIdleTimeout;
        let from_process_config = client_options_for(aisix_gateway::upstream_http::config());
        assert_ne!(
            from_process_config.get_config_value(&key),
            object_store::ClientOptions::new().get_config_value(&key),
            "the process config must differ from object_store's default here, \
             or the next assertion holds for a client that read neither",
        );
        assert_eq!(
            upstream_client_options().get_config_value(&key),
            from_process_config.get_config_value(&key),
            "`upstream_client_options()` must be \
             `client_options_for(upstream_http::config())`",
        );
    }

    /// `None` on these fields is the operator's "off" — `upstream_http`'s
    /// loader maps config `0` to it, and every reqwest client and the
    /// Bedrock SDK read it as unbounded. `ClientOptions` reads an unset
    /// `connect_timeout` as "use mine" and would put 5s back, so a dial
    /// the operator disabled would still be aborted, and only on the
    /// export path.
    #[test]
    fn a_disabled_connect_timeout_is_disabled_on_the_exporter_client_too() {
        use object_store::ClientConfigKey;

        let cfg = aisix_gateway::upstream_http::UpstreamHttpConfig {
            connect_timeout: None,
            ..Default::default()
        };
        // `with_connect_timeout_disabled()` clears the field, which reads
        // back as absent — distinct from the default's own 5s.
        assert_eq!(
            client_options_for(&cfg).get_config_value(&ClientConfigKey::ConnectTimeout),
            None,
            "a disabled connect timeout must not be replaced by object_store's own",
        );
        assert!(
            object_store::ClientOptions::new()
                .get_config_value(&ClientConfigKey::ConnectTimeout)
                .is_some(),
            "object_store stopped defaulting this, so the assertion above proves nothing",
        );
    }

    /// The helper only helps the chains that call it, and
    /// `with_client_options` REPLACES the whole options value — so one
    /// chain left on `object_store`'s defaults exports on the wrong
    /// trust and the wrong budgets while every test here, which hands
    /// the sink an `InMemory` store and never builds a backend, stays
    /// green.
    ///
    /// Scoped to the production half: this module's own text names all
    /// of these. The sibling scan in `aisix-gateway`'s `upstream_http`
    /// catches a chain moved to another file; this one catches a chain
    /// in this file losing the call, and a new chain added without it.
    #[test]
    fn every_exporter_builder_chain_takes_the_shared_client_options() {
        let production = include_str!("object_store.rs")
            .split_once("\n#[cfg(test)]\nmod ")
            .expect("this file has a test module")
            .0;

        let chains: usize = [
            "AmazonS3Builder::new()",
            "AmazonS3Builder::from_env()",
            "GoogleCloudStorageBuilder::new()",
            "MicrosoftAzureBuilder::new()",
        ]
        .iter()
        .map(|c| production.matches(c).count())
        .sum();
        assert_eq!(
            chains, 5,
            "the exporter backends are built in 5 chains (s3 / gcs / azure on \
             credential_ref, s3 / gcs on cloud identity); a new one needs the \
             shared client options too, then this count",
        );
        assert_eq!(
            production
                .matches("with_client_options(upstream_client_options())")
                .count(),
            chains,
            "every builder chain must take `upstream_client_options()`",
        );
        assert_eq!(
            production.matches("with_client_options(").count(),
            chains,
            "no builder chain may pass client options from anywhere else",
        );
        // Left off, a chain keeps the crate's own three-minute retry
        // ladder underneath the pipeline's, and one pipeline attempt can
        // outlast most of the pipeline's whole budget.
        assert_eq!(
            production.matches(".with_retry(retry)").count(),
            chains,
            "every builder chain must use the supplied export retry policy",
        );
        assert_eq!(
            production.matches(".with_retry(").count(),
            chains,
            "no builder chain may set a retry policy from anywhere else",
        );
    }

    #[tokio::test]
    async fn writes_gzipped_ndjson_under_partitioned_content_addressed_key() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let s = sink(store.clone(), ObjectStoreCompression::Gzip);
        let ack = s
            .append_batch(
                &batch_of(vec![
                    SinkRecord::metadata_only(event("req-1")),
                    SinkRecord::metadata_only(event("req-2")),
                ]),
                &IdempotencyMarker::None,
            )
            .await
            .expect("delivery succeeds");
        assert_eq!(ack.accepted, 2);

        let keys = list_keys(&store).await;
        assert_eq!(keys.len(), 1, "one object per flush");
        let key = &keys[0];
        // Hive-partitioned, content-addressed, gzip extension.
        assert!(
            key.starts_with("ai-gateway/dt=2026-05-01/hh=12/"),
            "partitioned key: {key}"
        );
        assert!(key.ends_with(".ndjson.gz"), "gzip extension: {key}");

        // Body round-trips: gunzip → two NDJSON lines, both real events.
        let raw = store
            .get(&ObjectPath::parse(key).unwrap())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let mut gz = flate2::read::GzDecoder::new(&raw[..]);
        let mut text = String::new();
        std::io::Read::read_to_string(&mut gz, &mut text).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(first["request_id"], "req-1");
        assert_eq!(first["schema_version"], "1.0");
        // Metadata-only path carries no prompt.
        assert!(first.get("content").is_none());
    }

    #[tokio::test]
    async fn a_batch_that_crosses_the_hour_is_split_between_the_partitions() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let s = sink(store.clone(), ObjectStoreCompression::None);
        let at = |id: &str, occurred_at: &str| {
            SinkRecord::metadata_only(UsageEvent {
                occurred_at: occurred_at.into(),
                ..event(id)
            })
        };
        let batch = batch_of(vec![
            at("a", "2026-05-01T23:59:58Z"),
            at("b", "2026-05-02T00:00:01Z"),
            at("c", "2026-05-01T23:59:59Z"),
        ]);
        for _ in 0..2 {
            let ack = s.append_batch(&batch, &IdempotencyMarker::None).await;
            assert_eq!(ack.unwrap().accepted, 3);
        }

        let mut lines_by_partition = Vec::new();
        for key in list_keys(&store).await {
            let body = store.get(&ObjectPath::from(key.as_str())).await.unwrap();
            let body = String::from_utf8(body.bytes().await.unwrap().to_vec()).unwrap();
            let partition = key.rsplit_once('/').unwrap().0.to_string();
            lines_by_partition.push((partition, body.lines().count()));
        }
        lines_by_partition.sort();
        assert_eq!(
            lines_by_partition,
            [
                ("ai-gateway/dt=2026-05-01/hh=23".to_string(), 2),
                ("ai-gateway/dt=2026-05-02/hh=00".to_string(), 1),
            ]
        );
    }

    #[test]
    fn a_china_region_gets_its_own_endpoint_unless_one_is_configured() {
        let creds = ObjectStoreCredentials::S3 {
            access_key_id: "a".into(),
            secret_access_key: "s".into(),
            session_token: None,
        };
        let build = |region: &str, endpoint: Option<&str>| {
            build_object_store_with_retry(
                ObjectStoreProvider::S3,
                "b",
                Some(region),
                endpoint,
                &creds,
                export_retry_config(),
            )
            .map(|store| format!("{store:?}"))
            .unwrap()
        };
        assert!(build("cn-north-1", None).contains("https://s3.cn-north-1.amazonaws.com.cn"));
        assert!(!build("cn-north-1", Some("https://s3.example.com")).contains("amazonaws"));
        assert!(!build("us-east-1", None).contains("amazonaws.com.cn"));
        let ambient =
            build_object_store_ambient(ObjectStoreProvider::S3, "b", Some("cn-northwest-1"), None);
        let ambient = format!("{:?}", ambient.unwrap());
        assert!(
            ambient.contains("https://s3.cn-northwest-1.amazonaws.com.cn"),
            "{ambient}"
        );
    }

    #[tokio::test]
    async fn retry_of_same_batch_reuses_the_same_key() {
        // The pipeline retries the SAME batch on a transient error. The
        // content-addressed key must be identical so a downstream loader
        // dedups by filename (AISIX-Cloud#689 §8) — assert exactly one object.
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let s = sink(store.clone(), ObjectStoreCompression::Gzip);
        let b = batch_of(vec![SinkRecord::metadata_only(event("req-dup"))]);
        s.append_batch(&b, &IdempotencyMarker::None).await.unwrap();
        s.append_batch(&b, &IdempotencyMarker::None).await.unwrap();
        assert_eq!(
            list_keys(&store).await.len(),
            1,
            "a re-delivered batch overwrites the same content-addressed key"
        );
    }

    #[tokio::test]
    async fn different_content_lands_under_different_keys() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let s = sink(store.clone(), ObjectStoreCompression::Gzip);
        s.append_batch(
            &batch_of(vec![SinkRecord::metadata_only(event("a"))]),
            &IdempotencyMarker::None,
        )
        .await
        .unwrap();
        s.append_batch(
            &batch_of(vec![SinkRecord::metadata_only(event("b"))]),
            &IdempotencyMarker::None,
        )
        .await
        .unwrap();
        assert_eq!(list_keys(&store).await.len(), 2);
    }

    #[tokio::test]
    async fn compression_none_writes_plain_ndjson() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let s = sink(store.clone(), ObjectStoreCompression::None);
        s.append_batch(
            &batch_of(vec![SinkRecord::metadata_only(event("req-1"))]),
            &IdempotencyMarker::None,
        )
        .await
        .unwrap();
        let keys = list_keys(&store).await;
        assert!(
            keys[0].ends_with(".ndjson"),
            "no gzip extension: {}",
            keys[0]
        );
        let raw = store
            .get(&ObjectPath::parse(&keys[0]).unwrap())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let text = String::from_utf8(raw.to_vec()).unwrap();
        let v: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(v["request_id"], "req-1");
    }

    #[tokio::test]
    async fn opt_in_content_is_written_when_present() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let s = sink(store.clone(), ObjectStoreCompression::None);
        let rec = SinkRecord::metadata_only(event("req-c")).with_content(SinkContent {
            prompt: "what is 2+2?".into(),
            response: "4".into(),
            truncated: false,
            prompt_truncated: false,
            response_truncated: false,
            max_bytes: None,
            output: None,
        });
        s.append_batch(&batch_of(vec![rec]), &IdempotencyMarker::None)
            .await
            .unwrap();
        let keys = list_keys(&store).await;
        let raw = store
            .get(&ObjectPath::parse(&keys[0]).unwrap())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let text = String::from_utf8(raw.to_vec()).unwrap();
        let v: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(v["content"]["prompt"], "what is 2+2?");
        assert_eq!(v["content"]["response"], "4");
    }

    #[tokio::test]
    async fn empty_batch_is_a_noop() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let s = sink(store.clone(), ObjectStoreCompression::Gzip);
        let ack = s
            .append_batch(&EventBatch::default(), &IdempotencyMarker::None)
            .await
            .unwrap();
        assert_eq!(ack.accepted, 0);
        assert_eq!(list_keys(&store).await.len(), 0);
    }

    #[test]
    fn build_object_store_dispatches_s3() {
        // S3 builds offline (no connection until put); proves the S3 arm wires.
        let store = build_object_store(
            ObjectStoreProvider::S3,
            "bucket",
            Some("us-east-1"),
            Some("http://minio:9000"),
            ObjectStoreCredentials::S3 {
                access_key_id: "id".into(),
                secret_access_key: "secret".into(),
                session_token: None,
            },
        );
        assert!(store.is_ok(), "s3 build: {store:?}");
    }

    #[test]
    fn build_object_store_rejects_provider_credential_mismatch() {
        let r = build_object_store(
            ObjectStoreProvider::S3,
            "b",
            None,
            None,
            ObjectStoreCredentials::Azure {
                account: "a".into(),
                access_key: "k".into(),
            },
        );
        assert!(matches!(r, Err(SinkError::Permanent(_))));
    }

    #[test]
    fn build_object_store_ambient_dispatches_s3() {
        // Cloud-identity S3 builds offline via the AWS default credential chain
        // (from_env → IMDS / IRSA / ECS); creds are fetched lazily at request
        // time, so build() succeeds with no static keys.
        let store =
            build_object_store_ambient(ObjectStoreProvider::S3, "bucket", Some("us-east-1"), None);
        assert!(store.is_ok(), "s3 ambient build: {store:?}");
    }

    #[test]
    fn build_object_store_ambient_s3_rejects_endpoint() {
        // A custom endpoint with cloud_identity S3 is a misconfiguration:
        // ambient AWS credentials need the provider's metadata service, which an
        // S3-compatible host (MinIO / R2 / OSS) does not expose. Fail fast with
        // a clear permanent error pointing back to credential_ref.
        let r = build_object_store_ambient(
            ObjectStoreProvider::S3,
            "bucket",
            Some("us-east-1"),
            Some("https://minio.internal:9000"),
        );
        match r {
            Err(SinkError::Permanent(msg)) => {
                assert!(msg.contains("endpoint"), "msg: {msg}");
                assert!(msg.contains("credential_ref"), "msg: {msg}");
            }
            other => {
                panic!("expected Permanent error for s3 cloud_identity + endpoint, got {other:?}")
            }
        }
    }

    #[test]
    fn build_object_store_ambient_gcs_rejects_endpoint() {
        let r = build_object_store_ambient(
            ObjectStoreProvider::Gcs,
            "bucket",
            None,
            Some("https://storage-private.example.com"),
        );
        match r {
            Err(SinkError::Permanent(msg)) => {
                assert!(msg.contains("endpoint"), "msg: {msg}");
                assert!(msg.contains("credential_ref"), "msg: {msg}");
            }
            other => {
                panic!("expected Permanent error for gcs cloud_identity + endpoint, got {other:?}")
            }
        }
    }

    #[test]
    fn build_object_store_ambient_dispatches_gcs() {
        // Cloud-identity GCS builds with no service-account key → Application
        // Default Credentials at request time; build() succeeds offline.
        let store = build_object_store_ambient(ObjectStoreProvider::Gcs, "bucket", None, None);
        assert!(store.is_ok(), "gcs ambient build: {store:?}");
    }

    #[test]
    fn build_object_store_ambient_rejects_azure() {
        // Azure cloud_identity is not supported (managed identity needs a
        // non-secret account name the keyless config does not carry) — a clear
        // permanent error pointing the operator back to credential_ref.
        let r = build_object_store_ambient(ObjectStoreProvider::AzureBlob, "container", None, None);
        match r {
            Err(SinkError::Permanent(msg)) => {
                assert!(msg.contains("azure_blob"), "msg: {msg}");
                assert!(msg.contains("credential_ref"), "msg: {msg}");
            }
            other => panic!("expected Permanent error, got {other:?}"),
        }
    }

    #[test]
    fn resolve_credential_maps_ref_to_env_per_provider() {
        let store = |key: &str| match key {
            "OBJSTORE_CRED_ACME_S3_AWS_ACCESS_KEY_ID" => Some("akid".to_string()),
            "OBJSTORE_CRED_ACME_S3_AWS_SECRET_ACCESS_KEY" => Some("secret".to_string()),
            _ => None,
        };
        let c = resolve_object_store_credential_with(ObjectStoreProvider::S3, "acme-s3", store);
        assert_eq!(
            c,
            Some(ObjectStoreCredentials::S3 {
                access_key_id: "akid".into(),
                secret_access_key: "secret".into(),
                session_token: None,
            })
        );
    }

    #[test]
    fn resolve_credential_is_none_when_required_field_missing() {
        // S3 secret missing → None (never build a half-credentialed client).
        let id_only =
            |key: &str| (key == "OBJSTORE_CRED_X_AWS_ACCESS_KEY_ID").then(|| "id".to_string());
        assert_eq!(
            resolve_object_store_credential_with(ObjectStoreProvider::S3, "x", id_only),
            None
        );
        // Blank is treated as unset.
        assert_eq!(
            resolve_object_store_credential_with(ObjectStoreProvider::Gcs, "x", |_| Some(
                String::new()
            )),
            None
        );
    }

    /// A receiver that answers every PUT with `status` and the error body a
    /// GCS-compatible server sends for an upload it does not implement.
    async fn rejecting_receiver(status: u16) -> wiremock::MockServer {
        receiver_answering(
            status,
            format!(r#"{{"error":{{"code":{status},"message":"invalid uploadType"}}}}"#),
        )
        .await
    }

    async fn receiver_answering(status: u16, body: String) -> wiremock::MockServer {
        let server = wiremock::MockServer::builder().start().await;
        wiremock::Mock::given(wiremock::matchers::method("PUT"))
            .respond_with(
                wiremock::ResponseTemplate::new(status)
                    .insert_header("etag", "\"e\"")
                    .set_body_string(body),
            )
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn s3_4xx_codes_that_clear_on_retry_stay_transient() {
        for (status, code) in [
            (400u16, "RequestTimeout"),
            (409, "OperationAborted"),
            (400, "IDPCommunicationError"),
            (400, "Throttling"),
            (400, "ThrottlingException"),
        ] {
            let server = receiver_answering(
                status,
                format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?><Error><Code>{code}</Code><Message>try again</Message></Error>"),
            )
            .await;
            let sink = ObjectStoreSink::new(
                "obj-s3-retryable-4xx",
                store_at(ObjectStoreProvider::S3, &server.uri()),
                "rc",
                ObjectStoreCompression::None,
            );
            let err = sink
                .append_batch(
                    &batch_of(vec![SinkRecord::metadata_only(event("r1"))]),
                    &IdempotencyMarker::None,
                )
                .await
                .expect_err("the receiver rejects the PUT");
            assert!(err.is_transient(), "{status} {code} must be retried: {err}");
        }
    }

    fn store_at(provider: ObjectStoreProvider, endpoint: &str) -> Arc<dyn ObjectStore> {
        let creds = match provider {
            ObjectStoreProvider::S3 => ObjectStoreCredentials::S3 {
                access_key_id: "akid".into(),
                secret_access_key: "secret".into(),
                session_token: None,
            },
            ObjectStoreProvider::Gcs => ObjectStoreCredentials::Gcs {
                service_account_key: r#"{"disable_oauth":true,"client_email":"e@example.iam.gserviceaccount.com","private_key_id":"","private_key":""}"#.into(),
            },
            ObjectStoreProvider::AzureBlob => ObjectStoreCredentials::Azure {
                account: "devstoreaccount1".into(),
                access_key: "a2V5".into(),
            },
        };
        build_object_store(provider, "qabucket", None, Some(endpoint), creds)
            .expect("build store against the mock endpoint")
    }

    #[test]
    fn an_oss_endpoint_takes_the_bucket_into_its_host() {
        for (endpoint, expected) in [
            (
                "https://oss-cn-hangzhou.aliyuncs.com",
                Some("https://logs.oss-cn-hangzhou.aliyuncs.com"),
            ),
            (
                "https://s3.oss-ap-southeast-1-internal.aliyuncs.com/",
                Some("https://logs.s3.oss-ap-southeast-1-internal.aliyuncs.com"),
            ),
            ("https://logs.oss-cn-hangzhou.aliyuncs.com", None),
            ("http://minio.internal:9000", None),
            ("https://account.r2.cloudflarestorage.com", None),
            ("https://aliyuncs.com.example.com", None),
        ] {
            assert_eq!(
                oss_bucket_endpoint(endpoint, "logs").as_deref(),
                expected,
                "{endpoint}"
            );
        }
    }

    #[tokio::test]
    async fn rejected_put_4xx_is_permanent_for_every_provider() {
        for provider in [
            ObjectStoreProvider::S3,
            ObjectStoreProvider::Gcs,
            ObjectStoreProvider::AzureBlob,
        ] {
            for status in [301u16, 308, 400, 405, 413] {
                let server = rejecting_receiver(status).await;
                let sink = ObjectStoreSink::new(
                    "obj-4xx",
                    store_at(provider, &server.uri()),
                    "rc",
                    ObjectStoreCompression::None,
                );
                let err = sink
                    .append_batch(
                        &batch_of(vec![SinkRecord::metadata_only(event("r1"))]),
                        &IdempotencyMarker::None,
                    )
                    .await
                    .expect_err("the receiver rejects the PUT");
                assert!(
                    matches!(err, SinkError::Permanent(_)),
                    "{provider:?} {status} must not be retried: {err}"
                );
            }
        }
    }

    /// Credentials are read without the line break a file ends in, and one that
    /// still cannot go into a header fails its batches without ending the
    /// exporter's worker.
    #[tokio::test]
    async fn a_credential_with_a_line_break_does_not_stop_the_exporter() {
        let server = receiver_answering(200, String::new()).await;
        let cfg = ObjectStoreConfig {
            provider: ObjectStoreProvider::S3,
            bucket: "b".into(),
            prefix: "p".into(),
            region: None,
            endpoint: Some(server.uri()),
            compression: ObjectStoreCompression::None,
            auth_mode: ObjectStoreAuthMode::CredentialRef,
            credential_ref: "acme".into(),
        };
        for (access_key_id, sent, dropped) in [("akid\n", 2, 0), ("ak\nid", 0, 2)] {
            let sink =
                build_object_store_sink_with("line-break".into(), &cfg, false, |key| match key {
                    "OBJSTORE_CRED_ACME_AWS_ACCESS_KEY_ID" => Some(access_key_id.into()),
                    "OBJSTORE_CRED_ACME_AWS_SECRET_ACCESS_KEY" => Some("secret\n".into()),
                    _ => None,
                });
            let config = crate::sink::PipelineConfig {
                max_batch: 1,
                ..Default::default()
            };
            let (handle, worker) = crate::sink::SinkPipeline::new(sink, config);
            for id in ["r1", "r2"] {
                assert!(handle.try_enqueue(Arc::new(SinkRecord::metadata_only(event(id)))));
            }
            let (cancel_tx, cancel) = tokio::sync::watch::channel(None);
            cancel_tx
                .send(Some(
                    tokio::time::Instant::now() + crate::sink::DRAIN_RETRY_BUDGET,
                ))
                .unwrap();
            tokio::spawn(worker.run(cancel))
                .await
                .expect("the worker outlives its deliveries");
            let stats = handle.stats();
            assert_eq!(
                (stats.sent, stats.dropped),
                (sent, dropped),
                "{access_key_id:?}"
            );
            assert_eq!(
                stats
                    .last_error
                    .is_some_and(|e| e.contains("check the exporter's credentials")),
                dropped > 0
            );
        }
    }

    /// A receiver may echo the signing key back; the delivery error the
    /// pipeline records must not carry it, for a store built the way
    /// production builds it. The configured endpoint, userinfo included, is
    /// reported as configured.
    #[tokio::test]
    async fn delivery_errors_carry_no_configured_credential() {
        let server = receiver_answering(
            403,
            "<Error><Code>SignatureDoesNotMatch</Code>\
             <Message>key objstore-secret-key</Message></Error>"
                .to_string(),
        )
        .await;
        let cfg = ObjectStoreConfig {
            provider: ObjectStoreProvider::S3,
            bucket: "b".into(),
            prefix: "p".into(),
            region: None,
            endpoint: Some(server.uri().replace("http://", "http://obj-user:obj-pass@")),
            compression: ObjectStoreCompression::None,
            auth_mode: ObjectStoreAuthMode::CredentialRef,
            credential_ref: "acme".into(),
        };
        let sink =
            build_object_store_sink_with("obj-redact".into(), &cfg, false, |key| match key {
                "OBJSTORE_CRED_ACME_AWS_ACCESS_KEY_ID" => Some("akid".into()),
                "OBJSTORE_CRED_ACME_AWS_SECRET_ACCESS_KEY" => Some("objstore-secret-key".into()),
                _ => None,
            });
        let (handle, worker) = crate::sink::SinkPipeline::new(
            sink,
            crate::sink::PipelineConfig {
                flush_interval: std::time::Duration::from_millis(20),
                ..Default::default()
            },
        );
        let (cancel_tx, cancel) = tokio::sync::watch::channel(None);
        let run = tokio::spawn(worker.run(cancel));
        assert!(handle.try_enqueue(Arc::new(SinkRecord::metadata_only(event("r1")))));
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        let last = loop {
            if let Some(e) = handle.stats().last_error {
                break e;
            }
            assert!(tokio::time::Instant::now() < deadline, "no delivery error");
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        };
        cancel_tx
            .send(Some(
                tokio::time::Instant::now() + crate::sink::DRAIN_RETRY_BUDGET,
            ))
            .unwrap();
        run.await.unwrap();

        assert!(
            last.contains("http://obj-user:obj-pass@127.0.0.1")
                && last.contains("SignatureDoesNotMatch"),
            "the endpoint is reported as configured, with the cause: {last}"
        );
        assert!(
            !last.contains("objstore-secret-key"),
            "the secret key leaked into: {last}"
        );
    }

    #[tokio::test]
    async fn rejected_put_drops_the_batch_on_its_first_attempt() {
        let server = rejecting_receiver(400).await;
        let sink: Arc<dyn ObservabilitySink> = Arc::new(ObjectStoreSink::new(
            "gcs-rc",
            store_at(ObjectStoreProvider::Gcs, &server.uri()),
            "rc",
            ObjectStoreCompression::None,
        ));
        let (handle, worker) = crate::sink::SinkPipeline::new(
            sink,
            crate::sink::PipelineConfig {
                flush_interval: std::time::Duration::from_millis(20),
                ..Default::default()
            },
        );
        let (cancel_tx, cancel) = tokio::sync::watch::channel(None);
        let run = tokio::spawn(worker.run(cancel));
        assert!(handle.try_enqueue(Arc::new(SinkRecord::metadata_only(event("r1")))));

        // The default budget retries a transient batch for minutes, so a
        // drop inside this window can only be the permanent path.
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        while handle.stats().failed_batches == 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "a 400 batch was not dropped: {:?}",
                handle.stats()
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let stats = handle.stats();
        assert_eq!(stats.retries, 0, "a 400 must not be retried: {stats:?}");
        assert_eq!(stats.dropped, 1);
        assert!(
            stats
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("400")),
            "the first failed batch reports its error: {stats:?}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);

        cancel_tx
            .send(Some(
                tokio::time::Instant::now() + crate::sink::DRAIN_RETRY_BUDGET,
            ))
            .unwrap();
        run.await.unwrap();
    }

    #[test]
    fn response_status_reads_object_stores_status_text() {
        assert_eq!(
            response_status(
                "Error performing PUT http://h/b/k in 1ms - Server returned non-2xx status code: 400 Bad Request: {}"
            ),
            Some(reqwest::StatusCode::BAD_REQUEST)
        );
        assert_eq!(response_status("connection reset by peer"), None);
    }

    #[test]
    fn maps_object_store_errors_to_retry_decision() {
        let perm = map_object_store_err(object_store::Error::PermissionDenied {
            path: "p".into(),
            source: "denied".into(),
        });
        assert!(!perm.is_transient(), "auth error is permanent");

        let transient = map_object_store_err(object_store::Error::Generic {
            store: "s3",
            source: "connection reset".into(),
        });
        assert!(transient.is_transient(), "transport error is transient");
    }

    #[test]
    fn partition_parses_event_time_and_falls_back() {
        assert_eq!(
            partition("2026-05-01T12:34:56Z"),
            ("2026-05-01".to_string(), "12".to_string())
        );
        assert_eq!(partition(""), ("unknown".to_string(), "00".to_string()));
    }

    // ── Boundary + error cases ───────────────────────────────────────────

    #[tokio::test]
    async fn broken_sink_fails_every_delivery_and_reports_unhealthy() {
        // A sink that could not be built must never drop events silently:
        // every delivery fails permanently with the reason, and it reports
        // unhealthy so the failure shows on the exporter-health panel.
        let s = BrokenSink::new(
            "obj-broken",
            "object_store: no credentials resolved for credential_ref \"acme\"",
            ErrorRedactor::default(),
        );
        match s
            .append_batch(
                &batch_of(vec![SinkRecord::metadata_only(event("req-1"))]),
                &IdempotencyMarker::None,
            )
            .await
        {
            Err(SinkError::Permanent(m)) => {
                assert!(m.contains("credential_ref"), "reason surfaced: {m}")
            }
            other => panic!("broken sink must reject with Permanent, got {other:?}"),
        }
        let health = s.healthcheck().await;
        assert!(!health.healthy, "broken sink is unhealthy");
        assert!(
            health
                .detail
                .as_deref()
                .unwrap_or_default()
                .contains("credential_ref"),
            "unhealthy detail surfaces the reason"
        );
    }

    #[tokio::test]
    async fn build_sink_with_missing_credentials_is_broken() {
        // credential_ref mode with the env vars unset → a BrokenSink, not a
        // half-credentialed client. The ref's slug is one no env will hold.
        let cfg = ObjectStoreConfig {
            provider: ObjectStoreProvider::S3,
            bucket: "b".into(),
            prefix: "p".into(),
            region: None,
            endpoint: None,
            compression: ObjectStoreCompression::Gzip,
            auth_mode: ObjectStoreAuthMode::CredentialRef,
            credential_ref: "aisix_objstore_edge_unset_ref".into(),
        };
        let s = build_object_store_sink("missing-cred".into(), &cfg, false);
        assert!(
            s.append_batch(
                &batch_of(vec![SinkRecord::metadata_only(event("x"))]),
                &IdempotencyMarker::None,
            )
            .await
            .is_err(),
            "missing-credential sink fails delivery (no silent drop)"
        );
        assert!(
            !s.healthcheck().await.healthy,
            "missing-credential sink is unhealthy"
        );
    }

    #[tokio::test]
    async fn build_sink_cloud_identity_builds_a_real_sink() {
        // cloud_identity needs no credential_ref env: the ambient S3 builder
        // constructs offline (creds fetched lazily at request time), so the
        // dispatcher yields a real, healthy sink — not a BrokenSink.
        let cfg = ObjectStoreConfig {
            provider: ObjectStoreProvider::S3,
            bucket: "b".into(),
            prefix: "p".into(),
            region: Some("us-east-1".into()),
            endpoint: None,
            compression: ObjectStoreCompression::Gzip,
            auth_mode: ObjectStoreAuthMode::CloudIdentity,
            credential_ref: String::new(),
        };
        let s = build_object_store_sink("ci".into(), &cfg, false);
        assert!(
            s.healthcheck().await.healthy,
            "cloud_identity S3 builds a healthy sink offline"
        );
    }

    #[tokio::test]
    async fn build_sink_cloud_identity_azure_is_broken() {
        // cloud_identity is S3/GCS only; azure_blob ambient is rejected, and
        // the dispatcher wraps that error in a BrokenSink (unhealthy).
        let cfg = ObjectStoreConfig {
            provider: ObjectStoreProvider::AzureBlob,
            bucket: "c".into(),
            prefix: "p".into(),
            region: None,
            endpoint: None,
            compression: ObjectStoreCompression::Gzip,
            auth_mode: ObjectStoreAuthMode::CloudIdentity,
            credential_ref: String::new(),
        };
        let s = build_object_store_sink("ci-az".into(), &cfg, false);
        assert!(
            !s.healthcheck().await.healthy,
            "azure_blob + cloud_identity → broken sink"
        );
    }

    #[test]
    fn object_key_handles_empty_and_slashed_prefix() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        // Empty prefix → the key begins at the partition, with no leading slash.
        let empty = ObjectStoreSink::new("k", store.clone(), "", ObjectStoreCompression::None);
        let key = empty.object_key(b"body", "2026-05-01T12:34:56Z");
        assert!(
            key.starts_with("dt=2026-05-01/hh=12/"),
            "empty prefix → key starts at the partition: {key}"
        );
        assert!(!key.starts_with('/'), "no leading slash: {key}");
        // Surrounding slashes are trimmed (not doubled) and the inner path kept.
        let slashed =
            ObjectStoreSink::new("k", store, "///deep/path///", ObjectStoreCompression::None);
        let key2 = slashed.object_key(b"body", "2026-05-01T12:34:56Z");
        assert!(key2.starts_with("deep/path/dt="), "trimmed prefix: {key2}");
    }

    #[test]
    fn maps_more_object_store_errors_to_permanent() {
        // Beyond PermissionDenied: a missing bucket/object and an
        // unauthenticated request fail the same way on retry → permanent, so
        // the pipeline does not retry-storm a request that can never succeed.
        for e in [
            object_store::Error::NotFound {
                path: "p".into(),
                source: "missing".into(),
            },
            object_store::Error::Unauthenticated {
                path: "p".into(),
                source: "bad token".into(),
            },
        ] {
            assert!(
                !map_object_store_err(e).is_transient(),
                "auth/not-found errors are permanent"
            );
        }
    }

    #[test]
    fn mapped_detail_carries_the_error_source_chain() {
        // A Generic transport error's Display stops at the outer layer
        // ("Error performing PUT <url>"); the connect/DNS cause lives in
        // `source()`. The scheduled real-cloud smoke failed for five weeks
        // with a detail that never named the cause — the mapped detail
        // must include the chain.
        #[derive(Debug)]
        struct Outer(std::io::Error);
        impl std::fmt::Display for Outer {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("error performing PUT https://acct.example.net/container/key")
            }
        }
        impl std::error::Error for Outer {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.0)
            }
        }

        let e = object_store::Error::Generic {
            store: "MicrosoftAzure",
            source: Box::new(Outer(std::io::Error::other(
                "failed to lookup address information: Name or service not known",
            ))),
        };
        let err = map_object_store_err(e);
        let detail = err.to_string();
        assert!(
            detail.contains("failed to lookup address information"),
            "detail must surface the underlying cause, got: {detail}"
        );
    }
}

/// Real-emulator smoke tests — the one-off validation that the sink's real
/// SigV4 / GCS / Azure signing + HTTP `put` actually round-trips against a live
/// S3 / GCS / Azure-compatible server (the wire a mock / `InMemory` cannot
/// check). `#[ignore]` + env-gated, so the normal suite never touches the
/// network; bring up the emulators with
/// `tests/object-store-emulators.compose.yml` and run with:
/// `cargo test -p aisix-obs -- --ignored objstore_smoke`.
#[cfg(test)]
mod smoke {
    use super::{
        build_object_store, build_object_store_ambient, ObjectStoreCredentials, ObjectStoreSink,
    };
    use crate::sink::{EventBatch, IdempotencyMarker, ObservabilitySink, SinkRecord};
    use crate::usage::UsageEvent;
    use aisix_core::models::observability_exporter::{ObjectStoreCompression, ObjectStoreProvider};
    use futures::StreamExt;
    use object_store::path::Path as ObjectPath;
    use object_store::{ObjectStore, ObjectStoreExt};
    use std::sync::Arc;

    fn env(key: &str) -> Option<String> {
        std::env::var(key).ok().filter(|v| !v.is_empty())
    }

    fn smoke_event() -> UsageEvent {
        UsageEvent {
            request_id: format!("objstore-smoke-{}", uuid::Uuid::new_v4()),
            occurred_at: "2026-05-01T12:00:00Z".into(),
            model_id: "smoke-model".into(),
            status_code: 200,
            prompt_tokens: 1,
            completion_tokens: 2,
            ..UsageEvent::default()
        }
    }

    async fn list_under(store: &Arc<dyn ObjectStore>, prefix: &str) -> Vec<ObjectPath> {
        let p = ObjectPath::parse(prefix).expect("prefix parses");
        store
            .list(Some(&p))
            .map(|m| m.expect("list entry").location)
            .collect::<Vec<_>>()
            .await
    }

    /// Drive a real put through the sink, read the object back via a fresh
    /// client, confirm the gzipped NDJSON round-trips, prove a re-delivery
    /// reuses the same content-addressed key (one object, not two), then clean
    /// up. Works against any provider — the only per-provider part is `store`.
    async fn smoke_roundtrip(store: Arc<dyn ObjectStore>) {
        let prefix = format!("aisix-smoke/{}", uuid::Uuid::new_v4());
        let sink = ObjectStoreSink::new(
            "objstore-smoke",
            store.clone(),
            prefix.clone(),
            ObjectStoreCompression::Gzip,
        );
        let event = smoke_event();
        let want_request_id = event.request_id.clone();
        let batch = EventBatch::new(vec![Arc::new(SinkRecord::metadata_only(event))]);

        sink.append_batch(&batch, &IdempotencyMarker::None)
            .await
            .expect("real put accepted by the object store");

        let keys = list_under(&store, &prefix).await;
        assert_eq!(keys.len(), 1, "exactly one object written");
        assert!(
            keys[0].as_ref().ends_with(".ndjson.gz"),
            "gzip extension: {}",
            keys[0]
        );

        // Read it back through a real GET and gunzip → the event round-trips.
        let raw = store
            .get(&keys[0])
            .await
            .expect("get object")
            .bytes()
            .await
            .expect("object bytes");
        let mut gz = flate2::read::GzDecoder::new(&raw[..]);
        let mut text = String::new();
        std::io::Read::read_to_string(&mut gz, &mut text).expect("gunzip");
        let line = text.lines().next().expect("one ndjson line");
        let v: serde_json::Value = serde_json::from_str(line).expect("valid ndjson");
        assert_eq!(v["request_id"], want_request_id);

        // Re-deliver the SAME batch (the pipeline's retry shape): the content
        // address means it overwrites the same key — still exactly one object.
        sink.append_batch(&batch, &IdempotencyMarker::None)
            .await
            .expect("re-delivery accepted");
        let keys2 = list_under(&store, &prefix).await;
        assert_eq!(keys2.len(), 1, "re-delivery reuses the same key (no dupe)");

        for k in keys2 {
            let _ = store.delete(&k).await;
        }
    }

    #[tokio::test]
    #[ignore = "hits a real S3 or S3-compatible server (native AWS / MinIO / LocalStack). \
                Run: docker compose -f crates/aisix-obs/tests/object-store-emulators.compose.yml up -d \
                then AISIX_E2E_OBJSTORE_S3_* set; cargo test -p aisix-obs -- --ignored objstore_smoke_s3"]
    async fn objstore_smoke_s3_roundtrip() {
        let (Some(bucket), Some(key_id), Some(secret)) = (
            env("AISIX_E2E_OBJSTORE_S3_BUCKET"),
            env("AISIX_E2E_OBJSTORE_S3_ACCESS_KEY_ID"),
            env("AISIX_E2E_OBJSTORE_S3_SECRET_ACCESS_KEY"),
        ) else {
            eprintln!("objstore_smoke_s3: AISIX_E2E_OBJSTORE_S3_* not set — skipping");
            return;
        };
        // endpoint optional: set it for an S3-compatible host (MinIO /
        // LocalStack / R2 — path-style); omit it for native AWS S3
        // (virtual-hosted, region only). region defaults to us-east-1.
        let endpoint = env("AISIX_E2E_OBJSTORE_S3_ENDPOINT");
        let region = env("AISIX_E2E_OBJSTORE_S3_REGION").unwrap_or_else(|| "us-east-1".to_string());
        let store = build_object_store(
            ObjectStoreProvider::S3,
            &bucket,
            Some(&region),
            endpoint.as_deref(),
            ObjectStoreCredentials::S3 {
                access_key_id: key_id,
                secret_access_key: secret,
                session_token: None,
            },
        )
        .expect("build S3 store");
        smoke_roundtrip(store).await;
    }

    #[tokio::test]
    #[ignore = "hits a real Azure Blob account (or the Azurite emulator). \
                Run with AISIX_E2E_OBJSTORE_AZURE_* set; \
                cargo test -p aisix-obs -- --ignored objstore_smoke_azure"]
    async fn objstore_smoke_azure_roundtrip() {
        let (Some(container), Some(account), Some(access_key)) = (
            env("AISIX_E2E_OBJSTORE_AZURE_CONTAINER"),
            env("AISIX_E2E_OBJSTORE_AZURE_ACCOUNT"),
            env("AISIX_E2E_OBJSTORE_AZURE_ACCESS_KEY"),
        ) else {
            eprintln!("objstore_smoke_azure: AISIX_E2E_OBJSTORE_AZURE_* not set — skipping");
            return;
        };
        // endpoint optional: set it for the Azurite emulator
        // (http://127.0.0.1:10000/devstoreaccount1); omit it for a real Azure
        // account, where the builder derives https://<account>.blob.core.windows.net.
        let endpoint = env("AISIX_E2E_OBJSTORE_AZURE_ENDPOINT");
        let store = build_object_store(
            ObjectStoreProvider::AzureBlob,
            &container,
            None,
            endpoint.as_deref(),
            ObjectStoreCredentials::Azure {
                account,
                access_key,
            },
        )
        .expect("build Azure store");
        smoke_roundtrip(store).await;
    }

    #[tokio::test]
    #[ignore = "GCS round-trip — set AISIX_E2E_OBJSTORE_GCS_* against REAL GCS or a \
                XML-API emulator. NOTE: the stock fake-gcs-server image implements no \
                XML API upload (fsouza/fake-gcs-server#331) and rejects every PUT, so \
                build + auth verify there but the PUT only greens on real GCS. \
                cargo test -p aisix-obs -- --ignored objstore_smoke_gcs"]
    async fn objstore_smoke_gcs_roundtrip() {
        let (Some(bucket), Some(service_account_key)) = (
            env("AISIX_E2E_OBJSTORE_GCS_BUCKET"),
            env("AISIX_E2E_OBJSTORE_GCS_SERVICE_ACCOUNT"),
        ) else {
            eprintln!("objstore_smoke_gcs: AISIX_E2E_OBJSTORE_GCS_* not set — skipping");
            return;
        };
        // endpoint optional: set it for an XML API endpoint (a private
        // endpoint, an XML-API-capable emulator); omit it for native GCS.
        let endpoint = env("AISIX_E2E_OBJSTORE_GCS_ENDPOINT");
        let store = build_object_store(
            ObjectStoreProvider::Gcs,
            &bucket,
            None,
            endpoint.as_deref(),
            ObjectStoreCredentials::Gcs {
                service_account_key,
            },
        )
        .expect("build GCS store");
        smoke_roundtrip(store).await;
    }

    #[tokio::test]
    #[ignore = "KEYLESS cloud_identity S3 round-trip — set \
                AISIX_E2E_OBJSTORE_CLOUDID_S3_BUCKET to a real bucket the runtime's \
                AMBIENT identity can write (EC2 instance role / EKS IRSA / \
                GitHub-OIDC-assumed role). No static keys: from_env sources the \
                ambient chain. cargo test -p aisix-obs -- --ignored \
                objstore_smoke_s3_cloud_identity"]
    async fn objstore_smoke_s3_cloud_identity() {
        let Some(bucket) = env("AISIX_E2E_OBJSTORE_CLOUDID_S3_BUCKET") else {
            eprintln!(
                "objstore_smoke_s3_cloud_identity: AISIX_E2E_OBJSTORE_CLOUDID_S3_BUCKET not set — skipping"
            );
            return;
        };
        let region =
            env("AISIX_E2E_OBJSTORE_CLOUDID_S3_REGION").unwrap_or_else(|| "us-east-1".to_string());
        // Keyless: no credential_ref, no static keys — the ambient AWS chain
        // (instance role / IRSA / OIDC-assumed role) is sourced by from_env.
        let store =
            build_object_store_ambient(ObjectStoreProvider::S3, &bucket, Some(&region), None)
                .expect("build keyless S3 store");
        smoke_roundtrip(store).await;
    }

    #[tokio::test]
    #[ignore = "KEYLESS cloud_identity GCS round-trip — set \
                AISIX_E2E_OBJSTORE_CLOUDID_GCS_BUCKET on a real GKE pod with Workload \
                Identity (or a GCE VM with an attached service account), where \
                object_store's ADC reaches the GCE metadata server. A non-GCE runner \
                (incl. GitHub Actions via WIF) cannot — see #573. No service-account \
                key. cargo test -p aisix-obs -- --ignored objstore_smoke_gcs_cloud_identity"]
    async fn objstore_smoke_gcs_cloud_identity() {
        let Some(bucket) = env("AISIX_E2E_OBJSTORE_CLOUDID_GCS_BUCKET") else {
            eprintln!(
                "objstore_smoke_gcs_cloud_identity: AISIX_E2E_OBJSTORE_CLOUDID_GCS_BUCKET not set — skipping"
            );
            return;
        };
        // Keyless: no service-account key — Application Default Credentials
        // (Workload Identity / WIF) are sourced at request time.
        let store = build_object_store_ambient(ObjectStoreProvider::Gcs, &bucket, None, None)
            .expect("build keyless GCS store");
        smoke_roundtrip(store).await;
    }
}
