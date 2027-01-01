//! Bootstrap configuration loaded from a YAML/TOML/JSON file at startup.
//!
//! Everything in here is the *static* config (addresses, TLS, etcd endpoints,
//! observability sinks). Dynamic resources — Models, API keys, budgets — live
//! in etcd and are loaded via the `aisix-etcd` crate.
//!
//! Loading order (spec §2):
//! 1. Defaults
//! 2. File contents (path from CLI `--config` or discovery list)
//! 3. Environment-variable overrides (prefix `AISIX_`, separator `__`)
//!
//! Example (see `config.example.yaml`):
//!
//! ```yaml
//! etcd:
//!   endpoints: ["http://127.0.0.1:2379"]
//!   prefix: "/aisix"
//! proxy:
//!   addr: "0.0.0.0:3000"
//! admin:
//!   addr: "127.0.0.1:3001"
//!   admin_keys: ["admin-local-only-change-me"]
//! ```

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use crate::error::BootstrapError;

/// Root config struct. Construct via [`Config::load_from_path`].
///
/// No struct in this tree denies unknown fields: the loader ignores them and
/// reports each through `serde_ignored`, which cannot see inside
/// serde-buffered content. A field read through an untagged enum or
/// `#[serde(flatten)]` must report its own unknown keys the way
/// [`deserialize_seq_or_json_string`] does, or a typo there goes unreported.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct Config {
    /// Dynamic-resource source A: etcd. Required unless `resources_file`
    /// selects the file source below; the two are mutually exclusive.
    #[serde(default)]
    pub etcd: EtcdConfig,
    /// Dynamic-resource source B: a standalone resources file
    /// (`resources.yaml`). When set, the gateway loads every resource
    /// (provider keys, models, API keys, …) from this file at boot and
    /// re-reads it on SIGHUP; the `etcd` section must be absent or left
    /// unconfigured, and the admin listener serves the resource surface
    /// read-only. Mutually exclusive with configured `etcd.endpoints`
    /// and with `managed.enabled`.
    #[serde(default)]
    pub resources_file: Option<String>,
    pub proxy: ProxyConfig,
    /// Admin surface. Defaulted so managed-mode configs can omit this
    /// block entirely; the default values are NOT bound at runtime —
    /// [`ManagedConfig::is_managed`] gates the listener.
    #[serde(default)]
    pub admin: AdminConfig,
    #[serde(default)]
    pub observability: ObservabilityConfig,
    #[serde(default)]
    pub cache: CacheConfig,
    /// Rate-limit counter backend. Defaults to per-process memory
    /// (historical behaviour). Set `backend: redis` with a `redis` block
    /// to share counters across every DP replica so a cluster enforces
    /// one global window instead of one-per-replica (api7/AISIX-Cloud#798).
    #[serde(default)]
    pub ratelimit: RateLimitConfig,
    /// Connection-layer tuning for outbound calls to LLM providers.
    /// Defaults bound the connect phase, keep TCP keepalive on, and expire
    /// pooled connections well before a typical LB/NAT/proxy hop would —
    /// see [`UpstreamConfig`].
    #[serde(default)]
    pub upstream: UpstreamConfig,
    /// Rules for outbound requests to URLs the operator did not choose — see
    /// [`OutboundConfig`].
    #[serde(default)]
    pub outbound: OutboundConfig,
    /// Connection-layer tuning for the inbound side: how long an idle
    /// client connection is held, and how often a stalled SSE response
    /// emits a heartbeat — see [`DownstreamConfig`].
    #[serde(default)]
    pub downstream: DownstreamConfig,
    /// How the process behaves between the shutdown signal and exit —
    /// see [`ShutdownConfig`].
    #[serde(default)]
    pub shutdown: ShutdownConfig,
    /// Optional managed-mode configuration. When `managed.enabled = true`
    /// the admin API and Playground endpoints are **not** bound — the DP
    /// is a pure etcd reader driven by an AISIX Enterprise or AISIX Cloud control plane.
    /// Missing or `enabled = false` runs standalone.
    #[serde(default)]
    pub managed: ManagedConfig,
    /// Deployment-wide override for the AWS Bedrock endpoint URL,
    /// applied to every kind=bedrock guardrail dispatcher built from
    /// the snapshot. Unset (the default) → SDK default (real AWS).
    ///
    /// Set this when pointing the DP at a local Bedrock-compatible
    /// service (LocalStack, a fakecloud / WireMock sidecar in e2e),
    /// or when an outbound HTTP proxy needs to terminate the call.
    /// Empty string is treated as unset so a `docker run -e
    /// AISIX_BEDROCK_ENDPOINT_URL=` doesn't accidentally redirect.
    ///
    /// Top-level on purpose — overriding the Bedrock endpoint is a
    /// deployment concern, not a per-guardrail-row configuration that
    /// a tenant should be able to set. The matching env var
    /// `AISIX_BEDROCK_ENDPOINT_URL` is what gets picked up by
    /// config-rs via the `AISIX_` prefix.
    #[serde(default)]
    pub bedrock_endpoint_url: Option<String>,
    /// Secret the ids of files, batches, fine-tuning jobs and videos are
    /// signed with, so an id only works for the API key that created the object
    /// (or a key of the same team). Read when the configuration source
    /// carries no `id_signing_key` resource, which is how a gateway without
    /// a control plane gets one. At least 32 bytes, identical on every
    /// gateway serving the same callers. Unset, and without that resource,
    /// the files, batches, fine-tuning and videos endpoints answer 503. It also
    /// seals the reasoning state a translated `/v1/responses` turn hands the
    /// client to replay, and the response ids that endpoint returns; without
    /// it that state is not carried and those ids are the provider's own. A
    /// secret: supply it through `AISIX_ID_SIGNING_KEY` rather than the file.
    #[serde(default)]
    pub id_signing_key: Option<crate::models::HmacSecret>,
    /// Where credentials in resource documents may be read from besides the
    /// `secret_stores` resources — see [`SecretsConfig`].
    #[serde(default)]
    pub secrets: SecretsConfig,
    /// Keys the loaded file or environment carried that name no setting:
    /// the dotted path, and the `AISIX_*` variable that set it, if one did.
    /// See [`Config::ignored_keys`].
    #[serde(skip)]
    ignored_keys: Vec<(String, Option<String>)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct EtcdConfig {
    pub endpoints: Vec<String>,
    /// Base namespace shared by every aisix DP. v2 used the bare
    /// `prefix` as the etcd key root (`/aisix/{kind}/{id}`); v3
    /// inserts an env scope so each DP only sees its own env's
    /// resources (`/aisix/<env_id>/{kind}/{id}`, prd-09a §9A.6).
    /// The DP populates `env_id` from the v3 register response at
    /// boot; in self-managed mode the operator sets it directly.
    #[serde(default = "EtcdConfig::default_prefix")]
    pub prefix: String,
    /// Tenant scope inserted between `prefix` and the resource kind
    /// segment. Empty string = legacy/unscoped behavior (v2). The
    /// register flow overwrites this from the CP's response.
    #[serde(default)]
    pub env_id: String,
    #[serde(default)]
    pub user: Option<String>,
    /// Name of the env var that contains the password. The actual secret is
    /// read at connect time — never stored in the config struct.
    #[serde(default)]
    pub password_env: Option<String>,
    /// Bound on dialling etcd, in milliseconds. Unset, it is
    /// [`DEFAULT_ETCD_DIAL_TIMEOUT_MS`]; an explicit `0` means unbounded
    /// (see the note on `0` under [`EtcdConfig::request_timeout`]),
    /// leaving it to the OS TCP stack.
    ///
    /// Per endpoint: one that did not answer in time is given up for the
    /// next one configured, see [`EtcdConfig::dial_timeout`].
    ///
    /// The default is finite, unlike `request_timeout_ms`, because the
    /// two bound different things. A range read's cost scales with the
    /// size of the configuration set, so a default bound on it would
    /// abort the one call whose expiry leaves the instance with nothing
    /// to serve. A dial has no such cost, and boot awaits it before it
    /// binds ANY listener — so an endpoint that accepts the TCP
    /// connection and then answers nothing held `:3000` and `:9090`
    /// closed for as long as it stayed quiet, with the snapshot cache
    /// that exists for exactly that outage sitting unread behind it.
    ///
    /// When set it covers the whole dial: it reaches hyper's connector
    /// via `Endpoint::connect_timeout` for the TCP handshake, and the
    /// gateway wraps `Client::connect` in it as well, so the TLS
    /// handshake layered above the connector and the `Authenticate` call
    /// etcd-client issues when `user` / `password_env` are set are
    /// bounded too. An expired dial reports an etcd that could not be
    /// reached, which the gateway retries rather than exits on.
    #[serde(default = "default_etcd_dial_timeout_ms")]
    pub dial_timeout_ms: Option<u64>,
    /// Bound on a single request/response etcd call, in milliseconds.
    /// Unset — the default — and `0` both mean unbounded (see the note on
    /// `0` below), except the watch-create handshake, which then gets four
    /// `dial_timeout_ms` per endpoint tried (at least 30 s), and a count-only point read of
    /// `<prefix>/aisix-liveness-probe` that precedes the unbounded reads
    /// under the same bound. With `dial_timeout_ms: 0` as well, those are
    /// unbounded too.
    ///
    /// Applied to each endpoint a call is tried on.
    ///
    /// When set it covers the configuration range read (`load_all`), the
    /// watch-create handshake, and the admin surface's reads — including
    /// the dial each of those has to make when the connection is not up
    /// yet, `Authenticate` included. It deliberately does NOT cover the
    /// established watch
    /// stream either: that stream is long-lived by construction, so a
    /// bound on it would expire on every interval quiet enough to produce
    /// no event and leave the gateway reconnecting instead of watching.
    /// Creating the watch is request/response shaped and is bounded;
    /// consuming it is not.
    ///
    /// The default is unset rather than a finite value because the range
    /// read scales with the size of the configuration set: a bound short
    /// enough to be useful on a small deployment aborts the read on a
    /// large one, and the supervisor then re-issues the identical read
    /// forever without the instance ever serving traffic.
    #[serde(default)]
    pub request_timeout_ms: Option<u64>,
    /// Optional TLS / mTLS bundle used to authenticate to the etcd
    /// endpoint. Required when talking to an AISIX Enterprise or AISIX
    /// Cloud Data Plane Manager
    /// (see prd-09 §9.3.3 — the CP issues a 10-year client cert via
    /// `IssueAIDataplaneCertificate`). Leave unset for plain-HTTP
    /// etcd (local dev, integration tests).
    #[serde(default)]
    pub tls: Option<EtcdTlsConfig>,
}

/// Paths to the mTLS bundle used for etcd client auth. Files are read
/// at boot, where an absent one is fatal, and again on every connect, so
/// a certificate renewed in place is used from the next connect on.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct EtcdTlsConfig {
    /// PEM-encoded CA bundle used to verify the etcd server cert.
    pub ca_cert_file: String,
    /// PEM-encoded client certificate (from `IssueAIDataplaneCertificate`).
    pub client_cert_file: String,
    /// PEM-encoded client private key. Paired with `client_cert_file`.
    pub client_key_file: String,
    /// Server name every endpoint's certificate is verified against.
    /// Unset, each endpoint is verified against its own host name. Only
    /// required when the certificates carry a different name, or one name
    /// shared by all members.
    #[serde(default)]
    pub domain_name: Option<String>,
}

/// Optional managed-mode configuration (prd-09 §9.2.2).
///
/// When `enabled = true`, the AISIX gateway connects to AISIX Enterprise or AISIX Cloud:
///
/// - The admin API listener is **not** bound.
/// - The Playground endpoint is **not** exposed.
///
/// All configuration is read from etcd via the TLS channel (see
/// [`EtcdTlsConfig`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct ManagedConfig {
    pub enabled: bool,

    /// Control-plane base URL, for example `https://api.us.aisix.cloud`.
    /// Required for heartbeat when managed mode is enabled.
    ///
    /// Normalised once by [`normalise_cp_base_url`] at load, so every
    /// consumer — heartbeat, telemetry, budget check, the etcd dial —
    /// reads the same scheme-qualified value. A scheme-less
    /// `host:port` is accepted and defaults to `https://`; anything
    /// that is not an http(s) URL fails the boot.
    #[serde(default)]
    pub cp_base_url: Option<String>,

    /// Control-plane etcd endpoint, for example `etcd.us.aisix.cloud:7943`.
    /// In v2 the CP returned this in the register response; v3
    /// (prd-09a §9A.7.2) no longer ships it back, so the DP must
    /// know its etcd endpoint at boot. Bare `host:port` without
    /// scheme — the DP attaches `https://` for the gRPC dial.
    ///
    /// Reduced to that bare form once by
    /// [`normalise_cp_etcd_endpoint`] at load: a leading `http://` or
    /// `https://` and one trailing `/` are stripped, and anything that
    /// is still not a bare `host[:port]` fails the boot. Note the
    /// convention is the mirror image of `cp_base_url`'s, which keeps
    /// its scheme.
    #[serde(default)]
    pub cp_etcd_endpoint: Option<String>,

    /// Optional path to a PEM-encoded CA bundle the DP adds as an
    /// additional trust root for outbound calls to the CP and the etcd
    /// v3 gRPC connection.
    ///
    /// Needed whenever another CA than the one in the certificate bundle
    /// this DP was issued signed the server certificate, whether that CA
    /// is self-signed, private or public. The etcd connection trusts the
    /// bundle's CA and this file only, never the system trust store: a
    /// public-CA certificate on the CP's etcd port without this set
    /// leaves the DP heartbeating but receiving no configuration.
    ///
    /// The file is read at boot — rotation requires a DP restart.
    /// When set but unreadable the boot fails fast with the path so
    /// the operator can fix the mount; we never silently fall through
    /// to `InsecureSkipVerify`.
    #[serde(default)]
    pub cp_ca_cert_file: Option<String>,

    /// Inline PEM-encoded leaf certificate for the api7ee-parity
    /// cert-via-env-var bootstrap path (cp-api's
    /// /api/environments/:id/gateway_certificates endpoint, dashboard
    /// CertIssueCard). When all three of `cp_cert_pem` / `cp_key_pem`
    /// / `cp_ca_pem` are set, the DP materialises the operator-minted
    /// dashboard bundle at boot. env_id is parsed from the cert's URI SAN
    /// (`x-aisix://env/<env_id>`).
    ///
    /// File-based variants below let operators store PEMs on disk
    /// (e.g. systemd unit on a host VM) instead of inlining into env
    /// vars. Inline-PEM and file-path variants are mutually exclusive
    /// per pair (cert/key/ca); mixing them is a config error caught
    /// at boot.
    #[serde(default)]
    pub cp_cert_pem: Option<String>,

    /// Inline PEM-encoded private key paired with `cp_cert_pem`.
    /// Mutually exclusive with `cp_key_file`.
    #[serde(default)]
    pub cp_key_pem: Option<String>,

    /// Inline PEM-encoded CA certificate paired with `cp_cert_pem`.
    /// The DP installs this as the trust anchor for outbound mTLS
    /// to dp-manager. Mutually exclusive with `cp_ca_file`.
    #[serde(default)]
    pub cp_ca_pem: Option<String>,

    /// File-path variant of `cp_cert_pem`.
    #[serde(default)]
    pub cp_cert_file: Option<String>,

    /// File-path variant of `cp_key_pem`.
    #[serde(default)]
    pub cp_key_file: Option<String>,

    /// File-path variant of `cp_ca_pem`.
    #[serde(default)]
    pub cp_ca_file: Option<String>,

    /// Directory where the DP persists `ca.crt`, `client.crt`,
    /// `client.key`. Files are written `0600`. Parent directory must
    /// already exist and be writable by the aisix process user.
    #[serde(default = "ManagedConfig::default_mtls_dir")]
    pub mtls_dir: String,

    /// File where the DP persists its `dp_id`. Read back on restart
    /// for heartbeat / telemetry payloads. Same permission rules as
    /// the mTLS files.
    #[serde(default = "ManagedConfig::default_dp_id_file")]
    pub dp_id_file: String,

    /// Enable on-disk configuration snapshots for recovery across restarts
    /// when etcd is unavailable. Disabled by default in both managed and
    /// self-hosted etcd modes; in-memory last-known-good serving is unaffected.
    /// Snapshots include unencrypted credentials; restrict cache directory access.
    #[serde(default)]
    pub snapshot_cache_enabled: bool,

    /// Cache location when `snapshot_cache_enabled` is true. Omitted or
    /// null uses `/var/lib/aisix/config_cache.json`; an empty string also
    /// disables persistence. A path alone does not enable the cache.
    #[serde(default)]
    pub snapshot_cache_path: Option<String>,

    /// Heartbeat interval, in seconds. The DP POSTs a heartbeat to
    /// dp-manager every `heartbeat_interval_secs`; CP surfaces a DP as
    /// "connected" on its first heartbeat. Clamped to [5, 300] by
    /// [`crate`]-external `HeartbeatConfig::sanitised`. Default 15s in
    /// production; e2e/dev can lower it (min 5s) so connect-detection
    /// tests aren't bound by the interval.
    #[serde(default = "ManagedConfig::default_heartbeat_interval_secs")]
    pub heartbeat_interval_secs: u64,
}

impl Default for ManagedConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            cp_base_url: None,
            cp_etcd_endpoint: None,
            cp_ca_cert_file: None,
            cp_cert_pem: None,
            cp_key_pem: None,
            cp_ca_pem: None,
            cp_cert_file: None,
            cp_key_file: None,
            cp_ca_file: None,
            mtls_dir: Self::default_mtls_dir(),
            dp_id_file: Self::default_dp_id_file(),
            snapshot_cache_enabled: false,
            snapshot_cache_path: None,
            heartbeat_interval_secs: Self::default_heartbeat_interval_secs(),
        }
    }
}

impl ManagedConfig {
    /// True if the gateway should consume configuration from a control plane.
    pub const fn is_managed(&self) -> bool {
        self.enabled
    }

    /// Whether the operator supplied the control-plane certificate bundle:
    /// inline (`cp_cert_pem` / `cp_key_pem` / `cp_ca_pem`) or by file path
    /// (`cp_cert_file` / `cp_key_file` / `cp_ca_file`). `Ok(false)` when
    /// none of the six is set, which leaves the bundle already in
    /// `mtls_dir`. An empty value counts as unset.
    ///
    /// An `Err` says what is wrong with material that is neither: part of a
    /// bundle, or the two forms mixed. Taking it for "none supplied" would
    /// go on using the old certificate while the operator believes the new
    /// one is in place.
    pub fn cert_bundle_provided(&self) -> Result<bool, String> {
        let inline = [
            ("cp_cert_pem", &self.cp_cert_pem),
            ("cp_key_pem", &self.cp_key_pem),
            ("cp_ca_pem", &self.cp_ca_pem),
        ];
        let file = [
            ("cp_cert_file", &self.cp_cert_file),
            ("cp_key_file", &self.cp_key_file),
            ("cp_ca_file", &self.cp_ca_file),
        ];
        let names = |slots: &[(&str, &Option<String>)], set: bool| {
            slots
                .iter()
                .filter(|(_, value)| value.as_deref().is_some_and(|v| !v.is_empty()) == set)
                .map(|(name, _)| format!("managed.{name} (AISIX_MANAGED__{})", name.to_uppercase()))
                .collect::<Vec<_>>()
        };
        let (has_inline, has_file) = (names(&inline, true), names(&file, true));
        if !has_inline.is_empty() && !has_file.is_empty() {
            return Err(format!(
                "the control-plane certificate bundle mixes inline and file settings: {} with {}; \
                 give all three parts inline or all three as files",
                has_inline.join(", "),
                has_file.join(", "),
            ));
        }
        let missing = if has_file.is_empty() {
            names(&inline, false)
        } else {
            names(&file, false)
        };
        match missing.len() {
            0 => Ok(true),
            3 => Ok(false),
            _ => Err(format!(
                "the control-plane certificate bundle is incomplete: {} not set; give all three \
                 parts, or none to use the bundle already in managed.mtls_dir",
                missing.join(", "),
            )),
        }
    }

    /// Resolve the optional cache only after the operator enables it.
    pub fn effective_snapshot_cache_path(&self) -> Option<&str> {
        if !self.snapshot_cache_enabled {
            return None;
        }
        match self.snapshot_cache_path.as_deref() {
            Some("") => None,
            Some(path) => Some(path),
            None => Some(Self::DEFAULT_SNAPSHOT_CACHE_PATH),
        }
    }

    pub const DEFAULT_SNAPSHOT_CACHE_PATH: &'static str = "/var/lib/aisix/config_cache.json";

    fn default_mtls_dir() -> String {
        "/var/lib/aisix/mtls".into()
    }
    fn default_dp_id_file() -> String {
        "/var/lib/aisix/dp_id".into()
    }
    const fn default_heartbeat_interval_secs() -> u64 {
        15
    }
}

/// Environment variable that sets `managed.cp_base_url`. Named in the
/// rejection so an operator who set it through the environment (the
/// only way a container deployment can) is told which variable to fix.
const CP_BASE_URL_ENV: &str = "AISIX_MANAGED__CP_BASE_URL";

/// Give `managed.cp_base_url` a scheme once, at load, so every
/// consumer agrees on it.
///
/// The etcd dial strips whatever scheme is there and re-attaches
/// `https://`, so a scheme-less `host:port` reached etcd and the
/// console reported the gateway healthy — while the REST consumers
/// (heartbeat, telemetry) concatenated a path onto a value reqwest
/// cannot parse as a URL, failed at request build, and logged one WARN
/// per tick (AISIX-Cloud#1643).
///
/// The control plane normalises its own copy of this value by the same
/// rule; keep the two in step.
fn normalise_cp_base_url(raw: &str) -> Result<String, BootstrapError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(trimmed.to_string());
    }
    // A value that already attempts a scheme keeps it, so a misspelt
    // one is reported as the typo it is rather than prefixed into
    // `https://htts://host`. The probe is a colon followed by either
    // slash, not `://`: `https:/host` would otherwise become
    // `https://https:/host` and `https:\\host` would become
    // `https://https:\\host` — both parse to the host "https" and
    // would have sailed through. A URL parser reads `\\` as `/`, so a
    // Windows-style separator is an attempt at a scheme just the same.
    let qualified = if trimmed.contains(":/") || trimmed.contains(":\\") {
        trimmed.to_string()
    } else {
        format!("https://{trimmed}")
    };
    // The scheme check is a byte comparison, not `Url::scheme()`: the
    // url crate normalises `HTTPS://host` and accepts `https:/host`,
    // while `derive_cp_etcd_url` strips the scheme case-sensitively —
    // so an uppercase scheme would serve the REST calls and silently
    // break the etcd dial, the mirror image of the bug this function
    // exists to prevent.
    let scheme_ok = qualified.starts_with("http://") || qualified.starts_with("https://");
    // The authority has to start immediately after `://`. A URL parser
    // skips extra leading slashes and backslashes, so `//host` and
    // `\\host` are prefixed into `https:////host` / `https://\\host`
    // and still resolve to the right host for the REST calls — but
    // `derive_cp_etcd_url` strips the scheme by byte prefix and hands
    // the leftovers straight to the gRPC dial, which rejects them. That
    // is this bug wearing the other mask: REST fine, etcd dead.
    let authority_ok = qualified
        .split_once("://")
        .is_some_and(|(_, rest)| !rest.starts_with(['/', '\\']));
    let host_ok = url::Url::parse(&qualified)
        .ok()
        .and_then(|u| u.host_str().map(|h| !h.is_empty()))
        .unwrap_or(false);
    if !scheme_ok || !authority_ok || !host_ok {
        return Err(BootstrapError::Config(format!(
            "managed.cp_base_url ({CP_BASE_URL_ENV}) must be an http(s) URL such as \
             https://dpm.example.com:7944, got {raw:?}"
        )));
    }
    // Return the qualified *input* byte for byte, never
    // `Url::to_string()`: the latter appends a root path to an origin
    // and re-encodes, and the control plane must derive the same bytes
    // from the same input. Trailing slash, path, query and case stay as
    // typed; the call sites own their own trailing-slash handling.
    Ok(qualified)
}

/// Environment variable that sets `managed.cp_etcd_endpoint`.
const CP_ETCD_ENDPOINT_ENV: &str = "AISIX_MANAGED__CP_ETCD_ENDPOINT";

/// Reduce `managed.cp_etcd_endpoint` to the bare `host[:port]` that
/// `derive_cp_etcd_url` expects.
///
/// This field's convention is the mirror image of `cp_base_url`'s: the
/// etcd dial prepends `https://` itself, so a value that already names
/// one produced `https://https://etcd.example.com:7943`. The gRPC dial
/// rejects that, the supervisor retries it forever, and the proxy
/// listener never binds — with nothing in the error pointing at the
/// variable to fix. Now that the neighbouring field accepts a scheme,
/// writing one here too is the natural next mistake, so a leading
/// scheme is stripped rather than left to fail at dial time.
///
/// Anything that is still not a bare `host[:port]` afterwards fails the
/// boot, for the same reason `cp_base_url` does: a path or a query the
/// dial would silently drop is a value whose author expected something
/// this field cannot do.
fn normalise_cp_etcd_endpoint(raw: &str) -> Result<String, BootstrapError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(trimmed.to_string());
    }
    // Exact lower case, matching what `derive_cp_etcd_url` strips off
    // `cp_base_url` — an uppercase scheme here is a typo, not a value.
    let bare = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    let bare = bare.strip_suffix('/').unwrap_or(bare);
    // The separators that begin a component `host[:port]` has no room for.
    let is_bare_authority = !bare.is_empty()
        && !bare.contains(['/', '?', '#', '\\'])
        && url::Url::parse(&format!("https://{bare}"))
            .ok()
            .and_then(|u| u.host_str().map(|h| !h.is_empty()))
            .unwrap_or(false);
    if !is_bare_authority {
        return Err(BootstrapError::Config(format!(
            "managed.cp_etcd_endpoint ({CP_ETCD_ENDPOINT_ENV}) must be a bare host:port \
             such as etcd.example.com:7943, got {raw:?}"
        )));
    }
    Ok(bare.to_string())
}

/// Default is the "unconfigured" shape (no endpoints) so a
/// `resources_file` deployment can omit the `etcd` section entirely.
/// [`Config::validate`] still rejects empty endpoints whenever the file
/// source is not selected, so etcd-mode behavior is unchanged.
impl Default for EtcdConfig {
    fn default() -> Self {
        Self {
            endpoints: Vec::new(),
            prefix: Self::default_prefix(),
            env_id: String::new(),
            user: None,
            password_env: None,
            dial_timeout_ms: Some(DEFAULT_ETCD_DIAL_TIMEOUT_MS),
            request_timeout_ms: None,
            tls: None,
        }
    }
}

fn default_etcd_dial_timeout_ms() -> Option<u64> {
    Some(DEFAULT_ETCD_DIAL_TIMEOUT_MS)
}

/// Default bound on one etcd dial. Generous enough that a healthy dial
/// — including its TLS handshake and the `Authenticate` round trip when
/// `user` is set — never trips it, short enough that a gateway scheduled
/// ahead of its control plane binds its listeners and serves from the
/// snapshot cache instead of waiting silently.
pub const DEFAULT_ETCD_DIAL_TIMEOUT_MS: u64 = 5000;

impl EtcdConfig {
    fn default_prefix() -> String {
        "/aisix".into()
    }
    /// What dialling ONE endpoint may spend — the value the operator wrote.
    ///
    /// `None` only when `dial_timeout_ms` is an explicit `0` — omitting
    /// the key gets [`DEFAULT_ETCD_DIAL_TIMEOUT_MS`]. See
    /// [`EtcdConfig::request_timeout`] for why `0` means unbounded here
    /// and "fall back to the next level" elsewhere in this repo.
    ///
    /// A connection goes to one endpoint, and one that did not answer is
    /// given up for the next, so getting past the whole list costs
    /// `dial_timeout_ms × endpoints`. What an operator actually sees is
    /// the window in which no listener is bound, and boot dials TWO
    /// providers (the environment prefix and the shared pricing catalog)
    /// one after the other — so against a wholly unreachable cluster that
    /// window is `dial_timeout_ms × endpoints × 2`.
    pub const fn dial_timeout(&self) -> Option<Duration> {
        Self::bound(self.dial_timeout_ms)
    }

    /// `None` when unset or `0`: request/response calls are unbounded.
    ///
    /// `0` is the same as unset, not an instant abort — the same reading
    /// `Model::timeout: 0` gets ("no deadline, stop resolving"). The one
    /// key in this repo where `0` means "fall back to the next level" is
    /// `Model::stream_timeout`, and only because it sits on a model →
    /// group → `upstream.*` resolution chain where deferring is an
    /// expressible meaning. These two keys are flat, single-level startup
    /// configuration with nothing to defer to, so the only other reading
    /// `0` could carry is an instant abort, and that is unreachable:
    /// every connect and every read would expire, so the proxy listener
    /// would never bind.
    pub const fn request_timeout(&self) -> Option<Duration> {
        Self::bound(self.request_timeout_ms)
    }

    /// Shared reading of both etcd timeout keys, so the two cannot drift
    /// apart on what `0` means.
    const fn bound(ms: Option<u64>) -> Option<Duration> {
        match ms {
            None | Some(0) => None,
            Some(ms) => Some(Duration::from_millis(ms)),
        }
    }

    /// The full env-scoped key prefix the DP watches and parses.
    /// v3: `<prefix>/<env_id>/` (e.g. `/aisix/<uuid>/`); v2 fallback
    /// (env_id empty): bare `<prefix>` for backwards compat with
    /// self-managed deployments that haven't migrated yet.
    ///
    /// The trailing slash matters for the kine etcd-auth interceptor
    /// (internal/dpmgr/etcdauth on the dp-manager side): it requires
    /// the DP's Range key to start with `<prefix>/<env_id>/`, NOT
    /// `<prefix>/<env_id>`. Without the slash a bare `<prefix>/<env_id>`
    /// Range request gets `PermissionDenied: outside env <env_id> prefix`
    /// because the auth check sees the bare-prefix Range as escaping
    /// into a sibling env's space (the env-id substring could be any
    /// prefix-of-prefix until the slash terminates it).
    pub fn effective_prefix(&self) -> String {
        if self.env_id.is_empty() {
            self.prefix.clone()
        } else {
            let trimmed = self.prefix.trim_end_matches('/');
            format!("{trimmed}/{}/", self.env_id)
        }
    }

    /// The cross-environment key prefix: `<prefix>/global/`.
    ///
    /// Holds the shared pricing catalog and nothing else. Not derived
    /// from `env_id` — every gateway reads the same one — and not
    /// configurable, since it is one half of a contract with the control
    /// plane rather than a deployment choice.
    ///
    /// Trailing slash for the same reason as [`Self::effective_prefix`]:
    /// it is what the kine auth interceptor matches the Range key
    /// against.
    pub fn global_prefix(&self) -> String {
        let trimmed = self.prefix.trim_end_matches('/');
        format!("{trimmed}/global/")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct ProxyConfig {
    /// The single proxy listener's address — the shorthand form, and the
    /// only one until `listeners` was added. Required either way: the
    /// shipped chart injects `AISIX_PROXY__ADDR` unconditionally, so a
    /// deployment that lists its listeners explicitly still carries it.
    /// It is then ignored, and nothing binds it.
    pub addr: String,
    /// Cap on inbound request bodies across the whole proxy surface
    /// (JSON, multipart, passthrough, MCP, A2A). `0` — the default —
    /// disables the cap, matching the reference LLM proxy's
    /// out-of-box behaviour: providers accept larger requests than any
    /// fixed gateway default (Anthropic takes 32 MB), so a gateway-side
    /// cap rejects requests the upstream would have served. Set a value
    /// to bound per-request memory; over-limit requests get a 413 in
    /// the caller's error envelope.
    #[serde(default = "ProxyConfig::default_body_limit")]
    pub request_body_limit_bytes: usize,
    /// TLS for the listener `addr` binds. Part of the shorthand form, so
    /// it cannot be combined with a non-empty `listeners` — a certificate
    /// that would apply to nothing is a configuration error rather than
    /// something to drop silently.
    #[serde(default)]
    pub tls: Option<TlsConfig>,
    /// The complete set of proxy listeners, for a deployment that needs
    /// more than one — serving HTTPS and plaintext HTTP side by side, say
    /// (AISIX-Cloud#1662). Empty, the default, means the single listener
    /// described by `addr` + `tls`.
    ///
    /// Non-empty, it replaces that listener entirely: `addr` is not bound
    /// and `tls` must be absent. Every listener serves the same router and
    /// the same application state; TLS, ALPN and the drain are per
    /// listener.
    ///
    /// Env-only deployments (the chart injects config purely through
    /// `AISIX_*` vars, which cannot express a structured list) set the
    /// whole set as one JSON array:
    /// `AISIX_PROXY__LISTENERS='[{"addr":"0.0.0.0:3443","tls":{"cert_file":"/c.pem","key_file":"/k.pem"}},{"addr":"0.0.0.0:3000"}]'`.
    #[serde(default, deserialize_with = "deserialize_proxy_listeners")]
    pub listeners: Vec<ProxyListener>,
    /// Real-client-IP resolution from forwarded headers (#492) and PROXY
    /// protocol headers (AISIX-Cloud#1915). Default trusts nothing, so the
    /// logged source IP is always the immediate TCP peer. Configure
    /// `trusted_proxies` when the gateway sits behind an L7 LB / ingress
    /// that sets `x-forwarded-for`, or an L4 LB that sends a PROXY header.
    #[serde(default)]
    pub real_ip: RealIpConfig,
    /// Which inbound headers a caller may hand the gateway its own
    /// request id in (AISIX-Cloud#1288).
    #[serde(default)]
    pub request_id: RequestIdConfig,
    /// Number of proxy worker threads.
    ///
    /// Each worker has its own runtime, its own `SO_REUSEPORT` listener on
    /// every proxy address, and its own upstream connection pool, and
    /// handles a request end to end on the thread that accepted it.
    ///
    /// Omitted, the default on Linux is the parallelism available to the
    /// process, which follows the CPU limits applied by a container
    /// runtime, cgroup, or `taskset`. On every other platform it is 1: only
    /// Linux spreads incoming connections across listeners that share a
    /// port, and elsewhere one listener typically receives them all and
    /// further workers idle. An explicit value applies on every platform.
    /// Must be at least 1.
    ///
    /// The kernel assigns whole connections, not requests, so with fewer
    /// than about four client connections per worker the load can be uneven
    /// across workers.
    ///
    /// Also sizes the token-estimate pool: one thread per worker, each holding
    /// one tokenizer instance per encoding it has counted with (about 17 MiB
    /// for cl100k, 27 MiB for o200k).
    ///
    /// Applied at startup. Changing it requires a restart.
    #[serde(default)]
    pub workers: Option<usize>,
    /// How many client connections each proxy worker holds open. A TCP
    /// connection counts once, whatever version it speaks and however many
    /// requests it carries, so this is no limit on requests in progress. The
    /// proxy listeners of one worker share the limit; the admin, metrics and
    /// debug listeners have none.
    ///
    /// From 15/16 of the limit on, each new connection makes the worker close
    /// some of those that have been idle longest. If none is idle once the
    /// limit is reached, the new connection is closed at once, before anything
    /// is read from it, and without an answer. That holds for a health probe
    /// of a proxy listener too.
    ///
    /// Must be at least 1. There is no value for "no limit".
    ///
    /// Applied at startup. Changing it requires a restart.
    #[serde(default = "ProxyConfig::default_max_connections_per_worker")]
    pub max_connections_per_worker: usize,
    /// Entry-level URL rewrite rules, applied to every proxy-listener
    /// request **before** all routing, including host-based passthrough
    /// (the admin and metrics listeners are unaffected). The first rule
    /// whose optional `hosts` and path `match` both match rewrites it —
    /// once, no cascading — and the request then flows
    /// through the normal endpoint (auth, ACL, quota, …) as if the client
    /// had sent the rewritten path. Lets operators map legacy URL shapes
    /// onto AISIX endpoints, e.g. per-server MCP paths onto
    /// `/mcp/{server}`. Empty (the default) = no rewriting.
    ///
    /// Env-only deployments (the chart injects config purely through
    /// `AISIX_*` vars, which cannot express a structured list) set the
    /// whole list as one JSON array:
    /// `AISIX_PROXY__URL_REWRITES='[{"match":"^/x$","rewrite":"/y"}]'`.
    #[serde(default, deserialize_with = "deserialize_url_rewrites")]
    pub url_rewrites: Vec<UrlRewriteRule>,
    /// Send the debug response headers on `/v1/chat/completions`,
    /// `/v1/messages`, `/v1/messages/count_tokens`, `/v1/responses`,
    /// `/v1/responses/input_tokens` and the Gemini endpoints: `x-aisix-call-id`, `x-aisix-served-by`,
    /// `x-aisix-route` and, where the response cache applies (chat
    /// completions and Gemini), `x-aisix-cache`, `x-aisix-cache-layer` and
    /// `x-aisix-cache-similarity`. Off by default, because
    /// `x-aisix-served-by` and `x-aisix-route` reveal to the caller which
    /// model or route behind a model group answered (AISIX-Cloud#1917).
    /// Usage events, access logs, metrics and traces record the same
    /// facts either way.
    ///
    /// Applied at startup. Changing it requires a restart.
    #[serde(default)]
    pub expose_debug_headers: bool,
}

impl ProxyConfig {
    const fn default_body_limit() -> usize {
        0
    }

    const fn default_max_connections_per_worker() -> usize {
        2048
    }

    /// The listeners the proxy actually binds, resolving the shorthand
    /// form. One function so the bind path, the validation and the tests
    /// cannot disagree about which listeners a configuration describes.
    pub fn resolved_listeners(&self) -> Vec<ProxyListener> {
        if self.listeners.is_empty() {
            vec![ProxyListener {
                addr: self.addr.clone(),
                tls: self.tls.clone(),
            }]
        } else {
            self.listeners.clone()
        }
    }

    /// Proxy worker-thread count, resolving the default when unset.
    ///
    /// `available_parallelism` reports the CPUs this process may actually
    /// run on, so a cgroup CPU limit or a `taskset` affinity mask sizes
    /// the pool correctly without the operator restating it here. Only
    /// Linux spreads connections across same-port listeners, so elsewhere
    /// the default is a single worker.
    pub fn worker_threads(&self) -> usize {
        self.workers.unwrap_or_else(|| {
            if cfg!(target_os = "linux") {
                std::thread::available_parallelism().map_or(1, |n| n.get())
            } else {
                1
            }
        })
    }
}

/// One entry-level URL rewrite rule (see [`ProxyConfig::url_rewrites`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct UrlRewriteRule {
    /// Optional name, used in logs when the rule fires.
    #[serde(default)]
    pub name: Option<String>,
    /// Optional inbound hosts. Omitted means all hosts; an explicit list
    /// must be non-empty. Host and path must both match. Matching ignores
    /// case and the request's port; `*.` matches one additional label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hosts: Option<Vec<String>>,
    /// Regex matched against the **raw, percent-encoded** request path
    /// (never the query string) — no decoding, no normalization. Anchor
    /// with `^`/`$` to match the whole path; an unanchored pattern matches
    /// anywhere in it. Must not match the empty string.
    #[serde(rename = "match")]
    pub pattern: String,
    /// Replacement for the matched portion of the path. Capture groups are
    /// available as `$1`… / `${name}`; use `${1}x` (braced) when a literal
    /// character follows a group reference (`$1x` reads as the group named
    /// `1x`). The query string is preserved as sent, so the template must
    /// not contain `?`, `#`, whitespace, or control characters.
    #[serde(rename = "rewrite")]
    pub replacement: String,
}

/// Accept a list of structs either as a structured sequence (config file)
/// or as a JSON array carried in one string — the only shape an env var can
/// hold, and env vars are the sole config channel in chart-driven
/// deployments.
///
/// `with_list_parse_key` covers the other half of the problem: it splits a
/// comma-separated env value, which is enough for a `Vec<String>` but cannot
/// express a list of structs. So every sequence field needs one of the two —
/// this for `Vec<Struct>`, a `with_list_parse_key` registration for
/// `Vec<String>` / `Vec<f64>` — or it is unreachable from the environment.
///
/// `key` is the field's dotted path. A structured sequence is read element
/// by element through the caller's deserializer, so the loader's
/// `serde_ignored` pass sees the elements' unknown keys itself. A JSON
/// string is parsed here, out of that pass's sight, so its unknown keys are
/// collected into [`NESTED_IGNORED_KEYS`] under `key`; its last segment names
/// the setting in a parse error.
fn deserialize_seq_or_json_string<'de, D, T>(deserializer: D, key: &str) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    struct SeqOrJsonString<'k, T> {
        key: &'k str,
        element: std::marker::PhantomData<T>,
    }

    impl<'de, T: serde::de::DeserializeOwned> serde::de::Visitor<'de> for SeqOrJsonString<'_, T> {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a list, or a JSON array in a string")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
            let mut items = Vec::new();
            while let Some(item) = seq.next_element()? {
                items.push(item);
            }
            Ok(items)
        }

        fn visit_str<E: serde::de::Error>(self, raw: &str) -> Result<Vec<T>, E> {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            let key = self.key;
            let field = key.rsplit('.').next().unwrap_or(key);
            serde_ignored::deserialize(&mut serde_json::Deserializer::from_str(trimmed), |path| {
                let path = format!("{key}{}", dotted_path(&path));
                NESTED_IGNORED_KEYS.with(|keys| keys.borrow_mut().push(path));
            })
            .map_err(|e| E::custom(format!("{field} JSON string: {e}")))
        }
    }

    deserializer.deserialize_any(SeqOrJsonString {
        key,
        element: std::marker::PhantomData,
    })
}

thread_local! {
    /// Unknown keys found inside a [`deserialize_seq_or_json_string`] JSON
    /// string during the current load on this thread; cleared and drained by
    /// [`Config::deserialize_sources`].
    static NESTED_IGNORED_KEYS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// `serde_ignored`'s path as the dotted key an operator writes:
/// `proxy.tls.bogus`, `proxy.url_rewrites[0].bogus`. Its own `Display`
/// spells an `Option` hop as `?` and an index as a segment.
fn dotted_path(path: &serde_ignored::Path<'_>) -> String {
    use serde_ignored::Path;
    match path {
        Path::Root => String::new(),
        Path::Seq { parent, index } => format!("{}[{index}]", dotted_path(parent)),
        Path::Map { parent, key } => match dotted_path(parent) {
            parent if parent.is_empty() => key.clone(),
            parent => format!("{parent}.{key}"),
        },
        Path::Some { parent }
        | Path::NewtypeStruct { parent }
        | Path::NewtypeVariant { parent } => dotted_path(parent),
    }
}

fn deserialize_url_rewrites<'de, D>(deserializer: D) -> Result<Vec<UrlRewriteRule>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_seq_or_json_string(deserializer, "proxy.url_rewrites")
}

fn deserialize_proxy_listeners<'de, D>(deserializer: D) -> Result<Vec<ProxyListener>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_seq_or_json_string(deserializer, "proxy.listeners")
}

fn deserialize_client_type_rules<'de, D>(deserializer: D) -> Result<Vec<ClientTypeRule>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_seq_or_json_string(deserializer, "observability.metrics.client_type_rules")
}

/// Reject a rewrite template that references capture groups its pattern
/// does not define — the regex engine expands unknown references to the
/// empty string, which would silently rewrite traffic to the wrong
/// endpoint. Mirrors the engine's replacement syntax: `$$` is a literal
/// `$`, `${name}` is a braced reference, and a bare `$name` reference
/// spans the longest run of `[0-9A-Za-z_]` (so `$1x` reads as a group
/// named `1x`, not group 1 followed by `x`).
fn validate_rewrite_template_refs(regex: &regex::Regex, template: &str) -> Result<(), String> {
    let names: std::collections::HashSet<&str> = regex.capture_names().flatten().collect();
    let group_count = regex.captures_len(); // includes group 0 (the whole match)
    let ref_ok = |name: &str| {
        if name.chars().all(|c| c.is_ascii_digit()) {
            name.parse::<usize>().is_ok_and(|idx| idx < group_count)
        } else {
            names.contains(name)
        }
    };
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'$' {
            i += 1;
            continue;
        }
        if bytes.get(i + 1) == Some(&b'$') {
            i += 2;
            continue;
        }
        if bytes.get(i + 1) == Some(&b'{') {
            let Some(end) = template[i + 2..].find('}') else {
                return Err("rewrite has an unterminated `${…}` group reference".to_string());
            };
            let name = &template[i + 2..i + 2 + end];
            if name.is_empty() || !ref_ok(name) {
                return Err(format!(
                    "rewrite references unknown capture group `${{{name}}}`"
                ));
            }
            i += 2 + end + 1;
            continue;
        }
        let start = i + 1;
        let mut end = start;
        while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
            end += 1;
        }
        if end == start {
            // A bare trailing `$`: the engine treats it as a literal.
            i += 1;
            continue;
        }
        let name = &template[start..end];
        if !ref_ok(name) {
            return Err(format!(
                "rewrite references unknown capture group `${name}` \
                 (write `${{N}}text` to follow group N with literal text)"
            ));
        }
        i = end;
    }
    Ok(())
}

/// nginx `set_real_ip_from` + `real_ip_recursive` equivalent. Resolves
/// the downstream client IP for usage logs (#492) from a forwarded
/// header, trusting only addresses inside `trusted_proxies`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct RealIpConfig {
    /// Trusted upstream proxy CIDRs (e.g. `["10.0.0.0/8", "127.0.0.1/32"]`).
    /// When the immediate TCP peer matches one of these, the configured
    /// forwarded header is trusted and walked to find the real client.
    /// Empty (the default) = trust nothing → always log the TCP peer.
    ///
    /// A peer in this list may also open a proxy-listener connection with a
    /// PROXY protocol v1/v2 header; its source address then replaces the
    /// TCP peer everywhere the peer is read, including the check above. A
    /// header from any other peer closes the connection. There is no switch:
    /// a connection without a header is served as before.
    pub trusted_proxies: Vec<String>,
    /// nginx `real_ip_recursive`. When true, walk the forwarded header
    /// right-to-left skipping every trusted address; the first untrusted
    /// one is the client. When false, take the rightmost header entry
    /// once the peer is trusted.
    pub recursive: bool,
    /// Forwarded header to consult. Defaults to `x-forwarded-for`.
    pub header: String,
}

impl Default for RealIpConfig {
    fn default() -> Self {
        Self {
            trusted_proxies: Vec::new(),
            recursive: false,
            header: Self::default_header(),
        }
    }
}

impl RealIpConfig {
    fn default_header() -> String {
        "x-forwarded-for".into()
    }

    /// Parse `trusted_proxies` strings into CIDRs, rejecting malformed
    /// entries. A bare IP (no `/prefix`) is accepted as a host route.
    pub fn parse_trusted(&self) -> Result<Vec<ipnet::IpNet>, String> {
        self.trusted_proxies
            .iter()
            .map(|s| crate::models::parse_ip_range(s).ok_or_else(|| s.clone()))
            .collect()
    }
}

/// Headers that carry a credential, which a caller-supplied request id may
/// never be read out of.
///
/// The id a caller sends becomes THE id for the request: it is echoed in
/// the `x-aisix-request-id` response header, written to the logs and
/// telemetry, and sent upstream. Reading it out of `authorization` would
/// disclose the caller's secret through all three.
///
/// This is NOT the upstream-forwarding guard — that lives in
/// [`crate::forwarded_headers`], and is deliberately much narrower:
/// handing an internal upstream the caller's own credential is a
/// supported, operator-declared capability, while turning that credential
/// into a logged identifier is never useful.
pub const CREDENTIAL_HEADERS: &[&str] = &[
    "authorization",        // OpenAI / Anthropic / Vertex Bearer
    "x-aisix-api-key",      // the gateway's own credential header
    "x-api-key",            // Anthropic raw, also OpenAI legacy proxies
    "x-goog-api-key",       // Gemini API key
    "api-key",              // Azure OpenAI key
    "x-amz-security-token", // AWS SigV4 session header (Bedrock)
    "x-amz-date",           // AWS SigV4 timestamp (Bedrock)
    "x-amz-content-sha256", // AWS SigV4 body hash (Bedrock)
    "proxy-authorization",  // proxy auth — never operator-controllable
    "cookie",               // session bleed between caller and upstream
    "host",                 // URL hijack via Host header
];

/// Where the gateway will accept a caller-supplied request id
/// (AISIX-Cloud#1288).
///
/// The id a caller sends becomes THE id for the request: the
/// `x-aisix-request-id` response header, every attempt's usage event, the
/// access log, and the `x-aisix-request-id` the upstream sees. That is what
/// lets a caller find a gateway request by an id its own business logs
/// already carry, instead of maintaining a second mapping.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct RequestIdConfig {
    /// Inbound headers consulted, in order; the first one carrying an
    /// acceptable value wins. An unacceptable or absent value falls back
    /// to a freshly minted UUID, which is the pre-#1288 behaviour.
    ///
    /// Defaults to the gateway's own `x-aisix-request-id` alone. Add
    /// `x-request-id` to honour the de-facto standard header — deliberately
    /// NOT a default, because every reverse proxy and ingress in front of
    /// the gateway stamps that header automatically, so enabling it makes
    /// the correlation id come from the infrastructure rather than from the
    /// caller unless the operator meant it to. Set to `[]` to refuse
    /// caller-supplied ids entirely and always mint a UUID.
    pub accept_headers: Vec<String>,
}

impl Default for RequestIdConfig {
    fn default() -> Self {
        Self {
            accept_headers: vec!["x-aisix-request-id".into()],
        }
    }
}

impl RequestIdConfig {
    /// Parse `accept_headers` into header names, rejecting malformed entries
    /// and any name in [`CREDENTIAL_HEADERS`]. Header names are
    /// case-insensitive on the wire, so the parse also lowercases and gives
    /// the proxy ready-to-use keys.
    ///
    /// The reserved check is what stops a request id being read out of a
    /// credential header: the resolved id is echoed to the caller, written to
    /// the logs and telemetry, and sent upstream, so accepting one from
    /// `authorization` would disclose the caller's secret through all three.
    pub fn parse_accept_headers(&self) -> Result<Vec<http::HeaderName>, String> {
        self.accept_headers
            .iter()
            .map(|s| {
                let name = s
                    .trim()
                    .parse::<http::HeaderName>()
                    .map_err(|_| s.clone())?;
                if CREDENTIAL_HEADERS.contains(&name.as_str()) {
                    return Err(s.clone());
                }
                // W3C trace-context headers can't be request-id sources
                // either (AISIX-Cloud#1279): the resolved id is echoed to
                // the caller, logged, and sent upstream — adopting the
                // inbound `traceparent`/`tracestate` value would disclose
                // the caller's trace context through all three, walking
                // around the never-forward guard.
                if matches!(name.as_str(), "traceparent" | "tracestate") {
                    return Err(s.clone());
                }
                Ok(name)
            })
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct AdminConfig {
    /// When `false`, the admin listener is not bound even in standalone
    /// (etcd or file) mode. The proxy and the metrics/status listener are
    /// unaffected, so resources are managed declaratively — a resources
    /// file, or direct writes to the configuration store — with
    /// `GET /status/config`, `GET /livez` and `GET /readyz` as the operational
    /// feedback. Managed mode never binds the admin listener regardless.
    /// Defaults to `true`.
    #[serde(default = "AdminConfig::default_enabled")]
    pub enabled: bool,
    #[serde(default = "AdminConfig::default_addr")]
    pub addr: String,
    /// Statically-provisioned admin keys. A request is authorised if it
    /// presents any of these via `Authorization: Bearer <k>` or `x-api-key`.
    #[serde(default)]
    pub admin_keys: Vec<String>,
    #[serde(default)]
    pub tls: Option<TlsConfig>,
}

impl AdminConfig {
    fn default_addr() -> String {
        // Intentionally non-routable. Managed-mode configs never bind
        // this; standalone configs are rejected by `Config::validate`
        // if they leave it at the default without overriding.
        "127.0.0.1:0".into()
    }

    fn default_enabled() -> bool {
        true
    }
}

impl Default for AdminConfig {
    fn default() -> Self {
        Self {
            enabled: Self::default_enabled(),
            addr: Self::default_addr(),
            admin_keys: Vec::new(),
            tls: None,
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct TlsConfig {
    pub cert_file: String,
    pub key_file: String,
    /// Enable hybrid post-quantum key exchange (`X25519MLKEM768`) on TLS 1.3
    /// handshakes accepted by this listener.
    ///
    /// On by default: modern clients negotiate `X25519MLKEM768` automatically
    /// and older clients fall back to classical ECDHE. Set `false` to restrict
    /// the listener to classical key exchange groups (`X25519`, `secp256r1`,
    /// `secp384r1`) when a middlebox or legacy client mishandles large hybrid
    /// key shares.
    #[serde(default = "default_true")]
    pub post_quantum_key_exchange: bool,
    /// Lowest TLS version this listener accepts: `TLSv1.2` or `TLSv1.3`.
    /// Absent, TLS 1.2 and TLS 1.3 are both accepted.
    #[serde(default)]
    pub min_version: Option<TlsMinVersion>,
    /// Key-exchange groups this listener accepts, by IANA TLS Supported
    /// Groups name (`X25519MLKEM768`, `x25519`, `secp256r1`, `secp384r1`,
    /// …), matched case-insensitively, most preferred first. A client
    /// that offers none of them is refused — there is no fallback to
    /// another group. Absent, the TLS library's default groups apply.
    ///
    /// Cannot be combined with `post_quantum_key_exchange: false`; an
    /// empty list, or a name this build's crypto provider does not offer,
    /// fails the boot.
    #[serde(default)]
    pub key_exchange_groups: Option<Vec<String>>,
}

/// The lowest TLS protocol version a TLS block negotiates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub enum TlsMinVersion {
    #[serde(rename = "TLSv1.2")]
    Tls12,
    #[serde(rename = "TLSv1.3")]
    Tls13,
}

/// One entry of [`ProxyConfig::listeners`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct ProxyListener {
    /// Socket address this listener binds, e.g. `0.0.0.0:3000`.
    pub addr: String,
    /// Serve TLS on this listener. Absent, it serves plaintext HTTP —
    /// which is what lets one gateway answer both schemes.
    #[serde(default)]
    pub tls: Option<TlsConfig>,
}

/// Encoding of process and access log lines (`observability.log_format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum LogFormat {
    /// Human-readable text (ANSI-colored only on a terminal).
    #[default]
    Text,
    /// Structured single-line JSON (NDJSON).
    Json,
}

impl std::fmt::Display for LogFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Text => "text",
            Self::Json => "json",
        })
    }
}

/// Output stream for process and access log lines (`observability.log_output`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum LogOutput {
    #[default]
    Stderr,
    Stdout,
}

impl std::fmt::Display for LogOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Stderr => "stderr",
            Self::Stdout => "stdout",
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct ObservabilityConfig {
    #[serde(default = "ObservabilityConfig::default_service_name")]
    pub service_name: String,
    #[serde(default = "ObservabilityConfig::default_log_level")]
    pub log_level: String,
    /// Encoding of process and access log lines (`text` or `json`).
    #[serde(default)]
    pub log_format: LogFormat,
    /// Output stream for process and access log lines (`stderr` or `stdout`).
    #[serde(default)]
    pub log_output: LogOutput,
    /// Write one access-log line per request. On, the line is written
    /// whatever the log level; off, it is never written. Every other log
    /// line is unaffected.
    #[serde(default = "ObservabilityConfig::default_access_log")]
    pub access_log: bool,
    pub metrics: MetricsConfig,
    /// The diagnostics listener serving `GET /debug/pprof/heap`.
    pub debug: DebugListenerConfig,
    /// Heap-profile dumps written without anyone asking for them.
    pub heap_profiling: HeapProfilingConfig,
}

/// `observability.debug` — a listener for diagnostics that must never be
/// reachable from outside the host by default: a heap profile names every
/// function that holds memory. It is separate from the metrics listener,
/// which is commonly exposed to a scraper on the pod network.
///
/// Bound in every deployment mode. A bind failure is logged and the
/// gateway keeps serving: a diagnostics port another process already holds
/// (two gateways sharing a host network) must not stop traffic.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct DebugListenerConfig {
    pub enabled: bool,
    pub addr: String,
}

impl DebugListenerConfig {
    pub const DEFAULT_ADDR: &'static str = "127.0.0.1:9091";
}

impl Default for DebugListenerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            addr: Self::DEFAULT_ADDR.into(),
        }
    }
}

/// `observability.heap_profiling`. Heap sampling itself is always on in the
/// shipped Linux build and is not configured here.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct HeapProfilingConfig {
    pub auto_dump: AutoDumpConfig,
}

/// `observability.heap_profiling.auto_dump` — write a heap profile to disk
/// when resident memory crosses a fraction of the memory limit, so the
/// evidence of a growth survives the OOM kill that usually follows it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct AutoDumpConfig {
    pub enabled: bool,
    /// Fractions of the memory limit (the cgroup limit, or the host's
    /// total memory when the process has none), each in `(0, 1]`. One dump
    /// fires per threshold on each upward crossing.
    pub thresholds: Vec<f64>,
    /// Directory the dumps are written to, created if missing. When it
    /// cannot be created or written, the feature logs one warning and turns
    /// itself off.
    pub dir: String,
    /// How many dump files to keep; older ones are deleted.
    pub keep: usize,
}

impl Default for AutoDumpConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            thresholds: vec![0.8, 0.9],
            dir: "/var/lib/aisix/heap".into(),
            keep: 5,
        }
    }
}

impl Default for ObservabilityConfig {
    fn default() -> Self {
        Self {
            service_name: Self::default_service_name(),
            log_level: Self::default_log_level(),
            log_format: LogFormat::default(),
            log_output: LogOutput::default(),
            access_log: Self::default_access_log(),
            metrics: MetricsConfig::default(),
            debug: DebugListenerConfig::default(),
            heap_profiling: HeapProfilingConfig::default(),
        }
    }
}

impl ObservabilityConfig {
    /// Messages for setting values that are accepted but do nothing, one per
    /// value the operator actually wrote. The bootstrap warns with these
    /// once at startup: the config keeps loading, but "I configured it and
    /// saw no complaint" must not read as "it is working". A retired *key*
    /// needs no entry here — it is an unknown key, reported by
    /// [`Config::ignored_keys`].
    pub fn retired_settings(&self) -> Vec<&'static str> {
        RETIRED_METRIC_FAMILIES
            .iter()
            .filter(|(name, _)| self.metrics.labels.contains_key(*name))
            .map(|(_, warning)| *warning)
            .collect()
    }

    fn default_service_name() -> String {
        "aisix".into()
    }
    fn default_log_level() -> String {
        "warn".into()
    }
    const fn default_access_log() -> bool {
        true
    }
}

/// Metric families the gateway no longer emits whose name an
/// `observability.metrics.labels` entry may still carry: accepted and
/// ignored, and warned about at boot
/// ([`ObservabilityConfig::retired_settings`]), so a config written for an
/// older gateway still loads. Any other unknown family name fails boot.
/// Each entry is the family's name and the warning that names what, if
/// anything, replaced it.
pub const RETIRED_METRIC_FAMILIES: &[(&str, &str)] = &[
    (
        "aisix_llm_spend_micro_usd_total",
        "observability.metrics.labels names aisix_llm_spend_micro_usd_total, which this \
         gateway no longer emits; the entry is ignored. Delete it. Spend is the cost the \
         control plane records for each request.",
    ),
    (
        "aisix_budget_limit_usd",
        "observability.metrics.labels names aisix_budget_limit_usd, which is now \
         aisix_budget_limit; the entry is ignored. Rename it to aisix_budget_limit.",
    ),
    (
        "aisix_budget_spent_usd",
        "observability.metrics.labels names aisix_budget_spent_usd, which is now \
         aisix_budget_spent; the entry is ignored. Rename it to aisix_budget_spent.",
    ),
    (
        "aisix_budget_remaining_usd",
        "observability.metrics.labels names aisix_budget_remaining_usd, which is now \
         aisix_budget_remaining; the entry is ignored. Rename it to aisix_budget_remaining.",
    ),
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct MetricsConfig {
    pub prometheus: PrometheusConfig,
    /// Complete label selections by metric family name. An omitted family
    /// keeps its default labels; an empty list selects no business labels.
    /// Histogram buckets and summary quantiles keep their generated labels.
    /// Validated at startup; changing a selection requires a restart.
    /// Environment variables accept the whole map as one JSON object.
    #[serde(default, deserialize_with = "deserialize_metric_labels")]
    pub labels: std::collections::BTreeMap<String, Vec<String>>,
    /// Ordered User-Agent rules for the client classification in usage
    /// events, observability exports, and the by-client token metric.
    /// The first matching rule takes precedence over built-in clients.
    /// The gateway validates and compiles the rules at startup.
    ///
    /// Env-only deployments set the whole list as one JSON array:
    /// `AISIX_OBSERVABILITY__METRICS__CLIENT_TYPE_RULES='[{"pattern":"^py-bill/","client":"billing"}]'`.
    #[serde(default, deserialize_with = "deserialize_client_type_rules")]
    pub client_type_rules: Vec<ClientTypeRule>,
    /// Operator overrides for the histogram bucket edges
    /// (AISIX-Cloud#1226). These edges apply to the gateway's own
    /// Prometheus scrape surface. Validated at boot (fail-fast), never
    /// hot-reloaded.
    pub buckets: HistogramBucketsConfig,
    /// Remove the series of an API key (or of a user or a team, on the
    /// metrics that name no key) that has had no request for this many
    /// seconds, from `/metrics` and from memory. The gauges of a rate limit
    /// go this long after the key or its limit is gone, those of a budget
    /// this long after the key is gone. `0`, the default, keeps every series
    /// until the gateway restarts. A request counts when it ends, so this
    /// has to be longer than the longest one. Read at startup.
    pub expire_after_idle_secs: u64,
}

impl MetricsConfig {
    /// The shortest [`Self::expire_after_idle_secs`]. Below a usual scrape
    /// interval, a series could go before Prometheus has read it.
    pub const SHORTEST_EXPIRE_AFTER_IDLE_SECS: u64 = 60;

    /// [`Self::expire_after_idle_secs`], `None` when it is off.
    pub fn expire_after_idle(&self) -> Option<Duration> {
        (self.expire_after_idle_secs > 0).then(|| Duration::from_secs(self.expire_after_idle_secs))
    }
}

fn deserialize_metric_labels<'de, D>(
    deserializer: D,
) -> Result<std::collections::BTreeMap<String, Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Labels {
        Map(std::collections::BTreeMap<String, Vec<String>>),
        Json(String),
    }
    match Labels::deserialize(deserializer)? {
        Labels::Map(labels) => Ok(labels),
        Labels::Json(raw) => serde_json::from_str(&raw).map_err(serde::de::Error::custom),
    }
}

/// Per-metric bucket-edge overrides, in seconds. An unset field keeps that
/// metric's built-in default; the defaults deliberately differ per metric
/// because the three distributions do (see `aisix_obs::metrics`). Edges
/// must be finite, positive and strictly ascending; the `+Inf` bucket is
/// appended by the exporter and must not be listed.
///
/// Changing these changes the Prometheus metric contract: dashboards and
/// recording rules that hardcode an `le` value break, and previously
/// recorded series are not comparable across the change.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct HistogramBucketsConfig {
    /// `aisix_request_e2e_latency_seconds`
    pub request_e2e_latency: Option<Vec<f64>>,
    /// `aisix_request_ttft_seconds`
    pub request_ttft: Option<Vec<f64>>,
    /// `aisix_guardrail_latency_seconds`
    pub guardrail_latency: Option<Vec<f64>>,
    /// `aisix_a2a_ttfb_seconds`
    ///
    /// Separate from `request_ttft` on purpose: an agent's wait for its first
    /// event and a model's wait for its first token have the same shape but
    /// not the same range — an A2A task may think for minutes before it says
    /// anything. Defaults to the same edges as `request_ttft`.
    pub a2a_ttfb: Option<Vec<f64>>,
}

/// One rule matches the inbound `User-Agent` after removing control
/// characters and capping it at 256 characters. The regex is
/// case-insensitive and unanchored by default. A match emits the rule's
/// fixed `client` value as `client_type`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
pub struct ClientTypeRule {
    pub pattern: String,
    pub client: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct PrometheusConfig {
    pub enabled: bool,
    pub path: String,
    /// Bind address of the **dedicated** metrics listener (default
    /// `0.0.0.0:9090`). The scrape endpoint always lives on its own
    /// listener — identical in standalone and managed mode — so the
    /// scrape surface never depends on which other listeners a
    /// deployment binds. The admin listener does not serve `/metrics`.
    pub addr: String,
}

impl PrometheusConfig {
    pub const DEFAULT_ADDR: &'static str = "0.0.0.0:9090";

    /// What the metrics listener serves beside the scrape endpoint, so `path`
    /// cannot be one of them.
    pub const OTHER_PATHS: [&'static str; 5] = [
        "/livez",
        "/readyz",
        "/status/config",
        "/status/ready",
        "/status/models",
    ];
}

impl Default for PrometheusConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            path: "/metrics".into(),
            addr: Self::DEFAULT_ADDR.into(),
        }
    }
}

/// Boot-level cache backend availability (#519 B.8).
///
/// The in-process memory cache is always built; the redis cache is
/// built iff `redis` is set. Which instance serves a given request is
/// selected by the matched `CachePolicy.backend` (etcd-managed, per
/// policy) — NOT by this struct.
///
/// `backend` is a legacy knob kept parsing for config compatibility:
/// it no longer selects "the one global cache". Its only remaining
/// effect is fail-fast validation — `backend = "redis"` without a
/// `redis` block is rejected at boot.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct CacheConfig {
    pub backend: CacheBackend,
    pub redis: Option<RedisConnConfig>,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            backend: CacheBackend::Memory,
            redis: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum CacheBackend {
    Memory,
    Redis,
}

/// Connection topology for a shared Redis backend (cache + rate-limit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum RedisMode {
    /// One Redis endpoint (`url`). The historical default.
    #[default]
    Single,
    /// Redis Cluster — seeded from `nodes`, topology discovered at connect.
    Cluster,
    /// Redis Sentinel — the master is discovered (and re-discovered after
    /// failover) via `sentinels` for the group named `master_name`.
    Sentinel,
}

/// Shared connection shape for the Redis-backed response cache and the
/// shared rate-limit counter store. `mode` selects the topology; the
/// fields each mode needs are validated at boot ([`Self::validate`]):
///
/// - `single`   → `url` (e.g. `redis://host:6379`)
/// - `cluster`  → `nodes` (one or more seed node URLs)
/// - `sentinel` → `sentinels` (sentinel node URLs) + `master_name`
///
/// Credentials and TLS (`rediss://`) can travel inside the URLs, and the
/// **data node** — the `single` endpoint, the cluster nodes, or the
/// Sentinel-discovered master — can also be authenticated explicitly
/// with `username` + `password` (Redis ACL) and `database`. The explicit
/// fields apply in every mode and **override** whatever the URL carries.
/// Sentinel-node auth still travels in the `sentinels` URLs, so Sentinel
/// and master credentials may differ.
///
/// To keep secrets out of the config file, supply `password` via the
/// matching env var instead, e.g. `AISIX_RATELIMIT__REDIS__PASSWORD`.
/// That is the shape the precedence rule exists for: a value injected
/// through the environment is no use if a stale credential left in `url`
/// quietly outranks it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct RedisConnConfig {
    pub mode: RedisMode,
    /// Single-node URL. Required when `mode = single`.
    pub url: Option<String>,
    /// Cluster seed node URLs. Required (≥1) when `mode = cluster`.
    pub nodes: Vec<String>,
    /// Sentinel node URLs. Required (≥1) when `mode = sentinel`.
    pub sentinels: Vec<String>,
    /// Monitored master group name. Required when `mode = sentinel`.
    pub master_name: Option<String>,
    /// ACL username for the data node. Applied in every mode, and it
    /// overrides any username the URL carries.
    pub username: Option<String>,
    /// Password for the data node. Applied in every mode, and it
    /// overrides any password the URL carries.
    pub password: Option<String>,
    /// Database index for the data node (default 0). Overrides the one
    /// the URL's path carries. Not applicable to `cluster` (Redis
    /// Cluster only has DB 0), where it is not sent at all. A value the
    /// server does not have is reported as a refusal rather than as an
    /// outage — the server answered — and the backend serves degraded
    /// until it is corrected.
    pub database: Option<i64>,
    /// Trust settings for a `rediss://` connection. Independent of
    /// `upstream.tls` because the cache/rate-limit backend sits inside
    /// the deployment and is usually issued by a different authority
    /// than the model endpoints.
    ///
    /// Only consulted for `rediss://` URLs; a plaintext `redis://`
    /// connection never negotiates TLS regardless of what is set here.
    pub tls: OutboundTlsConfig,
    /// Seconds a single Redis round trip may take before it is
    /// abandoned, and the budget the startup connection is given — once
    /// per endpoint a `cluster`/`sentinel` discovery may have to walk,
    /// plus one. Default [`DEFAULT_REDIS_TIMEOUT_SECS`].
    ///
    /// Every consumer of this connection fails **open** on a Redis error
    /// (the rate limiter falls back to per-replica counters, the caches
    /// to a miss), but that only helps if the error actually arrives.
    /// A peer that stops answering without closing the socket — host
    /// down, network partition, a stopped container — leaves the command
    /// blocked on TCP retransmission for minutes, so without a bound the
    /// request hangs instead of degrading.
    ///
    /// Must be at least 1; there is deliberately no "unbounded" setting.
    pub timeout_secs: u64,
}

/// Default bound on one Redis round trip / connection attempt.
/// Generous enough that a healthy in-cluster Redis never trips it, short
/// enough that an unreachable one degrades a request instead of hanging it.
pub const DEFAULT_REDIS_TIMEOUT_SECS: u64 = 5;

impl Default for RedisConnConfig {
    fn default() -> Self {
        Self {
            mode: RedisMode::default(),
            url: None,
            nodes: Vec::new(),
            sentinels: Vec::new(),
            master_name: None,
            username: None,
            password: None,
            database: None,
            tls: OutboundTlsConfig::default(),
            timeout_secs: DEFAULT_REDIS_TIMEOUT_SECS,
        }
    }
}

impl RedisConnConfig {
    /// Fail-fast check that the fields the selected `mode` needs are
    /// present. `ctx` labels the offending block (e.g. `cache.redis`).
    pub fn validate(&self, ctx: &str) -> Result<(), String> {
        let non_empty = |v: &[String]| v.iter().any(|s| !s.trim().is_empty());
        match self.mode {
            RedisMode::Single => {
                if self.url.as_deref().unwrap_or("").trim().is_empty() {
                    return Err(format!("{ctx}.url is required when mode = single"));
                }
            }
            RedisMode::Cluster => {
                if !non_empty(&self.nodes) {
                    return Err(format!(
                        "{ctx}.nodes must list at least one node when mode = cluster"
                    ));
                }
            }
            RedisMode::Sentinel => {
                if !non_empty(&self.sentinels) {
                    return Err(format!(
                        "{ctx}.sentinels must list at least one sentinel when mode = sentinel"
                    ));
                }
                if self.master_name.as_deref().unwrap_or("").trim().is_empty() {
                    return Err(format!(
                        "{ctx}.master_name is required when mode = sentinel"
                    ));
                }
            }
        }
        if self.timeout_secs == 0 {
            return Err(format!(
                "{ctx}.timeout_secs must be at least 1 second (an unbounded Redis \
                 command blocks the request instead of failing open)"
            ));
        }
        match (&self.tls.client_cert_file, &self.tls.client_key_file) {
            (Some(_), None) => {
                return Err(format!(
                    "{ctx}.tls.client_cert_file requires {ctx}.tls.client_key_file"
                ));
            }
            (None, Some(_)) => {
                return Err(format!(
                    "{ctx}.tls.client_key_file requires {ctx}.tls.client_cert_file"
                ));
            }
            _ => {}
        }
        Ok(())
    }
}

/// Rate-limit counter backend (api7/AISIX-Cloud#798).
///
/// `Memory` is the default: per-process fixed-window counters, so an
/// N-replica cluster enforces N× the configured limit. `Redis` shares
/// the counters across replicas via a single Redis so the whole cluster
/// enforces one global window. The `redis` block is required iff
/// `backend = redis` (validated at boot). Reuses [`RedisConnConfig`]
/// for the connection shape, so it supports `single`/`cluster`/`sentinel`
/// modes too; may point at the same Redis as `cache` (keys are namespaced
/// `aisix:rl:`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct RateLimitConfig {
    pub backend: RateLimitBackend,
    pub redis: Option<RedisConnConfig>,
    /// Seconds after which an unreleased concurrency slot is reclaimed
    /// (crashed replica / hung upstream). Generous enough for a long
    /// streaming response. Redis backend only.
    pub concurrency_ttl_secs: u64,
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        Self {
            backend: RateLimitBackend::Memory,
            redis: None,
            concurrency_ttl_secs: 300,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum RateLimitBackend {
    Memory,
    Redis,
}

/// Deployment-wide behaviour for outbound calls to LLM providers: the
/// connection layer, plus the retry budget every dispatch starts from.
///
/// These are deployment properties of the network path to the upstream, not
/// per-tenant configuration, so they live in the DP config file rather than
/// on a Model or ProviderKey resource. A tenant that needs a different
/// budget for one model overrides it with `Model.retries`.
///
/// The defaults exist because reqwest's own are wrong for a gateway sitting
/// behind an LB/NAT/proxy hop: no connect timeout, TCP keepalive off, and a
/// 90s pooled-connection lifetime that outlives the idle timeout of a
/// typical hop — so a connection reaped upstream can still be handed out
/// here, and the request fails with an opaque transport error.
///
/// Every duration accepts `0` to disable that individual knob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct UpstreamConfig {
    /// Deployment-wide default for `Model.timeout`: the end-to-end deadline
    /// in milliseconds for non-streaming upstream calls (and the fallback
    /// budget for streaming ones, below). Applies to every model that sets
    /// neither its own `timeout` nor a group-level one. `0` restores the
    /// pre-default behaviour: no deadline at all.
    ///
    /// The default matches the LiteLLM proxy's `request_timeout` (6000 s).
    /// It is a backstop against an upstream that accepted the connection
    /// and then goes silent forever — not a responsiveness target, which
    /// is what per-model `timeout` is for. Deliberately generous so it can
    /// never cut down a legitimate long request (deep-reasoning calls run
    /// past 10 minutes).
    pub timeout_ms: u64,
    /// Deployment-wide default for `Model.stream_timeout`: the maximum gap
    /// in milliseconds between upstream streaming chunks. `0` (the
    /// default) falls back to `timeout_ms`, mirroring how an unset
    /// `Model.stream_timeout` falls back to `Model.timeout`.
    pub stream_timeout_ms: u64,
    /// Max time for DNS + TCP + TLS before an attempt fails. Without it a
    /// black-holed upstream is bounded only by the model's overall timeout.
    /// On `/v1/realtime` it also covers the WebSocket handshake exchange,
    /// which has no other deadline — the session idle limit only starts
    /// once the socket is up.
    pub connect_timeout_ms: u64,
    /// Idle seconds before the kernel sends its first TCP keepalive probe.
    /// Keeps a long wait for a slow first token from being reaped by a NAT
    /// or LB idle timer. `0` turns keepalive off.
    pub tcp_keepalive_secs: u64,
    /// Seconds between subsequent keepalive probes. `0` leaves it to the
    /// operating system.
    pub tcp_keepalive_interval_secs: u64,
    /// Unacknowledged probes before the kernel drops the connection. `0`
    /// leaves it to the operating system.
    pub tcp_keepalive_retries: u32,
    /// How long an idle connection may sit in the pool before it is
    /// discarded. **Keep this below the shortest idle timeout on the path
    /// to the provider** (LB, NAT gateway, corporate proxy, service mesh),
    /// or the pool will hand out connections the far end already closed.
    pub pool_idle_timeout_secs: u64,
    /// Cap on idle connections kept per upstream host. `null` (the
    /// default) leaves reqwest's unbounded behaviour.
    pub pool_max_idle_per_host: Option<usize>,
    /// Retry attempts after a 5xx or transport failure, applied to every
    /// dispatch that does not override it via `Model.retries` or a model
    /// group's `routing.retries`. `0` disables retrying deployment-wide.
    /// This default does not re-send a request that timed out, nor retry
    /// while a group has another target to move on to; the two overrides do.
    ///
    /// The default matches the OpenAI SDK / LiteLLM router default (2), so
    /// a transient upstream fault is absorbed instead of surfacing to the
    /// caller. Raising it multiplies the load a failing upstream sees:
    /// each retry re-sends the full request body, and stacks on top of any
    /// retry the provider's own edge performs.
    pub retries: u32,
    /// Trust and handshake settings for every TLS connection the gateway
    /// opens to an upstream peer — see [`UpstreamTlsConfig`].
    pub tls: UpstreamTlsConfig,
    /// Downloading a chat request's media URL for an upstream that cannot
    /// read one itself — see [`MediaFetchConfig`].
    pub media_fetch: MediaFetchConfig,
    /// Amazon Bedrock endpoints the provider key does not name — see
    /// [`BedrockUpstreamConfig`].
    pub bedrock: BedrockUpstreamConfig,
}

/// Amazon Bedrock endpoints beyond the `bedrock-runtime` one a provider key
/// names with `api_base`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct BedrockUpstreamConfig {
    /// Base URL of Bedrock Mantle, where a token count for a Claude model is
    /// asked when `bedrock-runtime`'s CountTokens refuses
    /// that model (`POST {mantle_endpoint}/anthropic/v1/messages/count_tokens`,
    /// signed with the provider key's credentials). `null` (the default)
    /// derives the public regional host from the provider key's region,
    /// `https://bedrock-mantle.{region}.api.aws`; set it for a private
    /// (VPC endpoint) or GovCloud deployment. One value serves every
    /// Bedrock provider key.
    pub mantle_endpoint: Option<String>,
}

/// When a chat request carries an image, audio or file part as a URL and
/// the target upstream cannot read that URL (Amazon Bedrock, Claude on
/// Vertex AI, an `http://` URL toward Anthropic or Gemini), the gateway
/// downloads it and sends the bytes inline. An upstream that reads the URL
/// itself still gets the URL.
///
/// Which addresses the download may reach is
/// [`OutboundConfig::ssrf_protection`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct MediaFetchConfig {
    /// `false` refuses a media URL the target upstream cannot read with a
    /// 400 instead of downloading it.
    pub enabled: bool,
    /// Largest body accepted per URL, in bytes. A larger download is
    /// abandoned and the request refused with a 400.
    pub max_bytes: u64,
}

impl Default for MediaFetchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_bytes: 50 * 1024 * 1024,
        }
    }
}

/// Outbound requests to a URL neither the operator nor the configured service
/// chose: the media download (`upstream.media_fetch`), whose URL an API caller
/// supplied, and an OAuth document or endpoint an MCP server's metadata names on
/// another authority (scheme, host and port) than the server's `url`. Configured
/// URLs — a provider key's `api_base`, guardrail, MCP and A2A endpoints, a trust
/// provider and its discovery document, an MCP server's configured OAuth endpoints
/// and what it publishes on its own authority, JWKS, exporters — are not governed
/// by it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct OutboundConfig {
    /// Server-side request forgery protection — see
    /// [`SsrfProtectionConfig`].
    pub ssrf_protection: SsrfProtectionConfig,
}

/// Keeps a URL the operator did not choose from reaching the operator's own
/// network.
///
/// On, every address such a request connects to must be publicly routable
/// (not loopback, private, link-local, CGNAT, cloud metadata, benchmarking
/// `198.18.0.0/15`, …). A host name is resolved and every address in the
/// answer checked; a direct connection goes only to those addresses, and
/// each redirect hop of a media download is checked the same way (the OAuth
/// requests follow no redirects). When an `HTTP(S)_PROXY`
/// applies to the URL, the name is resolved and checked the same way
/// before the request is handed to the proxy, which then resolves it
/// again itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct SsrfProtectionConfig {
    /// `false` turns the address check off entirely: the request is an
    /// ordinary fetch and `allowed_hosts` is ignored.
    pub enabled: bool,
    /// Hosts a request may reach even though they resolve to a
    /// non-public address, as `host` (any port) or `host:port`; an IPv6
    /// address is written in brackets when it carries a port
    /// (`[fd00::1]:8080`).
    pub allowed_hosts: Vec<String>,
}

impl Default for SsrfProtectionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            allowed_hosts: Vec::new(),
        }
    }
}

impl Default for UpstreamConfig {
    fn default() -> Self {
        Self {
            timeout_ms: DEFAULT_UPSTREAM_TIMEOUT_MS,
            stream_timeout_ms: 0,
            connect_timeout_ms: 5_000,
            tcp_keepalive_secs: 60,
            tcp_keepalive_interval_secs: 30,
            tcp_keepalive_retries: 5,
            pool_idle_timeout_secs: 30,
            pool_max_idle_per_host: None,
            retries: DEFAULT_UPSTREAM_RETRIES,
            tls: UpstreamTlsConfig::default(),
            media_fetch: MediaFetchConfig::default(),
            bedrock: BedrockUpstreamConfig::default(),
        }
    }
}

/// Trust settings for a class of TLS connections the gateway *opens*.
///
/// Used twice, because the two peer classes are issued certificates by
/// different authorities and must be configurable apart: `upstream.tls`
/// covers everything the gateway calls out to on a request path — the
/// provider bridges, guardrail services, MCP and A2A upstreams, the
/// OIDC/JWKS fetches, the Realtime WebSocket, Bedrock, and the
/// log-export object stores — while a `redis.tls` block covers the
/// shared cache / rate-limit backend.
///
/// Scope note: this is the connection the gateway makes as a *client*.
/// The certificate the gateway *presents* on its own listeners is
/// `proxy.tls` / `admin.tls`, and the etcd channel keeps its own
/// [`EtcdTlsConfig`] because it is a control-plane link whose bundle is
/// issued by the control plane rather than configured by the operator.
///
/// Without any of this set, the trust store is the platform's: the
/// built-in root set plus whatever `SSL_CERT_FILE` / `SSL_CERT_DIR`
/// point at. Those environment variables keep working and stay
/// additive, but they are process-wide and cannot be expressed per
/// peer class, which is what `ca_file` is for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct OutboundTlsConfig {
    /// Path to a PEM file holding one or more certificates to trust as
    /// issuers, for upstreams whose certificate is signed by a private
    /// or enterprise CA.
    ///
    /// **Additive**: these are trusted *in addition to* the built-in
    /// roots, so adding a private CA never stops a public provider from
    /// being reachable. Every certificate in the file is loaded, so a
    /// full chain in one bundle works.
    pub ca_file: Option<String>,
    /// Path to a PEM client certificate presented to upstreams that
    /// require mutual TLS. Must be set together with `client_key_file`.
    pub client_cert_file: Option<String>,
    /// Path to the PEM private key for `client_cert_file`.
    pub client_key_file: Option<String>,
    /// Whether the upstream's certificate is verified at all.
    ///
    /// Setting this to `false` accepts any certificate, including an
    /// expired one, one issued for a different host, and one presented
    /// by an interceptor — which removes the only protection against a
    /// machine-in-the-middle reading and rewriting every prompt,
    /// response, and upstream API key that crosses the connection.
    /// Intended for a test environment where the alternative is not
    /// running at all; prefer `ca_file` everywhere else.
    pub verify: bool,
    /// Enable hybrid post-quantum key exchange (`X25519MLKEM768`) on outbound
    /// TLS 1.3 handshakes.
    ///
    /// On by default. Set `false` to restrict outbound TLS handshakes on
    /// supported HTTP, WebSocket, and MCP upstreams to classical key exchange
    /// groups (`X25519`, `secp256r1`, `secp384r1`) when an upstream endpoint,
    /// corporate firewall, or TLS middlebox drops or stalls on large
    /// post-quantum ClientHello messages.
    ///
    /// Exceptions: `cache.redis.tls`, `ratelimit.redis.tls`, AWS SDK paths
    /// (Bedrock), and object-store exports (S3, GCS, Azure) do not support
    /// restricting TLS key-exchange groups; setting `false` logs a warning and
    /// keeps the default key-exchange groups.
    pub post_quantum_key_exchange: bool,
}

impl Default for OutboundTlsConfig {
    fn default() -> Self {
        Self {
            ca_file: None,
            client_cert_file: None,
            client_key_file: None,
            verify: true,
            post_quantum_key_exchange: true,
        }
    }
}

impl OutboundTlsConfig {
    /// Whether anything here departs from the platform default trust
    /// behaviour. Used to keep the "no TLS config" path building exactly
    /// the client it built before this block existed.
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }
}

/// `upstream.tls`: the [`OutboundTlsConfig`] trust settings, plus the
/// handshake policy that governs every TLS connection the gateway opens.
///
/// The two policy keys reach further than the trust settings: besides
/// the upstream peers, they also govern the connections to Redis, etcd,
/// the control plane, object-store exports and the AWS SDK, which is why
/// they exist only here and not on a `redis.tls` block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct UpstreamTlsConfig {
    /// Path to a PEM file holding one or more certificates to trust as
    /// issuers, for upstreams whose certificate is signed by a private
    /// or enterprise CA. Additive to the built-in roots.
    pub ca_file: Option<String>,
    /// Path to a PEM client certificate presented to upstreams that
    /// require mutual TLS. Must be set together with `client_key_file`.
    pub client_cert_file: Option<String>,
    /// Path to the PEM private key for `client_cert_file`.
    pub client_key_file: Option<String>,
    /// Whether the upstream's certificate is verified at all. See
    /// [`OutboundTlsConfig::verify`].
    pub verify: bool,
    /// Enable hybrid post-quantum key exchange (`X25519MLKEM768`) on
    /// outbound TLS 1.3 handshakes. See
    /// [`OutboundTlsConfig::post_quantum_key_exchange`], including the
    /// connections it does not reach.
    pub post_quantum_key_exchange: bool,
    /// Lowest TLS version the gateway negotiates on any TLS connection it
    /// opens: `TLSv1.2` or `TLSv1.3`. Absent, TLS 1.2 and TLS 1.3 are both
    /// offered.
    ///
    /// Unlike the trust settings above, this governs every outbound TLS
    /// connection: upstream peers, Redis, etcd, the control plane,
    /// object-store exports and the AWS SDK.
    pub min_version: Option<TlsMinVersion>,
    /// Key-exchange groups offered on every TLS connection the gateway
    /// opens, by IANA TLS Supported Groups name (`X25519MLKEM768`,
    /// `x25519`, `secp256r1`, `secp384r1`, …), matched case-insensitively,
    /// most preferred first. A peer that supports none of them is refused —
    /// there is no fallback to another group. Absent, the TLS library's
    /// default groups apply.
    ///
    /// Reaches the same connections as `min_version`. While it is set, a
    /// Provider Key's `tls.post_quantum_key_exchange: false` is ignored
    /// with a warning. Cannot be combined with
    /// `post_quantum_key_exchange: false`; an empty list, or a name this
    /// build's crypto provider does not offer, fails the boot.
    pub key_exchange_groups: Option<Vec<String>>,
}

impl Default for UpstreamTlsConfig {
    fn default() -> Self {
        let trust = OutboundTlsConfig::default();
        Self {
            ca_file: trust.ca_file,
            client_cert_file: trust.client_cert_file,
            client_key_file: trust.client_key_file,
            verify: trust.verify,
            post_quantum_key_exchange: trust.post_quantum_key_exchange,
            min_version: None,
            key_exchange_groups: None,
        }
    }
}

impl UpstreamTlsConfig {
    /// Whether anything here departs from the default behaviour.
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }

    /// The trust settings, in the shape every outbound TLS block shares.
    pub fn trust(&self) -> OutboundTlsConfig {
        OutboundTlsConfig {
            ca_file: self.ca_file.clone(),
            client_cert_file: self.client_cert_file.clone(),
            client_key_file: self.client_key_file.clone(),
            verify: self.verify,
            post_quantum_key_exchange: self.post_quantum_key_exchange,
        }
    }
}

/// Deployment-wide retry default. Matches `openai.DEFAULT_MAX_RETRIES`,
/// which is also what the LiteLLM router falls back to when neither
/// `router_settings.num_retries` nor `litellm_settings.num_retries` is set.
pub const DEFAULT_UPSTREAM_RETRIES: u32 = 2;

/// Deployment-wide request-timeout default: 6000 s, matching the LiteLLM
/// proxy's `request_timeout`. See [`UpstreamConfig::timeout_ms`].
pub const DEFAULT_UPSTREAM_TIMEOUT_MS: u64 = 6_000_000;

/// Connection-layer settings for the inbound side — the client (or the
/// gateway in front of this one) talking to the proxy and admin listeners.
///
/// The mirror image of [`UpstreamConfig`]: that one governs the pool the
/// gateway *dials out* with, this one governs the connections it *accepts*.
/// Both matter in a multi-hop chain, where the rule is that every node's
/// client-side idle timeout must stay below the next node's server-side one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct DownstreamConfig {
    /// How long an accepted connection may sit idle — response fully
    /// written, no next request started — before the gateway closes it.
    /// Applies to both listeners, and to HTTP/1.1 only.
    ///
    /// `0` (the default) never closes an idle connection, leaving that to
    /// the peer. That default is deliberate: a gateway in front of this one
    /// pools its own connections (Envoy's upstream idle default is an hour),
    /// and closing first is exactly what hands *it* a stale connection. Set
    /// this **above** the pool idle timeout of whatever sits in front, and
    /// only when idle connections need reclaiming.
    ///
    /// This timeout never interrupts a request in flight, however long it
    /// runs: it only arms once the connection is between requests. A client
    /// that stops sending its body or stops taking the response is bounded by
    /// the two stall timeouts below.
    ///
    /// A newly accepted connection is bounded either way: one that has not
    /// sent its first bytes within 60 seconds (or within this timeout when it
    /// is set and shorter), or has not completed its TLS handshake within 60
    /// seconds, is closed.
    pub idle_timeout_secs: u64,
    /// Interval between SSE heartbeats sent on a streaming response while
    /// the upstream produces nothing: a comment (`:\n\n`), or on a Gemini
    /// stream a response with no candidates.
    ///
    /// Keeps a proxy between the client and the gateway from treating a
    /// model that is slow to its first token as an abandoned connection.
    /// `0` disables the heartbeat.
    pub sse_keepalive_interval_secs: u64,
    /// How long a request body may go without delivering another byte while
    /// the gateway is waiting for it, before the request is answered `408`
    /// and its HTTP/1.1 connection closed.
    ///
    /// Measured between two arrivals, never over the whole upload: a slow
    /// upload that keeps moving is not affected however long it takes.
    /// `0` waits forever.
    pub request_body_stall_timeout_secs: u64,
    /// How long response bytes may wait for a client that takes none of
    /// them, before its connection (HTTP/2: that one stream) is closed.
    ///
    /// Runs only while the gateway holds data the client is not accepting.
    /// An upstream that is silent, or the pause between two heartbeats, does
    /// not count. `0` waits forever.
    pub write_stall_timeout_secs: u64,
}

impl Default for DownstreamConfig {
    fn default() -> Self {
        Self {
            idle_timeout_secs: 0,
            sse_keepalive_interval_secs: 15,
            request_body_stall_timeout_secs: 60,
            write_stall_timeout_secs: 300,
        }
    }
}

/// What the gateway does between receiving SIGINT/SIGTERM and exiting.
///
/// The shutdown signal makes `/readyz` answer 503 immediately, but a load
/// balancer only learns that on its next health check — and keeps sending
/// new connections until then. Closing the listener at signal time would
/// therefore refuse every connection routed inside that blind window. So
/// the gateway keeps serving after the signal, and only stops accepting
/// once the balancer has had time to withdraw it AND nothing is left in
/// flight.
///
/// Once it does stop accepting, in-flight requests drain without a
/// deadline — an inference call or an SSE stream may run for minutes.
/// The platform caps the whole sequence (Kubernetes
/// `terminationGracePeriodSeconds`, systemd `TimeoutStopSec`), which is
/// the only hard bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct ShutdownConfig {
    /// Minimum seconds to keep accepting new connections after the
    /// shutdown signal, while `/readyz` already answers 503.
    ///
    /// Size it above the detection latency of whatever load-balances this
    /// instance — a Kubernetes readiness probe needs `periodSeconds x
    /// failureThreshold`, an external balancer its own check interval
    /// times its retry count. Too low and the listener closes while the
    /// balancer is still routing to it; too high only delays the exit.
    ///
    /// The window is a *minimum*, not a deadline: after it elapses the
    /// gateway still waits for the in-flight count to reach zero before it
    /// stops accepting, so a balancer that is slower than configured
    /// cannot make it close under live traffic.
    ///
    /// `0` drops the window entirely: the gateway stops accepting as soon
    /// as nothing is in flight. Only correct when nothing routes to this
    /// instance by health check.
    pub min_drain_secs: u64,
}

impl Default for ShutdownConfig {
    fn default() -> Self {
        Self { min_drain_secs: 30 }
    }
}

/// Gateway-local sources of `$secret://` references.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(test, derive(schemars::JsonSchema))]
#[serde(default)]
pub struct SecretsConfig {
    /// Directory `$secret://file/<path>` references are read below, such as
    /// a mounted Kubernetes Secret. A file outside it is never read, through
    /// a symlink or otherwise. Unset (or empty), such references cannot be
    /// read.
    pub file_dir: Option<String>,
    /// How long a starting gateway stays unready for referenced secrets that
    /// could not be read yet because the store does not answer or limits the
    /// requests, in seconds. An answer such as "not found" ends the wait for
    /// its secret. `0` does not wait.
    pub startup_wait_seconds: u64,
}

impl Default for SecretsConfig {
    fn default() -> Self {
        Self {
            file_dir: None,
            startup_wait_seconds: 60,
        }
    }
}

impl SecretsConfig {
    pub fn file_dir(&self) -> Option<&std::path::Path> {
        self.file_dir
            .as_deref()
            .filter(|dir| !dir.trim().is_empty())
            .map(std::path::Path::new)
    }
}

/// Every top-level setting of [`Config`], spelled as the environment
/// source sees it — `AISIX_` stripped and lowercased.
///
/// A variable whose first segment is outside this set is not a setting at
/// all and is dropped by [`EnvOverrides`], with a warning that names what
/// injects such variables, rather than reported as an ignored key.
/// `config_top_level_keys_match_the_struct` fails the build when a field
/// is added or renamed without this list following.
const TOP_LEVEL_ENV_KEYS: [&str; 15] = [
    "admin",
    "bedrock_endpoint_url",
    "cache",
    "downstream",
    "etcd",
    "id_signing_key",
    "managed",
    "observability",
    "outbound",
    "proxy",
    "ratelimit",
    "resources_file",
    "secrets",
    "shutdown",
    "upstream",
];

/// `AISIX_*` variables the gateway reads by name somewhere other than the
/// configuration loader. They are deliberate, so they are dropped without
/// a warning.
///
/// Spelled as the environment source sees them, as in
/// [`TOP_LEVEL_ENV_KEYS`]: `AISIX_CONFIG` → `config`.
const NON_CONFIG_ENV_KEYS: [&str; 2] = [
    // `--config`'s env fallback (clap, `aisix-server`).
    "config",
    // Selects which baked config the container entrypoint execs with.
    "config_path",
];

/// The `AISIX_*` variables the configuration loader consumes, split from
/// the ones it must leave alone.
struct EnvOverrides {
    /// Handed to the `Environment` source in place of the real
    /// environment.
    source: HashMap<String, String>,
    /// Warnings for variables that name no setting, one per variable.
    /// Rendered here and emitted by the binary once the tracing
    /// subscriber exists — config loading runs before it.
    warnings: Vec<String>,
}

impl EnvOverrides {
    fn from_env() -> Self {
        Self::partition(std::env::vars())
    }

    fn partition(vars: impl Iterator<Item = (String, String)>) -> Self {
        // config-rs lowercases before it matches the prefix, so the
        // environment's own casing never decides whether a variable is an
        // override. Match it.
        const PREFIX: &str = "aisix_";
        let mut source = HashMap::new();
        let mut warnings = Vec::new();

        for (name, value) in vars {
            let lowered = name.to_lowercase();
            let Some(key) = lowered.strip_prefix(PREFIX) else {
                // Not ours; the environment source would skip it anyway.
                continue;
            };
            if NON_CONFIG_ENV_KEYS.contains(&key) {
                continue;
            }
            // Judged on the FIRST segment, not on whether the key is
            // nested at all. A key whose head names a real section was
            // meant as a setting, so it keeps reaching the deserializer
            // typo and all (`AISIX_PROXY__BOGUS` is reported as an
            // ignored key);
            // a key whose head names nothing cannot be one however deeply
            // it is spelled. Nesting is `__`, but config-rs also treats a
            // literal `.` as a path separator, so both split the head.
            //
            // Service names may contain consecutive hyphens, and kubelet
            // folds each to `_` — so `aisix-oss--x` injects
            // `AISIX_OSS__X_SERVICE_HOST`, which reads as nested and is
            // exactly what a contains-`__` test would wave through to the
            // deserializer. The residue is a Service named for a section
            // (`aisix-proxy--x`), which is indistinguishable from an
            // operator's typo and is treated as one.
            let head = key
                .split("__")
                .next()
                .unwrap_or(key)
                .split('.')
                .next()
                .unwrap_or(key);
            if TOP_LEVEL_ENV_KEYS.contains(&head) {
                source.insert(name, value);
                continue;
            }
            // Leads with what is certain. Whether anything reads the
            // variable is NOT knowable here: the configuration that would
            // name it (etcd.password_env, a credential reference, a
            // resources-file `${…}`) has not been parsed yet, and calling
            // such a variable "ignored" is false on a deployment that
            // followed the shipped example.
            warnings.push(format!(
                "{name} was not applied as a configuration override: it names no \
                 gateway setting, and a nested setting is spelled \
                 AISIX_<SECTION>__<KEY>. If the configuration reads it by name \
                 (etcd.password_env, a resources-file interpolation) it still \
                 applies; otherwise nothing reads it — Kubernetes injects \
                 variables of this shape for every Service named aisix or \
                 aisix-*, which enableServiceLinks: false on the pod spec turns \
                 off."
            ));
        }

        Self { source, warnings }
    }
}

/// Every sequence field whose elements are scalars, as the dotted key the
/// `AISIX_*` environment source produces. The deployed chart injects gateway
/// config purely through env vars, and an unregistered sequence key does not
/// fall back to its default — the value fails to deserialize and the gateway
/// does not start. A `Vec<Struct>` cannot be expressed by comma-splitting;
/// those fields carry `deserialize_seq_or_json_string` and take one JSON
/// array instead. The test `env_only_deployments_can_set_every_sequence_field`
/// derives the sequence fields from the config types and fails on any that
/// neither mechanism covers.
///
/// Every other variable reaches its field as the text it is: guessing a
/// number or a boolean first would rewrite a password such as `0123456`.
const ENV_LIST_PARSE_KEYS: &[&str] = &[
    "etcd.endpoints",
    "admin.admin_keys",
    "proxy.real_ip.trusted_proxies",
    "proxy.request_id.accept_headers",
    "observability.metrics.buckets.request_e2e_latency",
    "observability.metrics.buckets.request_ttft",
    "observability.metrics.buckets.guardrail_latency",
    "observability.metrics.buckets.a2a_ttfb",
    "observability.heap_profiling.auto_dump.thresholds",
    "cache.redis.nodes",
    "cache.redis.sentinels",
    "ratelimit.redis.nodes",
    "ratelimit.redis.sentinels",
    "outbound.ssrf_protection.allowed_hosts",
    "upstream.tls.key_exchange_groups",
    "proxy.tls.key_exchange_groups",
    "admin.tls.key_exchange_groups",
];

/// Splits the variables naming one of [`ENV_LIST_PARSE_KEYS`] off, under
/// that key, from the ones holding a single value.
fn split_list_variables(
    vars: impl Iterator<Item = (String, String)>,
) -> (Vec<(&'static str, String)>, HashMap<String, String>) {
    let mut lists = Vec::new();
    let mut scalars = HashMap::new();
    for (name, value) in vars {
        let key = name.to_lowercase().replace("__", ".");
        let list = key
            .strip_prefix("aisix_")
            .and_then(|key| ENV_LIST_PARSE_KEYS.iter().find(|k| **k == key));
        match list {
            Some(list) => lists.push((*list, value)),
            None => {
                scalars.insert(name, value);
            }
        }
    }
    (lists, scalars)
}

/// The `AISIX_*` variable among `names` that set `key` or a value
/// containing it (`outbound.ssrf_protection.allowed_hosts[1]` comes from
/// `AISIX_OUTBOUND__SSRF_PROTECTION__ALLOWED_HOSTS`). The environment
/// overrides the file, so a match is where the value came from.
fn env_var_setting<'a>(names: &'a [String], key: &str) -> Option<&'a str> {
    names
        .iter()
        .find(|name| {
            let lowered = name.to_lowercase();
            let Some(set) = lowered.strip_prefix("aisix_") else {
                return false;
            };
            let set = set.replace("__", ".");
            key.strip_prefix(set.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '[']))
        })
        .map(String::as_str)
}

/// The `AISIX_*` variable among `names` that set a key inside `key`
/// (`AISIX_OBSERVABILITY__METRICS__OTLP__ENABLED` inside the ignored block
/// `observability.metrics.otlp`) — the converse of [`env_var_setting`].
fn env_var_within<'a>(names: &'a [String], key: &str) -> Option<&'a str> {
    names
        .iter()
        .find(|name| {
            let lowered = name.to_lowercase();
            lowered.strip_prefix("aisix_").is_some_and(|set| {
                set.replace("__", ".")
                    .strip_prefix(key)
                    .is_some_and(|rest| rest.starts_with(['.', '[']))
            })
        })
        .map(String::as_str)
}

impl Config {
    /// Warnings about `AISIX_*` environment variables that name no
    /// setting and were left out of the load.
    ///
    /// Returned rather than logged because the configuration is read
    /// before the tracing subscriber is installed — the binary emits these
    /// at WARN once it exists, the same way it reports retired settings.
    pub fn ignored_env_overrides() -> Vec<String> {
        EnvOverrides::from_env().warnings
    }

    /// One warning per key the file or an `AISIX_*` variable carried that
    /// names no setting — a typo, or a key a newer or older release
    /// defines. Such a key is ignored rather than failing the load, so a
    /// config that still carries a retired key keeps booting. Emitted by
    /// the binary at WARN for the same reason as
    /// [`Config::ignored_env_overrides`].
    pub fn ignored_keys(&self) -> Vec<String> {
        self.ignored_keys
            .iter()
            .map(|(key, var)| {
                let source = var
                    .as_deref()
                    .map(|var| format!(" (set by {var})"))
                    .unwrap_or_default();
                format!(
                    "{key}{source} is not a setting this gateway knows and was ignored. \
                     Check its spelling, or delete it if it was retired."
                )
            })
            .collect()
    }

    /// A load error, extended with the keys the load had ignored by then
    /// (a type error can stop it before later keys are read): a misspelled
    /// key is usually what left the required or valid setting missing that
    /// the error is about, and the ignored-key warnings are only logged for
    /// a configuration that loads.
    fn with_ignored_keys(
        err: BootstrapError,
        ignored: &[(String, Option<String>)],
    ) -> BootstrapError {
        match err {
            BootstrapError::Config(msg) if !ignored.is_empty() => {
                let keys: Vec<&str> = ignored.iter().map(|(key, _)| key.as_str()).collect();
                BootstrapError::Config(format!(
                    "{msg} (also ignored, as no setting this gateway knows: {})",
                    keys.join(", ")
                ))
            }
            other => other,
        }
    }

    /// Load + merge + validate.
    ///
    /// - If `path` is Some, the file is loaded (format inferred from extension).
    /// - Env vars prefixed `AISIX_` override anything in the file:
    ///   `AISIX_<SECTION>__<KEY>` for a nested setting, `AISIX_<KEY>` for a
    ///   top-level one. A variable matching neither is not a setting — it is
    ///   ignored and reported by [`Config::ignored_env_overrides`], with a
    ///   remedy specific to what injects them (a Kubernetes Service named
    ///   `aisix-*` contributes seven per pod).
    /// - A key that names no setting, in the file or under a real section
    ///   of the environment, is ignored and reported by
    ///   [`Config::ignored_keys`].
    /// - Basic invariants are checked (non-empty etcd endpoints, at least one
    ///   admin key, bind addresses parse).
    pub fn load_from_path(path: Option<&Path>) -> Result<Self, BootstrapError> {
        let mut cfg = Self::deserialize_sources(path)?;
        cfg.normalise_and_validate()
            .map_err(|err| Self::with_ignored_keys(err, &cfg.ignored_keys))?;
        Ok(cfg)
    }

    fn normalise_and_validate(&mut self) -> Result<(), BootstrapError> {
        if let Some(raw_base) = self.managed.cp_base_url.as_deref() {
            self.managed.cp_base_url = Some(normalise_cp_base_url(raw_base)?);
        }
        if let Some(raw_endpoint) = self.managed.cp_etcd_endpoint.as_deref() {
            self.managed.cp_etcd_endpoint = Some(normalise_cp_etcd_endpoint(raw_endpoint)?);
        }
        self.validate()
    }

    /// File + env merge and deserialization, without normalisation or
    /// validation.
    fn deserialize_sources(path: Option<&Path>) -> Result<Self, BootstrapError> {
        use ::config::{Config as CConfig, Environment, File};

        let mut builder = CConfig::builder();

        if let Some(p) = path {
            let source = File::from(p).required(true);
            builder = builder.add_source(source);
        }

        // config-rs default: when `separator` is set, the prefix
        // separator inherits from it — so `separator("__")` alone
        // would demand `AISIX__FOO__BAR` env vars. That's at odds
        // with the other AISIX services (and the existing docs,
        // Dockerfile, and e2e harness), which all use
        // `AISIX_FOO__BAR` (single underscore between prefix and
        // first key segment, double underscore for nested keys).
        // Pin prefix_separator explicitly so the two shapes are
        // distinct: `AISIX_` strips the prefix, `__` splits keys.
        let overrides = EnvOverrides::from_env();
        let env_names: Vec<String> = overrides.source.keys().cloned().collect();
        // Only the variables `EnvOverrides` kept. Handing the source an
        // explicit map is what lets a variable this process did not name be
        // dropped before config-rs turns it into a key the root struct has
        // to recognise.
        let (lists, scalars): (Vec<_>, HashMap<_, _>) =
            split_list_variables(overrides.source.into_iter());
        builder = builder.add_source(
            Environment::with_prefix("AISIX")
                .prefix_separator("_")
                .separator("__")
                .source(Some(scalars)),
        );
        for (key, value) in lists {
            let items: Vec<&str> = value.split(',').collect();
            builder = builder
                .set_override(key, items)
                .map_err(|e| BootstrapError::Config(format!("environment: {e}")))?;
        }

        let raw = builder
            .build()
            .map_err(|e| BootstrapError::Config(format!("build: {e}")))?;

        NESTED_IGNORED_KEYS.with(|keys| keys.borrow_mut().clear());
        let mut ignored = Vec::new();
        let result: Result<Self, _> =
            serde_path_to_error::deserialize(serde_ignored::Deserializer::new(raw, &mut |path| {
                ignored.push(dotted_path(&path))
            }));
        ignored.extend(NESTED_IGNORED_KEYS.with(|keys| std::mem::take(&mut *keys.borrow_mut())));
        let ignored: Vec<(String, Option<String>)> = ignored
            .into_iter()
            .map(|key| {
                let var = env_var_setting(&env_names, &key)
                    .or_else(|| env_var_within(&env_names, &key))
                    .map(str::to_owned);
                (key, var)
            })
            .collect();
        let cfg = result.map_err(|e| {
            let key = e.path().to_string();
            BootstrapError::Config(match key.as_str() {
                // The type error quotes the value, which is a key here.
                "admin.admin_keys" => {
                    "deserialize: admin.admin_keys: expected a list of keys".into()
                }
                "." => format!("deserialize: {}", e.inner()),
                _ => match env_var_setting(&env_names, &key) {
                    Some(var) => format!("deserialize: {key} (set by {var}): {}", e.inner()),
                    None => format!("deserialize: {key}: {}", e.inner()),
                },
            })
        });
        let mut cfg = cfg.map_err(|err| Self::with_ignored_keys(err, &ignored))?;
        cfg.ignored_keys = ignored;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), BootstrapError> {
        // Fail fast on an unusable rewrite rule: a broken rule would
        // otherwise surface at runtime as silently mis-routed or 404ing
        // legacy traffic, which is much harder to trace back to a typo in
        // one line of config.
        let host_pattern =
            regex::Regex::new(crate::host::HOST_PATTERN).expect("host pattern is valid");
        for (i, rule) in self.proxy.url_rewrites.iter().enumerate() {
            let ctx = || {
                rule.name
                    .clone()
                    .unwrap_or_else(|| format!("proxy.url_rewrites[{i}]"))
            };
            if let Some(hosts) = &rule.hosts {
                if hosts.is_empty() || hosts.iter().any(|host| !host_pattern.is_match(host)) {
                    return Err(BootstrapError::Config(format!(
                        "{}: hosts must be a non-empty list of hostnames or single-label \
                         wildcards such as *.example.com (no scheme, port, or path)",
                        ctx()
                    )));
                }
            }
            let regex = match regex::Regex::new(&rule.pattern) {
                Ok(regex) => regex,
                Err(e) => {
                    return Err(BootstrapError::Config(format!(
                        "{}: invalid match regex: {e}",
                        ctx()
                    )));
                }
            };
            // A pattern that matches the empty string would fire on every
            // request (zero-width match at position 0) and prepend the
            // template to every path.
            if regex.find("").is_some() {
                return Err(BootstrapError::Config(format!(
                    "{}: match must not match the empty string",
                    ctx()
                )));
            }
            // The template lands inside a URI path; a `?` would absorb the
            // caller's query into itself and a `#` would truncate the path
            // as a fragment — both silently. Reject them (and unprintables)
            // up front; capture-group expansions are safe because a request
            // path can never contain these characters raw.
            if let Some(bad) = rule
                .replacement
                .chars()
                .find(|c| matches!(c, '?' | '#') || c.is_whitespace() || c.is_control())
            {
                return Err(BootstrapError::Config(format!(
                    "{}: rewrite must not contain {bad:?} (the template is a path; \
                     the query string is preserved automatically)",
                    ctx()
                )));
            }
            if let Err(e) = validate_rewrite_template_refs(&regex, &rule.replacement) {
                return Err(BootstrapError::Config(format!("{}: {e}", ctx())));
            }
        }
        if let Some(path) = self.resources_file.as_deref() {
            // File source selected: exactly one resource source may be
            // active. A configured etcd endpoint list alongside the file
            // is ambiguous — fail loudly instead of silently ignoring one.
            if path.trim().is_empty() {
                return Err(BootstrapError::Config(
                    "resources_file must not be empty when set".into(),
                ));
            }
            if !self.etcd.endpoints.is_empty() {
                return Err(BootstrapError::Config(
                    "config sets both etcd.endpoints and resources_file — the etcd \
                     source and the file source are mutually exclusive; remove one"
                        .into(),
                ));
            }
            if self.managed.is_managed() {
                return Err(BootstrapError::Config(
                    "resources_file cannot be combined with managed.enabled = true \
                     (managed mode reads resources from the control plane)"
                        .into(),
                ));
            }
        } else if self.etcd.endpoints.is_empty() {
            return Err(BootstrapError::Config(
                "etcd.endpoints must contain at least one endpoint \
                 (or set resources_file to load resources from a file)"
                    .into(),
            ));
        }
        // The admin listener is not bound in managed mode, nor when
        // `admin.enabled = false`, so requiring admin_keys or a valid
        // admin.addr in those cases would be punishing the user for
        // fields that aren't going to be used. When it will bind, keep
        // the original invariants.
        if !self.managed.is_managed() && self.admin.enabled {
            if self.admin.admin_keys.is_empty() {
                return Err(BootstrapError::Config(
                    "admin.admin_keys must contain at least one key \
                     (required when managed.enabled is false)"
                        .into(),
                ));
            }
            if self.admin.addr.parse::<std::net::SocketAddr>().is_err() {
                return Err(BootstrapError::Config(format!(
                    "admin.addr invalid socket address: {}",
                    self.admin.addr
                )));
            }
        }
        if self.proxy.addr.parse::<std::net::SocketAddr>().is_err() {
            return Err(BootstrapError::Config(format!(
                "proxy.addr invalid socket address: {}",
                self.proxy.addr
            )));
        }
        // `proxy.tls` belongs to the listener `proxy.addr` describes, and
        // that listener is not bound once `proxy.listeners` names the set.
        // Accepting both would leave a configured certificate serving
        // nothing, with no way to tell from the outside that TLS had been
        // asked for.
        if !self.proxy.listeners.is_empty() && self.proxy.tls.is_some() {
            return Err(BootstrapError::Config(
                "proxy.tls cannot be combined with proxy.listeners: proxy.tls \
                 configures the single listener proxy.addr describes, which \
                 proxy.listeners replaces — move the certificate into the \
                 proxy.listeners entry that should serve it"
                    .into(),
            ));
        }
        let mut bound: Vec<std::net::SocketAddr> = Vec::new();
        for (i, listener) in self.proxy.listeners.iter().enumerate() {
            let Ok(addr) = listener.addr.parse::<std::net::SocketAddr>() else {
                return Err(BootstrapError::Config(format!(
                    "proxy.listeners[{i}].addr invalid socket address: {}",
                    listener.addr
                )));
            };
            // A repeated address does NOT report itself at the bind. The
            // workers' listeners set `SO_REUSEPORT`, so two entries
            // on one address co-bind happily and the kernel then hands
            // each connection to whichever entry's accept loop it picks —
            // a port that answers TLS or plaintext at random when the two
            // entries differ in `tls`.
            if let Some(first) = bound.iter().position(|seen| *seen == addr) {
                return Err(BootstrapError::Config(format!(
                    "proxy.listeners[{i}].addr {addr} is already bound by \
                     proxy.listeners[{first}] — each listener needs its own address"
                )));
            }
            bound.push(addr);
        }
        if let Err(bad) = self.proxy.real_ip.parse_trusted() {
            return Err(BootstrapError::Config(format!(
                "proxy.real_ip.trusted_proxies invalid CIDR/IP: {bad}"
            )));
        }
        // Such a name matches no header, so every request would be
        // attributed to the proxy in front.
        let real_ip = &self.proxy.real_ip;
        if !real_ip.trusted_proxies.is_empty()
            && http::HeaderName::from_bytes(real_ip.header.as_bytes()).is_err()
        {
            return Err(BootstrapError::Config(format!(
                "proxy.real_ip.header {:?} is not a valid HTTP header name",
                real_ip.header
            )));
        }
        // A malformed name here would otherwise just never match any
        // inbound header, so the operator would see caller-supplied
        // request ids silently ignored with nothing to point at. A reserved
        // name is worse than useless: it would copy a caller credential into
        // the response header, the logs and the upstream request.
        if let Err(bad) = self.proxy.request_id.parse_accept_headers() {
            return Err(BootstrapError::Config(format!(
                "proxy.request_id.accept_headers rejects {bad:?}: not a valid HTTP \
                 header name, or a reserved header a request id must never be read \
                 from ({})",
                CREDENTIAL_HEADERS.join(", ")
            )));
        }
        // Zero workers would bind no listener at all: the proxy would
        // boot, report healthy, and refuse every connection.
        if self.proxy.workers == Some(0) {
            return Err(BootstrapError::Config(
                "proxy.workers must be at least 1 (omit it to use the default)".into(),
            ));
        }
        if self.proxy.max_connections_per_worker == 0 {
            return Err(BootstrapError::Config(
                "proxy.max_connections_per_worker must be at least 1 (omit it to use the \
                 default); there is no value for no limit"
                    .into(),
            ));
        }
        // The dedicated metrics listener address must be a bindable
        // socket address — it is always bound when prometheus is enabled.
        let metrics_addr = &self.observability.metrics.prometheus.addr;
        if metrics_addr.parse::<std::net::SocketAddr>().is_err() {
            return Err(BootstrapError::Config(format!(
                "observability.metrics.prometheus.addr invalid socket address: {metrics_addr}"
            )));
        }
        let prometheus = &self.observability.metrics.prometheus;
        let path = prometheus.path.trim().trim_start_matches('/');
        if prometheus.enabled
            && PrometheusConfig::OTHER_PATHS
                .iter()
                .any(|other| &other[1..] == path)
        {
            return Err(BootstrapError::Config(format!(
                "observability.metrics.prometheus.path cannot be /{path}: the metrics listener \
                 serves something else there"
            )));
        }
        let expire_after_idle = self.observability.metrics.expire_after_idle_secs;
        if (1..MetricsConfig::SHORTEST_EXPIRE_AFTER_IDLE_SECS).contains(&expire_after_idle) {
            return Err(BootstrapError::Config(format!(
                "observability.metrics.expire_after_idle_secs must be 0 (never remove a series) or \
                 at least {} (got {expire_after_idle}): a series could otherwise be removed before \
                 Prometheus has scraped it",
                MetricsConfig::SHORTEST_EXPIRE_AFTER_IDLE_SECS
            )));
        }
        let debug = &self.observability.debug;
        if debug.enabled && debug.addr.parse::<std::net::SocketAddr>().is_err() {
            return Err(BootstrapError::Config(format!(
                "observability.debug.addr invalid socket address: {}",
                debug.addr
            )));
        }
        let auto_dump = &self.observability.heap_profiling.auto_dump;
        if auto_dump.enabled {
            if let Some(bad) = auto_dump
                .thresholds
                .iter()
                .find(|t| !(**t > 0.0 && **t <= 1.0))
            {
                return Err(BootstrapError::Config(format!(
                    "observability.heap_profiling.auto_dump.thresholds: {bad} is not in (0, 1]"
                )));
            }
            if auto_dump.keep == 0 {
                return Err(BootstrapError::Config(
                    "observability.heap_profiling.auto_dump.keep must be at least 1".into(),
                ));
            }
            if auto_dump.dir.is_empty() {
                return Err(BootstrapError::Config(
                    "observability.heap_profiling.auto_dump.dir must not be empty".into(),
                ));
            }
        }
        if self.ratelimit.backend == RateLimitBackend::Redis {
            match &self.ratelimit.redis {
                None => {
                    return Err(BootstrapError::Config(
                        "ratelimit.backend = redis requires a ratelimit.redis block".into(),
                    ));
                }
                Some(redis) => redis
                    .validate("ratelimit.redis")
                    .map_err(BootstrapError::Config)?,
            }
            // A zero concurrency TTL would prune a slot in the same second
            // it was taken, silently disabling concurrency limiting.
            if self.ratelimit.concurrency_ttl_secs == 0 {
                return Err(BootstrapError::Config(
                    "ratelimit.concurrency_ttl_secs must be > 0 for the redis backend".into(),
                ));
            }
        }
        // A `cache.redis` block, when present, is built regardless of the
        // legacy `cache.backend` knob, so validate its mode fields too.
        if let Some(redis) = &self.cache.redis {
            redis
                .validate("cache.redis")
                .map_err(BootstrapError::Config)?;
        }
        if let Some(secret) = &self.id_signing_key {
            if secret.is_secret_reference() {
                return Err(BootstrapError::Config(
                    "id_signing_key must be the secret itself, not a secret reference".into(),
                ));
            }
            if secret.len_bytes() < crate::models::HMAC_SECRET_MIN_BYTES {
                return Err(BootstrapError::Config(format!(
                    "id_signing_key must be at least {} bytes long (got {})",
                    crate::models::HMAC_SECRET_MIN_BYTES,
                    secret.len_bytes()
                )));
            }
        }
        // A half-configured client identity would otherwise be silently
        // dropped and surface much later as an upstream 4xx from a peer
        // that wanted mutual TLS.
        match (
            &self.upstream.tls.client_cert_file,
            &self.upstream.tls.client_key_file,
        ) {
            (Some(_), None) => {
                return Err(BootstrapError::Config(
                    "upstream.tls.client_cert_file requires upstream.tls.client_key_file".into(),
                ));
            }
            (None, Some(_)) => {
                return Err(BootstrapError::Config(
                    "upstream.tls.client_key_file requires upstream.tls.client_cert_file".into(),
                ));
            }
            _ => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_yaml(body: &str) -> tempfile::NamedTempFile {
        let mut f = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        f.write_all(body.as_bytes()).unwrap();
        f
    }

    /// The seven variables Kubernetes injects into every pod for a Service
    /// named `aisix-oss` exposing port 9090 — the shape that made a
    /// gateway exit at boot instead of starting.
    const SERVICE_LINK_ENV: [(&str, &str); 7] = [
        ("AISIX_OSS_SERVICE_HOST", "10.96.0.12"),
        ("AISIX_OSS_SERVICE_PORT", "9090"),
        ("AISIX_OSS_PORT", "tcp://10.96.0.12:9090"),
        ("AISIX_OSS_PORT_9090_TCP", "tcp://10.96.0.12:9090"),
        ("AISIX_OSS_PORT_9090_TCP_PROTO", "tcp"),
        ("AISIX_OSS_PORT_9090_TCP_PORT", "9090"),
        ("AISIX_OSS_PORT_9090_TCP_ADDR", "10.96.0.12"),
    ];

    /// A Service name may carry consecutive hyphens, and kubelet folds
    /// each one to `_` — so `aisix-oss--x` injects variables that read as
    /// nested keys. They are still not settings.
    const HYPHENATED_SERVICE_LINK_ENV: [(&str, &str); 2] = [
        ("AISIX_OSS__X_SERVICE_HOST", "10.96.0.13"),
        ("AISIX_OSS__X_PORT_9090_TCP_PROTO", "tcp"),
    ];

    const ENV_TEST_CONFIG: &str = r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#;

    /// Re-run this test's body in a child process carrying `vars` as the
    /// only `AISIX_*` variables in its environment; returns `false` in the
    /// parent, `true` once running as the child.
    ///
    /// Env-backed loading cannot be isolated any other way: the loader
    /// reads the real process environment, and the rest of the suite runs
    /// concurrently in the same one.
    fn in_child_with_env(test: &str, marker: &str, vars: &[(&str, &str)]) -> bool {
        if std::env::var_os(marker).is_some() {
            return true;
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.arg(test).arg("--test-threads=1").env(marker, "1");
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("AISIX_") {
                child.env_remove(key);
            }
        }
        for (k, v) in vars {
            child.env(k, v);
        }
        let output = child.output().unwrap();
        assert!(
            output.status.success(),
            "child config test failed: {}",
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "child test did not run: {}",
            String::from_utf8_lossy(&output.stdout),
        );
        false
    }

    #[test]
    fn service_link_env_vars_are_ignored_instead_of_aborting_startup() {
        // Kubernetes injects a variable per Service per port into every
        // pod in the namespace, and a Service whose name starts with
        // `aisix` produces `AISIX_*` names. None of them is a setting, so
        // they are dropped with a warning that names the pod-spec remedy
        // rather than reported as ignored keys.
        let injected: Vec<(&str, &str)> = SERVICE_LINK_ENV
            .iter()
            .chain(HYPHENATED_SERVICE_LINK_ENV.iter())
            .copied()
            .collect();
        if !in_child_with_env(
            "service_link_env_vars_are_ignored_instead_of_aborting_startup",
            "TEST_ENV_SERVICE_LINKS_CHILD",
            &injected,
        ) {
            return;
        }

        let f = write_yaml(ENV_TEST_CONFIG);
        let cfg = Config::load_from_path(Some(f.path())).expect("service links must not abort");
        assert_eq!(cfg.proxy.addr, "0.0.0.0:3000");

        let warnings = Config::ignored_env_overrides();
        assert_eq!(warnings.len(), injected.len());
        for (name, _) in injected {
            assert!(
                warnings.iter().any(|w| w.starts_with(&format!("{name} "))),
                "no warning names {name}: {warnings:?}",
            );
        }
        // The remedy has to be in the line itself: the operator reading it
        // owns the pod spec, not this process's environment.
        assert!(warnings[0].contains("enableServiceLinks: false"));
    }

    #[test]
    fn a_nested_unknown_env_var_is_ignored_with_a_warning() {
        // A variable under a real section reaches the deserializer like a
        // file key does, and an unknown one is ignored the same way: the
        // gateway boots, and the warning names the key and the variable.
        if !in_child_with_env(
            "a_nested_unknown_env_var_is_ignored_with_a_warning",
            "TEST_ENV_NESTED_UNKNOWN_CHILD",
            &[
                ("AISIX_PROXY__EXPOSE_DEBUG_HEADER", "true"),
                ("AISIX_OBSERVABILITY__METRICS__OTLP__ENABLED", "false"),
                (
                    "AISIX_OBSERVABILITY__USAGE_EVENT__REQUEST_HEADERS",
                    "x-sub-user",
                ),
            ],
        ) {
            return;
        }

        let f = write_yaml(ENV_TEST_CONFIG);
        let cfg = Config::load_from_path(Some(f.path())).expect("unknown keys must not abort");
        assert!(!cfg.proxy.expose_debug_headers);
        let mut warnings = cfg.ignored_keys().to_vec();
        warnings.sort();
        assert_eq!(warnings.len(), 3, "{warnings:?}");
        for (key, var) in [
            (
                "observability.metrics.otlp",
                "AISIX_OBSERVABILITY__METRICS__OTLP__ENABLED",
            ),
            (
                "observability.usage_event",
                "AISIX_OBSERVABILITY__USAGE_EVENT__REQUEST_HEADERS",
            ),
            (
                "proxy.expose_debug_header",
                "AISIX_PROXY__EXPOSE_DEBUG_HEADER",
            ),
        ] {
            assert!(
                warnings
                    .iter()
                    .any(|w| w.starts_with(&format!("{key} (set by {var}) is not a setting"))),
                "no warning names {key}: {warnings:?}",
            );
        }
        assert!(Config::ignored_env_overrides().is_empty());
    }

    #[test]
    fn the_gateways_own_non_config_env_vars_load_silently() {
        // These two are read by name elsewhere — clap's `--config`
        // fallback and the container entrypoint — so they are set
        // deliberately and a warning about them would be noise.
        // `AISIX_CONFIG` is the one that used to stop `aisix` from
        // starting from its own documented environment variable at all.
        const OWN: [(&str, &str); 2] = [
            ("AISIX_CONFIG", "/etc/aisix/config.yaml"),
            ("AISIX_CONFIG_PATH", "/etc/aisix/config.managed.yaml"),
        ];
        if !in_child_with_env(
            "the_gateways_own_non_config_env_vars_load_silently",
            "TEST_ENV_OWN_VARS_CHILD",
            &OWN,
        ) {
            return;
        }

        let f = write_yaml(ENV_TEST_CONFIG);
        Config::load_from_path(Some(f.path())).expect("the gateway's own variables must load");
        assert!(
            Config::ignored_env_overrides().is_empty(),
            "deliberate variables must not warn: {:?}",
            Config::ignored_env_overrides(),
        );
    }

    #[test]
    fn a_flat_top_level_env_var_still_overrides_the_file() {
        // The two scalar top-level settings have no `AISIX_<SECTION>__<KEY>`
        // spelling, so the filter is the only thing standing between them
        // and the deserializer. Nothing else in the suite drives one
        // through `load_from_path`: the guards above stop at the partition,
        // and a filter that handed config-rs a shape its collector does not
        // expect would leave them all green.
        if !in_child_with_env(
            "a_flat_top_level_env_var_still_overrides_the_file",
            "TEST_ENV_FLAT_TOP_LEVEL_CHILD",
            &[("AISIX_BEDROCK_ENDPOINT_URL", "http://localstack:4566")],
        ) {
            return;
        }

        let f = write_yaml(ENV_TEST_CONFIG);
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(
            cfg.bedrock_endpoint_url.as_deref(),
            Some("http://localstack:4566"),
        );
        assert!(Config::ignored_env_overrides().is_empty());
    }

    #[test]
    fn a_dot_spelled_nested_env_var_still_overrides_the_file() {
        // config-rs reads the key as a path expression, in which `.` is a
        // separator of its own — so this spelling reaches `etcd.endpoints`
        // and has always worked. Undocumented, but dropping a working
        // override is not something this filter may do silently.
        if !in_child_with_env(
            "a_dot_spelled_nested_env_var_still_overrides_the_file",
            "TEST_ENV_DOT_SPELLED_CHILD",
            &[("AISIX_ETCD.ENDPOINTS", "http://dotted:2379")],
        ) {
            return;
        }

        let f = write_yaml(ENV_TEST_CONFIG);
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.etcd.endpoints, vec!["http://dotted:2379".to_string()]);
        assert!(Config::ignored_env_overrides().is_empty());
    }

    #[test]
    fn a_reserved_name_never_shadows_a_real_setting() {
        // The reserved names are matched first, so one that also named a
        // top-level field would drop that setting's overrides — and the
        // field-set guard above would stay green, because it only compares
        // TOP_LEVEL_ENV_KEYS against the struct.
        assert!(
            NON_CONFIG_ENV_KEYS
                .iter()
                .all(|reserved| !TOP_LEVEL_ENV_KEYS.contains(reserved)),
            "a reserved variable name shadows a configuration setting",
        );
    }

    #[test]
    fn config_top_level_keys_match_the_struct() {
        // TOP_LEVEL_ENV_KEYS decides which flat `AISIX_<KEY>` variables
        // reach the deserializer. Left to drift, a newly added setting
        // would be unreachable from the environment — silently, and only
        // in the env-only deployments (the chart) that have no other way
        // to set it.
        //
        // The expected set is taken from the derived schema rather than
        // restated here, so adding or renaming a field moves this list.
        let schema = serde_json::to_value(schemars::schema_for!(Config)).unwrap();
        let mut expected: Vec<&str> = schema["properties"]
            .as_object()
            .expect("the root schema lists its properties")
            .keys()
            .map(String::as_str)
            .collect();
        expected.sort_unstable();
        assert!(expected.contains(&"proxy"), "{expected:?}");

        let mut have = TOP_LEVEL_ENV_KEYS.to_vec();
        have.sort_unstable();
        assert_eq!(
            have, expected,
            "TOP_LEVEL_ENV_KEYS must list exactly the root struct's fields",
        );
    }

    #[test]
    fn env_partition_matches_on_lowercased_names() {
        // config-rs lowercases a variable's name before matching the
        // prefix, so `aisix_proxy__addr` is an override to it. A filter
        // that recognised only the upper-case spelling would drop an
        // override that works and warn about it.
        let overrides = EnvOverrides::partition(
            [
                ("aisix_proxy__addr", "127.0.0.1:1"),
                ("Aisix_Bedrock_Endpoint_Url", "http://localhost:4566"),
                ("PATH", "/usr/bin"),
                ("AISIX_OSS_SERVICE_HOST", "10.96.0.12"),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string())),
        );
        let mut kept: Vec<&str> = overrides.source.keys().map(String::as_str).collect();
        kept.sort_unstable();
        assert_eq!(kept, ["Aisix_Bedrock_Endpoint_Url", "aisix_proxy__addr"]);
        assert_eq!(overrides.warnings.len(), 1);
        assert!(overrides.warnings[0].starts_with("AISIX_OSS_SERVICE_HOST "));
    }

    #[test]
    fn a_deserialize_error_is_traced_to_the_variable_that_set_it() {
        let names = vec![
            "AISIX_OUTBOUND__SSRF_PROTECTION__ALLOWED_HOSTS".to_string(),
            "aisix_shutdown__bogus".to_string(),
        ];
        let from = |key| env_var_setting(&names, key);
        assert_eq!(
            from("outbound.ssrf_protection.allowed_hosts[1]"),
            Some("AISIX_OUTBOUND__SSRF_PROTECTION__ALLOWED_HOSTS")
        );
        assert_eq!(from("shutdown.bogus"), Some("aisix_shutdown__bogus"));
        assert_eq!(from("shutdown.bogus_more"), None);
        assert_eq!(from("shutdown.min_drain_secs"), None);
    }

    #[test]
    fn loads_minimal_config() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.etcd.endpoints, vec!["http://127.0.0.1:2379"]);
        // `0` = no request-body cap, the out-of-box behaviour of the
        // reference LLM proxy.
        assert_eq!(cfg.proxy.request_body_limit_bytes, 0);
        assert!(cfg.observability.metrics.prometheus.enabled);
        // The dedicated metrics listener defaults to 0.0.0.0:9090 in
        // every mode — no admin-listener fallback to fall out of sync with.
        assert_eq!(cfg.observability.metrics.prometheus.addr, "0.0.0.0:9090");
        assert_eq!(cfg.cache.backend, CacheBackend::Memory);
        // real_ip defaults: trust nothing, non-recursive, x-forwarded-for.
        assert!(cfg.proxy.real_ip.trusted_proxies.is_empty());
        assert!(!cfg.proxy.real_ip.recursive);
        assert_eq!(cfg.proxy.real_ip.header, "x-forwarded-for");
        assert!(cfg.proxy.real_ip.parse_trusted().unwrap().is_empty());
    }

    #[test]
    fn loads_metric_labels_from_yaml_and_json() {
        for labels in [
            "{aisix_request_ttft_seconds: [model, provider_key_name], aisix_requests_total: []}",
            r#"'{"aisix_request_ttft_seconds":["model","provider_key_name"],"aisix_requests_total":[]}'"#,
        ] {
            let file = write_yaml(&format!(
                "etcd:\n  endpoints: [\"http://127.0.0.1:2379\"]\nproxy:\n  addr: \"127.0.0.1:3000\"\nadmin:\n  admin_keys: [\"test\"]\nobservability:\n  metrics:\n    labels: {labels}\n"
            ));
            let cfg = Config::load_from_path(Some(file.path())).unwrap();
            assert_eq!(
                cfg.observability.metrics.labels["aisix_request_ttft_seconds"],
                ["model", "provider_key_name"]
            );
            assert!(cfg.observability.metrics.labels["aisix_requests_total"].is_empty());
            assert!(!cfg
                .observability
                .metrics
                .labels
                .contains_key("aisix_llm_requests_total"));
        }
    }

    #[test]
    fn an_unset_dial_timeout_is_bounded_while_an_unset_read_timeout_is_not() {
        // The two keys default differently, on purpose. A finite default
        // on the range read would bound a call whose cost scales with the
        // size of the configuration set — the one call whose expiry
        // leaves the instance with nothing to serve. A dial has no such
        // cost and boot awaits it before binding any listener, so it does
        // get a default.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.etcd.dial_timeout_ms, Some(DEFAULT_ETCD_DIAL_TIMEOUT_MS));
        assert_eq!(cfg.etcd.request_timeout_ms, None);
        assert_eq!(
            cfg.etcd.dial_timeout(),
            Some(Duration::from_millis(DEFAULT_ETCD_DIAL_TIMEOUT_MS))
        );
        assert_eq!(cfg.etcd.request_timeout(), None);
    }

    #[test]
    fn etcd_timeouts_when_set_are_read_as_milliseconds() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
  dial_timeout_ms: 2500
  request_timeout_ms: 7000
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.etcd.dial_timeout(), Some(Duration::from_millis(2500)));
        assert_eq!(
            cfg.etcd.request_timeout(),
            Some(Duration::from_millis(7000))
        );
    }

    #[test]
    fn etcd_timeouts_read_zero_as_unbounded_not_as_an_instant_abort() {
        // `0` means unbounded on both keys, matching what
        // `Model::timeout: 0` already means. On `request_timeout_ms` that
        // is also what unset gives; on `dial_timeout_ms` it is now the
        // only way to ask for it, and asking is the point — an operator
        // who wants the dial left alone says `0` rather than omitting the
        // key. The alternative reading of `0` — abort immediately —
        // bricks the gateway silently: every connect and every read
        // expires, so the proxy listener never binds and nothing says
        // why. The one `0` in this repo that means "fall
        // back to the next level" is `Model::stream_timeout`, which needs
        // a resolution chain these two flat startup keys do not have.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
  dial_timeout_ms: 0
  request_timeout_ms: 0
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.etcd.dial_timeout_ms, Some(0), "the key still parses");
        assert_eq!(cfg.etcd.request_timeout_ms, Some(0));
        assert_eq!(
            cfg.etcd.dial_timeout(),
            None,
            "dial_timeout_ms: 0 must read as unbounded",
        );
        assert_eq!(
            cfg.etcd.request_timeout(),
            None,
            "request_timeout_ms: 0 must read as unbounded",
        );
    }

    #[test]
    fn request_id_accept_headers_default_to_the_gateway_header_only() {
        // The default is the contract from AISIX-Cloud#1288: a caller can
        // reuse an id through OUR header, and `x-request-id` — which every
        // ingress in front of the gateway stamps — stays opt-in.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(
            cfg.proxy.request_id.accept_headers,
            vec!["x-aisix-request-id"]
        );
        assert_eq!(
            cfg.proxy
                .request_id
                .parse_accept_headers()
                .unwrap()
                .iter()
                .map(|h| h.as_str().to_string())
                .collect::<Vec<_>>(),
            vec!["x-aisix-request-id"],
        );
    }

    #[test]
    fn request_id_accept_headers_are_configurable_and_validated() {
        let with = |block: &str| {
            write_yaml(&format!(
                r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
{block}
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#
            ))
        };

        // Opting `x-request-id` in, and header names normalised to lower
        // case so the lookup matches however the caller cased it.
        let f =
            with("  request_id:\n    accept_headers: [\"X-Aisix-Request-Id\", \"x-request-id\"]\n");
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(
            cfg.proxy
                .request_id
                .parse_accept_headers()
                .unwrap()
                .iter()
                .map(|h| h.as_str().to_string())
                .collect::<Vec<_>>(),
            vec!["x-aisix-request-id", "x-request-id"],
        );

        // An empty list refuses caller-supplied ids entirely.
        let f = with("  request_id:\n    accept_headers: []\n");
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.proxy.request_id.accept_headers.is_empty());

        // A malformed name fails the boot instead of silently never
        // matching an inbound header.
        let f = with("  request_id:\n    accept_headers: [\"not a header\"]\n");
        let err = Config::load_from_path(Some(f.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("proxy.request_id.accept_headers"),
            "expected the offending key in the error, got: {err}"
        );
    }

    // A request id read out of a credential header would be echoed to the
    // caller, written to the logs and telemetry, and sent upstream as
    // `x-aisix-request-id` — disclosing the caller's secret through all
    // three. Every credential-bearing name must fail the boot.
    #[test]
    fn request_id_accept_headers_rejects_credential_headers() {
        for reserved in CREDENTIAL_HEADERS {
            for spelling in [reserved.to_string(), reserved.to_uppercase()] {
                let f = write_yaml(&format!(
                    r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
  request_id:
    accept_headers: ["{spelling}"]
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#
                ));
                let err = Config::load_from_path(Some(f.path()))
                    .expect_err(&format!(
                        "{spelling} must be refused as a request-id source"
                    ))
                    .to_string();
                assert!(
                    err.contains("proxy.request_id.accept_headers"),
                    "expected the offending key in the error for {spelling}, got: {err}"
                );
            }
        }
    }

    #[test]
    fn the_shipped_example_configs_carry_only_live_settings() {
        for shipped in [
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../config.example.yaml"),
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../config.managed.yaml"),
        ] {
            let cfg = Config::load_from_path(Some(Path::new(shipped))).unwrap();
            assert!(
                cfg.observability.retired_settings().is_empty(),
                "{shipped} must not ship a retired setting"
            );
            assert!(
                cfg.ignored_keys().is_empty(),
                "{shipped}: {:?}",
                cfg.ignored_keys()
            );
        }
    }

    /// `managed.cp_base_url` reaches three consumers with two different
    /// appetites: the etcd dial strips whatever scheme is there and
    /// re-attaches `https://`, while heartbeat / telemetry concatenate a
    /// path onto the value verbatim. A scheme-less `host:port` therefore
    /// used to dial etcd happily — so the console showed the gateway
    /// connected — while every REST call failed at request build
    /// (AISIX-Cloud#1643). Normalising once at load is what keeps the
    /// three readings identical.
    fn load_with_cp_base_url(value: &str) -> Result<Config, BootstrapError> {
        let f = write_yaml(&format!(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
managed:
  enabled: true
  cp_base_url: "{value}"
"#
        ));
        Config::load_from_path(Some(f.path()))
    }

    #[test]
    fn cp_base_url_without_a_scheme_defaults_to_https() {
        let cfg = load_with_cp_base_url("dpm.example.com:7944").unwrap();
        assert_eq!(
            cfg.managed.cp_base_url.as_deref(),
            Some("https://dpm.example.com:7944")
        );
        // A host with no port is just as valid a bare value.
        let cfg = load_with_cp_base_url("dpm.example.com").unwrap();
        assert_eq!(
            cfg.managed.cp_base_url.as_deref(),
            Some("https://dpm.example.com")
        );
        // ...as is a bare IPv4 host:port, the shape a private
        // deployment points `controlPlane.baseURL` at.
        let cfg = load_with_cp_base_url("127.0.0.1:7944").unwrap();
        assert_eq!(
            cfg.managed.cp_base_url.as_deref(),
            Some("https://127.0.0.1:7944")
        );
        // A bracketed IPv6 literal survives the prefixing; an
        // unbracketed one is ambiguous with the port separator and is
        // rejected, the same way the etcd endpoint parser reads it.
        let cfg = load_with_cp_base_url("[::1]:7944").unwrap();
        assert_eq!(
            cfg.managed.cp_base_url.as_deref(),
            Some("https://[::1]:7944")
        );
        assert!(load_with_cp_base_url("::1:7944").is_err());
        let cfg = load_with_cp_base_url("https://cp.example.com:7944").unwrap();
        assert_eq!(
            cfg.managed.cp_base_url.as_deref(),
            Some("https://cp.example.com:7944")
        );
        // A path on a scheme-less value is still scheme-less: the `:/`
        // probe must not mistake the port separator for a scheme.
        let cfg = load_with_cp_base_url("dpm.example.com:7944/path").unwrap();
        assert_eq!(
            cfg.managed.cp_base_url.as_deref(),
            Some("https://dpm.example.com:7944/path")
        );
    }

    #[test]
    fn cp_base_url_keeps_an_explicit_scheme_path_and_trailing_slash() {
        for value in [
            "https://dpm.example.com:7944",
            "http://localhost:7944",
            "https://cp.example.com/api",
            "https://dpm.example.com:7944/",
        ] {
            let cfg = load_with_cp_base_url(value).unwrap();
            assert_eq!(
                cfg.managed.cp_base_url.as_deref(),
                Some(value),
                "{value} must survive the load unchanged"
            );
        }
    }

    #[test]
    fn cp_base_url_is_trimmed_before_the_scheme_is_applied() {
        let cfg = load_with_cp_base_url("  dpm.example.com:7944  ").unwrap();
        assert_eq!(
            cfg.managed.cp_base_url.as_deref(),
            Some("https://dpm.example.com:7944")
        );
        let cfg = load_with_cp_base_url("  https://dpm.example.com:7944 ").unwrap();
        assert_eq!(
            cfg.managed.cp_base_url.as_deref(),
            Some("https://dpm.example.com:7944")
        );
    }

    #[test]
    fn cp_base_url_rejects_a_value_that_is_not_an_http_url() {
        // Each of these used to boot fine and then deny every request
        // at runtime. Grouped by what they get wrong:
        //
        // - a misspelt or non-http scheme, which must be reported as
        //   the typo it is rather than prefixed into `https://htts://…`;
        // - a slash count that is off, where the naive `://` probe
        //   would have produced `https://https:/host` — a URL whose
        //   host is "https" — and let it through;
        // - an uppercase scheme, which the REST calls tolerate but
        //   `derive_cp_etcd_url` strips case-sensitively, so it would
        //   break the etcd dial instead;
        // - the shipped placeholder left unreplaced, which can never
        //   reach a control plane whichever way it is read;
        // - a value that is no URL at all.
        for value in [
            "htts://dpm.example.com",
            "ftp://dpm.example.com",
            "https:/dpm.example.com:7944",
            "https:dpm.example.com:7944",
            "HTTPS://dpm.example.com:7944",
            "https://<your-dp-manager>:7944",
            "not a url",
            // Extra leading separators: a URL parser skips them and
            // resolves the right host, so the REST calls would work
            // while the etcd dial — which strips the scheme by byte
            // prefix — gets handed `https:////host` and dies.
            "//dpm.example.com:7944",
            r"\\dpm.example.com",
            // A Windows-style separator is a `://` typo, and must not
            // be prefixed into a URL whose host is the literal "https".
            r"https:\\dpm.example.com",
        ] {
            let err = match load_with_cp_base_url(value) {
                Ok(cfg) => panic!(
                    "{value:?} must not load, got cp_base_url = {:?}",
                    cfg.managed.cp_base_url
                ),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains("AISIX_MANAGED__CP_BASE_URL"),
                "rejection for {value:?} must name the variable to fix, got: {err}"
            );
            assert!(
                err.contains(value),
                "rejection for {value:?} must quote the offending value, got: {err}"
            );
        }
    }

    /// `cp_etcd_endpoint` carries the opposite convention to
    /// `cp_base_url`: the etcd dial prepends `https://` itself, so a
    /// value naming a scheme produced `https://https://etcd…:7943`.
    /// The gRPC dial rejects it, the supervisor retries forever and the
    /// proxy listener never binds — with nothing in the error naming
    /// the variable. Now that the neighbouring field takes a scheme,
    /// writing one here is the natural next mistake.
    fn load_with_cp_etcd_endpoint(value: &str) -> Result<Config, BootstrapError> {
        let f = write_yaml(&format!(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
managed:
  enabled: true
  cp_base_url: "https://dpm.example.com:7944"
  cp_etcd_endpoint: "{value}"
"#
        ));
        Config::load_from_path(Some(f.path()))
    }

    #[test]
    fn cp_base_url_keeps_userinfo_as_configured() {
        let value = "https://user:secret@dpm.example.com:7944";
        let cfg = load_with_cp_base_url(value).unwrap();
        assert_eq!(cfg.managed.cp_base_url.as_deref(), Some(value));
    }

    #[test]
    fn cp_etcd_endpoint_strips_a_scheme_and_trailing_slash() {
        for (input, expected) in [
            ("https://etcd.example.com:7943", "etcd.example.com:7943"),
            ("http://etcd.example.com:7943/", "etcd.example.com:7943"),
            ("  https://etcd.example.com:7943  ", "etcd.example.com:7943"),
        ] {
            let cfg = load_with_cp_etcd_endpoint(input).unwrap();
            assert_eq!(
                cfg.managed.cp_etcd_endpoint.as_deref(),
                Some(expected),
                "{input} must reduce to the bare authority"
            );
        }
    }

    #[test]
    fn cp_etcd_endpoint_keeps_userinfo_as_configured() {
        let cfg = load_with_cp_etcd_endpoint("https://user:secret@etcd.example.com:7943").unwrap();
        assert_eq!(
            cfg.managed.cp_etcd_endpoint.as_deref(),
            Some("user:secret@etcd.example.com:7943")
        );
    }

    #[test]
    fn cp_etcd_endpoint_leaves_a_bare_authority_alone() {
        for value in ["etcd.example.com:7943", "[::1]:7943", "etcd.example.com"] {
            let cfg = load_with_cp_etcd_endpoint(value).unwrap();
            assert_eq!(
                cfg.managed.cp_etcd_endpoint.as_deref(),
                Some(value),
                "{value} is already bare and must survive byte for byte"
            );
        }
    }

    #[test]
    fn cp_etcd_endpoint_rejects_anything_that_is_not_a_bare_authority() {
        // A path or a query the gRPC dial would silently drop, a port
        // that is not a port, and a scheme with nothing behind it.
        for value in [
            "https://etcd.example.com:7943/path",
            "etcd.example.com:7943?x=1",
            "etcd.example.com:abc",
            "https://",
        ] {
            let err = match load_with_cp_etcd_endpoint(value) {
                Ok(cfg) => panic!(
                    "{value:?} must not load, got cp_etcd_endpoint = {:?}",
                    cfg.managed.cp_etcd_endpoint
                ),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains("AISIX_MANAGED__CP_ETCD_ENDPOINT"),
                "rejection for {value:?} must name the variable to fix, got: {err}"
            );
            assert!(
                err.contains(value),
                "rejection for {value:?} must quote the offending value, got: {err}"
            );
        }
    }

    #[test]
    fn cp_base_url_unset_or_empty_stays_that_way() {
        // Unset means "not managed by a control plane"; an empty string
        // is the same absence expressed by an environment that always
        // sets the variable. Neither is a URL to validate, and the
        // consumers already fail with their own message.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
managed:
  enabled: true
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.managed.cp_base_url.is_none());

        let cfg = load_with_cp_base_url("").unwrap();
        assert_eq!(cfg.managed.cp_base_url.as_deref(), Some(""));
    }

    #[test]
    fn managed_heartbeat_interval_defaults_to_15_and_can_be_lowered() {
        let base = r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
managed:
  enabled: true
  cp_base_url: "https://cp.example"
"#;
        // Omitted → production default 15s.
        let f = write_yaml(base);
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.managed.heartbeat_interval_secs, 15);

        // Explicit → e2e/dev can lower it (the 5s floor is enforced later
        // by HeartbeatConfig::sanitised, not here).
        let f = write_yaml(&format!("{base}  heartbeat_interval_secs: 5\n"));
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.managed.heartbeat_interval_secs, 5);
    }

    #[test]
    fn loads_real_ip_block() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
  real_ip:
    trusted_proxies: ["10.0.0.0/8", "127.0.0.1"]
    recursive: true
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.proxy.real_ip.recursive);
        // bare IP normalises to a /32 host route.
        let nets = cfg.proxy.real_ip.parse_trusted().unwrap();
        assert_eq!(nets.len(), 2);
        assert!(nets.iter().any(|n| n.to_string() == "10.0.0.0/8"));
    }

    #[test]
    fn url_rewrites_validate_optional_hosts() {
        let load = |hosts: serde_json::Value| {
            let f = write_yaml(
                &serde_json::json!({
                    "etcd": {"endpoints": ["http://127.0.0.1:2379"]},
                    "admin": {"addr": "127.0.0.1:3001", "admin_keys": ["test"]},
                    "proxy": {"addr": "127.0.0.1:3000", "url_rewrites": [{
                        "name": "host-scoped-chat", "hosts": hosts,
                        "match": "^/chat$", "rewrite": "/v1/chat/completions"
                    }]}
                })
                .to_string(),
            );
            Config::load_from_path(Some(f.path()))
        };
        for hosts in [
            serde_json::json!(["GW.Example.com", "*.example.com"]),
            serde_json::json!(["localhost", "127.0.0.1"]),
        ] {
            let cfg = load(hosts.clone()).unwrap();
            assert_eq!(serde_json::json!(cfg.proxy.url_rewrites[0].hosts), hosts);
        }
        for hosts in [
            serde_json::json!([]),
            serde_json::json!([""]),
            serde_json::json!(["*"]),
            serde_json::json!(["*.com"]),
            serde_json::json!(["https://gw.example.com"]),
            serde_json::json!(["gw.example.com:8080"]),
            serde_json::json!(["gw.example.com/chat"]),
            serde_json::json!(["gw.example.com", "bad host"]),
        ] {
            let err = load(hosts.clone()).unwrap_err().to_string();
            assert!(
                err.contains("host-scoped-chat") && err.contains("hosts"),
                "{hosts}: {err}"
            );
        }
    }

    #[test]
    fn loads_url_rewrites_and_rejects_an_invalid_regex() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
  url_rewrites:
    - name: per-server-mcp-compat
      match: "^/mcp-servers/([^/]+)/mcp$"
      rewrite: "/mcp/$1"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.proxy.url_rewrites.len(), 1);
        assert_eq!(cfg.proxy.url_rewrites[0].replacement, "/mcp/$1");
        assert!(cfg.proxy.url_rewrites[0].hosts.is_none());

        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
  url_rewrites:
    - match: "^/mcp-servers/([^/+/mcp$"
      rewrite: "/mcp/$1"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(
            format!("{err}").contains("url_rewrites"),
            "error should name the bad rule: {err}"
        );
    }

    /// A key that names no setting — a typo, or a block a release retired —
    /// loads with a warning naming its full path instead of failing the
    /// boot. Covers every depth: inside an optional block, inside an
    /// element of a list of structs (whose untagged deserializer buffers
    /// its input), and in that list's env-style JSON-string form.
    #[test]
    fn unknown_keys_are_ignored_and_named() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
  expose_debug_header: true
  tls:
    cert_file: "/c.pem"
    key_file: "/k.pem"
    bogus: 1
  url_rewrites:
    - match: "^/a$"
      rewrite: "/b"
      bogus: 1
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
observability:
  metrics:
    otlp:
      enabled: false
      endpoint: "http://127.0.0.1:4317"
    client_type_rules: '[{"pattern": "^x/", "client": "x", "bogus": 1}]'
  tracing:
    otlp:
      enabled: false
  usage_event:
    request_headers: ["x-sub-user"]
not_a_section:
  a: 1
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).expect("unknown keys must not abort");
        assert!(!cfg.proxy.expose_debug_headers);
        assert_eq!(cfg.proxy.url_rewrites.len(), 1);
        assert_eq!(cfg.observability.metrics.client_type_rules.len(), 1);

        let warnings = cfg.ignored_keys();
        let mut keys: Vec<&str> = warnings
            .iter()
            .map(|w| w.split_once(' ').unwrap().0)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "not_a_section",
                "observability.metrics.client_type_rules[0].bogus",
                "observability.metrics.otlp",
                "observability.tracing",
                "observability.usage_event",
                "proxy.expose_debug_header",
                "proxy.tls.bogus",
                "proxy.url_rewrites[0].bogus",
            ],
        );
        assert!(
            cfg.ignored_keys()[0].ends_with("Check its spelling, or delete it if it was retired.")
        );
    }

    /// A misspelled key usually IS the cause of the load error that follows
    /// (the required setting it was meant to be is missing), and ignored-key
    /// warnings are only logged for a config that loads — so the error names
    /// it.
    #[test]
    fn a_load_error_names_the_keys_it_ignored() {
        for (body, ignored) in [
            (
                "proxy:\n  adress: \"0.0.0.0:3000\"\nadmin:\n  admin_keys: [\"k1\"]",
                "proxy.adress",
            ),
            (
                "proxy:\n  addr: \"0.0.0.0:3000\"\nadmin:\n  admin_key: [\"k1\"]",
                "admin.admin_key",
            ),
        ] {
            let f = write_yaml(&format!(
                "etcd:\n  endpoints: [\"http://127.0.0.1:2379\"]\n{body}\n"
            ));
            let err = Config::load_from_path(Some(f.path()))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(&format!(
                    "also ignored, as no setting this gateway knows: {ignored})"
                )),
                "{err}"
            );
        }
    }

    /// A labels entry for a family the gateway no longer emits loads and is
    /// warned about, rather than stopping a gateway configured for an older
    /// release from booting.
    #[test]
    fn a_labels_entry_for_a_retired_metric_family_loads_and_warns() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
observability:
  metrics:
    labels:
      aisix_llm_spend_micro_usd_total: [endpoint, model]
      aisix_budget_spent_usd: [api_key_id]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        let warnings = cfg.observability.retired_settings();
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(warnings[0].contains("aisix_llm_spend_micro_usd_total"));
        assert!(warnings[0].contains("control plane"));
        // A renamed family's warning names its replacement.
        assert!(warnings[1].contains("aisix_budget_spent_usd"));
        assert!(warnings[1].contains("Rename it to aisix_budget_spent."));
    }

    #[test]
    fn url_rewrites_accepts_a_json_string_for_env_only_deployments() {
        // Chart-driven deployments inject config purely through AISIX_* env
        // vars, which cannot express a structured list — the whole list
        // rides in one JSON string. A YAML string scalar takes the same
        // code path as the env source.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
  url_rewrites: '[{"name":"compat","match":"^/mcp-servers/([^/]+)/mcp$","rewrite":"/mcp/$1"}]'
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.proxy.url_rewrites.len(), 1);
        assert_eq!(cfg.proxy.url_rewrites[0].name.as_deref(), Some("compat"));

        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
  url_rewrites: '[{"match": broken'
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(
            format!("{err}").contains("url_rewrites"),
            "error should name the field: {err}"
        );
    }

    /// Every sequence field reachable from [`Config`], as `(dotted key,
    /// element schema)`, read off the config types themselves so a field
    /// added later is covered without anyone listing it. Sequences nested
    /// inside a sequence element (`proxy.url_rewrites[].hosts`) travel
    /// inside that element's JSON and are not env keys of their own; map
    /// values (`observability.metrics.labels`) are not sequence fields.
    fn sequence_fields() -> Vec<(String, serde_json::Value)> {
        fn resolve<'a>(
            v: &'a serde_json::Value,
            defs: &'a serde_json::Value,
        ) -> &'a serde_json::Value {
            match v.get("$ref").and_then(|r| r.as_str()) {
                Some(r) => resolve(&defs[r.trim_start_matches("#/definitions/")], defs),
                None => match v.get("allOf").and_then(|a| a.as_array()) {
                    Some(all) if all.len() == 1 => resolve(&all[0], defs),
                    _ => v,
                },
            }
        }
        fn walk(
            v: &serde_json::Value,
            path: &str,
            defs: &serde_json::Value,
            out: &mut Vec<(String, serde_json::Value)>,
        ) {
            let v = resolve(v, defs);
            for key in ["anyOf", "oneOf"] {
                for variant in v.get(key).and_then(|a| a.as_array()).into_iter().flatten() {
                    walk(variant, path, defs, out);
                }
            }
            let is_array = match &v["type"] {
                serde_json::Value::String(t) => t == "array",
                serde_json::Value::Array(ts) => ts.iter().any(|t| t == "array"),
                _ => false,
            };
            if is_array {
                out.push((path.to_string(), resolve(&v["items"], defs).clone()));
                return;
            }
            for (name, sub) in v
                .get("properties")
                .and_then(|p| p.as_object())
                .into_iter()
                .flatten()
            {
                let child = if path.is_empty() {
                    name.clone()
                } else {
                    format!("{path}.{name}")
                };
                walk(sub, &child, defs, out);
            }
        }
        let root = serde_json::to_value(schemars::schema_for!(Config)).unwrap();
        let mut out = Vec::new();
        walk(&root, "", &root["definitions"], &mut out);
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out.dedup_by(|a, b| a.0 == b.0);
        out
    }

    /// The required string fields of every block on the way to `key`
    /// (`proxy.tls.cert_file` for `proxy.tls.key_exchange_groups`): an
    /// optional block an env var brings into existence must still
    /// deserialize.
    fn required_strings_on_the_way(key: &str) -> Vec<String> {
        fn resolve<'a>(
            mut v: &'a serde_json::Value,
            defs: &'a serde_json::Value,
        ) -> &'a serde_json::Value {
            loop {
                if let Some(r) = v.get("$ref").and_then(|r| r.as_str()) {
                    v = &defs[r.trim_start_matches("#/definitions/")];
                } else if let Some(one) = ["allOf", "anyOf"].iter().find_map(|k| {
                    v.get(*k)
                        .and_then(|a| a.as_array())
                        .and_then(|a| a.iter().find(|x| x["type"] != "null"))
                }) {
                    v = one;
                } else {
                    return v;
                }
            }
        }
        let root = serde_json::to_value(schemars::schema_for!(Config)).unwrap();
        let defs = &root["definitions"];
        let resolve = |v| resolve(v, defs);
        let segments: Vec<&str> = key.split('.').collect();
        let mut out = Vec::new();
        let mut v = resolve(&root);
        for depth in 0..segments.len() - 1 {
            v = resolve(&v["properties"][segments[depth]]);
            let prefix = segments[..=depth].join(".");
            for field in v["required"].as_array().into_iter().flatten() {
                let field = field.as_str().unwrap();
                if resolve(&v["properties"][field])["type"] == "string" {
                    out.push(format!("{prefix}.{field}"));
                }
            }
        }
        out
    }

    /// The env value that sets a two-element (scalar) or one-element
    /// (struct) sequence, and the serialized value it must produce.
    fn env_sample(key: &str, item: &serde_json::Value) -> (String, serde_json::Value) {
        match item["type"].as_str() {
            Some("string") => ("a,b".into(), serde_json::json!(["a", "b"])),
            Some("number") => ("0.25,0.5".into(), serde_json::json!([0.25, 0.5])),
            Some("integer") => ("1,2".into(), serde_json::json!([1, 2])),
            Some("object") => {
                // Only the required fields, so the element is the smallest
                // one serde accepts; every required field here is a string.
                let mut element = serde_json::Map::new();
                for field in item["required"].as_array().into_iter().flatten() {
                    let field = field.as_str().unwrap();
                    let ty = &item["properties"][field]["type"];
                    assert_eq!(
                        ty, "string",
                        "{key}: extend env_sample for required field {field}: {ty}"
                    );
                    element.insert(field.into(), "x".into());
                }
                let element = serde_json::Value::Object(element);
                (
                    serde_json::json!([element]).to_string(),
                    serde_json::json!([element]),
                )
            }
            other => panic!("{key}: extend env_sample for sequence elements of type {other:?}"),
        }
    }

    #[test]
    fn scalar_sequence_fields_are_exactly_the_list_parse_keys() {
        let scalar: std::collections::BTreeSet<String> = sequence_fields()
            .into_iter()
            .filter(|(_, item)| item["type"] != "object")
            .map(|(key, _)| key)
            .collect();
        let registered: std::collections::BTreeSet<String> =
            ENV_LIST_PARSE_KEYS.iter().map(|k| k.to_string()).collect();
        assert_eq!(
            scalar, registered,
            "ENV_LIST_PARSE_KEYS must name every scalar sequence field and nothing else"
        );
    }

    #[test]
    fn env_only_deployments_can_set_every_sequence_field() {
        // The chart and the dashboard's `docker run` snippet configure the
        // gateway purely through AISIX_* env vars, so a sequence field that
        // the env source cannot express is unreachable in those deployments
        // — it does not fall back to a default, the whole load fails.
        // `proxy.real_ip.trusted_proxies` and later
        // `observability.heap_profiling.auto_dump.thresholds` shipped
        // unreachable behind exactly that gap, so the fields are derived
        // from the config types rather than listed here.
        const CHILD_MARKER: &str = "TEST_ENV_EVERY_SEQUENCE_FIELD_CHILD";
        let fields = sequence_fields();
        assert!(
            fields.iter().any(|(k, _)| k == "etcd.endpoints"),
            "the schema walk found no sequence fields: {fields:?}"
        );
        let samples: Vec<(String, String, serde_json::Value)> = fields
            .iter()
            .map(|(key, item)| {
                let (env, expected) = env_sample(key, item);
                (key.clone(), env, expected)
            })
            .collect();

        if std::env::var_os(CHILD_MARKER).is_none() {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .arg("config::tests::env_only_deployments_can_set_every_sequence_field")
                .arg("--exact")
                .arg("--test-threads=1")
                .env(CHILD_MARKER, "1");
            for (key, _) in std::env::vars_os() {
                if key.to_string_lossy().starts_with("AISIX_") {
                    child.env_remove(key);
                }
            }
            child.env("AISIX_PROXY__ADDR", "0.0.0.0:3000");
            for key in samples
                .iter()
                .flat_map(|(key, _, _)| required_strings_on_the_way(key))
            {
                child.env(
                    format!("AISIX_{}", key.to_uppercase().replace('.', "__")),
                    "x",
                );
            }
            for (key, env, _) in &samples {
                child.env(
                    format!("AISIX_{}", key.to_uppercase().replace('.', "__")),
                    env,
                );
            }
            let output = child.output().unwrap();
            assert!(
                output.status.success(),
                "child config test failed: {}",
                String::from_utf8_lossy(&output.stdout),
            );
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "the child ran no test: {}",
                String::from_utf8_lossy(&output.stdout),
            );
            return;
        }

        // Deserialization only: the samples are shapes, not a valid
        // deployment, and what is under test is whether the env source
        // can express each field at all.
        let cfg = Config::deserialize_sources(None).unwrap_or_else(|e| panic!("{e}"));
        let got = serde_json::to_value(&cfg).unwrap();
        for (key, _, expected) in &samples {
            let pointer = format!("/{}", key.replace('.', "/"));
            let value = got.pointer(&pointer).unwrap_or(&serde_json::Value::Null);
            let matches = match (value, expected) {
                (serde_json::Value::Array(g), serde_json::Value::Array(e))
                    if g.len() == e.len() =>
                {
                    g.iter().zip(e).all(|(g, e)| match (g, e) {
                        (serde_json::Value::Object(g), serde_json::Value::Object(e)) => {
                            e.iter().all(|(k, v)| g.get(k) == Some(v))
                        }
                        _ => g == e,
                    })
                }
                _ => false,
            };
            assert!(matches, "{key}: expected {expected}, got {value}");
        }
    }

    /// Text that looks like a number or a boolean stays the text it is, and
    /// a list of one such element is still a list.
    #[test]
    fn env_values_are_not_rewritten_on_the_way_to_their_field() {
        if !in_child_with_env(
            "config::tests::env_values_are_not_rewritten_on_the_way_to_their_field",
            "TEST_ENV_VALUES_CHILD",
            &[
                ("AISIX_RESOURCES_FILE", "/etc/aisix/resources.yaml"),
                ("AISIX_PROXY__ADDR", "0.0.0.0:3000"),
                ("AISIX_PROXY__REAL_IP__RECURSIVE", "TRUE"),
                ("AISIX_ADMIN__ADMIN_KEYS", "00123"),
                ("AISIX_SHUTDOWN__MIN_DRAIN_SECS", "7"),
                ("AISIX_RATELIMIT__REDIS__URL", "redis://127.0.0.1:6379"),
                ("AISIX_RATELIMIT__REDIS__USERNAME", "TRUE"),
                ("AISIX_RATELIMIT__REDIS__PASSWORD", "0123456"),
            ],
        ) {
            return;
        }
        let cfg = Config::load_from_path(None).unwrap();
        assert!(cfg.proxy.real_ip.recursive);
        assert_eq!(cfg.admin.admin_keys, ["00123"]);
        assert_eq!(cfg.shutdown.min_drain_secs, 7);
        let redis = cfg.ratelimit.redis.unwrap();
        assert_eq!(redis.username.as_deref(), Some("TRUE"));
        assert_eq!(redis.password.as_deref(), Some("0123456"));
    }

    #[test]
    fn a_single_admin_key_that_is_no_list_is_refused_without_printing_it() {
        let f = write_yaml(
            "etcd:\n  endpoints: [\"http://localhost:2379\"]\nproxy:\n  addr: \"0.0.0.0:3000\"\n\
             admin:\n  admin_keys: \"the-admin-key\"\n",
        );
        let err = Config::load_from_path(Some(f.path()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("admin.admin_keys"), "{err}");
        assert!(!err.contains("the-admin-key"), "{err}");
    }

    #[test]
    fn a_real_ip_header_no_request_can_carry_is_refused() {
        let load = |header: &str, trusted: &str| {
            let f = write_yaml(&format!(
                "etcd:\n  endpoints: [\"http://localhost:2379\"]\nproxy:\n  addr: \"0.0.0.0:3000\"\n  \
                 real_ip:\n    trusted_proxies: [{trusted}]\n    header: \"{header}\"\n\
                 admin:\n  admin_keys: [\"k1\"]\n"
            ));
            Config::load_from_path(Some(f.path())).map(|_| ())
        };
        let err = load("X-Real-IP:", "\"10.0.0.0/8\"")
            .unwrap_err()
            .to_string();
        assert!(err.contains("proxy.real_ip.header"), "{err}");
        load("X-Real-IP", "\"10.0.0.0/8\"").unwrap();
        load("X-Real-IP:", "").unwrap();
    }

    #[test]
    fn env_sequence_values_reach_the_typed_fields() {
        // Content-level companion to the structural guard above: real
        // values for the struct-typed sequences, read back through the
        // typed accessors.
        const CHILD_MARKER: &str = "TEST_ENV_SEQUENCE_FIELDS_CHILD";
        const ENV: [(&str, &str); 11] = [
            ("AISIX_ETCD__ENDPOINTS", "http://127.0.0.1:2379"),
            ("AISIX_ADMIN__ADMIN_KEYS", "k1,k2"),
            ("AISIX_PROXY__ADDR", "0.0.0.0:3000"),
            ("AISIX_ADMIN__ADDR", "127.0.0.1:3001"),
            (
                "AISIX_PROXY__REAL_IP__TRUSTED_PROXIES",
                "10.0.0.0/8,127.0.0.1/32",
            ),
            (
                "AISIX_PROXY__REQUEST_ID__ACCEPT_HEADERS",
                "x-aisix-request-id,x-request-id",
            ),
            (
                "AISIX_PROXY__URL_REWRITES",
                r#"[{"name":"c","hosts":["gw.example.com"],"match":"^/a$","rewrite":"/b"}]"#,
            ),
            (
                "AISIX_PROXY__LISTENERS",
                r#"[{"addr":"0.0.0.0:3443","tls":{"cert_file":"/c.pem","key_file":"/k.pem"}},{"addr":"0.0.0.0:3000"}]"#,
            ),
            (
                "AISIX_OBSERVABILITY__METRICS__CLIENT_TYPE_RULES",
                r#"[{"pattern":"^py-bill/","client":"billing"}]"#,
            ),
            (
                "AISIX_OBSERVABILITY__METRICS__BUCKETS__REQUEST_TTFT",
                "0.1,0.5,1",
            ),
            (
                "AISIX_OBSERVABILITY__USAGE_EVENT__REQUEST_HEADERS",
                "x-sub-user,x-department",
            ),
        ];

        if std::env::var_os(CHILD_MARKER).is_none() {
            // Isolate env-backed loading in a child process so concurrent
            // tests neither observe nor overwrite these variables.
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .arg("config::tests::env_sequence_values_reach_the_typed_fields")
                .arg("--exact")
                .arg("--test-threads=1")
                .env(CHILD_MARKER, "1");
            for (key, _) in std::env::vars_os() {
                if key.to_string_lossy().starts_with("AISIX_") {
                    child.env_remove(key);
                }
            }
            for (k, v) in ENV {
                child.env(k, v);
            }
            let output = child.output().unwrap();
            assert!(
                output.status.success(),
                "child config test failed: {}",
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        let cfg = Config::load_from_path(None).unwrap();
        assert_eq!(
            cfg.proxy.url_rewrites[0].hosts.as_deref(),
            Some(["gw.example.com".to_string()].as_slice())
        );
        assert_eq!(
            cfg.proxy.real_ip.trusted_proxies,
            vec!["10.0.0.0/8".to_string(), "127.0.0.1/32".to_string()],
        );
        assert_eq!(
            cfg.proxy.request_id.accept_headers,
            vec!["x-aisix-request-id".to_string(), "x-request-id".to_string()],
        );
        assert_eq!(cfg.proxy.url_rewrites.len(), 1);
        assert_eq!(cfg.proxy.listeners.len(), 2);
        assert_eq!(cfg.proxy.listeners[0].addr, "0.0.0.0:3443");
        assert_eq!(
            cfg.proxy.listeners[0]
                .tls
                .as_ref()
                .map(|tls| tls.cert_file.as_str()),
            Some("/c.pem"),
        );
        assert_eq!(cfg.proxy.listeners[1].addr, "0.0.0.0:3000");
        assert!(cfg.proxy.listeners[1].tls.is_none());
        assert_eq!(cfg.observability.metrics.client_type_rules.len(), 1);
        assert_eq!(
            cfg.observability.metrics.client_type_rules[0].client,
            "billing"
        );
        assert_eq!(
            cfg.observability.metrics.buckets.request_ttft,
            Some(vec![0.1, 0.5, 1.0])
        );
        assert_eq!(
            cfg.etcd.endpoints,
            vec!["http://127.0.0.1:2379".to_string()]
        );
        assert_eq!(
            cfg.admin.admin_keys,
            vec!["k1".to_string(), "k2".to_string()]
        );
    }

    /// `proxy.listeners` and the `addr` + `tls` shorthand describe the
    /// same thing, so exactly one of them is in force.
    mod proxy_listeners {
        use super::*;

        fn config_with(proxy_body: &str) -> Result<Config, BootstrapError> {
            let f = write_yaml(&format!(
                r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
{proxy_body}
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#
            ));
            Config::load_from_path(Some(f.path()))
        }

        #[test]
        fn shorthand_resolves_to_one_listener_carrying_proxy_tls() {
            let cfg = config_with(
                r#"  addr: "0.0.0.0:3000"
  tls:
    cert_file: "/c.pem"
    key_file: "/k.pem""#,
            )
            .expect("shorthand config loads");
            assert!(cfg.proxy.listeners.is_empty());
            let resolved = cfg.proxy.resolved_listeners();
            assert_eq!(resolved.len(), 1);
            assert_eq!(resolved[0].addr, "0.0.0.0:3000");
            assert_eq!(
                resolved[0].tls.as_ref().map(|tls| tls.cert_file.as_str()),
                Some("/c.pem"),
            );
        }

        #[test]
        fn listeners_replace_the_shorthand_listener_entirely() {
            let cfg = config_with(
                r#"  addr: "0.0.0.0:3000"
  listeners:
    - addr: "0.0.0.0:3443"
      tls:
        cert_file: "/c.pem"
        key_file: "/k.pem"
    - addr: "0.0.0.0:3080""#,
            )
            .expect("listener set loads");
            let resolved = cfg.proxy.resolved_listeners();
            assert_eq!(resolved.len(), 2);
            // `proxy.addr` is not among them: it is not bound.
            assert!(resolved.iter().all(|l| l.addr != "0.0.0.0:3000"));
            assert_eq!(resolved[0].addr, "0.0.0.0:3443");
            assert!(resolved[0].tls.is_some());
            assert_eq!(resolved[1].addr, "0.0.0.0:3080");
            assert!(resolved[1].tls.is_none());
        }

        #[test]
        fn proxy_tls_with_a_listener_set_is_a_config_error() {
            // Silently dropping it would serve plaintext on every port
            // while the operator believes a certificate is in force.
            let err = config_with(
                r#"  addr: "0.0.0.0:3000"
  tls:
    cert_file: "/c.pem"
    key_file: "/k.pem"
  listeners:
    - addr: "0.0.0.0:3443""#,
            )
            .expect_err("proxy.tls + proxy.listeners must be rejected");
            let msg = format!("{err}");
            assert!(msg.contains("proxy.tls"), "{msg}");
            assert!(msg.contains("proxy.listeners"), "{msg}");
        }

        #[test]
        fn an_entry_address_is_validated_and_the_message_names_its_index() {
            let err = config_with(
                r#"  addr: "0.0.0.0:3000"
  listeners:
    - addr: "0.0.0.0:3443"
    - addr: "not-an-address""#,
            )
            .expect_err("an unparseable listener address must be rejected");
            assert!(
                format!("{err}").contains("proxy.listeners[1].addr invalid socket address"),
                "{err}",
            );
        }

        #[test]
        fn a_repeated_address_is_rejected_naming_both_entries() {
            // SO_REUSEPORT lets the workers' listeners co-bind a
            // repeated address, so nothing downstream of here would fail:
            // the port would just answer whichever entry's accept loop the
            // kernel picked, TLS or plaintext, per connection.
            let err = config_with(
                r#"  addr: "0.0.0.0:3000"
  listeners:
    - addr: "0.0.0.0:3443"
      tls:
        cert_file: "/c.pem"
        key_file: "/k.pem"
    - addr: "0.0.0.0:3443""#,
            )
            .expect_err("a repeated listener address must be rejected");
            let msg = format!("{err}");
            assert!(
                msg.contains("proxy.listeners[1].addr 0.0.0.0:3443"),
                "{msg}"
            );
            assert!(msg.contains("proxy.listeners[0]"), "{msg}");
        }

        #[test]
        fn an_empty_listener_set_keeps_the_shorthand() {
            let cfg = config_with(
                r#"  addr: "0.0.0.0:3000"
  listeners: []"#,
            )
            .expect("an empty list is the shorthand");
            let resolved = cfg.proxy.resolved_listeners();
            assert_eq!(resolved.len(), 1);
            assert_eq!(resolved[0].addr, "0.0.0.0:3000");
        }
    }

    #[test]
    fn url_rewrites_rejects_silent_template_mistakes() {
        let case = |rule_yaml: &str, expect: &str| {
            let f = write_yaml(&format!(
                r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
  url_rewrites:
{rule_yaml}
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#
            ));
            let err = Config::load_from_path(Some(f.path())).unwrap_err();
            assert!(
                format!("{err}").contains(expect),
                "expected {expect:?} in: {err}"
            );
        };

        // An unknown group reference expands to the empty string at runtime
        // — every legacy request would silently land on the wrong endpoint.
        case(
            "    - match: \"^/mcp-servers/([^/]+)/mcp$\"\n      rewrite: \"/mcp/$2\"",
            "unknown capture group",
        );
        case(
            "    - match: \"^/gw/(?P<server>[^/]+)$\"\n      rewrite: \"/mcp/${srv}\"",
            "unknown capture group",
        );
        // `?` would absorb the caller's query; `#` would truncate the path.
        case(
            "    - match: \"^/a$\"\n      rewrite: \"/v1/chat?model=x\"",
            "must not contain",
        );
        case(
            "    - match: \"^/a$\"\n      rewrite: \"/v1/models#frag\"",
            "must not contain",
        );
        // A pattern matching the empty string fires on every request.
        case(
            "    - match: \"(x)?\"\n      rewrite: \"/y\"",
            "empty string",
        );

        // The braced form with literal text after a group is the valid way
        // to write what `$1x` cannot mean.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
  url_rewrites:
    - match: "^/gw/(?P<server>[^/]+)/v(\\d+)$"
      rewrite: "/mcp/${server}-v${2}"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        Config::load_from_path(Some(f.path())).expect("braced references are valid");
    }

    #[test]
    fn rejects_malformed_trusted_proxy_cidr() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
  real_ip:
    trusted_proxies: ["not-a-cidr"]
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(
            format!("{err}").contains("trusted_proxies"),
            "error should name the bad field: {err}"
        );
    }

    #[test]
    fn resources_file_makes_etcd_section_optional() {
        let f = write_yaml(
            r#"
resources_file: "/etc/aisix/resources.yaml"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(
            cfg.resources_file.as_deref(),
            Some("/etc/aisix/resources.yaml")
        );
        assert!(cfg.etcd.endpoints.is_empty());
        // Untouched etcd defaults still materialize for downstream code.
        assert_eq!(cfg.etcd.prefix, "/aisix");
    }

    #[test]
    fn resources_file_conflicts_with_configured_etcd_endpoints() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
resources_file: "/etc/aisix/resources.yaml"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("mutually exclusive"), "unexpected: {msg}");
        assert!(msg.contains("resources_file"), "unexpected: {msg}");
    }

    #[test]
    fn resources_file_conflicts_with_managed_mode() {
        let f = write_yaml(
            r#"
resources_file: "/etc/aisix/resources.yaml"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
managed:
  enabled: true
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("managed"), "unexpected: {err}");
    }

    #[test]
    fn resources_file_rejects_empty_path() {
        let f = write_yaml(
            r#"
resources_file: ""
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(
            err.to_string().contains("resources_file"),
            "unexpected: {err}"
        );
    }

    #[test]
    fn resources_file_mode_still_requires_admin_keys() {
        // The admin listener stays bound (read-only resource surface) in
        // file mode, so the standalone auth invariant holds.
        let f = write_yaml(
            r#"
resources_file: "/etc/aisix/resources.yaml"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: []
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("admin.admin_keys"));
    }

    #[test]
    fn admin_enabled_defaults_to_true() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.admin.enabled);
    }

    #[test]
    fn admin_disabled_relaxes_admin_key_requirement() {
        // With the admin listener switched off, there is no bound surface
        // to authenticate, so an empty admin_keys is no longer an error —
        // resources are managed declaratively (etcd here).
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  enabled: false
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(!cfg.admin.enabled);
        assert!(cfg.admin.admin_keys.is_empty());
    }

    #[test]
    fn admin_disabled_relaxes_admin_key_requirement_in_file_mode() {
        // File mode routes through a distinct admin store variant, and it
        // too binds a read-only admin surface by default. With the admin
        // listener switched off, the same relaxation applies — no
        // admin_keys required.
        let f = write_yaml(
            r#"
resources_file: "/etc/aisix/resources.yaml"
proxy:
  addr: "0.0.0.0:3000"
admin:
  enabled: false
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(!cfg.admin.enabled);
        assert!(cfg.admin.admin_keys.is_empty());
    }

    #[test]
    fn rejects_empty_etcd_endpoints() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: []
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("etcd.endpoints"));
    }

    #[test]
    fn rejects_empty_admin_keys() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: []
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("admin.admin_keys"));
    }

    #[test]
    fn ratelimit_defaults_to_memory_backend() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.ratelimit.backend, RateLimitBackend::Memory);
        assert!(cfg.ratelimit.redis.is_none());
        assert_eq!(cfg.ratelimit.concurrency_ttl_secs, 300);
    }

    /// An `upstream:` block is optional; the defaults must still bound the
    /// connect phase, keep TCP keepalive on, and expire pooled connections
    /// sooner than reqwest's own 90s (AISIX-Cloud#1122).
    #[test]
    fn upstream_defaults_apply_when_the_block_is_absent() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.upstream.timeout_ms, 6_000_000);
        assert_eq!(cfg.upstream.stream_timeout_ms, 0);
        assert_eq!(cfg.upstream.connect_timeout_ms, 5_000);
        assert_eq!(cfg.upstream.tcp_keepalive_secs, 60);
        assert_eq!(cfg.upstream.tcp_keepalive_interval_secs, 30);
        assert_eq!(cfg.upstream.tcp_keepalive_retries, 5);
        assert!(cfg.upstream.pool_idle_timeout_secs < 90);
        assert!(cfg.upstream.pool_max_idle_per_host.is_none());
    }

    /// Operators behind a proxy with a short idle timeout need to lower
    /// `pool_idle_timeout_secs`; every knob must be individually settable
    /// and `0` must round-trip (it means "leave this one off").
    #[test]
    fn upstream_block_overrides_individual_knobs() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
upstream:
  timeout_ms: 0
  stream_timeout_ms: 30000
  connect_timeout_ms: 2000
  pool_idle_timeout_secs: 10
  tcp_keepalive_secs: 0
  pool_max_idle_per_host: 16
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.upstream.timeout_ms, 0);
        assert_eq!(cfg.upstream.stream_timeout_ms, 30_000);
        assert_eq!(cfg.upstream.connect_timeout_ms, 2_000);
        assert_eq!(cfg.upstream.pool_idle_timeout_secs, 10);
        assert_eq!(cfg.upstream.tcp_keepalive_secs, 0);
        assert_eq!(cfg.upstream.pool_max_idle_per_host, Some(16));
        // Unspecified knobs keep their defaults.
        assert_eq!(cfg.upstream.tcp_keepalive_interval_secs, 30);
    }

    /// The inbound side defaults to today's behaviour: idle connections are
    /// held until the peer closes them (closing first is what hands the
    /// node in front a stale connection), and SSE responses heartbeat every
    /// 15s (AISIX-Cloud#1126).
    #[test]
    fn downstream_defaults_hold_idle_connections_and_keep_the_sse_heartbeat() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.downstream.idle_timeout_secs, 0);
        assert_eq!(cfg.downstream.sse_keepalive_interval_secs, 15);
        assert_eq!(cfg.downstream.request_body_stall_timeout_secs, 60);
        assert_eq!(cfg.downstream.write_stall_timeout_secs, 300);
    }

    #[test]
    fn downstream_block_overrides_individual_knobs() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
downstream:
  idle_timeout_secs: 90
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.downstream.idle_timeout_secs, 90);
        // Unspecified knobs keep their defaults.
        assert_eq!(cfg.downstream.sse_keepalive_interval_secs, 15);
    }

    #[test]
    fn ratelimit_redis_backend_requires_redis_block() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
ratelimit:
  backend: "redis"
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("ratelimit.redis"));
    }

    #[test]
    fn rejects_zero_concurrency_ttl_for_redis_backend() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
ratelimit:
  backend: "redis"
  redis:
    url: "redis://127.0.0.1:6379"
  concurrency_ttl_secs: 0
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("concurrency_ttl_secs"));
    }

    fn redis_backend_yaml(redis_block: &str) -> tempfile::NamedTempFile {
        write_yaml(&format!(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
ratelimit:
  backend: "redis"
  redis:
{redis_block}
"#
        ))
    }

    #[test]
    fn redis_mode_defaults_to_single() {
        let f = redis_backend_yaml("    url: \"redis://127.0.0.1:6379\"");
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        let redis = cfg.ratelimit.redis.unwrap();
        assert_eq!(redis.mode, RedisMode::Single);
        assert_eq!(redis.url.as_deref(), Some("redis://127.0.0.1:6379"));
    }

    /// The bound exists because every consumer of the Redis connection
    /// fails open on an *error*, and a peer that stops answering without
    /// closing the socket never produces one — the request hangs instead
    /// of degrading. So it has to be on by default, not opt-in.
    #[test]
    fn redis_timeout_defaults_to_five_seconds() {
        let f = redis_backend_yaml("    url: \"redis://127.0.0.1:6379\"");
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.ratelimit.redis.unwrap().timeout_secs, 5);
        assert_eq!(RedisConnConfig::default().timeout_secs, 5);
    }

    #[test]
    fn redis_timeout_is_configurable_per_block() {
        let f = redis_backend_yaml("    url: \"redis://127.0.0.1:6379\"\n    timeout_secs: 2");
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.ratelimit.redis.unwrap().timeout_secs, 2);
    }

    /// `0` would mean "wait forever", which is the defect this field was
    /// added to remove — so it is rejected rather than silently accepted.
    #[test]
    fn redis_timeout_of_zero_is_rejected() {
        let f = redis_backend_yaml("    url: \"redis://127.0.0.1:6379\"\n    timeout_secs: 0");
        let err = Config::load_from_path(Some(f.path()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("ratelimit.redis.timeout_secs"), "{err}");
    }

    #[test]
    fn redis_single_mode_requires_url() {
        let f = redis_backend_yaml("    mode: \"single\"");
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("ratelimit.redis.url"));
    }

    #[test]
    fn redis_cluster_mode_parses_and_requires_nodes() {
        let ok = redis_backend_yaml(
            "    mode: \"cluster\"\n    nodes: [\"redis://n1:6379\", \"redis://n2:6379\"]",
        );
        let cfg = Config::load_from_path(Some(ok.path())).unwrap();
        let redis = cfg.ratelimit.redis.unwrap();
        assert_eq!(redis.mode, RedisMode::Cluster);
        assert_eq!(redis.nodes.len(), 2);

        let bad = redis_backend_yaml("    mode: \"cluster\"");
        let err = Config::load_from_path(Some(bad.path())).unwrap_err();
        assert!(err.to_string().contains("ratelimit.redis.nodes"));
    }

    #[test]
    fn redis_sentinel_mode_parses_and_requires_master_name() {
        let ok = redis_backend_yaml(
            "    mode: \"sentinel\"\n    sentinels: [\"redis://s1:26379\"]\n    master_name: \"mymaster\"",
        );
        let cfg = Config::load_from_path(Some(ok.path())).unwrap();
        let redis = cfg.ratelimit.redis.unwrap();
        assert_eq!(redis.mode, RedisMode::Sentinel);
        assert_eq!(redis.master_name.as_deref(), Some("mymaster"));

        // ACL username/password + database for the discovered master parse.
        let acl = redis_backend_yaml(
            "    mode: \"sentinel\"\n    sentinels: [\"redis://s1:26379\"]\n    master_name: \"m\"\n    username: \"default\"\n    password: \"s3cret\"\n    database: 2",
        );
        let redis = Config::load_from_path(Some(acl.path()))
            .unwrap()
            .ratelimit
            .redis
            .unwrap();
        assert_eq!(redis.username.as_deref(), Some("default"));
        assert_eq!(redis.password.as_deref(), Some("s3cret"));
        assert_eq!(redis.database, Some(2));

        let no_master =
            redis_backend_yaml("    mode: \"sentinel\"\n    sentinels: [\"redis://s1:26379\"]");
        let err = Config::load_from_path(Some(no_master.path())).unwrap_err();
        assert!(err.to_string().contains("ratelimit.redis.master_name"));

        let no_sentinels = redis_backend_yaml("    mode: \"sentinel\"\n    master_name: \"m\"");
        let err = Config::load_from_path(Some(no_sentinels.path())).unwrap_err();
        assert!(err.to_string().contains("ratelimit.redis.sentinels"));
    }

    #[test]
    fn loads_ratelimit_redis_config() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
ratelimit:
  backend: "redis"
  redis:
    url: "redis://127.0.0.1:6379"
  concurrency_ttl_secs: 120
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.ratelimit.backend, RateLimitBackend::Redis);
        assert_eq!(
            cfg.ratelimit.redis.as_ref().unwrap().url.as_deref(),
            Some("redis://127.0.0.1:6379")
        );
        assert_eq!(cfg.ratelimit.concurrency_ttl_secs, 120);
    }

    #[test]
    fn rejects_invalid_bind_addr() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "not-a-socket-addr"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("proxy.addr"));
    }

    #[test]
    fn parses_prometheus_addr_for_dedicated_listener() {
        // An explicit metrics listener address parses and round-trips.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
observability:
  metrics:
    prometheus:
      enabled: true
      path: "/metrics"
      addr: "127.0.0.1:19090"
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.observability.metrics.prometheus.addr, "127.0.0.1:19090");
    }

    #[test]
    fn rejects_invalid_prometheus_addr() {
        // A malformed dedicated-listener address must fail validation at
        // boot, not at bind time — operators get a clear config error.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
observability:
  metrics:
    prometheus:
      addr: "not-a-socket-addr"
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(
            err.to_string().contains("prometheus.addr"),
            "error should name the bad field: {err}"
        );
    }

    #[test]
    fn rejects_a_prometheus_path_that_the_metrics_listener_uses() {
        let load = |path: &str, enabled: bool| {
            let f = write_yaml(&format!(
                r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
observability:
  metrics:
    prometheus:
      enabled: {enabled}
      path: "{path}"
"#
            ));
            Config::load_from_path(Some(f.path()))
        };
        for path in ["/livez", "readyz", "/status/config"] {
            let err = load(path, true).unwrap_err().to_string();
            assert!(err.contains("prometheus.path cannot be /"), "{path}: {err}");
            assert!(load(path, false).is_ok(), "there is no listener then");
        }
        assert!(load("/livez/metrics", true).is_ok());
    }

    #[test]
    fn expire_after_idle_secs_is_off_or_at_least_a_minute() {
        let load = |line: &str| {
            let f = write_yaml(&format!(
                r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
observability:
  metrics:
    prometheus: {{}}
    {line}
"#
            ));
            Config::load_from_path(Some(f.path()))
        };
        for (line, idle) in [
            ("", None),
            ("expire_after_idle_secs: 0", None),
            ("expire_after_idle_secs: 60", Some(60)),
            ("expire_after_idle_secs: 86400", Some(86_400)),
        ] {
            let cfg = load(line).unwrap();
            assert_eq!(
                cfg.observability.metrics.expire_after_idle(),
                idle.map(Duration::from_secs),
                "{line:?}"
            );
        }
        for refused in [1, 59] {
            let err = load(&format!("expire_after_idle_secs: {refused}")).unwrap_err();
            assert!(
                err.to_string()
                    .contains("observability.metrics.expire_after_idle_secs"),
                "error should name the bad field: {err}"
            );
        }
    }

    #[test]
    fn debug_listener_and_auto_dump_default_on() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.observability.debug.enabled);
        assert_eq!(cfg.observability.debug.addr, "127.0.0.1:9091");
        let auto = &cfg.observability.heap_profiling.auto_dump;
        assert!(auto.enabled);
        assert_eq!(auto.thresholds, vec![0.8, 0.9]);
        assert_eq!(auto.dir, "/var/lib/aisix/heap");
        assert_eq!(auto.keep, 5);
    }

    #[test]
    fn rejects_heap_dump_thresholds_outside_the_unit_interval() {
        for (bad, field) in [
            ("thresholds: [0.8, 1.5]", "thresholds"),
            ("thresholds: [0]", "thresholds"),
            ("keep: 0", "keep"),
        ] {
            let f = write_yaml(&format!(
                r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
observability:
  heap_profiling:
    auto_dump:
      {bad}
"#
            ));
            let err = Config::load_from_path(Some(f.path())).unwrap_err();
            assert!(
                err.to_string().contains(&format!("auto_dump.{field}")),
                "{bad}: error should name the bad field: {err}"
            );
        }
    }

    #[test]
    fn rejects_invalid_debug_addr() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
observability:
  debug:
    addr: "nowhere"
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("debug.addr"), "{err}");
    }

    #[test]
    fn shipped_managed_config_binds_the_metrics_listener() {
        // The baked managed-image config (`config.managed.yaml`) is only
        // COPYd into the image, so nothing else catches a typo that would
        // silently un-scrape every managed DP. Pin the scrape address.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config.managed.yaml");
        let cfg =
            Config::load_from_path(Some(Path::new(path))).expect("config.managed.yaml must load");
        assert!(cfg.managed.is_managed());
        assert!(cfg.observability.metrics.prometheus.enabled);
        assert_eq!(
            cfg.observability.metrics.prometheus.addr, "0.0.0.0:9090",
            "managed DPs are scraped on the dedicated metrics listener",
        );
        assert_eq!(cfg.admin.addr, "127.0.0.1:0");
    }

    #[test]
    fn managed_container_examples_use_supported_bootstrap_env() {
        const CHILD_MARKER: &str = "TEST_MANAGED_CONFIG_ENV_CHILD";
        const MANAGED_ENV_VARS: [&str; 5] = [
            "AISIX_MANAGED__CP_BASE_URL",
            "AISIX_MANAGED__CP_ETCD_ENDPOINT",
            "AISIX_MANAGED__CP_CERT_PEM",
            "AISIX_MANAGED__CP_KEY_PEM",
            "AISIX_MANAGED__CP_CA_PEM",
        ];

        if std::env::var_os(CHILD_MARKER).is_none() {
            let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
            for relative in ["Dockerfile", "docker/entrypoint.sh"] {
                let example = std::fs::read_to_string(repo_root.join(relative)).unwrap();
                for variable in MANAGED_ENV_VARS {
                    assert!(
                        example.contains(variable),
                        "{relative} must document {variable}",
                    );
                }
                assert!(
                    !example.contains("AISIX_MANAGED__REGISTRATION_TOKEN"),
                    "{relative} must not document the removed registration-token bootstrap",
                );
            }

            // Isolate environment-backed loading in a child test process so
            // concurrent tests cannot observe or overwrite these variables.
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .arg("managed_container_examples_use_supported_bootstrap_env")
                .arg("--test-threads=1")
                .env(CHILD_MARKER, "1");
            for (key, _) in std::env::vars_os() {
                if key.to_string_lossy().starts_with("AISIX_") {
                    child.env_remove(key);
                }
            }
            child
                .env(MANAGED_ENV_VARS[0], "https://cp.example.com/api")
                .env(MANAGED_ENV_VARS[1], "etcd.example.com:7943")
                .env(MANAGED_ENV_VARS[2], "test certificate")
                .env(MANAGED_ENV_VARS[3], "test private key")
                .env(MANAGED_ENV_VARS[4], "test CA certificate");
            let output = child.output().unwrap();
            assert!(
                output.status.success(),
                "child config test failed: {}",
                String::from_utf8_lossy(&output.stderr),
            );
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "child config test did not run exactly one passing test: {}",
                String::from_utf8_lossy(&output.stdout),
            );
            return;
        }

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config.managed.yaml");
        let cfg = Config::load_from_path(Some(Path::new(path)))
            .expect("documented managed-mode environment variables must load");
        assert!(cfg.managed.is_managed());
        assert_eq!(
            cfg.managed.cp_base_url.as_deref(),
            Some("https://cp.example.com/api")
        );
        assert_eq!(
            cfg.managed.cp_etcd_endpoint.as_deref(),
            Some("etcd.example.com:7943")
        );
        assert_eq!(cfg.managed.cert_bundle_provided(), Ok(true));
    }

    #[test]
    fn a_partial_or_mixed_cert_bundle_names_what_is_wrong() {
        let set = || Some("x".to_string());
        let none = ManagedConfig {
            cp_key_file: Some(String::new()),
            ..Default::default()
        };
        assert_eq!(none.cert_bundle_provided(), Ok(false));

        let partial = ManagedConfig {
            cp_cert_file: set(),
            cp_ca_file: set(),
            ..Default::default()
        };
        let err = partial.cert_bundle_provided().unwrap_err();
        assert!(err.contains("AISIX_MANAGED__CP_KEY_FILE"), "{err}");
        assert!(!err.contains("cp_cert_file"), "{err}");

        let mixed = ManagedConfig {
            cp_cert_file: set(),
            cp_key_pem: set(),
            cp_ca_file: set(),
            ..Default::default()
        };
        let err = mixed.cert_bundle_provided().unwrap_err();
        assert!(
            err.contains("cp_key_pem") && err.contains("cp_cert_file"),
            "{err}"
        );
    }

    #[test]
    fn shipped_example_config_binds_the_metrics_listener() {
        // `config.example.yaml` is the self-hosted reference shape; pin
        // the explicit unified scrape address so standalone and managed
        // deployments document the same metrics surface.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config.example.yaml");
        let cfg =
            Config::load_from_path(Some(Path::new(path))).expect("config.example.yaml must load");
        assert!(cfg.observability.metrics.prometheus.enabled);
        assert_eq!(cfg.observability.metrics.prometheus.addr, "0.0.0.0:9090");
    }

    /// Every block the defaults leave `null` because it is off unless written
    /// (`cache.redis`, `ratelimit.redis`, `proxy.tls`, `admin.tls`,
    /// `etcd.tls`), keyed by its dotted path, and the element of every list of
    /// structs (`proxy.url_rewrites[]`), each spelled out with its sub-keys: each one's default, or
    /// `null` for a key the block requires. Taken from the schema so a new
    /// optional block or sub-key shows up without editing this test.
    fn optional_blocks(defaults: &serde_json::Value) -> serde_json::Value {
        fn resolve<'a>(
            mut v: &'a serde_json::Value,
            defs: &'a serde_json::Value,
        ) -> &'a serde_json::Value {
            loop {
                if let Some(r) = v.get("$ref").and_then(|r| r.as_str()) {
                    v = &defs[r.trim_start_matches("#/definitions/")];
                    continue;
                }
                let variants = ["anyOf", "oneOf", "allOf"]
                    .iter()
                    .find_map(|k| v.get(*k).and_then(|a| a.as_array()));
                match variants.map(|a| a.iter().filter(|x| x["type"] != "null").collect::<Vec<_>>())
                {
                    Some(non_null) if non_null.len() == 1 => v = non_null[0],
                    _ => return v,
                }
            }
        }
        fn expand(schema: &serde_json::Value, defs: &serde_json::Value) -> serde_json::Value {
            let mut block = serde_json::Map::new();
            for (name, prop) in schema["properties"].as_object().into_iter().flatten() {
                let default = prop.get("default").cloned().unwrap_or_default();
                let sub = resolve(prop, defs);
                let value = if default.is_null() && sub.get("properties").is_some() {
                    expand(sub, defs)
                } else {
                    default
                };
                block.insert(name.clone(), value);
            }
            serde_json::Value::Object(block)
        }
        fn walk(
            value: &serde_json::Value,
            schema: &serde_json::Value,
            defs: &serde_json::Value,
            path: &str,
            out: &mut serde_json::Map<String, serde_json::Value>,
        ) {
            let schema = resolve(schema, defs);
            match value {
                serde_json::Value::Object(map) => {
                    for (name, v) in map {
                        let child = if path.is_empty() {
                            name.clone()
                        } else {
                            format!("{path}.{name}")
                        };
                        walk(v, &schema["properties"][name], defs, &child, out);
                    }
                }
                serde_json::Value::Null if schema.get("properties").is_some() => {
                    out.insert(path.to_string(), expand(schema, defs));
                }
                serde_json::Value::Array(_) => {
                    let items = resolve(&schema["items"], defs);
                    if items.get("properties").is_some() {
                        out.insert(format!("{path}[]"), expand(items, defs));
                    }
                }
                _ => {}
            }
        }
        let root = serde_json::to_value(schemars::schema_for!(Config)).unwrap();
        let mut out = serde_json::Map::new();
        walk(defaults, &root, &root["definitions"], "", &mut out);
        serde_json::Value::Object(out)
    }

    /// `config.reference.json` is every startup setting with the value the
    /// gateway uses when the key is absent — what the public Helm chart's
    /// drift check compares its `config:` block against at the chart's
    /// `appVersion`. Regenerate with
    /// `UPDATE_CONFIG_REFERENCE=1 cargo test -p aisix-core config_reference`.
    #[test]
    fn config_reference_matches_the_defaults() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config.reference.json");
        // Every block is written out empty, which is the definition of the
        // reference (`an_omitted_block_equals_the_block_written_empty` keeps
        // an omitted block equal to it). `proxy.addr` and `etcd.endpoints`
        // are the keys without a default; `proxy.addr` takes the value
        // both shipped example configs use.
        let cfg: Config = serde_json::from_value(serde_json::json!({
            "proxy": {"addr": "0.0.0.0:3000", "real_ip": {}, "request_id": {}},
            "etcd": {"endpoints": []},
            "admin": {},
            "observability": {
                "metrics": {"prometheus": {}, "buckets": {}},
                "debug": {},
                "heap_profiling": {"auto_dump": {}},
            },
            "cache": {},
            "ratelimit": {},
            "upstream": {"tls": {}},
            "outbound": {},
            "downstream": {},
            "shutdown": {},
            "secrets": {},
            "managed": {},
        }))
        .expect("defaults must deserialize");
        let expected = serde_json::to_value(&cfg).unwrap();
        let expected = serde_json::json!({
            "defaults": expected,
            "optional_blocks": optional_blocks(&expected),
        });
        if std::env::var_os("UPDATE_CONFIG_REFERENCE").is_some() {
            let mut text = serde_json::to_string_pretty(&expected).unwrap();
            text.push('\n');
            std::fs::write(path, text).unwrap();
            return;
        }
        let committed: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(path).expect("config.reference.json must exist"),
        )
        .expect("config.reference.json must be JSON");
        assert_eq!(
            committed, expected,
            "config.reference.json is stale: regenerate it with \
             UPDATE_CONFIG_REFERENCE=1 cargo test -p aisix-core config_reference"
        );
    }

    /// The quick-start config writes no `observability` block, and the
    /// gateway it started logged nothing: the level came out empty.
    #[test]
    fn omitted_observability_and_managed_blocks_take_the_documented_defaults() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.observability.log_level, "warn");
        assert_eq!(cfg.observability.log_format, LogFormat::Text);
        assert_eq!(cfg.observability.log_output, LogOutput::Stderr);
        assert_eq!(cfg.observability.service_name, "aisix");
        assert!(cfg.observability.access_log);
        assert_eq!(cfg.managed.mtls_dir, "/var/lib/aisix/mtls");
        assert_eq!(cfg.managed.dp_id_file, "/var/lib/aisix/dp_id");
        assert_eq!(cfg.managed.heartbeat_interval_secs, 15);
    }

    /// A config that omits a block must get exactly what it gets by writing
    /// that block with every key omitted. The two go through different code:
    /// an omitted block is the struct's `Default`, a written one takes each
    /// missing key from its field-level `#[serde(default = "…")]`, so a
    /// derived `Default` next to those functions silently disagrees
    /// (`observability.log_level` came out empty and the gateway logged
    /// nothing). Every non-optional block outside an `Option<…>` one is found
    /// from the schema, so a new block is checked without editing this test.
    #[test]
    fn an_omitted_block_equals_the_block_written_empty() {
        fn block_def<'a>(
            prop: &'a serde_json::Value,
            defs: &'a serde_json::Value,
        ) -> Option<&'a serde_json::Value> {
            let mut v = prop;
            loop {
                if let Some(r) = v.get("$ref").and_then(|r| r.as_str()) {
                    v = &defs[r.trim_start_matches("#/definitions/")];
                } else if let Some([only]) = v
                    .get("allOf")
                    .and_then(|a| a.as_array())
                    .map(|a| a.as_slice())
                {
                    v = only;
                } else {
                    // `Option<…>` (`anyOf` with `null`) is off unless
                    // written: absent and `{}` legitimately differ.
                    return v.get("properties").map(|_| v);
                }
            }
        }
        fn collect(
            schema: &serde_json::Value,
            defs: &serde_json::Value,
            path: &[String],
            out: &mut Vec<(Vec<String>, Vec<String>)>,
        ) {
            let required: Vec<&str> = schema["required"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|r| r.as_str())
                .collect();
            for (name, prop) in schema["properties"].as_object().into_iter().flatten() {
                let Some(def) = block_def(prop, defs) else {
                    continue;
                };
                let mut child = path.to_vec();
                child.push(name.clone());
                if !required.contains(&name.as_str()) {
                    let keys = def["required"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|r| r.as_str().map(str::to_owned))
                        .collect();
                    out.push((child.clone(), keys));
                }
                collect(def, defs, &child, out);
            }
        }
        fn at<'a>(v: &'a mut serde_json::Value, path: &[String]) -> &'a mut serde_json::Value {
            path.iter().fold(v, |v, k| {
                v.as_object_mut()
                    .unwrap()
                    .entry(k.clone())
                    .or_insert_with(|| serde_json::json!({}))
            })
        }
        fn load(v: &serde_json::Value) -> serde_json::Value {
            let cfg: Config = serde_json::from_value(v.clone())
                .unwrap_or_else(|e| panic!("{v} must deserialize: {e}"));
            serde_json::to_value(cfg).unwrap()
        }

        let root = serde_json::to_value(schemars::schema_for!(Config)).unwrap();
        let mut blocks = Vec::new();
        collect(&root, &root["definitions"], &[], &mut blocks);
        assert!(
            blocks.len() > 10,
            "schema walk found too few blocks: {blocks:?}"
        );

        let base = serde_json::json!({"proxy": {"addr": "0.0.0.0:3000"}});
        let mut disagreements = Vec::new();
        for (path, required) in &blocks {
            let (parent, _) = path.split_at(path.len() - 1);
            let mut omitted = base.clone();
            at(&mut omitted, parent);
            let omitted_value = load(&omitted);
            // A key the block requires cannot be left out when writing it,
            // so it carries the value the omitted block resolved to.
            let mut written = omitted.clone();
            let block = at(&mut written, path);
            let resolved = path.iter().fold(&omitted_value, |v, k| &v[k]);
            for key in required {
                block[key] = resolved[key].clone();
            }
            if load(&written) != omitted_value {
                disagreements.push(path.join("."));
            }
        }
        assert!(
            disagreements.is_empty(),
            "omitting these blocks does not equal writing them empty — make \
             the struct's `Default` use its field-level default functions: \
             {disagreements:?}"
        );
    }

    /// The block the issue reports as missing. `AISIX_UPSTREAM_SSL_VERIFY`
    /// used to be rejected at boot with "unknown field", and the error
    /// listed every section *except* a place to put a CA.
    #[test]
    fn loads_the_upstream_tls_block() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
upstream:
  tls:
    ca_file: "/etc/aisix/tls/private-ca.pem"
    client_cert_file: "/etc/aisix/tls/client.crt"
    client_key_file: "/etc/aisix/tls/client.key"
    verify: false
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(
            cfg.upstream.tls.ca_file.as_deref(),
            Some("/etc/aisix/tls/private-ca.pem")
        );
        assert!(!cfg.upstream.tls.verify);
    }

    /// Verification must stay on for a deployment that never mentions
    /// TLS — the block is `#[serde(default)]`, and a derived `Default`
    /// would have made `verify` false.
    #[test]
    fn omitting_the_tls_block_keeps_verification_on() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.upstream.tls.verify);
        assert!(cfg.upstream.tls.post_quantum_key_exchange);
        assert!(cfg.upstream.tls.is_default());
    }

    #[test]
    fn post_quantum_key_exchange_defaults_true_and_can_be_disabled() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
  tls:
    cert_file: "/c.pem"
    key_file: "/k.pem"
    post_quantum_key_exchange: false
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
  tls:
    cert_file: "/a.pem"
    key_file: "/ak.pem"
upstream:
  tls:
    post_quantum_key_exchange: false
cache:
  backend: redis
  redis:
    url: "rediss://127.0.0.1:6379"
    tls:
      post_quantum_key_exchange: false
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(!cfg.proxy.tls.as_ref().unwrap().post_quantum_key_exchange);
        assert!(cfg.admin.tls.as_ref().unwrap().post_quantum_key_exchange);
        assert!(!cfg.upstream.tls.post_quantum_key_exchange);
        assert!(!cfg.upstream.tls.is_default());
        assert!(
            !cfg.cache
                .redis
                .as_ref()
                .unwrap()
                .tls
                .post_quantum_key_exchange
        );
    }

    #[test]
    fn tls_handshake_policy_keys_are_read_on_every_tls_block() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
  listeners:
    - addr: "0.0.0.0:3443"
      tls:
        cert_file: "/c.pem"
        key_file: "/k.pem"
        min_version: "TLSv1.3"
        key_exchange_groups: ["X25519MLKEM768"]
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
  tls:
    cert_file: "/a.pem"
    key_file: "/ak.pem"
    min_version: "TLSv1.2"
upstream:
  tls:
    min_version: "TLSv1.3"
    key_exchange_groups: ["X25519MLKEM768", "x25519"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.ignored_keys().is_empty(), "{:?}", cfg.ignored_keys());
        let listener = cfg.proxy.listeners[0].tls.as_ref().unwrap();
        assert_eq!(listener.min_version, Some(TlsMinVersion::Tls13));
        assert_eq!(
            listener.key_exchange_groups.as_deref(),
            Some(&["X25519MLKEM768".to_string()][..])
        );
        let admin = cfg.admin.tls.as_ref().unwrap();
        assert_eq!(admin.min_version, Some(TlsMinVersion::Tls12));
        assert_eq!(admin.key_exchange_groups, None);
        assert_eq!(cfg.upstream.tls.min_version, Some(TlsMinVersion::Tls13));
        assert_eq!(
            cfg.upstream.tls.key_exchange_groups.as_deref(),
            Some(&["X25519MLKEM768".to_string(), "x25519".to_string()][..])
        );
        assert!(!cfg.upstream.tls.is_default());

        let default = write_yaml(ENV_TEST_CONFIG);
        let cfg = Config::load_from_path(Some(default.path())).unwrap();
        assert_eq!(cfg.upstream.tls.min_version, None);
        assert_eq!(cfg.upstream.tls.key_exchange_groups, None);
        assert!(cfg.upstream.tls.is_default());
    }

    #[test]
    fn an_unknown_min_version_is_rejected_at_boot() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
upstream:
  tls:
    min_version: "TLSv1.1"
"#,
        );
        let err = Config::load_from_path(Some(f.path()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("upstream.tls.min_version"), "{err}");
    }

    #[test]
    fn key_exchange_groups_take_a_comma_separated_env_override() {
        if !in_child_with_env(
            "key_exchange_groups_take_a_comma_separated_env_override",
            "TEST_ENV_KEY_EXCHANGE_GROUPS_CHILD",
            &[
                (
                    "AISIX_UPSTREAM__TLS__KEY_EXCHANGE_GROUPS",
                    "X25519MLKEM768,x25519",
                ),
                ("AISIX_UPSTREAM__TLS__MIN_VERSION", "TLSv1.3"),
            ],
        ) {
            return;
        }
        let f = write_yaml(ENV_TEST_CONFIG);
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(
            cfg.upstream.tls.key_exchange_groups.as_deref(),
            Some(&["X25519MLKEM768".to_string(), "x25519".to_string()][..])
        );
        assert_eq!(cfg.upstream.tls.min_version, Some(TlsMinVersion::Tls13));
    }

    /// Half an identity is silently dropped by every TLS stack and then
    /// surfaces much later as a 4xx from a peer that wanted mutual TLS.
    #[test]
    fn a_client_certificate_without_its_key_is_rejected_at_boot() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
upstream:
  tls:
    client_cert_file: "/etc/aisix/tls/client.crt"
"#,
        );
        let err = Config::load_from_path(Some(f.path()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("client_key_file"), "{err}");
    }

    #[test]
    fn redis_carries_its_own_tls_block() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
ratelimit:
  backend: redis
  redis:
    mode: single
    url: "rediss://redis.internal:6379"
    tls:
      ca_file: "/etc/aisix/tls/redis-ca.pem"
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        let redis = cfg.ratelimit.redis.as_ref().unwrap();
        assert_eq!(
            redis.tls.ca_file.as_deref(),
            Some("/etc/aisix/tls/redis-ca.pem")
        );
        // Independent of the upstream block: the two peers are issued by
        // different authorities in every real deployment.
        assert!(cfg.upstream.tls.is_default());
    }

    #[test]
    fn managed_mode_lets_admin_fields_be_omitted() {
        // A managed-mode config is the minimum connected-gateway
        // shape: etcd + tls + proxy + managed.enabled = true. Admin
        // keys / addr are fine to leave out entirely because the
        // admin surface is never bound.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["https://etcd.aisix.cloud:2379"]
  prefix: "/aisix"
  tls:
    ca_cert_file: "/etc/aisix/mtls/ca.crt"
    client_cert_file: "/etc/aisix/mtls/client.crt"
    client_key_file: "/etc/aisix/mtls/client.key"
proxy:
  addr: "0.0.0.0:3000"
managed:
  enabled: true
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.managed.is_managed());
        assert_eq!(
            cfg.etcd.tls.as_ref().unwrap().client_cert_file,
            "/etc/aisix/mtls/client.crt"
        );
        assert!(cfg.admin.admin_keys.is_empty());
    }

    #[test]
    fn standalone_still_requires_admin_keys_even_with_managed_false() {
        // managed.enabled = false (or missing) must keep the original
        // "admin_keys must be non-empty" invariant. Otherwise a user
        // accidentally dropping admin_keys would silently lose auth
        // on their admin listener.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: []
managed:
  enabled: false
"#,
        );
        let err = Config::load_from_path(Some(f.path())).unwrap_err();
        assert!(err.to_string().contains("admin.admin_keys"));
    }

    #[test]
    fn parses_managed_block_without_register_fields() {
        // Mirrors the shape of the baked-in config.managed.yaml so the
        // image's bootstrap template stays a valid Config; if anyone
        // adds a required ManagedConfig field they have to update both
        // the YAML and this test.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["https://placeholder:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:0"
  admin_keys: ["disabled"]
managed:
  enabled: true
  mtls_dir: "/var/lib/aisix/mtls"
  dp_id_file: "/var/lib/aisix/dp_id"
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.managed.is_managed());
        assert_eq!(cfg.managed.mtls_dir, "/var/lib/aisix/mtls");
        assert_eq!(cfg.managed.dp_id_file, "/var/lib/aisix/dp_id");
        assert_eq!(cfg.managed.effective_snapshot_cache_path(), None);
        // CP URL comes from env at runtime — empty here is fine.
        assert!(cfg.managed.cp_base_url.is_none());
    }

    #[test]
    fn snapshot_cache_path_resolution_per_mode() {
        for enabled in [false, true] {
            for toggle in [
                "",
                "snapshot_cache_enabled: false",
                "snapshot_cache_enabled: true",
            ] {
                for (setting, when_enabled) in [
                    ("", Some(ManagedConfig::DEFAULT_SNAPSHOT_CACHE_PATH)),
                    (
                        "snapshot_cache_path: null",
                        Some(ManagedConfig::DEFAULT_SNAPSHOT_CACHE_PATH),
                    ),
                    ("snapshot_cache_path: \"\"", None),
                    (
                        "snapshot_cache_path: /tmp/cache.json",
                        Some("/tmp/cache.json"),
                    ),
                ] {
                    let managed: ManagedConfig = config::Config::builder()
                        .add_source(config::File::from_str(
                            &format!("enabled: {enabled}\n{toggle}\n{setting}\n"),
                            config::FileFormat::Yaml,
                        ))
                        .build()
                        .unwrap()
                        .try_deserialize()
                        .unwrap();
                    let expected = if toggle.ends_with("true") {
                        when_enabled
                    } else {
                        None
                    };
                    assert_eq!(
                        managed.effective_snapshot_cache_path(),
                        expected,
                        "{enabled}: {toggle}: {setting}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_legacy_registration_token_field_is_ignored_with_a_warning() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["https://placeholder:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:0"
  admin_keys: ["disabled"]
managed:
  enabled: true
  registration_token: "unused"
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.ignored_keys().len(), 1);
        assert!(cfg.ignored_keys()[0].starts_with("managed.registration_token is not a setting"));
    }

    #[test]
    fn bedrock_endpoint_url_defaults_to_none_when_unset() {
        // Minimal config without bedrock_endpoint_url → field should
        // be `None`, matching "real AWS Bedrock" semantics.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert!(cfg.bedrock_endpoint_url.is_none());
    }

    #[test]
    fn bedrock_endpoint_url_round_trips_through_yaml() {
        // Operators set this when pointing the DP at LocalStack /
        // fakecloud / a Bedrock-compatible mock; pin that the field
        // makes it through the loader and back out.
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
bedrock_endpoint_url: "http://fakecloud:8000"
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(
            cfg.bedrock_endpoint_url.as_deref(),
            Some("http://fakecloud:8000"),
        );
    }

    #[test]
    fn parses_etcd_tls_block() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["https://etcd.aisix.cloud:2379"]
  tls:
    ca_cert_file: "/a.crt"
    client_cert_file: "/c.crt"
    client_key_file: "/c.key"
    domain_name: "etcd.aisix.cloud"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        let tls = cfg.etcd.tls.expect("tls parsed");
        assert_eq!(tls.ca_cert_file, "/a.crt");
        assert_eq!(tls.client_cert_file, "/c.crt");
        assert_eq!(tls.client_key_file, "/c.key");
        assert_eq!(tls.domain_name.as_deref(), Some("etcd.aisix.cloud"));
    }

    #[test]
    fn proxy_workers_default_to_the_platform_answer() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.proxy.workers, None);
        #[cfg(target_os = "linux")]
        let expected = std::thread::available_parallelism().unwrap().get();
        #[cfg(not(target_os = "linux"))]
        let expected = 1;
        assert_eq!(cfg.proxy.worker_threads(), expected);
    }

    #[test]
    fn explicit_proxy_workers_override_the_platform_default() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
  workers: 3
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.proxy.worker_threads(), 3);
    }

    /// Zero workers would bind no listener and still report a healthy
    /// boot, so it has to fail at load naming the field to fix.
    #[test]
    fn rejects_zero_proxy_workers() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
  workers: 0
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#,
        );
        let err = Config::load_from_path(Some(f.path()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("proxy.workers"), "unexpected error: {err}");
    }

    fn with_max_connections(setting: &str) -> Result<Config, BootstrapError> {
        let f = write_yaml(&format!(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
{setting}
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
"#
        ));
        Config::load_from_path(Some(f.path()))
    }

    /// The limit is on unless somebody chose another one, and cannot be
    /// taken away.
    #[test]
    fn connections_per_worker_are_limited_by_default() {
        let limit = |setting| {
            let config = with_max_connections(setting).unwrap();
            config.proxy.max_connections_per_worker
        };
        assert_eq!(limit(""), 2048);
        assert_eq!(limit("  max_connections_per_worker: 1"), 1);
        let err = with_max_connections("  max_connections_per_worker: 0")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("proxy.max_connections_per_worker"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn observability_log_format_and_output_parse_from_yaml() {
        for (format_yaml, expected_format) in [("text", LogFormat::Text), ("json", LogFormat::Json)]
        {
            for (output_yaml, expected_output) in
                [("stderr", LogOutput::Stderr), ("stdout", LogOutput::Stdout)]
            {
                let f = write_yaml(&format!(
                    r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  admin_keys: ["k1"]
observability:
  log_format: "{format_yaml}"
  log_output: "{output_yaml}"
"#
                ));
                let cfg = Config::load_from_path(Some(f.path())).unwrap();
                assert_eq!(cfg.observability.log_format, expected_format);
                assert_eq!(cfg.observability.log_output, expected_output);
                assert_eq!(cfg.observability.log_format.to_string(), format_yaml);
                assert_eq!(cfg.observability.log_output.to_string(), output_yaml);
            }
        }
    }

    #[test]
    fn observability_log_format_and_output_env_overrides() {
        if !in_child_with_env(
            "observability_log_format_and_output_env_overrides",
            "TEST_ENV_LOG_FORMAT_OUTPUT_CHILD",
            &[
                ("AISIX_OBSERVABILITY__LOG_FORMAT", "json"),
                ("AISIX_OBSERVABILITY__LOG_OUTPUT", "stdout"),
            ],
        ) {
            return;
        }

        let f = write_yaml(ENV_TEST_CONFIG);
        let cfg = Config::load_from_path(Some(f.path())).unwrap();
        assert_eq!(cfg.observability.log_format, LogFormat::Json);
        assert_eq!(cfg.observability.log_output, LogOutput::Stdout);
    }

    #[test]
    fn observability_log_format_and_output_reject_invalid_yaml_values() {
        for (key, value) in [("log_format", "xml"), ("log_output", "file")] {
            let f = write_yaml(&format!(
                r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  admin_keys: ["k1"]
observability:
  {key}: "{value}"
"#
            ));
            let err = Config::load_from_path(Some(f.path()))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(&format!("observability.{key}")),
                "unexpected error for {key}={value}: {err}"
            );
        }
    }

    #[test]
    fn observability_log_format_and_output_reject_invalid_env_values() {
        if !in_child_with_env(
            "observability_log_format_and_output_reject_invalid_env_values",
            "TEST_ENV_INVALID_LOG_FORMAT_CHILD",
            &[("AISIX_OBSERVABILITY__LOG_FORMAT", "xml")],
        ) {
            return;
        }

        let f = write_yaml(ENV_TEST_CONFIG);
        let err = Config::load_from_path(Some(f.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("observability.log_format")
                && err.contains("AISIX_OBSERVABILITY__LOG_FORMAT"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn observability_log_output_rejects_invalid_env_value() {
        if !in_child_with_env(
            "observability_log_output_rejects_invalid_env_value",
            "TEST_ENV_INVALID_LOG_OUTPUT_CHILD",
            &[("AISIX_OBSERVABILITY__LOG_OUTPUT", "file")],
        ) {
            return;
        }

        let f = write_yaml(ENV_TEST_CONFIG);
        let err = Config::load_from_path(Some(f.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("observability.log_output")
                && err.contains("AISIX_OBSERVABILITY__LOG_OUTPUT"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn the_startup_signing_key_is_never_a_secret_reference() {
        let f = write_yaml(
            r#"
etcd:
  endpoints: ["http://localhost:2379"]
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
id_signing_key: "$secret://vault/a-long-enough-reference#key"
"#,
        );
        let err = Config::load_from_path(Some(f.path()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("not a secret reference"), "{err}");
    }
}
