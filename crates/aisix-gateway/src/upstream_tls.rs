//! Trust material for every TLS connection the gateway *opens*.
//!
//! One module, because the same operator setting has to reach clients
//! built on four different stacks, and a setting that reaches only some
//! of them fails silently — the request just keeps working against the
//! public providers and keeps failing against the private one:
//!
//! - the workspace `reqwest` (provider bridges, guardrails, MCP
//!   OpenAPI/OAuth, A2A, passthrough, JWKS/OIDC discovery, OTLP export)
//!   via [`reqwest_material`], applied inside
//!   [`crate::upstream_http::client_builder`];
//! - rmcp's own `reqwest` line (MCP streamable-http), which is a
//!   different crate version and so needs the raw PEM, not our parsed
//!   `reqwest::Certificate`;
//! - raw rustls (the Realtime WebSocket) via [`rustls_client_config`];
//! - the AWS SDK (Bedrock) via [`extra_ca_pem`] — see the note on
//!   [`TlsSettings::verify`] for the one knob that stack cannot express.
//!
//! Everything here is *additive to* the platform trust store, which
//! stays whatever `SSL_CERT_FILE` / `SSL_CERT_DIR` and the system bundle
//! make it. Trusting a private CA never removes trust in a public one.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::LocalKey;

use aisix_core::config::{OutboundTlsConfig, UpstreamTlsConfig};
use aisix_core::models::provider_key::UpstreamConnection;

use crate::tls_policy::TlsPolicy;
use crate::upstream_http::error_with_causes;

/// PEM material and verification policy shared by every outbound client.
///
/// Holds PEM *bytes* rather than parsed certificates because the four
/// consumers above parse into three incompatible types. The bytes are
/// validated once at load time so a malformed bundle fails the boot
/// rather than the first request that needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsSettings {
    /// Extra trust roots, PEM-encoded, added to the built-in root set.
    pub extra_ca_pem: Option<Arc<Vec<u8>>>,
    /// Client certificate and private key presented to peers that
    /// require mutual TLS.
    pub client_identity: Option<Arc<ClientIdentityPem>>,
    /// Whether the peer's certificate is verified.
    ///
    /// `false` accepts any certificate from any peer, which is the
    /// whole of what TLS was protecting on a link that carries prompts,
    /// responses, and upstream API keys. Not expressible on the AWS SDK
    /// stack (Bedrock), whose public configuration surface covers trust
    /// roots only; [`aws_http_client`] logs that rather than letting the
    /// setting look applied.
    pub verify: bool,
    /// Whether hybrid post-quantum key exchange (`X25519MLKEM768`) is enabled
    /// on outbound TLS 1.3 handshakes. `true` by default; `false` restricts
    /// key exchange to classical ECDHE groups (`X25519`, `secp256r1`,
    /// `secp384r1`).
    pub post_quantum_key_exchange: bool,
    /// `min_version` and `key_exchange_groups`, which every outbound
    /// handshake obeys.
    pub policy: TlsPolicy,
}

impl Default for TlsSettings {
    fn default() -> Self {
        Self {
            extra_ca_pem: None,
            client_identity: None,
            verify: true,
            post_quantum_key_exchange: true,
            policy: TlsPolicy::default(),
        }
    }
}

impl TlsSettings {
    /// Whether this leaves every client exactly as it was built before
    /// the `upstream.tls` block existed.
    pub fn is_default(&self) -> bool {
        self.extra_ca_pem.is_none()
            && self.client_identity.is_none()
            && self.verify
            && self.post_quantum_key_exchange
            && self.policy.is_default()
    }

    /// Whether a client may keep its TLS library's own handshake defaults.
    /// Otherwise it must be built on a `rustls::ClientConfig` from
    /// [`build_rustls_client_config_for`], which enforces the key-exchange
    /// toggle and [`Self::policy`].
    pub fn uses_library_handshake(&self) -> bool {
        self.post_quantum_key_exchange && self.policy.is_default()
    }

    /// The post-quantum toggle in force for a connection whose Provider
    /// Key may override it. While `key_exchange_groups` is set the
    /// configured groups are used whatever the key says, so a key's
    /// `false` is ignored — and said so once per process.
    pub fn effective_post_quantum(&self, conn: Option<&UpstreamConnection>) -> bool {
        let key = conn
            .and_then(|c| c.tls.as_ref())
            .and_then(|t| t.post_quantum_key_exchange);
        if self.policy.pins_groups() {
            if key == Some(false) {
                warn_key_override_ignored();
            }
            return true;
        }
        key.unwrap_or(self.post_quantum_key_exchange)
    }

    /// Read the configured PEM files off disk and validate them.
    ///
    /// Reading here rather than at first use means an unreadable or
    /// malformed bundle stops the boot with the path in the message,
    /// instead of surfacing later as a generic upstream transport error.
    ///
    /// `block` labels the config section in every error, so an operator
    /// reading the failure knows whether to look at `upstream.tls` or at
    /// one of the `redis` blocks.
    pub fn load(block: &str, cfg: &OutboundTlsConfig) -> Result<Self, String> {
        let extra_ca_pem = match &cfg.ca_file {
            None => None,
            Some(path) => {
                let pem = std::fs::read(path)
                    .map_err(|e| format!("{block}.ca_file: read {path}: {e}"))?;
                let certs = rustls_pemfile::certs(&mut pem.as_slice())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("{block}.ca_file: parse {path}: {e}"))?;
                // An empty-but-readable file is the shape a bad
                // ConfigMap key or a failed `kubectl cp` leaves behind,
                // and it would otherwise look like a configured CA.
                if certs.is_empty() {
                    return Err(format!(
                        "{block}.ca_file: {path} contains no CERTIFICATE block"
                    ));
                }
                let mut probe = rustls::RootCertStore::empty();
                let (added, _ignored) = probe.add_parsable_certificates(certs);
                if added == 0 {
                    return Err(format!(
                        "{block}.ca_file: {path} contains no usable certificate"
                    ));
                }
                Some(Arc::new(pem))
            }
        };

        let client_identity = match (&cfg.client_cert_file, &cfg.client_key_file) {
            (Some(cert_path), Some(key_path)) => {
                let cert = std::fs::read(cert_path)
                    .map_err(|e| format!("{block}.client_cert_file: read {cert_path}: {e}"))?;
                let key = std::fs::read(key_path)
                    .map_err(|e| format!("{block}.client_key_file: read {key_path}: {e}"))?;
                Some(Arc::new(ClientIdentityPem { key, cert }))
            }
            // The mismatched pairs are rejected by `Config::validate`.
            _ => None,
        };

        Ok(Self {
            extra_ca_pem,
            client_identity,
            verify: cfg.verify,
            post_quantum_key_exchange: cfg.post_quantum_key_exchange,
            policy: TlsPolicy::default(),
        })
    }

    /// [`Self::load`] for `upstream.tls`, which also carries the
    /// handshake policy.
    pub fn load_upstream(cfg: &UpstreamTlsConfig) -> Result<Self, String> {
        let mut settings = Self::load("upstream.tls", &cfg.trust())?;
        settings.policy = TlsPolicy::for_upstream(cfg)?;
        Ok(settings)
    }
}

fn warn_key_override_ignored() {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(
            "provider_key.tls.post_quantum_key_exchange=false is ignored: \
             upstream.tls.key_exchange_groups is set, and its groups apply to every \
             outbound connection"
        );
    }
}

/// A client certificate and the private key that goes with it, both PEM.
///
/// Kept as two halves because the consumers disagree about the shape:
/// reqwest wants one concatenated blob ([`ClientIdentityPem::joined`]),
/// redis-rs wants the two fields separately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientIdentityPem {
    pub key: Vec<u8>,
    pub cert: Vec<u8>,
}

impl ClientIdentityPem {
    /// Key then certificate in one PEM blob, the form
    /// `reqwest::Identity::from_pem` expects.
    ///
    /// The separator matters: PEM written by a deploy script or dumped
    /// out of an env var often has no trailing newline, which would glue
    /// the key's END line onto the certificate's BEGIN line and make the
    /// whole blob unparseable.
    pub fn joined(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.key.len() + self.cert.len() + 1);
        out.extend_from_slice(&self.key);
        if !self.key.ends_with(b"\n") {
            out.push(b'\n');
        }
        out.extend_from_slice(&self.cert);
        out
    }
}

/// The extra trust roots as raw PEM, for the stacks that parse PEM
/// themselves (rmcp's reqwest line, the AWS SDK's `TrustStore`).
pub fn extra_ca_pem() -> Option<Arc<Vec<u8>>> {
    crate::upstream_http::config().tls.extra_ca_pem.clone()
}

// ─── reqwest (workspace line) ────────────────────────────────────────

/// Parsed-once reqwest trust material. `reqwest::Certificate` and
/// `Identity` are both `Clone`, so parsing at boot and cloning per
/// client keeps PEM parsing off every client construction.
#[derive(Default)]
pub struct ReqwestTlsMaterial {
    pub roots: Vec<reqwest::Certificate>,
    pub identity: Option<reqwest::Identity>,
    /// Pre-built `rustls::ClientConfig` (`include_client_identity = true`,
    /// ALPN `["http/1.1"]`) cached at boot when `upstream.tls` departs from
    /// the library's handshake defaults
    /// ([`TlsSettings::uses_library_handshake`]).
    pub policy_client_config: Option<rustls::ClientConfig>,
    /// The same with `include_client_identity = false`, for caller-chosen
    /// peers.
    pub policy_caller_chosen_client_config: Option<rustls::ClientConfig>,
    /// The same with ALPN `["h2", "http/1.1"]`, for `aisix-mcp`'s
    /// `rmcp-reqwest` client.
    pub policy_mcp_client_config: Option<rustls::ClientConfig>,
}

static REQWEST_TLS: OnceLock<ReqwestTlsMaterial> = OnceLock::new();

/// Parse `settings` into reqwest's types and install them process-wide.
/// Called from [`crate::upstream_http::init`] during boot; the error is
/// what turns a malformed bundle into a failed boot.
pub(crate) fn init_reqwest_material(settings: &TlsSettings) -> Result<(), String> {
    let roots = match &settings.extra_ca_pem {
        Some(pem) => {
            // Verify at least one X.509 certificate is usable as a rustls trust
            // anchor regardless of `post_quantum_key_exchange`, so a corrupt DER
            // payload inside a PEM frame fails boot cleanly rather than panicking
            // later when a per-ProviderKey classical client builds.
            parse_usable_ca_certs(pem, "upstream.tls.ca_file", false)?;
            reqwest::Certificate::from_pem_bundle(pem)
                .map_err(|e| format!("upstream.tls.ca_file: {}", error_with_causes(&e)))?
        }
        None => Vec::new(),
    };
    let identity = match &settings.client_identity {
        Some(id) => Some(reqwest::Identity::from_pem(&id.joined()).map_err(|e| {
            format!(
                "upstream.tls.client_cert_file/client_key_file: {}",
                error_with_causes(&e)
            )
        })?),
        None => None,
    };
    let (policy_client_config, policy_caller_chosen_client_config, policy_mcp_client_config) =
        if !settings.uses_library_handshake() {
            // Build and validate all three configs BEFORE publishing
            // `REQWEST_TLS` so a broken CA bundle or client certificate/key
            // pair fails boot cleanly rather than panicking or falling back at
            // request time.
            let client_cfg = build_rustls_client_config_for(
                settings,
                None,
                settings.verify,
                settings.post_quantum_key_exchange,
                true,
                vec![b"http/1.1".to_vec()],
            )?;
            let caller_chosen_cfg = build_rustls_client_config_for(
                settings,
                None,
                settings.verify,
                settings.post_quantum_key_exchange,
                false,
                vec![b"http/1.1".to_vec()],
            )?;
            let mcp_cfg = build_rustls_client_config_for(
                settings,
                None,
                settings.verify,
                settings.post_quantum_key_exchange,
                true,
                vec![b"h2".to_vec(), b"http/1.1".to_vec()],
            )?;
            (Some(client_cfg), Some(caller_chosen_cfg), Some(mcp_cfg))
        } else {
            if settings.client_identity.is_some() {
                // Validate BEFORE publishing `REQWEST_TLS` so a broken client
                // certificate/key pair fails boot cleanly (rather than
                // panicking later on `/v1/realtime` or mutating global state on
                // a failed boot).
                build_rustls_client_config_for(
                    settings,
                    None,
                    settings.verify,
                    true,
                    true,
                    vec![b"http/1.1".to_vec()],
                )?;
            }
            (None, None, None)
        };
    let _ = REQWEST_TLS.set(ReqwestTlsMaterial {
        roots,
        identity,
        policy_client_config,
        policy_caller_chosen_client_config,
        policy_mcp_client_config,
    });
    Ok(())
}

/// The installed reqwest trust material, empty when nothing was
/// configured (or in tests, which never call `init`).
pub fn reqwest_material() -> &'static ReqwestTlsMaterial {
    REQWEST_TLS.get_or_init(ReqwestTlsMaterial::default)
}

// ─── per-ProviderKey overrides ───────────────────────────────────────

/// Clients built for a Provider Key's connection overrides, keyed by the
/// overrides themselves so every key configured the same way shares one
/// connection pool.
///
/// A client is the unit reqwest attaches trust and name resolution to, so
/// an override cannot be applied per request — it needs its own client,
/// and therefore its own pool. Building one per dispatch would pay a TLS
/// handshake on every call, which is precisely what the shared pool
/// exists to avoid; the cache keeps it to one per distinct override.
///
/// Unbounded on purpose. The key space is the set of distinct override
/// combinations across the Provider Keys an operator has configured — a
/// handful in the deployments this exists for, and each entry is one
/// idle connection pool.
static PK_CLIENTS: OnceLock<dashmap::DashMap<UpstreamConnection, reqwest::Client>> =
    OnceLock::new();

/// The raw-relay counterpart to [`PK_CLIENTS`]. Reqwest's content decoders
/// are client settings, so a passthrough relay that promises provider bytes
/// needs a separate pool even when it has the same TLS/resolve override.
static RAW_PK_CLIENTS: OnceLock<dashmap::DashMap<UpstreamConnection, reqwest::Client>> =
    OnceLock::new();

/// Clients the workers have built into their own `WORKER_PK_CLIENTS`.
static WORKER_PK_CLIENT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Clients built for Provider Key connection overrides so far: one per
/// distinct override in the shared cache, plus one per distinct override
/// on each thread-per-core worker that has dispatched it.
pub fn provider_key_client_count() -> u64 {
    PK_CLIENTS.get().map_or(0, |clients| clients.len() as u64)
        + WORKER_PK_CLIENT_COUNT.load(Ordering::Relaxed)
}

type WorkerClients = RefCell<HashMap<UpstreamConnection, reqwest::Client>>;

/// Where a Provider Key override client is cached: a thread-per-core worker
/// keeps its own, for the reason its default pool exists (see
/// [`client_for_provider_key`]); every other thread shares one per process.
#[derive(Clone, Copy)]
enum OverrideClients {
    Shared(&'static OnceLock<dashmap::DashMap<UpstreamConnection, reqwest::Client>>),
    Worker(&'static LocalKey<WorkerClients>, Option<&'static AtomicU64>),
}

impl OverrideClients {
    fn select(
        shared: &'static OnceLock<dashmap::DashMap<UpstreamConnection, reqwest::Client>>,
        worker: &'static LocalKey<WorkerClients>,
        worker_count: Option<&'static AtomicU64>,
    ) -> Self {
        if IS_WORKER_THREAD.get() {
            Self::Worker(worker, worker_count)
        } else {
            Self::Shared(shared)
        }
    }

    fn get(self, conn: &UpstreamConnection) -> Option<reqwest::Client> {
        match self {
            Self::Shared(cache) => cache
                .get_or_init(dashmap::DashMap::new)
                .get(conn)
                .map(|client| client.clone()),
            Self::Worker(cache, _) => cache.with_borrow(|cache| cache.get(conn).cloned()),
        }
    }

    fn insert(self, conn: UpstreamConnection, client: reqwest::Client) -> reqwest::Client {
        match self {
            Self::Shared(cache) => cache
                .get_or_init(dashmap::DashMap::new)
                .entry(conn)
                .or_insert(client)
                .clone(),
            Self::Worker(cache, count) => cache.with_borrow_mut(|cache| {
                cache
                    .entry(conn)
                    .or_insert_with(|| {
                        if let Some(count) = count {
                            count.fetch_add(1, Ordering::Relaxed);
                        }
                        client
                    })
                    .clone()
            }),
        }
    }
}

// ─── per-worker pools ────────────────────────────────────────────────

thread_local! {
    /// Whether this thread serves proxy traffic on its own runtime.
    static IS_WORKER_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

    /// This worker's upstream pool, built on first dispatch. `None` once
    /// a build failure has been reported for this thread.
    static WORKER_CLIENT: std::cell::OnceCell<Option<reqwest::Client>> =
        const { std::cell::OnceCell::new() };

    /// The worker-owned raw-relay pool. It has the same TLS and connection
    /// settings as `WORKER_CLIENT`, but no automatic content decoding.
    static RAW_WORKER_CLIENT: std::cell::OnceCell<Option<reqwest::Client>> =
        const { std::cell::OnceCell::new() };

    /// This worker's counterparts to [`PK_CLIENTS`] and [`RAW_PK_CLIENTS`].
    static WORKER_PK_CLIENTS: WorkerClients = RefCell::default();
    static RAW_WORKER_PK_CLIENTS: WorkerClients = RefCell::default();
}

/// Declares the calling thread a proxy worker with its own runtime, so
/// its dispatches use a pool this thread alone polls.
///
/// Called once per worker in thread-per-core serving. Left unset
/// everywhere else — the shared runtime's threads, the blocking pool,
/// background tasks — so those keep dispatching on the process-wide
/// pools exactly as before.
pub fn mark_worker_thread() {
    IS_WORKER_THREAD.set(true);
}

/// This worker's pool, or `None` when the thread is not a worker or the
/// pool could not be built.
///
/// One pool per worker rather than per client: the dispatch clients are
/// all built from the same recipe, so merging them costs nothing but the
/// per-owner split of `pool_max_idle_per_host`, and keeping them split
/// would multiply idle connections by the worker count for no gain.
///
/// A build failure falls back to the shared pool — which carries the
/// deployment's trust settings — and is cached so one broken
/// configuration cannot log per request.
fn worker_client() -> Option<reqwest::Client> {
    if !IS_WORKER_THREAD.get() {
        return None;
    }
    WORKER_CLIENT.with(|cell| {
        cell.get_or_init(|| match crate::upstream_http::client_builder().build() {
            Ok(client) => Some(client),
            Err(e) => {
                tracing::error!(
                    error = %error_with_causes(&e),
                    "per-worker upstream pool could not be built; this worker \
                     dispatches on the shared pool"
                );
                None
            }
        })
        .clone()
    })
}

/// Build a client that relays response bytes exactly as received. In
/// particular, reqwest otherwise transparently decodes `gzip`, `br`,
/// `deflate`, and `zstd`, while removing the matching response headers.
fn raw_base_client_builder() -> reqwest::ClientBuilder {
    // This workspace enables only reqwest's `gzip` decoder (see the
    // workspace dependency declaration). The remaining decoder features are
    // not compiled in, so disabling gzip is sufficient to preserve every
    // representation this binary could otherwise transform.
    crate::upstream_http::base_client_builder()
        .no_gzip()
        // The passthrough target is validated before dispatch. Following an
        // upstream Location would make a second, unchecked request and could
        // carry the injected provider credential beyond that boundary.
        .redirect(reqwest::redirect::Policy::none())
}

fn raw_client_builder() -> reqwest::ClientBuilder {
    crate::upstream_http::apply_tls(
        raw_base_client_builder(),
        &crate::upstream_http::config().tls,
    )
}

fn raw_client() -> &'static reqwest::Client {
    static RAW_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    // The same builder's TLS material is validated at boot. Do not fall back
    // to a bare client here: that could make a raw relay silently trust less
    // than the deployment configured.
    RAW_CLIENT.get_or_init(|| {
        raw_client_builder()
            .build()
            .expect("configured raw passthrough HTTP client builds")
    })
}

fn raw_worker_client() -> Option<reqwest::Client> {
    if !IS_WORKER_THREAD.get() {
        return None;
    }
    RAW_WORKER_CLIENT.with(|cell| {
        cell.get_or_init(|| match raw_client_builder().build() {
            Ok(client) => Some(client),
            Err(e) => {
                tracing::error!(
                    error = %error_with_causes(&e),
                    "per-worker raw passthrough upstream pool could not be built; this worker \
                     dispatches on the shared raw pool"
                );
                None
            }
        })
        .clone()
    })
}

/// The client to dispatch this Provider Key's request on.
///
/// Returns `shared` unchanged whenever the key sets no override, which
/// is the overwhelmingly common case and the one that must keep sharing
/// the bridge's pool.
///
/// A malformed `ca_cert` falls back with a logged error rather than to a
/// client that trusts less than the operator asked for — the request then
/// fails against the private endpoint, which is the same visible outcome
/// as not having configured anything, and is preferable to quietly
/// proceeding. What it falls back TO depends on whether the key also
/// names addresses: see the error arms below.
pub fn client_for_provider_key(
    shared: &reqwest::Client,
    conn: Option<&UpstreamConnection>,
) -> reqwest::Client {
    let Some(conn) = conn.filter(|c| !c.is_noop()) else {
        // On a thread-per-core worker, dispatch on that worker's own
        // pool: the upstream connection is then read by the same runtime
        // that is waiting for the response, instead of waking a thread
        // that has to hand it back. Everywhere else this is `None` and
        // the shared pool is used, as it always was.
        return worker_client().unwrap_or_else(|| shared.clone());
    };
    let cache = OverrideClients::select(
        &PK_CLIENTS,
        &WORKER_PK_CLIENTS,
        Some(&WORKER_PK_CLIENT_COUNT),
    );
    client_for_provider_key_override(shared, conn, cache, build_provider_key_client)
}

/// The byte-preserving client for a passthrough raw relay. It applies the
/// same deployment TLS, per-ProviderKey CA, certificate-verification, and
/// address-resolution rules as [`client_for_provider_key`], but opts out of
/// every reqwest content decoder so a relay may retain both encoded bytes and
/// `Content-Encoding` / `Content-Length` headers.
pub fn raw_client_for_provider_key(conn: Option<&UpstreamConnection>) -> reqwest::Client {
    let shared = raw_client();
    let Some(conn) = conn.filter(|c| !c.is_noop()) else {
        return raw_worker_client().unwrap_or_else(|| shared.clone());
    };
    let cache = OverrideClients::select(&RAW_PK_CLIENTS, &RAW_WORKER_PK_CLIENTS, None);
    client_for_provider_key_override(shared, conn, cache, build_raw_provider_key_client)
}

/// A typed upstream stream that needs the original HTTP framing headers.
/// Uses the normal redirect and TLS policy, with automatic decoding disabled.
pub fn uncompressed_stream_client_for_provider_key(
    conn: Option<&UpstreamConnection>,
) -> reqwest::Client {
    static SHARED: OnceLock<reqwest::Client> = OnceLock::new();
    static KEYS: OnceLock<dashmap::DashMap<UpstreamConnection, reqwest::Client>> = OnceLock::new();
    thread_local! {
        static WORKER: std::cell::OnceCell<Option<reqwest::Client>> =
            const { std::cell::OnceCell::new() };
        static WORKER_KEYS: WorkerClients = RefCell::default();
    }
    let build = || crate::upstream_http::client_builder().no_gzip().build();
    let shared = SHARED.get_or_init(|| build().expect("configured upstream stream client builds"));
    if let Some(conn) = conn.filter(|c| !c.is_noop()) {
        let cache = OverrideClients::select(&KEYS, &WORKER_KEYS, None);
        return client_for_provider_key_override(shared, conn, cache, |conn| {
            build_provider_key_client_with_settings(
                conn,
                crate::upstream_http::base_client_builder().no_gzip(),
                &crate::upstream_http::config().tls,
            )
        });
    }
    if IS_WORKER_THREAD.get() {
        return WORKER.with(|cell| {
            cell.get_or_init(|| match build() {
                Ok(client) => Some(client),
                Err(err) => {
                    tracing::error!(
                        error = %error_with_causes(&err),
                        "per-worker upstream stream pool could not be built; using the shared pool"
                    );
                    None
                }
            })
            .as_ref()
            .unwrap_or(shared)
            .clone()
        });
    }
    shared.clone()
}

fn client_for_provider_key_override(
    shared: &reqwest::Client,
    conn: &UpstreamConnection,
    cache: OverrideClients,
    build: fn(&UpstreamConnection) -> Result<reqwest::Client, String>,
) -> reqwest::Client {
    if let Some(existing) = cache.get(conn) {
        return existing;
    }
    match build(conn) {
        Ok(client) => cache.insert(conn.clone(), client),
        Err(e) => {
            // Drop only the broken per-key trust material (`ca_cert`), while
            // preserving `post_quantum_key_exchange` and `resolve_addresses`.
            // Force `verify: true` so a malformed `ca_cert` never weakens
            // certificate verification.
            let fallback_tls = conn
                .tls
                .as_ref()
                .and_then(|t| t.post_quantum_key_exchange)
                .map(|pq| aisix_core::models::provider_key::ProviderKeyTls {
                    ca_cert: None,
                    verify: true,
                    post_quantum_key_exchange: Some(pq),
                });
            let fallback_conn = UpstreamConnection {
                tls: fallback_tls,
                resolve: conn.resolve.clone(),
            };
            if fallback_conn.is_noop() {
                tracing::error!(
                    error = %e,
                    "provider_key.tls could not be applied; falling back to the \
                     deployment's trust settings"
                );
                return shared.clone();
            }
            // With `resolve_addresses` or `post_quantum_key_exchange`
            // configured, the shared client is NOT a safe fallback: it would
            // resolve through public DNS or drop the key's PQC policy.
            //
            // Keep the resolution and key-exchange preference, drop only the
            // broken CA material, and enforce verification. The request then
            // reaches the configured address with the configured key-exchange
            // policy and fails certificate verification if the server's CA is
            // not in the deployment trust store.
            tracing::error!(
                error = %e,
                has_resolve = !fallback_conn.resolve.is_empty(),
                post_quantum_key_exchange = ?fallback_conn.tls.as_ref().and_then(|t| t.post_quantum_key_exchange),
                "provider_key.tls trust material could not be applied; falling back \
                 to the deployment's trust settings while preserving \
                 post_quantum_key_exchange and resolve_addresses"
            );
            if let Some(existing) = cache.get(&fallback_conn) {
                return existing;
            }
            match build(&fallback_conn) {
                Ok(client) => cache.insert(fallback_conn, client),
                Err(fallback_err) => {
                    if fallback_conn
                        .tls
                        .as_ref()
                        .and_then(|t| t.post_quantum_key_exchange)
                        == Some(false)
                    {
                        tracing::error!(
                            error = %fallback_err,
                            "classical fallback client for provider_key.tls could not be built; \
                             refusing to fall back to a PQC-enabled shared client"
                        );
                        panic!(
                            "validated deployment settings failed to build classical fallback \
                             provider-key client: {fallback_err}"
                        );
                    }
                    tracing::error!(
                        error = %fallback_err,
                        "provider_key fallback client could not be built; falling back to \
                         the shared client"
                    );
                    shared.clone()
                }
            }
        }
    }
}

fn build_provider_key_client(conn: &UpstreamConnection) -> Result<reqwest::Client, String> {
    build_provider_key_client_with_settings(
        conn,
        crate::upstream_http::base_client_builder(),
        &crate::upstream_http::config().tls,
    )
}

fn build_raw_provider_key_client(conn: &UpstreamConnection) -> Result<reqwest::Client, String> {
    build_provider_key_client_with_settings(
        conn,
        raw_base_client_builder(),
        &crate::upstream_http::config().tls,
    )
}

/// Build a `reqwest::Client` applying deployment `settings` together with a
/// Provider Key's `conn` overrides onto a clean base builder.
///
/// Starting from a clean base builder (rather than `client_builder()`) is
/// required because `reqwest::ClientBuilder::use_preconfigured_tls` bypasses
/// every other TLS builder option (`add_root_certificate`, `identity`,
/// `danger_accept_invalid_certs`). Computing the effective PQC toggle first
/// ensures both directions of per-key override work:
/// - `upstream.tls.post_quantum_key_exchange = false` + `provider_key.tls.ca_cert`
///   stays classical-only AND trusts both the deployment CA and `ca_cert`;
/// - `upstream.tls.post_quantum_key_exchange = false` + `provider_key.tls.post_quantum_key_exchange = true`
///   re-enables hybrid PQC for this provider key.
pub fn build_provider_key_client_with_tls(
    conn: &UpstreamConnection,
    settings: &TlsSettings,
) -> Result<reqwest::Client, String> {
    build_provider_key_client_with_settings(
        conn,
        crate::upstream_http::base_client_builder(),
        settings,
    )
}

fn build_provider_key_client_with_settings(
    conn: &UpstreamConnection,
    mut builder: reqwest::ClientBuilder,
    settings: &TlsSettings,
) -> Result<reqwest::Client, String> {
    let pk_tls = conn.tls.as_ref();
    let pk_ca_pem = pk_tls
        .and_then(|t| t.ca_cert.as_deref())
        .filter(|p| !p.trim().is_empty());
    let effective_verify = settings.verify && pk_tls.is_none_or(|t| t.verify);
    let effective_pq = settings.effective_post_quantum(Some(conn));

    // Validate per-ProviderKey CA PEM upfront for BOTH PQC-enabled and
    // classical paths (even when `effective_verify` is false) so corrupt DER
    // inside a PEM frame fails closed symmetrically.
    if let Some(pem) = pk_ca_pem {
        parse_usable_ca_certs(pem.as_bytes(), "provider_key.tls.ca_cert", false)?;
    }

    if effective_pq && settings.policy.is_default() {
        // Layer the key's override ON TOP of the deployment settings rather
        // than replacing them: a deployment CA and a per-key CA are both
        // trust roots, and a client presenting the deployment's mTLS
        // identity must keep presenting it.
        if std::ptr::eq(settings, &crate::upstream_http::config().tls) {
            let material = reqwest_material();
            for root in &material.roots {
                builder = builder.add_root_certificate(root.clone());
            }
            if let Some(identity) = &material.identity {
                builder = builder.identity(identity.clone());
            }
        } else {
            if let Some(pem) = &settings.extra_ca_pem {
                let roots = reqwest::Certificate::from_pem_bundle(pem)
                    .map_err(|e| format!("upstream.tls.ca_file: {}", error_with_causes(&e)))?;
                for root in roots {
                    builder = builder.add_root_certificate(root);
                }
            }
            if let Some(id) = &settings.client_identity {
                let identity = reqwest::Identity::from_pem(&id.joined()).map_err(|e| {
                    format!(
                        "upstream.tls.client_cert_file/client_key_file: {}",
                        error_with_causes(&e)
                    )
                })?;
                builder = builder.identity(identity);
            }
        }
        if let Some(pem) = pk_ca_pem {
            let roots = reqwest::Certificate::from_pem_bundle(pem.as_bytes())
                .map_err(|e| format!("provider_key.tls.ca_cert: {}", error_with_causes(&e)))?;
            if roots.is_empty() {
                return Err("provider_key.tls.ca_cert contains no certificate".into());
            }
            for root in roots {
                builder = builder.add_root_certificate(root);
            }
        }
        if !effective_verify {
            builder = builder.danger_accept_invalid_certs(true);
        }
    } else {
        let rustls_cfg = build_rustls_client_config_for(
            settings,
            pk_ca_pem.map(str::as_bytes),
            effective_verify,
            effective_pq,
            true,
            vec![b"http/1.1".to_vec()],
        )?;
        builder = builder.use_preconfigured_tls(rustls_cfg);
    }
    for (host, addrs) in &conn.resolve {
        // Port 0: reqwest keeps the port from the request URL and takes
        // only the address from here. The hostname stays the one the URL
        // names, so `Host`, `:authority`, the TLS server name and the
        // certificate check are all unaffected — this replaces name
        // resolution and nothing else.
        //
        // The whole list goes in at once, in the operator's order, so the
        // connector walks it the way it walks a resolver's answer and
        // moves to the next address when one will not connect.
        let socket_addrs: Vec<std::net::SocketAddr> = addrs
            .iter()
            .map(|addr| std::net::SocketAddr::new(*addr, 0))
            .collect();
        builder = builder.resolve_to_addrs(host, &socket_addrs);
    }
    builder.build().map_err(|e| error_with_causes(&e))
}

/// A `reqwest::ClientBuilder` for a peer known only by the SHA-1
/// thumbprint of its certificate, which the platform hands the gateway out
/// of band — Service Fabric's managed-identity endpoint serves a
/// self-signed certificate and names it in `IDENTITY_SERVER_THUMBPRINT`.
///
/// The peer must present exactly that certificate; its chain, name and
/// validity period are not checked, which is what the platform's own client
/// libraries do. Handshake signatures are still verified, and the
/// `upstream.tls` handshake policy and the FIPS build's rules apply.
pub fn thumbprint_pinned_client_builder(
    sha1_thumbprint: [u8; 20],
) -> Result<reqwest::ClientBuilder, String> {
    let tls = &crate::upstream_http::config().tls;
    let provider = tls.policy.provider_arc(tls.post_quantum_key_exchange);
    let mut config = rustls::ClientConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("failed to configure TLS protocol versions: {e}"))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(danger::PinnedThumbprint {
            sha1: sha1_thumbprint,
            provider,
        }))
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    crate::tls_policy::require_fips("thumbprint-pinned TLS client", config.fips())?;
    Ok(crate::upstream_http::base_client_builder().use_preconfigured_tls(config))
}

/// Build a `reqwest::ClientBuilder` carrying the deployment's connection
/// settings and `upstream.tls` policy together with caller-supplied mTLS
/// identity and extra CA bundles (used by managed-mode heartbeat and telemetry
/// clients talking to `dp-manager`).
///
/// Callers must NOT chain `.use_rustls_tls()` after this helper: doing so
/// resets reqwest's TLS backend and discards `use_preconfigured_tls` when
/// `upstream.tls.post_quantum_key_exchange` is `false`.
pub fn client_builder_with_mtls_override(
    ca_pems: &[&[u8]],
    client_cert_pem: &[u8],
    client_key_pem: &[u8],
    alpn_protocols: Vec<Vec<u8>>,
) -> Result<reqwest::ClientBuilder, String> {
    client_builder_with_mtls_override_for(
        &crate::upstream_http::config().tls,
        ca_pems,
        client_cert_pem,
        client_key_pem,
        alpn_protocols,
    )
}

/// Testable core of [`client_builder_with_mtls_override`] accepting explicit
/// deployment `settings`.
///
/// Server certificate verification is ALWAYS enforced regardless of
/// `settings.verify`: managed-mode DP->CP clients must never skip verifying
/// `dp-manager`'s server certificate.
///
/// `alpn_protocols` is applied to the preconfigured `rustls::ClientConfig`
/// when `settings.post_quantum_key_exchange` is `false`. Callers should also
/// configure the matching HTTP version (for example `.http1_only()`) on the
/// returned `reqwest::ClientBuilder` so the default `post_quantum_key_exchange = true`
/// path advertises the same ALPN.
pub fn client_builder_with_mtls_override_for(
    settings: &TlsSettings,
    ca_pems: &[&[u8]],
    client_cert_pem: &[u8],
    client_key_pem: &[u8],
    alpn_protocols: Vec<Vec<u8>>,
) -> Result<reqwest::ClientBuilder, String> {
    let mut b = crate::upstream_http::base_client_builder();
    let client_id = ClientIdentityPem {
        key: client_key_pem.to_vec(),
        cert: client_cert_pem.to_vec(),
    };

    // Validate every caller CA bundle strictly for usable X.509 certificates
    // on BOTH PQC-enabled and classical paths so empty/corrupt entries fail
    // closed symmetrically.
    let mut combined_ca = Vec::new();
    for pem in ca_pems {
        let certs = rustls_pemfile::certs(&mut &**pem)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("parse CA certificate: {e}"))?;
        if certs.is_empty() {
            return Err("parse CA certificate: PEM contains no certificate".into());
        }
        let mut probe = rustls::RootCertStore::empty();
        let (added, ignored) = probe.add_parsable_certificates(certs);
        if added == 0 || ignored > 0 {
            return Err("parse CA certificate: PEM contains an unusable certificate".into());
        }
        if !combined_ca.is_empty() && !combined_ca.ends_with(b"\n") {
            combined_ca.push(b'\n');
        }
        combined_ca.extend_from_slice(pem);
    }

    if !settings.uses_library_handshake() {
        let override_settings = TlsSettings {
            extra_ca_pem: settings.extra_ca_pem.clone(),
            client_identity: Some(Arc::new(client_id)),
            // Managed DP->CP clients always verify the server certificate.
            verify: true,
            post_quantum_key_exchange: settings.post_quantum_key_exchange,
            policy: settings.policy.clone(),
        };
        let extra_ca = (!combined_ca.is_empty()).then_some(combined_ca.as_slice());
        let rustls_cfg = build_rustls_client_config_for(
            &override_settings,
            extra_ca,
            true,
            settings.post_quantum_key_exchange,
            true,
            alpn_protocols,
        )?;
        return Ok(b.use_preconfigured_tls(rustls_cfg));
    }

    // Preserve reqwest's native rustls builder path when PQC is enabled.
    if std::ptr::eq(settings, &crate::upstream_http::config().tls) {
        for root in &reqwest_material().roots {
            b = b.add_root_certificate(root.clone());
        }
    } else if let Some(pem) = &settings.extra_ca_pem {
        let roots = reqwest::Certificate::from_pem_bundle(pem)
            .map_err(|e| format!("upstream.tls.ca_file: {}", error_with_causes(&e)))?;
        for root in roots {
            b = b.add_root_certificate(root);
        }
    }
    for pem in ca_pems {
        let roots = reqwest::Certificate::from_pem_bundle(pem)
            .map_err(|e| format!("parse CA certificate: {}", error_with_causes(&e)))?;
        if roots.is_empty() {
            return Err("parse CA certificate: PEM contains no certificate".into());
        }
        for root in roots {
            b = b.add_root_certificate(root);
        }
    }
    let identity = reqwest::Identity::from_pem(&client_id.joined()).map_err(|e| {
        format!(
            "build mTLS Identity from client cert + key: {}",
            error_with_causes(&e)
        )
    })?;
    b = b.identity(identity);
    // Managed DP->CP clients never honor `settings.verify == false`.
    Ok(b.use_rustls_tls())
}

// ─── crypto providers & raw rustls ───────────────────────────────────

/// Parse PEM-encoded certificates and confirm at least one is a usable X.509
/// trust anchor (optionally rejecting bundles with any unusable entry).
fn parse_usable_ca_certs(
    pem: &[u8],
    label: &str,
    reject_any_ignored: bool,
) -> Result<Vec<rustls::pki_types::CertificateDer<'static>>, String> {
    let certs = rustls_pemfile::certs(&mut &*pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("{label}: {e}"))?;
    if certs.is_empty() {
        return Err(format!("{label} contains no certificate"));
    }
    let mut probe = rustls::RootCertStore::empty();
    let (added, ignored) = probe.add_parsable_certificates(certs.clone());
    if added == 0 || (reject_any_ignored && ignored > 0) {
        return Err(format!("{label} contains no usable certificate"));
    }
    if ignored > 0 {
        tracing::warn!(
            ignored,
            "{label}: some certificates were not usable as trust anchors"
        );
    }
    Ok(certs)
}

/// The library default `CryptoProvider` with no policy applied
/// (`aws-lc-rs`, which prioritizes hybrid post-quantum `X25519MLKEM768`
/// for TLS 1.3 key exchange).
pub fn default_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    TlsPolicy::default().provider_arc(true)
}

/// The library default `CryptoProvider` restricted to classical ECDHE
/// key-exchange groups (`X25519`, `secp256r1`, `secp384r1`, `secp521r1`),
/// excluding hybrid and pure post-quantum ML-KEM groups, with no policy
/// applied.
pub fn classical_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    TlsPolicy::default().provider_arc(false)
}

/// Build a `rustls::ClientConfig` with explicit key-exchange policy, trust
/// roots, optional per-ProviderKey CA bundle, optional mTLS client identity,
/// and ALPN protocols.
///
/// Shared across every outbound stack that constructs a `rustls::ClientConfig`
/// directly (workspace reqwest 0.12 when `post_quantum_key_exchange == false`,
/// `rmcp-reqwest` 0.13 in `aisix-mcp`, and the raw rustls dialer for Realtime
/// WebSockets).
pub fn build_rustls_client_config_for(
    tls: &TlsSettings,
    provider_key_ca_pem: Option<&[u8]>,
    effective_verify: bool,
    effective_post_quantum_key_exchange: bool,
    include_client_identity: bool,
    alpn_protocols: Vec<Vec<u8>>,
) -> Result<rustls::ClientConfig, String> {
    // Validate per-ProviderKey CA PEM upfront even when `effective_verify` is
    // false so a malformed `ca_cert` still fails closed rather than silently
    // succeeding.
    let pk_certs = match provider_key_ca_pem {
        Some(pem) => {
            let certs = rustls_pemfile::certs(&mut &*pem)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("provider_key.tls.ca_cert: {e}"))?;
            if certs.is_empty() {
                return Err("provider_key.tls.ca_cert contains no certificate".into());
            }
            Some(certs)
        }
        None => None,
    };

    // Validate global `upstream.tls.ca_file` unconditionally (regardless of
    // `effective_post_quantum_key_exchange` or `effective_verify`) so a file
    // with zero usable trust anchors fails closed at boot and runtime.
    let extra_ca_certs = match &tls.extra_ca_pem {
        Some(pem) => Some(parse_usable_ca_certs(pem, "upstream.tls.ca_file", false)?),
        None => None,
    };

    let provider = tls.policy.provider_arc(effective_post_quantum_key_exchange);
    let builder = rustls::ClientConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("failed to configure TLS protocol versions: {e}"))?;

    let wants_client_auth = if effective_verify {
        let mut roots = if let Some(certs) = extra_ca_certs {
            let mut roots = system_root_store().clone();
            let (added, _ignored) = roots.add_parsable_certificates(certs);
            if added == 0 {
                return Err("upstream.tls.ca_file contains no usable certificate".into());
            }
            roots
        } else {
            root_store(tls)
        };
        if let Some(certs) = pk_certs {
            let (added, _ignored) = roots.add_parsable_certificates(certs);
            if added == 0 {
                return Err("provider_key.tls.ca_cert contains no usable certificate".into());
            }
        }
        builder.with_root_certificates(roots)
    } else {
        if let Some(certs) = pk_certs {
            let mut probe = rustls::RootCertStore::empty();
            let (added, _ignored) = probe.add_parsable_certificates(certs);
            if added == 0 {
                return Err("provider_key.tls.ca_cert contains no usable certificate".into());
            }
        }
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(danger::AcceptAnyServerCert(provider)))
    };

    let mut config = if include_client_identity {
        if let Some(id) = &tls.client_identity {
            let certs = rustls_pemfile::certs(&mut id.cert.as_slice())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("upstream.tls.client_cert_file: {e}"))?;
            if certs.is_empty() {
                return Err("upstream.tls.client_cert_file contains no certificate".into());
            }
            let key = rustls_pemfile::private_key(&mut id.key.as_slice())
                .map_err(|e| format!("upstream.tls.client_key_file: {e}"))?
                .ok_or_else(|| {
                    "upstream.tls.client_key_file contains no private key".to_string()
                })?;
            wants_client_auth
                .with_client_auth_cert(certs, key)
                .map_err(|e| format!("upstream.tls client identity: {e}"))?
        } else {
            wants_client_auth.with_no_client_auth()
        }
    } else {
        wants_client_auth.with_no_client_auth()
    };

    config.alpn_protocols = alpn_protocols;
    crate::tls_policy::require_fips("upstream TLS client", config.fips())?;
    Ok(config)
}

/// A `rustls::ClientConfig` carrying the same trust decision the reqwest
/// clients get, for the outbound paths that speak rustls directly.
///
/// Built once: assembling the root store re-reads the system trust
/// store, which costs hundreds of milliseconds on some platforms.
pub fn rustls_client_config() -> Arc<rustls::ClientConfig> {
    static CONFIG: OnceLock<Arc<rustls::ClientConfig>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            Arc::new(build_rustls_client_config(
                &crate::upstream_http::config().tls,
            ))
        })
        .clone()
}

fn build_rustls_client_config(tls: &TlsSettings) -> rustls::ClientConfig {
    // The WebSocket upstream is HTTP/1.1; advertising anything else
    // would let a peer negotiate a protocol the transport can't speak.
    build_rustls_client_config_for(
        tls,
        None,
        tls.verify,
        tls.post_quantum_key_exchange,
        true,
        vec![b"http/1.1".to_vec()],
    )
    .expect("the crypto provider and validated upstream.tls material build a rustls ClientConfig")
}

/// Cached platform + Mozilla root store, loaded once per process so building
/// per-ProviderKey or preconfigured classical `rustls::ClientConfig` instances
/// does not re-scan the OS certificate store on every call.
fn system_root_store() -> &'static rustls::RootCertStore {
    static SYSTEM_ROOTS: OnceLock<rustls::RootCertStore> = OnceLock::new();
    SYSTEM_ROOTS.get_or_init(|| {
        let mut roots = rustls::RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let native = rustls_native_certs::load_native_certs();
        if !native.errors.is_empty() {
            tracing::warn!(errors = ?native.errors, "some native root certificates failed to load");
        }
        let (_added, _ignored) = roots.add_parsable_certificates(native.certs);
        roots
    })
}

/// Built-in roots (platform store + the compiled-in Mozilla set, which
/// is what reqwest trusts) plus whatever `ca_file` added.
fn root_store(tls: &TlsSettings) -> rustls::RootCertStore {
    let mut roots = system_root_store().clone();
    if let Some(pem) = &tls.extra_ca_pem {
        // Validated in `TlsSettings::load`, so a parse failure here is
        // not reachable from a booted process.
        match rustls_pemfile::certs(&mut pem.as_slice()).collect::<Result<Vec<_>, _>>() {
            Ok(certs) => {
                let (_added, ignored) = roots.add_parsable_certificates(certs);
                if ignored > 0 {
                    tracing::warn!(
                        ignored,
                        "upstream.tls.ca_file: some certificates were not usable as trust anchors"
                    );
                }
            }
            Err(e) => tracing::error!(error = %e, "upstream.tls.ca_file: parse failed"),
        }
    }
    roots
}

// ─── AWS SDK (Bedrock) ───────────────────────────────────────────────

/// The smithy connector builder [`aws_http_client`] starts from,
/// carrying `upstream.pool_idle_timeout` and the given proxy setting.
///
/// Split out because `build_https` returns an opaque `SharedHttpClient`:
/// this builder is the last point at which a test can observe the values.
/// Without the idle setting the SDK keeps hyper's own 90s idle lifetime —
/// longer than a typical hop's idle timeout, which is exactly the stale
/// pooled connection `upstream.pool_idle_timeout` exists to prevent.
///
/// `pool_max_idle_per_host` and the three `tcp_keepalive_*` settings have
/// no entry point on the smithy builder, so they still stop at the reqwest
/// clients — the same shape as the two `upstream.tls` knobs
/// [`warn_unsupported_for_aws`] calls out, and worth knowing before
/// assuming the whole block reaches here.
#[cfg(feature = "aws")]
fn aws_pooled_builder(
    proxy: aws_smithy_http_client::proxy::ProxyConfig,
) -> aws_smithy_http_client::ConnectorBuilder {
    aws_smithy_http_client::Connector::builder()
        .pool_idle_timeout(crate::upstream_http::config().pool_idle_timeout)
        .proxy_config(proxy)
}

/// The fixed addresses of the AWS default credential chain's endpoints —
/// EC2 instance metadata (IPv4 and IPv6), ECS task credentials, and EKS
/// Pod Identity (IPv4 and IPv6). The chain always reaches them directly,
/// whatever the proxy environment says — see
/// [`aws_credential_chain_http_client`].
#[cfg(feature = "aws")]
pub const AWS_CREDENTIAL_ENDPOINT_HOSTS: [&str; 5] = [
    "169.254.169.254",
    "[fd00:ec2::254]",
    "169.254.170.2",
    "169.254.170.23",
    "[fd00:ec2::23]",
];

#[cfg(feature = "aws")]
struct AwsClients {
    proxied: aws_smithy_runtime_api::client::http::SharedHttpClient,
    chain: aws_smithy_runtime_api::client::http::SharedHttpClient,
    direct: aws_smithy_runtime_api::client::http::SharedHttpClient,
}

#[cfg(feature = "aws")]
fn aws_clients() -> &'static AwsClients {
    static CLIENTS: OnceLock<AwsClients> = OnceLock::new();
    CLIENTS.get_or_init(build_aws_clients)
}

/// The HTTP client every Bedrock SDK client is built on, carrying the
/// deployment's extra trust roots, `upstream.pool_idle_timeout`, and the
/// proxy environment.
///
/// Built once and shared: the AWS SDK otherwise constructs a connector
/// per client, and each construction re-reads the platform trust store.
///
/// The proxy is `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` / `NO_PROXY`,
/// read through the same matcher reqwest uses for every other upstream
/// client, so a host is proxied or not the same way on both stacks. The
/// Bedrock runtime, the Bedrock guardrail and every STS call go through
/// the proxy like any other upstream; only the default credential chain's
/// own endpoints do not — see [`aws_credential_chain_http_client`].
///
/// Two of the four `upstream.tls` knobs stop here, because the SDK's
/// HTTP stack exposes trust roots and nothing else on its stable
/// surface: a client certificate cannot be presented, and verification
/// cannot be switched off. Both are announced by
/// [`warn_unsupported_for_aws`] rather than silently ignored. The
/// private-CA case this feature exists for — a Bedrock-compatible
/// endpoint behind an enterprise CA, or an intercepting corporate proxy
/// — is fully served by `ca_file`.
#[cfg(feature = "aws")]
pub fn aws_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aws_clients().proxied.clone()
}

/// The client for the AWS default credential chain: [`aws_http_client`]
/// (same pool), except that a request for one of
/// [`AWS_CREDENTIAL_ENDPOINT_HOSTS`], for a loopback host (a local
/// credential agent), or for the host of
/// `AWS_CONTAINER_CREDENTIALS_FULL_URI` is sent by a never-proxied client.
/// Those endpoints are only reachable from the host itself, so an egress
/// proxy can never serve them, and they were always reached directly
/// before the AWS client honoured the proxy environment. The chain's STS
/// calls (web identity, SSO, a profile role) name none of them and stay
/// on the proxy.
#[cfg(feature = "aws")]
pub fn aws_credential_chain_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient
{
    aws_clients().chain.clone()
}

/// The never-proxied client, with the same trust roots: what the default
/// credential chain's instance-metadata client is built on, so a custom
/// IMDS endpoint is direct however aws-config resolves it.
#[cfg(feature = "aws")]
pub fn aws_credential_endpoint_http_client(
) -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aws_clients().direct.clone()
}

/// The same client, built fresh and therefore carrying its own
/// connection pool. Test harnesses only — a production call site wants
/// [`aws_http_client`], and the outbound-TLS scan in `upstream_http`
/// fails any file that builds an SDK client without naming it.
///
/// Sharing one pool is right for the gateway, which runs a single
/// tokio runtime for the life of the process. It is wrong for a test
/// binary, where every `#[tokio::test]` builds and drops a runtime of
/// its own: a connection pooled under one test's runtime outlives that
/// runtime, and reaching it again once the OS has recycled the mock
/// server's ephemeral port fails the request with hyper's
/// "runtime dropped the dispatch task" instead of reaching the server.
#[cfg(feature = "aws")]
pub fn build_aws_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    build_aws_clients().proxied
}

/// The AWS SDK connector's crypto library: the FIPS module in the FIPS
/// build.
#[cfg(all(feature = "aws", not(feature = "fips")))]
pub(crate) const AWS_CRYPTO_MODE: aws_smithy_http_client::tls::rustls_provider::CryptoMode =
    aws_smithy_http_client::tls::rustls_provider::CryptoMode::AwsLc;
#[cfg(all(feature = "aws", feature = "fips"))]
pub(crate) const AWS_CRYPTO_MODE: aws_smithy_http_client::tls::rustls_provider::CryptoMode =
    aws_smithy_http_client::tls::rustls_provider::CryptoMode::AwsLcFips;

#[cfg(feature = "aws")]
fn build_aws_clients() -> AwsClients {
    use aws_smithy_http_client::proxy::ProxyConfig;
    use aws_smithy_http_client::tls;
    let tls_cfg = &crate::upstream_http::config().tls;
    warn_unsupported_for_aws(tls_cfg);

    let mut trust_store = tls::TrustStore::default();
    if let Some(pem) = &tls_cfg.extra_ca_pem {
        trust_store = trust_store.with_pem_certificate(pem.as_slice());
    }
    let context = tls::TlsContext::builder()
        .with_trust_store(trust_store)
        .build()
        .expect("TLS context from a bundle validated at boot");

    if !tls_cfg.policy.is_default() {
        // The SDK's own connector builds its rustls configuration from the
        // library default provider and takes no other, so a handshake
        // policy needs a client of ours.
        return aws_clients_with(|proxied| {
            aws_smithy_runtime_api::client::http::SharedHttpClient::new(
                aws_reqwest::PolicyHttpClient::new(proxied),
            )
        });
    }

    // The connector-level builder, because the client-level one has no
    // proxy setting. Built per connector-settings key and cached by the
    // returned client, as `Builder::build_https` would.
    let client = |proxy: ProxyConfig| {
        let context = context.clone();
        aws_smithy_http_client::Builder::new().build_with_connector_fn(
            move |settings, components| {
                let mut builder = aws_pooled_builder(proxy.clone());
                builder.set_connector_settings(settings.cloned());
                if let Some(components) = components {
                    builder.set_sleep_impl(components.sleep_impl());
                }
                builder
                    .tls_provider(tls::Provider::rustls(AWS_CRYPTO_MODE))
                    .tls_context(context.clone())
                    .build()
            },
        )
    };
    aws_clients_with(|proxied| {
        client(if proxied {
            ProxyConfig::from_env()
        } else {
            ProxyConfig::disabled()
        })
    })
}

/// The three AWS clients, from a builder taking whether the client follows
/// the proxy environment.
#[cfg(feature = "aws")]
fn aws_clients_with(
    client: impl Fn(bool) -> aws_smithy_runtime_api::client::http::SharedHttpClient,
) -> AwsClients {
    let proxied = client(true);
    // A second client because the smithy proxy setting cannot add hosts
    // to the environment's `NO_PROXY`.
    let direct = client(false);
    let mut hosts: Vec<String> = AWS_CREDENTIAL_ENDPOINT_HOSTS
        .iter()
        .map(|h| h.to_string())
        .collect();
    // The container-credentials provider reads the same variable; an
    // `https` URI there may name any host.
    if let Some(host) = std::env::var("AWS_CONTAINER_CREDENTIALS_FULL_URI")
        .ok()
        .and_then(|uri| container_credentials_host(&uri))
    {
        hosts.push(host);
    }
    AwsClients {
        chain: aws_smithy_runtime_api::client::http::SharedHttpClient::new(
            aws_split::DirectForHosts {
                proxied: proxied.clone(),
                direct: direct.clone(),
                hosts: hosts.into(),
            },
        ),
        proxied,
        direct,
    }
}

/// The host a container-credentials URI names, spelled as a request URI
/// reports it.
#[cfg(feature = "aws")]
fn container_credentials_host(uri: &str) -> Option<String> {
    uri.parse::<http::Uri>()
        .ok()
        .and_then(|uri| uri.host().map(str::to_owned))
}

#[cfg(feature = "aws")]
mod aws_split {
    use std::sync::Arc;

    use aws_smithy_runtime_api::box_error::BoxError;
    use aws_smithy_runtime_api::client::http::{
        HttpClient, HttpConnector, HttpConnectorFuture, HttpConnectorSettings, SharedHttpClient,
        SharedHttpConnector,
    };
    use aws_smithy_runtime_api::client::orchestrator::HttpRequest;
    use aws_smithy_runtime_api::client::runtime_components::{
        RuntimeComponents, RuntimeComponentsBuilder,
    };
    use aws_smithy_types::config_bag::ConfigBag;

    /// Sends a request for one of `hosts` through `direct`, and every
    /// other request through `proxied`. Each inner client keeps its own
    /// per-settings connector cache, so pooling is unchanged.
    #[derive(Debug)]
    pub(super) struct DirectForHosts {
        pub(super) proxied: SharedHttpClient,
        pub(super) direct: SharedHttpClient,
        pub(super) hosts: Arc<[String]>,
    }

    impl HttpClient for DirectForHosts {
        fn http_connector(
            &self,
            settings: &HttpConnectorSettings,
            components: &RuntimeComponents,
        ) -> SharedHttpConnector {
            SharedHttpConnector::new(Split {
                proxied: self.proxied.http_connector(settings, components),
                direct: self.direct.http_connector(settings, components),
                hosts: self.hosts.clone(),
            })
        }

        fn validate_base_client_config(
            &self,
            runtime_components: &RuntimeComponentsBuilder,
            cfg: &ConfigBag,
        ) -> Result<(), BoxError> {
            self.proxied
                .validate_base_client_config(runtime_components, cfg)?;
            self.direct
                .validate_base_client_config(runtime_components, cfg)
        }

        fn validate_final_config(
            &self,
            runtime_components: &RuntimeComponents,
            cfg: &ConfigBag,
        ) -> Result<(), BoxError> {
            self.proxied
                .validate_final_config(runtime_components, cfg)?;
            self.direct.validate_final_config(runtime_components, cfg)
        }

        fn connector_metadata(
            &self,
        ) -> Option<aws_smithy_runtime_api::client::connector_metadata::ConnectorMetadata> {
            self.proxied.connector_metadata()
        }
    }

    /// Whether a request for `host` (as a URI spells it: an IPv6 address
    /// in brackets) bypasses the proxy: one of `hosts`, or loopback.
    pub(super) fn goes_direct(host: &str, hosts: &[String]) -> bool {
        if host.eq_ignore_ascii_case("localhost")
            || hosts.iter().any(|h| h.eq_ignore_ascii_case(host))
        {
            return true;
        }
        let bare = host
            .strip_prefix('[')
            .and_then(|h| h.strip_suffix(']'))
            .unwrap_or(host);
        bare.parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
    }

    #[derive(Debug)]
    struct Split {
        proxied: SharedHttpConnector,
        direct: SharedHttpConnector,
        hosts: Arc<[String]>,
    }

    impl HttpConnector for Split {
        fn call(&self, request: HttpRequest) -> HttpConnectorFuture {
            let direct = request
                .uri()
                .parse::<http::Uri>()
                .ok()
                .is_some_and(|u| u.host().is_some_and(|host| goes_direct(host, &self.hosts)));
            if direct {
                self.direct.call(request)
            } else {
                self.proxied.call(request)
            }
        }
    }
}

/// The AWS SDK's HTTP client when `upstream.tls` sets a handshake policy:
/// the SDK's requests sent through a reqwest client whose rustls
/// configuration carries that policy.
///
/// Everything else stays as the SDK's own client has it: the trust roots
/// (`upstream.tls.ca_file` on top of the built-in ones), the proxy
/// environment, the pool idle timeout, and the per-operation connect and
/// read timeouts; the certificate is always verified and no client
/// certificate is presented, as [`warn_unsupported_for_aws`] says. HTTP/1.1
/// only, which every SDK operation the gateway calls supports.
#[cfg(feature = "aws")]
mod aws_reqwest {
    use std::collections::HashMap;
    use std::sync::{Mutex, PoisonError};
    use std::time::Duration;

    use aws_smithy_runtime_api::client::http::{
        HttpClient, HttpConnector, HttpConnectorFuture, HttpConnectorSettings, SharedHttpConnector,
    };
    use aws_smithy_runtime_api::client::orchestrator::{HttpRequest, HttpResponse};
    use aws_smithy_runtime_api::client::result::ConnectorError;
    use aws_smithy_runtime_api::client::runtime_components::RuntimeComponents;
    use aws_smithy_types::body::SdkBody;

    type TimeoutKey = (Option<Duration>, Option<Duration>);

    #[derive(Debug)]
    pub(super) struct PolicyHttpClient {
        proxied: bool,
        clients: Mutex<HashMap<TimeoutKey, reqwest::Client>>,
    }

    impl PolicyHttpClient {
        pub(super) fn new(proxied: bool) -> Self {
            Self {
                proxied,
                clients: Mutex::default(),
            }
        }

        fn client(&self, key: TimeoutKey) -> reqwest::Client {
            let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
            clients
                .entry(key)
                .or_insert_with(|| build(self.proxied, key))
                .clone()
        }
    }

    fn build(proxied: bool, (connect, read): TimeoutKey) -> reqwest::Client {
        let tls = &crate::upstream_http::config().tls;
        let rustls_cfg = super::build_rustls_client_config_for(
            tls,
            None,
            true,
            true,
            false,
            vec![b"http/1.1".to_vec()],
        )
        .expect("validated upstream.tls builds the AWS SDK's TLS configuration");
        // The SDK reads the encoded body and its headers itself, and never
        // follows a redirect.
        let mut b = crate::upstream_http::base_client_builder()
            .no_gzip()
            .redirect(reqwest::redirect::Policy::none())
            .http1_only()
            .use_preconfigured_tls(rustls_cfg);
        if !proxied {
            b = b.no_proxy();
        }
        if let Some(d) = connect {
            b = b.connect_timeout(d);
        }
        if let Some(d) = read {
            b = b.read_timeout(d);
        }
        b.build()
            .expect("validated upstream.tls builds the AWS SDK's HTTP client")
    }

    impl HttpClient for PolicyHttpClient {
        fn http_connector(
            &self,
            settings: &HttpConnectorSettings,
            _components: &RuntimeComponents,
        ) -> SharedHttpConnector {
            SharedHttpConnector::new(Connector(
                self.client((settings.connect_timeout(), settings.read_timeout())),
            ))
        }
    }

    #[derive(Debug)]
    struct Connector(reqwest::Client);

    impl HttpConnector for Connector {
        fn call(&self, request: HttpRequest) -> HttpConnectorFuture {
            let client = self.0.clone();
            HttpConnectorFuture::new(async move {
                let request = request
                    .try_into_http1x()
                    .map_err(|e| ConnectorError::user(e.into()))?;
                let (parts, body) = request.into_parts();
                let request = reqwest::Request::try_from(http::Request::from_parts(
                    parts,
                    reqwest::Body::wrap(body),
                ))
                .map_err(|e| ConnectorError::user(e.into()))?;
                let response = client.execute(request).await.map_err(connector_error)?;
                let (parts, body) = http::Response::<reqwest::Body>::from(response).into_parts();
                HttpResponse::try_from(http::Response::from_parts(
                    parts,
                    SdkBody::from_body_1_x(body),
                ))
                .map_err(|e| ConnectorError::other(e.into(), None))
            })
        }
    }

    fn connector_error(e: reqwest::Error) -> ConnectorError {
        if e.is_timeout() {
            ConnectorError::timeout(e.into())
        } else if e.is_connect() || e.is_request() || e.is_body() {
            ConnectorError::io(e.into())
        } else {
            ConnectorError::other(e.into(), None)
        }
    }
}

/// Say out loud which `upstream.tls` knobs the AWS SDK stack cannot
/// honour. An operator who set one and then sees a Bedrock TLS failure
/// should read the reason in the log rather than conclude the setting is
/// broken.
#[cfg(feature = "aws")]
fn warn_unsupported_for_aws(tls: &TlsSettings) {
    if !tls.verify {
        tracing::warn!(
            "upstream.tls.verify=false does not apply to Bedrock: the AWS SDK's HTTP stack \
             has no way to disable certificate verification, so Bedrock certificates are \
             still checked. Use upstream.tls.ca_file to trust the endpoint's issuer."
        );
    }
    if tls.client_identity.is_some() {
        tracing::warn!(
            "upstream.tls client certificate does not apply to Bedrock: the AWS SDK's HTTP \
             stack has no way to present one, so Bedrock connections are not mutually \
             authenticated."
        );
    }
    if !tls.post_quantum_key_exchange {
        tracing::warn!(
            "upstream.tls.post_quantum_key_exchange=false does not apply to Bedrock: AWS SDK \
             connections (Bedrock, STS, the credential chain) keep the default key-exchange \
             groups, hybrid post-quantum included."
        );
    }
}

mod danger {
    use std::sync::Arc;

    use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
    use rustls::crypto::{verify_tls12_signature, verify_tls13_signature, CryptoProvider};
    use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
    use rustls::{DigitallySignedStruct, Error, SignatureScheme};

    /// Accepts every server certificate. Installed only when the
    /// operator set `upstream.tls.verify: false`.
    ///
    /// Signature *validation* is still delegated to the crypto provider:
    /// the handshake must still be internally consistent, we just stop
    /// asking who signed the certificate. That keeps the failure mode to
    /// "we cannot tell who the peer is" rather than "the transport is
    /// arbitrary".
    #[derive(Debug)]
    pub struct AcceptAnyServerCert(pub Arc<CryptoProvider>);

    impl ServerCertVerifier for AcceptAnyServerCert {
        fn verify_server_cert(
            &self,
            _end_entity: &CertificateDer<'_>,
            _intermediates: &[CertificateDer<'_>],
            _server_name: &ServerName<'_>,
            _ocsp: &[u8],
            _now: UnixTime,
        ) -> Result<ServerCertVerified, Error> {
            Ok(ServerCertVerified::assertion())
        }

        fn verify_tls12_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, Error> {
            verify_tls12_signature(
                message,
                cert,
                dss,
                &self.0.signature_verification_algorithms,
            )
        }

        fn verify_tls13_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, Error> {
            verify_tls13_signature(
                message,
                cert,
                dss,
                &self.0.signature_verification_algorithms,
            )
        }

        fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
            self.0.signature_verification_algorithms.supported_schemes()
        }
    }

    /// Accepts only the certificate whose DER encoding has this SHA-1
    /// digest, for [`super::thumbprint_pinned_client_builder`].
    #[derive(Debug)]
    pub struct PinnedThumbprint {
        pub sha1: [u8; 20],
        pub provider: Arc<CryptoProvider>,
    }

    impl ServerCertVerifier for PinnedThumbprint {
        fn verify_server_cert(
            &self,
            end_entity: &CertificateDer<'_>,
            _intermediates: &[CertificateDer<'_>],
            _server_name: &ServerName<'_>,
            _ocsp: &[u8],
            _now: UnixTime,
        ) -> Result<ServerCertVerified, Error> {
            let digest = aws_lc_rs::digest::digest(
                &aws_lc_rs::digest::SHA1_FOR_LEGACY_USE_ONLY,
                end_entity.as_ref(),
            );
            if digest.as_ref() == self.sha1 {
                Ok(ServerCertVerified::assertion())
            } else {
                Err(Error::InvalidCertificate(
                    rustls::CertificateError::ApplicationVerificationFailure,
                ))
            }
        }

        fn verify_tls12_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, Error> {
            verify_tls12_signature(
                message,
                cert,
                dss,
                &self.provider.signature_verification_algorithms,
            )
        }

        fn verify_tls13_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, Error> {
            verify_tls13_signature(
                message,
                cert,
                dss,
                &self.provider.signature_verification_algorithms,
            )
        }

        fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
            self.provider
                .signature_verification_algorithms
                .supported_schemes()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::models::provider_key::ProviderKeyTls;

    /// Serves one fixed HTTP/1.1 answer over TLS with a self-signed
    /// certificate for a name the client never asks for; returns the port
    /// and the certificate's DER.
    async fn self_signed_https_server() -> (u16, Vec<u8>) {
        let cert = rcgen::generate_simple_self_signed(vec!["sf-node".to_string()]).unwrap();
        let der = cert.cert.der().to_vec();
        let config = rustls::ServerConfig::builder_with_provider(Arc::new(
            crate::tls_policy::base_provider(),
        ))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.cert.der().clone()],
            rustls::pki_types::PrivateKeyDer::Pkcs8(cert.key_pair.serialize_der().into()),
        )
        .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            while let Ok((sock, _)) = listener.accept().await {
                let acceptor = acceptor.clone();
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(sock).await else {
                        return;
                    };
                    let mut buf = [0u8; 4096];
                    let _ = tls.read(&mut buf).await;
                    let _ = tls
                        .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 6\r\nconnection: close\r\n\r\npinned")
                        .await;
                    let _ = tls.shutdown().await;
                });
            }
        });
        (port, der)
    }

    #[tokio::test]
    async fn a_thumbprint_pinned_client_accepts_only_the_pinned_certificate() {
        let (port, der) = self_signed_https_server().await;
        let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA1_FOR_LEGACY_USE_ONLY, &der);
        let pinned: [u8; 20] = digest.as_ref().try_into().unwrap();
        let url = format!("https://127.0.0.1:{port}/token");

        let body = thumbprint_pinned_client_builder(pinned)
            .unwrap()
            .build()
            .unwrap()
            .get(&url)
            .send()
            .await
            .expect("the pinned certificate is accepted whatever its name and issuer")
            .text()
            .await
            .unwrap();
        assert_eq!(body, "pinned");

        let mut other = pinned;
        other[19] ^= 1;
        let err = thumbprint_pinned_client_builder(other)
            .unwrap()
            .build()
            .unwrap()
            .get(&url)
            .send()
            .await
            .expect_err("a certificate with another thumbprint is refused");
        let message = crate::upstream_http::transport_error_message(&err);
        assert!(message.to_lowercase().contains("certificate"), "{message}");
    }

    fn ca_pem() -> Vec<u8> {
        let mut params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        params.self_signed(&kp).unwrap().pem().into_bytes()
    }

    /// The AWS SDK stack does not go through
    /// `upstream_http::client_builder`, so nothing else makes it honour
    /// `upstream.pool_idle_timeout`. Left unset it keeps hyper's 90s idle
    /// lifetime — the value `upstream_http`'s own default guard rejects,
    /// because it outlives a typical hop's idle timeout and the pool then
    /// hands out connections the far end has already closed.
    #[cfg(feature = "aws")]
    #[test]
    fn the_aws_builder_carries_the_configured_pool_idle_timeout() {
        let configured = crate::upstream_http::config().pool_idle_timeout;
        assert!(configured.is_some(), "the default must set a timeout");
        // `Builder`'s fields are private; its derived `Debug` is the only
        // way to read back what was applied. `None` there means the
        // setting never reached the builder.
        let applied = format!(
            "{:?}",
            aws_pooled_builder(aws_smithy_http_client::proxy::ProxyConfig::from_env())
        );
        assert!(
            applied.contains(&format!("pool_idle_timeout: Some({:?})", configured)),
            "the configured pool idle timeout did not reach the AWS builder: {applied}"
        );
        // …and the shared client must be built from that builder, not
        // from a bare `Builder::new()` alongside it. Scoped to the
        // function body: this test's own text mentions the helper too.
        let src = include_str!("upstream_tls.rs");
        let body = src
            .split_once("fn build_aws_clients(")
            .expect("build_aws_http_client is defined in this file")
            .1
            .split_once("\n}\n")
            .expect("its body ends at a top-level brace")
            .0;
        assert!(
            body.contains("aws_pooled_builder("),
            "build_aws_http_client must build on `aws_pooled_builder`: {body}"
        );
    }

    /// The credential endpoints the AWS client never proxies: EC2
    /// instance metadata over IPv4 and IPv6, ECS task credentials, and
    /// EKS Pod Identity over IPv4 and IPv6 — and nothing else, since every
    /// other AWS call must follow the proxy environment.
    #[cfg(feature = "aws")]
    #[test]
    fn the_aws_client_bypasses_exactly_the_credential_endpoints() {
        assert_eq!(
            AWS_CREDENTIAL_ENDPOINT_HOSTS,
            [
                "169.254.169.254",
                "[fd00:ec2::254]",
                "169.254.170.2",
                "169.254.170.23",
                "[fd00:ec2::23]",
            ]
        );
        let hosts: Vec<String> = AWS_CREDENTIAL_ENDPOINT_HOSTS
            .iter()
            .map(|h| h.to_string())
            .collect();
        let direct = |uri: &str| {
            let parsed: http::Uri = uri.parse().unwrap();
            aws_split::goes_direct(parsed.host().unwrap(), &hosts)
        };
        for host in AWS_CREDENTIAL_ENDPOINT_HOSTS {
            assert!(direct(&format!("http://{host}/latest/api/token")), "{host}");
        }
        // A loopback credential agent, however it is spelled.
        for uri in [
            "http://127.0.0.1:51679/creds",
            "http://127.12.0.3/creds",
            "http://[::1]:8080/creds",
            "http://LocalHost/creds",
        ] {
            assert!(direct(uri), "{uri}");
        }
        // The host of a container-credentials URI, which over https may be
        // any host, joins the list as the request will spell it.
        assert_eq!(
            container_credentials_host("https://creds.example.internal:8443/v1/creds").as_deref(),
            Some("creds.example.internal")
        );
        assert_eq!(
            container_credentials_host("http://[fd00:ec2::23]/v1/credentials").as_deref(),
            Some("[fd00:ec2::23]")
        );
        // Everything else follows the proxy environment.
        for uri in [
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/x/converse",
            "https://sts.amazonaws.com/",
            "http://169.254.170.3/",
            "http://[fd00:ec2::2]/",
            "http://10.0.0.1/",
        ] {
            assert!(!direct(uri), "{uri}");
        }
    }

    #[test]
    fn default_settings_leave_every_client_untouched() {
        let settings = TlsSettings::load("upstream.tls", &OutboundTlsConfig::default()).unwrap();
        assert!(settings.is_default());
        assert!(settings.verify);
    }

    #[test]
    fn ca_file_is_read_and_validated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ca.pem");
        std::fs::write(&path, ca_pem()).unwrap();

        let settings = TlsSettings::load(
            "upstream.tls",
            &OutboundTlsConfig {
                ca_file: Some(path.to_string_lossy().into_owned()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(settings.extra_ca_pem.is_some());
        assert!(!settings.is_default());
    }

    /// A readable-but-not-a-certificate file is the shape a mis-keyed
    /// ConfigMap mount leaves behind. It must fail the boot rather than
    /// look like a configured CA that silently trusts nothing extra.
    #[test]
    fn ca_file_that_holds_no_certificate_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ca.pem");
        std::fs::write(&path, b"not a certificate\n").unwrap();

        let err = TlsSettings::load(
            "upstream.tls",
            &OutboundTlsConfig {
                ca_file: Some(path.to_string_lossy().into_owned()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("no CERTIFICATE block"), "{err}");
    }

    #[test]
    fn missing_ca_file_names_the_path() {
        let err = TlsSettings::load(
            "upstream.tls",
            &OutboundTlsConfig {
                ca_file: Some("/nonexistent/private-ca.pem".into()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("/nonexistent/private-ca.pem"), "{err}");
    }

    /// PEM emitted by a deploy script often lacks the trailing newline;
    /// concatenating naively would fuse the key's END line onto the
    /// cert's BEGIN line and make the identity unparseable.
    #[test]
    fn identity_pem_separates_blocks_without_a_trailing_newline() {
        let identity = ClientIdentityPem {
            key: b"-----END PRIVATE KEY-----".to_vec(),
            cert: b"-----BEGIN CERTIFICATE-----".to_vec(),
        };
        assert_eq!(
            String::from_utf8(identity.joined()).unwrap(),
            "-----END PRIVATE KEY-----\n-----BEGIN CERTIFICATE-----"
        );
    }

    #[test]
    fn reqwest_material_parses_a_real_ca_bundle() {
        let settings = TlsSettings {
            extra_ca_pem: Some(Arc::new(ca_pem())),
            ..Default::default()
        };
        let roots =
            reqwest::Certificate::from_pem_bundle(settings.extra_ca_pem.as_ref().unwrap()).unwrap();
        assert_eq!(roots.len(), 1);
    }

    /// Two certificates in one file is the ordinary shape of an
    /// enterprise bundle (root + intermediate); loading only the first
    /// would leave a chain unverifiable.
    #[test]
    fn a_multi_certificate_bundle_loads_every_entry() {
        let mut bundle = ca_pem();
        bundle.extend_from_slice(&ca_pem());
        let roots = reqwest::Certificate::from_pem_bundle(&bundle).unwrap();
        assert_eq!(roots.len(), 2);
    }

    /// More than one crypto provider is compiled in (redis-rs's rustls
    /// feature adds ring next to the aws-lc-rs everything else uses), so
    /// `ClientConfig::builder()` cannot pick one and panics. These two
    /// deliberately do NOT install a default first: the module has to
    /// stand on its own, or the Realtime WebSocket path panics whenever
    /// it is reached before `main` gets to `install_default`.
    #[test]
    fn verify_false_builds_a_config_that_accepts_any_certificate() {
        let cfg = build_rustls_client_config(&TlsSettings {
            verify: false,
            ..Default::default()
        });
        assert_eq!(cfg.alpn_protocols, vec![b"http/1.1".to_vec()]);
    }

    #[test]
    fn verify_true_builds_a_config_over_the_built_in_roots() {
        let cfg = build_rustls_client_config(&TlsSettings::default());
        assert_eq!(cfg.alpn_protocols, vec![b"http/1.1".to_vec()]);
    }

    fn shared_client() -> reqwest::Client {
        reqwest::Client::builder()
            .user_agent("aisix-test-shared")
            .build()
            .unwrap()
    }

    /// `reqwest::Client` exposes no identity, so "did this get its own
    /// client (and therefore its own connection pool)?" is asserted
    /// through the cache: an entry exists exactly when a dedicated client
    /// was built.
    fn cached(conn: &UpstreamConnection) -> bool {
        PK_CLIENTS
            .get()
            .is_some_and(|cache| cache.contains_key(conn))
    }

    fn raw_cached(conn: &UpstreamConnection) -> bool {
        RAW_PK_CLIENTS
            .get()
            .is_some_and(|cache| cache.contains_key(conn))
    }

    /// `min_version` alone with `post_quantum_key_exchange: false`: the
    /// classical groups over TLS 1.3 only, and a Provider Key can still
    /// turn post-quantum back on, since no groups are pinned.
    #[test]
    fn min_version_alone_keeps_the_post_quantum_toggle_and_its_key_override() {
        let tls = TlsSettings {
            post_quantum_key_exchange: false,
            policy: crate::tls_policy::TlsPolicy::parse(
                "upstream.tls",
                Some(aisix_core::TlsMinVersion::Tls13),
                None,
                false,
            )
            .unwrap(),
            ..TlsSettings::default()
        };
        assert!(!tls.uses_library_handshake());
        let provider_of = |pq: bool| {
            build_rustls_client_config_for(&tls, None, true, pq, false, Vec::new())
                .unwrap()
                .crypto_provider()
                .clone()
        };
        let groups = |p: &rustls::crypto::CryptoProvider| -> Vec<rustls::NamedGroup> {
            p.kx_groups.iter().map(|g| g.name()).collect()
        };

        let classical = provider_of(tls.effective_post_quantum(None));
        assert!(
            !groups(&classical).contains(&rustls::NamedGroup::X25519MLKEM768),
            "{:?}",
            groups(&classical)
        );
        assert!(classical
            .cipher_suites
            .iter()
            .all(|s| s.version() == &rustls::version::TLS13));

        let key = tls_conn(ProviderKeyTls {
            ca_cert: None,
            verify: true,
            post_quantum_key_exchange: Some(true),
        });
        let overridden = provider_of(tls.effective_post_quantum(Some(&key)));
        assert_eq!(
            groups(&overridden).first(),
            Some(&rustls::NamedGroup::X25519MLKEM768)
        );
        assert!(overridden
            .cipher_suites
            .iter()
            .all(|s| s.version() == &rustls::version::TLS13));
    }

    /// A key carrying only `tls`, in the shape the dispatch sites derive.
    fn tls_conn(tls: ProviderKeyTls) -> UpstreamConnection {
        UpstreamConnection {
            tls: Some(tls),
            resolve: Vec::new(),
        }
    }

    /// A key carrying only `resolve_addresses`, for one hostname.
    fn resolve_conn(host: &str, addrs: &[&str]) -> UpstreamConnection {
        UpstreamConnection {
            tls: None,
            resolve: vec![(
                host.to_string(),
                addrs.iter().map(|a| a.parse().unwrap()).collect(),
            )],
        }
    }

    /// `tls: {}` — every field left at its default — is not an override,
    /// and treating it as one would split the connection pool for
    /// nothing.
    #[test]
    fn an_empty_override_is_treated_as_no_override() {
        assert!(ProviderKeyTls::default().is_noop());
        assert!(ProviderKeyTls {
            ca_cert: Some("   ".into()),
            verify: true,
            post_quantum_key_exchange: None,
        }
        .is_noop());
        assert!(!ProviderKeyTls {
            ca_cert: None,
            verify: false,
            post_quantum_key_exchange: None,
        }
        .is_noop());
        assert!(!ProviderKeyTls {
            ca_cert: None,
            verify: true,
            post_quantum_key_exchange: Some(false),
        }
        .is_noop());
        assert!(!ProviderKeyTls {
            ca_cert: None,
            verify: true,
            post_quantum_key_exchange: Some(true),
        }
        .is_noop());
    }

    /// The overwhelmingly common case: a key with no override keeps
    /// dispatching on the bridge's own client, so nothing is cached.
    #[test]
    fn a_key_without_an_override_builds_no_dedicated_client() {
        let noop = tls_conn(ProviderKeyTls::default());
        let _ = client_for_provider_key(&shared_client(), None);
        // Passed a profile that configures nothing — the shape a caller
        // assembling `UpstreamConnection` by hand can produce — this must
        // still land on the shared pool rather than build a client and
        // split it.
        let _ = client_for_provider_key(&shared_client(), Some(&noop));
        assert!(!cached(&noop));
    }

    /// `resolve_addresses` is an override in its own right: a key that
    /// sets it while leaving TLS at the deployment defaults still needs
    /// its own client, because reqwest attaches name resolution to the
    /// client and not to the request.
    #[test]
    fn resolve_addresses_alone_build_a_dedicated_client() {
        let key: aisix_core::models::ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "pk-alone",
            "api_key": "sk-x",
            "api_base": "https://vendor-alone.invalid/v1",
            "resolve_addresses": ["192.0.2.10", "192.0.2.11"],
        }))
        .unwrap();
        let conn = key.upstream_connection().expect("an override is set");
        assert_eq!(conn.tls, None);
        assert_eq!(
            conn.resolve,
            resolve_conn("vendor-alone.invalid", &["192.0.2.10", "192.0.2.11"]).resolve
        );
        let _ = client_for_provider_key(&shared_client(), Some(&conn));
        assert!(cached(&conn));
    }

    #[test]
    fn raw_relay_keeps_provider_key_connection_overrides() {
        let conn = resolve_conn("vendor-raw-relay.invalid", &["192.0.2.12"]);
        let _ = raw_client_for_provider_key(Some(&conn));
        assert!(
            raw_cached(&conn),
            "the raw relay must not discard a ProviderKey's address override"
        );
    }

    /// Two keys pointing the same hostname at different addresses must not
    /// share a client: the resolution lives on the client, so one pool
    /// could only ever dial one of the two.
    #[test]
    fn different_addresses_for_one_hostname_get_different_clients() {
        let first = resolve_conn("vendor-split.invalid", &["192.0.2.21"]);
        let second = resolve_conn("vendor-split.invalid", &["192.0.2.22"]);
        assert_ne!(first, second);
        let _ = client_for_provider_key(&shared_client(), Some(&first));
        let _ = client_for_provider_key(&shared_client(), Some(&second));
        assert!(cached(&first));
        assert!(cached(&second));
        let for_this_host = PK_CLIENTS
            .get()
            .unwrap()
            .iter()
            .filter(|e| {
                e.key()
                    .resolve
                    .iter()
                    .any(|(h, _)| h == "vendor-split.invalid")
            })
            .count();
        assert_eq!(for_this_host, 2);
    }

    /// Two keys configured identically land on one client, so a
    /// deployment with several keys behind the same private CA keeps one
    /// connection pool rather than one per key.
    #[test]
    fn identical_overrides_share_one_client() {
        let tls = ProviderKeyTls {
            ca_cert: Some(String::from_utf8(ca_pem()).unwrap()),
            verify: true,
            post_quantum_key_exchange: None,
        };
        assert!(!cached(&tls_conn(tls.clone())));
        let _ = client_for_provider_key(&shared_client(), Some(&tls_conn(tls.clone())));
        let _ = client_for_provider_key(&shared_client(), Some(&tls_conn(tls.clone())));

        // Counted per-CA rather than over the whole map: the tests in
        // this module share the static and run concurrently, so a total
        // is not a stable number. Each test generates its own CA, which
        // makes this count exactly "clients built for these settings".
        let for_this_ca = PK_CLIENTS
            .get()
            .unwrap()
            .iter()
            .filter(|e| e.key().tls.as_ref().map(|t| &t.ca_cert) == Some(&tls.ca_cert))
            .count();
        assert_eq!(
            for_this_ca, 1,
            "two keys with equal TLS settings must share one client, and one pool"
        );
    }

    /// A `ca_cert` that is not a certificate must not silently become a
    /// client that trusts *less* than was asked for. Falling back to the
    /// shared client makes the request fail exactly as it would have
    /// without any configuration, which is the honest outcome.
    #[test]
    fn a_malformed_ca_cert_falls_back_instead_of_caching_a_weaker_client() {
        let tls = ProviderKeyTls {
            ca_cert: Some("-----BEGIN CERTIFICATE-----\nnope\n-----END CERTIFICATE-----\n".into()),
            verify: true,
            post_quantum_key_exchange: None,
        };
        let _ = client_for_provider_key(&shared_client(), Some(&tls_conn(tls.clone())));
        assert!(!cached(&tls_conn(tls)));
    }

    /// The same failure, on a key that also names addresses, must NOT
    /// land on the shared client: that one resolves the hostname through
    /// DNS, so the key's credential would go to whatever public DNS
    /// answers rather than to the private endpoint — and would very
    /// likely get there. The resolution survives; only the trust material
    /// that failed to load is dropped.
    #[test]
    fn a_malformed_ca_cert_beside_an_address_override_keeps_the_addresses() {
        let tls = ProviderKeyTls {
            ca_cert: Some("-----BEGIN CERTIFICATE-----\nbad\n-----END CERTIFICATE-----\n".into()),
            verify: true,
            post_quantum_key_exchange: None,
        };
        let addresses = resolve_conn("vendor-failclosed.invalid", &["192.0.2.31"]);
        let conn = UpstreamConnection {
            tls: Some(tls),
            resolve: addresses.resolve.clone(),
        };
        let _ = client_for_provider_key(&shared_client(), Some(&conn));
        assert!(!cached(&conn), "the unbuildable profile must not be cached");
        assert!(
            cached(&addresses),
            "the request must still be dispatched to the configured addresses"
        );
    }

    /// `verify: false` alone is a real override — no CA, but a different
    /// trust decision — so it must get its own client.
    #[test]
    fn verify_false_alone_builds_a_dedicated_client() {
        let tls = ProviderKeyTls {
            ca_cert: None,
            verify: false,
            post_quantum_key_exchange: None,
        };
        let _ = client_for_provider_key(&shared_client(), Some(&tls_conn(tls.clone())));
        assert!(cached(&tls_conn(tls)));
    }

    /// On a thread-per-core worker an override key dispatches on a client
    /// that worker owns, built once per worker, never on the process-wide one.
    #[test]
    fn an_override_on_a_worker_dispatches_on_that_workers_own_pool() {
        let conn = UpstreamConnection {
            tls: Some(ProviderKeyTls {
                ca_cert: None,
                verify: true,
                post_quantum_key_exchange: Some(true),
            }),
            ..resolve_conn("worker-pool.test", &["127.0.0.41"])
        };
        let before = WORKER_PK_CLIENT_COUNT.load(Ordering::Relaxed);
        let on_worker = |conn: UpstreamConnection| {
            std::thread::spawn(move || {
                mark_worker_thread();
                let _ = client_for_provider_key(&shared_client(), Some(&conn));
                let _ = client_for_provider_key(&shared_client(), Some(&conn));
                let _ = raw_client_for_provider_key(Some(&conn));
                let _ = uncompressed_stream_client_for_provider_key(Some(&conn));
                WORKER_PK_CLIENTS.with_borrow(|clients| {
                    assert_eq!(clients.len(), 1);
                    assert!(clients.contains_key(&conn));
                });
                RAW_WORKER_PK_CLIENTS.with_borrow(|clients| assert!(clients.contains_key(&conn)));
            })
            .join()
            .unwrap();
        };
        on_worker(conn.clone());
        on_worker(conn.clone());
        assert!(!cached(&conn));
        assert!(!raw_cached(&conn));
        assert_eq!(WORKER_PK_CLIENT_COUNT.load(Ordering::Relaxed) - before, 2);
    }

    #[test]
    fn classical_provider_excludes_post_quantum_groups_and_keeps_classical_ecdhe() {
        let provider = classical_crypto_provider();
        assert!(!provider.kx_groups.is_empty());
        let names: Vec<rustls::NamedGroup> = provider.kx_groups.iter().map(|g| g.name()).collect();
        // X25519 is outside the FIPS module, so the FIPS build's classical
        // groups are the NIST curves alone.
        assert_eq!(
            names.contains(&rustls::NamedGroup::X25519),
            !crate::tls_policy::FIPS_BUILD,
            "{names:?}"
        );
        assert!(names.contains(&rustls::NamedGroup::secp256r1), "{names:?}");
        assert!(names.contains(&rustls::NamedGroup::secp384r1), "{names:?}");
        assert!(
            !names.contains(&rustls::NamedGroup::X25519MLKEM768),
            "{names:?}"
        );
        assert!(
            !names.contains(&rustls::NamedGroup::secp256r1MLKEM768),
            "{names:?}"
        );
        assert!(!names.contains(&rustls::NamedGroup::MLKEM768), "{names:?}");
        assert!(!names.contains(&rustls::NamedGroup::MLKEM1024), "{names:?}");
    }

    #[test]
    fn malformed_ca_cert_with_pqc_false_preserves_pqc_and_forces_verify() {
        // Without resolve_addresses: broken ca_cert must NOT discard
        // post_quantum_key_exchange=false and MUST force verify=true.
        let broken_no_resolve = UpstreamConnection {
            tls: Some(ProviderKeyTls {
                ca_cert: Some("not a cert".into()),
                verify: false,
                post_quantum_key_exchange: Some(false),
            }),
            resolve: Vec::new(),
        };
        let expected_fallback_no_resolve = UpstreamConnection {
            tls: Some(ProviderKeyTls {
                ca_cert: None,
                verify: true,
                post_quantum_key_exchange: Some(false),
            }),
            resolve: Vec::new(),
        };
        let _ = client_for_provider_key(&shared_client(), Some(&broken_no_resolve));
        assert!(
            !cached(&broken_no_resolve),
            "unbuildable provider_key.tls must not be cached"
        );
        assert!(
            cached(&expected_fallback_no_resolve),
            "fallback must cache sanitized post_quantum_key_exchange=false with verify=true"
        );

        // With resolve_addresses: broken ca_cert preserves BOTH resolve_addresses
        // and post_quantum_key_exchange=false while forcing verify=true.
        let addresses = resolve_conn("vendor-pqc-fallback.invalid", &["192.0.2.42"]);
        let broken_with_resolve = UpstreamConnection {
            tls: Some(ProviderKeyTls {
                ca_cert: Some("not a cert".into()),
                verify: false,
                post_quantum_key_exchange: Some(false),
            }),
            resolve: addresses.resolve.clone(),
        };
        let expected_fallback_with_resolve = UpstreamConnection {
            tls: Some(ProviderKeyTls {
                ca_cert: None,
                verify: true,
                post_quantum_key_exchange: Some(false),
            }),
            resolve: addresses.resolve,
        };
        let _ = client_for_provider_key(&shared_client(), Some(&broken_with_resolve));
        assert!(
            !cached(&broken_with_resolve),
            "unbuildable provider_key.tls with resolve_addresses must not be cached"
        );
        assert!(
            cached(&expected_fallback_with_resolve),
            "fallback must preserve both resolve_addresses and post_quantum_key_exchange=false with verify=true"
        );
    }

    #[test]
    fn unusable_ca_pem_rejected_regardless_of_pqc_mode() {
        let bogus_pem = b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n".to_vec();
        for pq in [false, true] {
            for verify in [true, false] {
                let settings = TlsSettings {
                    extra_ca_pem: Some(Arc::new(bogus_pem.clone())),
                    client_identity: None,
                    verify,
                    post_quantum_key_exchange: pq,
                    policy: Default::default(),
                };
                let err = build_rustls_client_config_for(
                    &settings,
                    None,
                    verify,
                    pq,
                    true,
                    vec![b"http/1.1".to_vec()],
                )
                .expect_err("unusable global ca_file must be rejected");
                assert!(
                    err.contains("upstream.tls.ca_file contains no usable certificate"),
                    "pq={pq} verify={verify}: {err}"
                );

                let boot_err = init_reqwest_material(&settings)
                    .expect_err("init_reqwest_material must reject unusable ca_file before boot");
                assert!(
                    boot_err.contains("upstream.tls.ca_file contains no usable certificate"),
                    "pq={pq} verify={verify}: {boot_err}"
                );

                // Per-ProviderKey corrupt DER ca_cert must also fail closed even when
                // verify=false and effective_pq=true.
                let pk_conn = UpstreamConnection {
                    tls: Some(ProviderKeyTls {
                        ca_cert: Some(String::from_utf8(bogus_pem.clone()).unwrap()),
                        verify,
                        post_quantum_key_exchange: Some(pq),
                    }),
                    resolve: Vec::new(),
                };
                let pk_err = build_provider_key_client_with_tls(&pk_conn, &TlsSettings::default())
                    .expect_err("corrupt provider_key.tls.ca_cert DER must fail closed");
                assert!(
                    pk_err.contains("provider_key.tls.ca_cert contains no usable certificate"),
                    "pq={pq} verify={verify}: {pk_err}"
                );
            }
        }
    }
}
