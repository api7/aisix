//! aisix — single-binary AI gateway entrypoint.
//!
//! Startup sequence (spec §1):
//!  1. Parse CLI args (`--config <path>`)
//!  2. Load + validate config (YAML/TOML/JSON, `AISIX__*` env overrides)
//!  3. Initialise tracing
//!  4. Connect to etcd with 5s × 5 retry
//!  5. Bootstrap initial snapshot
//!  6. Spawn watch supervisor
//!  7. Build proxy router
//!  8. Build admin router + dedicated metrics listener
//!  9. Bind + serve the ports (tokio::select! with shutdown signal)
//! 10. On SIGINT/SIGTERM: cancel supervisor, stop accepting, join

use std::error::Error as StdError;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// jemalloc as the global allocator on the shipped/benched targets
// (Linux glibc): under the thread-per-core saturation load, allocator
// time drops from ~15% of request CPU (glibc malloc) to ~6%. Other
// targets keep the system allocator. One deploy caveat: jemalloc bakes
// the build host's page size into the binary, so an aarch64 binary
// built on a 4K-page host aborts at startup on a 64K-page kernel —
// cross-building for such kernels needs JEMALLOC_SYS_WITH_LG_PAGE=16,
// which runs on both page sizes.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

// Heap profiling is on from the first allocation, so a profile can be taken
// from a gateway that is already misbehaving, and the automatic dump near
// the memory limit has something to write. One allocation in every 2 MiB
// (2^21 bytes) on average is sampled with its stack. jemalloc reads this
// symbol at startup and then `_RJEM_MALLOC_CONF`, which overrides it, but
// only when the process is not secure-exec: the file capability the official
// image sets on the binary makes jemalloc ignore the variable for the image's
// default non-root user.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[export_name = "_rjem_malloc_conf"]
pub static MALLOC_CONF: Option<&'static u8> =
    Some(&b"prof:true,prof_active:true,lg_prof_sample:21\0"[0]);

// jemalloc parks freed pages as "dirty" and only advances their decay clock
// on later allocator activity in the same arena, so after a burst of
// large-payload traffic an idle gateway keeps its peak RSS indefinitely
// (#968: a 60s burst of ~120KiB bodies left +38MB resident, flat, on an
// otherwise idle process). The background purge thread decouples purging
// from traffic. Enabled via runtime mallctl on purpose: the equivalent
// `opt.background_thread` startup path carries an upstream warning that it
// "may cause crash or deadlock during initialization". Failure is never
// fatal — foreground decay still bounds RSS under load; only idle-time
// reclamation is lost, which the warning makes visible.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn enable_jemalloc_background_thread() -> Result<bool, tikv_jemalloc_ctl::Error> {
    use tikv_jemalloc_ctl::background_thread;
    // Write-then-read-back: the write is a request, the read is the fact.
    // The outcome is returned so the unit test exercises this function
    // itself — a broken body must fail the test, not stay silently green.
    let outcome = background_thread::write(true).and_then(|()| background_thread::read());
    match &outcome {
        Ok(true) => tracing::info!("jemalloc background purge thread enabled"),
        Ok(false) => tracing::warn!(
            "jemalloc background purge thread did not enable on this target; \
             freed memory will not return to the OS while the process is idle"
        ),
        Err(e) => tracing::warn!(
            error = %e,
            "failed to enable jemalloc background purge thread; freed memory \
             will not return to the OS while the process is idle"
        ),
    }
    outcome
}

mod cert_bundle;
mod connection_limit;
mod downstream_io;
mod dp_store;
mod export;
mod heartbeat;
mod managed_bundle;
mod proxy_protocol;
mod telemetry;

use connection_limit::{Connection, ConnectionLimit, Request};
use downstream_io::{DownstreamIo, StreamBody, StreamExecutor};

use aisix_admin::{AdminState, ConfigStore, EtcdConfigStore, FileManagedStore};
use aisix_cache::{Cache, MemoryCache};
use aisix_core::models::Adapter;
use aisix_core::{
    AisixSnapshot, CacheBackend, Config, ConfigStatus, EtcdConfig, EtcdTlsConfig, RateLimitBackend,
    SourceKind,
};
use aisix_etcd::{EtcdConfigProvider, SnapshotCache, Supervisor, WatchedPrefix};
use aisix_gateway::{Hub, UpstreamHttpConfig};
use aisix_obs::{init_tracing, Metrics};
use aisix_provider_anthropic::AnthropicBridge;
use aisix_provider_azure_openai::AzureOpenAiBridge;
use aisix_provider_bedrock::BedrockBridge;
use aisix_provider_openai::OpenAiBridge;
use aisix_provider_vertex::VertexBridge;
use aisix_proxy::background::run_background_model_checks;
use aisix_proxy::{CacheBackends, ProxyState};
use aisix_ratelimit::{Limiter, RedisStore};
use clap::Parser;
use etcd_client::{Certificate, ConnectOptions, Identity, TlsOptions};
use std::time::Duration;
use tokio::sync::watch;

/// What `--version` reports: the build version, and in the FIPS build the
/// FIPS module it runs on.
static VERSION: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| match aisix_gateway::tls_policy::fips_module() {
        Some(module) => format!("{} ({module})", *aisix_core::BUILD_VERSION),
        None => aisix_core::BUILD_VERSION.clone(),
    });

#[derive(Debug, Parser)]
#[command(
    name = "aisix",
    version = VERSION.as_str(),
    about = "AISIX gateway",
    subcommand_negates_reqs = true
)]
struct Cli {
    /// Path to the bootstrap config file (YAML / TOML / JSON).
    #[arg(short, long, env = "AISIX_CONFIG", required = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<CliCommand>,
}

#[derive(Debug, clap::Subcommand)]
enum CliCommand {
    /// Validate a resources file (the `resources_file` source) without
    /// booting any listener: the file is read and interpolated as file
    /// mode reads it, and its documents go through the loader the gateway
    /// uses for etcd. Exits non-zero if the file cannot be read as rows or
    /// any row is rejected. `${VAR}` references resolve against this
    /// process's environment.
    Validate {
        /// Path to the resources file to validate.
        #[arg(long)]
        resources: PathBuf,
    },
    /// Export the resources currently stored in etcd as a `resources.yaml`
    /// the file source (`resources_file`) can load back — the migration /
    /// backup path for a standalone deployment moving from etcd to the
    /// declarative file. Each resource is written under its etcd id with
    /// its references as stored, and live credentials are replaced with
    /// `${VAR}` placeholders unless `--reveal-secrets` is given.
    Export {
        /// etcd endpoints to read from (comma-separated or repeated).
        #[arg(long, value_delimiter = ',', required = true)]
        etcd: Vec<String>,
        /// Key prefix the resources are stored under. Defaults to the same
        /// canonical prefix the gateway reads from (`etcd.prefix`).
        #[arg(long, default_value_t = EtcdConfig::default().prefix)]
        prefix: String,
        /// Emit real stored credential values inline instead of `${VAR}`
        /// placeholders. UNSAFE — the output then contains live secrets;
        /// intended only for air-gapped, same-host migration.
        #[arg(long)]
        reveal_secrets: bool,
        /// Write the resources file here instead of stdout.
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
}

/// Threads left to the control surfaces.
///
/// The proxy serves from its own thread-per-core workers, so this runtime
/// is only running the etcd watch, the admin and metrics listeners, signal
/// handling, and the background exporters. Two threads keep a config reload
/// from stalling behind a telemetry flush without taking a core back from
/// the workers.
const CONTROL_RUNTIME_THREADS: usize = 2;

/// How long the exit waits for the log queue to reach its sink.
///
/// Its own constant rather than `shutdown.min_drain_secs`: that knob
/// sizes the CONNECTION drain against a load balancer's detection
/// latency, `0` is a legal and used value for it (the e2e harness sets
/// exactly that), and a zero-length flush would drop the shutdown log
/// every time.
const LOG_FLUSH_DEADLINE: Duration = Duration::from_secs(5);

pub fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    // Every path installs the process-level rustls CryptoProvider before
    // anything touches TLS. rustls 0.23 dropped implicit provider
    // selection and panics at first use when both `aws-lc-rs` and `ring`
    // features are reachable (or neither is) — which is the case here
    // through transitive deps on reqwest + etcd-client + tokio-rustls.
    // The subcommands take the library default; the gateway takes the one
    // `upstream.tls` configures, once the config is read.
    if cli.command.is_some() {
        let _ = aisix_gateway::tls_policy::base_provider().install_default();
    }

    // Subcommands run without loading the bootstrap config or booting
    // any listener.
    match cli.command {
        Some(CliCommand::Validate { resources }) => return run_validate(&resources),
        Some(CliCommand::Export {
            etcd,
            prefix,
            reveal_secrets,
            output,
        }) => {
            return tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?
                .block_on(export::run(export::ExportArgs {
                    endpoints: etcd,
                    prefix,
                    reveal_secrets,
                    output,
                }));
        }
        None => {}
    }

    let config_path = cli
        .config
        .expect("clap enforces --config unless a subcommand is given");

    // Steps 1-2: config.
    let cfg = Config::load_from_path(Some(&config_path))
        .map_err(|e| anyhow::anyhow!("config load failed: {e}"))?;
    aisix_gateway::tls_policy::install_process_default(&cfg)
        .map_err(|e| anyhow::anyhow!("config load failed: {e}"))?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(CONTROL_RUNTIME_THREADS)
        .build()?;
    let served = rt.block_on(async_main(cfg));
    // Dropping the runtime would wait for every blocking task, and a name
    // lookup its caller gave up on runs until the resolver gives up too.
    rt.shutdown_background();
    served
}

async fn async_main(cfg: Config) -> anyhow::Result<()> {
    // Step 3: process logging. Trace export is not wired here — it is an
    // `observability_exporters` entry (kind = otlp_http) resolved from the
    // live resource snapshot, not a boot-time pipeline.
    init_tracing(&cfg.observability).map_err(|e| anyhow::anyhow!("tracing init failed: {e}"))?;
    if let Some(module) = aisix_gateway::tls_policy::fips_module() {
        tracing::info!(
            target: aisix_obs::FIPS_STATUS_TARGET,
            module = %module,
            "FIPS 140-3 mode is on: TLS and the gateway's own cryptography run on {module}"
        );
    }

    // Before the first listener or connection pool.
    #[cfg(unix)]
    raise_open_file_limit();

    // Keys that name no setting, and setting values that do nothing. Warned
    // about only now, because the subscriber above is what makes a warning
    // visible at all. An ignored key is reported whatever the log level: it
    // is a misspelled setting as often as a retired one, and that is
    // visible nowhere else — so when the level filters WARN out, it goes
    // straight to stderr instead.
    let warn_enabled = tracing::enabled!(tracing::Level::WARN);
    for ignored in cfg.ignored_keys() {
        if warn_enabled {
            tracing::warn!("{ignored}");
        } else {
            eprintln!("WARN {ignored}");
        }
    }
    for retired in cfg.observability.retired_settings() {
        tracing::warn!("{retired}");
    }

    // `AISIX_*` variables that name no setting. Same reason for the
    // placement: the load that dropped them ran before the subscriber.
    for ignored in Config::ignored_env_overrides() {
        tracing::warn!("{ignored}");
    }

    // After tracing so the enable outcome is observable in the logs; the
    // returned outcome is already logged inside.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let _ = enable_jemalloc_background_thread();
    aisix_obs::memory::register_runtime("control", tokio::runtime::Handle::current());

    // Everything from here on is inside the drained scope, because
    // everything from here on can log and then fail: `?` would otherwise
    // return with those lines still queued for a writer thread nobody is
    // going to flush, and a boot that fails is precisely when the log is
    // the only thing an operator has. The flush result is discarded on
    // purpose — see `shutdown_logging`, there is nowhere left to report a
    // sink that is not taking bytes.
    let outcome = async {
        // Before any bridge builds its `reqwest::Client` — the connection
        // pools are constructed once and can't be reconfigured afterwards.
        aisix_gateway::upstream_http::init(upstream_http_config(&cfg.upstream)?)
            .map_err(|e| anyhow::anyhow!("upstream TLS init failed: {e}"))?;
        aisix_gateway::ssrf::init(&cfg.outbound.ssrf_protection)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        aisix_gateway::media_fetch::init(
            &cfg.upstream.media_fetch,
            cfg.proxy.request_body_limit_bytes,
        );
        aisix_provider_bedrock::init_mantle_endpoint(cfg.upstream.bedrock.mantle_endpoint.clone());
        run(cfg).await
    }
    .await;
    let _ = aisix_obs::shutdown_logging(LOG_FLUSH_DEADLINE);
    outcome
}

/// `aisix validate --resources <file>`: read the file the way file mode
/// does and run its rows through the loader the gateway uses for etcd and
/// files alike, without booting any listener, then check that every
/// enabled guardrail row actually builds. Every row the loader rejects is
/// reported with its reason, and any rejection — or a file that cannot be
/// read as rows at all — exits non-zero.
fn run_validate(resources: &Path) -> anyhow::Result<()> {
    let entries = match aisix_etcd::file_source::read_file(resources, 1) {
        Ok(entries) => entries,
        Err(report) => {
            eprintln!("{report}");
            std::process::exit(1);
        }
    };
    let (snapshot, stats) =
        aisix_etcd::build_snapshot(&aisix_etcd::file_source::prefixes(), &entries);
    for row in &stats.partial_rows {
        eprintln!(
            "resources file {}: warning: {}: fields this gateway does not define are ignored: {}",
            resources.display(),
            row.key,
            row.fields.join(", "),
        );
    }
    if !stats.rejections.is_empty() {
        eprintln!(
            "resources file {}: {} row(s) rejected:",
            resources.display(),
            stats.rejections.len(),
        );
        for rejection in &stats.rejections {
            eprintln!(
                "  - {} ({}): {}",
                rejection.key,
                rejection.kind.as_str(),
                rejection.error
            );
        }
        std::process::exit(1);
    }
    // Loading only proves the file parses. A guardrail row whose config
    // does not build — an invalid regex, an unknown detector, a
    // `kind: custom` script with a syntax error — is dropped from the
    // chain while the gateway keeps serving. Runtime status reports that
    // rejection, but this command still needs to fail synchronously rather
    // than validate a file whose screening rule cannot run.
    let unbuildable = aisix_guardrails::unbuildable_guardrail_rows(&snapshot.guardrails, None);
    if !unbuildable.is_empty() {
        eprintln!(
            "resources file {}: {} guardrail(s) load but cannot run:",
            resources.display(),
            unbuildable.len(),
        );
        for row in &unbuildable {
            eprintln!("  - guardrails ({:?}): {}", row.name, row.reason);
        }
        std::process::exit(1);
    }
    // An enabled guardrail nothing attaches is inert — a scope target can be
    // deleted, so this is legitimate rather than malformed, and the exit code
    // stays 0. But `validate` is the one place an operator looks BEFORE
    // deploying, and the runtime WARN they would otherwise have to notice in
    // a log is the only other signal: the row loads, the resource count
    // includes it, and no request ever mentions it.
    let unattached = aisix_guardrails::unattached_guardrail_names(
        &snapshot.guardrails,
        &snapshot.guardrail_attachments,
    );
    if !unattached.is_empty() {
        eprintln!(
            "resources file {}: {} enabled guardrail(s) have no attachment and inspect no traffic:",
            resources.display(),
            unattached.len(),
        );
        for name in &unattached {
            eprintln!(
                "  - guardrails ({name:?}): add a guardrail_attachments entry to put it in force"
            );
        }
    }
    // Inert as well, and as legitimate: the target may have been deleted.
    let unmatched = export::attachments_matching_nothing(&snapshot);
    if !unmatched.is_empty() {
        eprintln!(
            "resources file {}: warning: {} guardrail attachment(s) match no traffic:",
            resources.display(),
            unmatched.len(),
        );
        for (id, why) in &unmatched {
            eprintln!("  - guardrail_attachments ({id:?}): {why}");
        }
    }
    // Operations whose ids collide after tool-name sanitization load and
    // stay callable under a `_2` / `_3` … suffix, so this is not an error —
    // but the suffixed names are not the ones the spec's author wrote.
    for (name, duplicates, skipped) in openapi_generation_anomalies(&snapshot.mcp_servers) {
        if !duplicates.is_empty() {
            eprintln!(
                "resources file {}: warning: mcp_servers ({name:?}): operations share a tool name \
                 after sanitization and are served with a _2, _3 … suffix: {}",
                resources.display(),
                duplicates.join(", "),
            );
        }
        if !skipped.is_empty() {
            eprintln!(
                "resources file {}: warning: mcp_servers ({name:?}): operations without an \
                 application/json request body are not served as tools: {}",
                resources.display(),
                skipped.join(", "),
            );
        }
    }
    println!(
        "OK: {} loaded {} resource(s)",
        resources.display(),
        snapshot.total_entries(),
    );
    Ok(())
}

/// `(server name, colliding base tool names, skipped operations)` for each
/// `type: openapi` server that has either.
fn openapi_generation_anomalies(
    servers: &aisix_core::ResourceTable<aisix_core::McpServer>,
) -> Vec<(String, Vec<String>, Vec<String>)> {
    let mut out: Vec<_> = servers
        .entries()
        .into_iter()
        .filter(|e| e.value.server_type == aisix_core::McpServerType::Openapi)
        .filter_map(|e| {
            let spec = e.value.spec.as_ref()?;
            let generation = aisix_core::mcp_openapi::generate(spec).ok()?;
            let (duplicates, skipped) = (generation.duplicates, generation.skipped);
            (!duplicates.is_empty() || !skipped.is_empty())
                .then(|| (e.value.name.clone(), duplicates, skipped))
        })
        .collect();
    out.sort();
    out
}

/// Is this gauge label set still describing something the configuration
/// contains?
///
/// The retirement sweep asks this per series (see
/// `Metrics::retire_stale_gauges`). Two rules keep it from retiring live
/// data:
///
/// Absence has to be POSITIVE: only a label this can resolve, and whose
/// resource is genuinely gone, counts as dead. Anything undecidable stays
/// live, because a wrongly retired gauge hides real state — a worse outcome
/// than the stale sample retirement exists to clean up.
///
/// Both families are therefore judged on `api_key_id` alone, which is the
/// one label here that is an id the snapshot can be asked about:
///
/// - The budget family additionally compares the whole member triple and
///   every selected name label. A bare existence check would call BOTH
///   label sets live after a rebind or a rename and leave the pre-change
///   sample frozen under the same `api_key_id`, which is the case it exists
///   to catch. The values are resolved from the api-key row and the team /
///   member documents exactly as the emitter resolves them
///   (`aisix_core::KeyOwnerNames`), so the comparison is exact. The
///   rate-limit family compares its selected `api_key_name` the same way.
/// - The rate-limit family's `model` is checked because the emit site
///   collapses it to the configured set first (`usage_attr::
///   metric_model_label`): an exact model name, a wildcard ROW name like
///   `openai/*`, or the `unresolved` placeholder. All three are decidable
///   — the first two resolve by name, the third is a placeholder. Were the
///   raw caller string still reaching the label, this check would retire
///   live series every sweep, because a wildcard alias serves concrete
///   names that are in no `models` row. The key must also still have the
///   limit the gauge is about, and be usable: nothing refreshes the gauge
///   once it has not.
fn gauge_series_is_live(
    snap: &AisixSnapshot,
    series: aisix_obs::LiveGaugeSeries<'_>,
) -> aisix_obs::GaugeLiveness {
    use aisix_obs::GaugeLiveness::{Live, Stale};
    let judge = |matches: bool| if matches { Live } else { Stale };
    const UNKNOWN: &str = "unknown";
    // What `metric_model_label` emits when nothing resolved. It names no
    // row, so it is a placeholder like `unknown` and must never be retired.
    // Taken from the emitter's own constant rather than spelled again here:
    // the two drifting apart would silently start retiring live series.
    const UNRESOLVED: &str = aisix_proxy::UNRESOLVED_MODEL_LABEL;
    // A name label the series' selection does not keep is `None` and is
    // not judged: that series does not carry it.
    let name_matches = |label: Option<&str>, current: Option<&str>| {
        label.is_none_or(|label| current.unwrap_or(UNKNOWN) == label)
    };
    match series {
        aisix_obs::LiveGaugeSeries::Budget {
            api_key_id,
            team_id,
            user_id,
            user_name,
            api_key_name,
            team_name,
        } => {
            let Some(entry) = snap.apikeys.get_by_id(api_key_id) else {
                return Stale;
            };
            let key = &entry.value;
            // The resolution the emitter uses (`quota::budget_labels`).
            let owner = aisix_core::KeyOwnerNames::resolve(snap, key);
            judge(
                key.team_id.as_deref().unwrap_or(UNKNOWN) == team_id
                    && key.user_id.as_deref().unwrap_or(UNKNOWN) == user_id
                    && owner.user_name(key).unwrap_or(UNKNOWN) == user_name
                    && name_matches(api_key_name, key.telemetry_name())
                    && name_matches(team_name, owner.team_name()),
            )
        }
        aisix_obs::LiveGaugeSeries::RatelimitRemaining {
            api_key_id,
            model,
            api_key_name,
            tokens,
        } => {
            let Some(entry) = snap.apikeys.get_by_id(api_key_id) else {
                return Stale;
            };
            let key = &entry.value;
            let limited = key.rate_limit.as_ref().is_some_and(|limit| {
                if tokens {
                    limit.tpm.is_some()
                } else {
                    limit.rpm.is_some()
                }
            });
            judge(
                limited
                    && !key.disabled
                    && !key.is_expired_at(chrono::Utc::now())
                    && name_matches(api_key_name, key.telemetry_name())
                    && (model == UNKNOWN
                        || model == UNRESOLVED
                        || snap.models.get_by_name(model).is_some()),
            )
        }
    }
}

/// Which managed-mode mTLS bootstrap path to take, given whether a
/// bundle is persisted on disk and whether the env/file vars supply a
/// fresh one. Pure so the precedence rule is unit-tested independently
/// of the side-effecting boot.
#[derive(Debug, PartialEq, Eq)]
enum ManagedBootPath {
    /// Neither a persisted bundle nor supplied certs — cannot boot.
    MissingBundle,
    /// Supplied certs take precedence: (re)provision from them,
    /// overwriting any persisted bundle. This is what makes a CA
    /// rotation land — the on-disk bundle may be stale (#265).
    ProvisionFromEnv,
    /// No supplied certs; reuse the bundle persisted by a prior boot.
    ReusePersisted,
}

/// Supplied certs win over the persisted bundle. Before #265 a persisted
/// bundle was preferred even when env vars carried freshly-rotated
/// certs, so a rotated CP CA left the DP pinned to a stale CA and every
/// etcd/heartbeat connection failed with `UnknownIssuer`.
fn select_managed_boot_path(bundle_on_disk: bool, bundle_provided: bool) -> ManagedBootPath {
    if bundle_provided {
        ManagedBootPath::ProvisionFromEnv
    } else if bundle_on_disk {
        ManagedBootPath::ReusePersisted
    } else {
        ManagedBootPath::MissingBundle
    }
}

/// Run `job` every `period` until cancelled. Two callers: the metrics
/// upkeep sweep and the inert-guardrail sweep.
async fn run_periodic<F, Fut>(mut cancel: watch::Receiver<bool>, period: Duration, job: F)
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    let mut interval = tokio::time::interval(period);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        if *cancel.borrow() {
            break;
        }
        tokio::select! {
            _ = interval.tick() => job().await,
            changed = cancel.changed() => {
                if changed.is_err() || *cancel.borrow() {
                    break;
                }
            }
        }
    }
}

/// Factored out of `main` so the integration tests can drive the full
/// startup with a real config struct and still use `#[tokio::test]`.
async fn run(mut cfg: Config) -> anyhow::Result<()> {
    #[cfg(unix)]
    if cfg.resources_file.is_none() {
        ignore_sighup();
    }
    // Applied to every listener; `0` turns a timeout off.
    let downstream_timeouts = DownstreamTimeouts::from(&cfg.downstream);
    // Here rather than in `main` so anything that drives `run` directly —
    // the integration tests — gets the configured interval instead of
    // silently falling back to the default.
    aisix_proxy::sse_keepalive::init(
        (cfg.downstream.sse_keepalive_interval_secs > 0)
            .then(|| Duration::from_secs(cfg.downstream.sse_keepalive_interval_secs)),
    );

    // Operator-supplied extra trust root, threaded into every
    // outbound mTLS client (etcd, heartbeat, telemetry).
    // Needed wherever the CP serves a cert another CA than the
    // client-cert one signed, a public CA included: the etcd dial does not
    // read the system trust store.
    let extra_ca_pem =
        managed_bundle::read_optional_ca_pem(cfg.managed.cp_ca_cert_file.as_deref())?;

    // Managed-mode bootstrap. First boot materialises the dashboard-
    // issued cert bundle. Subsequent boots re-use the persisted files
    // and synthesise heartbeat config from config + dp_id_file.
    let heartbeat_cfg: Option<heartbeat::HeartbeatConfig> = if cfg.managed.is_managed() {
        let bundle_on_disk = managed_bundle::bundle_exists(&cfg.managed.mtls_dir);
        let bundle_provided = cfg
            .managed
            .cert_bundle_provided()
            .map_err(|e| anyhow::anyhow!("managed mode: {e}"))?;
        // Log the branch inputs so operators don't have to guess why
        // their DP could not bootstrap.
        tracing::info!(
            bundle_exists = bundle_on_disk,
            cert_bundle_provided = bundle_provided,
            mtls_dir = %cfg.managed.mtls_dir,
            "managed-mode bootstrap branch inputs",
        );
        let boot_path = select_managed_boot_path(bundle_on_disk, bundle_provided);
        if boot_path == ManagedBootPath::MissingBundle {
            // In managed mode we MUST have at least one of:
            //   - a persisted bundle in mtls_dir (subsequent boot)
            //   - cert + key + CA PEMs (api7ee parity, dashboard mint)
            // Silently proceeding with the placeholder etcd endpoint
            // from config.managed.yaml turns into an opaque gRPC "dns
            // error" minutes later — instead, fail the boot loudly
            // with exactly what's missing.
            anyhow::bail!(
                "managed mode is enabled but no boot path is available: \
                 cert_bundle_provided={}; \
                 set AISIX_MANAGED__CP_CERT_PEM + _KEY_PEM + _CA_PEM \
                 (or AISIX_MANAGED__CP_CERT_FILE + _KEY_FILE + _CA_FILE), \
                 or persist an mTLS bundle at {:?}",
                bundle_provided,
                cfg.managed.mtls_dir,
            );
        }
        if boot_path == ManagedBootPath::ProvisionFromEnv {
            // Supplied certs win over any persisted bundle: materialise
            // them to `mtls_dir` (overwriting a stale bundle — the #265
            // CA-rotation fix), parse env_id + dp_id from the leaf SAN,
            // and populate cfg.etcd.*. No /dp/register round-trip.
            tracing::info!("managed mode: provisioning from supplied cert bundle (api7ee parity)");
            let p = cert_bundle::provision(&cfg.managed)
                .await
                .map_err(|e| anyhow::anyhow!("DP cert-bundle provisioning failed: {e:#}"))?;
            let etcd_url = derive_cp_etcd_url(&cfg.managed)?;
            tracing::info!(
                dp_id = %p.dp_id,
                env_id = %p.env_id,
                etcd = %etcd_url,
                "provisioned with dashboard-issued cert bundle",
            );
            cfg.etcd.endpoints = vec![etcd_url];
            cfg.etcd.env_id = p.env_id.clone();
            cfg.etcd.tls = Some(EtcdTlsConfig {
                ca_cert_file: p.ca_cert_path.to_string_lossy().into_owned(),
                client_cert_file: p.client_cert_path.to_string_lossy().into_owned(),
                client_key_file: p.client_key_path.to_string_lossy().into_owned(),
                domain_name: None,
            });
            // Persist dp_id + env_id so subsequent boots take the
            // bundle-on-disk path without re-running provisioning.
            managed_bundle::persist_dp_id_for_provisioning(&cfg.managed, &p.dp_id, &p.env_id)
                .await
                .map_err(|e| anyhow::anyhow!("persist dp_id/env_id sidecars: {e:#}"))?;
            // Heartbeat — same shape as register branch. The
            // heartbeat path under cp_base_url is fixed
            // (`/dp/heartbeat`); we don't need a server response to
            // know it.
            let cp_base = cfg
                .managed
                .cp_base_url
                .as_deref()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "managed.cp_base_url required for heartbeat when cert bundle is provided"
                    )
                })?;
            Some(heartbeat::HeartbeatConfig::sanitised(
                heartbeat::heartbeat_url(cp_base),
                p.dp_id,
                std::time::Duration::from_secs(cfg.managed.heartbeat_interval_secs),
                heartbeat::MtlsBundle {
                    ca_cert_path: p.ca_cert_path,
                    client_cert_path: p.client_cert_path,
                    client_key_path: p.client_key_path,
                    extra_ca_pem: extra_ca_pem.clone(),
                },
            ))
        } else if boot_path == ManagedBootPath::ReusePersisted {
            // Bundle persisted from a previous boot; load the dp_id
            // and env_id from disk and synthesise heartbeat config
            // from the configured cp_base_url. Registration doesn't
            // re-run — but we still have to carry over the etcd
            // endpoint, bundle paths and env_id, otherwise the etcd
            // client uses the placeholder from config.managed.yaml
            // and reads/writes against the wrong (empty) tenant
            // prefix.
            tracing::info!("managed mode: reusing persisted mTLS bundle");
            // Derive the real etcd endpoint from cp_base_url /
            // cp_etcd_endpoint — same logic as the cert-bundle
            // provision path. Without this the placeholder
            // "https://placeholder-overridden-at-register:2379"
            // from config.managed.yaml survives into the etcd dial,
            // causing the stale-endpoint bug (AISIX-Cloud#289).
            let etcd_url = derive_cp_etcd_url(&cfg.managed)?;
            tracing::info!(etcd = %etcd_url, "managed mode: etcd endpoint for subsequent boot");
            cfg.etcd.endpoints = vec![etcd_url];
            cfg.etcd.tls = Some(EtcdTlsConfig {
                ca_cert_file: managed_bundle::ca_cert_path(&cfg.managed.mtls_dir)
                    .to_string_lossy()
                    .into_owned(),
                client_cert_file: managed_bundle::client_cert_path(&cfg.managed.mtls_dir)
                    .to_string_lossy()
                    .into_owned(),
                client_key_file: managed_bundle::client_key_path(&cfg.managed.mtls_dir)
                    .to_string_lossy()
                    .into_owned(),
                domain_name: None,
            });
            // Restore env_id from the sibling file written at provision
            // time so `etcd.effective_prefix()` keeps scoping reads to
            // `/aisix/<env_id>/` across DP restarts. Missing file is a
            // hard error — proceeding without env_id would silently
            // pull the wrong (empty-prefix) tenant.
            cfg.etcd.env_id = managed_bundle::read_env_id(&cfg.managed.mtls_dir).map_err(|e| {
                anyhow::anyhow!(
                    "managed mode: bundle on disk but env_id file unreadable at {:?}: {e}",
                    managed_bundle::env_id_path(&cfg.managed.mtls_dir),
                )
            })?;
            match load_heartbeat_config_from_disk(&cfg.managed, extra_ca_pem.clone()) {
                Ok(h) => Some(h),
                Err(e) => {
                    tracing::error!(error = %format!("{e:#}"),
                        "managed mode: this gateway cannot report to the control plane; it \
                         sends no heartbeat, and the usage of every request it serves is lost");
                    None
                }
            }
        } else {
            // The branch above caught the "neither supplied bundle nor
            // persisted bundle" case and bailed. This arm is
            // unreachable in managed mode; kept for exhaustiveness.
            unreachable!("managed-mode branch check is exhaustive")
        }
    } else {
        None
    };

    let (cancel_tx, cancel_rx) = watch::channel(false);
    // Flipped when the drain STARTS, where `cancel` is flipped when it
    // ends. Only a listener reads it, and only to hand an HTTP/2
    // downstream its GOAWAY without closing the listener under traffic
    // a balancer is still routing here (AISIX-Cloud#1395).
    let (retire_tx, retire_rx) = watch::channel(false);
    let shutdown = ShutdownWatch {
        retire: retire_rx.clone(),
        cancel: cancel_rx.clone(),
    };

    // Steps 4-6: the resource source — either the standalone resources
    // file (`resources_file` in config) or etcd + watch supervisor.
    // Config validation already guaranteed exactly one is selected.
    let file_source_path = cfg.resources_file.clone().map(PathBuf::from);
    // The supervisor is built before `Metrics` is — and an apply reports
    // its cost by calling into `Metrics`, which owns the recorder. The
    // slot closes that gap: applies before the registry exists (the boot
    // load) report into nothing, every later one lands.
    let metrics_slot: Arc<std::sync::OnceLock<Arc<Metrics>>> = Arc::new(std::sync::OnceLock::new());
    // Consumers read the resolver's snapshot, which has the values of
    // secrets in place of the references. The source's own is kept for the
    // resource reads, which show references.
    let resolve_secrets = |source: &aisix_core::SnapshotHandle<aisix_core::AisixSnapshot>,
                           config_status: ConfigStatus| {
        Arc::new(aisix_secrets::SecretResolver::new(
            source.clone(),
            cfg.secrets.file_dir().map(Path::new),
            Box::new(SecretEvents {
                metrics: Arc::clone(&metrics_slot),
                config_status,
            }),
        ))
    };
    let (source_handle, secrets, supervisor, watch_task, admin_client, config_status) =
        if let Some(path) = &file_source_path {
            // FILE MODE: the file is a channel into the same supervisor
            // etcd feeds — the same loader, last-known-good retention and
            // `/status/config` report. A file that cannot be read as rows
            // at all fails the boot here; SIGHUP re-reads it.
            let config_status = ConfigStatus::new(SourceKind::File);
            let provider = Arc::new(
                aisix_etcd::FileConfigProvider::new(path)
                    .map_err(|e| anyhow::anyhow!("cannot install the SIGHUP handler: {e}"))?
                    .with_status(config_status.clone()),
            );
            let passive = Arc::new(provider.passive());
            let observed = Arc::clone(&metrics_slot);
            let supervisor = Arc::new(
                Supervisor::with_sources(
                    vec![
                        (
                            WatchedPrefix::environment(aisix_etcd::file_source::ENV_PREFIX),
                            provider,
                        ),
                        (
                            WatchedPrefix::global(aisix_etcd::file_source::GLOBAL_PREFIX),
                            passive,
                        ),
                    ],
                    SnapshotCache::disabled(),
                )
                .with_config_status(config_status.clone())
                .with_apply_observer(Arc::new(move |trigger, events, elapsed| {
                    if let Some(metrics) = observed.get() {
                        metrics.record_config_apply(trigger, events, elapsed);
                    }
                })),
            );
            let handle = supervisor.handle();
            let secrets = resolve_secrets(&handle, supervisor.config_status());
            let resolver = Arc::clone(&secrets);
            supervisor.on_publish(move || resolver.source_changed());
            let stats = supervisor
                .load_once()
                .await
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            tracing::info!(
                file = %path.display(),
                accepted = stats.accepted,
                rejected = stats.rejections.len(),
                "resources file loaded",
            );
            let watch_task = tokio::spawn(supervisor.run(cancel_rx.clone()));
            (handle, secrets, None, watch_task, None, config_status)
        } else {
            // ETCD MODE (unchanged behavior).
            //
            // Before handing endpoints to tonic, probe each one via the
            // stdlib resolver. tonic's HTTP connector collapses any DNS
            // failure into an opaque "dns error" Status (see
            // hyper-util/src/client/legacy/connect/http.rs) — even after the
            // cause-chain logging in aisix-etcd, the deepest cause we see is
            // still whatever getaddrinfo returned. The probe either logs the
            // resolved addresses (DNS works; the failure is higher in the
            // tonic / TLS stack) or logs the raw io::Error (DNS actually
            // fails). Both outcomes narrow triage substantially.
            //
            // In the background: a DNS server that does not answer takes the
            // resolver many seconds per endpoint to give up on.
            tokio::spawn(probe_etcd_dns(cfg.etcd.endpoints.clone()));

            // Same extra trust root reused by the etcd dial options.
            let dial_options = etcd_dial_options(&cfg.etcd, extra_ca_pem.as_deref())?;
            // effective_prefix() is `<prefix>/<env_id>` in v3 managed mode
            // (env_id populated from the register response above), bare
            // `<prefix>` in self-hosted dev where env_id is empty.
            let etcd_prefix = cfg.etcd.effective_prefix();
            // The shared pricing catalog, watched alongside the
            // environment's own prefix and folded into the same snapshot.
            // A control plane that does not grant read access to it is
            // tolerated: the supervisor serves without prices rather than
            // without configuration.
            let global_prefix = cfg.etcd.global_prefix();
            // Only a refusal ends the boot here: an etcd that cannot be
            // reached leaves the connection pending and the supervisor
            // dials it again, so the gateway waits for its source instead
            // of exiting on it. See `EtcdConfigProvider::connect`.
            let provider = Arc::new(
                EtcdConfigProvider::connect(
                    &cfg.etcd.endpoints,
                    etcd_prefix.clone(),
                    dial_options.clone(),
                    cfg.etcd.request_timeout(),
                    cfg.etcd.dial_timeout(),
                )
                .await
                .map_err(|e| anyhow::anyhow!("etcd connect failed: {e}"))?,
            );
            // Its own connection, for the same reason the admin surface
            // has one: the catalog's range read and watch never queue
            // behind the environment's, and a refusal on one channel does
            // not disturb the other.
            let global_provider = Arc::new(
                EtcdConfigProvider::connect(
                    &cfg.etcd.endpoints,
                    global_prefix.clone(),
                    dial_options.clone(),
                    cfg.etcd.request_timeout(),
                    cfg.etcd.dial_timeout(),
                )
                .await
                .map_err(|e| anyhow::anyhow!("etcd connect failed: {e}"))?,
            );
            // Separate connection for the admin read surface — only needed
            // when the admin listener is bound. It could share the config
            // provider's, but keeping two means an admin read and the watch
            // stream never queue behind the same connect, and neither can
            // stall the other's channel.
            // Skipped whenever the admin listener is not bound — managed mode,
            // or `admin.enabled = false` — so admin-off doesn't pay for (or
            // fail boot on) a connection it immediately drops; `/status/models`
            // then reads through the snapshot, as it does in managed mode.
            let admin_client = if cfg.managed.is_managed() || !cfg.admin.enabled {
                None
            } else {
                Some((
                    Arc::new(aisix_etcd::LazyEtcdClient::new(
                        cfg.etcd.endpoints.clone(),
                        dial_options.clone(),
                        cfg.etcd.dial_timeout(),
                    )),
                    etcd_prefix.clone(),
                    cfg.etcd.request_timeout(),
                ))
            };
            // Disk recovery is opt-in in both managed and self-hosted modes.
            let snapshot_cache = match cfg.managed.effective_snapshot_cache_path() {
                Some(path) => SnapshotCache::new(path),
                None => SnapshotCache::disabled(),
            };
            let observed = Arc::clone(&metrics_slot);
            let supervisor = Arc::new(
                Supervisor::with_sources(
                    vec![
                        (WatchedPrefix::environment(etcd_prefix), provider),
                        (WatchedPrefix::global(global_prefix), global_provider),
                    ],
                    snapshot_cache,
                )
                .with_apply_observer(Arc::new(move |trigger, events, elapsed| {
                    if let Some(metrics) = observed.get() {
                        metrics.record_config_apply(trigger, events, elapsed);
                    }
                })),
            );
            let handle = supervisor.handle();
            let secrets = resolve_secrets(&handle, supervisor.config_status());
            let resolver = Arc::clone(&secrets);
            supervisor.on_publish(move || resolver.source_changed());
            // Seed the snapshot from disk before the etcd cycle starts so the
            // proxy is ready to serve from cached config the moment the watch
            // task takes its first iteration.
            supervisor.restore_from_cache();
            let config_status = supervisor.config_status();
            let watch_task = tokio::spawn(supervisor.clone().run(cancel_rx.clone()));
            (
                handle,
                secrets,
                Some(supervisor),
                watch_task,
                admin_client,
                config_status,
            )
        };
    let snapshot_handle = secrets.handle();
    // Spawn heartbeat worker if we have a config for it. The
    // JoinHandle is awaited after graceful shutdown below so the
    // final in-flight beat drains cleanly.
    //
    // Telemetry shares the heartbeat config: same on-disk mTLS bundle
    // + same cp_base URL host. We derive the
    // /dp/telemetry URL from the /dp/heartbeat URL by swapping the
    // path suffix so the two stay in lock-step on cp_base changes.
    let telemetry_cfg = heartbeat_cfg
        .as_ref()
        .map(|h| telemetry::TelemetryConfig::new(telemetry_url(&h.url), h.mtls.clone()));
    // Steps 7-8: build Hub, shared components, then routers.
    let hub = Arc::new(build_hub());
    // env_id is resolved by now (managed provisioning / sidecar restore
    // above); it becomes the constant `env_id` label on the SLO latency
    // histograms. Standalone DPs leave it empty → "unknown".
    // AISIX-Cloud#1226: operator bucket overrides. Validation errors are
    // boot-fatal — a silently ignored override would leave the deployment
    // reading quantiles off bucket edges it did not choose.
    let histogram_buckets =
        aisix_obs::HistogramBuckets::from_config(&cfg.observability.metrics.buckets)
            .map_err(|e| anyhow::anyhow!(e))?;
    let metrics = Arc::new(
        Metrics::new_with_expire_after_idle(
            &cfg.etcd.env_id,
            &histogram_buckets,
            &cfg.observability.metrics.labels,
            cfg.observability.metrics.expire_after_idle(),
        )
        .map_err(|e| anyhow::anyhow!(e))?,
    );
    let _ = metrics_slot.set(metrics.clone());
    // Not before there is a registry to count the first reads in.
    secrets.observe_failing();
    tokio::spawn(Arc::clone(&secrets).run());
    // Spawned here rather than beside the heartbeat worker above because it
    // needs `Metrics`: a usage batch it gives up on is counted against
    // `aisix_usage_event_drops_total`, the same counter the queue's own
    // drops land on.
    //
    // It stops on its own signal rather than `cancel`, flipped once the
    // proxy has finished serving: see `telemetry::stop_after`.
    let (usage_stop_tx, usage_stop_rx) = watch::channel(false);
    let (usage_sink, telemetry_task) = match telemetry_cfg {
        Some(cfg) => {
            let (sink, handle) = telemetry::spawn(cfg, (*metrics).clone(), usage_stop_rx);
            (sink, Some(handle))
        }
        None => {
            // Usage that has nowhere to go never reaches the control plane,
            // which is what a budget in strict mode has to know.
            if cfg.managed.is_managed() {
                metrics.usage_delivery().note_waiting();
            }
            (aisix_obs::UsageSink::disabled(), None)
        }
    };
    // Built before the stores below because each Redis-backed store takes
    // the handle: their failures are fail-open by design, so the counter
    // is the only place the degradation shows (#1060).
    // Rate-limit backend (#798). Default `memory` keeps per-process
    // counters; `redis` shares them across every replica so a cluster
    // enforces one global window instead of one-per-replica. The
    // `ratelimit.backend` field is the selector — a stray `redis` block
    // under `backend: memory` is ignored (Config::validate already
    // guarantees a `redis` block when `backend = redis`).
    let limiter = Arc::new(match cfg.ratelimit.backend {
        RateLimitBackend::Redis => {
            let redis_cfg = cfg
                .ratelimit
                .redis
                .as_ref()
                .expect("validated: ratelimit.redis present when backend = redis");
            tracing::info!(
                target: "aisix::ratelimit",
                backend = "redis",
                "connecting shared rate-limit backend"
            );
            aisix_redis::warn_on_credential_shadowing(redis_cfg);
            aisix_redis::warn_on_unapplied_tls_settings(redis_cfg);
            // A Redis that is unreachable HERE does not stop the boot: the
            // listeners must bind whether or not the shared counters are
            // reachable, and the store degrades to per-replica counting
            // and re-attaches on its own.
            let (store, degraded) = RedisStore::connect_or_attach_later(redis_cfg)
                .await
                .map_err(|e| {
                    anyhow::anyhow!("redis rate-limit connect failed (ratelimit.redis): {e}")
                })?;
            if let Some(e) = degraded {
                // Host and port only, never the configured URL: redis URLs
                // carry credentials. `error` is as specific as the driver
                // allows: it passes a refused `SELECT` through with the
                // server's own text, but replaces a refused AUTH with a
                // fixed "Password authentication failed", so the WARN can
                // promise the refusal and not always which setting.
                let reason = aisix_redis::failure_reason(&e);
                let endpoint = aisix_redis::endpoint_label(redis_cfg);
                if reason == "refused" {
                    tracing::warn!(
                        target: "aisix::ratelimit",
                        backend = "redis",
                        %endpoint,
                        %reason,
                        error = %e,
                        "shared rate-limit backend REFUSED the configured connection \
                         settings at startup; serving with per-replica in-memory counting \
                         (cluster limits not enforced) and retrying in the background"
                    );
                } else {
                    tracing::warn!(
                        target: "aisix::ratelimit",
                        backend = "redis",
                        %endpoint,
                        %reason,
                        error = %e,
                        "shared rate-limit backend unreachable at startup; serving with \
                         per-replica in-memory counting (cluster limits not enforced) and \
                         attaching the shared backend in the background"
                    );
                }
            }
            let store = store
                .with_conc_ttl(cfg.ratelimit.concurrency_ttl_secs)
                .with_env_namespace(&cfg.etcd.env_id)
                .with_metrics((*metrics).clone());
            Limiter::with_store(Arc::new(store))
        }
        RateLimitBackend::Memory => {
            if cfg.ratelimit.redis.is_some() {
                tracing::warn!(
                    target: "aisix::ratelimit",
                    "ratelimit.redis is configured but not used: ratelimit.backend is `memory`, \
                     so every replica counts on its own. Set ratelimit.backend to `redis` to \
                     share the counters."
                );
            }
            Limiter::new()
        }
    });
    let metrics_upkeep_task = {
        let metrics = metrics.clone();
        let snapshot = snapshot_handle.clone();
        tokio::spawn(run_periodic(
            cancel_rx.clone(),
            Duration::from_secs(5),
            move || {
                let metrics = metrics.clone();
                let snapshot = snapshot.clone();
                async move {
                    let result = tokio::task::spawn_blocking(move || {
                        metrics.run_upkeep();
                        // Retire the gauge series whose key is gone. These families
                        // are written only from the request (or health-check) path,
                        // and the recorder registers no idle timeout, so a deleted
                        // or rebound api key leaves a sample frozen at its last
                        // value while still claiming to describe the present.
                        let snap = snapshot.load();
                        metrics.retire_stale_gauges(|series| gauge_series_is_live(&snap, series));
                        metrics.remove_idle_series();
                    })
                    .await;
                    if let Err(error) = result {
                        tracing::error!(%error, "metrics upkeep task failed");
                    }
                }
            },
        ))
    };
    // Cache backends (#519 B.8). The memory cache is always built
    // (in-process, cheap); the redis cache is built iff `cache.redis`
    // is configured. Which instance serves a request is selected by
    // the matched CachePolicy's `backend` field at the proxy's cache
    // gate — `cache.backend` no longer picks a single global cache.
    // It still fails fast on the contradictory `backend = redis`
    // without a `cache.redis` block, so old configs that relied on it
    // surface the misconfiguration at boot instead of per request.
    if cfg.cache.backend == CacheBackend::Redis && cfg.cache.redis.is_none() {
        anyhow::bail!("cache.backend = redis but cache.redis missing");
    }
    // ONE failure policy for the whole cache subsystem. The exact-KV and
    // vector-search stores below open separate connections to the same
    // `cache.redis` — deliberately, so they do not serialize on one
    // pipeline — but a single chat request touches both twice (lookup,
    // lookup, write, write). A breaker per connection therefore let one
    // request pay the command budget four times over while Redis was
    // black-holed; sharing the policy makes the first failure
    // short-circuit the rest of the request. The rate-limit store reads
    // a different config block and keeps its own.
    //
    // The config and its policy travel as one value so the two stores
    // cannot be built from the same block under different policies —
    // which is the whole defect, and it reads as ordinary wiring.
    let cache_redis = cfg
        .cache
        .redis
        .as_ref()
        .map(|c| (c, aisix_cache::FailurePolicy::new(c)));
    // A Redis that is unreachable HERE does not stop the boot either.
    // The cache's whole failure contract is already a miss — every
    // operation on both stores fails open to one — and a RUNNING gateway
    // rides out an unbounded cache-Redis outage that way, so a boot that
    // exited instead was the odd one out. It also took down precisely the
    // deployment this release is fixing: `config.example.yaml` says the
    // rate limiter may point at the same Redis as the cache, and with
    // both blocks on one unreachable server the limiter degraded
    // correctly and then the cache killed the process anyway.
    let exact_slot = aisix_redis::ConnSlot::empty();
    if let Some(redis_cfg) = cache_redis.as_ref() {
        aisix_redis::warn_on_credential_shadowing(redis_cfg.0);
        aisix_redis::warn_on_unapplied_tls_settings(redis_cfg.0);
    }
    let redis_cache: Option<Arc<dyn Cache>> = cache_redis.as_ref().map(|_| {
        Arc::new(
            aisix_cache::RedisCache::with_slot(exact_slot.clone())
                .with_env_namespace(&cfg.etcd.env_id)
                .with_metrics((*metrics).clone()),
        ) as Arc<dyn Cache>
    });
    let cache_backends = CacheBackends::new(Arc::new(MemoryCache::with_defaults()), redis_cache);
    if let Some((redis_cfg, policy)) = &cache_redis {
        tracing::info!(target: "aisix::cache", backend = "redis", "connecting cache backend");
        // Cluster mode has no vector search yet, so nothing is ever
        // published into the semantic cell there.
        let semantic_cell = (redis_cfg.mode != aisix_core::RedisMode::Cluster)
            .then(|| cache_backends.semantic_redis_cell());
        if semantic_cell.is_none() {
            tracing::warn!(
                target: "aisix::cache",
                "cache.redis is in cluster mode; semantic matching on backend=redis \
                 policies is not supported yet and stays exact-only"
            );
        }
        match attach_cache_backends(
            &exact_slot,
            semantic_cell.as_deref(),
            redis_cfg,
            policy,
            &cfg.etcd.env_id,
            &metrics,
        )
        .await
        {
            Ok(CacheAttach::Settled) => {}
            // The exact half is up, so `backend: redis` policies are
            // being served — but the vector-search question has not been
            // answered, and dropping it here would mean exact-only for
            // the life of the process on a server that may well support
            // it. A task carries on asking.
            Ok(CacheAttach::SemanticPending) => {
                tracing::warn!(
                    target: "aisix::cache",
                    backend = "redis",
                    endpoint = %aisix_redis::endpoint_label(redis_cfg),
                    "cache.redis connected but the vector-search probe did not \
                     complete; semantic matching on backend=redis policies stays \
                     exact-only until it does, and is retried in the background"
                );
                spawn_cache_attach(
                    exact_slot.clone(),
                    semantic_cell,
                    (*redis_cfg).clone(),
                    policy.clone(),
                    cfg.etcd.env_id.clone(),
                    (*metrics).clone(),
                );
            }
            // A config the process rejected by ITSELF is still fatal:
            // retrying a typo'd `ca_file` forever would leave the gateway
            // healthy and permanently uncached, which is worse than the
            // boot failure it replaced. A server that answered and
            // refused is degraded around instead — it can be corrected
            // server-side while this gateway keeps serving.
            Err(e) if aisix_redis::is_boot_fatal(&e) => {
                anyhow::bail!("redis cache connect failed (cache.redis): {e}");
            }
            Err(e) => {
                // `error` is as specific as the driver allows — see the
                // rate-limit site above.
                let reason = aisix_redis::failure_reason(&e);
                let endpoint = aisix_redis::endpoint_label(redis_cfg);
                if reason == "refused" {
                    tracing::warn!(
                        target: "aisix::cache",
                        backend = "redis",
                        %endpoint,
                        %reason,
                        error = %e,
                        "cache backend REFUSED the configured connection settings at \
                         startup; serving with backend=redis cache policies treated as \
                         misses and retrying in the background"
                    );
                } else {
                    tracing::warn!(
                        target: "aisix::cache",
                        backend = "redis",
                        %endpoint,
                        %reason,
                        error = %e,
                        "cache backend unreachable at startup; serving with backend=redis \
                         cache policies treated as misses and attaching in the background"
                    );
                }
                spawn_cache_attach(
                    exact_slot.clone(),
                    semantic_cell,
                    (*redis_cfg).clone(),
                    policy.clone(),
                    cfg.etcd.env_id.clone(),
                    (*metrics).clone(),
                );
            }
        }
    }
    let cache = Some(cache_backends);

    aisix_proxy::configure_estimate_pool(&cfg.proxy);
    // Live guardrail index: resolves per-request chains from
    // attachment scope + priority, rebuilt as part of each configuration
    // apply that changes a guardrail or an attachment. Dashboard
    // mutations (`/guardrails` and `/guardrail_attachments` CRUD)
    // take effect within one watch tick. Empty attachment table →
    // every resolved chain is empty (no-op). See
    // `aisix_guardrails::LiveGuardrailIndex`.
    //
    // `bedrock_endpoint_url` is the deployment-wide override for
    // kind=bedrock guardrails; empty string is normalized to
    // `None` so a `docker run -e AISIX_BEDROCK_ENDPOINT_URL=`
    // doesn't accidentally redirect Bedrock calls into thin air.
    let bedrock_endpoint_url = cfg.bedrock_endpoint_url.clone().filter(|s| !s.is_empty());
    let mut proxy_state = ProxyState::with_components(
        snapshot_handle.clone(),
        hub.clone(),
        limiter.clone(),
        metrics.clone(),
        cache.clone(),
        &cfg.proxy,
        |embedder| {
            aisix_guardrails::LiveGuardrailIndex::new_with_sink_and_status(
                snapshot_handle.clone(),
                bedrock_endpoint_url,
                Some(aisix_hooks::guardrail_metrics_sink!(metrics.clone())),
                embedder,
                Some(config_status.clone()),
                cfg.id_signing_key.clone(),
            )
        },
    );
    proxy_state.managed = cfg.managed.is_managed();
    // Wire the prometheus emit/drop counters into the sink (#408)
    // so a real DP scrape surfaces UsageEvent throughput without
    // needing cp-api or an OTLP receiver in the loop.
    proxy_state = proxy_state.with_usage_sink(usage_sink.with_metrics((*metrics).clone()));
    proxy_state = proxy_state.with_id_signing_key(cfg.id_signing_key.clone());
    // With no dp-manager, per-user MCP tokens and semantic session pins stay in
    // this process and do not survive a restart.
    if let Some(h) = heartbeat_cfg.as_ref() {
        proxy_state = proxy_state.with_shared_store(Arc::new(dp_store::DpManagerStore::new(
            dpmgr_origin(&h.url),
            &h.mtls,
        )));
    }
    // OTLP exports report the configured service name as `service.name`.
    proxy_state
        .otlp_fan_out
        .set_service_name(&cfg.observability.service_name);
    // This is the control runtime, not a proxy worker's.
    proxy_state
        .otlp_fan_out
        .set_pipeline_runtime(tokio::runtime::Handle::current());
    // AISIX-Cloud#1045: operator UA→client_type rules. Compile errors are
    // boot-fatal — a dropped rule would silently misattribute traffic.
    let client_classifier =
        aisix_obs::ClientTypeClassifier::compile(&cfg.observability.metrics.client_type_rules)
            .map_err(|e| anyhow::anyhow!(e))?;
    proxy_state = proxy_state.with_client_classifier(Arc::new(client_classifier));
    proxy_state = proxy_state.with_default_retries(cfg.upstream.retries);
    let body_stall = cfg.downstream.request_body_stall_timeout_secs;
    proxy_state = proxy_state
        .with_request_body_stall_timeout((body_stall > 0).then(|| Duration::from_secs(body_stall)));
    proxy_state =
        proxy_state.with_default_timeouts(cfg.upstream.timeout_ms, cfg.upstream.stream_timeout_ms);
    // Heartbeat worker — spawned after proxy_state exists so it can read
    // the exporter fan-out's delivery counters. Each tick reports:
    //   - rejected_resources: loader + runtime-build rejections (#115, #1084)
    //   - applied_revision: the highest etcd revision the supervisor has
    //     applied, so cp-api can show "propagating…" until the DP catches
    //     up with a kine write (#519 B.3)
    //   - config_hash: the hash of the applied (served) config set, so
    //     cp-api can diff the hash a node reports against the hash it
    //     expects that node to be serving (#774)
    //   - supported_guardrail_kinds + exporter_health (#519 B.6 / D.2)
    //   - secret_stores: what is read from each store and what fails
    let heartbeat_task = heartbeat_cfg.map(|mut h| {
        // Heartbeat only exists in managed mode, which config
        // validation pins to the etcd source — the supervisor is
        // always present here.
        let supervisor = supervisor
            .as_ref()
            .expect("managed mode implies the etcd resource source (validated at boot)");
        let config_status_for_rejections = config_status.clone();
        h = h.with_rejection_fetcher(Arc::new(move || {
            config_status_for_rejections.rejection_snapshots()
        }));
        let watch_status = supervisor.watch_status();
        let prefix_status = watch_status.clone();
        h = h.with_applied_revision_fetcher(Arc::new(move || watch_status.snapshot().revision));
        h = h.with_applied_revisions_fetcher(Arc::new(move || prefix_status.prefix_revisions()));
        let config_status_for_heartbeat = supervisor.config_status();
        h = h.with_config_hash_fetcher(Arc::new(move || {
            config_status_for_heartbeat.applied_config_hash()
        }));
        let supervisor_for_partial = Arc::clone(supervisor);
        h = h.with_partial_compat_fetcher(Arc::new(move || {
            supervisor_for_partial.recent_partial_compat()
        }));
        let secrets_for_heartbeat = Arc::clone(&secrets);
        h = h.with_secret_status_fetcher(Arc::new(move || secrets_for_heartbeat.status()));
        let fan_out = proxy_state.otlp_fan_out.clone();
        h = h.with_exporter_health_fetcher(Arc::new(move || fan_out.exporter_stats()));
        heartbeat::spawn(h, cancel_rx.clone())
    });

    // Name the guardrails that are attached to nothing, on a timer.
    //
    // On a timer rather than from the index build, because the thing being
    // reported does not coincide with a configuration change. A build
    // happens only when the snapshot version moves, so a notice emitted
    // from one is delivered only if somebody writes something — and the two
    // cases that matter most are the ones where nobody does: a scope target
    // deleted out from under a rule that was screening traffic yesterday,
    // and a gateway restarted onto standing configuration.
    //
    // Nor is it gated on a readiness flag. `ConfigStatus::is_ready` means
    // "a load has been applied", which `Supervisor::restore_from_cache`
    // satisfies before the watch task has reached etcd at all — a one-shot
    // report behind that gate reads the CACHED generation and never looks
    // again, so it goes quiet exactly when the cache is the stale thing
    // (someone changed an attachment while this gateway was down). A sweep
    // that keeps running converges either way. It may still name a row
    // that live etcd has attached, during a long outage: that is not a
    // false alarm, because the gateway is serving the cached generation at
    // that moment and in it the rule really does inspect nothing.
    {
        let sweep_snapshot = snapshot_handle.clone();
        tokio::spawn(run_periodic(
            cancel_rx.clone(),
            aisix_guardrails::UNATTACHED_SWEEP_INTERVAL,
            move || {
                let snap = sweep_snapshot.load();
                aisix_guardrails::sweep_unattached_guardrails(
                    &snap.guardrails,
                    &snap.guardrail_attachments,
                );
                std::future::ready(())
            },
        ));
    }

    tokio::spawn(
        proxy_state
            .otlp_fan_out
            .clone()
            .reap_on_config_change(snapshot_handle.clone(), cancel_rx.clone()),
    );

    // Clone shared trackers before consuming proxy_state in build_router.
    let exporter_fan_out = proxy_state.otlp_fan_out.clone();
    let health_tracker = proxy_state.health.clone();
    let livez_state = proxy_state.livez.clone();
    let runtime_status_tracker = proxy_state.runtime_status.clone();
    let background_snapshot = snapshot_handle.clone();
    let background_hub = hub.clone();
    let background_runtime_status_tracker = runtime_status_tracker.clone();
    let background_cancel_rx = cancel_rx.clone();
    // Wire the config-freshness probe so the proxy's /readyz reflects etcd
    // watch staleness (and pre-first-apply startup), not just shutdown (#591).
    proxy_state = match supervisor.as_ref() {
        Some(supervisor) => {
            let readyz_watch_status = supervisor.watch_status();
            proxy_state.with_config_apply_age(Arc::new(move || {
                readyz_watch_status.snapshot().last_apply_age
            }))
        }
        // File mode: the file changes only when it is re-read on SIGHUP,
        // so there is no watch stream to go stale — report the config as
        // always freshly applied.
        None => proxy_state.with_config_apply_age(Arc::new(|| Some(std::time::Duration::ZERO))),
    };
    register_memory_probes(&metrics, &proxy_state);
    aisix_obs::heap_profile::spawn_auto_dump(
        &cfg.observability.heap_profiling.auto_dump,
        (*metrics).clone(),
    );
    // The same parsed list `proxy.real_ip` judges forwarded headers by, so
    // the two trust decisions cannot drift apart.
    let proxy_protocol_trust: ProxyProtocolTrust = proxy_state.real_ip.trusted.clone().into();
    let proxy_router = aisix_proxy::build_router(proxy_state);

    let deployment_state_task =
        tokio::spawn(run_periodic(cancel_rx.clone(), Duration::from_secs(5), {
            let tracker = runtime_status_tracker.clone();
            move || {
                tracker.refresh_deployment_states();
                std::future::ready(())
            }
        }));

    let background_check_task = tokio::spawn(async move {
        let mut cancel = background_cancel_rx;
        // Shutdown does not wait for an upstream that is not answering.
        tokio::select! {
            () = run_background_model_checks(
                background_snapshot,
                background_hub,
                background_runtime_status_tracker,
            ) => {}
            _ = cancel.wait_for(|cancelled| *cancelled) => {}
        }
    });

    // Admin router + listener are only built in standalone mode.
    // In managed mode (`cfg.managed.enabled = true`) the DP reads
    // configuration exclusively from etcd; exposing the admin surface
    // or the Playground would bypass the connected control plane.
    //
    // Which store backs the admin surface depends on the resource
    // source: etcd standalone reads the etcd store; file mode reads a
    // view of the file-loaded snapshot. The admin resource surface is
    // read-only — writes were removed with the Admin API write path.
    let admin_store: Option<Arc<dyn ConfigStore>> = match (admin_client, &file_source_path) {
        (Some((client, prefix, request_timeout)), _) => Some(Arc::new(EtcdConfigStore::new(
            client,
            prefix,
            request_timeout,
        ))),
        (None, Some(_)) if !cfg.managed.is_managed() => {
            Some(Arc::new(FileManagedStore::new(source_handle)))
        }
        _ => None,
    };
    // Per-model runtime health as an operational read on the metrics/status
    // listener (`GET /status/models`).
    let status_models_state = aisix_admin::ModelsStatusState {
        snapshot: snapshot_handle.clone(),
        runtime_status_tracker: Some(runtime_status_tracker.clone()),
    };
    let admin_serve_handle = if let Some(admin_store) = admin_store.filter(|_| cfg.admin.enabled) {
        let mut admin_state = AdminState::new(snapshot_handle.clone(), admin_store, &cfg.admin)
            // Share the health tracker so /admin/v1/health reflects live
            // per-model upstream failure counts.
            .with_health_tracker(health_tracker)
            .with_livez_state(livez_state.clone())
            // Share runtime status so /admin/v1/models/status exposes
            // direct-model cooldown/background-health state.
            .with_runtime_status_tracker(runtime_status_tracker)
            // Share the proxy router so the playground endpoint can forward
            // requests in-process without an extra network hop.
            .with_proxy_router(proxy_router.clone());
        if let Some(supervisor) = supervisor.as_ref() {
            // Share the supervisor's freshness state so /admin/v1/health
            // exposes etcd watch staleness — without this, a wedged
            // watch lets the gateway serve stale config indefinitely
            // while reporting healthy. See issue #114.
            admin_state = admin_state
                .with_watch_status(supervisor.watch_status())
                .with_config_status(config_status.clone());
        }
        let admin_router = aisix_admin::build_router(admin_state);

        let admin_addr: std::net::SocketAddr = cfg.admin.addr.parse()?;
        // Bound here, not in the task, for the reason given at the metrics
        // listener below.
        let admin_listener = bind_listener(admin_addr)
            .map_err(|e| anyhow::anyhow!("admin listener bind {admin_addr} failed: {e}"))?;
        Some(tokio::spawn(serve_http(
            admin_listener,
            admin_addr,
            admin_router,
            cfg.admin.tls.clone(),
            downstream_timeouts,
            shutdown.clone(),
            "admin",
        )))
    } else {
        // Drop unused shared components so the compiler can see they
        // don't escape the admin-less paths. The health tracker exists on
        // proxy_state and keeps working regardless.
        let _ = (&health_tracker, &livez_state, &runtime_status_tracker);
        if cfg.managed.is_managed() {
            tracing::info!("managed mode enabled — admin surface not bound");
        } else {
            tracing::info!("admin.enabled = false — admin surface not bound");
        }
        None
    };

    // Dedicated metrics listener — the only Prometheus scrape surface,
    // bound whenever prometheus is enabled, identical in standalone and
    // managed mode (default `0.0.0.0:9090`). Shares the same `metrics`
    // handle as the proxy, so one scrape reflects all request paths.
    let metrics_serve_handle = {
        let prom = &cfg.observability.metrics.prometheus;
        if prom.enabled {
            let metrics_addr: std::net::SocketAddr = prom.addr.parse()?;
            // Fail boot loudly if the metrics port is unavailable, rather
            // than leaving the gateway looking healthy while every scrape
            // gets connection-refused: the task is only joined after
            // shutdown. The task serves this very socket — released and
            // bound again in the task, the address could go to another
            // listener of this process in between.
            let metrics_listener = bind_listener(metrics_addr)
                .map_err(|e| anyhow::anyhow!("metrics listener bind {metrics_addr} failed: {e}"))?;
            let metrics_router = aisix_admin::metrics_router(
                metrics.clone(),
                config_status.clone(),
                prom,
                status_models_state,
                {
                    let secrets = Arc::clone(&secrets);
                    Arc::new(move || secrets.has_started())
                },
            );
            Some(tokio::spawn(serve_http(
                metrics_listener,
                metrics_addr,
                metrics_router,
                None,
                downstream_timeouts,
                shutdown.clone(),
                "metrics",
            )))
        } else {
            None
        }
    };

    // Step 9: bind + serve the proxy, once a configuration has been
    // applied. Admin is handled above.
    // `proxy.listeners`, when set, IS the listener set; `proxy.addr` +
    // `proxy.tls` are the one-listener shorthand. Resolved in one place in
    // aisix-core so the bind path and the validation cannot disagree.
    if !cfg.proxy.listeners.is_empty() {
        tracing::info!(
            addr = %cfg.proxy.addr,
            "proxy.addr is ignored because proxy.listeners is set — \
             proxy.listeners is the complete set of proxy listeners",
        );
    }
    let shorthand = cfg.proxy.listeners.is_empty();
    let mut proxy_binds: Vec<ListenerBind> = Vec::new();
    for (i, listener) in cfg.proxy.resolved_listeners().into_iter().enumerate() {
        proxy_binds.push(ListenerBind {
            addr: listener.addr.parse()?,
            tls: listener.tls,
            tls_field: if shorthand {
                "proxy.tls".to_string()
            } else {
                format!("proxy.listeners[{i}].tls")
            },
        });
    }
    let proxy_workers = cfg.proxy.worker_threads();
    let max_connections = cfg.proxy.max_connections_per_worker;
    // Only the proxy listeners' connections are counted for the drain: it is
    // about client traffic, and folding the platform's probes into the number
    // would report a connection nobody is waiting on.
    // The gate can defer the real bind indefinitely, so the two failures that
    // used to surface AT the bind are probed here instead — per listener: an
    // address that is unusable, and certificate material that cannot be
    // loaded. Without this a typo'd cert path or an occupied port stops being
    // a boot failure and becomes an exit at an arbitrary later moment — or
    // never, on a gateway still waiting for its first configuration.
    //
    // Unlike the listeners above, the probes are released again: a client
    // must get connection refused until the gate opens, not a place in a
    // backlog nobody accepts from. The admin and metrics listeners already
    // hold their addresses, so sharing one with them always fails here.
    //
    // Each probe is released before the next: overlapping proxy listeners
    // (`0.0.0.0:P` and `127.0.0.1:P`) may share a port, because the workers
    // bind with `SO_REUSEPORT`, which a probe does not set.
    for ListenerBind { addr, .. } in &proxy_binds {
        drop(
            bind_listener(*addr)
                .map_err(|e| anyhow::anyhow!("proxy listener bind {addr} failed: {e}"))?,
        );
    }
    for bind in &proxy_binds {
        if let Some(tls) = bind.tls.as_ref() {
            downstream_tls_acceptor(tls, &bind.tls_field).await?;
        }
    }

    // Diagnostics listener (`GET /debug/pprof/heap`), loopback by default.
    // Unlike the metrics listener a bind failure is not fatal: a second
    // gateway on the same host network would otherwise refuse to start
    // over a port it may never use.
    let debug = &cfg.observability.debug;
    if debug.enabled {
        let debug_addr: std::net::SocketAddr = debug.addr.parse()?;
        if !debug_addr.ip().is_loopback() {
            tracing::warn!(
                addr = %debug_addr,
                "observability.debug.addr is not a loopback address; GET /debug/pprof/heap \
                 is unauthenticated and costs seconds of CPU per request — restrict access \
                 at the network layer"
            );
        }
        // The proxy listeners bind only once the gate opens, so probe them
        // again with this socket in place: on a shared address it is this
        // listener that gives way. One at a time, because proxy listeners
        // may overlap each other.
        let bound = bind_listener(debug_addr).and_then(|listener| {
            for bind in &proxy_binds {
                bind_listener(bind.addr)?;
            }
            Ok(listener)
        });
        match bound {
            Ok(debug_listener) => {
                let router = aisix_admin::debug_router(
                    metrics.clone(),
                    aisix_obs::heap_profile::scratch_dir(
                        &cfg.observability.heap_profiling.auto_dump,
                    ),
                );
                tokio::spawn(serve_http(
                    debug_listener,
                    debug_addr,
                    router,
                    None,
                    downstream_timeouts,
                    shutdown.clone(),
                    "debug",
                ));
            }
            Err(error) => tracing::error!(
                %error,
                addr = %debug_addr,
                "debug listener bind failed; heap profiles are unavailable over HTTP"
            ),
        }
    }
    let proxy_addrs = proxy_binds
        .iter()
        .map(|bind| bind.addr.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let proxy_drain = livez_state.clone();
    let gate_status = config_status.clone();
    let mut gate_cancel = cancel_rx.clone();
    let mut gate_retire = retire_rx.clone();
    let secrets_wait = Duration::from_secs(cfg.secrets.startup_wait_seconds);
    // Left lazy so the shutdown coordinator below is spawned before the wait
    // for the first configuration begins.
    let proxy_serve = async move {
        if !await_first_config(
            &gate_status,
            &mut gate_cancel,
            &mut gate_retire,
            &proxy_addrs,
        )
        .await
        {
            return Ok(());
        }
        tokio::select! {
            biased;
            _ = gate_retire.wait_for(|draining| *draining) => return Ok(()),
            _ = gate_cancel.wait_for(|cancelled| *cancelled) => return Ok(()),
            () = secrets.started(secrets_wait) => {}
        }
        tracing::info!(addr = %proxy_addrs, "binding the proxy listener");
        serve_listeners(
            proxy_binds,
            proxy_router,
            downstream_timeouts,
            shutdown,
            "proxy",
            proxy_workers,
            max_connections,
            Some(proxy_drain),
            Some(proxy_protocol_trust),
        )
        .await
    };

    // Step 10: shutdown coordinator. Whichever of (signal, proxy, admin)
    // completes first triggers the rest.
    let background_usage = livez_state.clone();
    let signal_task = tokio::spawn(wait_for_signal(
        cancel_tx.clone(),
        retire_tx,
        livez_state,
        Duration::from_secs(cfg.shutdown.min_drain_secs),
    ));

    // Work a request handed off to emit its usage later (a completed
    // batch's attribution) still owes that event to both usage streams, so
    // they close only once it has finished or its bound has passed. After a
    // clean drain the workers already waited for it before their runtimes
    // stopped, and this returns at once.
    let serving = async move {
        let served = proxy_serve.await;
        background_usage.finish_background().await;
        served
    };
    telemetry::stop_after(serving, &usage_stop_tx)
        .await
        .map_err(|e| anyhow::anyhow!("proxy serve error: {e}"))?;
    // Same moment as the control-plane usage stream above, and for the same
    // reason: a request served during the drain, or a Realtime session that
    // closed in it, has only just handed its event to an exporter pipeline,
    // and pipelines flush on an interval. Awaited with the other workers
    // below, so its bound overlaps theirs rather than adding to them.
    let exporters_drained = tokio::spawn(async move { exporter_fan_out.shutdown().await });
    if let Some(handle) = admin_serve_handle {
        match handle.await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(anyhow::anyhow!("admin serve error: {e}")),
            Err(e) => return Err(anyhow::anyhow!("admin task join error: {e}")),
        }
    }
    if let Some(handle) = metrics_serve_handle {
        match handle.await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(anyhow::anyhow!("metrics serve error: {e}")),
            Err(e) => return Err(anyhow::anyhow!("metrics task join error: {e}")),
        }
    }

    // Ask the supervisor to stop (no-op if the signal task already did).
    let _ = cancel_tx.send(true);
    let _ = signal_task.await;
    let _ = watch_task.await;
    if let Some(task) = heartbeat_task {
        let _ = task.await;
    }
    if let Some(task) = telemetry_task {
        let _ = task.await;
    }
    let _ = exporters_drained.await;
    let _ = metrics_upkeep_task.await;
    let _ = deployment_state_task.await;
    let _ = background_check_task.await;
    tracing::info!("aisix shut down cleanly");
    Ok(())
}

/// Report each in-process store's size on the Prometheus scrape. Every
/// reading here is O(1) or bounded by configuration, never by traffic.
fn register_memory_probes(metrics: &aisix_obs::Metrics, state: &ProxyState) {
    use aisix_obs::memory::ComponentReading;
    fn entries(n: u64) -> ComponentReading {
        ComponentReading {
            entries: Some(n),
            bytes: None,
        }
    }
    let probes = metrics.memory_probes();

    let usage = state.usage_sink.clone();
    probes.register_component("usage_event_queue", move || entries(usage.queued()));
    let fan_out = state.otlp_fan_out.clone();
    probes.register_exporter_queues(move || fan_out.exporter_queue_depths());
    probes.register_component("log_queue", || {
        let (lines, bytes) = aisix_obs::log_queue_depth();
        ComponentReading {
            entries: Some(lines),
            bytes: Some(bytes),
        }
    });
    if let Some(cache) = state.cache.clone() {
        let response = cache.clone();
        probes.register_component("response_cache", move || {
            entries(response.response_cache_entries())
        });
        probes.register_component("semantic_cache", move || {
            entries(cache.semantic_cache_entries())
        });
    }
    let vectors = state.semantic_cache.clone();
    probes.register_component("route_embedding_cache", move || {
        entries(vectors.entry_count())
    });
    let limiter = state.limiter.clone();
    probes.register_component("ratelimit_local_keys", move || {
        entries(limiter.local_key_count())
    });
    probes.register_component("snapshot_pending_reclaim", || {
        entries(aisix_core::snapshot::pending_reclaim() as u64)
    });
    probes.register_component("upstream_clients", || {
        entries(aisix_gateway::upstream_tls::provider_key_client_count())
    });
    probes.register_component("in_flight_request_bodies", || {
        let (bodies, bytes) = aisix_proxy::in_flight_request_bodies();
        ComponentReading {
            entries: Some(bodies as u64),
            bytes: Some(bytes as u64),
        }
    });
    probes.register_component("guardrail_holdback", || ComponentReading {
        entries: None,
        bytes: Some(aisix_proxy::holdback_bytes() as u64),
    });
}

/// The PEM files behind `etcd.tls`, as last read from disk.
struct EtcdTlsPem {
    ca: Vec<u8>,
    cert: Vec<u8>,
    key: Vec<u8>,
}

impl EtcdTlsPem {
    fn read(tls: &EtcdTlsConfig, extra_ca_pem: Option<&[u8]>) -> anyhow::Result<Self> {
        let read = |key: &str, path: &str| {
            std::fs::read(path).map_err(|e| anyhow::anyhow!("etcd.tls.{key} = {path:?}: {e}"))
        };
        let mut ca = read("ca_cert_file", &tls.ca_cert_file)?;
        // Append the operator-supplied extra trust root (typically a
        // self-signed dev CA in e2e). rustls's PEM parser handles
        // multi-cert blobs natively, so concatenation is enough — no
        // need to construct a chain explicitly.
        if let Some(extra) = extra_ca_pem {
            if !ca.ends_with(b"\n") {
                ca.push(b'\n');
            }
            ca.extend_from_slice(extra);
        }
        Ok(Self {
            ca,
            cert: read("client_cert_file", &tls.client_cert_file)?,
            key: read("client_key_file", &tls.client_key_file)?,
        })
    }
}

/// Build what every etcd dial uses from `cfg.etcd`, wiring in the mTLS
/// bundle when `cfg.etcd.tls` is present.
///
/// Design notes:
///
/// - The cert / key files are read here rather than in a
///   `load_from_path` prologue, so a missing file fails the boot at the
///   same point as other etcd connection errors. They are read again on
///   every dial: a certificate manager renews them in place, and etcd
///   refuses a reconnect that presents the expired one. A read that fails
///   after boot leaves that dial on the last files read.
/// - The only trust roots are `tls.ca_cert_file` and `extra_ca_pem`, not the
///   system trust store, so a public CA has to be named there too.
/// - Without `domain_name`, each endpoint's certificate is verified
///   against that endpoint's own host name.
fn etcd_dial_options(
    etcd: &EtcdConfig,
    extra_ca_pem: Option<&[u8]>,
) -> anyhow::Result<aisix_etcd::DialOptions> {
    let mut base = ConnectOptions::new();

    // `with_connect_timeout` bounds the TCP connect only; it is not a
    // deadline on the calls made over the connection (that is
    // `etcd.request_timeout_ms`, applied per call).
    if let Some(dial) = etcd.dial_timeout() {
        base = base.with_connect_timeout(dial);
    }

    if let (Some(user), Some(env_key)) = (etcd.user.as_ref(), etcd.password_env.as_ref()) {
        let pw = std::env::var(env_key).map_err(|_| {
            anyhow::anyhow!("etcd.password_env = {env_key:?} is set but the env var is missing")
        })?;
        base = base.with_user(user.clone(), pw);
    }

    let Some(tls) = etcd.tls.clone() else {
        return Ok(aisix_etcd::DialOptions::per_dial(move |_| base.clone()));
    };
    for endpoint in &etcd.endpoints {
        if endpoint.starts_with("http://") {
            anyhow::bail!("etcd.tls is set but endpoint {endpoint:?} is not https://");
        }
        parse_host_port(endpoint)?;
    }
    let extra_ca_pem = extra_ca_pem.map(<[u8]>::to_vec);
    let last_read = std::sync::Mutex::new(EtcdTlsPem::read(&tls, extra_ca_pem.as_deref())?);
    Ok(aisix_etcd::DialOptions::per_dial(move |endpoint| {
        let mut pem = last_read.lock().expect("etcd TLS files");
        match EtcdTlsPem::read(&tls, extra_ca_pem.as_deref()) {
            Ok(fresh) => *pem = fresh,
            Err(err) => tracing::warn!(
                error = %err,
                "cannot read the etcd TLS files; connecting with the ones read before",
            ),
        }
        let mut tls_opts = TlsOptions::new()
            .ca_certificate(Certificate::from_pem(&pem.ca))
            .identity(Identity::from_pem(&pem.cert, &pem.key));
        let domain = tls
            .domain_name
            .clone()
            .or_else(|| parse_host_port(endpoint).ok().map(|(host, _)| host));
        if let Some(domain) = domain {
            tls_opts = tls_opts.domain_name(domain);
        }
        base.clone().with_tls(tls_opts)
    }))
}

/// How often a gateway that started without its cache backend re-states
/// that `backend: redis` policies are being served as misses. Same
/// reasoning, and same interval, as the rate limiter's: a Redis that is
/// merely late says nothing beyond the boot WARN, while a permanent
/// misconfiguration stays greppable in any retained log window.
const CACHE_DEGRADED_REMINDER: Duration = Duration::from_secs(300);

/// How far [`attach_cache_backends`] got.
///
/// The two connections do not settle together, and the difference is
/// what tells the retry loop whether to stop. A semantic connection that
/// failed, or a probe that never reached an answer, leaves the question
/// open — and giving up on it would mean exact-only for the life of the
/// process on a server that may well do vector search.
enum CacheAttach {
    /// Both halves are settled: the exact connection is up, and the
    /// vector-search question has a final answer — published, or
    /// answered no by a server that answered.
    Settled,
    /// The exact connection is up; the vector-search question is still
    /// open. Keep asking.
    SemanticPending,
}

/// Connect the cache subsystem and publish what it got.
///
/// The exact-KV connection is what the subsystem IS: failing it fails
/// this call, and the caller decides whether that is a boot warning or a
/// retry that has not landed yet. The vector-search half never fails
/// this call — it reports through [`CacheAttach`] instead, because its
/// failure is not the subsystem's.
///
/// The semantic store is BUILT here rather than handed in, because the
/// question it answers — does this server do vector search at all — can
/// only be asked of a live connection. Publishing it is the yes; leaving
/// the cell empty is the no, and that is the same "no" a `cache.redis`
/// without the search module has always produced: the gate reports it
/// once per policy and then serves exact-only, with no embedding call
/// and no Redis round trip per request. A store published with a dead
/// connection would instead charge an embedding call for every semantic
/// lookup for the life of the process, which is why nothing is published
/// until the probe has passed.
///
/// Re-entrant: the retry loop calls it again for the half that has not
/// settled, and neither half is re-dialled once it has.
async fn attach_cache_backends(
    exact: &aisix_redis::ConnSlot,
    semantic: Option<&aisix_proxy::SemanticRedisCell>,
    cfg: &aisix_core::RedisConnConfig,
    policy: &aisix_cache::FailurePolicy,
    env_id: &str,
    metrics: &Metrics,
) -> Result<CacheAttach, aisix_redis::ConnectError> {
    if !exact.is_attached() {
        exact.attach(aisix_redis::connect_bounded(cfg, policy).await?);
    }
    let Some(cell) = semantic else {
        return Ok(CacheAttach::Settled);
    };
    if cell.get().is_some() {
        return Ok(CacheAttach::Settled);
    }
    // Its own connection — same policy, so the two share one cool-off,
    // but separate so they do not serialize on one pipeline.
    let conn = match aisix_redis::connect_bounded(cfg, policy).await {
        Ok(conn) => conn,
        Err(e) => {
            // Not settled: the exact connection landing a moment earlier
            // says the server is there, so this is a blip — a connection
            // limit, a restart between the two dials — and the answer is
            // still unknown rather than no.
            tracing::debug!(
                target: "aisix::cache",
                error = %e,
                "redis semantic cache connect failed; retrying"
            );
            return Ok(CacheAttach::SemanticPending);
        }
    };
    let store = aisix_cache::RedisSemanticCache::from_conn(conn)
        .with_env_namespace(env_id)
        .with_metrics(metrics.clone());
    match store.probe_outcome().await {
        aisix_cache::ProbeOutcome::Inconclusive(e) => {
            // The probe did not reach an answer. Recording "no vector
            // search" on that would be recording a timeout as a server
            // capability, for the life of the process.
            tracing::debug!(
                target: "aisix::cache",
                error = %e,
                "vector-search probe did not complete; retrying"
            );
            return Ok(CacheAttach::SemanticPending);
        }
        aisix_cache::ProbeOutcome::Unsupported(e) => {
            tracing::warn!(
                target: "aisix::cache",
                error = %e,
                "cache.redis has no vector-search support; semantic matching \
                 on backend=redis policies stays exact-only"
            );
            return Ok(CacheAttach::Settled);
        }
        aisix_cache::ProbeOutcome::Supported => {}
    }
    match store.sweep_empty_indexes().await {
        Ok(dropped) if dropped > 0 => {
            tracing::info!(target: "aisix::cache", dropped, "reclaimed empty semantic-cache indexes");
        }
        Ok(_) => {}
        Err(e) => {
            tracing::warn!(
                target: "aisix::cache",
                error = %e,
                "semantic-cache index sweep failed; continuing"
            );
        }
    }
    let _ = cell.set(Arc::new(store) as Arc<dyn aisix_cache::SemanticCacheStore>);
    tracing::info!(
        target: "aisix::cache",
        "cache.redis supports vector search; semantic matching \
         enabled for backend=redis policies"
    );
    Ok(CacheAttach::Settled)
}

/// Keep trying the cache backend until both halves settle, then stop.
///
/// Same cadence and same reasoning as the rate limiter's attach task: one
/// attempt per configured budget, off the request path, so the
/// node-reboot case — Redis coming up seconds after the gateway —
/// recovers in seconds.
///
/// It does NOT stop as soon as the exact connection lands. The semantic
/// half is a second connection and a capability question, and either can
/// miss for a transient reason; giving up on the first attempt would
/// leave every semantic policy exact-only for the life of the process on
/// a server that does support vector search.
fn spawn_cache_attach(
    exact: aisix_redis::ConnSlot,
    semantic: Option<Arc<aisix_proxy::SemanticRedisCell>>,
    cfg: aisix_core::RedisConnConfig,
    policy: aisix_cache::FailurePolicy,
    env_id: String,
    metrics: Metrics,
) {
    tokio::spawn(async move {
        let retry = Duration::from_secs(cfg.timeout_secs.max(1));
        let endpoint = aisix_redis::endpoint_label(&cfg);
        let mut last_reminder = std::time::Instant::now();
        let mut announced = false;
        loop {
            tokio::time::sleep(retry).await;
            match attach_cache_backends(
                &exact,
                semantic.as_deref(),
                &cfg,
                &policy,
                &env_id,
                &metrics,
            )
            .await
            {
                Ok(settled) => {
                    // Announced on the first round that gets the exact
                    // connection up, not on every subsequent semantic
                    // retry: that is when `backend: redis` policies start
                    // being served again.
                    if !announced {
                        announced = true;
                        tracing::info!(
                            target: "aisix::cache",
                            %endpoint,
                            "cache backend attached; backend=redis policies are served again"
                        );
                    }
                    if matches!(settled, CacheAttach::Settled) {
                        return;
                    }
                }
                Err(e) if last_reminder.elapsed() >= CACHE_DEGRADED_REMINDER => {
                    last_reminder = std::time::Instant::now();
                    // Same `reason` the boot line carried, so the two read
                    // as one story and one filter finds both.
                    let reason = aisix_redis::failure_reason(&e);
                    if reason == "refused" {
                        tracing::warn!(
                            target: "aisix::cache",
                            %endpoint,
                            %reason,
                            error = %e,
                            "cache backend is still REFUSING the configured connection \
                             settings; every backend=redis cache policy is being served \
                             as a miss"
                        );
                    } else {
                        tracing::warn!(
                            target: "aisix::cache",
                            %endpoint,
                            %reason,
                            error = %e,
                            "cache backend still unreachable; every backend=redis cache \
                             policy is being served as a miss"
                        );
                    }
                }
                Err(e) => {
                    tracing::debug!(
                        target: "aisix::cache",
                        %endpoint,
                        error = %e,
                        retry_secs = retry.as_secs(),
                        "cache backend still unreachable; serving misses"
                    );
                }
            }
        }
    });
}

/// Per-endpoint DNS probe logged at info / warn. Not part of the
/// connect path — purely diagnostic. See the call site in [`run`]
/// for why this exists.
async fn probe_etcd_dns(endpoints: Vec<String>) {
    for raw in &endpoints {
        let (host, port) = match parse_host_port(raw) {
            Ok(hp) => hp,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "etcd endpoint parse failed; skipping DNS probe",
                );
                continue;
            }
        };
        match tokio::net::lookup_host((host.clone(), port)).await {
            Ok(iter) => {
                let addrs: Vec<String> = iter.map(|a| a.to_string()).collect();
                tracing::info!(
                    host = %host,
                    port,
                    addrs = ?addrs,
                    "etcd endpoint DNS probe resolved",
                );
            }
            Err(err) => {
                // Walk the io::Error chain so the OS-level detail
                // ("Name or service not known", "Temporary failure
                // in name resolution", …) makes it into the log.
                let mut chain = err.to_string();
                let mut cur: Option<&(dyn StdError + 'static)> = StdError::source(&err);
                while let Some(src) = cur {
                    chain.push_str(": ");
                    chain.push_str(&src.to_string());
                    cur = src.source();
                }
                tracing::warn!(
                    host = %host,
                    port,
                    error = %chain,
                    kind = ?err.kind(),
                    "etcd endpoint DNS probe failed",
                );
            }
        }
    }
}

/// The host and port an etcd endpoint names, whatever else its URL carries
/// (a user, a path). An IPv6 host comes without its brackets.
fn parse_host_port(endpoint: &str) -> anyhow::Result<(String, u16)> {
    let url = if endpoint.contains("://") {
        endpoint.to_string()
    } else {
        format!("http://{endpoint}")
    };
    let uri: axum::http::Uri = url
        .parse()
        .map_err(|e| anyhow::anyhow!("etcd endpoint is not a valid URL: {e}"))?;
    let host = uri
        .host()
        .unwrap_or_default()
        .trim_matches(|c| c == '[' || c == ']');
    if host.is_empty() {
        anyhow::bail!("etcd endpoint has no host");
    }
    let authority = uri.authority().map_or("", |a| a.as_str());
    let port = match authority.rsplit_once(']').unwrap_or(("", authority)).1 {
        // No explicit port — default to the etcd v3 port.
        rest if !rest.rsplit('@').next().unwrap_or_default().contains(':') => 2379,
        _ => uri
            .port_u16()
            .ok_or_else(|| anyhow::anyhow!("etcd endpoint has an invalid port"))?,
    };
    Ok((host.to_string(), port))
}

/// The dpmgr origin: the heartbeat URL with its path stripped back off.
fn dpmgr_origin(heartbeat_url: &str) -> &str {
    heartbeat_url
        .strip_suffix(heartbeat::HEARTBEAT_PATH)
        .unwrap_or(heartbeat_url)
}

/// Telemetry URL, derived from the heartbeat URL by swapping the path
/// suffix so the two stay in lock-step on a `cp_base_url` change.
///
/// Built on `dpmgr_origin` rather than a `replace`: a replace rewrites
/// every occurrence, and a base that itself ends in `/dp/heartbeat`
/// would then yield `…/dp/telemetry/dp/telemetry`.
fn telemetry_url(heartbeat_url: &str) -> String {
    format!(
        "{}{}",
        dpmgr_origin(heartbeat_url),
        telemetry::TELEMETRY_PATH
    )
}

/// Derive the etcd endpoint from `managed.cp_base_url` or
/// `managed.cp_etcd_endpoint`. Returns a fully-qualified
/// `https://<host:port>` URL for the etcd gRPC dial.
///
/// Logic: if `cp_etcd_endpoint` is set, use it as `host:port`;
/// otherwise strip the scheme from `cp_base_url` (cmux means the
/// same port serves both REST and etcd gRPC).
fn derive_cp_etcd_url(managed: &aisix_core::ManagedConfig) -> anyhow::Result<String> {
    if let Some(ep) = managed
        .cp_etcd_endpoint
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        return Ok(format!("https://{ep}"));
    }
    let cp_base = managed
        .cp_base_url
        .as_deref()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "managed mode: cp_base_url must be set \
                 (set AISIX_MANAGED__CP_BASE_URL)"
            )
        })?;
    let host_port = cp_base
        .strip_prefix("https://")
        .or_else(|| cp_base.strip_prefix("http://"))
        .unwrap_or(cp_base)
        .trim_end_matches('/');
    Ok(format!("https://{host_port}"))
}

/// Synthesise a HeartbeatConfig when the mTLS bundle is already on
/// disk from a previous boot. Reads `managed.dp_id_file`, or the id the
/// bundle's certificate was issued for when that file is unusable, and
/// combines it with `managed.cp_base_url`.
fn load_heartbeat_config_from_disk(
    managed: &aisix_core::ManagedConfig,
    extra_ca_pem: Option<Vec<u8>>,
) -> anyhow::Result<heartbeat::HeartbeatConfig> {
    let base = managed
        .cp_base_url
        .as_deref()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("managed.cp_base_url must be set for heartbeat on subsequent boots")
        })?;
    let dp_id = match std::fs::read_to_string(&managed.dp_id_file) {
        Ok(id) if !id.trim().is_empty() => id.trim().to_string(),
        read => {
            let dp_id = cert_bundle::persisted_dp_id(&managed.mtls_dir)?;
            tracing::warn!(
                dp_id_file = %managed.dp_id_file,
                reason = %read.err().map_or("the file is empty".to_string(), |e| e.to_string()),
                %dp_id,
                "managed.dp_id_file is unusable; taking the id from the client certificate"
            );
            dp_id
        }
    };
    let url = heartbeat::heartbeat_url(base);
    Ok(heartbeat::HeartbeatConfig::sanitised(
        url,
        dp_id,
        std::time::Duration::from_secs(managed.heartbeat_interval_secs),
        heartbeat::MtlsBundle {
            ca_cert_path: managed_bundle::ca_cert_path(&managed.mtls_dir),
            client_cert_path: managed_bundle::client_cert_path(&managed.mtls_dir),
            client_key_path: managed_bundle::client_key_path(&managed.mtls_dir),
            extra_ca_pem,
        },
    ))
}

/// Register all bridge-backed provider implementations on a fresh
/// Hub. The Hub is created once at startup; future dynamic reload
/// lands behind the same `register()` call.
///
/// Jina is intentionally NOT registered: per #213 Phase 2 Jina is
/// exposed only via `/v1/rerank`, which is a verbatim HTTP forward
/// (`aisix-proxy::rerank`) and bypasses the Bridge trait entirely.
///
/// Cohere chat is served by the `Adapter::Openai` family bridge —
/// cp-api stores Cohere's PK with `adapter: "openai"` and `api_base`
/// pointing at `https://api.cohere.com/compatibility/v1` (per
/// <https://docs.cohere.com/reference/chat>). Cohere's `/v1/rerank`
/// native surface is keyed off `Model.provider == "cohere"` in
/// `crates/aisix-proxy/src/rerank.rs` and bypasses the Bridge.
/// Translate the `upstream:` config block into the gateway's client
/// settings. Every duration treats `0` as "leave this knob off".
///
/// Fails when `upstream.tls` names a file that cannot be read or does
/// not hold the PEM it claims to — the boot is where an operator can
/// still act on that, and it is a far better signal than the generic
/// `UnknownIssuer` transport error the misconfiguration otherwise
/// produces on every upstream call.
fn upstream_http_config(
    cfg: &aisix_core::config::UpstreamConfig,
) -> anyhow::Result<UpstreamHttpConfig> {
    fn ms(v: u64) -> Option<Duration> {
        (v > 0).then(|| Duration::from_millis(v))
    }
    fn secs(v: u64) -> Option<Duration> {
        (v > 0).then(|| Duration::from_secs(v))
    }
    let tls =
        aisix_gateway::TlsSettings::load_upstream(&cfg.tls).map_err(|e| anyhow::anyhow!("{e}"))?;
    if !tls.verify {
        tracing::warn!(
            "upstream.tls.verify is false: upstream certificates are NOT checked, so any \
             peer able to intercept the connection can read and rewrite prompts, responses, \
             and upstream API keys"
        );
    }
    Ok(UpstreamHttpConfig {
        connect_timeout: ms(cfg.connect_timeout_ms),
        tcp_keepalive: secs(cfg.tcp_keepalive_secs),
        tcp_keepalive_interval: secs(cfg.tcp_keepalive_interval_secs),
        tcp_keepalive_retries: (cfg.tcp_keepalive_retries > 0).then_some(cfg.tcp_keepalive_retries),
        pool_idle_timeout: secs(cfg.pool_idle_timeout_secs),
        pool_max_idle_per_host: cfg.pool_max_idle_per_host,
        tls,
    })
}

fn build_hub() -> Hub {
    let hub = Hub::new();

    // ─── Family bridges (closed 5-value Adapter enum) ────────────────
    //
    // Catches every catalog vendor whose `ProviderKey.adapter` matches
    // one of these. Any new long-tail OpenAI-compat vendor cp-api
    // admits (xai, openrouter, cerebras, moonshotai, …) routes here
    // through `Hub::dispatch_two_tier` without a DP code change.
    //
    // CUTOVER CAUTION (non-openai families): cp-api admits
    // `google-vertex`, `azure`, `amazon-bedrock` Provider Keys via
    // its adapter_map (#302 Phase B). The Vertex / Azure / Bedrock
    // bridges below are functional implementations (Phases E/F/G).
    hub.register_family(Adapter::Openai, Arc::new(OpenAiBridge::new()));
    hub.register_family(Adapter::Anthropic, Arc::new(AnthropicBridge::new()));
    hub.register_family(Adapter::Vertex, Arc::new(VertexBridge::new()));
    hub.register_family(Adapter::AzureOpenai, Arc::new(AzureOpenAiBridge::new()));
    hub.register_family(Adapter::Bedrock, Arc::new(BedrockBridge::new()));

    // ─── Specialized vendor bridges ─────────────────────────────────
    //
    // `openai` and `anthropic` are the two canonical vendors with a
    // dedicated specialized bridge, so a ProviderKey whose `provider`
    // is exactly `"openai"`/`"anthropic"` resolves through the
    // specialized tier of `dispatch_two_tier`. Long-tail OpenAI-compat
    // vendors (xai, openrouter, groq, deepseek, …) carry `adapter:
    // openai` and resolve through the family tier above instead.
    hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
    hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));

    hub
}

/// The two moments a listener has to tell apart during a shutdown.
///
/// `retire` flips when the drain STARTS (SIGTERM): open connections are
/// told to stop taking new work while the listener KEEPS accepting,
/// because a balancer only learns about the `/readyz` 503 on its next
/// probe and refusing everything it routes in between is the failure a
/// graceful shutdown exists to avoid. `cancel` flips when the drain is
/// OVER: stop accepting, and close what is left.
///
/// The two must stay separate signals. Collapsing them into one is the
/// same as having no HTTP/2 retirement signal at all, because the only
/// way to retire a connection would be to close the listener with it
/// (AISIX-Cloud#1395).
#[derive(Clone)]
struct ShutdownWatch {
    retire: watch::Receiver<bool>,
    cancel: watch::Receiver<bool>,
}

impl ShutdownWatch {
    /// Resolves once `rx` is true — immediately when it was already true
    /// before this connection was accepted, which is the case for every
    /// connection accepted during a drain. `Receiver::changed` would
    /// wait for the NEXT flip and so never return for those.
    ///
    /// A dropped sender resolves too: the process is going away, and
    /// "retire now" is the safe reading of that.
    async fn signalled(rx: &mut watch::Receiver<bool>) {
        let _ = rx.wait_for(|flag| *flag).await;
    }

    /// Whichever comes first. `cancel` belongs here because it can flip
    /// without `retire` ever flipping: a failure elsewhere in the
    /// process cancels it without a drain.
    async fn retire_or_cancel(&mut self) {
        tokio::select! {
            _ = Self::signalled(&mut self.retire) => {}
            _ = Self::signalled(&mut self.cancel) => {}
        }
    }

    async fn cancelled(&mut self) {
        Self::signalled(&mut self.cancel).await;
    }
}

/// The `downstream.*` timeouts an accepted connection is served under;
/// `None` is off.
#[derive(Clone, Copy, Default)]
struct DownstreamTimeouts {
    idle: Option<Duration>,
    write_stall: Option<Duration>,
}

impl From<&aisix_core::DownstreamConfig> for DownstreamTimeouts {
    fn from(cfg: &aisix_core::DownstreamConfig) -> Self {
        let secs = |s: u64| (s > 0).then(|| Duration::from_secs(s));
        Self {
            idle: secs(cfg.idle_timeout_secs),
            write_stall: secs(cfg.write_stall_timeout_secs),
        }
    }
}

/// Which HTTP version an accepted connection settled on.
///
/// The gateway decides this itself rather than leaving it to
/// `hyper_util`'s auto builder, because the version decides which
/// retirement signal the connection can be handed and the auto
/// connection does not report which version it negotiated. Its
/// `graceful_shutdown` is version-blind, and on an HTTP/1.1 connection
/// it means "close as soon as idle" — the server-initiated close of a
/// pooled connection that AISIX-Cloud#1394 ruled out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Downstream {
    Http1,
    Http2,
}

/// Holds a connection's slot in [`LivezState::open_connections`] for as
/// long as the connection's task runs.
///
/// The count is what separates work the gateway had already taken on
/// from traffic still being routed at it during a drain: a pooled
/// connection sitting idle carries no in-flight request, so a count that
/// stays up while `in_flight` falls is how an operator sees that the
/// balancer has not stopped routing here yet (AISIX-Cloud#1394).
struct ConnectionGuard(std::sync::Arc<aisix_proxy::LivezState>);

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.0.connection_closed();
    }
}

/// Replays the bytes the version sniff had to consume, so hyper still
/// sees the connection from byte zero.
struct Rewind<I> {
    prefix: Vec<u8>,
    replayed: usize,
    inner: I,
}

impl<I> Rewind<I> {
    fn new(prefix: Vec<u8>, inner: I) -> Self {
        Self {
            prefix,
            replayed: 0,
            inner,
        }
    }
}

impl<I: tokio::io::AsyncRead + Unpin> tokio::io::AsyncRead for Rewind<I> {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        let me = &mut *self;
        if me.replayed < me.prefix.len() && buf.remaining() > 0 {
            let n = (me.prefix.len() - me.replayed).min(buf.remaining());
            buf.put_slice(&me.prefix[me.replayed..me.replayed + n]);
            me.replayed += n;
            if me.replayed == me.prefix.len() {
                // Held for the connection's lifetime otherwise.
                me.prefix = Vec::new();
                me.replayed = 0;
            }
            return std::task::Poll::Ready(Ok(()));
        }
        std::pin::Pin::new(&mut me.inner).poll_read(cx, buf)
    }
}

impl<I: tokio::io::AsyncWrite + Unpin> tokio::io::AsyncWrite for Rewind<I> {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        std::pin::Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::pin::Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::pin::Pin::new(&mut self.inner).poll_shutdown(cx)
    }

    fn poll_write_vectored(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        bufs: &[std::io::IoSlice<'_>],
    ) -> std::task::Poll<std::io::Result<usize>> {
        std::pin::Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

/// RFC 9113 §3.4: what every HTTP/2 client sends first.
const HTTP2_PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";

/// Read enough of a plaintext connection to tell HTTP/2 from HTTP/1.1,
/// and hand back a stream that still starts at byte zero.
///
/// Four bytes settle it: RFC 9113 §3.4 reserves the `PRI` method for the
/// client connection preface precisely so that no HTTP/1 request can
/// begin with it. `hyper_util` reads the same bytes one layer down and
/// keeps the answer to itself. An HTTP/2 connection then owes the rest of
/// the preface within the same deadline.
///
/// A TLS listener never reaches here — ALPN has already answered.
async fn sniff_downstream_version<I: tokio::io::AsyncRead + Unpin>(
    stream: I,
    deadline: tokio::time::Instant,
) -> std::io::Result<(Downstream, Rewind<I>)> {
    const PREFACE_HEAD: &[u8] = b"PRI ";

    let stream = first_bytes(stream, PREFACE_HEAD.len(), deadline).await?;
    if stream.prefix != PREFACE_HEAD {
        return Ok((Downstream::Http1, stream));
    }
    let Rewind { prefix, inner, .. } = stream;
    let mut stream = first_bytes(inner, HTTP2_PREFACE.len() - prefix.len(), deadline).await?;
    stream.prefix.splice(..0, prefix);
    Ok((Downstream::Http2, stream))
}

/// Wait until `deadline` for the first `len` bytes of a connection, or its
/// end, and hand back a stream that still starts at them.
///
/// Bounded because this read happens BEFORE hyper has a connection to arm
/// its own timer on, and hyper's version read has no timer of its own:
/// without it a peer that connects and then says nothing holds its slot
/// until the platform reclaims the socket (AISIX-Cloud#1126).
async fn first_bytes<I: tokio::io::AsyncRead + Unpin>(
    mut stream: I,
    len: usize,
    deadline: tokio::time::Instant,
) -> std::io::Result<Rewind<I>> {
    use tokio::io::AsyncReadExt;

    let mut head = vec![0u8; len];
    let mut filled = 0;
    let read = async {
        while filled < head.len() {
            match stream.read(&mut head[filled..]).await? {
                0 => break,
                n => filled += n,
            }
        }
        Ok::<(), std::io::Error>(())
    };
    tokio::time::timeout_at(deadline, read)
        .await
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "downstream opened a connection and did not start a request",
            )
        })??;
    head.truncate(filled);
    Ok(Rewind::new(head, stream))
}

/// A dual-stack (`[::]`) listener reports an IPv4 client as
/// `::ffff:a.b.c.d`, which no IPv4 CIDR contains. Every consumer of the
/// connection's peer — `trusted_proxies`, `allowed_cidrs`, source
/// allowlists, hash routing, the reported client address — reads it
/// through `ConnectInfo`, so it is normalised once, here.
fn canonical_peer(peer: std::net::SocketAddr) -> std::net::SocketAddr {
    std::net::SocketAddr::new(peer.ip().to_canonical(), peer.port())
}

/// The peers allowed to open a proxy-listener connection with a PROXY
/// header: `proxy.real_ip.trusted_proxies`. Only the proxy listeners carry
/// one; the admin, metrics and debug listeners never read a header.
type ProxyProtocolTrust = std::sync::Arc<[ipnet::IpNet]>;

/// Read the PROXY header a connection may open with, bounded by the same
/// first-bytes window as the version sniff. Returns the peer to attribute
/// the connection to and the stream positioned at the byte after the
/// header, or `None` once the connection has been refused and logged.
async fn read_proxy_header(
    mut stream: DownstreamIo,
    socket_peer: std::net::SocketAddr,
    trusted: &[ipnet::IpNet],
    timeout: Option<Duration>,
    label: &'static str,
) -> Option<(std::net::SocketAddr, Rewind<DownstreamIo>)> {
    let read = proxy_protocol::read(&mut stream, socket_peer, trusted, timeout).await;
    match read {
        Ok((peer, replay)) => Some((peer, Rewind::new(replay, stream))),
        Err(proxy_protocol::Refused::Untrusted) => {
            tracing::warn!(
                label,
                peer = %socket_peer,
                "PROXY protocol header from a peer outside proxy.real_ip.trusted_proxies; \
                 closing the connection"
            );
            None
        }
        Err(proxy_protocol::Refused::Malformed(reason)) => {
            tracing::warn!(
                label,
                peer = %socket_peer,
                reason,
                "malformed PROXY protocol header; closing the connection"
            );
            None
        }
        Err(proxy_protocol::Refused::Io(e)) => {
            tracing::debug!(label, error = %e, "reading the connection's first bytes failed");
            None
        }
    }
}

/// How often the boot path repeats the "still waiting for a configuration"
/// line while the proxy listener is held closed.
const FIRST_CONFIG_WAIT_LOG_INTERVAL: Duration = Duration::from_secs(10);

/// Reports reads of secrets, to the metrics once the registry exists.
struct SecretEvents {
    metrics: Arc<std::sync::OnceLock<Arc<Metrics>>>,
    config_status: ConfigStatus,
}

impl aisix_secrets::SecretObserver for SecretEvents {
    fn fetched(&self, store: &str, result: &'static str) {
        if let Some(metrics) = self.metrics.get() {
            metrics.record_secret_fetch(store, result);
        }
    }

    fn failing(&self, store: &str, count: usize) {
        if let Some(metrics) = self.metrics.get() {
            metrics.set_secret_references_failing(store, count);
        }
    }

    fn applied(&self) {
        self.config_status.commit_build_rejections();
    }
}

/// Hold the boot path until the gateway has applied a configuration, so the
/// proxy listener never binds on an instance that has nothing to serve. A
/// platform that reads "the TCP port accepts" as "this instance is ready"
/// otherwise routes client traffic to a gateway whose first configuration
/// read is still in flight, and every request is rejected as an unknown API
/// key.
///
/// File mode has read its file boot-fatally before this point and waits only
/// for the supervisor's first apply of it; an etcd boot seeded from the
/// on-disk snapshot cache has applied that snapshot before the watch task is
/// spawned. A cold etcd boot is the only one that waits on its source, and it waits
/// indefinitely — the watch supervisor owns the retry loop and its backoff,
/// and `/status/ready` on the metrics listener answers 503 throughout.
///
/// Returns `false` once shutdown has started, in which case the proxy listener
/// is never bound at all. `retire` is what SIGTERM flips; `cancel` only follows
/// after the drain window, so waiting on `cancel` alone would let a
/// configuration landing mid-drain open a fresh listener on an instance that is
/// already terminating.
async fn await_first_config(
    config_status: &ConfigStatus,
    cancel: &mut watch::Receiver<bool>,
    retire: &mut watch::Receiver<bool>,
    proxy_addr: &str,
) -> bool {
    if config_status.is_ready() {
        return true;
    }
    tracing::info!(
        addr = %proxy_addr,
        "waiting for the first configuration before binding the proxy listener",
    );
    let applied = config_status.wait_until_applied();
    tokio::pin!(applied);
    // First tick one interval in, not immediately: a cold etcd boot reaches
    // this a few milliseconds before its first `load_all` returns, and a
    // warning that fires on every healthy boot is one operators learn to
    // filter out. The INFO line above already records that the wait started.
    let mut ticker = tokio::time::interval_at(
        tokio::time::Instant::now() + FIRST_CONFIG_WAIT_LOG_INTERVAL,
        FIRST_CONFIG_WAIT_LOG_INTERVAL,
    );
    loop {
        // `biased` so a configuration arriving in the same wakeup as a
        // shutdown signal cannot win the race and open a listener the
        // shutdown coordinator is already tearing down.
        tokio::select! {
            biased;
            _ = retire.wait_for(|draining| *draining) => {
                tracing::info!(
                    addr = %proxy_addr,
                    "shutdown started before the first configuration was applied — \
                     proxy listener never bound",
                );
                return false;
            }
            _ = cancel.wait_for(|cancelled| *cancelled) => {
                tracing::info!(
                    addr = %proxy_addr,
                    "cancelled before the first configuration was applied — \
                     proxy listener never bound",
                );
                return false;
            }
            _ = &mut applied => {
                tracing::info!(
                    addr = %proxy_addr,
                    "first configuration applied",
                );
                return true;
            }
            _ = ticker.tick() => {
                tracing::warn!(
                    addr = %proxy_addr,
                    "proxy listener still not bound: no configuration has been applied yet",
                );
            }
        }
    }
}

/// Serve `router` on `addr`, choosing HTTPS when `tls` is configured and
/// plain HTTP otherwise. Wired for #473: `proxy.tls` / `admin.tls` were
/// parsed but never reached the listener, so the documented config
/// silently served plain HTTP.
///
/// The gateway runs its own accept loop rather than `axum::serve` or
/// `axum_server`. Two things it has to do are not reachable through
/// either: applying `downstream.idle_timeout_secs` needs the hyper
/// connection builder (AISIX-Cloud#1126), which `axum::serve` does not
/// expose; and retiring a connection WITHOUT closing the listener needs
/// the connection future (AISIX-Cloud#1395), which `axum_server` owns
/// internally and only retires together with the listener.
///
/// This is the single-listener form behind the admin, metrics and debug
/// surfaces. It takes a socket the boot path has already bound, and logs its
/// own failure: the task it runs in is not joined before shutdown.
async fn serve_http(
    listener: std::net::TcpListener,
    addr: std::net::SocketAddr,
    router: axum::Router,
    tls: Option<aisix_core::TlsConfig>,
    timeouts: DownstreamTimeouts,
    shutdown: ShutdownWatch,
    label: &'static str,
) -> anyhow::Result<()> {
    let served = async {
        let tls = match tls {
            Some(tls) => Some(downstream_tls_acceptor(&tls, &format!("{label}.tls")).await?),
            None => None,
        };
        log_listening(addr, label, tls.is_some());
        accept_loop(
            listener, router, tls, timeouts, shutdown, label, None, None, None,
        )
        .await
    }
    .await;
    if let Err(error) = &served {
        tracing::error!(%error, %addr, label, "listener stopped");
    }
    served
}

fn log_listening(addr: std::net::SocketAddr, label: &'static str, tls: bool) {
    if tls {
        tracing::info!(%addr, label, "aisix listening (https)");
    } else {
        tracing::info!(%addr, label, "aisix listening (http)");
    }
}

/// One listener to bind: its address, its optional TLS material, and the
/// configuration path that material was written at.
struct ListenerBind {
    addr: std::net::SocketAddr,
    tls: Option<aisix_core::TlsConfig>,
    tls_field: String,
}

/// Serve `router` on every listener in `binds`, each with its own
/// optional TLS, until the drain ends. This is the proxy's; the admin,
/// metrics and debug surfaces go through [`serve_http`] instead.
///
/// One router and one application state across the set, so which port a
/// request arrived on changes nothing but the scheme — that is what lets
/// a deployment answer HTTPS and plaintext HTTP at the same time
/// (`proxy.listeners`, AISIX-Cloud#1662).
///
/// Serving is thread-per-core: `workers` independent threads, each with its
/// own runtime and its own `SO_REUSEPORT` listener on every address. A
/// connection is accepted, read, dispatched, and answered on one thread,
/// and the upstream call it makes runs on that thread's own connection pool
/// (see `upstream_tls::mark_worker_thread`), so a request costs no
/// cross-thread handoff, wakeup or context switch.
///
/// The kernel decides which listener gets each connection, hashing the
/// 4-tuple. That spreads evenly across many client connections and
/// unevenly across few.
///
/// Each worker holds `max_connections` client connections at the most (see
/// [`connection_limit`]).
#[allow(clippy::too_many_arguments)]
async fn serve_listeners(
    binds: Vec<ListenerBind>,
    router: axum::Router,
    timeouts: DownstreamTimeouts,
    shutdown: ShutdownWatch,
    label: &'static str,
    workers: usize,
    max_connections: usize,
    drain: Option<std::sync::Arc<aisix_proxy::LivezState>>,
    proxy_protocol: Option<ProxyProtocolTrust>,
) -> anyhow::Result<()> {
    // Resolved before binding so a bad cert path still fails with the
    // same error it always did, before a port is taken.
    let mut resolved = Vec::with_capacity(binds.len());
    for bind in binds {
        let tls = match bind.tls {
            Some(tls) => Some(downstream_tls_acceptor(&tls, &bind.tls_field).await?),
            None => None,
        };
        resolved.push((bind.addr, tls));
    }

    // An address someone else already holds has to stay a loud boot
    // failure. Every socket on a `SO_REUSEPORT` address has to set the
    // option, so a socket that does not set it fails to bind exactly
    // when something else is there — which is the check the worker
    // sockets below deliberately give up, since they must co-bind with
    // each other. Without this a second gateway would start silently
    // and split traffic with the first.
    for (addr, _) in &resolved {
        drop(
            std::net::TcpListener::bind(addr)
                .map_err(|e| anyhow::anyhow!("{label} listener bind {addr} failed: {e}"))?,
        );
    }

    // Every listener is bound before any worker spawns, so a bind
    // failure — fd exhaustion on the last socket included — aborts
    // startup before a single connection is accepted. A worker gets one
    // socket per configured address, so the worker count is the thread
    // count whatever the listener set is, and the kernel still spreads each
    // address's connections across the workers.
    let mut per_worker: Vec<Vec<WorkerListener>> = Vec::with_capacity(workers);
    for _ in 0..workers {
        let mut mine = Vec::with_capacity(resolved.len());
        for (addr, tls) in &resolved {
            let listener = bind_reuseport_listener(*addr)
                .map_err(|e| anyhow::anyhow!("{label} listener bind {addr} failed: {e}"))?;
            mine.push(WorkerListener {
                addr: *addr,
                listener,
                tls: tls.clone(),
            });
        }
        per_worker.push(mine);
    }

    #[cfg(unix)]
    connection_limit::warn_if_files_run_out_first(max_connections, workers);
    let numbers: Vec<_> = (0..workers)
        .map(|worker| aisix_obs::connections::register(worker, max_connections as u64))
        .collect();
    tokio::spawn(connection_limit::report(numbers.clone()));

    // One slot per worker so no worker blocks reporting its exit.
    let (exit_tx, exit_rx) = std::sync::mpsc::sync_channel::<anyhow::Result<()>>(workers);
    let all_served = std::sync::Arc::new(tokio::sync::Barrier::new(workers));
    for ((worker, listeners), numbers) in per_worker.into_iter().enumerate().zip(numbers) {
        let router = router.clone();
        let limit = ConnectionLimit::new(max_connections, numbers);
        let shutdown = shutdown.clone();
        let exit_tx = exit_tx.clone();
        let all_served = all_served.clone();
        // Every worker raises and lowers the same process-wide count, so
        // the drain heartbeat reports the listener as a whole rather than
        // whichever worker happened to accept.
        let drain = drain.clone();
        let proxy_protocol = proxy_protocol.clone();
        std::thread::Builder::new()
            // Tells the workers in `ps -T` / `top -H` from the control
            // runtime's `tokio-rt-worker` threads.
            .name(format!("tpc-{worker}"))
            .spawn(move || {
                let mut exit = WorkerExit {
                    tx: exit_tx,
                    worker,
                    outcome: None,
                };
                exit.outcome = Some(run_tpc_worker(
                    listeners,
                    router,
                    timeouts,
                    shutdown,
                    label,
                    worker,
                    limit,
                    drain,
                    proxy_protocol,
                    all_served,
                ));
            })?;
    }
    // Only the workers hold senders from here, so a `RecvError` means
    // every worker is gone.
    drop(exit_tx);

    // A graceful shutdown ends the workers together, but each drains its
    // own connections on its own clock — an idle worker is done at once
    // while a sibling may hold an in-flight stream for minutes. A done
    // worker waits for the slowest before it drops its runtime (see
    // `run_tpc_worker`), and this waits for every worker, so the fastest
    // drain cannot end the process under the slowest. Everything else
    // stays immediately fatal: an accept loop failing, a panic unwinding,
    // or a worker stopping without a shutdown signal has to bring the
    // process down rather than leave it serving on fewer listeners than
    // it reported binding.
    let shutdown_seen = shutdown.cancel;
    tokio::task::spawn_blocking(move || {
        for _ in 0..workers {
            match exit_rx.recv() {
                Ok(Ok(())) if *shutdown_seen.borrow() => {}
                Ok(Ok(())) => {
                    return Err(anyhow::anyhow!(
                        "a proxy worker stopped serving without a shutdown signal"
                    ));
                }
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    return Err(anyhow::anyhow!("a proxy worker exited without reporting"));
                }
            }
        }
        Ok(())
    })
    .await?
}

/// Wait for every listener task, surfacing the FIRST failure rather than
/// the first task in order.
///
/// A listener that fails on its own — a panic, or an accept loop that
/// returns `Err` — has to bring the process down, exactly as it did when
/// there was one. Awaiting the handles in order would hold that failure
/// until the listener ahead of it finished, which is at shutdown: the
/// gateway would go on answering `/livez` while one of its ports had
/// silently stopped accepting.
async fn join_listeners(
    mut serving: tokio::task::JoinSet<anyhow::Result<()>>,
    label: &'static str,
) -> anyhow::Result<()> {
    while let Some(joined) = serving.join_next().await {
        match joined {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e),
            Err(e) => return Err(anyhow::anyhow!("{label} listener task join error: {e}")),
        }
    }
    Ok(())
}

/// Build the downstream TLS acceptor from the configured PEM files.
///
/// `field` is the configuration path the material came from —
/// `proxy.listeners[1].tls` rather than a generic `proxy.tls`, so a cert
/// that will not load names the field the operator actually wrote.
///
/// ALPN offers `h2` ahead of `http/1.1`, which is what the gateway has
/// always advertised — a downstream that prefers HTTP/2 has to keep
/// getting it. (#535/#536 guard the dp-manager's REST *clients* against
/// negotiating h2; this is the server side, and it does offer it.)
async fn downstream_tls_acceptor(
    tls: &aisix_core::TlsConfig,
    field: &str,
) -> anyhow::Result<tokio_rustls::TlsAcceptor> {
    let failed = |e: String| {
        anyhow::anyhow!(
            "{field}: failed to load cert_file={:?} / key_file={:?}: {e}",
            tls.cert_file,
            tls.key_file,
        )
    };

    let cert_pem = tokio::fs::read(&tls.cert_file)
        .await
        .map_err(|e| failed(e.to_string()))?;
    let key_pem = tokio::fs::read(&tls.key_file)
        .await
        .map_err(|e| failed(e.to_string()))?;

    let certs = rustls_pemfile::certs(&mut cert_pem.as_slice())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| failed(e.to_string()))?;
    let key = rustls_pemfile::private_key(&mut key_pem.as_slice())
        .map_err(|e| failed(e.to_string()))?
        .ok_or_else(|| failed("no private key in key_file".to_string()))?;

    let policy = aisix_gateway::tls_policy::TlsPolicy::for_listener(field, tls)
        .map_err(|e| anyhow::anyhow!(e))?;
    let mut config = rustls::ServerConfig::builder_with_provider(
        policy.provider_arc(tls.post_quantum_key_exchange),
    )
    .with_safe_default_protocol_versions()
    .map_err(|e| failed(e.to_string()))?
    .with_no_client_auth()
    .with_single_cert(certs, key)
    .map_err(|e| failed(e.to_string()))?;
    aisix_gateway::tls_policy::require_fips(field, config.fips())
        .map_err(|e| anyhow::anyhow!(e))?;
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(config)))
}

/// Canonical TLS protocol version string for access logging (`#1496`).
fn tls_protocol_label(version: rustls::ProtocolVersion) -> &'static str {
    match version {
        rustls::ProtocolVersion::TLSv1_3 => "TLSv1.3",
        rustls::ProtocolVersion::TLSv1_2 => "TLSv1.2",
        rustls::ProtocolVersion::TLSv1_1 => "TLSv1.1",
        rustls::ProtocolVersion::TLSv1_0 => "TLSv1.0",
        rustls::ProtocolVersion::SSLv3 => "SSLv3",
        rustls::ProtocolVersion::SSLv2 => "SSLv2",
        rustls::ProtocolVersion::DTLSv1_0 => "DTLSv1.0",
        rustls::ProtocolVersion::DTLSv1_2 => "DTLSv1.2",
        rustls::ProtocolVersion::DTLSv1_3 => "DTLSv1.3",
        _ => "unknown",
    }
}

/// Canonical IANA/rustls key-exchange group string for access logging (`#1496`).
fn tls_group_label(group: rustls::NamedGroup) -> Option<&'static str> {
    match group {
        rustls::NamedGroup::X25519MLKEM768 => Some("X25519MLKEM768"),
        rustls::NamedGroup::secp256r1MLKEM768 => Some("secp256r1MLKEM768"),
        rustls::NamedGroup::MLKEM512 => Some("MLKEM512"),
        rustls::NamedGroup::MLKEM768 => Some("MLKEM768"),
        rustls::NamedGroup::MLKEM1024 => Some("MLKEM1024"),
        rustls::NamedGroup::X25519 => Some("X25519"),
        rustls::NamedGroup::X448 => Some("X448"),
        rustls::NamedGroup::secp256r1 => Some("secp256r1"),
        rustls::NamedGroup::secp384r1 => Some("secp384r1"),
        rustls::NamedGroup::secp521r1 => Some("secp521r1"),
        rustls::NamedGroup::FFDHE2048 => Some("FFDHE2048"),
        rustls::NamedGroup::FFDHE3072 => Some("FFDHE3072"),
        rustls::NamedGroup::FFDHE4096 => Some("FFDHE4096"),
        rustls::NamedGroup::FFDHE6144 => Some("FFDHE6144"),
        rustls::NamedGroup::FFDHE8192 => Some("FFDHE8192"),
        _ => None,
    }
}

/// Extract negotiated TLS protocol version and key-exchange group from an
/// accepted downstream TLS connection.
fn downstream_tls_info(conn: &rustls::ServerConnection) -> Option<aisix_proxy::DownstreamTlsInfo> {
    let protocol = tls_protocol_label(conn.protocol_version()?);
    let group = conn
        .negotiated_key_exchange_group()
        .and_then(|g| tls_group_label(g.name()));
    Some(aisix_proxy::DownstreamTlsInfo { protocol, group })
}

/// How long a newly accepted connection may take to send its first request
/// head (the PROXY header included, if any) or HTTP/2 preface, or
/// `downstream.idle_timeout_secs` when that is shorter. A connection that
/// has not made a request holds a slot and nothing else; the bound is the
/// common server default for a request head. Nothing here applies after the
/// first request: an established connection stays the client's to close.
const FIRST_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// How long a TLS listener waits for a client to complete its handshake.
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(60);

/// How long a listener that has stopped accepting waits for connections
/// with no request in flight. It covers the longest a new connection can
/// legitimately take to its first request (the ClientHello, the TLS
/// handshake and the first request each have their own bound), so what is
/// left after it is a connection that has been told to close and whose
/// client does not.
const CONNECTION_DRAIN_TIMEOUT: Duration = Duration::from_secs(180);

/// Raise the open-file limit to the most this process may have. Failing to
/// leaves the gateway serving under the limit it was started with.
#[cfg(unix)]
fn raise_open_file_limit() {
    use aisix_core::fd_limit;
    let shown = |limit: Option<u64>| limit.map_or_else(|| "unlimited".into(), |n| n.to_string());
    let before = shown(fd_limit::soft());
    match fd_limit::raise() {
        Ok(()) => tracing::info!(
            before = %before,
            after = %shown(fd_limit::soft()),
            "open-file limit set to the hard limit"
        ),
        Err(error) => tracing::warn!(
            %error,
            limit = %before,
            "could not raise the open-file limit; the gateway keeps the one it was started with"
        ),
    }
}

/// How often [`warn_out_of_file_descriptors`] repeats itself. Every worker's
/// listener fails to accept many times a second while descriptors are short.
#[cfg(unix)]
const OUT_OF_FDS_WARN_INTERVAL: Duration = Duration::from_secs(60);

/// Report an accept that failed for want of a file descriptor, which clients
/// see only as a gateway that does not respond. False for any other failure.
#[cfg(unix)]
fn warn_out_of_file_descriptors(label: &'static str, error: &std::io::Error) -> bool {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let cause = match error.raw_os_error() {
        Some(libc::EMFILE) => "the gateway process is out of file descriptors",
        Some(libc::ENFILE) => "the host is out of file descriptors",
        _ => return false,
    };
    let now = std::time::Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|p| p.into_inner());
    if last.is_some_and(|at| now.duration_since(at) < OUT_OF_FDS_WARN_INTERVAL) {
        return true;
    }
    *last = Some(now);
    drop(last);
    let limit = aisix_core::fd_limit::soft()
        .map_or_else(|| "unlimited".to_string(), |limit| limit.to_string());
    tracing::warn!(
        label,
        %error,
        limit = %limit,
        "cannot accept new connections: {cause}; raise the open-file limit (nofile) or lower the \
         number of open connections"
    );
    true
}

/// Accept and serve on `listener` until the drain ends, then wait for
/// the connections still open to finish.
///
/// The single accept path for every listener the gateway binds — TLS and
/// plaintext, proxy and control surfaces. The per-listener differences are
/// all parameters, so a rule proved on one listener holds on all of them.
#[allow(clippy::too_many_arguments)]
async fn accept_loop(
    listener: std::net::TcpListener,
    router: axum::Router,
    tls: Option<tokio_rustls::TlsAcceptor>,
    timeouts: DownstreamTimeouts,
    mut shutdown: ShutdownWatch,
    label: &'static str,
    limit: Option<Arc<ConnectionLimit>>,
    drain: Option<std::sync::Arc<aisix_proxy::LivezState>>,
    proxy_protocol: Option<ProxyProtocolTrust>,
) -> anyhow::Result<()> {
    listener.set_nonblocking(true)?;
    let listener = tokio::net::TcpListener::from_std(listener)?;

    // The scheme this listener serves, for the SERVER span's `url.scheme`.
    let router = router.layer(axum::Extension(aisix_proxy::DownstreamScheme(
        if tls.is_some() { "https" } else { "http" },
    )));

    // ConnectInfo<SocketAddr> exposes the TCP peer — or the client a
    // trusted PROXY header names — to the proxy's real-ip resolver (#492).
    // Harmless for the admin listener, which ignores it.
    let make_service = router.into_make_service_with_connect_info::<std::net::SocketAddr>();

    // Close an accepted HTTP/1.1 connection that sits idle for
    // `idle_timeout`. hyper arms this timer only when it is waiting for a
    // request head, and it only waits for one once the previous response
    // has been fully written (`Conn::can_read_head` requires the read
    // half to be back at `Init`, which `try_keep_alive` reaches only when
    // reading *and* writing are done). So a slow model or a long SSE
    // stream is never interrupted — the timer covers exactly the
    // between-requests window.
    //
    // hyper defaults this to 30s but drops the default unless a timer is
    // installed, and axum does not install one — which is why the gateway
    // held idle connections forever before AISIX-Cloud#1126.
    //
    // An idle HTTP/2 connection is not closed by it: the client is asked
    // with a PING instead, and only one that is gone is closed
    // (`DownstreamIo::close_when_http2_peer_is_lost`). A connection's
    // first request is bounded separately, before either builder
    // (`first_bytes`) and in `serve_connection`.
    let mut http1 = hyper::server::conn::http1::Builder::new();
    if let Some(d) = timeouts.idle {
        http1
            .timer(hyper_util::rt::TokioTimer::new())
            .header_read_timeout(d);
    }

    // Every connection task holds a clone of the sender; the receiver
    // below completes once the last one is dropped. Cheaper than keeping
    // join handles, and it cannot leak one for a connection that already
    // ended.
    let (alive, mut all_connections_ended) = tokio::sync::mpsc::channel::<()>(1);

    loop {
        let accepted = tokio::select! {
            biased;
            _ = shutdown.cancelled() => {
                tracing::info!(label, "shutdown signal observed — stopping listener");
                break;
            }
            accepted = listener.accept() => accepted,
        };

        let (stream, peer) = match accepted {
            Ok((stream, peer)) => (stream, canonical_peer(peer)),
            // Transient: fd exhaustion, or a peer that vanished between
            // the SYN and the accept. Backing off keeps a listener that
            // cannot accept from spinning a core.
            Err(e) => {
                #[cfg(unix)]
                let reported = warn_out_of_file_descriptors(label, &e);
                #[cfg(not(unix))]
                let reported = false;
                if !reported {
                    tracing::debug!(label, error = %e, "accept failed");
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };

        // Nagle's algorithm holds a small segment back until the previous
        // one has been acknowledged. A short buffered answer leaves in a
        // single segment and never notices — which is why this is
        // invisible in the throughput benchmark — but a streamed one
        // writes a frame at a time, and a frame that lands while an
        // earlier one is still unacknowledged waits out the client's
        // delayed ACK (up to 40ms on Linux) before it leaves the box.
        // HTTP/2 control frames and the WebSocket surfaces run on the
        // same accepted socket and inherit the option. reqwest already
        // sets it on the upstream side.
        //
        // A failure fails that connection: on Linux the option carries no
        // socket-state precondition and cannot fail, and elsewhere it
        // reports a peer that has already gone away — a connection that
        // was not answerable regardless.
        if let Err(e) = stream.set_nodelay(true) {
            tracing::debug!(label, error = %e, "TCP_NODELAY failed; dropping connection");
            continue;
        }

        // Accepting is the only place either fact is observable, and
        // during a drain they are what separates work the gateway had
        // already taken on from traffic still being routed at it
        // (AISIX-Cloud#1394).
        //
        // Neither can tell a client apart from the platform, though:
        // `/livez` and `/readyz` are served on the proxy listener too,
        // and the probes keep arriving throughout the drain, each on its
        // own connection. So the count includes them and the accept line
        // does not claim to know who connected — the arrival line in
        // `record_request_telemetry` knows the path and is where that
        // judgement is made. This line covers what the arrival line
        // cannot: a connection opened and never used.
        //
        // `drain` is `None` for the admin and metrics listeners, which
        // are control surfaces nothing routes client traffic to.
        let counted = drain.as_ref().map(|drain| {
            drain.connection_opened();
            if drain.is_shutting_down() {
                tracing::info!(
                    peer = %peer,
                    open_connections = drain.open_connections(),
                    "accepted a new downstream connection while draining"
                );
            }
            ConnectionGuard(drain.clone())
        });

        let limited = limit.as_ref().map(|limit| limit.accept());
        let connection = limited.as_ref().map(|socket| socket.connection().clone());
        let stream = DownstreamIo::new(stream, timeouts.write_stall, limited);
        let alive = alive.clone();
        let shutdown = shutdown.clone();
        let http1 = http1.clone();
        let tls = tls.clone();
        let make_service = make_service.clone();
        let proxy_protocol = proxy_protocol.clone();
        let limited = connection.clone();
        let served = async move {
            let _alive = alive;
            let _counted = counted;
            // The PROXY header, the TLS handshake and the version read all
            // wait on the peer, so they belong to the connection's own
            // task: a client that stalls in any must not hold up the
            // accept loop.
            // One window covers the PROXY header and the first request head
            // (or the ClientHello) together, not one each. On a TLS listener
            // the handshake then has its own timeout, and the first request
            // after it a fresh window.
            let window = timeouts
                .idle
                .map_or(FIRST_REQUEST_TIMEOUT, |d| d.min(FIRST_REQUEST_TIMEOUT));
            let deadline = tokio::time::Instant::now() + window;
            let (peer, stream) = match proxy_protocol {
                None => (peer, Rewind::new(Vec::new(), stream)),
                Some(trusted) => {
                    match read_proxy_header(stream, peer, &trusted, Some(window), label).await {
                        Some((peer, stream)) => {
                            // Nothing of the first request has come yet.
                            if let Some(connection) =
                                connection.as_ref().filter(|_| stream.prefix.is_empty())
                            {
                                connection.awaits_first_request();
                            }
                            (canonical_peer(peer), stream)
                        }
                        None => return,
                    }
                }
            };
            // `SocketAddr` is `Connected` both for a bare peer address and
            // for axum's own `IncomingStream`, so the target type has to be
            // named or the make-service call is ambiguous.
            let service = match tower::ServiceExt::<std::net::SocketAddr>::oneshot(
                make_service,
                peer,
            )
            .await
            {
                Ok(service) => service,
                Err(never) => match never {},
            };
            match tls {
                Some(tls) => {
                    // The ClientHello is the connection's first bytes, so it
                    // owes them within the same window as a plaintext one;
                    // the handshake that follows has its own timeout.
                    let stream = match first_bytes(stream, 1, deadline).await {
                        Ok(stream) => stream,
                        Err(e) => {
                            tracing::debug!(label, error = %e, "reading the TLS handshake failed");
                            return;
                        }
                    };
                    let mut stream =
                        match tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, tls.accept(stream)).await
                        {
                            Ok(Ok(stream)) => stream,
                            Ok(Err(e)) => {
                                tracing::debug!(label, error = %e, "TLS handshake failed");
                                return;
                            }
                            Err(_) => {
                                tracing::debug!(label, "TLS handshake timed out");
                                return;
                            }
                        };
                    if let Some(connection) = &connection {
                        connection.awaits_first_request();
                    }
                    let conn = stream.get_ref().1;
                    let version = match conn.alpn_protocol() {
                        Some(proto) if proto == b"h2" => Downstream::Http2,
                        _ => Downstream::Http1,
                    };
                    let tls_info = downstream_tls_info(conn);
                    // ALPN has settled the version. A client that completes
                    // the handshake and then says nothing gets a fresh
                    // window for its first request, which hyper's own timer
                    // does not cover while `idle_timeout_secs` is unset (and
                    // h2 never does).
                    let first = match version {
                        Downstream::Http1 => 1,
                        Downstream::Http2 => {
                            let socket = &mut stream.get_mut().0.inner.inner;
                            socket.close_when_http2_peer_is_lost();
                            HTTP2_PREFACE.len()
                        }
                    };
                    let deadline = tokio::time::Instant::now() + window;
                    match first_bytes(stream, first, deadline).await {
                        Ok(stream) => {
                            serve_connection(
                                stream, version, service, tls_info, &http1, timeouts, deadline,
                                shutdown, connection, label,
                            )
                            .await;
                        }
                        Err(e) => {
                            tracing::debug!(label, error = %e, "reading the first request failed")
                        }
                    }
                }
                None => match sniff_downstream_version(stream, deadline).await {
                    Ok((version, mut stream)) => {
                        if version == Downstream::Http2 {
                            stream.inner.inner.close_when_http2_peer_is_lost();
                        }
                        serve_connection(
                            stream, version, service, None, &http1, timeouts, deadline, shutdown,
                            connection, label,
                        )
                        .await;
                    }
                    Err(e) => {
                        tracing::debug!(label, error = %e, "reading the request preface failed")
                    }
                },
            }
        };
        match limited {
            Some(connection) => {
                tokio::task::spawn_local(connection_limit::arrive(connection, Box::pin(served)));
            }
            None => {
                tokio::spawn(served);
            }
        }
    }

    // Refuse connections immediately rather than letting the ones the
    // kernel already queued hang: tokio accepts into that queue whether
    // or not this loop is still reading from it.
    drop(listener);

    // The drain has already run every in-flight request to completion, so
    // what is left here is idle pooled connections, which end as soon as
    // `serve_connection` hands them the cancel signal, and connections that
    // have not sent a request yet, which are served first and so are held
    // until their first-request window (or TLS handshake timeout) runs out.
    // A client that neither finishes nor goes away does not hold the exit
    // past `CONNECTION_DRAIN_TIMEOUT`; one with a request in flight does.
    drop(alive);
    let in_flight = || drain.as_ref().map_or(0, |drain| drain.in_flight());
    let mut waited = Duration::ZERO;
    while waited < CONNECTION_DRAIN_TIMEOUT {
        tokio::select! {
            _ = all_connections_ended.recv() => break,
            () = tokio::time::sleep(DRAIN_POLL_INTERVAL) => {}
        }
        if in_flight() == 0 {
            waited += DRAIN_POLL_INTERVAL;
        }
    }
    if waited >= CONNECTION_DRAIN_TIMEOUT {
        tracing::warn!(
            label,
            "connections with no request in flight did not close before the shutdown bound; \
             closing them"
        );
    }
    // A connection that upgraded ends its task at the 101, but its session
    // is still in flight (a Realtime WebSocket holds a drain guard until
    // it closes). The drain's own wait is over by now, so this one is what
    // keeps the listener — and, on the proxy, the worker runtime the
    // session runs on — up until such a session opened after the
    // drain ended has finished.
    while in_flight() > 0 {
        tokio::time::sleep(DRAIN_POLL_INTERVAL).await;
    }
    Ok(())
}

/// Serve one accepted connection to completion, giving it the retirement
/// signal its protocol can actually carry.
///
/// The two versions are dispatched here rather than left to
/// `hyper_util`'s auto builder because they retire at different moments,
/// and the difference is a deliberate one:
///
/// * **HTTP/2 is retired when the drain STARTS**, with GOAWAY. hyper
///   sends RFC 9113 §6.8's two-phase form — an advisory
///   `GOAWAY(2^31-1)`, a PING, then a second GOAWAY naming the last
///   stream it actually processed. The peer finishes the streams it had
///   already dispatched and opens no new ones, and nothing closes until
///   they are done, so there is no race with a request in flight. It is
///   the only in-band retirement signal h2 has: RFC 9113 §8.2.2 forbids
///   `Connection: close`, and before this the gateway had no way to send
///   one during a drain (AISIX-Cloud#1395).
/// * **HTTP/1.1 is retired in band**, by `Connection: close` on the
///   responses served during the drain
///   (`aisix_proxy::retire_connection`), and hears nothing here until
///   the drain ENDS. hyper retires an h1 connection by disabling
///   keep-alive, which closes an IDLE one at once — a server-initiated
///   close of a pooled connection, where a client dispatching onto it in
///   that same instant loses the request. AISIX-Cloud#1394 ruled that
///   out: a long connection is the client's to close, and the server's
///   job is only to say so.
///
/// `first_request_by` bounds an HTTP/1.1 connection's first request head;
/// hyper's own timer for it is the idle timeout, which is off by default.
///
/// `connection` is the connection as the worker's limit sees it: it hears of
/// every request, and says when the connection is to close.
#[allow(clippy::too_many_arguments)]
async fn serve_connection<I, S>(
    io: I,
    version: Downstream,
    service: S,
    tls_info: Option<aisix_proxy::DownstreamTlsInfo>,
    http1: &hyper::server::conn::http1::Builder,
    timeouts: DownstreamTimeouts,
    first_request_by: tokio::time::Instant,
    mut shutdown: ShutdownWatch,
    connection: Option<Arc<Connection>>,
    label: &'static str,
) where
    I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    S: tower::Service<
            axum::http::Request<hyper::body::Incoming>,
            Response = axum::http::Response<axum::body::Body>,
            Error = std::convert::Infallible,
        > + Clone
        + Send
        + 'static,
    S::Future: Send,
{
    let io = hyper_util::rt::TokioIo::new(io);
    let service = hyper_util::service::TowerToHyperService::new(service);
    let limited = connection.clone();
    let begin = move |req: &mut axum::http::Request<hyper::body::Incoming>| {
        if let Some(info) = tls_info {
            req.extensions_mut().insert(info);
        }
        let is_probe = matches!(req.uri().path(), "/livez" | "/readyz");
        let has_body = !hyper::body::Body::is_end_stream(req.body());
        let request = limited.as_ref().map(|c| c.request(is_probe, has_body));
        if let Some(over_limit) = request.as_ref().and_then(Request::over_limit) {
            req.extensions_mut().insert(over_limit);
        }
        request
    };
    let told_to_close = || {
        std::future::poll_fn(|_| {
            (connection.as_ref()).map_or(std::task::Poll::Pending, |c| c.poll_closing())
        })
    };

    let served = match version {
        Downstream::Http1 => {
            // `with_upgrades` keeps the WebSocket surfaces (`/v1/realtime`)
            // working: hyper cannot upgrade a connection it does not own.
            // hyper retires an h1 connection that has not read a request
            // yet by closing it on the spot, and on a TLS connection — or
            // a plaintext one whose request is still arriving — nothing
            // has been read at the moment the drain ends. That client is
            // owed an answer like any other (AISIX-Cloud#1394), so a
            // connection is retired only between requests, once it has
            // answered one: the request that arrives is served with
            // `Connection: close`. A connection that sends nothing never
            // gets here — `first_bytes` closes it in the accept loop — and
            // one whose first request head stalls is closed at
            // `first_request_by`. A pooled connection
            // idle when the drain ends is retired then, as before.
            //
            // Waiting for the answer is also what keeps an upgrade intact:
            // retiring a connection while its upgrade handler runs makes
            // hyper stamp `Connection: close` over the 101's `Connection:
            // upgrade`, which a WebSocket client rejects (RFC 6455 §4.1).
            // A 101 does not make the connection retirable — it is no
            // longer HTTP once upgraded.
            let (retirable_tx, mut retirable) = watch::channel(false);
            let retirable_tx = std::sync::Arc::new(retirable_tx);
            let requested = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let seen = requested.clone();
            let service = hyper::service::service_fn(move |mut req| {
                seen.store(true, std::sync::atomic::Ordering::Relaxed);
                retirable_tx.send_if_modified(|r| std::mem::replace(r, false));
                let mut request = begin(&mut req);
                let call = hyper::service::Service::call(&service, req);
                let retirable_tx = retirable_tx.clone();
                async move {
                    if request.as_ref().is_some_and(|r| r.joins_others) {
                        tokio::task::yield_now().await;
                    }
                    let response = answer(call.await, &mut request);
                    let has_place = request.as_ref().is_none_or(|r| r.has_place);
                    // The body keeps the request in progress until hyper has
                    // taken the last of it.
                    let mut response = response.map(|body| {
                        http_body_util::BodyExt::map_err(body, move |error| {
                            let _until_the_body_is_dropped = &request;
                            error
                        })
                    });
                    if response.status() != axum::http::StatusCode::SWITCHING_PROTOCOLS {
                        retirable_tx.send_if_modified(|r| !std::mem::replace(r, true));
                    }
                    if !has_place {
                        response.headers_mut().insert(
                            axum::http::header::CONNECTION,
                            axum::http::HeaderValue::from_static("close"),
                        );
                    }
                    Ok::<_, std::convert::Infallible>(response)
                }
            });
            let conn = http1.serve_connection(io, service).with_upgrades();
            tokio::pin!(conn);
            let mut retired = false;
            let mut first_request_due = true;
            loop {
                tokio::select! {
                    // A pooled connection whose next request is already
                    // buffered reads it before it can be retired.
                    biased;
                    served = conn.as_mut() => break served.map_err(|e| e.to_string()),
                    _ = async {
                        shutdown.cancelled().await;
                        let _ = retirable.wait_for(|r| *r).await;
                    }, if !retired => {
                        conn.as_mut().graceful_shutdown();
                        retired = true;
                    }
                    () = told_to_close(), if !retired => {
                        conn.as_mut().graceful_shutdown();
                        retired = true;
                    }
                    () = tokio::time::sleep_until(first_request_by), if first_request_due => {
                        if !requested.load(std::sync::atomic::Ordering::Relaxed) {
                            break Err("the first request head did not arrive in time".into());
                        }
                        first_request_due = false;
                    }
                }
            }
        }
        Downstream::Http2 => {
            if let Some(connection) = &connection {
                connection.speaks_http2();
            }
            // Needs h2 >= 0.4.14. A peer that answers our GOAWAY with one
            // of its own — Node's HTTP/2 client does, on any graceful
            // GOAWAY — sends `last_stream_id: 0`, because a client's
            // last-stream-id speaks only for server-PUSHED streams.
            // Before hyperium/h2#886 the server applied it to every
            // stream in the store, so the reciprocal frame reset each
            // request still running on the connection: the drain would
            // kill exactly the in-flight work it exists to protect.
            // Pinned by the `graceful-drain-h2` e2e spec, which fails
            // against 0.4.13.
            let service = hyper::service::service_fn(move |mut req| {
                let mut request = begin(&mut req);
                let call = hyper::service::Service::call(&service, req);
                async move {
                    let response = answer(call.await, &mut request);
                    Ok::<_, std::convert::Infallible>(
                        response.map(|body| StreamBody::new(body, request)),
                    )
                }
            });
            let mut http2 = hyper::server::conn::http2::Builder::new(StreamExecutor {
                write_stall: timeouts.write_stall,
                connection: connection.clone(),
            });
            http2
                .timer(hyper_util::rt::TokioTimer::new())
                .keep_alive_interval(downstream_io::HTTP2_PING_INTERVAL)
                .keep_alive_timeout(downstream_io::HTTP2_PING_TIMEOUT_UNUSED);
            let conn = http2.serve_connection(io, service);
            tokio::pin!(conn);
            let mut retired = false;
            loop {
                tokio::select! {
                    served = conn.as_mut() => break served.map_err(|e| e.to_string()),
                    _ = shutdown.retire_or_cancel(), if !retired => {
                        conn.as_mut().graceful_shutdown();
                        retired = true;
                    }
                    () = told_to_close(), if !retired => {
                        conn.as_mut().graceful_shutdown();
                        retired = true;
                    }
                }
            }
        }
    };

    if let Err(e) = served {
        // A downstream that hangs up mid-request lands here, which is
        // ordinary traffic rather than a fault.
        tracing::debug!(label, error = %e, "downstream connection ended");
    }
}

/// The response to `request`, which lasts as long as the connection if it is a
/// WebSocket session from here on.
fn answer(
    response: Result<axum::response::Response, std::convert::Infallible>,
    request: &mut Option<Request>,
) -> axum::response::Response {
    let Ok(response) = response;
    if response.status() == axum::http::StatusCode::SWITCHING_PROTOCOLS {
        if let Some(request) = request {
            request.upgraded();
        }
    }
    response
}

/// Reports a worker's exit exactly once, including when a panic unwinds
/// out of it and there is no return value to send.
struct WorkerExit {
    tx: std::sync::mpsc::SyncSender<anyhow::Result<()>>,
    worker: usize,
    outcome: Option<anyhow::Result<()>>,
}

impl Drop for WorkerExit {
    fn drop(&mut self) {
        let outcome = self.outcome.take().unwrap_or_else(|| {
            Err(anyhow::anyhow!(
                "proxy worker {} panicked; see the panic above",
                self.worker
            ))
        });
        let _ = self.tx.send(outcome);
    }
}

/// One thread-per-core worker: its own current-thread runtime, its own
/// listener, its own upstream connection pool for Provider Keys without
/// a connection override. Every other client pool is process-wide, so an
/// upstream connection this runtime drives may be serving a sibling's
/// request — which is why the runtime outlives its own drain.
#[allow(clippy::too_many_arguments)]
fn run_tpc_worker(
    listeners: Vec<WorkerListener>,
    router: axum::Router,
    timeouts: DownstreamTimeouts,
    shutdown: ShutdownWatch,
    label: &'static str,
    worker: usize,
    limit: Arc<ConnectionLimit>,
    drain: Option<std::sync::Arc<aisix_proxy::LivezState>>,
    proxy_protocol: Option<ProxyProtocolTrust>,
    all_served: std::sync::Arc<tokio::sync::Barrier>,
) -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    aisix_obs::memory::register_runtime(format!("tpc-{worker}"), rt.handle().clone());
    aisix_obs::metrics::mark_worker_thread();
    // Every dispatch from this thread now uses this thread's pool, so an
    // upstream response is read by the same runtime that is waiting for
    // it. Marked inside the worker because the marker is per thread.
    aisix_gateway::upstream_tls::mark_worker_thread();
    // Accepting, and connections that are new, see `connection_limit`.
    let arriving = tokio::task::LocalSet::new();
    let served = arriving.block_on(&rt, async move {
        // This worker's share of every configured listener, accepted
        // concurrently on its own runtime.
        let mut serving = tokio::task::JoinSet::new();
        for WorkerListener {
            addr,
            listener,
            tls,
        } in listeners
        {
            match tls {
                None => {
                    tracing::info!(%addr, label, worker, "aisix listening (http, thread-per-core)")
                }
                Some(_) => {
                    tracing::info!(%addr, label, worker, "aisix listening (https, thread-per-core)")
                }
            }
            let accepting = accept_loop(
                listener,
                router.clone(),
                tls,
                timeouts,
                shutdown.clone(),
                label,
                Some(limit.clone()),
                drain.clone(),
                proxy_protocol.clone(),
            );
            let alive = aisix_obs::memory::LocalTask::new();
            serving.spawn_local(async move {
                let _alive = alive;
                accepting.await
            });
        }
        let served = join_listeners(serving, label).await;
        // An upstream connection is driven by a task on the runtime of
        // the worker that opened it, and every process-wide client pool
        // (Provider Key overrides, the shared fallback, guardrail, MCP,
        // ...) hands that connection to whichever worker checks it out
        // next. Dropping this runtime would kill those tasks under a
        // sibling's request still in flight on them, which then fails
        // as "dispatch task is gone" and is retried — a duplicate
        // upstream call. So a drained worker keeps polling its runtime
        // until every worker has finished serving, and only then lets it
        // drop. A failure skips the wait: it ends the process anyway, and
        // a worker that stopped without a shutdown signal must be
        // reported rather than parked.
        if served.is_ok() && *shutdown.cancel.borrow() {
            all_served.wait().await;
            // A task a request spawned to emit its usage later runs on this
            // runtime; it would die with it. Every worker waits for all of
            // them, for the same shared-connection reason as above.
            if let Some(drain) = &drain {
                drain.finish_background().await;
            }
        }
        served
    });
    // As in `main`: no waiting for a lookup nobody wants any more.
    rt.shutdown_background();
    served
}

/// One thread-per-core worker's share of one configured listener.
struct WorkerListener {
    addr: std::net::SocketAddr,
    listener: std::net::TcpListener,
    tls: Option<tokio_rustls::TlsAcceptor>,
}

/// Pending connections each listening socket may queue; the kernel caps it at
/// `net.core.somaxconn`. A burst of new connections that outruns accept
/// overflows a short queue, and the client then waits out a SYN retransmit.
const LISTEN_BACKLOG: i32 = 4096;

/// A stream socket for `addr`, with the options `TcpListener::bind` sets.
fn listener_socket(addr: std::net::SocketAddr) -> std::io::Result<socket2::Socket> {
    let domain = if addr.is_ipv4() {
        socket2::Domain::IPV4
    } else {
        socket2::Domain::IPV6
    };
    let socket = socket2::Socket::new(domain, socket2::Type::STREAM, Some(socket2::Protocol::TCP))?;
    #[cfg(unix)]
    socket.set_reuse_address(true)?;
    Ok(socket)
}

fn bind_and_listen(
    socket: socket2::Socket,
    addr: std::net::SocketAddr,
) -> std::io::Result<std::net::TcpListener> {
    socket.bind(&addr.into())?;
    socket.listen(LISTEN_BACKLOG)?;
    Ok(socket.into())
}

/// `TcpListener::bind`, with [`LISTEN_BACKLOG`] in place of its short backlog.
fn bind_listener(addr: std::net::SocketAddr) -> std::io::Result<std::net::TcpListener> {
    bind_and_listen(listener_socket(addr)?, addr)
}

/// A listener that shares `addr` with the other workers' listeners.
///
/// `SO_REUSEPORT` has to be set before the bind, and every socket on the
/// address has to set it, which is why this cannot go through
/// `TcpListener::bind`.
fn bind_reuseport_listener(addr: std::net::SocketAddr) -> std::io::Result<std::net::TcpListener> {
    let socket = listener_socket(addr)?;
    socket.set_reuse_port(true)?;
    bind_and_listen(socket, addr)
}

/// How often the drain loop re-reads the in-flight count once the
/// minimum window has elapsed.
const DRAIN_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// How often the drain loop reports that it is still waiting, so a drain
/// that never finishes is visible in the logs rather than looking like a
/// hung process.
const DRAIN_LOG_INTERVAL: Duration = Duration::from_secs(5);

/// Take SIGHUP where there is no resources file for it to reload. Left to
/// its default action it ends the process on the spot, with every request in
/// flight.
#[cfg(unix)]
fn ignore_sighup() {
    use tokio::signal::unix::{signal, SignalKind};
    match signal(SignalKind::hangup()) {
        Ok(mut hangups) => {
            tokio::spawn(async move {
                while hangups.recv().await.is_some() {
                    tracing::warn!(
                        "SIGHUP ignored: configuration comes from etcd and is applied as it \
                         changes; only a gateway with resources_file reloads on SIGHUP"
                    );
                }
            });
        }
        Err(e) => tracing::warn!(error = %e, "cannot install the SIGHUP handler"),
    }
}

async fn wait_for_signal(
    cancel_tx: watch::Sender<bool>,
    retire_tx: watch::Sender<bool>,
    livez_state: std::sync::Arc<aisix_proxy::LivezState>,
    min_drain: Duration,
) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let term = async {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut s) = signal(SignalKind::terminate()) {
            s.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let term = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => tracing::info!("received SIGINT"),
        _ = term => tracing::info!("received SIGTERM"),
    }

    // `/readyz` answers 503 from here on. Everything below decides when
    // it is safe to stop accepting, which is deliberately NOT the same
    // moment: a balancer only learns about the 503 on its next health
    // check, and closing the listener before then refuses every
    // connection it routes in between.
    livez_state.mark_shutting_down();
    // Retirement rides the same moment. An HTTP/1.1 connection is
    // retired in band, on the next response it carries; an HTTP/2 one
    // has no such header (RFC 9113 §8.2.2) and gets its GOAWAY here,
    // which asks the peer to finish the streams it has and open no new
    // ones without closing anything (AISIX-Cloud#1395).
    let _ = retire_tx.send(true);
    tracing::info!(
        min_drain_secs = min_drain.as_secs(),
        in_flight = livez_state.in_flight(),
        open_connections = livez_state.open_connections(),
        "draining — /readyz now reports 503, still accepting new connections"
    );

    if !min_drain.is_zero() {
        tokio::time::sleep(min_drain).await;
    }

    // The window is a minimum, not a deadline. A balancer slower than
    // configured is still routing traffic here, and that traffic is
    // exactly what the in-flight count shows — so keep serving until it
    // reaches zero, at which point closing the listener cannot interrupt
    // anything. Unbounded on purpose: an inference call or an SSE stream
    // may run for minutes, and the platform (Kubernetes
    // `terminationGracePeriodSeconds`, systemd `TimeoutStopSec`) is the
    // one hard bound.
    let mut last_log = std::time::Instant::now();
    loop {
        let in_flight = livez_state.in_flight();
        if in_flight == 0 {
            break;
        }
        if last_log.elapsed() >= DRAIN_LOG_INTERVAL {
            // The open-connection count next to it separates the two
            // reasons a drain does not end: requests this gateway already
            // took on, versus a load balancer still routing here — only
            // the second of which is a balancer problem
            // (AISIX-Cloud#1394).
            tracing::info!(
                in_flight,
                open_connections = livez_state.open_connections(),
                "still draining in-flight requests"
            );
            last_log = std::time::Instant::now();
        }
        tokio::time::sleep(DRAIN_POLL_INTERVAL).await;
    }

    tracing::info!("drain complete — closing listeners");
    let _ = cancel_tx.send(true);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A worker's limit as the proxy's listeners have it, far from full.
    fn limit() -> Option<Arc<ConnectionLimit>> {
        let numbers = aisix_obs::connections::WorkerConnections::new(0, 2048);
        Some(ConnectionLimit::new(2048, Arc::new(numbers)))
    }

    use clap::Parser;

    // The shipped-target contract: the runtime mallctl enable must actually
    // take effect here — an Ok(false) read-back would mean the #968 fix
    // silently does nothing. Drives the delivered function, not an inline
    // re-implementation of the mallctl pair; the test binary links the same
    // #[global_allocator] as the shipped one.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn jemalloc_background_thread_enables_at_runtime() {
        assert!(
            matches!(enable_jemalloc_background_thread(), Ok(true)),
            "background_thread did not enable on a linux-gnu target"
        );
    }

    fn live(snap: &AisixSnapshot, series: aisix_obs::LiveGaugeSeries<'_>) -> bool {
        gauge_series_is_live(snap, series) == aisix_obs::GaugeLiveness::Live
    }

    fn snapshot_with_key(
        id: &str,
        team: Option<&str>,
        user: Option<&str>,
        name: Option<&str>,
    ) -> AisixSnapshot {
        let key: aisix_core::ApiKey = serde_json::from_value(serde_json::json!({
            "key_hash": "h",
            "allowed_models": [],
            "team_id": team,
            "user_id": user,
            "user_name": name,
            "rate_limit": {"rpm": 10},
        }))
        .unwrap();
        let snap = AisixSnapshot::new();
        snap.apikeys
            .insert(aisix_core::resource::ResourceEntry::new(id, key, 1));
        snap
    }

    /// The case the sweep exists for: the api key is gone, so its budget
    /// label set describes nothing and must be reported dead.
    #[test]
    fn a_deleted_key_is_not_live() {
        let snap = AisixSnapshot::new();
        assert!(!live(
            &snap,
            aisix_obs::LiveGaugeSeries::Budget {
                api_key_id: "ak-gone",
                team_id: "t",
                user_id: "u",
                user_name: "alice",
                api_key_name: None,
                team_name: None,
            }
        ));
    }

    /// A bare "does the key exist" check would call BOTH label sets live
    /// after a rebind and leave the pre-rebind sample frozen forever. The
    /// whole member triple has to match.
    #[test]
    fn a_rebound_key_leaves_only_its_current_label_set_live() {
        let snap = snapshot_with_key("ak-1", Some("team-new"), Some("u"), Some("alice"));
        let at = |team, user, name| aisix_obs::LiveGaugeSeries::Budget {
            api_key_id: "ak-1",
            team_id: team,
            user_id: user,
            user_name: name,
            api_key_name: None,
            team_name: None,
        };
        assert!(live(&snap, at("team-new", "u", "alice")));
        assert!(!live(&snap, at("team-old", "u", "alice")));
        assert!(!live(&snap, at("team-new", "u-old", "alice")));
        // A rename strands the old name under the same id, same as a rebind.
        assert!(!live(&snap, at("team-new", "u", "Alice Before")));
    }

    /// An unbound key projects `unknown` for the member triple; that IS its
    /// current label set, so it must stay live.
    #[test]
    fn an_unbound_key_is_live_under_its_placeholders() {
        let snap = snapshot_with_key("ak-1", None, None, None);
        assert!(live(
            &snap,
            aisix_obs::LiveGaugeSeries::Budget {
                api_key_id: "ak-1",
                team_id: "unknown",
                user_id: "unknown",
                user_name: "unknown",
                api_key_name: Some("unknown"),
                team_name: Some("unknown"),
            }
        ));
    }

    /// The name labels are judged against the same resolution the emitter
    /// uses: the key's display name, the team's `teams` document, and the
    /// member's `users` document ahead of the key's own `user_name`. A name
    /// the series' selection does not keep (`None`) is not judged at all.
    #[test]
    fn name_labels_are_judged_against_the_resolved_names() {
        let snap = AisixSnapshot::new();
        let key: aisix_core::ApiKey = serde_json::from_value(serde_json::json!({
            "key_hash": "h",
            "allowed_models": [],
            "display_name": "Billing key",
            "team_id": "t-1",
            "user_id": "u-1",
            "user_name": "inline name",
            "rate_limit": {"rpm": 10},
        }))
        .unwrap();
        snap.apikeys
            .insert(aisix_core::resource::ResourceEntry::new("ak-1", key, 1));
        let team: aisix_core::Team =
            serde_json::from_value(serde_json::json!({"name": "Platform"})).unwrap();
        snap.teams
            .insert(aisix_core::resource::ResourceEntry::new("t-1", team, 1));
        let user: aisix_core::User =
            serde_json::from_value(serde_json::json!({"name": "Alice"})).unwrap();
        snap.users
            .insert(aisix_core::resource::ResourceEntry::new("u-1", user, 1));
        let at = |user_name, api_key_name, team_name| aisix_obs::LiveGaugeSeries::Budget {
            api_key_id: "ak-1",
            team_id: "t-1",
            user_id: "u-1",
            user_name,
            api_key_name,
            team_name,
        };
        assert!(live(
            &snap,
            at("Alice", Some("Billing key"), Some("Platform"))
        ));
        // The users document wins over the key's inline name.
        assert!(!live(&snap, at("inline name", None, None)));
        assert!(!live(&snap, at("Alice", Some("Old key name"), None)));
        assert!(!live(&snap, at("Alice", None, Some("Old team"))));
        assert!(live(&snap, at("Alice", None, None)));
        let remaining = |api_key_name| aisix_obs::LiveGaugeSeries::RatelimitRemaining {
            api_key_id: "ak-1",
            model: "unknown",
            api_key_name,
            tokens: false,
        };
        assert!(live(&snap, remaining(Some("Billing key"))));
        assert!(!live(&snap, remaining(Some("Old key name"))));
        assert!(live(&snap, remaining(None)));
        snap.apikeys.remove("ak-1");
        assert!(!live(&snap, at("Alice", None, None)));
    }

    /// Nothing refreshes a remaining-quota gauge once the key has lost the
    /// limit it counts down, or cannot be used.
    #[test]
    fn remaining_quota_is_live_only_while_the_key_has_that_limit() {
        let judge = |fields: serde_json::Value| {
            let mut key = serde_json::json!({"key_hash": "h", "allowed_models": []});
            key.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let snap = AisixSnapshot::new();
            let key: aisix_core::ApiKey = serde_json::from_value(key).unwrap();
            snap.apikeys
                .insert(aisix_core::resource::ResourceEntry::new("ak-1", key, 1));
            [false, true].map(|tokens| {
                live(
                    &snap,
                    aisix_obs::LiveGaugeSeries::RatelimitRemaining {
                        api_key_id: "ak-1",
                        model: "unknown",
                        api_key_name: None,
                        tokens,
                    },
                )
            })
        };
        let both = serde_json::json!({"rpm": 10, "tpm": 10});
        assert_eq!(judge(serde_json::json!({"rate_limit": both})), [true, true]);
        assert_eq!(
            judge(serde_json::json!({"rate_limit": {"tpm": 10}})),
            [false, true]
        );
        assert_eq!(judge(serde_json::json!({})), [false, false]);
        assert_eq!(
            judge(serde_json::json!({"rate_limit": both, "disabled": true})),
            [false, false]
        );
        assert_eq!(
            judge(serde_json::json!({"rate_limit": both, "expires_at": "2020-01-01T00:00:00Z"})),
            [false, false]
        );
    }

    /// The rate-limit family is judged on BOTH halves of its key, which is
    /// only safe because the emit site collapses the caller's model string
    /// to the configured set first. A wildcard alias serves concrete names
    /// that are in no `models` row, so if the raw string still reached the
    /// label this check would retire live series on every sweep.
    #[test]
    fn rate_limit_remaining_is_judged_on_both_halves_of_its_key() {
        let snap = snapshot_with_key("ak-1", None, None, None);
        let model: aisix_core::Model = serde_json::from_value(serde_json::json!({
            "display_name": "openai/*",
            "provider": "openai",
            "model_name": "gpt-4o-mini",
        }))
        .unwrap();
        snap.models
            .insert(aisix_core::resource::ResourceEntry::new("m-1", model, 1));
        let at = |key, model| aisix_obs::LiveGaugeSeries::RatelimitRemaining {
            api_key_id: key,
            model,
            api_key_name: None,
            tokens: false,
        };
        // The wildcard ROW name is what the emit site stamps for every
        // concrete name that row serves, and it resolves.
        assert!(live(&snap, at("ak-1", "openai/*")));
        // Placeholders name no row, so they are never retired.
        assert!(live(&snap, at("ak-1", "unresolved")));
        assert!(live(&snap, at("ak-1", "unknown")));
        // Either half going away retires the series.
        assert!(!live(&snap, at("ak-gone", "openai/*")));
        assert!(!live(&snap, at("ak-1", "deleted-model")));
    }

    #[tokio::test(start_paused = true)]
    async fn a_periodic_job_runs_on_its_period_and_stops_on_cancel() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (cancel_tx, cancel_rx) = watch::channel(false);
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let task = tokio::spawn(run_periodic(cancel_rx, Duration::from_secs(5), move || {
            observed.fetch_add(1, Ordering::SeqCst);
            std::future::ready(())
        }));

        tokio::task::yield_now().await;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        tokio::time::advance(Duration::from_secs(5)).await;
        tokio::task::yield_now().await;
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        cancel_tx.send(true).unwrap();
        task.await.unwrap();
        tokio::time::advance(Duration::from_secs(10)).await;
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn supplied_certs_take_precedence_over_persisted_bundle() {
        // The #265 fix: when env/file vars supply a fresh bundle it must
        // win even if a (possibly stale) bundle is already on disk —
        // otherwise a rotated CP CA leaves the DP pinned to the old one.
        assert_eq!(
            select_managed_boot_path(true, true),
            ManagedBootPath::ProvisionFromEnv,
        );
        // Supplied-only (first boot): provision.
        assert_eq!(
            select_managed_boot_path(false, true),
            ManagedBootPath::ProvisionFromEnv,
        );
        // Persisted-only (no env): reuse the disk bundle.
        assert_eq!(
            select_managed_boot_path(true, false),
            ManagedBootPath::ReusePersisted,
        );
        // Neither: cannot boot.
        assert_eq!(
            select_managed_boot_path(false, false),
            ManagedBootPath::MissingBundle,
        );
    }

    #[test]
    fn cli_requires_config_path() {
        // Missing --config must error (either from env var or arg).
        let result = Cli::try_parse_from(["aisix"]);
        assert!(result.is_err());
    }

    #[test]
    fn cli_accepts_short_and_long_flags() {
        let a = Cli::try_parse_from(["aisix", "-c", "/tmp/x.yaml"]).unwrap();
        let b = Cli::try_parse_from(["aisix", "--config", "/tmp/x.yaml"]).unwrap();
        assert_eq!(a.config, b.config);
        assert_eq!(a.config, Some(PathBuf::from("/tmp/x.yaml")));
        assert!(a.command.is_none());
    }

    #[test]
    fn cli_validate_subcommand_does_not_require_config() {
        // `aisix validate --resources f` runs without --config …
        let cli = Cli::try_parse_from(["aisix", "validate", "--resources", "/tmp/r.yaml"]).unwrap();
        assert!(cli.config.is_none());
        match cli.command {
            Some(CliCommand::Validate { resources }) => {
                assert_eq!(resources, PathBuf::from("/tmp/r.yaml"));
            }
            other => panic!("expected Validate subcommand, got {other:?}"),
        }
        // … and --resources itself is mandatory for the subcommand.
        assert!(Cli::try_parse_from(["aisix", "validate"]).is_err());
    }

    #[test]
    fn run_validate_accepts_a_valid_resources_file() {
        use std::io::Write as _;
        let mut f = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        f.write_all(
            br#"
_format_version: "2"
provider_keys:
  - id: 0b6f3c1e-2f0a-4c5e-9d55-7d1a8b0c2e11
    display_name: pk
    api_key: sk-test
models:
  - id: 6efd592d-a73b-573d-8e2c-e9e103692f92
    display_name: m1
    provider: openai
    model_name: gpt-4o
    provider_key_id: 0b6f3c1e-2f0a-4c5e-9d55-7d1a8b0c2e11
"#,
        )
        .unwrap();
        // Success path returns Ok; the failure path exits the process,
        // which is covered end-to-end by the e2e fail-fast case.
        run_validate(f.path()).unwrap();
    }

    #[test]
    fn validate_reports_openapi_operations_not_served_as_written_without_failing() {
        use std::io::Write as _;
        let mut f = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        f.write_all(
            br#"
_format_version: "2"
mcp_servers:
  - id: 7c1d0a52-4b8e-4f3a-9a61-1f0e2d3c4b5a
    name: erp
    type: openapi
    url: https://erp.test
    spec: {"paths": {"/a": {"get": {"operationId": "foo/list"}}, "/b": {"get": {"operationId": "foo.list"}}}}
  - id: 8d2e1b63-5c9f-4a4b-8b72-2a1f3e4d5c6b
    name: clean
    type: openapi
    url: https://clean.test
    spec: {"paths": {"/a": {"get": {"operationId": "one"}}, "/b": {"get": {"operationId": "two"}}}}
  - id: 9e3f2c74-6da0-4b5c-9c83-3b2a4f5e6d7c
    name: uploads
    type: openapi
    url: https://uploads.test
    spec: {"paths": {"/a": {"get": {"operationId": "one"}}, "/up": {"post": {"operationId": "up", "requestBody": {"content": {"multipart/form-data": {}}}}}}}
"#,
        )
        .unwrap();
        run_validate(f.path()).unwrap();
        let entries = aisix_etcd::file_source::read_file(f.path(), 1).unwrap();
        let (snapshot, _) =
            aisix_etcd::build_snapshot(&aisix_etcd::file_source::prefixes(), &entries);
        assert_eq!(
            openapi_generation_anomalies(&snapshot.mcp_servers),
            vec![
                ("erp".to_string(), vec!["foo_list".to_string()], vec![]),
                ("uploads".to_string(), vec![], vec!["POST /up".to_string()]),
            ]
        );
    }

    #[test]
    fn etcd_dial_options_surface_missing_cert_files() {
        let etcd = aisix_core::EtcdConfig {
            endpoints: vec!["https://etcd.aisix.cloud:2379".into()],
            prefix: "/aisix".into(),
            env_id: String::new(),
            user: None,
            password_env: None,
            dial_timeout_ms: None,
            request_timeout_ms: None,
            tls: Some(aisix_core::EtcdTlsConfig {
                ca_cert_file: "/definitely/does/not/exist/ca.crt".into(),
                client_cert_file: "/tmp/c.crt".into(),
                client_key_file: "/tmp/c.key".into(),
                domain_name: None,
            }),
        };
        let err = etcd_dial_options(&etcd, None).err().unwrap();
        // The error must mention which file was missing — operators
        // should not have to diff config against filesystem state.
        assert!(
            err.to_string().contains("ca_cert_file"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn parse_host_port_reads_every_accepted_endpoint_shape() {
        for (endpoint, host, port) in [
            ("https://dp-manager:7943", "dp-manager", 7943),
            ("http://etcd.aisix.cloud", "etcd.aisix.cloud", 2379),
            ("etcd.aisix.cloud:2379", "etcd.aisix.cloud", 2379),
            ("etcd.aisix.cloud", "etcd.aisix.cloud", 2379),
            // TLS libraries reject an IPv6 server name in brackets.
            ("https://[::1]:2379", "::1", 2379),
            (
                "https://user:p%40ss@cp.example.com:7943",
                "cp.example.com",
                7943,
            ),
            ("https://cp.example.com/api", "cp.example.com", 2379),
            (
                "https://user:pass@cp.example.com:7943/",
                "cp.example.com",
                7943,
            ),
        ] {
            assert_eq!(
                parse_host_port(endpoint).unwrap(),
                (host.to_string(), port),
                "{endpoint}"
            );
        }
    }

    #[test]
    fn parse_host_port_rejects_empty_host() {
        // Host portion before the port colon is empty — real-world
        // shape: a stripped prefix that left just ":<port>".
        assert!(parse_host_port(":7943").is_err());
    }

    #[test]
    fn parse_host_port_rejects_non_numeric_port() {
        assert!(parse_host_port("host:abc").is_err());
    }

    fn managed_with_urls(
        base_url: Option<&str>,
        etcd_endpoint: Option<&str>,
    ) -> aisix_core::ManagedConfig {
        aisix_core::ManagedConfig {
            enabled: true,
            cp_base_url: base_url.map(String::from),
            cp_etcd_endpoint: etcd_endpoint.map(String::from),
            ..Default::default()
        }
    }

    #[test]
    fn derive_etcd_url_from_base_url_strips_scheme() {
        let m = managed_with_urls(Some("https://dpm.example.com:7944"), None);
        assert_eq!(
            derive_cp_etcd_url(&m).unwrap(),
            "https://dpm.example.com:7944"
        );
    }

    #[test]
    fn derive_etcd_url_prefers_explicit_endpoint() {
        let m = managed_with_urls(
            Some("https://dpm.example.com:7944"),
            Some("etcd.internal:2379"),
        );
        assert_eq!(
            derive_cp_etcd_url(&m).unwrap(),
            "https://etcd.internal:2379"
        );
    }

    #[test]
    fn derive_etcd_url_explicit_endpoint_without_base_url() {
        let m = managed_with_urls(None, Some("etcd.internal:2379"));
        assert_eq!(
            derive_cp_etcd_url(&m).unwrap(),
            "https://etcd.internal:2379"
        );
    }

    #[test]
    fn derive_etcd_url_strips_http_scheme() {
        let m = managed_with_urls(Some("http://localhost:7944"), None);
        assert_eq!(derive_cp_etcd_url(&m).unwrap(), "https://localhost:7944");
    }

    #[test]
    fn derive_etcd_url_strips_trailing_slash() {
        let m = managed_with_urls(Some("https://dpm.example.com:7944/"), None);
        assert_eq!(
            derive_cp_etcd_url(&m).unwrap(),
            "https://dpm.example.com:7944"
        );
    }

    /// All three consumers of `managed.cp_base_url` must read the same
    /// origin. Before AISIX-Cloud#1643 only the etcd dial attached a
    /// scheme of its own, so a bare `host:port` connected to etcd — the
    /// console showed the gateway healthy — while heartbeat and telemetry
    /// each concatenated a path onto a value reqwest cannot parse.
    #[test]
    fn managed_urls_agree_on_a_scheme_less_cp_base_url() {
        let file = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        std::fs::write(
            file.path(),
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
  cp_base_url: "dpm.example.com:7944"
"#,
        )
        .unwrap();
        let cfg = aisix_core::Config::load_from_path(Some(file.path())).unwrap();
        let base = cfg.managed.cp_base_url.as_deref().unwrap();

        let hb = heartbeat::heartbeat_url(base);
        assert_eq!(hb, "https://dpm.example.com:7944/dp/heartbeat");
        assert_eq!(
            telemetry_url(&hb),
            "https://dpm.example.com:7944/dp/telemetry"
        );
        assert_eq!(dpmgr_origin(&hb), "https://dpm.example.com:7944");
        assert_eq!(
            derive_cp_etcd_url(&cfg.managed).unwrap(),
            "https://dpm.example.com:7944"
        );
    }

    /// `cp_etcd_endpoint` is the field with the opposite convention:
    /// `derive_cp_etcd_url` prepends `https://` itself, so an operator
    /// who writes one — the natural mistake now that the neighbouring
    /// field takes a scheme — used to get
    /// `https://https://etcd.example.com:7943`, a dial the supervisor
    /// retries forever while the proxy listener never binds.
    #[test]
    fn managed_etcd_url_survives_a_scheme_on_the_endpoint() {
        let file = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        std::fs::write(
            file.path(),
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
  cp_base_url: "dpm.example.com:7944"
  cp_etcd_endpoint: "https://etcd.example.com:7943"
"#,
        )
        .unwrap();
        let cfg = aisix_core::Config::load_from_path(Some(file.path())).unwrap();
        assert_eq!(
            derive_cp_etcd_url(&cfg.managed).unwrap(),
            "https://etcd.example.com:7943"
        );
    }

    /// A trailing slash on the base must not double up in the derived
    /// paths — normalisation deliberately leaves it in place and the
    /// call sites own the trimming.
    #[test]
    fn managed_urls_tolerate_a_trailing_slash_on_the_base() {
        let hb = heartbeat::heartbeat_url("https://dpm.example.com:7944/");
        assert_eq!(hb, "https://dpm.example.com:7944/dp/heartbeat");
        assert_eq!(dpmgr_origin(&hb), "https://dpm.example.com:7944");
    }

    /// A base carrying a path is accepted (the shipped managed example
    /// uses one), and the three derivations must still agree on it. The
    /// telemetry URL is the one that can drift: derived by rewriting
    /// every `/dp/heartbeat` it finds, a base ending in that path would
    /// have produced `…/dp/telemetry/dp/telemetry` while `dpmgr_origin`
    /// returned the origin untouched.
    #[test]
    fn managed_urls_agree_on_a_base_carrying_a_path() {
        let hb = heartbeat::heartbeat_url("https://cp.example.com/api");
        assert_eq!(hb, "https://cp.example.com/api/dp/heartbeat");
        assert_eq!(
            telemetry_url(&hb),
            "https://cp.example.com/api/dp/telemetry"
        );
        assert_eq!(dpmgr_origin(&hb), "https://cp.example.com/api");

        let hb = heartbeat::heartbeat_url("https://cp.example.com/dp/heartbeat");
        assert_eq!(hb, "https://cp.example.com/dp/heartbeat/dp/heartbeat");
        assert_eq!(
            telemetry_url(&hb),
            "https://cp.example.com/dp/heartbeat/dp/telemetry"
        );
        assert_eq!(dpmgr_origin(&hb), "https://cp.example.com/dp/heartbeat");
    }

    #[test]
    fn derive_etcd_url_errors_without_base_url() {
        let m = managed_with_urls(None, None);
        let err = derive_cp_etcd_url(&m).unwrap_err();
        assert!(err.to_string().contains("cp_base_url"), "unexpected: {err}");
    }

    #[test]
    fn derive_etcd_url_errors_on_empty_base_url() {
        let m = managed_with_urls(Some(""), None);
        let err = derive_cp_etcd_url(&m).unwrap_err();
        assert!(err.to_string().contains("cp_base_url"), "unexpected: {err}");
    }

    /// The `upstream_protocol` metric label (AISIX-Cloud#1403) MUST
    /// agree with the bridge `build_hub()` actually dispatches to.
    ///
    /// `aisix_gateway::upstream_protocol` is a pure function of the
    /// ProviderKey row — it has to be, because the metric emit path
    /// resolves the row once per request and has no Hub in hand. That
    /// makes it a SECOND copy of `Hub::dispatch_two_tier`'s rule, and
    /// this test is what keeps the copy honest: it sweeps the REGISTERED
    /// specialized vendors (so a third one cannot be added without being
    /// covered) crossed with every `Adapter` variant plus the absent
    /// adapter, and asserts the label equals the dispatched bridge's own
    /// `wire_protocol()`.
    ///
    /// A mismatch is not a cosmetic label bug: it puts one ProviderKey's
    /// traffic under a protocol it never spoke, which is exactly the
    /// misattribution the label was added to remove.
    #[test]
    fn upstream_protocol_label_matches_dispatched_bridge() {
        let hub = build_hub();
        let mut vendors = hub.specialized_vendors();
        // A vendor with no specialized registration, to exercise the
        // family tier the long-tail catalog resolves through.
        vendors.push("some-long-tail-vendor".to_string());

        let adapters: Vec<Option<aisix_core::Adapter>> = std::iter::once(None)
            .chain(aisix_core::Adapter::ALL.into_iter().map(Some))
            .collect();

        for vendor in &vendors {
            for adapter in &adapters {
                let adapter_field = match adapter {
                    Some(a) => format!(r#","adapter":"{}""#, a.wire_protocol()),
                    None => String::new(),
                };
                let pk: aisix_core::ProviderKey = serde_json::from_str(&format!(
                    r#"{{"display_name":"pk","api_key":"k","provider":"{vendor}"{adapter_field}}}"#
                ))
                .unwrap();
                let dispatched = hub
                    .dispatch_two_tier(&pk)
                    .map(|b| b.wire_protocol())
                    .unwrap_or(aisix_gateway::UPSTREAM_PROTOCOL_UNKNOWN);
                assert_eq!(
                    aisix_gateway::upstream_protocol(&pk),
                    dispatched,
                    "provider={vendor:?} adapter={adapter:?}: the upstream_protocol \
                     label disagrees with the bridge dispatch selects",
                );
            }
        }
    }

    /// A vendor with no specialized bridge and no `adapter` reaches no
    /// bridge at all, so its protocol is genuinely unknown rather than a
    /// guess at the most common wire shape. Pinned separately because
    /// the sweep above would still pass if BOTH sides defaulted to
    /// `"openai"`.
    #[test]
    fn upstream_protocol_is_unknown_without_a_resolvable_bridge() {
        let pk: aisix_core::ProviderKey = serde_json::from_str(
            r#"{"display_name":"pk","api_key":"k","provider":"some-long-tail-vendor"}"#,
        )
        .unwrap();
        assert_eq!(
            aisix_gateway::upstream_protocol(&pk),
            "unknown",
            "an unresolvable ProviderKey must not be labelled with a guessed protocol",
        );
        assert!(build_hub().dispatch_two_tier(&pk).is_none());
    }

    /// The canonical `provider: "openai"` / `provider: "anthropic"` keys
    /// cp-api writes reach a SPECIALIZED bridge, so their protocol comes
    /// from the vendor tier — reading `pk.adapter` alone would report
    /// `unknown` for a key that omits it.
    #[test]
    fn upstream_protocol_reads_the_specialized_tier_before_the_adapter() {
        for (vendor, want) in [("openai", "openai"), ("anthropic", "anthropic")] {
            let pk: aisix_core::ProviderKey = serde_json::from_str(&format!(
                r#"{{"display_name":"pk","api_key":"k","provider":"{vendor}"}}"#
            ))
            .unwrap();
            assert!(pk.adapter.is_none());
            assert_eq!(aisix_gateway::upstream_protocol(&pk), want);
        }
    }

    /// `build_hub()` must NOT register `cohere` as a specialized chat
    /// bridge. Post-#302 Phase A, Cohere's chat surface is served by
    /// the `Adapter::Openai` family bridge: cp-api stores Cohere's PK
    /// with `adapter: "openai"` and `api_base: "https://api.cohere.com/compatibility/v1"`
    /// (per <https://docs.cohere.com/reference/chat>). A specialized
    /// chat bridge here would re-introduce the vendor-enumeration
    /// pattern the clean cut deleted.
    #[test]
    fn build_hub_does_not_register_cohere_as_specialized_chat_bridge() {
        let hub = build_hub();
        assert!(
            hub.get_specialized("cohere").is_none(),
            "cohere chat must fall through to `Adapter::Openai` family — \
             a specialized chat registration re-introduces the deleted vendor-enumeration pattern",
        );
    }

    /// `build_hub()` must NOT register `jina` as a specialized chat
    /// bridge. Jina is rerank-only (#213 Phase 2) — its
    /// `/v1/chat/completions` traffic falls through to the family
    /// bridge `Adapter::Openai`, which is fine because the chat
    /// envelope is OpenAI-shaped if cp-api populates `adapter`.
    /// Registering a specialized Jina chat bridge here would
    /// silently change the metric label / behavior on a future
    /// `provider: "jina"` chat request.
    #[test]
    fn build_hub_does_not_register_jina_for_chat() {
        let hub = build_hub();
        assert!(
            hub.get_specialized("jina").is_none(),
            "jina is rerank-only (#213 Phase 2); a specialized chat bridge here would \
             change the metric label silently on the first jina chat request",
        );
    }

    /// `build_hub()` MUST register `Adapter::Openai` as a family
    /// bridge so any catalog vendor admitted by cp-api with
    /// `adapter: "openai"` (xai, openrouter, groq, mistral, etc. —
    /// every models.dev long-tail) resolves through the family
    /// fallthrough. Without it, dispatch returns None and the
    /// customer sees a 503. Closes the dispatch half of
    /// api7/AISIX-Cloud#417.
    #[test]
    fn build_hub_registers_openai_family_bridge_for_long_tail_catalog_vendors() {
        let hub = build_hub();
        // Synthesize a PK for a vendor that's NOT in the specialized
        // registrations above (e.g. xai). It must resolve via the
        // family bridge.
        let pk: aisix_core::ProviderKey = serde_json::from_str(
            r#"{"display_name":"xai-pk","api_key":"sk-test","provider":"xai","adapter":"openai","api_base":"https://api.x.ai/v1"}"#,
        )
        .unwrap();
        let bridge = hub.dispatch_two_tier(&pk).unwrap_or_else(|| {
            panic!(
                "Adapter::Openai family bridge must be registered so any catalog \
                 vendor admitted by cp-api with `adapter: \"openai\"` resolves \
                 through the family fallthrough — a missing family bridge \
                 re-introduces api7/AISIX-Cloud#417"
            )
        });
        assert_eq!(
            bridge.name(),
            "openai",
            "OpenAI family bridge MUST be the bare `OpenAiBridge::new()` so it \
             dispatches through `ProviderKey.api_base` for any vendor",
        );
    }

    /// `build_hub()` MUST register `Adapter::Anthropic` as a family
    /// bridge for symmetry with `Adapter::Openai`. The Anthropic
    /// family bridge serves any Anthropic-compat vendor cp-api admits.
    #[test]
    fn build_hub_registers_anthropic_family_bridge() {
        let hub = build_hub();
        // Tighten: assert the dispatch comes from the family tier,
        // not from an accidentally-registered specialized bridge.
        // The bare vendor string `"some-anthropic-compat"` is not in
        // the specialized list, so `dispatch_two_tier` must fall
        // through to the `Adapter::Anthropic` family registration.
        assert!(
            hub.get_specialized("some-anthropic-compat").is_none(),
            "`some-anthropic-compat` must not be specialized; the test must exercise the family tier"
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(
            r#"{"display_name":"anth-compat-pk","api_key":"sk-test","provider":"some-anthropic-compat","adapter":"anthropic","api_base":"https://example.com"}"#,
        )
        .unwrap();
        let bridge = hub
            .dispatch_two_tier(&pk)
            .unwrap_or_else(|| panic!("Adapter::Anthropic family bridge must be registered"));
        assert_eq!(
            bridge.name(),
            "anthropic",
            "family Anthropic bridge MUST be the bare `AnthropicBridge::new()`",
        );
    }

    /// `build_hub()` MUST register the specialized `openai` vendor so a
    /// ProviderKey with `provider: "openai"` dispatches to the dedicated
    /// `OpenAiBridge`. This pins the registration end-to-end against the
    /// real `build_hub()` registry (not a stub Hub), so it fails the
    /// moment the registration disappears.
    #[test]
    fn build_hub_registers_specialized_openai_vendor() {
        let hub = build_hub();
        let bridge = hub
            .get_specialized("openai")
            .expect("openai vendor must be registered as specialized");
        assert_eq!(
            bridge.name(),
            "openai",
            "specialized 'openai' MUST be `OpenAiBridge::new()` (bridge name 'openai')",
        );
    }

    /// Parallel of the openai specialized-registration test, for the
    /// Anthropic side.
    #[test]
    fn build_hub_registers_specialized_anthropic_vendor() {
        let hub = build_hub();
        let bridge = hub
            .get_specialized("anthropic")
            .expect("anthropic vendor must be registered as specialized");
        assert_eq!(
            bridge.name(),
            "anthropic",
            "specialized 'anthropic' MUST be `AnthropicBridge::new()` (bridge name 'anthropic')",
        );
    }

    /// One accept path, and it has to keep setting `TCP_NODELAY`.
    ///
    /// This stays a source probe because the option is invisible from
    /// outside: a listener wired without it serves correctly, benchmarks
    /// identically, and only pays the delayed-ACK tax on streamed
    /// responses. One accept path is what makes that cheap to guard, so
    /// the invariant is that there is still only one — a second would be
    /// a second place to forget the option, the connection count and the
    /// version sniff.
    #[test]
    fn the_gateway_has_one_accept_path_and_it_sets_tcp_nodelay() {
        let src = include_str!("main.rs");
        let production = src
            .split("\n#[cfg(test)]\nmod ")
            .next()
            .expect("production half");

        let sites: Vec<usize> = production
            .lines()
            .enumerate()
            .filter(|(_, line)| line.contains("listener.accept()"))
            .map(|(n, _)| n)
            .collect();
        assert_eq!(
            sites.len(),
            1,
            "expected exactly one accept site, found {}. A second one is a \
             second place TCP_NODELAY, the connection count and the version \
             sniff can be forgotten; fold it into `accept_loop` instead",
            sites.len(),
        );

        let armed: Vec<usize> = production
            .lines()
            .enumerate()
            .filter(|(_, line)| line.contains("set_nodelay(true)"))
            .map(|(n, _)| n)
            .collect();
        assert_eq!(
            armed.len(),
            1,
            "expected exactly one TCP_NODELAY site, found {}",
            armed.len(),
        );
        assert!(
            sites[0] < armed[0],
            "TCP_NODELAY must be set on the socket this accept produced",
        );

        // And on the accept path itself, not inside the connection task:
        // a socket handed off before the option is set would serve a
        // request or two with Nagle still on.
        let lines: Vec<&str> = production.lines().collect();
        let between = lines[sites[0]..armed[0]].join(" ");
        assert!(
            !between.contains("tokio::spawn("),
            "TCP_NODELAY must be set before the connection is handed to a task",
        );
    }

    /// The preface decides, and the bytes it consumed have to come back.
    /// A sniff that swallowed them would leave hyper reading an HTTP/2
    /// connection that starts four bytes in.
    #[tokio::test]
    async fn sniffing_recognises_the_http2_preface_and_replays_it() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        const PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let mut client = tokio::net::TcpStream::connect(addr).await.expect("connect");
        client.write_all(PREFACE).await.expect("write preface");
        let (accepted, _peer) = listener.accept().await.expect("accept");

        let (version, mut stream) = sniff_downstream_version(
            accepted,
            tokio::time::Instant::now() + Duration::from_secs(5),
        )
        .await
        .expect("sniff");
        assert_eq!(version, Downstream::Http2);

        let mut seen = vec![0u8; PREFACE.len()];
        stream
            .read_exact(&mut seen)
            .await
            .expect("replayed preface");
        assert_eq!(
            seen, PREFACE,
            "hyper must still see the connection from byte zero"
        );
    }

    /// The accept queue the kernel actually gave a listening socket: for a
    /// socket in LISTEN, `tcpi_sacked` is `sk_max_ack_backlog`, the value
    /// `ss -ltn` prints as Send-Q.
    #[cfg(target_os = "linux")]
    fn accept_queue_limit(listener: &std::net::TcpListener) -> u32 {
        use std::os::fd::AsRawFd;
        // SAFETY: `tcp_info` is a plain C struct, valid when zeroed.
        let mut info: libc::tcp_info = unsafe { std::mem::zeroed() };
        let mut len = std::mem::size_of::<libc::tcp_info>() as libc::socklen_t;
        // SAFETY: the fd is open for the borrow, and `info` and `len` describe
        // a writable buffer of `len` bytes.
        let rc = unsafe {
            libc::getsockopt(
                listener.as_raw_fd(),
                libc::IPPROTO_TCP,
                libc::TCP_INFO,
                std::ptr::addr_of_mut!(info).cast(),
                &mut len,
            )
        };
        assert_eq!(rc, 0, "{}", std::io::Error::last_os_error());
        info.tcpi_sacked
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn both_listener_paths_request_the_same_backlog() {
        let somaxconn: u32 = std::fs::read_to_string("/proc/sys/net/core/somaxconn")
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let expected = somaxconn.min(4096);
        let any_port = "127.0.0.1:0".parse().unwrap();

        let plain = bind_listener(any_port).unwrap();
        assert_eq!(accept_queue_limit(&plain), expected);

        let shared = bind_reuseport_listener(any_port).unwrap();
        let shared_addr = shared.local_addr().unwrap();
        let sibling = bind_reuseport_listener(shared_addr).unwrap();
        assert_eq!(accept_queue_limit(&shared), expected);
        assert_eq!(accept_queue_limit(&sibling), expected);
    }

    /// What `TcpListener::bind` gave the single-listener path, which a
    /// restart depends on: an address in use still fails, and one with only
    /// a TIME_WAIT connection left on it does not.
    #[cfg(unix)]
    #[test]
    fn plain_listener_rebinds_over_time_wait_but_not_over_a_listener() {
        use std::io::Read;

        let first = bind_listener("127.0.0.1:0".parse().unwrap()).unwrap();
        let addr = first.local_addr().unwrap();
        assert_eq!(
            bind_listener(addr).unwrap_err().kind(),
            std::io::ErrorKind::AddrInUse
        );

        let mut client = std::net::TcpStream::connect(addr).unwrap();
        let (accepted, _) = first.accept().unwrap();
        // The gateway's side closes first, so the TIME_WAIT is on `addr`.
        drop(accepted);
        client.read_to_end(&mut Vec::new()).unwrap();
        drop(client);
        drop(first);

        bind_listener(addr).expect("TIME_WAIT must not block a restart");
    }

    /// The HTTP/1.1 side of the same contract.
    #[tokio::test]
    async fn sniffing_falls_back_to_http1_and_replays_what_it_read() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        const HEAD: &[u8] = b"GET /livez HTTP/1.1\r\n\r\n";
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let mut client = tokio::net::TcpStream::connect(addr).await.expect("connect");
        client.write_all(HEAD).await.expect("write head");
        let (accepted, _peer) = listener.accept().await.expect("accept");

        let (version, mut stream) = sniff_downstream_version(
            accepted,
            tokio::time::Instant::now() + Duration::from_secs(5),
        )
        .await
        .expect("sniff");
        assert_eq!(version, Downstream::Http1);

        let mut seen = vec![0u8; HEAD.len()];
        stream.read_exact(&mut seen).await.expect("replayed head");
        assert_eq!(seen, HEAD);
    }

    /// A peer that opens a connection and closes it without speaking
    /// must not be read as HTTP/2, and must not hang the task.
    #[tokio::test]
    async fn sniffing_treats_an_empty_connection_as_http1() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let client = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let (accepted, _peer) = listener.accept().await.expect("accept");
        drop(client);

        let (version, _stream) = sniff_downstream_version(
            accepted,
            tokio::time::Instant::now() + Duration::from_secs(5),
        )
        .await
        .expect("sniff");
        assert_eq!(version, Downstream::Http1);
    }

    /// A peer that connects and then says nothing holds a connection
    /// slot. hyper's own version read has no timer, so this is the one
    /// place the configured idle timeout can bound it
    /// (AISIX-Cloud#1126).
    #[tokio::test]
    async fn sniffing_gives_up_on_a_peer_that_sends_nothing() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let _client = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let (accepted, _peer) = listener.accept().await.expect("accept");

        let err = match sniff_downstream_version(
            accepted,
            tokio::time::Instant::now() + Duration::from_millis(50),
        )
        .await
        {
            Ok(_) => panic!("a silent peer must not be waited on forever"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
    }

    /// The replay has to survive a reader that takes fewer bytes than
    /// are buffered — hyper reads into whatever buffer it has.
    #[tokio::test]
    async fn rewind_replays_across_short_reads() {
        use tokio::io::AsyncReadExt;

        let (mut client, server) = tokio::io::duplex(64);
        tokio::io::AsyncWriteExt::write_all(&mut client, b"XYZ")
            .await
            .expect("write tail");
        drop(client);

        let mut stream = Rewind::new(b"PRI ".to_vec(), server);
        let mut all = Vec::new();
        let mut one = [0u8; 1];
        while stream.read(&mut one).await.expect("read") == 1 {
            all.push(one[0]);
        }
        assert_eq!(all, b"PRI XYZ");
    }

    /// A listener running the real `accept_loop`, plus the two levers a
    /// shutdown pulls: `retire` at the start of the drain, `cancel` at
    /// the end.
    struct DrainHarness {
        addr: std::net::SocketAddr,
        retire: watch::Sender<bool>,
        cancel: watch::Sender<bool>,
        serving: tokio::task::JoinHandle<anyhow::Result<()>>,
    }

    async fn drain_harness() -> DrainHarness {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let (retire, retire_rx) = watch::channel(false);
        let (cancel, cancel_rx) = watch::channel(false);
        let router = axum::Router::new()
            .route("/", axum::routing::get(|| async { "ok" }))
            .route(
                "/slow",
                axum::routing::get(|| async {
                    tokio::time::sleep(Duration::from_millis(1_500)).await;
                    "ok"
                }),
            )
            .route(
                "/upgrade-slow",
                axum::routing::get(|| async {
                    // An upgrade handler that awaits before answering, as
                    // `/v1/realtime` does whenever authentication has to
                    // go out (a JWKS fetch).
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    axum::http::Response::builder()
                        .status(axum::http::StatusCode::SWITCHING_PROTOCOLS)
                        .header("connection", "upgrade")
                        .header("upgrade", "websocket")
                        .body(axum::body::Body::empty())
                        .expect("101")
                }),
            );
        let serving = tokio::task::spawn_local(accept_loop(
            listener,
            router,
            None,
            DownstreamTimeouts::default(),
            ShutdownWatch {
                retire: retire_rx,
                cancel: cancel_rx,
            },
            "test",
            limit(),
            None,
            None,
        ));
        DrainHarness {
            addr,
            retire,
            cancel,
            serving,
        }
    }

    async fn get_ok<B>(sender: &mut hyper::client::conn::http1::SendRequest<B>) -> hyper::Result<()>
    where
        B: hyper::body::Body + Default + Send + 'static + Unpin,
        B::Data: Send,
        B::Error: Into<Box<dyn StdError + Send + Sync>>,
    {
        use http_body_util::BodyExt;
        let response = sender
            .send_request(
                axum::http::Request::builder()
                    .uri("/")
                    .body(B::default())
                    .expect("request"),
            )
            .await?;
        assert_eq!(response.status(), 200);
        // An HTTP/1.1 connection cannot carry the next request until the
        // previous body is read off it.
        response.into_body().collect().await?;
        Ok(())
    }

    /// A connection accepted before the drain ended that asks to upgrade
    /// afterwards gets its 101 with `Connection: upgrade` intact. Retiring
    /// it while the handler is still running would make hyper stamp
    /// `Connection: close` over it, and a WebSocket client rejects that.
    #[tokio::test(flavor = "local")]
    async fn an_upgrade_after_the_drain_ended_keeps_connection_upgrade() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let harness = drain_harness().await;
        let mut tcp = tokio::net::TcpStream::connect(harness.addr)
            .await
            .expect("connect");
        // Accepted before the listener closes, or the kernel resets it.
        tokio::time::sleep(Duration::from_millis(200)).await;
        harness.retire.send(true).expect("retire");
        harness.cancel.send(true).expect("cancel");
        tcp.write_all(
            b"GET /upgrade-slow HTTP/1.1\r\nhost: 127.0.0.1\r\n\
              connection: upgrade\r\nupgrade: websocket\r\n\r\n",
        )
        .await
        .expect("write");

        let mut head = Vec::new();
        let mut buf = [0u8; 1024];
        while !head.windows(4).any(|w| w == b"\r\n\r\n") {
            let n = tokio::time::timeout(Duration::from_secs(5), tcp.read(&mut buf))
                .await
                .expect("response head in time")
                .expect("read");
            assert!(n > 0, "closed before a response head: {head:?}");
            head.extend_from_slice(&buf[..n]);
        }
        let head = String::from_utf8_lossy(&head).to_ascii_lowercase();
        assert!(head.starts_with("http/1.1 101"), "{head}");
        assert!(head.contains("\r\nconnection: upgrade\r\n"), "{head}");
        drop(tcp);
        harness.serving.await.expect("join").expect("serve");
    }

    /// Says whether the request it gets is to be refused.
    fn refused_or_served() -> axum::Router {
        axum::Router::new().fallback(|req: axum::extract::Request| async move {
            match req.extensions().get::<aisix_proxy::OverConnectionLimit>() {
                Some(_) => (axum::http::StatusCode::SERVICE_UNAVAILABLE, "no"),
                None => (axum::http::StatusCode::OK, "ok"),
            }
        })
    }

    /// HTTP/1.1 has no notice before a connection closes, so a request can
    /// come just as its connection has to go for another one.
    #[tokio::test(flavor = "local")]
    async fn a_request_that_crosses_the_closing_of_its_connection_gets_a_503() {
        use tokio::io::AsyncWriteExt;

        let (addr, numbers) = serve_with_places(1, refused_or_served());
        const REQUEST: &[u8] = b"GET / HTTP/1.1\r\nhost: a\r\n\r\n";
        let mut old = idle_connection(addr).await;
        // Both reach the worker in the same turn, the new connection first.
        let new = std::net::TcpStream::connect(addr).expect("connect");
        old.try_write(REQUEST).expect("write");
        let head = head_of(&mut old).await;
        assert!(head.starts_with("http/1.1 503"), "{head}");
        assert!(head.contains("\r\nconnection: close\r\n"), "{head}");
        assert_eq!(numbers.read().idle_closed, 1);

        new.set_nonblocking(true).expect("nonblocking");
        let mut new = tokio::net::TcpStream::from_std(new).expect("tokio");
        new.write_all(REQUEST).await.expect("write");
        let head = head_of(&mut new).await;
        assert!(head.starts_with("http/1.1 200"), "{head}");
    }

    /// An HTTP/2 client is told first. What it has sent before it hears that
    /// is served, and then the connection ends.
    #[tokio::test(flavor = "local")]
    async fn a_request_that_crosses_the_goaway_of_its_connection_is_served() {
        use tokio::io::AsyncWriteExt;

        // Idle connections close when only one place is free.
        let (addr, numbers) = serve_with_places(17, refused_or_served());
        let mut busy = Vec::new();
        for _ in 0..15 {
            let mut tcp = tokio::net::TcpStream::connect(addr).await.expect("connect");
            tcp.write_all(b"G").await.expect("write");
            busy.push(tcp);
        }
        let (mut old, connection) = http2_client(addr, 65_535).await;
        assert_eq!(http2_answer(&mut old, "/").await.status(), 200);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!((numbers.read().busy, numbers.read().idle), (15, 1));

        let new = std::net::TcpStream::connect(addr).expect("connect");
        assert_eq!(http2_answer(&mut old, "/").await.status(), 200);
        assert_eq!(numbers.read().idle_closed, 1);
        tokio::time::timeout(Duration::from_secs(1), connection)
            .await
            .expect("the connection ends")
            .expect("join")
            .expect("in good order");
        drop(new);
    }

    async fn head_of(tcp: &mut tokio::net::TcpStream) -> String {
        use tokio::io::AsyncReadExt;

        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            let read = tokio::time::timeout(Duration::from_secs(5), tcp.read_u8()).await;
            head.push(read.expect("in time").expect("an open connection"));
        }
        String::from_utf8_lossy(&head).to_ascii_lowercase()
    }

    /// A connection that has had one short request answered.
    async fn idle_connection(addr: std::net::SocketAddr) -> tokio::net::TcpStream {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut tcp = tokio::net::TcpStream::connect(addr).await.expect("connect");
        tcp.write_all(b"GET / HTTP/1.1\r\nhost: a\r\n\r\n")
            .await
            .expect("write");
        assert!(head_of(&mut tcp).await.starts_with("http/1.1 200"));
        tcp.read_exact(&mut [0; 2]).await.expect("body");
        tokio::time::sleep(Duration::from_millis(50)).await;
        tcp
    }

    /// Serve `router` on a worker that has `places`.
    fn serve_with_places(
        places: usize,
        router: axum::Router,
    ) -> (
        std::net::SocketAddr,
        Arc<aisix_obs::connections::WorkerConnections>,
    ) {
        serve_with_places_and(DownstreamTimeouts::default(), places, router)
    }

    fn serve_with_places_and(
        timeouts: DownstreamTimeouts,
        places: usize,
        router: axum::Router,
    ) -> (
        std::net::SocketAddr,
        Arc<aisix_obs::connections::WorkerConnections>,
    ) {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let numbers = Arc::new(aisix_obs::connections::WorkerConnections::new(
            0,
            places as u64,
        ));
        let limit = ConnectionLimit::new(places, numbers.clone());
        tokio::task::spawn_local(async move {
            let (_retire, retire) = watch::channel(false);
            let (_cancel, cancel) = watch::channel(false);
            let shutdown = ShutdownWatch { retire, cancel };
            accept_loop(
                listener,
                router,
                None,
                timeouts,
                shutdown,
                "test",
                Some(limit),
                None,
                None,
            )
            .await
        });
        (addr, numbers)
    }

    /// hyper has taken all of an HTTP/2 answer long before the kernel has it,
    /// if the client reads slowly. The connection is not idle meanwhile.
    #[tokio::test(flavor = "local")]
    async fn an_http2_connection_is_busy_until_its_answers_are_written() {
        const STREAMS: usize = 100;
        const SIZE: usize = 200 * 1024;
        let answer = axum::routing::get(|| async { vec![b'x'; SIZE] });
        let (addr, numbers) = serve_with_places(1, axum::Router::new().route("/", answer));
        // Room for everything: 1 GiB on each stream.
        let mut slow = raw_http2(addr, 1 << 30, STREAMS as u32).await;

        // Nothing is read, and nobody else gets the place.
        for _ in 0..5 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_no_place(addr).await;
            assert_eq!(numbers.read().busy, 1);
        }
        read_http2_data(&mut slow, STREAMS * SIZE).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!((numbers.read().busy, numbers.read().idle), (0, 1));
    }

    /// Nor is it idle while the end of an answer waits for the client to make
    /// room for it, although hyper has handed over all of it.
    #[tokio::test(flavor = "local")]
    async fn an_http2_connection_is_busy_until_its_client_has_room_for_the_answer() {
        use tokio::io::AsyncWriteExt;

        const SIZE: usize = 73_978;
        const ROOM: usize = 69_631;
        let answer = axum::routing::get(|| async { vec![b'x'; SIZE] });
        let (addr, numbers) = serve_with_places(1, axum::Router::new().route("/", answer));
        let mut slow = raw_http2(addr, ROOM as u32, 1).await;
        read_http2_data(&mut slow, ROOM).await;
        for _ in 0..3 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_no_place(addr).await;
            assert_eq!((numbers.read().busy, numbers.read().idle), (1, 0));
        }
        let more = http2_frame(8, 0, 1, &(1u32 << 20).to_be_bytes());
        slow.write_all(&more).await.expect("write");
        read_http2_data(&mut slow, SIZE - ROOM).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!((numbers.read().busy, numbers.read().idle), (0, 1));

        // A client that gives up the rest of its answer makes it idle too.
        let get = [0x82, 0x86, 0x84, 0x41, 1, b'a'];
        let mut again = http2_frame(4, 0, 0, &[0, 4, 0, 0, 0, 1]);
        again.extend(http2_frame(1, 0x5, 3, &get));
        slow.write_all(&again).await.expect("write");
        read_http2_data(&mut slow, 1).await;
        assert_no_place(addr).await;
        assert_eq!((numbers.read().busy, numbers.read().idle), (1, 0));
        let cancel = http2_frame(3, 0, 3, &8u32.to_be_bytes());
        slow.write_all(&cancel).await.expect("write");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!((numbers.read().busy, numbers.read().idle), (0, 1));
    }

    /// It does not stay busy for a client that takes nothing more of the end.
    #[tokio::test(flavor = "local")]
    async fn an_http2_client_that_does_not_take_its_answer_gives_the_place_up() {
        use tokio::io::AsyncWriteExt;

        const SIZE: usize = 100;
        const STEPS: usize = 4;
        let timeouts = DownstreamTimeouts {
            write_stall: Some(Duration::from_secs(1)),
            ..Default::default()
        };
        let answer = axum::routing::get(|| async { vec![b'x'; SIZE] });
        let router = axum::Router::new().route("/", answer);
        let (addr, numbers) = serve_with_places_and(timeouts, 1, router);
        let mut slow = raw_http2(addr, 1, 1).await;
        read_http2_data(&mut slow, 1).await;

        // As long as it takes something now and then, it is being answered.
        let make_room = |room: usize| http2_frame(8, 0, 1, &(room as u32).to_be_bytes());
        for _ in 0..STEPS {
            tokio::time::sleep(Duration::from_millis(600)).await;
            assert_eq!((numbers.read().busy, numbers.read().idle), (1, 0));
            slow.write_all(&make_room(1)).await.expect("write");
            read_http2_data(&mut slow, 1).await;
        }
        tokio::time::sleep(Duration::from_millis(1_500)).await;
        assert_eq!((numbers.read().busy, numbers.read().idle), (0, 1));

        // As long as nobody needs the place, it can have the rest.
        let rest = SIZE - 1 - STEPS;
        slow.write_all(&make_room(rest)).await.expect("write");
        read_http2_data(&mut slow, rest).await;
    }

    /// The answer on a connection without a place is the last on it. Whatever
    /// the client still has on its way must not cost it that answer.
    #[tokio::test(flavor = "local")]
    async fn a_client_that_is_still_sending_can_read_its_last_answer() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let livez = axum::routing::any(|| async { "ok" });
        let router = axum::Router::new()
            .route("/", axum::routing::get(std::future::pending::<()>))
            .route("/livez", livez);
        let (addr, numbers) = serve_with_places(1, router);
        let _busy = raw_http2(addr, 65_535, 1).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(numbers.read().busy, 1);

        // `/livez` over HTTP/1.1, with a body that nobody reads.
        let mut http1 = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let head = "POST /livez HTTP/1.1\r\nhost: a\r\ncontent-length: 1000000\r\n\r\n";
        http1.write_all(head.as_bytes()).await.expect("write");
        // The same over HTTP/2.
        let mut http2 = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let mut opening = HTTP2_PREFACE.to_vec();
        opening.extend(http2_frame(4, 0, 0, &[]));
        let mut get = vec![0x82, 0x86, 0x44, 6];
        get.extend(b"/livez");
        get.extend([0x41, 1, b'a']);
        opening.extend(http2_frame(1, 0x5, 1, &get));
        opening.extend(http2_frame(6, 1, 0, &[0; 8]));
        http2.write_all(&opening).await.expect("write");

        for (mut client, answer) in [(http1, &b"200 OK"[..]), (http2, b"ok")] {
            // Each is answered and at its end, and goes on sending.
            for _ in 0..3 {
                tokio::time::sleep(Duration::from_millis(100)).await;
                let more = http2_frame(6, 1, 0, &[0; 8]);
                client.write_all(&more).await.expect("no reset");
            }
            let mut got = Vec::new();
            client.read_to_end(&mut got).await.expect("a clean end");
            let found = got.windows(answer.len()).any(|part| part == answer);
            assert!(found, "{}", String::from_utf8_lossy(&got));
        }

        // Nobody waits for a client that has nothing left to send.
        let mut done = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let get = b"GET /livez HTTP/1.1\r\nhost: a\r\n\r\n";
        done.write_all(get).await.expect("write");
        let mut got = Vec::new();
        done.read_to_end(&mut got).await.expect("a clean end");
        assert!(got.starts_with(b"HTTP/1.1 200"));
        let _ = done.write_all(b"G").await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        done.write_all(b"G")
            .await
            .expect_err("the socket is closed");
    }

    fn http2_frame(kind: u8, flags: u8, stream: u32, payload: &[u8]) -> Vec<u8> {
        let mut frame = (payload.len() as u32).to_be_bytes()[1..].to_vec();
        frame.extend([kind, flags]);
        frame.extend(stream.to_be_bytes());
        frame.extend(payload);
        frame
    }

    /// An HTTP/2 client that reads only when it is told to. It has asked for
    /// `/` on each of `streams`, with `room` for each answer.
    async fn raw_http2(
        addr: std::net::SocketAddr,
        room: u32,
        streams: u32,
    ) -> tokio::net::TcpStream {
        let mut opening = HTTP2_PREFACE.to_vec();
        let settings = [&[0, 4][..], &room.to_be_bytes()].concat();
        opening.extend(http2_frame(4, 0, 0, &settings));
        // The connection has room for all of them.
        opening.extend(http2_frame(8, 0, 0, &(1u32 << 30).to_be_bytes()));
        for stream in 0..streams {
            // GET http://a/
            let head = [0x82, 0x86, 0x84, 0x41, 1, b'a'];
            opening.extend(http2_frame(1, 0x5, 2 * stream + 1, &head));
        }
        let mut client = tokio::net::TcpStream::connect(addr).await.expect("connect");
        tokio::io::AsyncWriteExt::write_all(&mut client, &opening)
            .await
            .expect("write");
        client
    }

    /// Read until `size` bytes of answers have come.
    async fn read_http2_data(client: &mut tokio::net::TcpStream, size: usize) {
        use tokio::io::AsyncReadExt;

        let mut data = 0;
        while data < size {
            let mut head = [0; 9];
            client.read_exact(&mut head).await.expect("a frame");
            let length = u32::from_be_bytes([0, head[0], head[1], head[2]]) as usize;
            let read = client.read_exact(&mut vec![0; length]).await;
            read.expect("the frame's payload");
            assert!(!matches!(head[3], 3 | 7), "neither RST_STREAM nor GOAWAY");
            data += if head[3] == 0 { length } else { 0 };
        }
        assert_eq!(data, size);
    }

    /// A new connection finds every place taken.
    async fn assert_no_place(addr: std::net::SocketAddr) {
        let mut client = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let probe = b"GET /livez HTTP/1.1\r\nhost: a\r\n\r\n";
        tokio::io::AsyncWriteExt::write_all(&mut client, probe)
            .await
            .expect("write");
        let head = head_of(&mut client).await;
        assert!(head.contains("\r\nconnection: close\r\n"), "{head}");
    }

    /// The requests of an HTTP/2 connection share its place, and it is idle
    /// once its client has given up the last of them.
    #[tokio::test(flavor = "local")]
    async fn an_http2_connection_is_idle_once_its_requests_are_given_up() {
        let (started, mut starts) = tokio::sync::mpsc::unbounded_channel();
        let router = axum::Router::new().route(
            "/",
            axum::routing::get(move || {
                let _ = started.send(());
                std::future::pending::<()>()
            }),
        );
        let (addr, numbers) = serve_with_places(1, router);
        let (sender, _connection) = http2_client(addr, 65_535).await;
        let mut requests = tokio::task::JoinSet::new();
        for _ in 0..100 {
            let mut sender = sender.clone();
            requests.spawn(async move { http2_answer(&mut sender, "/").await });
        }
        for _ in 0..100 {
            starts.recv().await.expect("each is served");
        }
        let open = || (numbers.read().busy, numbers.read().idle);
        assert_eq!(open(), (1, 0));
        requests.shutdown().await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(open(), (0, 1));
    }

    /// The same, on a pooled connection that has already served a request
    /// and asks to upgrade while the drain ends: it is not idle, so it is
    /// not retired under the running upgrade handler.
    #[tokio::test(flavor = "local")]
    async fn an_upgrade_on_a_pooled_connection_keeps_connection_upgrade_when_the_drain_ends() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        async fn read_head(tcp: &mut tokio::net::TcpStream) -> String {
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                let n = tokio::time::timeout(Duration::from_secs(5), tcp.read(&mut byte))
                    .await
                    .expect("response head in time")
                    .expect("read");
                assert!(n > 0, "closed before a response head: {head:?}");
                head.push(byte[0]);
            }
            String::from_utf8_lossy(&head).to_ascii_lowercase()
        }

        let harness = drain_harness().await;
        let mut tcp = tokio::net::TcpStream::connect(harness.addr)
            .await
            .expect("connect");
        tcp.write_all(b"GET / HTTP/1.1\r\nhost: 127.0.0.1\r\n\r\n")
            .await
            .expect("write");
        let first = read_head(&mut tcp).await;
        assert!(first.starts_with("http/1.1 200"), "{first}");
        let mut body = [0u8; 2];
        tcp.read_exact(&mut body).await.expect("body");

        tcp.write_all(
            b"GET /upgrade-slow HTTP/1.1\r\nhost: 127.0.0.1\r\n\
              connection: upgrade\r\nupgrade: websocket\r\n\r\n",
        )
        .await
        .expect("write");
        // The handler is now running; the drain ends under it.
        tokio::time::sleep(Duration::from_millis(100)).await;
        harness.retire.send(true).expect("retire");
        harness.cancel.send(true).expect("cancel");

        let head = read_head(&mut tcp).await;
        assert!(head.starts_with("http/1.1 101"), "{head}");
        assert!(head.contains("\r\nconnection: upgrade\r\n"), "{head}");
        drop(tcp);
        harness.serving.await.expect("join").expect("serve");
    }

    /// The whole of AISIX-Cloud#1395: an HTTP/2 downstream is told to
    /// retire when the drain STARTS, not when the listener finally
    /// closes. Asserted against a real hyper client, because GOAWAY is
    /// only observable as a peer: the connection future resolves once
    /// the frame lands and the streams it permits are done.
    #[tokio::test(flavor = "local")]
    async fn an_http2_downstream_is_retired_when_the_drain_starts() {
        use http_body_util::BodyExt;

        let harness = drain_harness().await;
        let tcp = tokio::net::TcpStream::connect(harness.addr)
            .await
            .expect("connect");
        let (mut sender, conn) = hyper::client::conn::http2::handshake::<_, _, axum::body::Body>(
            hyper_util::rt::TokioExecutor::new(),
            hyper_util::rt::TokioIo::new(tcp),
        )
        .await
        .expect("h2 handshake");
        let driving = tokio::spawn(conn);

        let response = sender
            .send_request(
                axum::http::Request::builder()
                    .uri("/")
                    .body(axum::body::Body::empty())
                    .expect("request"),
            )
            .await
            .expect("first request");
        assert_eq!(response.status(), 200);
        response.into_body().collect().await.expect("body");

        // A stream still running when the drain starts. GOAWAY asks the
        // peer to open no NEW streams; RFC 9113 §6.8's second frame names
        // this one as processed, so it has to be answered, not reset.
        let slow = sender
            .send_request(
                axum::http::Request::builder()
                    .uri("/slow")
                    .body(axum::body::Body::empty())
                    .expect("request"),
            )
            .await;

        // The drain starts. The listener is NOT closed; the only thing
        // that can reach this peer is a frame.
        harness.retire.send(true).expect("retire");

        let slow = slow.expect("in-flight response head");
        assert_eq!(slow.status(), 200);
        assert_eq!(
            slow.into_body()
                .collect()
                .await
                .expect("in-flight body")
                .to_bytes(),
            "ok".as_bytes(),
            "GOAWAY must not cut off a stream it named as processed",
        );

        let ended = tokio::time::timeout(Duration::from_secs(5), driving)
            .await
            .expect("the h2 connection must end after GOAWAY, not hang until the listener closes")
            .expect("join");
        assert!(
            ended.is_ok(),
            "GOAWAY should end the connection cleanly, not error it: {ended:?}",
        );

        harness.cancel.send(true).expect("cancel");
        let _ = tokio::time::timeout(Duration::from_secs(5), harness.serving).await;
    }

    /// The real `accept_loop` over `router`.
    fn serve(
        router: axum::Router,
        timeouts: DownstreamTimeouts,
        drain: Option<std::sync::Arc<aisix_proxy::LivezState>>,
    ) -> DrainHarness {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let (retire, retire_rx) = watch::channel(false);
        let (cancel, cancel_rx) = watch::channel(false);
        let shutdown = ShutdownWatch {
            retire: retire_rx,
            cancel: cancel_rx,
        };
        let serving = tokio::task::spawn_local(accept_loop(
            listener,
            router,
            None,
            timeouts,
            shutdown,
            "test",
            limit(),
            drain,
            None,
        ));
        DrainHarness {
            addr,
            retire,
            cancel,
            serving,
        }
    }

    /// Send `opening` and report how many seconds later the gateway closes
    /// the connection.
    async fn closed_after(addr: std::net::SocketAddr, opening: &[u8]) -> u64 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut tcp = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let opened = tokio::time::Instant::now();
        tcp.write_all(opening).await.expect("write");
        let mut answer = Vec::new();
        tokio::time::timeout(Duration::from_secs(3600), tcp.read_to_end(&mut answer))
            .await
            .expect("the connection must be closed")
            .ok();
        opened.elapsed().as_secs()
    }

    #[tokio::test(flavor = "local", start_paused = true)]
    async fn a_first_request_that_does_not_arrive_whole_is_not_waited_for() {
        let harness = serve(axum::Router::new(), DownstreamTimeouts::default(), None);
        for opening in [&b"GET / HTTP/1.1\r\nHost: x\r\n"[..], b"PRI * HTTP/2.0\r\n"] {
            let closed = closed_after(harness.addr, opening).await;
            assert!((60..62).contains(&closed), "closed after {closed}s");
        }
    }

    type Http2Sender = hyper::client::conn::http2::SendRequest<axum::body::Body>;

    /// An HTTP/2 client that lets the gateway send `window` bytes of each
    /// response before it reads them.
    async fn http2_client(
        addr: std::net::SocketAddr,
        window: u32,
    ) -> (Http2Sender, tokio::task::JoinHandle<hyper::Result<()>>) {
        let tcp = tokio::net::TcpStream::connect(addr).await.expect("connect");
        // Nagle would hold a PING's answer back for real milliseconds, which
        // are minutes on a paused clock.
        tcp.set_nodelay(true).expect("nodelay");
        let (sender, conn) =
            hyper::client::conn::http2::Builder::new(hyper_util::rt::TokioExecutor::new())
                .initial_stream_window_size(window)
                .handshake(hyper_util::rt::TokioIo::new(tcp))
                .await
                .expect("h2 handshake");
        (sender, tokio::spawn(conn))
    }

    async fn http2_get(sender: &mut Http2Sender, path: &str) -> hyper::body::Incoming {
        let response = http2_answer(sender, path).await;
        assert_eq!(response.status(), 200);
        response.into_body()
    }

    async fn http2_answer(
        sender: &mut Http2Sender,
        path: &str,
    ) -> axum::http::Response<hyper::body::Incoming> {
        let request = axum::http::Request::builder()
            .uri(path)
            .body(axum::body::Body::empty())
            .expect("request");
        sender.send_request(request).await.expect("response head")
    }

    #[tokio::test(flavor = "local", start_paused = true)]
    async fn an_http2_client_is_closed_when_it_is_gone_and_not_when_it_is_idle() {
        use http_body_util::BodyExt;

        let router = axum::Router::new().route("/", axum::routing::get(|| async { "ok" }));
        let harness = serve(router, DownstreamTimeouts::default(), None);

        // The preface and an empty SETTINGS frame, and never another byte.
        let mut opening = HTTP2_PREFACE.to_vec();
        opening.extend_from_slice(&[0, 0, 0, 4, 0, 0, 0, 0, 0]);
        let closed = closed_after(harness.addr, &opening).await;
        assert!((120..=182).contains(&closed), "closed after {closed}s");

        let (mut sender, conn) = http2_client(harness.addr, 65_535).await;
        tokio::time::sleep(Duration::from_secs(1800)).await;
        assert!(
            !conn.is_finished(),
            "an idle client that answers was closed"
        );
        let body = http2_get(&mut sender, "/").await;
        assert_eq!(body.collect().await.expect("body").to_bytes(), "ok");
    }

    /// Only the stream the client stopped reading ends; neither its
    /// neighbours nor a stream whose own upstream is silent do.
    #[tokio::test(flavor = "local")]
    async fn an_http2_stream_nobody_reads_is_reset_alone() {
        use http_body_util::BodyExt;

        const LARGE: usize = 512 * 1024;
        let router = axum::Router::new()
            .route("/large", axum::routing::get(|| async { vec![b'x'; LARGE] }))
            .route(
                "/silent",
                axum::routing::get(|| async {
                    axum::body::Body::from_stream(one_late_chunk(Duration::from_secs(4), "late"))
                }),
            );
        let timeouts = DownstreamTimeouts {
            write_stall: Some(Duration::from_secs(1)),
            ..Default::default()
        };
        let harness = serve(router, timeouts, None);
        let (mut sender, conn) = http2_client(harness.addr, 32 * 1024).await;

        let mut unread = http2_get(&mut sender, "/large").await;
        let silent = http2_get(&mut sender, "/silent").await;
        let mut slow = http2_get(&mut sender, "/large").await;
        let mut read = 0;
        while let Some(frame) = slow.frame().await {
            let frame = frame.expect("a slow reader is not cut");
            read += frame.into_data().unwrap().len();
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(read, LARGE);
        assert_eq!(silent.collect().await.expect("silent").to_bytes(), "late");

        // Reading only now shows that the gateway had already reset the
        // stream: the rest never comes. (hyper's client reports a CANCEL as
        // the end of the body.)
        let mut got = 0;
        while let Some(Ok(frame)) = unread.frame().await {
            got += frame.into_data().unwrap().len();
        }
        assert!(got < LARGE, "{got} bytes arrived");
        assert!(!conn.is_finished());
    }

    fn one_late_chunk(
        after: Duration,
        data: &'static str,
    ) -> impl futures::Stream<Item = std::io::Result<&'static str>> {
        futures::stream::once(async move {
            tokio::time::sleep(after).await;
            Ok(data)
        })
    }

    /// A connection whose request never ends holds a listener that counts
    /// requests, and one that does not only for the fixed bound.
    #[tokio::test(flavor = "local", start_paused = true)]
    async fn the_drain_waits_for_requests_and_not_for_connections() {
        use tokio::io::AsyncWriteExt;

        let router = || {
            axum::Router::new().route(
                "/",
                axum::routing::get(std::future::pending::<&'static str>),
            )
        };
        let livez = std::sync::Arc::new(aisix_proxy::LivezState::new());
        livez.enter();
        let counting = serve(router(), DownstreamTimeouts::default(), Some(livez.clone()));
        let other = serve(router(), DownstreamTimeouts::default(), None);
        let mut clients = Vec::new();
        for harness in [&counting, &other] {
            let mut tcp = tokio::net::TcpStream::connect(harness.addr)
                .await
                .expect("connect");
            tcp.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
                .await
                .expect("write");
            clients.push(tcp);
        }
        tokio::time::sleep(Duration::from_secs(1)).await;

        let cancelled = tokio::time::Instant::now();
        counting.cancel.send(true).expect("cancel");
        other.cancel.send(true).expect("cancel");
        other.serving.await.expect("join").expect("serve");
        assert_eq!(cancelled.elapsed().as_secs(), 180);

        tokio::time::sleep(Duration::from_secs(3600)).await;
        assert!(!counting.serving.is_finished(), "a request was in flight");
        livez.leave();
        let left = tokio::time::Instant::now();
        counting.serving.await.expect("join").expect("serve");
        assert!(left.elapsed().as_secs() <= 181);
    }

    /// The other half of the same decision. An HTTP/1.1 connection is
    /// retired in band, by `Connection: close` on the responses it
    /// carries — never by the server closing it. Disabling keep-alive
    /// here would close an idle pooled connection, and a client
    /// dispatching onto it in that instant loses the request
    /// (AISIX-Cloud#1394).
    #[tokio::test(flavor = "local")]
    async fn an_http1_downstream_is_not_closed_when_the_drain_starts() {
        let harness = drain_harness().await;
        let tcp = tokio::net::TcpStream::connect(harness.addr)
            .await
            .expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake::<_, axum::body::Body>(
            hyper_util::rt::TokioIo::new(tcp),
        )
        .await
        .expect("h1 handshake");
        let driving = tokio::spawn(conn);

        get_ok(&mut sender).await.expect("first request");

        harness.retire.send(true).expect("retire");
        tokio::time::sleep(Duration::from_millis(100)).await;

        get_ok(&mut sender)
            .await
            .expect("the connection must still serve after the drain starts");
        assert!(
            !driving.is_finished(),
            "h1 connection was closed by the server"
        );

        harness.cancel.send(true).expect("cancel");
        let _ = tokio::time::timeout(Duration::from_secs(5), harness.serving).await;
    }

    /// Retiring connections must not take the listener with it. A
    /// balancer only learns about the `/readyz` 503 on its next probe,
    /// and everything it routes here in between still has to be served.
    #[tokio::test(flavor = "local")]
    async fn the_listener_keeps_accepting_after_the_drain_starts() {
        let harness = drain_harness().await;
        harness.retire.send(true).expect("retire");
        tokio::time::sleep(Duration::from_millis(100)).await;

        let tcp = tokio::net::TcpStream::connect(harness.addr)
            .await
            .expect("a connection opened during the drain must be accepted");
        let (mut sender, conn) = hyper::client::conn::http1::handshake::<_, axum::body::Body>(
            hyper_util::rt::TokioIo::new(tcp),
        )
        .await
        .expect("h1 handshake");
        let _driving = tokio::spawn(conn);
        get_ok(&mut sender)
            .await
            .expect("a request arriving during the drain must be served");

        harness.cancel.send(true).expect("cancel");
        let _ = tokio::time::timeout(Duration::from_secs(5), harness.serving).await;
    }

    /// The listener staying open is only worth something if what it
    /// accepts is actually served. A connection opened during the drain
    /// is retired the moment it is accepted, because `retire` is already
    /// true — so this asks the question that matters: does its FIRST
    /// request still get an answer, or did retiring it refuse exactly
    /// the traffic the open listener exists to take?
    ///
    /// RFC 9113 §6.8's two-phase form is what makes the answer yes. The
    /// advisory `GOAWAY(2^31-1)` goes out first and explicitly allows
    /// in-flight stream creation; the settled GOAWAY that bounds it only
    /// follows a PING round trip. The request lands inside that window
    /// and is one of the streams the second frame names as processed.
    #[tokio::test(flavor = "local")]
    async fn an_http2_connection_opened_during_the_drain_still_serves_its_request() {
        use http_body_util::BodyExt;

        let harness = drain_harness().await;
        harness.retire.send(true).expect("retire");
        tokio::time::sleep(Duration::from_millis(100)).await;

        let tcp = tokio::net::TcpStream::connect(harness.addr)
            .await
            .expect("a connection opened during the drain must be accepted");
        let (mut sender, conn) = hyper::client::conn::http2::handshake::<_, _, axum::body::Body>(
            hyper_util::rt::TokioExecutor::new(),
            hyper_util::rt::TokioIo::new(tcp),
        )
        .await
        .expect("h2 handshake");
        let _driving = tokio::spawn(conn);

        let response = sender
            .send_request(
                axum::http::Request::builder()
                    .uri("/")
                    .body(axum::body::Body::empty())
                    .expect("request"),
            )
            .await
            .expect("a request arriving during the drain must be served");
        assert_eq!(response.status(), 200);
        assert_eq!(
            response
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
            "ok".as_bytes(),
        );

        harness.cancel.send(true).expect("cancel");
        let _ = tokio::time::timeout(Duration::from_secs(5), harness.serving).await;
    }

    /// And the end of the drain does close it, and does return — an
    /// accept loop that outlived its cancel would hold the process up
    /// until the platform killed it.
    #[tokio::test(flavor = "local")]
    async fn the_listener_stops_accepting_when_the_drain_ends() {
        let harness = drain_harness().await;
        let tcp = tokio::net::TcpStream::connect(harness.addr)
            .await
            .expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake::<_, axum::body::Body>(
            hyper_util::rt::TokioIo::new(tcp),
        )
        .await
        .expect("h1 handshake");
        let _driving = tokio::spawn(conn);
        get_ok(&mut sender).await.expect("first request");

        harness.cancel.send(true).expect("cancel");
        let served = tokio::time::timeout(Duration::from_secs(5), harness.serving)
            .await
            .expect("accept_loop must return once the drain ends")
            .expect("join");
        assert!(served.is_ok(), "{served:?}");

        assert!(
            tokio::net::TcpStream::connect(harness.addr)
                .await
                .and_then(|s| s.peer_addr())
                .is_err(),
            "the listener must be closed once the drain has ended",
        );
    }

    /// The count is what tells an operator during a drain whether the
    /// balancer has stopped routing here. Nothing else checks that the
    /// slot comes back: every drain assertion is "at least one", so a
    /// guard that outlived its connection would keep them all green
    /// while the number climbed for the life of the process.
    #[tokio::test(flavor = "local")]
    async fn an_accepted_connection_holds_a_slot_until_its_task_ends() {
        let livez = std::sync::Arc::new(aisix_proxy::LivezState::new());
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let (_retire, retire_rx) = watch::channel(false);
        let (cancel, cancel_rx) = watch::channel(false);
        let router = axum::Router::new().route("/", axum::routing::get(|| async { "ok" }));
        let serving = tokio::task::spawn_local(accept_loop(
            listener,
            router,
            None,
            DownstreamTimeouts::default(),
            ShutdownWatch {
                retire: retire_rx,
                cancel: cancel_rx,
            },
            "test",
            limit(),
            Some(livez.clone()),
            None,
        ));

        let tcp = tokio::net::TcpStream::connect(addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake::<_, axum::body::Body>(
            hyper_util::rt::TokioIo::new(tcp),
        )
        .await
        .expect("h1 handshake");
        let driving = tokio::spawn(conn);
        get_ok(&mut sender).await.expect("first request");
        assert_eq!(livez.open_connections(), 1);

        drop(sender);
        let _ = driving.await;
        for _ in 0..50 {
            if livez.open_connections() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            livez.open_connections(),
            0,
            "the slot must go back when the connection's task ends",
        );

        cancel.send(true).expect("cancel");
        let _ = tokio::time::timeout(Duration::from_secs(5), serving).await;
    }

    /// Real end-to-end inbound TLS 1.3 handshake + access-log verification
    /// (`api7/aisix#1495` + `#1496`):
    /// 1. Default `proxy.tls` (`post_quantum_key_exchange = true`) + PQ client
    ///    -> negotiates `X25519MLKEM768` and emits `tls_protocol=TLSv1.3` +
    ///    `tls_group=X25519MLKEM768` in the `"proxy request completed"` line.
    /// 2. Default `proxy.tls` + classical-only client -> negotiates `X25519`
    ///    and logs `tls_group=X25519`.
    /// 3. `proxy.tls.post_quantum_key_exchange = false` + PQ-capable client ->
    ///    negotiates `X25519` and logs `tls_group=X25519`.
    /// 4. Plaintext HTTP listener -> omits `tls_protocol` and `tls_group`.
    #[test]
    fn inbound_tls_pqc_toggle_and_access_log_tls_group() {
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tracing_subscriber::fmt::MakeWriter;
        use tracing_subscriber::{fmt, EnvFilter};

        #[derive(Clone, Default)]
        struct BufWriter(Arc<Mutex<Vec<u8>>>);
        impl BufWriter {
            fn take(&self) -> String {
                let mut guard = self.0.lock().unwrap();
                let s = String::from_utf8_lossy(&guard).into_owned();
                guard.clear();
                s
            }
        }
        impl std::io::Write for BufWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl<'a> MakeWriter<'a> for BufWriter {
            type Writer = BufWriter;
            fn make_writer(&'a self) -> Self::Writer {
                self.clone()
            }
        }

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();

        // Generate a real CA + localhost server cert on disk for `downstream_tls_acceptor`.
        let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let ca_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        let ca_cert = ca_params.self_signed(&ca_kp).unwrap();
        let mut leaf_params = rcgen::CertificateParams::new(vec!["localhost".to_string()]).unwrap();
        leaf_params
            .subject_alt_names
            .push(rcgen::SanType::IpAddress(std::net::IpAddr::V4(
                std::net::Ipv4Addr::LOCALHOST,
            )));
        let leaf_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        let leaf_cert = leaf_params.signed_by(&leaf_kp, &ca_cert, &ca_kp).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let cert_path = dir.path().join("server.pem");
        let key_path = dir.path().join("server.key");
        std::fs::write(&cert_path, leaf_cert.pem()).unwrap();
        std::fs::write(&key_path, leaf_kp.serialize_pem()).unwrap();

        let mut ca_roots = rustls::RootCertStore::empty();
        let certs = rustls_pemfile::certs(&mut ca_cert.pem().as_bytes())
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        ca_roots.add_parsable_certificates(certs);

        let pq_client_cfg = {
            let mut cfg = rustls::ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::aws_lc_rs::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(ca_roots.clone())
            .with_no_client_auth();
            cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
            Arc::new(cfg)
        };
        let classical_client_cfg = {
            let mut cfg = rustls::ClientConfig::builder_with_provider(
                aisix_gateway::upstream_tls::classical_crypto_provider(),
            )
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(ca_roots)
            .with_no_client_auth();
            cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
            Arc::new(cfg)
        };

        let writer = BufWriter::default();
        let subscriber = fmt()
            .with_writer(writer.clone())
            .with_ansi(false)
            .with_target(false)
            .with_env_filter(EnvFilter::new("info"))
            .finish();

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build_local(Default::default())
            .unwrap();

        tracing::subscriber::with_default(subscriber, || {
            rt.block_on(async {
                let make_proxy_router = || {
                    let proxy_cfg = aisix_core::ProxyConfig {
                        addr: "127.0.0.1:0".into(),
                        request_body_limit_bytes: 0,
                        tls: None,
                        listeners: Vec::new(),
                        real_ip: Default::default(),
                        request_id: Default::default(),
                        workers: None,
                        max_connections_per_worker: 2048,
                        url_rewrites: Vec::new(),
                        expose_debug_headers: false,
                    };
                    let state = aisix_proxy::ProxyState::new(
                        aisix_core::SnapshotHandle::new(aisix_core::AisixSnapshot::default()),
                        Arc::new(aisix_gateway::Hub::new()),
                        &proxy_cfg,
                    );
                    aisix_proxy::build_router(state)
                };

                async fn send_https_request(
                    addr: std::net::SocketAddr,
                    client_cfg: Arc<rustls::ClientConfig>,
                ) -> Option<rustls::NamedGroup> {
                    let connector = tokio_rustls::TlsConnector::from(client_cfg);
                    let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
                    let name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
                    let mut tls = connector.connect(name, tcp).await.unwrap();
                    let group = tls
                        .get_ref()
                        .1
                        .negotiated_key_exchange_group()
                        .map(|g| g.name());
                    // Unauthenticated request to /v1/chat/completions triggers an
                    // auth-denial access log line through the real proxy stack.
                    tls.write_all(
                        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    )
                    .await
                    .unwrap();
                    let mut resp = Vec::new();
                    let _ = tls.read_to_end(&mut resp).await;
                    assert!(
                        String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 401"),
                        "expected 401 from proxy auth, got: {}",
                        String::from_utf8_lossy(&resp)
                    );
                    group
                }

                // Wait briefly for the server-side connection task to drop its
                // response body and flush the access-log line. Accumulate chunks
                // so earlier non-matching log lines never cause a later line to
                // be discarded, and give slow CI runners a generous 5s deadline.
                async fn wait_for_access_log(writer: &BufWriter) -> String {
                    let mut acc = String::new();
                    for _ in 0..500 {
                        acc.push_str(&writer.take());
                        if acc.contains("proxy request completed") {
                            return acc;
                        }
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    panic!("timed out waiting for access log line; saw: {acc}");
                }

                fn assert_log_field(log: &str, key: &str, val: &str) {
                    let bare = format!("{key}={val}");
                    let quoted = format!("{key}=\"{val}\"");
                    assert!(
                        log.split_whitespace()
                            .any(|token| token == bare || token == quoted),
                        "expected exact field {key}={val} in log: {log}"
                    );
                }

                // Case 1 & 2: Default proxy.tls (`post_quantum_key_exchange = true`)
                {
                    let tls_cfg = aisix_core::TlsConfig {
                        cert_file: cert_path.to_string_lossy().into_owned(),
                        key_file: key_path.to_string_lossy().into_owned(),
                        post_quantum_key_exchange: true,
                        min_version: None,
                        key_exchange_groups: None,
                    };
                    let acceptor = downstream_tls_acceptor(&tls_cfg, "proxy.tls").await.unwrap();
                    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
                    let addr = listener.local_addr().unwrap();
                    let (_retire, retire_rx) = watch::channel(false);
                    let (cancel, cancel_rx) = watch::channel(false);
                    let serving = tokio::task::spawn_local(accept_loop(
                        listener,
                        make_proxy_router(),
                        Some(acceptor),
                        DownstreamTimeouts::default(),
                        ShutdownWatch {
                            retire: retire_rx,
                            cancel: cancel_rx,
                        },
                        "test-tls-pq",
                        limit(),
                        None,
                        None,
                    ));

                    // 1a. PQ client -> X25519MLKEM768
                    let _ = writer.take();
                    let group = send_https_request(addr, pq_client_cfg.clone()).await;
                    assert_eq!(group, Some(rustls::NamedGroup::X25519MLKEM768));
                    let log = wait_for_access_log(&writer).await;
                    assert_log_field(&log, "tls_protocol", "TLSv1.3");
                    assert_log_field(&log, "tls_group", "X25519MLKEM768");

                    // 1b. Classical-only client -> X25519
                    let group = send_https_request(addr, classical_client_cfg.clone()).await;
                    assert_eq!(group, Some(rustls::NamedGroup::X25519));
                    let log = wait_for_access_log(&writer).await;
                    assert_log_field(&log, "tls_protocol", "TLSv1.3");
                    assert_log_field(&log, "tls_group", "X25519");

                    cancel.send(true).unwrap();
                    tokio::time::timeout(Duration::from_secs(5), serving)
                        .await
                        .expect("listener shutdown timed out")
                        .expect("listener task panicked")
                        .expect("listener exited with error");
                }

                // Case 3: proxy.tls.post_quantum_key_exchange = false + PQ-capable client
                {
                    let tls_cfg = aisix_core::TlsConfig {
                        cert_file: cert_path.to_string_lossy().into_owned(),
                        key_file: key_path.to_string_lossy().into_owned(),
                        post_quantum_key_exchange: false,
                        min_version: None,
                        key_exchange_groups: None,
                    };
                    let acceptor = downstream_tls_acceptor(&tls_cfg, "proxy.tls").await.unwrap();
                    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
                    let addr = listener.local_addr().unwrap();
                    let (_retire, retire_rx) = watch::channel(false);
                    let (cancel, cancel_rx) = watch::channel(false);
                    let serving = tokio::task::spawn_local(accept_loop(
                        listener,
                        make_proxy_router(),
                        Some(acceptor),
                        DownstreamTimeouts::default(),
                        ShutdownWatch {
                            retire: retire_rx,
                            cancel: cancel_rx,
                        },
                        "test-tls-classical",
                        limit(),
                        None,
                        None,
                    ));

                    let _ = writer.take();
                    let group = send_https_request(addr, pq_client_cfg.clone()).await;
                    assert_eq!(
                        group,
                        Some(rustls::NamedGroup::X25519),
                        "server with post_quantum_key_exchange=false must negotiate classical X25519"
                    );
                    let log = wait_for_access_log(&writer).await;
                    assert_log_field(&log, "tls_protocol", "TLSv1.3");
                    assert_log_field(&log, "tls_group", "X25519");
                    assert!(!log.contains("X25519MLKEM768"), "{log}");

                    cancel.send(true).unwrap();
                    tokio::time::timeout(Duration::from_secs(5), serving)
                        .await
                        .expect("listener shutdown timed out")
                        .expect("listener task panicked")
                        .expect("listener exited with error");
                }

                // Case 4: Plaintext HTTP listener omits tls_protocol and tls_group
                {
                    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
                    let addr = listener.local_addr().unwrap();
                    let (_retire, retire_rx) = watch::channel(false);
                    let (cancel, cancel_rx) = watch::channel(false);
                    let serving = tokio::task::spawn_local(accept_loop(
                        listener,
                        make_proxy_router(),
                        None,
                        DownstreamTimeouts::default(),
                        ShutdownWatch {
                            retire: retire_rx,
                            cancel: cancel_rx,
                        },
                        "test-http",
                        limit(),
                        None,
                        None,
                    ));

                    let _ = writer.take();
                    let mut tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
                    tcp.write_all(
                        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    )
                    .await
                    .unwrap();
                    let mut resp = Vec::new();
                    let _ = tcp.read_to_end(&mut resp).await;
                    assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 401"));
                    let log = wait_for_access_log(&writer).await;
                    assert!(!log.contains("tls_protocol"), "{log}");
                    assert!(!log.contains("tls_group"), "{log}");

                    cancel.send(true).unwrap();
                    tokio::time::timeout(Duration::from_secs(5), serving)
                        .await
                        .expect("listener shutdown timed out")
                        .expect("listener task panicked")
                        .expect("listener exited with error");
                }
            });
        });
    }
}
