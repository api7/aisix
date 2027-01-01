//! aisix-obs — observability primitives shared by the proxy and admin
//! crates.
//!
//! Scope for PR #14:
//! - [`init_tracing`] installs the process-wide tracing subscriber.
//! - [`access_log::AccessLog`] — one-line structured request log, called
//!   by the proxy handler at end-of-request.
//! - [`metrics::Metrics`] — Prometheus counters + histogram for
//!   requests/duration/rate-limits/tokens.
//! - [`sink`] — pluggable observability-sink framework: the
//!   capability-typed [`sink::ObservabilitySink`] adapter contract
//!   (AISIX-Cloud#692).

#![deny(rust_2018_idioms)]

pub mod access_log;
pub mod connections;
pub mod genai;
pub mod hanging_worker;
pub mod heap_profile;
mod idle_series;
mod log_format;
mod log_writer;
pub mod memory;
pub mod metric_labels;
pub mod metrics;
pub mod otlp_http_sink;
pub mod output;
mod prometheus;
mod sampling;
mod scrape;
pub mod sink;
pub mod sse_diagnostics;
pub mod trace;
pub mod usage;
pub mod usage_delivery;

use std::io::IsTerminal as _;
use std::sync::OnceLock;
use std::time::Duration;

use aisix_core::{LogFormat, LogOutput, ObservabilityConfig};
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

pub use access_log::{
    request_failed_message, AccessLog, AccessLogRecord, CacheAccessLog, DownstreamTlsInfo,
    McpAccessLog, SemanticAccessLog, SemanticFallback,
};
pub use genai::{
    genai_provider_name, GenAiRequestParams, HttpServerFacts, RequestFields, SpanFacts,
    UpstreamFacts,
};
pub use metrics::{
    client_type_from_user_agent, A2aCallOutcome, A2aLabels, BudgetGauges, BudgetLabels,
    CancelledLabels, ClientTypeClassifier, DeploymentLabels, DeploymentState, ErrorSource,
    GaugeFamily, GaugeLiveness, HistogramBuckets, LatencyLabels, LatencySide, LiveGaugeSeries,
    LlmUsage, Metrics, RequestLabels, RequestOutcome, UsageEventLabels, UsageLabels,
};
pub use otlp_http_sink::{content_capture_cap, OtlpHttpFanOut, OtlpSink};
pub use output::{
    responses_finish_reason, OutputCapture, OutputCollector, OutputWire, ResponsesFinishObserver,
};
pub use sampling::RequestSampling;
pub use sink::{
    AliyunSlsSink, BatchUnit, CapturedContent, ChannelKey, DatadogSink, EventBatch,
    ExporterPipelines, IdempotencyMarker, IdempotencyScheme, ObservabilitySink, OrderingScope,
    PipelineConfig, SinkAck, SinkCapabilities, SinkContent, SinkError, SinkHandle, SinkHealth,
    SinkPipeline, SinkRecord, SinkResult, SinkStatsSnapshot, SCHEMA_VERSION,
};
pub use trace::{
    parse_traceparent, screen_tracestate, RemoteTraceContext, RequestTraceBundle, SpanEmit,
    SpanRole, TraceEmission, TRACEPARENT_HEADER, TRACESTATE_HEADER,
};
pub use usage::{
    clip_model_name, EstimatedCounts, InternalCallPurpose, ResourceTags, UsageAdmission,
    UsageEvent, UsageRequest, UsageSink,
};
pub use usage_delivery::UsageDeliveryHealth;

#[derive(Debug, thiserror::Error)]
pub enum ObsError {
    #[error("invalid log filter directive {directive:?}: {source}")]
    Filter {
        directive: String,
        #[source]
        source: tracing_subscriber::filter::ParseError,
    },
    #[error("tracing subscriber already initialised")]
    AlreadyInitialised,
}

/// Third-party log targets pinned below WARN. Applied after the
/// configured level and after `RUST_LOG`, so they hold for these targets
/// either way — a `log`-crate record's level is fixed at its callsite and
/// a subscriber can only filter it, never re-level it, so keeping these
/// out of the log is the available form of "not a warning".
///
/// `lofty` is the audio-metadata reader behind the transcription duration
/// probe (`aisix-proxy::audio`). Every real mp3 upload logs one or more
/// parse observations at WARN — `Chunk exceeds reader size, stopping`,
/// `MPEG: Using bitrate to estimate duration` — that describe the
/// uploaded container, not a gateway fault, and that no operator can act
/// on: the probe already treats an unreadable file as a zero cost basis
/// rather than an error. Left at WARN they turn every transcription into
/// a warning line and fail the e2e log scan (#998).
const QUIET_TARGETS: &[&str] = &["lofty=error"];

/// The access log's own target, which [`build_filter`] keeps at `info` while
/// `observability.access_log` is on: that switch decides whether the lines are
/// written, and the log level decides about everything else.
const ACCESS_LOG_DIRECTIVE: &str = "aisix_obs::access_log=info";

/// Target of the FIPS build's startup line stating that FIPS 140-3 mode is
/// on. [`build_filter`] keeps it at `info` whatever the level: that line is
/// the evidence an operator or auditor reads, and the default level is
/// `warn`.
pub const FIPS_STATUS_TARGET: &str = "aisix::fips";
const FIPS_STATUS_DIRECTIVE: &str = "aisix::fips=info";

/// Target of startup warnings about unknown configuration keys.
/// [`build_filter`] keeps it at `warn` whatever the level, so those warnings
/// stay visible without bypassing the configured log format or output stream.
pub const CONFIG_WARNING_TARGET: &str = "aisix::config";
const CONFIG_WARNING_DIRECTIVE: &str = "aisix::config=warn";

/// Whether `log_level` is a lone word that names no level. The filter syntax
/// reads such a word as a module name, so `warning` would mean "only the
/// module called warning" and silence everything else.
fn is_unknown_level(log_level: &str) -> bool {
    let word = log_level.trim();
    word.chars().all(|c| c.is_ascii_alphabetic())
        && !word.is_empty()
        && !word.starts_with("aisix")
        && word
            .parse::<tracing_subscriber::filter::LevelFilter>()
            .is_err()
}

/// The subscriber's level filter: `RUST_LOG` when set, else the
/// configured level, with [`QUIET_TARGETS`], [`FIPS_STATUS_DIRECTIVE`],
/// [`CONFIG_WARNING_DIRECTIVE`] and, when the access log is on,
/// [`ACCESS_LOG_DIRECTIVE`] applied on top.
fn build_filter(cfg: &ObservabilityConfig) -> Result<EnvFilter, ObsError> {
    let level = if is_unknown_level(&cfg.log_level) {
        ObservabilityConfig::default().log_level
    } else {
        cfg.log_level.clone()
    };
    // Compose and Kubernetes manifests commonly leave it set and empty, which
    // the filter syntax reads as "log nothing".
    let from_env = std::env::var(EnvFilter::DEFAULT_ENV)
        .ok()
        .filter(|directives| !directives.trim().is_empty())
        .and_then(|directives| EnvFilter::try_new(directives).ok());
    let filter = from_env
        .map_or_else(|| EnvFilter::try_new(&level), Ok)
        .map_err(|source| ObsError::Filter {
            directive: cfg.log_level.clone(),
            source,
        })?;
    Ok(apply_fixed_directives(filter, cfg))
}

fn apply_fixed_directives(mut filter: EnvFilter, cfg: &ObservabilityConfig) -> EnvFilter {
    let access_log = cfg.access_log.then_some(ACCESS_LOG_DIRECTIVE);
    let fixed = QUIET_TARGETS
        .iter()
        .copied()
        .chain([FIPS_STATUS_DIRECTIVE, CONFIG_WARNING_DIRECTIVE]);
    for directive in fixed.chain(access_log) {
        filter = filter.add_directive(directive.parse().expect("the fixed directives are valid"));
    }
    filter
}

/// Drops the TRACE lines of `tungstenite::handshake::client`: one of them is
/// the whole upgrade request, the upstream credential in its headers included.
/// A layer of its own, since any directive in [`EnvFilter`] can be outranked by
/// one the operator sets.
fn no_upgrade_request<S: tracing::Subscriber>() -> impl tracing_subscriber::Layer<S> {
    tracing_subscriber::filter::filter_fn(|meta| {
        *meta.level() != tracing::Level::TRACE || meta.target() != "tungstenite::handshake::client"
    })
}

fn build_fmt_layer<S, W>(
    format: LogFormat,
    is_tty: bool,
    writer: W,
) -> Box<dyn tracing_subscriber::Layer<S> + Send + Sync>
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    W: for<'a> tracing_subscriber::fmt::MakeWriter<'a> + Send + Sync + 'static,
{
    match format {
        LogFormat::Text if is_tty => fmt::layer().with_ansi(true).with_writer(writer).boxed(),
        LogFormat::Text => log_format::plain_layer(writer).boxed(),
        // Keep event fields under `fields` (no `flatten_event`) so fields such
        // as `level` or `target` on an event never collide with the envelope.
        LogFormat::Json => fmt::layer().json().with_writer(writer).boxed(),
    }
}

/// Install a process-wide tracing subscriber.
pub fn init_tracing(cfg: &ObservabilityConfig) -> Result<(), ObsError> {
    let filter = build_filter(cfg)?;

    // Events go through a bounded queue and one writer thread, so a log
    // consumer that stops reading costs log lines instead of request
    // latency — see `log_writer`.
    //
    // In text mode, colorize only for a human at a terminal. When the target
    // stream is a pipe or a file — every real deployment, where logs go to a
    // container runtime and on to a log store — the escapes land BETWEEN a
    // field's name and its value, so `grep 'aliyun_request_id=<id>'` matches
    // nothing and the structured fields are only searchable by bare value
    // (AISIX-Cloud#1060). tracing-subscriber's `ansi` default feature is on
    // and it does not probe the writer itself.
    let (is_tty, (queue, writer)) = match cfg.log_output {
        LogOutput::Stderr => (
            std::io::stderr().is_terminal(),
            log_writer::LogWriter::start(std::io::stderr(), log_writer::CAPACITY),
        ),
        LogOutput::Stdout => (
            std::io::stdout().is_terminal(),
            log_writer::LogWriter::start(std::io::stdout(), log_writer::CAPACITY),
        ),
    };
    let fmt_layer = build_fmt_layer(cfg.log_format, is_tty, queue);

    if tracing_subscriber::registry()
        .with(filter)
        .with(no_upgrade_request())
        .with(fmt_layer)
        .try_init()
        .is_err()
    {
        // Nothing was logged yet, so this drains instantly. Without it the
        // writer thread and its queue outlive the failed call.
        writer.shutdown(Duration::from_secs(1));
        return Err(ObsError::AlreadyInitialised);
    }
    let _ = LOG_WRITER.set(writer);
    access_log::set_enabled(cfg.access_log);

    tracing::info!(
        service = %cfg.service_name,
        level = %cfg.log_level,
        format = %cfg.log_format,
        output = %cfg.log_output,
        "tracing initialised",
    );
    if is_unknown_level(&cfg.log_level) {
        tracing::warn!(
            log_level = %cfg.log_level,
            "observability.log_level names no level (error, warn, info, debug, trace, off), so \
             the default is used"
        );
    }
    Ok(())
}

/// The process-wide writer thread, once [`init_tracing`] has installed one.
static LOG_WRITER: OnceLock<log_writer::LogWriter> = OnceLock::new();

/// Log lines waiting for the writer thread, and their bytes; zero before
/// [`init_tracing`] has run.
pub fn log_queue_depth() -> (u64, u64) {
    LOG_WRITER
        .get()
        .map_or((0, 0), log_writer::LogWriter::depth)
}

/// Drain the log queue and retire the writer thread.
///
/// Called on the way out of `main`: whatever the gateway logged while
/// shutting down is the part an operator reads to find out why, and the
/// process exiting would otherwise discard it. Returns whether the queue
/// emptied within `deadline`. A no-op when [`init_tracing`] was never
/// called.
///
/// A `false` here cannot be reported anywhere. It means the log sink is
/// not accepting bytes, so `eprintln!` would block on the same descriptor
/// — and on the very lock the abandoned writer thread is holding inside
/// its own `write`. The loss shows up as `aisix_log_lines_dropped_total`
/// and as a log that stops before the shutdown lines; the exit stays
/// prompt, which is the property worth keeping.
pub fn shutdown_logging(deadline: Duration) -> bool {
    LOG_WRITER
        .get()
        .is_none_or(|writer| writer.shutdown(deadline))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::fmt::MakeWriter;

    /// Collect emitted log bytes into an in-memory buffer.
    #[derive(Clone, Default)]
    struct VecWriter {
        buf: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    }
    impl std::io::Write for VecWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.buf.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl<'a> MakeWriter<'a> for VecWriter {
        type Writer = VecWriter;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    /// #998: the audio-metadata reader's parse chatter must not reach the
    /// log as a WARN, while the gateway's own WARNs still do.
    #[test]
    fn quiet_targets_drop_lofty_warnings_only() {
        let writer = VecWriter::default();
        let cfg = ObservabilityConfig {
            log_level: "info".into(),
            ..Default::default()
        };
        let subscriber = tracing_subscriber::registry()
            .with(build_filter(&cfg).expect("filter builds"))
            .with(fmt::layer().with_ansi(false).with_writer(writer.clone()));
        tracing::subscriber::with_default(subscriber, || {
            tracing::warn!(target: "lofty::mpeg::properties", "MPEG: Using bitrate to estimate duration");
            tracing::error!(target: "lofty::iff::chunk", "unreadable");
            tracing::warn!(target: "aisix_proxy::audio", "transcription failed");
        });
        let logged = String::from_utf8_lossy(&writer.buf.lock().unwrap()).into_owned();
        assert!(
            !logged.contains("Using bitrate"),
            "lofty WARN chatter must be filtered out, got: {logged}"
        );
        assert!(
            logged.contains("unreadable"),
            "a lofty ERROR must still surface, got: {logged}"
        );
        assert!(
            logged.contains("transcription failed"),
            "the gateway's own WARNs must be unaffected, got: {logged}"
        );
    }

    /// The access log follows its own switch, whatever filter it is applied
    /// on top of, and leaves every other `info` line to that filter.
    #[test]
    fn the_access_log_is_filtered_by_its_switch_not_the_level() {
        let logged_at = |base: &str, access_log: bool| {
            let writer = VecWriter::default();
            let cfg = ObservabilityConfig {
                access_log,
                ..Default::default()
            };
            let subscriber = tracing_subscriber::registry()
                .with(apply_fixed_directives(EnvFilter::new(base), &cfg))
                .with(fmt::layer().with_ansi(false).with_writer(writer.clone()));
            tracing::subscriber::with_default(subscriber, || {
                tracing::info!(target: "aisix_obs::access_log", "the access-log line");
                tracing::info!(target: "aisix_obs::usage", "an info line");
                tracing::warn!(target: "aisix_obs::usage", "a warn line");
            });
            let logged = String::from_utf8_lossy(&writer.buf.lock().unwrap()).into_owned();
            logged
        };

        let on = logged_at("warn", true);
        assert!(on.contains("the access-log line"), "{on}");
        assert!(!on.contains("an info line"), "{on}");
        assert!(on.contains("a warn line"), "{on}");
        let off = logged_at("warn", false);
        assert!(!off.contains("the access-log line"), "{off}");
        assert!(off.contains("a warn line"), "{off}");
        // A filter that names the access log's target doesn't outrank the switch.
        let named_off = logged_at("info,aisix_obs::access_log=off", true);
        assert!(named_off.contains("the access-log line"), "{named_off}");
    }

    /// The FIPS status line and ignored-key config warnings are written at
    /// any level, and raise nothing else.
    #[test]
    fn the_fips_status_line_is_written_whatever_the_level() {
        for base in ["warn", "error", "off"] {
            let writer = VecWriter::default();
            let subscriber = tracing_subscriber::registry()
                .with(apply_fixed_directives(
                    EnvFilter::new(base),
                    &ObservabilityConfig::default(),
                ))
                .with(fmt::layer().with_ansi(false).with_writer(writer.clone()));
            tracing::subscriber::with_default(subscriber, || {
                tracing::info!(target: FIPS_STATUS_TARGET, "FIPS 140-3 mode is on");
                tracing::warn!(target: CONFIG_WARNING_TARGET, "unknown key ignored");
                tracing::warn!(target: "aisix", "another warning line");
                tracing::info!(target: "aisix", "another startup line");
            });
            let logged = String::from_utf8_lossy(&writer.buf.lock().unwrap()).into_owned();
            assert!(logged.contains("FIPS 140-3 mode is on"), "{base}: {logged}");
            assert!(logged.contains("unknown key ignored"), "{base}: {logged}");
            if base != "warn" {
                assert!(!logged.contains("another warning line"), "{base}: {logged}");
            }
            assert!(!logged.contains("another startup line"), "{base}: {logged}");
        }
    }

    #[test]
    fn already_initialised_variant_is_displayable() {
        let err = ObsError::AlreadyInitialised;
        assert_eq!(err.to_string(), "tracing subscriber already initialised");
    }

    #[test]
    fn a_word_that_is_no_level_falls_back_to_the_default() {
        for (log_level, unknown) in [
            ("warning", true),
            ("Verbose", true),
            ("warn", false),
            ("INFO", false),
            ("off", false),
            ("aisix", false),
            ("aisix_proxy", false),
            ("warn,aisix_proxy=debug", false),
        ] {
            assert_eq!(is_unknown_level(log_level), unknown, "{log_level}");
        }
        let cfg = ObservabilityConfig {
            log_level: "warning".into(),
            access_log: false,
            ..Default::default()
        };
        let filter = apply_fixed_directives(
            EnvFilter::new(ObservabilityConfig::default().log_level),
            &cfg,
        );
        assert_eq!(build_filter(&cfg).unwrap().to_string(), filter.to_string());
    }

    #[test]
    fn json_format_emits_structured_lines_without_ansi_or_key_collision() {
        let writer = VecWriter::default();
        let subscriber = tracing_subscriber::registry().with(build_fmt_layer(
            LogFormat::Json,
            true,
            writer.clone(),
        ));
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!(
                service = "aisix",
                level = "warn",
                format = "json",
                output = "stdout",
                "tracing initialised"
            );
            let span =
                tracing::error_span!("request", request_id = "req-1", peer = "127.0.0.1:12345");
            let _entered = span.enter();
            AccessLog {
                method: "POST",
                path: "/v1/chat/completions",
                status: 200,
                latency: Duration::from_millis(12),
                duration: Duration::from_millis(15),
                provider: Some("openai"),
                model: Some("gpt-4o-mini"),
                upstream_model: Some("gpt-4o-mini"),
                provider_key_id: Some("pk-1"),
                api_key_id: Some("ak-1"),
                prompt_tokens: Some(3),
                completion_tokens: Some(1),
                total_tokens: Some(4),
                request_id: "req-1",
                provider_request_id: None,
                served_by_model: None,
                routing_attempt_count: Some(1),
                routing_fallback_count: Some(0),
                error_kind: None,
                error: None,
                mcp: None,
                cache: None,
                request_body_bytes: Some(42),
                response_body_bytes: Some(128),
            }
            .emit();
        });
        let raw = String::from_utf8(writer.buf.lock().unwrap().clone()).unwrap();
        assert!(
            !raw.contains("\x1b["),
            "JSON output must not contain ANSI: {raw}"
        );
        let lines: Vec<serde_json::Value> = raw
            .lines()
            .map(|l| serde_json::from_str(l).expect("each line must be valid JSON"))
            .collect();
        assert_eq!(lines.len(), 2, "{raw}");

        let boot = &lines[0];
        assert_eq!(boot["level"], "INFO");
        assert!(boot["timestamp"].is_string());
        assert!(boot["target"].is_string());
        assert_eq!(boot["fields"]["message"], "tracing initialised");
        assert_eq!(boot["fields"]["level"], "warn");
        assert_eq!(boot["fields"]["format"], "json");
        assert_eq!(boot["fields"]["output"], "stdout");

        let access = &lines[1];
        assert_eq!(access["level"], "INFO");
        assert_eq!(access["target"], access_log::TARGET);
        assert_eq!(access["fields"]["message"], "proxy request completed");
        assert_eq!(access["fields"]["status_code"], 200);
        assert_eq!(access["fields"]["request_id"], "req-1");
        assert_eq!(access["span"]["request_id"], "req-1");
        assert_eq!(access["span"]["peer"], "127.0.0.1:12345");
    }

    #[test]
    fn json_format_through_log_writer_keeps_escaped_content_on_one_line() {
        let sink = VecWriter::default();
        let (queue, writer) = log_writer::LogWriter::start(sink.clone(), 16);
        let subscriber =
            tracing_subscriber::registry().with(build_fmt_layer(LogFormat::Json, false, queue));
        tracing::subscriber::with_default(subscriber, || {
            tracing::warn!(error = "line1\nline2\r\"quoted\"", "upstream failed");
        });
        assert!(writer.shutdown(Duration::from_secs(5)));

        let raw = String::from_utf8(sink.buf.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 1, "expected single NDJSON line, got: {raw:?}");
        let parsed: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parsed["fields"]["message"], "upstream failed");
        assert_eq!(parsed["fields"]["error"], "line1\nline2\r\"quoted\"");
    }

    #[test]
    fn text_format_uses_ansi_only_on_a_terminal() {
        let plain = VecWriter::default();
        let plain_sub = tracing_subscriber::registry().with(build_fmt_layer(
            LogFormat::Text,
            false,
            plain.clone(),
        ));
        tracing::subscriber::with_default(plain_sub, || {
            tracing::warn!(k = "v", "plain line");
        });
        let plain_out = String::from_utf8(plain.buf.lock().unwrap().clone()).unwrap();
        assert!(
            !plain_out.contains("\x1b["),
            "non-TTY must not emit ANSI: {plain_out:?}"
        );
        assert!(plain_out.contains("plain line"), "{plain_out}");

        let tty = VecWriter::default();
        let tty_sub = tracing_subscriber::registry().with(build_fmt_layer(
            LogFormat::Text,
            true,
            tty.clone(),
        ));
        tracing::subscriber::with_default(tty_sub, || {
            tracing::warn!(k = "v", "tty line");
        });
        let tty_out = String::from_utf8(tty.buf.lock().unwrap().clone()).unwrap();
        assert!(
            tty_out.contains("\x1b["),
            "TTY text output should emit ANSI: {tty_out:?}"
        );
        assert!(tty_out.contains("tty line"), "{tty_out}");
    }

    #[test]
    fn filter_error_carries_the_bad_directive() {
        let bad = "BAD=@notalevel";
        let err = tracing_subscriber::EnvFilter::try_new(bad).unwrap_err();
        let wrapped = ObsError::Filter {
            directive: bad.into(),
            source: err,
        };
        assert!(wrapped.to_string().contains(bad));
    }
}
