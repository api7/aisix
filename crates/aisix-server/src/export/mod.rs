//! `aisix export` — emit a resources file from a running etcd store.
//!
//! A resources file is the set of etcd documents written down
//! (`aisix_etcd::file_source`), so the export reads every document under
//! the configured prefix, decodes it through the loader the gateway uses,
//! and writes each one as its etcd id plus the document the gateway
//! serves — the migration / backup path for a standalone deployment
//! moving from etcd to the declarative file.
//!
//! Pipeline:
//!
//! ```text
//! etcd range read → decode (aisix_etcd::build_snapshot, the loader path)
//!   → id + document, redact secrets (document)
//!   → YAML emit (yaml_emit) → stdout / -o file
//!   → secret-placeholder list + warnings → stderr
//! ```
//!
//! Secrets are replaced with `${VAR}` placeholders by default; the real
//! values are never written unless `--reveal-secrets` is passed.

mod document;
mod secrets;
mod yaml_emit;

use std::path::{Path, PathBuf};
use std::time::Duration;

use aisix_etcd::{
    build_snapshot, ConfigProvider, ConnectPolicy, EtcdConfigProvider, PrefixSet, WatchedPrefix,
};

pub(crate) use document::attachments_matching_nothing;
use document::build_export_document;
use yaml_emit::emit_yaml;

/// Arguments for the `export` subcommand, parsed by `clap` in `main`.
pub struct ExportArgs {
    pub endpoints: Vec<String>,
    pub prefix: String,
    pub reveal_secrets: bool,
    pub output: Option<PathBuf>,
}

/// A CLI-appropriate connect policy: fail after a few quick attempts.
/// The gateway leaves an unreachable etcd to its supervisor instead; a
/// one-shot command has nothing to wait with.
const CLI_CONNECT_POLICY: ConnectPolicy = ConnectPolicy {
    interval: Duration::from_secs(1),
    attempts: 3,
};

/// Run the export end to end. Reads etcd, writes the resources file to
/// `output` (or stdout), and reports the secret-placeholder map and any
/// warnings on stderr.
pub async fn run(args: ExportArgs) -> anyhow::Result<()> {
    if args.endpoints.iter().all(|e| e.trim().is_empty()) {
        anyhow::bail!("--etcd requires at least one endpoint");
    }

    let provider = EtcdConfigProvider::connect_with_policy(
        &args.endpoints,
        &args.prefix,
        None,
        // The export CLI takes endpoints on the command line, not a
        // config file, so there is no `etcd.request_timeout_ms` or
        // `etcd.dial_timeout_ms` to honour — and an operator can
        // interrupt it. Both stay unbounded.
        None,
        None,
        CLI_CONNECT_POLICY,
    )
    .await
    .map_err(|e| anyhow::anyhow!("etcd connect failed: {e}"))?;

    let (entries, _revision) = provider
        .load_all()
        .await
        .map_err(|e| anyhow::anyhow!("etcd range read under {:?} failed: {e}", args.prefix))?;

    // Decode through the identical loader path the gateway uses, so the
    // exported set is exactly what the running gateway would serve. With
    // `--prefix` the bare base (no `env_id`), the range read also returns the
    // shared catalog under `<base>/global/`; declaring it resolves those keys
    // as the global prices they are rather than as a kind `global`. An
    // environment prefix (`<base>/<env_id>`) does not reach the catalog, which
    // the per-model pricing warning then reports.
    let prefixes = PrefixSet::new(vec![
        WatchedPrefix::environment(&args.prefix),
        WatchedPrefix::global(format!("{}/global/", args.prefix.trim_end_matches('/'))),
    ]);
    let (snapshot, stats) = build_snapshot(&prefixes, &entries);
    let (raw, dropped) = document::stored_documents(&prefixes, &entries, &stats);

    let document = build_export_document(&snapshot, &raw, args.reveal_secrets);
    let yaml = emit_yaml(&document).map_err(|e| anyhow::anyhow!(e))?;

    let resource_count = document
        .collections
        .iter()
        .chain(&document.global_collections)
        .map(|(_, entries)| entries.len())
        .sum::<usize>();

    match &args.output {
        Some(path) => {
            write_owner_only(path, &yaml)?;
            eprintln!(
                "Exported {resource_count} resource(s) to {}",
                path.display()
            );
        }
        None => {
            print!("{yaml}");
            eprintln!("Exported {resource_count} resource(s) to stdout");
        }
    }

    report_rejections(&stats);
    report_warnings(&dropped);
    report_warnings(&document.warnings);
    report_secrets(&document, args.reveal_secrets);

    // A resources file keys every entry by a canonical UUID; etcd takes any
    // id segment, so a hand-written store can hold one the file refuses.
    let invalid_ids: Vec<String> = document
        .collections
        .iter()
        .map(|(kind, entries)| (kind.to_string(), entries))
        .chain(
            document
                .global_collections
                .iter()
                .map(|(kind, entries)| (format!("global.{kind}"), entries)),
        )
        .flat_map(|(kind, entries)| entries.iter().map(move |e| (kind.clone(), e)))
        .filter_map(|(kind, entry)| {
            let id = entry
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let canonical =
                uuid::Uuid::try_parse(id).is_ok_and(|u| u.hyphenated().to_string() == id);
            (!canonical).then(|| format!("{kind} {id:?}"))
        })
        .collect();
    if !invalid_ids.is_empty() {
        eprintln!(
            "\n{} resource(s) are stored under an id that is not a lowercase hyphenated UUID, \
             which a resources file does not accept — the written file will not load until they \
             are re-keyed:",
            invalid_ids.len()
        );
        for id in &invalid_ids {
            eprintln!("  - {id}");
        }
        anyhow::bail!(
            "export completed with {} id(s) a resources file cannot carry",
            invalid_ids.len()
        );
    }

    // The file is written for inspection either way, but a scripted
    // migration must not mistake an incomplete export for a finished one:
    // a row the loader rejected is absent from the output.
    if !stats.rejections.is_empty() {
        anyhow::bail!(
            "export omitted {} rejected entr(ies); the resources file is incomplete. \
             Fix them in the source and re-export — the written file is for inspection only",
            stats.rejections.len()
        );
    }

    Ok(())
}

/// Write the resources file readable only by its owner (mode `0600` on
/// unix). With `--reveal-secrets` the file holds live upstream
/// credentials; even the default placeholder file is infrastructure the
/// operator populates with secrets, so a group/world-readable default
/// (the process umask) is the wrong posture. The mode is applied on
/// creation and re-asserted so re-exporting over a looser pre-existing
/// file also tightens it, before anything in the file changes: a file whose
/// mode cannot be set keeps its contents. A path that is not a regular file
/// (`/dev/null`, a pipe) is only written to.
fn write_owner_only(path: &Path, contents: &str) -> anyhow::Result<()> {
    let ctx = |e| anyhow::anyhow!("writing {}: {e}", path.display());
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(path)
            .map_err(ctx)?;
        if file.metadata().map_err(ctx)?.is_file() {
            // mode() above only applies to freshly-created files.
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(ctx)?;
            file.set_len(0).map_err(ctx)?;
        }
        file.write_all(contents.as_bytes()).map_err(ctx)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, contents).map_err(ctx)
    }
}

/// Surface entries the loader dropped during decode (bad key / non-JSON /
/// schema / unknown kind) so a silently-skipped resource is visible.
fn report_rejections(stats: &aisix_etcd::BuildStats) {
    if stats.rejections.is_empty() {
        return;
    }
    eprintln!(
        "warning: {} etcd entr(ies) were rejected during decode and omitted from the export:",
        stats.rejections.len()
    );
    for rejection in &stats.rejections {
        eprintln!(
            "  - {} ({}): {}",
            rejection.key,
            rejection.kind.as_str(),
            rejection.error
        );
    }
}

fn report_warnings(warnings: &[String]) {
    for warning in warnings {
        eprintln!("warning: {warning}");
    }
}

/// Print the operator's "set these before loading" list on stderr — never
/// into the file. Deduplicated and sorted for a stable report.
fn report_secrets(document: &document::ExportDocument, reveal_secrets: bool) {
    if reveal_secrets {
        if document_has_any_entry(document) {
            eprintln!(
                "warning: --reveal-secrets emitted live credentials inline; treat the output as a \
                 secret and do not commit it."
            );
        }
        return;
    }
    if document.secret_placeholders.is_empty() {
        return;
    }

    let mut lines: Vec<String> = document
        .secret_placeholders
        .iter()
        .map(|p| format!("  {} — {} {:?} {}", p.env_var, p.kind, p.identity, p.field))
        .collect();
    lines.sort();
    lines.dedup();

    eprintln!(
        "\n{} secret value(s) were replaced with ${{VAR}} placeholders. Set each variable to the \
         real credential in the gateway's environment before loading this file:",
        lines.len()
    );
    for line in lines {
        eprintln!("{line}");
    }
}

fn document_has_any_entry(document: &document::ExportDocument) -> bool {
    document
        .collections
        .iter()
        .chain(&document.global_collections)
        .any(|(_, e)| !e.is_empty())
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    #[test]
    fn an_export_replaces_a_file_and_only_writes_to_a_device() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("resources.yaml");
        std::fs::write(&path, "a longer file than the export").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();

        write_owner_only(&path, "export").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "export");
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);

        let device = Path::new("/dev/null");
        let before = std::fs::metadata(device).unwrap().permissions();
        write_owner_only(device, "export").unwrap();
        assert_eq!(std::fs::metadata(device).unwrap().permissions(), before);
    }
}
