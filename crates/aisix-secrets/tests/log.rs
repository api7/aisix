//! What a failing reference leaves in the log. Its own binary, for a
//! subscriber that sees every thread.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use aisix_core::resource::ResourceEntry;
use aisix_core::snapshot::ResourceTable;
use aisix_core::{AisixSnapshot, SnapshotHandle};
use aisix_secrets::{SecretObserver, SecretResolver};
use serde_json::json;

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Unobserved;

impl SecretObserver for Unobserved {
    fn fetched(&self, _store: &str, _result: &'static str) {}
    fn failing(&self, _store: &str, _count: usize) {}
}

#[tokio::test(start_paused = true)]
async fn a_failure_is_logged_once_and_never_with_the_secret() {
    let log = Log::default();
    let writer = log.clone();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .init();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("a");
    std::fs::write(&file, r#"{"k": "canary""#).unwrap();

    let source = SnapshotHandle::new(AisixSnapshot::default());
    let resolver = Arc::new(SecretResolver::new(
        source.clone(),
        Some(dir.path()),
        Box::new(Unobserved),
    ));
    tokio::spawn(Arc::clone(&resolver).run());
    let keys = ResourceTable::new();
    let row = json!({"display_name": "k", "api_key": "$secret://file/a#k"});
    keys.insert(ResourceEntry::new(
        "id",
        serde_json::from_value(row).unwrap(),
        1,
    ));
    source.store(AisixSnapshot {
        provider_keys: Arc::new(keys),
        ..Default::default()
    });
    resolver.source_changed();
    tokio::time::sleep(Duration::from_secs(60)).await;
    let status = format!("{:?}", resolver.status());
    std::fs::write(&file, r#"{"k": "canary"}"#).unwrap();
    tokio::time::sleep(Duration::from_secs(60)).await;

    let row = resolver
        .handle()
        .load()
        .provider_keys
        .get_by_id("id")
        .unwrap();
    assert_eq!(row.value.api_key, "canary");
    let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    for text in [&log, &status] {
        assert!(!text.contains("canary"), "{text}");
        for named in ["file", "provider_keys", "id", "api_key"] {
            assert!(text.contains(named), "{named}: {text}");
        }
    }
    assert!(log.contains("invalid_value"), "{log}");
    assert_eq!(log.matches("has no current value").count(), 1, "{log}");
    assert_eq!(log.matches("has a current value again").count(), 1, "{log}");
}
