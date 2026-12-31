//! What a store's login leaves in the log. Its own binary with one test: which
//! log calls are enabled is remembered for the whole process.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use aisix_core::models::{ProviderKey, SecretStore};
use aisix_core::resource::ResourceEntry;
use aisix_core::snapshot::ResourceTable;
use aisix_core::{AisixSnapshot, SnapshotHandle};
use aisix_provider_azure_openai::EntraLogin;
use aisix_secrets::{SecretObserver, SecretResolver};
use serde_json::json;
use tracing::level_filters::LevelFilter;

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
    fn fetched(&self, _: &str, _: &'static str) {}
    fn failing(&self, _: &str, _: usize) {}
}

/// Logged by the code a store's login shares with the providers.
const SHARED: &str = "upstream token exchange request failed";

#[tokio::test]
async fn a_failed_login_logs_one_line_and_silences_no_provider() {
    let log = Log::default();
    let writer = log.clone();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .init();
    let logged = |text: &str| {
        let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        log.matches(text).count()
    };
    // Nothing listens there.
    std::env::set_var("AZURE_AUTHORITY_HOST", "http://127.0.0.1:1");
    std::env::set_var("AZURE_POD_IDENTITY_AUTHORITY_HOST", "http://127.0.0.1:1");

    let store: SecretStore = serde_json::from_value(json!({
        "name": "azure", "type": "azure",
        "azure": {"vault_url": "https://aisix.vault.azure.net", "auth": {"type": "default_chain"}},
    }))
    .unwrap();
    let key: ProviderKey =
        serde_json::from_value(json!({"display_name": "k", "api_key": "$secret://azure/openai"}))
            .unwrap();
    let (stores, keys) = (ResourceTable::new(), ResourceTable::new());
    stores.insert(ResourceEntry::new("s", store, 1));
    keys.insert(ResourceEntry::new("k", key, 1));
    let source = SnapshotHandle::new(AisixSnapshot {
        secret_stores: Arc::new(stores),
        provider_keys: Arc::new(keys),
        ..Default::default()
    });
    let resolver = Arc::new(SecretResolver::new(source, None, Box::new(Unobserved)));
    tokio::spawn(Arc::clone(&resolver).run());
    resolver.source_changed();
    while logged("has no current value") == 0 {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(logged("class=\"unreachable\""), 1, "the login was tried");
    assert_eq!(logged(SHARED), 0);
    assert_eq!(LevelFilter::current(), LevelFilter::INFO);

    let provider = EntraLogin::client_secret(
        reqwest::Client::new(),
        "https://vault.azure.net/.default",
        "http://127.0.0.1:1".to_owned(),
        "t",
        "c",
        "s",
    );
    assert!(provider.unwrap().mint().await.is_err());
    assert_eq!(logged(SHARED), 1);
}
