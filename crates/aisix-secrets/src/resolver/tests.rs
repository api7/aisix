use super::*;

use aisix_core::resource::{Resource, ResourceEntry};
use aisix_core::snapshot::ResourceTable;
use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};

/// A store the test fills. A read returns what the store held when it
/// started, after `delay`.
#[derive(Default)]
struct Fake {
    secrets: Mutex<HashMap<String, Result<SecretValue, SecretError>>>,
    reads: Mutex<Vec<String>>,
    delay: Mutex<Duration>,
    panics: Mutex<bool>,
}

#[async_trait]
impl SecretFetcher for Arc<Fake> {
    async fn fetch(&self, name: &str) -> Result<SecretValue, SecretError> {
        self.reads.lock().unwrap().push(name.into());
        let held = self.secrets.lock().unwrap().get(name).cloned();
        let delay = *self.delay.lock().unwrap();
        tokio::time::sleep(delay).await;
        let panics = *self.panics.lock().unwrap();
        assert!(!panics, "a read that panics, on purpose");
        held.unwrap_or_else(|| {
            Err(SecretError::new(
                SecretErrorClass::NotFound,
                "no such secret",
            ))
        })
    }
}

#[derive(Clone, Default)]
struct Counted(Arc<Mutex<HashMap<String, usize>>>);

impl SecretObserver for Counted {
    fn fetched(&self, store: &str, result: &'static str) {
        *self
            .0
            .lock()
            .unwrap()
            .entry(format!("{store} {result}"))
            .or_default() += 1;
    }
    fn failing(&self, store: &str, count: usize) {
        self.0
            .lock()
            .unwrap()
            .insert(format!("{store} failing"), count);
    }
    fn applied(&self) {
        *self.0.lock().unwrap().entry("applied".into()).or_default() += 1;
    }
}

struct Bench {
    store: Arc<Fake>,
    source: SnapshotHandle<AisixSnapshot>,
    resolver: Arc<SecretResolver>,
    counted: Counted,
    connects: Arc<Mutex<Vec<(SecretStore, bool)>>>,
    revision: i64,
}

const STORE: &str = "secret_stores";
const KEY: &str = "provider_keys";

impl Bench {
    fn new(file_dir: Option<&Path>) -> Self {
        let store = Arc::<Fake>::default();
        let source = SnapshotHandle::new(AisixSnapshot::default());
        let counted = Counted::default();
        let connects = Arc::<Mutex<Vec<(SecretStore, bool)>>>::default();
        let (seen, connected) = (Arc::clone(&connects), Arc::clone(&store));
        let resolver = Arc::new(SecretResolver::with_connect(
            source.clone(),
            file_dir,
            Box::new(counted.clone()),
            Box::new(move |config, edited| {
                seen.lock().unwrap().push((config.clone(), edited));
                Arc::new(Arc::clone(&connected))
            }),
        ));
        tokio::spawn(Arc::clone(&resolver).run());
        Self {
            store,
            source,
            resolver,
            counted,
            connects,
            revision: 1,
        }
    }

    /// A bench with the store `vault`.
    fn with_store() -> Self {
        let mut bench = Self::new(None);
        bench.put(STORE, "s", vault("t"));
        bench
    }

    fn put(&mut self, kind: &str, id: &str, row: Value) {
        self.stage(kind, id, row);
        self.resolver.source_changed();
    }

    /// Goes into the next publish of the source.
    fn stage(&mut self, kind: &str, id: &str, row: Value) {
        self.revision += 1;
        let revision = self.revision;
        fn insert<T: Resource + DeserializeOwned>(
            table: &mut Arc<ResourceTable<T>>,
            id: &str,
            row: Value,
            revision: i64,
        ) {
            let next = ResourceTable::clone(table);
            let value = serde_json::from_value(row).unwrap();
            next.insert(ResourceEntry::new(id, value, revision));
            *table = Arc::new(next);
        }
        self.source.rcu(|current| {
            let mut next = current.clone();
            let row = row.clone();
            match kind {
                STORE => insert(&mut next.secret_stores, id, row, revision),
                KEY => insert(&mut next.provider_keys, id, row, revision),
                "guardrails" => insert(&mut next.guardrails, id, row, revision),
                "mcp_servers" => insert(&mut next.mcp_servers, id, row, revision),
                "a2a_agents" => insert(&mut next.a2a_agents, id, row, revision),
                "observability_exporters" => {
                    insert(&mut next.observability_exporters, id, row, revision)
                }
                "oidc_providers" => insert(&mut next.oidc_providers, id, row, revision),
                _ => unreachable!(),
            }
            next
        });
    }

    fn delete_key(&mut self, id: &str) {
        self.source.rcu(|current| {
            let mut next = current.clone();
            let table = ResourceTable::clone(&next.provider_keys);
            table.remove(id);
            next.provider_keys = Arc::new(table);
            next
        });
        self.resolver.source_changed();
    }

    fn hold(&self, name: &str, members: Value) {
        let value = SecretValue::Members(members.as_object().unwrap().clone());
        self.store
            .secrets
            .lock()
            .unwrap()
            .insert(name.into(), Ok(value));
    }

    fn fail(&self, name: &str, class: SecretErrorClass) {
        let error = SecretError::new(class, "it failed");
        self.store
            .secrets
            .lock()
            .unwrap()
            .insert(name.into(), Err(error));
    }

    fn reads(&self) -> usize {
        self.store.reads.lock().unwrap().len()
    }

    /// The published `api_key`, or why there is none.
    fn api_key(&self, id: &str) -> Result<String, String> {
        let snapshot = self.resolver.handle().load();
        let row = snapshot.provider_keys.get_by_id(id).ok_or("absent")?;
        match &row.value.unresolved_secret {
            Some(unresolved) => {
                assert!(!row.value.api_key.contains("$secret"), "{:?}", row.value);
                Err(unresolved.to_string())
            }
            None => Ok(row.value.api_key.clone()),
        }
    }

    fn generation(&self) -> u64 {
        self.resolver.handle().load().provider_keys.generation()
    }

    fn failing(&self) -> Vec<(String, &'static str, bool)> {
        let status = self.resolver.status();
        status
            .failing
            .into_iter()
            .map(|f| (f.field, f.class.as_str(), f.in_use_since.is_some()))
            .collect()
    }

    fn count(&self, what: &str) -> usize {
        self.counted
            .0
            .lock()
            .unwrap()
            .get(what)
            .copied()
            .unwrap_or(0)
    }
}

fn vault(token: &str) -> Value {
    json!({"name": "vault", "type": "vault", "refresh_interval_seconds": 30, "vault": {
        "address": "http://vault", "auth": {"type": "token", "token": token}}})
}

fn key(api_key: &str) -> Value {
    json!({"display_name": "k", "api_key": api_key})
}

/// Long enough for reads that take no time, and shorter than any retry.
async fn soon() {
    tokio::time::sleep(Duration::from_millis(100)).await;
}

/// One refresh of a store, and nothing after it.
async fn refresh() {
    tokio::time::sleep(Duration::from_secs(31)).await;
}

#[tokio::test(start_paused = true)]
async fn a_rotated_secret_is_one_publish_and_an_unchanged_one_is_none() {
    let mut bench = Bench::with_store();
    bench.hold("a", json!({"k": "one\n", "other": "x"}));
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    assert_eq!(
        bench.api_key("k").unwrap_err(),
        "`api_key` could not be read from secret store \"vault\" (not read yet)"
    );
    soon().await;
    assert_eq!(bench.api_key("k").unwrap(), "one");

    let (generation, version) = (bench.generation(), bench.resolver.handle().version());
    for _ in 0..3 {
        refresh().await;
    }
    assert!(bench.reads() >= 4, "{}", bench.reads());
    assert_eq!(bench.generation(), generation);
    // Neither is a part of the secret that nothing uses.
    bench.hold("a", json!({"k": "one", "other": "y"}));
    refresh().await;
    assert_eq!(bench.resolver.handle().version(), version);

    bench.hold("a", json!({"k": "two"}));
    refresh().await;
    assert_eq!(bench.api_key("k").unwrap(), "two");
    assert_eq!(bench.resolver.handle().version(), version + 1);
    // The source's own rows keep the reference.
    let source = bench.source.load().provider_keys.get_by_id("k").unwrap();
    assert_eq!(source.value.api_key, "$secret://vault/a#k");
}

#[tokio::test(start_paused = true)]
async fn references_to_one_secret_share_one_read() {
    let mut bench = Bench::with_store();
    bench.hold("a", json!({"k": "v", "id": "i", "secret": "s"}));
    let document = r#"{"access_key_id":"$secret://vault/a#id","region":"r","secret_access_key":"$secret://vault/a#secret"}"#;
    bench.put(
        KEY,
        "k1",
        json!({"display_name": "k1", "api_key": document, "request": {
            "default_headers": {"x-auth": "$secret://vault/a#k"},
            "default_body_fields": {"deep": [{"token": "$secret://vault/a#k"}]}}}),
    );
    bench.put(KEY, "k2", key("$secret://vault/a#k"));
    bench.put(
        "mcp_servers",
        "m",
        json!({"name": "m", "url": "http://m", "auth_type": "bearer", "secret": "$secret://vault/a#k"}),
    );
    soon().await;
    assert_eq!(bench.reads(), 1);
    let snapshot = bench.resolver.handle().load();
    let row = snapshot.provider_keys.get_by_id("k1").unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&row.value.api_key).unwrap(),
        json!({"access_key_id": "i", "region": "r", "secret_access_key": "s"})
    );
    let request = row.value.request.as_ref().unwrap();
    assert_eq!(request.default_headers["x-auth"], "v");
    assert_eq!(request.default_body_fields["deep"], json!([{"token": "v"}]));
    assert_eq!(bench.api_key("k2").unwrap(), "v");
    let server = snapshot.mcp_servers.get_by_id("m").unwrap();
    assert_eq!(server.value.secret.as_deref(), Some("v"));
}

#[tokio::test(start_paused = true)]
async fn a_pair_of_keys_never_mixes_two_versions_of_the_secret() {
    let mut bench = Bench::with_store();
    bench.hold("aws", json!({"id": "id1", "secret": "s1"}));
    bench.put(
        "guardrails",
        "g",
        json!({"name": "g", "hook_point": "input", "kind": "bedrock",
            "latency_mode": {"kind": "serial"}, "guardrail_id": "i", "guardrail_version": "1", "region": "us-east-1",
            "aws_credentials": {"kind": "static",
                "access_key_id": "$secret://vault/aws#id",
                "secret_access_key": "$secret://vault/aws#secret"}}),
    );
    let pair = |bench: &Bench| {
        let snapshot = bench.resolver.handle().load();
        let mut row = snapshot.guardrails.get_by_id("g").unwrap().value.clone();
        let mut pair = Vec::new();
        aisix_core::models::CredentialFields::visit_credentials(&mut row, &mut |_, value| {
            pair.push(value.clone());
        });
        pair
    };
    soon().await;
    assert_eq!(pair(&bench), ["id1", "s1"]);
    // Half of the new version is missing: the row stays on the old one.
    bench.hold("aws", json!({"id": "id2"}));
    refresh().await;
    assert_eq!(pair(&bench), ["id1", "s1"]);
    assert_eq!(
        bench.failing(),
        [(
            "aws_credentials.secret_access_key".into(),
            "key_missing",
            true
        )]
    );
    bench.hold("aws", json!({"id": "id2", "secret": "s2"}));
    refresh().await;
    assert_eq!(pair(&bench), ["id2", "s2"]);
    assert!(bench.failing().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_failing_secret_keeps_its_last_value_and_recovers() {
    let mut bench = Bench::with_store();
    bench.hold("a", json!({"k": "one"}));
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    soon().await;
    let generation = bench.generation();
    for class in [SecretErrorClass::Unreachable, SecretErrorClass::NotFound] {
        bench.fail("a", class);
        tokio::time::sleep(Duration::from_secs(3600)).await;
        assert_eq!(bench.api_key("k").unwrap(), "one");
        assert_eq!(bench.failing(), [("api_key".into(), class.as_str(), true)]);
        assert_eq!(bench.count("vault failing"), 1);
    }
    assert_eq!(bench.generation(), generation);
    // Retried no later than the refresh interval.
    bench.hold("a", json!({"k": "two"}));
    refresh().await;
    assert_eq!(bench.api_key("k").unwrap(), "two");
    assert!(bench.failing().is_empty());
    assert_eq!(bench.count("vault failing"), 0);
    let store = bench.resolver.status().stores.pop().unwrap();
    assert_eq!(
        (store.name.as_str(), store.id.as_deref()),
        ("vault", Some("s"))
    );
    assert_eq!(store.last_error.unwrap().class, SecretErrorClass::NotFound);
    assert!(store.last_success.is_some());
}

#[tokio::test(start_paused = true)]
async fn a_failed_read_is_retried_with_growing_delays() {
    let mut bench = Bench::with_store();
    bench.fail("a", SecretErrorClass::Unreachable);
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    // At 0, 1, 3, 7 and 15 s, less the jitter.
    tokio::time::sleep(Duration::from_secs(16)).await;
    assert!((5..=6).contains(&bench.reads()), "{}", bench.reads());
    assert_eq!(bench.count("vault unreachable"), bench.reads());
    assert!(bench.api_key("k").unwrap_err().contains("(unreachable)"));
    bench.hold("a", json!({"k": "v"}));
    refresh().await;
    assert_eq!(bench.api_key("k").unwrap(), "v");
}

#[tokio::test(start_paused = true)]
async fn a_read_that_panics_is_a_failed_one() {
    let mut bench = Bench::with_store();
    *bench.store.panics.lock().unwrap() = true;
    bench.hold("a", json!({"k": "v"}));
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    soon().await;
    assert_eq!(bench.failing(), [("api_key".into(), "unreachable", false)]);
    assert_eq!(bench.count("vault unreachable"), 1);
    *bench.store.panics.lock().unwrap() = false;
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(bench.api_key("k").unwrap(), "v");
    assert!(bench.failing().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_new_reference_is_read_even_from_a_secret_already_read() {
    let mut bench = Bench::with_store();
    bench.hold("a", json!({"k": "v"}));
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    soon().await;
    // The key is added to the secret, then to the configuration.
    bench.hold("a", json!({"k": "v", "added": "w"}));
    bench.put(KEY, "k2", key("$secret://vault/a#added"));
    soon().await;
    assert_eq!(bench.api_key("k2").unwrap(), "w");
    assert_eq!(bench.reads(), 2);

    // A read under way when the reference is written may be too old.
    *bench.store.delay.lock().unwrap() = Duration::from_secs(5);
    bench.put(KEY, "k3", key("$secret://vault/a#later"));
    soon().await;
    bench.hold("a", json!({"k": "v", "added": "w", "later": "x"}));
    bench.put(KEY, "k3", key("$secret://vault/a#later"));
    bench.put(KEY, "k4", key("$secret://vault/a#later"));
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert!(bench.api_key("k4").unwrap_err().contains("not read yet"));
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(bench.api_key("k3").unwrap(), "x");
    assert_eq!(bench.api_key("k4").unwrap(), "x");
}

#[tokio::test(start_paused = true)]
async fn a_new_version_of_a_row_waits_for_all_its_values() {
    let mut bench = Bench::with_store();
    bench.hold("a", json!({"k": "v1"}));
    bench.put(KEY, "k", key("plain"));
    assert_eq!(bench.api_key("k").unwrap(), "plain");

    // From a plain value to a reference that cannot be read.
    bench.put(KEY, "k", key("$secret://vault/absent#k"));
    soon().await;
    assert_eq!(bench.api_key("k").unwrap(), "plain");
    assert_eq!(bench.failing(), [("api_key".into(), "not_found", true)]);
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    soon().await;
    assert_eq!(bench.api_key("k").unwrap(), "v1");

    // To malformed references, and to a store that is not there.
    for (reference, class) in [
        ("Bearer $secret://vault/a#k", "invalid_reference"),
        ("$secret://vault/a", "invalid_reference"),
        ("$secret://vault/a//b#k", "invalid_reference"),
        ("$secret://other/a#k", "not_configured"),
    ] {
        bench.put(KEY, "k", key(reference));
        soon().await;
        assert_eq!(bench.api_key("k").unwrap(), "v1", "{reference}");
        assert_eq!(
            bench.failing(),
            [("api_key".into(), class, true)],
            "{reference}"
        );
    }
    assert_eq!(bench.count("other failing"), 1);

    // An edit that leaves the reference alone does not wait for anything.
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    soon().await;
    bench.fail("a", SecretErrorClass::Unreachable);
    let mut renamed = key("$secret://vault/a#k");
    renamed["display_name"] = json!("renamed");
    bench.put(KEY, "k", renamed);
    let snapshot = bench.resolver.handle().load();
    let row = snapshot.provider_keys.get_by_name("renamed").unwrap();
    assert_eq!(row.value.api_key, "v1");
}

#[tokio::test(start_paused = true)]
async fn an_edited_row_waits_with_every_field_it_had() {
    let mut bench = Bench::with_store();
    let row = |base: &str, reference: &str| {
        let mut row = key(reference);
        row["api_base"] = json!(base);
        row
    };
    let served = |bench: &Bench| {
        let snapshot = bench.resolver.handle().load();
        let row = snapshot.provider_keys.get_by_id("k").unwrap();
        (row.value.api_base.clone().unwrap(), bench.api_key("k"))
    };
    bench.hold("a", json!({"k": "v1"}));
    bench.put(KEY, "k", row("http://one", "$secret://vault/a#k"));
    soon().await;
    bench.put(KEY, "k", row("http://two", "$secret://vault/b#k"));
    soon().await;
    assert_eq!(served(&bench), ("http://one".into(), Ok("v1".into())));
    // It is still kept up to date.
    bench.hold("a", json!({"k": "v2"}));
    refresh().await;
    assert_eq!(served(&bench), ("http://one".into(), Ok("v2".into())));
    bench.hold("b", json!({"k": "w"}));
    refresh().await;
    assert_eq!(served(&bench), ("http://two".into(), Ok("w".into())));
}

#[tokio::test(start_paused = true)]
async fn a_row_is_switched_off_at_once_and_never_left_off() {
    let mut bench = Bench::with_store();
    bench.hold("a", json!({"k": "v"}));
    let mcp = json!({"name": "n", "url": "http://m", "auth_type": "bearer"});
    let exporter = json!({"name": "n", "kind": "otlp_http", "endpoint": "http://o"});
    let moderation = json!({"name": "n", "kind": "openai_moderation"});
    let oidc = json!({"name": "n", "issuer": "https://i", "login": {"client_id": "c"}});
    for (kind, row, field) in [
        ("mcp_servers", &mcp, "/secret"),
        ("a2a_agents", &mcp, "/secret"),
        ("guardrails", &moderation, "/api_key"),
        ("observability_exporters", &exporter, "/headers/x-key"),
        ("oidc_providers", &oidc, "/login/client_secret"),
    ] {
        let version = |enabled: bool, reference: &str| {
            let mut row = row.clone();
            row["enabled"] = json!(enabled);
            let (parent, name) = field.rsplit_once('/').unwrap();
            if parent == "/headers" {
                row["headers"] = json!({});
            }
            row.pointer_mut(parent).unwrap()[name] = json!(reference);
            row
        };
        let served = |bench: &Bench| {
            let snapshot = bench.resolver.handle().load();
            macro_rules! state {
                ($table:ident) => {{
                    let row = &snapshot.$table.get_by_id("r").unwrap().value;
                    (row.enabled, row.unresolved_secret.is_none())
                }};
            }
            match kind {
                "mcp_servers" => state!(mcp_servers),
                "a2a_agents" => state!(a2a_agents),
                "guardrails" => state!(guardrails),
                "observability_exporters" => state!(observability_exporters),
                _ => state!(oidc_providers),
            }
        };
        bench.put(kind, "r", version(true, "$secret://vault/a#k"));
        soon().await;
        assert_eq!(served(&bench), (true, true), "{kind}");
        bench.put(kind, "r", version(true, "$secret://vault/absent#k"));
        soon().await;
        assert_eq!(served(&bench), (true, true), "{kind}");
        bench.put(kind, "r", version(false, "$secret://vault/absent#k"));
        assert_eq!(served(&bench), (false, false), "{kind}");

        // On again with a reference that has no value, after a version that
        // was off with one that has, and without any: as after a restart.
        let mut restarted = Bench::with_store();
        restarted.put(kind, "r", version(true, "$secret://vault/absent#k"));
        soon().await;
        assert_eq!(served(&restarted), (true, false), "{kind}");
        for off in ["$secret://vault/a#k", "plain"] {
            bench.put(kind, "r", version(false, off));
            soon().await;
            assert_eq!(served(&bench), (false, true), "{kind}");
            bench.put(kind, "r", version(true, "$secret://vault/absent#k"));
            assert_eq!(served(&bench), (true, false), "{kind}");
            soon().await;
            assert_eq!(served(&bench), (true, false), "{kind}");
            assert_eq!(bench.failing(), restarted.failing(), "{kind}");
        }
        // One that has its value by then is on with it.
        bench.put(kind, "r", version(false, "$secret://vault/a#k"));
        soon().await;
        bench.put(kind, "r", version(true, "$secret://vault/a#k"));
        assert_eq!(served(&bench), (true, true), "{kind}");
        bench.put(kind, "r", version(false, "plain"));
    }
}

#[tokio::test(start_paused = true)]
async fn without_a_version_before_it_a_row_is_there_and_unusable() {
    let mut bench = Bench::with_store();
    for (id, reference, reason) in [
        ("a", "$secret://vault/absent#k", "\"vault\" (not_found)"),
        ("b", " $secret://vault/a#k", "not a valid secret reference"),
        ("c", "$secret://file/a", "\"file\" (not_configured)"),
        ("d", "$secret://other/a", "\"other\" (not_configured)"),
    ] {
        bench.put(KEY, id, key(reference));
        soon().await;
        let error = bench.api_key(id).unwrap_err();
        assert!(error.contains(reason), "{reference}: {error}");
    }
    assert_eq!(bench.count("unknown failing"), 1);
    // Plain values of the row go with the missing one.
    assert!(!bench.failing().iter().any(|(_, _, in_use)| *in_use));
}

#[tokio::test(start_paused = true)]
async fn a_read_that_finishes_after_its_row_changed_is_not_used() {
    let mut bench = Bench::with_store();
    *bench.store.delay.lock().unwrap() = Duration::from_secs(5);
    bench.hold("two", json!({"k": "v2"}));
    bench.put(KEY, "k", key("one"));
    bench.put(KEY, "k", key("$secret://vault/two#k"));
    soon().await;
    // The third version is served; the second one's value arrives after.
    bench.put(KEY, "k", key("three"));
    tokio::time::sleep(Duration::from_secs(6)).await;
    assert_eq!(bench.api_key("k").unwrap(), "three");

    bench.put(KEY, "gone", key("$secret://vault/two#k"));
    soon().await;
    bench.delete_key("gone");
    let version = bench.resolver.handle().version();
    tokio::time::sleep(Duration::from_secs(6)).await;
    assert_eq!(bench.api_key("gone").unwrap_err(), "absent");
    assert_eq!(bench.resolver.handle().version(), version);
    // What nothing refers to is not read any more.
    let reads = bench.reads();
    refresh().await;
    assert_eq!(bench.reads(), reads);
}

#[tokio::test(start_paused = true)]
async fn a_store_that_changes_or_arrives_is_read_at_once() {
    let mut bench = Bench::new(None);
    bench.hold("a", json!({"k": "v1"}));
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    soon().await;
    assert!(bench.api_key("k").unwrap_err().contains("not_configured"));
    bench.put(STORE, "s", vault("t1"));
    soon().await;
    assert_eq!(bench.api_key("k").unwrap(), "v1");

    // The same content again, as a reloaded file brings it, is no change.
    bench.put(STORE, "s", vault("t1"));
    soon().await;
    assert_eq!(
        (bench.reads(), bench.connects.lock().unwrap().len()),
        (1, 1)
    );

    // A read made with the old configuration does not count for the new.
    *bench.store.delay.lock().unwrap() = Duration::from_secs(5);
    bench.hold("a", json!({"k": "old store"}));
    while bench.reads() < 2 {
        soon().await;
    }
    bench.hold("a", json!({"k": "v2"}));
    bench.put(STORE, "s", vault("t2"));
    let waiting = bench.api_key("k").unwrap();
    assert_eq!(waiting, "v1");
    for _ in 0..60 {
        soon().await;
        let now = bench.api_key("k").unwrap();
        assert!(["v1", "v2"].contains(&now.as_str()), "{now}");
    }
    assert_eq!(bench.api_key("k").unwrap(), "v2");

    // A deleted store fails, and what it gave stays.
    let empty = AisixSnapshot {
        secret_stores: Arc::default(),
        ..bench.source.load().as_ref().clone()
    };
    bench.source.store(empty);
    bench.resolver.source_changed();
    assert_eq!(
        bench.failing(),
        [("api_key".into(), "not_configured", true)]
    );
    assert_eq!(bench.api_key("k").unwrap(), "v2");
}

#[tokio::test(start_paused = true)]
async fn a_store_logs_in_with_a_credential_from_a_file() {
    let dir = tempfile::tempdir().unwrap();
    let mut bench = Bench::new(Some(dir.path()));
    bench.hold("a", json!({"k": "v"}));
    bench.put(STORE, "s", vault("$secret://file/token"));
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    soon().await;
    // The reason is the file's.
    assert!(bench.api_key("k").unwrap_err().contains("(not_found)"));
    assert!(bench.connects.lock().unwrap().is_empty());
    std::fs::write(dir.path().join("token"), "t1\n").unwrap();
    refresh().await;
    assert_eq!(bench.api_key("k").unwrap(), "v");
    std::fs::write(dir.path().join("token"), "t2").unwrap();
    refresh().await;
    let tokens: Vec<_> = bench
        .connects
        .lock()
        .unwrap()
        .iter()
        .map(
            |(store, edited)| match &store.vault.as_ref().unwrap().auth {
                aisix_core::models::VaultAuth::Token { token, .. } => (token.clone(), *edited),
                _ => unreachable!(),
            },
        )
        .collect();
    // Only the second replaces a version that could log in.
    assert_eq!(tokens, [("t1".into(), false), ("t2".into(), true)]);
    // Another store is no place for it.
    bench.put(STORE, "s2", {
        let mut other = vault("$secret://vault/a#k");
        other["name"] = json!("other");
        other
    });
    bench.put(KEY, "k2", key("$secret://other/a#k"));
    soon().await;
    assert!(bench
        .api_key("k2")
        .unwrap_err()
        .contains("(invalid_reference)"));
}

#[tokio::test(start_paused = true)]
async fn a_store_whose_own_reference_is_refused_says_so_and_holds_nothing_up() {
    let mut bench = Bench::new(None);
    bench.put(STORE, "s", vault("$secret://file/../x"));
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    soon().await;
    assert!(bench
        .api_key("k")
        .unwrap_err()
        .contains("(invalid_reference)"));
    assert!(bench.resolver.has_started());
}

#[tokio::test(start_paused = true)]
async fn a_reference_the_store_is_not_asked_for_does_not_hold_start_up() {
    let mut bench = Bench::new(None);
    bench.stage(STORE, "s", vault("t"));
    bench.put(KEY, "k", key("$secret://vault/a/../b#k"));
    assert!(bench.resolver.has_started());
    assert_eq!(bench.reads(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_header_value_is_literal_and_fit_for_a_header() {
    let mut bench = Bench::with_store();
    bench.hold("a", json!({"k": "p${request.id}"}));
    bench.put(
        KEY,
        "k",
        json!({"display_name": "k", "api_key": "x", "request": {
            "default_headers": {"x-auth": "$secret://vault/a#k", "x-id": "${request.id}"}}}),
    );
    soon().await;
    let request = |bench: &Bench| {
        let snapshot = bench.resolver.handle().load();
        let row = snapshot.provider_keys.get_by_id("k").unwrap();
        row.value.request.clone().unwrap()
    };
    let resolved = request(&bench);
    assert_eq!(resolved.default_headers["x-auth"], "p${request.id}");
    assert_eq!(resolved.literal_headers, ["x-auth".to_owned()].into());
    assert_eq!(bench.count("applied"), 1);

    bench.hold("a", json!({"k": "two\nlines"}));
    refresh().await;
    assert_eq!(
        request(&bench).default_headers["x-auth"],
        "p${request.id}",
        "the last value stays"
    );
    assert_eq!(
        bench.failing(),
        [(
            "request.default_headers.x-auth".to_owned(),
            "invalid_value",
            true
        )]
    );
    assert_eq!(bench.count("applied"), 1);
}

#[tokio::test(start_paused = true)]
async fn start_up_waits_for_a_silent_store_and_not_for_a_refusal() {
    let started = |bench: &Bench| bench.resolver.has_started();
    let mut bench = Bench::with_store();
    assert!(started(&bench), "nothing is referenced");

    bench = Bench::new(None);
    assert!(!started(&bench), "no configuration yet");
    bench.fail("a", SecretErrorClass::Unreachable);
    bench.put(KEY, "k", key("$secret://vault/a#k"));
    // Nothing else applied before the store: the row alone has an answer.
    assert!(started(&bench));

    for (class, holds) in [
        (SecretErrorClass::Unreachable, true),
        (SecretErrorClass::Timeout, true),
        (SecretErrorClass::Throttled, true),
        (SecretErrorClass::NotFound, false),
        (SecretErrorClass::PermissionDenied, false),
    ] {
        let mut bench = Bench::new(None);
        bench.fail("a", class);
        bench.stage(STORE, "s", vault("t"));
        bench.put(KEY, "k", key("$secret://vault/a#k"));
        assert!(!started(&bench));
        soon().await;
        assert_eq!(started(&bench), !holds, "{class:?}");
        let since = Instant::now();
        bench.resolver.started(Duration::from_secs(60)).await;
        assert_eq!(since.elapsed() >= Duration::from_secs(60), holds);
        assert!(started(&bench));
    }
}

#[tokio::test(start_paused = true)]
async fn start_up_waits_for_each_secret_and_not_for_one_of_its_store() {
    let mut bench = Bench::new(None);
    bench.hold("a", json!({"k": "v"}));
    bench.fail("b", SecretErrorClass::Timeout);
    bench.stage(STORE, "s", vault("t"));
    bench.stage(KEY, "k", key("$secret://vault/a#k"));
    bench.put(KEY, "k2", key("$secret://vault/b#k"));
    let open = || bench.resolver.state().unanswered_references();
    assert_eq!(open(), (2, vec!["vault".into()]));
    soon().await;
    assert_eq!(open(), (1, vec!["vault".into()]));
    assert_eq!(bench.api_key("k").unwrap(), "v");
    assert!(!bench.resolver.has_started());
    // One that was read has a value, whatever its reads give now.
    bench.fail("a", SecretErrorClass::Unreachable);
    refresh().await;
    assert_eq!(bench.failing().len(), 2);
    assert!(!bench.resolver.has_started());
    bench.hold("b", json!({"k": "w"}));
    refresh().await;
    assert_eq!(bench.failing().len(), 1);
    assert!(bench.resolver.has_started());
}

#[tokio::test(start_paused = true)]
async fn start_up_waits_for_a_reference_written_after_its_secret_was_read() {
    for (answer, value) in [(true, Ok("v2".to_owned())), (false, Err(()))] {
        let mut bench = Bench::new(None);
        bench.hold("a", json!({"k": "v"}));
        bench.fail("b", SecretErrorClass::Timeout);
        bench.stage(STORE, "s", vault("t"));
        bench.stage(KEY, "k", key("$secret://vault/a#k"));
        bench.put(KEY, "k2", key("$secret://vault/b#k"));
        soon().await;
        bench.fail("a", SecretErrorClass::Unreachable);
        bench.put(KEY, "k2", key("$secret://vault/a#other"));
        soon().await;
        assert!(bench.api_key("k2").is_err());
        assert!(!bench.resolver.has_started());
        if answer {
            bench.hold("a", json!({"k": "v", "other": "v2"}));
        } else {
            bench.fail("a", SecretErrorClass::NotFound);
        }
        refresh().await;
        assert_eq!(bench.api_key("k2").map_err(|_| ()), value);
        assert!(bench.resolver.has_started());
    }
}

#[tokio::test(start_paused = true)]
async fn start_up_waits_for_a_store_that_was_missing_or_of_no_use_before() {
    let refused = SecretError::new(SecretErrorClass::AuthFailed, "it failed");
    let without_key = SecretValue::Members(Default::default());
    let answers = [None, Some(Err(refused)), Some(Ok(without_key))];
    for (case, before) in answers.into_iter().enumerate() {
        let dir = tempfile::tempdir().unwrap();
        let mut bench = Bench::new(Some(dir.path()));
        if let Some(answer) = before {
            let mut secrets = bench.store.secrets.lock().unwrap();
            secrets.insert("a".into(), answer);
            drop(secrets);
            bench.stage(STORE, "s", vault("old"));
        }
        // Another secret holds the start-up back.
        let other = json!({"name": "other", "type": "vault", "vault": {
            "address": "http://other", "auth": {"type": "token", "token": "t"}}});
        bench.fail("b", SecretErrorClass::Unreachable);
        bench.stage(STORE, "o", other);
        bench.stage(KEY, "k", key("$secret://vault/a#k"));
        bench.put(KEY, "k2", key("$secret://other/b#k"));
        soon().await;
        assert!(!bench.resolver.has_started());

        bench.hold("a", json!({"k": "v"}));
        *bench.store.delay.lock().unwrap() = Duration::from_secs(5);
        bench.put(STORE, "s", vault("new"));
        soon().await;
        bench.delete_key("k2");
        soon().await;
        assert!(bench.api_key("k").is_err());
        assert!(!bench.resolver.has_started(), "case {case}");
        tokio::time::sleep(Duration::from_secs(6)).await;
        assert_eq!(bench.api_key("k").unwrap(), "v");
        assert!(bench.resolver.has_started());
    }
}

#[tokio::test(start_paused = true)]
async fn references_whose_paths_read_alike_are_told_apart() {
    let mut bench = Bench::with_store();
    bench.hold("a", json!({"k": "v"}));
    let mut row = key("sk-1");
    row["request"] = json!({"default_body_fields": {
        "x.y": "$secret://vault/a#k", "x": {"y": "$secret://vault/b#k"},
    }});
    bench.put(KEY, "k", row.clone());
    soon().await;
    let failing = bench.resolver.status().failing;
    assert_eq!(failing.len(), 1, "{failing:?}");
    row["request"]["default_body_fields"]["x.y"] = json!("$secret://vault/c#k");
    bench.put(KEY, "k", row);
    soon().await;
    assert_eq!(bench.failing().len(), 2, "{:?}", bench.failing());
    assert_eq!(bench.count("vault failing"), 2);
}

#[tokio::test(start_paused = true)]
async fn a_store_that_hangs_delays_no_other_store() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a"), "v").unwrap();
    let mut bench = Bench::new(Some(dir.path()));
    *bench.store.delay.lock().unwrap() = Duration::from_secs(3600);
    bench.put(STORE, "s", vault("t"));
    for i in 0..20 {
        bench.put(
            KEY,
            &format!("k{i}"),
            key(&format!("$secret://vault/a{i}#k")),
        );
    }
    bench.put(KEY, "file", key("$secret://file/a"));
    soon().await;
    assert_eq!(bench.api_key("file").unwrap(), "v");
    assert_eq!(bench.reads(), FETCHES_PER_STORE);
    tokio::time::sleep(FETCH_TIMEOUT).await;
    assert!(bench.api_key("k0").is_err());
    assert_eq!(bench.count("vault timeout"), FETCHES_PER_STORE);
}
