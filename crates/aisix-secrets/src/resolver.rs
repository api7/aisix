//! When secrets are read, and the snapshot with their values.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime};

use aisix_core::models::{
    A2aAgent, Guardrail, McpServer, ObservabilityExporter, OidcProvider, ProviderKey,
    SecretErrorClass, SecretRef, SecretStore, SecretStoreType, FILE_STORE,
};
use aisix_core::{AisixSnapshot, SnapshotHandle};
use tokio::sync::{watch, Notify, Semaphore};
use tokio::task::JoinSet;
use tokio::time::Instant;

use crate::fetch::{
    self, backoff, caught, jittered, AppRoleLogins, SecretError, SecretFetcher, SecretValue,
    Unusable,
};
use crate::rows::{Outcome, Outcomes, Problem, SecretKey, Table};

/// Bound on one read, a login included.
const FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// Reads one store serves at a time.
const FETCHES_PER_STORE: usize = 8;

/// How often a file is read again. Local, so far more often than a store.
const FILE_REFRESH: Duration = Duration::from_secs(10);

/// The read of an [`Outcome`] the store was not asked for.
const REFUSED: u64 = u64::MAX;

/// The store label of a reference too malformed to name one.
const NO_STORE: &str = "unknown";

/// Told what the resolver does, for metrics.
pub trait SecretObserver: Send + Sync {
    /// A read finished; `result` is `ok` or the error class.
    fn fetched(&self, store: &str, result: &'static str);
    /// `count` references to `store` have a failing last read.
    fn failing(&self, store: &str, count: usize);
    /// Values that were read are in effect, without the source publishing.
    fn applied(&self) {}
}

/// The state of every store and reference of the live configuration.
#[derive(Debug, Clone, Default)]
pub struct SecretStatus {
    pub stores: Vec<StoreStatus>,
    pub failing: Vec<FailingReference>,
}

#[derive(Debug, Clone)]
pub struct StoreStatus {
    /// Id of the `secret_stores` row; `None` for `file`.
    pub id: Option<String>,
    pub name: String,
    /// Whether the live configuration refers to a secret in it.
    pub referenced: bool,
    pub last_success: Option<SystemTime>,
    /// The last failure, which may be over; [`SecretStatus::failing`] is
    /// what fails now.
    pub last_error: Option<StoreError>,
}

#[derive(Debug, Clone)]
pub struct StoreError {
    pub at: SystemTime,
    pub class: SecretErrorClass,
    pub message: String,
}

/// A reference whose last read did not give its value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailingReference {
    /// The store it names; empty when it is too malformed to name one.
    pub store: String,
    /// Resource kind, as in the configuration (`provider_keys`).
    pub kind: &'static str,
    pub id: String,
    pub field: String,
    pub class: SecretErrorClass,
    pub message: String,
    /// When the value still in use was last read; `None` when the resource
    /// has none and cannot be used.
    pub in_use_since: Option<SystemTime>,
}

type Connect = Box<dyn Fn(&SecretStore, bool) -> Arc<dyn SecretFetcher> + Send + Sync>;

pub struct SecretResolver {
    source: SnapshotHandle<AisixSnapshot>,
    published: SnapshotHandle<AisixSnapshot>,
    state: Mutex<State>,
    /// Something may be due earlier than [`Self::run`] sleeps for.
    wake: Notify,
    started: watch::Sender<bool>,
    connect: Connect,
    observer: Box<dyn SecretObserver>,
}

#[derive(Default)]
struct State {
    /// Orders configuration changes and starts of reads.
    clock: u64,
    /// Whether the source has published yet.
    applied: bool,
    source: Arc<AisixSnapshot>,
    tables: Tables,
    stores: HashMap<String, Store>,
    secrets: Secrets,
    /// The failing references by kind, id and field, as last logged.
    failing: BTreeMap<(&'static str, String, String), FailingReference>,
}

#[derive(Default)]
struct Tables {
    provider_keys: Table<ProviderKey>,
    mcp_servers: Table<McpServer>,
    a2a_agents: Table<A2aAgent>,
    guardrails: Table<Guardrail>,
    observability_exporters: Table<ObservabilityExporter>,
    oidc_providers: Table<OidcProvider>,
    secret_stores: Table<SecretStore>,
}

/// Run `$body` for the table of every kind that takes references.
macro_rules! for_each_table {
    ($tables:expr, $table:ident => $body:expr) => {
        for_each_table!($tables, $table => $body;
            provider_keys mcp_servers a2a_agents guardrails observability_exporters
            oidc_providers secret_stores)
    };
    ($tables:expr, $table:ident => $body:expr; $($name:ident)+) => {{
        $({
            let $table = &mut $tables.$name;
            $body;
        })+
    }};
}

/// A store as its secrets are read now.
struct Store {
    id: Option<String>,
    /// `None` for [`FILE_STORE`].
    config: Option<SecretStore>,
    /// Whether it replaced a version that had its own credentials.
    edited: bool,
    /// Changes with `config`: a read made for another epoch is not used.
    epoch: u64,
    fetcher: Option<Arc<dyn SecretFetcher>>,
    permits: Arc<Semaphore>,
    last_success: Option<SystemTime>,
    last_error: Option<StoreError>,
}

#[derive(Default)]
struct Secret {
    epoch: u64,
    /// The clock at the start of the last read.
    started: u64,
    in_flight: bool,
    /// The clock at the start of the last read that gave a value.
    last_read: Option<u64>,
    /// A row waits for a value that is read after this.
    awaited: Option<u64>,
    /// What the last finished read gave.
    outcome: Option<Outcome>,
    /// Whether `outcome` is from the store as it is configured now.
    outcome_is_current: bool,
    failures: u32,
    due: Option<Instant>,
}

impl Secret {
    fn is_answered(&self) -> bool {
        let counts = |read: u64| self.awaited.is_none_or(|after| read > after);
        self.last_read.is_some_and(counts)
            || matches!(&self.outcome, Some(Outcome { read, result: Err(error) })
                if self.outcome_is_current && counts(*read) && error.is_answer())
    }
}

#[derive(Default)]
struct Secrets(HashMap<SecretKey, Secret>);

impl Outcomes for Secrets {
    fn outcome(&self, secret: &SecretKey) -> Option<&Outcome> {
        self.0.get(secret)?.outcome.as_ref()
    }
}

struct Read {
    secret: SecretKey,
    started: u64,
    fetcher: Arc<dyn SecretFetcher>,
    permits: Arc<Semaphore>,
}

struct Finished {
    secret: SecretKey,
    started: u64,
    result: Result<SecretValue, SecretError>,
}

impl Read {
    async fn run(self) -> Finished {
        let _permit = self.permits.acquire().await;
        let fetch = caught(self.fetcher.fetch(&self.secret.1));
        let result = tokio::time::timeout(FETCH_TIMEOUT, fetch)
            .await
            .unwrap_or_else(|_| {
                Err(SecretError::new(
                    SecretErrorClass::Timeout,
                    "the store did not answer in time",
                ))
            });
        Finished {
            secret: self.secret,
            started: self.started,
            result,
        }
    }
}

impl Store {
    fn new(id: Option<String>, config: Option<SecretStore>, epoch: u64) -> Self {
        Self {
            id,
            config,
            edited: false,
            epoch,
            fetcher: None,
            permits: Arc::new(Semaphore::new(FETCHES_PER_STORE)),
            last_success: None,
            last_error: None,
        }
    }

    fn store_type(&self) -> Option<SecretStoreType> {
        self.config.as_ref().map(|config| config.store_type)
    }

    fn refresh(&self) -> Duration {
        self.config.as_ref().map_or(FILE_REFRESH, |config| {
            Duration::from_secs(config.refresh_interval_seconds.into())
        })
    }

    /// Whether its own login credential is still being read.
    fn awaits_credential(&self) -> bool {
        self.config
            .as_ref()
            .and_then(|config| config.unresolved_secret.as_ref())
            .is_some_and(|unresolved| unresolved.class.is_none())
    }

    fn failed(&mut self, error: &SecretError) {
        self.last_error = Some(StoreError {
            at: SystemTime::now(),
            class: error.class,
            message: error.message.clone(),
        });
    }
}

fn count_by_store<'a>(
    failing: impl Iterator<Item = &'a FailingReference>,
) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for reference in failing {
        let store = match reference.store.as_str() {
            "" => NO_STORE,
            store => store,
        };
        *counts.entry(store.to_owned()).or_insert(0) += 1;
    }
    counts
}

impl SecretResolver {
    /// A resolver over the snapshot `source` publishes. Call
    /// [`Self::source_changed`] after each of its publishes, and
    /// [`Self::run`] once.
    pub fn new(
        source: SnapshotHandle<AisixSnapshot>,
        file_dir: Option<&Path>,
        observer: Box<dyn SecretObserver>,
    ) -> Self {
        let logins = AppRoleLogins::default();
        let connect =
            Box::new(move |store: &SecretStore, edited| fetch::connect(store, &logins, edited));
        Self::with_connect(source, file_dir, observer, connect)
    }

    fn with_connect(
        source: SnapshotHandle<AisixSnapshot>,
        file_dir: Option<&Path>,
        observer: Box<dyn SecretObserver>,
        connect: Connect,
    ) -> Self {
        let mut files = Store::new(None, None, 1);
        files.fetcher = Some(fetch::files(file_dir));
        Self {
            source,
            published: SnapshotHandle::new(AisixSnapshot::default()),
            state: Mutex::new(State {
                clock: 1,
                stores: [(FILE_STORE.to_owned(), files)].into(),
                ..State::default()
            }),
            wake: Notify::new(),
            started: watch::Sender::new(false),
            connect,
            observer,
        }
    }

    /// The configuration with every reference replaced by its value.
    pub fn handle(&self) -> SnapshotHandle<AisixSnapshot> {
        self.published.clone()
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("secret resolver state")
    }

    /// Publish what the source published, with the values already known.
    /// Never waits for a store.
    pub fn source_changed(&self) {
        let mut state = self.state();
        state.clock += 1;
        state.applied = true;
        let (source, clock) = (self.source.load(), state.clock);
        let tables = &mut state.tables;
        tables.provider_keys.sync(&source.provider_keys, clock);
        tables.mcp_servers.sync(&source.mcp_servers, clock);
        tables.a2a_agents.sync(&source.a2a_agents, clock);
        tables.guardrails.sync(&source.guardrails, clock);
        tables
            .observability_exporters
            .sync(&source.observability_exporters, clock);
        tables.oidc_providers.sync(&source.oidc_providers, clock);
        tables.secret_stores.sync(&source.secret_stores, clock);
        state.source = source;
        self.settle(&mut state);
        self.publish(&state);
        drop(state);
        self.wake.notify_one();
    }

    fn publish(&self, state: &State) {
        let mut snapshot = AisixSnapshot::clone(&state.source);
        let tables = &state.tables;
        snapshot.provider_keys = Arc::clone(tables.provider_keys.published());
        snapshot.mcp_servers = Arc::clone(tables.mcp_servers.published());
        snapshot.a2a_agents = Arc::clone(tables.a2a_agents.published());
        snapshot.guardrails = Arc::clone(tables.guardrails.published());
        snapshot.observability_exporters = Arc::clone(tables.observability_exporters.published());
        snapshot.oidc_providers = Arc::clone(tables.oidc_providers.published());
        self.published.store(snapshot);
    }

    /// Bring everything derived from the rows and the finished reads up to
    /// date. Returns whether a published table changed.
    fn settle(&self, state: &mut State) -> bool {
        state.tables.secret_stores.render(&state.secrets);
        state.update_stores();
        state.update_secrets();
        // A store's own reference can turn out to be refused only now.
        if state.tables.secret_stores.render(&state.secrets) {
            state.update_stores();
            state.update_secrets();
        }
        let mut changed = false;
        for_each_table!(state.tables, table => {
            changed |= table.render(&state.secrets);
        });
        self.report(state);
        if state.applied && !*self.started.borrow() && state.every_secret_answered() {
            self.started.send_replace(true);
        }
        changed
    }

    /// Log what started or stopped failing, and count it.
    fn report(&self, state: &mut State) {
        let mut failing = BTreeMap::new();
        let before = &state.failing;
        for_each_table!(state.tables, table => {
            table.report(&state.secrets, &mut |kind, id, field, problem| {
                let key = (kind, id.to_owned(), field.to_owned());
                let was = before.get(&key);
                match problem {
                    Some(Problem { store, error: Some(error), in_use_since, .. }) => {
                        if was.is_none_or(|was| was.class != error.class) {
                            tracing::warn!(
                                store = %store,
                                kind,
                                id,
                                field,
                                class = error.class.as_str(),
                                reason = %error.message,
                                last_value_in_use = in_use_since.is_some(),
                                "a secret reference has no current value"
                            );
                        }
                        failing.insert(
                            key,
                            FailingReference {
                                store,
                                kind,
                                id: id.to_owned(),
                                field: field.to_owned(),
                                class: error.class,
                                message: error.message,
                                in_use_since,
                            },
                        );
                    }
                    // Being read: neither failing nor known to work.
                    Some(_) => {}
                    None => {
                        if let Some(was) = was {
                            tracing::info!(
                                store = %was.store,
                                kind,
                                id,
                                field,
                                "a secret reference has a current value again"
                            );
                        }
                    }
                }
            });
        });
        let (old, new) = (
            count_by_store(before.values()),
            count_by_store(failing.values()),
        );
        for store in old.keys().filter(|store| !new.contains_key(*store)) {
            self.observer.failing(store, 0);
        }
        for (store, count) in new.iter().filter(|(s, n)| old.get(*s) != Some(*n)) {
            self.observer.failing(store, *count);
        }
        state.failing = failing;
    }

    /// Tell the observer every current count again, for one that was not yet
    /// listening when they were first reported.
    pub fn observe_failing(&self) {
        let state = self.state();
        for (store, count) in count_by_store(state.failing.values()) {
            self.observer.failing(&store, count);
        }
    }

    /// Wait until every secret the configuration refers to was read or
    /// refused, or for `at_most`. For start-up: an outage of a store must not
    /// let a new gateway replace one that still has the values.
    pub async fn started(&self, at_most: Duration) {
        let mut started = self.started.subscribe();
        let open = || {
            let (references, stores) = self.state().unanswered_references();
            (references, stores.join(", "))
        };
        if !self.has_started() {
            let (references, stores) = open();
            tracing::info!(
                references,
                stores,
                at_most_seconds = at_most.as_secs(),
                "waiting for secret stores before serving requests"
            );
        }
        if tokio::time::timeout(at_most, started.wait_for(|started| *started))
            .await
            .is_err()
        {
            let (references, stores) = open();
            tracing::warn!(
                references,
                stores,
                waited_seconds = at_most.as_secs(),
                "starting although a referenced secret has not been read yet"
            );
            self.started.send_replace(true);
        }
    }

    /// Whether [`Self::started`] is over.
    pub fn has_started(&self) -> bool {
        *self.started.borrow()
    }

    /// The state of every store and what currently fails.
    pub fn status(&self) -> SecretStatus {
        let state = self.state();
        let mut stores: Vec<_> = state
            .stores
            .iter()
            .map(|(name, store)| StoreStatus {
                id: store.id.clone(),
                name: name.clone(),
                referenced: state.secrets.0.keys().any(|(store, _)| store == name),
                last_success: store.last_success,
                last_error: store.last_error.clone(),
            })
            .collect();
        stores.sort_by(|a, b| a.name.cmp(&b.name));
        SecretStatus {
            stores,
            failing: state.failing.values().cloned().collect(),
        }
    }

    /// Keep reading. Runs until it is dropped.
    pub async fn run(self: Arc<Self>) {
        let mut reads = JoinSet::new();
        loop {
            // Not on this thread: the state is locked while consumers
            // rebuild what they bake values into, and connecting loads the
            // trust roots.
            let resolver = Arc::clone(&self);
            let (due, next) = tokio::task::spawn_blocking(move || {
                let mut state = resolver.state();
                (state.start_due(&resolver.connect), state.next_due())
            })
            .await
            .expect("starting the reads that are due");
            for read in due {
                reads.spawn(read.run());
            }
            let sleep = async {
                match next {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                () = self.wake.notified() => {}
                () = sleep => {}
                Some(first) = reads.join_next() => {
                    // Whatever else is there goes into the same publish.
                    let mut finished = vec![first];
                    while let Some(read) = reads.try_join_next() {
                        finished.push(read);
                    }
                    let finished = finished.into_iter().filter_map(Result::ok).collect();
                    let resolver = Arc::clone(&self);
                    // Consumers rebuild what they bake values into before a
                    // snapshot is published.
                    let applied =
                        tokio::task::spawn_blocking(move || resolver.finish(finished)).await;
                    if applied.is_err() {
                        tracing::error!("applying the values of secrets panicked");
                    }
                }
            }
        }
    }

    fn finish(&self, finished: Vec<Finished>) {
        let mut state = self.state();
        for read in finished {
            if let Some(result) = state.finish(&read) {
                self.observer.fetched(&read.secret.0, result);
            }
        }
        if self.settle(&mut state) {
            self.publish(&state);
            self.observer.applied();
        }
    }
}

impl State {
    /// Follow the `secret_stores` rows, whose own credentials are in place.
    fn update_stores(&mut self) {
        let table = self.tables.secret_stores.published();
        let mut live: HashMap<String, (String, SecretStore)> = HashMap::new();
        for entry in table.entries() {
            if let Some(entry) = table.get_by_name(&entry.name) {
                live.insert(entry.name.clone(), (entry.id.clone(), entry.value.clone()));
            }
        }
        self.stores
            .retain(|name, _| name == FILE_STORE || live.contains_key(name));
        for (name, (id, config)) in live {
            if name == FILE_STORE {
                continue;
            }
            if let Some(store) = self.stores.get_mut(&name) {
                store.id = Some(id.clone());
                if store.config.as_ref() == Some(&config) {
                    continue;
                }
            }
            self.clock += 1;
            let mut store = Store::new(Some(id), Some(config), self.clock);
            if let Some(before) = self.stores.remove(&name) {
                store.edited = (before.config).is_some_and(|c| c.unresolved_secret.is_none());
                store.last_success = before.last_success;
                store.last_error = before.last_error;
            }
            self.stores.insert(name, store);
        }
    }

    /// Follow the references: read what is new, at once, and forget what
    /// nothing refers to.
    fn update_secrets(&mut self) {
        let mut wanted: HashMap<SecretKey, Option<u64>> = HashMap::new();
        for_each_table!(self.tables, table => {
            table.wanted(&mut |secret, after| {
                match wanted.get_mut(secret) {
                    Some(latest) => *latest = (*latest).max(after),
                    None => {
                        wanted.insert(secret.clone(), after);
                    }
                }
            });
        });
        self.secrets
            .0
            .retain(|secret, _| wanted.contains_key(secret));
        let now = Instant::now();
        for (key, after) in wanted {
            let store = self.stores.get(&key.0);
            let reference = SecretRef {
                store: key.0.clone(),
                name: key.1.clone(),
                // Whether one is needed is checked against the value.
                key: Some(String::new()),
            };
            let secret = self.secrets.0.entry(key).or_default();
            secret.awaited = after;
            let refused = match store {
                None => Some(SecretError::new(
                    SecretErrorClass::NotConfigured,
                    "there is no secret store of this name",
                )),
                Some(store) => reference
                    .validate_for(store.store_type())
                    .err()
                    .map(|message| SecretError::new(SecretErrorClass::InvalidReference, message)),
            };
            if let Some(error) = refused {
                *secret = Secret {
                    // Holds whenever the reference was written.
                    outcome: Some(Outcome {
                        read: REFUSED,
                        result: Err(error),
                    }),
                    outcome_is_current: true,
                    ..Secret::default()
                };
                continue;
            }
            let store = store.expect("one that is missing was refused above");
            if secret.epoch != store.epoch {
                secret.epoch = store.epoch;
                secret.outcome_is_current = false;
                if after.is_some() {
                    secret.last_read = None;
                }
                secret.in_flight = false;
                secret.failures = 0;
                secret.due = (!store.awaits_credential()).then_some(now);
            } else if after.is_some_and(|after| secret.started <= after)
                && !store.awaits_credential()
            {
                secret.due = Some(now);
            }
        }
    }

    /// Whether every secret was read once, or its last read was refused. What
    /// was read before a row that waits for the secret was written says
    /// nothing about that row, and what a store answered nothing about it
    /// after it was changed.
    fn every_secret_answered(&self) -> bool {
        self.secrets.0.values().all(Secret::is_answered)
    }

    /// How many references are to a secret that is not, and to which stores.
    fn unanswered_references(&mut self) -> (usize, Vec<String>) {
        let mut stores = BTreeSet::new();
        let mut references = 0;
        for (key, _) in self.secrets.0.iter().filter(|(_, s)| !s.is_answered()) {
            stores.insert(key.0.clone());
            for_each_table!(self.tables, table => references += table.references_to(key));
        }
        (references, stores.into_iter().collect())
    }

    fn start_due(&mut self, connect: &Connect) -> Vec<Read> {
        let now = Instant::now();
        let mut reads = Vec::new();
        for (key, secret) in &mut self.secrets.0 {
            if secret.in_flight || secret.due.is_none_or(|due| due > now) {
                continue;
            }
            let Some(store) = self.stores.get_mut(&key.0) else {
                continue;
            };
            let config = &store.config;
            let fetcher = store.fetcher.get_or_insert_with(|| match config {
                Some(config) => match &config.unresolved_secret {
                    Some(unresolved) => Arc::new(Unusable(SecretError::new(
                        unresolved.class.unwrap_or(SecretErrorClass::NotConfigured),
                        "the store's own login credential could not be read",
                    ))),
                    None => connect(config, store.edited),
                },
                None => unreachable!("the file store has its fetcher"),
            });
            self.clock += 1;
            secret.started = self.clock;
            secret.in_flight = true;
            secret.due = None;
            reads.push(Read {
                secret: key.clone(),
                started: secret.started,
                fetcher: Arc::clone(fetcher),
                permits: Arc::clone(&store.permits),
            });
        }
        reads
    }

    fn next_due(&self) -> Option<Instant> {
        let waiting = self.secrets.0.values().filter(|secret| !secret.in_flight);
        waiting.filter_map(|secret| secret.due).min()
    }

    /// Take the result of a read, unless what it was made for has changed.
    /// Returns `ok` or the class of the error.
    fn finish(&mut self, read: &Finished) -> Option<&'static str> {
        let secret = self.secrets.0.get_mut(&read.secret)?;
        if !secret.in_flight || secret.started != read.started {
            return None;
        }
        let store = self.stores.get_mut(&read.secret.0)?;
        secret.in_flight = false;
        secret.outcome_is_current = true;
        let now = SystemTime::now();
        let failure = match &read.result {
            Ok(value) => {
                secret.last_read = Some(read.started);
                store.last_success = Some(now);
                let value = match secret.outcome.as_ref().map(|outcome| &outcome.result) {
                    Some(Ok(before)) if **before == *value => Arc::clone(before),
                    _ => Arc::new(value.clone()),
                };
                let mut missing = None;
                for_each_table!(self.tables, table => {
                    table.offer(&read.secret, read.started, &value, now);
                    if missing.is_none() {
                        missing = table.missing(&read.secret, &value);
                    }
                });
                secret.outcome = Some(Outcome {
                    read: read.started,
                    result: Ok(value),
                });
                missing
            }
            Err(error) => {
                secret.outcome = Some(Outcome {
                    read: read.started,
                    result: Err(error.clone()),
                });
                Some(error.clone())
            }
        };
        let refresh = store.refresh();
        let delay = match &failure {
            None => {
                secret.failures = 0;
                jittered(refresh)
            }
            Some(error) => {
                store.failed(error);
                secret.failures = secret.failures.saturating_add(1);
                error
                    .retry_at
                    .map_or_else(
                        || backoff(secret.failures),
                        |at| at.saturating_duration_since(Instant::now()),
                    )
                    .min(refresh)
            }
        };
        secret.due = Some(Instant::now() + delay);
        Some(match &read.result {
            Ok(_) => "ok",
            Err(error) => error.class.as_str(),
        })
    }
}

#[cfg(test)]
mod tests;
