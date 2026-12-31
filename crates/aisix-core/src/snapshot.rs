//! Lock-free configuration snapshot.
//!
//! The data plane holds an `ArcSwap<Arc<Snapshot>>`. Reads are a single atomic
//! load — no mutex, no RCU dance in user code. Writes build a fresh snapshot
//! off the etcd watch thread and atomically replace the pointer (spec §2:
//! "no mutex on the read path, atomic replace on write").
//!
//! A [`Snapshot`] holds a [`ResourceTable<T>`] per entity kind. Each table
//! provides:
//! - O(1) `get_by_id` via a primary `DashMap<id, Arc<ResourceEntry<T>>>`
//! - O(1) `get_by_name` via a secondary `DashMap<name, id>` index
//! - `len()` / `iter()` for listing
//!
//! Concrete Snapshot shape (which tables it holds) lives closer to the
//! business types in `models::AisixSnapshot`. This crate provides the
//! primitive only.

mod reclaim;

use crate::resource::{Resource, ResourceEntry};
use arc_swap::{ArcSwap, ArcSwapOption};
use dashmap::DashMap;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock, Weak};

/// Retired configuration snapshots still held by an in-flight reader and
/// so not yet freed.
pub fn pending_reclaim() -> usize {
    reclaim::pending()
}

/// Process-wide source of [`ResourceTable::generation`] stamps.
///
/// One counter for every table of every snapshot, so a stamp is unique
/// across kinds and across rebuilds. That is what lets a derived cache
/// compare two generations for equality and conclude "same rows": a
/// table rebuilt from scratch (resync, cache restore) takes fresh stamps
/// rather than replaying the previous snapshot's, so it can never
/// coincide with the value a cache is holding.
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// An index of a [`ResourceTable`]. A request looks up a dozen or more rows,
/// and the standard library's hasher took most of each look-up. Only
/// configuration is ever inserted, so a caller cannot choose colliding keys.
type Index<V> = DashMap<Arc<str>, V, foldhash::fast::RandomState>;

/// The ids of every row carrying one name. A set rather than a list for the
/// kinds whose rows all share a name (`budgets`), where adding a row must
/// not cost the number of rows already there.
#[derive(Debug, Clone)]
enum NameOwners {
    One(Arc<str>),
    Many(Arc<HashSet<Arc<str>>>),
}

impl NameOwners {
    fn add(&mut self, id: Arc<str>) {
        match self {
            Self::One(only) if *only == id => {}
            Self::One(only) => *self = Self::Many(Arc::new(HashSet::from([only.clone(), id]))),
            Self::Many(ids) => {
                Arc::make_mut(ids).insert(id);
            }
        }
    }

    /// Returns whether no owner is left.
    fn remove(&mut self, id: &str) -> bool {
        match self {
            Self::One(only) => only.as_ref() == id,
            Self::Many(ids) => {
                Arc::make_mut(ids).remove(id);
                ids.is_empty()
            }
        }
    }
}

/// Per-kind table with primary id-index and secondary name-index.
///
/// Both indices point at the same `Arc<ResourceEntry<T>>` so there is no
/// duplicate storage — the name map just holds ids.
///
/// Nothing makes a name unique in etcd: replacing a resource by writing the
/// new one before deleting the old puts two rows under one name. The name
/// map keeps the id of every row carrying a name, and
/// [`ResourceTable::get_by_name`] picks the latest write among them, so
/// removing or renaming one row leaves the name with the others, and the
/// answer does not depend on the order the rows were inserted in.
#[derive(Debug)]
pub struct ResourceTable<T: Resource> {
    // Index strings are immutable and shared across copy-on-write snapshots.
    by_id: Index<Arc<ResourceEntry<T>>>,
    by_name: Index<NameOwners>,
    /// Cached entry count, maintained by [`ResourceTable::insert`] /
    /// [`ResourceTable::remove`]. DashMap's own `len()` / `is_empty()`
    /// visit every shard (a CAS pair per shard), so per-request
    /// emptiness checks on the hot path go through this counter
    /// instead — one relaxed load, O(1) regardless of shard count.
    count: AtomicUsize,
    /// Stamp bumped on every mutation of THIS table and carried across
    /// [`Clone`]. See [`ResourceTable::generation`].
    generation: AtomicU64,
    /// What [`ResourceTable::rows`] collected last.
    rows: ArcSwapOption<CollectedRows<T>>,
}

/// Every row of a [`ResourceTable`] as of one of its generations.
#[derive(Debug)]
struct CollectedRows<T> {
    generation: u64,
    rows: Vec<Arc<ResourceEntry<T>>>,
    /// Where each id is in `rows`, built by the first [`Rows::get_by_id`].
    positions: OnceLock<HashMap<Box<str>, usize, foldhash::fast::RandomState>>,
}

/// The rows [`ResourceTable::rows`] returns, shared with every other caller.
#[derive(Debug)]
pub struct Rows<T>(Option<Arc<CollectedRows<T>>>);

impl<T> Default for Rows<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T> Rows<T> {
    pub fn get_by_id(&self, id: &str) -> Option<&Arc<ResourceEntry<T>>> {
        let collected = self.0.as_ref()?;
        let positions = collected.positions.get_or_init(|| {
            let ids = collected.rows.iter().map(|row| row.id.as_str().into());
            ids.zip(0..).collect()
        });
        positions.get(id).map(|&at| &collected.rows[at])
    }
}

impl<T> std::ops::Deref for Rows<T> {
    type Target = [Arc<ResourceEntry<T>>];

    fn deref(&self) -> &Self::Target {
        self.0.as_ref().map_or(&[], |collected| &collected.rows)
    }
}

/// Manual impl: the atomics are not `Clone`. The count is re-seeded
/// from the cloned map's length, which the etcd watch supervisor's
/// clone-then-mutate update cycle relies on being exact. The generation
/// is COPIED, not re-stamped: a clone holds the same rows, so a cache
/// keyed on it must not be invalidated by the copy-on-write cycle that
/// publishes an unrelated table's change.
impl<T: Resource> Clone for ResourceTable<T> {
    fn clone(&self) -> Self {
        let by_id = self.by_id.clone();
        let count = AtomicUsize::new(by_id.len());
        Self {
            by_id,
            by_name: self.by_name.clone(),
            count,
            generation: AtomicU64::new(self.generation.load(Ordering::Acquire)),
            rows: ArcSwapOption::new(self.rows.load_full()),
        }
    }
}

impl<T: Resource> Default for ResourceTable<T> {
    fn default() -> Self {
        Self {
            by_id: Index::default(),
            by_name: Index::default(),
            count: AtomicUsize::new(0),
            // Empty and never mutated: an unconfigured kind keeps
            // generation 0 forever, so two empty tables compare equal
            // and no consumer rebuilds anything for them.
            generation: AtomicU64::new(0),
            rows: ArcSwapOption::empty(),
        }
    }
}

impl<T: Resource> ResourceTable<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Invalidation key for anything DERIVED from this table's rows.
    ///
    /// Monotonic and unique process-wide: it changes whenever this table
    /// is mutated and is carried unchanged across [`Clone`], so a cache
    /// that keys on it rebuilds when — and only when — the rows it reads
    /// actually changed.
    ///
    /// **Key derived caches on this, never on
    /// [`SnapshotHandle::version`].** The snapshot version moves on every
    /// published write of any kind, so keying on it makes an API-key edit
    /// invalidate (say) the budget index, which is rebuilt synchronously on
    /// the next request that reads it. That is the shape of
    /// AISIX-Cloud#1542. The snapshot version remains the right
    /// tool for "has ANY configuration changed", such as an install guard
    /// that must not publish an older build over a newer one.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Stamped AFTER the mutation lands, and released, so a reader that
    /// observes a new generation also observes the rows behind it.
    fn bump_generation(&self) {
        self.generation.store(
            NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
            Ordering::Release,
        );
    }

    /// Insert or replace an entry, updating both indices.
    ///
    /// If an entry with the same id already exists, the old name index entry
    /// is removed first (handles rename on update).
    pub fn insert(&self, entry: ResourceEntry<T>) {
        self.insert_arc(Arc::new(entry));
    }

    /// [`ResourceTable::insert`] for an entry already behind an `Arc` —
    /// the copy-on-write path, where the new table shares the previous
    /// snapshot's rows instead of deep-copying every payload.
    pub fn insert_arc(&self, entry: Arc<ResourceEntry<T>>) {
        let id: Arc<str> = Arc::from(entry.id.as_str());
        let name: Arc<str> = Arc::from(entry.value.name());

        if let Some(old) = self.get_by_id(&id) {
            let old_name = old.value.name();
            if old_name != name.as_ref() {
                self.unindex_name(old_name, &id);
            }
        }

        self.by_name
            .entry(name)
            .and_modify(|owners| owners.add(id.clone()))
            .or_insert_with(|| NameOwners::One(id.clone()));
        // Provisional increment BEFORE the map insert, corrected after a
        // replace. Orders the count so it can only ever read high during
        // a mutation window, never low: the empty fast paths may take
        // one redundant full scan, but can never skip an entry that is
        // already visible in the map.
        self.count.fetch_add(1, Ordering::Relaxed);
        if self.by_id.insert(id, entry).is_some() {
            self.count.fetch_sub(1, Ordering::Relaxed);
        }
        self.bump_generation();
    }

    /// Take `id` off `name`, dropping the name once no row carries it.
    fn unindex_name(&self, name: &str, id: &str) {
        self.by_name
            .remove_if_mut(name, |_, owners| owners.remove(id));
    }

    /// Remove by id; also removes the matching name index entry.
    pub fn remove(&self, id: &str) -> Option<Arc<ResourceEntry<T>>> {
        let (_, entry) = self.by_id.remove(id)?;
        self.count.fetch_sub(1, Ordering::Relaxed);
        self.unindex_name(entry.value.name(), id);
        self.bump_generation();
        Some(entry)
    }

    pub fn get_by_id(&self, id: &str) -> Option<Arc<ResourceEntry<T>>> {
        self.by_id.get(id).map(|r| r.clone())
    }

    /// The row carrying `name`; among several, the one with the highest
    /// revision, then the highest id (rows written by one etcd transaction
    /// share a revision).
    pub fn get_by_name(&self, name: &str) -> Option<Arc<ResourceEntry<T>>> {
        // The id shard is taken under the name shard here, so no update may
        // take them in the opposite order.
        match self.by_name.get(name)?.value() {
            NameOwners::One(id) => self.get_by_id(id),
            NameOwners::Many(ids) => ids
                .iter()
                .filter_map(|id| self.get_by_id(id))
                .max_by(|a, b| (a.revision, &a.id).cmp(&(b.revision, &b.id))),
        }
    }

    /// True if a different id already owns `name`. Used for duplicate-name
    /// detection on admin create/update (`self_id` = the id being updated,
    /// None for create).
    pub fn name_conflicts(&self, name: &str, self_id: Option<&str>) -> bool {
        self.by_name
            .get(name)
            .is_some_and(|owners| match owners.value() {
                NameOwners::One(id) => Some(id.as_ref()) != self_id,
                NameOwners::Many(ids) => ids.iter().any(|id| Some(id.as_ref()) != self_id),
            })
    }

    /// Snapshot of all entries. Callers get owned `Arc` clones, so iteration
    /// does not hold DashMap shards. O(1) when the table is empty — the
    /// per-request callers (exporter fan-out, policy scans) skip the
    /// all-shards walk on unconfigured deployments.
    pub fn entries(&self) -> Vec<Arc<ResourceEntry<T>>> {
        if self.is_empty() {
            return Vec::new();
        }
        self.by_id.iter().map(|kv| kv.value().clone()).collect()
    }

    /// [`Self::entries`] for a table the request path lists several times per
    /// request: collected once per [`Self::generation`] and shared after that.
    /// Collecting visits every shard, and there are four for each CPU core.
    pub fn rows(&self) -> Rows<T> {
        if self.is_empty() {
            return Rows::default();
        }
        // Read ahead of the rows, so that a mutation landing in between leaves
        // a list the next caller replaces, never one that passes for current.
        let generation = self.generation();
        let collected = self.rows.load();
        if let Some(collected) = collected.as_ref() {
            if collected.generation == generation {
                return Rows(Some(Arc::clone(collected)));
            }
        }
        let collected = Arc::new(CollectedRows {
            generation,
            rows: self.entries(),
            positions: OnceLock::new(),
        });
        self.rows.store(Some(Arc::clone(&collected)));
        Rows(Some(collected))
    }

    /// Collect only matching rows without cloning handles for the rest of the
    /// table. The predicate runs under a shard guard and must not reenter it.
    pub fn matching_entries(
        &self,
        pred: impl Fn(&ResourceEntry<T>) -> bool,
    ) -> Vec<Arc<ResourceEntry<T>>> {
        if self.is_empty() {
            return Vec::new();
        }
        self.by_id
            .iter()
            .filter(|kv| pred(kv.value()))
            .map(|kv| kv.value().clone())
            .collect()
    }

    /// True when any entry satisfies `pred`, without materialising the
    /// table into a `Vec`. Cheaper than `entries().iter().any(...)` on the
    /// hot path (no allocation, no per-row `Arc` clone). A DashMap shard
    /// guard is held during the scan, so `pred` must not call back into
    /// this table.
    pub fn any(&self, pred: impl Fn(&ResourceEntry<T>) -> bool) -> bool {
        !self.is_empty() && self.by_id.iter().any(|kv| pred(kv.value()))
    }

    /// The single entry satisfying `pred`, without materialising the
    /// table. Returns `(None, true)` when more than one entry matches so
    /// the caller can fail closed on an ambiguous lookup and log the
    /// misconfiguration — a security-sensitive resolver must never pick
    /// one of several matches silently. `(Some(_), false)` on exactly
    /// one match; `(None, false)` on none.
    pub fn find_unique_by(
        &self,
        pred: impl Fn(&ResourceEntry<T>) -> bool,
    ) -> (Option<Arc<ResourceEntry<T>>>, bool) {
        if self.is_empty() {
            return (None, false);
        }
        let mut found: Option<Arc<ResourceEntry<T>>> = None;
        for kv in self.by_id.iter() {
            if !pred(kv.value()) {
                continue;
            }
            if found.is_some() {
                return (None, true);
            }
            found = Some(kv.value().clone());
        }
        (found, false)
    }
}

/// Handle consumers clone to reach the current snapshot.
///
/// `SnapshotHandle<S>` is the type actually stored in axum state — consumers
/// call [`SnapshotHandle::load`] on every request to get the current `Arc<S>`
/// without any locking.
/// Replaced snapshots are retained until their readers finish, then destroyed
/// on a shared reclamation thread. The bounded retirement queue can apply
/// backpressure to writers; readers never use that queue.
///
/// The manual `Clone` impl deliberately does *not* require `S: Clone` — the
/// handle only clones its inner `Arc`, the `S` is never duplicated.
pub struct SnapshotHandle<S> {
    inner: Arc<ArcSwap<S>>,
    version: Arc<AtomicU64>,
    /// Carries the version of every published snapshot, for consumers that
    /// must act when configuration changes rather than when a request
    /// happens to arrive. See [`Self::subscribe`].
    published: Arc<tokio::sync::watch::Sender<u64>>,
    /// Held for reading across "prepare, then swap" and for writing across a
    /// registration, which therefore never overlaps a publish.
    /// See [`Self::prepare_with`].
    preparers: Arc<RwLock<Vec<Weak<dyn PrepareSnapshot<S>>>>>,
}

/// Work done on the publishing thread for a snapshot about to be published,
/// before any reader can load it. Register with [`SnapshotHandle::prepare_with`].
pub trait PrepareSnapshot<S>: Send + Sync {
    /// Must not publish through, or register on, the same handle. A
    /// contended [`SnapshotHandle::rcu`] also calls this for attempts that
    /// are then discarded.
    fn prepare(&self, next: &S);
}

impl<S: std::fmt::Debug> std::fmt::Debug for SnapshotHandle<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapshotHandle")
            .field("inner", &self.inner)
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

impl<S> Clone for SnapshotHandle<S> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            version: Arc::clone(&self.version),
            published: Arc::clone(&self.published),
            preparers: Arc::clone(&self.preparers),
        }
    }
}

impl<S: Send + Sync + 'static> SnapshotHandle<S> {
    pub fn new(initial: S) -> Self {
        Self {
            inner: Arc::new(ArcSwap::from_pointee(initial)),
            version: Arc::new(AtomicU64::new(0)),
            published: Arc::new(tokio::sync::watch::channel(0).0),
            preparers: Arc::default(),
        }
    }

    /// Call `preparer` with the current snapshot, and from then on with
    /// every other one before it is published. For something derived from
    /// the configuration that has to be ready — or whose failure has to be
    /// reported — by the time the configuration serves, rather than when the
    /// first request needs it.
    ///
    /// No publish happens meanwhile, so none is missed or seen out of order.
    /// Only a weak reference is kept: a dropped preparer is unregistered.
    pub fn prepare_with(&self, preparer: &Arc<dyn PrepareSnapshot<S>>) {
        let mut preparers = self.preparers.write().expect("snapshot preparers");
        preparer.prepare(&self.load());
        preparers.retain(|p| p.strong_count() > 0);
        preparers.push(Arc::downgrade(preparer));
    }

    fn prepare(preparers: &[Weak<dyn PrepareSnapshot<S>>], next: &S) {
        for preparer in preparers.iter().filter_map(Weak::upgrade) {
            preparer.prepare(next);
        }
    }

    /// Wakes on every `store` / `rcu`, carrying the new
    /// [`version`](Self::version). For work that must follow a
    /// configuration change even when no request arrives — tearing down
    /// what a deleted resource left running. A slow subscriber sees only
    /// the latest version, so it must re-read the snapshot rather than
    /// count wakes.
    pub fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        self.published.subscribe()
    }

    fn publish(&self) {
        let version = self.version.fetch_add(1, Ordering::Release) + 1;
        self.published.send_replace(version);
    }

    /// Atomic load. Cheap (one Acquire load).
    pub fn load(&self) -> Arc<S> {
        self.inner.load_full()
    }

    /// Monotonic version counter. Incremented on every `store` / `rcu`.
    /// Consumers can compare this to detect snapshot changes without
    /// relying on `Arc` pointer identity (which suffers from the ABA
    /// problem when the allocator reuses addresses).
    ///
    /// This answers "has ANY configuration changed", which is almost
    /// never the question a cache of something DERIVED from the snapshot
    /// is asking. Key those on [`ResourceTable::generation`] of the
    /// tables they read instead: one API-key edit moves this counter, and
    /// a cache keyed on it is then rebuilt on the request path of every
    /// worker thread for a write it does not read (AISIX-Cloud#1542).
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    /// Atomic store. Called by the etcd watch supervisor after building a
    /// fresh snapshot.
    pub fn store(&self, new: S) {
        let preparers = self.preparers.read().expect("snapshot preparers");
        Self::prepare(&preparers, &new);
        let previous = self.inner.swap(Arc::new(new));
        drop(preparers);
        self.publish();
        reclaim::retire(previous);
    }

    /// Read-copy-update. Runs `f(current)` to produce a new snapshot,
    /// then commits the result with a CAS. If a concurrent `store` /
    /// `rcu` ran between the load and the CAS, the closure runs again
    /// against the latest snapshot. This is the only safe way to do a
    /// load-mutate-store on `ArcSwap`: the bare load + store sequence
    /// silently loses concurrent updates (see arc-swap::ArcSwap::rcu
    /// docs).
    ///
    /// `f` may be called more than once under contention, so it must
    /// be idempotent w.r.t. its input — clone the current snapshot and
    /// apply the same delta each time, do not pull side data from
    /// outside the closure that depends on a single observation.
    pub fn rcu<F>(&self, mut f: F)
    where
        F: FnMut(&S) -> S,
    {
        let preparers = self.preparers.read().expect("snapshot preparers");
        let previous = self.inner.rcu(|current| {
            let next = f(current.as_ref());
            Self::prepare(&preparers, &next);
            next
        });
        drop(preparers);
        self.publish();
        reclaim::retire(previous);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct Item {
        id: String,
        name: String,
    }

    impl Resource for Item {
        fn id(&self) -> &str {
            &self.id
        }
        fn name(&self) -> &str {
            &self.name
        }
        fn kind() -> &'static str {
            "items"
        }
    }

    /// What the snapshot being prepared held, and what readers could still
    /// load at that moment.
    struct Watching {
        handle: SnapshotHandle<u32>,
        seen: std::sync::Mutex<Vec<(u32, u32)>>,
    }

    impl PrepareSnapshot<u32> for Watching {
        fn prepare(&self, next: &u32) {
            self.seen.lock().unwrap().push((*next, *self.handle.load()));
        }
    }

    #[test]
    fn a_preparer_sees_every_snapshot_before_readers_do() {
        let handle = SnapshotHandle::new(0_u32);
        let watching = Arc::new(Watching {
            handle: handle.clone(),
            seen: Default::default(),
        });
        let preparer: Arc<dyn PrepareSnapshot<u32>> = watching.clone();
        // Registered through one clone, notified by a publish on another.
        handle.prepare_with(&preparer);
        drop(preparer);

        let publisher = handle.clone();
        publisher.store(1);
        publisher.rcu(|current| current + 1);
        assert_eq!(*watching.seen.lock().unwrap(), [(0, 0), (1, 0), (2, 1)]);

        // Dropped, it neither blocks a publish nor stays registered.
        drop(watching);
        publisher.store(3);
        assert_eq!(*handle.load(), 3);
        let other: Arc<dyn PrepareSnapshot<u32>> = Arc::new(Watching {
            handle: handle.clone(),
            seen: Default::default(),
        });
        handle.prepare_with(&other);
        assert_eq!(handle.preparers.read().unwrap().len(), 1);
    }

    fn entry(id: &str, name: &str) -> ResourceEntry<Item> {
        ResourceEntry::new(
            id,
            Item {
                id: id.into(),
                name: name.into(),
            },
            1,
        )
    }

    #[test]
    fn insert_lookup_by_id_and_name() {
        let t = ResourceTable::<Item>::new();
        t.insert(entry("a-1", "alpha"));
        t.insert(entry("b-2", "beta"));

        assert_eq!(t.len(), 2);
        assert_eq!(t.get_by_id("a-1").unwrap().name(), "alpha");
        assert_eq!(t.get_by_name("beta").unwrap().id(), "b-2");
        assert!(t.get_by_name("missing").is_none());
    }

    #[test]
    fn rows_are_collected_once_per_generation() {
        let ids = |rows: &Rows<Item>| {
            let mut ids: Vec<_> = rows.iter().map(|row| row.id.clone()).collect();
            ids.sort();
            ids
        };
        let t = ResourceTable::<Item>::new();
        assert!(t.rows().is_empty());

        t.insert(entry("a-1", "alpha"));
        let first = t.rows();
        assert_eq!(ids(&first), ["a-1"]);
        assert!(std::ptr::eq(&*first, &*t.rows()));

        let copy = t.clone();
        assert!(std::ptr::eq(&*first, &*copy.rows()));
        copy.insert(entry("b-2", "beta"));
        assert_eq!(ids(&copy.rows()), ["a-1", "b-2"]);
        assert_eq!(ids(&t.rows()), ["a-1"]);

        copy.insert(entry("b-2", "renamed"));
        assert!(copy.rows().iter().any(|row| row.name() == "renamed"));
        copy.remove("a-1");
        assert_eq!(ids(&copy.rows()), ["b-2"]);
        assert_eq!(copy.rows().get_by_id("b-2").unwrap().name(), "renamed");
        assert!(copy.rows().get_by_id("a-1").is_none());
        assert_eq!(first.get_by_id("a-1").unwrap().name(), "alpha");
        copy.remove("b-2");
        assert!(copy.rows().is_empty());
        assert_eq!(ids(&first), ["a-1"]);
    }

    #[test]
    fn rename_on_update_cleans_old_name_index() {
        let t = ResourceTable::<Item>::new();
        t.insert(entry("a-1", "alpha"));

        // Rename a-1 from alpha → aleph.
        t.insert(entry("a-1", "aleph"));

        assert_eq!(t.len(), 1);
        assert!(t.get_by_name("alpha").is_none());
        assert_eq!(t.get_by_name("aleph").unwrap().id(), "a-1");
    }

    #[test]
    fn duplicate_name_creates_conflict() {
        let t = ResourceTable::<Item>::new();
        t.insert(entry("a-1", "alpha"));
        assert!(t.name_conflicts("alpha", None));
        assert!(!t.name_conflicts("alpha", Some("a-1"))); // updating self is fine
        assert!(t.name_conflicts("alpha", Some("other")));
    }

    /// Every order of arrival ends on the same row, and the name follows
    /// the rows that still carry it.
    #[test]
    fn a_shared_name_resolves_to_the_latest_write() {
        let row = |id: &str, name: &str, revision| {
            let mut e = entry(id, name);
            e.revision = revision;
            e
        };
        let owner = |t: &ResourceTable<Item>| t.get_by_name("n").map(|e| e.id.clone());
        let rows = [("a", 7), ("c", 5), ("b", 7)];
        for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0]] {
            let t = ResourceTable::<Item>::new();
            for i in order {
                t.insert(row(rows[i].0, "n", rows[i].1));
            }
            // Revision first, id on a tie.
            assert_eq!(owner(&t).as_deref(), Some("b"), "{order:?}");
            t.remove("b");
            assert_eq!(owner(&t).as_deref(), Some("a"));
            // A rename away, on a copy: the original keeps its answer.
            let copy = t.clone();
            copy.insert(row("a", "m", 8));
            assert_eq!(owner(&copy).as_deref(), Some("c"));
            assert_eq!(owner(&t).as_deref(), Some("a"));
            // A rewrite in place counts as the latest write.
            t.insert(row("c", "n", 9));
            assert_eq!(owner(&t).as_deref(), Some("c"));
            t.remove("c");
            t.remove("a");
            assert_eq!(owner(&t), None);
        }
    }

    #[test]
    fn remove_clears_both_indices() {
        let t = ResourceTable::<Item>::new();
        t.insert(entry("a-1", "alpha"));
        assert!(t.remove("a-1").is_some());
        assert!(t.get_by_id("a-1").is_none());
        assert!(t.get_by_name("alpha").is_none());
    }

    /// The cached count must stay exact through every mutation shape:
    /// fresh insert, same-id replace, remove, remove-miss, and clone.
    #[test]
    fn cached_count_tracks_all_mutations() {
        let t = ResourceTable::<Item>::new();
        assert_eq!(t.len(), 0);
        assert!(t.is_empty());

        t.insert(entry("a-1", "alpha"));
        t.insert(entry("b-2", "beta"));
        assert_eq!(t.len(), 2);
        assert!(!t.is_empty());

        // Same-id replace (update, incl. rename) must not double-count.
        t.insert(entry("a-1", "aleph"));
        assert_eq!(t.len(), 2);

        // Remove-miss must not decrement.
        assert!(t.remove("missing").is_none());
        assert_eq!(t.len(), 2);

        assert!(t.remove("a-1").is_some());
        assert_eq!(t.len(), 1);

        // Clone re-seeds the counter from the cloned map.
        let c = t.clone();
        assert_eq!(c.len(), 1);
        c.insert(entry("c-3", "gamma"));
        assert_eq!(c.len(), 2);
        assert_eq!(t.len(), 1); // original untouched

        assert!(t.remove("b-2").is_some());
        assert_eq!(t.len(), 0);
        assert!(t.is_empty());
    }

    #[test]
    fn snapshot_handle_atomic_swap() {
        let handle: SnapshotHandle<u64> = SnapshotHandle::new(0);
        assert_eq!(*handle.load(), 0);
        assert_eq!(handle.version(), 0);
        handle.store(42);
        assert_eq!(*handle.load(), 42);
        assert_eq!(handle.version(), 1);
    }

    #[test]
    fn version_increments_on_rcu() {
        let handle: SnapshotHandle<u64> = SnapshotHandle::new(0);
        assert_eq!(handle.version(), 0);
        handle.rcu(|v| v + 1);
        assert_eq!(handle.version(), 1);
        handle.rcu(|v| v + 1);
        assert_eq!(handle.version(), 2);
        assert_eq!(*handle.load(), 2);
    }

    #[test]
    fn handle_is_clone_and_share_the_same_cell() {
        let a: SnapshotHandle<u64> = SnapshotHandle::new(1);
        let b = a.clone();
        a.store(99);
        // b sees a's write — same underlying ArcSwap.
        assert_eq!(*b.load(), 99);
    }
}
