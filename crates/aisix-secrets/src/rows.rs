//! The rows of one resource kind that hold references.
//!
//! A row is served as one consistent whole. A new version of it takes over
//! once every reference in it has a value, and until then the version before
//! it keeps serving, as it does for a document that was rejected. A version
//! that switches the row off takes over at once, and is none that a later one
//! waits behind: a row that is switched on is not left off for a secret, and
//! is what a gateway started now would make of it. Within a version, all the
//! keys taken from one secret come from the same read of it, so a pair of
//! credentials never mixes two versions of the secret.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::time::SystemTime;

use aisix_core::models::{
    is_header_field, CredentialFields, SecretErrorClass, SecretRef, UnresolvedSecret, FILE_STORE,
};
use aisix_core::resource::ResourceEntry;
use aisix_core::snapshot::ResourceTable;

use crate::fetch::{SecretError, SecretValue};

/// A secret: its store's name and its own name there.
pub(crate) type SecretKey = (String, String);

/// What the last finished read of a secret gave, and when it started.
pub(crate) struct Outcome {
    pub(crate) read: u64,
    pub(crate) result: Result<Arc<SecretValue>, SecretError>,
}

pub(crate) trait Outcomes {
    fn outcome(&self, secret: &SecretKey) -> Option<&Outcome>;
}

/// A reference in a row and what is wrong with it.
pub(crate) struct Problem {
    /// Empty when the reference could not be parsed.
    pub(crate) store: String,
    pub(crate) field: String,
    /// `None` while the first read has not finished.
    pub(crate) error: Option<SecretError>,
    /// When the value still in use was last read, if one is.
    pub(crate) in_use_since: Option<SystemTime>,
}

/// Called with a row's kind and id, a field of it, and what is wrong with the
/// reference there.
pub(crate) type Report<'a> = dyn FnMut(&'static str, &str, &str, Option<Problem>) + 'a;

struct Reference {
    field: String,
    parsed: Result<SecretRef, &'static str>,
}

impl Reference {
    fn part(&self, parsed: &SecretRef) -> Part {
        Part {
            key: parsed.key.clone(),
            header: is_header_field(&self.field),
        }
    }
}

/// What one field takes from a secret.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Part {
    key: Option<String>,
    /// Whether it becomes the value of an HTTP header.
    header: bool,
}

impl Part {
    fn of(&self, value: &SecretValue) -> Result<String, SecretError> {
        let text = value.select(self.key.as_deref())?;
        if self.header && reqwest::header::HeaderValue::from_str(&text).is_err() {
            return Err(SecretError::new(
                SecretErrorClass::InvalidValue,
                "the value cannot be sent as an HTTP header",
            ));
        }
        Ok(text)
    }
}

/// All that a row takes from one secret.
struct Group {
    secret: SecretKey,
    parts: BTreeSet<Part>,
    /// Only a read that started after this has a value for the group: the
    /// reference may have been written because the secret just changed.
    after: u64,
    held: Option<Held>,
}

#[derive(Clone)]
struct Held {
    read: u64,
    value: Arc<SecretValue>,
    at: SystemTime,
}

struct Version<T> {
    entry: Arc<ResourceEntry<T>>,
    references: Vec<Reference>,
    groups: Vec<Group>,
    created: SystemTime,
}

struct Row<T> {
    serving: Version<T>,
    /// A newer version, waiting for its values.
    next: Option<Version<T>>,
    rendered: Option<Arc<ResourceEntry<T>>>,
    /// The state `rendered` was made in, when that has no values.
    unresolved: Option<UnresolvedSecret>,
}

pub(crate) struct Table<T: CredentialFields> {
    raw: Arc<ResourceTable<T>>,
    published: Arc<ResourceTable<T>>,
    rows: HashMap<String, Row<T>>,
    raw_changed: bool,
}

impl<T: CredentialFields> Default for Table<T> {
    fn default() -> Self {
        Self {
            raw: Arc::default(),
            published: Arc::default(),
            rows: HashMap::new(),
            raw_changed: false,
        }
    }
}

fn references<T: CredentialFields>(row: &T) -> Vec<Reference> {
    let mut found = Vec::new();
    let in_store = T::kind() == "secret_stores";
    row.clone().visit_credentials(&mut |field, value| {
        if SecretRef::is_mentioned(value) {
            // A member name with a dot in it can make two paths alike.
            let alike = |field: &str| found.iter().any(|r: &Reference| r.field == field);
            let mut unique = field.to_owned();
            for n in 2.. {
                if !alike(&unique) {
                    break;
                }
                unique = format!("{field} ({n})");
            }
            found.push(Reference {
                field: unique,
                parsed: SecretRef::parse(value).and_then(|reference| {
                    if in_store && reference.store != FILE_STORE {
                        return Err("a secret store's own credential can only refer to `file`");
                    }
                    Ok(reference)
                }),
            });
        }
    });
    found
}

impl Group {
    /// Take the value of a read, if it was made for this group and has
    /// everything the group needs. Returns whether that changes the row.
    fn offer(&mut self, read: u64, value: &Arc<SecretValue>, at: SystemTime) -> bool {
        if read <= self.after || self.missing(value).is_some() {
            return false;
        }
        let changed = self.held.as_ref().is_none_or(|held| {
            !Arc::ptr_eq(&held.value, value)
                && self
                    .parts
                    .iter()
                    .any(|part| part.of(&held.value) != part.of(value))
        });
        self.held = Some(Held {
            read,
            value: Arc::clone(value),
            at,
        });
        changed
    }

    fn missing(&self, value: &SecretValue) -> Option<SecretError> {
        self.parts.iter().find_map(|part| part.of(value).err())
    }
}

impl<T: CredentialFields> Version<T> {
    /// `older` are the versions this one replaces: what they hold for a
    /// secret stays good for the keys they took from it.
    fn new(
        entry: Arc<ResourceEntry<T>>,
        references: Vec<Reference>,
        older: &[&Version<T>],
        now: u64,
    ) -> Self {
        let mut groups: Vec<Group> = Vec::new();
        for field in &references {
            let Ok(reference) = &field.parsed else {
                continue;
            };
            let part = field.part(reference);
            let secret = (reference.store.clone(), reference.name.clone());
            match groups.iter_mut().find(|group| group.secret == secret) {
                Some(group) => {
                    group.parts.insert(part);
                }
                None => groups.push(Group {
                    secret,
                    parts: [part].into(),
                    after: now,
                    held: None,
                }),
            }
        }
        for group in &mut groups {
            let inherited = older
                .iter()
                .flat_map(|version| &version.groups)
                .filter(|old| old.secret == group.secret && group.parts.is_subset(&old.parts))
                .max_by_key(|old| (old.held.as_ref().map(|held| held.read), old.after));
            if let Some(old) = inherited {
                group.after = old.after;
                group.held.clone_from(&old.held);
            }
        }
        Self {
            entry,
            references,
            groups,
            created: SystemTime::now(),
        }
    }

    fn offer(
        &mut self,
        secret: &SecretKey,
        read: u64,
        value: &Arc<SecretValue>,
        at: SystemTime,
    ) -> bool {
        self.groups
            .iter_mut()
            .find(|group| group.secret == *secret)
            .is_some_and(|group| group.offer(read, value, at))
    }

    fn is_resolved(&self) -> bool {
        self.references.iter().all(|r| r.parsed.is_ok())
            && self.groups.iter().all(|group| group.held.is_some())
    }

    fn group(&self, reference: &SecretRef) -> Option<&Group> {
        self.groups
            .iter()
            .find(|g| g.secret.0 == reference.store && g.secret.1 == reference.name)
    }

    /// The references that have no value or whose last read did not work.
    fn problems(&self, before: Option<&Version<T>>, outcomes: &dyn Outcomes) -> Vec<Problem> {
        let mut problems = Vec::new();
        for reference in &self.references {
            let parsed = match &reference.parsed {
                Ok(parsed) => parsed,
                Err(message) => {
                    problems.push(Problem {
                        store: String::new(),
                        field: reference.field.clone(),
                        error: Some(SecretError::new(
                            SecretErrorClass::InvalidReference,
                            *message,
                        )),
                        in_use_since: before.map(|version| version.last_read(None)),
                    });
                    continue;
                }
            };
            let Some(group) = self.group(parsed) else {
                continue;
            };
            let error = outcomes
                .outcome(&group.secret)
                .filter(|outcome| group.held.is_some() || outcome.read > group.after)
                .and_then(|outcome| match &outcome.result {
                    Ok(value) => reference.part(parsed).of(value).err(),
                    Err(error) => Some(error.clone()),
                });
            if error.is_none() && group.held.is_some() {
                continue;
            }
            problems.push(Problem {
                store: parsed.store.clone(),
                field: reference.field.clone(),
                error,
                in_use_since: match before {
                    Some(version) => Some(version.last_read(Some(&reference.field))),
                    None if self.is_resolved() => group.held.as_ref().map(|held| held.at),
                    None => None,
                },
            });
        }
        problems
    }

    /// When the value of `field` was last read; for one that is not read
    /// from a store, when the version was written.
    fn last_read(&self, field: Option<&str>) -> SystemTime {
        self.references
            .iter()
            .find(|reference| Some(reference.field.as_str()) == field)
            .and_then(|reference| self.group(reference.parsed.as_ref().ok()?))
            .and_then(|group| Some(group.held.as_ref()?.at))
            .unwrap_or(self.created)
    }

    fn render(&self, unresolved: Option<&UnresolvedSecret>) -> Arc<ResourceEntry<T>> {
        if self.references.is_empty() {
            return Arc::clone(&self.entry);
        }
        let mut entry = ResourceEntry::clone(&self.entry);
        entry.value.visit_credentials(&mut |_, value| {
            if !SecretRef::is_mentioned(value) {
                return;
            }
            // Without all its values the row has none of them, and never the
            // text of a reference.
            *value = match unresolved {
                Some(_) => None,
                None => SecretRef::parse(value).ok().and_then(|reference| {
                    let held = self.group(&reference)?.held.as_ref()?;
                    held.value.select(reference.key.as_deref()).ok()
                }),
            }
            .unwrap_or_default();
        });
        *entry.value.unresolved_secret_mut() = unresolved.cloned();
        Arc::new(entry)
    }
}

impl<T: CredentialFields> Row<T> {
    fn versions(&self) -> impl Iterator<Item = &Version<T>> {
        std::iter::once(&self.serving).chain(&self.next)
    }
}

impl<T: CredentialFields> Table<T> {
    /// Take the source's table. `now` orders this against the reads.
    pub(crate) fn sync(&mut self, raw: &Arc<ResourceTable<T>>, now: u64) {
        if Arc::ptr_eq(&self.raw, raw) {
            return;
        }
        let mut rows = HashMap::new();
        for entry in raw.entries() {
            let before = self.raw.get_by_id(&entry.id);
            let row = self.rows.remove(&entry.id);
            if before.as_ref().is_some_and(|b| Arc::ptr_eq(b, &entry)) {
                if let Some(row) = row {
                    rows.insert(entry.id.clone(), row);
                }
                continue;
            }
            let found = references(&entry.value);
            if found.is_empty() {
                continue;
            }
            let older: Vec<_> = row.iter().flat_map(Row::versions).collect();
            let version = Version::new(Arc::clone(&entry), found, &older, now);
            let serving = match row {
                Some(row) => Some(row.serving),
                None => before.map(|before| Version::new(before, Vec::new(), &[], now)),
            };
            let (serving, next) = match serving {
                Some(serving)
                    if entry.value.is_enabled()
                        && serving.entry.value.is_enabled()
                        && serving.is_resolved()
                        && !version.is_resolved() =>
                {
                    (serving, Some(version))
                }
                _ => (version, None),
            };
            rows.insert(
                entry.id.clone(),
                Row {
                    serving,
                    next,
                    rendered: None,
                    unresolved: None,
                },
            );
        }
        self.rows = rows;
        self.raw = Arc::clone(raw);
        self.raw_changed = true;
    }

    /// Offer the value of a read to every row that takes something from the
    /// secret.
    pub(crate) fn offer(
        &mut self,
        secret: &SecretKey,
        read: u64,
        value: &Arc<SecretValue>,
        at: SystemTime,
    ) {
        for row in self.rows.values_mut() {
            if row.serving.offer(secret, read, value, at) {
                row.rendered = None;
            }
            if let Some(next) = &mut row.next {
                next.offer(secret, read, value, at);
            }
            if row.next.as_ref().is_some_and(Version::is_resolved) {
                row.serving = row.next.take().expect("checked above");
                row.rendered = None;
            }
        }
    }

    /// Each secret a row takes something from, with the last moment a read
    /// it still waits for may not have started before.
    pub(crate) fn wanted(&self, wanted: &mut dyn FnMut(&SecretKey, Option<u64>)) {
        for group in self
            .rows
            .values()
            .flat_map(Row::versions)
            .flat_map(|version| &version.groups)
        {
            wanted(&group.secret, group.held.is_none().then_some(group.after));
        }
    }

    /// How many references there are to `secret`.
    pub(crate) fn references_to(&self, secret: &SecretKey) -> usize {
        let references = self
            .rows
            .values()
            .flat_map(Row::versions)
            .flat_map(|version| &version.references);
        references
            .filter_map(|reference| reference.parsed.as_ref().ok())
            .filter(|reference| (&reference.store, &reference.name) == (&secret.0, &secret.1))
            .count()
    }

    /// The first thing `value` lacks for a row that takes from `secret`.
    pub(crate) fn missing(&self, secret: &SecretKey, value: &SecretValue) -> Option<SecretError> {
        self.rows
            .values()
            .flat_map(Row::versions)
            .flat_map(|version| &version.groups)
            .filter(|group| group.secret == *secret)
            .find_map(|group| group.missing(value))
    }

    /// Bring the published table up to date. Returns whether it changed.
    pub(crate) fn render(&mut self, outcomes: &dyn Outcomes) -> bool {
        let mut changed = Vec::new();
        for row in self.rows.values_mut() {
            let unresolved = if row.serving.is_resolved() {
                None
            } else {
                let mut problems = row.serving.problems(None, outcomes);
                // What failed says more than what is still being read.
                problems.sort_by_key(|problem| problem.error.is_none());
                problems.into_iter().next().map(|problem| UnresolvedSecret {
                    store: problem.store,
                    field: problem.field,
                    class: problem.error.map(|error| error.class),
                })
            };
            if row.rendered.is_none() || row.unresolved != unresolved {
                let rendered = row.serving.render(unresolved.as_ref());
                row.unresolved = unresolved;
                row.rendered = Some(Arc::clone(&rendered));
                changed.push(rendered);
            }
        }
        if self.rows.is_empty() {
            let table_changed = self.raw_changed;
            self.published = Arc::clone(&self.raw);
            self.raw_changed = false;
            return table_changed;
        }
        if !self.raw_changed && changed.is_empty() {
            return false;
        }
        let table = if self.raw_changed {
            changed = self
                .rows
                .values()
                .filter_map(|row| row.rendered.clone())
                .collect();
            ResourceTable::clone(&self.raw)
        } else {
            ResourceTable::clone(&self.published)
        };
        for entry in changed {
            table.insert_arc(entry);
        }
        self.published = Arc::new(table);
        self.raw_changed = false;
        true
    }

    pub(crate) fn published(&self) -> &Arc<ResourceTable<T>> {
        &self.published
    }

    /// Every reference of every row's newest version.
    pub(crate) fn report(&self, outcomes: &dyn Outcomes, report: &mut Report<'_>) {
        for (id, row) in &self.rows {
            let (version, before) = match &row.next {
                Some(next) => (next, Some(&row.serving)),
                None => (&row.serving, None),
            };
            let mut problems = version.problems(before, outcomes);
            for reference in &version.references {
                let problem = problems
                    .iter()
                    .position(|problem| problem.field == reference.field)
                    .map(|index| problems.swap_remove(index));
                report(T::kind(), id, &reference.field, problem);
            }
        }
    }
}
