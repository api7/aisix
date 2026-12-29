//! Budget enforcement from the `budgets` documents the control plane pushes.
//!
//! The control plane owns the spend counters and marks a budget document
//! `exhausted` once its limit is reached; every decision here is local, so a
//! request never waits on the control plane and an outage cannot turn into
//! blanket rejections. An exhausted mark names the period it was set in and
//! stops applying when that period ends on its own, so a block lifts on time
//! even while the control plane is unreachable. A calendar period ends at the
//! next boundary in the policy timezone; an hour-based window has arbitrary
//! bounds, which the mark carries.
//!
//! When several budgets of one scope deny a request, the one that resets last
//! is reported: at an earlier reset the request would still be refused.
//!
//! Two kinds of target:
//!
//! - **Key-level** scopes (everything except `provider_key`) are judged once
//!   per request against the authenticated key, by [`BudgetGate::key_verdict`].
//! - **`provider_key`** budgets cap one upstream credential, so they are judged
//!   per candidate upstream by [`BudgetGate::provider_key_verdict`]: an
//!   exhausted candidate is skipped like one outside its client-IP allowlist,
//!   and a request that has no candidate left is rejected.
//!
//! Under `budget_policy.fail_mode: closed`, once usage delivery to the control
//! plane has failed for `closed_grace_seconds` the gateway can no longer trust
//! that a budget it sees as not exhausted really is not, so everything a
//! budget applies to is answered `503 budget_unverified` (or skipped, for a
//! provider key) instead.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use aisix_core::models::{
    budget_next_period_start, budget_period_start, parse_budget_timezone, Budget, BudgetExhausted,
    BudgetFailMode, BudgetPeriod, BudgetPolicy, BudgetReason as DocumentReason, BudgetScope,
    ConditionInput, ProviderKey, Tags,
};
use aisix_core::resource::ResourceEntry;
use aisix_core::snapshot::ResourceTable;
use aisix_core::AisixSnapshot;
use arc_swap::ArcSwapOption;
use chrono::{DateTime, SecondsFormat, Utc};
use chrono_tz::Tz;

use crate::auth::AuthenticatedKey;
use crate::error::ProxyError;

type Entry = Arc<ResourceEntry<Budget>>;
type ResourceTagIndex = HashMap<String, HashMap<String, Vec<Entry>>>;

struct ActiveMark<'a> {
    reason: &'a DocumentReason,
    resets_at: DateTime<Tz>,
}

/// Keep the denial that resets last, or the lowest budget id on a tie.
fn keep_latest<'a>(
    denied: &mut Option<(&'a Entry, ActiveMark<'a>)>,
    entry: &'a Entry,
    mark: ActiveMark<'a>,
) {
    if denied.as_ref().is_none_or(|(current, latest)| {
        (mark.resets_at, &current.id) > (latest.resets_at, &entry.id)
    }) {
        *denied = Some((entry, mark));
    }
}

/// Customer-facing detail for a budget denial, lifted into the 429 `error`
/// block so a programmatic client can see which budget tripped (`scope` /
/// `scope_ref`) and by how much (`limit` / `spent`, in the organization's
/// currency), not just the human `message`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BudgetReason {
    pub message: String,
    pub scope: Option<String>,
    pub scope_ref: Option<String>,
    pub limit: Option<String>,
    pub spent: Option<String>,
    /// Feeds `aisix_budget_remaining`; not part of the response body.
    pub remaining: Option<String>,
    pub period: Option<String>,
    pub period_hours: Option<u64>,
    pub period_resets_at: Option<String>,
    pub retry_after_seconds: Option<u64>,
}

impl BudgetReason {
    #[cfg(test)]
    pub(crate) fn message_only(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            ..Default::default()
        }
    }

    fn gauges(&self) -> aisix_obs::BudgetGauges {
        let amount = |v: &Option<String>| v.as_deref().and_then(|s| s.parse::<f64>().ok());
        aisix_obs::BudgetGauges {
            limit: amount(&self.limit),
            spent: amount(&self.spent),
            remaining: amount(&self.remaining),
            reset_seconds: self.retry_after_seconds,
        }
    }
}

/// The budget documents, indexed by what each one is matched against.
/// Rebuilt only when the `budgets` table changes.
pub(crate) struct BudgetIndex {
    generation: u64,
    /// `org` and `environment`: every key.
    everyone: Vec<Entry>,
    api_key: HashMap<String, Vec<Entry>>,
    member: HashMap<String, Vec<Entry>>,
    team: HashMap<String, Vec<Entry>>,
    team_member: HashMap<String, Vec<Entry>>,
    /// Keyed by tag key; the value is compared per request.
    tag: HashMap<String, Vec<Entry>>,
    provider_key: HashMap<String, Vec<Entry>>,
    model_tags: ResourceTagIndex,
    provider_key_tags: ResourceTagIndex,
    conditional_callers: Vec<Entry>,
    conditional_attempts: Vec<Entry>,
}

impl BudgetIndex {
    fn build(table: &ResourceTable<Budget>) -> Self {
        let mut index = Self {
            generation: table.generation(),
            everyone: Vec::new(),
            api_key: HashMap::new(),
            member: HashMap::new(),
            team: HashMap::new(),
            team_member: HashMap::new(),
            tag: HashMap::new(),
            provider_key: HashMap::new(),
            model_tags: HashMap::new(),
            provider_key_tags: HashMap::new(),
            conditional_callers: Vec::new(),
            conditional_attempts: Vec::new(),
        };
        let mut entries = table.entries();
        // Deterministic order, so ties between equally specific budgets
        // resolve the same way on every request.
        entries.sort_by(|a, b| a.id.cmp(&b.id));
        for entry in entries {
            let budget = &entry.value;
            if let Some(conditional) = &budget.conditional {
                let matching_phase = if conditional.requires_attempt() {
                    &mut index.conditional_attempts
                } else {
                    &mut index.conditional_callers
                };
                matching_phase.push(entry);
                continue;
            }
            if let Some(tag) = &budget.resource_tag {
                use aisix_core::models::budget::ResourceTagBudgetKind;
                let by_tags = match tag.kind {
                    ResourceTagBudgetKind::Model => &mut index.model_tags,
                    ResourceTagBudgetKind::ProviderKey => &mut index.provider_key_tags,
                };
                by_tags
                    .entry(tag.key.clone())
                    .or_default()
                    .entry(tag.value.clone())
                    .or_default()
                    .push(entry);
                continue;
            }
            let by_ref = match budget.scope {
                BudgetScope::Org | BudgetScope::Environment => {
                    index.everyone.push(entry);
                    continue;
                }
                BudgetScope::Tag => {
                    if let Some(tag) = &budget.tag {
                        index.tag.entry(tag.key.clone()).or_default().push(entry);
                    }
                    continue;
                }
                BudgetScope::ApiKey => &mut index.api_key,
                BudgetScope::Member => &mut index.member,
                BudgetScope::Team => &mut index.team,
                BudgetScope::TeamMember => &mut index.team_member,
                BudgetScope::ProviderKey => &mut index.provider_key,
            };
            if let Some(scope_ref) = &budget.scope_ref {
                by_ref.entry(scope_ref.clone()).or_default().push(entry);
            }
        }
        index
    }

    /// The key-level budgets that apply to `auth`'s key.
    fn applicable<'a>(&'a self, auth: &'a AuthenticatedKey) -> impl Iterator<Item = &'a Entry> {
        let key = &auth.entry.value;
        let by = |map: &'a HashMap<String, Vec<Entry>>, id: Option<&str>| {
            id.and_then(|id| map.get(id))
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
        };
        let team_member = match (key.team_id.as_deref(), key.user_id.as_deref()) {
            (Some(team), Some(_)) => Some(team),
            _ => None,
        };
        let tags = auth.tags.iter().flat_map(move |(k, v)| {
            self.tag
                .get(k)
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
                .filter(move |e| e.value.tag.as_ref().is_some_and(|t| t.value == *v))
        });
        self.everyone
            .iter()
            .chain(by(&self.api_key, Some(auth.entry.id.as_str())))
            .chain(by(&self.member, key.user_id.as_deref()))
            .chain(by(&self.team, key.team_id.as_deref()))
            .chain(by(&self.team_member, team_member))
            .chain(tags)
    }
}

#[derive(Default)]
pub(crate) struct LiveBudgetIndex {
    cached: ArcSwapOption<BudgetIndex>,
}

impl LiveBudgetIndex {
    fn for_table(&self, table: &ResourceTable<Budget>) -> Arc<BudgetIndex> {
        if let Some(index) = self.cached.load_full() {
            if index.generation == table.generation() {
                return index;
            }
        }
        let index = Arc::new(BudgetIndex::build(table));
        self.cached.store(Some(Arc::clone(&index)));
        index
    }
}

/// The answer for one key or one provider key.
#[derive(Debug)]
pub(crate) enum Verdict {
    Allow,
    Exceeded(Box<BudgetReason>),
    /// Strict mode with usage delivery failing past the grace period, and a
    /// budget applies.
    Unverified,
}

impl Verdict {
    fn into_result(self) -> Result<(), ProxyError> {
        match self {
            Verdict::Allow => Ok(()),
            Verdict::Exceeded(reason) => Err(ProxyError::BudgetExceeded(reason)),
            Verdict::Unverified => Err(ProxyError::BudgetUnverified),
        }
    }
}

/// A known exhausted budget takes precedence over unverified spend.
pub(crate) fn prefer_exhausted(
    first: Result<(), ProxyError>,
    check_next: impl FnOnce() -> Result<(), ProxyError>,
) -> Result<(), ProxyError> {
    match first {
        Ok(()) => check_next(),
        Err(ProxyError::BudgetUnverified) => match check_next() {
            Err(error @ ProxyError::BudgetExceeded(_)) => Err(error),
            _ => Err(ProxyError::BudgetUnverified),
        },
        Err(error) => Err(error),
    }
}

/// The budget state at a request or attempt admission point.
pub(crate) struct BudgetGate {
    index: Arc<BudgetIndex>,
    now: DateTime<Utc>,
    tz: Tz,
    managed: bool,
    /// Strict mode is in force: delivery has been failing for at least the
    /// policy's grace period.
    unverified: bool,
    credential_surface: crate::dispatch::CredentialSurface,
}

/// The gate for a request served from `snapshot`.
pub(crate) fn gate(state: &crate::ProxyState, snapshot: &AisixSnapshot) -> BudgetGate {
    gate_with_index(state, snapshot, state.budgets.for_table(&snapshot.budgets))
}

/// Reload budget state at attempt admission. Resource identities and tag
/// values still come from the request's pinned configuration.
pub(crate) fn current_resource_gate(state: &crate::ProxyState) -> Option<BudgetGate> {
    let snapshot = state.snapshot.load();
    if snapshot.budgets.is_empty() {
        return None;
    }
    let index = state.budgets.for_table(&snapshot.budgets);
    if index.model_tags.is_empty()
        && index.provider_key_tags.is_empty()
        && index.conditional_attempts.is_empty()
    {
        return None;
    }
    Some(gate_with_index(state, &snapshot, index))
}

fn gate_with_index(
    state: &crate::ProxyState,
    snapshot: &AisixSnapshot,
    index: Arc<BudgetIndex>,
) -> BudgetGate {
    let policies = snapshot.budget_policy.entries();
    BudgetGate {
        index,
        now: Utc::now(),
        tz: policy_timezone(&policies),
        managed: state.managed,
        credential_surface: Default::default(),
        unverified: strict_grace(&policies)
            .is_some_and(|grace| state.metrics.usage_delivery().unhealthy_for() >= grace),
    }
}

/// Calendar timezone for budget period boundaries. Absent means UTC. Multiple
/// rows can only be a stale key; select deterministically by lowest entry id.
fn policy_timezone(policies: &[Arc<ResourceEntry<BudgetPolicy>>]) -> Tz {
    policies
        .iter()
        .filter(|e| e.value.timezone.is_some())
        .min_by(|a, b| a.id.cmp(&b.id))
        .and_then(|e| {
            e.value
                .timezone
                .as_deref()
                .and_then(|tz| parse_budget_timezone(tz).ok())
        })
        .unwrap_or(Tz::UTC)
}

/// The grace period when the environment's policy is `closed`. Two rows can
/// only be a stale key; the stricter reading wins rather than whichever
/// sorts first.
fn strict_grace(policies: &[Arc<ResourceEntry<BudgetPolicy>>]) -> Option<Duration> {
    policies
        .iter()
        .filter(|e| e.value.fail_mode == BudgetFailMode::Closed)
        .map(|e| Duration::from_secs(e.value.closed_grace_seconds))
        .min()
}

impl BudgetGate {
    pub(crate) fn with_credential_surface(
        mut self,
        surface: crate::dispatch::CredentialSurface,
    ) -> Self {
        self.credential_surface = surface;
        self
    }

    /// The key-level budgets for `auth`. When several are exhausted, the
    /// most specific scope is reported, and within it the latest reset.
    pub(crate) fn key_verdict(&self, auth: &AuthenticatedKey) -> Verdict {
        let user_id = auth.entry.value.user_id.as_deref();
        let mut applies = false;
        let mut denied: Option<(u8, BudgetScope, &Entry, ActiveMark<'_>)> = None;
        for entry in self.index.applicable(auth) {
            applies = true;
            let budget = &entry.value;
            let Some(reason) = self.in_force_reason(budget, user_id) else {
                continue;
            };
            let rank = scope_rank(budget.scope);
            // Higher rank wins; on a tie the scope that sorts first by name,
            // as the control plane breaks it; within one scope the latest reset.
            let better = denied.as_ref().is_none_or(|(r, scope, _, mark)| {
                rank.cmp(r)
                    .then_with(|| scope.as_str().cmp(budget.scope.as_str()))
                    .then_with(|| reason.resets_at.cmp(&mark.resets_at))
                    .is_gt()
            });
            if better {
                denied = Some((rank, budget.scope, entry, reason));
            }
        }
        match denied {
            Some((_, _, entry, reason)) => {
                Verdict::Exceeded(Box::new(self.reason(&entry.value, reason)))
            }
            None => match self.conditional_verdict(
                &self.index.conditional_callers,
                &ConditionInput {
                    api_key: Some(&auth.entry.id),
                    team: auth.entry.value.team_id.as_deref(),
                    member: user_id,
                    tags: Some(&auth.tags),
                    ..Default::default()
                },
            ) {
                Verdict::Allow if applies && self.unverified => Verdict::Unverified,
                verdict => verdict,
            },
        }
    }

    /// The `provider_key` budgets of the upstream credential `provider_key_id`.
    pub(crate) fn provider_key_verdict(&self, provider_key_id: &str) -> Verdict {
        let Some(budgets) = self.index.provider_key.get(provider_key_id) else {
            return Verdict::Allow;
        };
        let mut denied = None;
        for entry in budgets {
            if let Some(mark) = self.in_force_reason(&entry.value, None) {
                keep_latest(&mut denied, entry, mark);
            }
        }
        self.verdict(denied, true)
    }

    /// Check the caller-addressed model before dispatching. An intermediate
    /// routing group uses the same check when it becomes a candidate.
    pub(crate) fn check_entry_model(
        &self,
        tags: &Tags,
        checked_model_tags: &[Option<&Tags>],
    ) -> Result<(), ProxyError> {
        self.resource_verdict(&self.index.model_tags, tags, checked_model_tags)
            .into_result()
    }

    /// Check a concrete candidate's model and credential before ordering the
    /// attempts. Conditional model tags see the addressed row (including a
    /// wildcard row), a semantic route's selected group, and this target.
    /// Direct and embedding entries are their own target. An ensemble
    /// checks its panel and judge separately against their shared entry.
    pub(crate) fn check_model(
        &self,
        snapshot: &AisixSnapshot,
        model: &aisix_core::Model,
        checked_model_tags: &[Option<&Tags>],
        client: Option<&crate::client_ip::ClientContext>,
    ) -> Result<(), ProxyError> {
        let key = self
            .checks_selected_provider_key()
            .then(|| {
                crate::dispatch::selected_provider_key(
                    snapshot,
                    model,
                    client,
                    self.credential_surface,
                )
            })
            .flatten();
        let scoped = self.check_scoped_model(model, checked_model_tags, key.as_deref());
        self.check_conditional_attempt(scoped, || {
            let caller = client.map(|client| &client.caller);
            ConditionInput {
                api_key: caller.map(|caller| caller.api_key_id.as_str()),
                team: caller.and_then(|caller| caller.team_id.as_deref()),
                member: caller.and_then(|caller| caller.user_id.as_deref()),
                tags: caller.map(|caller| caller.tags.as_ref()),
                routing_parent_model_tags: checked_model_tags.first().copied().flatten(),
                routing_group_model_tags: checked_model_tags.get(1).copied().flatten(),
                model_tags: Some(&model.tags),
                provider_key_id: key.as_ref().map(|key| key.id.as_str()),
                provider_key_tags: key.as_ref().map(|key| &key.value.tags),
                ..Default::default()
            }
        })
    }

    pub(crate) fn check_scoped_model(
        &self,
        model: &aisix_core::Model,
        checked_model_tags: &[Option<&Tags>],
        selected_key: Option<&ResourceEntry<ProviderKey>>,
    ) -> Result<(), ProxyError> {
        let mut result = self.check_entry_model(&model.tags, checked_model_tags);
        if let Some(id) = model.provider_key_id.as_deref() {
            result = prefer_exhausted(result, || self.check_provider_key(id));
        }
        if let Some(key) = selected_key {
            result = prefer_exhausted(result, || self.check_provider_key_tags(&key.value.tags));
        }
        result
    }

    fn check_provider_key_tags(&self, tags: &Tags) -> Result<(), ProxyError> {
        self.resource_verdict(&self.index.provider_key_tags, tags, &[])
            .into_result()
    }

    pub(crate) fn checks_selected_provider_key(&self) -> bool {
        !self.index.provider_key_tags.is_empty() || !self.index.conditional_attempts.is_empty()
    }

    /// Recheck the live budget against the request's pinned target properties.
    /// Direct routes check their single-scope model tag budget at entry.
    pub(crate) fn check_attempt(
        &self,
        auth: &AuthenticatedKey,
        entry_tags: Option<&Tags>,
        group_tags: Option<&Tags>,
        target_tags: Option<&Tags>,
        provider_key: Option<&ResourceEntry<ProviderKey>>,
        check_target_tag_budget: bool,
    ) -> Result<(), ProxyError> {
        let mut scoped =
            group_tags.map_or(Ok(()), |group| self.check_entry_model(group, &[entry_tags]));
        if let Some(target) = target_tags.filter(|_| check_target_tag_budget) {
            scoped = prefer_exhausted(scoped, || {
                self.check_entry_model(target, &[entry_tags, group_tags])
            });
        }
        if let Some(key) = provider_key {
            scoped = prefer_exhausted(scoped, || self.check_provider_key_tags(&key.value.tags));
        }
        self.check_conditional_attempt(scoped, || ConditionInput {
            api_key: Some(&auth.entry.id),
            team: auth.entry.value.team_id.as_deref(),
            member: auth.entry.value.user_id.as_deref(),
            tags: Some(&auth.tags),
            routing_parent_model_tags: entry_tags,
            routing_group_model_tags: group_tags,
            model_tags: target_tags,
            provider_key_id: provider_key.map(|key| key.id.as_str()),
            provider_key_tags: provider_key.map(|key| &key.value.tags),
            ..Default::default()
        })
    }

    fn check_conditional_attempt<'a>(
        &self,
        scoped: Result<(), ProxyError>,
        input: impl FnOnce() -> ConditionInput<'a>,
    ) -> Result<(), ProxyError> {
        if self.index.conditional_attempts.is_empty() {
            return scoped;
        }
        prefer_exhausted(scoped, || {
            self.conditional_verdict(&self.index.conditional_attempts, &input())
                .into_result()
        })
    }

    fn verdict(&self, denied: Option<(&Entry, ActiveMark<'_>)>, applies: bool) -> Verdict {
        match denied {
            Some((entry, mark)) => Verdict::Exceeded(Box::new(self.reason(&entry.value, mark))),
            None if applies && self.unverified => Verdict::Unverified,
            None => Verdict::Allow,
        }
    }

    fn conditional_verdict(&self, entries: &[Entry], input: &ConditionInput<'_>) -> Verdict {
        let mut applies = false;
        let mut denied = None;
        for entry in entries {
            let budget = &entry.value;
            let Some(conditional) = &budget.conditional else {
                continue;
            };
            if !conditional.matches(input) {
                continue;
            }
            applies = true;
            if let Some(mark) = self.active_mark(budget, conditional.exhausted.as_ref()) {
                keep_latest(&mut denied, entry, mark);
            }
        }
        self.verdict(denied, applies)
    }

    fn resource_verdict(
        &self,
        by_tags: &ResourceTagIndex,
        tags: &Tags,
        already_checked: &[Option<&Tags>],
    ) -> Verdict {
        let mut applies = false;
        let mut denied = None;
        for (key, value) in tags {
            if already_checked
                .iter()
                .flatten()
                .any(|checked| checked.get(key) == Some(value))
            {
                continue;
            }
            let Some(budgets) = by_tags.get(key).and_then(|values| values.get(value)) else {
                continue;
            };
            applies = true;
            for entry in budgets {
                let budget = &entry.value;
                let Some(tag) = &budget.resource_tag else {
                    continue;
                };
                if let Some(mark) = self.active_mark(budget, tag.exhausted.as_ref()) {
                    keep_latest(&mut denied, entry, mark);
                }
            }
        }
        self.verdict(denied, applies)
    }

    /// [`Self::provider_key_verdict`] as an error.
    pub(crate) fn check_provider_key(&self, provider_key_id: &str) -> Result<(), ProxyError> {
        self.provider_key_verdict(provider_key_id).into_result()
    }

    /// The exhausted mark that blocks `budget` now, if any. `user_id` selects
    /// the member's own mark on a `team_member` budget.
    fn in_force_reason<'a>(
        &self,
        budget: &'a Budget,
        user_id: Option<&str>,
    ) -> Option<ActiveMark<'a>> {
        let (exhausted, exhausted_members) = match &budget.quarterly {
            Some(state) => (&state.exhausted, &state.exhausted_members),
            None => (&budget.exhausted, &budget.exhausted_members),
        };
        if let Some(mark) = self.active_mark(budget, exhausted.as_ref()) {
            return Some(mark);
        }
        if budget.scope != BudgetScope::TeamMember {
            return None;
        }
        let mark = exhausted_members.get(user_id?)?;
        let resets_at =
            self.active_until(budget, Some(&mark.period_start), mark.period_end.as_deref())?;
        Some(ActiveMark {
            reason: &mark.reason,
            resets_at,
        })
    }

    fn active_mark<'a>(
        &self,
        budget: &Budget,
        mark: Option<&'a BudgetExhausted>,
    ) -> Option<ActiveMark<'a>> {
        let mark = mark?;
        let resets_at = self.active_until(
            budget,
            mark.period_start.as_deref(),
            mark.period_end.as_deref(),
        )?;
        Some(ActiveMark {
            reason: &mark.reason,
            resets_at,
        })
    }

    fn active_until(
        &self,
        budget: &Budget,
        start: Option<&str>,
        end: Option<&str>,
    ) -> Option<DateTime<Tz>> {
        let period = budget.effective_period();
        let window = budget.window();
        let Some(start) = start else {
            return end.is_none().then(|| match window {
                Some(window) => (self.now + window).with_timezone(&self.tz),
                None => budget_next_period_start(self.now, period, self.tz),
            });
        };
        let start = DateTime::parse_from_rfc3339(start).ok()?;
        let end = match end {
            Some(end) => Some(DateTime::parse_from_rfc3339(end).ok()?),
            None => window.map(|window| start + window),
        };
        if let Some(end) = end {
            return (start <= self.now && self.now < end).then(|| end.with_timezone(&self.tz));
        }
        // Before managed budgets carried both boundaries the control plane
        // counted in UTC. Quarterly marks have always used the policy timezone.
        let calendar = if self.managed && period != BudgetPeriod::Quarter {
            Tz::UTC
        } else {
            self.tz
        };
        (start == budget_period_start(self.now, period, calendar))
            .then(|| budget_next_period_start(self.now, period, calendar).with_timezone(&self.tz))
    }

    fn reason(&self, budget: &Budget, mark: ActiveMark<'_>) -> BudgetReason {
        let ActiveMark {
            reason: doc,
            resets_at,
        } = mark;
        let period_resets_at = resets_at.to_rfc3339_opts(SecondsFormat::AutoSi, self.tz == Tz::UTC);
        // Amounts are restated in the two-decimal string form the response
        // has always carried.
        let amount = |v: &Option<String>| {
            v.as_deref()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .map(|n| format!("{n:.2}"))
        };
        let (scope, scope_ref) = if budget.conditional.is_some() {
            ("conditional".to_owned(), doc.scope_ref.clone())
        } else if let Some(tag) = &budget.resource_tag {
            (tag.kind.scope().to_owned(), doc.scope_ref.clone())
        } else {
            (
                doc.scope
                    .clone()
                    .unwrap_or_else(|| budget.scope.as_str().to_owned()),
                doc.scope_ref.clone().or_else(|| budget.scope_ref.clone()),
            )
        };
        BudgetReason {
            message: match &doc.message_prefix {
                Some(prefix) => format!(
                    "{prefix} Resets {} {}.",
                    // Only a calendar period always ends on a whole minute.
                    resets_at.format(if budget.window().is_some() {
                        "%Y-%m-%d %H:%M:%S"
                    } else {
                        "%Y-%m-%d %H:%M"
                    }),
                    self.tz
                ),
                None => doc
                    .message
                    .clone()
                    .filter(|m| !m.is_empty())
                    .unwrap_or_else(|| format!("{} budget exceeded", scope.replace('_', " "))),
            },
            scope_ref,
            scope: Some(scope),
            limit: amount(&doc.limit),
            spent: amount(&doc.spent),
            remaining: amount(&doc.remaining),
            period: Some(budget.effective_period().as_str().to_string()),
            period_hours: budget.period_hours,
            period_resets_at: Some(period_resets_at),
            retry_after_seconds: Some(
                (resets_at.with_timezone(&Utc) - self.now)
                    .num_seconds()
                    .max(0) as u64,
            ),
        }
    }
}

/// The control plane's precedence among scopes when several deny at once:
/// most specific first.
fn scope_rank(scope: BudgetScope) -> u8 {
    match scope {
        BudgetScope::ApiKey => 7,
        BudgetScope::Member | BudgetScope::TeamMember => 6,
        BudgetScope::Team => 5,
        BudgetScope::Tag => 4,
        BudgetScope::ProviderKey => 3,
        BudgetScope::Environment => 2,
        BudgetScope::Org => 1,
    }
}

/// The key-level budget decision for one request: refreshes the
/// `aisix_budget_*` gauges for the key and rejects the request when a budget
/// that applies to the key is exhausted (or cannot be verified).
pub(crate) fn enforce_key(
    state: &crate::ProxyState,
    snapshot: &AisixSnapshot,
    auth: &AuthenticatedKey,
) -> Result<(), ProxyError> {
    let verdict = gate(state, snapshot).key_verdict(auth);
    let labels = crate::quota::budget_labels(auth);
    match &verdict {
        Verdict::Exceeded(reason) => state.metrics.set_budget_gauges(labels, reason.gauges()),
        Verdict::Allow | Verdict::Unverified => state.metrics.clear_budget_gauges(labels),
    }
    verdict.into_result()
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn at(y: i32, m: u32, d: u32, h: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(y, m, d, h, 30, 0).unwrap()
    }

    fn insert_policy(snap: &AisixSnapshot, id: &str, tz: Option<&str>) {
        let mut doc = serde_json::json!({"fail_mode": "sticky", "closed_grace_seconds": 300});
        if let Some(tz) = tz {
            doc["timezone"] = serde_json::json!(tz);
        }
        let policy: BudgetPolicy = serde_json::from_value(doc).unwrap();
        snap.budget_policy.insert(ResourceEntry::new(id, policy, 1));
    }

    #[test]
    fn periods_follow_the_utc_calendar() {
        // Thursday 2026-10-29.
        let now = at(2026, 10, 29, 13);
        assert_eq!(
            budget_period_start(now, BudgetPeriod::Day, Tz::UTC).with_timezone(&Utc),
            at(2026, 10, 29, 0) - chrono::Duration::minutes(30)
        );
        assert_eq!(
            budget_period_start(now, BudgetPeriod::Week, Tz::UTC).to_rfc3339(),
            "2026-10-26T00:00:00+00:00"
        );
        assert_eq!(
            budget_period_start(now, BudgetPeriod::Month, Tz::UTC).to_rfc3339(),
            "2026-10-01T00:00:00+00:00"
        );
        // A Monday is its own week's start.
        assert_eq!(
            budget_period_start(at(2026, 10, 26, 0), BudgetPeriod::Week, Tz::UTC).to_rfc3339(),
            "2026-10-26T00:00:00+00:00"
        );
        assert_eq!(
            budget_next_period_start(at(2026, 12, 31, 23), BudgetPeriod::Month, Tz::UTC)
                .to_rfc3339(),
            "2027-01-01T00:00:00+00:00"
        );
    }

    fn snapshot_with(budgets: &[(&str, serde_json::Value)]) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        for (id, doc) in budgets {
            let budget: Budget = serde_json::from_value(doc.clone()).unwrap();
            snap.budgets.insert(ResourceEntry::new(*id, budget, 1));
        }
        snap.teams.insert(ResourceEntry::new(
            "team-1",
            serde_json::from_value(
                serde_json::json!({"name": "T", "tags": {"dept": "team-dept", "cc": "team-cc"}}),
            )
            .unwrap(),
            1,
        ));
        snap.users.insert(ResourceEntry::new(
            "user-1",
            serde_json::from_value(
                serde_json::json!({"name": "U", "tags": {"dept": "user-dept", "region": "eu"}}),
            )
            .unwrap(),
            1,
        ));
        snap
    }

    fn key(snap: &AisixSnapshot, id: &str, doc: serde_json::Value) -> AuthenticatedKey {
        let mut doc = doc;
        doc["key_hash"] = serde_json::json!("h");
        let entry = Arc::new(ResourceEntry::new(
            id,
            serde_json::from_value(doc).unwrap(),
            1,
        ));
        AuthenticatedKey::new(snap, entry, None, false)
    }

    fn gate_at(snap: &AisixSnapshot, now: DateTime<Utc>, unverified: bool) -> BudgetGate {
        BudgetGate {
            index: Arc::new(BudgetIndex::build(&snap.budgets)),
            now,
            tz: policy_timezone(&snap.budget_policy.entries()),
            managed: false,
            credential_surface: Default::default(),
            unverified,
        }
    }

    fn exhausted(
        scope: &str,
        target: serde_json::Value,
        period_start: Option<&str>,
    ) -> serde_json::Value {
        let mut exhausted =
            serde_json::json!({"reason": {"message": format!("{scope} out"), "scope": scope}});
        if let Some(start) = period_start {
            exhausted["period_start"] = serde_json::json!(start);
        }
        let mut doc =
            serde_json::json!({"scope": scope, "period": "month", "exhausted": exhausted});
        doc.as_object_mut()
            .unwrap()
            .extend(target.as_object().unwrap().clone());
        doc
    }

    fn denied_scope(v: Verdict) -> Option<String> {
        match v {
            Verdict::Exceeded(r) => r.scope,
            _ => None,
        }
    }

    #[test]
    fn the_most_specific_exhausted_budget_is_reported() {
        let snap = snapshot_with(&[
            (
                "b-org",
                exhausted("org", serde_json::json!({"scope_ref": "o"}), None),
            ),
            (
                "b-team",
                exhausted("team", serde_json::json!({"scope_ref": "team-1"}), None),
            ),
            (
                "b-member",
                exhausted("member", serde_json::json!({"scope_ref": "user-1"}), None),
            ),
            (
                "b-tm",
                exhausted(
                    "team_member",
                    serde_json::json!({"scope_ref": "team-1"}),
                    None,
                ),
            ),
        ]);
        let now = at(2026, 10, 29, 13);
        let k = key(
            &snap,
            "k-1",
            serde_json::json!({"team_id": "team-1", "user_id": "user-1"}),
        );
        // member and team_member share a rank; the control plane keeps the
        // one whose scope sorts first.
        assert_eq!(
            denied_scope(gate_at(&snap, now, false).key_verdict(&k)).as_deref(),
            Some("member")
        );
        // A key of no team and no member meets only the org budget.
        let lone = key(&snap, "k-2", serde_json::json!({}));
        assert_eq!(
            denied_scope(gate_at(&snap, now, false).key_verdict(&lone)).as_deref(),
            Some("org")
        );
    }

    #[test]
    fn an_exhausted_mark_lifts_at_the_period_boundary() {
        let snap = snapshot_with(&[(
            "b-1",
            exhausted(
                "api_key",
                serde_json::json!({"scope_ref": "k-1"}),
                Some("2026-10-01T00:00:00Z"),
            ),
        )]);
        let k = key(&snap, "k-1", serde_json::json!({}));
        assert!(matches!(
            gate_at(&snap, at(2026, 10, 31, 23), false).key_verdict(&k),
            Verdict::Exceeded(_)
        ));
        assert!(matches!(
            gate_at(&snap, at(2026, 11, 1, 0), false).key_verdict(&k),
            Verdict::Allow
        ));
        // An unparsable start never matches.
        let snap = snapshot_with(&[(
            "b-1",
            exhausted(
                "api_key",
                serde_json::json!({"scope_ref": "k-1"}),
                Some("October"),
            ),
        )]);
        assert!(matches!(
            gate_at(&snap, at(2026, 10, 2, 0), false).key_verdict(&k),
            Verdict::Allow
        ));
    }

    #[test]
    fn quarterly_positive_limits_lift_at_local_midnight_and_zero_stays_exhausted() {
        let snap = snapshot_with(&[
            (
                "projected",
                serde_json::json!({
                    "scope": "api_key", "scope_ref": "k-projected", "period": "month",
                    "exhausted": {"reason": {"message": "compatibility block"}},
                    "quarterly": {"exhausted": {
                        "period_start": "2026-10-01T00:00:00+08:00",
                        "period_end": "2027-01-01T00:00:00+08:00",
                        "reason": {"limit": "10", "spent": "10"}
                    }}
                }),
            ),
            (
                "native",
                serde_json::json!({
                    "scope": "api_key", "scope_ref": "k-native", "period": "quarter",
                    "exhausted": {
                        "period_start": "2026-10-01T00:00:00+08:00",
                        "reason": {"limit": "10", "spent": "10"}
                    }
                }),
            ),
            (
                "zero",
                serde_json::json!({
                    "scope": "api_key", "scope_ref": "k-zero", "period": "month",
                    "quarterly": {"exhausted": {"reason": {"limit": "0"}}}
                }),
            ),
            (
                "tag-zero",
                serde_json::json!({
                    "scope": "org", "scope_ref": "org-1", "period": "month", "quarterly": {},
                    "resource_tag": {
                        "kind": "model", "key": "pool", "value": "zero",
                        "exhausted": {"reason": {"limit": "0"}}
                    }
                }),
            ),
        ]);
        insert_policy(&snap, "env-1", Some("Asia/Singapore"));
        let boundary = Utc.with_ymd_and_hms(2026, 12, 31, 16, 0, 0).unwrap();
        let mut before = gate_at(&snap, boundary - chrono::Duration::seconds(1), false);
        before.managed = true;
        let mut at_boundary = gate_at(&snap, boundary, false);
        at_boundary.managed = true;
        for id in ["k-projected", "k-native", "k-zero"] {
            let key = key(&snap, id, serde_json::json!({}));
            let Verdict::Exceeded(reason) = before.key_verdict(&key) else {
                panic!("{id} should be exhausted until the next quarter");
            };
            assert_eq!(reason.period.as_deref(), Some("quarter"));
            assert_eq!(
                reason.period_resets_at.as_deref(),
                Some("2027-01-01T00:00:00+08:00")
            );
            assert_eq!(reason.retry_after_seconds, Some(1));
            if id == "k-zero" {
                let Verdict::Exceeded(reason) = at_boundary.key_verdict(&key) else {
                    panic!("zero limit remains exhausted in the new quarter");
                };
                assert_eq!(
                    reason.period_resets_at.as_deref(),
                    Some("2027-04-01T00:00:00+08:00")
                );
            } else {
                assert!(matches!(at_boundary.key_verdict(&key), Verdict::Allow));
            }
        }
        let tags = [("pool".to_owned(), "zero".to_owned())]
            .into_iter()
            .collect();
        let Err(ProxyError::BudgetExceeded(reason)) = at_boundary.check_entry_model(&tags, &[])
        else {
            panic!("zero limit on the model tag remains exhausted in the new quarter");
        };
        assert_eq!(
            reason.period_resets_at.as_deref(),
            Some("2027-04-01T00:00:00+08:00")
        );
    }

    #[test]
    fn an_hour_window_is_printed_in_the_policy_timezone_and_a_zero_limit_never_lifts() {
        let snap = snapshot_with(&[
            (
                "window",
                serde_json::json!({
                    "scope": "api_key", "scope_ref": "k-window", "period": "day", "period_hours": 5,
                    "exhausted": {
                        "period_start": "2026-10-29T22:17:43Z",
                        "period_end": "2026-10-30T03:17:43Z",
                        "reason": {"message_prefix": "Out."}
                    }
                }),
            ),
            (
                "zero",
                serde_json::json!({
                    "scope": "api_key", "scope_ref": "k-zero", "period": "day", "period_hours": 5,
                    "exhausted": {"reason": {"limit": "0"}}
                }),
            ),
        ]);
        insert_policy(&snap, "env-1", Some("Asia/Shanghai"));
        let k = |id: &str| key(&snap, id, serde_json::json!({}));
        let exceeded = |now, id: &str| match gate_at(&snap, now, false).key_verdict(&k(id)) {
            Verdict::Exceeded(reason) => reason,
            other => panic!("{id} should be exhausted at {now}: {other:?}"),
        };

        // Across the UTC day boundary the window is still the same one.
        let r = exceeded(at(2026, 10, 30, 2), "k-window");
        assert_eq!(r.period.as_deref(), Some("hour"));
        assert_eq!(r.period_hours, Some(5));
        assert_eq!(
            r.period_resets_at.as_deref(),
            Some("2026-10-30T11:17:43+08:00")
        );
        assert_eq!(r.message, "Out. Resets 2026-10-30 11:17:43 Asia/Shanghai.");
        assert_eq!(r.retry_after_seconds, Some(47 * 60 + 43));

        for (now, resets_at) in [
            (at(2026, 10, 30, 2), "2026-10-30T15:30:00+08:00"),
            (at(2026, 10, 31, 2), "2026-10-31T15:30:00+08:00"),
        ] {
            let r = exceeded(now, "k-zero");
            assert_eq!(r.period_resets_at.as_deref(), Some(resets_at));
            assert_eq!(r.retry_after_seconds, Some(5 * 3600));
        }
    }

    /// The day budget has the lowest id and the hour budget the highest, so
    /// neither end of the id order picks the month.
    #[test]
    fn the_latest_reset_is_reported_among_one_scopes_exhausted_budgets() {
        let team = "ede910f0-3d66-47d2-937b-eb669190c5c0";
        let key_id = "83b11182-4f2c-4bc2-9759-9fe157c64c5d";
        let mark = serde_json::json!({"reason": {}});
        let targets = [
            serde_json::json!({"scope": "member", "scope_ref": "user-1", "exhausted": mark}),
            serde_json::json!({"scope": "provider_key", "scope_ref": "pk", "exhausted": mark}),
            serde_json::json!({"scope": "org", "scope_ref": "o", "conditional": {
                "conditions": [
                    {"dimension": "team", "operator": "==", "value": team},
                    {"dimension": "api_key", "operator": "==", "value": key_id}
                ],
                "exhausted": mark
            }}),
            serde_json::json!({"scope": "org", "scope_ref": "o", "resource_tag": {
                "kind": "model", "key": "pool", "value": "premium", "exhausted": mark
            }}),
        ];
        let mut docs = Vec::new();
        for (i, target) in targets.iter().enumerate() {
            for (id, period, hours) in [
                ("a", "day", None),
                ("b", "month", None),
                ("c", "day", Some(5)),
            ] {
                let mut doc = target.clone();
                doc["period"] = serde_json::json!(period);
                if let Some(hours) = hours {
                    doc["period_hours"] = serde_json::json!(hours);
                }
                docs.push((format!("{id}-{i}"), doc));
            }
        }
        let docs: Vec<_> = docs
            .iter()
            .map(|(id, doc)| (id.as_str(), doc.clone()))
            .collect();
        let snap = snapshot_with(&docs);
        let gate = gate_at(&snap, at(2026, 10, 29, 13), false);
        let tags = [("pool".to_owned(), "premium".to_owned())]
            .into_iter()
            .collect();
        let Err(ProxyError::BudgetExceeded(tagged)) = gate.check_entry_model(&tags, &[]) else {
            panic!("the model tag budgets are exhausted");
        };
        let member = key(&snap, "k-1", serde_json::json!({"user_id": "user-1"}));
        let conditional = key(&snap, key_id, serde_json::json!({"team_id": team}));
        let mut reasons = vec![("model_tag", tagged)];
        for (scope, verdict) in [
            ("member", gate.key_verdict(&member)),
            ("provider_key", gate.provider_key_verdict("pk")),
            ("conditional", gate.key_verdict(&conditional)),
        ] {
            let Verdict::Exceeded(reason) = verdict else {
                panic!("the {scope} budgets are exhausted");
            };
            reasons.push((scope, reason));
        }
        for (scope, reason) in reasons {
            assert_eq!(reason.scope.as_deref(), Some(scope));
            assert_eq!(reason.period.as_deref(), Some("month"), "{scope}");
            assert_eq!(
                reason.period_resets_at.as_deref(),
                Some("2026-11-01T00:00:00Z"),
                "{scope}"
            );
        }
    }

    #[test]
    fn team_member_blocks_per_member() {
        let doc = serde_json::json!({
            "scope": "team_member", "scope_ref": "team-1", "period": "day",
            "exhausted_members": {"user-1": {"period_start": "2026-10-29T00:00:00Z", "reason": {"message": "you"}}}
        });
        let snap = snapshot_with(&[("b-1", doc)]);
        let now = at(2026, 10, 29, 13);
        let blocked = key(
            &snap,
            "k-1",
            serde_json::json!({"team_id": "team-1", "user_id": "user-1"}),
        );
        let other = key(
            &snap,
            "k-2",
            serde_json::json!({"team_id": "team-1", "user_id": "user-2"}),
        );
        let no_member = key(&snap, "k-3", serde_json::json!({"team_id": "team-1"}));
        let gate = gate_at(&snap, now, false);
        assert!(matches!(gate.key_verdict(&blocked), Verdict::Exceeded(_)));
        assert!(matches!(gate.key_verdict(&other), Verdict::Allow));
        assert!(matches!(gate.key_verdict(&no_member), Verdict::Allow));
        // Strict mode: the budget applies to a member of the team only.
        let strict = gate_at(&snap, now, true);
        assert!(matches!(strict.key_verdict(&other), Verdict::Unverified));
        assert!(matches!(strict.key_verdict(&no_member), Verdict::Allow));
    }

    #[test]
    fn a_tag_budget_matches_the_effective_tag_value() {
        let snap = snapshot_with(&[
            (
                "b-team",
                exhausted(
                    "tag",
                    serde_json::json!({"tag": {"key": "dept", "value": "team-dept"}}),
                    None,
                ),
            ),
            (
                "b-user",
                exhausted(
                    "tag",
                    serde_json::json!({"tag": {"key": "dept", "value": "user-dept"}}),
                    None,
                ),
            ),
        ]);
        let now = at(2026, 10, 29, 13);
        let gate = gate_at(&snap, now, false);
        // The team's value beats the member's; the member's budget does not apply.
        let k = key(
            &snap,
            "k-1",
            serde_json::json!({"team_id": "team-1", "user_id": "user-1"}),
        );
        let Verdict::Exceeded(r) = gate.key_verdict(&k) else {
            panic!("team value applies")
        };
        assert_eq!(r.message, "tag out");
        // The key's own value beats both.
        let own = key(
            &snap,
            "k-2",
            serde_json::json!({"team_id": "team-1", "user_id": "user-1", "tags": {"dept": "mine"}}),
        );
        assert!(matches!(gate.key_verdict(&own), Verdict::Allow));
        // With no team, the member's value applies.
        let member_only = key(&snap, "k-3", serde_json::json!({"user_id": "user-1"}));
        assert!(matches!(
            gate.key_verdict(&member_only),
            Verdict::Exceeded(_)
        ));
    }

    #[test]
    fn the_reason_is_restated_with_the_gateways_own_reset() {
        let mut doc = exhausted(
            "api_key",
            serde_json::json!({"scope_ref": "k-1"}),
            Some("2026-10-01T00:00:00Z"),
        );
        doc["exhausted"]["reason"] = serde_json::json!({
            "message": "api key budget 'x' exceeded", "scope": "api_key", "scope_ref": "k-1",
            "limit": "10", "spent": "10.5", "remaining": "-0.5", "period": "month",
            "period_resets_at": "1999-01-01T00:00:00Z", "retry_after_seconds": 5
        });
        let snap = snapshot_with(&[("b-1", doc)]);
        let now = Utc.with_ymd_and_hms(2026, 10, 31, 23, 0, 0).unwrap();
        let k = key(&snap, "k-1", serde_json::json!({}));
        let Verdict::Exceeded(r) = gate_at(&snap, now, false).key_verdict(&k) else {
            panic!()
        };
        assert_eq!(r.limit.as_deref(), Some("10.00"));
        assert_eq!(r.spent.as_deref(), Some("10.50"));
        assert_eq!(r.period_resets_at.as_deref(), Some("2026-11-01T00:00:00Z"));
        assert_eq!(r.retry_after_seconds, Some(3600));
        assert_eq!(r.gauges().remaining, Some(-0.5));
    }

    /// A control plane writing the pre-1965 spelling beside the current one
    /// (for older gateways), or only the old one (an older control plane),
    /// still refuses: the old keys are unknown here and never read.
    #[test]
    fn the_old_amount_keys_are_not_read() {
        let old =
            serde_json::json!({"limit_usd": "9", "spent_usd": "9.5", "remaining_usd": "-0.5"});
        let mut both = old.clone();
        both.as_object_mut().unwrap().extend(
            serde_json::json!({"limit": "10", "spent": "10.5", "remaining": "-0.5"})
                .as_object()
                .unwrap()
                .clone(),
        );
        for (reason, limit, spent) in [(both, Some("10.00"), Some("10.50")), (old, None, None)] {
            let mut doc = exhausted("api_key", serde_json::json!({"scope_ref": "k-1"}), None);
            doc["exhausted"]["reason"] = reason;
            let snap = snapshot_with(&[("b-1", doc)]);
            let k = key(&snap, "k-1", serde_json::json!({}));
            let Verdict::Exceeded(r) = gate_at(&snap, Utc::now(), false).key_verdict(&k) else {
                panic!("an exhausted budget refuses whatever its amounts")
            };
            assert_eq!(r.limit.as_deref(), limit);
            assert_eq!(r.spent.as_deref(), spent);
        }
    }

    #[test]
    fn provider_key_budgets_are_judged_per_credential() {
        let snap = snapshot_with(&[
            (
                "b-1",
                exhausted(
                    "provider_key",
                    serde_json::json!({"scope_ref": "pk-out"}),
                    None,
                ),
            ),
            (
                "b-2",
                serde_json::json!({"scope": "provider_key", "scope_ref": "pk-ok", "period": "day"}),
            ),
        ]);
        let now = at(2026, 10, 29, 13);
        let gate = gate_at(&snap, now, false);
        assert!(matches!(
            gate.provider_key_verdict("pk-out"),
            Verdict::Exceeded(_)
        ));
        assert!(matches!(gate.provider_key_verdict("pk-ok"), Verdict::Allow));
        assert!(matches!(
            gate.provider_key_verdict("pk-none"),
            Verdict::Allow
        ));
        // A provider_key budget never applies at key level.
        let k = key(&snap, "k-1", serde_json::json!({}));
        assert!(matches!(
            gate_at(&snap, now, true).key_verdict(&k),
            Verdict::Allow
        ));
        let strict = gate_at(&snap, now, true);
        assert!(matches!(
            strict.provider_key_verdict("pk-ok"),
            Verdict::Unverified
        ));
        assert!(matches!(
            strict.provider_key_verdict("pk-none"),
            Verdict::Allow
        ));
    }

    #[test]
    fn shanghai_timezone_enforces_lifts_and_formats_offset_reset() {
        let doc = serde_json::json!({
            "scope": "api_key",
            "scope_ref": "k-1",
            "period": "day",
            "exhausted": {
                "period_start": "2026-11-23T16:00:00Z",
                "reason": {"message": "daily cap", "scope": "api_key", "limit": "10", "spent": "10"}
            }
        });
        let snap = snapshot_with(&[("b-1", doc)]);
        insert_policy(&snap, "env-1", Some("Asia/Shanghai"));
        let k = key(&snap, "k-1", serde_json::json!({}));

        // 2026-11-24T15:59:00Z is 2026-11-24T23:59:00+08:00: still in the Nov 24 Shanghai day.
        let before = Utc.with_ymd_and_hms(2026, 11, 24, 15, 59, 0).unwrap();
        let Verdict::Exceeded(r) = gate_at(&snap, before, false).key_verdict(&k) else {
            panic!("expected block before Beijing midnight");
        };
        assert_eq!(
            r.period_resets_at.as_deref(),
            Some("2026-11-25T00:00:00+08:00")
        );
        assert_eq!(r.retry_after_seconds, Some(60));
        assert_eq!(r.gauges().reset_seconds, Some(60));

        // 2026-11-24T16:00:00Z is 2026-11-25T00:00:00+08:00: block automatically lifts.
        let after = Utc.with_ymd_and_hms(2026, 11, 24, 16, 0, 0).unwrap();
        assert!(matches!(
            gate_at(&snap, after, false).key_verdict(&k),
            Verdict::Allow
        ));

        // An offset-formatted RFC 3339 period_start representing the same instant also matches.
        let offset_doc = serde_json::json!({
            "scope": "api_key",
            "scope_ref": "k-1",
            "period": "day",
            "exhausted": {
                "period_start": "2026-11-24T00:00:00+08:00",
                "reason": {"message": "daily cap"}
            }
        });
        let snap_offset = snapshot_with(&[("b-1", offset_doc)]);
        insert_policy(&snap_offset, "env-1", Some("Asia/Shanghai"));
        assert!(matches!(
            gate_at(&snap_offset, before, false).key_verdict(&k),
            Verdict::Exceeded(_)
        ));

        // A UTC midnight period_start does NOT match under Asia/Shanghai -> allowed.
        let utc_doc = serde_json::json!({
            "scope": "api_key",
            "scope_ref": "k-1",
            "period": "day",
            "exhausted": {
                "period_start": "2026-11-24T00:00:00Z",
                "reason": {"message": "utc start"}
            }
        });
        let snap_utc_start = snapshot_with(&[("b-1", utc_doc)]);
        insert_policy(&snap_utc_start, "env-1", Some("Asia/Shanghai"));
        assert!(matches!(
            gate_at(&snap_utc_start, before, false).key_verdict(&k),
            Verdict::Allow
        ));
    }

    #[test]
    fn an_explicit_member_interval_blocks_from_start_to_end_even_under_a_different_policy() {
        let doc = serde_json::json!({
            "scope": "team_member", "scope_ref": "team-1", "period": "day",
            "exhausted_members": { "user-1": {
                "period_start": "2026-11-24T00:00:00+08:00",
                "period_end": "2026-11-25T00:00:00.500+08:00",
                "reason": {"message_prefix": "Member budget exhausted."}
            }}
        });
        let snap = snapshot_with(&[("b-1", doc)]);
        let k = key(
            &snap,
            "k-1",
            serde_json::json!({"team_id": "team-1", "user_id": "user-1"}),
        );
        let start = Utc.with_ymd_and_hms(2026, 11, 23, 16, 0, 0).unwrap();
        let end = Utc.with_ymd_and_hms(2026, 11, 24, 16, 0, 0).unwrap()
            + chrono::Duration::milliseconds(500);
        let second = chrono::Duration::seconds(1);
        for now in [start - second, end] {
            assert!(matches!(
                gate_at(&snap, now, false).key_verdict(&k),
                Verdict::Allow
            ));
        }
        for now in [start, end - second] {
            let Verdict::Exceeded(r) = gate_at(&snap, now, false).key_verdict(&k) else {
                panic!("the member exhausted this interval");
            };
            assert_eq!(
                r.period_resets_at.as_deref(),
                Some("2026-11-24T16:00:00.500Z")
            );
            assert_eq!(
                r.retry_after_seconds,
                Some((end - now).num_seconds() as u64)
            );
            assert_eq!(
                r.message,
                "Member budget exhausted. Resets 2026-11-24 16:00 UTC."
            );
        }
    }

    #[test]
    fn timezone_applies_to_team_member_provider_key_and_limit_zero_sentinel() {
        let tm_doc = serde_json::json!({
            "scope": "team_member",
            "scope_ref": "team-1",
            "period": "day",
            "exhausted_members": {
                "user-1": {
                    "period_start": "2026-11-23T16:00:00Z",
                    "reason": {"message": "member out"}
                }
            }
        });
        let pk_doc = serde_json::json!({
            "scope": "provider_key",
            "scope_ref": "pk-1",
            "period": "day",
            "exhausted": {
                "period_start": "2026-11-23T16:00:00Z",
                "reason": {"message": "pk out"}
            }
        });
        let sentinel_doc = serde_json::json!({
            "scope": "api_key",
            "scope_ref": "k-sentinel",
            "period": "day",
            "exhausted": {
                "reason": {"message_prefix": "Zero limit.", "message": "stale reset text"}
            }
        });
        let snap = snapshot_with(&[
            ("b-tm", tm_doc),
            ("b-pk", pk_doc),
            ("b-sentinel", sentinel_doc),
        ]);
        insert_policy(&snap, "env-1", Some("Asia/Shanghai"));

        let before = Utc.with_ymd_and_hms(2026, 11, 24, 15, 0, 0).unwrap();
        let after = Utc.with_ymd_and_hms(2026, 11, 24, 16, 0, 0).unwrap();

        let tm_key = key(
            &snap,
            "k-tm",
            serde_json::json!({"team_id": "team-1", "user_id": "user-1"}),
        );
        let Verdict::Exceeded(tm_r) = gate_at(&snap, before, false).key_verdict(&tm_key) else {
            panic!("team_member should block before Beijing midnight");
        };
        assert_eq!(
            tm_r.period_resets_at.as_deref(),
            Some("2026-11-25T00:00:00+08:00")
        );
        assert!(matches!(
            gate_at(&snap, after, false).key_verdict(&tm_key),
            Verdict::Allow
        ));

        let Verdict::Exceeded(pk_r) = gate_at(&snap, before, false).provider_key_verdict("pk-1")
        else {
            panic!("provider_key should block before Beijing midnight");
        };
        assert_eq!(
            pk_r.period_resets_at.as_deref(),
            Some("2026-11-25T00:00:00+08:00")
        );
        assert!(matches!(
            gate_at(&snap, after, false).provider_key_verdict("pk-1"),
            Verdict::Allow
        ));

        // Limit=0 sentinel (period_start: None) stays in force after midnight too,
        // and updates period_resets_at to the next Shanghai day.
        let sentinel_key = key(&snap, "k-sentinel", serde_json::json!({}));
        for (now, reset_date) in [(before, "2026-11-25"), (after, "2026-11-26")] {
            let Verdict::Exceeded(r) = gate_at(&snap, now, false).key_verdict(&sentinel_key) else {
                panic!("limit=0 sentinel must stay in force in any period");
            };
            assert_eq!(
                r.period_resets_at.unwrap(),
                format!("{reset_date}T00:00:00+08:00")
            );
            assert_eq!(
                r.message,
                format!("Zero limit. Resets {reset_date} 00:00 Asia/Shanghai.")
            );
        }
    }

    #[test]
    fn policy_timezone_is_deterministic_across_multiple_rows_and_falls_back_to_utc() {
        let sentinel = serde_json::json!({
            "scope": "api_key",
            "scope_ref": "k-1",
            "period": "day",
            "exhausted": {"reason": {"message": "cap"}}
        });
        let now = Utc.with_ymd_and_hms(2026, 11, 24, 10, 0, 0).unwrap();

        // Multiple rows: ignores rows with timezone=None and picks lowest entry id with Some.
        let snap_multi = snapshot_with(&[("b-1", sentinel.clone())]);
        insert_policy(&snap_multi, "a-none", None);
        insert_policy(&snap_multi, "c-ny", Some("America/New_York"));
        insert_policy(&snap_multi, "b-shanghai", Some("Asia/Shanghai"));
        assert_eq!(
            policy_timezone(&snap_multi.budget_policy.entries()),
            Tz::Asia__Shanghai
        );

        // In-memory invalid timezone (bypassing loader) falls back to UTC.
        let snap_bad = snapshot_with(&[("b-1", sentinel.clone())]);
        insert_policy(&snap_bad, "env-1", Some("Local"));
        assert_eq!(policy_timezone(&snap_bad.budget_policy.entries()), Tz::UTC);
        let k = key(&snap_bad, "k-1", serde_json::json!({}));
        let Verdict::Exceeded(r) = gate_at(&snap_bad, now, false).key_verdict(&k) else {
            panic!("expected block");
        };
        assert_eq!(r.period_resets_at.as_deref(), Some("2026-11-25T00:00:00Z"));

        // Explicit UTC keeps Z suffix; non-whole-hour and DST zones emit RFC 3339 offsets.
        for (tz_name, instant, expected) in [
            ("UTC", now, "2026-11-25T00:00:00Z"),
            ("Etc/UTC", now, "2026-11-25T00:00:00+00:00"),
            ("Asia/Kathmandu", now, "2026-11-25T00:00:00+05:45"),
            ("Europe/London", now, "2026-11-25T00:00:00+00:00"),
            (
                "Europe/London",
                Utc.with_ymd_and_hms(2026, 7, 10, 10, 0, 0).unwrap(),
                "2026-07-11T00:00:00+01:00",
            ),
        ] {
            let snap = snapshot_with(&[("b-1", sentinel.clone())]);
            insert_policy(&snap, "env-1", Some(tz_name));
            let Verdict::Exceeded(r) = gate_at(&snap, instant, false).key_verdict(&k) else {
                panic!("expected block for {tz_name}");
            };
            assert_eq!(
                r.period_resets_at.as_deref(),
                Some(expected),
                "timezone {tz_name}"
            );
        }
    }
}
