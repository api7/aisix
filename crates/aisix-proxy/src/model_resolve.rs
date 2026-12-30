//! Wildcard-aware model resolution (`provider/*` aliases).
//!
//! Client-facing handlers resolve `req.model` through [`resolve_model`] instead
//! of calling `snapshot.models.get_by_name` directly, so a request for
//! `openai/gpt-4o` can be served by an operator-defined `openai/*` wildcard
//! Model. Exact names always win; among wildcards the most specific (longest
//! literal) pattern wins.
//!
//! A wildcard match returns a synthetic clone of the Model with its
//! `model_name` resolved to the concrete upstream id (the captured segment
//! substituted into the template's `*`, or the template kept as-is when it has
//! no `*`). Everything else — id, provider, provider_key_id, rate_limit, cost,
//! guardrail scope — is inherited from the wildcard Model, so downstream
//! dispatch/telemetry treat it like a normal Model and attribution stays on the
//! wildcard Model's id. The client still sees the name it requested, because
//! every handler echoes `req.model` rather than the resolved `display_name`.

use std::cell::RefCell;
use std::sync::Arc;

use aisix_core::wildcard::wildcard_capture;
use aisix_core::{AisixSnapshot, Model, ResourceEntry, ResourceTable};

/// Resolve `requested` against the snapshot's Model table, honoring `provider/*`
/// wildcard Models when no exact match exists. Returns `None` if nothing matches.
pub(crate) fn resolve_model(
    snapshot: &AisixSnapshot,
    requested: &str,
) -> Option<Arc<ResourceEntry<Model>>> {
    let entry = find_model(snapshot, requested)?;
    note_addressed_model(requested, &entry);
    Some(entry)
}

/// Record the model a request addressed. Every client-facing handler
/// resolves the caller's `model` through [`resolve_model`] (or, for an
/// object it created earlier, [`find_recorded_model`]), which makes this the
/// one place that knows what a request ASKED for — the terminal emitters that
/// run after the handler is gone read it back off the request's attribution
/// cell (see `attribution`).
pub(crate) fn note_addressed_model(requested: &str, entry: &ResourceEntry<Model>) {
    crate::attribution::note_requested_model(requested, &entry.id);
    note_dispatchable_entry(entry);
}

fn find_model(snapshot: &AisixSnapshot, requested: &str) -> Option<Arc<ResourceEntry<Model>>> {
    if let Some(exact) = snapshot.models.get_by_name(requested) {
        return Some(exact);
    }
    let (row, upstream) = best_wildcard_row(snapshot, requested)?;
    Some(as_upstream_model(&row, upstream))
}

/// A wildcard `row` serving one alias as `upstream`. Attribution stays on the
/// ROW (see the module docs), so the synthetic clone keeps its id.
fn as_upstream_model(row: &ResourceEntry<Model>, upstream: String) -> Arc<ResourceEntry<Model>> {
    let mut model = row.value.clone();
    model.model_name = Some(upstream);
    Arc::new(ResourceEntry::new(row.id.clone(), model, row.revision))
}

/// The Model an object was created through, recorded with it as the name the
/// caller addressed and, since ids carry it, the Model's `id`; and the name
/// that Model answers to now, which is the recorded one unless it was renamed
/// since. Without an id, or once that Model is gone, the name decides. Notes
/// nothing: the object may not be what the request addressed.
pub(crate) fn find_recorded_model(
    snapshot: &AisixSnapshot,
    id: Option<&str>,
    name: &str,
) -> Option<(Arc<ResourceEntry<Model>>, String)> {
    let Some(row) = id.and_then(|id| snapshot.models.get_by_id(id)) else {
        return find_model(snapshot, name).map(|entry| (entry, name.to_owned()));
    };
    if !row_serves_name(&row.value, name) {
        let renamed = row.value.display_name.clone();
        return Some((row, renamed));
    }
    let entry = match wildcard_upstream_model(&row.value, name) {
        Some(upstream) if row.value.display_name != name => as_upstream_model(&row, upstream),
        _ => row,
    };
    Some((entry, name.to_owned()))
}

/// The `model_id` an event that selected no target reports for `entry`:
/// its own id when it dispatches to an upstream itself (a direct or
/// embedding model, or the wildcard row an alias resolved to), empty for a
/// routing group, an ensemble or a semantic router. Those are addressed by
/// the caller and served by something else; their uuid prices nothing, so
/// `model_id` waits for the target an attempt selects.
pub(crate) fn dispatchable_entry_id(entry: &ResourceEntry<Model>) -> &str {
    let model = &entry.value;
    if model.is_routing() || model.is_ensemble() || model.is_semantic() {
        return "";
    }
    &entry.id
}

/// Record [`dispatchable_entry_id`] for the emitters that read the
/// request's attribution cell rather than the entry — the terminal ones
/// that run after the handler is gone (AISIX-Cloud#1571) and
/// [`crate::attribution::unattempted_model_id`].
fn note_dispatchable_entry(entry: &ResourceEntry<Model>) {
    let id = dispatchable_entry_id(entry);
    if !id.is_empty() {
        crate::attribution::note_resolved_entry(id);
    }
}

/// The rows [`best_wildcard_row`] chooses from, of one state of the Model
/// table. A wildcard name is resolved several times for each request, and
/// all the other rows of the table have no part in it.
struct WildcardRows {
    generation: u64,
    rows: Vec<Arc<ResourceEntry<Model>>>,
}

impl WildcardRows {
    fn of(table: &ResourceTable<Model>) -> Self {
        let generation = table.generation();
        let rows = table.matching_entries(|entry| {
            let model = &entry.value;
            // Only direct Models can serve a wildcard alias — routers /
            // ensembles / semantic routers have no upstream `model_name` to
            // dispatch.
            model.display_name.contains('*')
                && !model.is_routing()
                && !model.is_ensemble()
                && !model.is_semantic()
        });
        Self { generation, rows }
    }
}

thread_local! {
    /// Of the table this worker last resolved a wildcard name against.
    static WILDCARD_ROWS: RefCell<WildcardRows> = const {
        RefCell::new(WildcardRows {
            // Of a table nothing was ever inserted into.
            generation: 0,
            rows: Vec::new(),
        })
    };
}

/// Wildcard fallback: the most specific direct Model whose `*`-glob
/// display name matches the request, plus the substituted upstream model
/// id. Only meaningful when the exact lookup missed.
fn best_wildcard_row(
    snapshot: &AisixSnapshot,
    requested: &str,
) -> Option<(Arc<ResourceEntry<Model>>, String)> {
    WILDCARD_ROWS.with_borrow_mut(|cached| {
        if cached.generation != snapshot.models.generation() {
            *cached = WildcardRows::of(&snapshot.models);
        }
        let mut best = None::<(_, &Arc<ResourceEntry<Model>>, String)>;
        for entry in &cached.rows {
            let model = &entry.value;
            let Some(capture) = wildcard_capture(&model.display_name, requested) else {
                continue;
            };
            // Specificity = literal (non-`*`) length, then the literal in front of
            // the `*`. Rows that tie on both cannot both match one name.
            let specificity = (
                model.display_name.len() - 1,
                model.display_name.find('*').unwrap_or_default(),
            );
            if best.as_ref().is_none_or(|(s, _, _)| specificity > *s) {
                best = Some((specificity, entry, capture));
            }
        }
        best.map(|(_, entry, capture)| {
            let upstream = resolve_upstream_model_name(&entry.value, &capture);
            (Arc::clone(entry), upstream)
        })
    })
}

/// Whether `model` is a row that would actually serve the caller-facing
/// name `requested` — an exact `display_name`, or a wildcard glob covering
/// it. Used where a name arrives from somewhere other than a live request
/// body (a client-supplied video id) and must not be echoed back as though
/// the gateway had attested it.
pub(crate) fn row_serves_name(model: &Model, requested: &str) -> bool {
    // The same kind gate `best_wildcard_row` applies: only a direct row can
    // serve a caller-minted alias. Unreachable today on the one surface that
    // calls this — `dispatch::require_provider` rejects those kinds first —
    // but this sits beside the function it mirrors, and it judges an entry
    // the CLIENT named, so the two answer alike rather than by coincidence.
    if model.is_routing() || model.is_ensemble() || model.is_semantic() {
        return false;
    }
    // Exact equality FIRST, and for wildcard rows too. `resolve_model` starts
    // with `get_by_name(requested)`, so a caller can address `wan/*`
    // literally and be served by that row — which makes the pattern a name
    // the row serves, however odd it looks. Narrowing this to the glob would
    // make the two functions disagree about the same request.
    model.display_name == requested
        || (model.display_name.contains('*')
            && wildcard_capture(&model.display_name, requested).is_some())
}

/// The `display_name` of the wildcard row that would serve `requested`,
/// for metric-label bounding: successful wildcard traffic must label as
/// the configured row (`openai/*`), never as the caller-minted concrete
/// string — the #451 cardinality guard extended to resolvable names.
pub(crate) fn wildcard_row_name(snapshot: &AisixSnapshot, requested: &str) -> Option<String> {
    best_wildcard_row(snapshot, requested).map(|(entry, _)| entry.value.display_name.clone())
}

/// The `(display_name, model_name template)` pair of the wildcard row
/// serving `requested` — the bounded identities for BOTH metric labels:
/// with `model_name: "*"` the substituted upstream id is caller-derived
/// too, so `upstream_model` must label as the configured template, not
/// the capture.
pub(crate) fn wildcard_row_identity(
    snapshot: &AisixSnapshot,
    requested: &str,
) -> Option<(String, String)> {
    best_wildcard_row(snapshot, requested).map(|(entry, _)| {
        (
            entry.value.display_name.clone(),
            entry
                .value
                .model_name
                .clone()
                .unwrap_or_else(|| "*".to_string()),
        )
    })
}

/// The concrete upstream model a wildcard `row` dispatches for the
/// caller-facing name `requested`, as [`resolve_model`] builds it. `None`
/// when the row's pattern does not cover the name.
pub(crate) fn wildcard_upstream_model(row: &Model, requested: &str) -> Option<String> {
    let capture = wildcard_capture(&row.display_name, requested)?;
    Some(resolve_upstream_model_name(row, &capture))
}

/// The Models through which `key` may use the upstream model provider key
/// `provider_key_id` knows as `upstream`: those it may call on that provider
/// key, under any alias a wildcard row gives that upstream name, and the one
/// it may call by the very name `upstream`, on whichever provider key, when
/// that is its upstream name too. For a name met inside a request rather than
/// the one it addresses, so nothing is noted.
pub(crate) fn callable_for_upstream(
    snapshot: &AisixSnapshot,
    key: &aisix_core::ApiKey,
    provider_key_id: &str,
    upstream: &str,
) -> Vec<Arc<ResourceEntry<Model>>> {
    let mut rows = snapshot.models.entries();
    rows.retain(|entry| {
        entry.value.provider_key_id.as_deref() == Some(provider_key_id)
            && key_may_call_as(snapshot, key, entry, upstream)
    });
    if key.can_access(snapshot, upstream) {
        rows.extend(match snapshot.models.get_by_name(upstream) {
            Some(row) => Some(row).filter(|row| {
                dispatches_directly(&row.value) && row.value.model_name.as_deref() == Some(upstream)
            }),
            None => best_wildcard_row(snapshot, upstream)
                .filter(|(_, served)| served == upstream)
                .map(|(row, _)| row),
        });
    }
    rows
}

/// Whether `key` may call the direct Model `entry` under a name it serves as
/// `upstream`.
fn key_may_call_as(
    snapshot: &AisixSnapshot,
    key: &aisix_core::ApiKey,
    entry: &ResourceEntry<Model>,
    upstream: &str,
) -> bool {
    let model = &entry.value;
    if !dispatches_directly(model) {
        return false;
    }
    let template = model.model_name.as_deref();
    if !model.display_name.contains('*') {
        return template == Some(upstream) && key.can_access(snapshot, &model.display_name);
    }
    let serves = |alias: &str| {
        key.can_access(snapshot, alias)
            && snapshot
                .models
                .get_by_name(alias)
                .is_none_or(|row| row.id == entry.id)
            && best_wildcard_row(snapshot, alias).is_some_and(|(row, _)| row.id == entry.id)
    };
    if let Some(fixed) = template.filter(|t| !t.contains('*')) {
        // Every alias reaches the one upstream model, so any the key is
        // granted will do.
        return fixed == upstream
            && key
                .granted_names(snapshot)
                .iter()
                .filter_map(|granted| common_name(granted, &model.display_name))
                .any(|alias| serves(&alias));
    }
    wildcard_capture(template.unwrap_or("*"), upstream)
        .is_some_and(|capture| serves(&model.display_name.replacen('*', &capture, 1)))
}

/// Whether [`callable_for_upstream`] could name, for some upstream name, a
/// Model that `source_ip` may not use.
pub(crate) fn upstream_names_may_be_ip_restricted(
    snapshot: &AisixSnapshot,
    provider_key_id: &str,
    source_ip: &str,
) -> bool {
    snapshot.models.entries().into_iter().any(|entry| {
        let model = &entry.value;
        dispatches_directly(model)
            && !model.ip_allowed(source_ip)
            && (model.provider_key_id.as_deref() == Some(provider_key_id)
                || may_serve_own_name(model))
    })
}

/// Whether `model` serves some name as the upstream model of that same name.
fn may_serve_own_name(model: &Model) -> bool {
    let name = &model.display_name;
    let template = model.model_name.as_deref().unwrap_or("*");
    match (name.contains('*'), template.contains('*')) {
        (false, _) => name == template,
        (true, false) => wildcard_capture(name, template).is_some(),
        (true, true) => name.len() == template.len() && common_name(template, name).is_some(),
    }
}

/// Whether requests for `model` go to an upstream model of its own.
fn dispatches_directly(model: &Model) -> bool {
    !(model.is_routing() || model.is_ensemble() || model.is_semantic())
}

/// A name both `granted` (a plain name or a single-`*` glob) and the glob
/// `pattern` match. For two globs, one no narrower pattern is likely to
/// match: what fills the `*` is a character no name uses.
fn common_name(granted: &str, pattern: &str) -> Option<String> {
    let Some((prefix, suffix)) = granted.split_once('*') else {
        return Some(granted.to_owned()).filter(|name| wildcard_capture(pattern, name).is_some());
    };
    let (other_prefix, other_suffix) = pattern.split_once('*')?;
    let longer = |a: &str, b: &str| if a.len() > b.len() { a } else { b }.to_owned();
    let name = format!(
        "{}\u{1}{}",
        longer(prefix, other_prefix),
        longer(suffix, other_suffix)
    );
    [granted, pattern]
        .iter()
        .all(|glob| wildcard_capture(glob, &name).is_some())
        .then_some(name)
}

/// Concrete upstream model id for a wildcard match: substitute the captured
/// segment into the `model_name` template's `*`, keep the template as-is when it
/// has no `*` (a fixed upstream for every match), or send the captured segment
/// verbatim when there is no template.
fn resolve_upstream_model_name(model: &Model, capture: &str) -> String {
    match model.model_name.as_deref() {
        Some(t) if t.contains('*') => t.replacen('*', capture, 1),
        Some(t) => t.to_string(),
        None => capture.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::snapshot::ResourceTable;

    fn direct_model(display_name: &str, model_name: Option<&str>) -> Model {
        serde_json::from_value(serde_json::json!({
            "display_name": display_name,
            "provider": "openai",
            "model_name": model_name,
            "provider_key_id": "pk-1",
        }))
        .unwrap()
    }

    /// Which upstream names a key may reach through one provider key.
    #[test]
    fn an_upstream_name_is_reached_through_the_models_a_key_may_call() {
        let snapshot = |models: &[(&str, &str)]| {
            let snapshot = AisixSnapshot::new();
            for (i, (name, upstream)) in models.iter().enumerate() {
                let model = direct_model(name, Some(upstream));
                snapshot
                    .models
                    .insert(ResourceEntry::new(format!("m{i}"), model, 1));
            }
            snapshot
        };
        let key = |grants: &[&str]| -> aisix_core::ApiKey {
            serde_json::from_value(serde_json::json!({"key_hash": "h", "allowed_models": grants}))
                .unwrap()
        };
        let fixed = snapshot(&[("tenant/*", "big"), ("tenant/lite", "small")]);
        for (grants, big, small) in [
            (&["tenant/prod"][..], true, false),
            (&["tenant/p*"], true, false),
            (&["*/prod"], true, false),
            (&["*"], true, true),
            (&["tenant/*"], true, true),
            // Another Model serves this alias.
            (&["tenant/lite"], false, true),
            (&["other/*"], false, false),
            (&[], false, false),
        ] {
            let may = |name| !callable_for_upstream(&fixed, &key(grants), "pk-1", name).is_empty();
            assert_eq!((may("big"), may("small")), (big, small), "{grants:?}");
            assert!(callable_for_upstream(&fixed, &key(grants), "pk-2", "big").is_empty());
        }

        let named = snapshot(&[
            ("gpt-4o", "gpt-4o-mini"),
            ("same", "same"),
            ("*-tuned", "*-tuned"),
        ]);
        let all = key(&["gpt-4o", "same", "*-tuned"]);
        for (name, allowed) in [("gpt-4o", false), ("same", true), ("x-tuned", true)] {
            let rows = callable_for_upstream(&named, &all, "pk-2", name);
            assert_eq!(!rows.is_empty(), allowed, "{name}");
        }
        assert!(callable_for_upstream(&named, &key(&["gpt-4o"]), "pk-2", "same").is_empty());

        for (name, upstream, own) in [
            ("same", Some("same"), true),
            ("gpt-4o", Some("gpt-4o-mini"), false),
            ("*", None, true),
            ("openai/*", None, false),
            ("openai/*", Some("openai/big"), true),
            ("openai/*", Some("big"), false),
            ("*-tuned", Some("*-tuned"), true),
            ("a/*", Some("b/*"), false),
        ] {
            let model = direct_model(name, upstream);
            assert_eq!(may_serve_own_name(&model), own, "{name} {upstream:?}");

            // On another provider key, only such a Model can decide a line.
            let mut fenced = model;
            fenced.allowed_cidrs = Some(vec!["10.0.0.0/8".into()]);
            let table = AisixSnapshot::new();
            table.models.insert(ResourceEntry::new("m", fenced, 1));
            for (pk, ip, restricted) in [
                ("pk-1", "203.0.113.7", true),
                ("pk-2", "203.0.113.7", own),
                ("pk-1", "10.1.2.3", false),
            ] {
                assert_eq!(
                    upstream_names_may_be_ip_restricted(&table, pk, ip),
                    restricted
                );
            }
        }
    }

    /// `row_serves_name` gates a name that did NOT arrive on a live request
    /// body — it decides whether the gateway will echo a caller-supplied
    /// string back as its own `model`. A row must accept every name it
    /// really serves and refuse everything else.
    #[test]
    fn row_serves_name_accepts_only_names_the_row_would_serve() {
        let exact = direct_model("wan-turbo", Some("wan-upstream"));
        assert!(row_serves_name(&exact, "wan-turbo"));
        assert!(!row_serves_name(&exact, "wan-turbo-forged"));
        assert!(!row_serves_name(&exact, "anything-at-all"));

        let wildcard = direct_model("wan/*", Some("wan-*"));
        // Every name the glob covers — the whole reason the poll echoes the
        // caller's string rather than the row's own.
        assert!(row_serves_name(&wildcard, "wan/turbo"));
        assert!(row_serves_name(&wildcard, "wan/plus"));
        // The pattern itself IS accepted, and deliberately so: `resolve_model`
        // resolves `wan/*` by exact name lookup before it ever tries globbing,
        // so that string is a name this row really serves. Narrowing it here
        // would make the echo refuse a name the dispatcher accepts.
        assert!(row_serves_name(&wildcard, "wan/*"));
        // A bare prefix is not covered by the glob.
        assert!(!row_serves_name(&wildcard, "wan"));
        // Outside the glob: a forged id must not get its string echoed.
        assert!(!row_serves_name(&wildcard, "other/turbo"));
        assert!(!row_serves_name(&wildcard, "anything-at-all"));
    }

    fn snapshot_with(models: Vec<(&str, Model)>) -> AisixSnapshot {
        let table = ResourceTable::default();
        for (id, model) in models {
            table.insert(ResourceEntry::new(id, model, 1));
        }
        AisixSnapshot {
            models: table.into(),
            ..Default::default()
        }
    }

    #[test]
    fn exact_match_wins_over_wildcard() {
        let snap = snapshot_with(vec![
            ("m-star", direct_model("openai/*", Some("*"))),
            (
                "m-exact",
                direct_model("openai/gpt-4o", Some("gpt-4o-2024")),
            ),
        ]);
        let resolved = resolve_model(&snap, "openai/gpt-4o").unwrap();
        assert_eq!(resolved.id, "m-exact");
        assert_eq!(resolved.value.model_name.as_deref(), Some("gpt-4o-2024"));
    }

    #[test]
    fn wildcard_substitutes_capture_into_template() {
        let snap = snapshot_with(vec![("m-star", direct_model("openai/*", Some("*")))]);
        let resolved = resolve_model(&snap, "openai/gpt-4o").unwrap();
        // Attribution stays on the wildcard Model; upstream id is the capture.
        assert_eq!(resolved.id, "m-star");
        assert_eq!(resolved.value.model_name.as_deref(), Some("gpt-4o"));
        // The resolved clone keeps the ROW's display_name — the bounded
        // identity metric labels and rate-limit buckets key on.
        assert_eq!(resolved.value.display_name, "openai/*");
    }

    #[test]
    fn wildcard_row_name_bounds_caller_minted_aliases() {
        let snap = snapshot_with(vec![
            ("m-star", direct_model("openai/*", Some("*"))),
            ("m-exact", direct_model("openai/gpt-4o", Some("gpt-4o"))),
        ]);
        // A caller-minted suffix maps to the serving row's name…
        assert_eq!(
            wildcard_row_name(&snap, "openai/anything-i-like").as_deref(),
            Some("openai/*")
        );
        // …and an unservable name maps to nothing.
        assert_eq!(wildcard_row_name(&snap, "azure/gpt-4o"), None);
    }

    #[test]
    fn wildcard_with_fixed_template_pins_all_matches() {
        let snap = snapshot_with(vec![("m-star", direct_model("gpt-*", Some("gpt-4o")))]);
        let resolved = resolve_model(&snap, "gpt-anything").unwrap();
        assert_eq!(resolved.value.model_name.as_deref(), Some("gpt-4o"));
    }

    #[test]
    fn most_specific_wildcard_wins() {
        let snap = snapshot_with(vec![
            ("m-broad", direct_model("openai/*", Some("*"))),
            ("m-narrow", direct_model("openai/gpt-*", Some("*"))),
        ]);
        let resolved = resolve_model(&snap, "openai/gpt-4o").unwrap();
        assert_eq!(resolved.id, "m-narrow");
        // `openai/gpt-*` captures only `4o`.
        assert_eq!(resolved.value.model_name.as_deref(), Some("4o"));
    }

    #[test]
    fn wildcard_rows_follow_the_table() {
        let first = snapshot_with(vec![("m-broad", direct_model("openai/*", Some("*")))]);
        let served_by = |snap: &AisixSnapshot| {
            best_wildcard_row(snap, "openai/gpt-4o").map(|(row, _)| row.id.clone())
        };
        assert_eq!(served_by(&first).as_deref(), Some("m-broad"));

        let second = AisixSnapshot {
            models: Arc::new(ResourceTable::clone(&first.models)),
            ..Default::default()
        };
        second.models.insert(ResourceEntry::new(
            "m-narrow",
            direct_model("openai/gpt-*", Some("*")),
            2,
        ));
        assert_eq!(served_by(&second).as_deref(), Some("m-narrow"));
        // A request that still holds the snapshot before is served from that.
        assert_eq!(served_by(&first).as_deref(), Some("m-broad"));

        second.models.remove("m-narrow");
        second.models.remove("m-broad");
        assert_eq!(served_by(&second), None);
        assert_eq!(served_by(&AisixSnapshot::new()), None);
    }

    #[test]
    fn equally_long_wildcards_prefer_the_longer_prefix() {
        for rows in [["tie-*", "*-end"], ["*-end", "tie-*"]] {
            let snap = snapshot_with(
                rows.map(|name| (name, direct_model(name, Some("m"))))
                    .to_vec(),
            );
            assert_eq!(resolve_model(&snap, "tie-x-end").unwrap().id, "tie-*");
        }
    }

    #[test]
    fn no_match_returns_none() {
        let snap = snapshot_with(vec![("m-star", direct_model("openai/*", Some("*")))]);
        assert!(resolve_model(&snap, "anthropic/claude").is_none());
    }

    #[test]
    fn wildcard_upstream_model_rebuilds_what_dispatch_sent() {
        let row = direct_model("openai/*", Some("*"));
        assert_eq!(
            wildcard_upstream_model(&row, "openai/gpt-4o").as_deref(),
            Some("gpt-4o")
        );
        assert_eq!(wildcard_upstream_model(&row, "anthropic/claude"), None);
    }
}
