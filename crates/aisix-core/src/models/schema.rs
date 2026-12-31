//! JSON Schema Draft 2020-12 validators for every resource kind (spec §2, §3).
//!
//! Two validator sets exist since issue #871 (strict write / lenient read):
//!
//! - **Strict** ([`SCHEMAS`], the plain `validate_*` functions): unknown
//!   fields are rejected (where a resource closes them). Published as the
//!   resource schema files in `schemas/resources/` — the write contract for
//!   whoever writes documents. The strict validators run only in this
//!   crate's tests: the gateway writes no resource (the Admin API is
//!   read-only) and never rejects a document against the strict schema,
//!   though the loader reads unknown-field paths off its shape
//!   ([`unknown_field_paths`]). The control plane validates against its own
//!   API schema.
//! - **Lenient** ([`LENIENT_SCHEMAS`], the `validate_*_lenient` functions):
//!   unknown fields pass; every other constraint (types, required, ranges,
//!   closed enums) still applies. Used by the snapshot loader, which every
//!   configuration source goes through — etcd, the resources file and
//!   `aisix validate` — so a document written by a newer control plane loads
//!   with its extra fields ignored — and reported — instead of whole-row
//!   rejected. A constraint added to a lenient schema therefore rejects
//!   documents already stored, not just new writes.
//!
//! Both sets build from the same per-resource producers; strictness is a
//! mechanical pair of passes over the produced value — [`close_unknown_fields`]
//! for the write set, [`open_unknown_fields`] for the read set — so the two
//! can never drift field-wise. Every closure, whether the write pass placed it
//! or a producer injected it by hand (the `observability_exporter` and
//! guardrail kind branches, the guardrail tagged sub-enums, the untagged
//! `ConditionNode`/`OnEmbeddingFailure` variants), belongs to the write set
//! alone: the read pass strips `additionalProperties: false` at EVERY depth,
//! so an optional field a newer control plane added inside a nested config
//! object is ignored instead of taking the whole row down with it.
//!
//! Tolerated is not the same as silent. Unknown fields inside serde-buffered
//! content — everything under the guardrail/exporter `#[serde(flatten)]`ed
//! tagged config, or inside an untagged variant — never reach
//! `serde_ignored`, so the loader takes their paths from
//! [`unknown_field_paths`], which reads them off the strict schema.
//!
//! The watch path runs the lenient validator on incoming events too: a
//! row that fails it is logged at error level and skipped, and does not
//! take down the gateway.

use crate::models::model::Model;
use jsonschema::{ValidationError, Validator};
use once_cell::sync::Lazy;
use serde_json::{json, Value};
use std::sync::Arc;
use thiserror::Error;

/// Cached compiled schemas. Compiling on every write would be wasteful; the
/// schemas are static, so we build them once. This is the **strict** set:
/// unknown fields fail validation wherever the resource model closes them.
pub struct Schemas {
    pub model: Validator,
    pub apikey: Validator,
    pub provider_key: Validator,
    pub guardrail: Validator,
    pub guardrail_attachment: Validator,
    pub cache_policy: Validator,
    pub observability_exporter: Validator,
    pub rate_limit_policy: Validator,
    pub mcp_server: Validator,
    pub mcp_policy: Validator,
    pub a2a_agent: Validator,
    pub oidc_provider: Validator,
    pub claim_mapping: Validator,
    pub passthrough_route: Validator,
    pub mcp_auth_settings: Validator,
    pub pricing: Validator,
    pub team: Validator,
    pub user: Validator,
    pub budget: Validator,
    pub budget_policy: Validator,
    pub usage_accounting: Validator,
    pub id_signing_key: Validator,
    pub secret_store: Validator,
}

pub static SCHEMAS: Lazy<Arc<Schemas>> = Lazy::new(|| Arc::new(Schemas::compile(true)));

/// The **lenient** twin of [`SCHEMAS`]: same producers, without the
/// [`close_unknown_fields`] pass. Only the etcd snapshot loader validates
/// against this set (issue #871); every write path stays on [`SCHEMAS`].
pub static LENIENT_SCHEMAS: Lazy<Arc<Schemas>> = Lazy::new(|| Arc::new(Schemas::compile(false)));

/// Every resource with a runtime validator, by the name
/// [`resource_root_schema`] takes. The published schema files and the
/// validator sets are built from this list, so a new resource cannot reach
/// one without reaching the other.
pub const RESOURCES: [&str; 23] = [
    "model",
    "api_key",
    "provider_key",
    "guardrail",
    "guardrail_attachment",
    "cache_policy",
    "observability_exporter",
    "rate_limit_policy",
    "mcp_server",
    "mcp_policy",
    "a2a_agent",
    "oidc_provider",
    "claim_mapping",
    "passthrough_route",
    "mcp_auth_settings",
    "pricing",
    "team",
    "user",
    "budget",
    "budget_policy",
    "usage_accounting",
    "id_signing_key",
    "secret_store",
];

/// Whether a resource's write contract closes unknown top-level fields.
/// `cache_policy`, `guardrail`, `guardrail_attachment` and
/// `observability_exporter` historically ship open root schemas (documented
/// on their producers), so the strict closing pass skips them. Shared by
/// [`Schemas::compile`] and the resource schema published by `dump-schema`,
/// so the enforced write contract and the published one cannot drift.
fn closes_on_write(resource: &str) -> bool {
    !matches!(
        resource,
        "cache_policy" | "guardrail" | "guardrail_attachment" | "observability_exporter"
    )
}

/// The canonical schema of one resource, as enforced on the given path.
/// `strict` selects the write contract (unknown fields rejected wherever the
/// resource closes them); `!strict` the etcd read contract (unknown fields
/// tolerated). This is the single producer both validator sets and the
/// `dump-schema` binary build from.
pub fn resource_root_schema(resource: &str, strict: bool) -> Value {
    let mut schema = match resource {
        "model" => model_root_schema(strict),
        "api_key" => apikey_root_schema(strict),
        "provider_key" => provider_key_root_schema(strict),
        "guardrail" => guardrail_root_schema(strict),
        "guardrail_attachment" => guardrail_attachment_root_schema(strict),
        "cache_policy" => cache_policy_root_schema(),
        "observability_exporter" => observability_exporter_root_schema(strict),
        "rate_limit_policy" => rate_limit_policy_root_schema(),
        "mcp_server" => mcp_server_root_schema(strict),
        "mcp_policy" => mcp_policy_root_schema(strict),
        "a2a_agent" => a2a_agent_root_schema(),
        "oidc_provider" => oidc_provider_root_schema(strict),
        "claim_mapping" => claim_mapping_root_schema(),
        "passthrough_route" => passthrough_route_root_schema(),
        "mcp_auth_settings" => mcp_auth_settings_root_schema(),
        "pricing" => pricing_root_schema(),
        "team" => team_root_schema(strict),
        "user" => user_root_schema(strict),
        "budget" => budget_root_schema(strict),
        "budget_policy" => budget_policy_root_schema(),
        "usage_accounting" => usage_accounting_root_schema(strict),
        "id_signing_key" => id_signing_key_root_schema(),
        "secret_store" => secret_store_root_schema(strict),
        other => panic!("unknown resource {other:?}"),
    };
    if strict {
        if closes_on_write(resource) {
            close_unknown_fields(&mut schema);
        }
    } else {
        open_unknown_fields(&mut schema);
    }
    schema
}

impl Schemas {
    fn compile(strict: bool) -> Self {
        let build = |resource: &str| {
            jsonschema::options()
                .build(&resource_root_schema(resource, strict))
                .unwrap_or_else(|e| panic!("{resource} schema is well-formed: {e}"))
        };
        Self {
            model: build("model"),
            apikey: build("api_key"),
            provider_key: build("provider_key"),
            guardrail: build("guardrail"),
            guardrail_attachment: build("guardrail_attachment"),
            cache_policy: build("cache_policy"),
            observability_exporter: build("observability_exporter"),
            rate_limit_policy: build("rate_limit_policy"),
            mcp_server: build("mcp_server"),
            mcp_policy: build("mcp_policy"),
            a2a_agent: build("a2a_agent"),
            oidc_provider: build("oidc_provider"),
            claim_mapping: build("claim_mapping"),
            passthrough_route: build("passthrough_route"),
            mcp_auth_settings: build("mcp_auth_settings"),
            pricing: build("pricing"),
            team: build("team"),
            user: build("user"),
            budget: build("budget"),
            budget_policy: build("budget_policy"),
            usage_accounting: build("usage_accounting"),
            id_signing_key: build("id_signing_key"),
            secret_store: build("secret_store"),
        }
    }
}

/// Close a produced resource schema against unknown fields: insert
/// `additionalProperties: false` on the root object and on every
/// `definitions` entry that is a plain object schema (has `properties`).
///
/// This reproduces exactly what `#[serde(deny_unknown_fields)]` made
/// `schemars` emit before issue #871 moved strictness out of the structs:
///
/// - conditional/overlay subschemas (`oneOf`/`anyOf`/`allOf`/`if` branches)
///   are never touched — closing an `if`/`then` overlay would reject every
///   field the overlay does not list;
/// - an existing `additionalProperties` value is preserved, whether the
///   deliberate `false` on hand-closed branches or the value schema of a
///   map-typed field;
/// - enum-shaped definitions (no `properties`) are skipped.
pub fn close_unknown_fields(schema: &mut Value) {
    close_object(schema);
    close_definitions(schema);
}

/// Insert `additionalProperties: false` on one schema node, if it is a plain
/// object schema that has not already stated its own answer.
fn close_object(node: &mut Value) {
    let Some(obj) = node.as_object_mut() else {
        return;
    };
    if obj.contains_key("properties") && !obj.contains_key("additionalProperties") {
        obj.insert("additionalProperties".to_string(), json!(false));
    }
}

/// Close every struct-shaped `definitions` entry, leaving the root alone.
/// Used on its own by the producers of resources whose ROOT stays open on the
/// write path but whose nested structs do not (`guardrail`).
fn close_definitions(schema: &mut Value) {
    if let Some(Value::Object(defs)) = schema.get_mut("definitions") {
        for def in defs.values_mut() {
            close_object(def);
        }
    }
}

/// Open a produced resource schema against unknown fields at EVERY depth:
/// drop `additionalProperties: false` wherever it sits — the root, a
/// `definitions` entry, a `oneOf`/`anyOf` branch, a nested property.
///
/// Not a mirror of [`close_unknown_fields`], deliberately. Closing is a
/// shallow, hand-placed decision (closing an `if`/`then` overlay would reject
/// every field the overlay does not list), so it touches only the root and
/// the definitions. Opening has to reach everywhere a closure can be written
/// — including the ones `schemars` renders from a nested
/// `#[serde(deny_unknown_fields)]` struct and the ones a producer injects by
/// hand — because a closure the read path leaves standing is a whole stored
/// row lost the first time a newer control plane adds a field under it.
///
/// The read set is therefore free of `additionalProperties: false` by
/// construction, which is what makes "an additive optional field is ignored
/// by older data planes" true at every nesting depth instead of only at the
/// document root.
pub fn open_unknown_fields(schema: &mut Value) {
    match schema {
        Value::Object(obj) => {
            if obj.get("additionalProperties") == Some(&Value::Bool(false)) {
                obj.shift_remove("additionalProperties");
            }
            for child in obj.values_mut() {
                open_unknown_fields(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                open_unknown_fields(item);
            }
        }
        _ => {}
    }
}

/// The resources whose unknown-field report cannot come from
/// `serde_ignored`, mapped to their strict schema.
///
/// `serde_ignored` reports a field only when the ignored-field callback
/// fires, and it never fires inside serde-buffered content: a
/// `#[serde(flatten)]`ed internally-tagged enum (the entire `guardrail` and
/// `observability_exporter` config subtree) and untagged variants
/// (`ConditionNode`, `OnEmbeddingFailure`) are deserialised from a buffered
/// `Content`, out of the wrapper's sight. Those are exactly the places the
/// read schema now leaves open, so without a second source the tolerance
/// would be silent.
///
/// A resource listed here must not carry a schema-hidden but
/// serde-consumed field — a `#[schemars(skip)]` tombstone. This walk reads
/// known field names off the schema, so a field the schema does not mention
/// would be reported as unknown on every row that carries it.
static REPORT_SCHEMAS: Lazy<Vec<(&'static str, Value)>> = Lazy::new(|| {
    [
        "guardrail",
        "observability_exporter",
        "model",
        "rate_limit_policy",
        "secret_store",
    ]
    .into_iter()
    .map(|resource| {
        let schema = if resource == "guardrail" {
            // The loader recognizes the read-only Headroom projection.
            guardrail_root_schema(false)
        } else {
            resource_root_schema(resource, true)
        };
        (resource, schema)
    })
    .collect()
});

/// Paths of the fields `value` carries that this build does not know for
/// `resource`, at every depth — the loader's unknown-field
/// report for the resources `serde_ignored` cannot see into
/// ([`REPORT_SCHEMAS`]). Returns an empty vector for every other resource.
///
/// `jsonschema` cannot stand in for this: a `oneOf` failure collapses to one
/// root-level "not valid under any of the schemas" error that names no field,
/// and every guardrail and exporter document is a `oneOf`.
///
/// Conservative by construction. A key is reported only when NO branch
/// applicable at that position declares it, so cross-kind leakage (a
/// `datadog` exporter carrying an `otlp_http` field) does not show up here —
/// that is a malformed document, not a field from a newer build, and the
/// write path rejects it. Map-valued fields (`headers`,
/// `severity_threshold_by_category`, `effort_mapping`) declare a value
/// schema every key falls back to, so their keys are never unknown —
/// including the one key `effort_mapping` additionally declares as a
/// property.
pub fn unknown_field_paths(resource: &str, value: &Value) -> Vec<String> {
    let Some((_, schema)) = REPORT_SCHEMAS.iter().find(|(name, _)| *name == resource) else {
        return Vec::new();
    };
    let empty = serde_json::Map::new();
    let definitions = schema
        .get("definitions")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let mut out = Vec::new();
    collect_unknown_fields(&[schema], definitions, value, "", &mut out);
    out
}

/// Flatten the schema nodes that apply to one value position: the node
/// itself, whatever its `$ref` names, and every `allOf`/`oneOf`/`anyOf`
/// member. Branch selection is deliberately skipped — the union of what all
/// branches declare is what keeps [`unknown_field_paths`] conservative.
fn expand_applicable<'a>(
    nodes: &[&'a Value],
    definitions: &'a serde_json::Map<String, Value>,
) -> Vec<&'a Value> {
    let mut pending: Vec<&Value> = nodes.to_vec();
    let mut applicable = Vec::new();
    while let Some(node) = pending.pop() {
        let Some(obj) = node.as_object() else {
            continue;
        };
        if let Some(name) = obj
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|r| r.strip_prefix("#/definitions/"))
        {
            if let Some(target) = definitions.get(name) {
                pending.push(target);
            }
        }
        for combinator in ["allOf", "oneOf", "anyOf"] {
            if let Some(Value::Array(members)) = obj.get(combinator) {
                pending.extend(members.iter());
            }
        }
        if obj.contains_key("properties")
            || obj.contains_key("additionalProperties")
            || obj.contains_key("items")
        {
            applicable.push(node);
        }
    }
    applicable
}

fn collect_unknown_fields(
    nodes: &[&Value],
    definitions: &serde_json::Map<String, Value>,
    value: &Value,
    path: &str,
    out: &mut Vec<String>,
) {
    let applicable = expand_applicable(nodes, definitions);
    match value {
        Value::Object(fields) => {
            // Nothing here describes an object shape (a `true` schema, an
            // enum) — no field name can be called unknown against it.
            if !applicable.iter().any(|n| n.get("properties").is_some()) {
                return;
            }
            for (key, child) in fields {
                let mut child_nodes: Vec<&Value> = Vec::new();
                for node in &applicable {
                    if let Some(declared) = node.get("properties").and_then(|p| p.get(key)) {
                        child_nodes.push(declared);
                    } else if let Some(values) = node
                        .get("additionalProperties")
                        .filter(|v| v.is_object() || **v == Value::Bool(true))
                    {
                        child_nodes.push(values);
                    }
                }
                let child_path = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                if child_nodes.is_empty() {
                    out.push(child_path);
                } else {
                    collect_unknown_fields(&child_nodes, definitions, child, &child_path, out);
                }
            }
        }
        Value::Array(items) => {
            let item_nodes: Vec<&Value> = applicable
                .iter()
                .filter_map(|node| node.get("items"))
                .collect();
            if item_nodes.is_empty() {
                return;
            }
            for (index, item) in items.iter().enumerate() {
                collect_unknown_fields(
                    &item_nodes,
                    definitions,
                    item,
                    &format!("{path}.{index}"),
                    out,
                );
            }
        }
        _ => {}
    }
}

#[derive(Debug, Error)]
#[error("schema validation failed at `{path}`: {message}")]
pub struct SchemaError {
    pub path: String,
    pub message: String,
}

/// Run a compiled validator and collapse all errors into a single
/// human-readable message containing the first failing JSON pointer.
pub fn validate(validator: &Validator, value: &Value) -> Result<(), SchemaError> {
    let mut errors = validator.iter_errors(value);
    if let Some(err) = errors.next() {
        let err = match innermost_error(&err) {
            Ok(err) => err,
            Err(path) => {
                return Err(SchemaError {
                    path,
                    message: "not one of the kinds this version supports".into(),
                })
            }
        };
        return Err(SchemaError {
            path: err.instance_path().to_string(),
            // Mask instance values in the message. Validation errors flow
            // into logs, the rejection buffer surfaced upstream, and admin
            // 400 bodies — and resource documents carry credentials. A
            // failure at the document root would otherwise echo the whole
            // stored document, credentials included.
            message: err.masked().to_string(),
        });
    }
    Ok(())
}

/// The error that names the field at fault. For a document matching none of
/// several shapes, `jsonschema` reports only that; the shape it was written
/// for is the one its `kind` selects, or the one a non-null value has, and
/// that shape's own first error says what is wrong. `Err` is the path of a
/// `kind` no shape has. Where neither rule leaves exactly one shape, the
/// outer error stands.
fn innermost_error<'a, 'i>(
    mut err: &'a ValidationError<'i>,
) -> Result<&'a ValidationError<'i>, String> {
    use jsonschema::error::ValidationErrorKind::{AnyOf, OneOfNotValid, Type};

    while let AnyOf { context } | OneOfNotValid { context } = err.kind() {
        let here = err.instance_path().to_string();
        let kind = format!("{here}/kind");
        let other_kind = |e: &ValidationError<'_>| e.instance_path().to_string() == kind;
        if context.iter().all(|shape| shape.iter().any(other_kind)) {
            return Err(kind);
        }
        let mut meant = context.iter().filter(|shape| {
            !shape.iter().any(|e| {
                other_kind(e)
                    || (matches!(e.kind(), Type { .. }) && e.instance_path().to_string() == here)
            })
        });
        match (meant.next().and_then(|shape| shape.first()), meant.next()) {
            (Some(inner), None) => err = inner,
            _ => break,
        }
    }
    Ok(err)
}

/// Strict model validation, with the per-kind dead-knob case named.
///
/// The model schema is a five-branch `oneOf` (one per kind), so when a
/// document carries a knob its kind never resolves, EVERY branch fails
/// and the first error `jsonschema` reports is the root-level "not valid
/// under any of the schemas" — true, but it does not say which field is
/// at fault. That is the one failure mode the strict path exists to
/// produce (`model_one_of_strict`), so it is worth naming.
///
/// The field list comes from [`Model::strip_kind_inapplicable`], the same
/// function the lenient loader uses to strip and report these knobs, so
/// the two paths cannot disagree about which knob is dead on which kind.
///
/// Best-effort by construction: a document that fails for any other
/// reason — an unknown field, a wrong type, a missing requirement — may
/// not deserialise at all, and keeps the generic message. Only the field
/// NAMES are added, never instance values, so this respects the masking
/// contract in [`validate`].
///
/// A dead knob is only reported when it is the WHOLE story: the document
/// is re-validated with exactly those fields removed, and the message is
/// replaced only if it then passes. A document that carries a dead knob
/// AND an independent violation keeps the original error, which points
/// at the other problem and is the more useful of the two — replacing it
/// would leave `path` and `message` describing different fields.
pub fn validate_model(value: &Value) -> Result<(), SchemaError> {
    let err = match validate(&SCHEMAS.model, value) {
        Ok(()) => return Ok(()),
        Err(err) => err,
    };
    let Ok(mut model) = serde_json::from_value::<Model>(value.clone()) else {
        return Err(err);
    };
    let dead = model.strip_kind_inapplicable();
    if dead.is_empty() {
        return Err(err);
    }
    // Probe the ORIGINAL document minus the dead fields rather than
    // re-serialising `model`: a serde round-trip drops unknown fields
    // and materialises defaults, either of which could make the probe
    // pass while the real document still fails. Every dead knob is a
    // top-level field.
    let mut probe = value.clone();
    match probe.as_object_mut() {
        Some(obj) => {
            for field in &dead {
                obj.shift_remove(*field);
            }
        }
        None => return Err(err),
    }
    if validate(&SCHEMAS.model, &probe).is_err() {
        return Err(err);
    }
    // strip_kind_inapplicable reports only on these non-direct shapes.
    let kind = if model.is_routing() {
        "a model group"
    } else if model.is_ensemble() {
        "an ensemble"
    } else if model.is_embedding() {
        "an embedding model"
    } else {
        "a semantic router"
    };
    Err(SchemaError {
        path: err.path,
        message: format!(
            "{} not accepted on {kind}",
            dead.iter()
                .map(|f| format!("`{f}`"))
                .collect::<Vec<_>>()
                .join(", "),
        ),
    })
}

pub fn validate_apikey(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.apikey, value)
}

pub fn validate_provider_key(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.provider_key, value)
}

pub fn validate_guardrail(value: &Value) -> Result<(), SchemaError> {
    match validate(&SCHEMAS.guardrail, value) {
        Ok(()) => Ok(()),
        Err(err) => Err(name_unknown_fields(
            "guardrail",
            &SCHEMAS.guardrail,
            value,
            name_missing_semantic_threshold(&SCHEMAS.guardrail, value, err),
        )),
    }
}

/// Name the similarity threshold a `kind: semantic` row left out.
///
/// A guardrail document is a `oneOf`, so the conditional requirement in the
/// semantic branch collapses to the same root-level "not valid under any of
/// the schemas" every branch failure does — true, and useless to the
/// operator who simply has not chosen a number yet. This is the most
/// ordinary write-path error for this kind, because there is no default to
/// fall back on.
///
/// Same discipline as [`name_unknown_fields`]: the message is replaced only
/// when the missing threshold is the WHOLE story. The document is
/// re-validated with the absent keys filled in, and one that also violates
/// something else keeps the original error, which points at the other
/// problem.
///
/// It deliberately does not suggest a value. Cosine scales differ enough
/// between embedding models that any number printed here would be wrong for
/// most rows, and a suggested number is one an operator will take.
fn name_missing_semantic_threshold(
    validator: &Validator,
    value: &Value,
    err: SchemaError,
) -> SchemaError {
    let Some(fields) = value.as_object() else {
        return err;
    };
    if fields.get("kind").and_then(Value::as_str) != Some("semantic") {
        return err;
    }
    let listed = |examples: &str| {
        fields
            .get(examples)
            .and_then(Value::as_array)
            .is_some_and(|list| !list.is_empty())
    };
    let missing: Vec<&str> = [
        ("deny_examples", "deny_threshold"),
        ("allow_examples", "allow_threshold"),
    ]
    .into_iter()
    .filter(|(examples, threshold)| listed(examples) && !fields.contains_key(*threshold))
    .map(|(_, threshold)| threshold)
    .collect();
    if missing.is_empty() {
        return err;
    }
    let mut probe = value.clone();
    if let Some(fields) = probe.as_object_mut() {
        for threshold in &missing {
            fields.insert((*threshold).to_string(), json!(0.5));
        }
    }
    if validate(validator, &probe).is_err() {
        return err;
    }
    SchemaError {
        path: err.path,
        message: format!(
            "{} required: a similarity threshold has no portable default, \
             because cosine scores are not comparable across embedding \
             models. Measure one against `embedding_model` on your own \
             traffic and set it explicitly.",
            missing
                .iter()
                .map(|threshold| format!("`{threshold}`"))
                .collect::<Vec<_>>()
                .join(" and "),
        ),
    }
}

pub fn validate_cache_policy(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.cache_policy, value)
}

pub fn validate_pricing(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.pricing, value)
}

pub fn validate_observability_exporter(value: &Value) -> Result<(), SchemaError> {
    match validate(&SCHEMAS.observability_exporter, value) {
        Ok(()) => {
            validate_exporter_sse_debug(value)?;
            validate_exporter_sampling(value)
        }
        Err(err) => Err(name_unknown_fields(
            "observability_exporter",
            &SCHEMAS.observability_exporter,
            value,
            err,
        )),
    }
}

/// Replace a `oneOf` rejection with the unknown field names behind it.
///
/// `jsonschema` collapses every branch failure of a `oneOf` into one
/// root-level "not valid under any of the schemas" — true, but naming no
/// field, and a guardrail or exporter document IS a `oneOf`, so its most
/// ordinary write-path error (a typo) arrives unreadable. The known field
/// names come from the schemas used by [`unknown_field_paths`].
///
/// Same discipline as [`validate_model`]: the names replace the message only
/// when they are the WHOLE story. The document is re-validated with exactly
/// those fields removed, and one that also violates something else keeps the
/// original error, which points at the other problem. Only field NAMES are
/// added, never instance values, so the masking contract in [`validate`]
/// holds.
fn name_unknown_fields(
    resource: &str,
    validator: &Validator,
    value: &Value,
    err: SchemaError,
) -> SchemaError {
    let unknown = unknown_field_paths(resource, value);
    if unknown.is_empty() {
        return err;
    }
    let mut probe = value.clone();
    for path in &unknown {
        remove_path(&mut probe, path);
    }
    if validate(validator, &probe).is_err() {
        return err;
    }
    SchemaError {
        path: err.path,
        message: format!(
            "unknown field(s): {}",
            unknown
                .iter()
                .map(|path| format!("`{path}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Remove one dotted path produced by [`unknown_field_paths`] from a
/// document; a numeric segment indexes into an array.
fn remove_path(value: &mut Value, path: &str) {
    let mut segments = path.split('.').peekable();
    let mut node = value;
    while let Some(segment) = segments.next() {
        if segments.peek().is_none() {
            if let Some(fields) = node.as_object_mut() {
                fields.shift_remove(segment);
            }
            return;
        }
        node = match (node, segment.parse::<usize>()) {
            (Value::Array(items), Ok(index)) => match items.get_mut(index) {
                Some(item) => item,
                None => return,
            },
            (Value::Object(fields), _) => match fields.get_mut(segment) {
                Some(field) => field,
                None => return,
            },
            _ => return,
        };
    }
}

pub fn validate_rate_limit_policy(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.rate_limit_policy, value)
}

pub fn validate_guardrail_attachment(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.guardrail_attachment, value)
}

pub fn validate_mcp_server(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.mcp_server, value)
}

pub fn validate_a2a_agent(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.a2a_agent, value)
}

pub fn validate_mcp_policy(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.mcp_policy, value)
}

pub fn validate_oidc_provider(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.oidc_provider, value)
}

pub fn validate_claim_mapping(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.claim_mapping, value)
}

pub fn validate_passthrough_route(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.passthrough_route, value)
}

// ---- lenient variants (etcd snapshot loader only, issue #871) ----
//
// Unknown fields pass; every other constraint still applies. The loader
// pairs these with `serde_ignored` so tolerated fields are collected and
// reported as partially compatible rather than silently dropped.

pub fn validate_model_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.model, value)
}

pub fn validate_apikey_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.apikey, value)
}

pub fn validate_provider_key_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.provider_key, value)
}

pub fn validate_guardrail_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.guardrail, value)
        .map_err(|err| name_missing_semantic_threshold(&LENIENT_SCHEMAS.guardrail, value, err))
}

pub fn validate_cache_policy_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.cache_policy, value)
}

pub fn validate_pricing_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.pricing, value)
}

pub fn validate_team(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.team, value)
}

pub fn validate_team_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.team, value)
}

pub fn validate_user(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.user, value)
}

pub fn validate_user_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.user, value)
}

pub fn validate_budget(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.budget, value)
}

pub fn validate_budget_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.budget, value)
}

pub fn validate_budget_policy(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.budget_policy, value)
}

pub fn validate_budget_policy_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.budget_policy, value)
}

pub fn validate_usage_accounting(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.usage_accounting, value)
}

pub fn validate_usage_accounting_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.usage_accounting, value)
}

pub fn validate_id_signing_key(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.id_signing_key, value)
}

pub fn validate_id_signing_key_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.id_signing_key, value)
}

pub fn validate_observability_exporter_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.observability_exporter, value)?;
    validate_exporter_sse_debug(value)
}

/// Write path only: a stored exporter with a rule that selects nothing, or
/// one its rate makes pointless, still loads.
fn validate_exporter_sampling(value: &Value) -> Result<(), SchemaError> {
    use super::observability_exporter::{ExporterKind, ObservabilityExporter};
    let invalid = |message: String| SchemaError {
        path: "/".to_owned(),
        message,
    };
    let exporter: ObservabilityExporter =
        serde_json::from_value(value.clone()).map_err(|err| invalid(err.to_string()))?;
    let ExporterKind::OtlpHttp(config) = &exporter.kind else {
        return Ok(());
    };
    config
        .validate_sampling()
        .map_err(|(path, message)| SchemaError {
            path: path.to_owned(),
            message,
        })
}

fn validate_exporter_sse_debug(value: &Value) -> Result<(), SchemaError> {
    let Some(block) = value.get("sse_debug").filter(|block| !block.is_null()) else {
        return Ok(());
    };
    let err = |message: String| SchemaError {
        path: "/sse_debug".to_string(),
        message,
    };
    let debug: super::SseDebug = serde_json::from_value(block.clone())
        .map_err(|_| err("invalid SSE debug configuration".to_string()))?;
    debug.validate().map_err(err)
}

pub fn validate_rate_limit_policy_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.rate_limit_policy, value)
}

pub fn validate_guardrail_attachment_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.guardrail_attachment, value)
}

pub fn validate_mcp_server_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.mcp_server, value)
}

pub fn validate_a2a_agent_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.a2a_agent, value)
}

pub fn validate_mcp_policy_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.mcp_policy, value)
}

pub fn validate_secret_store(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.secret_store, value)
}

pub fn validate_secret_store_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.secret_store, value)
}

pub fn validate_oidc_provider_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.oidc_provider, value)
}

pub fn validate_claim_mapping_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.claim_mapping, value)
}

pub fn validate_passthrough_route_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.passthrough_route, value)
}

pub fn validate_mcp_auth_settings(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.mcp_auth_settings, value)
}

pub fn validate_mcp_auth_settings_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.mcp_auth_settings, value)
}

/// Build a resource's canonical JSON Schema from its struct via `schemars`,
/// the single source of field shapes and per-field constraints.
///
/// `nullable_options` controls schemars' `Option<T>` representation: `false`
/// keeps optional fields plain-but-absent (`type: string`), matching the wire
/// shape of resources that never receive an explicit `null` (cp-api omits
/// unset fields); `true` keeps the default nullable form (`type: [string,
/// null]`) for resources whose schema deliberately accepts `null` (e.g.
/// ApiKey `team_id`/`user_id`).
///
/// Both the runtime validators in [`Schemas::compile`] and the `dump-schema`
/// binary that emits `schemas/resources/*.json` build from these producers, so
/// the published schema and the enforced schema are the same object by
/// construction — no hand-maintained second copy to drift.
fn struct_root_schema<T: schemars::JsonSchema>(nullable_options: bool) -> Value {
    use schemars::gen::{SchemaGenerator, SchemaSettings};

    let settings = SchemaSettings::draft07().with(|s| {
        s.option_add_null_type = nullable_options;
    });
    let root = SchemaGenerator::new(settings).into_root_schema_for::<T>();
    serde_json::to_value(root).expect("resource schema serializes to JSON")
}

/// Canonical JSON Schema for the `model` resource: the [`Model`] struct plus
/// the one cross-field invariant `schemars` cannot express
/// ([`super::model::model_one_of`] — the direct/routing/ensemble XOR).
/// `strict` picks the write-path variant that additionally forbids the
/// per-kind dead knobs ([`super::model::model_one_of_strict`]); the
/// lenient read path keeps the base XOR so stored rows load (and strip)
/// rather than drop.
///
/// [`Model`]: crate::models::Model
pub fn model_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::Model>(false);
    if strict {
        super::tags::constrain_tags_property(&mut schema);
    }
    let one_of = if strict {
        super::model::model_one_of_strict()
    } else {
        super::model::model_one_of()
    };
    schema
        .as_object_mut()
        .expect("model root schema is a JSON object")
        .insert("oneOf".to_string(), one_of);
    // `OnEmbeddingFailure` is `#[serde(untagged)]` with an object variant
    // (`{ "target": … }`): serde buffers untagged content and silently
    // swallows unknown fields inside it, invisible to the write path's
    // serde step and to `serde_ignored` alike. The schema closure is
    // therefore the write path's only guard — and, once the read pass
    // opens it, what `unknown_field_paths` reads to keep the loader's
    // tolerance from being silent.
    if let Some(any_of) = schema
        .get_mut("definitions")
        .and_then(|d| d.get_mut("OnEmbeddingFailure"))
        .and_then(|b| b.get_mut("anyOf"))
        .and_then(Value::as_array_mut)
    {
        for branch in any_of.iter_mut() {
            if branch.get("type").and_then(Value::as_str) == Some("object") {
                if let Some(obj) = branch.as_object_mut() {
                    obj.insert("additionalProperties".to_string(), json!(false));
                    require_name_or_id(obj, "target", "target_id");
                }
            }
        }
    }
    // Every place a model document points at ANOTHER model accepts the
    // reference as a name or as a resource id. Applied to both contracts:
    // these fields were required on the read path too, so relaxing only the
    // write path would leave a stored id-only reference dropping its row.
    apply_model_ref_alternatives(&mut schema);
    apply_effort_mapping_tokens(&mut schema, strict);
    schema
}

/// State `effort_mapping`'s reserved forms on both contracts: a `null` value
/// ("send this request with no effort field at all") and the empty-string
/// key that stands for a request setting no effort in the first place.
///
/// `schemars` renders a map from its value type alone, so it cannot say
/// that those two may not be combined — and `"": null` asks to remove a
/// field the request never set, a rule that can never do anything. Pinning
/// that one key to a string rejects the pair outright instead of storing a
/// rule nothing reads.
fn apply_effort_mapping_tokens(schema: &mut Value, strict: bool) {
    let node = schema
        .pointer_mut("/properties/effort_mapping")
        .and_then(Value::as_object_mut)
        .expect("model schema declares effort_mapping");
    // An empty target value is refused on the write path only. It asks to
    // send an effort the gateway itself reads back as "no effort set", so
    // it is another rule that can never mean what it says — but `minLength`
    // on the read schema would delete a stored row that carries one, and a
    // row is worth more than the knob. `minLength` ignores a `null`, so the
    // removal form is unaffected.
    let value_schema = if strict {
        json!({"type": ["string", "null"], "minLength": 1})
    } else {
        json!({"type": ["string", "null"]})
    };
    node.insert("additionalProperties".to_string(), value_schema);
    let mut not_set_key = json!({
        "description": "The entry for a request that sets no reasoning effort. Its value is sent upstream in place of the missing one, and may not be `null` — a request that sets no effort has no field to remove.",
        "type": "string"
    });
    if strict {
        not_set_key["minLength"] = json!(1);
    }
    node.insert("properties".to_string(), json!({"": not_set_key}));
}

/// Every `(type, name field, id field)` a model reference is written as.
///
/// One table, applied by [`apply_model_ref_alternatives`] to whatever
/// schema carries the type — the resource root schemas here, and the
/// standalone nested-type files `dump-schema` publishes beside them.
/// Without it those files would say a routing target requires no fields
/// at all, which is not the contract the enforced copy states.
///
/// The `kind: semantic` guardrail's embedder is not here: it lives in a
/// `oneOf` branch rather than a named type, and it is required on the
/// write path only (see [`guardrail_root_schema`]).
pub const MODEL_REF_TYPES: &[(&str, &str, &str)] = &[
    ("RoutingTarget", "model", "model_id"),
    ("PanelMember", "model", "model_id"),
    ("Judge", "model", "model_id"),
    ("SemanticRoute", "target", "target_id"),
    ("Semantic", "embedding_model", "embedding_model_id"),
    ("Semantic", "default", "default_id"),
    (
        "SemanticCacheConfig",
        "embedding_model",
        "embedding_model_id",
    ),
];

/// Every id-form model-reference FIELD, wherever it appears.
///
/// Distinct from [`MODEL_REF_TYPES`], which is keyed by the type carrying
/// the pair: two of these sit somewhere no named type covers — a cache
/// policy's `applies_to_model_id` on the resource root, and the
/// `kind: semantic` guardrail's `embedding_model_id` inside a `oneOf`
/// branch.
const MODEL_REF_ID_FIELDS: &[&str] = &[
    "model_id",
    "target_id",
    "embedding_model_id",
    "default_id",
    "applies_to_model_id",
];

/// Let every [`MODEL_REF_ID_FIELDS`] property accept an explicit `null`,
/// at any depth.
///
/// A producer that spells "no id here" as `null` rather than by omitting
/// the key must mean the same thing — the reference falls back to its
/// name — and it does at the type level, where serde reads `null` into
/// `None`. The schema is what decides whether serde ever sees the
/// document: these resources render `Option` WITHOUT the null type
/// (`struct_root_schema(false)`), so an explicit `null` would fail
/// validation and the loader would skip the whole row. `api_key`, which
/// renders with it, already accepts `null` on `allowed_model_ids` — this
/// keeps the id form answering to `null` the same way on every resource
/// rather than only on the one that happens to render nullably.
fn allow_null_on_model_ref_ids(schema: &mut Value) {
    match schema {
        Value::Object(map) => {
            if let Some(Value::Object(properties)) = map.get_mut("properties") {
                for field in MODEL_REF_ID_FIELDS {
                    let Some(Value::Object(property)) = properties.get_mut(*field) else {
                        continue;
                    };
                    // A property whose whole schema is a `type` is not a
                    // DECLARATION, it is the pin inside a requiredness
                    // clause ([`require_name_or_id`]), which exists to
                    // reject exactly the `null` this would let through.
                    // A real declaration always carries its description
                    // and length bound beside the type.
                    if property.len() == 1 {
                        continue;
                    }
                    if property.get("type") == Some(&json!("string")) {
                        property.insert("type".to_string(), json!(["string", "null"]));
                    }
                }
            }
            for child in map.values_mut() {
                allow_null_on_model_ref_ids(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                allow_null_on_model_ref_ids(item);
            }
        }
        _ => {}
    }
}

/// Turn every [`MODEL_REF_TYPES`] entry `schema` carries into a "name or
/// id" alternative — whether the type is the schema's ROOT (a standalone
/// nested-type file) or one of its `definitions`. Types the schema does
/// not carry are skipped. Also widens every id field to accept `null`
/// (see [`allow_null_on_model_ref_ids`]).
pub fn apply_model_ref_alternatives(schema: &mut Value) {
    allow_null_on_model_ref_ids(schema);
    let root_title = schema
        .get("title")
        .and_then(Value::as_str)
        .map(str::to_owned);
    for (type_name, name, id) in MODEL_REF_TYPES {
        if root_title.as_deref() == Some(*type_name) {
            if let Some(root) = schema.as_object_mut() {
                require_name_or_id(root, name, id);
            }
        }
        if let Some(node) = schema
            .pointer_mut(&format!("/definitions/{type_name}"))
            .and_then(Value::as_object_mut)
        {
            require_name_or_id(node, name, id);
        }
    }
    if root_title.as_deref() == Some("Semantic") {
        if let Some(root) = schema.as_object_mut() {
            split_semantic_modes(root);
        }
    }
    if let Some(node) = schema
        .pointer_mut("/definitions/Semantic")
        .and_then(Value::as_object_mut)
    {
        split_semantic_modes(node);
    }
    // Not a name-or-id pair of one model, but the same shape of rule: the
    // inline Provider Key is required only when no direct model is named.
    if let Some(node) = schema
        .pointer_mut("/definitions/SemanticClassifier")
        .and_then(Value::as_object_mut)
    {
        require_name_or_id(node, "provider_key_id", "model_id");
    }
}

/// State what each of a semantic router's two decision modes requires and
/// refuses. `schemars` renders the struct both modes share, so every
/// mode-specific field comes out optional; this puts the requirements back
/// behind an `if classifier` / `else`.
///
/// Embedding mode (no `classifier`) keeps exactly the contract it always
/// had: an embedding model under either spelling, `match`, and `examples`
/// on every route. The name-or-id clause for the embedding model, which
/// [`apply_model_ref_alternatives`] has just added unconditionally, is
/// moved into that branch.
///
/// Classifier mode refuses every embedding-only knob rather than ignoring
/// it — a knob that is accepted and never read looks configured — and
/// requires the `description` the decision model reads. No route name is
/// reserved: the decision model chooses among exactly the configured
/// routes, and a catch-all is a route the operator configures. An explicit
/// `null` `embedding_model_id` means "no id", as it does everywhere else,
/// so it is not refused.
///
/// Applied to both validator sets alike: a classifier row carrying an
/// embedding knob is not a row an older build wrote, so there is nothing
/// to keep loading.
fn split_semantic_modes(node: &mut serde_json::Map<String, Value>) {
    let embedder_clause = json!({
        "anyOf": [
            {"required": ["embedding_model"], "properties": {"embedding_model": {"type": "string"}}},
            {"required": ["embedding_model_id"], "properties": {"embedding_model_id": {"type": "string"}}},
        ]
    });
    if let Some(list) = node.get_mut("allOf").and_then(Value::as_array_mut) {
        list.retain(|clause| *clause != embedder_clause);
        if list.is_empty() {
            node.shift_remove("allOf");
        }
    }
    let modes = json!({
        "if": {"required": ["classifier"], "properties": {"classifier": {"type": "object"}}},
        "then": {
            "not": {"anyOf": [
                {"required": ["embedding_model"]},
                {"required": ["embedding_model_id"], "properties": {"embedding_model_id": {"type": "string"}}},
                {"required": ["embedding_timeout_ms"]},
                {"required": ["on_embedding_failure"]},
                {"required": ["match"]}
            ]},
            "properties": {"routes": {"items": {
                "required": ["description"],
                "not": {"anyOf": [
                    {"required": ["examples"]},
                    {"required": ["threshold"]}
                ]}
            }}},
            "if": {"properties": {"classifier": {"properties": {
                "type": {"const": super::ClassifierType::GeminiDecision}
            }}}},
            "then": {"properties": {
                "classifier": {
                    "required": ["model_id"],
                    "properties": {"model_id": {"type": "string"}}
                },
                "routes": {"minItems": 2, "maxItems": 254}
            }}
        },
        "else": {
            "allOf": [embedder_clause],
            "required": ["match"],
            "properties": {
                "match": {"type": "object"},
                "routes": {"items": {"required": ["examples"]}}
            }
        }
    });
    match node.get_mut("allOf").and_then(Value::as_array_mut) {
        Some(list) => list.push(modes),
        None => {
            node.insert("allOf".to_string(), json!([modes]));
        }
    }
}

/// Canonical JSON Schema for the `api_key` resource, derived from the
/// [`ApiKey`](crate::models::ApiKey) struct. Uses the default nullable
/// `Option` representation so `team_id`/`user_id` keep accepting an explicit
/// `null` (cp-api sends `null` to clear team/owner), matching the resource's
/// wire contract.
pub fn apikey_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::ApiKey>(true);
    if strict {
        super::tags::constrain_tags_property(&mut schema);
        require_mcp_tool_ref(&mut schema);
        let access = schema
            .pointer_mut("/definitions/McpAccess")
            .expect("api_key schema defines McpAccess");
        require_property(access, "allow");
        insert_all_of(access, vec![require_name_form_beside_ids("deny", "array")]);
        insert_all_of(
            &mut schema,
            vec![require_name_form_beside_ids("mcp_rate_limits", "object")],
        );
    }
    schema
}

/// The write-path shape of one [`McpToolRef`](crate::models::McpToolRef)
/// entry: both halves present and non-empty.
///
/// It lives here rather than on the type because the runtime loader must
/// keep DESERIALIZING a malformed entry — a row it cannot deserialize is
/// skipped whole, and for an `api_key` that means the key stops
/// authenticating every kind of traffic rather than merely losing MCP
/// access. The write path still refuses to guess.
fn require_mcp_tool_ref(schema: &mut Value) {
    let Some(def) = schema.pointer_mut("/definitions/McpToolRef") else {
        return;
    };
    for field in ["server_id", "tool"] {
        require_property(def, field);
        if let Some(property) = def.pointer_mut(&format!("/properties/{field}")) {
            let property = property
                .as_object_mut()
                .expect("McpToolRef property is a JSON object");
            property.insert("minLength".to_string(), json!(1));
            // The `#[serde(default)]` the loader needs renders as
            // `default: ""`, which beside `minLength: 1` is a value this
            // very schema refuses — a form generator that honours defaults
            // would pre-fill a field and then fail to save it. The lenient
            // set keeps the annotation, where it is the truth about what
            // the loader does with an omitted half.
            property.shift_remove("default");
        }
    }
}

/// A subschema requiring `<name_field>` whenever the id spelling that
/// shadows it, `<name_field>_ids` (or `<name_field>_by_id` for a map), is
/// written as a real value.
///
/// The id spelling is invisible to a gateway one release behind the
/// control plane, and the name spelling is the only thing such a gateway
/// can read. Left optional, a control plane could write a deny — or a
/// per-server limit — that simply does not exist on that gateway for the
/// length of the upgrade window: a restriction failing OPEN, silently.
/// Requiring the pair keeps the older reading conservative and unchanged,
/// the same reason `allow` is required outright.
///
/// The `type` guard matters: `required` alone would also fire on an
/// explicit `null`, which means the same as omitting the field.
fn require_name_form_beside_ids(name_field: &str, id_type: &str) -> Value {
    let id_field = match id_type {
        "object" => format!("{name_field}_by_id"),
        _ => format!("{name_field}_ids"),
    };
    json!({
        "if": {
            "required": [id_field],
            "properties": { id_field: { "type": id_type } }
        },
        "then": { "required": [name_field] }
    })
}

/// Append `subschemas` to a schema node's `allOf`, creating it when absent.
/// Never overwrites: a producer may inject more than one overlay, and
/// `close_unknown_fields` deliberately does not descend into them.
fn insert_all_of(schema: &mut Value, subschemas: Vec<Value>) {
    let obj = schema
        .as_object_mut()
        .expect("schema fragment is a JSON object");
    match obj.get_mut("allOf").and_then(Value::as_array_mut) {
        Some(list) => list.extend(subschemas),
        None => {
            obj.insert("allOf".to_string(), Value::Array(subschemas));
        }
    }
}

/// Add `name` to a schema object's `required` list, creating the list
/// when absent. Used for fields the WRITE path must see spelled out
/// while the runtime loader defaults them — a stale row has to keep
/// loading, but a new one must not acquire its meaning by omission.
fn require_property(schema: &mut Value, name: &str) {
    let obj = schema
        .as_object_mut()
        .expect("schema fragment is a JSON object");
    match obj.get_mut("required").and_then(Value::as_array_mut) {
        Some(list) => {
            if !list.iter().any(|v| v.as_str() == Some(name)) {
                list.push(json!(name));
            }
        }
        None => {
            obj.insert("required".to_string(), json!([name]));
        }
    }
}

/// [`require_property`] for a `oneOf` branch already borrowed as its object
/// map.
fn require_branch_property(branch: &mut serde_json::Map<String, Value>, name: &str) {
    match branch.get_mut("required").and_then(Value::as_array_mut) {
        Some(list) => {
            if !list.iter().any(|v| v.as_str() == Some(name)) {
                list.push(json!(name));
            }
        }
        None => {
            branch.insert("required".to_string(), json!([name]));
        }
    }
}

/// Turn a required model-reference field into a "name **or** id" pair.
///
/// Every document that points at a Model may name it by display name or by
/// resource id ([`crate::models::resolve_model_ref`]). Requiredness moves
/// off the name alone and onto the alternative: `name` is dropped from
/// `required` and an `allOf` member `{"anyOf": [{"required": [name]},
/// {"required": [id]}]}` is added, so a document naming the model either
/// way validates while one naming it NEITHER way is rejected exactly as a
/// missing name was.
///
/// Appends to `allOf` rather than replacing it — the `semantic` guardrail
/// branch already carries threshold rules there, and one object can need
/// two alternatives (a semantic router names both an embedding model and a
/// default).
fn require_name_or_id(node: &mut serde_json::Map<String, Value>, name: &str, id: &str) {
    if let Some(list) = node.get_mut("required").and_then(Value::as_array_mut) {
        list.retain(|v| v.as_str() != Some(name));
        if list.is_empty() {
            node.shift_remove("required");
        }
    }
    // Each branch pins its field to a STRING, not merely to being
    // present: `required` in JSON Schema is satisfied by a key whose
    // value is `null`, and the id fields accept `null` (see
    // `allow_null_on_model_ref_ids`). Without the type, `{"model_id":
    // null}` — which names no model at all — would validate.
    let clause = json!({
        "anyOf": [
            {"required": [name], "properties": {name: {"type": "string"}}},
            {"required": [id], "properties": {id: {"type": "string"}}},
        ]
    });
    match node.get_mut("allOf").and_then(Value::as_array_mut) {
        Some(list) => list.push(clause),
        None => {
            node.insert("allOf".to_string(), json!([clause]));
        }
    }
}

/// Canonical JSON Schema for the `provider_key` resource, derived from the
/// [`ProviderKey`](crate::models::ProviderKey) struct. Uses the nullable
/// `Option` representation (`true`): `TelemetryTags` carries fields cp-api
/// sends as explicit `null` (`branded_provider`/`pk_label`/`byo_label`), and
/// keeping all optionals nullable matches the resource's wire contract.
pub fn provider_key_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::ProviderKey>(true);
    if strict {
        super::tags::constrain_tags_property(&mut schema);
    }
    // `schemars` annotates `IpAddr` with `format: "ip"`, which nothing
    // validates: `format` is an annotation in draft-07 and the compiled
    // validators do not opt into checking it. Without a constraint the
    // gate passes a hostname through and the row then dies at
    // deserialization — where the whole Provider Key is skipped, taking
    // every Model that references it with it. This charset is a superset
    // of every address `IpAddr` parses, so it rejects nothing valid; what
    // it catches is the mistake operators actually make, a hostname or a
    // URL written where the address goes. The exact grammar (octet
    // ranges, group counts) stays with the decoder.
    //
    // `minItems` because an empty list is a written override that
    // overrides nothing — the field is omitted to mean "resolve normally".
    // Duplicates are deliberately allowed: a repeated address costs one
    // wasted connect attempt and nothing else, and leaving it out is one
    // fewer rule for the control plane to mirror exactly.
    let properties = schema
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .expect("provider_key schema has properties");
    // The default is omitted when serializing the resource.
    properties
        .get_mut("azure_cohere")
        .expect("provider_key schema declares azure_cohere")["default"] = json!(false);
    let resolve_addresses = properties
        .get_mut("resolve_addresses")
        .and_then(Value::as_object_mut)
        .expect("provider_key schema declares resolve_addresses");
    resolve_addresses.insert("minItems".to_string(), json!(1));
    resolve_addresses
        .get_mut("items")
        .and_then(Value::as_object_mut)
        .expect("resolve_addresses declares its item schema")
        .insert("pattern".to_string(), json!("^[0-9A-Fa-f:.]+$"));
    // The default is omitted when serializing the resource.
    schema
        .pointer_mut("/definitions/RequestOverrides/properties/drop_params")
        .expect("provider_key schema declares request.drop_params")["default"] = json!([]);
    schema
}

/// Canonical JSON Schema for the `mcp_server` resource, derived from the
/// [`McpServer`](crate::models::McpServer) struct. Uses the nullable `Option`
/// representation (`true`) so the optional fields (`secret`, `client_id`,
/// `token_url`, `scopes`, `timeout_ms`) accept an explicit `null` as well as
/// being absent, matching the resource's wire contract. The `transport` /
/// `auth_type` closed sets come from the
/// [`McpTransport`](crate::models::McpTransport) /
/// [`McpAuthType`](crate::models::McpAuthType) enums. The per-`auth_type`
/// credential coupling, and the openapi-only `spec`/`api_key_header` fields, are
/// injected here as an `allOf` of `if`/`then` subschemas (see
/// [`super::mcp_server::mcp_server_credential_coupling`]) so every configuration
/// path enforces them.
///
/// `strict` additionally forbids a `*` in the label
/// ([`NAME_PATTERN_STRICT`](super::mcp_server::NAME_PATTERN_STRICT), whose
/// doc has the mechanism): the name is pasted into the
/// `<server>__<tool>` glob patterns every name-form MCP grant, deny and
/// anonymous ceiling is written as, and a `*` in it makes them either
/// wider than written (`gh*__read` also covers `ghost__read`) or empty
/// (`gh*__*` carries two `*`, which matches nothing). The read schema is
/// deliberately left alone: a stored row that already carries a `*` must
/// keep loading on every gateway, since a read-path tightening drops the
/// row instead of the character.
pub fn mcp_server_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::McpServer>(true);
    schema
        .as_object_mut()
        .expect("mcp server root schema is a JSON object")
        .insert(
            "allOf".to_string(),
            super::mcp_server::mcp_server_credential_coupling(),
        );
    if strict {
        let name = schema
            .pointer_mut("/properties/name")
            .and_then(Value::as_object_mut)
            .expect("mcp server schema declares `name`");
        name.insert(
            "pattern".to_string(),
            json!(super::mcp_server::NAME_PATTERN_STRICT),
        );
    }
    if let Some(Value::Object(defs)) = schema.get_mut("definitions") {
        title_single_value_enum_variants(
            defs,
            "McpAuthType",
            &[
                ("none", "No authentication"),
                ("bearer", "Bearer token"),
                ("api_key", "API key"),
                ("oauth2", "OAuth 2.0 client credentials"),
                ("oauth_delegate", "Delegated OAuth (caller's own token)"),
                (
                    "oauth2_token_exchange",
                    "OAuth 2.0 token exchange on behalf of the caller",
                ),
                (
                    "oauth2_authorization_code",
                    "OAuth 2.0 authorization code flow, per user",
                ),
            ],
        );
        title_single_value_enum_variants(
            defs,
            "McpTokenExchangeProfile",
            &[("entra_obo", "Microsoft Entra ID On-Behalf-Of")],
        );
        title_single_value_enum_variants(
            defs,
            "McpTransport",
            &[("streamable_http", "Streamable HTTP")],
        );
        title_single_value_enum_variants(
            defs,
            "McpServerType",
            &[
                ("mcp", "Upstream MCP server"),
                ("openapi", "REST API described by an OpenAPI document"),
            ],
        );
    }
    schema
}

/// Canonical JSON Schema for the `a2a_agent` resource, derived from the
/// [`A2aAgent`](crate::models::A2aAgent) struct.
pub fn a2a_agent_root_schema() -> Value {
    let mut schema = struct_root_schema::<crate::models::A2aAgent>(true);
    schema
        .as_object_mut()
        .expect("a2a agent root schema is a JSON object")
        .insert(
            "allOf".to_string(),
            super::a2a_agent::a2a_agent_credential_coupling(),
        );
    if let Some(Value::Object(defs)) = schema.get_mut("definitions") {
        title_single_value_enum_variants(
            defs,
            "A2aAuthType",
            &[
                ("none", "No authentication"),
                ("bearer", "Bearer token"),
                ("api_key", "API key"),
            ],
        );
        title_single_value_enum_variants(
            defs,
            "A2aProtocolVersion",
            &[("1.0", "A2A 1.0"), ("0.3", "A2A 0.3")],
        );
    }
    schema
}

fn title_single_value_enum_variants(
    defs: &mut serde_json::Map<String, Value>,
    schema_name: &str,
    titles: &[(&str, &str)],
) {
    let Some(Value::Array(branches)) = defs.get_mut(schema_name).and_then(|d| d.get_mut("oneOf"))
    else {
        return;
    };
    for branch in branches.iter_mut() {
        let Some(branch) = branch.as_object_mut() else {
            continue;
        };
        let Some(value) = branch
            .get("enum")
            .and_then(|v| v.as_array())
            .and_then(|values| values.first())
            .and_then(|v| v.as_str())
        else {
            continue;
        };
        if let Some((_, title)) = titles.iter().find(|(expected, _)| *expected == value) {
            branch
                .entry("title".to_string())
                .or_insert_with(|| Value::String((*title).to_string()));
        }
    }
}

/// Canonical JSON Schema for the `oidc_provider` resource, derived from the
/// [`OidcProvider`](crate::models::OidcProvider) struct. Uses the
/// plain-but-absent `Option` representation (`false`): the control plane
/// omits unset fields (`jwks_uri`, `bound_claims`) rather than sending an
/// explicit `null`.
///
/// Only `name` is required here. Which of `issuer` / `audiences` /
/// `jwks_uri` a provider must or must not carry depends on its
/// verification mode — which the presence of `hmac_secret` derives — and
/// the secret's floor is a count of UTF-8 bytes rather than of the
/// characters `minLength` measures. Both live in
/// [`OidcProvider::validate_semantics`], applied by the loader and the
/// file source after parse, exactly as the rate-limit policy's tree caps
/// are.
///
/// [`OidcProvider::validate_semantics`]: crate::models::OidcProvider::validate_semantics
pub fn oidc_provider_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::OidcProvider>(false);
    if strict {
        super::tags::constrain_tag_claims_property(&mut schema);
    }
    // schemars does not propagate the `#[schemars(length(min = 1))]` on
    // the `BoundClaimExpect::Any(Vec<String>)` variant into the untagged
    // enum's array branch, so the generated schema would accept an empty
    // `bound_claims` value list. Re-assert `minItems: 1` to match the
    // model's non-empty contract.
    if let Some(any_of) = schema
        .get_mut("definitions")
        .and_then(|d| d.get_mut("BoundClaimExpect"))
        .and_then(|b| b.get_mut("anyOf"))
        .and_then(Value::as_array_mut)
    {
        for branch in any_of.iter_mut() {
            if branch.get("type").and_then(Value::as_str) == Some("array") {
                if let Some(obj) = branch.as_object_mut() {
                    obj.insert("minItems".to_string(), json!(1));
                }
            }
        }
    }
    schema
}

/// Canonical JSON Schema for the `claim_mapping` resource, derived from
/// the [`ClaimMapping`](crate::models::ClaimMapping) struct. Uses the
/// plain-but-absent `Option` representation (`false`): the resource has
/// no nullable fields, only defaults omitted when unset.
pub fn claim_mapping_root_schema() -> Value {
    let mut schema = struct_root_schema::<crate::models::ClaimMapping>(false);
    // `priority` has a stable runtime default of 0, but schemars drops
    // the `default` keyword for fields whose default value is skipped
    // on serialization (`skip_serializing_if = "is_zero"`). Re-assert
    // it so API consumers can discover the behavior from the contract,
    // matching the `enabled: true` default the derive does emit.
    if let Some(priority) = schema
        .get_mut("properties")
        .and_then(|p| p.get_mut("priority"))
        .and_then(Value::as_object_mut)
    {
        priority.insert("default".to_string(), json!(0));
    }
    schema
}

/// Canonical JSON Schema for the `passthrough_route` resource, derived from
/// the [`PassthroughRoute`](crate::models::PassthroughRoute) struct. Uses the
/// nullable `Option` representation (`true`) so unset optional fields accept
/// an explicit `null` as well as being absent. The `auth_mode` /
/// `credential_mode` closed sets come from their enums; every
/// cross-field invariant (match dimensions, target shape, per-mode required
/// companions) is injected as an `allOf` (see
/// [`super::passthrough_route::passthrough_route_coupling`]) so the
/// published write contract and the lenient loader enforce the same coupling.
pub fn passthrough_route_root_schema() -> Value {
    let mut schema = struct_root_schema::<crate::models::PassthroughRoute>(true);
    schema
        .as_object_mut()
        .expect("passthrough route root schema is a JSON object")
        .insert(
            "allOf".to_string(),
            super::passthrough_route::passthrough_route_coupling(),
        );
    if let Some(Value::Object(defs)) = schema.get_mut("definitions") {
        title_single_value_enum_variants(
            defs,
            "PassthroughAuthMode",
            &[
                ("gateway_key", "Standard gateway credential"),
                ("header_key", "Gateway credential in a dedicated header"),
                ("anonymous", "Anonymous (bound principal)"),
            ],
        );
        title_single_value_enum_variants(
            defs,
            "PassthroughCredentialMode",
            &[
                ("inject", "Inject the ProviderKey secret"),
                ("forward_client", "Forward the caller's own credential"),
            ],
        );
    }
    schema
}

/// Canonical JSON Schema for the `mcp_auth_settings` resource, derived
/// from the [`McpAuthSettings`](crate::models::McpAuthSettings) struct.
/// Both settings it carries (`resource_url` for OAuth discovery,
/// `anonymous` for credential-less access) are optional, and each is
/// self-contained — no cross-field coupling to inject.
/// The singleton-per-environment invariant is enforced by the writers
/// (cp-api keys the row by the environment id; the resources file
/// rejects duplicates at load) and, at read time, by the resolvers
/// failing closed — not by the document schema.
///
/// The resource renders its `Option` fields non-nullable, but
/// `anonymous.server_ids` accepts an explicit `null` on BOTH paths: the
/// control plane clears the id spelling by writing one, and the read
/// schema refusing it would drop the whole row — taking the OAuth
/// discovery surface down along with anonymous access.
///
/// `servers` stays required beside it on both paths, which is stricter
/// than the "write the name form beside the id form" guard the other MCP
/// id spellings carry: a gateway one release behind the control plane
/// reads the name form only, and an anonymous ceiling it cannot read at
/// all is one it does not apply.
pub fn mcp_auth_settings_root_schema() -> Value {
    let mut schema = struct_root_schema::<crate::models::McpAuthSettings>(false);
    // `expect`, not a silent `if let`: a pointer that quietly stops
    // matching would drop `null` out of the READ schema, and the loader
    // skips a row it cannot validate — taking the OAuth discovery
    // surface down with anonymous access, which is the outcome this
    // patch exists to prevent.
    schema
        .pointer_mut("/definitions/McpAnonymousAccess/properties/server_ids")
        .and_then(Value::as_object_mut)
        .expect("mcp_auth_settings schema declares `anonymous.server_ids`")
        .insert("type".to_string(), json!(["array", "null"]));
    schema
}

/// Canonical JSON Schema for the `mcp_policy` resource, derived from the
/// [`McpPolicy`](crate::models::McpPolicy) struct. Uses the nullable `Option`
/// representation (`true`) so `scope_ref` accepts an explicit `null` as
/// well as being absent. The closed `scope` set comes from the
/// [`McpPolicyScope`](crate::models::McpPolicyScope) enum, plus the one
/// cross-field invariant `schemars` cannot express: a `team`-scoped policy
/// must name its team in `scope_ref` (otherwise the row could shadow the
/// environment layer).
pub fn mcp_policy_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::McpPolicy>(true);
    let mut overlays = vec![json!({
        "if": {
            "properties": { "scope": { "const": "team" } }
        },
        "then": {
            "required": ["scope_ref"],
            "properties": { "scope_ref": { "type": "string", "minLength": 1 } }
        }
    })];
    if strict {
        require_property(&mut schema, "allow");
        require_mcp_tool_ref(&mut schema);
        overlays.push(require_name_form_beside_ids("deny", "array"));
    }
    insert_all_of(&mut schema, overlays);
    schema
}

/// Canonical JSON Schema for the `guardrail` resource, derived from the
/// [`Guardrail`](crate::models::Guardrail) struct. `schemars` renders the
/// internally-tagged `GuardrailKind` as a native top-level `oneOf`. Five
/// things need fixing up:
///
/// 1. Unknown-field strictness, which used to live in the config structs as
///    `#[serde(deny_unknown_fields)]` and now lives here. `Guardrail`
///    flattens a tagged enum, so serde hands the whole config subtree to a
///    buffered `Content`: a type-level `deny` there applied to the etcd READ
///    path as well, where it killed every row whose control plane had added
///    a field, and it was invisible in the published schema besides. The
///    write contract is expressed instead by closing every struct-shaped
///    definition and every kind branch — the shared root properties are
///    copied into each branch first, since a closed branch lists only its own
///    kind's fields while the document also carries `name`, `enabled`,
///    `hook_point`, … from the flattened parent. Allowed = root fields ∪
///    `kind` ∪ that kind's fields: exactly what serde enforced, now on the
///    write path only ([`open_unknown_fields`] strips it for the loader).
/// 2. The tagged sub-enums (`KeywordPattern`/`BedrockAWSCredentials`/
///    `BedrockLatencyMode`) lose `deny_unknown_fields` in their `oneOf`
///    branches, so each is re-closed with `additionalProperties: false`.
/// 3. The stringly-typed moderation fields carry closed sets the hand-written
///    schema enforced via `enum`. They stay `String` on the struct (their
///    values flow through `aisix-guardrails` as strings; converting them to
///    Rust enums would churn that crate's processing), so the closed set is
///    injected here into the relevant property.
/// 4. `schemars` leaves discriminator tag fields and collection item schemas
///    without descriptions, so the public schema fills those gaps.
/// 5. `created_at` republishes its `date-time` format (annotation-only).
pub fn guardrail_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::Guardrail>(false);
    let obj = schema
        .as_object_mut()
        .expect("guardrail root schema is a JSON object");

    if let Some(Value::Object(defs)) = obj.get_mut("definitions") {
        for name in [
            "KeywordPattern",
            "BedrockAWSCredentials",
            "BedrockLatencyMode",
        ] {
            if let Some(Value::Array(branches)) =
                defs.get_mut(name).and_then(|d| d.get_mut("oneOf"))
            {
                for branch in branches.iter_mut() {
                    if let Some(b) = branch.as_object_mut() {
                        b.insert("additionalProperties".to_string(), json!(false));
                    }
                }
            }
        }
        // The AssumeRole options mean nothing without the role. Write path
        // only: a stored row that carries one anyway still loads, and the
        // option is simply unused.
        if strict {
            if let Some(Value::Array(branches)) = defs
                .get_mut("BedrockAWSCredentials")
                .and_then(|d| d.get_mut("oneOf"))
            {
                for branch in branches.iter_mut().filter_map(Value::as_object_mut) {
                    if matches!(branch_kind(branch), Some("static" | "default_chain")) {
                        branch.insert(
                            "dependencies".to_string(),
                            json!({
                                "external_id": ["role_arn"],
                                "role_session_name": ["role_arn"]
                            }),
                        );
                    }
                }
            }
        }

        set_definition_property_enum(
            defs,
            "PiiDetectorConfig",
            "type",
            json!(crate::models::pii_detectors::builtin_detector_ids().collect::<Vec<_>>()),
        );
        set_definition_property_enum(
            defs,
            "PiiDetectorConfig",
            "action",
            json!(["mask", "block"]),
        );
        set_definition_property_enum(defs, "PiiCustomPattern", "action", json!(["mask", "block"]));
        set_definition_property_enum(
            defs,
            "PresidioEntityConfig",
            "action",
            json!(["mask", "block"]),
        );
        set_definition_variant_property_description(
            defs,
            "BedrockAWSCredentials",
            "static",
            "kind",
            "Credential mode for explicitly configured AWS access keys.",
        );
        set_definition_variant_property_description(
            defs,
            "BedrockAWSCredentials",
            "api_key",
            "kind",
            "Credential mode for an Amazon Bedrock API key.",
        );
        set_definition_variant_property_description(
            defs,
            "BedrockAWSCredentials",
            "default_chain",
            "kind",
            "Credential mode that uses the gateway's own AWS environment.",
        );
        set_definition_variant_property_description(
            defs,
            "BedrockLatencyMode",
            "serial",
            "kind",
            "Latency mode that waits for the Bedrock guardrail response.",
        );
        set_definition_variant_property_description(
            defs,
            "BedrockLatencyMode",
            "timed",
            "kind",
            "Latency mode that stops waiting after `timeout_ms`.",
        );
        set_definition_variant_property_description(
            defs,
            "KeywordPattern",
            "literal",
            "kind",
            "Pattern type for matching the value as plain text.",
        );
        set_definition_variant_property_description(
            defs,
            "KeywordPattern",
            "regex",
            "kind",
            "Pattern type for matching the value as a regular expression.",
        );
        set_definition_variant_property_description(
            defs,
            "KeywordPattern",
            "literal",
            "value",
            "Literal string to match.",
        );
        set_definition_variant_property_description(
            defs,
            "KeywordPattern",
            "regex",
            "value",
            "Regular expression pattern to match.",
        );
    }

    if let Some(Value::Array(branches)) = obj.get_mut("oneOf") {
        for branch in branches.iter_mut() {
            let Some(b) = branch.as_object_mut() else {
                continue;
            };
            let Some(kind) = branch_kind(b).map(str::to_owned) else {
                continue;
            };
            if let Some(description) = guardrail_kind_description(&kind) {
                set_property_description(b, "kind", description);
            }
            match kind.as_str() {
                "azure_content_safety_text_moderation" => {
                    set_property_enum(
                        b,
                        "output_type",
                        json!(["FourSeverityLevels", "EightSeverityLevels"]),
                    );
                    set_property_enum(
                        b,
                        "text_source",
                        json!(["concatenate_user_content", "concatenate_all_content"]),
                    );
                    set_property_enum(
                        b,
                        "stream_processing_mode",
                        json!(["window", "buffer_full"]),
                    );
                    set_property_items_enum(
                        b,
                        "categories",
                        json!(["Hate", "Sexual", "SelfHarm", "Violence"]),
                    );
                    set_property_items_description(
                        b,
                        "categories",
                        "Azure content category to analyze.",
                    );
                    set_property_items_description(
                        b,
                        "blocklist_names",
                        "Azure blocklist name to match against.",
                    );
                    set_property_additional_properties_description(
                        b,
                        "severity_threshold_by_category",
                        "Severity threshold for the category key.",
                    );
                }
                "aliyun_text_moderation" => {
                    set_property_enum(b, "risk_level_threshold", json!(["low", "medium", "high"]));
                    set_property_enum(
                        b,
                        "stream_processing_mode",
                        json!(["window", "buffer_full"]),
                    );
                }
                "pii" => {
                    set_property_enum(b, "default_action", json!(["mask", "block"]));
                    set_property_enum(
                        b,
                        "stream_processing_mode",
                        json!(["window", "buffer_full"]),
                    );
                }
                "openai_moderation" => {
                    set_property_additional_properties_description(
                        b,
                        "category_thresholds",
                        "Score threshold for the category key.",
                    );
                }
                "presidio" => {
                    set_property_enum(b, "default_action", json!(["mask", "block"]));
                    set_property_enum(b, "operator", json!(["replace", "mask", "hash", "redact"]));
                }
                "semantic" => {
                    set_property_enum(b, "text_source", json!(["user_messages", "all_messages"]));
                    set_property_enum(b, "on_buffer_exceeded", json!(["fail_closed", "fail_open"]));
                    // Each threshold is required alongside ITS OWN example
                    // list and only then — demanding an allow threshold on a
                    // deny-only row would be asking for a number that
                    // decides nothing. There is no value that is right for
                    // every embedding model, so there is nothing to default
                    // to; see the fields' doc comments. Required on the READ
                    // path too: the last control plane that saved a
                    // populated list without its threshold (v0.13.0) is below
                    // the support floor, and the control plane re-runs its
                    // backfill for any such row still stored.
                    b.insert(
                        "allOf".to_string(),
                        json!([
                            {
                                "if": {
                                    "required": ["deny_examples"],
                                    "properties": { "deny_examples": { "minItems": 1 } }
                                },
                                "then": { "required": ["deny_threshold"] }
                            },
                            {
                                "if": {
                                    "required": ["allow_examples"],
                                    "properties": { "allow_examples": { "minItems": 1 } }
                                },
                                "then": { "required": ["allow_threshold"] }
                            }
                        ]),
                    );
                    if strict {
                        // An embedding endpoint refuses a batch holding an
                        // empty input, which would fail the whole row. Not on
                        // the read path, where rejecting the row would leave
                        // its traffic unscreened.
                        for list in ["deny_examples", "allow_examples"] {
                            if let Some(Value::Object(properties)) = b.get_mut("properties") {
                                if let Some(items) =
                                    properties.get_mut(list).and_then(|f| f.get_mut("items"))
                                {
                                    items["minLength"] = json!(1);
                                }
                            }
                        }
                        // The type-level default exists so a direction with
                        // no example list may omit its key. Advertised on the
                        // write contract it reads as a suggested value — a
                        // schema-driven form or generator would pre-fill it.
                        for threshold in ["deny_threshold", "allow_threshold"] {
                            if let Some(Value::Object(properties)) = b.get_mut("properties") {
                                if let Some(Value::Object(field)) = properties.get_mut(threshold) {
                                    field.shift_remove("default");
                                }
                            }
                        }
                        // A row saved without an embedding model would
                        // screen every request against a model that
                        // resolves to nothing. Either spelling satisfies
                        // it — the id form survives a rename of the model.
                        // AFTER the `allOf` above, which is written rather
                        // than appended to.
                        require_name_or_id(b, "embedding_model", "embedding_model_id");
                    }
                }
                "custom" => {
                    // Required on BOTH schemas, unlike the semantic embedding
                    // model above, and the asymmetry is the point rather than
                    // an oversight. That one relaxes on the read path because
                    // a row that loads behaves BETTER than one that vanishes:
                    // an empty `embedding_model` REFUSES every
                    // request in scope rather than admitting it, since
                    // `fail_open` defaults to false — fail-closed beats the
                    // row vanishing and letting the traffic through
                    // unscreened. It costs the `rejected[]` signal, which
                    // api7/aisix#1084 tracks. A scriptless `custom` row screens nothing
                    // either way, so relaxing it changes no enforcement and
                    // rejects it into `/status/config`'s `rejected[]` at load
                    // time. Only a MISSING key is caught here; a
                    // whitespace-only or uncompilable script clears
                    // `minLength: 1` and is reported as a runtime build
                    // rejection instead.
                    require_branch_property(b, "script");
                    if strict {
                        // The published contract must not advertise a value
                        // it rejects: `script` carried `default: ""` beside
                        // `minLength: 1`, so a generator honouring it
                        // pre-filled something the same schema refuses. Same
                        // reasoning as the thresholds above.
                        if let Some(Value::Object(properties)) = b.get_mut("properties") {
                            if let Some(Value::Object(field)) = properties.get_mut("script") {
                                field.shift_remove("default");
                            }
                        }
                    }
                    set_property_enum(
                        b,
                        "stream_processing_mode",
                        json!(["window", "buffer_full"]),
                    );
                    set_property_enum(b, "on_buffer_exceeded", json!(["fail_closed", "fail_open"]));
                    set_property_additional_properties_description(
                        b,
                        "secrets",
                        "Value the script reads as ctx.secrets under this name.",
                    );
                }
                _ => {}
            }
        }
    }

    if let Some(created_at) = obj
        .get_mut("properties")
        .and_then(|p| p.get_mut("created_at"))
        .and_then(Value::as_object_mut)
    {
        created_at.insert("format".to_string(), json!("date-time"));
    }

    // Point 1 of the doc comment: the write-path closure the config structs
    // used to carry in their types. Copy the flattened parent's properties
    // into each branch before closing it, or the closure would reject
    // `name`/`enabled`/`hook_point`/… on every document.
    let top_props = obj
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let headroom_carrier = (!strict).then(|| {
        let config = struct_root_schema::<crate::models::guardrail::HeadroomConfig>(false);
        json!({
            "type": "object",
            "description": "Headroom settings projected by the control plane onto a disabled PII row for compatibility with older gateways.",
            "properties": config["properties"],
            "additionalProperties": false
        })
    });
    if let Some(Value::Array(branches)) = obj.get_mut("oneOf") {
        for branch in branches.iter_mut() {
            let Some(b) = branch.as_object_mut() else {
                continue;
            };
            let is_pii = branch_kind(b) == Some("pii");
            let props = b
                .entry("properties".to_string())
                .or_insert_with(|| json!({}));
            if let Some(props) = props.as_object_mut() {
                for (key, value) in &top_props {
                    props.entry(key.clone()).or_insert_with(|| value.clone());
                }
                if is_pii {
                    if let Some(carrier) = &headroom_carrier {
                        props.insert("headroom".to_owned(), carrier.clone());
                    }
                }
            }
            if branch_kind(b) == Some("headroom") {
                require_branch_property(b, "hook_point");
                if strict {
                    require_branch_property(b, "api_base");
                }
                if let Some(Value::Object(props)) = b.get_mut("properties") {
                    props.insert(
                        "hook_point".to_owned(),
                        json!({
                            "const": "input",
                            "description": "Headroom runs before the upstream call."
                        }),
                    );
                    props.insert("fail_open".to_owned(), json!({
                        "type": "boolean",
                        "default": false,
                        "description": "Allow the uncompressed request when compression fails before the upstream call."
                    }));
                    props.insert(
                        "enforcement_mode".to_owned(),
                        json!({
                            "const": "block",
                            "default": "block",
                            "description": "Headroom applies compression in enforcing mode."
                        }),
                    );
                    props.insert(
                        "input_messages".to_owned(),
                        json!({
                            "const": "all",
                            "default": "all",
                            "description": "Apply compression to all eligible input history."
                        }),
                    );
                }
            }
            b.insert("additionalProperties".to_string(), json!(false));
        }
    }
    close_definitions(&mut schema);
    // On BOTH contracts, unlike the requirement injected above: an
    // explicit `null` must mean the same as omitting the key on the read
    // path too, or a row that spells it that way is skipped whole.
    allow_null_on_model_ref_ids(&mut schema);
    schema
}

/// Set a closed `enum` on a oneOf branch's property (for stringly-typed fields
/// whose closed set lives only in the schema, not the Rust type).
fn set_property_enum(branch: &mut serde_json::Map<String, Value>, field: &str, values: Value) {
    if let Some(Value::Object(properties)) = branch.get_mut("properties") {
        set_enum(properties, field, values);
    }
}

fn set_definition_property_enum(
    defs: &mut serde_json::Map<String, Value>,
    definition: &str,
    field: &str,
    values: Value,
) {
    if let Some(Value::Object(properties)) = defs
        .get_mut(definition)
        .and_then(|d| d.get_mut("properties"))
    {
        set_enum(properties, field, values);
    }
}

fn set_definition_variant_property_description(
    defs: &mut serde_json::Map<String, Value>,
    definition: &str,
    variant_kind: &str,
    field: &str,
    description: &str,
) {
    let Some(Value::Array(branches)) = defs.get_mut(definition).and_then(|d| d.get_mut("oneOf"))
    else {
        return;
    };
    for branch in branches {
        let Some(branch) = branch.as_object_mut() else {
            continue;
        };
        if branch_kind(branch) == Some(variant_kind) {
            set_property_description(branch, field, description);
        }
    }
}

fn guardrail_kind_description(kind: &str) -> Option<&'static str> {
    match kind {
        "keyword" => Some("Guardrail provider type for literal and regular expression matching."),
        "bedrock" => Some("Guardrail provider type for Amazon Bedrock Guardrails."),
        "azure_content_safety" => Some("Guardrail provider type for Azure Prompt Shield."),
        "azure_content_safety_text_moderation" => {
            Some("Guardrail provider type for Azure text moderation.")
        }
        "aliyun_text_moderation" => Some("Guardrail provider type for Aliyun text moderation."),
        "aliyun_ai_guardrail" => {
            Some("Guardrail provider type for Aliyun AI Guardrails policy-driven moderation.")
        }
        "pii" => {
            Some("Guardrail provider type for in-process sensitive-data detection and redaction.")
        }
        "lakera" => Some("Guardrail provider type for Lakera Guard screening."),
        "openai_moderation" => Some("Guardrail provider type for the OpenAI Moderation API."),
        "presidio" => {
            Some("Guardrail provider type for PII detection and anonymization by a customer-run Presidio.")
        }
        "semantic" => Some(
            "Guardrail provider type for embedding-similarity screening against \
             example texts, using an embedding-kind Model.",
        ),
        "custom" => Some(
            "Guardrail provider type for screening by an operator-supplied \
             script the gateway runs in a sandboxed engine.",
        ),
        "headroom" => Some("Input context compression through a customer-operated Headroom service."),
        _ => None,
    }
}

fn set_enum(properties: &mut serde_json::Map<String, Value>, field: &str, values: Value) {
    if let Some(prop) = properties.get_mut(field).and_then(Value::as_object_mut) {
        prop.insert("enum".to_string(), values);
    }
}

fn set_property_description(
    branch: &mut serde_json::Map<String, Value>,
    field: &str,
    description: &str,
) {
    if let Some(prop) = branch
        .get_mut("properties")
        .and_then(|p| p.get_mut(field))
        .and_then(Value::as_object_mut)
    {
        prop.entry("description".to_string())
            .or_insert_with(|| Value::String(description.to_string()));
    }
}

/// Like [`set_property_enum`] but for the `items` of an array property.
fn set_property_items_enum(
    branch: &mut serde_json::Map<String, Value>,
    field: &str,
    values: Value,
) {
    if let Some(items) = branch
        .get_mut("properties")
        .and_then(|p| p.get_mut(field))
        .and_then(|f| f.get_mut("items"))
        .and_then(Value::as_object_mut)
    {
        items.insert("enum".to_string(), values);
    }
}

fn set_property_items_description(
    branch: &mut serde_json::Map<String, Value>,
    field: &str,
    description: &str,
) {
    if let Some(items) = branch
        .get_mut("properties")
        .and_then(|p| p.get_mut(field))
        .and_then(|f| f.get_mut("items"))
        .and_then(Value::as_object_mut)
    {
        items
            .entry("description".to_string())
            .or_insert_with(|| Value::String(description.to_string()));
    }
}

fn set_property_additional_properties_description(
    branch: &mut serde_json::Map<String, Value>,
    field: &str,
    description: &str,
) {
    if let Some(additional_properties) = branch
        .get_mut("properties")
        .and_then(|p| p.get_mut(field))
        .and_then(|f| f.get_mut("additionalProperties"))
        .and_then(Value::as_object_mut)
    {
        additional_properties
            .entry("description".to_string())
            .or_insert_with(|| Value::String(description.to_string()));
    }
}

/// Canonical JSON Schema for the `cache_policy` resource, derived from the
/// [`CachePolicy`](crate::models::CachePolicy) struct. The struct intentionally
/// has no `deny_unknown_fields`, so the schema omits `additionalProperties`
/// (i.e. `true`) — forward-compat fields from a newer cp-api are tolerated.
pub fn cache_policy_root_schema() -> Value {
    let mut schema = struct_root_schema::<crate::models::CachePolicy>(false);
    // The similarity layer's embedding model is named either way, like
    // every other model reference. `applies_to` needs no alternative: it
    // has a default, and `applies_to_model_id` simply overrides it.
    apply_model_ref_alternatives(&mut schema);
    schema
}

/// Canonical JSON Schema for the `pricing` resource, derived from the
/// [`Pricing`](crate::models::Pricing) struct. All three fields are the
/// document — a row missing one prices nothing — so they are required on
/// both the write and the read path.
pub fn pricing_root_schema() -> Value {
    struct_root_schema::<crate::models::Pricing>(false)
}

/// Canonical JSON Schema for the `budget` resource, derived from the
/// [`Budget`](crate::models::Budget) struct. The write contract adds the
/// per-scope shape — `tag` only and always for scope `tag`, `scope_ref`
/// for every other scope, and member exhaustion only for `team_member` — and
/// requires `period_hours` for an `hour` period.
/// The read contract leaves out these rules so existing documents still load.
pub fn budget_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::Budget>(false);
    let resource_tag = &mut schema["properties"]["resource_tag"];
    let tag_schema = std::mem::take(resource_tag);
    *resource_tag = json!({ "anyOf": [tag_schema, { "type": "null" }] });
    schema["definitions"]["BudgetCondition"]["allOf"] = json!([{
        "if": {
            "properties": { "dimension": { "enum": ["api_key", "team", "member", "provider_key"] } }
        },
        "then": { "properties": { "value": { "format": "uuid" } } }
    }]);
    if strict {
        schema["definitions"]["BudgetExhausted"]["dependencies"] =
            json!({"period_end": ["period_start"]});
        schema
            .as_object_mut()
            .expect("budget root schema is a JSON object")
            .insert(
                "allOf".to_string(),
                json!([
                    {
                        "if": { "properties": { "scope": { "const": "tag" } } },
                        "then": { "required": ["tag"], "not": { "required": ["scope_ref"] } },
                        "else": { "required": ["scope_ref"], "not": { "required": ["tag"] } }
                    },
                    {
                        "if": { "properties": { "scope": { "const": "team_member" } } },
                        "else": {
                            "not": { "required": ["exhausted_members"] },
                            "properties": {
                                "quarterly": { "not": { "required": ["exhausted_members"] } }
                            }
                        }
                    },
                    {
                        "if": {
                            "required": ["resource_tag"],
                            "properties": { "resource_tag": { "type": "object" } }
                        },
                        "then": {
                            "properties": {
                                "scope": { "const": "org" },
                                "scope_ref": { "type": "string", "minLength": 1 },
                                "quarterly": { "not": { "required": ["exhausted"] } }
                            }
                        }
                    },
                    {
                        "if": { "required": ["conditional"] },
                        "then": { "not": { "required": ["resource_tag"] } }
                    },
                    {
                        "if": { "properties": { "period": { "const": "hour" } } },
                        "then": { "required": ["period_hours"] }
                    },
                    { "not": { "required": ["period_hours", "quarterly"] } }
                ]),
            );
    }
    schema
}

/// Canonical JSON Schema for the `budget_policy` resource, derived from the
/// [`BudgetPolicy`](crate::models::BudgetPolicy) struct.
pub fn budget_policy_root_schema() -> Value {
    struct_root_schema::<crate::models::BudgetPolicy>(false)
}

/// Canonical JSON Schema for the `usage_accounting` resource, derived from
/// the [`UsageAccounting`](crate::models::UsageAccounting) struct.
pub fn usage_accounting_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::UsageAccounting>(false);
    if strict {
        require_property(&mut schema, "exclude_estimated_usage");
    }
    schema
}

/// Canonical JSON Schema for the `id_signing_key` resource, derived from
/// the [`IdSigningKey`](crate::models::IdSigningKey) struct. `secret` is
/// required on both sets: a row without one cannot sign anything.
pub fn id_signing_key_root_schema() -> Value {
    struct_root_schema::<crate::models::IdSigningKey>(false)
}

/// Canonical JSON Schema for the `secret_store` resource, derived from the
/// [`SecretStore`](crate::models::SecretStore) struct. Both sets require the
/// configuration object `type` names. The write contract also refuses the
/// others, an address without a scheme, an `external_id` without the role it
/// is for, and the gateway's own Azure identity for a host that is not Azure
/// Key Vault's; a stored row with one of those still names a store, and
/// the reads it cannot serve are reported one by one.
pub fn secret_store_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::SecretStore>(false);
    schema["allOf"] = super::secret_store::secret_store_coupling();
    // `auth` is a tagged enum, which serde buffers: only the schema can
    // refuse an unknown field in it.
    for auth in [
        "VaultAuth",
        "AwsStoreAuth",
        "AzureStoreAuth",
        "GcpStoreAuth",
    ] {
        let Some(branches) = schema["definitions"][auth]["oneOf"].as_array_mut() else {
            continue;
        };
        for branch in branches {
            branch["additionalProperties"] = json!(false);
            if strict && branch["properties"].get("external_id").is_some() {
                branch["dependencies"] = json!({ "external_id": ["role_arn"] });
            }
        }
    }
    if strict {
        let configs = ["vault", "aws", "azure", "gcp"];
        let rules = schema["allOf"].as_array_mut().expect("set above");
        for (rule, own) in rules.iter_mut().zip(configs) {
            let others: Vec<_> = configs
                .iter()
                .filter(|name| **name != own)
                .map(|name| json!({ "required": [name] }))
                .collect();
            rule["then"]["not"] = json!({ "anyOf": others });
        }
        for (config, field) in [
            ("VaultStoreConfig", "address"),
            ("AwsStoreConfig", "endpoint_url"),
            ("AzureStoreConfig", "vault_url"),
        ] {
            schema["definitions"][config]["properties"][field]["pattern"] = json!("^https?://[^/]");
        }
        schema["definitions"]["AzureStoreConfig"]["if"] = json!({
            "properties": { "auth": {
                "properties": { "type": { "const": "default_chain" } },
                "required": ["type"]
            } }
        });
        schema["definitions"]["AzureStoreConfig"]["then"] = json!({
            "properties": { "vault_url": { "pattern":
                "^https://([0-9A-Za-z-]+\\.)+vault\\.(azure\\.net|azure\\.cn|usgovcloudapi\\.net)(:[0-9]+)?/?$"
            } }
        });
    }
    schema
}

/// Canonical JSON Schema for the `team` resource, derived from the
/// [`Team`](crate::models::Team) struct.
pub fn team_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::Team>(false);
    if strict {
        super::tags::constrain_tags_property(&mut schema);
    }
    schema
}

/// Canonical JSON Schema for the `user` resource, derived from the
/// [`User`](crate::models::User) struct.
pub fn user_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::User>(false);
    if strict {
        super::tags::constrain_tags_property(&mut schema);
    }
    schema
}

/// Canonical JSON Schema for the `observability_exporter` resource, derived
/// from the [`ObservabilityExporter`](crate::models::ObservabilityExporter)
/// struct. `schemars` renders the internally-tagged `ExporterKind` as a native
/// top-level `oneOf`, but two things need fixing up by hand:
///
/// 1. `schemars` drops `deny_unknown_fields` inside tagged-enum branches, and
///    serde does not enforce it there either, so each branch is re-closed with
///    `additionalProperties: false` (rejecting a smuggled plaintext secret).
///    Because a closed branch only lists its own kind's fields, the shared
///    top-level `name`/`enabled` are copied into every branch. This is the
///    WRITE contract: [`open_unknown_fields`] strips it for the loader, which
///    would otherwise lose the whole exporter row — telemetry off for the
///    length of the upgrade window — over one optional field.
/// 2. The `object_store` cloud-identity cross-field rule (cloud_identity ⇒
///    provider ∈ {s3,gcs} and no credential_ref; otherwise credential_ref
///    required) is injected as an `allOf`/`if`/`then`/`else` — `schemars` can't
///    derive cross-field constraints.
///
/// Re-closing each branch also rejects cross-kind field leakage (e.g. a
/// `datadog` exporter carrying an otlp `project`) that the previous
/// single-union-object validator silently accepted; no valid config mixes kinds.
pub fn observability_exporter_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::ObservabilityExporter>(false);
    let obj = schema
        .as_object_mut()
        .expect("observability_exporter root schema is a JSON object");

    // The header-name rules `schemars` cannot derive: lowercase HTTP token
    // names, no duplicates, never a credential slot (and never `set-cookie`
    // on the response side, which carries a session the upstream issued).
    // Write path only: a stored row naming a header a later release refuses
    // must still load, or the whole exporter goes dark. The gateway drops
    // such names at capture time instead
    // (`aisix_proxy::client_ip::exported_header_names`).
    if let Some(props) = obj
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .filter(|_| strict)
    {
        let credential = crate::forwarded_headers::CREDENTIAL_SLOT_HEADERS;
        for (key, extra) in [
            ("request_headers", &[][..]),
            ("upstream_response_headers", &["set-cookie"][..]),
        ] {
            let Some(field) = props.get_mut(key).and_then(Value::as_object_mut) else {
                continue;
            };
            let refused: Vec<&str> = credential
                .iter()
                .chain(extra)
                .copied()
                .chain([crate::forwarded_headers::GATEWAY_CREDENTIAL_HEADER])
                .collect();
            field.insert("uniqueItems".to_string(), json!(true));
            field.insert(
                "items".to_string(),
                json!({
                    "type": "string",
                    "pattern": "^[a-z0-9!#$%&'*+.^_`|~-]+$",
                    "not": { "enum": refused },
                }),
            );
        }
    }

    let top_props = obj
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    if let Some(Value::Array(branches)) = obj.get_mut("oneOf") {
        for branch in branches.iter_mut() {
            let Some(branch_obj) = branch.as_object_mut() else {
                continue;
            };
            let is_object_store = branch_kind(branch_obj) == Some("object_store");
            let is_otlp_http = branch_kind(branch_obj) == Some("otlp_http");

            let props = branch_obj
                .entry("properties".to_string())
                .or_insert_with(|| json!({}));
            if let Some(props_obj) = props.as_object_mut() {
                for key in [
                    "name",
                    "enabled",
                    "request_headers",
                    "upstream_response_headers",
                    "sse_tail",
                    "sse_debug",
                ] {
                    if let Some(v) = top_props.get(key) {
                        props_obj
                            .entry(key.to_string())
                            .or_insert_with(|| v.clone());
                    }
                }
                // Write path only, like the header names above: a stored rule
                // that says nothing must not take the exporter with it.
                if strict && is_otlp_http {
                    props_obj["sample_on_statuses"]["items"]["pattern"] =
                        json!("^[1-5][0-9]{2}(-[1-5][0-9]{2})?$");
                    props_obj["sample_on_min_duration_ms"]["minimum"] = json!(1);
                }
            }

            if is_object_store {
                branch_obj.insert(
                    "allOf".to_string(),
                    json!([{
                        "if": {
                            "required": ["auth_mode"],
                            "properties": { "auth_mode": { "const": "cloud_identity" } }
                        },
                        "then": { "properties": { "provider": { "enum": ["s3", "gcs"] } } },
                        "else": { "required": ["credential_ref"] }
                    }]),
                );
            }

            branch_obj.insert("additionalProperties".to_string(), json!(false));
        }
    }
    schema["definitions"]["ConditionOperator"]["enum"] = json!(["==", "~=", "~~", "~*", "in"]);
    for (def, descriptions) in [
        (
            "PolicyCondition",
            &[
                ("dimension", "Request property compared by this condition."),
                ("operator", "Comparison applied to the request property."),
                ("negate", "Whether to invert the comparison."),
                (
                    "value",
                    "Comparison value. Use a list for the set-membership operator.",
                ),
            ][..],
        ),
        (
            "ConditionGroup",
            &[
                ("logic", "How to combine the child conditions."),
                ("negate", "Whether to invert the combined result."),
                ("children", "Conditions and nested groups to combine."),
            ][..],
        ),
    ] {
        for (name, description) in descriptions {
            schema["definitions"][def]["properties"][name]["description"] = json!(description);
        }
    }
    schema["definitions"]["SseDebug"]["properties"]["sample_rate"]["exclusiveMinimum"] = json!(0);
    for name in ["SseTail", "SseDebug", "PolicyCondition", "ConditionGroup"] {
        if let Some(def) = schema["definitions"][name].as_object_mut() {
            def.insert("additionalProperties".to_owned(), json!(false));
        }
    }
    schema
}

/// The `kind` discriminator value of a schemars-generated tagged-enum `oneOf`
/// branch, whether rendered as a `const` or a single-element `enum`.
fn branch_kind(branch: &serde_json::Map<String, Value>) -> Option<&str> {
    let kind = branch.get("properties")?.get("kind")?;
    if let Some(c) = kind.get("const").and_then(Value::as_str) {
        return Some(c);
    }
    kind.get("enum")?.as_array()?.first()?.as_str()
}

/// Canonical JSON Schema for the `rate_limit_policy` resource, derived from the
/// [`RateLimitPolicy`](crate::models::RateLimitPolicy) struct (the `scope`/
/// `window`/dimension/operator closed sets come from their enums) plus the
/// cross-field invariants `schemars` can't express:
///
/// - the classic/conditional form XOR
///   ([`super::rate_limit_policy::rate_limit_policy_form_one_of`]), which also
///   carries the classic form's "at least one of `max_requests`/`max_tokens`";
/// - the `PolicySchedule` day-selector XOR;
/// - closing the `ConditionNode` object variants on the write path: the node
///   is `#[serde(untagged)]`, so serde buffers its content and silently
///   swallows unknown fields inside it, invisible to the write path's serde
///   step and to `serde_ignored` alike — the schema closure is the only
///   guard there, and the only thing [`unknown_field_paths`] can read to
///   report what the opened read schema now lets through (same reasoning as
///   `OnEmbeddingFailure` in [`model_root_schema`]).
///
/// The tree caps (depth/leaf counts), the operator×dimension admission
/// matrix and regex compilability are beyond draft-07 — those live in
/// [`RateLimitPolicy::validate_semantics`], applied by the loader and the
/// file source after parse.
///
/// [`RateLimitPolicy::validate_semantics`]: crate::models::RateLimitPolicy::validate_semantics
pub fn rate_limit_policy_root_schema() -> Value {
    let mut schema = struct_root_schema::<crate::models::RateLimitPolicy>(false);
    let obj = schema
        .as_object_mut()
        .expect("rate_limit_policy root schema is a JSON object");
    obj.insert(
        "oneOf".to_string(),
        super::rate_limit_policy::rate_limit_policy_form_one_of(),
    );
    let defs = obj
        .get_mut("definitions")
        .and_then(Value::as_object_mut)
        .expect("rate_limit_policy schema has definitions");
    // The schedule day-selector XOR is the same kind of cross-field
    // invariant, one level down in the definitions.
    defs.get_mut("PolicySchedule")
        .and_then(Value::as_object_mut)
        .expect("rate_limit_policy schema defines PolicySchedule")
        .insert(
            "oneOf".to_string(),
            super::rate_limit_policy::policy_schedule_one_of(),
        );
    for def in ["PolicyCondition", "ConditionGroup"] {
        defs.get_mut(def)
            .and_then(Value::as_object_mut)
            .unwrap_or_else(|| panic!("rate_limit_policy schema defines {def}"))
            .insert("additionalProperties".to_string(), json!(false));
    }
    schema
}

/// Canonical JSON Schema for the `guardrail_attachment` resource, derived from
/// the [`GuardrailAttachment`](crate::models::GuardrailAttachment) struct. Uses
/// the nullable `Option` representation (`scope_id` is `null` for `env`-scoped
/// attachments) and stays open (no `deny_unknown_fields`): cp-api includes an
/// `env_id` the DP ignores.
pub fn guardrail_attachment_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::GuardrailAttachment>(true);
    schema["allOf"] = json!([
        {
            "if": {
                "required": ["model_tag"],
                "properties": { "model_tag": { "type": "object" } }
            },
            "then": {
                "required": ["scope_id"],
                "properties": {
                    "scope_type": { "const": "env" },
                    "scope_id": { "type": "null" },
                    "exclusion": { "type": "null" }
                }
            }
        },
        {
            "if": {
                "required": ["exclusion"],
                "properties": { "exclusion": { "type": "object" } }
            },
            "then": {
                "required": ["scope_id", "enabled"],
                "properties": {
                    "scope_type": { "const": "env" },
                    "scope_id": { "type": "null" },
                    "enabled": { "const": false }
                }
            }
        }
    ]);
    schema["definitions"]["GuardrailExclusion"]["allOf"] = json!([
        {
            "if": { "properties": { "scope_type": { "const": "model_tag" } } },
            "then": {
                "required": ["model_tag"],
                "properties": {
                    "model_tag": { "type": "object" },
                    "scope_id": { "type": "null" }
                }
            },
            "else": {
                "required": ["scope_id"],
                "properties": {
                    "scope_id": { "type": "string" },
                    "model_tag": { "type": "null" }
                }
            }
        }
    ]);
    if strict {
        for name in ["GuardrailExclusion", "GuardrailModelTag"] {
            schema["definitions"][name]["additionalProperties"] = json!(false);
        }
    }
    schema
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn model_happy_path_passes() {
        let v = json!({
            "display_name": "my-gpt4",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "11111111-1111-1111-1111-111111111111",
            "timeout": 30000,
            "rate_limit": {"rpm": 100}
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn model_routing_form_passes() {
        let v = json!({
            "display_name": "router-1",
            "routing": {
                "strategy": "round_robin",
                "targets": [{"model": "my-gpt4"}, {"model": "my-claude"}]
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn model_ensemble_form_passes() {
        let v = json!({
            "display_name": "council",
            "ensemble": {
                "panel": [
                    {"model": "my-gpt4", "temperature": 0.5},
                    {"model": "my-claude", "temperature": 1.0}
                ],
                "judge": {"model": "my-opus"},
                "min_responses": 2,
                "timeout_ms": 45000
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn model_ensemble_can_be_ip_restricted_and_rate_limited() {
        // Top-level gates apply to the ensemble entry model too.
        let v = json!({
            "display_name": "council",
            "ensemble": {
                "panel": [{"model": "a"}, {"model": "b"}],
                "judge": {"model": "j"}
            },
            "allowed_cidrs": ["10.0.0.0/8"],
            "rate_limit": {"rpm": 60}
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn model_rate_limit_accepts_all_request_windows_incl_rps_rph() {
        // Regression for #644: the inline rate_limit schema is derived from the
        // RateLimit struct (#638), so every request-count window — rps/rpm/rph/
        // rpd — alongside the token windows and concurrency must be accepted,
        // not just rpm/rpd/tpm/tpd/concurrency.
        let v = json!({
            "display_name": "my-gpt4",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "11111111-1111-1111-1111-111111111111",
            "rate_limit": {
                "rps": 10, "rpm": 100, "rph": 1000, "rpd": 10000,
                "tpm": 100000, "tpd": 1000000, "concurrency": 5
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn model_ensemble_with_direct_fields_fails() {
        // ensemble is mutually exclusive with the direct upstream triple.
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "pk-1",
            "ensemble": {
                "panel": [{"model": "a"}],
                "judge": {"model": "j"}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_ensemble_with_routing_fails() {
        // A model can't be both an ensemble and a router.
        let v = json!({
            "display_name": "x",
            "routing": {"targets": [{"model": "a"}]},
            "ensemble": {
                "panel": [{"model": "a"}],
                "judge": {"model": "j"}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_ensemble_missing_judge_fails() {
        let v = json!({
            "display_name": "x",
            "ensemble": {
                "panel": [{"model": "a"}, {"model": "b"}]
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_ensemble_empty_panel_fails() {
        let v = json!({
            "display_name": "x",
            "ensemble": {
                "panel": [],
                "judge": {"model": "j"}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_ensemble_unknown_panel_field_fails() {
        let v = json!({
            "display_name": "x",
            "ensemble": {
                "panel": [{"model": "a", "bogus": true}],
                "judge": {"model": "j"}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    // ---- model references by resource id (`<field>_id`) ----

    /// Every place a model document points at another model takes the id
    /// spelling on BOTH contracts. The lenient half is the one that
    /// matters most: a stored document the read schema rejects is a row
    /// the loader skips whole.
    #[test]
    fn model_references_accept_the_id_spelling() {
        let cases = [
            json!({"display_name": "g", "routing": {"targets": [{"model_id": "m-1"}]}}),
            json!({"display_name": "g", "routing": {
                "targets": [{"model": "a", "model_id": "m-1"}, {"model": "b"}]}}),
            json!({"display_name": "e", "ensemble": {
                "panel": [{"model_id": "m-1"}], "judge": {"model_id": "m-2"}}}),
            json!({"display_name": "s", "semantic": {
                "embedding_model_id": "m-e",
                "routes": [{"name": "r", "target_id": "m-1", "examples": ["x"]}],
                "default_id": "m-2",
                "match": {"threshold": 0.5}}}),
            json!({"display_name": "s", "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "r", "target": "t", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5},
                "on_embedding_failure": {"target_id": "m-9"}}}),
        ];
        for case in cases {
            validate_model(&case).unwrap_or_else(|e| panic!("strict rejected {case}: {e}"));
            validate_model_lenient(&case)
                .unwrap_or_else(|e| panic!("lenient rejected {case}: {e}"));
        }
    }

    /// A field the strict schema does not declare is reported as unknown
    /// on every row that carries it, and `model` takes its partial-compat
    /// report from the schema rather than from `serde_ignored` (untagged
    /// and flattened content is invisible to that). So the id spellings
    /// have to be visible to the walk, not merely accepted by the
    /// validator.
    #[test]
    fn model_reference_ids_are_not_reported_as_unknown_fields() {
        let v = json!({
            "display_name": "everything",
            "semantic": {
                "embedding_model_id": "m-e",
                "routes": [{"name": "r", "target_id": "m-1", "examples": ["x"]}],
                "default_id": "m-2",
                "match": {"threshold": 0.5},
                "on_embedding_failure": {"target_id": "m-3"}
            }
        });
        assert!(unknown_field_paths("model", &v).is_empty());

        let group = json!({
            "display_name": "g",
            "routing": {"targets": [{"model_id": "m-1", "weight": 2}]}
        });
        assert!(unknown_field_paths("model", &group).is_empty());

        let panel = json!({
            "display_name": "e",
            "ensemble": {"panel": [{"model_id": "m-1"}], "judge": {"model_id": "m-2"}}
        });
        assert!(unknown_field_paths("model", &panel).is_empty());

        // The walk still works: a genuinely unknown sibling is reported.
        let bogus = json!({
            "display_name": "g",
            "routing": {"targets": [{"model_id": "m-1", "bogus_id": "x"}]}
        });
        assert_eq!(
            unknown_field_paths("model", &bogus),
            vec!["routing.targets.0.bogus_id"]
        );
    }

    /// An explicit `null` id means the same as omitting the key — the
    /// reference falls back to its name — on BOTH contracts, and at every
    /// site.
    ///
    /// The write path is the smaller half. On the read path a `null` the
    /// schema rejects does not "ignore the field", it skips the whole
    /// stored row: the model disappears, or the guardrail stops screening.
    /// `api_key.allowed_model_ids` has accepted `null` since #1148 because
    /// that resource happens to render `Option` nullably; a producer that
    /// spells "unset" as `null` there and copies the idiom here must not
    /// fall off a cliff.
    #[test]
    fn a_null_model_reference_id_means_the_same_as_an_absent_one() {
        let model = json!({
            "display_name": "g",
            "routing": {"targets": [{"model": "a", "model_id": null}]},
        });
        validate_model(&model).unwrap();
        validate_model_lenient(&model).unwrap();
        assert_eq!(
            serde_json::from_value::<crate::models::Model>(model.clone())
                .unwrap()
                .routing
                .unwrap()
                .targets[0]
                .model_id,
            None,
            "serde reads a null id as absent; the schema must let it through to serde"
        );

        let semantic = json!({
            "display_name": "s",
            "semantic": {
                "embedding_model": "e", "embedding_model_id": null,
                "routes": [{"name": "r", "target": "t", "target_id": null, "examples": ["x"]}],
                "default": "d", "default_id": null,
                "match": {"threshold": 0.5},
                "on_embedding_failure": {"target": "safe", "target_id": null}
            }
        });
        validate_model(&semantic).unwrap();
        validate_model_lenient(&semantic).unwrap();

        let policy = json!({
            "name": "p",
            "applies_to": "all",
            "applies_to_model_id": null,
            "semantic": {"embedding_model": "e", "embedding_model_id": null, "threshold": 0.9}
        });
        validate_cache_policy(&policy).unwrap();
        validate_cache_policy_lenient(&policy).unwrap();

        let guardrail = json!({
            "name": "g", "kind": "semantic",
            "embedding_model": "e", "embedding_model_id": null,
            "deny_examples": ["x"], "deny_threshold": 0.8
        });
        validate_guardrail(&guardrail).unwrap();
        validate_guardrail_lenient(&guardrail).unwrap();

        // A null id is not a way to name the model, though: it satisfies
        // neither half of the alternative. Asserted at every site,
        // because the requiredness clause and the nullability widening
        // are two passes over the same schema and one can undo the other.
        let rejected = [
            json!({"display_name": "g", "routing": {"targets": [{"model_id": null}]}}),
            json!({"display_name": "e", "ensemble": {
                "panel": [{"model_id": null}], "judge": {"model": "j"}}}),
            json!({"display_name": "e", "ensemble": {
                "panel": [{"model": "a"}], "judge": {"model_id": null}}}),
            json!({"display_name": "s", "semantic": {
                "embedding_model_id": null,
                "routes": [{"name": "r", "target": "t", "examples": ["x"]}],
                "default": "d", "match": {"threshold": 0.5}}}),
            json!({"display_name": "s", "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "r", "target": "t", "examples": ["x"]}],
                "default_id": null, "match": {"threshold": 0.5}}}),
            json!({"display_name": "s", "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "r", "target_id": null, "examples": ["x"]}],
                "default": "d", "match": {"threshold": 0.5}}}),
            json!({"display_name": "s", "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "r", "target": "t", "examples": ["x"]}],
                "default": "d", "match": {"threshold": 0.5},
                "on_embedding_failure": {"target_id": null}}}),
        ];
        for case in rejected {
            assert!(
                validate_model(&case).is_err(),
                "strict accepted a null id as naming a model: {case}"
            );
            assert!(
                validate_model_lenient(&case).is_err(),
                "lenient accepted a null id as naming a model: {case}"
            );
        }
        assert!(validate_cache_policy(&json!({
            "name": "p", "semantic": {"embedding_model_id": null, "threshold": 0.9}
        }))
        .is_err());
        assert!(validate_guardrail(&json!({
            "name": "g", "kind": "semantic", "embedding_model_id": null,
            "deny_examples": ["x"], "deny_threshold": 0.8
        }))
        .is_err());
    }

    /// Relaxing the name field must not make "names the model no way at
    /// all" valid — that is the same missing reference it always was, and
    /// it stays rejected on both contracts.
    #[test]
    fn model_reference_naming_neither_field_is_still_rejected() {
        let cases = [
            json!({"display_name": "g", "routing": {"targets": [{"weight": 2}]}}),
            json!({"display_name": "e", "ensemble": {
                "panel": [{"temperature": 0.5}], "judge": {"model": "j"}}}),
            json!({"display_name": "e", "ensemble": {
                "panel": [{"model": "a"}], "judge": {"synthesis_prompt": "x"}}}),
            json!({"display_name": "s", "semantic": {
                "routes": [{"name": "r", "target": "t", "examples": ["x"]}],
                "default": "d", "match": {"threshold": 0.5}}}),
            json!({"display_name": "s", "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "r", "target": "t", "examples": ["x"]}],
                "match": {"threshold": 0.5}}}),
            json!({"display_name": "s", "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "r", "examples": ["x"]}],
                "default": "d", "match": {"threshold": 0.5}}}),
            json!({"display_name": "s", "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "r", "target": "t", "examples": ["x"]}],
                "default": "d", "match": {"threshold": 0.5},
                "on_embedding_failure": {"synthesis_prompt": "not a target"}}}),
        ];
        for case in cases {
            assert!(
                validate_model(&case).is_err(),
                "strict accepted a reference naming no model: {case}"
            );
            assert!(
                validate_model_lenient(&case).is_err(),
                "lenient accepted a reference naming no model: {case}"
            );
        }
    }

    /// A cache policy's model scope and its similarity embedder both take
    /// the id spelling; the embedder's requirement moves onto the pair.
    #[test]
    fn cache_policy_model_references_accept_the_id_spelling() {
        let scoped = json!({"name": "p", "applies_to_model_id": "m-1"});
        validate_cache_policy(&scoped).unwrap();
        validate_cache_policy_lenient(&scoped).unwrap();

        let embedder = json!({
            "name": "p",
            "semantic": {"embedding_model_id": "m-e", "threshold": 0.9}
        });
        validate_cache_policy(&embedder).unwrap();
        validate_cache_policy_lenient(&embedder).unwrap();

        let neither = json!({"name": "p", "semantic": {"threshold": 0.9}});
        assert!(validate_cache_policy(&neither).is_err());
        assert!(validate_cache_policy_lenient(&neither).is_err());
    }

    /// The guardrail embedder keeps its strict/lenient split: the write
    /// path demands one of the two spellings, the read path neither — a
    /// screening row that fails to load is fail-OPEN.
    #[test]
    fn guardrail_semantic_embedder_accepts_the_id_spelling() {
        let by_id = json!({
            "name": "g", "kind": "semantic",
            "embedding_model_id": "m-e",
            "deny_examples": ["x"], "deny_threshold": 0.8
        });
        validate_guardrail(&by_id).unwrap();
        validate_guardrail_lenient(&by_id).unwrap();

        // Neither spelling: refused on write, still loaded on read.
        let neither = json!({
            "name": "g", "kind": "semantic",
            "deny_examples": ["x"], "deny_threshold": 0.8
        });
        assert!(validate_guardrail(&neither).is_err());
        validate_guardrail_lenient(&neither).unwrap();

        // The threshold coupling still fires alongside the new
        // alternative — both live in the same `allOf`.
        let unthresholded = json!({
            "name": "g", "kind": "semantic",
            "embedding_model_id": "m-e", "deny_examples": ["x"]
        });
        assert!(validate_guardrail(&unthresholded).is_err());
    }

    #[test]
    fn guardrail_semantic_empty_example_is_refused_on_write_and_loads_on_read() {
        for (list, threshold) in [
            ("deny_examples", "deny_threshold"),
            ("allow_examples", "allow_threshold"),
        ] {
            let mut row = json!({
                "name": "g", "kind": "semantic", "embedding_model": "e",
                list: ["x", ""], threshold: 0.8
            });
            assert!(validate_guardrail(&row).is_err(), "{list}");
            validate_guardrail_lenient(&row).unwrap();
            row[list] = json!(["x"]);
            validate_guardrail(&row).unwrap();
        }
    }

    // ---- semantic-routing + embedding-modality schema tests (#641) ----

    #[test]
    fn model_semantic_form_passes() {
        let v = json!({
            "display_name": "prod-chat",
            "semantic": {
                "embedding_model": "bge-m3",
                "routes": [
                    {
                        "name": "legal",
                        "target": "claude-opus",
                        "description": "Contract & legal risk analysis",
                        "examples": ["分析这份合同里的潜在风险", "Review this NDA"],
                        "threshold": 0.8
                    },
                    {"name": "translate", "target": "gpt-4o-mini", "examples": ["帮我翻译这句话"]}
                ],
                "default": "gpt-4o",
                "match": {"distance_metric": "cosine", "aggregation": "max", "threshold": 0.75},
                "embedding_timeout_ms": 500,
                "on_embedding_failure": {"target": "gpt-4o-mini"}
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn model_semantic_minimal_form_passes() {
        let v = json!({
            "display_name": "prod-chat",
            "semantic": {
                "embedding_model": "bge-m3",
                "routes": [{"name": "a", "target": "m", "examples": ["hi"]}],
                "default": "gpt-4o",
                "match": {"threshold": 0.5}
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn model_semantic_can_be_ip_restricted_and_rate_limited() {
        // Top-level gates apply to the semantic router entry too.
        let v = json!({
            "display_name": "prod-chat",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5}
            },
            "allowed_cidrs": ["10.0.0.0/8"],
            "rate_limit": {"rpm": 60}
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn model_semantic_on_embedding_failure_accepts_bare_modes() {
        for mode in ["default", "fail"] {
            let v = json!({
                "display_name": "prod-chat",
                "semantic": {
                    "embedding_model": "e",
                    "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                    "default": "d",
                    "match": {"threshold": 0.5},
                    "on_embedding_failure": mode
                }
            });
            validate_model(&v).unwrap_or_else(|e| panic!("mode {mode:?} must validate: {e:?}"));
        }
    }

    #[test]
    fn model_semantic_with_direct_fields_fails() {
        // semantic is mutually exclusive with the direct upstream triple.
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "pk-1",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_semantic_with_routing_fails() {
        let v = json!({
            "display_name": "x",
            "routing": {"targets": [{"model": "a"}]},
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_semantic_missing_required_fields_fails() {
        // Missing `default`.
        let v = json!({
            "display_name": "x",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "match": {"threshold": 0.5}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_semantic_empty_routes_fails() {
        let v = json!({
            "display_name": "x",
            "semantic": {
                "embedding_model": "e",
                "routes": [],
                "default": "d",
                "match": {"threshold": 0.5}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_semantic_route_without_examples_fails() {
        // examples-only matching: a route needs at least one example.
        let v = json!({
            "display_name": "x",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": []}],
                "default": "d",
                "match": {"threshold": 0.5}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    // ---- semantic router, classifier mode ----

    fn jev_router(semantic_extra: Value, route: Value) -> Value {
        let mut semantic = json!({
            "classifier": {"type": "jev", "provider_key_id": "pk-ts"},
            "routes": [route],
            "default": "d"
        });
        for (k, v) in semantic_extra.as_object().unwrap() {
            semantic[k] = v.clone();
        }
        json!({"display_name": "r", "semantic": semantic})
    }

    fn jev_route() -> Value {
        json!({"name": "code", "target": "m", "description": "programming questions"})
    }

    /// Both sets must agree, because a classifier row is never one an
    /// older build wrote: whatever the write path refuses, the loader
    /// refuses too.
    fn assert_rejected_on_both(v: &Value, why: &str) {
        assert!(validate_model(v).is_err(), "strict accepted {why}: {v}");
        assert!(
            validate_model_lenient(v).is_err(),
            "lenient accepted {why}: {v}"
        );
    }

    #[test]
    fn model_semantic_classifier_form_passes_both_sets() {
        let minimal = jev_router(json!({}), jev_route());
        validate_model(&minimal).unwrap();
        validate_model_lenient(&minimal).unwrap();
        let m: Model = serde_json::from_value(minimal).unwrap();
        let c = m.semantic.unwrap().classifier.unwrap();
        assert_eq!(c.model, "jev-latest");
        assert_eq!(c.min_confidence, 0.5);
        assert_eq!(c.timeout_ms, 3000);
        assert_eq!(c.on_failure, crate::models::OnEmbeddingFailure::default());

        let full = json!({"display_name": "r", "semantic": {
            "classifier": {
                "type": "jev", "provider_key_id": "pk-ts", "model": "jev-1.13.0",
                "min_confidence": 0.7, "timeout_ms": 1500,
                "on_failure": {"target_id": "m-safe"}
            },
            "routes": [{"name": "code", "target_id": "m-1", "description": "code"}],
            "default_id": "m-2",
            "embedding_model_id": null
        }});
        validate_model(&full).unwrap();
        validate_model_lenient(&full).unwrap();
        for mode in ["default", "fail"] {
            let v = jev_router(json!({}), jev_route());
            let mut v = v;
            v["semantic"]["classifier"]["on_failure"] = json!(mode);
            validate_model(&v).unwrap();
        }
    }

    #[test]
    fn model_semantic_classifier_refuses_every_embedding_knob() {
        for (field, value) in [
            ("embedding_model", json!("e")),
            ("embedding_model_id", json!("m-e")),
            ("embedding_timeout_ms", json!(500)),
            ("on_embedding_failure", json!("fail")),
            ("match", json!({"threshold": 0.5})),
        ] {
            let v = jev_router(json!({ field: value }), jev_route());
            assert_rejected_on_both(&v, field);
        }
        for (field, value) in [("examples", json!(["x"])), ("threshold", json!(0.5))] {
            let mut route = jev_route();
            route[field] = value;
            assert_rejected_on_both(&jev_router(json!({}), route), field);
        }
    }

    /// A classifier names its decision model either as a direct model by
    /// id, or inline as a Provider Key plus model name; the inline key is
    /// required only without the id, on both sets, and a row naming
    /// neither — or only a `null` id — is refused by both.
    #[test]
    fn model_semantic_classifier_needs_a_model_id_or_an_inline_key() {
        for classifier in [
            json!({"type": "jev", "model_id": "m-jev"}),
            json!({"type": "jev", "model_id": "m-jev", "provider_key_id": "pk-ts", "model": "jev-1"}),
            json!({"type": "jev", "provider_key_id": "pk-ts"}),
        ] {
            let mut v = jev_router(json!({}), jev_route());
            v["semantic"]["classifier"] = classifier.clone();
            validate_model(&v).unwrap_or_else(|e| panic!("strict refused {classifier}: {e:?}"));
            validate_model_lenient(&v)
                .unwrap_or_else(|e| panic!("lenient refused {classifier}: {e:?}"));
        }
        for classifier in [
            json!({"type": "jev"}),
            json!({"type": "jev", "model_id": null}),
            json!({"type": "jev", "model_id": ""}),
        ] {
            let mut v = jev_router(json!({}), jev_route());
            v["semantic"]["classifier"] = classifier.clone();
            assert_rejected_on_both(&v, &classifier.to_string());
        }
        let mut v = jev_router(json!({}), jev_route());
        v["semantic"]["classifier"] = json!({"type": "jev", "model_id": "m-jev"});
        let m: Model = serde_json::from_value(v).unwrap();
        let c = m.semantic.unwrap().classifier.unwrap();
        assert_eq!(c.model_id.as_deref(), Some("m-jev"));
        assert_eq!(c.provider_key_id, "");
    }

    #[test]
    fn model_semantic_gemini_decision_requires_a_model_id_and_two_to_254_routes() {
        let mut router = jev_router(json!({}), jev_route());
        let classifier = json!({"type": "gemini_decision", "model_id": "m-decision"});
        router["semantic"]["classifier"] = classifier.clone();
        assert_rejected_on_both(&router, "Gemini Decision with one route");

        let routes: Vec<_> = (0..255)
            .map(|n| json!({"name": format!("route-{n}"), "target_id": "m-1", "description": "code"}))
            .collect();
        for n in [2, 254] {
            router["semantic"]["routes"] = json!(routes[..n]);
            validate_model(&router).unwrap();
            validate_model_lenient(&router).unwrap();
        }
        router["semantic"]["routes"] = json!(routes);
        assert_rejected_on_both(&router, "Gemini Decision with 255 routes");

        router["semantic"]["routes"] = json!(routes[..2]);
        for inline in [
            json!({"type": "gemini_decision", "provider_key_id": "pk"}),
            json!({"type": "gemini_decision", "provider_key_id": "pk", "model_id": null}),
        ] {
            router["semantic"]["classifier"] = inline;
            assert_rejected_on_both(&router, "Gemini Decision with only an inline key");
        }
        router["semantic"]["classifier"] = classifier;
        let model: Model = serde_json::from_value(router).unwrap();
        let config = model.semantic.unwrap().classifier.unwrap();
        assert_eq!(config.r#type, crate::models::ClassifierType::GeminiDecision);
        assert_eq!(config.model_id.as_deref(), Some("m-decision"));
    }

    #[test]
    fn model_semantic_classifier_route_needs_a_description() {
        let mut route = jev_route();
        route.as_object_mut().unwrap().shift_remove("description");
        assert_rejected_on_both(&jev_router(json!({}), route), "a route with no description");
    }

    #[test]
    fn model_semantic_classifier_block_is_closed_and_typed() {
        let bad = [
            json!({"provider_key_id": "pk"}),
            json!({"type": "jev"}),
            json!({"type": "other", "provider_key_id": "pk"}),
            json!({"type": "jev", "provider_key_id": "pk", "min_confidence": 1.5}),
            json!({"type": "jev", "provider_key_id": "pk", "timeout_ms": 0}),
            json!({"type": "jev", "provider_key_id": "pk", "on_failure": "skip"}),
        ];
        for classifier in bad {
            let mut v = jev_router(json!({}), jev_route());
            v["semantic"]["classifier"] = classifier.clone();
            assert_rejected_on_both(&v, &classifier.to_string());
        }
        // A typo is a write-path error; the loader tolerates it like any
        // unknown field.
        let mut v = jev_router(json!({}), jev_route());
        v["semantic"]["classifier"]["min_confidnce"] = json!(0.9);
        assert!(validate_model(&v).is_err());
        validate_model_lenient(&v).unwrap();
    }

    /// Embedding mode keeps the contract it had before a classifier
    /// existed, on the READ path too: `match`, the embedding model and
    /// each route's `examples` used to be required by the type itself, and
    /// are now required by the schema instead.
    #[test]
    fn model_semantic_embedding_mode_requirements_hold_on_both_sets() {
        let base = || {
            json!({"display_name": "x", "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5}
            }})
        };
        validate_model(&base()).unwrap();
        validate_model_lenient(&base()).unwrap();
        for field in ["match", "embedding_model"] {
            let mut v = base();
            v["semantic"].as_object_mut().unwrap().shift_remove(field);
            assert_rejected_on_both(&v, field);
        }
        let mut v = base();
        v["semantic"]["routes"][0]
            .as_object_mut()
            .unwrap()
            .shift_remove("examples");
        assert_rejected_on_both(&v, "a route with no examples");
    }

    /// The standalone `semantic` file renders every `Option` as nullable,
    /// so an explicit `null` must not satisfy the mode switch or `match`:
    /// serde reads it as absent.
    #[test]
    fn semantic_mode_switch_ignores_explicit_nulls() {
        let mut schema =
            serde_json::to_value(schemars::schema_for!(crate::models::Semantic)).unwrap();
        apply_model_ref_alternatives(&mut schema);
        let validator = jsonschema::options().build(&schema).unwrap();
        let null_classifier = json!({
            "classifier": null,
            "routes": [{"name": "a", "target": "m", "description": "d"}],
            "default": "d"
        });
        assert!(!validator.is_valid(&null_classifier));
        let null_match = json!({
            "embedding_model": "e",
            "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
            "default": "d",
            "match": null
        });
        assert!(!validator.is_valid(&null_match));
    }

    #[test]
    fn a_typesafe_provider_key_validates() {
        let pk = json!({"display_name": "ts", "api_key": "k", "provider": "typesafe"});
        validate_provider_key(&pk).unwrap();
        validate_provider_key_lenient(&pk).unwrap();
        let with_base = json!({
            "display_name": "ts", "api_key": "k", "provider": "typesafe",
            "api_base": "https://typesafe.internal"
        });
        validate_provider_key(&with_base).unwrap();
    }

    #[test]
    fn model_semantic_threshold_out_of_range_fails() {
        let v = json!({
            "display_name": "x",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 1.5}
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_embedding_modality_on_direct_passes() {
        // An embedding model is a direct model that also carries the
        // embedding-modality block.
        let v = json!({
            "display_name": "bge-m3",
            "provider": "openai",
            "model_name": "bge-m3",
            "provider_key_id": "pk-1",
            "embedding": {"dimensions": 1024, "normalize": false}
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn model_embedding_without_dimensions_fails() {
        let v = json!({
            "display_name": "bge-m3",
            "provider": "openai",
            "model_name": "bge-m3",
            "provider_key_id": "pk-1",
            "embedding": {"normalize": true}
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_embedding_on_routing_fails() {
        // The embedding block is modality metadata on a direct model — it
        // has no meaning on a virtual router.
        let v = json!({
            "display_name": "x",
            "routing": {"targets": [{"model": "a"}]},
            "embedding": {"dimensions": 1024}
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_embedding_on_semantic_fails() {
        let v = json!({
            "display_name": "x",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5}
            },
            "embedding": {"dimensions": 1024}
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_allowed_cidrs_passes_on_direct_and_routing() {
        // Direct model with an IP allowlist (#557).
        let direct = json!({
            "display_name": "ip-restricted",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "11111111-1111-1111-1111-111111111111",
            "allowed_cidrs": ["10.0.0.0/8", "2001:db8::/32"]
        });
        validate_model(&direct).unwrap();

        // Routing (Model Group) model can also be IP-restricted — the gate
        // binds to the requested model name regardless of its shape.
        let routing = json!({
            "display_name": "router-restricted",
            "routing": {
                "strategy": "failover",
                "targets": [{"model": "my-gpt4"}]
            },
            "allowed_cidrs": ["10.0.0.0/8"]
        });
        validate_model(&routing).unwrap();
    }

    #[test]
    fn model_missing_display_name_fails() {
        let v = json!({
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "pk-1"
        });
        let err = validate_model(&v).unwrap_err();
        assert!(err.message.to_lowercase().contains("display_name"));
    }

    /// Closed-enum on `provider` was the cause of api7/AISIX-Cloud#417
    /// — any catalog vendor not in the DP enum (`xai`, `openrouter`,
    /// future long-tail) failed schema validation at snapshot load
    /// and silently disappeared from dispatch. Phase A opened the
    /// field to a free-form string; the only invariant left is
    /// `minLength: 1`.
    #[test]
    fn model_accepts_arbitrary_provider_string() {
        // Every real models.dev catalog id must pass. `wafer.ai` is
        // the load-bearing example: one real vendor has a dot in its
        // id, so the schema pattern must accept `.` — rejecting it
        // would re-create the #417 bug class for that vendor.
        // `fireworks-ai` is the canonical hyphenated example.
        for provider in [
            "openai",
            "xai",
            "openrouter",
            "wafer.ai",
            "fireworks-ai",
            "togetherai",
            "this-is-some-new-vendor",
        ] {
            let v = json!({
                "display_name": "x",
                "provider": provider,
                "model_name": "x",
                "provider_key_id": "pk-1"
            });
            validate_model(&v).unwrap_or_else(|err| {
                panic!("provider {provider:?} should validate after #302 Phase A; got {err:?}")
            });
        }
    }

    /// Pattern guards against log-injection / cardinality explosion.
    /// Each rejected case here is a string the round-1 audit listed
    /// as a concern.
    #[test]
    fn model_rejects_provider_strings_outside_pattern() {
        for bad in [
            "\nfake_log_line",
            "openai\nline2",
            "with space",
            "UPPER",
            ".leading-dot",
            "-leading-hyphen",
            "_leading-underscore",
            "trailing-byte\0",
        ] {
            let v = json!({
                "display_name": "x",
                "provider": bad,
                "model_name": "x",
                "provider_key_id": "pk-1"
            });
            assert!(
                validate_model(&v).is_err(),
                "provider {bad:?} MUST be rejected by the pattern guard",
            );
        }
    }

    /// `maxLength: 64` bounds Prometheus label cardinality. The
    /// longest real models.dev catalog id today is ~19 chars; the
    /// cap is generous but finite. A regression that drops the cap
    /// would let a crafted ~10KB vendor string flow into metric
    /// labels.
    #[test]
    fn model_rejects_provider_string_over_maxlength() {
        let too_long = "a".repeat(65);
        let v = json!({
            "display_name": "x",
            "provider": too_long,
            "model_name": "x",
            "provider_key_id": "pk-1"
        });
        assert!(
            validate_model(&v).is_err(),
            "provider string > 64 chars MUST be rejected (Prometheus cardinality guard)",
        );
    }

    #[test]
    fn model_rejects_empty_provider_string() {
        let v = json!({
            "display_name": "x",
            "provider": "",
            "model_name": "x",
            "provider_key_id": "pk-1"
        });
        assert!(
            validate_model(&v).is_err(),
            "empty `provider` must fail (minLength: 1)"
        );
    }

    #[test]
    fn model_direct_with_routing_block_fails() {
        // Direct + routing both present violates the oneOf XOR.
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "pk-1",
            "routing": {"targets": [{"model": "y"}]}
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_routing_with_provider_key_id_fails() {
        // Router can't carry provider_key_id — that lives on the
        // target Models the router fans out to.
        let v = json!({
            "display_name": "router-1",
            "provider_key_id": "pk-1",
            "routing": {"targets": [{"model": "y"}]}
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_direct_missing_provider_key_id_fails() {
        // Direct model needs all three of provider / model_name /
        // provider_key_id.
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "gpt-4o"
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn model_rejects_additional_top_level() {
        let v = json!({
            "display_name":"x","provider":"openai","model_name":"g","provider_key_id":"pk-1",
            "rogue": 1
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn apikey_happy_path_passes() {
        let v = json!({"key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20","allowed_models":["a","b"]});
        validate_apikey(&v).unwrap();
    }

    #[test]
    fn apikey_grant_fields_are_both_optional() {
        // A key may grant models by name, by id, or (having neither)
        // not at all — so neither field is required on either path.
        let v =
            json!({"key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20"});
        validate_apikey(&v).unwrap();
        validate_apikey_lenient(&v).unwrap();
    }

    #[test]
    fn apikey_allowed_model_ids_is_accepted() {
        let hash = "9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20";
        for ids in [json!(["m-1", "m-2"]), json!([]), json!(null)] {
            let v = json!({"key_hash": hash, "allowed_model_ids": ids});
            validate_apikey(&v).unwrap();
            validate_apikey_lenient(&v).unwrap();
        }
        // Both grant shapes may be written together; the runtime lets the
        // ids decide.
        let v = json!({"key_hash": hash, "allowed_models": ["a"], "allowed_model_ids": ["m-1"]});
        validate_apikey(&v).unwrap();
        // Ids are resource ids, not numbers or objects.
        assert!(validate_apikey(&json!({"key_hash": hash, "allowed_model_ids": [1]})).is_err());
    }

    #[test]
    fn apikey_empty_allowed_models_is_valid_but_denies_all() {
        // Schema permits []; runtime ApiKey::can_access enforces deny-all.
        let v = json!({"key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20","allowed_models":[]});
        validate_apikey(&v).unwrap();
    }

    #[test]
    fn apikey_with_team_and_user_fields_passes() {
        let v = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":["gpt-4o"],
            "team_id": "team-uuid-1",
            "user_id": "member-uuid-1"
        });
        validate_apikey(&v).unwrap();
    }

    #[test]
    fn apikey_with_null_team_and_user_fields_passes() {
        let v = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":["gpt-4o"],
            "team_id": null,
            "user_id": null
        });
        validate_apikey(&v).unwrap();
    }

    #[test]
    fn apikey_rate_limit_accepts_rps_and_rph() {
        // Regression for #644: inline rate_limit on a caller API key must accept
        // the per-second and per-hour request windows too, not only
        // rpm/rpd/tpm/tpd/concurrency.
        let v = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":["gpt-4o"],
            "rate_limit": {"rps": 5, "rph": 500}
        });
        validate_apikey(&v).unwrap();
    }

    #[test]
    fn window_type_is_accepted_on_every_windowed_limit_and_nowhere_else() {
        let hash = "9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20";
        for wt in ["fixed", "sliding"] {
            validate_apikey(&json!({
                "key_hash": hash,
                "rate_limit": {"rph": 10, "window_type": wt},
                "mcp_rate_limits": {"github": {"rpm": 1, "window_type": wt}},
            }))
            .unwrap();
            validate_model(&json!({
                "display_name": "m", "provider": "openai", "model_name": "gpt-4o",
                "provider_key_id": "11111111-1111-1111-1111-111111111111",
                "rate_limit": {"rpm": 10, "window_type": wt}
            }))
            .unwrap();
            validate_rate_limit_policy(&json!({
                "name": "p",
                "conditions": [{"dimension": "team", "operator": "in", "value": ["t-1"]}],
                "limits": {"rpm": 20, "window_type": wt}
            }))
            .unwrap();
        }
        assert!(validate_apikey(&json!({
            "key_hash": hash,
            "rate_limit": {"rpm": 1, "window_type": "rolling"},
        }))
        .is_err());
        // The classic window/max_* policy shape does not take it.
        assert!(validate_rate_limit_policy(&json!({
            "name": "team-quota", "scope": "team", "scope_ref": "t",
            "window": "minute", "max_requests": 100, "window_type": "sliding"
        }))
        .is_err());
    }

    #[test]
    fn apikey_mcp_access_block_passes() {
        let v = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":["gpt-4o"],
            "mcp_access": {"allow": ["*"]}
        });
        validate_apikey(&v).unwrap();
        let v = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":["gpt-4o"],
            "mcp_access": {"allow": ["github__*"], "deny": ["github__delete_repo"]}
        });
        validate_apikey(&v).unwrap();
    }

    #[test]
    fn apikey_mcp_access_requires_an_explicit_allow_side() {
        // A block carrying only `deny` would silently grant nothing; the
        // schema forces the author to say what the key allows.
        let v = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":[],
            "mcp_access": {"deny": ["github__*"]}
        });
        assert!(validate_apikey(&v).is_err());
    }

    #[test]
    fn apikey_mcp_access_rejects_the_removed_mode_field() {
        // Write path: `mode` is gone from the authored shape and stays
        // rejected. Read path: a document a pre-0.10.0 control plane wrote
        // still carries the retired selector, and the lenient validator
        // must keep accepting it — the api_key row authenticates every
        // kind of traffic, so it must never be skipped over a dead key.
        let v = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":[],
            "mcp_access": {"mode": "inherit", "allow": ["*"]}
        });
        assert!(validate_apikey(&v).is_err());
        validate_apikey_lenient(&v).unwrap();
        validate_apikey_lenient(&json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":[],
            "mcp_access": {"mode": "deny", "allow": ["github__*"], "deny": ["x__y"]}
        }))
        .unwrap();
    }

    #[test]
    fn apikey_rejects_the_removed_allowed_tools_field() {
        let v = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":[],
            "allowed_tools": ["github__*"]
        });
        assert!(validate_apikey(&v).is_err());
    }

    #[test]
    fn mcp_policy_env_and_team_forms_pass() {
        validate_mcp_policy(&json!({
            "scope": "env",
            "allow": ["github__*"],
            "deny": ["github__delete_repo"]
        }))
        .unwrap();
        validate_mcp_policy(&json!({
            "scope": "team",
            "scope_ref": "team-uuid-1",
            "allow": ["*"],
            "enabled": true
        }))
        .unwrap();
    }

    #[test]
    fn mcp_policy_team_scope_requires_scope_ref() {
        // A team row without its team id could shadow the environment
        // layer; the cross-field guard rejects it at the schema gate.
        assert!(validate_mcp_policy(&json!({"scope": "team", "allow": ["*"]})).is_err());
        assert!(
            validate_mcp_policy(&json!({"scope": "team", "scope_ref": null, "allow": ["*"]}))
                .is_err()
        );
        // The environment layer carries no scope_ref.
        validate_mcp_policy(&json!({"scope": "env", "allow": []})).unwrap();
    }

    /// A refusal names the field at fault inside the shape the document was
    /// written for, instead of saying it matches no shape.
    #[test]
    fn a_refusal_names_the_field_inside_the_kind_it_was_written_for() {
        let bedrock = json!({
            "name": "g", "hook_point": "both", "kind": "bedrock",
            "guardrail_id": "", "guardrail_version": "1", "region": "us-east-1",
            "latency_mode": {"kind": "serial"},
            "aws_credentials": {"kind": "static", "access_key_id": "a", "secret_access_key": "s"},
        });
        let exporter = json!({
            "name": "e", "kind": "datadog", "site": "datadoghq.com", "credential_ref": "r",
        });
        let mut unknown_kind = exporter.clone();
        unknown_kind["kind"] = json!("nope");
        let key = json!({"key_hash": "h", "rate_limit": {"rpm": "10"}});
        for (result, path, message) in [
            (validate_guardrail_lenient(&bedrock), "/guardrail_id", ""),
            (
                validate_observability_exporter_lenient(&exporter),
                "",
                "\"service\" is a required property",
            ),
            (
                validate_observability_exporter_lenient(&unknown_kind),
                "/kind",
                "not one of the kinds this version supports",
            ),
            (validate_apikey_lenient(&key), "/rate_limit/rpm", ""),
        ] {
            let err = result.unwrap_err();
            assert_eq!(err.path, path, "{err:?}");
            assert!(err.message.contains(message), "{err:?}");
        }
    }

    #[test]
    fn the_lenient_schema_still_loads_a_pre_layer_row() {
        // Documents projected before the layered shape carry a `mode`
        // and no `allow`. The strict write path rejects them, but the
        // runtime loader must still accept them: a rejected `api_key`
        // row is skipped entirely, so the key would stop authenticating
        // for ALL traffic rather than merely losing MCP access.
        let key = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":[],
            "allowed_tools":["github__*"],
            "mcp_access": {"mode": "inherit"}
        });
        validate_apikey_lenient(&key).unwrap();
        assert!(validate_apikey(&key).is_err());

        let policy = json!({"scope": "env", "mode": "all"});
        validate_mcp_policy_lenient(&policy).unwrap();
        assert!(validate_mcp_policy(&policy).is_err());
    }

    #[test]
    fn mcp_id_form_sides_are_accepted_on_both_paths() {
        let hash = "9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20";
        let entry = json!({"server_id": "s-1", "tool": "create_issue"});

        for ids in [json!([entry.clone()]), json!([]), json!(null)] {
            let policy = json!({
                "scope": "env", "allow": ["*"], "deny": [],
                "allow_ids": ids, "deny_ids": ids,
            });
            validate_mcp_policy(&policy).unwrap();
            validate_mcp_policy_lenient(&policy).unwrap();

            let key = json!({
                "key_hash": hash,
                "mcp_access": {"allow": ["*"], "deny": [], "allow_ids": ids, "deny_ids": ids},
                "mcp_rate_limits": {},
                "mcp_rate_limits_by_id": {"s-1": {"rpm": 1}},
            });
            validate_apikey(&key).unwrap();
            validate_apikey_lenient(&key).unwrap();
        }

        // Both spellings may be written together; the runtime lets the ids
        // decide.
        validate_mcp_policy(&json!({
            "scope": "env",
            "allow": ["github__create_issue"],
            "allow_ids": [entry],
        }))
        .unwrap();
    }

    #[test]
    fn mcp_id_form_entries_must_name_a_server_and_a_tool_on_the_write_path() {
        let bad = [
            json!({"tool": "create_issue"}),
            json!({"server_id": "s-1"}),
            json!({"server_id": "", "tool": "create_issue"}),
            json!({"server_id": "s-1", "tool": ""}),
            json!({"server_id": "s-1", "tool": "x", "rogue": 1}),
            json!("s-1__create_issue"),
        ];
        for entry in bad {
            assert!(
                validate_mcp_policy(&json!({
                    "scope": "env", "allow": ["*"], "allow_ids": [entry.clone()]
                }))
                .is_err(),
                "allow_ids entry {entry} must be rejected on the write path"
            );
        }
    }

    #[test]
    fn a_half_written_mcp_tool_ref_still_loads_leniently() {
        // Pins the split, and requiredness is exactly what has to be
        // pinned on BOTH sets: the loader deserializes what it validates,
        // and a row it cannot deserialize is skipped whole — for an
        // `api_key` that means the key stops authenticating every kind of
        // traffic, not just losing MCP access. So one malformed entry in
        // one `allow_ids` array must degrade to an entry matching nothing,
        // never to a dead key.
        let hash = "9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20";
        for entry in [
            json!({"tool": "create_issue"}),
            json!({"server_id": "s-1"}),
            json!({"server_id": "", "tool": ""}),
        ] {
            let key = json!({
                "key_hash": hash,
                "mcp_access": {"allow": [], "allow_ids": [entry.clone()]},
            });
            validate_apikey_lenient(&key).unwrap();
            assert!(validate_apikey(&key).is_err());
            // And it really deserializes — validating leniently is only
            // half of what the loader does with the row.
            let parsed: crate::models::ApiKey = serde_json::from_value(key).unwrap();
            let refs = parsed.mcp_access.unwrap().allow_ids.unwrap();
            assert_eq!(refs.len(), 1);
        }
    }

    #[test]
    fn the_write_path_requires_the_name_form_beside_every_id_form() {
        // The id spelling is invisible to a gateway one release behind the
        // control plane, and the name spelling is the only thing such a
        // gateway can read. Writing a deny — or a per-server limit — in
        // the id spelling ALONE would leave that restriction simply absent
        // there for the length of the upgrade window: a restriction
        // failing open, silently. `allow` is required outright for the
        // same reason.
        let hash = "9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20";
        let entry = json!({"server_id": "s-1", "tool": "delete_repo"});

        // allow: required outright, so the id spelling alone is refused.
        assert!(validate_mcp_policy(&json!({
            "scope": "env", "allow_ids": [entry],
        }))
        .is_err());

        // deny, on a policy and on a key's own layer.
        let policy = json!({"scope": "env", "allow": ["*"], "deny_ids": [entry]});
        assert!(validate_mcp_policy(&policy).is_err());
        validate_mcp_policy(&json!({
            "scope": "env", "allow": ["*"], "deny": ["github__delete_repo"],
            "deny_ids": [entry],
        }))
        .unwrap();

        let key_only_ids =
            json!({"key_hash": hash, "mcp_access": {"allow": ["*"], "deny_ids": [entry]}});
        assert!(validate_apikey(&key_only_ids).is_err());

        // Per-server limits.
        let limits_only_ids =
            json!({"key_hash": hash, "mcp_rate_limits_by_id": {"s-1": {"rpm": 1}}});
        assert!(validate_apikey(&limits_only_ids).is_err());
        validate_apikey(&json!({
            "key_hash": hash,
            "mcp_rate_limits": {"github": {"rpm": 1}},
            "mcp_rate_limits_by_id": {"s-1": {"rpm": 1}},
        }))
        .unwrap();

        // An explicit `null` means the same as omitted, so it demands
        // nothing — only a real value does.
        validate_mcp_policy(&json!({"scope": "env", "allow": ["*"], "deny_ids": null})).unwrap();
        validate_apikey(&json!({"key_hash": hash, "mcp_rate_limits_by_id": null})).unwrap();

        // The loader takes every one of these rows regardless: the guard
        // is a write contract, never a reason to drop a stored row.
        validate_mcp_policy_lenient(&policy).unwrap();
        validate_apikey_lenient(&key_only_ids).unwrap();
        validate_apikey_lenient(&limits_only_ids).unwrap();
    }

    #[test]
    fn mcp_policy_requires_an_explicit_allow_side() {
        assert!(validate_mcp_policy(&json!({"scope": "env"})).is_err());
        assert!(validate_mcp_policy(&json!({"scope": "env", "deny": ["github__*"]})).is_err());
    }

    #[test]
    fn mcp_policy_rejects_unknown_fields_and_values() {
        assert!(validate_mcp_policy(&json!({"scope": "org", "allow": ["*"]})).is_err());
        assert!(validate_mcp_policy(&json!({"scope": "env", "allow": ["*"], "rogue": 1})).is_err());
        // `mode` is gone; a payload still carrying it is a write from a
        // control plane that has not caught up.
        assert!(
            validate_mcp_policy(&json!({"scope": "env", "mode": "all", "allow": ["*"]})).is_err()
        );
    }

    #[test]
    fn apikey_unknown_field_rejected() {
        let v = json!({
            "key_hash":"9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models":["a"],
            "bogus_field": true
        });
        assert!(validate_apikey(&v).is_err());
    }

    #[test]
    fn rate_limit_negative_value_rejected() {
        let v = json!({
            "display_name":"x","provider":"openai","model_name":"g","provider_key_id":"pk-1",
            "rate_limit": {"rpm": -1}
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn direct_model_background_check_passes() {
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "g",
            "provider_key_id": "pk-1",
            "background_model_check": {
                "enabled": true,
                "interval_seconds": 30,
                "timeout_seconds": 10,
                "prompt": "Respond with OK",
                "max_tokens": 8,
                "ignore_statuses": [408, 429],
                "stale_after_seconds": 90
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn routing_model_background_check_fails() {
        let v = json!({
            "display_name": "router-1",
            "routing": {
                "targets": [{"model": "my-gpt4"}]
            },
            "background_model_check": {
                "enabled": true,
                "interval_seconds": 30,
                "timeout_seconds": 10,
                "prompt": "Respond with OK",
                "max_tokens": 8,
                "stale_after_seconds": 90
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn direct_model_cooldown_block_passes() {
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "g",
            "provider_key_id": "pk-1",
            "cooldown": {
                "enabled": true,
                "default_seconds": 30,
                "max_seconds": 600,
                "honor_retry_after": true,
                "trigger_statuses": [401, 408, 429, 500, 502, 503, 504],
                "trigger_on_timeout": true,
                "trigger_on_transport": true
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn cooldown_block_partial_override_passes() {
        // Only set one field — defaults fill the rest at runtime.
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "g",
            "provider_key_id": "pk-1",
            "cooldown": {
                "default_seconds": 90
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn routing_model_cooldown_block_fails() {
        // Cooldown is direct-model-only — routing models project to
        // their underlying targets and have no upstream of their own.
        let v = json!({
            "display_name": "router-1",
            "routing": { "targets": [{"model": "x"}] },
            "cooldown": { "default_seconds": 30 }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn effort_mapping_is_direct_only_on_strict_writes() {
        let direct = json!({
            "display_name": "glm",
            "provider": "openai",
            "model_name": "glm-5.3",
            "provider_key_id": "pk-1",
            "effort_mapping": {"medium": "high"}
        });
        validate_model(&direct).unwrap();

        for virtual_model in [
            json!({
                "display_name": "group",
                "routing": {"targets": [{"model": "glm"}]},
                "effort_mapping": {"medium": "high"}
            }),
            json!({
                "display_name": "ensemble",
                "ensemble": {"panel": [{"model": "glm"}], "judge": {"model": "glm"}},
                "effort_mapping": {"medium": "high"}
            }),
            json!({
                "display_name": "semantic",
                "semantic": {
                    "embedding_model": "embed",
                    "routes": [{"name": "default", "target": "glm", "examples": ["hello"]}],
                    "default": "glm",
                    "match": {"threshold": 0.5}
                },
                "effort_mapping": {"medium": "high"}
            }),
            json!({
                "display_name": "embed",
                "provider": "openai",
                "model_name": "text-embedding-3-small",
                "provider_key_id": "pk-1",
                "embedding": {"dimensions": 1536},
                "effort_mapping": {"medium": "high"}
            }),
        ] {
            assert!(validate_model(&virtual_model).is_err());
            validate_model_lenient(&virtual_model).unwrap();
        }
    }

    /// The reserved forms of `effort_mapping`, and the one pair that is
    /// refused on BOTH contracts: `""` means "the request set no effort"
    /// and `null` means "send no effort field", so the two together are a
    /// rule that can never do anything. Read-path rejection is deliberate —
    /// nothing writes that pair, so a stored row carrying it is not a row
    /// an older control plane left behind.
    #[test]
    fn effort_mapping_reserved_forms_are_accepted_except_the_empty_null_pair() {
        let with = |mapping: Value| {
            json!({
                "display_name": "glm",
                "provider": "openai",
                "model_name": "glm-5.3",
                "provider_key_id": "pk-1",
                "effort_mapping": mapping
            })
        };

        let ok = with(json!({"": "high", "*": "low", "medium": null}));
        validate_model(&ok).unwrap();
        validate_model_lenient(&ok).unwrap();

        let bad = with(json!({"": null}));
        assert!(validate_model(&bad).is_err());
        assert!(validate_model_lenient(&bad).is_err());

        // An empty target value is a write-path refusal only: it asks to
        // send an effort the gateway reads back as "no effort set", but a
        // stored row carrying one must still load rather than vanish.
        for empty in [json!({"medium": ""}), json!({"": ""})] {
            let doc = with(empty);
            assert!(validate_model(&doc).is_err(), "{doc}");
            validate_model_lenient(&doc).unwrap();
        }
    }

    #[test]
    fn routing_fallback_on_statuses_range_is_enforced() {
        // AISIX-Cloud#1012: entries outside 400-599 are rejected by the
        // same committed-schema validation the admin API and etcd watch
        // paths share; an in-range list passes.
        let bad = json!({
            "display_name": "router-fos",
            "routing": {
                "targets": [{"model": "x"}],
                "fallback_on_statuses": [300]
            }
        });
        assert!(validate_model(&bad).is_err());
        let good = json!({
            "display_name": "router-fos",
            "routing": {
                "targets": [{"model": "x"}],
                "fallback_on_statuses": [408, 422]
            }
        });
        validate_model(&good).unwrap();
    }

    #[test]
    fn cooldown_rejects_invalid_status_code() {
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "g",
            "provider_key_id": "pk-1",
            "cooldown": { "trigger_statuses": [99] }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn cooldown_max_seconds_must_be_positive() {
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "g",
            "provider_key_id": "pk-1",
            "cooldown": { "max_seconds": 0 }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn routing_when_all_unavailable_fail_passes() {
        let v = json!({
            "display_name": "router-1",
            "routing": {
                "targets": [{"model": "a"}],
                "when_all_unavailable": "fail"
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn routing_when_all_unavailable_try_anyway_passes() {
        let v = json!({
            "display_name": "router-1",
            "routing": {
                "targets": [{"model": "a"}],
                "when_all_unavailable": "try_anyway"
            }
        });
        validate_model(&v).unwrap();
    }

    #[test]
    fn routing_when_all_unavailable_rejects_unknown_value() {
        let v = json!({
            "display_name": "router-1",
            "routing": {
                "targets": [{"model": "a"}],
                "when_all_unavailable": "yolo"
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn background_check_interval_below_min_fails() {
        // Minimum interval is 5s — guards misconfiguration from
        // burning provider quota on a 1s loop.
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "g",
            "provider_key_id": "pk-1",
            "background_model_check": {
                "enabled": true,
                "interval_seconds": 1,
                "timeout_seconds": 10,
                "prompt": "Respond with OK",
                "max_tokens": 8,
                "stale_after_seconds": 90
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn background_check_rejects_invalid_ignore_status() {
        let v = json!({
            "display_name": "x",
            "provider": "openai",
            "model_name": "g",
            "provider_key_id": "pk-1",
            "background_model_check": {
                "enabled": true,
                "interval_seconds": 30,
                "timeout_seconds": 10,
                "prompt": "Respond with OK",
                "max_tokens": 8,
                "ignore_statuses": [99],
                "stale_after_seconds": 90
            }
        });
        assert!(validate_model(&v).is_err());
    }

    #[test]
    fn schemas_initialise_once() {
        let a = Arc::as_ptr(&*SCHEMAS);
        let b = Arc::as_ptr(&*SCHEMAS);
        assert_eq!(a, b);
    }

    #[test]
    fn guardrail_bedrock_serial_passes() {
        let v = json!({
            "name": "block-pii",
            "kind": "bedrock",
            "guardrail_id": "abcdefgh1234",
            "guardrail_version": "DRAFT",
            "region": "us-east-1",
            "aws_credentials": {
                "kind": "static",
                "access_key_id": "AKIAEXAMPLE",
                "secret_access_key": "PLAINTEXT"
            },
            "latency_mode": { "kind": "serial" }
        });
        validate_guardrail(&v).unwrap();
    }

    #[test]
    fn guardrail_bedrock_timed_with_valid_timeout_passes() {
        let v = json!({
            "name": "block-pii",
            "kind": "bedrock",
            "guardrail_id": "id",
            "guardrail_version": "1",
            "region": "us-east-1",
            "aws_credentials": {
                "kind": "static",
                "access_key_id": "AKIA",
                "secret_access_key": "S"
            },
            "latency_mode": { "kind": "timed", "timeout_ms": 500 }
        });
        validate_guardrail(&v).unwrap();
    }

    #[test]
    fn guardrail_bedrock_timeout_below_min_rejected() {
        let v = json!({
            "name": "g",
            "kind": "bedrock",
            "guardrail_id": "id",
            "guardrail_version": "1",
            "region": "us-east-1",
            "aws_credentials": { "kind": "static", "access_key_id": "AKIA" },
            "latency_mode": { "kind": "timed", "timeout_ms": 50 }
        });
        assert!(validate_guardrail(&v).is_err());
    }

    #[test]
    fn guardrail_bedrock_unknown_credential_kind_rejected() {
        let v = json!({
            "name": "g",
            "kind": "bedrock",
            "guardrail_id": "id",
            "guardrail_version": "1",
            "region": "us-east-1",
            "aws_credentials": { "kind": "role_arn", "access_key_id": "AKIA" },
            "latency_mode": { "kind": "serial" }
        });
        assert!(validate_guardrail(&v).is_err());
    }

    /// The AssumeRole options require `role_arn` on the write path only:
    /// a stored row carrying one without the role still loads, so the
    /// guardrail keeps enforcing.
    #[test]
    fn guardrail_bedrock_role_options_need_role_arn_only_on_write() {
        let v = json!({
            "name": "g",
            "kind": "bedrock",
            "guardrail_id": "id",
            "guardrail_version": "1",
            "region": "us-east-1",
            "aws_credentials": {
                "kind": "static", "access_key_id": "a", "secret_access_key": "s",
                "external_id": "x"
            },
            "latency_mode": { "kind": "serial" }
        });
        assert!(validate_guardrail(&v).is_err());
        validate_guardrail_lenient(&v).expect("a stored row still loads");
        let mut with_role = v.clone();
        with_role["aws_credentials"]["role_arn"] = json!("arn:aws:iam::1:role/r");
        validate_guardrail(&with_role).expect("role_arn satisfies the dependency");
    }

    #[test]
    fn guardrail_azure_content_safety_passes() {
        // Regression for #437: the loader JSON schema must accept the
        // azure_content_safety kind, not just the Rust struct. timeout_ms
        // omitted here — it's optional (defaults to 5000 on the struct).
        let v = json!({
            "name": "prompt-shield",
            "kind": "azure_content_safety",
            "hook_point": "input",
            "endpoint": "https://my-resource.cognitiveservices.azure.com",
            "api_key": "plaintext-key"
        });
        validate_guardrail(&v).unwrap();
    }

    #[test]
    fn guardrail_azure_content_safety_with_timeout_passes() {
        let v = json!({
            "name": "prompt-shield",
            "kind": "azure_content_safety",
            "endpoint": "https://r.cognitiveservices.azure.com",
            "api_key": "k",
            "timeout_ms": 3000
        });
        validate_guardrail(&v).unwrap();
    }

    #[test]
    fn guardrail_azure_content_safety_missing_api_key_rejected() {
        let v = json!({
            "name": "g",
            "kind": "azure_content_safety",
            "endpoint": "https://r.cognitiveservices.azure.com"
        });
        assert!(validate_guardrail(&v).is_err());
    }

    #[test]
    fn guardrail_azure_content_safety_max_timeout_passes() {
        // Guards the exact regression class of #437: the loader schema
        // must accept everything AzureContentSafetyConfig's timeout_ms
        // (u32) accepts, INCLUDING u32::MAX. A future edit that tightens
        // the schema below u32::MAX would make the loader stricter than
        // the struct and silently drop valid rows — this test fails loud.
        let v = json!({
            "name": "g",
            "kind": "azure_content_safety",
            "endpoint": "https://r.cognitiveservices.azure.com",
            "api_key": "k",
            "timeout_ms": 4_294_967_295u64
        });
        validate_guardrail(&v).unwrap();
    }

    #[test]
    fn guardrail_azure_content_safety_timeout_overflow_rejected() {
        // u32::MAX + 1 — beyond what the struct can deserialize. The
        // schema must reject it at the gate so the loader skips the row
        // cleanly instead of surfacing an opaque serde error downstream.
        let v = json!({
            "name": "g",
            "kind": "azure_content_safety",
            "endpoint": "https://r.cognitiveservices.azure.com",
            "api_key": "k",
            "timeout_ms": 4_294_967_296u64
        });
        assert!(validate_guardrail(&v).is_err());
    }

    #[test]
    fn guardrail_aliyun_text_moderation_passes() {
        // Minimal row: region + access keys. Optional fields (endpoint,
        // threshold, streaming params) omitted — the struct applies defaults.
        let v = json!({
            "name": "aliyun-guard",
            "kind": "aliyun_text_moderation",
            "hook_point": "both",
            "region": "cn-shanghai",
            "access_key_id": "LTAI_EXAMPLE",
            "access_key_secret": "plaintext-secret"
        });
        validate_guardrail(&v).unwrap();
    }

    #[test]
    fn guardrail_aliyun_text_moderation_with_optional_fields_passes() {
        let v = json!({
            "name": "aliyun-guard",
            "kind": "aliyun_text_moderation",
            "region": "cn-beijing",
            "endpoint": "http://127.0.0.1:8080",
            "access_key_id": "id",
            "access_key_secret": "secret",
            "risk_level_threshold": "medium",
            "timeout_ms": 3000,
            "stream_processing_mode": "buffer_full"
        });
        validate_guardrail(&v).unwrap();
    }

    #[test]
    fn guardrail_aliyun_text_moderation_missing_secret_rejected() {
        let v = json!({
            "name": "g",
            "kind": "aliyun_text_moderation",
            "region": "cn-shanghai",
            "access_key_id": "id"
        });
        assert!(validate_guardrail(&v).is_err());
    }

    #[test]
    fn guardrail_aliyun_text_moderation_bad_threshold_rejected() {
        let v = json!({
            "name": "g",
            "kind": "aliyun_text_moderation",
            "region": "cn-shanghai",
            "access_key_id": "id",
            "access_key_secret": "s",
            "risk_level_threshold": "none"
        });
        assert!(validate_guardrail(&v).is_err());
    }

    // ---- kind=semantic: a threshold has no portable default -------------

    fn semantic_row(extra: Value) -> Value {
        let mut v = json!({
            "name": "g",
            "kind": "semantic",
            "embedding_model": "embed-1"
        });
        let fields = v.as_object_mut().unwrap();
        for (k, val) in extra.as_object().unwrap() {
            fields.insert(k.clone(), val.clone());
        }
        v
    }

    #[test]
    fn guardrail_semantic_deny_list_without_its_threshold_is_rejected() {
        // The write path refuses to guess. Cosine scales differ between
        // embedding models, so a defaulted threshold is not a convenience
        // — it is a number that silently under-protects on whichever
        // model it was not measured against.
        let v = semantic_row(json!({ "deny_examples": ["forbidden"] }));
        let err = validate_guardrail(&v).expect_err("a deny list needs its threshold");
        assert!(err.message.contains("`deny_threshold`"), "{}", err.message);
        // The message must not hand the operator a number to adopt.
        assert!(!err.message.contains("0.75"), "{}", err.message);
    }

    #[test]
    fn guardrail_semantic_allow_list_without_its_threshold_is_rejected() {
        let v = semantic_row(json!({ "allow_examples": ["permitted"] }));
        let err = validate_guardrail(&v).expect_err("an allow list needs its threshold");
        assert!(err.message.contains("`allow_threshold`"), "{}", err.message);
    }

    #[test]
    fn guardrail_semantic_needs_only_the_threshold_its_list_uses() {
        // Each threshold is required alongside ITS OWN list. Demanding an
        // allow threshold on a deny-only row would be asking for a number
        // that decides nothing.
        let deny_only = semantic_row(json!({
            "deny_examples": ["forbidden"],
            "deny_threshold": 0.5
        }));
        validate_guardrail(&deny_only).unwrap();

        let allow_only = semantic_row(json!({
            "allow_examples": ["permitted"],
            "allow_threshold": 0.5
        }));
        validate_guardrail(&allow_only).unwrap();

        let both_missing_one = semantic_row(json!({
            "deny_examples": ["forbidden"],
            "allow_examples": ["permitted"],
            "deny_threshold": 0.5
        }));
        let err = validate_guardrail(&both_missing_one).expect_err("allow list unthresholded");
        assert!(err.message.contains("`allow_threshold`"), "{}", err.message);
        assert!(!err.message.contains("`deny_threshold`"), "{}", err.message);
    }

    #[test]
    fn guardrail_semantic_with_no_examples_needs_no_threshold() {
        // A row with neither list screens nothing and is skipped at chain
        // build; requiring a number from it would reject a shape the
        // gateway already treats as inert.
        validate_guardrail(&semantic_row(json!({}))).unwrap();
    }

    #[test]
    fn guardrail_semantic_missing_threshold_does_not_mask_a_second_error() {
        // Same discipline as the unknown-field explainer: the message is
        // replaced only when the missing threshold is the whole story.
        let v = semantic_row(json!({
            "deny_examples": ["forbidden"],
            "text_source": "not_a_mode"
        }));
        let err = validate_guardrail(&v).expect_err("the enum is still wrong");
        assert!(!err.message.contains("`deny_threshold`"), "{}", err.message);
    }

    #[test]
    fn a_semantic_row_without_an_embedding_model_still_loads() {
        // The loader's failure unit is the ROW, so a requirement that
        // leaks into the lenient schema does not make a stored guardrail
        // stricter — it deletes it. A modelless row refuses every request
        // in scope (`fail_open` defaults to false), which is fail-closed;
        // losing it would let the traffic through unscreened.
        let modelless = json!({
            "name": "g",
            "kind": "semantic",
            "deny_examples": ["forbidden"],
            "deny_threshold": 0.5
        });
        validate_guardrail_lenient(&modelless)
            .expect("an unresolvable embedding model refuses per fail_open, it does not vanish");
        assert!(
            validate_guardrail(&modelless).is_err(),
            "but it cannot be SAVED"
        );
    }

    #[test]
    fn a_stored_semantic_list_without_its_threshold_is_rejected_on_read() {
        // The read path no longer fills a threshold in for a populated
        // list (#1409): no number is right for every embedding model, and
        // the last control plane that stored such a row is below the
        // support floor. The rejection names the field, since it is what
        // `/status/config` reports for the row.
        for (examples, threshold) in [
            ("deny_examples", "deny_threshold"),
            ("allow_examples", "allow_threshold"),
        ] {
            let row = semantic_row(json!({ examples: ["listed"] }));
            let err = validate_guardrail_lenient(&row)
                .expect_err("a populated list without its threshold must not load");
            assert!(
                err.message.contains(&format!("`{threshold}`")),
                "{}",
                err.message
            );
            let mut fixed = row.clone();
            fixed[threshold] = json!(0.5);
            validate_guardrail_lenient(&fixed).unwrap();
        }
        // A direction with no list still omits its key.
        validate_guardrail_lenient(&semantic_row(json!({}))).unwrap();
        validate_guardrail_lenient(&semantic_row(json!({
            "deny_examples": ["listed"], "deny_threshold": 0.5
        })))
        .unwrap();
    }

    #[test]
    fn guardrail_rejects_invalid_string_enums() {
        let cases = [
            json!({
                "name": "g",
                "kind": "azure_content_safety_text_moderation",
                "endpoint": "https://example.cognitiveservices.azure.com",
                "api_key": "key",
                "output_type": "TwoSeverityLevels"
            }),
            json!({
                "name": "g",
                "kind": "azure_content_safety_text_moderation",
                "endpoint": "https://example.cognitiveservices.azure.com",
                "api_key": "key",
                "categories": ["Hate", "Spam"]
            }),
            json!({
                "name": "g",
                "kind": "azure_content_safety_text_moderation",
                "endpoint": "https://example.cognitiveservices.azure.com",
                "api_key": "key",
                "text_source": "assistant_only"
            }),
            json!({
                "name": "g",
                "kind": "azure_content_safety_text_moderation",
                "endpoint": "https://example.cognitiveservices.azure.com",
                "api_key": "key",
                "stream_processing_mode": "chunked"
            }),
            json!({
                "name": "g",
                "kind": "pii",
                "detectors": [{ "type": "email", "action": "redact" }]
            }),
            json!({
                "name": "g",
                "kind": "pii",
                "custom_patterns": [{
                    "name": "employee_id",
                    "regex": "\\bEMP-\\d+\\b",
                    "action": "redact"
                }]
            }),
            json!({
                "name": "g",
                "kind": "pii",
                "default_action": "redact",
                "detectors": [{ "type": "email" }]
            }),
            json!({
                "name": "g",
                "kind": "pii",
                "detectors": [{ "type": "driver_license" }]
            }),
            json!({
                "name": "g",
                "kind": "presidio",
                "analyzer_url": "http://presidio-analyzer:3000",
                "anonymizer_url": "http://presidio-anonymizer:3000",
                "default_action": "redact"
            }),
            json!({
                "name": "g",
                "kind": "presidio",
                "analyzer_url": "http://presidio-analyzer:3000",
                "anonymizer_url": "http://presidio-anonymizer:3000",
                "entities": [{ "type": "EMAIL_ADDRESS", "action": "redact" }]
            }),
            json!({
                "name": "g",
                "kind": "presidio",
                "analyzer_url": "http://presidio-analyzer:3000",
                "anonymizer_url": "http://presidio-anonymizer:3000",
                "operator": "tokenize"
            }),
        ];

        for value in cases {
            assert!(
                validate_guardrail(&value).is_err(),
                "guardrail schema accepted invalid enum value: {value}",
            );
        }
    }

    #[test]
    fn guardrail_fail_safe_fields_stay_schema_open() {
        let cases = [
            json!({
                "name": "g",
                "kind": "keyword",
                "patterns": [],
                "enforcement_mode": "audit",
                "direction": "sideways"
            }),
            json!({
                "name": "g",
                "kind": "azure_content_safety_text_moderation",
                "endpoint": "https://example.cognitiveservices.azure.com",
                "api_key": "key",
                "on_buffer_exceeded": "drop"
            }),
            json!({
                "name": "g",
                "kind": "aliyun_text_moderation",
                "region": "cn-shanghai",
                "access_key_id": "id",
                "access_key_secret": "s",
                "on_buffer_exceeded": "drop"
            }),
            json!({
                "name": "g",
                "kind": "pii",
                "detectors": [{ "type": "email" }],
                "on_buffer_exceeded": "drop"
            }),
            json!({
                "name": "g",
                "kind": "lakera",
                "api_key": "key",
                "on_buffer_exceeded": "drop"
            }),
            json!({
                "name": "g",
                "kind": "presidio",
                "analyzer_url": "http://presidio-analyzer:3000",
                "anonymizer_url": "http://presidio-anonymizer:3000",
                "on_buffer_exceeded": "drop"
            }),
        ];

        for value in cases {
            validate_guardrail(&value).unwrap();
        }
    }

    #[test]
    fn guardrail_openai_moderation_model_stays_open() {
        let v = json!({
            "name": "openai-mod",
            "kind": "openai_moderation",
            "api_key": "plaintext-key",
            "model": "future-moderation-model"
        });
        validate_guardrail(&v).unwrap();
    }

    // ---- observability_exporter schema tests ----

    #[test]
    fn exporter_otlp_http_happy_path() {
        let v = json!({
            "name": "honeycomb",
            "kind": "otlp_http",
            "endpoint": "https://api.honeycomb.io/v1/traces",
            "headers": { "x-honeycomb-team": "abc" }
        });
        validate_observability_exporter(&v).unwrap();
    }

    #[test]
    fn exporter_otlp_http_rejects_an_endpoint_without_http_scheme() {
        let v = json!({
            "name": "x",
            "kind": "otlp_http",
            "endpoint": "grpc://api.honeycomb.io:4317"
        });
        assert!(validate_observability_exporter(&v).is_err());
    }

    /// Refused where it is written, naming the field; loaded where it is
    /// stored already.
    #[test]
    fn exporter_sampling_rules_are_strict_on_write_and_lenient_on_load() {
        let exporter = |rules: Value| {
            let mut row = json!({
                "name": "x", "kind": "otlp_http", "endpoint": "https://otel.example/v1/traces",
            });
            row.as_object_mut()
                .unwrap()
                .extend(rules.as_object().unwrap().clone());
            row
        };
        for accepted in [
            json!({"sample_rate": 0, "sample_on_statuses": ["500-599", "429"]}),
            json!({"sample_rate": 0.01, "sample_on_min_duration_ms": 1}),
            json!({"sample_rate": 1, "sample_on_statuses": ["100-599"], "sample_on_min_duration_ms": 30000}),
            json!({"sample_on_statuses": []}),
        ] {
            let row = exporter(accepted);
            validate_observability_exporter(&row).unwrap();
            validate_observability_exporter_lenient(&row).unwrap();
        }
        for (refused, field) in [
            (json!({"sample_on_statuses": ["500-599"]}), "/sample_rate"),
            (json!({"sample_on_min_duration_ms": 3000}), "/sample_rate"),
            (
                json!({"sample_rate": 0, "sample_on_statuses": ["599-500"]}),
                "/sample_on_statuses",
            ),
            (
                json!({"sample_rate": 0, "sample_on_statuses": ["500", "600"]}),
                "/sample_on_statuses",
            ),
            (
                json!({"sample_rate": 0, "sample_on_statuses": ["99"]}),
                "/sample_on_statuses",
            ),
            (
                json!({"sample_rate": 0, "sample_on_statuses": ["5xx"]}),
                "/sample_on_statuses",
            ),
            (
                json!({"sample_rate": 0, "sample_on_statuses": [""]}),
                "/sample_on_statuses",
            ),
            (
                json!({"sample_rate": 0, "sample_on_min_duration_ms": 0}),
                "/sample_on_min_duration_ms",
            ),
        ] {
            let row = exporter(refused);
            let err = validate_observability_exporter(&row).unwrap_err();
            assert!(err.path.starts_with(field), "{row}: {err}");
            validate_observability_exporter_lenient(&row).unwrap();
            serde_json::from_value::<crate::models::ObservabilityExporter>(row).unwrap();
        }
    }

    #[test]
    fn exporter_otlp_http_accepts_in_range_knobs() {
        // #519 B.2: sampling + content capture are real per-exporter knobs.
        for rate in [0.0, 0.5, 1.0] {
            let v = json!({
                "name": "otlp-knobs",
                "kind": "otlp_http",
                "endpoint": "https://api.honeycomb.io/v1/traces",
                "sample_rate": rate,
                "content_mode": "full",
                "content_max_bytes": 4096
            });
            validate_observability_exporter(&v).unwrap();
        }
    }

    #[test]
    fn exporter_otlp_http_rejects_out_of_range_sample_rate() {
        for rate in [-0.1, 1.1, 2.0] {
            let v = json!({
                "name": "x",
                "kind": "otlp_http",
                "endpoint": "https://api.honeycomb.io/v1/traces",
                "sample_rate": rate
            });
            assert!(
                validate_observability_exporter(&v).is_err(),
                "sample_rate {rate} must be rejected"
            );
        }
    }

    #[test]
    fn exporter_aliyun_sls_happy_path() {
        let v = json!({
            "name": "sls-prod",
            "kind": "aliyun_sls",
            "endpoint": "ap-southeast-3.log.aliyuncs.com",
            "project": "aisix-obs",
            "logstore": "request-events",
            "credential_ref": "sls-prod"
        });
        validate_observability_exporter(&v).unwrap();
    }

    #[test]
    fn exporter_aliyun_sls_allows_loopback_mock_endpoint() {
        // The L2 e2e points the DP at a local mock SLS over http://.
        let v = json!({
            "name": "sls-e2e",
            "kind": "aliyun_sls",
            "endpoint": "http://mock-sls:9000",
            "project": "p",
            "logstore": "l",
            "credential_ref": "mock"
        });
        validate_observability_exporter(&v).unwrap();
    }

    #[test]
    fn exporter_object_store_happy_path() {
        let v = json!({
            "name": "acme-s3",
            "kind": "object_store",
            "provider": "s3",
            "bucket": "acme-aisix-events",
            "prefix": "ai-gateway",
            "region": "us-east-1",
            "credential_ref": "acme-s3"
        });
        validate_observability_exporter(&v).unwrap();
    }

    #[test]
    fn exporter_object_store_requires_core_fields() {
        // Each config missing one required object_store field is rejected.
        let cases = [
            json!({"name":"x","kind":"object_store","bucket":"b","prefix":"p","credential_ref":"r"}),
            json!({"name":"x","kind":"object_store","provider":"s3","prefix":"p","credential_ref":"r"}),
            json!({"name":"x","kind":"object_store","provider":"s3","bucket":"b","credential_ref":"r"}),
            json!({"name":"x","kind":"object_store","provider":"s3","bucket":"b","prefix":"p"}),
        ];
        for v in cases {
            assert!(
                validate_observability_exporter(&v).is_err(),
                "incomplete object_store config must be rejected: {v}"
            );
        }
    }

    #[test]
    fn exporter_object_store_rejects_bad_provider() {
        let v = json!({
            "name": "x", "kind": "object_store",
            "provider": "wasabi", "bucket": "b", "prefix": "p", "credential_ref": "r"
        });
        assert!(validate_observability_exporter(&v).is_err());
    }

    #[test]
    fn exporter_object_store_cloud_identity_omits_credential_ref() {
        // cloud_identity (S3 / GCS): the DP uses its own attached identity, so
        // credential_ref is NOT required.
        for provider in ["s3", "gcs"] {
            let v = json!({
                "name": "x", "kind": "object_store",
                "provider": provider, "bucket": "b", "prefix": "p",
                "auth_mode": "cloud_identity"
            });
            validate_observability_exporter(&v)
                .unwrap_or_else(|e| panic!("cloud_identity {provider} should validate: {e:?}"));
        }
    }

    #[test]
    fn exporter_object_store_cloud_identity_rejects_azure() {
        // Azure cloud_identity is unsupported (managed identity needs a
        // non-secret account name the keyless config does not carry).
        let v = json!({
            "name": "x", "kind": "object_store",
            "provider": "azure_blob", "bucket": "c", "prefix": "p",
            "auth_mode": "cloud_identity"
        });
        assert!(validate_observability_exporter(&v).is_err());
    }

    #[test]
    fn exporter_object_store_credential_ref_mode_still_requires_ref() {
        // Default (no auth_mode) and explicit credential_ref both require the
        // ref — only cloud_identity drops it.
        for v in [
            json!({"name":"x","kind":"object_store","provider":"s3","bucket":"b","prefix":"p"}),
            json!({"name":"x","kind":"object_store","provider":"s3","bucket":"b","prefix":"p","auth_mode":"credential_ref"}),
        ] {
            assert!(
                validate_observability_exporter(&v).is_err(),
                "credential_ref must be required outside cloud_identity: {v}"
            );
        }
    }

    #[test]
    fn exporter_object_store_allows_plaintext_endpoint_on_any_host() {
        for endpoint in ["http://minio:9000", "http://minio-prod.internal:9000"] {
            let v = json!({
                "name": "s3", "kind": "object_store",
                "provider": "s3", "bucket": "b", "prefix": "p",
                "endpoint": endpoint, "credential_ref": "mock"
            });
            validate_observability_exporter(&v).unwrap();
        }
    }

    #[test]
    fn exporter_object_store_rejects_an_endpoint_without_http_scheme() {
        let v = json!({
            "name": "x", "kind": "object_store",
            "provider": "s3", "bucket": "b", "prefix": "p",
            "endpoint": "ftp://minio:9000", "credential_ref": "r"
        });
        assert!(validate_observability_exporter(&v).is_err());
    }

    #[test]
    fn exporter_aliyun_sls_requires_project_logstore_credential() {
        for missing in ["project", "logstore", "credential_ref"] {
            let mut v = json!({
                "name": "x",
                "kind": "aliyun_sls",
                "endpoint": "ap-southeast-3.log.aliyuncs.com",
                "project": "p",
                "logstore": "l",
                "credential_ref": "r"
            });
            v.as_object_mut().unwrap().shift_remove(missing);
            assert!(
                validate_observability_exporter(&v).is_err(),
                "missing `{missing}` must be rejected"
            );
        }
    }

    #[test]
    fn exporter_aliyun_sls_rejects_plaintext_credentials() {
        // No AccessKey field is allowed at the schema layer either —
        // `additionalProperties: false` rejects it before serde runs.
        let v = json!({
            "name": "x",
            "kind": "aliyun_sls",
            "endpoint": "ap-southeast-3.log.aliyuncs.com",
            "project": "p",
            "logstore": "l",
            "credential_ref": "r",
            "access_key_secret": "AKIASECRET"
        });
        assert!(validate_observability_exporter(&v).is_err());
    }

    #[test]
    fn exporter_aliyun_sls_content_capture_fields() {
        let base = |extra: serde_json::Value| {
            let mut v = json!({
                "name": "x",
                "kind": "aliyun_sls",
                "endpoint": "ap-southeast-3.log.aliyuncs.com",
                "project": "p",
                "logstore": "l",
                "credential_ref": "r"
            });
            let obj = v.as_object_mut().unwrap();
            for (k, val) in extra.as_object().unwrap() {
                obj.insert(k.clone(), val.clone());
            }
            v
        };
        // Opt-in content capture validates.
        validate_observability_exporter(&base(
            json!({ "content_mode": "full", "content_max_bytes": 4096 }),
        ))
        .unwrap();
        // Unknown content_mode is rejected.
        assert!(
            validate_observability_exporter(&base(json!({ "content_mode": "verbose" }))).is_err()
        );
        // content_max_bytes must be a positive integer.
        assert!(validate_observability_exporter(&base(json!({ "content_max_bytes": 0 }))).is_err());
    }

    #[test]
    fn exporter_rejects_unknown_kind() {
        let v = json!({ "name": "x", "kind": "splunk_hec", "endpoint": "https://x" });
        assert!(validate_observability_exporter(&v).is_err());
    }

    #[test]
    fn exporter_datadog_happy_path() {
        let v = json!({
            "name": "datadog-prod",
            "kind": "datadog",
            "site": "datadoghq.com",
            "credential_ref": "datadog-prod",
            "service": "ai-gateway",
            "ddsource": "aisix-ai-gateway",
            "tags": ["team:platform", "tier:prod"]
        });
        validate_observability_exporter(&v).unwrap();
    }

    #[test]
    fn exporter_datadog_accepts_every_allow_list_site() {
        for site in [
            "datadoghq.com",
            "us3.datadoghq.com",
            "us5.datadoghq.com",
            "datadoghq.eu",
            "ap1.datadoghq.com",
            "ap2.datadoghq.com",
            "ddog-gov.com",
        ] {
            let v = json!({
                "name": "x",
                "kind": "datadog",
                "site": site,
                "credential_ref": "r",
                "service": "s"
            });
            validate_observability_exporter(&v)
                .unwrap_or_else(|e| panic!("site {site:?} must validate: {e:?}"));
        }
    }

    #[test]
    fn exporter_datadog_rejects_non_allow_list_site() {
        // A plausible-looking but unsupported / spoofed site must be rejected —
        // no exfil to an arbitrary `http-intake.logs.<host>`.
        for bad in [
            "evil.datadoghq.com.attacker.test",
            "datadoghq.org",
            "us9.datadoghq.com",
            "datadog.com",
            "datadoghq.com:443", // a port is NOT allowed on a real site
            "",
        ] {
            let v = json!({
                "name": "x",
                "kind": "datadog",
                "site": bad,
                "credential_ref": "r",
                "service": "s"
            });
            assert!(
                validate_observability_exporter(&v).is_err(),
                "site {bad:?} must be rejected by the allow-list"
            );
        }
    }

    #[test]
    fn exporter_datadog_allows_loopback_mock_site() {
        // The e2e points the DP at a local mock Datadog intake — bare host OR
        // host:port. The harness binds a FREE port, so `:port` must validate
        // (the prior exact-enum rejected it while the sink accepted it — #548).
        for site in ["mock-datadog", "127.0.0.1:54321", "localhost:8080"] {
            let v = json!({
                "name": "datadog-e2e",
                "kind": "datadog",
                "site": site,
                "credential_ref": "mock",
                "service": "ai-gateway"
            });
            validate_observability_exporter(&v)
                .unwrap_or_else(|e| panic!("loopback site {site:?} must validate: {e:?}"));
        }
    }

    #[test]
    fn exporter_datadog_requires_site_credential_service() {
        for missing in ["site", "credential_ref", "service"] {
            let mut v = json!({
                "name": "x",
                "kind": "datadog",
                "site": "datadoghq.com",
                "credential_ref": "r",
                "service": "s"
            });
            v.as_object_mut().unwrap().shift_remove(missing);
            assert!(
                validate_observability_exporter(&v).is_err(),
                "missing `{missing}` must be rejected"
            );
        }
    }

    #[test]
    fn exporter_datadog_rejects_plaintext_api_key() {
        // No API-key field is allowed at the schema layer either —
        // `additionalProperties: false` rejects it before serde runs.
        let v = json!({
            "name": "x",
            "kind": "datadog",
            "site": "datadoghq.com",
            "credential_ref": "r",
            "service": "s",
            "api_key": "DDSECRET"
        });
        assert!(validate_observability_exporter(&v).is_err());
    }

    #[test]
    fn exporter_datadog_content_capture_fields() {
        let base = |extra: serde_json::Value| {
            let mut v = json!({
                "name": "x",
                "kind": "datadog",
                "site": "datadoghq.com",
                "credential_ref": "r",
                "service": "s"
            });
            let obj = v.as_object_mut().unwrap();
            for (k, val) in extra.as_object().unwrap() {
                obj.insert(k.clone(), val.clone());
            }
            v
        };
        // Opt-in content capture validates.
        validate_observability_exporter(&base(
            json!({ "content_mode": "full", "content_max_bytes": 4096 }),
        ))
        .unwrap();
        // Unknown content_mode is rejected.
        assert!(
            validate_observability_exporter(&base(json!({ "content_mode": "verbose" }))).is_err()
        );
        // content_max_bytes must be a positive integer (min 1).
        assert!(validate_observability_exporter(&base(json!({ "content_max_bytes": 0 }))).is_err());
        // content_max_bytes is capped at 1 MiB (Datadog per-log limit).
        assert!(
            validate_observability_exporter(&base(json!({ "content_max_bytes": 1_048_577 })))
                .is_err()
        );
    }

    // ---- rate_limit_policy schema tests ----

    #[test]
    fn rate_limit_policy_happy_path() {
        let v = json!({
            "name": "team-quota",
            "scope": "team",
            "scope_ref": "team-uuid-1",
            "window": "minute",
            "max_requests": 100,
            "max_tokens": 50000
        });
        validate_rate_limit_policy(&v).unwrap();
    }

    #[test]
    fn rate_limit_policy_rejects_unknown_scope() {
        let v = json!({
            "name": "bad",
            "scope": "org",
            "scope_ref": "x",
            "window": "minute",
            "max_requests": 10
        });
        assert!(validate_rate_limit_policy(&v).is_err());
    }

    #[test]
    fn rate_limit_policy_rejects_unknown_window() {
        // "day" graduated into the enum (#771); "week" stays out.
        let v = json!({
            "name": "bad",
            "scope": "team",
            "scope_ref": "x",
            "window": "week",
            "max_requests": 10
        });
        assert!(validate_rate_limit_policy(&v).is_err());
    }

    #[test]
    fn rate_limit_policy_rejects_extra_field() {
        let v = json!({
            "name": "bad",
            "scope": "team",
            "scope_ref": "x",
            "window": "minute",
            "max_requests": 10,
            "extra": 1
        });
        assert!(validate_rate_limit_policy(&v).is_err());
    }

    #[test]
    fn rate_limit_policy_rejects_zero_max_requests() {
        let v = json!({
            "name": "bad",
            "scope": "team",
            "scope_ref": "x",
            "window": "minute",
            "max_requests": 0
        });
        assert!(validate_rate_limit_policy(&v).is_err());
    }

    #[test]
    fn rate_limit_policy_rejects_no_limits() {
        let v = json!({
            "name": "noop",
            "scope": "team",
            "scope_ref": "x",
            "window": "minute"
        });
        assert!(validate_rate_limit_policy(&v).is_err());
    }

    // ---- rate_limit_policy conditional form (AISIX-Cloud#892) ----

    #[test]
    fn rate_limit_policy_conditional_form_passes_both_validator_sets() {
        let v = json!({
            "name": "algo-team-premium",
            "conditions": [
                { "dimension": "team", "operator": "in", "value": ["t-1"] },
                { "logic": "or", "children": [
                    { "dimension": "model_name", "operator": "~~", "value": "^gpt-4\\.1" },
                    { "dimension": "provider", "operator": "==", "value": "anthropic" }
                ]}
            ],
            "group_by": ["team"],
            "limits": { "rpm": 1000, "tpm": 1000000 },
            "action": "reject"
        });
        validate_rate_limit_policy(&v).unwrap();
        validate_rate_limit_policy_lenient(&v).unwrap();
    }

    #[test]
    fn rate_limit_policy_conditional_minimal_is_just_limits() {
        // conditions/group_by/action are all optional — `limits` alone
        // is a valid "cap every request in the env" policy.
        let v = json!({
            "name": "env-wide",
            "limits": { "concurrency": 10 }
        });
        validate_rate_limit_policy(&v).unwrap();
    }

    #[test]
    fn rate_limit_policy_rejects_mixed_forms() {
        // A row carrying both a classic field and a conditional field
        // fails the injected oneOf in BOTH validator sets — an old DP
        // must never half-enforce such a row.
        let v = json!({
            "name": "mixed",
            "scope": "team",
            "scope_ref": "x",
            "window": "minute",
            "max_requests": 10,
            "limits": { "rpm": 5 }
        });
        assert!(validate_rate_limit_policy(&v).is_err());
        assert!(validate_rate_limit_policy_lenient(&v).is_err());
    }

    #[test]
    fn rate_limit_policy_condition_node_unknown_field_writes_red_reads_reported() {
        // ConditionNode is #[serde(untagged)]: serde silently swallows
        // unknown fields inside untagged content, so the schema closure is
        // the only guard on write — and `unknown_field_paths` is the only
        // report on read, since serde_ignored cannot see in there either.
        let v = json!({
            "name": "sneaky",
            "conditions": [
                { "dimension": "team", "operator": "==", "value": "t-1", "extra": 1 }
            ],
            "limits": { "rpm": 5 }
        });
        assert!(validate_rate_limit_policy(&v).is_err());
        validate_rate_limit_policy_lenient(&v).expect("a stored policy keeps limiting");
        assert_eq!(
            unknown_field_paths("rate_limit_policy", &v),
            vec!["conditions.0.extra".to_string()]
        );
    }

    #[test]
    fn rate_limit_policy_rejects_unknown_dimension_and_operator() {
        let bad_dim = json!({
            "name": "bad",
            "conditions": [ { "dimension": "region", "operator": "==", "value": "us" } ],
            "limits": { "rpm": 5 }
        });
        assert!(validate_rate_limit_policy(&bad_dim).is_err());
        let bad_op = json!({
            "name": "bad",
            "conditions": [ { "dimension": "team", "operator": "matches", "value": "t" } ],
            "limits": { "rpm": 5 }
        });
        assert!(validate_rate_limit_policy(&bad_op).is_err());
    }

    #[test]
    fn rate_limit_policy_classic_rows_unchanged_by_892() {
        // The exact pre-#892 shape keeps validating — stored rows are
        // never rewritten, so the classic branch must stay byte-stable.
        let v = json!({
            "name": "team-acme-tpm",
            "scope": "team",
            "scope_ref": "11111111-1111-1111-1111-111111111111",
            "window": "minute",
            "max_requests": 1000,
            "max_tokens": 1000000
        });
        validate_rate_limit_policy(&v).unwrap();
        validate_rate_limit_policy_lenient(&v).unwrap();
    }

    // ---- provider_key schema (issue #302 Phase A skeleton) ----

    #[test]
    fn provider_key_minimal_passes() {
        let v = json!({
            "display_name": "openai-prod",
            "api_key": "sk-x"
        });
        validate_provider_key(&v).unwrap();
    }

    #[test]
    fn provider_key_legacy_payload_without_phase_a_fields_passes() {
        // Pre-#302 payload — no provider / adapter / telemetry_tags.
        // Must still validate so existing on-disk rows keep loading.
        let v = json!({
            "display_name": "openai-prod",
            "api_key": "sk-x",
            "api_base": "https://api.openai.com/v1"
        });
        validate_provider_key(&v).unwrap();
    }

    #[test]
    fn provider_key_with_phase_a_fields_passes() {
        let v = json!({
            "display_name": "deepseek-prod",
            "api_key": "sk-x",
            "api_base": "https://api.deepseek.com/v1",
            "provider": "deepseek",
            "adapter": "openai",
            "telemetry_tags": {
                "kind": "catalog",
                "featured": true,
                "branded_provider": "deepseek",
                "pk_label": "production"
            }
        });
        validate_provider_key(&v).unwrap();
    }

    /// AISIX-Cloud#1388 / the two-protocol upstream: one credential, an
    /// OpenAI-compatible path and an Anthropic-compatible one on the same
    /// host. Both entry shapes have to validate — with a `base` override
    /// and without one (the bare declaration that a surface exists).
    #[test]
    fn provider_key_with_apis_entries_passes() {
        let v = json!({
            "display_name": "deepseek-prod",
            "api_key": "sk-x",
            "api_base": "https://api.deepseek.com/v1",
            "provider": "deepseek",
            "adapter": "openai",
            "apis": {
                "responses": {},
                "messages": {"base": "https://api.deepseek.com/anthropic"}
            }
        });
        validate_provider_key(&v).unwrap();

        // An empty map is meaningful on its own: it says the key serves
        // nothing beyond what its adapter implies.
        let v = json!({
            "display_name": "vllm",
            "api_key": "sk-x",
            "api_base": "https://vllm.internal/v1",
            "provider": "openai",
            "apis": {}
        });
        validate_provider_key(&v).unwrap();
    }

    #[test]
    fn provider_key_accepts_gemini_at_the_default_or_an_explicit_base() {
        for entry in [json!({}), json!({"base": "https://native.example/v1beta"})] {
            let row = json!({"display_name":"dual", "api_key":"k", "apis":{"gemini":entry}});
            validate_provider_key(&row).unwrap();
            validate_provider_key_lenient(&row).unwrap();
        }
    }

    #[test]
    fn provider_key_accepts_chat_completions_settings() {
        for entry in [
            json!({}),
            json!({"enabled": true, "base": ""}),
            json!({"enabled": false, "base": "https://chat.example/v2"}),
        ] {
            let row =
                json!({"display_name":"dual", "api_key":"k", "apis":{"chat_completions":entry}});
            validate_provider_key(&row).unwrap();
            validate_provider_key_lenient(&row).unwrap();
        }
    }

    /// The surface key set is closed on the write path, so a typo (or a
    /// surface this release does not serve) fails loudly rather than
    /// sitting in the document doing nothing.
    #[test]
    fn provider_key_rejects_an_unknown_api_surface() {
        let v = json!({
            "display_name": "x",
            "api_key": "sk-x",
            "apis": {"embeddings": {"base": "https://up/v1"}}
        });
        validate_provider_key(&v).unwrap_err();
    }

    /// …but the read path tolerates one, so a surface added by a newer
    /// control plane is ignored instead of taking the whole Provider Key
    /// row — and with it every model that references the key — offline.
    #[test]
    fn lenient_provider_key_tolerates_an_unknown_api_surface() {
        let v = json!({
            "display_name": "x",
            "api_key": "sk-x",
            "apis": {"embeddings": {"base": "https://up/v1"}}
        });
        validate_provider_key_lenient(&v).unwrap();
    }

    #[test]
    fn provider_key_with_byo_telemetry_shape_passes() {
        let v = json!({
            "display_name": "internal-llm",
            "api_key": "sk-x",
            "telemetry_tags": {
                "kind": "byo",
                "branded_provider": null,
                "byo_label": "platform-team"
            }
        });
        validate_provider_key(&v).unwrap();
    }

    #[test]
    fn provider_key_rejects_unknown_adapter_value() {
        let v = json!({
            "display_name": "x",
            "api_key": "k",
            "adapter": "not-a-real-adapter"
        });
        assert!(validate_provider_key(&v).is_err());
    }

    #[test]
    fn provider_key_rejects_unknown_telemetry_field() {
        let v = json!({
            "display_name": "x",
            "api_key": "k",
            "telemetry_tags": { "unknown_tag": "v" }
        });
        assert!(validate_provider_key(&v).is_err());
    }

    #[test]
    fn provider_key_rejects_unknown_top_level_field() {
        // Top-level additionalProperties=false still applies — only
        // the explicitly-listed Phase A fields are accepted.
        let v = json!({
            "display_name": "x",
            "api_key": "k",
            "rogue": 1
        });
        assert!(validate_provider_key(&v).is_err());
    }

    #[test]
    fn provider_key_rejects_unknown_telemetry_kind() {
        // `kind` is the closed `"catalog" | "byo"` set.
        let v = json!({
            "display_name": "x",
            "api_key": "k",
            "telemetry_tags": { "kind": "third-party" }
        });
        assert!(validate_provider_key(&v).is_err());
    }

    // ---- provider_key schema (issue #302 Phase A2.5 — request/response) ----

    #[test]
    fn provider_key_with_request_block_passes() {
        // Mirror the on-disk example in issue #302 §5 exactly.
        let v = json!({
            "display_name": "deepseek-prod",
            "api_key": "sk-x",
            "request": {
                "param_renames":       { "max_completion_tokens": "max_tokens" },
                "param_constraints":   { "temperature_max": 1.0 },
                "default_headers":     { "X-Foo": "bar" },
                "default_body_fields": { "safe_prompt": true }
            }
        });
        validate_provider_key(&v).unwrap();
    }

    #[test]
    fn provider_key_with_response_block_passes() {
        let v = json!({
            "display_name": "deepseek-prod",
            "api_key": "sk-x",
            "response": {
                "content_list_to_string": false,
                "reasoning_field":        "delta.reasoning_content"
            }
        });
        validate_provider_key(&v).unwrap();
    }

    #[test]
    fn provider_key_with_empty_request_response_blocks_passes() {
        // `{}` for each block must validate — matches the Rust-side
        // all-default deserialization path.
        let v = json!({
            "display_name": "x",
            "api_key": "k",
            "request": {},
            "response": {}
        });
        validate_provider_key(&v).unwrap();
    }

    #[test]
    fn provider_key_request_rejects_unknown_field() {
        let v = json!({
            "display_name": "x",
            "api_key": "k",
            "request": { "param_rename": {} }
        });
        assert!(validate_provider_key(&v).is_err());
    }

    #[test]
    fn provider_key_response_rejects_unknown_field() {
        let v = json!({
            "display_name": "x",
            "api_key": "k",
            "response": { "reasoning_fields": "delta.foo" }
        });
        assert!(validate_provider_key(&v).is_err());
    }

    #[test]
    fn provider_key_drop_params_takes_dot_separated_key_paths() {
        let with = |paths: Value| json!({ "display_name": "x", "api_key": "k", "request": { "drop_params": paths } });
        let ok = with(json!(["output_config.effort", "top_k", "top_k"]));
        validate_provider_key(&ok).unwrap();
        validate_provider_key_lenient(&ok).unwrap();
        for bad in ["", ".effort", "output_config.", "output_config..effort"] {
            let doc = with(json!([bad]));
            assert!(
                validate_provider_key(&doc).is_err(),
                "strict accepted {bad:?}"
            );
            assert!(
                validate_provider_key_lenient(&doc).is_err(),
                "lenient accepted {bad:?}"
            );
        }
    }

    #[test]
    fn provider_key_request_param_constraints_rejects_unknown_field() {
        // `param_constraints` is closed (`additionalProperties: false`)
        // so a stray `top_p_max` from a future schema iteration can't
        // sneak past today's DP.
        let v = json!({
            "display_name": "x",
            "api_key": "k",
            "request": {
                "param_constraints": { "top_p_max": 0.9 }
            }
        });
        assert!(validate_provider_key(&v).is_err());
    }

    // ---- retired field names (#1375) ----
    //
    // provider_key `secret` (now `api_key`) and `display_name` on
    // mcp_server, a2a_agent and passthrough_route (now `name`) are refused
    // by both the write contract and the read schema: a document carrying
    // only the old name is missing a required field.

    #[test]
    fn retired_field_names_are_refused_on_both_paths() {
        let route = |label: &str| {
            json!({
                label: "r",
                "path_prefix": "/passthrough/x",
                "target_url": "https://erp.internal",
                "provider_key_id": "11111111-1111-1111-1111-111111111111"
            })
        };
        type V = fn(&Value) -> Result<(), SchemaError>;
        let cases: [(&str, V, V, Value, Value); 4] = [
            (
                "provider_key",
                validate_provider_key,
                validate_provider_key_lenient,
                json!({"display_name": "x", "api_key": "sk-x"}),
                json!({"display_name": "x", "secret": "sk-x"}),
            ),
            (
                "mcp_server",
                validate_mcp_server,
                validate_mcp_server_lenient,
                json!({"name": "github", "url": "https://x/mcp"}),
                json!({"display_name": "github", "url": "https://x/mcp"}),
            ),
            (
                "a2a_agent",
                validate_a2a_agent,
                validate_a2a_agent_lenient,
                json!({"name": "invoice", "url": "https://x/a2a"}),
                json!({"display_name": "invoice", "url": "https://x/a2a"}),
            ),
            (
                "passthrough_route",
                validate_passthrough_route,
                validate_passthrough_route_lenient,
                route("name"),
                route("display_name"),
            ),
        ];
        for (kind, strict, lenient, canonical, retired) in cases {
            strict(&canonical).unwrap_or_else(|e| panic!("{kind} strict: {e}"));
            lenient(&canonical).unwrap_or_else(|e| panic!("{kind} lenient: {e}"));
            assert!(
                strict(&retired).is_err(),
                "{kind}: strict accepted {retired}"
            );
            assert!(
                lenient(&retired).is_err(),
                "{kind}: lenient accepted {retired}"
            );
        }
    }

    #[test]
    fn provider_key_api_key_keeps_its_length_floor() {
        assert!(validate_provider_key(&json!({"display_name": "x", "api_key": ""})).is_err());
    }

    #[test]
    fn an_mcp_server_name_may_not_carry_a_star_on_the_write_path() {
        // A name is pasted into the `<server>__*` glob patterns every
        // name-form MCP grant, deny and anonymous ceiling is written as,
        // so `gh*` would reach `ghost`'s tools as well as its own.
        for bad in ["gh*", "*", "a*b", "*gh"] {
            assert!(
                validate_mcp_server(&json!({"name": bad, "url": "https://x/mcp"})).is_err(),
                "{bad} must be refused on the write path"
            );
        }
        // The shapes the pattern already refused, and one it never
        // did — the tightening must not have moved either.
        for bad in ["gh__ub", "gh_"] {
            assert!(
                validate_mcp_server(&json!({"name": bad, "url": "https://x/mcp"})).is_err(),
                "{bad} must stay refused"
            );
        }
        validate_mcp_server(&json!({"name": "gh_ub", "url": "https://x/mcp"})).unwrap();
    }

    #[test]
    fn a_stored_mcp_server_name_with_a_star_still_loads() {
        // Pins the split, and the split is the whole point: the loader
        // SKIPS a row it cannot validate, so closing the read pattern
        // would delete an already-registered server rather than fix its
        // name — and with it every grant, limit and anonymous entry that
        // names it. Rejected by the write path, accepted by the loader,
        // and it really deserializes.
        let doc = json!({"name": "gh*", "url": "https://x/mcp"});
        assert!(validate_mcp_server(&doc).is_err());
        validate_mcp_server_lenient(&doc).unwrap();
        let parsed: crate::models::McpServer = serde_json::from_value(doc).unwrap();
        assert_eq!(parsed.name, "gh*");

        // The `__` and trailing-`_` shapes are refused on BOTH paths, as
        // before: those names cannot be split back into server + tool at
        // all, so serving the row is worse than skipping it.
        for bad in ["gh__ub", "gh_"] {
            let doc = json!({"name": bad, "url": "https://x/mcp"});
            assert!(validate_mcp_server(&doc).is_err(), "{bad}");
            assert!(validate_mcp_server_lenient(&doc).is_err(), "{bad}");
        }
    }

    #[test]
    fn schema_error_for_missing_name_does_not_echo_the_document() {
        // A missing required field fails at the document root, and an
        // unmasked root failure message can interpolate the entire failing
        // instance — which for these resources can carry a live upstream
        // credential. `validate` masks instance values, so a name-less
        // document's error must not echo its `secret`.
        let err = validate_mcp_server(&json!({
            "url": "https://x/mcp",
            "auth_type": "bearer",
            "secret": "tok-sensitive"
        }))
        .expect_err("name-less document must fail");
        assert!(
            !err.to_string().contains("tok-sensitive"),
            "validation error must not echo credential values; got: {err}"
        );
    }

    // ---- mcp_server schema tests (#666 timeout_ms guard) ----

    #[test]
    fn mcp_server_minimal_passes() {
        // `timeout_ms` is optional; omitting it must validate.
        let v = json!({
            "name": "github",
            "url": "https://api.example.com/mcp"
        });
        validate_mcp_server(&v).unwrap();
    }

    #[test]
    fn mcp_server_accepts_positive_timeout_ms() {
        let v = json!({
            "name": "github",
            "url": "https://api.example.com/mcp",
            "timeout_ms": 1
        });
        validate_mcp_server(&v).unwrap();
    }

    #[test]
    fn mcp_server_accepts_api_key_auth() {
        let v = json!({
            "name": "github",
            "url": "https://api.example.com/mcp",
            "auth_type": "api_key",
            "secret": "k-123"
        });
        validate_mcp_server(&v).unwrap();
    }

    #[test]
    fn mcp_server_accepts_oauth2_auth_with_client_fields() {
        let v = json!({
            "name": "github",
            "url": "https://api.example.com/mcp",
            "auth_type": "oauth2",
            "secret": "client-secret",
            "client_id": "cid",
            "token_url": "https://auth.example.com/oauth/token",
            "scopes": ["read", "write"]
        });
        validate_mcp_server(&v).unwrap();
    }

    #[test]
    fn mcp_server_token_endpoint_auth_method_is_optional_and_oauth2_only() {
        for validate in [
            validate_mcp_server as fn(&Value) -> Result<(), SchemaError>,
            validate_mcp_server_lenient,
        ] {
            let mut server = json!({
                "name": "example",
                "url": "https://example.com/mcp",
                "auth_type": "oauth2",
                "secret": "cs",
                "client_id": "cid",
                "token_url": "https://auth.example.com/token"
            });
            assert!(validate(&server).is_ok());
            for method in ["client_secret_basic", "client_secret_post"] {
                server["token_endpoint_auth_method"] = json!(method);
                assert!(validate(&server).is_ok(), "{method}");
            }
            for method in [json!("none"), json!(true), Value::Null] {
                server["token_endpoint_auth_method"] = method.clone();
                assert!(validate(&server).is_err(), "{method}");
            }

            server.as_object_mut().unwrap().shift_remove("auth_type");
            server["token_endpoint_auth_method"] = json!("client_secret_basic");
            assert!(validate(&server).is_err());
            server["auth_type"] = json!("oauth2_authorization_code");
            assert!(validate(&server).is_err());
        }
    }

    #[test]
    fn mcp_server_rejects_unknown_auth_type_and_bad_scopes_shape() {
        // The `auth_type` set is closed: near-misses like `oauth` must fail.
        let v = json!({
            "name": "x",
            "url": "https://x/mcp",
            "auth_type": "oauth"
        });
        assert!(validate_mcp_server(&v).is_err());

        // `scopes` is an array of strings, not a single space-joined string.
        let v = json!({
            "name": "x",
            "url": "https://x/mcp",
            "auth_type": "oauth2",
            "secret": "s",
            "client_id": "cid",
            "token_url": "https://auth/token",
            "scopes": "read write"
        });
        assert!(validate_mcp_server(&v).is_err());
    }

    #[test]
    fn mcp_server_schema_enforces_credential_coupling() {
        // This assertion is the inverse of what it used to be, deliberately.
        // The coupling (oauth2 ⇒ client_id + secret + token_url) used to be
        // left to write paths, on the reasoning that an incomplete row should
        // still load and degrade at runtime. That reasoning depended on a write
        // path existing to catch it; with resource writes removed from this
        // gateway, leaving the schema permissive means nothing checks the
        // coupling at all on the declarative and etcd paths.
        //
        // Rejecting at load is also the more diagnosable of the two failures: a
        // rejected row is named in `GET /status/config`'s `rejected` array,
        // whereas a loaded-but-degraded server silently serves no tools.
        let v = json!({
            "name": "x",
            "url": "https://x/mcp",
            "auth_type": "oauth2"
        });
        assert!(validate_mcp_server(&v).is_err());

        // The complete set still validates.
        let v = json!({
            "name": "x",
            "url": "https://x/mcp",
            "auth_type": "oauth2",
            "secret": "cs",
            "client_id": "cid",
            "token_url": "https://auth/token"
        });
        validate_mcp_server(&v).unwrap();
    }

    // ---- strict-write / lenient-read split (issue #871) ----

    #[test]
    fn write_rejection_names_the_unknown_field_behind_the_one_of() {
        // A typo in a resources file must say which field it was. The
        // guardrail and exporter documents are `oneOf`s, so `jsonschema`
        // reports only "not valid under any of the schemas" and the author
        // is left guessing.
        let err = validate_guardrail(&json!({
            "name": "p", "kind": "pii",
            "custom_patterns": [{"name": "n", "regex": "x", "replacment": "***"}]
        }))
        .expect_err("the write contract rejects the typo");
        assert!(
            err.message.contains("custom_patterns.0.replacment"),
            "unhelpful message: {}",
            err.message
        );

        let err = validate_observability_exporter(&json!({
            "name": "o", "kind": "otlp_http",
            "endpoint": "https://otel.example/v1/traces", "timout_ms": 5
        }))
        .expect_err("the write contract rejects the typo");
        assert!(
            err.message.contains("timout_ms"),
            "unhelpful message: {}",
            err.message
        );

        // A document that ALSO violates something else keeps the original
        // error: replacing it would leave `path` and `message` describing
        // different fields.
        let err = validate_guardrail(&json!({
            "name": "", "kind": "pii",
            "custom_patterns": [{"name": "n", "regex": "x", "replacment": "***"}]
        }))
        .expect_err("an empty name is still a violation");
        assert!(
            !err.message.contains("replacment"),
            "the other problem must win: {}",
            err.message
        );
    }

    #[test]
    fn lenient_set_carries_no_closure_at_any_depth() {
        // The mechanical guarantee behind "an additive optional field is
        // ignored, not fatal": there is nowhere left in the read set for a
        // closure to hide. A single `additionalProperties: false` surviving
        // in here — placed by a producer, or emitted by `schemars` from a
        // nested `#[serde(deny_unknown_fields)]` struct — is one whole
        // stored row lost the first time a newer control plane writes a
        // field under it.
        for resource in RESOURCES {
            let mut found = Vec::new();
            closure_paths(&resource_root_schema(resource, false), "", &mut found);
            assert!(
                found.is_empty(),
                "{resource} read schema still closes {found:?}"
            );
        }
    }

    fn closure_paths(node: &Value, path: &str, out: &mut Vec<String>) {
        match node {
            Value::Object(obj) => {
                if obj.get("additionalProperties") == Some(&Value::Bool(false)) {
                    out.push(path.to_string());
                }
                for (key, child) in obj {
                    closure_paths(child, &format!("{path}/{key}"), out);
                }
            }
            Value::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    closure_paths(item, &format!("{path}/{index}"), out);
                }
            }
            _ => {}
        }
    }

    /// Every nested object the read path used to close, one document each,
    /// carrying a field this build does not know. Before this pair of passes
    /// existed, every one of these was a skipped row on a data plane one
    /// release behind its control plane — a guardrail that stopped
    /// enforcing, an exporter that stopped exporting.
    #[test]
    fn formerly_closed_nested_objects_load_on_read_and_are_reported() {
        let bedrock = |credentials: Value, latency: Value| {
            json!({
                "name": "b", "kind": "bedrock",
                "guardrail_id": "gr-1", "guardrail_version": "1", "region": "us-east-1",
                "aws_credentials": credentials,
                "latency_mode": latency,
            })
        };
        let serial = json!({"kind": "serial"});
        let credentials = json!({"kind": "static", "access_key_id": "a", "secret_access_key": "b"});
        let cases: Vec<(&str, Value, &str)> = vec![
            (
                "guardrail",
                json!({
                    "name": "p", "kind": "pii",
                    "custom_patterns": [{"name": "n", "regex": "x", "future_knob": 1}]
                }),
                "custom_patterns.0.future_knob",
            ),
            (
                "guardrail",
                json!({
                    "name": "p", "kind": "pii",
                    "detectors": [{"type": "email", "future_knob": 1}]
                }),
                "detectors.0.future_knob",
            ),
            (
                "guardrail",
                json!({
                    "name": "p", "kind": "presidio",
                    "analyzer_url": "http://a", "anonymizer_url": "http://b",
                    "entities": [{"type": "EMAIL_ADDRESS", "future_knob": 1}]
                }),
                "entities.0.future_knob",
            ),
            (
                "guardrail",
                json!({
                    "name": "k", "kind": "keyword",
                    "patterns": [{"kind": "literal", "value": "x", "future_knob": 1}]
                }),
                "patterns.0.future_knob",
            ),
            (
                "guardrail",
                bedrock(
                    json!({
                        "kind": "static", "access_key_id": "a", "secret_access_key": "b",
                        "future_knob": 1
                    }),
                    serial.clone(),
                ),
                "aws_credentials.future_knob",
            ),
            (
                "guardrail",
                bedrock(
                    credentials.clone(),
                    json!({"kind": "serial", "future_knob": 1}),
                ),
                "latency_mode.future_knob",
            ),
            (
                "guardrail",
                bedrock(
                    credentials,
                    json!({"kind": "timed", "timeout_ms": 200, "future_knob": 1}),
                ),
                "latency_mode.future_knob",
            ),
            (
                // Not a nested object at all: the guardrail ROOT, where the
                // guard was `deny_unknown_fields` on the flattened kind
                // config rather than a schema closure. Same blast radius.
                "guardrail",
                json!({"name": "k", "kind": "keyword", "patterns": [], "future_knob": 1}),
                "future_knob",
            ),
            (
                "observability_exporter",
                json!({
                    "name": "o", "kind": "otlp_http",
                    "endpoint": "https://otel.example/v1/traces", "future_knob": 1
                }),
                "future_knob",
            ),
            (
                "observability_exporter",
                json!({
                    "name": "o", "kind": "aliyun_sls",
                    "endpoint": "ap-southeast-3.log.aliyuncs.com",
                    "project": "p", "logstore": "l", "credential_ref": "r",
                    "future_knob": 1
                }),
                "future_knob",
            ),
            (
                "observability_exporter",
                json!({
                    "name": "o", "kind": "object_store", "provider": "s3",
                    "bucket": "b", "prefix": "p", "credential_ref": "r",
                    "future_knob": 1
                }),
                "future_knob",
            ),
            (
                "observability_exporter",
                json!({
                    "name": "o", "kind": "datadog", "site": "datadoghq.com",
                    "credential_ref": "r", "service": "s", "future_knob": 1
                }),
                "future_knob",
            ),
            (
                "rate_limit_policy",
                json!({
                    "name": "r",
                    "conditions": [
                        {"logic": "and", "future_knob": 1, "children": [
                            {"dimension": "team", "operator": "==", "value": "t"}
                        ]}
                    ],
                    "limits": {"rpm": 5}
                }),
                "conditions.0.future_knob",
            ),
            (
                "model",
                json!({
                    "display_name": "s",
                    "semantic": {
                        "embedding_model": "e",
                        "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                        "default": "d",
                        "match": {"threshold": 0.5},
                        "on_embedding_failure": {"target": "t", "future_knob": 1}
                    }
                }),
                "semantic.on_embedding_failure.future_knob",
            ),
        ];

        for (resource, document, field) in cases {
            let strict = strict_validator(resource);
            let lenient = lenient_validator(resource);
            assert!(
                validate(strict, &document).is_err(),
                "{resource}/{field}: the write contract must keep rejecting the typo"
            );
            validate(lenient, &document).unwrap_or_else(|err| {
                panic!("{resource}/{field}: stored row must keep loading, got {err}")
            });
            assert_eq!(
                unknown_field_paths(resource, &document),
                vec![field.to_string()],
                "{resource}/{field}: tolerated is not the same as silent"
            );
        }
    }

    #[test]
    fn opening_the_read_set_does_not_disturb_one_of_selection() {
        // The reason opening was safe to begin with: every union among the
        // formerly-closed objects discriminates on a `kind` const, not on
        // the closure. The sharpest case is a document whose extra field is
        // exactly a SIBLING branch's field — under `oneOf`, a second
        // matching branch would fail the document just as hard as the
        // closure used to.
        let sibling_field = json!({
            "name": "b", "kind": "bedrock",
            "guardrail_id": "gr-1", "guardrail_version": "1", "region": "us-east-1",
            "aws_credentials": {"kind": "static", "access_key_id": "a", "secret_access_key": "b"},
            // `timeout_ms` belongs to the `timed` branch; `serial` no longer
            // rejects it, and must still be the only branch that matches.
            "latency_mode": {"kind": "serial", "timeout_ms": 200}
        });
        validate_guardrail_lenient(&sibling_field).expect("exactly one branch still matches");
        assert!(validate_guardrail(&sibling_field).is_err());
        let parsed: crate::models::Guardrail =
            serde_json::from_value(sibling_field.clone()).expect("row deserializes");
        match &parsed.config {
            crate::models::GuardrailKind::Bedrock(cfg) => assert!(
                matches!(cfg.latency_mode, crate::models::BedrockLatencyMode::Serial),
                "the `kind` const, not the closure, picks the branch"
            ),
            other => panic!("wrong kind: {}", other.kind_str()),
        }
        // A sibling branch declares `timeout_ms`, so the report stays quiet:
        // it is a malformed document, not a field from a newer build, and
        // the strict path above is what says so.
        assert!(unknown_field_paths("guardrail", &sibling_field).is_empty());

        // Same at the top level: a `keyword` guardrail carrying a `pii`
        // field still resolves to `keyword`, because every other branch
        // pins its own `kind`. Cross-kind leakage is a malformed document,
        // not a newer build's field, so the write path rejects it and the
        // report stays quiet about it (see `unknown_field_paths`).
        let cross_kind = json!({
            "name": "k", "kind": "keyword", "patterns": [],
            "detectors": [{"type": "email"}]
        });
        validate_guardrail_lenient(&cross_kind).expect("exactly one branch still matches");
        assert!(validate_guardrail(&cross_kind).is_err());
        let parsed: crate::models::Guardrail =
            serde_json::from_value(cross_kind.clone()).expect("row deserializes");
        assert_eq!(parsed.config.kind_str(), "keyword");
        assert!(unknown_field_paths("guardrail", &cross_kind).is_empty());
    }

    #[test]
    fn valid_documents_report_no_unknown_fields() {
        // The other half of the report's contract: a document this build
        // fully understands must stay GREEN. A field the schema cannot see
        // but serde consumes — a `#[schemars(skip)]` tombstone — would show
        // up here as a permanent YELLOW on every row, which is why the
        // resources `unknown_field_paths` covers must not carry one.
        let documents: Vec<(&str, Value)> = vec![
            (
                "guardrail",
                json!({
                    "name": "p", "kind": "pii", "enabled": true, "hook_point": "both",
                    "fail_open": false, "enforcement_mode": "monitor",
                    "direction": "input", "created_at": "2026-01-01T00:00:00Z",
                    "detectors": [{"type": "email", "action": "mask"}],
                    "custom_patterns": [
                        {"name": "n", "regex": "x(y)", "action": "mask", "replacement": "***"}
                    ],
                    "default_action": "mask"
                }),
            ),
            (
                "observability_exporter",
                json!({
                    "name": "o", "enabled": true, "kind": "otlp_http",
                    "endpoint": "https://otel.example/v1/traces",
                    "headers": {"x-team": "abc"}
                }),
            ),
            (
                "rate_limit_policy",
                json!({
                    "name": "r",
                    "conditions": [
                        {"logic": "and", "children": [
                            {"dimension": "team", "operator": "==", "value": "t"}
                        ]}
                    ],
                    "limits": {"rpm": 5}
                }),
            ),
            (
                "model",
                json!({
                    "display_name": "d", "provider": "openai", "model_name": "gpt-4o",
                    "provider_key_id": "11111111-1111-1111-1111-111111111111"
                }),
            ),
        ];
        for (resource, document) in documents {
            validate(strict_validator(resource), &document)
                .unwrap_or_else(|err| panic!("{resource} fixture must be valid: {err}"));
            assert!(
                unknown_field_paths(resource, &document).is_empty(),
                "{resource}: a fully known document must not report unknown fields"
            );
        }
    }

    fn strict_validator(resource: &str) -> &'static Validator {
        match resource {
            "guardrail" => &SCHEMAS.guardrail,
            "observability_exporter" => &SCHEMAS.observability_exporter,
            "rate_limit_policy" => &SCHEMAS.rate_limit_policy,
            "model" => &SCHEMAS.model,
            other => panic!("no strict validator wired for {other}"),
        }
    }

    fn lenient_validator(resource: &str) -> &'static Validator {
        match resource {
            "guardrail" => &LENIENT_SCHEMAS.guardrail,
            "observability_exporter" => &LENIENT_SCHEMAS.observability_exporter,
            "rate_limit_policy" => &LENIENT_SCHEMAS.rate_limit_policy,
            "model" => &LENIENT_SCHEMAS.model,
            other => panic!("no lenient validator wired for {other}"),
        }
    }

    #[test]
    fn lenient_set_tolerates_unknown_fields_strict_set_rejects() {
        let v = json!({
            "key_hash": "9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
            "allowed_models": ["a"],
            "future_field": true
        });
        assert!(validate_apikey(&v).is_err(), "write contract stays strict");
        validate_apikey_lenient(&v).expect("read contract tolerates unknown fields");
    }

    #[test]
    fn lenient_set_still_enforces_every_other_constraint() {
        // Missing required field.
        assert!(validate_apikey_lenient(&json!({"allowed_models": []})).is_err());
        // Unknown enum value.
        let v = json!({
            "display_name": "r",
            "routing": {"strategy": "quantum", "targets": [{"model": "a"}]}
        });
        assert!(validate_model_lenient(&v).is_err());
        // Range violation.
        let v = json!({
            "display_name": "", "provider": "openai",
            "model_name": "g", "provider_key_id": "pk"
        });
        assert!(validate_model_lenient(&v).is_err());
    }

    #[test]
    fn lenient_set_opens_the_producers_closures_and_reports_them_instead() {
        // These closures used to hold on the read path too, on the argument
        // that serde cannot report ignored fields inside tagged-enum
        // content and a silent tolerance is worse than a rejection. But a
        // rejection here is the whole row: an exporter that stops
        // exporting, a guardrail that stops enforcing, because a newer
        // control plane added one optional field. The read path opens them
        // and `unknown_field_paths` supplies the report serde cannot.
        let exporter = json!({
            "name": "o", "kind": "otlp_http",
            "endpoint": "https://otel.example/v1/traces",
            "smuggled_secret": "sk-x"
        });
        assert!(validate_observability_exporter(&exporter).is_err());
        validate_observability_exporter_lenient(&exporter)
            .expect("a stored exporter keeps exporting");
        assert_eq!(
            unknown_field_paths("observability_exporter", &exporter),
            vec!["smuggled_secret".to_string()]
        );

        // Same for the guardrail tagged sub-enums.
        let guardrail = json!({
            "name": "kw", "kind": "keyword",
            "patterns": [{"kind": "literal", "value": "x", "extra": 1}]
        });
        assert!(validate_guardrail(&guardrail).is_err());
        validate_guardrail_lenient(&guardrail).expect("a stored guardrail keeps enforcing");
        assert_eq!(
            unknown_field_paths("guardrail", &guardrail),
            vec!["patterns.0.extra".to_string()]
        );
    }

    #[test]
    fn on_embedding_failure_object_variant_writes_red_reads_reported() {
        // `OnEmbeddingFailure` is untagged with an object variant: serde
        // buffers untagged content and silently swallows unknown fields
        // inside it — invisible to serde_ignored too. The producer closes
        // the object branch so the typo is caught on write; on read the
        // row loads and `unknown_field_paths` names the field.
        let v = json!({
            "display_name": "prod-chat",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5},
                "on_embedding_failure": {"target": "t", "sneaky": 1}
            }
        });
        assert!(validate_model(&v).is_err());
        validate_model_lenient(&v).expect("a stored router keeps routing");
        assert_eq!(
            unknown_field_paths("model", &v),
            vec!["semantic.on_embedding_failure.sneaky".to_string()]
        );

        // The legitimate shapes keep validating on both paths.
        let ok = json!({
            "display_name": "prod-chat",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5},
                "on_embedding_failure": {"target": "t"}
            }
        });
        validate_model(&ok).unwrap();
        validate_model_lenient(&ok).unwrap();
    }

    #[test]
    fn mcp_server_rejects_zero_timeout_ms() {
        // A zero deadline times out every upstream op instantly and silently
        // drops the server from `tools/list`; reject it at the schema layer
        // (enforced on both the Admin write-path and the etcd loader).
        let v = json!({
            "name": "github",
            "url": "https://api.example.com/mcp",
            "timeout_ms": 0
        });
        assert!(validate_mcp_server(&v).is_err());
    }

    #[test]
    fn model_dead_knob_error_names_the_field_and_kind() {
        // The five-branch `oneOf` makes every branch fail, so the raw
        // jsonschema error is the root-level "not valid under any of the
        // schemas". The dead knob is the case the strict path exists to
        // catch, so it must be named.
        let group = json!({
            "display_name": "g",
            "routing": {"strategy": "failover", "targets": [{"model": "m"}]},
            "retries": 3,
            "cost": {"input_per_1k": 0.5, "output_per_1k": 1.5}
        });
        let msg = validate_model(&group).unwrap_err().message;
        assert!(msg.contains("`cost`"), "{msg}");
        assert!(msg.contains("`retries`"), "{msg}");
        assert!(msg.contains("not accepted on a model group"), "{msg}");
        assert!(
            !msg.contains("oneOf"),
            "generic message should be replaced: {msg}"
        );

        let ensemble = json!({
            "display_name": "e",
            "ensemble": {"panel": [{"model": "m"}], "judge": {"model": "m"}},
            "timeout": 1000
        });
        let msg = validate_model(&ensemble).unwrap_err().message;
        assert!(msg.contains("`timeout`"), "{msg}");
        assert!(msg.contains("not accepted on an ensemble"), "{msg}");

        let semantic = json!({
            "display_name": "s",
            "semantic": {
                "embedding_model": "e",
                "routes": [{"name": "a", "target": "m", "examples": ["x"]}],
                "default": "d",
                "match": {"threshold": 0.5},
                "on_embedding_failure": {"target": "t"}
            },
            "auto_prompt_caching": {"enabled": true}
        });
        let msg = validate_model(&semantic).unwrap_err().message;
        assert!(msg.contains("`auto_prompt_caching`"), "{msg}");
        assert!(msg.contains("not accepted on a semantic router"), "{msg}");

        let embedding = json!({
            "display_name": "embed",
            "provider": "openai",
            "model_name": "text-embedding-3-small",
            "provider_key_id": "pk",
            "embedding": {"dimensions": 1536},
            "effort_mapping": {"medium": "high"}
        });
        let msg = validate_model(&embedding).unwrap_err().message;
        assert!(msg.contains("`effort_mapping`"), "{msg}");
        assert!(msg.contains("not accepted on an embedding model"), "{msg}");
        assert!(!msg.contains("semantic router"), "{msg}");
    }

    #[test]
    fn model_non_dead_knob_failures_keep_the_generic_message() {
        // A failure that is NOT a dead knob must not be relabelled: the
        // enrichment is best-effort and only speaks for the case it can
        // prove. An unknown field on a direct model is rejected by
        // `additionalProperties: false`, and strip_kind_inapplicable has
        // nothing to say about it.
        let unknown = json!({
            "display_name": "d",
            "provider": "openai",
            "model_name": "gpt-4o-mini",
            "provider_key_id": "pk",
            "definitely_not_a_field": 1
        });
        let msg = validate_model(&unknown).unwrap_err().message;
        assert!(!msg.contains("not accepted on"), "{msg}");

        // A dead knob on a DIRECT model is not dead at all — it resolves
        // there — so a direct model carrying `retries` must still VALIDATE.
        let direct = json!({
            "display_name": "d",
            "provider": "openai",
            "model_name": "gpt-4o-mini",
            "provider_key_id": "pk",
            "retries": 3
        });
        validate_model(&direct).unwrap();
    }

    #[test]
    fn model_dead_knob_error_carries_no_instance_values() {
        // The masking contract: validation errors reach logs, the
        // rejection buffer and admin 400 bodies, and model documents can
        // carry credentials. Only field NAMES may be added.
        let group = json!({
            "display_name": "g",
            "routing": {"strategy": "failover", "targets": [{"model": "m"}]},
            "cost": {"input_per_1k": 12345.678, "output_per_1k": 99999.111}
        });
        let msg = validate_model(&group).unwrap_err().message;
        assert!(msg.contains("`cost`"), "{msg}");
        assert!(!msg.contains("12345"), "instance value leaked: {msg}");
        assert!(!msg.contains("99999"), "instance value leaked: {msg}");
    }

    #[test]
    fn model_dead_knob_with_an_independent_failure_keeps_the_original_error() {
        // A dead knob is only named when it is the WHOLE story. Here the
        // group also has an empty display_name (minLength 1) — which
        // `Model` deserialises fine, so the enrichment is reachable.
        // Replacing the message would report `retries` while `path` still
        // points at /display_name: two different fields in one error.
        let v = json!({
            "display_name": "",
            "routing": {"strategy": "failover", "targets": [{"model": "m"}]},
            "retries": 3
        });
        let err = validate_model(&v).unwrap_err();
        assert_eq!(err.path, "/display_name", "{err:?}");
        assert!(
            !err.message.contains("`retries`"),
            "the independent failure must win: {err:?}"
        );
        assert!(err.message.contains("shorter than 1 character"), "{err:?}");

        // With the independent violation fixed, the dead knob is the whole
        // story again and gets named.
        let v = json!({
            "display_name": "g",
            "routing": {"strategy": "failover", "targets": [{"model": "m"}]},
            "retries": 3
        });
        let err = validate_model(&v).unwrap_err();
        assert!(err.message.contains("`retries`"), "{err:?}");
    }

    #[test]
    fn the_custom_branch_requires_a_script_on_both_schemas() {
        // Deliberately NOT split, unlike the semantic fields. The rule the
        // split serves is "a row that loads behaves better than one that
        // vanishes", and it does not hold here: a scriptless `custom` row
        // screens nothing whether the loader skips it or the chain builder
        // refuses it. Relaxing the read path would therefore change no
        // enforcement. The loader rejects it into `/status/config`'s
        // `rejected[]`; whitespace-only or uncompilable scripts are reported
        // there as runtime build rejections instead.
        //
        // Asserted against BOTH sets, because reading one says a field is
        // required somewhere and can never say where it is NOT.
        //
        // This covers a MISSING key only. A whitespace-only or uncompilable
        // script passes both schemas — `minLength: 1` admits a single space,
        // while the builder refuses on `trim().is_empty()` — and is refused
        // when the chain is built, which `aisix validate` and a serving
        // gateway report.
        let scriptless = json!({"name": "g", "kind": "custom"});
        assert!(
            validate_guardrail(&scriptless).is_err(),
            "a scriptless row must not be savable"
        );
        assert!(
            validate_guardrail_lenient(&scriptless).is_err(),
            "and a stored one is rejected into the config status, not loaded",
        );

        let schema = guardrail_root_schema(true);
        let branch = schema["oneOf"]
            .as_array()
            .expect("the guardrail schema is a `oneOf` over the kinds")
            .iter()
            .find(|b| b["properties"]["kind"]["enum"][0] == "custom")
            .expect("the custom branch exists");
        let required: Vec<&str> = branch["required"]
            .as_array()
            .map(|l| l.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        assert!(required.contains(&"script"), "required = {required:?}");
        // …and the published contract must not advertise a value it
        // rejects. Without this the strip is guarded only by the schema
        // drift job, which pins code against artefact and would go green on
        // a regenerated artefact carrying the default back.
        // Pin a property that must be PRESENT first. `Value::Index` yields
        // `Null` for a missing key and `Null.get("default")` is `None`, so
        // the absence assertion below passes vacuously if the whole
        // `script` property is dropped — which would also silently ship a
        // strict branch with no `minLength`, making `""` savable.
        assert_eq!(branch["properties"]["script"]["minLength"], json!(1));

        // …and pin the BEHAVIOUR that keyword produces, not just its
        // presence. The builder's `trim().is_empty()` guard is reachable
        // only because a whitespace-only script clears `minLength: 1` while
        // an empty one does not — neither half was asserted anywhere.
        let blank = json!({"name": "g", "kind": "custom", "script": ""});
        assert!(
            validate_guardrail(&blank).is_err(),
            "an empty script is not savable"
        );
        assert!(
            validate_guardrail_lenient(&blank).is_err(),
            "nor loadable — so it never reaches the builder",
        );
        let whitespace = json!({"name": "g", "kind": "custom", "script": " "});
        validate_guardrail(&whitespace).expect("a whitespace-only script clears minLength");
        validate_guardrail_lenient(&whitespace)
            .expect("on both sets — which is what makes the builder's trim() guard reachable");
        assert!(
            branch["properties"]["script"].get("default").is_none(),
            "script still advertises a default: {}",
            branch["properties"]["script"]
        );
    }

    #[test]
    fn the_write_contract_advertises_no_threshold_default() {
        // The type-level default exists for the read path. Published on
        // the write contract it reads as a recommendation, and a
        // schema-driven form or code generator would pre-fill it —
        // handing the operator back the number this change exists to stop
        // them inheriting.
        let schema = guardrail_root_schema(true);
        let branch = schema["oneOf"]
            .as_array()
            .expect("the guardrail schema is a `oneOf` over the kinds")
            .iter()
            .find(|b| b["properties"]["kind"]["enum"][0] == "semantic")
            .expect("the semantic branch exists")
            .clone();
        for threshold in ["deny_threshold", "allow_threshold"] {
            assert!(
                branch["properties"][threshold].get("default").is_none(),
                "{threshold} still advertises a default: {}",
                branch["properties"][threshold]
            );
            // The bounds stay: a threshold outside [-1, 1] is still refused.
            assert_eq!(branch["properties"][threshold]["minimum"], -1.0);
            assert_eq!(branch["properties"][threshold]["maximum"], 1.0);
        }
    }

    /// Every guardrail kind describes itself, from one source, and no two
    /// kinds share a sentence.
    ///
    /// The generated Admin API reference has no other source for these
    /// descriptions. A kind left undescribed here once inherited its
    /// neighbour's text from a positional backfill list in the OpenAPI
    /// assembly, documenting one provider as an unrelated one (#1037), so the
    /// binding is pinned rather than merely the presence: comparing against
    /// [`guardrail_kind_description`] fails if a second source ever starts
    /// writing these, however plausible the sentence it writes.
    #[test]
    fn every_guardrail_kind_carries_its_own_description() {
        // Independent of the enum's declaration order, which is what a
        // positional list gets wrong.
        let expected_kinds = [
            "aliyun_ai_guardrail",
            "aliyun_text_moderation",
            "azure_content_safety",
            "azure_content_safety_text_moderation",
            "bedrock",
            "custom",
            "headroom",
            "keyword",
            "lakera",
            "openai_moderation",
            "pii",
            "presidio",
            "semantic",
        ];

        let schema = guardrail_root_schema(true);
        let branches = schema["oneOf"]
            .as_array()
            .expect("the guardrail schema is a `oneOf` over the kinds");

        let mut by_description: std::collections::BTreeMap<&str, &str> =
            std::collections::BTreeMap::new();
        let mut kinds = std::collections::BTreeSet::new();
        for branch in branches {
            let kind = branch["properties"]["kind"]["enum"][0]
                .as_str()
                .expect("each branch pins exactly one kind");
            let description = branch["properties"]["kind"]["description"]
                .as_str()
                .unwrap_or_else(|| {
                    panic!(
                        "guardrail kind `{kind}` has no description; \
                         add an arm to `guardrail_kind_description`"
                    )
                });
            assert!(
                !description.trim().is_empty(),
                "guardrail kind `{kind}` has a blank description"
            );
            assert_eq!(
                Some(description),
                guardrail_kind_description(kind),
                "guardrail kind `{kind}` is described by something other than \
                 `guardrail_kind_description`"
            );
            if let Some(other) = by_description.insert(description, kind) {
                panic!("`{kind}` and `{other}` share one description: {description}");
            }
            assert!(kinds.insert(kind), "guardrail kind `{kind}` appears twice");
        }

        assert_eq!(
            kinds.into_iter().collect::<Vec<_>>(),
            expected_kinds,
            "a guardrail kind was added to or removed from the write schema"
        );
    }
}
