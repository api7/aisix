//! OpenAPI-to-MCP tool generation for `type: openapi` MCP servers.
//!
//! Each `paths` operation becomes one tool: the tool name is the sanitized
//! `operationId` (fallback `<method>_<path>`), path/query parameters become
//! top-level schema properties, and a JSON request body becomes a single
//! `body` property. Local `$ref`s are resolved (bounded) so referenced
//! schemas keep their shape.
//!
//! This lives in the core crate, not beside the bridge that executes the
//! tools, so the resource loaders (file source, etcd, `aisix validate`) judge
//! a document with the very walk the runtime serves tools from.

use std::collections::HashSet;
use std::sync::Arc;

use serde_json::{json, Map, Value};

/// Tool names must survive every major LLM provider's `^[a-zA-Z0-9_-]+$`
/// name check; 128 is the most restrictive cap.
pub const TOOL_NAME_MAX_LEN: usize = 128;

/// HTTP methods that map to tools, in generation order.
const METHODS: [&str; 5] = ["get", "post", "put", "delete", "patch"];

/// `$ref` inlining bounds, per operation: a cyclic or pathologically nested
/// schema degrades to `{}` (schema "anything") instead of recursing forever
/// or exploding the inlined size.
const MAX_REF_DEPTH: usize = 16;
const MAX_REF_EXPANSIONS: usize = 256;

/// One OpenAPI operation, resolved into a callable tool.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedTool {
    pub name: String,
    pub description: String,
    /// Shared with every `tools/list` that serves it.
    pub input_schema: Arc<Map<String, Value>>,
    /// Lowercase HTTP method.
    pub method: String,
    /// The path template as written in the spec, e.g. `/items/{id}`.
    pub path: String,
    pub path_params: Vec<String>,
    pub query_params: Vec<String>,
    pub has_body: bool,
}

/// Map an `operationId` (or fallback) to a provider-safe tool name:
/// lowercase, any character outside `[a-zA-Z0-9_-]` replaced with `_`,
/// capped at [`TOOL_NAME_MAX_LEN`].
pub fn sanitize_tool_name(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .take(TOOL_NAME_MAX_LEN)
        .collect()
}

/// The load-time verdict on a `type: openapi` server's document: an error
/// when the gateway would serve no tools from it — no usable `paths`, or no
/// operation it can turn into a tool. Collisions are not an error: they
/// load, and every colliding operation stays callable under its suffix.
pub fn check_spec_yields_tools(spec: &Value) -> Result<(), String> {
    let generation = generate(spec)?;
    if !generation.tools.is_empty() {
        return Ok(());
    }
    let mut message =
        "openapi spec has no operations that can become tools (methods get/post/put/delete/patch)"
            .to_string();
    if !generation.skipped.is_empty() {
        message.push_str(&format!(
            "; skipped operations without an application/json request body: {}",
            generation.skipped.join(", ")
        ));
    }
    Err(message)
}

/// Outcome of walking a spec: the tools plus the anomalies a load or
/// `aisix validate` reports.
pub struct Generation {
    pub tools: Vec<GeneratedTool>,
    /// Base names that collided after sanitization (each listed once).
    /// Every colliding operation is still generated, under a `_2` / `_3` …
    /// suffix.
    pub duplicates: Vec<String>,
    /// `<METHOD> <path>` of operations skipped for an unsupported body.
    pub skipped: Vec<String>,
}

/// Generate the tool set from an OpenAPI 3.x document.
///
/// Anomalies inside a single operation (a request body without an
/// `application/json` variant, an unresolvable parameter ref) skip or degrade
/// that operation only; the error path is reserved for a document that has no
/// usable `paths` object at all.
pub fn generate(spec: &Value) -> Result<Generation, String> {
    let paths = spec
        .get("paths")
        .and_then(Value::as_object)
        .ok_or_else(|| "openapi spec has no `paths` object".to_string())?;

    let components = spec.get("components").cloned().unwrap_or(Value::Null);
    let mut used_names: HashSet<String> = HashSet::new();
    let mut tools = Vec::new();
    let mut duplicates: Vec<String> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();

    for (path, path_item) in paths {
        let Some(path_item) = path_item.as_object() else {
            continue;
        };
        for method in METHODS {
            let Some(operation) = path_item.get(method).and_then(Value::as_object) else {
                continue;
            };

            let mut resolver = RefResolver::new(spec);
            let params = merged_parameters(path_item, operation, &components, &mut resolver);

            // A request body we cannot express (no JSON variant) skips the
            // operation: a tool missing its body argument would mislead the
            // agent into calls that cannot succeed.
            let request_body = operation
                .get("requestBody")
                .map(|rb| resolver.resolve(rb, 0, false));
            let body_schema = match &request_body {
                Some(rb) => match json_body_schema(rb, &mut resolver) {
                    BodyOutcome::Schema(schema) => Some(schema),
                    BodyOutcome::None => None,
                    BodyOutcome::Unsupported => {
                        skipped.push(format!("{} {}", method.to_uppercase(), path));
                        continue;
                    }
                },
                None => None,
            };

            let raw_name = operation
                .get("operationId")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("{method}_{path}"));
            let base_name = sanitize_tool_name(&raw_name);

            // Disambiguate names that collide after sanitization so every
            // tool stays reachable (`foo/list` and `foo.list` both map to
            // `foo_list`).
            let mut name = base_name.clone();
            let mut n = 1;
            while !used_names.insert(name.clone()) {
                if n == 1 && !duplicates.contains(&base_name) {
                    duplicates.push(base_name.clone());
                }
                n += 1;
                let suffix = format!("_{n}");
                let keep = TOOL_NAME_MAX_LEN - suffix.len();
                name = base_name.chars().take(keep).collect::<String>() + &suffix;
            }

            let description = operation
                .get("summary")
                .or_else(|| operation.get("description"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("{} {}", method.to_uppercase(), path));

            let mut properties = Map::new();
            let mut required = Vec::new();
            let mut path_params = Vec::new();
            let mut query_params = Vec::new();

            for param in &params {
                let Some(param_name) = param.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let location = param.get("in").and_then(Value::as_str).unwrap_or("");
                match location {
                    "path" => path_params.push(param_name.to_string()),
                    "query" => query_params.push(param_name.to_string()),
                    // header/cookie parameters are not exposed to the agent:
                    // upstream headers are the gateway's to set, not the
                    // caller's.
                    _ => continue,
                }

                let mut schema = param
                    .get("schema")
                    .map(|s| present_schema(resolver.resolve(s, 0, true)))
                    .unwrap_or(Value::Null);
                if !schema.is_object() {
                    schema = json!({ "type": "string" });
                }
                if let Some(desc) = param.get("description").and_then(Value::as_str) {
                    schema
                        .as_object_mut()
                        .expect("schema coerced to object above")
                        .insert("description".to_string(), json!(desc));
                }
                properties.insert(param_name.to_string(), schema);

                if param.get("required").and_then(Value::as_bool) == Some(true) {
                    required.push(param_name.to_string());
                }
            }

            let has_body = if let Some(mut schema) = body_schema {
                // A present value that is not a schema at all gets the same
                // object hint as a missing one.
                if !schema.is_object() {
                    schema = json!({ "type": "object" });
                }
                if let Some(desc) = request_body
                    .as_ref()
                    .and_then(|rb| rb.get("description"))
                    .and_then(Value::as_str)
                {
                    schema
                        .as_object_mut()
                        .expect("schema coerced to object above")
                        .insert("description".to_string(), json!(desc));
                }
                properties.insert("body".to_string(), schema);
                if request_body
                    .as_ref()
                    .and_then(|rb| rb.get("required"))
                    .and_then(Value::as_bool)
                    == Some(true)
                {
                    required.push("body".to_string());
                }
                true
            } else {
                false
            };

            tools.push(GeneratedTool {
                name,
                description,
                input_schema: Arc::new(Map::from_iter([
                    ("type".to_string(), json!("object")),
                    ("properties".to_string(), Value::Object(properties)),
                    ("required".to_string(), json!(required)),
                ])),
                method: method.to_string(),
                path: path.clone(),
                path_params,
                query_params,
                has_body,
            });
        }
    }

    Ok(Generation {
        tools,
        duplicates,
        skipped,
    })
}

/// How an operation's `requestBody` maps onto the tool schema.
enum BodyOutcome {
    /// `application/json` variant found; its (resolved) schema.
    Schema(Value),
    /// The body object carries no `content` at all — treat as body-less.
    None,
    /// A body exists but has no JSON variant (multipart upload, form data…).
    Unsupported,
}

fn json_body_schema(request_body: &Value, resolver: &mut RefResolver<'_>) -> BodyOutcome {
    let Some(content) = request_body.get("content").and_then(Value::as_object) else {
        return BodyOutcome::None;
    };
    if content.is_empty() {
        return BodyOutcome::None;
    }
    // Accept `application/json` plus parameterized variants like
    // `application/json; charset=utf-8` or `application/problem+json`.
    let json_variant = content.iter().find(|(mime, _)| {
        let mime = mime.split(';').next().unwrap_or("").trim();
        mime.eq_ignore_ascii_case("application/json")
            || (mime.starts_with("application/") && mime.ends_with("+json"))
    });
    match json_variant {
        Some((_, media)) => {
            let schema = media
                .get("schema")
                .map(|s| present_schema(resolver.resolve(s, 0, true)))
                .unwrap_or_else(|| json!({ "type": "object" }));
            BodyOutcome::Schema(schema)
        }
        None => BodyOutcome::Unsupported,
    }
}

/// Merge path-level and operation-level parameters (operation wins on the
/// same `(name, in)` pair), resolving `#/components/parameters/*` refs and
/// dropping unresolvable entries.
fn merged_parameters(
    path_item: &Map<String, Value>,
    operation: &Map<String, Value>,
    components: &Value,
    resolver: &mut RefResolver<'_>,
) -> Vec<Value> {
    let resolve_list = |raw: Option<&Value>, resolver: &mut RefResolver<'_>| -> Vec<Value> {
        raw.and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .filter_map(|p| {
                        let resolved = resolve_parameter(p, components, resolver)?;
                        resolved.get("name")?.as_str()?;
                        Some(resolved)
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let path_level = resolve_list(path_item.get("parameters"), resolver);
    let op_level = resolve_list(operation.get("parameters"), resolver);

    let op_keys: HashSet<(String, String)> = op_level.iter().map(param_key).collect();
    let mut merged: Vec<Value> = path_level
        .into_iter()
        .filter(|p| !op_keys.contains(&param_key(p)))
        .collect();
    merged.extend(op_level);
    merged
}

fn param_key(param: &Value) -> (String, String) {
    (
        param
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        param
            .get("in")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
    )
}

/// Resolve one parameter entry, following a `#/components/parameters/<name>`
/// ref if present. Returns `None` for unresolvable refs so callers drop the
/// entry instead of keeping a nameless stub.
fn resolve_parameter(
    param: &Value,
    components: &Value,
    resolver: &mut RefResolver<'_>,
) -> Option<Value> {
    let Some(reference) = param.get("$ref").and_then(Value::as_str) else {
        return Some(param.clone());
    };
    let target_name = reference.strip_prefix("#/components/parameters/")?;
    let target = components.get("parameters")?.get(target_name)?;
    Some(resolver.resolve(target, 0, false))
}

/// A boolean schema as the equivalent object schema, so a description can
/// be attached: `true` accepts anything (`{}`), `false` nothing.
/// Anything else passes through unchanged.
fn present_schema(schema: Value) -> Value {
    match schema {
        Value::Bool(true) => json!({}),
        Value::Bool(false) => json!({ "not": {} }),
        other => other,
    }
}

/// Keywords that, written next to a Schema Object `$ref`, replace the
/// referenced schema's own instead of constraining alongside it: they
/// describe the instance rather than validate it. `x-*` extensions are
/// treated the same way.
const REF_SIBLING_ANNOTATIONS: [&str; 15] = [
    "$comment",
    "allowEmptyValue",
    "default",
    "deprecated",
    "description",
    "discriminator",
    "example",
    "examples",
    "externalDocs",
    "nullable",
    "readOnly",
    "summary",
    "title",
    "writeOnly",
    "xml",
];

fn is_ref_sibling_annotation(key: &str) -> bool {
    key.starts_with("x-") || REF_SIBLING_ANNOTATIONS.contains(&key)
}

/// Schema keywords whose value is instance data, not a schema: copied as
/// written, so a `$ref`-shaped example or enum member stays data.
const DATA_KEYWORDS: [&str; 5] = ["const", "default", "enum", "example", "examples"];

/// Schema keywords whose value maps names to schemas. Their keys are names,
/// so a property called `default` is still a schema.
const SCHEMA_MAP_KEYWORDS: [&str; 6] = [
    "$defs",
    "definitions",
    "dependencies",
    "dependentSchemas",
    "patternProperties",
    "properties",
];

/// Keywords that only see properties or items evaluated by subschemas
/// applied in place to the same instance, so they cannot sit in an `allOf`
/// entry beside the copied target.
const UNEVALUATED_KEYWORDS: [&str; 2] = ["unevaluatedItems", "unevaluatedProperties"];

/// What the walker is looking at: a Schema Object, a name-to-schema map
/// inside one, or anything else in the document.
#[derive(Clone, Copy, PartialEq)]
enum Position {
    Other,
    Schema,
    SchemaMap,
}

impl Position {
    fn of(schema: bool) -> Self {
        if schema {
            Self::Schema
        } else {
            Self::Other
        }
    }

    fn child(self, key: &str) -> Self {
        match self {
            Self::Schema if SCHEMA_MAP_KEYWORDS.contains(&key) => Self::SchemaMap,
            Self::Other if key != "schema" => Self::Other,
            _ => Self::Schema,
        }
    }
}

/// Whether the document's `openapi` field names 3.1 or later. Absent or
/// unparseable reads as 3.0.
fn is_openapi_31_or_later(root: &Value) -> bool {
    let Some(version) = root.get("openapi").and_then(Value::as_str) else {
        return false;
    };
    let number = |part: Option<&str>| {
        part.filter(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|p| p.parse::<u64>().ok())
    };
    let mut parts = version.split('.');
    let (Some(major), Some(minor)) = (number(parts.next()), number(parts.next())) else {
        return false;
    };
    (major, minor) >= (3, 1)
}

/// Bounded local-`$ref` inliner.
///
/// Replaces `{"$ref": "#/..."}` nodes with their (recursively resolved)
/// targets. External refs, missing targets, cycles past [`MAX_REF_DEPTH`],
/// and documents spending more than [`MAX_REF_EXPANSIONS`] lookups degrade
/// the node to `{}` — schema "anything" — rather than failing the operation.
///
/// Sibling keys next to a `$ref` depend on what the ref stands for. Outside
/// a Schema Object (a Parameter, a RequestBody…) they overlay the resolved
/// target. A Schema Object `$ref` — anything under a `schema` key, and
/// everything nested in or referenced from one — follows
/// [`Self::apply_schema_ref_siblings`]. Inside a Schema Object the values
/// of [`DATA_KEYWORDS`] are instance data and are copied as written.
struct RefResolver<'a> {
    root: &'a Value,
    openapi_31: bool,
    expansions: usize,
}

impl<'a> RefResolver<'a> {
    fn new(root: &'a Value) -> Self {
        Self {
            root,
            openapi_31: is_openapi_31_or_later(root),
            expansions: 0,
        }
    }

    fn resolve(&mut self, node: &Value, depth: usize, schema: bool) -> Value {
        self.resolve_at(node, depth, Position::of(schema))
    }

    fn resolve_at(&mut self, node: &Value, depth: usize, position: Position) -> Value {
        match node {
            Value::Object(map) => {
                if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
                    let schema = position != Position::Other;
                    let resolved = self.resolve_ref(reference, depth, schema);
                    if map.len() == 1 {
                        return resolved;
                    }
                    if schema {
                        return self.apply_schema_ref_siblings(resolved, map, depth);
                    }
                    let mut base = match resolved {
                        Value::Object(m) => m,
                        _ => Map::new(),
                    };
                    for (k, v) in map {
                        if k != "$ref" {
                            base.insert(k.clone(), self.resolve(v, depth, k == "schema"));
                        }
                    }
                    return Value::Object(base);
                }
                Value::Object(
                    map.iter()
                        .map(|(k, v)| (k.clone(), self.resolve_keyword(k, v, depth, position)))
                        .collect(),
                )
            }
            Value::Array(items) => {
                let position = match position {
                    Position::Other => Position::Other,
                    _ => Position::Schema,
                };
                Value::Array(
                    items
                        .iter()
                        .map(|v| self.resolve_at(v, depth, position))
                        .collect(),
                )
            }
            other => other.clone(),
        }
    }

    /// Resolve the value under `key` of an object at `position`.
    fn resolve_keyword(
        &mut self,
        key: &str,
        value: &Value,
        depth: usize,
        position: Position,
    ) -> Value {
        if position == Position::Schema && DATA_KEYWORDS.contains(&key) {
            return value.clone();
        }
        self.resolve_at(value, depth, position.child(key))
    }

    /// Apply the siblings of a Schema Object `$ref` to its resolved target.
    ///
    /// Annotation siblings ([`is_ref_sibling_annotation`]) replace the
    /// target's keyword of the same name in both versions. Every other
    /// sibling is dropped under OpenAPI 3.0, where `$ref` replaces its
    /// object; under 3.1 they apply alongside the target, so they are
    /// gathered into one schema appended as the last `allOf` entry rather
    /// than overwriting the target's own constraints.
    ///
    /// `unevaluatedProperties` / `unevaluatedItems` cannot see the target
    /// from an `allOf` entry, so they go on the copy's top level instead.
    /// A target that declares either keyword itself must not see the
    /// siblings' evaluations, so when it has any assertion sibling the node
    /// becomes the plain equivalent of the `$ref`: the target as the first
    /// `allOf` entry (followed by a sibling `allOf`'s entries), every other
    /// sibling beside it.
    fn apply_schema_ref_siblings(
        &mut self,
        resolved: Value,
        node: &Map<String, Value>,
        depth: usize,
    ) -> Value {
        let mut annotations = Map::new();
        let mut assertions = Map::new();
        for (k, v) in node {
            if k == "$ref" {
                continue;
            }
            // A dropped sibling is still resolved so the expansion budget
            // is spent in the same order whichever version applies.
            let resolved_sibling = self.resolve_keyword(k, v, depth, Position::Schema);
            if is_ref_sibling_annotation(k) {
                annotations.insert(k.clone(), resolved_sibling);
            } else if self.openapi_31 {
                assertions.insert(k.clone(), resolved_sibling);
            }
        }
        if annotations.is_empty() && assertions.is_empty() {
            return resolved;
        }
        let mut base = match present_schema(resolved.clone()) {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        if !assertions.is_empty() && UNEVALUATED_KEYWORDS.iter().any(|k| base.contains_key(*k)) {
            let mut all_of = vec![resolved];
            if let Some(Value::Array(sibling)) = assertions.remove("allOf") {
                all_of.extend(sibling);
            }
            let mut wrapper = annotations;
            wrapper.extend(assertions);
            wrapper.insert("allOf".to_string(), Value::Array(all_of));
            return Value::Object(wrapper);
        }
        let mut unevaluated = Map::new();
        for key in UNEVALUATED_KEYWORDS {
            if let Some(value) = assertions.remove(key) {
                unevaluated.insert(key.to_string(), value);
            }
        }
        base.extend(annotations);
        base.extend(unevaluated);
        if !assertions.is_empty() {
            let conjunct = Value::Object(assertions);
            match base.get_mut("allOf") {
                Some(Value::Array(all_of)) => all_of.push(conjunct),
                _ => {
                    base.insert("allOf".to_string(), Value::Array(vec![conjunct]));
                }
            }
        }
        Value::Object(base)
    }

    fn resolve_ref(&mut self, reference: &str, depth: usize, schema: bool) -> Value {
        if depth >= MAX_REF_DEPTH || self.expansions >= MAX_REF_EXPANSIONS {
            return json!({});
        }
        let Some(pointer) = reference.strip_prefix('#') else {
            // External refs are not fetched at runtime by design.
            return json!({});
        };
        self.expansions += 1;
        match self.root.pointer(pointer) {
            Some(target) => self.resolve(target, depth + 1, schema),
            None => json!({}),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_operation_ids_into_provider_safe_names() {
        // GitHub-style tag-namespaced ids gain `_` for `/`; uppercase folds.
        assert_eq!(
            sanitize_tool_name("actions/Download-Job.Logs"),
            "actions_download-job_logs"
        );
        let long = "x".repeat(200);
        assert_eq!(sanitize_tool_name(&long).len(), TOOL_NAME_MAX_LEN);
    }

    #[test]
    fn a_spec_is_refused_only_when_it_yields_no_tool() {
        // No paths at all.
        assert!(check_spec_yields_tools(&json!({ "openapi": "3.0.0" })).is_err());

        // Paths but nothing generatable — the skipped multipart op is named.
        let only_multipart = json!({
            "paths": { "/upload": { "post": {
                "operationId": "up",
                "requestBody": { "content": { "multipart/form-data": {} } }
            } } }
        });
        let err = check_spec_yields_tools(&only_multipart).unwrap_err();
        assert!(err.contains("no operations"), "{err}");
        assert!(err.contains("POST /upload"), "{err}");

        // A collision is reported, not refused: both operations are served.
        let dup = json!({
            "paths": {
                "/a": { "get": { "operationId": "foo/list" } },
                "/b": { "get": { "operationId": "foo.list" } }
            }
        });
        check_spec_yields_tools(&dup).unwrap();
        let generation = generate(&dup).unwrap();
        assert_eq!(generation.duplicates, vec!["foo_list"]);
        let names: Vec<_> = generation.tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["foo_list", "foo_list_2"]);

        check_spec_yields_tools(&json!({
            "paths": { "/items": { "get": { "operationId": "listItems" } } }
        }))
        .unwrap();
    }
}
