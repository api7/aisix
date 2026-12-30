//! OpenAPI-to-MCP tool generation for `type: openapi` MCP servers.
//!
//! Each `paths` operation becomes one tool: the tool name is the sanitized
//! `operationId` (fallback `<method>_<path>`), path/query parameters become
//! top-level schema properties (renamed where model providers refuse the
//! name), and a JSON request body becomes a single
//! `body` property. Local `$ref`s are resolved (bounded) so referenced
//! schemas keep their shape.
//!
//! This lives in the core crate, not beside the bridge that executes the
//! tools, so the resource loaders (file source, etcd, `aisix validate`) judge
//! a document with the very walk the runtime serves tools from.

use std::borrow::Cow;
use std::collections::HashSet;
use std::rc::Rc;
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
    pub path_params: Vec<ToolParam>,
    pub query_params: Vec<ToolParam>,
    /// The media type to send the `body` argument as, for an operation that
    /// takes one.
    pub body_type: Option<String>,
}

/// One path or query parameter of a [`GeneratedTool`].
#[derive(Debug, Clone, PartialEq)]
pub struct ToolParam {
    /// The name the API knows it by.
    pub name: String,
    /// The tool argument that carries it: `name`, unless another argument of
    /// the operation has that name or model providers refuse it
    /// ([`is_argument_name`]).
    pub argument: String,
    /// Whether a call may use `name` as well, which it may when only the
    /// characters or the length of `name` kept it from being the argument.
    pub by_name: bool,
    pub style: ParamStyle,
}

impl ToolParam {
    pub fn value<'a>(&self, args: &'a Map<String, Value>) -> Option<&'a Value> {
        args.get(&self.argument)
            .or_else(|| args.get(&self.name).filter(|_| self.by_name))
    }
}

/// Model providers refuse a request that lists a tool with a top-level
/// property not matching `^[a-zA-Z0-9_.-]{1,64}$`.
const ARGUMENT_NAME_MAX_LEN: usize = 64;

fn is_argument_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')
}

fn is_argument_name(name: &str) -> bool {
    (1..=ARGUMENT_NAME_MAX_LEN).contains(&name.len()) && name.chars().all(is_argument_char)
}

/// `raw` as a legal argument name none of `taken` has.
fn legal_argument(raw: &str, taken: &HashSet<String>) -> String {
    let mut base: String = raw
        .chars()
        .map(|c| if is_argument_char(c) { c } else { '_' })
        .take(ARGUMENT_NAME_MAX_LEN)
        .collect();
    if base.is_empty() {
        base.push('_');
    }
    let mut name = base.clone();
    let mut n = 1;
    while taken.contains(&name) {
        n += 1;
        let suffix = format!("_{n}");
        base.truncate(ARGUMENT_NAME_MAX_LEN - suffix.len());
        name = format!("{base}{suffix}");
    }
    name
}

/// How the document says a query parameter's array or object is written.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParamStyle {
    /// It does not say. An array repeats the name, an object is sent as JSON.
    Unstated,
    /// `name=a&name=b`; an object is its own `property=value` pairs.
    Exploded,
    /// One value, joined with this character.
    Joined(char),
    /// `name[property]=value`.
    DeepObject,
}

impl ParamStyle {
    fn of(param: &Value) -> Self {
        let style = param.get("style").and_then(Value::as_str);
        let explode = param.get("explode").and_then(Value::as_bool);
        let separator = match style {
            Some("deepObject") => return Self::DeepObject,
            Some("spaceDelimited") => ' ',
            Some("pipeDelimited") => '|',
            None if explode.is_none() => return Self::Unstated,
            _ => ',',
        };
        // `form`, the default style, is the one that explodes by default.
        if explode.unwrap_or(separator == ',') {
            Self::Exploded
        } else {
            Self::Joined(separator)
        }
    }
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

    let mut used_names: HashSet<String> = HashSet::new();
    let mut tools = Vec::new();
    let mut duplicates: Vec<String> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();

    let mut own = Vec::new();
    let mut referenced = Vec::new();
    for (path, path_item) in paths {
        let Some(inline) = path_item.as_object() else {
            continue;
        };
        let target = inline
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| lookup_ref(spec, reference))
            .and_then(Value::as_object)
            .map(|target| {
                let mut item = target.clone();
                item.extend(inline.clone());
                item
            });
        let item = Rc::new(target.map_or(Cow::Borrowed(inline), Cow::Owned));
        for method in METHODS {
            if item.get(method).is_some_and(Value::is_object) {
                let operations = if inline.contains_key(method) {
                    &mut own
                } else {
                    &mut referenced
                };
                operations.push((path, method, item.clone()));
            }
        }
    }

    // Names are handed out in this order, and grants hold a tool by its name:
    // an operation behind a `$ref` never takes one from an operation written
    // in place.
    for operations in [own, referenced] {
        for (path, method, path_item) in operations {
            let path_item: &Map<String, Value> = &path_item;
            let Some(operation) = path_item.get(method).and_then(Value::as_object) else {
                continue;
            };

            let mut resolver = RefResolver::new(spec);
            let params = merged_parameters(path_item, operation, &mut resolver);

            // A request body we cannot express (no JSON variant) skips the
            // operation: a tool missing its body argument would mislead the
            // agent into calls that cannot succeed.
            let request_body = operation
                .get("requestBody")
                .map(|rb| resolver.resolve(rb, 0, false));
            let body = match &request_body {
                Some(rb) => match json_body_schema(rb, &mut resolver) {
                    BodyOutcome::Schema(media_type, schema) => Some((media_type, schema)),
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

            // One argument per parameter: OpenAPI tells a path and a query
            // parameter of the same name apart by place, and `body` is taken
            // by a request body.
            let named: Vec<(String, String)> = params.iter().map(param_key).collect();
            let taken = |argument: &str| {
                (argument == "body" && body.is_some())
                    || named.iter().any(|(name, _)| name == argument)
            };
            let argument_for = |name: &str, location: &str| {
                let clashes = (name == "body" && body.is_some())
                    || (location == "query"
                        && named.iter().any(|(n, at)| n == name && at == "path"));
                if !clashes {
                    return name.to_string();
                }
                let mut argument = format!("{location}_{name}");
                while taken(&argument) {
                    argument.push('_');
                }
                argument
            };

            // Every legal name is settled before an illegal one is replaced,
            // so a replacement never takes one.
            let mut used: HashSet<String> = named
                .iter()
                .map(|(name, location)| argument_for(name, location))
                .filter(|argument| is_argument_name(argument))
                .chain(body.is_some().then(|| "body".to_string()))
                .collect();

            for (param, (param_name, location)) in params.iter().zip(&named) {
                let wanted = argument_for(param_name, location);
                let mut by_name = false;
                let argument = if is_argument_name(&wanted) {
                    wanted
                } else {
                    by_name = wanted == *param_name;
                    let argument = legal_argument(&wanted, &used);
                    used.insert(argument.clone());
                    argument
                };
                let entry = ToolParam {
                    name: param_name.clone(),
                    argument: argument.clone(),
                    by_name,
                    style: ParamStyle::of(param),
                };
                match location.as_str() {
                    "path" => path_params.push(entry),
                    "query" => query_params.push(entry),
                    // header/cookie parameters are not exposed to the agent:
                    // upstream headers are the gateway's to set, not the
                    // caller's.
                    _ => continue,
                }

                let mut schema = param
                    .get("schema")
                    .map(|s| resolver.input_schema(s, false))
                    .unwrap_or(Value::Null);
                if !schema.is_object() {
                    schema = json!({ "type": "string" });
                }
                let description = param.get("description").and_then(Value::as_str);
                let described = match description {
                    Some(text) if by_name => Some(format!("{text} (API parameter `{param_name}`)")),
                    None if by_name => Some(format!("API parameter `{param_name}`")),
                    text => text.map(str::to_string),
                };
                if let Some(desc) = described {
                    schema
                        .as_object_mut()
                        .expect("schema coerced to object above")
                        .insert("description".to_string(), json!(desc));
                }
                if param.get("required").and_then(Value::as_bool) == Some(true) {
                    required.push(argument.clone());
                }
                properties.insert(argument, schema);
            }

            let body_type = body.map(|(media_type, mut schema)| {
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
                media_type
            });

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
                body_type,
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
    /// A JSON variant found: the media type to send and its (resolved) schema.
    Schema(String, Value),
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
    // `application/json; charset=utf-8` or `application/problem+json`. A JSON
    // Patch comes last: documents give it the schema of the object it changes,
    // and it is sent as a list of operations.
    let json_variant = content
        .iter()
        .filter_map(|(mime, media)| {
            let mime = mime.split(';').next().unwrap_or("").trim();
            let rank = match mime.to_ascii_lowercase().as_str() {
                "application/json" => 0,
                "application/json-patch+json" => 2,
                m if m.starts_with("application/") && m.ends_with("+json") => 1,
                _ => return None,
            };
            Some((rank, mime, media))
        })
        .min_by_key(|(rank, ..)| *rank);
    match json_variant {
        Some((rank, mime, media)) => {
            let schema = media
                .get("schema")
                .map(|s| resolver.input_schema(s, true))
                .unwrap_or_else(|| json!({ "type": "object" }));
            // A range (`application/*+json`) names no type to send.
            let mime = if rank == 0 || mime.contains('*') {
                "application/json"
            } else {
                mime
            };
            BodyOutcome::Schema(mime.to_string(), schema)
        }
        None => BodyOutcome::Unsupported,
    }
}

/// Merge path-level and operation-level parameters (operation wins on the
/// same `(name, in)` pair), resolving refs and dropping unresolvable entries.
fn merged_parameters(
    path_item: &Map<String, Value>,
    operation: &Map<String, Value>,
    resolver: &mut RefResolver<'_>,
) -> Vec<Value> {
    let resolve_list = |raw: Option<&Value>, resolver: &mut RefResolver<'_>| -> Vec<Value> {
        raw.and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .filter_map(|p| {
                        let resolved = resolve_parameter(p, resolver)?;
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

/// Resolve one parameter entry, following a local ref if present: usually
/// `#/components/parameters/<name>`, but bundlers also point at the place a
/// shared parameter is first used. Returns `None` for unresolvable refs so
/// callers drop the entry instead of keeping a nameless stub.
fn resolve_parameter(param: &Value, resolver: &mut RefResolver<'_>) -> Option<Value> {
    let Some(reference) = param.get("$ref").and_then(Value::as_str) else {
        return Some(param.clone());
    };
    let mut target = resolver.resolve(lookup_ref(resolver.root, reference)?, 0, false);
    if let (Some(target), Some(description)) = (target.as_object_mut(), param.get("description")) {
        target.insert("description".to_string(), description.clone());
    }
    Some(target)
}

/// The node a local `$ref` points at: a JSON Pointer in a URI fragment, which
/// may be percent-encoded.
fn lookup_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let pointer = reference.strip_prefix('#')?;
    root.pointer(pointer).or_else(|| {
        let decoded = percent_encoding::percent_decode_str(pointer)
            .decode_utf8()
            .ok()?;
        root.pointer(&decoded)
    })
}

/// Rewrite, in a resolved OpenAPI 3.0 schema, what a tool's input schema (JSON
/// Schema 2020-12) spells differently: `exclusiveMinimum` and
/// `exclusiveMaximum` are numbers there, not flags on the inclusive bound. In a
/// request body, `required` also stops naming read-only properties, which 3.0
/// requires in responses alone.
fn convert_30_schema(schema: &mut Value, body: bool) {
    let map = match schema {
        Value::Object(map) => map,
        Value::Array(items) => {
            return items.iter_mut().for_each(|s| convert_30_schema(s, body));
        }
        _ => return,
    };
    for (bound, exclusive) in [
        ("minimum", "exclusiveMinimum"),
        ("maximum", "exclusiveMaximum"),
    ] {
        let Some(flag) = map.get(exclusive).and_then(Value::as_bool) else {
            continue;
        };
        map.shift_remove(exclusive);
        if flag {
            if let Some(value) = map.shift_remove(bound) {
                map.insert(exclusive.to_string(), value);
            }
        }
    }
    if body {
        let mut read_only = HashSet::new();
        read_only_properties(map, &mut read_only);
        if !read_only.is_empty() {
            drop_required(map, &read_only);
        }
    }
    for (key, value) in map.iter_mut() {
        if DATA_KEYWORDS.contains(&key.as_str()) {
            continue;
        }
        match value {
            Value::Object(named) if SCHEMA_MAP_KEYWORDS.contains(&key.as_str()) => {
                named.values_mut().for_each(|s| convert_30_schema(s, body));
            }
            _ => convert_30_schema(value, body),
        }
    }
}

/// The read-only properties of an object schema, whichever `allOf` branch
/// declares them.
fn read_only_properties(schema: &Map<String, Value>, names: &mut HashSet<String>) {
    let properties = schema.get("properties").and_then(Value::as_object);
    names.extend(
        properties
            .into_iter()
            .flatten()
            .filter(|(_, property)| property.get("readOnly") == Some(&Value::Bool(true)))
            .map(|(name, _)| name.clone()),
    );
    for branch in all_of(schema) {
        read_only_properties(branch, names);
    }
}

fn all_of(schema: &Map<String, Value>) -> impl Iterator<Item = &Map<String, Value>> {
    schema
        .get("allOf")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
}

fn drop_required(schema: &mut Map<String, Value>, names: &HashSet<String>) {
    if let Some(Value::Array(required)) = schema.get_mut("required") {
        required.retain(|name| !name.as_str().is_some_and(|name| names.contains(name)));
        if required.is_empty() {
            schema.shift_remove("required");
        }
    }
    if let Some(Value::Array(branches)) = schema.get_mut("allOf") {
        for branch in branches.iter_mut().filter_map(Value::as_object_mut) {
            drop_required(branch, names);
        }
    }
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

    /// A parameter's or request body's `schema`, as a tool's input schema
    /// states it.
    fn input_schema(&mut self, schema: &Value, body: bool) -> Value {
        let mut schema = present_schema(self.resolve(schema, 0, true));
        if !self.openapi_31 {
            convert_30_schema(&mut schema, body);
        }
        schema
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
            if let Some(Value::Array(sibling)) = assertions.shift_remove("allOf") {
                all_of.extend(sibling);
            }
            let mut wrapper = annotations;
            wrapper.extend(assertions);
            wrapper.insert("allOf".to_string(), Value::Array(all_of));
            return Value::Object(wrapper);
        }
        let mut unevaluated = Map::new();
        for key in UNEVALUATED_KEYWORDS {
            if let Some(value) = assertions.shift_remove(key) {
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
        if !reference.starts_with('#') {
            // External refs are not fetched at runtime by design.
            return json!({});
        }
        self.expansions += 1;
        match lookup_ref(self.root, reference) {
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
    fn an_operation_behind_a_reference_takes_no_name_from_one_written_in_place() {
        let generation = generate(&json!({
            "paths": {
                "/a": { "$ref": "#/components/pathItems/shared" },
                "/b": { "get": { "operationId": "list" } },
            },
            "components": { "pathItems": {
                "shared": { "get": { "operationId": "list" } }
            } }
        }))
        .unwrap();
        let tools: Vec<_> = generation
            .tools
            .iter()
            .map(|t| (t.name.as_str(), t.path.as_str()))
            .collect();
        assert_eq!(tools, [("list", "/b"), ("list_2", "/a")]);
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
