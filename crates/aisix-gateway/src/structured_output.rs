//! Structured outputs: the parts every provider bridge translating an
//! OpenAI `response_format` needs to agree on.
//!
//! The schema goes onto each upstream's native schema control
//! (Anthropic's `output_config.format`, Bedrock Converse's
//! `outputConfig.textFormat`, Gemini's `responseJsonSchema`).
//!
//! [`seal_object_schemas`] and [`close_object_schemas`] are the two
//! schema normalisations these paths need; they differ only in whether
//! every declared property is forced into `required`.

/// Pull the JSON schema out of an OpenAI `response_format`, verbatim.
///
/// Returns `None` for anything that is not a `json_schema` carrying a
/// non-null schema — `{"type":"json_object"}` and `{"type":"text"}`
/// included, neither of which names a schema to translate.
pub fn json_schema_from_response_format(
    response_format: &serde_json::Value,
) -> Option<serde_json::Value> {
    if response_format.get("type").and_then(|t| t.as_str())? != "json_schema" {
        return None;
    }
    response_format
        .get("json_schema")?
        .get("schema")
        .filter(|s| !s.is_null())
        .cloned()
}

/// Recursively set `additionalProperties: false` on every object schema,
/// leaving `required` exactly as the caller wrote it.
///
/// This is what Anthropic and Bedrock require: both reject an object
/// that does not close, and both list `required` as an ordinary,
/// optional JSON Schema keyword — a property left out of it stays
/// optional and simply sorts after the required ones in the output.
/// Forcing every property into `required` would silently promote a
/// caller's optional field to mandatory, which changes what the model
/// is allowed to answer.
pub fn seal_object_schemas(schema: &mut serde_json::Value) {
    walk_object_schemas(schema, false);
}

/// Recursively add `additionalProperties: false` to every object schema that
/// says nothing about `additionalProperties`, changing nothing else: for an
/// upstream that requires a closed object and whose schema subset is not
/// known, so what the caller wrote goes out as written.
pub fn close_unstated_object_schemas(schema: &mut serde_json::Value) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    let composed =
        !obj.contains_key("properties") && COMPOSED.iter().any(|key| obj.contains_key(*key));
    if is_object_schema(obj) && !composed {
        obj.entry("additionalProperties")
            .or_insert(serde_json::Value::Bool(false));
    }
    for_each_subschema(obj, &mut close_unstated_object_schemas);
}

/// The request's OpenAI `response_format`, refused unless it is an object.
pub fn response_format(
    req: &crate::ChatFormat,
) -> Result<Option<&serde_json::Value>, crate::BridgeError> {
    match req.extra.get("response_format") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(format @ serde_json::Value::Object(_)) => Ok(Some(format)),
        Some(_) => Err(crate::BridgeError::InvalidRequest(
            "response_format must be an object".into(),
        )),
    }
}

/// Recursively make every object schema satisfy OpenAI **strict** mode:
/// `additionalProperties: false`, and every declared property listed in
/// `required`. Strict mode defines optionality through a nullable type
/// rather than through `required`, so the promotion is part of the
/// contract there — unlike [`seal_object_schemas`].
pub fn close_object_schemas(schema: &mut serde_json::Value) {
    walk_object_schemas(schema, true);
}

/// Every member of a schema object that itself holds a schema, or a
/// collection of them.
///
/// Both walkers in this module run off this one list. They used to carry
/// their own, which is how they came to disagree and how each came to
/// miss the applicator keywords entirely: a `maximum` under an
/// `if`/`then` branch stayed on the wire, and the object a
/// `Dict[str, Model]` field compiles to — `additionalProperties` in its
/// schema form — was never sealed.
///
/// Three member shapes are handled: a map whose *values* are schemas
/// (`properties`, `$defs`, `patternProperties`, `dependentSchemas`), a
/// list of schemas (`anyOf`, `prefixItems`), and a single schema
/// (`items`, `not`, `contains`, …) — with `items` also taking the
/// draft-07 tuple form, so both shapes are tried for every one of those.
/// A map's keys are never schemas and never keywords: they are names the
/// caller chose.
fn for_each_subschema(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    visit: &mut impl FnMut(&mut serde_json::Value),
) {
    const SCHEMA_MAPS: &[&str] = &[
        "properties",
        "patternProperties",
        "dependentSchemas",
        "$defs",
        "definitions",
    ];
    const SCHEMA_LISTS: &[&str] = &["anyOf", "oneOf", "allOf", "prefixItems"];
    const SCHEMA_VALUES: &[&str] = &[
        "items",
        "not",
        "if",
        "then",
        "else",
        "contains",
        "propertyNames",
        "additionalProperties",
        "unevaluatedProperties",
        "unevaluatedItems",
    ];

    for key in SCHEMA_MAPS {
        if let Some(entries) = obj.get_mut(*key).and_then(|m| m.as_object_mut()) {
            for entry in entries.values_mut() {
                visit(entry);
            }
        }
    }
    for key in SCHEMA_LISTS {
        if let Some(entries) = obj.get_mut(*key).and_then(|l| l.as_array_mut()) {
            for entry in entries {
                visit(entry);
            }
        }
    }
    for key in SCHEMA_VALUES {
        match obj.get_mut(*key) {
            // The tuple form of `items`.
            Some(serde_json::Value::Array(entries)) => {
                for entry in entries {
                    visit(entry);
                }
            }
            // `additionalProperties: false` and friends are booleans,
            // not schemas.
            Some(value) if value.is_object() => visit(value),
            _ => {}
        }
    }
}

/// Whether a schema node describes an object and therefore has to be
/// sealed. `type` is not always the bare string `"object"`: the
/// canonical strict-mode spelling of an optional nested object is the
/// union `["object", "null"]`, and a node carrying `properties` with no
/// `type` at all is still an object schema. Missing either leaves that
/// node — and everything under it, since the walk would not recurse —
/// open, which the providers that require sealing reject outright.
fn is_object_schema(obj: &serde_json::Map<String, serde_json::Value>) -> bool {
    match obj.get("type") {
        Some(serde_json::Value::String(ty)) => ty == "object",
        Some(serde_json::Value::Array(types)) => types.iter().any(|t| t.as_str() == Some("object")),
        // No `type`, but `properties` can only describe an object.
        None => obj.contains_key("properties"),
        _ => false,
    }
}

/// Keywords that take an object's members from elsewhere: closing the object
/// beside one of them would forbid those members.
const COMPOSED: &[&str] = &["$ref", "anyOf", "oneOf", "allOf"];

/// Append `note` to a schema node's `description`.
fn add_note(obj: &mut serde_json::Map<String, serde_json::Value>, note: &str) {
    let merged = match obj.get("description").and_then(|d| d.as_str()) {
        Some(existing) if !existing.is_empty() => format!("{existing} ({note})"),
        _ => note.to_string(),
    };
    obj.insert("description".to_string(), merged.into());
}

fn walk_object_schemas(schema: &mut serde_json::Value, require_every_property: bool) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    if is_object_schema(obj) {
        if let Some(properties) = obj.get("properties").and_then(|p| p.as_object()) {
            let required: Vec<serde_json::Value> =
                properties.keys().map(|k| k.as_str().into()).collect();
            obj.insert("additionalProperties".to_string(), false.into());
            if require_every_property {
                obj.insert("required".to_string(), required.into());
            }
        } else if !COMPOSED.iter().any(|key| obj.contains_key(*key)) {
            // An object of free-form members. The providers that require
            // sealing take only a closed object here too, so what a map's
            // values looked like is left to its description.
            let values = obj.insert("additionalProperties".to_string(), false.into());
            if let Some(values) = values.filter(serde_json::Value::is_object) {
                add_note(obj, &format!("additionalProperties: {values}"));
            }
        }
    }
    for_each_subschema(obj, &mut |sub| {
        walk_object_schemas(sub, require_every_property)
    });
}

/// The subset of JSON Schema one provider's constrained decoder accepts.
///
/// Every provider that compiles a schema into a decoding grammar
/// supports only a subset of JSON Schema and returns a 400 for anything
/// outside it — so a schema that worked against an OpenAI upstream
/// fails outright once the gateway starts forwarding it. Rather than
/// hand that error to a caller who did nothing wrong, each edge narrows
/// the schema to what its provider takes, and says in the schema itself
/// what it had to drop.
pub struct SchemaLimits {
    /// Scalar constraint keywords the provider rejects. Each is removed
    /// and recorded in that node's `description`, so the constraint is
    /// still stated to the model even though it is no longer enforced by
    /// the decoder.
    pub noted_constraints: &'static [&'static str],
    /// Keywords the provider rejects that say nothing a sentence can
    /// carry — structural combinators and applicators. Removed quietly.
    pub dropped_keywords: &'static [&'static str],
    /// `minItems` values the provider accepts. `None` = all of them.
    pub allowed_min_items: Option<&'static [u64]>,
    /// Rewrite `oneOf` into `anyOf`. The providers here document
    /// `anyOf` and not `oneOf`; for constraining *output* the
    /// difference (exactly-one vs at-least-one) does not bind, since a
    /// document the model produces matches whichever branch it followed.
    /// Renaming keeps the alternatives, which dropping would not.
    pub relax_one_of: bool,
}

/// What Anthropic's structured outputs accept, per the "JSON Schema
/// limitations" section of their structured-outputs guide. Bedrock
/// documents the same subset for both its Converse `outputConfig` and
/// the Anthropic Messages `/invoke` body, so both edges use this.
///
/// Internal `$ref` / `$defs` / `definitions` are supported by both and
/// are left in place. Recursive schemas and external `$ref`s are not,
/// and nothing this can do would make them legal, so they are left for
/// the upstream to reject.
pub const ANTHROPIC_SCHEMA_LIMITS: SchemaLimits = SchemaLimits {
    noted_constraints: &[
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "maxItems",
        "uniqueItems",
    ],
    dropped_keywords: &[],
    allowed_min_items: Some(&[0, 1]),
    relax_one_of: true,
};

/// Narrow `schema` to what `limits` says the provider accepts.
pub fn apply_schema_limits(schema: &mut serde_json::Value, limits: &SchemaLimits) {
    narrow_schema_node(schema, limits);
}

fn narrow_schema_node(schema: &mut serde_json::Value, limits: &SchemaLimits) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };

    // Collect the constraints being removed in the order they are
    // declared on the limits, so the note reads the same every time.
    let mut notes: Vec<String> = Vec::new();
    for key in limits.noted_constraints {
        if let Some(value) = obj.shift_remove(*key) {
            notes.push(format!("{key}: {}", render_constraint(&value)));
        }
    }
    if let Some(allowed) = limits.allowed_min_items {
        let out_of_range = obj
            .get("minItems")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|v| !allowed.contains(&v));
        if out_of_range {
            if let Some(value) = obj.shift_remove("minItems") {
                notes.push(format!("minItems: {}", render_constraint(&value)));
            }
        }
    }
    if !notes.is_empty() {
        add_note(obj, &notes.join(", "));
    }

    for key in limits.dropped_keywords {
        obj.shift_remove(*key);
    }
    if limits.relax_one_of {
        if let Some(branches) = obj.shift_remove("oneOf") {
            obj.entry("anyOf").or_insert(branches);
        }
    }

    // Every position that holds a schema, from the one list both walkers
    // read. A blind walk over the members would read the keys of
    // `properties` as keywords, so a caller whose document has a field
    // called `minimum` or `const` would lose that field and gain a
    // `description` built out of its own property names.
    for_each_subschema(obj, &mut |sub| narrow_schema_node(sub, limits));
}

/// Render a constraint value for the description note. Strings keep
/// their quotes off; everything else is its compact JSON form.
fn render_constraint(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn person_schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "pet": {
                    "type": "object",
                    "properties": {"kind": {"type": "string"}},
                    "required": ["kind"],
                },
            },
            "required": ["name"],
        })
    }

    #[test]
    fn sealing_closes_every_object_and_leaves_required_alone() {
        let mut schema = person_schema();
        seal_object_schemas(&mut schema);
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["properties"]["pet"]["additionalProperties"], false);
        // `pet` was optional and stays optional — the whole point of the
        // seal-only variant.
        assert_eq!(schema["required"], serde_json::json!(["name"]));
        assert_eq!(
            schema["properties"]["pet"]["required"],
            serde_json::json!(["kind"])
        );
    }

    #[test]
    fn strict_closing_promotes_every_property_to_required() {
        let mut schema = person_schema();
        close_object_schemas(&mut schema);
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["required"], serde_json::json!(["name", "pet"]));
    }

    #[test]
    fn sealing_reaches_arrays_branches_and_definitions() {
        let mut schema = serde_json::json!({
            "type": "array",
            "items": {"type": "object", "properties": {"a": {"type": "string"}}},
            "anyOf": [{"type": "object", "properties": {"b": {"type": "string"}}}],
            "$defs": {"d": {"type": "object", "properties": {"c": {"type": "string"}}}},
        });
        seal_object_schemas(&mut schema);
        assert_eq!(schema["items"]["additionalProperties"], false);
        assert_eq!(schema["anyOf"][0]["additionalProperties"], false);
        assert_eq!(schema["$defs"]["d"]["additionalProperties"], false);
    }

    /// A free-form object and a map have no `properties`, and must be closed
    /// all the same; the map's value type moves to the description. One that
    /// takes its members from a composition is left to its branches.
    #[test]
    fn sealing_closes_an_object_that_declares_no_properties() {
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "free": {"type": "object"},
                "map": {"type": "object", "additionalProperties": {"type": "string"}},
                "composed": {"type": "object", "allOf": [{"$ref": "#/$defs/d"}]},
            },
        });
        seal_object_schemas(&mut schema);
        assert_eq!(
            schema["properties"],
            serde_json::json!({
                "free": {"type": "object", "additionalProperties": false},
                "map": {
                    "type": "object",
                    "additionalProperties": false,
                    "description": "additionalProperties: {\"type\":\"string\"}",
                },
                "composed": {"type": "object", "allOf": [{"$ref": "#/$defs/d"}]},
            })
        );
    }

    #[test]
    fn sealing_recognises_union_typed_and_untyped_object_nodes() {
        // `["object","null"]` is how strict mode spells an optional
        // nested object, and a node with `properties` and no `type` is
        // still an object. Missing either leaves the whole subtree open
        // and the provider rejects the request.
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "nullable": {
                    "type": ["object", "null"],
                    "properties": {"a": {"type": "string"}},
                },
                "untyped": {"properties": {"b": {"type": "string"}}},
            },
        });
        seal_object_schemas(&mut schema);
        assert_eq!(
            schema["properties"]["nullable"]["additionalProperties"],
            false
        );
        assert_eq!(
            schema["properties"]["nullable"]["properties"]["a"]["type"],
            "string"
        );
        assert_eq!(
            schema["properties"]["untyped"]["additionalProperties"],
            false
        );
    }

    // ── provider schema subsets ───────────────────────────────────

    #[test]
    fn anthropic_limits_strip_every_unsupported_constraint_and_say_so() {
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {
                "age": {
                    "type": "integer",
                    "description": "the age",
                    "minimum": 1,
                    "maximum": 120,
                    "exclusiveMinimum": 0,
                    "exclusiveMaximum": 121,
                    "multipleOf": 1,
                },
                "name": {"type": "string", "minLength": 2, "maxLength": 20},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 3,
                    "maxItems": 9,
                    "uniqueItems": true,
                },
            },
        });
        apply_schema_limits(&mut schema, &ANTHROPIC_SCHEMA_LIMITS);

        let age = &schema["properties"]["age"];
        for keyword in [
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
        ] {
            assert!(age.get(keyword).is_none(), "{keyword} must be stripped");
        }
        // An existing description keeps its own text and gains the note.
        assert_eq!(
            age["description"],
            concat!(
                "the age (minimum: 1, maximum: 120, exclusiveMinimum: 0, ",
                "exclusiveMaximum: 121, multipleOf: 1)"
            )
        );

        let name = &schema["properties"]["name"];
        assert!(name.get("minLength").is_none());
        assert!(name.get("maxLength").is_none());
        // No description to begin with: the note becomes one.
        assert_eq!(name["description"], "minLength: 2, maxLength: 20");

        let tags = &schema["properties"]["tags"];
        assert!(tags.get("maxItems").is_none());
        assert!(tags.get("uniqueItems").is_none());
        // `minItems` is supported only at 0 and 1, so 3 goes too.
        assert!(tags.get("minItems").is_none());
        assert_eq!(
            tags["description"],
            "maxItems: 9, uniqueItems: true, minItems: 3"
        );
    }

    #[test]
    fn anthropic_limits_keep_the_min_items_values_the_provider_takes() {
        for kept in [0, 1] {
            let mut schema =
                serde_json::json!({"type": "array", "items": {"type": "string"}, "minItems": kept});
            apply_schema_limits(&mut schema, &ANTHROPIC_SCHEMA_LIMITS);
            assert_eq!(schema["minItems"], kept, "minItems {kept} is supported");
            assert!(schema.get("description").is_none());
        }
    }

    #[test]
    fn one_of_is_relaxed_to_any_of_rather_than_dropped() {
        // Neither provider documents `oneOf`; dropping it would take the
        // alternatives with it, so the branches move to `anyOf`.
        let mut schema = serde_json::json!({
            "oneOf": [{"type": "string"}, {"type": "integer"}],
        });
        apply_schema_limits(&mut schema, &ANTHROPIC_SCHEMA_LIMITS);
        assert!(schema.get("oneOf").is_none());
        assert_eq!(
            schema["anyOf"],
            serde_json::json!([{"type": "string"}, {"type": "integer"}])
        );
    }

    #[test]
    fn anthropic_limits_leave_internal_references_in_place() {
        // Anthropic and Bedrock both document internal `$ref`.
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": {"pet": {"$ref": "#/$defs/Pet"}},
            "$defs": {"Pet": {"type": "object", "properties": {"kind": {"type": "string"}}}},
        });
        apply_schema_limits(&mut schema, &ANTHROPIC_SCHEMA_LIMITS);
        assert_eq!(schema["properties"]["pet"]["$ref"], "#/$defs/Pet");
        assert!(schema["$defs"]["Pet"].is_object());
    }

    #[test]
    fn a_property_named_like_a_keyword_is_not_mistaken_for_one() {
        // `properties` is a map of caller-chosen names, not of schema
        // keywords. Walking it blindly deletes a field called `minimum`
        // and builds a `description` out of the caller's own field
        // names — so a perfectly ordinary document schema comes out
        // missing members.
        let document = serde_json::json!({
            "type": "object",
            "properties": {
                "minimum": {"type": "number"},
                "maximum": {"type": "number"},
                "maxLength": {"type": "integer"},
                "const": {"type": "string"},
                "if": {"type": "boolean"},
                "allOf": {"type": "string"},
                "uniqueItems": {"type": "boolean"},
            },
        });
        let mut schema = document.clone();
        apply_schema_limits(&mut schema, &ANTHROPIC_SCHEMA_LIMITS);
        assert_eq!(
            schema["properties"], document["properties"],
            "every property must survive untouched"
        );
        assert!(
            schema.get("description").is_none(),
            "no note belongs on a node with no constraints"
        );
    }

    #[test]
    fn tuple_form_items_are_reached_by_both_walkers() {
        // Draft-07 spells a positional array as `items: [schema, …]`.
        // That is a list of schemas, not a schema, so a walker that
        // treats it as one skips every element — leaving those objects
        // open and their constraints on the wire.
        let document = serde_json::json!({
            "type": "array",
            "items": [
                {"type": "object", "properties": {"a": {"type": "string", "maxLength": 4}}},
                {"type": "integer", "minimum": 2},
            ],
        });

        let mut sealed = document.clone();
        seal_object_schemas(&mut sealed);
        assert_eq!(sealed["items"][0]["additionalProperties"], false);

        let mut narrowed = document.clone();
        apply_schema_limits(&mut narrowed, &ANTHROPIC_SCHEMA_LIMITS);
        assert!(narrowed["items"][0]["properties"]["a"]
            .get("maxLength")
            .is_none());
        assert_eq!(
            narrowed["items"][0]["properties"]["a"]["description"],
            "maxLength: 4"
        );
        assert!(narrowed["items"][1].get("minimum").is_none());
        assert_eq!(narrowed["items"][1]["description"], "minimum: 2");
    }

    /// Every position a sub-schema can sit in, with the node to place
    /// there and the pointer that reaches it once placed. Both walkers
    /// run off one list, so a position missing from that list is missing
    /// from both — which is how the applicator keywords came to be
    /// skipped by each of them at once.
    fn subschema_positions() -> Vec<(&'static str, serde_json::Value, &'static str)> {
        let object = serde_json::json!({"type": "object", "properties": {"n": {"type": "string"}}});
        vec![
            (
                "properties",
                serde_json::json!({"child": object}),
                "/properties/child",
            ),
            ("items", object.clone(), "/items"),
            ("items (tuple)", serde_json::json!([object]), "/items/0"),
            ("prefixItems", serde_json::json!([object]), "/prefixItems/0"),
            ("anyOf", serde_json::json!([object]), "/anyOf/0"),
            ("allOf", serde_json::json!([object]), "/allOf/0"),
            ("$defs", serde_json::json!({"D": object}), "/$defs/D"),
            (
                "definitions",
                serde_json::json!({"D": object}),
                "/definitions/D",
            ),
            (
                "additionalProperties",
                object.clone(),
                "/additionalProperties",
            ),
            (
                "patternProperties",
                serde_json::json!({"^a": object}),
                "/patternProperties/^a",
            ),
            (
                "dependentSchemas",
                serde_json::json!({"a": object}),
                "/dependentSchemas/a",
            ),
            ("not", object.clone(), "/not"),
            ("if", object.clone(), "/if"),
            ("then", object.clone(), "/then"),
            ("else", object.clone(), "/else"),
            ("contains", object.clone(), "/contains"),
            ("propertyNames", object.clone(), "/propertyNames"),
            (
                "unevaluatedProperties",
                object.clone(),
                "/unevaluatedProperties",
            ),
            ("unevaluatedItems", object, "/unevaluatedItems"),
        ]
    }

    #[test]
    fn sealing_reaches_every_sub_schema_position() {
        for (name, value, pointer) in subschema_positions() {
            let mut schema = serde_json::json!({});
            schema[name.split_whitespace().next().unwrap()] = value;
            seal_object_schemas(&mut schema);
            assert_eq!(
                schema
                    .pointer(pointer)
                    .and_then(|s| s.get("additionalProperties")),
                Some(&serde_json::Value::Bool(false)),
                "{name}: the schema under {pointer} was never sealed"
            );
        }
    }

    #[test]
    fn narrowing_reaches_every_sub_schema_position() {
        for (name, value, pointer) in subschema_positions() {
            let key = name.split_whitespace().next().unwrap();
            // Put a constraint the Anthropic subset rejects on the leaf,
            // so reaching the node is observable.
            let mut value = value;
            let leaf_pointer = pointer.trim_start_matches(&format!("/{key}")).to_string();
            let leaf = match leaf_pointer.as_str() {
                "" => &mut value,
                p => value.pointer_mut(p).unwrap(),
            };
            leaf["properties"]["n"]["maxLength"] = 7.into();

            let mut schema = serde_json::json!({});
            schema[key] = value;
            apply_schema_limits(&mut schema, &ANTHROPIC_SCHEMA_LIMITS);

            let leaf = schema
                .pointer(&format!("{pointer}/properties/n"))
                .unwrap_or_else(|| panic!("{name}: {pointer} vanished"));
            assert!(
                leaf.get("maxLength").is_none(),
                "{name}: maxLength under {pointer} reached the wire"
            );
            assert_eq!(leaf["description"], "maxLength: 7", "{name}");
        }
    }

    #[test]
    fn only_a_json_schema_response_format_yields_a_schema() {
        let schema = serde_json::json!({"type": "object"});
        assert_eq!(
            json_schema_from_response_format(&serde_json::json!({
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": true},
            })),
            Some(schema)
        );
        for other in [
            serde_json::json!({"type": "json_object"}),
            serde_json::json!({"type": "text"}),
            serde_json::json!({"type": "json_schema", "json_schema": {"name": "answer"}}),
            serde_json::json!({
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": null},
            }),
        ] {
            assert_eq!(json_schema_from_response_format(&other), None, "{other}");
        }
    }
}
