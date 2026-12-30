//! The Provider Key's `request.*` body overrides — `param_renames`,
//! `param_constraints`, `default_body_fields` and `drop_params` — as
//! transforms on an outbound JSON body. Every upstream adapter applies them
//! from here, so the family behaves the same on each.

use std::collections::HashMap;

use aisix_core::{ParamConstraints, RequestOverrides};
use serde_json::{Map, Value};

/// Apply `request.param_renames` to a JSON request body.
///
/// Rewrites every present top-level key whose name matches a key in
/// `renames` to the renames-map's value. Absent source keys are
/// no-ops.
///
/// **Collision semantics: source wins.** When both source and target
/// are present in the body, the source value overwrites the target.
/// Matches the established source-wins convention used by widely-deployed
/// OpenAI-compatible gateways — for the canonical
/// `max_completion_tokens → max_tokens` case the newer (source) value
/// is what the caller intended; an accidentally-leftover deprecated
/// `max_tokens` value should not shadow it.
///
/// Non-object bodies are no-ops by construction; the function does
/// not panic on `null` / array / scalar inputs.
pub fn apply_param_renames(body: &mut Value, renames: &HashMap<String, String>) {
    apply_param_renames_tracking(body, renames, None);
}

/// Track the original value of a field through renames and collisions.
///
/// Every rename reads the body as the caller sent it, so one's target is not
/// renamed again by another. When two share a target, the source that sorts
/// first wins.
pub fn apply_param_renames_tracking<'a>(
    body: &mut Value,
    renames: &'a HashMap<String, String>,
    field: Option<&'a str>,
) -> Option<&'a str> {
    let obj = body.as_object_mut()?;
    let field = field.filter(|key| obj.contains_key(*key));
    let mut moves: Vec<_> = renames
        .iter()
        .filter(|(from, to)| from != to)
        .filter_map(|(from, to)| Some((from, to, obj.shift_remove(from)?)))
        .collect();
    moves.sort_unstable_by(|a, b| b.0.cmp(a.0));
    let mut now_at = field.filter(|key| obj.contains_key(*key));
    for (from, to, value) in moves {
        if field == Some(from.as_str()) {
            now_at = Some(to);
        } else if now_at == Some(to.as_str()) {
            now_at = None;
        }
        // Source wins: overwrite any pre-existing target value.
        obj.insert(to.clone(), value);
    }
    now_at
}

/// Apply `request.param_constraints` to a JSON request body.
///
/// Phase A handles `temperature` only — other parameter clamps are
/// added when a real upstream needs them. If the body has no
/// `temperature` field, or its value is not a number, the function
/// is a no-op (the upstream itself will surface invalid types).
pub fn apply_param_constraints(body: &mut Value, constraints: &ParamConstraints) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let Some(temp) = obj.get_mut("temperature") else {
        return;
    };
    let Some(current) = temp.as_f64() else {
        return;
    };
    apply_temperature_constraint(temp, current, constraints);
}

/// [`apply_param_constraints`] for a Gemini `generateContent` body, which
/// carries the temperature in its generation config, under either spelling and
/// as a number or a numeric string.
pub fn apply_gemini_param_constraints(body: &mut Value, constraints: &ParamConstraints) {
    for name in ["generationConfig", "generation_config"] {
        let Some(temp) = body
            .get_mut(name)
            .and_then(|config| config.get_mut("temperature"))
        else {
            continue;
        };
        let current = temp
            .as_f64()
            .or_else(|| temp.as_str().and_then(|text| text.parse().ok()));
        if let Some(current) = current {
            apply_temperature_constraint(temp, current, constraints);
        }
    }
}

/// Clamp a temperature already decoded from the incoming wire. Leave its
/// original JSON representation intact when it lies within the configured range.
pub fn apply_temperature_constraint(
    temp: &mut Value,
    current: f64,
    constraints: &ParamConstraints,
) {
    let mut next = current;
    if let Some(max) = constraints.temperature_max {
        if next > max {
            next = max;
        }
    }
    if let Some(min) = constraints.temperature_min {
        if next < min {
            next = min;
        }
    }
    if next != current {
        // serde_json::Number::from_f64 returns None for NaN/Inf —
        // those aren't valid JSON anyway, so leaving the field
        // unchanged on the conversion failure is correct.
        if let Some(num) = serde_json::Number::from_f64(next) {
            *temp = Value::Number(num);
        }
    }
}

/// Apply `request.default_body_fields` to a JSON request body.
///
/// Adds each entry of `defaults` to the body when the key is absent.
/// Existing keys are left untouched (caller wins). Non-object bodies
/// are a no-op.
pub fn apply_default_body_fields(body: &mut Value, defaults: &Map<String, Value>) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    for (key, value) in defaults {
        obj.entry(key.clone()).or_insert_with(|| value.clone());
    }
}

/// Apply `request.drop_params` to a JSON request body.
///
/// Each entry is a dot-separated path of object keys; the last key is
/// removed from the object the preceding keys lead to. A path that does
/// not resolve to an object is a no-op, and the parent object stays.
pub fn apply_drop_params(body: &mut Value, paths: &[String]) {
    for path in paths {
        let mut keys = path.split('.');
        let Some(mut last) = keys.next() else {
            continue;
        };
        let mut node = Some(&mut *body);
        for key in keys {
            node = node.and_then(|n| n.get_mut(last));
            last = key;
        }
        if let Some(obj) = node.and_then(Value::as_object_mut) {
            obj.shift_remove(last);
        }
    }
}

/// Apply the `request.*` body overrides in their fixed order:
/// `param_renames` -> `param_constraints` -> `default_body_fields` ->
/// `drop_params`. A site that shapes the body further after the overrides
/// runs the first three here and [`apply_drop_params`] after its own
/// shaping instead, so a dropped field stays dropped.
pub fn apply_request_body_overrides(body: &mut Value, request: &RequestOverrides) {
    apply_param_renames(body, &request.param_renames);
    if let Some(constraints) = &request.param_constraints {
        apply_param_constraints(body, constraints);
    }
    apply_default_body_fields(body, &request.default_body_fields);
    apply_drop_params(body, &request.drop_params);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn renames(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(from, to)| (from.to_string(), to.to_string()))
            .collect()
    }

    /// Repeated because a fresh map iterates in a fresh order.
    #[test]
    fn renames_that_touch_each_other_do_not_depend_on_map_order() {
        for _ in 0..32 {
            let mut body = json!({"a": 1, "b": 2});
            let chain = renames(&[("a", "b"), ("b", "c")]);
            let at = apply_param_renames_tracking(&mut body, &chain, Some("a"));
            assert_eq!(body, json!({"b": 1, "c": 2}));
            assert_eq!(at, Some("b"));

            let mut body = json!({"x": 1, "y": 2, "to": 3});
            let shared = renames(&[("x", "to"), ("y", "to")]);
            assert_eq!(
                apply_param_renames_tracking(&mut body, &shared, Some("y")),
                None
            );
            assert_eq!(body, json!({"to": 1}));
        }
    }
}
