//! Per-`ProviderKey` request/response override primitives.
//!
//! Skeleton for [api7/AISIX-Cloud#302](https://github.com/api7/AISIX-Cloud/issues/302)
//! Phase A. The issue's §5 RuntimeConfig adds a `request` block
//! (`param_renames` / `param_constraints` / `default_headers` /
//! `default_body_fields`) and a `response` block (`content_list_to_string` /
//! `reasoning_field`) so
//! cp-api can capture per-provider quirks without forking a Bridge.
//!
//! This module ships the primitive transforms. **Nothing in
//! [`OpenAiBridge`](crate::OpenAiBridge) wires them in yet** — Phase
//! A2.5 added the on-disk shape (`RequestOverrides` / `ResponseOverrides`
//! on [`aisix_core::ProviderKey`]); Phase D consumes the functions
//! here from inside the Bridge once the new contract cuts over. Until
//! then the public API is exercised by unit tests against
//! `serde_json::Value` / `http::HeaderMap` inputs.
//!
//! The closed schema type [`aisix_core::ParamConstraints`] lives in `aisix-core` so
//! cp-api can write it straight into etcd payloads; this module re-uses
//! it for its apply-function signatures so cp-api and the DP agree on a
//! single wire shape.
//!
//! Reference implementations consulted:
//! - Established OpenAI-compatible gateways' content-block flattening
//!   (`convert_content_list_to_str`-style) and the request-side
//!   string-content config flag they expose.
//! - DeepSeek reasoning shape (`delta.reasoning_content`) —
//!   <https://api-docs.deepseek.com/guides/reasoning_model>

use serde_json::Value;

pub use aisix_gateway::body_overrides::{
    apply_default_body_fields, apply_drop_params, apply_gemini_param_constraints,
    apply_param_constraints, apply_param_renames, apply_param_renames_tracking,
    apply_request_body_overrides, apply_temperature_constraint,
};

/// Apply `response.content_list_to_string` to a chat-completions
/// request body.
///
/// Some OpenAI-compat upstreams (Mistral on Azure AI, SambaNova,
/// Heroku) only accept `message.content` as a string. This walks
/// every entry in the top-level `messages` array and, when an
/// entry's `content` is an array of `{type:"text", text:"..."}`
/// blocks, replaces it with the concatenated text of those blocks.
///
/// Matches the common gateway `convert_content_list_to_str` behavior:
/// text blocks are concatenated with no separator. Non-text blocks (image_url,
/// audio, etc.) are skipped — same behavior as the reference — and
/// if every block is non-text the field is left as-is, since
/// flattening a vision payload to an empty string would silently
/// drop user intent.
pub fn apply_content_list_to_string(body: &mut Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let Some(messages) = obj.get_mut("messages").and_then(|m| m.as_array_mut()) else {
        return;
    };
    for message in messages {
        let Some(message_obj) = message.as_object_mut() else {
            continue;
        };
        let Some(content) = message_obj.get_mut("content") else {
            continue;
        };
        let Some(blocks) = content.as_array() else {
            continue;
        };
        let mut texts = String::new();
        let mut saw_text = false;
        for block in blocks {
            let Some(block_obj) = block.as_object() else {
                continue;
            };
            if block_obj.get("type").and_then(|t| t.as_str()) != Some("text") {
                continue;
            }
            if let Some(text) = block_obj.get("text").and_then(|t| t.as_str()) {
                texts.push_str(text);
                saw_text = true;
            }
        }
        if saw_text {
            *content = Value::String(texts);
        }
    }
}

/// Lift a nested reasoning field on a streaming chunk up to the
/// canonical `delta.reasoning_content` slot.
///
/// `path` is a `.`-separated address inside `chunk` (e.g.
/// `"delta.reasoning_content"`). When the value at that path is a
/// non-empty string and lives on a `delta` object, we copy it onto
/// the same delta as `reasoning_content`. When the source path
/// itself is `delta.reasoning_content` the function is a no-op
/// (already canonical).
///
/// This intentionally does *not* mutate any other shape — the only
/// guarantee is "after a successful call, the canonical
/// `reasoning_content` slot reflects whatever the upstream put at
/// `path`, when the upstream put a string there". This mirrors the
/// established ecosystem convention of normalizing vendor-specific
/// reasoning fields onto the canonical `reasoning_content` slot.
pub fn extract_reasoning_field(chunk: &mut Value, path: &str) {
    let segments: Vec<&str> = path.split('.').filter(|s| !s.is_empty()).collect();
    if segments.is_empty() {
        return;
    }

    // Walk every choice's `delta` for an OpenAI-style chunk:
    // `{ "choices": [{ "delta": { ... } }, ...] }`. The path
    // semantics from issue #302 §5 (`"delta.reasoning_content"`)
    // are relative to each entry's delta-bearing object, so we
    // require the first segment to be `delta`.
    if segments[0] != "delta" || segments.len() < 2 {
        return;
    }
    let tail = &segments[1..];

    let Some(choices) = chunk
        .as_object_mut()
        .and_then(|obj| obj.get_mut("choices"))
        .and_then(|c| c.as_array_mut())
    else {
        return;
    };

    for choice in choices {
        let Some(delta) = choice
            .as_object_mut()
            .and_then(|obj| obj.get_mut("delta"))
            .and_then(|d| d.as_object_mut())
        else {
            continue;
        };

        // Drill down `tail` inside delta to fetch the source string.
        let mut cursor: &Value = match delta.get(tail[0]) {
            Some(v) => v,
            None => continue,
        };
        for seg in &tail[1..] {
            cursor = match cursor.as_object().and_then(|o| o.get(*seg)) {
                Some(v) => v,
                None => {
                    cursor = &Value::Null;
                    break;
                }
            };
        }
        let Some(source_str) = cursor.as_str() else {
            continue;
        };
        if source_str.is_empty() {
            continue;
        }
        // Canonical slot is `delta.reasoning_content`. If the source
        // path *is* the canonical slot the entry already exists and
        // the insert is a no-op of the same value — cheaper to leave
        // it alone.
        if tail == ["reasoning_content"] {
            continue;
        }
        let owned = source_str.to_string();
        delta.insert("reasoning_content".to_string(), Value::String(owned));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::ParamConstraints;
    use serde_json::{json, Map};
    use std::collections::HashMap;

    // --- apply_drop_params ----------------------------------------

    fn paths(list: &[&str]) -> Vec<String> {
        list.iter().map(|p| p.to_string()).collect()
    }

    #[test]
    fn drop_params_removes_a_nested_key_and_keeps_its_parent() {
        let mut body = json!({
            "output_config": { "effort": "medium", "format": { "type": "json_schema" } },
            "top_k": 5,
            "max_tokens": 10
        });
        apply_drop_params(&mut body, &paths(&["output_config.effort", "top_k"]));
        assert_eq!(
            body,
            json!({ "output_config": { "format": { "type": "json_schema" } }, "max_tokens": 10 })
        );
    }

    #[test]
    fn drop_params_leaves_an_emptied_parent_in_place() {
        let mut body = json!({ "output_config": { "effort": "medium" } });
        apply_drop_params(&mut body, &paths(&["output_config.effort"]));
        assert_eq!(body, json!({ "output_config": {} }));
    }

    #[test]
    fn drop_params_ignores_paths_the_body_does_not_contain() {
        let original = json!({ "a": { "b": 1 }, "list": [{ "c": 1 }], "s": "x" });
        let mut body = original.clone();
        apply_drop_params(
            &mut body,
            &paths(&["missing", "a.missing", "a.b.c", "list.c", "s.x"]),
        );
        assert_eq!(body, original);
    }

    // --- apply_param_renames --------------------------------------

    #[test]
    fn renames_known_param() {
        let mut body = json!({ "max_completion_tokens": 100, "temperature": 0.5 });
        let renames = HashMap::from([(
            "max_completion_tokens".to_string(),
            "max_tokens".to_string(),
        )]);
        apply_param_renames(&mut body, &renames);
        assert_eq!(body, json!({ "max_tokens": 100, "temperature": 0.5 }));
    }

    #[test]
    fn rename_absent_key_is_noop() {
        let mut body = json!({ "temperature": 0.5 });
        let renames = HashMap::from([(
            "max_completion_tokens".to_string(),
            "max_tokens".to_string(),
        )]);
        apply_param_renames(&mut body, &renames);
        assert_eq!(body, json!({ "temperature": 0.5 }));
    }

    #[test]
    fn rename_preserves_value_type() {
        // Source value type (array, object, bool, number, null) is
        // preserved unchanged after rename.
        let mut body = json!({ "stop": ["END"] });
        let renames = HashMap::from([("stop".to_string(), "stop_sequences".to_string())]);
        apply_param_renames(&mut body, &renames);
        assert_eq!(body, json!({ "stop_sequences": ["END"] }));
    }

    #[test]
    fn applies_multiple_renames() {
        let mut body = json!({
            "max_completion_tokens": 100,
            "stop": ["X"],
            "temperature": 0.5
        });
        let renames = HashMap::from([
            (
                "max_completion_tokens".to_string(),
                "max_tokens".to_string(),
            ),
            ("stop".to_string(), "stop_sequences".to_string()),
        ]);
        apply_param_renames(&mut body, &renames);
        assert_eq!(
            body,
            json!({
                "max_tokens": 100,
                "stop_sequences": ["X"],
                "temperature": 0.5
            })
        );
    }

    #[test]
    fn rename_source_wins_when_both_present() {
        // Both source and target keys are present in the body. Per the
        // established source-wins convention, the source's value should
        // overwrite the target's pre-existing value — for the canonical
        // max_completion_tokens → max_tokens case, the newer source
        // value 100 wins over the deprecated target value 50.
        let mut body = json!({ "max_completion_tokens": 100, "max_tokens": 50 });
        let renames = HashMap::from([(
            "max_completion_tokens".to_string(),
            "max_tokens".to_string(),
        )]);
        apply_param_renames(&mut body, &renames);
        assert_eq!(body, json!({ "max_tokens": 100 }));
    }

    #[test]
    fn tracked_field_follows_the_applied_renames_and_detects_replacement() {
        let history = json!([{ "role": "system", "content": "Hello" }]);
        let mut body = json!({ "messages": history });
        let renames = HashMap::from([
            ("messages".to_string(), "history".to_string()),
            ("history".to_string(), "turns".to_string()),
        ]);
        let tracked = apply_param_renames_tracking(&mut body, &renames, Some("messages")).unwrap();
        assert_eq!(body.get(tracked), Some(&history));

        body["unrelated"] = json!([{ "role": "user", "content": "Example" }]);
        let replace = HashMap::from([("unrelated".to_string(), tracked.to_string())]);
        assert_eq!(
            apply_param_renames_tracking(&mut body, &replace, Some(tracked)),
            None
        );
    }

    #[test]
    fn rename_to_self_is_noop() {
        let mut body = json!({ "model": "gpt-4o" });
        let renames = HashMap::from([("model".to_string(), "model".to_string())]);
        apply_param_renames(&mut body, &renames);
        assert_eq!(body, json!({ "model": "gpt-4o" }));
    }

    #[test]
    fn renames_on_non_object_body_is_noop() {
        let mut body = json!(42);
        let renames = HashMap::from([("a".to_string(), "b".to_string())]);
        apply_param_renames(&mut body, &renames);
        assert_eq!(body, json!(42));
    }

    // --- apply_param_constraints ----------------------------------

    #[test]
    fn temperature_above_max_is_clamped() {
        let mut body = json!({ "temperature": 1.7 });
        let constraints = ParamConstraints {
            temperature_max: Some(1.0),
            temperature_min: None,
        };
        apply_param_constraints(&mut body, &constraints);
        assert_eq!(body["temperature"].as_f64(), Some(1.0));
    }

    #[test]
    fn temperature_within_range_is_untouched() {
        let mut body = json!({ "temperature": 0.7 });
        let constraints = ParamConstraints {
            temperature_max: Some(1.0),
            temperature_min: Some(0.0),
        };
        apply_param_constraints(&mut body, &constraints);
        assert_eq!(body["temperature"].as_f64(), Some(0.7));
    }

    #[test]
    fn temperature_below_min_is_clamped() {
        let mut body = json!({ "temperature": -0.2 });
        let constraints = ParamConstraints {
            temperature_max: None,
            temperature_min: Some(0.0),
        };
        apply_param_constraints(&mut body, &constraints);
        assert_eq!(body["temperature"].as_f64(), Some(0.0));
    }

    #[test]
    fn temperature_missing_is_noop() {
        let mut body = json!({ "model": "gpt-4o" });
        let constraints = ParamConstraints {
            temperature_max: Some(1.0),
            temperature_min: None,
        };
        apply_param_constraints(&mut body, &constraints);
        assert_eq!(body, json!({ "model": "gpt-4o" }));
    }

    #[test]
    fn temperature_non_number_is_noop() {
        // Garbage-typed temperature lets the upstream surface the
        // type error; the clamp doesn't try to coerce.
        let mut body = json!({ "temperature": "hot" });
        let constraints = ParamConstraints {
            temperature_max: Some(1.0),
            temperature_min: None,
        };
        apply_param_constraints(&mut body, &constraints);
        assert_eq!(body, json!({ "temperature": "hot" }));
    }

    #[test]
    fn empty_constraints_is_noop() {
        let mut body = json!({ "temperature": 2.0 });
        let constraints = ParamConstraints::default();
        apply_param_constraints(&mut body, &constraints);
        assert_eq!(body["temperature"].as_f64(), Some(2.0));
    }

    // --- apply_default_body_fields --------------------------------

    #[test]
    fn adds_missing_default_field() {
        let mut body = json!({ "model": "gpt-4o" });
        let defaults: Map<String, Value> =
            serde_json::from_value(json!({ "safe_prompt": true })).unwrap();
        apply_default_body_fields(&mut body, &defaults);
        assert_eq!(body, json!({ "model": "gpt-4o", "safe_prompt": true }));
    }

    #[test]
    fn does_not_overwrite_existing_field() {
        let mut body = json!({ "safe_prompt": false });
        let defaults: Map<String, Value> =
            serde_json::from_value(json!({ "safe_prompt": true })).unwrap();
        apply_default_body_fields(&mut body, &defaults);
        assert_eq!(body, json!({ "safe_prompt": false }));
    }

    #[test]
    fn default_body_fields_non_object_is_noop() {
        let mut body = json!([1, 2, 3]);
        let defaults: Map<String, Value> =
            serde_json::from_value(json!({ "safe_prompt": true })).unwrap();
        apply_default_body_fields(&mut body, &defaults);
        assert_eq!(body, json!([1, 2, 3]));
    }

    // --- apply_content_list_to_string -----------------------------

    #[test]
    fn flattens_two_text_blocks() {
        // Matches the common gateway convert_content_list_to_str behavior:
        // text fields are concatenated with no separator.
        let mut body = json!({
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "hi" },
                    { "type": "text", "text": "world" }
                ]
            }]
        });
        apply_content_list_to_string(&mut body);
        assert_eq!(body["messages"][0]["content"], json!("hiworld"));
    }

    #[test]
    fn leaves_string_content_alone() {
        let mut body = json!({
            "messages": [{ "role": "user", "content": "already a string" }]
        });
        apply_content_list_to_string(&mut body);
        assert_eq!(body["messages"][0]["content"], json!("already a string"));
    }

    #[test]
    fn preserves_image_only_blocks() {
        // Vision payloads with only image_url blocks: don't silently
        // drop them by flattening to "". Leave as-is and let the
        // upstream surface the unsupported wire.
        let original = json!({
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": "https://x.example/a.png" } }
                ]
            }]
        });
        let mut body = original.clone();
        apply_content_list_to_string(&mut body);
        assert_eq!(body, original);
    }

    #[test]
    fn skips_non_text_blocks_but_flattens_text_neighbours() {
        let mut body = json!({
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "describe " },
                    { "type": "image_url", "image_url": { "url": "https://x.example/a.png" } },
                    { "type": "text", "text": "this" }
                ]
            }]
        });
        apply_content_list_to_string(&mut body);
        assert_eq!(body["messages"][0]["content"], json!("describe this"));
    }

    #[test]
    fn no_messages_field_is_noop() {
        let mut body = json!({ "model": "gpt-4o" });
        apply_content_list_to_string(&mut body);
        assert_eq!(body, json!({ "model": "gpt-4o" }));
    }

    // --- extract_reasoning_field ----------------------------------

    #[test]
    fn extracts_deepseek_reasoning_to_canonical_slot() {
        // DeepSeek emits `reasoning_content` already on delta — the
        // canonical slot matches, so it's a structural no-op but
        // must not corrupt the chunk.
        let mut chunk = json!({
            "choices": [
                { "delta": { "reasoning_content": "thinking..." } }
            ]
        });
        let snapshot = chunk.clone();
        extract_reasoning_field(&mut chunk, "delta.reasoning_content");
        assert_eq!(chunk, snapshot);
    }

    #[test]
    fn lifts_nested_reasoning_to_canonical_slot() {
        // Hypothetical upstream nests reasoning inside an extra
        // object: lift it onto the canonical key on the same delta.
        let mut chunk = json!({
            "choices": [
                {
                    "delta": {
                        "vendor_extras": { "thoughts": "thinking..." }
                    }
                }
            ]
        });
        extract_reasoning_field(&mut chunk, "delta.vendor_extras.thoughts");
        assert_eq!(
            chunk["choices"][0]["delta"]["reasoning_content"],
            json!("thinking...")
        );
        // Source field is preserved — extraction is non-destructive.
        assert_eq!(
            chunk["choices"][0]["delta"]["vendor_extras"]["thoughts"],
            json!("thinking...")
        );
    }

    #[test]
    fn missing_source_path_is_noop() {
        let mut chunk = json!({
            "choices": [{ "delta": { "content": "hello" } }]
        });
        let snapshot = chunk.clone();
        extract_reasoning_field(&mut chunk, "delta.reasoning_content");
        assert_eq!(chunk, snapshot);
    }

    #[test]
    fn empty_string_source_is_noop() {
        // An empty reasoning_content string should not populate the
        // canonical slot — caller treats it the same as missing.
        let mut chunk = json!({
            "choices": [{ "delta": { "vendor_extras": { "thoughts": "" } } }]
        });
        extract_reasoning_field(&mut chunk, "delta.vendor_extras.thoughts");
        assert!(chunk["choices"][0]["delta"]
            .get("reasoning_content")
            .is_none());
    }

    #[test]
    fn non_delta_root_path_is_rejected() {
        // The contract is "lift from delta sub-path". A root that
        // isn't `delta` is treated as a no-op rather than silently
        // mutating an unrelated tree.
        let mut chunk = json!({
            "choices": [{ "delta": { "content": "hi" }, "extras": { "thoughts": "t" } }]
        });
        let snapshot = chunk.clone();
        extract_reasoning_field(&mut chunk, "extras.thoughts");
        assert_eq!(chunk, snapshot);
    }

    #[test]
    fn handles_multiple_choices() {
        let mut chunk = json!({
            "choices": [
                { "delta": { "vendor_extras": { "thoughts": "first" } } },
                { "delta": { "vendor_extras": { "thoughts": "second" } } }
            ]
        });
        extract_reasoning_field(&mut chunk, "delta.vendor_extras.thoughts");
        assert_eq!(
            chunk["choices"][0]["delta"]["reasoning_content"],
            json!("first")
        );
        assert_eq!(
            chunk["choices"][1]["delta"]["reasoning_content"],
            json!("second")
        );
    }
}
