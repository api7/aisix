//! The output-token cap rename to `max_completion_tokens`.
//!
//! OpenAI's Chat Completions API deprecates `max_tokens` in favour of
//! `max_completion_tokens`, and its reasoning models reject the old name
//! (<https://platform.openai.com/docs/api-reference/chat/create#chat-create-max_completion_tokens>).
//! Both OpenAI-wire bridges apply the rename before the provider key's
//! operator-configured `param_renames`, so an operator's explicit rename
//! still has the last word.

use serde_json::Value;

/// Move `max_tokens` to `max_completion_tokens`; when the caller sent
/// both, the explicit `max_completion_tokens` wins and `max_tokens` is
/// dropped. Every other field is left as it is.
pub fn apply_max_completion_tokens(body: &mut Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let Some(max_tokens) = obj.shift_remove("max_tokens").filter(|cap| !cap.is_null()) else {
        return;
    };
    // A null is a parameter not sent.
    let cap = obj.entry("max_completion_tokens").or_insert(Value::Null);
    if cap.is_null() {
        *cap = max_tokens;
    }
}

/// A default `max_tokens` (a key's `default_body_fields`) filled in after
/// `param_renames` ran: converted as a caller's cap is, then given the
/// operator's own rename of `max_completion_tokens`, which a caller's cap
/// got before the default was added.
pub fn apply_default_token_cap(
    body: &mut Value,
    renames: &std::collections::HashMap<String, String>,
) {
    apply_max_completion_tokens(body);
    let Some(to) = renames
        .get("max_completion_tokens")
        .filter(|to| *to != "max_completion_tokens")
    else {
        return;
    };
    if let Some(obj) = body.as_object_mut() {
        if let Some(cap) = obj.shift_remove("max_completion_tokens") {
            // A caller's cap already renamed there outranks the default.
            obj.entry(to.clone()).or_insert(cap);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn token_cap_renames_max_tokens() {
        let mut body = json!({"model": "o3", "max_tokens": 64, "temperature": 0.2});
        apply_max_completion_tokens(&mut body);
        assert_eq!(
            body,
            json!({"model": "o3", "max_completion_tokens": 64, "temperature": 0.2})
        );
    }

    #[test]
    fn token_cap_keeps_an_explicit_max_completion_tokens() {
        let mut body = json!({"max_tokens": 64, "max_completion_tokens": 128});
        apply_max_completion_tokens(&mut body);
        assert_eq!(body, json!({"max_completion_tokens": 128}));
        // A null cap is one the caller did not send.
        let mut body = json!({"max_tokens": 64, "max_completion_tokens": null});
        apply_max_completion_tokens(&mut body);
        assert_eq!(body, json!({"max_completion_tokens": 64}));
        let mut body = json!({"max_tokens": null, "max_completion_tokens": 128});
        apply_max_completion_tokens(&mut body);
        assert_eq!(body, json!({"max_completion_tokens": 128}));
    }

    #[test]
    fn a_default_cap_takes_the_operator_rename() {
        let renames = std::collections::HashMap::from([(
            "max_completion_tokens".to_string(),
            "max_tokens".to_string(),
        )]);
        let mut body = json!({"max_tokens": 64});
        apply_default_token_cap(&mut body, &renames);
        assert_eq!(body, json!({"max_tokens": 64}));
        let renamed = std::collections::HashMap::from([(
            "max_completion_tokens".to_string(),
            "max_output_tokens".to_string(),
        )]);
        let mut body = json!({"max_output_tokens": 50, "max_tokens": 64});
        apply_default_token_cap(&mut body, &renamed);
        assert_eq!(body, json!({"max_output_tokens": 50}));
        let mut body = json!({"max_tokens": 64});
        apply_default_token_cap(&mut body, &Default::default());
        assert_eq!(body, json!({"max_completion_tokens": 64}));
    }

    #[test]
    fn token_cap_is_a_no_op_without_max_tokens() {
        let mut body = json!({"max_completion_tokens": 128, "temperature": 0.5});
        apply_max_completion_tokens(&mut body);
        assert_eq!(
            body,
            json!({"max_completion_tokens": 128, "temperature": 0.5})
        );
    }
}
