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
    let Some(max_tokens) = obj.remove("max_tokens") else {
        return;
    };
    obj.entry("max_completion_tokens").or_insert(max_tokens);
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
