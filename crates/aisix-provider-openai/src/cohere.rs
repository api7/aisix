//! Where a Cohere Provider Key's requests go.
//!
//! Chat and embeddings use Cohere's OpenAI-compatible surface, which lives
//! under `/compatibility/v1` (`<host>/v1/chat/completions` answers 405 and
//! `<host>/v1/embeddings` 404). Rerank has no compatible counterpart there
//! and uses the native `<host>/v2/rerank`. The control plane writes a
//! Cohere `api_base` in either of two forms — the bare host, or the host
//! with `/compatibility/v1` — and a key written by hand may carry a native
//! version (`/v1`, `/v2`), so every route derives its URL from the host
//! root rather than appending to `api_base` as written.
//!
//! <https://docs.cohere.com/docs/compatibility-api>,
//! <https://docs.cohere.com/reference/rerank>

use aisix_core::RequestOverrides;
use serde_json::Value;

use crate::overrides::{
    apply_default_body_fields, apply_drop_params, apply_param_constraints, apply_param_renames,
};

/// Path of Cohere's OpenAI-compatible surface under the host root.
pub const COMPATIBILITY_PATH: &str = "/compatibility/v1";

/// Whether `provider` (a Provider Key or Model vendor id) names Cohere.
pub fn is_cohere(provider: &str) -> bool {
    provider.trim().eq_ignore_ascii_case("cohere")
}

/// The host root of a Cohere `api_base`: trailing slashes and a
/// `/compatibility/v1`, `/v1` or `/v2` suffix removed.
pub fn api_root(base: &str) -> &str {
    let trimmed = base.trim().trim_end_matches('/');
    [COMPATIBILITY_PATH, "/v1", "/v2"]
        .iter()
        .find_map(|suffix| trimmed.strip_suffix(suffix))
        .unwrap_or(trimmed)
        .trim_end_matches('/')
}

/// Apply configured body overrides before selecting native Cohere v2
/// rerank parameters. The original query and documents have already
/// passed input guardrails, and each transport sets its own model route.
///
/// <https://docs.cohere.com/v2/reference/rerank>
pub fn native_rerank_body(request: &Value, overrides: Option<&RequestOverrides>) -> Value {
    const CONTENT_FIELDS: [&str; 2] = ["query", "documents"];
    const CONTROL_FIELDS: [&str; 4] = ["top_n", "max_tokens_per_doc", "priority", "relevant_spans"];
    let renames = overrides.is_some_and(|r| !r.param_renames.is_empty());
    let mut body = Value::Object(
        request
            .as_object()
            .into_iter()
            .flatten()
            .filter(|(field, _)| {
                let field = field.as_str();
                CONTROL_FIELDS.contains(&field) || (renames && !CONTENT_FIELDS.contains(&field))
            })
            .map(|(field, value)| (field.clone(), value.clone()))
            .collect(),
    );
    if let Some(overrides) = overrides {
        apply_param_renames(&mut body, &overrides.param_renames);
        if let Some(constraints) = &overrides.param_constraints {
            apply_param_constraints(&mut body, constraints);
        }
        apply_default_body_fields(&mut body, &overrides.default_body_fields);
    }
    let params = body.as_object_mut().expect("rerank body is an object");
    params.retain(|field, _| CONTROL_FIELDS.contains(&field.as_str()));
    for field in CONTENT_FIELDS {
        if let Some(value) = request.get(field) {
            params.insert(field.to_owned(), value.clone());
        }
    }
    if let Some(overrides) = overrides {
        apply_drop_params(&mut body, &overrides.drop_params);
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_root_accepts_both_control_plane_forms() {
        for base in [
            "https://api.cohere.com",
            "https://api.cohere.com/",
            "https://api.cohere.com/compatibility/v1",
            "https://api.cohere.com/compatibility/v1/",
            " https://api.cohere.com/compatibility/v1 ",
            "https://api.cohere.com/v1",
            "https://api.cohere.com/v2/",
        ] {
            assert_eq!(api_root(base), "https://api.cohere.com", "{base:?}");
        }
        assert_eq!(
            api_root("http://127.0.0.1:9000/proxy/compatibility/v1"),
            "http://127.0.0.1:9000/proxy"
        );
    }
}
