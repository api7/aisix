//! Read handlers for `/admin/v1/api_keys` (and the former `apikeys`
//! spelling — same handlers).
//!
//! Same shape as [`crate::models_handlers`], operating on `ApiKey`
//! resources, except the responses project through [`PublicApiKey`]:
//! an explicit read-safe allowlist of fields, manually mapped, so a
//! field newly added to `ApiKey` never leaks here by default.

use std::collections::BTreeMap;

use aisix_core::models::{McpRateLimit, Tags};
use aisix_core::resource::ResourceEntry;
use aisix_core::ApiKey;
use axum::extract::{Path, State};
use axum::Json;
use serde::Serialize;

use crate::auth::AdminAuth;
use crate::error::AdminError;
use crate::state::AdminState;

#[derive(Debug, Clone, Serialize)]
pub struct PublicApiKey {
    pub key_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    pub allowed_models: Vec<String>,
    /// Shown whenever the stored key carries it, because an array here —
    /// `[]` included — decides access on its own and `allowed_models` is
    /// ignored, so an operator reading only the names would misread the
    /// key's ACL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_model_ids: Option<Vec<String>>,
    /// Shown whenever it is set, because it overrides both lists above.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub allow_all_models: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_limit: Option<aisix_core::models::RateLimit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_access: Option<aisix_core::models::McpAccess>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_rate_limits: Option<BTreeMap<String, McpRateLimit>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_rate_limits_by_id: Option<BTreeMap<String, McpRateLimit>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_agents: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_routes: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub team_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_name: Option<String>,
    #[serde(skip_serializing_if = "Tags::is_empty")]
    pub tags: Tags,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jwt_provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jwt_subject: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub disabled: bool,
}

impl From<ApiKey> for PublicApiKey {
    fn from(value: ApiKey) -> Self {
        Self {
            key_hash: value.key_hash,
            display_name: value.display_name,
            allowed_models: value.allowed_models,
            allowed_model_ids: value.allowed_model_ids,
            allow_all_models: value.allow_all_models,
            rate_limit: value.rate_limit,
            mcp_access: value.mcp_access,
            mcp_rate_limits: value.mcp_rate_limits,
            mcp_rate_limits_by_id: value.mcp_rate_limits_by_id,
            allowed_agents: value.allowed_agents,
            allowed_routes: value.allowed_routes,
            team_id: value.team_id,
            user_id: value.user_id,
            user_name: value.user_name,
            tags: value.tags,
            jwt_provider: value.jwt_provider,
            jwt_subject: value.jwt_subject,
            expires_at: value.expires_at,
            disabled: value.disabled,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PublicApiKeyEntry {
    pub id: String,
    pub value: PublicApiKey,
    pub revision: i64,
}

impl From<ResourceEntry<ApiKey>> for PublicApiKeyEntry {
    fn from(value: ResourceEntry<ApiKey>) -> Self {
        Self {
            id: value.id,
            value: PublicApiKey::from(value.value),
            revision: value.revision,
        }
    }
}

fn public_entry(entry: ResourceEntry<ApiKey>) -> PublicApiKeyEntry {
    entry.into()
}

pub async fn list_apikeys(
    _auth: AdminAuth,
    State(state): State<AdminState>,
) -> Result<Json<Vec<PublicApiKeyEntry>>, AdminError> {
    let entries = state.store.list_apikeys().await?;
    Ok(Json(entries.into_iter().map(public_entry).collect()))
}

pub async fn get_apikey(
    _auth: AdminAuth,
    Path(id): Path<String>,
    State(state): State<AdminState>,
) -> Result<Json<PublicApiKeyEntry>, AdminError> {
    let entry = state
        .store
        .get_apikey(&id)
        .await?
        .ok_or(AdminError::NotFound)?;
    Ok(Json(public_entry(entry)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn public(doc: serde_json::Value) -> serde_json::Value {
        let key: ApiKey = serde_json::from_value(doc).unwrap();
        serde_json::to_value(PublicApiKey::from(key)).unwrap()
    }

    /// Everything an operator needs to read a key's permissions, compared
    /// against the published schema so a field added to `ApiKey` has to be
    /// shown here or excluded by name.
    #[test]
    fn every_field_of_a_stored_key_is_shown() {
        let doc = serde_json::json!({
            "key_hash": "h",
            "display_name": "n",
            "allowed_models": ["m"],
            "allowed_model_ids": ["i"],
            "allow_all_models": true,
            "rate_limit": {"rpm": 1},
            "mcp_access": {"allow": ["*"]},
            "mcp_rate_limits": {"s": {"rpm": 1}},
            "mcp_rate_limits_by_id": {"i": {"rpm": 1}},
            "allowed_agents": ["a"],
            "allowed_routes": ["*"],
            "team_id": "t",
            "user_id": "u",
            "user_name": "un",
            "tags": {"department": "rnd"},
            "jwt_provider": "p",
            "jwt_subject": "s",
            "expires_at": "2030-01-01T00:00:00Z",
            "disabled": true,
        });
        let fields = |v: &serde_json::Value| -> std::collections::BTreeSet<String> {
            v.as_object().unwrap().keys().cloned().collect()
        };
        assert_eq!(public(doc.clone()), doc);

        let openapi: serde_json::Value =
            serde_json::from_str(crate::openapi::merged_openapi()).unwrap();
        let schemas = &openapi["components"]["schemas"];
        assert_eq!(fields(&schemas["ApiKey"]["properties"]), fields(&doc));
        assert_eq!(fields(&schemas["PublicApiKey"]["properties"]), fields(&doc));
    }

    #[test]
    fn allow_all_models_is_shown_when_set() {
        let v = public(serde_json::json!({
            "key_hash": "h", "allow_all_models": true, "allowed_model_ids": []
        }));
        assert_eq!(v["allow_all_models"], true);
        assert_eq!(v["allowed_model_ids"], serde_json::json!([]));
        assert!(public(serde_json::json!({"key_hash": "h"}))
            .get("allow_all_models")
            .is_none());
    }
}
