//! The concrete snapshot shape for aisix — one table per entity kind.
//!
//! The etcd watch supervisor builds a fresh [`AisixSnapshot`] on every
//! coherent rebuild (compaction, initial load) and atomically swaps it into
//! a [`SnapshotHandle<AisixSnapshot>`]. The data plane only sees the handle.

use super::a2a_agent::A2aAgent;
use super::apikey::ApiKey;
use super::budget::{Budget, BudgetPolicy};
use super::cache_policy::CachePolicy;
use super::claim_mapping::ClaimMapping;
use super::guardrail::{Guardrail, GuardrailAttachment};
use super::id_signing_key::IdSigningKey;
use super::mcp_auth_settings::McpAuthSettings;
use super::mcp_policy::McpPolicy;
use super::mcp_server::McpServer;
use super::model::Model;
use super::observability_exporter::ObservabilityExporter;
use super::oidc_provider::OidcProvider;
use super::passthrough_route::PassthroughRoute;
use super::pricing::Pricing;
use super::provider_key::ProviderKey;
use super::rate_limit_policy::RateLimitPolicy;
use super::secret_store::SecretStore;
use super::team::Team;
use super::usage_accounting::UsageAccounting;
use super::user::User;
use crate::resource::ResourceEntry;
use crate::snapshot::ResourceTable;
use std::sync::Arc;

/// Composite of every typed [`ResourceTable`] the gateway reads on the hot
/// path. Cheap to construct empty; populated by the loader.
///
/// A clone shares every table with the original, so a change to one kind
/// copies that kind's index alone. Change a clone through
/// [`Arc::make_mut`]: inserting through the shared table would change the
/// published snapshot too.
#[derive(Debug, Default, Clone)]
pub struct AisixSnapshot {
    pub models: Arc<ResourceTable<Model>>,
    pub apikeys: Arc<ResourceTable<ApiKey>>,
    pub provider_keys: Arc<ResourceTable<ProviderKey>>,
    pub guardrails: Arc<ResourceTable<Guardrail>>,
    /// Attachment rows: `/aisix/<env>/guardrail_attachments/<uuid>`.
    /// Each row binds a guardrail definition to a scope (env / model /
    /// mcp_server / api_key / team). `GuardrailIndex::build_from_snapshot` consumes
    /// both this table and `guardrails` to build the per-request resolver.
    pub guardrail_attachments: Arc<ResourceTable<GuardrailAttachment>>,
    /// Per-env cache policies. Stage 2 honors only the existence of an
    /// enabled row to gate the cache; Stage 3 will parse `applies_to`
    /// + per-policy `ttl_seconds`. See `aisix-core::CachePolicy`.
    pub cache_policies: Arc<ResourceTable<CachePolicy>>,
    /// Per-env observability exporters. Each enabled row receives a
    /// fan-out POST per chat completion (see `aisix-obs::OtlpHttpFanOut`).
    pub observability_exporters: Arc<ResourceTable<ObservabilityExporter>>,
    pub rate_limit_policies: Arc<ResourceTable<RateLimitPolicy>>,
    /// Registered upstream MCP servers: `/aisix/<env>/mcp_servers/<uuid>`. The
    /// MCP gateway endpoint aggregates each enabled server's tools and routes
    /// tool calls back to the owning server.
    pub mcp_servers: Arc<ResourceTable<McpServer>>,
    /// MCP access policies: `/aisix/<env>/mcp_policies/<uuid>`. Environment-
    /// default and team-scoped rows the MCP gateway endpoint combines with
    /// each caller key's `mcp_access` block into the per-request tool ACL.
    pub mcp_policies: Arc<ResourceTable<McpPolicy>>,
    /// Registered upstream A2A agents: `/aisix/<env>/a2a_agents/<uuid>`. The
    /// A2A gateway endpoint fronts each enabled agent, forwarding JSON-RPC
    /// requests to it and serving its card with URLs rewritten to the gateway.
    pub a2a_agents: Arc<ResourceTable<A2aAgent>>,
    /// Trusted external identity providers for inbound JWT authentication:
    /// `/aisix/<env>/oidc_providers/<uuid>`. The proxy auth path matches a
    /// JWT bearer's `iss` against these rows and, on success, binds the
    /// request to the API key whose `jwt_subject` equals the token's
    /// identity claim.
    pub oidc_providers: Arc<ResourceTable<OidcProvider>>,
    /// Claim-mapping rules: `/aisix/<env>/claim_mappings/<uuid>`. When a
    /// verified JWT's subject binds to no API key directly, the enabled
    /// rules for the matched trust provider are evaluated in priority
    /// order and the first match selects the key the request runs as.
    pub claim_mappings: Arc<ResourceTable<ClaimMapping>>,
    /// Explicit passthrough bindings: `/aisix/<env>/passthrough_routes/<uuid>`.
    /// Each row maps a gateway entry (path prefix and/or inbound `Host`) to
    /// one upstream target with its own auth and credential handling; the
    /// proxy matches them after the typed routes (path) or before them
    /// (foreign `Host`).
    pub passthrough_routes: Arc<ResourceTable<PassthroughRoute>>,
    /// The environment's inbound MCP OAuth discovery identity:
    /// `/aisix/<env>/mcp_auth_settings/<env-uuid>` — a singleton row
    /// (cp-api keys it by the environment id). Together with at least
    /// one enabled `oidc_providers` row it activates the `/mcp`
    /// RFC 9728 discovery surface (AISIX-Cloud#1143).
    pub mcp_auth_settings: Arc<ResourceTable<McpAuthSettings>>,
    /// The environment's own pricing documents:
    /// `/aisix/<env>/pricing/<uuid>`. Indexed by `key`, and consulted
    /// before [`AisixSnapshot::global_pricing`] so an organization can
    /// override a catalog price.
    pub pricing: Arc<ResourceTable<Pricing>>,
    /// The shared pricing catalog: `/aisix/global/pricing/<uuid>` — the
    /// one collection the gateway reads from outside its own environment
    /// prefix, and the only kind accepted there.
    pub global_pricing: Arc<ResourceTable<Pricing>>,
    /// Team display names: `/aisix/<env>/teams/<team-id>`, keyed by the
    /// id API keys carry in `team_id`. Read only to label telemetry —
    /// see [`KeyOwnerNames`].
    pub teams: Arc<ResourceTable<Team>>,
    /// Member display names: `/aisix/<env>/users/<user-id>`, keyed by the
    /// id API keys carry in `user_id`. Read only to label telemetry —
    /// see [`KeyOwnerNames`].
    pub users: Arc<ResourceTable<User>>,
    /// Hard-stop budgets that apply in the environment:
    /// `/aisix/<env>/budgets/<budget-id>`. The proxy decides every
    /// request's budget locally from these rows.
    pub budgets: Arc<ResourceTable<Budget>>,
    /// What budgeted traffic does while usage cannot reach the control
    /// plane: `/aisix/<env>/budget_policy/<env-id>` — a singleton row.
    pub budget_policy: Arc<ResourceTable<BudgetPolicy>>,
    /// How estimated usage counts: `/aisix/<env>/usage_accounting/<env-id>`
    /// — a singleton row the control plane writes only while its switch is
    /// on. Read through [`AisixSnapshot::excludes_estimated_usage`].
    pub usage_accounting: Arc<ResourceTable<UsageAccounting>>,
    /// The secret ids on the files, batches, fine-tuning and videos surfaces are
    /// signed with: `/aisix/<env>/id_signing_key/<env-id>` — a singleton
    /// row.
    pub id_signing_key: Arc<ResourceTable<IdSigningKey>>,
    /// External stores the `$secret://` references in the other tables
    /// name: `/aisix/<env>/secret_stores/<uuid>`.
    pub secret_stores: Arc<ResourceTable<SecretStore>>,
}

impl AisixSnapshot {
    pub fn new() -> Self {
        Self::default()
    }

    /// Convenience: total entry count across all tables. Handy for debug /
    /// readiness checks.
    pub fn total_entries(&self) -> usize {
        self.models.len()
            + self.apikeys.len()
            + self.provider_keys.len()
            + self.guardrails.len()
            + self.guardrail_attachments.len()
            + self.cache_policies.len()
            + self.observability_exporters.len()
            + self.rate_limit_policies.len()
            + self.mcp_servers.len()
            + self.mcp_policies.len()
            + self.a2a_agents.len()
            + self.oidc_providers.len()
            + self.claim_mappings.len()
            + self.passthrough_routes.len()
            + self.mcp_auth_settings.len()
            + self.pricing.len()
            + self.global_pricing.len()
            + self.teams.len()
            + self.users.len()
            + self.budgets.len()
            + self.budget_policy.len()
            + self.usage_accounting.len()
            + self.id_signing_key.len()
            + self.secret_stores.len()
    }

    /// Whether estimated usage is kept out of token rate limits. Two rows
    /// can only be a stale key; either one switching it on wins.
    pub fn excludes_estimated_usage(&self) -> bool {
        self.usage_accounting
            .any(|e| e.value.exclude_estimated_usage)
    }
}

/// The team and member documents an API key's `team_id` / `user_id` name,
/// resolved once per request from the snapshot the request authenticated
/// against.
///
/// The ONE resolution every telemetry label and every gauge-liveness check
/// goes through: a label minted from one rule and judged live by another
/// would retire live series or keep dead ones. Holds the rows rather than
/// copies of their names, so resolving costs two map reads and no
/// allocation.
#[derive(Debug, Clone, Default)]
pub struct KeyOwnerNames {
    team: Option<Arc<ResourceEntry<Team>>>,
    user: Option<Arc<ResourceEntry<User>>>,
}

impl KeyOwnerNames {
    pub fn resolve(snap: &AisixSnapshot, key: &ApiKey) -> Self {
        Self {
            team: key
                .team_id
                .as_deref()
                .and_then(|id| snap.teams.get_by_id(id)),
            user: key
                .user_id
                .as_deref()
                .and_then(|id| snap.users.get_by_id(id)),
        }
    }

    /// The team's display name; `None` when the key names no team, no
    /// `teams` document exists for it, or the document's name is empty.
    pub fn team_name(&self) -> Option<&str> {
        self.team
            .as_ref()
            .map(|e| e.value.name.as_str())
            .filter(|n| !n.is_empty())
    }

    /// The member's display name. A `users` document for the key's
    /// `user_id` is authoritative — an empty name there is unresolved, not
    /// a reason to read the key. Only when no such document exists does the
    /// key's own inline `user_name` apply, which is what a resources file
    /// and a control plane that has not projected `users` yet provide.
    pub fn user_name<'a>(&'a self, key: &'a ApiKey) -> Option<&'a str> {
        match &self.user {
            Some(e) => Some(e.value.name.as_str()).filter(|n| !n.is_empty()),
            None => key.user_name.as_deref().filter(|n| !n.is_empty()),
        }
    }

    /// The cost-attribution tags a request takes from documents: per tag
    /// key, the key's own value, else the team's, else the member's
    /// ([`crate::models::effective_tags`]). Only the key's own `team_id` /
    /// `user_id` count. A JWT request overrides these per key with its
    /// provider's `tag_claims`.
    pub fn effective_tags(&self, key: &ApiKey) -> crate::models::Tags {
        crate::models::effective_tags(
            &key.tags,
            self.team.as_ref().map(|e| &e.value.tags),
            self.user.as_ref().map(|e| &e.value.tags),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::ResourceEntry;

    fn sample_model() -> Model {
        serde_json::from_str(
            r#"{
              "display_name": "my-gpt4",
              "provider": "openai",
              "model_name": "gpt-4o",
              "provider_key_id": "11111111-1111-1111-1111-111111111111"
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn owner_names_resolve_from_the_named_documents() {
        let snap = AisixSnapshot::new();
        let key = |json: &str| serde_json::from_str::<ApiKey>(json).unwrap();
        let named = |name: &str| Team {
            name: name.into(),
            tags: Default::default(),
            runtime_id: String::new(),
        };
        snap.teams
            .insert(ResourceEntry::new("t-1", named("Platform"), 1));
        snap.teams
            .insert(ResourceEntry::new("t-empty", named(""), 1));
        snap.users.insert(ResourceEntry::new(
            "u-1",
            User {
                name: "Alice".into(),
                tags: Default::default(),
                runtime_id: String::new(),
            },
            1,
        ));
        snap.users.insert(ResourceEntry::new(
            "u-empty",
            User {
                name: String::new(),
                tags: Default::default(),
                runtime_id: String::new(),
            },
            1,
        ));

        let k = key(r#"{"key_hash":"h","team_id":"t-1","user_id":"u-1","user_name":"inline"}"#);
        let owner = KeyOwnerNames::resolve(&snap, &k);
        assert_eq!(owner.team_name(), Some("Platform"));
        // The users document wins over the key's own copy.
        assert_eq!(owner.user_name(&k), Some("Alice"));

        // No document: the inline name is the fallback; no team name.
        let k = key(r#"{"key_hash":"h","team_id":"t-x","user_id":"u-x","user_name":"inline"}"#);
        let owner = KeyOwnerNames::resolve(&snap, &k);
        assert_eq!(owner.team_name(), None);
        assert_eq!(owner.user_name(&k), Some("inline"));

        // An empty name in a document is unresolved — not a reason to
        // fall back to the key.
        let k =
            key(r#"{"key_hash":"h","team_id":"t-empty","user_id":"u-empty","user_name":"inline"}"#);
        let owner = KeyOwnerNames::resolve(&snap, &k);
        assert_eq!(owner.team_name(), None);
        assert_eq!(owner.user_name(&k), None);
    }

    fn sample_apikey() -> ApiKey {
        serde_json::from_str(r#"{"key_hash": "91ed2dbc407561556f3e7be98ba0bd2a57986d6a868c482d867d19c6d40d201c", "allowed_models": ["my-gpt4"]}"#)
            .unwrap()
    }

    fn sample_provider_key() -> ProviderKey {
        serde_json::from_str(r#"{"display_name":"openai-prod","api_key":"sk-prod"}"#).unwrap()
    }

    #[test]
    fn empty_snapshot_has_no_entries() {
        let s = AisixSnapshot::new();
        assert_eq!(s.total_entries(), 0);
        assert!(s.models.is_empty());
        assert!(s.apikeys.is_empty());
        assert!(s.provider_keys.is_empty());
    }

    #[test]
    fn all_three_tables_are_independent() {
        let s = AisixSnapshot::new();
        s.models
            .insert(ResourceEntry::new("m-1", sample_model(), 1));
        s.apikeys
            .insert(ResourceEntry::new("k-1", sample_apikey(), 1));
        s.provider_keys
            .insert(ResourceEntry::new("pk-1", sample_provider_key(), 1));

        assert_eq!(s.total_entries(), 3);
        assert_eq!(s.models.get_by_name("my-gpt4").unwrap().id, "m-1");
        assert_eq!(
            // Snapshot's by_name index for ApiKey is keyed by key_hash
            // (§9A.7B.4) — the SHA-256 of the bearer plaintext.
            s.apikeys
                .get_by_name("91ed2dbc407561556f3e7be98ba0bd2a57986d6a868c482d867d19c6d40d201c")
                .unwrap()
                .id,
            "k-1",
        );
        assert_eq!(
            s.provider_keys.get_by_name("openai-prod").unwrap().id,
            "pk-1",
        );
    }
}
