//! The downstream-facing MCP gateway endpoint.
//!
//! [`McpGateway`] makes AISIX look like a single MCP server to a downstream
//! agent while fronting N registered upstream servers (each an [`McpBridge`]).
//! It is the other half of the dual role: an MCP *client* to each upstream
//! (via [`crate::RmcpBridge`]) and an MCP *server* to the agent (this type,
//! served over Streamable HTTP by [`streamable_http_service`]).
//!
//! Two operations, mirroring the upstream surface:
//! - `tools/list` fans out across every upstream and returns one aggregated
//!   list, each tool namespaced `server<SEP>tool`. An upstream that fails to
//!   list is skipped (its tools are simply absent), so one bad upstream does
//!   not blind the agent to the rest.
//! - `tools/call` strips the namespace prefix and routes to the owning
//!   upstream.
//!
//! A gateway may instead be **scoped** to a single upstream
//! ([`McpGateway::from_snapshot_scoped`], mounted at `/mcp/{server}`): it then
//! serves that server's tools under their original, un-namespaced names while
//! ACL decisions keep evaluating the namespaced form.
//!
//! The aggregator holds no per-session state, so governance never depends on
//! a transport session — which keeps it aligned with the stateless direction
//! of the MCP 2026-07-28 revision. Its only per-request state is the
//! [`ToolsListCounts`] slot a `tools/list` fills in for the mount's access
//! log, and a gateway is built per request.
//!
//! Wiring this endpoint behind the gateway's auth / per-tool ACL / quota /
//! observability pipeline (and sourcing upstreams from the resource snapshot)
//! is the next step; this type takes an explicit set of upstreams and is not
//! yet mounted on any production listener.

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rmcp::model::{
    CacheScope, CallToolRequestParams, CallToolResponse, CallToolResult, CompleteRequestParams,
    CompleteResult, ContentBlock, ErrorData, ListPromptsResult, ListResourceTemplatesResult,
    ListResourcesResult, ListToolsResult, PaginatedRequestParams, ProtocolVersion,
    ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{RoleServer, ServerHandler};

use aisix_core::models::{
    ApiKey, LiveMcpServerIndex, McpPolicy, McpPolicyScope, McpServerAllowlist, McpServerIndex,
    McpServerType, McpToolRef,
};
use aisix_core::{AisixSnapshot, ResourceEntry};

use crate::bridge::{
    forwarded_client_headers, upstream_from_mcp_server, CallerCredentials, EphemeralBridge,
    McpAuth, McpBridge,
};
use crate::error::{
    McpError, TokenExchangeError, TokenExchangeFailure, ToolCallFailure, UserOAuthError,
    UserOAuthFailure,
};
use crate::openapi::OpenApiBridge;

/// Separator between an upstream server's registered name and a tool name in
/// the aggregated namespace, e.g. `github__create_issue`. Server names must
/// not contain it; tool names may (we split on the first occurrence).
pub const TOOL_NAMESPACE_SEPARATOR: &str = "__";

/// Every protocol version `/mcp` serves, oldest first: the Streamable HTTP
/// generations (`2025-03-26` onward) plus the stateless `2026-07-28`
/// revision. The single source of truth for `initialize` negotiation,
/// `server/discover`, and the proxy layer's `MCP-Protocol-Version` header
/// gate — one list so the three can never drift.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[ProtocolVersion] = &[
    ProtocolVersion::V_2025_03_26,
    ProtocolVersion::V_2025_06_18,
    ProtocolVersion::V_2025_11_25,
    ProtocolVersion::V_2026_07_28,
];

/// [`SUPPORTED_PROTOCOL_VERSIONS`] as plain strings, for callers that gate on
/// the `MCP-Protocol-Version` HTTP header without depending on rmcp types
/// (the proxy layer). Kept in lockstep by `supported_version_lists_agree`.
pub const SUPPORTED_PROTOCOL_VERSION_NAMES: &[&str] =
    &["2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28"];

/// One registered upstream: its gateway-facing name and the live bridge to it.
struct NamedUpstream {
    name: String,
    bridge: Arc<dyn McpBridge>,
}

/// Whether the MCP service takes `body` for a `tools/call`.
pub fn reads_as_tool_call(body: &[u8]) -> bool {
    matches!(
        serde_json::from_slice(body),
        Ok(rmcp::model::ClientJsonRpcMessage::Request(request))
            if matches!(request.request, rmcp::model::ClientRequest::CallToolRequest(_))
    )
}

/// Strip `server`'s namespace prefix from `name`: `Some(bare)` when `name`
/// is `<server>__<bare>`, `None` otherwise. The one primitive both the
/// scoped gateway and the proxy's attribution peek use to interpret a tool
/// name on `/mcp/{server}`, so the two can never drift. The server name
/// rule excludes `__` and a trailing `_`, so for any valid `server` this
/// returns `Some(bare)` exactly when `split_once("__")` yields
/// `(server, bare)`.
pub fn strip_server_prefix<'a>(server: &str, name: &'a str) -> Option<&'a str> {
    name.strip_prefix(server)
        .and_then(|rest| rest.strip_prefix(TOOL_NAMESPACE_SEPARATOR))
}

/// Which tools a gateway instance may expose and call, in the namespaced
/// `<server>__<tool>` form. Built per request from the caller's API key and
/// the environment's / the key's team's MCP access policies, so MCP tool
/// access is governed by the same key object as LLM access.
///
/// Three layers of identical shape contribute: the environment policy, the
/// key's team policy, and the key's own `mcp_access` block. A tool is
/// permitted only when **every present** allow layer admits it and **no**
/// deny pattern matches it — allow intersects, deny unions, and no layer can
/// widen what another one already narrowed. A layer that is absent or
/// disabled contributes nothing; with no allow layer at all the ACL grants
/// nothing, so MCP access is always granted explicitly.
///
/// Each side of each layer is written EITHER as `<server>__<tool>` name
/// patterns or as `{server_id, tool}` entries naming the server by resource
/// id ([`McpToolRef`]); the id spelling wins for the side that carries it.
/// The two decide the same question, so the ACL keeps a resolved
/// name → id index of the registered servers and evaluates whichever
/// spelling a layer used against the one tool name the caller addressed.
#[derive(Clone)]
pub struct ToolAcl {
    /// Conjunctive allow layers: a tool must match every layer.
    allow: Vec<AllowLayer>,
    /// Deny rules; any match rejects the tool, overriding every allow
    /// layer.
    deny: Vec<DenyRule>,
    /// The registered servers this ACL resolves ids against, as of the
    /// snapshot it was built from. Only [`ToolAcl::resolve`] populates it;
    /// [`ToolAcl::allow_all`] and [`ToolAcl::from_allowed`] leave it empty.
    ///
    /// An id-form layer on an ACL without it resolves nothing and so
    /// admits nothing — fail-closed, but indistinguishable from a grant
    /// that is simply empty. That used to be unreachable, because only
    /// `resolve` could produce an id-form layer;
    /// [`ToolAcl::narrowed_to_allowlist`] can now append one to any ACL,
    /// so the pairing is asserted there instead.
    servers: Arc<McpServerIndex>,
    /// Whether any layer here came from actual configuration, as opposed to
    /// the deny-by-default empty layer [`ToolAcl::resolve`] falls back to.
    /// Read only by [`ToolAcl::has_grant`], to tell the two reasons an empty
    /// `tools/list` can have apart.
    granted: bool,
}

#[derive(Clone)]
enum AllowLayer {
    /// The layer admits every tool.
    All,
    /// The layer admits tools matching any of these single-`*` glob patterns.
    Patterns(Vec<String>),
    /// The layer admits tools named by server id plus a tool-name glob. An
    /// empty list admits nothing, exactly as an empty pattern list does.
    Refs(Vec<McpToolRef>),
}

/// One deny entry, in whichever spelling its layer used.
#[derive(Clone)]
enum DenyRule {
    Pattern(String),
    Ref(McpToolRef),
}

/// Whether `entry` names the tool the caller addressed, which
/// [`McpServerIndex::address`] has resolved to `(server id, bare tool)`.
///
/// The server half is compared as an exact id, never glob-matched: a
/// registered name may legally contain a `*`, so pasting the resolved name
/// into a pattern would let one server's grant reach another's tools.
fn ref_matches(entry: &McpToolRef, addressed: Option<(&str, &str)>) -> bool {
    let Some((server_id, tool)) = addressed else {
        return false;
    };
    entry.server_id == server_id && aisix_core::wildcard::wildcard_matches(&entry.tool, tool)
}

impl AllowLayer {
    /// A bare `"*"` entry is folded into [`AllowLayer::All`]; every other
    /// list stays a pattern set (including the empty list, which admits
    /// nothing).
    fn from_patterns(patterns: &[String]) -> Self {
        if patterns.iter().any(|p| p == "*") {
            Self::All
        } else {
            Self::Patterns(patterns.to_vec())
        }
    }

    /// The layer for one `allow` / `allow_ids` pair: the id spelling decides
    /// whenever it is present, an empty array included.
    fn from_sides(patterns: &[String], ids: Option<&Vec<McpToolRef>>) -> Self {
        match ids {
            Some(refs) => Self::Refs(refs.clone()),
            None => Self::from_patterns(patterns),
        }
    }

    fn admits(&self, namespaced_tool: &str, addressed: Option<(&str, &str)>) -> bool {
        match self {
            Self::All => true,
            Self::Patterns(patterns) => patterns
                .iter()
                .any(|p| aisix_core::wildcard::wildcard_matches(p, namespaced_tool)),
            Self::Refs(refs) => refs.iter().any(|r| ref_matches(r, addressed)),
        }
    }
}

impl DenyRule {
    /// The deny rules for one `deny` / `deny_ids` pair, in the spelling the
    /// layer used.
    fn from_sides(patterns: &[String], ids: Option<&Vec<McpToolRef>>) -> Vec<Self> {
        match ids {
            Some(refs) => refs.iter().cloned().map(Self::Ref).collect(),
            None => patterns.iter().cloned().map(Self::Pattern).collect(),
        }
    }

    fn matches(&self, namespaced_tool: &str, addressed: Option<(&str, &str)>) -> bool {
        match self {
            Self::Pattern(p) => aisix_core::wildcard::wildcard_matches(p, namespaced_tool),
            Self::Ref(r) => ref_matches(r, addressed),
        }
    }
}

impl ToolAcl {
    /// The unrestricted ACL — every aggregated tool is exposed. Gateways
    /// start here until scoped with [`McpGateway::with_tool_acl`].
    fn allow_all() -> Self {
        Self {
            allow: vec![AllowLayer::All],
            deny: Vec::new(),
            servers: Arc::new(McpServerIndex::default()),
            granted: true,
        }
    }

    /// Narrow this ACL to the tools of the allowlisted servers, as an
    /// additional conjunctive allow layer: the result permits a tool only
    /// if the ACL already did AND the tool belongs to one of them.
    ///
    /// Used for anonymous callers (AISIX-Cloud#1313), whose configured
    /// server allowlist is a ceiling on the bound principal rather than
    /// just an entry gate. Expressing it as a layer — instead of
    /// filtering `tools/list` at the endpoint — is what makes the
    /// aggregated and scoped endpoints agree: `permits` is the single
    /// point both listing and calling go through, and it evaluates the
    /// namespaced form on either endpoint.
    ///
    /// Either spelling of the allowlist becomes the layer it already has:
    /// names become `<server>__*` patterns, ids become `{server_id, tool:
    /// "*"}` entries resolved against this ACL's server index. An empty
    /// allowlist admits nothing under both, which is exactly right: an
    /// anonymous principal with no listed server has no tools.
    pub fn narrowed_to_allowlist(mut self, allowlist: &McpServerAllowlist) -> Self {
        self.allow.push(match allowlist {
            // Built directly rather than via `from_patterns`: every entry
            // here is `<server>__*`, never a bare `*`, so the
            // all-admitting fold that helper performs must not apply.
            McpServerAllowlist::Names(names) => AllowLayer::Patterns(
                names
                    .iter()
                    .map(|s| format!("{s}{TOOL_NAMESPACE_SEPARATOR}*"))
                    .collect(),
            ),
            McpServerAllowlist::Ids(ids) => {
                debug_assert!(
                    ids.is_empty() || !self.servers.is_empty(),
                    "an id-spelled ceiling resolves through the index only \
                     `ToolAcl::resolve` builds; laid over an ACL without one it \
                     admits nothing at all"
                );
                AllowLayer::Refs(
                    ids.iter()
                        .map(|id| McpToolRef {
                            server_id: id.clone(),
                            tool: "*".to_string(),
                        })
                        .collect(),
                )
            }
        });
        self
    }

    /// Build a single-layer ACL from one allow list: an empty list grants no
    /// tools, a list containing `"*"` grants all, otherwise the listed
    /// patterns are matched as single-`*` globs (see [`ToolAcl::permits`]).
    /// No deny side — any caller serving external traffic resolves the full
    /// layered ACL with [`ToolAcl::resolve`] instead.
    pub fn from_allowed(allowed: Option<&[String]>) -> Self {
        Self {
            allow: vec![AllowLayer::from_patterns(allowed.unwrap_or(&[]))],
            deny: Vec::new(),
            servers: Arc::new(McpServerIndex::default()),
            granted: true,
        }
    }

    /// Resolve the effective ACL for `key` from the `mcp_policies` in
    /// `snapshot`.
    ///
    /// Up to three layers apply, each an `allow`/`deny` pair: the
    /// environment policy, the key's team policy, and the key's own
    /// `mcp_access` block. Allow sides intersect (a layer can only narrow
    /// what the others left), deny sides union and always win. A layer that
    /// is absent — no row, a disabled row, or no `mcp_access` block —
    /// contributes neither side.
    ///
    /// Each layer writes each of its two sides either as `<server>__<tool>`
    /// name patterns or as `{server_id, tool}` entries; a side that carries
    /// the id spelling is decided by it alone, an empty array included. The
    /// two spellings mix freely across layers and across the two sides of
    /// one layer, because every layer is resolved against the same
    /// addressed tool.
    ///
    /// With no allow layer at all the ACL grants nothing: MCP access is
    /// granted explicitly, never by the absence of configuration.
    pub fn resolve(snapshot: &AisixSnapshot, servers: &LiveMcpServerIndex, key: &ApiKey) -> Self {
        // Grant side: pick the governing row per scope deterministically
        // (lowest id wins) so a duplicated row — the writer enforces
        // uniqueness — can only ever produce a stable outcome. Deny side:
        // union across EVERY enabled row that applies to this key, so a
        // deny pattern can never disappear by losing a duplicate-row
        // tie-break.
        let mut env_policy: Option<Arc<ResourceEntry<McpPolicy>>> = None;
        let mut team_policy: Option<Arc<ResourceEntry<McpPolicy>>> = None;
        let mut deny: Vec<DenyRule> = Vec::new();
        for entry in snapshot.mcp_policies.entries() {
            if !entry.value.enabled {
                continue;
            }
            let slot = match entry.value.scope {
                McpPolicyScope::Env => &mut env_policy,
                McpPolicyScope::Team => {
                    let targets_key_team = key.team_id.is_some()
                        && key.team_id.as_deref() == entry.value.scope_ref.as_deref();
                    if !targets_key_team {
                        continue;
                    }
                    &mut team_policy
                }
            };
            deny.extend(DenyRule::from_sides(
                &entry.value.deny,
                entry.value.deny_ids.as_ref(),
            ));
            match slot {
                Some(current) if current.id <= entry.id => {}
                _ => *slot = Some(entry),
            }
        }

        let mut allow: Vec<AllowLayer> = Vec::new();
        for policy in [env_policy.as_ref(), team_policy.as_ref()]
            .into_iter()
            .flatten()
        {
            allow.push(AllowLayer::from_sides(
                &policy.value.allow,
                policy.value.allow_ids.as_ref(),
            ));
        }
        if let Some(access) = &key.mcp_access {
            allow.push(AllowLayer::from_sides(
                &access.allow,
                access.allow_ids.as_ref(),
            ));
            deny.extend(DenyRule::from_sides(&access.deny, access.deny_ids.as_ref()));
        }
        // Deny-by-default: an unconfigured key in an unconfigured
        // environment has no MCP access, rather than the empty conjunction's
        // "everything".
        let granted = !allow.is_empty();
        if allow.is_empty() {
            allow.push(AllowLayer::Patterns(Vec::new()));
        }
        Self {
            allow,
            deny,
            servers: servers.for_snapshot(snapshot),
            granted,
        }
    }

    /// Whether any MCP grant applies to this caller at all — an environment
    /// or team policy, or the key's own `mcp_access`. `false` means the ACL
    /// is the deny-by-default fallback, which is why an empty `tools/list`
    /// needs the two different explanations the `/mcp` mount logs.
    pub fn has_grant(&self) -> bool {
        self.granted
    }

    /// Whether this ACL can permit ANY tool of the registered server
    /// `name` (stored under `id`). Decided from the rules alone, before the
    /// server's tools are known: every allow layer must have an entry that
    /// could match a `<name>__…` tool or that names the server's id, and no
    /// deny may cover the whole server. Errs towards `true` only where a
    /// glob genuinely could match one of the server's tools.
    pub fn may_reach_server(&self, name: &str, id: &str) -> bool {
        let prefix = format!("{name}{TOOL_NAMESPACE_SEPARATOR}");
        let allowed = self.allow.iter().all(|layer| match layer {
            AllowLayer::All => true,
            AllowLayer::Patterns(patterns) => patterns
                .iter()
                .any(|p| pattern_may_match_prefix(p, &prefix)),
            AllowLayer::Refs(refs) => refs.iter().any(|r| r.server_id == id),
        });
        let denied = self.deny.iter().any(|rule| match rule {
            // A trailing-`*` glob whose head every `<name>__…` tool starts
            // with (`*`, `gh__*`, `g*`) covers the whole server.
            DenyRule::Pattern(p) => p
                .strip_suffix('*')
                .is_some_and(|head| !head.contains('*') && prefix.starts_with(head)),
            DenyRule::Ref(r) => r.server_id == id && r.tool == "*",
        });
        allowed && !denied
    }

    /// Whether `namespaced_tool` is permitted: every allow layer must admit
    /// it and no deny rule may match it. Name patterns are single-`*` globs:
    /// `"<server>__*"` covers every tool on that server, a pattern without a
    /// `*` matches exactly, and a bare `"*"` covers everything.
    ///
    /// An id-form entry is decided against the server the addressed tool
    /// actually belongs to: the `<server>__<tool>` name is split as it always
    /// was, the server half is resolved through the registered-server index,
    /// and the entry matches when its `server_id` equals that server's id and
    /// its `tool` glob covers the bare tool name. A tool naming no registered
    /// server, and an entry whose `server_id` names no registered server,
    /// therefore match no id-form entry at all — the fail-closed answer for
    /// an allow side, and one that leaves the layer's other entries intact.
    pub fn permits(&self, namespaced_tool: &str) -> bool {
        // Resolved once per decision and shared by both sides: with only
        // name patterns configured nothing reads it, and `address` is one
        // split plus one hash lookup when something does.
        let addressed = self.servers.address(namespaced_tool);
        self.allow
            .iter()
            .all(|layer| layer.admits(namespaced_tool, addressed))
            && !self
                .deny
                .iter()
                .any(|rule| rule.matches(namespaced_tool, addressed))
    }
}

/// Whether the single-`*` glob `pattern` can match some string that starts
/// with `prefix`, under the matching rule of
/// `aisix_core::wildcard::wildcard_matches`.
fn pattern_may_match_prefix(pattern: &str, prefix: &str) -> bool {
    let head = match pattern.find('*') {
        None => return pattern.starts_with(prefix),
        Some(star) if pattern[star + 1..].contains('*') => return false,
        Some(star) => &pattern[..star],
    };
    // A head at least as long as the prefix must start with it; a shorter
    // one only has to agree with it, and the `*` covers the rest.
    if head.len() >= prefix.len() {
        head.starts_with(prefix)
    } else {
        prefix.starts_with(head)
    }
}

/// What one `tools/list` produced, before and after the caller's ACL — the
/// only way an operator can tell an empty list caused by the ACL apart from
/// an upstream that has no tools.
#[derive(Clone, Copy, Debug)]
pub struct ToolsListCounts {
    /// Tools the upstreams returned, summed across them, before filtering.
    pub total: u32,
    /// Tools left after the caller's ACL filtered the list.
    pub returned: u32,
    /// Servers are registered, but none was asked: the caller's ACL reaches no
    /// tool of any of them, so `total` says nothing about them.
    pub none_reachable: bool,
}

/// The outcome of the tool call and whether a bridge began an upstream operation.
#[derive(Default)]
pub struct ToolCallTelemetry {
    failure: OnceLock<ToolCallFailure>,
    dispatched: AtomicBool,
}

impl ToolCallTelemetry {
    pub fn failure(&self) -> Option<&ToolCallFailure> {
        self.failure.get()
    }

    pub fn dispatched(&self) -> bool {
        self.dispatched.load(Ordering::Relaxed)
    }
}

tokio::task_local! {
    static TOOL_CALL: Arc<ToolCallTelemetry>;
}

pub(crate) fn note_tool_dispatch() {
    let _ = TOOL_CALL.try_with(|call| call.dispatched.store(true, Ordering::Relaxed));
}

pub(crate) fn note_tool_failure(failure: ToolCallFailure) {
    let _ = TOOL_CALL.try_with(|call| call.failure.set(failure));
}

/// Aggregates N upstream MCP servers behind one downstream MCP server surface.
/// Cheap to clone (the upstream set is shared); the Streamable HTTP transport
/// clones it per session.
#[derive(Clone)]
pub struct McpGateway {
    upstreams: Arc<[NamedUpstream]>,
    tool_acl: ToolAcl,
    /// The `tools/list` counts, written once by the handler and read by the
    /// mount when it emits the access log. Shared with every clone the
    /// transport makes. It holds the FIRST list a gateway served, which is
    /// the request's own only for a per-request gateway — the `/mcp` mount
    /// builds one from `*_for_request`; a gateway kept alive across requests
    /// (conformance server, tests) keeps the first numbers forever.
    tools_list: Arc<OnceLock<ToolsListCounts>>,
    /// See [`ToolsListCounts::none_reachable`].
    none_reachable: bool,
    /// The first token-exchange failure an upstream operation hit while
    /// serving the request, shared with every clone like `tools_list`. The
    /// single-server endpoint answers it with an HTTP status rather than
    /// inside a JSON-RPC result, where a client never looks for an
    /// authorization challenge.
    auth_failure: Arc<OnceLock<TokenExchangeError>>,
    /// The same, for an `oauth2_authorization_code` server: the HTTP status
    /// is where an MCP client looks for the sign-in challenge.
    user_oauth_failure: Arc<OnceLock<UserOAuthError>>,
    /// Why the `tools/call` this gateway served failed, shared with every clone
    /// like `tools_list`. Only the request's telemetry reads it; the caller's
    /// answer is whatever the handler returned.
    tool_call: Arc<ToolCallTelemetry>,
    /// See [`McpGateway::held_during_tool_call`].
    tool_call_hold: Arc<Mutex<Option<ToolCallHold>>>,
    /// When set, this gateway serves exactly one upstream under its **original**
    /// tool names: `tools/list` strips the `<server>__` namespace prefix and
    /// `tools/call` accepts both the bare and the prefixed form. ACL decisions
    /// still evaluate the namespaced form, so per-tool grants keep one meaning
    /// across the aggregated and the scoped endpoint.
    scoped: Option<Arc<ScopedServer>>,
}

type ToolCallHold = Arc<dyn std::any::Any + Send + Sync>;

/// The single-server scope of a gateway built by
/// [`McpGateway::from_snapshot_scoped`].
struct ScopedServer {
    /// The scoped upstream's registered name — the namespace every ACL check
    /// re-applies and the name `initialize` reports.
    name: String,
    /// Every **other** registered server name, enabled or not. A `tools/call`
    /// whose name is prefixed with one of these is a cross-server mistake and
    /// fails closed rather than being silently served as a bare name.
    /// Disabled servers stay reserved so this scope's callable name surface
    /// does not shift when another server's `enabled` flag is toggled.
    foreign: std::collections::HashSet<String>,
}

impl McpGateway {
    /// Build a gateway over the given `(server_name, bridge)` upstreams.
    /// Registration order is the order tools are listed in.
    ///
    /// A name may only register once: a duplicate is dropped (the first
    /// registration wins) with a warning, rather than silently shadowing the
    /// later one and emitting duplicate tool names on the wire. Server names
    /// must not contain [`TOOL_NAMESPACE_SEPARATOR`].
    ///
    /// The gateway is **unrestricted** (every tool permitted) until scoped
    /// with [`McpGateway::with_tool_acl`]. Any caller that serves external
    /// traffic MUST scope it to the caller's key — the proxy `/mcp` mount is
    /// the single enforcement point and always does, via [`ToolAcl::resolve`].
    pub fn new(upstreams: impl IntoIterator<Item = (String, Arc<dyn McpBridge>)>) -> Self {
        let mut seen = std::collections::HashSet::new();
        let mut deduped = Vec::new();
        for (name, bridge) in upstreams {
            debug_assert!(
                !name.contains(TOOL_NAMESPACE_SEPARATOR),
                "upstream server name `{name}` must not contain the namespace \
                 separator `{TOOL_NAMESPACE_SEPARATOR}`"
            );
            if !seen.insert(name.clone()) {
                tracing::warn!(
                    upstream = %name,
                    "duplicate MCP upstream name; keeping the first registration, dropping this one"
                );
                continue;
            }
            deduped.push(NamedUpstream { name, bridge });
        }
        Self {
            upstreams: deduped.into(),
            tool_acl: ToolAcl::allow_all(),
            scoped: None,
            tools_list: Arc::new(OnceLock::new()),
            none_reachable: false,
            auth_failure: Arc::new(OnceLock::new()),
            user_oauth_failure: Arc::new(OnceLock::new()),
            tool_call: Arc::new(ToolCallTelemetry::default()),
            tool_call_hold: Arc::default(),
        }
    }

    /// Keep `hold` until the one `tools/call` this gateway serves has ended
    /// upstream. The transport runs a call on its own task, which outlives a
    /// caller that hangs up, so whatever the caller's request holds for the
    /// call would otherwise be released while the call is still going on.
    pub fn held_during_tool_call(self, hold: ToolCallHold) -> Self {
        *self
            .tool_call_hold
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(hold);
        self
    }

    /// Scope this gateway to a per-tool [`ToolAcl`]: `tools/list` returns only
    /// permitted tools and `tools/call` rejects the rest. The mount builds this
    /// from the caller's API key.
    pub fn with_tool_acl(mut self, acl: ToolAcl) -> Self {
        self.tool_acl = acl;
        self
    }

    /// Handle on this request's [`ToolsListCounts`], for the mount to read
    /// after the transport has run the handler. Clone it BEFORE handing the
    /// gateway to [`streamable_http_service`] — the slot is shared with every
    /// clone the transport makes, so the counts the handler writes are
    /// visible through this handle. Only meaningful on a gateway built per
    /// request ([`McpGateway::from_snapshot_for_request`] and its scoped
    /// twin); the slot is written once for the life of the gateway.
    pub fn tools_list_counts(&self) -> Arc<OnceLock<ToolsListCounts>> {
        self.tools_list.clone()
    }

    /// Handle on the first token-exchange failure this gateway hit, read by
    /// the mount after the transport ran — cloned out the same way as
    /// [`McpGateway::tools_list_counts`].
    pub fn token_exchange_failure(&self) -> Arc<OnceLock<TokenExchangeError>> {
        self.auth_failure.clone()
    }

    /// Handle on the first per-user OAuth failure this gateway hit, cloned
    /// out the same way as [`McpGateway::token_exchange_failure`].
    pub fn user_oauth_failure(&self) -> Arc<OnceLock<UserOAuthError>> {
        self.user_oauth_failure.clone()
    }

    /// Handle on the dispatch and outcome of this gateway's `tools/call`, cloned out
    /// the same way as [`McpGateway::token_exchange_failure`].
    pub fn tool_call_telemetry(&self) -> Arc<ToolCallTelemetry> {
        self.tool_call.clone()
    }

    /// Whether the single upstream of a scoped gateway can be called for this
    /// caller with the token it has, checked before any MCP message is served
    /// for the same reason as [`McpGateway::preflight_upstream_auth`].
    pub async fn preflight_user_oauth(&self) -> Option<UserOAuthFailure> {
        self.scoped.as_ref()?;
        let upstream = self.upstreams.first()?;
        match upstream.bridge.preflight_auth().await {
            Err(McpError::UserOAuth(error)) => Some(error.failure),
            _ => None,
        }
    }

    /// Run, before any MCP message is served, the token exchange the single
    /// upstream of a scoped gateway needs for this caller (an
    /// `oauth2_token_exchange` server). The `initialize` handshake never
    /// reaches an upstream otherwise, and a client decides whether to sign
    /// in from how its first request is answered. Other auth types, and the
    /// aggregated gateway, pass without contacting anything.
    pub async fn preflight_upstream_auth(&self) -> Option<TokenExchangeFailure> {
        self.scoped.as_ref()?;
        let upstream = self.upstreams.first()?;
        match upstream.bridge.preflight_auth().await {
            Err(McpError::TokenExchange(error)) => Some(error.failure),
            _ => None,
        }
    }

    fn note_auth_failure(&self, error: &McpError) {
        match error {
            McpError::TokenExchange(error) => {
                let _ = self.auth_failure.set(error.clone());
            }
            McpError::UserOAuth(error) => {
                let _ = self.user_oauth_failure.set(error.clone());
            }
            _ => {}
        }
    }

    /// Build a gateway whose upstreams are the **enabled** `mcp_servers` in the
    /// snapshot: a `type: mcp` server is reached through an [`EphemeralBridge`]
    /// (connect per request), a `type: openapi` server through an
    /// [`OpenApiBridge`] that serves tools generated from its spec. Disabled
    /// servers are skipped, and so is a row whose name currently resolves to
    /// another row. Servers are ordered by name, so that every gateway lists
    /// the same tools in the same order: clients key prompt caches on it.
    pub fn from_snapshot(snapshot: &AisixSnapshot) -> Self {
        Self::from_snapshot_for_request(
            snapshot,
            None,
            &CallerCredentials::default(),
            ToolAcl::allow_all(),
        )
    }

    /// [`McpGateway::from_snapshot`], additionally forwarding the inbound
    /// request's headers to every registered server whose
    /// `forward_client_headers` admits them.
    ///
    /// Separate from the plain constructor because the headers are a
    /// property of the REQUEST, not of the snapshot: the `/mcp` handler
    /// builds a gateway per request and is the only place that holds them.
    /// `None` forwards nothing, which is what every server does by
    /// default. `caller` carries the agent's own credentials to the
    /// `oauth_delegate` and `oauth2_token_exchange` servers — only to those
    /// `acl` (the caller's tool ACL, which also scopes the gateway) can
    /// reach. Any other server is left out: none of its tools could be listed
    /// or called, and asking it would only make the caller wait for it.
    pub fn from_snapshot_for_request(
        snapshot: &AisixSnapshot,
        client_headers: Option<&http::HeaderMap>,
        caller: &CallerCredentials,
        acl: ToolAcl,
    ) -> Self {
        crate::openapi::sweep_tool_cache(&snapshot.mcp_servers);
        let mut any_enabled = false;
        let mut servers = snapshot.mcp_servers.entries();
        servers.sort_by(|a, b| (&a.value.name, &a.id).cmp(&(&b.value.name, &b.id)));
        let upstreams = servers
            .into_iter()
            .filter(|entry| {
                // Access, limits and guardrails resolve a name to one row, so
                // a second row under the same name is never dispatched to.
                entry.value.enabled
                    && snapshot
                        .mcp_servers
                        .get_by_name(&entry.value.name)
                        .is_some_and(|current| current.id == entry.id)
            })
            .inspect(|_| any_enabled = true)
            .filter(|entry| acl.may_reach_server(&entry.value.name, &entry.id))
            .map(|entry| {
                // Here, not inside one bridge constructor: `type: mcp` and
                // `type: openapi` rows share the credential fields, so the
                // cleartext warning covers both.
                crate::bridge::warn_cleartext_credential(&entry.value);
                let name = entry.value.name.clone();
                let bridge = bridge_for(entry, client_headers, caller);
                (name, bridge)
            })
            .collect::<Vec<_>>();
        let none_reachable = any_enabled && upstreams.is_empty();
        let mut gateway = McpGateway::new(upstreams).with_tool_acl(acl);
        gateway.none_reachable = none_reachable;
        gateway
    }

    /// Build a gateway scoped to the single **enabled** `mcp_servers` entry
    /// named `server`, serving its tools under their original names (see
    /// [`McpGateway::scoped`]). Returns `None` when the server is not
    /// registered or is disabled — a disabled server is treated as absent,
    /// same as the aggregated endpoint skipping it.
    pub fn from_snapshot_scoped(snapshot: &AisixSnapshot, server: &str) -> Option<Self> {
        Self::from_snapshot_scoped_for_request(
            snapshot,
            server,
            None,
            &CallerCredentials::default(),
            ToolAcl::allow_all(),
        )
    }

    /// [`McpGateway::from_snapshot_scoped`], forwarding client headers the
    /// same way [`McpGateway::from_snapshot_for_request`] does. A server that
    /// `acl` cannot reach is left out here too, so it is the ACL that answers
    /// (an empty list, a refused call), never the server or a sign-in
    /// challenge.
    pub fn from_snapshot_scoped_for_request(
        snapshot: &AisixSnapshot,
        server: &str,
        client_headers: Option<&http::HeaderMap>,
        caller: &CallerCredentials,
        acl: ToolAcl,
    ) -> Option<Self> {
        crate::openapi::sweep_tool_cache(&snapshot.mcp_servers);
        let entry = snapshot.mcp_servers.get_by_name(server)?;
        if !entry.value.enabled {
            return None;
        }
        crate::bridge::warn_cleartext_credential(&entry.value);
        let name = entry.value.name.clone();
        let reachable = acl.may_reach_server(&name, &entry.id);
        let upstream = reachable.then(|| {
            let bridge = bridge_for(entry, client_headers, caller);
            (name.clone(), bridge)
        });
        let foreign = snapshot
            .mcp_servers
            .entries()
            .into_iter()
            .filter(|e| e.value.name != name)
            .map(|e| e.value.name.clone())
            .collect();
        let mut gateway = McpGateway::new(upstream).with_tool_acl(acl);
        gateway.none_reachable = !reachable;
        gateway.scoped = Some(Arc::new(ScopedServer { name, foreign }));
        Some(gateway)
    }

    fn find(&self, server: &str) -> Option<&Arc<dyn McpBridge>> {
        self.upstreams
            .iter()
            .find(|u| u.name == server)
            .map(|u| &u.bridge)
    }
}

impl ServerHandler for McpGateway {
    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        // Fan out concurrently. The aggregate waits for its slowest upstream,
        // which each bridge bounds with that server's own timeout.
        let listed = futures::future::join_all(
            self.upstreams
                .iter()
                .map(|u| async move { (u.name.as_str(), u.bridge.list_tools().await) }),
        )
        .await;

        let mut tools = Vec::new();
        for (server, result) in listed {
            match result {
                Ok(upstream_tools) => {
                    tools.extend(upstream_tools.into_iter().map(|t| prefixed_tool(server, t)));
                }
                // A caller with nothing to exchange is the expected state
                // for every API-key caller on the aggregated endpoint, not
                // an upstream failure worth a warning per request.
                Err(
                    error @ McpError::TokenExchange(TokenExchangeError {
                        failure: TokenExchangeFailure::NoSubject,
                        ..
                    }),
                ) => {
                    self.note_auth_failure(&error);
                    tracing::debug!(
                        upstream = server,
                        "skipping upstream in tools/list: no verified caller token to exchange"
                    );
                }
                // Likewise a user who has not signed in to this server, on the
                // aggregated endpoint.
                Err(
                    error @ McpError::UserOAuth(UserOAuthError {
                        failure:
                            UserOAuthFailure::NoSubject | UserOAuthFailure::AuthorizationRequired,
                        ..
                    }),
                ) => {
                    self.note_auth_failure(&error);
                    tracing::debug!(
                        upstream = server,
                        "skipping upstream in tools/list: the caller is not signed in to it"
                    );
                }
                Err(error) => {
                    self.note_auth_failure(&error);
                    // Degrade gracefully: drop this upstream's tools, keep the
                    // rest. Detail is logged server-side (never client-visible).
                    tracing::warn!(
                        upstream = server,
                        error = %error,
                        "skipping upstream in tools/list: list_tools failed"
                    );
                }
            }
        }
        let total = tools.len() as u32;
        // Per-tool ACL: expose only the tools this caller's key permits.
        tools.retain(|tool| self.tool_acl.permits(tool.name.as_ref()));
        // Recorded here rather than returned, because the handler's only
        // channel back to the mount is the JSON-RPC result. `set` keeps the
        // first write: one request is one `tools/list` on this transport.
        let _ = self.tools_list.set(ToolsListCounts {
            total,
            returned: tools.len() as u32,
            none_reachable: self.none_reachable,
        });
        // A scoped gateway serves its single upstream's tools under their
        // original names — the namespace prefix exists to disambiguate the
        // aggregate, and a single-server endpoint has nothing to disambiguate.
        // ACL filtering above ran on the namespaced form. Strip only when the
        // bare name round-trips through `call_tool`'s parsing: a literal
        // upstream name that itself starts with a registered server's prefix
        // would be re-stripped (or fail closed) if advertised bare, so those
        // stay namespaced — that spelling is the one `call_tool` accepts.
        if let Some(scoped) = &self.scoped {
            for tool in &mut tools {
                if let Some(bare) = strip_server_prefix(&scoped.name, tool.name.as_ref()) {
                    let round_trips = strip_server_prefix(&scoped.name, bare).is_none()
                        && !scoped
                            .foreign
                            .iter()
                            .any(|f| strip_server_prefix(f, bare).is_some());
                    if round_trips {
                        tool.name = Cow::Owned(bare.to_string());
                    }
                }
            }
        }
        // Cache hints (SEP-2549, required on 2026-07-28 list results) are a
        // wire-level statement only — the gateway runs no cache engine. The
        // honest values here are "do not cache": the list is filtered by the
        // CALLER's per-key ACL (so it is `private` to that authorization
        // context), and upstream tool sets can change between requests (so
        // its freshness window is zero).
        //
        // Version-gated because rmcp only strips `resultType` for legacy
        // peers, not these fields — setting them unconditionally would add
        // two fields legacy clients have never seen. Modern requests carry
        // the version in `_meta`; legacy sessions fall back to the
        // handshake's negotiated version. (ISO `YYYY-MM-DD` versions compare
        // lexically the same as chronologically.)
        let result = ListToolsResult::with_all_items(tools);
        let modern = context
            .protocol_version()
            .is_some_and(|v| v.as_str() >= ProtocolVersion::V_2026_07_28.as_str());
        Ok(if modern {
            result.with_ttl_ms(0).with_cache_scope(CacheScope::Private)
        } else {
            result
        })
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        // Taken, so that it ends with the call and not with the last clone of
        // the gateway, which the transport may keep a little longer.
        let _hold = self
            .tool_call_hold
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        // Resolve `(server, tool, namespaced)` from the caller's tool name.
        // Scoped: the name is the upstream's original one, but a caller that
        // sends the namespaced form anyway (an aggregated-endpoint client
        // pointed at the scoped URL) keeps working — `<scope>__x` reduces to
        // `x`. (An upstream tool literally named `<scope>__x` is therefore
        // only callable as `<scope>__<scope>__x` — one strip, own prefix
        // first; `tools/list` advertises exactly that spelling.) A name
        // prefixed with a *different* registered server's name fails closed:
        // the scoped endpoint never cross-routes, and silently serving it as
        // a bare name would mask the caller's mistake. An unregistered
        // prefix stays a bare name, since tool names may legitimately
        // contain the separator.
        let request_name = request.name.as_ref();
        let (server, tool, namespaced): (&str, &str, Cow<'_, str>) = match &self.scoped {
            Some(scoped) => {
                let scope = scoped.name.as_str();
                let bare = match strip_server_prefix(scope, request_name) {
                    Some(rest) => rest,
                    None if scoped
                        .foreign
                        .iter()
                        .any(|f| strip_server_prefix(f, request_name).is_some()) =>
                    {
                        // Same neutral wording as the ACL reject: don't
                        // confirm what the other server serves.
                        let _ = self
                            .tool_call
                            .failure
                            .set(ToolCallFailure::PermissionDenied);
                        return Err(ErrorData::invalid_params(
                            format!("tool '{request_name}' is not available"),
                            None,
                        ));
                    }
                    None => request_name,
                };
                (
                    scope,
                    bare,
                    Cow::Owned(format!("{scope}{TOOL_NAMESPACE_SEPARATOR}{bare}")),
                )
            }
            None => {
                let (server, tool) = request_name
                    .split_once(TOOL_NAMESPACE_SEPARATOR)
                    .ok_or_else(|| {
                        let _ = self.tool_call.failure.set(ToolCallFailure::InvalidRequest(
                            "MCP tool name is missing a 'server__tool' prefix".into(),
                        ));
                        ErrorData::invalid_params(
                            format!(
                                "tool name '{request_name}' is missing a 'server__tool' prefix"
                            ),
                            None,
                        )
                    })?;
                (server, tool, Cow::Borrowed(request_name))
            }
        };

        // Per-tool ACL: reject a call the caller's key doesn't permit. A
        // disallowed tool is also absent from `tools/list`, so this is
        // defense-in-depth; the message stays neutral and does not reveal
        // whether the tool exists upstream. The check runs on the namespaced
        // form so grants mean the same thing on every endpoint; the message
        // echoes the caller's own spelling.
        if !self.tool_acl.permits(&namespaced) {
            let _ = self
                .tool_call
                .failure
                .set(ToolCallFailure::PermissionDenied);
            return Err(ErrorData::invalid_params(
                format!("tool '{request_name}' is not available"),
                None,
            ));
        }

        let bridge = self.find(server).ok_or_else(|| {
            let _ = self
                .tool_call
                .failure
                .set(ToolCallFailure::InvalidRequest("unknown MCP server".into()));
            ErrorData::invalid_params(format!("unknown MCP server '{server}'"), None)
        })?;

        let arguments = request
            .arguments
            .map(serde_json::Value::Object)
            .unwrap_or(serde_json::Value::Null);

        let result = TOOL_CALL
            .scope(self.tool_call.clone(), bridge.call_tool(tool, arguments))
            .await
            .map_err(|error| {
                self.note_auth_failure(&error);
                let failure = error.tool_call_failure();
                let unknown_tool = failure == Some(ToolCallFailure::ToolNotFound);
                if let Some(failure) = failure {
                    let _ = self.tool_call.failure.set(failure);
                }
                // Generic client-facing message; the upstream's detail (which may
                // include its URL) is logged server-side, not surfaced to the agent.
                tracing::warn!(
                    upstream = server,
                    tool = tool,
                    error = %error,
                    "upstream tools/call failed"
                );
                if let McpError::UserOAuth(error) = &error {
                    return user_oauth_tool_error(server, error.failure);
                }
                if unknown_tool {
                    return ErrorData::invalid_params(
                        format!("unknown tool '{request_name}'"),
                        None,
                    );
                }
                if let McpError::UnresolvedSecret(reason) = error {
                    return ErrorData::internal_error(reason, None);
                }
                ErrorData::internal_error(
                    format!("upstream MCP server '{server}' failed to call tool"),
                    None,
                )
            })?;

        if result.is_error {
            let failure = result
                .upstream_status
                .map_or(ToolCallFailure::ToolError, ToolCallFailure::UpstreamStatus);
            let _ = self.tool_call.failure.set(failure);
        }

        // Always a final (`Complete`) response: the gateway never asks the
        // downstream agent for more input (MRTR stays un-relayed — see
        // `RmcpBridge::call_tool`), so `InputRequired` is never produced here.
        into_call_tool_result(result).map(CallToolResponse::from)
    }

    // Only tools are advertised, but these four answer empty rather than
    // `method not found`: agents that list resources and prompts whatever the
    // capabilities say get the answer this endpoint has always given.
    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, ErrorData> {
        Ok(ListResourcesResult::default())
    }

    async fn list_resource_templates(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourceTemplatesResult, ErrorData> {
        Ok(ListResourceTemplatesResult::default())
    }

    async fn list_prompts(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListPromptsResult, ErrorData> {
        Ok(ListPromptsResult::default())
    }

    async fn complete(
        &self,
        _request: CompleteRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CompleteResult, ErrorData> {
        Ok(CompleteResult::default())
    }

    /// The protocol versions this endpoint implements, replacing the SDK
    /// default (`ProtocolVersion::KNOWN_VERSIONS`, which would advertise
    /// every version rmcp has ever heard of — including ones this endpoint
    /// does not serve). Consulted by rmcp for `initialize` negotiation (an
    /// exact match of a version that still has an `initialize` handshake is
    /// echoed; anything else, `2026-07-28` included since it has none, falls
    /// back to `get_info().protocol_version`) and advertised verbatim in
    /// `server/discover`.
    ///
    /// `2024-11-05` is deliberately absent: that generation's transport is
    /// HTTP+SSE, which this Streamable-HTTP-only endpoint has never served.
    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        Cow::Borrowed(SUPPORTED_PROTOCOL_VERSIONS)
    }

    fn get_info(&self) -> ServerConfig {
        let mut info = ServerConfig::default();
        // Pinned, not `ProtocolVersion::default()`: this is the version a
        // legacy `initialize` falls back to when the client requests one we
        // don't list in `supported_protocol_versions` — the same answer the
        // endpoint has always given. Riding the SDK's `LATEST` alias would
        // silently move this fallback whenever rmcp bumps it.
        info.protocol_version = ProtocolVersion::V_2025_11_25;
        info.capabilities = ServerCapabilities::builder().enable_tools().build();
        match &self.scoped {
            // The scoped endpoint presents as the upstream server itself, so
            // `initialize` reports that server's registered name.
            Some(scoped) => {
                info.server_info.name = scoped.name.clone();
                info.instructions = Some(format!(
                    "AISIX MCP gateway: serves the tools of MCP server `{}` \
                     under their original names.",
                    scoped.name
                ));
            }
            None => {
                info.instructions = Some(
                    "AISIX MCP gateway: aggregates tools from registered upstream MCP \
                     servers, namespaced as `server__tool`."
                        .to_string(),
                );
            }
        }
        info
    }
}

/// A `tools/call` that the caller's stored token could not serve, naming what
/// to do about it. Only the aggregated endpoint's clients read this: the
/// single-server endpoint answers the failure with an HTTP status.
fn user_oauth_tool_error(server: &str, failure: UserOAuthFailure) -> ErrorData {
    let endpoint = format!("/mcp/{server}");
    let message = match failure {
        UserOAuthFailure::AuthorizationRequired => format!(
            "MCP server '{server}' is not connected for this user: connect to {endpoint} \
             to sign in"
        ),
        UserOAuthFailure::NoSubject => format!(
            "MCP server '{server}' ({endpoint}) signs in each user individually, and this \
             gateway credential has no user"
        ),
        UserOAuthFailure::Misconfigured => {
            format!("MCP server '{server}' ({endpoint}) cannot sign in users as configured")
        }
        UserOAuthFailure::Unavailable => format!(
            "MCP server '{server}' ({endpoint}): this user's upstream token is temporarily \
             unavailable"
        ),
    };
    ErrorData::invalid_request(message, None)
}

/// The bridge to one registered server, carrying this request's forwarded
/// client headers and caller credentials.
fn bridge_for(
    entry: Arc<ResourceEntry<aisix_core::McpServer>>,
    client_headers: Option<&http::HeaderMap>,
    caller: &CallerCredentials,
) -> Arc<dyn McpBridge> {
    let mut forwarded = forwarded_client_headers(&entry.value, client_headers);
    if matches!(
        entry.value.auth_type,
        aisix_core::McpAuthType::OauthDelegate
            | aisix_core::McpAuthType::OAuth2TokenExchange
            | aisix_core::McpAuthType::OAuth2AuthorizationCode
    ) {
        // The auth type owns the `authorization` slot: a forwarded copy
        // would relay the caller's `Authorization` even when it was the
        // gateway credential itself.
        forwarded.retain(|(name, _)| name != http::header::AUTHORIZATION);
    }
    match entry.value.server_type {
        McpServerType::Mcp => {
            let mut upstream = upstream_from_mcp_server(&entry.value)
                .with_forwarded_client_headers(forwarded)
                .with_caller_credentials(caller);
            if let McpAuth::UserOAuth(auth) = &mut upstream.auth {
                auth.server.id.clone_from(&entry.id);
            }
            Arc::new(EphemeralBridge::new(upstream))
        }
        McpServerType::Openapi => Arc::new(
            OpenApiBridge::new(entry)
                .with_forwarded_client_headers(forwarded)
                .with_caller_credentials(caller.clone()),
        ),
    }
}

/// Build the Streamable HTTP service for this gateway, ready to nest in axum
/// at `/mcp`.
///
/// Configured stateless (no sticky session, JSON responses): the aggregator
/// keeps no per-session state, so the endpoint can sit behind a plain load
/// balancer — matching the MCP 2026-07-28 transport direction.
///
/// `request_body_limit_bytes` is the deployment's request-body cap
/// (`0` = unlimited, the same convention as everywhere else in the data
/// plane). It must be threaded in because rmcp 3.x added its OWN inbound
/// cap (4 MiB default) inside this service — beneath the gateway's limit
/// middleware — which would silently override any configured limit above
/// 4 MiB (and the documented unlimited mode) with a plain-text 413.
pub fn streamable_http_service(
    gateway: McpGateway,
    request_body_limit_bytes: usize,
) -> StreamableHttpService<McpGateway, LocalSessionManager> {
    let mut config = StreamableHttpServerConfig::default();
    config.max_request_body_bytes = if request_body_limit_bytes == 0 {
        usize::MAX
    } else {
        request_body_limit_bytes
    };
    // rmcp 3.x rename of `stateful_mode` (same semantics for legacy
    // protocol versions; 2026-07-28 requests are stateless regardless, per
    // SEP-2567). Kept `false`: the aggregator holds no session state, so
    // legacy clients get sessionless serving too and the endpoint stays
    // safe behind a plain load balancer.
    config.legacy_session_mode = false;
    config.json_response = true;
    // Disable rmcp's `Host`-header allowlist. Its default
    // (`localhost`/`127.0.0.1`/`::1`) is a DNS-rebinding guard for
    // browser-driven local servers — it 403s every request whose `Host` is
    // the deployment's real DNS name. This endpoint is not browser-driven: it
    // is reached server-to-server by agents and is gated by the AISIX API key,
    // which is the real access control. An empty allowlist accepts any `Host`;
    // the request is still authenticated upstream of this service. (Operators
    // who want Host pinning can layer it at their ingress.)
    config.allowed_hosts = Vec::new();
    StreamableHttpService::new(
        move || Ok(gateway.clone()),
        Arc::new(LocalSessionManager::default()),
        config,
    )
}

/// Namespace an upstream tool: `server<SEP>tool`, with its schema and
/// (optional) description.
fn prefixed_tool(server: &str, tool: crate::McpTool) -> Tool {
    let mut listed = Tool::new_with_raw(
        format!("{server}{TOOL_NAMESPACE_SEPARATOR}{}", tool.name),
        tool.description.map(Cow::Owned),
        tool.input_schema,
    );
    listed.title = tool.title;
    listed.output_schema = tool.output_schema;
    listed.annotations = tool.annotations;
    listed.icons = tool.icons;
    listed.meta = tool.meta;
    listed
}

/// Map our [`crate::McpToolResult`] back onto rmcp's `CallToolResult`,
/// preserving the upstream's tool-level error flag (a tool-level error is
/// propagated as `Ok(error_result)`, not turned into a protocol error).
fn into_call_tool_result(result: crate::McpToolResult) -> Result<CallToolResult, ErrorData> {
    let content: Vec<ContentBlock> = serde_json::from_value(result.content).map_err(|e| {
        ErrorData::internal_error(format!("malformed tool content from upstream: {e}"), None)
    })?;
    let mut call_result = if result.is_error {
        CallToolResult::error(content)
    } else {
        CallToolResult::success(content)
    };
    call_result.structured_content = result.structured_content;
    Ok(call_result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn an_openapi_path_error_is_a_local_invalid_request() {
        let server = serde_json::from_value(serde_json::json!({
            "name": "inventory",
            "url": "https://example.invalid",
            "type": "openapi",
            "spec": {
                "openapi": "3.0.0",
                "paths": { "/items/{id}": { "get": {
                    "operationId": "getItem",
                    "parameters": [{ "in": "path", "name": "id", "required": true, "schema": { "type": "string" } }],
                } } },
            },
        }))
        .unwrap();
        let bridge = OpenApiBridge::new(Arc::new(ResourceEntry::new("inventory", server, 1)));
        let telemetry = Arc::new(ToolCallTelemetry::default());
        let result = TOOL_CALL
            .scope(
                telemetry.clone(),
                bridge.call_tool("getitem", serde_json::json!({})),
            )
            .await
            .expect("the validation failure is a tool result");
        assert!(result.is_error);
        let message = "missing required path parameter 'id'";
        assert_eq!(result.content[0]["text"], message);
        assert!(!telemetry.dispatched());
        let failure = telemetry
            .failure()
            .expect("the validation failure is recorded");
        assert_eq!(failure.error_class(), "invalid_request_error");
        assert_eq!(failure.error_message(), message);
    }

    /// The rmcp-typed list (initialize negotiation, `server/discover`) and
    /// the string list (the proxy's `MCP-Protocol-Version` header gate) are
    /// two spellings of ONE decision; a version added to either alone is a
    /// drift bug.
    #[test]
    fn supported_version_lists_agree() {
        let typed: Vec<&str> = SUPPORTED_PROTOCOL_VERSIONS
            .iter()
            .map(|v| v.as_str())
            .collect();
        assert_eq!(typed, SUPPORTED_PROTOCOL_VERSION_NAMES);
    }

    /// `2024-11-05` (the HTTP+SSE generation) must stay excluded: this
    /// endpoint serves Streamable HTTP only.
    #[test]
    fn http_sse_generation_stays_unsupported() {
        assert!(!SUPPORTED_PROTOCOL_VERSION_NAMES.contains(&"2024-11-05"));
        assert!(!SUPPORTED_PROTOCOL_VERSIONS.contains(&ProtocolVersion::V_2024_11_05));
    }

    /// An index over `(id, name)` pairs, so the id-spelled ceilings below
    /// have registered servers to resolve against.
    fn server_index(servers: &[(&str, &str)]) -> Arc<McpServerIndex> {
        let snap = AisixSnapshot::default();
        for (id, name) in servers {
            let server: aisix_core::models::McpServer = serde_json::from_str(&format!(
                r#"{{"name":"{name}","url":"https://example.test/mcp"}}"#
            ))
            .unwrap();
            snap.mcp_servers.insert(ResourceEntry::new(*id, server, 1));
        }
        Arc::new(McpServerIndex::build(&snap.mcp_servers))
    }

    /// A wide-open ACL that resolves ids against `servers` — what
    /// `ToolAcl::resolve` produces for a principal granted `*`.
    fn wide_acl_over(servers: Arc<McpServerIndex>) -> ToolAcl {
        ToolAcl {
            allow: vec![AllowLayer::All],
            deny: Vec::new(),
            servers,
            granted: true,
        }
    }

    fn names(servers: &[&str]) -> McpServerAllowlist {
        McpServerAllowlist::Names(servers.iter().map(|s| s.to_string()).collect())
    }

    fn ids(servers: &[&str]) -> McpServerAllowlist {
        McpServerAllowlist::Ids(servers.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn a_server_is_reachable_only_where_some_rule_could_admit_its_tools() {
        let acl = |allow: &[&str], deny: &[&str]| ToolAcl {
            allow: vec![AllowLayer::from_patterns(
                &allow.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
            )],
            deny: deny
                .iter()
                .map(|s| DenyRule::Pattern(s.to_string()))
                .collect(),
            servers: Arc::new(McpServerIndex::default()),
            granted: true,
        };
        assert!(acl(&["*"], &[]).may_reach_server("gh", "id-gh"));
        assert!(acl(&["gh__*"], &[]).may_reach_server("gh", "id-gh"));
        assert!(acl(&["gh__read"], &[]).may_reach_server("gh", "id-gh"));
        assert!(acl(&["g*"], &[]).may_reach_server("gh", "id-gh"));
        assert!(acl(&["*__read"], &[]).may_reach_server("gh", "id-gh"));
        assert!(!acl(&["slack__*"], &[]).may_reach_server("gh", "id-gh"));
        assert!(!acl(&["ghost__*"], &[]).may_reach_server("gh", "id-gh"));
        assert!(!acl(&["gh_x*"], &[]).may_reach_server("gh", "id-gh"));
        assert!(!acl(&[], &[]).may_reach_server("gh", "id-gh"));
        assert!(!acl(&["*"], &["gh__*"]).may_reach_server("gh", "id-gh"));
        assert!(!acl(&["*"], &["g*"]).may_reach_server("gh", "id-gh"));
        assert!(!acl(&["*"], &["*"]).may_reach_server("gh", "id-gh"));
        assert!(acl(&["*"], &["ghost*"]).may_reach_server("gh", "id-gh"));
        assert!(acl(&["*"], &["*__write"]).may_reach_server("gh", "id-gh"));
        assert!(acl(&["*"], &["gh__write"]).may_reach_server("gh", "id-gh"));
        let by_id = ToolAcl {
            allow: vec![AllowLayer::Refs(vec![McpToolRef {
                server_id: "id-gh".into(),
                tool: "read".into(),
            }])],
            deny: Vec::new(),
            servers: Arc::new(McpServerIndex::default()),
            granted: true,
        };
        assert!(by_id.may_reach_server("gh", "id-gh"));
        assert!(!by_id.may_reach_server("slack", "id-slack"));
    }

    /// The anonymous ceiling intersects — it can only ever remove tools.
    /// A principal whose own grant is `*` must still be confined to the
    /// listed servers, which is what stops an anonymous caller from
    /// reaching an unlisted server by naming `<server>__<tool>` on the
    /// aggregated endpoint while its scoped entry is closed.
    #[test]
    fn server_ceiling_narrows_a_wide_grant() {
        let wide = ToolAcl::from_allowed(Some(&["*".to_string()]));
        assert!(wide.permits("kb__search"));

        let capped = ToolAcl::from_allowed(Some(&["*".to_string()]))
            .narrowed_to_allowlist(&names(&["docs"]));
        assert!(capped.permits("docs__search"));
        assert!(!capped.permits("kb__search"));
        // A bare tool name belongs to no server and is never admitted.
        assert!(!capped.permits("search"));
        // The `__` boundary is respected: a server whose name merely
        // starts with an allowed one does not inherit its grant.
        assert!(!capped.permits("docsecret__search"));
    }

    /// The id spelling of the same ceiling, resolved through the server
    /// index: same admissions, addressed by the id the server is stored
    /// under rather than by the name a caller types.
    #[test]
    fn an_id_spelled_ceiling_narrows_a_wide_grant() {
        let index = server_index(&[("s-docs", "docs"), ("s-kb", "kb")]);
        let capped = wide_acl_over(Arc::clone(&index)).narrowed_to_allowlist(&ids(&["s-docs"]));
        assert!(capped.permits("docs__search"));
        assert!(!capped.permits("kb__search"));
        assert!(!capped.permits("search"));
        assert!(!capped.permits("docsecret__search"));
    }

    /// The whole point of the id spelling: the ceiling follows the server
    /// through a rename, with the settings document untouched.
    #[test]
    fn an_id_spelled_ceiling_follows_a_rename() {
        let allowlist = ids(&["s-docs"]);
        let before = wide_acl_over(server_index(&[("s-docs", "docs"), ("s-kb", "kb")]))
            .narrowed_to_allowlist(&allowlist);
        assert!(before.permits("docs__search"));

        // Same id, new name — the allowlist above is reused verbatim.
        let after = wide_acl_over(server_index(&[("s-docs", "handbook"), ("s-kb", "kb")]))
            .narrowed_to_allowlist(&allowlist);
        assert!(after.permits("handbook__search"));
        assert!(!after.permits("docs__search"));
        assert!(!after.permits("kb__search"));
    }

    /// An id naming no registered server admits nothing, and leaves the
    /// entries beside it alone.
    #[test]
    fn an_unresolvable_id_in_the_ceiling_admits_nothing() {
        let index = server_index(&[("s-docs", "docs"), ("s-kb", "kb")]);
        let acl =
            wide_acl_over(Arc::clone(&index)).narrowed_to_allowlist(&ids(&["s-gone", "s-docs"]));
        assert!(acl.permits("docs__search"));
        assert!(!acl.permits("kb__search"));

        let only_gone = wide_acl_over(index).narrowed_to_allowlist(&ids(&["s-gone"]));
        assert!(!only_gone.permits("docs__search"));
        assert!(!only_gone.permits("kb__search"));
    }

    /// The ceiling never widens: a narrow grant stays narrow even when
    /// the allowlist names more servers than the key can reach.
    #[test]
    fn server_ceiling_cannot_widen_a_grant() {
        let acl = ToolAcl::from_allowed(Some(&["docs__search".to_string()]))
            .narrowed_to_allowlist(&names(&["docs", "kb"]));
        assert!(acl.permits("docs__search"));
        assert!(!acl.permits("docs__write"));
        assert!(!acl.permits("kb__search"));

        let index = server_index(&[("s-docs", "docs"), ("s-kb", "kb")]);
        let by_id = ToolAcl {
            allow: vec![AllowLayer::from_patterns(&["docs__search".to_string()])],
            deny: Vec::new(),
            servers: index,
            granted: true,
        }
        .narrowed_to_allowlist(&ids(&["s-docs", "s-kb"]));
        assert!(by_id.permits("docs__search"));
        assert!(!by_id.permits("docs__write"));
        assert!(!by_id.permits("kb__search"));
    }

    /// An empty allowlist admits nothing — an anonymous principal with
    /// no listed server has no tools, rather than all of them. True of
    /// both spellings, and of the id one even though it is the spelling
    /// an operator uses to deny every anonymous caller.
    #[test]
    fn server_ceiling_with_no_servers_admits_nothing() {
        let acl =
            ToolAcl::from_allowed(Some(&["*".to_string()])).narrowed_to_allowlist(&names(&[]));
        assert!(!acl.permits("docs__search"));
        assert!(!acl.permits("anything"));

        let by_id =
            wide_acl_over(server_index(&[("s-docs", "docs")])).narrowed_to_allowlist(&ids(&[]));
        assert!(!by_id.permits("docs__search"));
        assert!(!by_id.permits("anything"));
    }

    /// The exact served set, as literals: growing or shrinking it is a
    /// deliberate protocol-surface decision that must show up as a failing
    /// test, not ride along inside a refactor that edits the constants.
    /// (The lockstep test above only proves the two constants AGREE — it
    /// would pass if a fifth version were added to both.)
    #[test]
    fn supported_version_set_is_pinned() {
        assert_eq!(
            SUPPORTED_PROTOCOL_VERSION_NAMES,
            &["2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28"],
            "update this pin together with the negotiation/discover/header-gate \
             docs and the tracking issue when the served set changes"
        );
    }
}
