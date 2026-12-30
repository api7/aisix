//! `ProviderKey` entity — managed upstream provider credential.
//!
//! A ProviderKey lets operators store an upstream provider's API key
//! (OpenAI, Anthropic, Gemini, DeepSeek, …) once and have many Models
//! reference it by id (`provider_key_id`). Rotating the key then
//! becomes a single PUT against the ProviderKey rather than rewriting
//! every Model that uses it.
//!
//! Naming intentionally aligns with the control plane's `ProviderKey`
//! table — same concept, same name. AISIX Enterprise and AISIX Cloud
//! keep the API and dashboard representation in lockstep.
//!
//! etcd path: `{prefix}/provider_keys/{uuid}`. Secondary index on
//! `display_name`.

use std::collections::{HashMap, HashSet};
use std::net::IpAddr;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::models::Adapter;
use crate::resource::Resource;

// `PartialEq` (not `Eq`) on `ProviderKey` because `RequestOverrides`
// carries `f64` (in `ParamConstraints`) and `serde_json::Value` (in
// `default_body_fields`), neither of which can implement `Eq` due to
// NaN / Number-equality semantics. Tests compare via `assert_eq!`
// which only needs `PartialEq`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct ProviderKey {
    /// Operator-facing label, unique within the gateway. Surfaces in
    /// the Admin API list view and in dashboard UIs that wrap this
    /// resource.
    #[schemars(length(min = 1))]
    pub display_name: String,

    /// Tags on this upstream credential. They describe the configured key used for a call.
    #[serde(
        default,
        deserialize_with = "crate::models::tags::null_as_empty",
        skip_serializing_if = "crate::models::Tags::is_empty"
    )]
    #[schemars(schema_with = "crate::models::tags::tags_schema")]
    pub tags: crate::models::Tags,

    /// Upstream provider's API key. The gateway receives plaintext so it
    /// can authenticate to the upstream provider. Protect the configuration
    /// store and transport accordingly.
    #[serde(deserialize_with = "crate::credential::deserialize")]
    #[schemars(length(min = 1))]
    pub api_key: String,

    /// Override base URL for the upstream provider. Required for custom or OpenAI-compatible providers that should not use a built-in vendor endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_base: Option<String>,

    /// Upstream provider identifier, such as `"deepseek"`, `"openai"`, or a model catalog ID. The gateway uses this value for provider-specific dispatch and base URL validation.
    #[serde(default)]
    pub provider: String,

    /// Upstream API protocol family used when provider-specific dispatch is unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<Adapter>,

    /// REST API version for requests to the Azure OpenAI API. Applies to
    /// `azure-openai` keys and the operations using that API.
    ///
    /// A dated version (`2024-10-21`, `2025-04-01-preview`) keeps each
    /// request on its versioned route with that value as the `api-version`
    /// query parameter: `/openai/deployments/<deployment>/<operation>` for
    /// chat completions, embeddings, images and audio,
    /// `/openai/realtime?deployment=<deployment>` for realtime sessions, and
    /// `/openai/files`, `/openai/batches` and `/openai/fine_tuning/jobs` for
    /// files, batches and fine-tuning. `v1` sends requests to the v1 API,
    /// `/openai/v1/<operation>`, with no `api-version` query and, for the
    /// operations addressed to a deployment, the deployment name as the
    /// request's `model` (realtime sessions take it as the `model` query
    /// parameter); `preview` and `latest` are
    /// accepted as aliases of `v1` and behave identically. A dated value
    /// applies to every operation sent with this key, so it must be one
    /// that each operation in use supports (realtime sessions, for
    /// example, are not in every dated version); use a separate key per
    /// version when they differ. Responses requests are the exception:
    /// they always use the v1 API, `/openai/v1/responses`, with no
    /// `api-version` query, whatever this value.
    ///
    /// When omitted, realtime sessions use the v1 API, except that a client
    /// asking for the preview event format (`OpenAI-Beta: realtime=v1`) is
    /// connected with `2024-10-01-preview` unless it opens a transcription
    /// session. Every other operation uses its own default dated version:
    /// `2024-10-21` for chat completions (and the Messages requests
    /// translated to it), embeddings, audio transcriptions, audio
    /// translations, files, batches and fine-tuning; `2025-04-01-preview` for
    /// audio speech, image generations and image edits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(regex(pattern = r"^(\d{4}-\d{2}-\d{2}(-preview)?|v1|preview|latest)$"))]
    pub api_version: Option<String>,

    /// Use the native Cohere API in Microsoft Foundry for embeddings and
    /// reranking. Applies to `azure-openai` keys, whose `api_base` must be
    /// a Foundry resource URL. These requests use Bearer authentication and
    /// address the configured deployment by name. The setting uses Cohere v2
    /// for both operations regardless of `api_version`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub azure_cohere: bool,

    /// Native API surfaces and their base URLs for this upstream.
    ///
    /// One upstream account often exposes more than one protocol, on
    /// different paths of the same host — an OpenAI-compatible
    /// `/v1/chat/completions` under `…/v1` and an Anthropic-compatible
    /// `/v1/messages` under `…/anthropic`, both authenticated by the same
    /// credential. `api_base` can only name one of them, so without this
    /// field every request the declared path cannot serve gets translated
    /// instead — losing whatever the target protocol carries that the
    /// canonical chat shape does not (prompt-cache breakpoints, thinking
    /// blocks). Declaring the second entry here lets each inbound protocol
    /// reach its own native path under the one credential.
    ///
    /// Each surface resolves on its own terms; see [`ProviderApis`].
    /// Surfaces this map has no key for — embeddings, audio, images,
    /// videos, files/batches/fine-tuning, rerank — always use `api_base`,
    /// exactly as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apis: Option<ProviderApis>,

    /// Telemetry tags carried alongside the key for metric and log emission.
    #[serde(default)]
    pub telemetry_tags: TelemetryTags,

    /// Per-key request-shape overrides applied by supported provider paths before dispatch to the upstream provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<RequestOverrides>,

    /// Per-key response-shape overrides applied by provider bridges that support response transformation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<ResponseOverrides>,

    /// Inbound headers removed before passthrough forwarding. A passthrough
    /// route with `credential_mode: inject` also removes every credential
    /// slot, listed here or not.
    #[serde(
        default = "default_strip_headers",
        deserialize_with = "deserialize_normalized_strip_headers"
    )]
    pub strip_headers: Vec<String>,

    /// TLS settings for connections to this key's `api_base`. Omit to use the
    /// gateway's deployment-wide trust settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls: Option<ProviderKeyTls>,

    /// IP addresses the gateway connects to for this key's `api_base`
    /// host, instead of resolving that host through DNS. Each entry is an
    /// IPv4 or IPv6 address literal, without a port and without brackets.
    ///
    /// Use this when the upstream is reached over a private link that has
    /// no DNS entry, while the provider still requires its own hostname in
    /// the request. Only the connection target changes: the `Host` header,
    /// the HTTP/2 `:authority`, the TLS server name and the certificate
    /// check all keep using the hostname from `api_base`, and the port and
    /// scheme keep coming from `api_base` too.
    ///
    /// Several addresses are tried in the order given, as a resolver's
    /// answer would be: the next one is attempted when a connection cannot
    /// be established, which is how a private link that terminates on one
    /// address per availability zone stays reachable when one is down.
    ///
    /// Scoped to the `api_base` hostname and nothing else. An `apis` entry
    /// that serves a second protocol from the same host is reached over
    /// the same link, because it is the same hostname; one that names a
    /// different host is resolved normally. A key with no `api_base`, or
    /// whose `api_base` is already an address literal, has no hostname to
    /// override and is dispatched unchanged.
    ///
    /// Honoured on every surface that dispatches through the Provider
    /// Key's own client: chat completions, completions, embeddings,
    /// images, audio, `/v1/messages`, `/v1/responses`, token counting,
    /// rerank, videos, the files/batches/fine-tuning surface and
    /// `/passthrough/*`. Not honoured for Amazon Bedrock or `/v1/realtime`,
    /// which connect on their own transports — the same two that
    /// `tls` does not reach.
    ///
    /// Not applicable when the gateway reaches its upstreams through a
    /// forward proxy (`HTTPS_PROXY` / `ALL_PROXY` in the gateway's
    /// environment): the proxy is given the hostname and resolves it
    /// itself, so nothing here is consulted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolve_addresses: Option<Vec<IpAddr>>,

    /// Set while a credential of this row is a secret reference with no
    /// value. Never part of the document.
    #[serde(skip)]
    pub unresolved_secret: Option<crate::models::UnresolvedSecret>,

    /// Filled in by the snapshot loader from the etcd key path.
    #[serde(skip)]
    pub(crate) runtime_id: String,
}

/// The API surfaces a Provider Key can declare in [`ProviderKey::apis`].
///
/// These are the protocols that declare a native passthrough path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApiSurface {
    /// OpenAI-wire `/v1/responses`.
    Responses,
    /// Anthropic-wire `/v1/messages`, and its `/count_tokens` sub-route.
    Messages,
    /// Google Gemini generateContent, streamGenerateContent and countTokens.
    Gemini,
}

/// Per-surface native entry points on one upstream.
///
/// Each protocol can use a separate base URL:
///
/// - `messages` is **additive**. An `adapter: anthropic` key (or the
///   `anthropic` vendor) speaks that wire by declaration and keeps serving
///   `/v1/messages` natively whatever this map says; listing it here adds
///   the route to a key whose adapter is something else. That is the
///   DeepSeek/Zhipu shape — an OpenAI-compatible key whose vendor also
///   fronts an Anthropic-compatible path. An entry's own `base` always
///   decides WHERE the Anthropic wire lives, for the verbatim
///   passthrough and for the bridge that translates into it alike;
///   without one it is `api_base`.
/// - `responses` is **authoritative**. Once this map exists, `/v1/responses`
///   is served natively only if it is listed. The Responses API is a strict
///   superset of chat completions rather than a rename, so an
///   OpenAI-compatible endpoint serving one does not necessarily serve the
///   other, and `adapter: openai` is not evidence either way. Leaving it
///   out is how an operator says "this endpoint has no `/v1/responses`" and
///   gets the request translated to chat completions instead of 404'd
///   upstream. An `azure-openai` key is the exception: it always serves
///   `/v1/responses` natively on Azure's v1 Responses API.
///
/// - `chat_completions` can override the OpenAI Chat Completions base URL
///   or disable that surface for a key using the OpenAI protocol family.
///   Disabled, chat requests go to `gemini` when declared, else to
///   `responses` when declared.
/// - `gemini` enables native Google Gemini generation for Gemini requests.
///   Without this entry, the gateway translates those requests to chat.
///
/// The map does not say who counts tokens for a key without a `messages`
/// entry: that follows the vendor's API host, and an endpoint of any other
/// host is not assumed to serve a counting API.
///
/// With no map at all, the gateway infers `/v1/messages` from the vendor id or the
/// `anthropic` adapter, `/v1/responses` from the vendor id alone, except on an
/// `azure-openai` key as noted above.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct ProviderApis {
    /// OpenAI-wire `/v1/responses`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub responses: Option<ApiEndpoint>,

    /// Anthropic-wire `/v1/messages` (and `/v1/messages/count_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<ApiEndpoint>,

    /// OpenAI Chat Completions settings for an OpenAI-compatible key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_completions: Option<ChatCompletionsEndpoint>,

    /// Google Gemini generateContent, streamGenerateContent and countTokens. Set `base`
    /// to the versioned Gemini API root. When omitted, the gateway uses
    /// `api_base`, or Google's `https://generativelanguage.googleapis.com/v1beta`
    /// when neither base is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemini: Option<ApiEndpoint>,
}

impl ProviderApis {
    /// The declared entry for `surface`, if any.
    pub fn get(&self, surface: ApiSurface) -> Option<&ApiEndpoint> {
        match surface {
            ApiSurface::Responses => self.responses.as_ref(),
            ApiSurface::Messages => self.messages.as_ref(),
            ApiSurface::Gemini => self.gemini.as_ref(),
        }
    }
}

/// One declared entry point.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct ApiEndpoint {
    /// Base URL this surface is served at. Omit when it is the same one
    /// `api_base` names — an entry with no `base` still carries the
    /// declaration that the surface exists.
    ///
    /// Deliberately NOT length-constrained, matching `api_base`. The
    /// lenient read schema keeps every constraint but the open-object
    /// one, so a `minLength` here would make an empty string skip the
    /// whole Provider Key row — and with it every model that references
    /// the key — where the same empty string on `api_base` is the
    /// control plane's documented way to clear an override. An empty
    /// value is treated as "no override" at resolution time instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
}

/// The OpenAI Chat Completions surface on an OpenAI-compatible key.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct ChatCompletionsEndpoint {
    /// Whether the gateway can send OpenAI Chat Completions requests to
    /// this key. Set to `false` to translate them to another API the key
    /// declares: Gemini when `gemini` is declared, otherwise the Responses
    /// API when `responses` is declared. Without either entry, this key
    /// cannot serve requests that require the Chat Completions surface. On
    /// an `azure-openai` key, `false` translates them to the Azure OpenAI
    /// v1 Responses API, and this is the only setting the key reads from
    /// `apis`.
    #[serde(default = "default_chat_completions_enabled")]
    pub enabled: bool,

    /// Base URL for OpenAI Chat Completions requests. If omitted or empty,
    /// the gateway uses the key's usual base URL for Chat Completions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
}

fn default_chat_completions_enabled() -> bool {
    true
}

impl ChatCompletionsEndpoint {
    pub fn enabled_base(&self) -> Option<&str> {
        self.base
            .as_deref()
            .map(str::trim)
            .filter(|base| self.enabled && !base.is_empty())
    }
}

/// TLS settings for connections to one Provider Key's `api_base`.
///
/// Use this when a single upstream endpoint needs trust settings that
/// differ from the gateway's deployment-wide ones — typically a
/// self-hosted model endpoint whose certificate is signed by a private
/// certificate authority.
///
/// The certificate is supplied inline rather than as a file path, because
/// the endpoint is declared here rather than in the gateway's own
/// configuration file. For a certificate authority that applies to every
/// upstream, prefer the gateway's `upstream.tls.ca_file` setting.
// `Default` is written out rather than derived: a derived one would make
// `verify` false, so a `tls: {}` block — or any future code path that
// reaches for the default — would silently stop checking certificates.
// `Hash` so the data plane can key its per-key client cache on the
// settings themselves, sharing one connection pool across every Provider
// Key configured the same way.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq, Hash)]
pub struct ProviderKeyTls {
    /// PEM-encoded certificate authority certificates trusted as issuers for
    /// this endpoint, in addition to the gateway's default trust store. A
    /// bundle containing several certificates is accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ca_cert: Option<String>,

    /// Whether the endpoint's certificate is verified. Setting this to `false`
    /// accepts any certificate, including one presented by an intercepting
    /// party, and is intended only for test environments.
    #[serde(default = "default_verify")]
    pub verify: bool,

    /// Whether to offer hybrid post-quantum key exchange (`X25519MLKEM768`) on
    /// TLS 1.3 handshakes to this endpoint.
    ///
    /// When omitted or `null`, inherits the gateway's deployment-wide
    /// `upstream.tls.post_quantum_key_exchange` setting. Set `false` to force
    /// classical-only key exchange for an endpoint behind a middlebox that
    /// drops large PQ ClientHellos; set `true` to force hybrid PQC enabled even
    /// when `upstream.tls.post_quantum_key_exchange` is `false`.
    ///
    /// `/v1/realtime` uses deployment-wide `upstream.tls` rather than per-key
    /// TLS overrides; DashScope Fun-ASR (`/api-ws/v1/inference`) rejects a
    /// task before connecting upstream if its provider key sets any explicit
    /// per-key TLS override (including `post_quantum_key_exchange`).
    ///
    /// Bedrock requests sent through the AWS SDK ignore this setting and always
    /// use the SDK's default key-exchange groups. Other Bedrock requests honor
    /// it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_quantum_key_exchange: Option<bool>,
}

fn default_verify() -> bool {
    true
}

impl Default for ProviderKeyTls {
    fn default() -> Self {
        Self {
            ca_cert: None,
            verify: true,
            post_quantum_key_exchange: None,
        }
    }
}

impl ProviderKeyTls {
    /// Whether this leaves the connection exactly as the deployment-wide
    /// settings would build it, so the shared client can be reused.
    pub fn is_noop(&self) -> bool {
        self.ca_cert.as_ref().is_none_or(|p| p.trim().is_empty())
            && self.verify
            && self.post_quantum_key_exchange.is_none()
    }
}

/// The connection-level overrides one Provider Key applies to every
/// upstream request dispatched on its behalf.
///
/// Built from the key rather than read field-by-field at the dispatch
/// sites, so the gateway's per-key client cache has one key covering
/// every input that changes how the connection is made. `Hash` for that
/// cache; two keys configured identically share one connection pool.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UpstreamConnection {
    /// Trust settings for the connection, when they differ from the
    /// gateway's deployment-wide ones.
    pub tls: Option<ProviderKeyTls>,

    /// Hostname-to-addresses overrides applied instead of DNS resolution,
    /// from `resolve_addresses`. Empty when the key sets none; each entry
    /// carries its addresses in the order they are tried.
    pub resolve: Vec<(String, Vec<IpAddr>)>,
}

impl UpstreamConnection {
    /// Whether this leaves the connection exactly as the deployment-wide
    /// settings would build it, so the shared pool can be reused.
    ///
    /// [`ProviderKey::upstream_connection`] already answers `None` in that
    /// case, but the fields are public and the constructor is not the only
    /// way to reach [`client_for_provider_key`]: a value that configures
    /// nothing must not split the connection pool, and must not lose the
    /// per-worker pool it would otherwise dispatch on.
    ///
    /// [`client_for_provider_key`]: https://docs.rs/aisix-gateway
    pub fn is_noop(&self) -> bool {
        self.resolve.is_empty() && self.tls.as_ref().is_none_or(ProviderKeyTls::is_noop)
    }
}

impl ProviderKey {
    /// The OpenAI Chat configuration follows the Hub's provider and adapter precedence.
    pub fn openai_chat_endpoint(&self) -> Option<&ChatCompletionsEndpoint> {
        match (self.provider.as_str(), self.adapter) {
            ("anthropic", _) => None,
            ("openai", _) | (_, Some(Adapter::Openai)) => {
                self.apis.as_ref()?.chat_completions.as_ref()
            }
            _ => None,
        }
    }

    /// Whether embeddings and reranking use the native Cohere API in Foundry.
    pub fn uses_azure_cohere(&self) -> bool {
        self.azure_cohere && self.adapter == Some(Adapter::AzureOpenai)
    }

    /// The overrides this key's upstream connections are made with, or
    /// `None` when it configures none — the overwhelmingly common case,
    /// and the one that must keep sharing the gateway's connection pool.
    pub fn upstream_connection(&self) -> Option<UpstreamConnection> {
        let tls = self.tls.clone().filter(|t| !t.is_noop());
        let addresses = self
            .resolve_addresses
            .as_deref()
            .filter(|addrs| !addrs.is_empty());
        // `api_base` is parsed only for a key that has addresses for it.
        let resolve: Vec<(String, Vec<IpAddr>)> = addresses
            .and_then(|addrs| Some((self.base_hostname()?, addrs.to_vec())))
            .into_iter()
            .collect();
        if tls.is_none() && resolve.is_empty() {
            return None;
        }
        Some(UpstreamConnection { tls, resolve })
    }

    /// The hostname `api_base` dials, if it names one.
    ///
    /// Deliberately narrow. Resolving only what `api_base` names keeps the
    /// override to the endpoint the operator pointed at: a second protocol
    /// declared in `apis` on the SAME host is covered because it is the
    /// same name, and one on a different host keeps resolving normally
    /// rather than being silently redirected onto the private link.
    ///
    /// `None` for a base the gateway cannot parse as a URL, for one whose
    /// authority is an address literal, and for a key with no base at all:
    /// none of them has a name to resolve, so the connection is left
    /// exactly as it was.
    fn base_hostname(&self) -> Option<String> {
        let base = self.api_base.as_deref()?.trim();
        // An Azure key may name its resource alone, for the public endpoint.
        if self.adapter == Some(Adapter::AzureOpenai)
            && !base.is_empty()
            && !base.contains(['.', ':', '/'])
        {
            return Some(format!("{base}.openai.azure.com"));
        }
        match url::Url::parse(base).ok()?.host()? {
            url::Host::Domain(domain) => Some(domain.to_string()),
            url::Host::Ipv4(_) | url::Host::Ipv6(_) => None,
        }
    }
}

/// Default header-strip list for a freshly-created ProviderKey
/// on the passthrough endpoint, per issue #411. These four headers
/// are credentials that the upstream LLM provider has no legitimate
/// use for. Stripping by default protects against accidental
/// session-token disclosure. Removing a credential slot from this list
/// does not forward it on an inject route; that takes naming it in the
/// route's `forward_client_headers`.
pub fn default_strip_headers() -> Vec<String> {
    vec![
        "authorization".to_string(),
        "cookie".to_string(),
        "set-cookie".to_string(),
        "x-api-key".to_string(),
    ]
}

/// Normalize a single strip-list entry: trim whitespace, lowercase
/// ASCII. Returns `None` for entries that, post-trim, are empty or
/// reference-invalid HTTP header names. Non-ASCII chars survive
/// `to_ascii_lowercase` (no-op for them) but are unusual in practice.
/// the passthrough handler's `to_ascii_lowercase` comparison will
/// still match correctly.
fn normalize_strip_entry(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.to_ascii_lowercase())
}

/// Deserialize + normalize: drop empties, lowercase, dedup. Preserves
/// first-occurrence order so a hand-curated list reads sanely in the
/// dashboard. Per issue #411 audit MEDIUM-1.
fn deserialize_normalized_strip_headers<'de, D>(de: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize as _;
    let raw: Vec<String> = Vec::deserialize(de)?;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(raw.len());
    for entry in raw {
        if let Some(normalized) = normalize_strip_entry(&entry) {
            if seen.insert(normalized.clone()) {
                out.push(normalized);
            }
        }
    }
    Ok(out)
}

/// Provider-key category: `catalog` for curated providers, `byo` for
/// bring-your-own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TelemetryKind {
    Catalog,
    Byo,
}

impl TelemetryKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Catalog => "catalog",
            Self::Byo => "byo",
        }
    }
}

/// Telemetry attribution tags emitted with requests routed through this provider key.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct TelemetryTags {
    /// Provider-key category, such as `"catalog"` for curated providers or
    /// `"byo"` for bring-your-own providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<TelemetryKind>,

    /// Whether this provider is surfaced in the featured list.
    #[serde(default)]
    pub featured: bool,

    /// Branded provider slug for catalog entries, such as `"openai"` or
    /// `"anthropic"`. Bring-your-own providers leave this field unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branded_provider: Option<String>,

    /// Operator-defined label for this provider key, such as `"production"` or
    /// `"shared-test"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pk_label: Option<String>,

    /// Operator-defined label for bring-your-own entries, such as an internal
    /// team name. Catalog entries leave this field unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byo_label: Option<String>,
}

/// Per-`ProviderKey` request-shape overrides. Use these fields to rename
/// request body parameters, clamp supported numeric parameters, add fallback
/// outbound headers, add fallback outbound body fields, or remove outbound
/// body fields.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct RequestOverrides {
    /// `apply_param_renames` input. Top-level body keys named on the left are renamed to the right. Leave empty to preserve request parameter names.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub param_renames: HashMap<String, String>,

    /// Parameter constraints applied to the outbound request. If omitted,
    /// no clamping is applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_constraints: Option<ParamConstraints>,

    /// Top-level headers added to the outbound request, in place of any the
    /// caller sent under the same names. Values may reference the request context with `${...}`
    /// variables, such as `"${request.api_key.team_id}"`; a header whose
    /// variables do not all resolve is dropped rather than sent blank. See
    /// [`crate::header_template`] for the closed variable vocabulary.
    ///
    /// They do not replace a header the gateway itself sets: an entry naming
    /// the slot this ProviderKey's credential occupies is not applied. Use
    /// `forward_client_headers` to put the caller's own credential there
    /// instead. `content-type` and `content-length` are not applied: the
    /// gateway sets them from the body it sends.
    ///
    /// A passthrough route applies them when its `credential_mode` is
    /// `inject`, except to the headers describing the body it relays
    /// (`content-type`, `content-encoding`, `content-length`).
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub default_headers: HashMap<String, String>,

    /// The names in `default_headers` whose value was read from a secret
    /// store. Such a value is never a template. Never part of the document.
    #[serde(skip)]
    pub literal_headers: HashSet<String>,

    /// Inbound client headers forwarded to the upstream, as single-`*`
    /// glob patterns matched case-insensitively against the header name
    /// (`"anthropic-beta"`, `"x-trace-*"`, `"authorization"`). Empty — the
    /// default — forwards nothing, which is the behavior of every
    /// standard-protocol endpoint before AISIX-Cloud#1167.
    ///
    /// A header the caller sends more than once is forwarded with its
    /// first value only; the upstream receives one well-formed header
    /// rather than a list this gateway never interpreted. An HTTP/2
    /// caller may split `cookie` across several header fields, and only
    /// the first of them is forwarded.
    ///
    /// A header named here reaches the upstream whatever the gateway would
    /// otherwise do with it. Naming a credential slot — `authorization`,
    /// `proxy-authorization`, `x-api-key`, `api-key`, `x-goog-api-key`,
    /// `cookie`, and the AWS SigV4 trio `x-amz-security-token` /
    /// `x-amz-date` / `x-amz-content-sha256` — hands the upstream the
    /// caller's own credential in that slot. When the caller sent one in
    /// `authorization`, `x-api-key`, `api-key` or `x-goog-api-key`, this
    /// ProviderKey's own credential is not sent, whichever slot it would have
    /// occupied, so the upstream never receives both. That is what lets an
    /// internal service that already authorizes on the end user's
    /// `Authorization` keep doing so unchanged. Any OTHER header the
    /// gateway had already set is left alone: it selects how the exchange
    /// works, not who it is from.
    ///
    /// A credential slot, and `traceparent` / `tracestate`, are forwarded
    /// only when a pattern names them exactly — a glob such as `"*"` or
    /// `"x-*"` is a statement about the operator's own headers, not
    /// consent to hand a third party the caller's credential or to graft
    /// the caller's trace onto that party's telemetry.
    ///
    /// Two cases where a named header still does not reach the upstream. A
    /// `default_headers` entry of the same name wins it for every name
    /// except a credential slot: both are operator configuration and the
    /// static one is the more specific choice, but in a credential slot the
    /// forwarded value is precisely the one that was asked for, so it takes
    /// the slot from the static entry. And on an AWS Bedrock provider the
    /// request signer owns `authorization`, `x-amz-date`,
    /// `x-amz-content-sha256`, `x-amz-security-token`, `x-amz-target` and
    /// `x-amzn-bedrock-accept`, and drops any supplied value — a value
    /// there would not authenticate anyone: it either loses to the signer
    /// or breaks the signature.
    ///
    /// Naming a credential slot needs a data plane new enough to honor
    /// it; an older one refuses those names outright, so the pattern has
    /// no effect there rather than a different one.
    ///
    /// Headers whose forwarding would break the exchange rather than
    /// change who it comes from are never forwarded whatever the patterns
    /// say: `host`, the hop-by-hop headers that describe the caller's own
    /// connection, and the gateway's `x-aisix-*` namespace. The headers
    /// describing a body this gateway re-serializes or a response shape it
    /// parses (`content-type`, `content-length`, `accept`,
    /// `anthropic-version`, `x-stainless-*`) are excluded for the same
    /// reason. `traceparent` and `tracestate` are forwarded only when a
    /// pattern names them exactly — a glob is not read as consent to graft
    /// the caller's trace onto the upstream's telemetry.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forward_client_headers: Vec<String>,

    /// `apply_default_body_fields` input. Top-level body fields added
    /// when the caller did not set them. `serde_json::Map` preserves
    /// insertion order on serialize, matching the etcd round-trip.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub default_body_fields: Map<String, Value>,

    /// Fields removed from the outbound request body, each written as a
    /// dot-separated path of object keys (`"output_config.effort"`; a bare
    /// name such as `"top_k"` removes a top-level field). Paths address
    /// the body in the upstream's own protocol, after any translation, and
    /// are applied after every other request override, so a listed field
    /// never reaches the upstream. A path the request does not contain is
    /// ignored, and removing a nested field leaves its parent object in
    /// place. Array elements cannot be addressed.
    ///
    /// On Amazon Bedrock's Converse API each path is applied both to the
    /// request body and inside its `additionalModelRequestFields`, where a
    /// model's native fields travel, so one path covers a Bedrock model
    /// whichever Bedrock API serves the request.
    ///
    /// Use this when a client that cannot be changed sends a parameter the
    /// upstream rejects. Empty, the default, removes nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(inner(regex(pattern = r"^[^.]+(\.[^.]+)*$")))]
    pub drop_params: Vec<String>,
}

impl RequestOverrides {
    /// Whether these overrides change the outbound body, as opposed to only
    /// its headers.
    pub fn rewrites_body(&self) -> bool {
        !self.param_renames.is_empty()
            || self.param_constraints.is_some()
            || !self.default_body_fields.is_empty()
            || !self.drop_params.is_empty()
    }
}

/// Numeric range clamps applied to chat-completion request bodies.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct ParamConstraints {
    /// Upper bound for `temperature`. Values above this are clamped
    /// to this value. If omitted, no upper bound is applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_max: Option<f64>,

    /// Lower bound for `temperature`. Values below this are clamped
    /// to this value. If omitted, no lower bound is applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_min: Option<f64>,
}

/// Per-`ProviderKey` response-shape overrides. Use these fields to flatten
/// list-style content when needed or lift provider-specific reasoning content.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct ResponseOverrides {
    /// When `true`, the request-body `messages[*].content` array of text blocks gets flattened to a single string before dispatch.
    #[serde(default)]
    pub content_list_to_string: bool,

    /// Path used to extract reasoning content from the provider response.
    /// If omitted or empty, no reasoning field is lifted. Example:
    /// `"delta.reasoning_content"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_field: Option<String>,
}

impl Resource for ProviderKey {
    fn id(&self) -> &str {
        &self.runtime_id
    }

    fn name(&self) -> &str {
        &self.display_name
    }

    fn kind() -> &'static str {
        "provider_keys"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialises_minimal_provider_key() {
        let p: ProviderKey =
            serde_json::from_str(r#"{"display_name":"openai-prod","api_key":"sk-prod-xxxx"}"#)
                .unwrap();
        assert_eq!(p.display_name, "openai-prod");
        assert_eq!(p.api_key, "sk-prod-xxxx");
        assert!(p.api_base.is_none());
    }

    #[test]
    fn deserialises_with_api_base() {
        let p: ProviderKey = serde_json::from_str(
            r#"{"display_name":"openai-proxy","api_key":"sk-x","api_base":"https://proxy.example.com/v1"}"#,
        )
        .unwrap();
        assert_eq!(p.api_base.as_deref(), Some("https://proxy.example.com/v1"));
    }

    #[test]
    fn tolerates_unknown_fields_for_forward_compat() {
        // cp-api may ship new fields ahead of the DP rolling out; serde
        // must accept them. The write path still rejects them via the
        // strict schema validator (validate_provider_key in
        // models/schema.rs).
        let p: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k","extra":1}"#).unwrap();
        assert_eq!(p.display_name, "x");
    }

    // ---- `resolve_addresses` ----

    fn pk(json: serde_json::Value) -> ProviderKey {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn a_key_with_no_overrides_dispatches_on_the_shared_pool() {
        let key = pk(serde_json::json!({
            "display_name": "plain",
            "api_key": "sk-x",
            "api_base": "https://api.example.com/v1",
            "tls": {},
        }));
        assert_eq!(key.upstream_connection(), None);
    }

    #[test]
    fn resolve_addresses_override_the_api_base_hostname() {
        let key = pk(serde_json::json!({
            "display_name": "private-link",
            "api_key": "sk-x",
            "api_base": "https://vendor.example.com:8443/v1",
            "resolve_addresses": ["10.1.2.3"],
        }));
        let conn = key.upstream_connection().expect("an override is set");
        assert_eq!(conn.tls, None);
        assert_eq!(
            conn.resolve,
            vec![(
                "vendor.example.com".to_string(),
                vec!["10.1.2.3".parse::<IpAddr>().unwrap()]
            )]
        );
    }

    /// Order is the operator's, and it is the order the connector tries.
    /// Sorting or deduplicating here would quietly change which address a
    /// request lands on first.
    #[test]
    fn several_addresses_keep_the_order_they_were_written_in() {
        let key = pk(serde_json::json!({
            "display_name": "multi-az",
            "api_key": "sk-x",
            "api_base": "https://vendor.example.com/v1",
            "resolve_addresses": ["10.0.3.9", "10.0.1.4", "2001:db8::7"],
        }));
        let (host, addrs) = key.upstream_connection().unwrap().resolve.remove(0);
        assert_eq!(host, "vendor.example.com");
        assert_eq!(
            addrs,
            ["10.0.3.9", "10.0.1.4", "2001:db8::7"]
                .map(|a| a.parse::<IpAddr>().unwrap())
                .to_vec()
        );
    }

    /// The override follows the NAME, so a second protocol declared on
    /// the same host is covered by the same entry — and one on a
    /// different host is deliberately not, rather than being silently
    /// redirected onto the private link.
    #[test]
    fn resolve_addresses_are_scoped_to_the_api_base_hostname() {
        let key = pk(serde_json::json!({
            "display_name": "two-surfaces",
            "api_key": "sk-x",
            "api_base": "https://vendor.example.com/v1",
            "apis": {
                "messages": {"base": "https://elsewhere.example.net/v1"},
                "responses": {"base": "https://vendor.example.com/openai"},
            },
            "resolve_addresses": ["2001:db8::5"],
        }));
        let addr: IpAddr = "2001:db8::5".parse().unwrap();
        assert_eq!(
            key.upstream_connection().unwrap().resolve,
            vec![("vendor.example.com".to_string(), vec![addr])]
        );
    }

    /// Nothing to resolve: an address literal in the base URL is already
    /// the connection target, a key with no base has no hostname at all,
    /// and an empty list asks for nothing. All three leave the connection
    /// exactly as it was.
    #[test]
    fn resolve_addresses_are_inert_without_a_hostname_to_override() {
        for (base, addrs) in [
            (None, serde_json::json!(["10.1.2.3"])),
            (Some("https://10.0.0.7/v1"), serde_json::json!(["10.1.2.3"])),
            (
                Some("https://[2001:db8::1]/v1"),
                serde_json::json!(["10.1.2.3"]),
            ),
            (Some("https://vendor.example.com/v1"), serde_json::json!([])),
        ] {
            let mut doc = serde_json::json!({
                "display_name": "no-hostname",
                "api_key": "sk-x",
                "resolve_addresses": addrs,
            });
            if let Some(base) = base {
                doc["api_base"] = serde_json::json!(base);
            }
            assert_eq!(pk(doc).upstream_connection(), None, "base {base:?}");
        }
    }

    /// The two overrides are independent, and a key setting both must get
    /// one client carrying both — not one of the two.
    #[test]
    fn tls_and_resolve_addresses_travel_together() {
        let key = pk(serde_json::json!({
            "display_name": "both",
            "api_key": "sk-x",
            "api_base": "https://vendor.example.com/v1",
            "resolve_addresses": ["10.1.2.3"],
            "tls": {"verify": false},
        }));
        let conn = key.upstream_connection().expect("an override is set");
        assert_eq!(conn.tls.map(|t| t.verify), Some(false));
        assert_eq!(conn.resolve.len(), 1);
    }

    /// A value that is not an address fails the row rather than being
    /// ignored: the operator asked for a specific connection target, and
    /// dialling the DNS one instead would be a silent downgrade.
    #[test]
    fn a_non_address_entry_is_rejected() {
        let err = serde_json::from_value::<ProviderKey>(serde_json::json!({
            "display_name": "bad",
            "api_key": "sk-x",
            "resolve_addresses": ["10.1.2.3", "vendor.example.com"],
        }))
        .unwrap_err();
        assert!(err.to_string().contains("invalid IP address"), "{err}");
    }

    #[test]
    fn a_credential_is_read_without_what_surrounds_it() {
        let read = |api_key: &str| {
            let document = serde_json::json!({"display_name": "k", "api_key": api_key});
            serde_json::from_value::<ProviderKey>(document)
                .unwrap()
                .api_key
        };
        for around in [
            "\u{feff}",
            "\u{200b}",
            "\u{a0}",
            " \r\n",
            "\u{feff} \u{200b}\n",
        ] {
            for text in ["sk-1 a\u{feff}b", r#"{"region": "$secret://file/r"}"#] {
                assert_eq!(read(&format!("{around}{text}{around}")), text);
            }
            // Refused as a reference, which is the whole value or none.
            let reference = format!("{around}$secret://file/a");
            assert_eq!(read(&reference), reference);
        }
    }

    #[test]
    fn accepts_canonical_api_key_spelling() {
        let p: ProviderKey =
            serde_json::from_str(r#"{"display_name":"openai-prod","api_key":"sk-prod-xxxx"}"#)
                .unwrap();
        assert_eq!(p.api_key, "sk-prod-xxxx");
    }

    #[test]
    fn the_retired_secret_spelling_no_longer_deserialises() {
        let err = serde_json::from_str::<ProviderKey>(
            r#"{"display_name":"openai-prod","secret":"sk-legacy"}"#,
        )
        .expect_err("`secret` is no longer read as `api_key`");
        assert!(err.to_string().contains("missing field `api_key`"), "{err}");
    }

    #[test]
    fn resource_trait_routes_through_display_name() {
        let mut p: ProviderKey =
            serde_json::from_str(r#"{"display_name":"openai-prod","api_key":"sk-x"}"#).unwrap();
        p.runtime_id = "uuid-pk-1".into();
        assert_eq!(<ProviderKey as Resource>::kind(), "provider_keys");
        assert_eq!(p.id(), "uuid-pk-1");
        assert_eq!(p.name(), "openai-prod");
    }

    // ---- issue #302 Phase A skeleton ----

    #[test]
    fn legacy_payload_without_phase_a_fields_deserialises_with_defaults() {
        // Wire-shape proof for the on-disk compatibility contract: an
        // existing payload from before Phase A (no `provider`, no
        // `adapter`, no `telemetry_tags`) must still deserialize, and
        // the new fields must land at their zero values.
        let p: ProviderKey = serde_json::from_str(
            r#"{"display_name":"openai-prod","api_key":"sk-x","api_base":"https://api.openai.com/v1"}"#,
        )
        .unwrap();
        assert_eq!(p.provider, "");
        assert_eq!(p.adapter, None);
        assert_eq!(p.telemetry_tags, TelemetryTags::default());
    }

    #[test]
    fn payload_with_all_phase_a_fields_deserialises() {
        let p: ProviderKey = serde_json::from_str(
            r#"{
                "display_name": "deepseek-prod",
                "api_key": "sk-x",
                "api_base": "https://api.deepseek.com/v1",
                "provider": "deepseek",
                "adapter": "openai",
                "telemetry_tags": {
                    "kind": "catalog",
                    "featured": true,
                    "branded_provider": "deepseek",
                    "pk_label": "production"
                }
            }"#,
        )
        .unwrap();
        assert_eq!(p.provider, "deepseek");
        assert_eq!(p.adapter, Some(Adapter::Openai));
        assert_eq!(p.telemetry_tags.kind, Some(TelemetryKind::Catalog));
        assert!(p.telemetry_tags.featured);
        assert_eq!(
            p.telemetry_tags.branded_provider.as_deref(),
            Some("deepseek")
        );
        assert_eq!(p.telemetry_tags.pk_label.as_deref(), Some("production"));
        assert_eq!(p.telemetry_tags.byo_label, None);
    }

    #[test]
    fn byo_telemetry_shape_deserialises() {
        // BYO entries have null branded_provider and a non-null
        // byo_label — the dual-label shape Phase A introduces.
        let p: ProviderKey = serde_json::from_str(
            r#"{
                "display_name": "internal-llm",
                "api_key": "sk-x",
                "telemetry_tags": {
                    "kind": "byo",
                    "branded_provider": null,
                    "byo_label": "platform-team"
                }
            }"#,
        )
        .unwrap();
        assert_eq!(p.telemetry_tags.kind, Some(TelemetryKind::Byo));
        assert!(!p.telemetry_tags.featured);
        assert_eq!(p.telemetry_tags.branded_provider, None);
        assert_eq!(p.telemetry_tags.byo_label.as_deref(), Some("platform-team"));
    }

    #[test]
    fn telemetry_tags_tolerates_unknown_field_for_forward_compat() {
        // cp-api may ship a new tag ahead of the DP rolling out; serde
        // must accept it. The write path still rejects it via the
        // strict schema validator (validate_provider_key in
        // models/schema.rs).
        let p: ProviderKey = serde_json::from_str(
            r#"{
                "display_name": "x",
                "api_key": "k",
                "telemetry_tags": { "unknown_tag": "v", "featured": true }
            }"#,
        )
        .unwrap();
        assert!(p.telemetry_tags.featured);
    }

    #[test]
    fn adapter_rejects_unknown_string() {
        // `adapter` is the closed `Adapter` enum — unknown shape
        // strings must fail loudly rather than silently fall through.
        let r: Result<ProviderKey, _> = serde_json::from_str(
            r#"{"display_name":"x","api_key":"k","adapter":"not-a-real-adapter"}"#,
        );
        assert!(r.is_err());
    }

    #[test]
    fn round_trip_omits_default_phase_a_fields() {
        // A ProviderKey built without setting the Phase A fields
        // serializes with `provider:""` and `telemetry_tags` defaulted,
        // and `adapter` / `request` / `response` absent (skipped
        // because None). Re-deserializing must reproduce the original
        // struct.
        let original = ProviderKey {
            tags: Default::default(),
            display_name: "openai-prod".into(),
            api_key: "sk-x".into(),
            api_base: None,
            provider: String::new(),
            adapter: None,
            api_version: None,
            azure_cohere: false,
            apis: None,
            telemetry_tags: TelemetryTags::default(),
            request: None,
            response: None,
            strip_headers: default_strip_headers(),
            tls: None,
            resolve_addresses: None,
            unresolved_secret: None,
            runtime_id: String::new(),
        };
        let s = serde_json::to_string(&original).unwrap();
        let back: ProviderKey = serde_json::from_str(&s).unwrap();
        assert_eq!(original, back);
    }

    /// A stored document written before `tls` existed must keep loading,
    /// and must land on "verify, no extra roots" rather than on a derived
    /// `Default` that would leave `verify` false.
    #[test]
    fn a_document_without_tls_loads_with_no_override() {
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"legacy","api_key":"sk-x","strip_headers":[]}"#,
        )
        .unwrap();
        assert!(pk.tls.is_none());
    }

    /// `tls: {}` and `tls: {"ca_cert": ...}` both have to verify unless
    /// the operator says otherwise, since `verify` is the one field whose
    /// absent value is dangerous.
    #[test]
    fn tls_verify_defaults_to_on_when_the_block_omits_it() {
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"n","api_key":"k","strip_headers":[],"tls":{}}"#,
        )
        .unwrap();
        let tls = pk.tls.expect("tls block present");
        assert!(tls.verify);
        assert!(
            tls.is_noop(),
            "an empty block must not split the client pool"
        );

        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"n","api_key":"k","strip_headers":[],
                "tls":{"ca_cert":"-----BEGIN CERTIFICATE-----\nx\n-----END CERTIFICATE-----\n"}}"#,
        )
        .unwrap();
        let tls = pk.tls.expect("tls block present");
        assert!(tls.verify);
        assert!(!tls.is_noop());
    }

    // ---- issue #302 Phase A2.5: ProviderKey.request / .response ----

    #[test]
    fn legacy_payload_without_request_response_blocks_deserialises_to_none() {
        // Backward-compat: an existing on-disk payload that pre-dates
        // the Phase A2.5 PR must still deserialize, and `request` /
        // `response` must land at `None`.
        let p: ProviderKey =
            serde_json::from_str(r#"{"display_name":"openai-prod","api_key":"sk-x"}"#).unwrap();
        assert!(p.request.is_none());
        assert!(p.response.is_none());
    }

    #[test]
    fn request_overrides_empty_object_deserialises_to_defaults() {
        // `{"request": {}}` must succeed and yield an all-default
        // RequestOverrides — empty maps, no constraints.
        let p: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k","request":{}}"#).unwrap();
        let req = p.request.expect("request was Some");
        assert!(req.param_renames.is_empty());
        assert!(req.param_constraints.is_none());
        assert!(req.default_headers.is_empty());
        assert!(req.default_body_fields.is_empty());
    }

    #[test]
    fn request_overrides_full_payload_deserialises() {
        // Mirror the on-disk example in issue #302 §5 exactly.
        let p: ProviderKey = serde_json::from_str(
            r#"{
                "display_name": "deepseek-prod",
                "api_key": "sk-x",
                "request": {
                    "param_renames":      { "max_completion_tokens": "max_tokens" },
                    "param_constraints":  { "temperature_max": 1.0 },
                    "default_headers":    { "X-Foo": "bar" },
                    "default_body_fields": { "safe_prompt": true }
                }
            }"#,
        )
        .unwrap();
        let req = p.request.expect("request was Some");
        assert_eq!(
            req.param_renames.get("max_completion_tokens"),
            Some(&"max_tokens".to_string())
        );
        let constraints = req.param_constraints.expect("param_constraints was Some");
        assert_eq!(constraints.temperature_max, Some(1.0));
        assert_eq!(constraints.temperature_min, None);
        assert_eq!(req.default_headers.get("X-Foo"), Some(&"bar".to_string()));
        assert_eq!(
            req.default_body_fields.get("safe_prompt"),
            Some(&serde_json::Value::Bool(true))
        );
    }

    #[test]
    fn request_overrides_tolerates_unknown_field_for_forward_compat() {
        // cp-api may ship new override fields ahead of the DP rolling
        // out; serde must accept them. Typos on the write path are
        // still rejected by the strict schema validator
        // (validate_provider_key in models/schema.rs).
        let p: ProviderKey = serde_json::from_str(
            r#"{
                "display_name": "x",
                "api_key": "k",
                "request": { "param_rename": {}, "default_headers": { "X-Foo": "bar" } }
            }"#,
        )
        .unwrap();
        let req = p.request.expect("request was Some");
        assert_eq!(req.default_headers.get("X-Foo"), Some(&"bar".to_string()));
    }

    #[test]
    fn response_overrides_empty_object_deserialises_to_defaults() {
        let p: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k","response":{}}"#).unwrap();
        let resp = p.response.expect("response was Some");
        assert!(!resp.content_list_to_string);
        assert!(resp.reasoning_field.is_none());
    }

    #[test]
    fn response_overrides_full_payload_deserialises() {
        // Mirror the on-disk example in issue #302 §5 exactly.
        let p: ProviderKey = serde_json::from_str(
            r#"{
                "display_name": "deepseek-prod",
                "api_key": "sk-x",
                "response": {
                    "content_list_to_string": false,
                    "reasoning_field":        "delta.reasoning_content"
                }
            }"#,
        )
        .unwrap();
        let resp = p.response.expect("response was Some");
        assert!(!resp.content_list_to_string);
        assert_eq!(
            resp.reasoning_field.as_deref(),
            Some("delta.reasoning_content")
        );
    }

    #[test]
    fn response_overrides_tolerates_unknown_field_for_forward_compat() {
        // cp-api may ship new override fields ahead of the DP rolling
        // out; serde must accept them (the strict write-path schema
        // still rejects them — validate_provider_key in models/schema.rs).
        let p: ProviderKey = serde_json::from_str(
            r#"{
                "display_name": "x",
                "api_key": "k",
                "response": { "reasoning_fields": "delta.foo", "reasoning_field": "delta.bar" }
            }"#,
        )
        .unwrap();
        let resp = p.response.expect("response was Some");
        assert_eq!(resp.reasoning_field.as_deref(), Some("delta.bar"));
    }

    #[test]
    fn param_constraints_round_trips() {
        // Both clamps set → both come back identical after a
        // JSON round-trip. f64 equality holds for finite values.
        let original = ParamConstraints {
            temperature_max: Some(1.0),
            temperature_min: Some(0.0),
        };
        let s = serde_json::to_string(&original).unwrap();
        let back: ParamConstraints = serde_json::from_str(&s).unwrap();
        assert_eq!(back.temperature_max, Some(1.0));
        assert_eq!(back.temperature_min, Some(0.0));
    }

    #[test]
    fn param_constraints_tolerates_unknown_field_for_forward_compat() {
        // cp-api may ship a new clamp ahead of the DP rolling out;
        // serde must accept it (the strict write-path schema still
        // rejects it — validate_provider_key in models/schema.rs).
        let c: ParamConstraints =
            serde_json::from_str(r#"{"top_p_max": 0.9, "temperature_max": 1.0}"#).unwrap();
        assert_eq!(c.temperature_max, Some(1.0));
    }

    // ---- Issue #411 strip_headers deserialize/normalize ----

    fn pk_with_strip(strip_json: &str) -> ProviderKey {
        let json = format!(r#"{{"display_name":"x","api_key":"sk","strip_headers":{strip_json}}}"#);
        serde_json::from_str(&json).unwrap()
    }

    #[test]
    fn strip_headers_default_applies_when_field_absent() {
        let pk: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"sk"}"#).unwrap();
        assert_eq!(pk.strip_headers, default_strip_headers());
    }

    #[test]
    fn strip_headers_explicit_empty_array_is_preserved() {
        // The "customer cleared all defaults" override case must
        // produce an empty Vec, NOT fall through to the default.
        let pk = pk_with_strip("[]");
        assert!(pk.strip_headers.is_empty());
    }

    #[test]
    fn strip_headers_trims_whitespace() {
        // Without the normalize hook, "  cookie  " would never match
        // an inbound `cookie` header → silent credential leak.
        let pk = pk_with_strip(r#"["  cookie  ", "\tauthorization\n"]"#);
        assert_eq!(pk.strip_headers, vec!["cookie", "authorization"]);
    }

    #[test]
    fn strip_headers_lowercases_input() {
        let pk = pk_with_strip(r#"["Authorization", "COOKIE", "X-Custom-Header"]"#);
        assert_eq!(
            pk.strip_headers,
            vec!["authorization", "cookie", "x-custom-header"]
        );
    }

    #[test]
    fn strip_headers_drops_empty_entries() {
        // Operators pasting from a comma-split tool may end up with
        // stray empty strings. Silently ignored, not fatal.
        let pk = pk_with_strip(r#"["", "  ", "cookie", ""]"#);
        assert_eq!(pk.strip_headers, vec!["cookie"]);
    }

    #[test]
    fn strip_headers_dedupes_case_insensitively() {
        // Customer accidentally added "Cookie" and "cookie" both.
        // Dedup post-lowercase. First-occurrence order is preserved
        // so the dashboard reads sanely.
        let pk = pk_with_strip(r#"["Cookie", "x-trace", "cookie", "X-Trace"]"#);
        assert_eq!(pk.strip_headers, vec!["cookie", "x-trace"]);
    }

    #[test]
    fn provider_key_tls_post_quantum_key_exchange_override_semantics() {
        // Omitted -> None -> noop
        let default_tls: ProviderKeyTls = serde_json::from_str(r#"{}"#).unwrap();
        assert_eq!(default_tls.post_quantum_key_exchange, None);
        assert!(default_tls.is_noop());
        let serialized = serde_json::to_string(&default_tls).unwrap();
        assert!(!serialized.contains("post_quantum_key_exchange"));

        // Explicit false -> not noop
        let disabled: ProviderKeyTls =
            serde_json::from_str(r#"{"post_quantum_key_exchange":false}"#).unwrap();
        assert_eq!(disabled.post_quantum_key_exchange, Some(false));
        assert!(!disabled.is_noop());

        // Explicit true -> NOT noop (can override gateway-wide upstream.tls.post_quantum_key_exchange=false)
        let enabled: ProviderKeyTls =
            serde_json::from_str(r#"{"post_quantum_key_exchange":true}"#).unwrap();
        assert_eq!(enabled.post_quantum_key_exchange, Some(true));
        assert!(!enabled.is_noop());

        let key = pk(serde_json::json!({
            "display_name": "pqc-override",
            "api_key": "sk-x",
            "api_base": "https://api.example.com/v1",
            "tls": {"post_quantum_key_exchange": true},
        }));
        let conn = key
            .upstream_connection()
            .expect("explicit true must produce a dedicated UpstreamConnection");
        assert_eq!(
            conn.tls.as_ref().and_then(|t| t.post_quantum_key_exchange),
            Some(true)
        );
    }

    #[test]
    fn a_bare_azure_resource_name_resolves_to_its_host() {
        let doc = |adapter: &str| {
            pk(serde_json::json!({
                "display_name": "az", "api_key": "k", "adapter": adapter,
                "api_base": "acme-east", "resolve_addresses": ["10.1.2.3"],
            }))
        };
        assert_eq!(
            doc("azure-openai").upstream_connection().unwrap().resolve[0].0,
            "acme-east.openai.azure.com"
        );
        assert_eq!(doc("openai").upstream_connection(), None);
    }
}
