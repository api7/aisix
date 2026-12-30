//! `AzureOpenAiBridge` — family Bridge for [`Adapter::AzureOpenai`].
//!
//! Wire shape is OpenAI chat-completions (parsers reused from
//! `aisix-provider-openai::wire`). Azure differs on three axes:
//!
//! 1. **URL pattern** — deployment-keyed:
//!    `https://<resource>.openai.azure.com/openai/deployments/<deployment>/chat/completions?api-version=<version>`
//! 2. **Auth header** — `api-key: <secret>` (NOT `Authorization: Bearer`)
//! 3. **Response extension** — Azure adds `prompt_filter_results` /
//!    `content_filter_results` blocks; the reused OpenAI parsers
//!    tolerate them via serde's default-deny-on-known behavior.
//!
//! Override apply pipeline (request body + headers) mirrors
//! `OpenAiBridge` and reuses the helpers from
//! `aisix_provider_openai::overrides`.

use aisix_core::{RequestOverrides, ResponseOverrides};
use aisix_gateway::upstream_http::with_deadline;
use aisix_gateway::{
    apply_request_headers, Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream,
    ChatFormat, ChatResponse, EmbeddingRequest, EmbeddingResponse, SseDecoder, SseEvent,
    UpstreamHeaderContext,
};
use async_trait::async_trait;
use futures::StreamExt;
use http::{
    header::{HeaderName, HeaderValue},
    HeaderMap,
};
use reqwest::{header, Client, StatusCode};
use serde_json::Value;
use std::time::{Duration, Instant};

use aisix_provider_openai::overrides::{
    apply_content_list_to_string, apply_default_body_fields, apply_drop_params,
    apply_param_constraints, apply_param_renames_tracking, extract_reasoning_field,
};
use aisix_provider_openai::wire::{
    build_request, embed_request_body, embed_response_into, messages_with_system_policy,
    response_into_chat_response_from, stream_chunk_into_chat_chunks,
    translated_chat_has_mid_instruction, with_system_placement_hint, DeveloperRoleMode,
    OpenAiEmbedResponse, OpenAiRequest, OpenAiResponse, OpenAiStreamChunk, ToolCallIndexer,
};
use aisix_provider_openai::{
    close_strict_response_format_schema, request_bytes, unrewritten_chat_body, WithModel,
};

use crate::aad_token_mint::TokenMinter;
use crate::endpoint::{
    auth_header, cohere_auth_header, cohere_endpoint_url, AzureOperation, CohereOperation,
};
use crate::wire;

use std::sync::Arc;

/// Azure API version `2024-10-21`, the chat default, has a request-message
/// union that does not define `developer`. Azure documents developer instructions
/// as functionally equivalent to system instructions, so both chat paths map
/// them to the supported `system` wire role.
const AZURE_DEVELOPER_ROLE_MODE: DeveloperRoleMode = DeveloperRoleMode::MapToSystem;

/// Family Bridge for Azure OpenAI Service.
pub struct AzureOpenAiBridge {
    client: Client,
    /// Static `name()` returned to the Hub. Distinct from `"openai"`
    /// so dashboards can split Azure traffic from canonical OpenAI
    /// traffic in metrics.
    name: &'static str,
    /// In-process AAD token cache + minter. Used only when the
    /// inbound `ProviderKey.api_key` parses to the AAD branch; the
    /// api-key branch bypasses this entirely. `Arc` so the bridge
    /// remains cheaply clonable for callers that share it across
    /// Hub registrations.
    token_minter: Arc<TokenMinter>,
    /// Test-only POST URL override. When set, [`Bridge::chat`] /
    /// [`Bridge::chat_stream`] still run resolve / validation /
    /// header / body building against the real `AzureUpstreamRef`,
    /// but the final HTTP request goes to this URL instead of
    /// `<resource>.openai.azure.com`. Lets wiremock cover the
    /// full bridge entry point (not only the helper sub-fns).
    #[cfg(test)]
    url_override: Option<String>,
}

impl AzureOpenAiBridge {
    /// Construct an Azure OpenAI bridge with the canonical name
    /// `"azure-openai"`. The Hub looks this up via [`Bridge::name`]
    /// when emitting per-request metrics (provider label).
    pub fn new() -> Self {
        Self::with_client(default_client())
    }

    /// Construct an Azure OpenAI bridge with a caller-supplied
    /// [`reqwest::Client`]. Useful when downstream callers want to
    /// share a connection pool with other bridges or pin custom
    /// timeouts. Public surface — not test-only.
    pub fn with_client(client: Client) -> Self {
        Self {
            token_minter: Arc::new(TokenMinter::new(client.clone())),
            client,
            name: "azure-openai",
            #[cfg(test)]
            url_override: None,
        }
    }

    /// The client this dispatch runs on: the bridge's shared one, unless
    /// the resolved Provider Key carries its own connection overrides
    /// (TLS trust settings, a name-resolution address). The token
    /// minter deliberately keeps the shared client — it talks to the
    /// identity provider, not to the key's `api_base`, and an override
    /// declared for the model endpoint says nothing about that host.
    fn client_for(&self, ctx: &BridgeContext) -> Client {
        aisix_gateway::upstream_tls::client_for_provider_key(
            &self.client,
            ctx.provider_key.upstream_connection().as_ref(),
        )
    }

    /// Test-only seam: replace the AAD token endpoint host on the
    /// internal minter (without touching the chat-completions URL
    /// override on `url_override`). Used by AAD-flow tests so
    /// `client_credentials` POSTs land on a wiremock instance.
    #[cfg(test)]
    pub(crate) fn with_aad_token_endpoint_override(mut self, url: impl Into<String>) -> Self {
        self.token_minter =
            Arc::new(TokenMinter::new(self.client.clone()).with_token_endpoint_override(url));
        self
    }

    /// Resolve the URL the bridge will POST to for `operation`; tests can
    /// override the chat-completions one via [`Self::with_url_override`].
    fn resolve_url(
        &self,
        ctx: &BridgeContext,
        deployment: &str,
        operation: AzureOperation,
    ) -> Result<aisix_gateway::url_cache::EndpointUrl, BridgeError> {
        #[cfg(test)]
        if let Some(u) = self
            .url_override
            .as_ref()
            .filter(|_| operation == AzureOperation::ChatCompletions)
        {
            // Uncached, and handed over as a raw string so reqwest
            // parses it exactly as it always did: the override exists so
            // wiremock can stand in for a canonical Azure host, and each
            // test server is a different port under one `api_base`.
            // Validated first, so a test sees the refusal production gives.
            AzureUpstreamRef::resolve(deployment, ctx.provider_key.api_base.as_deref())?;
            return Ok(aisix_gateway::url_cache::EndpointUrl::Unparsed(u.clone()));
        }
        crate::endpoint::endpoint_url(
            &ctx.provider_key_id,
            &ctx.provider_key,
            deployment,
            operation,
        )
    }

    /// Test-only seam: rewrite the POST URL so wiremock can stand
    /// in for `<resource>.openai.azure.com`. Header / body / resolve
    /// / validation paths still run normally against the canonical
    /// api_base configured on the ProviderKey.
    #[cfg(test)]
    pub(crate) fn with_url_override(mut self, url: impl Into<String>) -> Self {
        self.url_override = Some(url.into());
        self
    }

    /// The credential for this request, and how long it took to get: the
    /// upstream call gets what is left of the deadline.
    async fn resolve_auth(
        &self,
        ctx: &BridgeContext,
    ) -> Result<(AzureCredential, Duration), BridgeError> {
        let started = Instant::now();
        let credential =
            resolve_credential_with(&ctx.provider_key.api_key, &self.token_minter, ctx.deadline)
                .await?;
        Ok((credential, started.elapsed()))
    }
}

impl Default for AzureOpenAiBridge {
    fn default() -> Self {
        Self::new()
    }
}

fn default_client() -> Client {
    aisix_gateway::client_builder()
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// Parsed Azure upstream reference resolved from a provider_key's
/// `api_base` + the request's upstream model id.
///
/// Azure's chat-completions URL pattern (per
/// <https://learn.microsoft.com/en-us/azure/ai-services/openai/reference>):
///
/// ```text
/// https://<resource>.openai.azure.com/openai/deployments/<deployment>/chat/completions?api-version=<version>
/// ```
///
/// - `resource` — the Azure resource name, e.g. `acme-prod-west-us`
/// - `deployment` — operator-named deployment, e.g. `gpt4o-prod`
///
/// The URL itself (route, version, operation path) is built by
/// [`crate::endpoint_url`]; this type only resolves `api_base`.
///
/// The resolver is intentionally cautious — any missing piece produces
/// a clear `BridgeError::Config` so an operator can fix the
/// registration before traffic ever hits Azure.
/// **Construction**: marked `#[non_exhaustive]` so future field
/// additions don't break downstream crates. External callers should
/// always go through [`Self::resolve`]; in-crate tests can use
/// `..Default::default()`-style struct-literal completion (no
/// `Default` impl is offered yet, but the `Debug` derive lets test
/// failures dump the full shape).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AzureUpstreamRef {
    pub resource: String,
    pub deployment: String,
    /// Operator-supplied upstream base URL (kept as written, less a
    /// trailing `/openai` or `/openai/v1`), used when
    /// `ProviderKey.api_base` does NOT match the canonical
    /// `<resource>.openai.azure.com` host shape. Set for corporate
    /// proxies, private-VPC endpoints, mock services. When `Some(_)`,
    /// `resource` is empty and `chat_completions_url()` builds the
    /// URL off this override instead of `<resource>.openai.azure.com`.
    ///
    /// Fixes api7/ai-gateway#391 — pre-fix builds rejected any
    /// `api_base` whose host didn't end in `.openai.azure.com`
    /// with a `Config` error, blocking BYO override deployments.
    ///
    /// **Typo caveat**: this override mode accepts any HTTP/HTTPS
    /// URL. A typo like `https://acme.openai.azur.com` (missing
    /// `e`) no longer errors at resolve time — it silently activates
    /// override mode and routes traffic to wherever that domain
    /// resolves. Operators are responsible for double-checking the
    /// URL. Same risk model as the OpenAI / Anthropic / Bedrock
    /// bridges, which already accept arbitrary operator-supplied
    /// `api_base`. The trade-off is intentional: enabling corporate-
    /// proxy / private-VPC / mock deployments requires accepting
    /// arbitrary hosts.
    ///
    /// **Path preservation**: an `api_base` with an internal path
    /// segment (e.g. `https://corp-proxy/azure-passthrough`) is
    /// preserved verbatim. The bridge appends `/openai/deployments/<d>/...`
    /// to whatever the operator supplied, including any internal
    /// prefix. A trailing `/openai` or `/openai/v1` is the exception:
    /// it is the route prefix itself, so it is dropped before any route
    /// is appended.
    pub upstream_override: Option<String>,
}

impl AzureUpstreamRef {
    /// The version chat completions, embeddings and audio transcription /
    /// translation use when the Provider Key sets no `api_version` (see
    /// [`crate::AzureOperation::default_api_version`]). Azure deprecates
    /// older versions on a published schedule:
    /// <https://learn.microsoft.com/en-us/azure/ai-services/openai/api-version-deprecation>.
    ///
    /// Pinned at a GA shape (`YYYY-MM-DD`, no `-preview` suffix) so a
    /// future bump can't silently re-introduce a preview default.
    pub const DEFAULT_API_VERSION: &'static str = "2024-10-21";

    /// Resolve from the deployment name + an optional pre-parsed
    /// `api_base`.
    ///
    /// `deployment` must match `[A-Za-z0-9._-]+` and not be dots only, and
    /// the resolved `resource` must match `[A-Za-z0-9_-]+`: a `?`, `#`, `/`,
    /// whitespace, or a `.`/`..` path segment would let a configured value
    /// redirect the dispatch or override the pinned API version.
    pub fn resolve(deployment: &str, api_base: Option<&str>) -> Result<Self, BridgeError> {
        validate_deployment_name(deployment)?;
        let (resource, upstream_override) = Self::resolve_api_base(api_base)?;
        Ok(Self {
            resource,
            deployment: deployment.to_string(),
            upstream_override,
        })
    }

    /// The `(resource, upstream_override)` pair an `api_base` names, for
    /// [`Self::resolve`] and the routes that are not deployment-scoped.
    fn resolve_api_base(api_base: Option<&str>) -> Result<(String, Option<String>), BridgeError> {
        let base = api_base.unwrap_or_default().trim();
        if base.is_empty() {
            return Err(BridgeError::InvalidUpstreamConfig(
                "azure provider_key has no api_base — \
                 expected https://<resource>.openai.azure.com, a bare resource name, \
                 or an override URL (https://<host>[:<port>][/<path>])"
                    .into(),
            ));
        }

        // The scheme is case-insensitive (RFC 3986 §3.1), and the control
        // plane saves `HTTPS://…` as written.
        let scheme = ["https://", "http://"].into_iter().find(|scheme| {
            base.get(..scheme.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(scheme))
        });
        if let Some(scheme) = scheme {
            let rest = &base[scheme.len()..];
            // Canonical form: split off the leading host segment
            // before the first `.`. If the remainder of the host is
            // `openai.azure.com` and the segment is a resource name,
            // extract the resource as today. Otherwise (another host, or
            // a URL whose authority carries more than a resource name)
            // fall through to the verbatim-override path.
            if let Some((host_resource, host_tail)) = rest.split_once('.') {
                let host_tail_trimmed = host_tail.trim_end_matches('/');
                let host_tail_core = host_tail_trimmed
                    .split_once('/')
                    .map(|(host, _path)| host)
                    .unwrap_or(host_tail_trimmed);
                if host_tail_core == "openai.azure.com"
                    && validate_url_token("resource name", host_resource).is_ok()
                {
                    return Ok((host_resource.to_string(), None));
                }
            }

            // Verbatim-override branch — corporate proxy / private
            // endpoint / mock service. Defence-in-depth checks mirror
            // the Vertex sibling fix (#390): query and fragment are
            // refused, because each opens an injection / api-version-
            // downgrade vector. Scheme is
            // already constrained to `http://` or `https://` by the outer
            // `strip_prefix` chain.
            if base.contains('?') {
                return Err(BridgeError::invalid_upstream_endpoint(
                    "azure api_base must not contain a query string \
                     (the bridge appends `?api-version=…`; an operator-supplied \
                     query would either merge or override the pinned api-version)",
                    base,
                    None,
                ));
            }
            if base.contains('#') {
                return Err(BridgeError::invalid_upstream_endpoint(
                    "azure api_base must not contain a fragment",
                    base,
                    None,
                ));
            }
            // A pasted `/openai` or `/openai/v1` is the route prefix every
            // operation appends itself, so it is dropped rather than doubled.
            let rest = rest.trim_end_matches('/');
            let rest = rest
                .strip_suffix("/openai/v1")
                .or_else(|| rest.strip_suffix("/openai"))
                .unwrap_or(rest)
                .trim_end_matches('/');
            return Ok((String::new(), Some(format!("{scheme}{rest}"))));
        }

        // Bare-resource shorthand (`acme-east` → canonical Azure URL). A
        // resource name has no `.`, `:` or `/`, so a value with one is a URL
        // with an unsupported scheme or a host pasted without one.
        if base.contains(":/") {
            return Err(BridgeError::invalid_upstream_endpoint(
                "azure api_base must start with https:// (or http://)",
                base,
                None,
            ));
        }
        if base.contains(['.', ':', '/']) {
            return Err(BridgeError::invalid_upstream_endpoint(
                "azure api_base has no scheme — write it as https://<host>, or give the bare resource name",
                base,
                None,
            ));
        }
        validate_url_token("resource name", base)?;
        Ok((base.to_string(), None))
    }

    /// The default-version chat-completions URL, for the `api_base`
    /// resolution tests; dispatch builds URLs through [`crate::endpoint_url`].
    #[cfg(test)]
    pub(crate) fn chat_completions_url(&self) -> String {
        format!(
            "{}/openai/deployments/{}/chat/completions?api-version={}",
            self.base_url(),
            self.deployment,
            Self::DEFAULT_API_VERSION,
        )
    }

    /// The scheme-and-host root every Azure route is appended to: the
    /// verbatim override, or the canonical resource host.
    pub(crate) fn base_url(&self) -> String {
        Self::root_url(&self.resource, self.upstream_override.as_deref())
    }

    fn root_url(resource: &str, upstream_override: Option<&str>) -> String {
        upstream_override.map_or_else(
            || format!("https://{resource}.openai.azure.com"),
            str::to_string,
        )
    }

    /// The root URL an `api_base` resolves to, for the routes that are not
    /// deployment-scoped (files, batches, fine-tuning) or build their own
    /// URL shape (realtime). Resolved exactly as [`Self::resolve`] does for
    /// every deployment route, so one key reaches the same host and prefix
    /// on all of them.
    pub fn api_base_url(api_base: Option<&str>) -> Result<String, BridgeError> {
        let (resource, upstream_override) = Self::resolve_api_base(api_base)?;
        Ok(Self::root_url(&resource, upstream_override.as_deref()))
    }
}

/// Reject URL-control characters in a resource name, which becomes the
/// DNS label of `https://<resource>.openai.azure.com`. Anything outside
/// `[A-Za-z0-9_-]+` is either a misconfig or a URL-injection attempt
/// (e.g. `?api-version=evil` to override the bridge's version pin).
fn validate_url_token(name: &str, value: &str) -> Result<(), BridgeError> {
    if value.is_empty() {
        return Err(BridgeError::InvalidUpstreamConfig(format!(
            "azure {name} is empty (expected an identifier matching [A-Za-z0-9_-]+)"
        )));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(BridgeError::InvalidUpstreamConfig(format!(
            "azure {name} contains URL-control characters — \
             must match [A-Za-z0-9_-]+ (no spaces, slashes, dots, query params, or hash)"
        )));
    }
    Ok(())
}

/// A deployment name is one path segment of
/// `/openai/deployments/<deployment>/…`. Azure accepts dots in it
/// (`gpt-4.1`, `gpt-5.6-sol`), so `.` is allowed alongside
/// `[A-Za-z0-9_-]`. A name made only of dots is refused on every route:
/// `.` and `..` would resolve as dot segments and rewrite the path.
fn validate_deployment_name(value: &str) -> Result<(), BridgeError> {
    if value.is_empty() {
        return Err(BridgeError::InvalidUpstreamConfig(
            "azure deployment name is empty (expected an identifier matching [A-Za-z0-9._-]+)"
                .into(),
        ));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(BridgeError::InvalidUpstreamConfig(
            "azure deployment name contains characters outside [A-Za-z0-9._-] — \
             no spaces, slashes, `%`, query params, or hash"
                .into(),
        ));
    }
    if value.bytes().all(|b| b == b'.') {
        return Err(BridgeError::InvalidUpstreamConfig(format!(
            "azure deployment name {value:?} is made only of dots, \
             which is not a valid deployment name"
        )));
    }
    Ok(())
}

/// Discriminated auth scheme. Today's resource-key deployments keep
/// the verbatim-string secret shape (backward-compat); the Entra paths
/// are opted into by encoding the secret as JSON:
///
/// - `{tenant_id, client_id, client_secret, authority_host?}` (no
///   `auth_type`): the client credentials grant for that app registration.
/// - `{"auth_type": "default_chain", "client_id"?}`: no credential
///   fields — the gateway's own environment supplies the Entra token (see
///   [`crate::entra_default_chain`]). `client_id` selects a user-assigned
///   managed identity.
///
/// Detection is by [`is_json_document`](aisix_core::credential::is_json_document):
/// `{` triggers JSON parse, anything else is treated as a literal
/// api-key. Real Azure api-keys are URL-safe base64 strings, never
/// starting with `{`, so the heuristic is unambiguous in practice.
#[derive(Debug)]
pub(crate) enum AzureSecret {
    ApiKey(String),
    Aad(crate::aad_token_mint::AadCredentials),
    DefaultChain { client_id: Option<String> },
}

/// Whether the configured credential authenticates with an Entra token.
pub fn uses_entra_credentials(secret: &str) -> bool {
    aisix_core::credential::is_json_document(secret)
}

impl AzureSecret {
    /// Parse the inbound `ProviderKey.api_key` into either the api-key
    /// or an Entra branch.
    ///
    /// **Audit-aware:** error messages MUST NOT echo raw secret
    /// bytes. The JSON parse error message is fixed (not interpolated from
    /// serde) so partial secret contents can't surface in the error.
    pub(crate) fn parse(secret: &str) -> Result<Self, BridgeError> {
        let trimmed = aisix_core::credential::trimmed(secret);
        if trimmed.is_empty() {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "provider_key.api_key is empty".into(),
            ));
        }
        if !uses_entra_credentials(trimmed) {
            return Ok(AzureSecret::ApiKey(trimmed.to_string()));
        }
        let shape_error = || {
            BridgeError::InvalidUpstreamCredentials(
                "azure provider_key.api_key looks JSON-shaped but failed to parse \
                 as AAD client_credentials {tenant_id, client_id, client_secret} \
                 or {auth_type: \"default_chain\", client_id?}"
                    .into(),
            )
        };
        let value: serde_json::Value = serde_json::from_str(trimmed).map_err(|_e| shape_error())?;
        match value.get("auth_type") {
            None => {
                let creds: crate::aad_token_mint::AadCredentials =
                    serde_json::from_value(value).map_err(|_e| shape_error())?;
                creds.validate()?;
                Ok(AzureSecret::Aad(creds))
            }
            Some(serde_json::Value::String(mode)) if mode == "default_chain" => {
                for field in ["tenant_id", "client_secret", "authority_host"] {
                    if value.get(field).is_some() {
                        return Err(BridgeError::InvalidUpstreamCredentials(format!(
                            "azure provider_key.api_key carries `{field}`, which does not \
                             apply to auth_type \"default_chain\""
                        )));
                    }
                }
                let client_id = match value.get("client_id") {
                    None | Some(serde_json::Value::Null) => None,
                    Some(serde_json::Value::String(id)) if !id.trim().is_empty() => {
                        Some(id.trim().to_string())
                    }
                    Some(_) => {
                        return Err(BridgeError::InvalidUpstreamCredentials(
                            "azure provider_key.api_key.client_id must be a non-empty string"
                                .into(),
                        ))
                    }
                };
                Ok(AzureSecret::DefaultChain { client_id })
            }
            Some(_) => Err(BridgeError::InvalidUpstreamCredentials(
                "azure provider_key.api_key has an unknown `auth_type` — expected \
                 \"default_chain\", or no `auth_type` for client credentials"
                    .into(),
            )),
        }
    }
}

/// The credential a request built outside the bridge sends to an Azure
/// endpoint, resolved from the Provider Key secret exactly as the bridge
/// resolves it: a verbatim key goes out as the `api-key` header, the JSON
/// client-credentials shape as an Entra ID bearer token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AzureCredential {
    ApiKey(String),
    Bearer(String),
}

/// Process-wide token cache for the callers of [`resolve_credential`].
/// Kept apart from each bridge's own minter; both key their cache by the
/// whole credential, so sharing would only save a mint per process.
static SHARED_TOKEN_MINTER: std::sync::LazyLock<TokenMinter> =
    std::sync::LazyLock::new(|| TokenMinter::new(default_client()));

/// Resolve an Azure Provider Key secret into the credential to send, minting
/// (or reusing a cached) Entra ID token for the client-credentials shape.
/// Waiting for a token past `deadline` is a [`BridgeError::Timeout`].
pub async fn resolve_credential(
    secret: &str,
    deadline: Option<Duration>,
) -> Result<AzureCredential, BridgeError> {
    resolve_credential_with(secret, &SHARED_TOKEN_MINTER, deadline).await
}

async fn resolve_credential_with(
    secret: &str,
    minter: &TokenMinter,
    deadline: Option<Duration>,
) -> Result<AzureCredential, BridgeError> {
    let secret = AzureSecret::parse(secret)?;
    with_deadline(deadline, Instant::now(), async {
        match secret {
            AzureSecret::ApiKey(key) => Ok(AzureCredential::ApiKey(key)),
            AzureSecret::Aad(creds) => minter.get_token(&creds).await.map(AzureCredential::Bearer),
            AzureSecret::DefaultChain { client_id } => minter
                .get_default_chain_token(client_id.as_deref())
                .await
                .map(AzureCredential::Bearer),
        }
    })
    .await
}

/// Pull the upstream deployment name off the BridgeContext. Azure
/// deployment names (operator-defined in the Azure portal, e.g.
/// `gpt4o-prod`) live on Model.model_name. `req.model` is the
/// customer-facing display name and must NOT be used here.
fn upstream_model(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    ctx.model
        .model_name
        .as_deref()
        .ok_or_else(|| BridgeError::InvalidUpstreamConfig("model.model_name missing".into()))
}

/// Map an Azure HTTP error response to a [`BridgeError::UpstreamStatus`]
/// carrying Azure's own error message.
///
/// The envelope is parsed whatever the `Content-Type`: Azure answers a
/// missing deployment with a JSON body and no such header.
async fn map_http_error(status: StatusCode, resp: reqwest::Response) -> BridgeError {
    aisix_gateway::capture_upstream_error_http(
        status,
        resp,
        aisix_gateway::UpstreamWire::AzureOpenAI,
        parse_azure_error_envelope,
    )
    .await
}

/// The error of a non-2xx Azure answer on a route that sends the request
/// itself rather than through the bridge (audio, image edits): what
/// [`map_http_error`] gives chat.
pub async fn held_route_http_error(resp: reqwest::Response) -> BridgeError {
    aisix_gateway::upstream_status_parsed_from_response(
        resp,
        aisix_gateway::UpstreamWire::AzureOpenAI,
        parse_azure_error_envelope,
    )
    .await
}

/// The OpenAI envelope, with Azure's code in both `kind` and `code`: Azure's
/// `error.type` is not what the translation table keys on, so the renderer can
/// override the code with a derived one (`DeploymentNotFound`) or pass it
/// through (`rate_limit_exceeded`).
///
/// Azure-specific quirk: content-policy violations nest under
/// `error.inner_error.code` *or* `error.innererror.code` (Azure emits
/// both casings depending on endpoint).
/// `"ResponsibleAIPolicyViolation"` on the inner code overrides the
/// outer `code` so the gateway can recognise the policy hit even when
/// the outer code is the generic `invalid_request_error`.
fn parse_azure_error_envelope(body: &[u8]) -> Option<aisix_gateway::UpstreamErrorView> {
    #[derive(serde::Deserialize)]
    struct Outer {
        error: Inner,
    }
    #[derive(serde::Deserialize)]
    struct Inner {
        inner_error: Option<InnerInner>,
        innererror: Option<InnerInner>,
    }
    #[derive(serde::Deserialize)]
    struct InnerInner {
        code: Option<String>,
    }
    const POLICY_VIOLATION: &str = "ResponsibleAIPolicyViolation";
    let mut view = aisix_provider_openai::parse_openai_error_envelope(body)?;
    let inner_code = serde_json::from_slice::<Outer>(body).ok().and_then(|o| {
        o.error
            .inner_error
            .or(o.error.innererror)
            .and_then(|i| i.code)
    });
    if inner_code.as_deref() == Some(POLICY_VIOLATION) {
        view.code = inner_code;
    }
    view.kind = view.code.clone();
    Some(view)
}

/// The wire bytes of a chat request, and whether it is a translated one
/// with an instruction after its opening messages.
fn chat_body(
    req: &ChatFormat,
    typed: OpenAiRequest<'_>,
    ctx: &BridgeContext,
) -> Result<(bytes::Bytes, bool), BridgeError> {
    let key = &ctx.provider_key;
    if let Some(body) = unrewritten_chat_body(req, typed.clone(), true, key) {
        ctx.note_chat_audio_format(req.extra.get("audio"));
        return body;
    }
    let (outbound, messages_field) = prepare_outbound_body(
        &typed,
        req.gateway_strict_schema,
        true,
        key.request.as_ref(),
        key.response.as_ref(),
    )?;
    ctx.note_chat_audio_format(outbound.get("audio"));
    let body = aisix_gateway::json_body(&outbound)
        .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?;
    Ok((
        body,
        translated_chat_has_mid_instruction(req, &outbound, messages_field),
    ))
}

/// Apply RequestOverrides + ResponseOverrides flag-driven body
/// transforms before sending. Mirrors `OpenAiBridge::prepare_outbound_body`.
fn prepare_outbound_body<'a, T: serde::Serialize>(
    typed: &T,
    gateway_strict_schema: bool,
    chat_completions: bool,
    request: Option<&'a RequestOverrides>,
    response: Option<&ResponseOverrides>,
) -> Result<(Value, Option<&'a str>), BridgeError> {
    let mut body = serde_json::to_value(typed)
        .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?;
    // Azure serves the OpenAI wire, so it owes the same strict-mode
    // schema closing the OpenAI edge applies — one function, not a
    // second copy, because these two bodies have to stay identical.
    close_strict_response_format_schema(&mut body, gateway_strict_schema);
    // Before `param_renames`, so an operator's explicit rename wins.
    if chat_completions {
        aisix_provider_openai::reasoning::apply_max_completion_tokens(&mut body);
    }
    let mut messages_field = Some("messages");
    if let Some(r) = request {
        messages_field = apply_param_renames_tracking(&mut body, &r.param_renames, messages_field);
        if let Some(constraints) = &r.param_constraints {
            apply_param_constraints(&mut body, constraints);
        }
        // A default `max_tokens` fills a cap the caller did not send, so it
        // is converted as well; a `max_tokens` already present here was put
        // back by the operator's own rename and stays.
        let had_max_tokens = body.get("max_tokens").is_some();
        apply_default_body_fields(&mut body, &r.default_body_fields);
        if chat_completions && !had_max_tokens {
            aisix_provider_openai::reasoning::apply_default_token_cap(&mut body, &r.param_renames);
        }
    }
    if response.is_some_and(|r| r.content_list_to_string) {
        apply_content_list_to_string(&mut body);
    }
    if let Some(r) = request {
        apply_drop_params(&mut body, &r.drop_params);
    }
    Ok((body, messages_field))
}

/// Build the base outbound `HeaderMap` for Azure. The auth header
/// depends on the resolved auth scheme:
///
///   - api-key scheme → `api-key: <secret>` (Azure docs:
///     <https://learn.microsoft.com/en-us/azure/ai-services/openai/reference>;
///     the literal lowercase-hyphenated `api-key`, NOT
///     `Authorization: Bearer`).
///   - AAD scheme → `Authorization: Bearer <access_token>` (the
///     industry-standard Bearer header; matches how Azure's own
///     Python SDK sets the header on Entra ID auth).
///
/// In both branches the bridge also sets `Content-Type: application/json`,
/// `x-aisix-request-id: <ctx.request_id>`, and (for streaming)
/// `Accept: text/event-stream`. Bridge-owned headers are inserted before
/// `apply_request_headers`, which is what stops a `default_headers` entry
/// displacing them — that merge is skip-if-present. Note this bridge fills
/// exactly ONE credential slot per auth mode, so the OTHER slot is not
/// bridge-owned and operator config reaches it: on `api-key` auth an
/// `authorization` entry is honoured, which is how an Azure-shaped
/// upstream behind its own bearer-authenticated hop is reached. A
/// forwarded client header displaces even the filled slot, deliberately —
/// see `apply_request_headers`.
fn build_request_headers(
    auth: &AzureCredential,
    request_id: &str,
    sse: bool,
    hdr: &UpstreamHeaderContext<'_>,
) -> Result<HeaderMap, BridgeError> {
    build_headers(auth_header(auth)?, request_id, sse, hdr)
}

fn build_headers(
    (auth_name, auth_value): (HeaderName, HeaderValue),
    request_id: &str,
    sse: bool,
    hdr: &UpstreamHeaderContext<'_>,
) -> Result<HeaderMap, BridgeError> {
    let mut headers = HeaderMap::new();
    headers.insert(&auth_name, auth_value);
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let rid = HeaderValue::from_str(request_id).map_err(|e| {
        BridgeError::Config(format!("request_id contains invalid header chars: {e}"))
    })?;
    headers.insert(HeaderName::from_static("x-aisix-request-id"), rid);
    if sse {
        headers.insert(
            header::ACCEPT,
            HeaderValue::from_static("text/event-stream"),
        );
    }
    apply_request_headers(&mut headers, hdr, auth_name.as_str());
    Ok(headers)
}

#[async_trait]
impl Bridge for AzureOpenAiBridge {
    fn name(&self) -> &'static str {
        self.name
    }

    fn wire_protocol(&self) -> &'static str {
        aisix_core::Adapter::AzureOpenai.wire_protocol()
    }

    async fn chat(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        self.chat_cow(std::borrow::Cow::Borrowed(req), ctx).await
    }

    async fn chat_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        let req = aisix_gateway::tool_calls::chat_without_google_fields(req);
        let deployment = upstream_model(ctx)?;
        let (req, charged) =
            aisix_provider_openai::remote_media::inline_remote_media(req, ctx, false).await?;
        let ctx = &*charged;
        // Before auth, so an unusable `api_base` or deployment name fails
        // without an Entra ID round-trip.
        let url = self.resolve_url(ctx, deployment, AzureOperation::ChatCompletions)?;
        // Keep reserved-config helpers reachable from the public surface
        // so a future override-validation PR can wire them in without
        // re-exposing private state.
        let _ = wire::reserved_query_params();
        let _ = wire::reserved_auth_headers();

        // Resolve auth BEFORE entering the request future so AAD
        // mint failures surface as a direct Err return rather than
        // a transport timeout. api-key path is a no-op string copy.
        let (auth, token_wait) = self.resolve_auth(ctx).await?;
        // Azure expects the deployment name in the URL path; the JSON
        // body's `model` field is ignored by Azure (or echoed back).
        // We still set it to the deployment name for log-trace clarity
        // and to mirror the upstream OpenAI SDK convention.
        let (body, has_mid_instruction) = {
            let messages =
                messages_with_system_policy(&req, AZURE_DEVELOPER_ROLE_MODE, false, &ctx.model);
            let typed = build_request(&req, deployment, &messages, false);
            chat_body(&req, typed, ctx)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);
        let headers = build_request_headers(&auth, &ctx.request_id, false, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let mut outbound = aisix_gateway::headroom::prepare(
            url.post_on(&client).headers(headers).body(body),
            aisix_gateway::headroom::Wire::Chat,
            deployment,
        )
        .await?;
        let deadline = outbound.separate_provider_deadline(ctx.deadline);
        let started = Instant::now() - token_wait;

        with_deadline(deadline, started, async move {
            let resp = outbound.send().await?;

            let resp = aisix_gateway::tap_upstream_response(resp);
            let status = resp.status();
            if !status.is_success() {
                let error = map_http_error(status, resp).await;
                return Err(with_system_placement_hint(
                    error,
                    has_mid_instruction,
                    &ctx.model,
                ));
            }

            // Azure injects `prompt_filter_results` /
            // `content_filter_results` blocks. OpenAiResponse uses
            // `#[serde(default)]` on optional fields and does NOT set
            // `deny_unknown_fields`, so the extension fields pass
            // through transparently without breaking deserialization.
            let parsed: OpenAiResponse = aisix_gateway::decode_success_body(
                resp,
                aisix_gateway::UpstreamWire::AzureOpenAI,
                started,
            )
            .await?;
            Ok(response_into_chat_response_from(
                parsed,
                &ctx.provider_key_id,
            ))
        })
        .await
    }

    async fn chat_stream(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        self.chat_stream_cow(std::borrow::Cow::Borrowed(req), ctx)
            .await
    }

    async fn embed(
        &self,
        req: &EmbeddingRequest,
        ctx: &BridgeContext,
    ) -> Result<EmbeddingResponse, BridgeError> {
        let deployment = upstream_model(ctx)?;
        let key = &ctx.provider_key;
        let (url, body, encoding) = if key.uses_azure_cohere() {
            let (request, encoding) = crate::cohere::embed_body(req, deployment)?;
            let (mut body, _) = prepare_outbound_body(
                &request,
                false,
                false,
                key.request.as_ref(),
                key.response.as_ref(),
            )?;
            body.as_object_mut()
                .expect("Cohere embed request is an object")
                .entry("input_type")
                .or_insert_with(|| "search_document".into());
            (
                cohere_endpoint_url(&ctx.provider_key_id, key, CohereOperation::Embed)?,
                aisix_gateway::json_body(&body)
                    .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?,
                Some(encoding),
            )
        } else {
            (
                self.resolve_url(ctx, deployment, AzureOperation::Embeddings)?,
                request_bytes(&embed_request_body(req, deployment), key)?,
                None,
            )
        };
        let client = self.client_for(ctx);
        let started = Instant::now();
        with_deadline(ctx.deadline, started, async move {
            let (auth, _) = self.resolve_auth(ctx).await?;
            let auth = if encoding.is_some() {
                (header::AUTHORIZATION, cohere_auth_header(&auth)?)
            } else {
                auth_header(&auth)?
            };
            let headers = build_headers(auth, &ctx.request_id, false, &ctx.header_ctx())?;
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(body)
                .send()
                .await
                .map_err(aisix_gateway::send_error(started))?;
            let resp = aisix_gateway::tap_upstream_response(resp);
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }
            if let Some(encoding) = encoding {
                let parsed: crate::cohere::EmbedResponse = aisix_gateway::decode_success_body(
                    resp,
                    aisix_gateway::UpstreamWire::AzureOpenAI,
                    started,
                )
                .await?;
                return parsed.into_openai(deployment, encoding);
            }
            let parsed: OpenAiEmbedResponse = aisix_gateway::decode_success_body(
                resp,
                aisix_gateway::UpstreamWire::AzureOpenAI,
                started,
            )
            .await?;
            Ok(embed_response_into(parsed))
        })
        .await
    }

    /// The client's body is forwarded as sent, apart from `model`: the
    /// deployment name on the v1 route, removed on the deployment route
    /// (see [`AzureOperation::sends_body_model`]). The response comes back
    /// as Azure sent it.
    async fn generate_image(
        &self,
        body: &Value,
        ctx: &BridgeContext,
    ) -> Result<Value, BridgeError> {
        let deployment = upstream_model(ctx)?;
        let op = AzureOperation::ImageGenerations;
        let url = self.resolve_url(ctx, deployment, op)?;
        let (auth, token_wait) = self.resolve_auth(ctx).await?;
        let model = op.sends_body_model(&ctx.provider_key).then_some(deployment);
        let outbound = request_bytes(&WithModel { body, model }, &ctx.provider_key)?;
        let headers = build_request_headers(&auth, &ctx.request_id, false, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let started = Instant::now() - token_wait;
        with_deadline(ctx.deadline, started, async move {
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(outbound)
                .send()
                .await
                .map_err(aisix_gateway::send_error(started))?;
            let resp = aisix_gateway::tap_upstream_response(resp);
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }
            aisix_gateway::decode_success_body(
                resp,
                aisix_gateway::UpstreamWire::AzureOpenAI,
                started,
            )
            .await
        })
        .await
    }

    async fn chat_stream_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        let req = aisix_gateway::tool_calls::chat_without_google_fields(req);
        let deployment = upstream_model(ctx)?;
        let (req, charged) =
            aisix_provider_openai::remote_media::inline_remote_media(req, ctx, false).await?;
        let ctx = &*charged;
        // Before auth, so an unusable `api_base` or deployment name fails
        // without an Entra ID round-trip.
        let url = self.resolve_url(ctx, deployment, AzureOperation::ChatCompletions)?;
        let _ = wire::reserved_query_params();
        let _ = wire::reserved_auth_headers();

        // See chat() — resolve auth before the request future.
        let (auth, token_wait) = self.resolve_auth(ctx).await?;
        let (body, has_mid_instruction) = {
            let messages =
                messages_with_system_policy(&req, AZURE_DEVELOPER_ROLE_MODE, false, &ctx.model);
            let typed = build_request(&req, deployment, &messages, true);
            chat_body(&req, typed, ctx)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);
        let headers = build_request_headers(&auth, &ctx.request_id, true, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let outbound = aisix_gateway::headroom::prepare(
            url.post_on(&client).headers(headers).body(body),
            aisix_gateway::headroom::Wire::Chat,
            deployment,
        )
        .await?;
        let started = Instant::now() - token_wait;

        let resp =
            with_deadline(ctx.deadline, started, async move { outbound.send().await }).await?;

        let resp = aisix_gateway::tap_upstream_response(resp);
        let status = resp.status();
        if !status.is_success() {
            let error = aisix_gateway::upstream_error_within(ctx.deadline, resp, |resp| {
                map_http_error(status, resp)
            })
            .await;
            return Err(with_system_placement_hint(
                error,
                has_mid_instruction,
                &ctx.model,
            ));
        }

        // Snapshot the response-side override knobs onto the stream
        // closure so it can run after `ctx` drops.
        let reasoning_path = ctx
            .provider_key
            .response
            .as_ref()
            .and_then(|r| r.reasoning_field.clone());

        // Audit H2: thread the budget into the streaming loop so a slow /
        // hanging upstream body can't wedge the connection after headers
        // arrive. It bounds the wait for EACH chunk and resets after every
        // successful read — `stream_timeout` is defined as the maximum gap
        // *between* chunks, so a long-but-healthy response must not be cut
        // off just because its total duration exceeds one gap's budget.
        let per_chunk_timeout = ctx.deadline;

        let byte_stream = aisix_gateway::upstream_sse_stream(resp);
        let indexer = ToolCallIndexer::for_provider_key(&ctx.provider_key_id);
        let stream = build_chunk_stream(byte_stream, reasoning_path, per_chunk_timeout, indexer);
        Ok(Box::pin(stream))
    }
}

fn build_chunk_stream<S>(
    byte_stream: S,
    reasoning_path: Option<String>,
    per_chunk_timeout: Option<Duration>,
    mut tool_call_indexer: ToolCallIndexer,
) -> impl futures::Stream<Item = Result<ChatChunk, BridgeError>> + Send
where
    S: futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
{
    async_stream::try_stream! {
        let mut decoder = SseDecoder::new();
        let mut stream = Box::pin(byte_stream);
        'outer: loop {
            // Audit H2: bound each individual chunk wait. `tokio::time::timeout`
            // (not `timeout_at`) so the budget restarts on every chunk — the
            // configured value is the maximum inter-chunk gap, not a ceiling on
            // the response as a whole. `None` disables the timeout.
            let next = match per_chunk_timeout {
                Some(d) => match tokio::time::timeout(d, stream.next()).await {
                    Ok(item) => item,
                    Err(_) => {
                        Err(BridgeError::Timeout {
                            elapsed_ms: d.as_millis() as u64,
                            cause: String::new(),
                        })?;
                        unreachable!()
                    }
                },
                None => stream.next().await,
            };
            let Some(next) = next else { break 'outer; };
            let chunk = next.map_err(|e| BridgeError::http_transport(&e))?;
            for event in decoder.feed(chunk.as_ref()).map_err(|e| BridgeError::UpstreamDecode(e.to_string()))? {
                match event {
                    SseEvent::Done => {
                        aisix_gateway::read_out(stream);
                        break 'outer;
                    }
                    SseEvent::Data(payload) => {
                        let parsed = parse_stream_chunk(&payload, reasoning_path.as_deref())?;
                        if is_prompt_filter_frame(&parsed) {
                            continue;
                        }
                        for chunk in stream_chunk_into_chat_chunks(parsed, &mut tool_call_indexer) {
                            yield chunk;
                        }
                    }
                }
            }
        }
        match decoder.finish().map_err(|e| BridgeError::UpstreamDecode(e.to_string()))? {
            Some(SseEvent::Data(payload)) => {
                let parsed = parse_stream_chunk(&payload, reasoning_path.as_deref())?;
                for chunk in stream_chunk_into_chat_chunks(parsed, &mut tool_call_indexer) {
                    yield chunk;
                }
            }
            Some(SseEvent::Done) | None => {}
        }
    }
}

/// Azure opens a stream with a frame that carries only the prompt's content
/// filter results: no id, no model, no choices. It is not part of the
/// answer, and a client that takes the answer's id and model from the first
/// chunk would take the empty ones.
fn is_prompt_filter_frame(chunk: &OpenAiStreamChunk) -> bool {
    chunk.id.is_empty()
        && chunk.usage.is_none()
        && chunk
            .choices
            .as_ref()
            .is_some_and(|choices| choices.is_empty())
}

fn parse_stream_chunk(
    payload: &str,
    reasoning_path: Option<&str>,
) -> Result<OpenAiStreamChunk, BridgeError> {
    let parsed = match reasoning_path {
        Some(path) => serde_json::from_str::<Value>(payload).and_then(|mut value| {
            extract_reasoning_field(&mut value, path);
            serde_json::from_value(value)
        }),
        None => serde_json::from_str(payload),
    };
    parsed.map_err(|serde_err| {
        // A frame that isn't a chunk may be Azure reporting an error
        // inside the 200 stream (`{"error":{...}}`) — surface the
        // provider's own error instead of the serde failure.
        aisix_gateway::capture_in_band_error(payload, aisix_gateway::UpstreamWire::AzureOpenAI)
            .unwrap_or_else(|| {
                BridgeError::upstream_json_decode("Azure OpenAI SSE data", &serde_err)
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_provider_openai::wire::messages_from;

    /// Azure serves the OpenAI wire, so an Anthropic-shaped
    /// `/v1/messages` request translated onto an Azure deployment must
    /// arrive with exactly the schema the OpenAI edge would send. Azure
    /// keeps its own copy of the outbound-body pipeline, which is
    /// precisely how it came to be missing the strict-mode closing.
    #[test]
    fn a_translated_messages_request_reaches_azure_byte_for_byte_as_before() {
        use aisix_gateway::{ChatFormat, ChatMessage};
        use aisix_provider_anthropic::wire::translate_extras_to_openai_shape;

        let mut extra = serde_json::json!({
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"high": {"type": "number"}},
                                },
                            },
                        },
                    },
                }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let gateway_strict =
            translate_extras_to_openai_shape(&mut extra, aisix_core::MappedEffort::AsWritten);
        assert!(gateway_strict);

        let mut req = ChatFormat::new("m", vec![ChatMessage::user("weather?")]);
        req.extra = extra;
        let messages = messages_from(&req, AZURE_DEVELOPER_ROLE_MODE);
        let typed = build_request(&req, "ci-chat", &messages, false);
        let (body, _) = prepare_outbound_body(&typed, gateway_strict, false, None, None).unwrap();

        assert_eq!(
            body["response_format"],
            serde_json::json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["city", "days"],
                        "properties": {
                            "city": {"type": "string"},
                            "days": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["high"],
                                    "properties": {"high": {"type": "number"}},
                                },
                            },
                        },
                    },
                },
            })
        );
    }

    /// AISIX-Cloud#1222 scenario 3: an in-band `data: {"error":{...}}`
    /// frame inside the committed 200 stream surfaces as the typed
    /// in-band error, not a serde decode failure.
    #[test]
    fn parse_stream_chunk_captures_in_band_error_frame() {
        let err = parse_stream_chunk(
            r#"{"error":{"message":"stream failed","type":"server_error","code":"InternalServerError"}}"#,
            None,
        )
        .unwrap_err();
        match err {
            BridgeError::UpstreamInBand {
                status,
                message,
                parsed,
                wire,
            } => {
                assert_eq!(status, None);
                assert_eq!(message, "stream failed");
                assert_eq!(
                    parsed.expect("view").code.as_deref(),
                    Some("InternalServerError")
                );
                assert!(matches!(wire, aisix_gateway::UpstreamWire::AzureOpenAI));
            }
            other => panic!("unexpected: {other:?}"),
        }
        // Garbage keeps the historical decode classification.
        assert!(matches!(
            parse_stream_chunk("{not-json", None).unwrap_err(),
            BridgeError::UpstreamDecode(_)
        ));
    }

    #[test]
    fn resolve_accepts_canonical_https_resource() {
        let r = AzureUpstreamRef::resolve("gpt4o-prod", Some("https://acme-west.openai.azure.com"))
            .unwrap();
        assert_eq!(r.resource, "acme-west");
        assert_eq!(r.deployment, "gpt4o-prod");
    }

    #[test]
    fn resolve_accepts_bare_resource_name() {
        let r = AzureUpstreamRef::resolve("dep", Some("acme-east")).unwrap();
        assert_eq!(r.resource, "acme-east");
    }

    #[test]
    fn resolve_rejects_empty_deployment() {
        let err = AzureUpstreamRef::resolve("", Some("https://acme.openai.azure.com")).unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(
                    msg.contains("deployment name is empty"),
                    "must call out empty deployment; got {msg}"
                );
            }
            other => panic!("expected InvalidUpstreamConfig error, got {other:?}"),
        }
    }

    #[test]
    fn resolve_rejects_missing_api_base() {
        let err = AzureUpstreamRef::resolve("dep", None).unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(
                    msg.contains("no api_base"),
                    "must call out missing api_base; got {msg}"
                );
            }
            other => panic!("expected InvalidUpstreamConfig error, got {other:?}"),
        }
    }

    #[test]
    fn resolve_rejects_empty_api_base() {
        let err = AzureUpstreamRef::resolve("dep", Some("   ")).unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(msg.contains("no api_base"));
            }
            other => panic!("expected InvalidUpstreamConfig error, got {other:?}"),
        }
    }

    #[test]
    fn chat_completions_url_matches_azure_api_path() {
        let r = AzureUpstreamRef {
            resource: "acme-west".into(),
            deployment: "gpt4o-prod".into(),
            upstream_override: None,
        };
        assert_eq!(
            r.chat_completions_url(),
            "https://acme-west.openai.azure.com/openai/deployments/gpt4o-prod/chat/completions?api-version=2024-10-21",
        );
    }

    #[test]
    fn resolve_rejects_deployment_with_query_injection() {
        let err = AzureUpstreamRef::resolve("foo?api-version=evil", Some("acme-east")).unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(
                    msg.contains("characters outside [A-Za-z0-9._-]"),
                    "got {msg}"
                );
            }
            other => panic!("expected InvalidUpstreamConfig error, got {other:?}"),
        }
    }

    #[test]
    fn resolve_accepts_dotted_deployment() {
        for dep in ["gpt-4.1", "gpt-5.6-sol", "a.b_c-d"] {
            let r = AzureUpstreamRef::resolve(dep, Some("acme")).unwrap();
            assert_eq!(r.deployment, dep);
        }
    }

    #[test]
    fn resolve_rejects_dots_only_deployment() {
        for dep in [".", "..", "..."] {
            let err = AzureUpstreamRef::resolve(dep, Some("acme")).unwrap_err();
            assert!(
                matches!(&err, BridgeError::InvalidUpstreamConfig(m) if m.contains("only of dots")),
                "{dep:?}: {err:?}"
            );
        }
    }

    #[test]
    fn resolve_names_a_missing_or_unsupported_api_base_scheme() {
        for base in [
            "acme.east",
            "acme-east.openai.azure.com",
            "proxy.acme.internal/azure",
            "azure-mock:8080",
            "azure-mock/azure",
        ] {
            let err = AzureUpstreamRef::resolve("dep", Some(base)).unwrap_err();
            assert!(
                matches!(&err, BridgeError::InvalidUpstreamEndpoint { message: m, .. } if m.contains("has no scheme")),
                "{base:?}: {err:?}"
            );
        }
        for base in [
            "ftp://proxy.acme.internal",
            "wss://acme-east.openai.azure.com",
            "https:/acme-east.openai.azure.com",
        ] {
            let err = AzureUpstreamRef::resolve("dep", Some(base)).unwrap_err();
            assert!(
                matches!(&err, BridgeError::InvalidUpstreamEndpoint { message: m, .. } if m.contains("must start with https://")),
                "{base:?}: {err:?}"
            );
        }
    }

    #[test]
    fn resolve_rejects_deployment_with_percent_or_space() {
        for dep in ["foo%2Fbar", "foo bar", "foo\tbar"] {
            let err = AzureUpstreamRef::resolve(dep, Some("acme")).unwrap_err();
            assert!(
                matches!(err, BridgeError::InvalidUpstreamConfig(_)),
                "{dep:?}"
            );
        }
    }

    #[test]
    fn resolve_rejects_deployment_with_slash_injection() {
        let err = AzureUpstreamRef::resolve("foo/bar/chat", Some("acme")).unwrap_err();
        assert!(matches!(err, BridgeError::InvalidUpstreamConfig(_)));
    }

    #[test]
    fn resolve_rejects_deployment_with_hash_fragment() {
        let err = AzureUpstreamRef::resolve("foo#bar", Some("acme")).unwrap_err();
        assert!(matches!(err, BridgeError::InvalidUpstreamConfig(_)));
    }

    #[test]
    fn resolve_rejects_resource_with_query_injection() {
        let err = AzureUpstreamRef::resolve("dep", Some("acme?evil=1")).unwrap_err();
        assert!(matches!(err, BridgeError::InvalidUpstreamConfig(_)));
    }

    #[test]
    fn resolve_accepts_verbatim_override_for_non_canonical_host() {
        // Fixes api7/ai-gateway#391: a BYO operator pasting a
        // corporate-proxy / private-VPC / mock URL whose host does
        // NOT end in `.openai.azure.com` is now treated as a verbatim
        // override (resource is empty, `upstream_override` holds the
        // base). Pre-fix builds rejected this as a Config error,
        // blocking any non-canonical Azure deployment.
        //
        // Compatible with Bedrock's `endpoint_url` precedence — both
        // bridges now honor `ProviderKey.api_base` as a production
        // override path.
        let r = AzureUpstreamRef::resolve("gpt4o-prod", Some("https://acme.evil.com")).unwrap();
        assert_eq!(r.resource, "");
        assert_eq!(r.deployment, "gpt4o-prod");
        assert_eq!(
            r.upstream_override.as_deref(),
            Some("https://acme.evil.com")
        );
        assert_eq!(
            r.chat_completions_url(),
            "https://acme.evil.com/openai/deployments/gpt4o-prod/chat/completions?api-version=2024-10-21",
        );
    }

    #[test]
    fn resolve_accepts_http_override_for_mock_endpoint() {
        // The canonical e2e use case: mock-llm at http://mock-llm:8000
        // in the compose bridge network. Same shape as the corporate-
        // proxy override, just over plain HTTP.
        let r = AzureUpstreamRef::resolve("gpt4o", Some("http://mock-llm:8000")).unwrap();
        assert_eq!(r.upstream_override.as_deref(), Some("http://mock-llm:8000"));
        assert_eq!(
            r.chat_completions_url(),
            "http://mock-llm:8000/openai/deployments/gpt4o/chat/completions?api-version=2024-10-21",
        );
    }

    #[test]
    fn resolve_strips_trailing_slash_on_verbatim_override() {
        let r = AzureUpstreamRef::resolve("dep", Some("https://proxy.acme.internal/")).unwrap();
        assert_eq!(
            r.upstream_override.as_deref(),
            Some("https://proxy.acme.internal")
        );
        // Single-slash separator before /openai/... — no `//`.
        assert!(!r.chat_completions_url().contains("internal//openai"));
    }

    #[test]
    fn resolve_rejects_override_with_query_injection() {
        // Defence-in-depth: an operator-supplied query string would
        // either merge with or override the bridge's pinned
        // `api-version=…` append. Reject up-front rather than risk
        // a downstream api-version downgrade attack.
        let err =
            AzureUpstreamRef::resolve("dep", Some("https://proxy.acme.internal?api-version=evil"))
                .unwrap_err();
        match err {
            BridgeError::InvalidUpstreamEndpoint { message: msg, .. } => {
                assert!(
                    msg.contains("query string"),
                    "must call out the query rejection; got {msg}"
                );
            }
            other => panic!("expected invalid upstream endpoint, got {other:?}"),
        }
    }

    #[test]
    fn resolve_rejects_override_with_fragment() {
        let err = AzureUpstreamRef::resolve("dep", Some("https://proxy.acme.internal#fragment"))
            .unwrap_err();
        assert!(matches!(err, BridgeError::InvalidUpstreamEndpoint { .. }));
    }

    #[test]
    fn resolve_passes_userinfo_through_verbatim() {
        for (base, expected) in [
            (
                "https://user:pw@proxy.acme.internal/",
                "https://user:pw@proxy.acme.internal",
            ),
            (
                "https://user:pw@acme.openai.azure.com",
                "https://user:pw@acme.openai.azure.com",
            ),
        ] {
            let r = AzureUpstreamRef::resolve("dep", Some(base)).unwrap();
            assert_eq!(r.upstream_override.as_deref(), Some(expected), "{base}");
        }
    }

    #[test]
    fn resolve_preserves_path_prefix_on_verbatim_override() {
        // PR #392 audit MEDIUM-1: an operator pasting a proxy URL
        // with an internal path prefix (e.g. corporate gateway that
        // routes `/azure-passthrough/*` to upstream Azure) gets the
        // prefix preserved verbatim, with the bridge's deployment
        // path appended after.
        let r =
            AzureUpstreamRef::resolve("dep", Some("http://corp-proxy/azure-passthrough/")).unwrap();
        assert_eq!(
            r.upstream_override.as_deref(),
            Some("http://corp-proxy/azure-passthrough"),
        );
        assert_eq!(
            r.chat_completions_url(),
            "http://corp-proxy/azure-passthrough/openai/deployments/dep/chat/completions?api-version=2024-10-21",
        );
    }

    #[test]
    fn resolve_accepts_canonical_https_with_trailing_slash() {
        let r =
            AzureUpstreamRef::resolve("gpt4o-prod", Some("https://acme-west.openai.azure.com/"))
                .unwrap();
        assert_eq!(r.resource, "acme-west");
    }

    #[test]
    fn resolve_accepts_canonical_https_with_pasted_endpoint_path() {
        let r = AzureUpstreamRef::resolve(
            "gpt4o-prod",
            Some("https://acme-west.openai.azure.com/openai/deployments/x/chat/completions"),
        )
        .unwrap();
        assert_eq!(r.resource, "acme-west");
    }

    #[test]
    fn api_base_url_resolves_like_the_deployment_routes() {
        for (api_base, root) in [
            (
                "https://acme.openai.azure.com",
                "https://acme.openai.azure.com",
            ),
            (
                "https://acme.openai.azure.com/openai/v1",
                "https://acme.openai.azure.com",
            ),
            (
                "https://acme.openai.azure.com/openai/v1/",
                "https://acme.openai.azure.com",
            ),
            (
                "https://acme.openai.azure.com/openai",
                "https://acme.openai.azure.com",
            ),
            ("acme", "https://acme.openai.azure.com"),
            (
                "HTTPS://acme.openai.azure.com/openai/v1",
                "https://acme.openai.azure.com",
            ),
            ("HTTP://corp-proxy:8080/", "http://corp-proxy:8080"),
            ("https://h/openai/v1/", "https://h"),
            ("https://h/openai", "https://h"),
            ("https://h/proxy/openai/v1", "https://h/proxy"),
            ("https://h/proxy", "https://h/proxy"),
            ("https://h/proxy//openai", "https://h/proxy"),
            ("https://h/openai/v1beta", "https://h/openai/v1beta"),
            (
                "https://acme.cognitiveservices.azure.com/openai/v1",
                "https://acme.cognitiveservices.azure.com",
            ),
            (
                "https://corp-proxy:8443/azure/",
                "https://corp-proxy:8443/azure",
            ),
        ] {
            assert_eq!(
                AzureUpstreamRef::api_base_url(Some(api_base)).unwrap(),
                root,
                "{api_base}"
            );
            assert_eq!(
                AzureUpstreamRef::resolve("d", Some(api_base))
                    .unwrap()
                    .base_url(),
                root,
                "{api_base}"
            );
        }
        assert!(AzureUpstreamRef::api_base_url(None).is_err());
        assert!(AzureUpstreamRef::api_base_url(Some("https://corp-proxy/?x=1")).is_err());
    }

    #[test]
    fn default_api_version_is_ga_shape() {
        let v = AzureUpstreamRef::DEFAULT_API_VERSION;
        assert!(
            !v.contains("preview"),
            "default API version must be GA, not preview; got {v:?}"
        );
        assert_eq!(v.len(), 10, "must match YYYY-MM-DD; got {v:?}");
        assert_eq!(v.chars().nth(4), Some('-'), "{v:?}");
        assert_eq!(v.chars().nth(7), Some('-'), "{v:?}");
    }

    #[test]
    fn bridge_name_is_stable() {
        assert_eq!(AzureOpenAiBridge::new().name(), "azure-openai");
    }

    // ─── Dispatch tests (wiremock) ────────────────────────────────────

    use aisix_core::{Model, ProviderKey};
    use aisix_gateway::ChatMessage;
    use std::sync::Arc;
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, MockServer, Request as MockRequest, Respond, ResponseTemplate};

    /// Build a `BridgeContext` that points at a wiremock server. The
    /// server pretends to be `acme-west.openai.azure.com` — to make the
    /// reqwest client send there instead of the real Azure host we
    /// patch `chat_completions_url()` by routing through the mock host
    /// directly (see [`bridge_pointed_at_mock`]).
    fn sample_model() -> Arc<Model> {
        Arc::new(
            serde_json::from_str(
                r#"{
                    "display_name": "my-azure-gpt4",
                    "provider": "openai",
                    "model_name": "gpt4o-prod",
                    "provider_key_id": "11111111-1111-1111-1111-111111111111"
                }"#,
            )
            .unwrap(),
        )
    }

    fn sample_pk(api_base: Option<&str>) -> Arc<ProviderKey> {
        let api_base_json = match api_base {
            Some(b) => format!(r#", "api_base": "{b}""#),
            None => String::new(),
        };
        Arc::new(
            serde_json::from_str(&format!(
                r#"{{"display_name": "azure-prod", "api_key": "az-key"{api_base_json}}}"#
            ))
            .unwrap(),
        )
    }

    /// Build a `ProviderKey` whose `secret` is the JSON-encoded AAD
    /// credentials shape. Used by the D6.6 (Entra ID) tests; sidesteps
    /// the string-escaping awkwardness of embedding JSON inside JSON.
    fn sample_pk_with_aad_secret(api_base: &str) -> Arc<ProviderKey> {
        let aad_json = r#"{"tenant_id":"tenant-uuid-aaa","client_id":"client-uuid-bbb","client_secret":"aad-secret-rotation-managed"}"#;
        let pk = serde_json::from_value::<ProviderKey>(serde_json::json!({
            "display_name": "azure-aad-prod",
            "api_key": aad_json,
            "api_base": api_base,
        }))
        .unwrap();
        Arc::new(pk)
    }

    fn sample_pk_with_overrides(api_base: &str, overrides_json: &str) -> Arc<ProviderKey> {
        Arc::new(
            serde_json::from_str(&format!(
                r#"{{"display_name": "azure-prod", "api_key": "az-key", "api_base": "{api_base}", {overrides_json}}}"#
            ))
            .unwrap(),
        )
    }

    /// Build a `BridgeContext` configured for dispatch tests:
    /// `Model.model_name = "gpt4o-prod"` and `ProviderKey.api_base`
    /// pinned to the canonical `https://acme-west.openai.azure.com`
    /// (so `AzureUpstreamRef::resolve` succeeds against the strict
    /// host-suffix check). The actual POST URL is rewritten by
    /// [`AzureOpenAiBridge::with_url_override`] to point at the
    /// wiremock server, so the test exercises the full `chat()` /
    /// `chat_stream()` entry point.
    fn canonical_test_ctx() -> BridgeContext {
        BridgeContext::new(
            "req-azure-1",
            sample_model(),
            sample_pk(Some("https://acme-west.openai.azure.com")),
        )
    }

    /// Compute the URL the wiremock server should receive — mirrors
    /// what `AzureUpstreamRef::chat_completions_url()` would produce
    /// but rooted at the mock's URI. Pass to
    /// [`AzureOpenAiBridge::with_url_override`].
    /// Test helper: build an Azure credential for the api-key branch.
    /// Mirrors the inbound shape the production parser produces for
    /// a verbatim-string secret.
    fn api_key_auth(key: &str) -> AzureCredential {
        AzureCredential::ApiKey(key.to_string())
    }

    /// Test helper: build an Azure credential for the AAD-bearer branch.
    fn bearer_auth(token: &str) -> AzureCredential {
        AzureCredential::Bearer(token.to_string())
    }

    fn mock_chat_url(mock_uri: &str, deployment: &str) -> String {
        format!(
            "{}/openai/deployments/{}/chat/completions?api-version=2024-10-21",
            mock_uri, deployment,
        )
    }

    fn model_for_deployment(deployment: &str) -> Arc<Model> {
        Arc::new(
            serde_json::from_value(serde_json::json!({
                "display_name": "my-azure-gpt4",
                "provider": "openai",
                "model_name": deployment,
                "provider_key_id": "11111111-1111-1111-1111-111111111111",
            }))
            .unwrap(),
        )
    }

    /// One Provider Key fronting two deployments. The URL embeds the
    /// deployment name, so the endpoint URL cache has to hold a row per
    /// deployment: keying it by Provider Key alone makes each deployment
    /// invalidate the previous one's row — every request a miss, plus a
    /// window in which a stale row answers with the *other* deployment's
    /// URL.
    ///
    /// Deliberately built without `with_url_override`: that seam bypasses
    /// the cache, so a test using it proves nothing about this. The
    /// wiremock URI reaches the same code through
    /// `AzureUpstreamRef::resolve`'s verbatim-override branch.
    #[tokio::test]
    async fn url_cache_holds_a_row_per_deployment() {
        let server = MockServer::builder().start().await;
        for deployment in ["gpt4o-prod", "gpt4o-mini"] {
            Mock::given(method("POST"))
                .and(path(format!(
                    "/openai/deployments/{deployment}/chat/completions"
                )))
                .and(query_param("api-version", "2024-10-21"))
                .respond_with(CapturingResponder::default())
                .expect(3)
                .mount(&server)
                .await;
        }

        let bridge = AzureOpenAiBridge::new();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        for _ in 0..3 {
            for deployment in ["gpt4o-prod", "gpt4o-mini"] {
                let ctx = BridgeContext::new(
                    "req-azure-1",
                    model_for_deployment(deployment),
                    sample_pk(Some(&server.uri())),
                )
                .with_resource_ids("m-1", "pk-azure-rows");
                bridge.chat(&req, &ctx).await.unwrap();
            }
        }
        // Each `.expect(3)` is verified when the server drops; a row
        // keyed without the deployment cross-serves and fails both.
    }

    /// An edited `api_base` has to reach the deployment-keyed rows: a
    /// cached URL that outlives the edit keeps sending the key's
    /// credential to the host the operator just re-pointed away from.
    #[tokio::test]
    async fn url_cache_follows_an_api_base_edit_for_the_same_key_id() {
        async fn mount(server: &MockServer) {
            Mock::given(method("POST"))
                .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
                .respond_with(CapturingResponder::default())
                .expect(1)
                .mount(server)
                .await;
        }
        let first = MockServer::builder().start().await;
        let second = MockServer::builder().start().await;
        mount(&first).await;
        mount(&second).await;

        let bridge = AzureOpenAiBridge::new();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        for host in [&first, &second] {
            let ctx = BridgeContext::new(
                "req-azure-1",
                model_for_deployment("gpt4o-prod"),
                sample_pk(Some(&host.uri())),
            )
            .with_resource_ids("m-1", "pk-azure-repoint");
            bridge.chat(&req, &ctx).await.unwrap();
        }
    }

    #[test]
    fn build_request_headers_uses_api_key_not_bearer() {
        // Critical Azure-vs-OpenAI distinction: the auth header is
        // literally `api-key`, NOT `Authorization: Bearer`.
        let headers = build_request_headers(
            &api_key_auth("az-secret-key"),
            "req-1",
            false,
            &UpstreamHeaderContext::default(),
        )
        .unwrap();
        assert_eq!(headers.get("api-key").unwrap(), "az-secret-key");
        assert!(
            !headers.contains_key("authorization"),
            "must NOT set Authorization header for Azure api-key scheme"
        );
        assert_eq!(headers.get("content-type").unwrap(), "application/json");
        assert_eq!(headers.get("x-aisix-request-id").unwrap(), "req-1");
        assert!(
            !headers.contains_key("accept"),
            "Accept header must not be set for non-streaming requests"
        );
    }

    #[test]
    fn build_request_headers_sets_sse_accept_when_streaming() {
        let headers = build_request_headers(
            &api_key_auth("az-key"),
            "req-1",
            true,
            &UpstreamHeaderContext::default(),
        )
        .unwrap();
        assert_eq!(headers.get("accept").unwrap(), "text/event-stream");
    }

    #[test]
    fn default_headers_cannot_displace_the_slot_this_bridge_filled() {
        // `default_headers` is a fallback, never an override: the bridge
        // fills its credential slot first, so an entry of the same name is
        // declined. The OTHER slot is a different question — this bridge
        // does not fill `authorization` under `api-key` auth, so an
        // operator entry reaches it, which is how an Azure-shaped upstream
        // behind its own bearer-authenticated hop is reached.
        use std::collections::HashMap;
        let mut default_headers = HashMap::new();
        default_headers.insert("api-key".to_string(), "OVERRIDE-KEY".to_string());
        default_headers.insert("authorization".to_string(), "Bearer hop-token".to_string());
        let request_overrides = RequestOverrides {
            default_headers,
            ..Default::default()
        };
        let headers = build_request_headers(
            &api_key_auth("legit-key"),
            "req-1",
            false,
            &UpstreamHeaderContext::from_overrides(Some(&request_overrides)),
        )
        .unwrap();
        assert_eq!(
            headers.get("api-key").unwrap(),
            "legit-key",
            "the bridge filled this slot first, so the entry is declined"
        );
        assert_eq!(
            headers.get("authorization").unwrap(),
            "Bearer hop-token",
            "a slot no auth mode fills is the operator's to set"
        );

        // AAD auth fills `authorization` instead, and then it is the
        // declined one — the rule is which slot the bridge filled, not
        // which name it is.
        let headers = build_request_headers(
            &bearer_auth("aad-token"),
            "req-1",
            false,
            &UpstreamHeaderContext::from_overrides(Some(&request_overrides)),
        )
        .unwrap();
        assert_eq!(headers.get("authorization").unwrap(), "Bearer aad-token");
        assert_eq!(headers.get("api-key").unwrap(), "OVERRIDE-KEY");
    }

    #[test]
    fn build_request_headers_default_headers_allow_custom_non_reserved() {
        use std::collections::HashMap;
        let mut default_headers = HashMap::new();
        default_headers.insert("x-custom-trace".to_string(), "trace-123".to_string());
        let request_overrides = RequestOverrides {
            default_headers,
            ..Default::default()
        };
        let headers = build_request_headers(
            &api_key_auth("k"),
            "req-1",
            false,
            &UpstreamHeaderContext::from_overrides(Some(&request_overrides)),
        )
        .unwrap();
        assert_eq!(headers.get("x-custom-trace").unwrap(), "trace-123");
    }

    #[test]
    fn build_request_headers_rejects_invalid_api_key_chars() {
        // A secret with a newline would let an operator inject extra
        // headers via the api-key value.
        let err = build_request_headers(
            &api_key_auth("legit\nx-evil: 1"),
            "req-1",
            false,
            &UpstreamHeaderContext::default(),
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::InvalidUpstreamCredentials(_)));
        assert_eq!(err.http_status(), 401);
    }

    #[test]
    fn build_request_headers_rejects_invalid_request_id_chars() {
        let err = build_request_headers(
            &api_key_auth("legit"),
            "req\nbad",
            false,
            &UpstreamHeaderContext::default(),
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::Config(_)));
    }

    #[tokio::test]
    async fn chat_with_missing_api_base_errors_before_dispatch() {
        let bridge = AzureOpenAiBridge::new();
        let ctx = BridgeContext::new("req-1", sample_model(), sample_pk(None));
        let req = ChatFormat::new("customer-facing-name", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(msg.contains("no api_base"), "got {msg}");
            }
            other => panic!("expected InvalidUpstreamConfig error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_with_empty_secret_errors_before_dispatch() {
        let bridge = AzureOpenAiBridge::new();
        // Build a PK whose api_key is empty.
        let pk: Arc<ProviderKey> = Arc::new(
            serde_json::from_str(
                r#"{"display_name": "azure-prod", "api_key": "", "api_base": "https://acme-west.openai.azure.com"}"#,
            )
            .unwrap(),
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        let req = ChatFormat::new("customer-facing-name", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        assert_eq!(err.http_status(), 401);
        match err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(msg.contains("api_key is empty"), "got {msg}");
            }
            other => panic!("expected InvalidUpstreamCredentials error, got {other:?}"),
        }
    }

    /// Per-test responder that records both the inbound request body
    /// AND headers so tests can assert (a) the renamed key carries the
    /// original value (Audit M2), (b) `Authorization` is absent at the
    /// wire (Audit M3 — defense in depth atop the unit-tested
    /// `build_request_headers`), and (c) the full body shape (Audit M4).
    #[derive(Clone, Default)]
    struct CapturingResponder {
        captured_body: std::sync::Arc<std::sync::Mutex<Option<serde_json::Value>>>,
        captured_headers: std::sync::Arc<std::sync::Mutex<Option<http::HeaderMap>>>,
        response_template: std::sync::Arc<std::sync::Mutex<Option<ResponseTemplate>>>,
    }

    impl CapturingResponder {
        fn with_response(self, template: ResponseTemplate) -> Self {
            *self.response_template.lock().unwrap() = Some(template);
            self
        }
    }

    impl Respond for CapturingResponder {
        fn respond(&self, req: &MockRequest) -> ResponseTemplate {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
            *self.captured_body.lock().unwrap() = Some(body);
            *self.captured_headers.lock().unwrap() = Some(req.headers.clone());
            self.response_template
                .lock()
                .unwrap()
                .clone()
                .unwrap_or_else(|| {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "id": "x", "model": "gpt4o-prod", "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop"
                        }], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                    }))
                })
        }
    }

    // ─── bridge.chat() end-to-end against wiremock via url_override ────
    //
    // These tests drive the **real** `AzureOpenAiBridge::chat()` /
    // `chat_stream()` entry point. The canonical api_base
    // `https://acme-west.openai.azure.com` lets `AzureUpstreamRef::resolve`
    // succeed (strict host-suffix check passes), and
    // [`AzureOpenAiBridge::with_url_override`] rewrites the POST URL
    // to the wiremock server. So everything the bridge does at runtime
    // (header building, body building, override apply, error mapping,
    // SSE decoding, deadline handling) is exercised; only the final
    // hostname is different from production.

    #[tokio::test]
    async fn chat_dispatch_sends_api_key_header_and_deployment_url() {
        let server = MockServer::builder().start().await;
        // Mock asserts: POST + path with deployment + api-version
        // query + api-key header carrying the literal secret.
        let responder = CapturingResponder::default().with_response(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-azure-1",
                "model": "gpt4o-prod",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi from azure"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
            })),
        );
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .and(query_param("api-version", "2024-10-21"))
            .and(header("api-key", "az-key"))
            .and(header("content-type", "application/json"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(chat.message.content_str(), "hi from azure");

        // Audit M3: assert `Authorization` is absent on the wire (not
        // just absent from the helper's output).
        let captured = responder.captured_headers.lock().unwrap().clone().unwrap();
        assert!(
            !captured.contains_key("authorization"),
            "Authorization must not be on the wire; headers={captured:?}"
        );
        assert_eq!(
            captured.get("api-key").and_then(|v| v.to_str().ok()),
            Some("az-key"),
            "api-key must reach the wire with the literal secret"
        );
    }

    #[tokio::test]
    async fn chat_body_full_shape_on_the_wire() {
        // Audit M4: assert the full body shape, not just the `model`
        // field — `messages` array present, `stream: false` for
        // non-streaming, content matches the request.
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new(
            "my-azure-gpt4",
            vec![
                ChatMessage::developer("follow application instructions"),
                ChatMessage::user("hi"),
            ],
        );
        bridge.chat(&req, &ctx).await.unwrap();

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            body.get("model").and_then(|v| v.as_str()),
            Some("gpt4o-prod"),
            "body.model must = deployment name; got body={body}"
        );
        let messages = body.get("messages").and_then(|v| v.as_array()).unwrap();
        assert_eq!(messages.len(), 2, "exactly two messages; got body={body}");
        assert_eq!(
            messages[0].get("role").and_then(|v| v.as_str()),
            Some("system"),
            "Azure API version 2024-10-21 receives developer instructions as system"
        );
        assert_eq!(
            messages[0].get("content").and_then(|v| v.as_str()),
            Some("follow application instructions")
        );
        assert_eq!(
            messages[1].get("role").and_then(|v| v.as_str()),
            Some("user")
        );
        assert_eq!(
            messages[1].get("content").and_then(|v| v.as_str()),
            Some("hi")
        );
        assert_eq!(
            body.get("stream").and_then(|v| v.as_bool()),
            Some(false),
            "stream: false for chat (non-streaming); got body={body}"
        );
    }

    #[tokio::test]
    async fn chat_tolerates_content_filter_results_in_response() {
        // Azure-specific: responses include `prompt_filter_results`
        // and `content_filter_results` blocks. The reused OpenAi
        // wire parsers must not blow up on these extension fields —
        // they don't set `deny_unknown_fields`, so serde discards.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-azure-cf",
                "model": "gpt4o-prod",
                "prompt_filter_results": [{
                    "prompt_index": 0,
                    "content_filter_results": {
                        "hate": {"filtered": false, "severity": "safe"},
                        "self_harm": {"filtered": false, "severity": "safe"},
                        "sexual": {"filtered": false, "severity": "safe"},
                        "violence": {"filtered": false, "severity": "safe"}
                    }
                }],
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "filtered ok"},
                    "finish_reason": "stop",
                    "content_filter_results": {
                        "hate": {"filtered": false, "severity": "safe"}
                    }
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(chat.message.content_str(), "filtered ok");
        assert_eq!(chat.usage.total_tokens, 7);
    }

    #[tokio::test]
    async fn chat_applies_param_renames_to_outbound_body() {
        // Audit M2: assert the renamed key carries the original VALUE,
        // not just that the key swap happened.
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let overrides_json = r#""request": {"param_renames": {"max_tokens": "max_completion_tokens"}, "param_constraints": null, "default_body_fields": {}, "default_headers": {}}"#;
        let pk = sample_pk_with_overrides("https://acme-west.openai.azure.com", overrides_json);
        let ctx = BridgeContext::new("r", sample_model(), pk);
        let req: ChatFormat = serde_json::from_str(
            r#"{"model": "my-azure-gpt4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}"#,
        )
        .unwrap();
        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        bridge.chat(&req, &ctx).await.unwrap();

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        assert!(
            body.get("max_tokens").is_none(),
            "original max_tokens key must be gone; body={body}"
        );
        assert_eq!(
            body.get("max_completion_tokens").and_then(|v| v.as_u64()),
            Some(100),
            "renamed key must carry the original value of 100; body={body}"
        );
    }

    #[tokio::test]
    async fn chat_maps_upstream_400_to_the_upstream_message() {
        // The caller receives Azure's own error text.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_string(
                "The API deployment for 'gpt4o-prod' does not exist on resource 'acme-west'",
            ))
            .expect(1)
            .mount(&server)
            .await;
        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status, message, ..
            } => {
                assert_eq!(status, 400);
                assert_eq!(
                    message,
                    "The API deployment for 'gpt4o-prod' does not exist on resource 'acme-west'"
                );
            }
            other => panic!("expected UpstreamStatus, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_maps_404_to_the_upstream_message() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(ResponseTemplate::new(404).set_body_string("operator-internal: foo-bar"))
            .expect(1)
            .mount(&server)
            .await;
        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status, message, ..
            } => {
                assert_eq!(status, 404);
                assert_eq!(message, "operator-internal: foo-bar");
            }
            other => panic!("expected UpstreamStatus, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_maps_429_with_retry_after_and_the_upstream_message() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "30")
                    .set_body_string("rate limited — quota for deployment gpt4o-prod exceeded"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status,
                retry_after,
                message,
                ..
            } => {
                assert_eq!(status, 429);
                assert_eq!(retry_after, Some(std::time::Duration::from_secs(30)));
                assert_eq!(
                    message,
                    "rate limited — quota for deployment gpt4o-prod exceeded"
                );
            }
            other => panic!("expected UpstreamStatus with retry_after, got {other:?}"),
        }
    }

    /// Copilot review (PR #323): the translation table keys on Azure's
    /// `error.code`, not its `type`. For OpenAI-compatible tokens that Azure
    /// inherits unchanged (e.g. `rate_limit_exceeded`), the bridge
    /// must populate BOTH `parsed.kind` AND `parsed.code` from the
    /// upstream — otherwise the downstream OpenAI client receives
    /// `error.type=rate_limit_exceeded` but `error.code=null`, which
    /// is exactly the SDK-retry-logic break that issue #322 calls out.
    #[tokio::test]
    async fn chat_429_preserves_openai_compatible_code_for_sdk_retry() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_raw(
                br#"{"error":{"code":"rate_limit_exceeded","message":"slow down"}}"#.as_slice(),
                "application/json",
            ))
            .mount(&server)
            .await;
        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus { parsed, .. } => {
                let parsed = parsed.expect("envelope parsed");
                assert_eq!(parsed.kind.as_deref(), Some("rate_limit_exceeded"));
                assert_eq!(
                    parsed.code.as_deref(),
                    Some("rate_limit_exceeded"),
                    "OpenAI-compat code must flow through view.code for SDK retry"
                );
            }
            other => panic!("expected UpstreamStatus, got {other:?}"),
        }
    }

    /// A non-JSON body (HTML error page from Azure Front Door, etc.)
    /// yields no parsed view.
    #[tokio::test]
    async fn chat_400_non_json_body_has_no_parsed_view() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(
                b"<html><body>403 Forbidden by Front Door</body></html>".as_slice(),
                "text/html",
            ))
            .mount(&server)
            .await;
        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus { parsed, .. } => {
                assert!(
                    parsed.is_none(),
                    "non-JSON body must not produce a parsed view; got {parsed:?}"
                );
            }
            other => panic!("expected UpstreamStatus, got {other:?}"),
        }
    }

    /// Audit fix (PR #323 follow-up): the `inner_error` casing
    /// variant is what most Azure docs show, but Azure ALSO emits
    /// `innererror` (smushed) on some endpoints. Both must be
    /// recognised by the parser.
    #[tokio::test]
    async fn chat_400_with_innererror_smushed_casing_also_lifts_kind() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(
                br#"{"error":{"code":"invalid_request_error","message":"blocked","innererror":{"code":"ResponsibleAIPolicyViolation"}}}"#.as_slice(),
                "application/json",
            ))
            .mount(&server)
            .await;
        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus { parsed, .. } => {
                let parsed = parsed.expect("innererror parsed");
                assert_eq!(parsed.kind.as_deref(), Some("ResponsibleAIPolicyViolation"));
            }
            other => panic!("expected UpstreamStatus, got {other:?}"),
        }
    }

    /// Audit fix (PR #323 MEDIUM-2): structured-parse path —
    /// Azure-specific `inner_error.code = ResponsibleAIPolicyViolation`
    /// must surface as `parsed.kind`, not be flattened under the outer
    /// `error.code`. `wire: AzureOpenAI` must be set so the
    /// translation layer picks the Azure-aware code map.
    /// `parsed.message` stays `None` (deployment id leak).
    #[tokio::test]
    async fn chat_400_with_inner_error_responsible_ai_lifts_kind() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(
                br#"{"error":{"code":"invalid_request_error","message":"blocked","inner_error":{"code":"ResponsibleAIPolicyViolation"}}}"#.as_slice(),
                "application/json",
            ))
            .mount(&server)
            .await;
        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status,
                wire,
                parsed,
                ..
            } => {
                assert_eq!(status, 400);
                assert_eq!(wire, aisix_gateway::UpstreamWire::AzureOpenAI);
                let parsed = parsed.expect("inner_error parsed");
                assert_eq!(parsed.kind.as_deref(), Some("ResponsibleAIPolicyViolation"));
                assert_eq!(parsed.message.as_deref(), Some("blocked"));
            }
            other => panic!("expected UpstreamStatus, got {other:?}"),
        }
    }

    /// Audit L3: `chat_against_full_bridge_dispatch` calls the real
    /// Azure DNS (`acme-west.openai.azure.com`). Marked `#[ignore]`
    /// because (a) CI runners with corporate proxies may resolve it
    /// to unexpected hosts, (b) it takes wall-clock time to fail. Run
    /// manually with `cargo test -- --ignored` to sanity-check that
    /// the bridge reaches the network layer end-to-end.
    #[tokio::test]
    #[ignore = "calls real Azure DNS; run with `cargo test -- --ignored`"]
    async fn chat_against_real_azure_reaches_network() {
        let bridge = AzureOpenAiBridge::new();
        let ctx = BridgeContext::new(
            "req-1",
            sample_model(),
            sample_pk(Some("https://acme-west.openai.azure.com")),
        );
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::Transport(_)
            | BridgeError::TransportWithDiagnostic { .. }
            | BridgeError::UpstreamStatus { .. } => {
                // expected — we reached the network
            }
            other => panic!(
                "expected Transport or UpstreamStatus (proving we reached network); got {other:?}"
            ),
        }
    }

    /// D6 audit HIGH-1 regression (from #313 skeleton): dispatch must
    /// read the upstream deployment from `ctx.model.model_name`, NOT
    /// from `req.model`. `req.model` is the customer-typed display
    /// name; resolving off it would produce
    /// `/openai/deployments/customer-facing-name/...` — 404 from
    /// Azure every time.
    #[tokio::test]
    async fn chat_ignores_req_model_and_uses_ctx_model_name() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "x", "model": "gpt4o-prod", "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        // req.model is the customer-facing display name. The URL the
        // bridge dispatches to must use ctx.model.model_name
        // ("gpt4o-prod") not req.model ("customer-facing-name").
        let req = ChatFormat::new("customer-facing-name", vec![ChatMessage::user("hi")]);
        bridge.chat(&req, &ctx).await.unwrap();
        // Path matcher on `gpt4o-prod` proves dispatch used model_name.
    }

    #[tokio::test]
    async fn chat_stream_yields_chunks_until_done_marker_with_inline_content_filters() {
        // Audit H3: SSE stream chunks can carry `prompt_filter_results`
        // (top-level) and `content_filter_results` (per-choice) — the
        // reused OpenAiStreamChunk parsers must tolerate both without
        // breaking deserialization.
        let server = MockServer::builder().start().await;
        let sse_body = concat!(
            // chunk 1 — top-level prompt_filter_results + empty choices (Azure prelude)
            "data: {\"id\":\"x\",\"model\":\"gpt4o-prod\",\"prompt_filter_results\":[{\"prompt_index\":0,\"content_filter_results\":{\"hate\":{\"filtered\":false,\"severity\":\"safe\"}}}],\"choices\":[]}\n\n",
            // The same prelude as Azure sends it, with no id and no model.
            "data: {\"id\":\"\",\"model\":\"\",\"prompt_filter_results\":[],\"choices\":[]}\n\n",
            // chunk 2 — content delta with per-choice content_filter_results
            "data: {\"id\":\"x\",\"model\":\"gpt4o-prod\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"hello\"},\"content_filter_results\":{\"hate\":{\"filtered\":false,\"severity\":\"safe\"}},\"finish_reason\":null}]}\n\n",
            // chunk 3 — content delta with finish_reason
            "data: {\"id\":\"x\",\"model\":\"gpt4o-prod\",\"choices\":[{\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let responder = CapturingResponder::default().with_response(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body),
        );
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .and(header("accept", "text/event-stream"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let ctx = canonical_test_ctx();
        let req = ChatFormat::new(
            "my-azure-gpt4",
            vec![
                ChatMessage::developer("follow application instructions"),
                ChatMessage::user("hi"),
            ],
        );
        let mut stream = bridge.chat_stream(&req, &ctx).await.unwrap();
        let mut chunks = Vec::new();
        while let Some(item) = stream.next().await {
            chunks.push(item.unwrap());
        }
        // Audit H3 specifically: chunk 1 has empty choices — yielded
        // chunk's delta is the default. Chunk 2 carries "hello".
        // Chunk 3 carries " world" + finish_reason=stop.
        assert!(
            chunks.len() >= 3,
            "expected at least 3 chunks (incl. Azure prelude); got {chunks:?}"
        );
        assert!(chunks.iter().all(|c| c.id == "x"), "{chunks:?}");
        let content_chunk = chunks
            .iter()
            .find(|c| c.delta.content.as_deref() == Some("hello"))
            .expect("must find a chunk with content=hello");
        assert_eq!(
            content_chunk.delta.role,
            Some(aisix_gateway::Role::Assistant)
        );
        let last = chunks.last().unwrap();
        assert!(
            last.finish_reason.is_some(),
            "last chunk must carry finish_reason"
        );
        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            body.get("messages"),
            Some(&serde_json::json!([
                {"role": "system", "content": "follow application instructions"},
                {"role": "user", "content": "hi"}
            ])),
            "streaming Azure requests map developer instructions to system: {body}"
        );
    }

    #[tokio::test]
    async fn chat_stream_enforces_per_chunk_deadline() {
        // Audit H2: a slow / hanging stream body must not wedge after
        // headers arrive. The bridge enforces the deadline on each
        // per-chunk wait, not just on the initial POST.
        let server = MockServer::builder().start().await;
        // 1s delay before the SSE body is emitted. With a 200ms
        // deadline, the bridge should surface a Timeout from the
        // per-chunk wait — the headers arrive instantly (mock
        // responds with 200), but the body delivery sits idle.
        Mock::given(method("POST"))
            .and(path("/openai/deployments/gpt4o-prod/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_delay(std::time::Duration::from_secs(2))
                    .set_body_string("data: [DONE]\n\n"),
            )
            .mount(&server)
            .await;

        let bridge =
            AzureOpenAiBridge::new().with_url_override(mock_chat_url(&server.uri(), "gpt4o-prod"));
        let mut ctx = canonical_test_ctx();
        ctx.deadline = Some(std::time::Duration::from_millis(200));
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        // The initial POST happens within deadline (mock 200 OK), but
        // wiremock's set_delay applies to the response *body*, so
        // either the initial with_deadline or the per-chunk timeout
        // fires. Either way the bridge must emit a Timeout.
        let result = bridge.chat_stream(&req, &ctx).await;
        match result {
            Ok(mut stream) => {
                let next = stream.next().await;
                match next {
                    Some(Err(BridgeError::Timeout { .. })) => {}
                    other => panic!("expected per-chunk Timeout, got {other:?}"),
                }
            }
            Err(BridgeError::Timeout { .. }) => {
                // Acceptable: initial POST already timed out.
            }
            Err(other) => panic!("expected Timeout, got {other:?}"),
        }
    }

    /// AISIX-Cloud#1122: `stream_timeout` is defined as the maximum gap
    /// *between* chunks (see `Model::stream_timeout`), but the budget was
    /// applied as `timeout_at(started + d)` — one absolute instant reused
    /// for every chunk, i.e. a ceiling on the whole response. A long but
    /// perfectly healthy stream was cut off with a Timeout once its total
    /// duration passed a single gap's budget.
    ///
    /// Here every gap (80ms) is comfortably inside the budget (250ms)
    /// while the total (~320ms) is past it. Per-chunk semantics deliver
    /// the whole stream; the absolute deadline truncated it.
    #[tokio::test]
    async fn stream_budget_bounds_each_chunk_gap_not_the_whole_response() {
        use futures::stream::StreamExt as _;

        let gap = Duration::from_millis(80);
        let budget = Duration::from_millis(250);
        let frames: Vec<bytes::Bytes> = vec![
            bytes::Bytes::from(
                "data: {\"id\":\"x\",\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
            ),
            bytes::Bytes::from(
                "data: {\"id\":\"x\",\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n",
            ),
            bytes::Bytes::from(
                "data: {\"id\":\"x\",\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"c\"},\"finish_reason\":\"stop\"}]}\n\n",
            ),
            bytes::Bytes::from("data: [DONE]\n\n"),
        ];
        let byte_stream = futures::stream::iter(frames).then(move |b| async move {
            tokio::time::sleep(gap).await;
            Ok::<bytes::Bytes, reqwest::Error>(b)
        });

        let started = Instant::now();
        let mut stream = Box::pin(build_chunk_stream(
            byte_stream,
            None,
            Some(budget),
            ToolCallIndexer::default(),
        ));

        let mut content = String::new();
        while let Some(item) = stream.next().await {
            let chunk = item.expect("no chunk may time out — every gap is within budget");
            if let Some(text) = chunk.delta.content.as_deref() {
                content.push_str(text);
            }
        }

        assert_eq!(content, "abc", "the whole stream must be delivered");
        assert!(
            started.elapsed() > budget,
            "the test is only meaningful if the total run outlasts one gap's \
             budget (elapsed {:?}, budget {budget:?})",
            started.elapsed()
        );
    }

    /// The same contract as the test above, but driven through the public
    /// `chat_stream` entry point instead of `build_chunk_stream`, so it
    /// also covers `chat_stream` actually forwarding `ctx.deadline` — the
    /// helper-level test alone would still pass if that wiring were
    /// dropped.
    ///
    /// Needs an upstream that emits frames on a schedule, which wiremock
    /// cannot do (`set_delay` delays the response as a whole, which is
    /// exactly the distinction under test), so this hand-rolls a one-shot
    /// SSE server: no `content-length`, `connection: close`, body framed
    /// by EOF.
    #[tokio::test]
    async fn chat_stream_delivers_a_long_stream_whose_gaps_stay_within_budget() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let gap = Duration::from_millis(80);
        let budget = Duration::from_millis(250);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            // Drain the request headers so the client's write completes.
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            sock.write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
            )
            .await
            .unwrap();
            sock.flush().await.unwrap();
            for text in ["a", "b", "c"] {
                tokio::time::sleep(gap).await;
                let frame = format!(
                    "data: {{\"id\":\"x\",\"model\":\"m\",\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}},\"finish_reason\":null}}]}}\n\n"
                );
                sock.write_all(frame.as_bytes()).await.unwrap();
                sock.flush().await.unwrap();
            }
            tokio::time::sleep(gap).await;
            sock.write_all(b"data: [DONE]\n\n").await.unwrap();
            sock.flush().await.unwrap();
            sock.shutdown().await.unwrap();
        });

        let bridge = AzureOpenAiBridge::new()
            .with_url_override(mock_chat_url(&format!("http://{addr}"), "gpt4o-prod"));
        let mut ctx = canonical_test_ctx();
        ctx.deadline = Some(budget);
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);

        let started = Instant::now();
        let mut stream = bridge.chat_stream(&req, &ctx).await.expect("stream opens");
        let mut content = String::new();
        while let Some(item) = stream.next().await {
            let chunk = item.expect("no chunk may time out — every gap is within budget");
            if let Some(text) = chunk.delta.content.as_deref() {
                content.push_str(text);
            }
        }

        assert_eq!(content, "abc", "the whole stream must be delivered");
        assert!(
            started.elapsed() > budget,
            "the test is only meaningful if the total run outlasts one gap's \
             budget (elapsed {:?}, budget {budget:?})",
            started.elapsed()
        );
    }

    /// The counterpart that actually pins the wiring: response headers
    /// arrive immediately, so the connect-phase `with_deadline` is already
    /// satisfied, and only then does a single gap exceed the budget. The
    /// per-chunk timeout is therefore the only thing that can fire — so
    /// this test fails if `chat_stream` ever stops forwarding
    /// `ctx.deadline` into the stream, which the delivery test above
    /// (and a helper-level test) would not catch.
    #[tokio::test]
    async fn chat_stream_times_out_when_one_gap_exceeds_the_budget() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let budget = Duration::from_millis(150);
        let stall = Duration::from_millis(700);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            // Headers first and flushed, so the bridge commits the stream.
            sock.write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
            )
            .await
            .unwrap();
            sock.flush().await.unwrap();
            // ...then stall well past the budget before the first frame.
            tokio::time::sleep(stall).await;
            let _ = sock.write_all(b"data: [DONE]\n\n").await;
        });

        let bridge = AzureOpenAiBridge::new()
            .with_url_override(mock_chat_url(&format!("http://{addr}"), "gpt4o-prod"));
        let mut ctx = canonical_test_ctx();
        ctx.deadline = Some(budget);
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);

        let mut stream = bridge
            .chat_stream(&req, &ctx)
            .await
            .expect("headers arrive within the budget, so the stream opens");
        match stream.next().await {
            Some(Err(BridgeError::Timeout { .. })) => {}
            other => panic!("expected a per-chunk Timeout, got {other:?}"),
        }
    }

    // ─── AAD (Entra ID) auth scheme (D6.6) ─────────────────────────

    /// JSON-shaped Azure secret triggering the AAD branch.
    fn aad_secret_json() -> String {
        r#"{
            "tenant_id": "tenant-uuid-aaa",
            "client_id": "client-uuid-bbb",
            "client_secret": "aad-secret-rotation-managed"
        }"#
        .to_string()
    }

    #[test]
    fn azure_secret_parses_verbatim_string_as_api_key() {
        // Backward compat: existing pre-D6.6 deployments encode the
        // resource api-key as a bare string.
        let parsed = AzureSecret::parse("legacy-api-key-string").unwrap();
        match parsed {
            AzureSecret::ApiKey(k) => assert_eq!(k, "legacy-api-key-string"),
            other => panic!("verbatim string must parse as api-key, got {other:?}"),
        }
    }

    #[test]
    fn azure_secret_parses_json_object_as_aad_credentials() {
        let parsed = AzureSecret::parse(&aad_secret_json()).unwrap();
        match parsed {
            AzureSecret::Aad(creds) => {
                assert_eq!(creds.tenant_id, "tenant-uuid-aaa");
                assert_eq!(creds.client_id, "client-uuid-bbb");
                assert_eq!(creds.client_secret, "aad-secret-rotation-managed");
            }
            other => panic!("JSON-shaped secret must parse as AAD, got {other:?}"),
        }
    }

    #[test]
    fn azure_secret_behind_a_byte_order_mark_is_still_json() {
        for around in ["\u{feff}", "\u{200b}", "\u{a0}\u{feff}\n"] {
            let secret = format!("{around}{}{around}", aad_secret_json());
            assert!(uses_entra_credentials(&secret));
            assert!(matches!(
                AzureSecret::parse(&secret).unwrap(),
                AzureSecret::Aad(_)
            ));
            let cut_off = secret.replace('}', "");
            assert!(matches!(
                AzureSecret::parse(&cut_off).unwrap_err(),
                BridgeError::InvalidUpstreamCredentials(_)
            ));
            assert!(matches!(
                AzureSecret::parse(&format!("{around}key{around}")).unwrap(),
                AzureSecret::ApiKey(key) if key == "key"
            ));
        }
    }

    #[test]
    fn azure_secret_behind_anything_else_is_refused_and_not_a_key() {
        for front in ["\u{200e}", "\u{2060}", "'", "\""] {
            assert!(matches!(
                AzureSecret::parse(&format!("{front}{}", aad_secret_json())).unwrap_err(),
                BridgeError::InvalidUpstreamCredentials(_)
            ));
        }
    }

    #[test]
    fn azure_secret_parses_default_chain_with_and_without_a_client_id() {
        assert!(matches!(
            AzureSecret::parse(r#"{"auth_type":"default_chain"}"#).unwrap(),
            AzureSecret::DefaultChain { client_id: None }
        ));
        assert!(matches!(
            AzureSecret::parse(r#"{"auth_type":"default_chain","client_id":"uami"}"#).unwrap(),
            AzureSecret::DefaultChain { client_id: Some(ref c) } if c == "uami"
        ));
        assert!(uses_entra_credentials(r#"{"auth_type":"default_chain"}"#));
    }

    #[test]
    fn azure_secret_default_chain_rejects_static_credential_fields_and_unknown_modes() {
        for (secret, needle) in [
            (
                r#"{"auth_type":"default_chain","client_secret":"SECRET-MARKER"}"#,
                "`client_secret`",
            ),
            (
                r#"{"auth_type":"default_chain","tenant_id":"t"}"#,
                "`tenant_id`",
            ),
            (
                r#"{"auth_type":"default_chain","authority_host":"https://x"}"#,
                "`authority_host`",
            ),
            (
                r#"{"auth_type":"default_chain","client_id":""}"#,
                "client_id",
            ),
            (r#"{"auth_type":"managed_identity"}"#, "unknown `auth_type`"),
        ] {
            match AzureSecret::parse(secret).unwrap_err() {
                BridgeError::InvalidUpstreamCredentials(msg) => {
                    assert!(msg.contains(needle), "{secret}: {msg}");
                    assert!(!msg.contains("SECRET-MARKER"));
                }
                other => panic!("{secret}: {other:?}"),
            }
        }
    }

    #[test]
    fn azure_secret_rejects_empty_secret() {
        let err = AzureSecret::parse("   ").unwrap_err();
        assert!(matches!(err, BridgeError::InvalidUpstreamCredentials(_)));
        assert_eq!(err.http_status(), 401);
    }

    #[test]
    fn azure_secret_rejects_json_missing_required_aad_fields() {
        let err = AzureSecret::parse(r#"{"tenant_id":"t"}"#).unwrap_err();
        assert_eq!(err.http_status(), 401);
        match err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                // Message must NOT echo raw secret bytes (audit-aware).
                assert!(msg.contains("looks JSON-shaped"));
                assert!(!msg.contains("tenant-uuid-aaa"));
            }
            other => panic!("expected InvalidUpstreamCredentials, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_with_aad_secret_mints_token_and_sets_authorization_bearer_header() {
        // End-to-end pin: AAD JSON secret → token mint via wiremock
        // AAD endpoint → chat POST to Azure OpenAI endpoint carrying
        // Authorization: Bearer <minted-token> (NOT api-key:).
        let aad_server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/oauth2/v2.0/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "aad.bearer.test-token",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .expect(1)
            .mount(&aad_server)
            .await;

        let azure_server = MockServer::builder().start().await;
        let captured_headers: std::sync::Arc<std::sync::Mutex<Option<http::HeaderMap>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured_headers.clone();
        Mock::given(method("POST"))
            .respond_with(move |req: &wiremock::Request| {
                *captured_for_responder.lock().unwrap() = Some(req.headers.clone());
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id": "chatcmpl-aad-test",
                    "object": "chat.completion",
                    "created": 1700000000_i64,
                    "model": "gpt-4o",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "hello via aad"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}
                }))
            })
            .mount(&azure_server)
            .await;

        let bridge = AzureOpenAiBridge::new()
            .with_url_override(mock_chat_url(&azure_server.uri(), "gpt4o-prod"))
            .with_aad_token_endpoint_override(format!("{}/oauth2/v2.0/token", aad_server.uri()));
        let ctx = BridgeContext::new(
            "req-azure-1",
            sample_model(),
            sample_pk_with_aad_secret("https://acme-west.openai.azure.com"),
        );
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let resp = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(resp.message.content_str(), "hello via aad");

        let headers = captured_headers
            .lock()
            .unwrap()
            .clone()
            .expect("headers captured");
        assert_eq!(
            headers.get("authorization").unwrap(),
            "Bearer aad.bearer.test-token",
            "AAD path must send Authorization: Bearer <minted-token>"
        );
        assert!(
            !headers.contains_key("api-key"),
            "AAD path must NOT send api-key: header (mutually exclusive auth schemes)"
        );
    }

    #[tokio::test]
    async fn chat_with_aad_secret_caches_minted_token_across_calls() {
        // Three back-to-back chats with the same AAD secret must
        // share the cache slot — only one token-mint trip.
        let aad_server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/oauth2/v2.0/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "aad.cached-token",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .expect(1) // critical: must be called EXACTLY ONCE across 3 chats
            .mount(&aad_server)
            .await;

        let azure_server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "x", "object": "chat.completion", "created": 1700000000_i64,
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&azure_server)
            .await;

        let bridge = AzureOpenAiBridge::new()
            .with_url_override(mock_chat_url(&azure_server.uri(), "gpt4o-prod"))
            .with_aad_token_endpoint_override(format!("{}/oauth2/v2.0/token", aad_server.uri()));
        let ctx = BridgeContext::new(
            "req-azure-1",
            sample_model(),
            sample_pk_with_aad_secret("https://acme-west.openai.azure.com"),
        );
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        for _ in 0..3 {
            bridge.chat(&req, &ctx).await.unwrap();
        }
        // wiremock's `expect(1)` on the AAD mock asserts on server
        // drop that only one mint trip happened across three chats.
    }

    #[tokio::test]
    async fn cohere_embed_uses_a_minted_entra_token_as_bearer() {
        let aad = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/oauth2/v2.0/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "test-entra-token",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .expect(1)
            .mount(&aad)
            .await;
        let foundry = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/providers/cohere/v2/embed"))
            .and(wiremock::matchers::header(
                "authorization",
                "Bearer test-entra-token",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "embeddings": {"float": [[1.0]]}
            })))
            .expect(1)
            .mount(&foundry)
            .await;
        let mut pk = sample_pk_with_aad_secret(&foundry.uri());
        let key = Arc::get_mut(&mut pk).unwrap();
        key.adapter = Some(aisix_core::Adapter::AzureOpenai);
        key.azure_cohere = true;
        let ctx = BridgeContext::new("cohere-aad", sample_model(), pk);
        let req: EmbeddingRequest =
            serde_json::from_value(serde_json::json!({"model": "alias", "input": ["text"]}))
                .unwrap();
        let bridge = AzureOpenAiBridge::new()
            .with_aad_token_endpoint_override(format!("{}/oauth2/v2.0/token", aad.uri()));
        let response = bridge.embed(&req, &ctx).await.unwrap();
        assert_eq!(response.data.len(), 1);
        let received = foundry.received_requests().await.unwrap();
        assert!(!received[0].headers.contains_key("api-key"));
    }

    #[tokio::test]
    async fn chat_with_aad_secret_aad_4xx_surfaces_before_azure_call() {
        // AAD 401 bubbles out as Config (operator-actionable) without
        // ever calling the Azure OpenAI endpoint.
        let aad_server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(401).set_body_string(
                r#"{"error":"invalid_client","error_description":"AADSTS7000215"}"#,
            ))
            .mount(&aad_server)
            .await;

        let azure_server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0) // must NOT be called
            .mount(&azure_server)
            .await;

        let bridge = AzureOpenAiBridge::new()
            .with_url_override(mock_chat_url(&azure_server.uri(), "gpt4o-prod"))
            .with_aad_token_endpoint_override(format!("{}/oauth2/v2.0/token", aad_server.uri()));
        let ctx = BridgeContext::new(
            "req-azure-1",
            sample_model(),
            sample_pk_with_aad_secret("https://acme-west.openai.azure.com"),
        );
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::TokenExchangeStatus { diagnostic, .. } => {
                assert!(diagnostic.contains("invalid_client"));
                assert!(diagnostic.contains("AADSTS7000215"));
            }
            other => panic!("expected Config error, got {other:?}"),
        }
    }

    /// Audit LOW (audit-aigw-388-azure-aad): chat_stream must also
    /// resolve auth via the AAD path. The streaming code calls the
    /// same `resolve_auth` helper as chat(), so this regression-
    /// guards a future refactor that accidentally skipped it.
    /// Mirrors the same gap noted (and addressed in follow-up) by
    /// audit-aigw-387 on the Vertex SA OAuth side.
    #[tokio::test]
    async fn chat_stream_with_aad_secret_sets_authorization_bearer_header() {
        let aad_server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/oauth2/v2.0/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "aad.stream-bearer",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .expect(1)
            .mount(&aad_server)
            .await;

        let azure_server = MockServer::builder().start().await;
        let captured_headers: std::sync::Arc<std::sync::Mutex<Option<http::HeaderMap>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured_headers.clone();
        Mock::given(method("POST"))
            .respond_with(move |req: &wiremock::Request| {
                *captured_for_responder.lock().unwrap() = Some(req.headers.clone());
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string("data: [DONE]\n\n")
            })
            .mount(&azure_server)
            .await;

        let bridge = AzureOpenAiBridge::new()
            .with_url_override(mock_chat_url(&azure_server.uri(), "gpt4o-prod"))
            .with_aad_token_endpoint_override(format!("{}/oauth2/v2.0/token", aad_server.uri()));
        let ctx = BridgeContext::new(
            "req-azure-1",
            sample_model(),
            sample_pk_with_aad_secret("https://acme-west.openai.azure.com"),
        );
        let req = ChatFormat::new("my-azure-gpt4", vec![ChatMessage::user("hi")]);
        let mut stream = bridge.chat_stream(&req, &ctx).await.unwrap();
        while stream.next().await.is_some() {}

        let headers = captured_headers
            .lock()
            .unwrap()
            .clone()
            .expect("headers captured");
        assert_eq!(
            headers.get("authorization").unwrap(),
            "Bearer aad.stream-bearer",
            "chat_stream AAD path must send Authorization: Bearer <minted-token>"
        );
        assert!(
            !headers.contains_key("api-key"),
            "chat_stream AAD path must NOT send api-key: header"
        );
        assert_eq!(
            headers.get("accept").unwrap(),
            "text/event-stream",
            "chat_stream must request SSE via Accept header"
        );
    }
}
