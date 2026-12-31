//! Helpers shared by every endpoint that needs to dispatch to a Bridge.
//!
//! Every endpoint follows the same shape after Model resolution:
//!
//! 1. Take the resolved `Model` (already looked up by display_name).
//! 2. Resolve the `ProviderKey` it references (via `provider_key_id`).
//! 3. Compute the upstream base URL by combining the `Provider`'s
//!    default with the `ProviderKey`'s optional `api_base` override.
//!
//! These helpers existed inline in each endpoint as
//! `Model::base_url()`, `Model::upstream_model()`, and
//! `Model::provider_config.api_key` accessors. Phase B moved the
//! Model from "self-contained inline secret" to "ProviderKey
//! reference"; this module is the join point that recovers the old
//! ergonomics on the proxy side.
//!
//! Returns typed [`ProxyError`] variants so the caller's `?`
//! plumbing flows naturally.

use std::sync::{Arc, LazyLock};
use std::time::Instant;

use aisix_core::resource::ResourceEntry;
use aisix_core::{AisixSnapshot, ApiSurface, Model, ProviderKey};
use aisix_gateway::{Bridge, BridgeError, Hub};

/// Map a `reqwest` transport error from a raw-passthrough dispatch
/// (`/v1/responses`, `/v1/messages` Anthropic, `/v1/messages/count_tokens`)
/// into the gateway's [`BridgeError`]. A timed-out request becomes
/// [`BridgeError::Timeout`] so it surfaces as 504, classifies as `"timeout"`
/// in telemetry, and participates in routing failover exactly like the
/// Bridge-trait path (#554). Everything else stays a transport error.
///
/// `is_timeout()` is satisfied by three unrelated conditions — the
/// configured request budget expiring in hyper, the `connect_timeout`
/// expiring, and the kernel returning `ETIMEDOUT` for an unanswered SYN —
/// so the reqwest cause chain is carried onto the error. Without it all
/// three render as one sentence and an operator cannot tell a slow
/// upstream from one that was never reached (AISIX-Cloud#1093).
pub(crate) fn reqwest_error_to_bridge(e: &reqwest::Error, started: Instant) -> BridgeError {
    if e.is_timeout() {
        return aisix_gateway::classify_send_error(e, started);
    }
    BridgeError::http_transport(e)
}

use crate::error::ProxyError;

/// Resolve the Bridge to dispatch this request through.
///
/// `Hub::dispatch_two_tier` — specialized vendor first (keyed on
/// `ProviderKey.provider`), then adapter family (keyed on
/// `ProviderKey.adapter`). Vendor identity is an open string; adapter
/// is the closed 5-value enum. Any catalog vendor cp-api admits (xai,
/// openrouter, future long-tail) resolves through the family
/// fallthrough without a DP code change.
///
/// Returns `None` when both tiers miss (the PK carries neither a
/// registered `provider` nor a registered `adapter`) — caller surfaces
/// this as 503 "no dispatch path". cp-api writes `provider` + `adapter`
/// on every PK, so a miss means a genuine misconfiguration, not a
/// migration gap.
pub(crate) fn resolve_bridge(hub: &Hub, provider_key: &ProviderKey) -> Option<Arc<dyn Bridge>> {
    hub.dispatch_two_tier(provider_key)
}

/// Whether [`resolve_bridge`] hands the key to the Anthropic bridge: the
/// provider's own bridge comes first, the adapter's after it.
pub(crate) fn served_by_anthropic_bridge(key: &ProviderKey) -> bool {
    key.provider == "anthropic"
        || (key.adapter == Some(aisix_core::Adapter::Anthropic) && key.provider != "openai")
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChatUpstream {
    DefaultBridge,
    Gemini,
    /// The key's OpenAI Responses API, through
    /// [`crate::responses_upstream`].
    Responses,
    Unavailable,
}

/// Decide from the key of the concrete target, including every fallback attempt.
///
/// A key with Chat Completions disabled serves chat through Gemini when it
/// declares `gemini`, else through the Responses API when it declares
/// `responses`. An `azure-openai` key reads only
/// `apis.chat_completions.enabled`: disabled, it serves chat through Azure's
/// v1 Responses API, which it always serves.
pub(crate) fn chat_upstream(key: &ProviderKey) -> ChatUpstream {
    if is_azure_key(key) {
        let disabled = key
            .apis
            .as_ref()
            .and_then(|apis| apis.chat_completions.as_ref())
            .is_some_and(|api| !api.enabled);
        return if disabled {
            ChatUpstream::Responses
        } else {
            ChatUpstream::DefaultBridge
        };
    }
    if key.openai_chat_endpoint().is_none_or(|api| api.enabled) {
        ChatUpstream::DefaultBridge
    } else if key.apis.as_ref().is_some_and(|apis| apis.gemini.is_some()) {
        ChatUpstream::Gemini
    } else if key
        .apis
        .as_ref()
        .is_some_and(|apis| apis.responses.is_some())
    {
        ChatUpstream::Responses
    } else {
        ChatUpstream::Unavailable
    }
}

pub(crate) fn resolve_chat_bridge(hub: &Hub, key: &ProviderKey) -> Option<Arc<dyn Bridge>> {
    static GEMINI: LazyLock<Arc<dyn Bridge>> =
        LazyLock::new(|| Arc::new(crate::gemini::native::ChatBridge));
    match chat_upstream(key) {
        ChatUpstream::DefaultBridge => resolve_bridge(hub, key),
        ChatUpstream::Gemini => Some(Arc::clone(&GEMINI)),
        ChatUpstream::Responses => Some(crate::responses_upstream::bridge(is_azure_key(key))),
        ChatUpstream::Unavailable => None,
    }
}

/// Refuse a key whose credential could not be read from its secret store.
/// Like any other target the gateway has no usable credential for, it is a
/// failed attempt that a routing group moves past.
pub(crate) fn require_resolved(key: &ProviderKey) -> Result<(), BridgeError> {
    match &key.unresolved_secret {
        Some(unresolved) => Err(BridgeError::InvalidUpstreamCredentials(format!(
            "provider key {unresolved}"
        ))),
        None => Ok(()),
    }
}

/// Look up the `ProviderKey` to call a given `Model` with. Fails as
/// [`referenced_provider_key`] does, and as [`require_resolved`] does.
pub(crate) fn resolve_provider_key(
    snapshot: &AisixSnapshot,
    model: &Model,
) -> Result<Arc<ResourceEntry<ProviderKey>>, ProxyError> {
    let entry = referenced_provider_key(snapshot, model)?;
    require_resolved(&entry.value)?;
    Ok(entry)
}

/// The `ProviderKey` a given `Model` references, to read anything but its
/// credentials from. Returns a 400 if the Model is a virtual router (those
/// don't dispatch directly — caller should walk `routing.targets` first), or
/// if the referenced ProviderKey row is missing from the snapshot.
pub(crate) fn referenced_provider_key(
    snapshot: &AisixSnapshot,
    model: &Model,
) -> Result<Arc<ResourceEntry<ProviderKey>>, ProxyError> {
    let pk_id = model.provider_key_id.as_deref().ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} has no provider_key_id (routing models can't be dispatched directly)",
            model.display_name
        ))
    })?;
    // The request has now committed to a concrete target. Everything that
    // can still go wrong from here — a missing or unusable credential, the
    // upstream itself — produces an error that carries no upstream identity,
    // so the attribution is recorded at the last point that has it
    // (AISIX-Cloud#1325).
    crate::attribution::note_target(model, pk_id);
    let entry = snapshot.provider_keys.get_by_id(pk_id).ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} references unknown provider_key_id {pk_id:?}",
            model.display_name
        ))
    })?;
    if let Some(sse) = crate::attribution::sse_request() {
        sse.note_provider_key(&entry.value);
    }
    Ok(entry)
}

/// How the endpoint selects the credential slot for a concrete target.
#[derive(Clone, Copy, Default)]
pub(crate) enum CredentialSurface {
    #[default]
    Bridge,
    Chat,
    Embeddings,
    OpenAiOperation,
    Bearer,
    Rerank,
    Decisions,
    Messages,
    Responses {
        additional_tools: bool,
    },
    Gemini,
}

impl CredentialSurface {
    pub(crate) fn slot(self, model: &Model, key: &ProviderKey) -> Option<&'static str> {
        let azure_slot = || {
            if aisix_provider_azure_openai::uses_entra_credentials(&key.api_key) {
                "authorization"
            } else {
                "api-key"
            }
        };
        match self {
            Self::Messages if serves_natively_with(model, Some(key), ApiSurface::Messages) => {
                Some("x-api-key")
            }
            Self::Responses { additional_tools }
                if responses_served_natively_with(model, Some(key), additional_tools) =>
            {
                Some(if is_azure_key(key) {
                    azure_slot()
                } else {
                    "authorization"
                })
            }
            Self::Gemini if serves_natively_with(model, Some(key), ApiSurface::Gemini) => {
                Some("x-goog-api-key")
            }
            Self::Chat | Self::Gemini | Self::Messages | Self::Responses { .. }
                if chat_upstream(key) == ChatUpstream::Gemini =>
            {
                Some("x-goog-api-key")
            }
            Self::OpenAiOperation if is_azure_key(key) => Some(azure_slot()),
            Self::Embeddings if key.uses_azure_cohere() => Some("authorization"),
            Self::Decisions if crate::decisions::uses_foundry_credential(key) => Some(azure_slot()),
            Self::Rerank if key.adapter == Some(aisix_core::Adapter::Bedrock) => None,
            Self::OpenAiOperation | Self::Bearer | Self::Rerank | Self::Decisions => {
                Some("authorization")
            }
            _ => match aisix_gateway::upstream_protocol(key) {
                "anthropic" => Some("x-api-key"),
                "azure-openai" => Some(azure_slot()),
                "openai" | "vertex" => Some("authorization"),
                _ => None,
            },
        }
    }
}

/// The key the configured upstream call will actually use. The same
/// forwarding rules as the header builder decide whether the client took
/// the credential slot. Looking up a candidate does not claim attribution.
pub(crate) fn selected_provider_key(
    snapshot: &AisixSnapshot,
    model: &Model,
    client: Option<&crate::client_ip::ClientContext>,
    surface: CredentialSurface,
) -> Option<Arc<ResourceEntry<ProviderKey>>> {
    let key = snapshot
        .provider_keys
        .get_by_id(model.provider_key_id.as_deref()?)?;
    if let (Some(client), Some(_)) = (client, surface.slot(model, &key.value)) {
        let ctx = aisix_gateway::UpstreamHeaderContext::from_overrides(key.value.request.as_ref())
            .with_client_headers(&client.headers);
        if aisix_gateway::ForwardedClientHeaders::resolve(&ctx).brings_credential() {
            return None;
        }
    }
    Some(key)
}

/// Required `provider` (vendor id, free-form string) for a non-routing
/// Model. 400 if absent. Dispatch routing reads
/// `ProviderKey.adapter` + `ProviderKey.provider` — this helper just
/// confirms the Model has a non-routing shape and returns the vendor
/// id for telemetry / logs.
///
/// An ensemble model is rejected here with an explicit, accurate message:
/// it has no `provider` (its panel/judge members do), so without this guard
/// the generic "routing models can't be dispatched directly" branch below
/// would fire — misleading, since the model is an *ensemble*, not a router.
/// chat.rs branches to `dispatch_ensemble` before reaching this chokepoint,
/// so this guard is what every NON-chat endpoint (embeddings, images,
/// audio, completions, …) hits for an ensemble model.
pub(crate) fn require_provider(model: &Model) -> Result<&str, ProxyError> {
    refuse_ensemble(model)?;
    model.provider.as_deref().ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} has no provider (routing models can't be dispatched directly)",
            model.display_name
        ))
    })
}

/// The refusal of an ensemble model on every endpoint but chat.
pub(crate) fn refuse_ensemble(model: &Model) -> Result<(), ProxyError> {
    if model.is_ensemble() {
        return Err(ProxyError::InvalidRequest(format!(
            "model `{}` is an ensemble model; only /v1/chat/completions is supported",
            model.display_name
        )));
    }
    Ok(())
}

/// Enforce a Model's client-IP allowlist (`allowed_cidrs`, #557).
///
/// Called by every request-serving endpoint right after the requested Model
/// is resolved and before any upstream dispatch, so a disallowed source IP is
/// rejected with 403 before the provider is ever contacted (issue AC-1). For
/// routing models the check binds to the **requested** model — the access
/// decision belongs to the name the client asked for, not the chosen target.
///
/// No-op when the Model has no `allowed_cidrs` configured (the common case).
pub(crate) fn check_ip_access(model: &Model, source_ip: &str) -> Result<(), ProxyError> {
    if model.ip_allowed(source_ip) {
        return Ok(());
    }
    tracing::warn!(
        model = %model.display_name,
        source_ip = %source_ip,
        "request rejected: client IP not in model allowed_cidrs"
    );
    Err(ProxyError::ModelIpRestricted(model.display_name.clone()))
}

/// Whether this Model's upstream speaks the Anthropic wire protocol, i.e.
/// whether `/v1/messages` and `/v1/messages/count_tokens` may forward the
/// caller's Anthropic-native body verbatim instead of round-tripping it
/// through the cross-provider bridge.
///
/// Keyed on the ProviderKey's `adapter`, not on the vendor id:
/// `provider: "byo"` + `adapter: anthropic` is the documented way to front a
/// self-hosted or proxied Anthropic endpoint, and such an upstream serves
/// both routes exactly like the catalog vendor does. Gating on the vendor id
/// alone made `/v1/messages` bridge a body that needed no translation (which
/// drops caller-owned fields such as `cache_control`).
///
/// `model.provider` is still honoured so a ProviderKey written without an
/// adapter — cp-api's AdapterMap-absent degenerate boot — keeps dispatching
/// as before. A dangling `provider_key_id` likewise falls back to the vendor
/// id, leaving the dispatch path (not this gate) to report it.
pub(crate) fn speaks_anthropic(snapshot: &AisixSnapshot, model: &Model) -> bool {
    serves_natively(snapshot, model, ApiSurface::Messages)
}

/// Let the target's bridge learn what its upstream model id names before
/// [`anthropic_platform_bridge`] and the bridge's other synchronous
/// decisions read it ([`aisix_gateway::Bridge::prepare_model`]).
pub(crate) async fn prepare_target_model(hub: &Hub, snapshot: &AisixSnapshot, model: &Model) {
    let Some(pk) = model
        .provider_key_id
        .as_deref()
        .and_then(|id| snapshot.provider_keys.get_by_id(id))
    else {
        return;
    };
    let (Some(bridge), Some(name)) = (resolve_bridge(hub, &pk.value), model.model_name.as_deref())
    else {
        return;
    };
    bridge.prepare_model(&pk.value, name).await;
}

/// The platform bridge that serves `/v1/messages` (and its
/// `count_tokens` sub-route) for this target on the platform's own Claude
/// Messages routes — Claude on Amazon Bedrock or on Vertex AI. The caller's
/// Anthropic body is then forwarded nearly as it is and answered in the
/// same wire, rather than translated through the chat form; the other
/// endpoints keep translating, since the platform routes speak only the
/// Anthropic Messages wire. `None` for every other target.
pub(crate) fn anthropic_platform_bridge(
    hub: &Hub,
    snapshot: &AisixSnapshot,
    model: &Model,
) -> Option<Arc<dyn Bridge>> {
    let pk = snapshot
        .provider_keys
        .get_by_id(model.provider_key_id.as_deref()?)?;
    if !matches!(
        pk.value.adapter,
        Some(aisix_core::Adapter::Bedrock) | Some(aisix_core::Adapter::Vertex)
    ) {
        return None;
    }
    let bridge = resolve_bridge(hub, &pk.value)?;
    bridge
        .serves_anthropic_messages(model.model_name.as_deref()?)
        .then_some(bridge)
}

/// Whether this Model's upstream is Anthropic's **own** API, as opposed
/// to any of the other upstreams that merely speak the same wire
/// protocol.
///
/// [`speaks_anthropic`] answers "may this body be forwarded verbatim",
/// which is true for `provider: "byo"` + `adapter: anthropic` and for any
/// vendor declaring [`ProviderKey::apis`]`.messages` as well. This answers
/// the narrower question "is the request being billed and served by
/// Anthropic", which is what decides whether Anthropic-only request
/// metadata is meaningful at the other end. It is deliberately keyed on
/// the catalog vendor id rather than on `api_base`, so a first-party key
/// pointed at a regional or proxied Anthropic endpoint still counts.
///
/// `serves_natively` is the second half rather than a redundant one: a
/// hand-written resources file can put `provider: "anthropic"` in front of
/// a platform-adapter key, and such a request is translated onto Bedrock's
/// or Vertex's own route, where Anthropic's metadata means no more than it
/// does to any other foreign upstream.
pub(crate) fn is_first_party_anthropic(snapshot: &AisixSnapshot, model: &Model) -> bool {
    model.provider.as_deref() == Some("anthropic") && speaks_anthropic(snapshot, model)
}

/// Whether a Messages body forwarded natively to this target reaches an
/// official Claude publisher, which refuses any thinking signature or
/// redacted data it did not issue: Claude on a platform's own Messages
/// routes, an `anthropic` key, or any key whose Messages base is
/// Anthropic's own API host.
pub(crate) fn messages_reach_claude(
    snapshot: &AisixSnapshot,
    model: &Model,
    platform: bool,
) -> bool {
    platform
        || is_first_party_anthropic(snapshot, model)
        || referenced_provider_key(snapshot, model)
            .ok()
            .and_then(|pk| resolve_base_url_for(&pk.value, ApiSurface::Messages).ok())
            .and_then(|base| reqwest::Url::parse(&base).ok())
            .is_some_and(|url| url.host_str() == Some("api.anthropic.com"))
}

/// The history of a Messages body forwarded natively to this target, with
/// the reasoning-state envelopes it carries restored or removed
/// ([`aisix_provider_anthropic::replay_envelopes`]).
pub(crate) fn replay_native_envelopes<'a>(
    state: &crate::state::ProxyState,
    snapshot: &AisixSnapshot,
    model: &Model,
    platform: bool,
    body: &'a serde_json::Value,
) -> std::borrow::Cow<'a, serde_json::Value> {
    let key = crate::job_ids::envelope_key(state, snapshot);
    let provider_key = model.provider_key_id.as_deref().unwrap_or_default();
    let target = if messages_reach_claude(snapshot, model, platform) {
        aisix_provider_anthropic::EnvelopeTarget::Claude
    } else {
        aisix_provider_anthropic::EnvelopeTarget::Other { provider_key }
    };
    aisix_provider_anthropic::replay_envelopes(body, key.as_ref(), target)
}

/// Whether this Model's upstream serves `surface` natively — i.e. whether
/// the caller's body may be forwarded verbatim instead of being translated
/// through a provider bridge.
///
/// The two surfaces answer differently, because the evidence for them
/// differs. `/v1/messages` is served by any key that speaks the Anthropic
/// wire by declaration — the `anthropic` vendor id, or `provider: "byo"` +
/// `adapter: anthropic`, which is the documented way to front a
/// self-hosted or proxied Anthropic endpoint — and additionally by any key
/// that names the route in [`ProviderKey::apis`], which is how one
/// credential reaches a vendor's OpenAI path and its Anthropic path both.
///
/// `/v1/responses` has no such declaration to lean on: the Responses API
/// is a strict superset of chat completions rather than a rename, so
/// `adapter: openai` says nothing about whether the route exists. Absent
/// an `apis` map the gateway falls back to the vendor id — only OpenAI
/// itself is assumed to serve it — and once the map exists it is the
/// answer, so an operator whose OpenAI-compatible endpoint has no
/// `/v1/responses` gets the request translated rather than 404'd upstream.
/// An `azure-openai` key always serves it, on Azure's v1 Responses API.
pub(crate) fn serves_natively(
    snapshot: &AisixSnapshot,
    model: &Model,
    surface: ApiSurface,
) -> bool {
    let pk = referenced_provider_key(snapshot, model).ok();
    serves_natively_with(model, pk.as_ref().map(|e| &e.value), surface)
}

/// [`serves_natively`] over an already-resolved key, with no attribution
/// side effect — for readers that run after dispatch, such as the span
/// encoder's upstream lookup.
pub(crate) fn serves_natively_with(
    model: &Model,
    pk: Option<&ProviderKey>,
    surface: ApiSurface,
) -> bool {
    // A platform adapter reaches every other surface translated — its own
    // routes are Bedrock's `/model/{id}/converse`, Vertex's
    // `:generateContent` and Azure's deployment-scoped paths, none of
    // which these entries can name — and its credential is a JSON tuple
    // the verbatim paths would send as a bearer token to a URL that does
    // not exist. The one native surface a platform serves is Azure's v1
    // Responses API, which the `/v1/responses` passthrough addresses with
    // the Azure route and credential itself.
    //
    // This gates the whole answer rather than just the declaration.
    // cp-api pairs an adapter with a vendor id from its own catalog, but
    // a hand-written resources file can put `model.provider: "openai"`
    // in front of an `adapter: azure-openai` key, and the vendor-id
    // fallback below would then send that credential down the verbatim
    // path with no declaration in sight.
    // Exhaustive on purpose: a new `Adapter` variant must be a compile
    // error here rather than silently inheriting the verbatim path,
    // which is how a platform credential would end up on a route that
    // does not exist.
    let platform = pk.is_some_and(|p| match p.adapter {
        Some(aisix_core::Adapter::Bedrock)
        | Some(aisix_core::Adapter::Vertex)
        | Some(aisix_core::Adapter::AzureOpenai) => true,
        Some(aisix_core::Adapter::Openai) | Some(aisix_core::Adapter::Anthropic) | None => false,
    });
    if platform {
        return surface == ApiSurface::Responses
            && pk.is_some_and(|p| p.adapter == Some(aisix_core::Adapter::AzureOpenai));
    }
    let declared = pk.and_then(|p| p.apis.as_ref());
    match surface {
        ApiSurface::Gemini => declared.is_some_and(|apis| apis.gemini.is_some()),
        ApiSurface::Messages => {
            model.provider.as_deref() == Some("anthropic")
                || pk.is_some_and(|p| p.adapter == Some(aisix_core::Adapter::Anthropic))
                || declared.is_some_and(|apis| apis.messages.is_some())
        }
        ApiSurface::Responses => match declared {
            Some(apis) => apis.responses.is_some(),
            None => model.provider.as_deref() == Some("openai"),
        },
    }
}

/// Whether one `/v1/responses` attempt on `model` takes its key's native
/// Responses surface, given whether the request declares tools in
/// `additional_tools` input items (Codex's lite mode).
///
/// Such a request is bridged on every key whose `provider` is not
/// `openai`, `azure` or `byo` (or unset), even when the key declares
/// `apis.responses`: only OpenAI's own API reads that item type, and
/// other native Responses upstreams silently ignore it, so the model
/// would see no tools at all — the bridge reads them. Decided per
/// attempt, from the key of the target actually dispatched.
pub(crate) fn responses_served_natively(
    snapshot: &AisixSnapshot,
    model: &Model,
    declares_additional_tools: bool,
) -> bool {
    let pk = referenced_provider_key(snapshot, model).ok();
    responses_served_natively_with(
        model,
        pk.as_ref().map(|e| &e.value),
        declares_additional_tools,
    )
}

/// [`responses_served_natively`] over an already-resolved key, with no
/// attribution side effect.
pub(crate) fn responses_served_natively_with(
    model: &Model,
    pk: Option<&ProviderKey>,
    declares_additional_tools: bool,
) -> bool {
    let reads_additional_tools = matches!(
        pk.map(|p| p.provider.as_str()).unwrap_or_default(),
        "" | "openai" | "azure" | "byo"
    );
    serves_natively_with(model, pk, ApiSurface::Responses)
        && (reads_additional_tools || !declares_additional_tools)
}

/// Whether a direct-upstream route (audio, image edits) dispatches this key
/// on the Azure OpenAI routes rather than the OpenAI ones.
pub(crate) fn is_azure_key(provider_key: &ProviderKey) -> bool {
    provider_key.adapter == Some(aisix_core::Adapter::AzureOpenai)
}

/// [`is_azure_key`] for the key `model` references, read without
/// [`resolve_provider_key`]'s target attribution — for a gate that may
/// still refuse the target.
pub(crate) fn references_azure_key(snapshot: &AisixSnapshot, model: &Model) -> bool {
    model
        .provider_key_id
        .as_deref()
        .and_then(|id| snapshot.provider_keys.get_by_id(id))
        .is_some_and(|entry| is_azure_key(&entry.value))
}

/// Whether `model` is sent OpenAI's images API: OpenAI's own, Azure OpenAI's,
/// or that of a key speaking OpenAI's protocol, as chat reads it. Anthropic
/// has no images API whatever key its model names.
pub(crate) fn speaks_openai_images(snapshot: &AisixSnapshot, model: &Model) -> bool {
    let vendor = model.provider.as_deref();
    vendor == Some("openai")
        || references_azure_key(snapshot, model)
        || (vendor != Some("anthropic")
            && model
                .provider_key_id
                .as_deref()
                .and_then(|id| snapshot.provider_keys.get_by_id(id))
                .is_some_and(|key| {
                    aisix_gateway::hub::upstream_protocol(&key.value)
                        == aisix_core::Adapter::Openai.wire_protocol()
                }))
}

/// The adapter a relay of OpenAI's own API reads off `key`: the one it names,
/// or OpenAI's for an `openai` key naming none, which every bridge serves.
pub(crate) fn openai_relay_adapter(key: &ProviderKey) -> Option<aisix_core::Adapter> {
    key.adapter.or_else(|| {
        key.provider
            .eq_ignore_ascii_case("openai")
            .then_some(aisix_core::Adapter::Openai)
    })
}

/// Refuse a Bedrock or Vertex AI key on a route that relays OpenAI's API
/// itself: the key's secret is a JSON credential for signing or minting, not
/// a bearer token.
pub(crate) fn refuse_cloud_platform_key(
    key: &ProviderKey,
    model: &Model,
    endpoint: &str,
) -> Result<(), ProxyError> {
    match key.adapter {
        Some(aisix_core::Adapter::Bedrock) | Some(aisix_core::Adapter::Vertex) => {
            Err(ProxyError::InvalidRequest(format!(
                "model {:?} is on Amazon Bedrock or Vertex AI, which do not serve {endpoint}",
                model.display_name
            )))
        }
        _ => Ok(()),
    }
}

/// The URL and auth header a direct-upstream route sends `operation` to on
/// an Azure key: the shared Azure builder's URL, and the key's secret as
/// `api-key` (or a minted Entra ID token as a bearer), never as a bearer
/// API key. A minted token is waited for no longer than `deadline`; the last
/// element is how long that took, for the caller to take off the deadline of
/// the request itself. The error is the bridge's, for the caller to count
/// against the target's cooldown as the bridge paths do.
pub(crate) async fn azure_upstream(
    pk_entry: &ResourceEntry<ProviderKey>,
    deployment: &str,
    operation: aisix_provider_azure_openai::AzureOperation,
    deadline: Option<std::time::Duration>,
) -> Result<
    (
        aisix_gateway::url_cache::EndpointUrl,
        (axum::http::HeaderName, axum::http::HeaderValue),
        std::time::Duration,
    ),
    BridgeError,
> {
    let url = aisix_provider_azure_openai::endpoint_url(
        &pk_entry.id,
        &pk_entry.value,
        deployment,
        operation,
    )?;
    let started = std::time::Instant::now();
    let credential =
        aisix_provider_azure_openai::resolve_credential(&pk_entry.value.api_key, deadline).await?;
    let auth = aisix_provider_azure_openai::auth_header(&credential)?;
    Ok((url, auth, started.elapsed()))
}

/// The error of a non-2xx answer on a direct-upstream route, parsed by the
/// wire the key speaks.
pub(crate) async fn held_route_http_error(azure: bool, resp: reqwest::Response) -> BridgeError {
    if azure {
        aisix_provider_azure_openai::held_route_http_error(resp).await
    } else {
        aisix_provider_openai::held_route_http_error(resp).await
    }
}

/// Required upstream model id (`model_name`) for a non-routing Model.
pub(crate) fn require_upstream_model(model: &Model) -> Result<&str, ProxyError> {
    model.model_name.as_deref().ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} has no model_name (routing models can't be dispatched directly)",
            model.display_name
        ))
    })
}

/// Endpoint suffixes the proxy-side handlers append themselves. If an
/// operator accidentally pasted the full upstream URL into `api_base`,
/// strip the suffix here so the later URL build does not double-append.
///
/// Only the **bare** endpoint is stripped, never a `/v1/` prefixed form:
/// the version segment belongs to the base and must survive, or a
/// pasted `https://proxy.corp/shim/v1/responses` would collapse to
/// `https://proxy.corp/shim` and rebuild as `…/shim/responses`.
/// Stripping just `/responses` leaves `…/shim/v1`, which
/// [`build_openai_url`] then preserves verbatim.
const API_BASE_ENDPOINT_SUFFIXES: &[&str] = &[
    "/audio/transcriptions",
    "/audio/translations",
    "/audio/speech",
    "/chat/completions",
    "/images/generations",
    "/completions",
    "/embeddings",
    "/responses/input_tokens",
    "/responses",
    // Longest first: `/messages` would otherwise never match a pasted
    // count_tokens URL, and stripping it from the middle is not what a
    // suffix scan does.
    "/messages/count_tokens",
    "/messages",
    "/rerank",
];

/// Strip a known endpoint suffix from `base` and its trailing slash.
/// Idempotent. Mirrors the suffix-stripping the bridge crates do on
/// their own `resolve_base`, so handlers that bypass the bridge (audio,
/// responses, messages) get the same tolerance.
fn strip_endpoint_suffix(base: &str) -> &str {
    let trimmed = base.trim_end_matches('/');
    for suffix in API_BASE_ENDPOINT_SUFFIXES {
        if let Some(rest) = trimmed.strip_suffix(suffix) {
            return rest.trim_end_matches('/');
        }
    }
    trimmed
}

/// Preserve a reverse proxy's path prefix when switching a DashScope base to a native API.
pub(crate) fn dashscope_native_root(base: &str) -> &str {
    let base = base.trim_end_matches('/');
    ["/compatible-mode/v1", "/api/v1", "/v1"]
        .iter()
        .find_map(|suffix| base.strip_suffix(suffix))
        .unwrap_or(base)
        .trim_end_matches('/')
}

/// The upstream base URL: `provider_key.api_base` override if set,
/// otherwise the one built-in vendor default. Tolerates an operator
/// pasting the full upstream URL into `api_base` by stripping any
/// trailing endpoint suffix — see [`API_BASE_ENDPOINT_SUFFIXES`].
///
/// The OpenAI default base is the single default-base exception
/// (#1017, #1019): a key with no `api_base` resolves to
/// [`aisix_provider_openai::OPENAI_DEFAULT_BASE`] exactly when
/// [`falls_back_to_openai_default`] says so, which is the same set of
/// keys the OpenAI bridge sends there on chat — so every route treats a
/// key the way chat does. Every other key keeps requiring `api_base`:
/// this resolver also serves the Anthropic-wire routes (messages /
/// count_tokens) and must never send another vendor's credential to
/// api.openai.com, and the DP does not enumerate per-vendor default
/// URLs; the Anthropic default for the Anthropic-wire routes is applied
/// one level up, in [`resolve_base_url_for`]. A key misdeclared as
/// `provider: "openai"` on an
/// anthropic-adapter path dispatches to api.openai.com and gets the
/// upstream's 401 instead of a gateway 400 — by declaration that secret
/// is an OpenAI credential, so nothing crosses vendors.
///
/// Callers that cache the built URL take their fingerprint from
/// [`pk_url_fingerprint`], which carries every input this resolver
/// reads — never hand-build a partial fingerprint.
pub(crate) fn resolve_base_url(provider_key: &ProviderKey) -> Result<String, ProxyError> {
    match provider_key.api_base.as_deref() {
        Some(b) if !b.trim().is_empty() => Ok(strip_endpoint_suffix(b.trim()).to_string()),
        _ if falls_back_to_openai_default(provider_key) => {
            Ok(aisix_provider_openai::OPENAI_DEFAULT_BASE.to_string())
        }
        _ => {
            // Remediation detail (control-plane field names, provider
            // topology) goes to logs only — the customer-visible body
            // stays free of internal taxonomy, matching the family
            // bridge's posture.
            tracing::error!(
                pk_display_name = %provider_key.display_name,
                pk_vendor = %provider_key.provider,
                "provider_key has no api_base. Operator action: populate \
                 `api_base` on the ProviderKey resource (managed \
                 deployments: via the control plane's provider settings; \
                 standalone: directly on the resource). Only the openai \
                 vendor has a built-in default base."
            );
            Err(missing_api_base(provider_key))
        }
    }
}

/// The refusal of a key without the `api_base` its endpoint needs: the
/// target's own configuration, so a group moves past it.
pub(crate) fn missing_api_base(provider_key: &ProviderKey) -> ProxyError {
    let message = format!(
        "provider_key {:?} has no api_base configured",
        provider_key.display_name
    );
    ProxyError::Bridge(BridgeError::InvalidUpstreamEndpoint {
        diagnostic: message.clone(),
        message,
    })
}

/// The base URL a request on `surface` (or on the key's default route, for
/// `None`) is sent to, resolved like [`resolve_base_url_for`] /
/// [`resolve_base_url`] — including the built-in OpenAI and Anthropic
/// defaults — but without logging: a key that has no base is a
/// configuration error the dispatch path already reported. `None` there.
pub(crate) fn configured_base_url(
    provider_key: &ProviderKey,
    surface: Option<ApiSurface>,
) -> Option<String> {
    if surface == Some(ApiSurface::Gemini) {
        return Some(gemini_base(provider_key).to_owned());
    }
    if let Some(base) = surface.and_then(|s| surface_base(provider_key, s)) {
        return Some(strip_endpoint_suffix(base.trim()).to_string());
    }
    match provider_key.api_base.as_deref() {
        Some(b) if !b.trim().is_empty() => Some(strip_endpoint_suffix(b.trim()).to_string()),
        _ if surface != Some(ApiSurface::Messages)
            && falls_back_to_openai_default(provider_key) =>
        {
            Some(aisix_provider_openai::OPENAI_DEFAULT_BASE.to_string())
        }
        _ if falls_back_to_anthropic_default(provider_key) => {
            Some(aisix_provider_anthropic::ANTHROPIC_DEFAULT_BASE.to_string())
        }
        _ => None,
    }
}

/// Whether a key with no `api_base` resolves to the built-in OpenAI base:
/// the `openai` vendor, or the legacy empty-vendor row on the `openai`
/// adapter.
///
/// This is the OpenAI bridge's own fallback (`resolve_base` in
/// `aisix-provider-openai`) restricted to the keys two-tier dispatch
/// actually hands that bridge. The bridge falls back for an empty or
/// `openai` vendor; a `provider: "openai"` key reaches it as the
/// specialized bridge, and an empty-vendor key only through its
/// `adapter: openai` family registration. The adapter check is what the
/// bridge gets for free from dispatch and this resolver has to state:
/// without it, an empty-vendor `adapter: anthropic` row reaching the
/// messages passthrough would send its credential to api.openai.com.
/// Change the two together.
fn falls_back_to_openai_default(provider_key: &ProviderKey) -> bool {
    let vendor = provider_key.provider.trim();
    vendor.eq_ignore_ascii_case("openai")
        || (vendor.is_empty() && provider_key.adapter == Some(aisix_core::Adapter::Openai))
}

/// True when `base` carries a path component beyond the host — i.e. the
/// operator (or the CP catalog) pinned an explicit upstream root such as
/// `…/v2`, `…/api/paas/v4` or `…/v1beta/openai`, rather than leaving the
/// bare host. Callers pass a slash-trimmed base.
fn base_has_path(base: &str) -> bool {
    base.split_once("://")
        .map_or(base, |(_, rest)| rest)
        .contains('/')
}

/// Join an OpenAI-family upstream base with a version-independent
/// endpoint path (`/responses`, `/rerank`, `/audio/speech`, `/files`, …).
///
/// In this family `api_base` **is** the versioned root, so whatever path
/// the operator or the CP catalog configured is preserved verbatim and
/// the endpoint is appended to it. Only a bare host — no path at all —
/// gets the canonical `/v1` synthesized, because several vendor defaults
/// ship that form (`https://api.deepseek.com`, `https://api.cohere.com`,
/// `https://api.dev.runwayml.com`).
///
/// Preserving the path is what makes non-`/v1` roots reachable: Baidu
/// Qianfan serves `…/v2/responses`, Zhipu `…/api/paas/v4/…`, Volcengine
/// Ark `…/api/v3/…`, Gemini `…/v1beta/openai/…`. Synthesizing `/v1`
/// there built `…/v2/v1/responses`, which every one of those upstreams
/// 404s. It also matches how `OpenAiBridge` has always built
/// `/chat/completions`, so both halves of the gateway now agree on what
/// `api_base` means — before this, chat worked while responses, rerank,
/// audio, realtime and the batch/files routes 404'd on the same key.
///
/// `path` MUST start with `/` and MUST be the version-independent route
/// (`/responses`, not `/v1/responses`).
pub(crate) fn build_openai_url(base: &str, path: &str) -> String {
    // assert!, not debug_assert! — the cost of a single bounds check
    // per upstream dispatch is negligible compared to the network
    // round-trip, and a release-mode caller passing a malformed path
    // would silently produce a wrong URL (e.g. `…/v1responses`).
    assert!(
        path.starts_with('/'),
        "build_openai_url path must start with /, got {path:?}",
    );
    let trimmed = base.trim_end_matches('/');
    if base_has_path(trimmed) {
        format!("{trimmed}{path}")
    } else {
        format!("{trimmed}/v1{path}")
    }
}

/// The guardrail view of a multipart form: a user message per `prompt` field.
pub(crate) fn prompt_fields_to_chat(
    model: &str,
    fields: &[(String, Option<String>, Option<String>, bytes::Bytes)],
) -> aisix_gateway::ChatFormat {
    let messages = fields
        .iter()
        .filter(|(name, ..)| name == "prompt")
        .filter_map(|(.., data)| std::str::from_utf8(data).ok())
        .filter(|s| !s.is_empty())
        .map(aisix_gateway::ChatMessage::user)
        .collect();
    aisix_gateway::ChatFormat::new(model, messages)
}

/// Rewrite every multipart `prompt` field through the chain's mask rules.
pub(crate) fn mask_prompt_fields(
    chain: &dyn aisix_guardrails::Guardrail,
    fields: &mut [(String, Option<String>, Option<String>, bytes::Bytes)],
) -> crate::redact::RedactionCounts {
    let mut redactions = crate::redact::RedactionCounts::new();
    if !chain.redacts_input() {
        return redactions;
    }
    for (.., data) in fields
        .iter_mut()
        .filter(|(name, .., data)| name == "prompt" && !data.is_empty())
    {
        if let Ok(text) = std::str::from_utf8(data) {
            if let Some(r) = chain.redact_input_text(text) {
                *data = bytes::Bytes::from(r.text.into_bytes());
                crate::redact::merge_counts(&mut redactions, r.counts);
            }
        }
    }
    redactions
}

/// Reject a multipart `prompt` field that is not valid UTF-8 (#1016).
///
/// The guardrail scan and mask passes read `prompt` through
/// `std::str::from_utf8` and SKIP a field that fails to decode, while
/// the rebuilt form forwards the original bytes verbatim — so a caller
/// could smuggle text past a keyword/DLP input guardrail by prefixing
/// one invalid byte or using a non-UTF-8 encoding. Fail closed instead:
/// the upstream contracts type `prompt` as text, so a compliant caller
/// loses nothing, and the JSON endpoints already behave this way (serde
/// rejects invalid UTF-8 bodies with 400). Deliberately UNCONDITIONAL —
/// not gated on a guardrail chain being configured — so a request's
/// validity does not flip when a guardrail is attached later, matching
/// the boundary-validation posture content-inspection systems use
/// (validate encoding first, match second).
///
/// Called by every multipart surface that scans `prompt` (audio
/// transcriptions/translations, image edits) after model resolution —
/// unknown models keep answering 404 — and before the guardrail pass.
pub(crate) fn require_utf8_prompt_fields(
    fields: &[(String, Option<String>, Option<String>, bytes::Bytes)],
) -> Result<(), ProxyError> {
    for (name, _, _, data) in fields {
        if name == "prompt" && std::str::from_utf8(data).is_err() {
            return Err(ProxyError::InvalidRequest(
                "`prompt` field is not valid UTF-8".into(),
            ));
        }
    }
    Ok(())
}

/// The cache-fingerprint elements for a URL derived from
/// [`resolve_base_url`]: every raw input the resolved URL depends on —
/// `api_base`, the vendor AND the adapter (the default-base fallback
/// reads both, #1017 / #1019). One constructor for all call sites, so a
/// future input added here reaches every cached URL at once instead of
/// relying on each site's comment discipline.
pub(crate) fn pk_url_fingerprint(provider_key: &ProviderKey) -> [&str; 3] {
    [
        provider_key.api_base.as_deref().unwrap_or(""),
        provider_key.provider.as_str(),
        provider_key
            .adapter
            .map_or("", aisix_core::Adapter::wire_protocol),
    ]
}

/// The base URL for one API surface: the `apis` entry's own `base` when
/// the Provider Key declares one, else [`resolve_base_url`] — except
/// that on `Messages` a key [`falls_back_to_anthropic_default`] names,
/// with no `api_base`, gets the Anthropic default base: this is the
/// Anthropic wire, so the wire-agnostic resolver's OpenAI default does
/// not apply to it.
///
/// This is what lets a single upstream account serve two protocols from
/// two paths — `…/v1` for the OpenAI wire and `…/anthropic` for the
/// Anthropic one — under one credential. Surfaces the `apis` map does not
/// cover keep resolving through `api_base` alone.
pub(crate) fn resolve_base_url_for(
    provider_key: &ProviderKey,
    surface: ApiSurface,
) -> Result<String, ProxyError> {
    if surface == ApiSurface::Gemini {
        return Ok(gemini_base(provider_key).to_owned());
    }
    match surface_base(provider_key, surface) {
        Some(base) => Ok(strip_endpoint_suffix(base.trim()).to_string()),
        None if surface == ApiSurface::Messages
            && provider_key
                .api_base
                .as_deref()
                .is_none_or(|b| b.trim().is_empty())
            && falls_back_to_anthropic_default(provider_key) =>
        {
            Ok(aisix_provider_anthropic::ANTHROPIC_DEFAULT_BASE.to_string())
        }
        None => resolve_base_url(provider_key),
    }
}

/// The native Gemini API root next to `base`, which may name Google's
/// OpenAI-compatible API (`…/v1beta/openai`) or one of its endpoints.
pub(crate) fn gemini_api_root(base: &str) -> &str {
    let base = strip_endpoint_suffix(base);
    match base.strip_suffix("/openai") {
        Some(root)
            if ["/v1beta", "/v1alpha", "/v1"]
                .iter()
                .any(|version| root.ends_with(version)) =>
        {
            root
        }
        _ => base,
    }
}

fn gemini_base(key: &ProviderKey) -> &str {
    surface_base(key, ApiSurface::Gemini)
        .or_else(|| {
            key.api_base
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(gemini_api_root)
        })
        .unwrap_or("https://generativelanguage.googleapis.com/v1beta")
}

/// Whether a key with no `api_base` reaches the built-in Anthropic base
/// on the Anthropic-wire routes: the `anthropic` vendor, or the legacy
/// empty-vendor row on the `anthropic` adapter.
///
/// The Anthropic counterpart of [`falls_back_to_openai_default`], and
/// for the same reason: it is `AnthropicBridge`'s own fallback
/// (`resolve_base` in `aisix-provider-anthropic`, which falls back for
/// an empty or `anthropic` vendor) restricted to the keys two-tier
/// dispatch hands that bridge — the `anthropic` vendor through its
/// specialized registration, an empty vendor only through the
/// `adapter: anthropic` family one. Change the two together.
fn falls_back_to_anthropic_default(provider_key: &ProviderKey) -> bool {
    let vendor = provider_key.provider.trim();
    vendor.eq_ignore_ascii_case("anthropic")
        || (vendor.is_empty() && provider_key.adapter == Some(aisix_core::Adapter::Anthropic))
}

/// The raw per-surface `base` override, if this key declares a non-empty
/// one. Shared by [`resolve_base_url_for`] and the cache fingerprint so
/// the two can never read different inputs.
pub(crate) fn surface_base(provider_key: &ProviderKey, surface: ApiSurface) -> Option<&str> {
    provider_key
        .apis
        .as_ref()
        .and_then(|apis| apis.get(surface))
        .and_then(|entry| entry.base.as_deref())
        .map(str::trim)
        .filter(|base| !base.is_empty())
}

/// [`pk_url_fingerprint`] plus the per-surface override, for the callers
/// that build their URL through [`resolve_base_url_for`]. Editing an
/// `apis` entry has to invalidate the cached URL just like editing
/// `api_base` does.
pub(crate) fn pk_surface_url_fingerprint(
    provider_key: &ProviderKey,
    surface: ApiSurface,
) -> [&str; 4] {
    let [api_base, vendor, adapter] = pk_url_fingerprint(provider_key);
    [
        surface_base(provider_key, surface).unwrap_or(""),
        api_base,
        vendor,
        adapter,
    ]
}

/// Join an Anthropic upstream base with a version-independent endpoint
/// path (`/messages`, `/messages/count_tokens`).
///
/// Anthropic's convention is the mirror image of the OpenAI family's:
/// the documented `api_base` is the bare host and the `/v1` belongs to
/// the endpoint (`POST {base}/v1/messages`). So `/v1` is synthesized for
/// every base, including one that carries a path — a self-hosted
/// Anthropic-compatible gateway mounted at `…/anthropic` serves
/// `…/anthropic/v1/messages`. A base that already ends in `/v1` is an
/// operator importing the OpenAI habit; collapse it so it can't double.
/// Mirrors `AnthropicBridge::normalize_api_base`.
pub(crate) fn build_anthropic_url(base: &str, path: &str) -> String {
    assert!(
        path.starts_with('/'),
        "build_anthropic_url path must start with /, got {path:?}",
    );
    let trimmed = base.trim_end_matches('/');
    let root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
    format!("{root}/v1{path}")
}

/// The upstream API key — `provider_key.api_key`. Empty string is
/// treated as a config error (ProviderKey rows shouldn't be empty,
/// but a hand-edited kine row could surface one).
pub(crate) fn require_api_key<'a>(
    provider_key: &'a ProviderKey,
    model: &Model,
) -> Result<&'a str, ProxyError> {
    if provider_key.api_key.is_empty() {
        return Err(ProxyError::InvalidRequest(format!(
            "model {:?} provider_key has empty api_key",
            model.display_name
        )));
    }
    Ok(provider_key.api_key.as_str())
}

/// Build the [`BridgeContext`] for one upstream call.
///
/// The single chokepoint for wiring a Bridge dispatch: it carries the
/// snapshot ids (which a `Model` / `ProviderKey` value does not know about
/// itself) and, for a call made on behalf of a caller, that caller's
/// identity and inbound headers. Both feed
/// [`aisix_gateway::BridgeContext::header_ctx`], so a site that skipped
/// either would silently stop rendering `${...}` header templates or
/// forwarding allowlisted client headers, with no compiler signal —
/// hence one constructor rather than a chain every caller must remember.
///
/// `client` is `None` for calls with no client request behind them: the
/// semantic-router's embedding lookup and the background health prober.
/// Those forward no client header and resolve no `${request.api_key.*}`
/// variable, but still resolve the model / provider-key ones.
pub(crate) fn bridge_ctx(
    request_id: &str,
    model_id: &str,
    model: Arc<Model>,
    provider_key_id: &str,
    provider_key: Arc<ProviderKey>,
    client: Option<&crate::client_ip::ClientContext>,
) -> aisix_gateway::BridgeContext {
    let ctx = aisix_gateway::BridgeContext::new(request_id, model, provider_key)
        .with_resource_ids(model_id, provider_key_id);
    match client {
        Some(c) => ctx
            .with_client(c.caller.clone(), Some(c.headers.clone()))
            .with_inbound_body_bytes(c.inbound_body.as_ref().map_or(0, |b| b.bytes())),
        None => ctx,
    }
}

/// Build the outbound-header context for a dispatch path that constructs
/// its upstream request directly instead of going through a `Bridge`
/// (`/v1/messages`, `/v1/responses`, `/v1/messages/count_tokens`, audio,
/// rerank, videos, jobs).
///
/// The Bridge paths get the same thing from
/// [`aisix_gateway::BridgeContext::header_ctx`]; both must resolve the
/// same variables from the same sources, so keep them in step.
pub(crate) fn upstream_header_ctx<'a>(
    pk: &'a ProviderKey,
    pk_id: &'a str,
    model: &'a Model,
    model_id: &'a str,
    client: &'a crate::client_ip::ClientContext,
) -> aisix_gateway::UpstreamHeaderContext<'a> {
    let caller = &client.caller;
    aisix_gateway::UpstreamHeaderContext::from_overrides(pk.request.as_ref())
        .with_vars(aisix_core::HeaderVars {
            request_id: Some(&client.request_id),
            api_key_id: Some(&caller.api_key_id),
            api_key_name: caller.api_key_name.as_deref(),
            api_key_team_id: caller.team_id.as_deref(),
            api_key_user_id: caller.user_id.as_deref(),
            model_id: Some(model_id),
            model_name: Some(&model.display_name),
            provider_key_id: Some(pk_id),
            provider_key_name: Some(&pk.display_name),
        })
        .with_client_headers(&client.headers)
}

/// Whether the upstream's 200 response body is an SSE stream, rather than
/// the single JSON document an upstream that ignored `stream: true` sends.
///
/// `/v1/responses` and `/v1/messages` both pick their relay branch through
/// this, and both used to pick it from the REQUEST's `stream` flag alone —
/// so a JSON body answering a streaming request entered the SSE hold-back:
/// it has no frames, so nothing scanned it, and the seal pass appended a
/// `\n\n` frame terminator to a document that is not SSE before releasing
/// it under the upstream's own content type. Such a body belongs on the
/// non-streaming buffered scan+mask path each of those functions already
/// has beside its streaming branch.
///
/// Only an explicitly-JSON content type is treated as non-SSE. A missing
/// or unrecognised one stays on the streaming path.
///
/// **This deliberately differs from `passthrough_route`'s own `is_sse`,
/// which requires an explicit `text/event-stream`.** They look like the
/// same question and are not, because the populations differ: a passthrough
/// route relays arbitrary REST traffic where most responses are genuinely
/// not SSE, so "unknown means buffer" — the arm that scans — is right
/// there. These typed relays have just asked an LLM provider to stream, so
/// "unknown means stream" is right here, and the cost of being wrong is
/// asymmetric. Guessing "not a stream" turns a working relay whose upstream
/// merely mislabels its content type into a hard `502`, because the
/// buffered arm then parses SSE text as JSON.
///
/// That mislabelling is not hypothetical: eight of this crate's own
/// `/v1/messages` streaming tests produce it by accident. Their mock sets
/// `text/event-stream` and then `set_body_string` overwrites the header
/// with `text/plain` (wiremock `response_template.rs` sets `self.mime`), so
/// they serve a real SSE body under the wrong label — and every one of them
/// fails with a `502` if this predicate demands the correct one.
///
/// The bug this exists for — an upstream ignoring `stream: true` and
/// answering with a JSON document — is caught by the JSON test alone, so
/// the stricter rule would buy nothing for it and cost the above.
///
/// A third sibling, `audio::is_event_stream`, is strict like the
/// passthrough one even though `/v1/audio/transcriptions` is a typed relay
/// that also just asked to stream. That is consistent, not an oversight:
/// its non-stream arm relays opaque bytes rather than parsing them as
/// JSON, so guessing wrong there costs nothing. The asymmetry here comes
/// from the `.json()` on the other side of the branch, not from the
/// question being asked.
pub(crate) fn upstream_body_is_sse(headers: &axum::http::HeaderMap) -> bool {
    let essence = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    !(essence == "application/json" || essence.ends_with("+json"))
}

/// Buffer a JSON response body under an optional deadline.
///
/// The relays attach reqwest's request-level timeout only when the REQUEST
/// did not ask to stream, because that timeout bounds the body read too and
/// would cut a real stream off mid-response. So when a `stream: true`
/// request is answered with a JSON document — the case
/// [`upstream_body_is_sse`] exists to detect — the buffered read it now
/// takes has no deadline from that source, and the per-chunk read timeout
/// that used to bound it lives only on the SSE branch. Pass the streaming
/// budget here for that case; `None` where the request-level timeout is
/// already in force.
pub(crate) fn json_body_within(
    resp: reqwest::Response,
    deadline: Option<std::time::Duration>,
    started: Instant,
) -> impl std::future::Future<Output = Result<serde_json::Value, BridgeError>> {
    use futures::future::{Either, FutureExt};
    let read = aisix_gateway::upstream_json(resp, started);
    match deadline {
        Some(d) => Either::Left(tokio::time::timeout(d, read).map(move |read| {
            read.map_err(|_| BridgeError::Timeout {
                elapsed_ms: d.as_millis() as u64,
                cause: "upstream answered a streaming request with a JSON body that stalled"
                    .to_string(),
            })?
        })),
        None => Either::Right(read),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::resource::ResourceEntry;

    /// AISIX-Cloud#1093: `reqwest::Error::is_timeout()` is satisfied by an
    /// expired request budget, an expired `connect_timeout`, and the
    /// kernel's `ETIMEDOUT`. The mapped error must carry the cause chain so
    /// those are distinguishable — otherwise every one of them renders as
    /// the same "timed out after Nms" sentence.
    #[tokio::test]
    async fn timeout_mapping_carries_the_transport_cause() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(std::time::Duration::from_secs(5)))
            .mount(&server)
            .await;

        let started = Instant::now();
        let err = reqwest::Client::new()
            .post(server.uri())
            .timeout(std::time::Duration::from_millis(50))
            .send()
            .await
            .expect_err("the 50ms budget must expire against a 5s upstream");
        assert!(err.is_timeout(), "precondition: reqwest reports a timeout");

        let mapped = reqwest_error_to_bridge(&err, started);
        match &mapped {
            BridgeError::Timeout { cause, .. } => {
                assert!(!cause.is_empty(), "timeout must carry its cause chain");
            }
            other => panic!("expected Timeout, got {other:?}"),
        }
        // The rendered message keeps the elapsed budget AND names the cause.
        let rendered = mapped.to_string();
        assert!(
            rendered.contains("upstream request timed out"),
            "{rendered}"
        );
        assert!(
            rendered.len() > "upstream request timed out after 50ms".len(),
            "cause must widen the message: {rendered}"
        );
    }

    /// A non-timeout transport failure still maps to `Transport`, so the
    /// two stay distinguishable by variant as well as by message.
    #[tokio::test]
    async fn non_timeout_transport_error_stays_transport() {
        let err = reqwest::Client::new()
            .post("http://127.0.0.1:1/")
            .send()
            .await
            .expect_err("nothing listens on port 1");
        assert!(!err.is_timeout());

        match reqwest_error_to_bridge(&err, Instant::now()) {
            BridgeError::Transport(msg)
            | BridgeError::TransportWithDiagnostic {
                diagnostic: msg, ..
            } => {
                assert!(msg.to_lowercase().contains("refused"), "{msg}");
            }
            other => panic!("expected Transport, got {other:?}"),
        }
    }

    fn snapshot_with(provider_key_id: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"openai-prod","api_key":"sk-x","api_base":"https://proxy.example.com/v1","provider":"openai","adapter":"openai"}"#,
        )
        .unwrap();
        snap.provider_keys
            .insert(ResourceEntry::new(provider_key_id, pk, 1));
        snap
    }

    fn direct_model(provider_key_id: &str) -> Model {
        let cfg = format!(
            r#"{{
                "display_name": "my-gpt4",
                "provider": "openai",
                "model_name": "gpt-4o",
                "provider_key_id": "{provider_key_id}"
            }}"#
        );
        serde_json::from_str(&cfg).unwrap()
    }

    /// Build a snapshot holding one Provider Key from raw JSON, so a test
    /// can express the exact stored document (including an `apis` map) the
    /// resolver will see.
    fn snapshot_with_pk_json(provider_key_id: &str, json: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        let pk: ProviderKey = serde_json::from_str(json).unwrap();
        snap.provider_keys
            .insert(ResourceEntry::new(provider_key_id, pk, 1));
        snap
    }

    fn model_on(provider: &str, provider_key_id: &str) -> Model {
        serde_json::from_str(&format!(
            r#"{{"display_name":"m","provider":"{provider}","model_name":"x","provider_key_id":"{provider_key_id}"}}"#
        ))
        .unwrap()
    }

    /// No `apis` map — every surface resolves exactly as it did before the
    /// field existed. This is the guard that stored configuration keeps its
    /// behavior: the vendor id decides `/v1/responses`, the vendor id or
    /// the anthropic adapter decides `/v1/messages`.
    #[test]
    fn without_apis_the_vendor_inference_is_unchanged() {
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"o","api_key":"k","api_base":"https://up/v1","provider":"openai","adapter":"openai"}"#,
        );
        let m = model_on("openai", "pk-1");
        assert!(serves_natively(&snap, &m, ApiSurface::Responses));
        assert!(!serves_natively(&snap, &m, ApiSurface::Messages));

        let snap = snapshot_with_pk_json(
            "pk-2",
            r#"{"display_name":"a","api_key":"k","api_base":"https://up","provider":"byo","adapter":"anthropic"}"#,
        );
        let m = model_on("byo", "pk-2");
        assert!(serves_natively(&snap, &m, ApiSurface::Messages));
        assert!(!serves_natively(&snap, &m, ApiSurface::Responses));
    }

    /// A request declaring tools in `additional_tools` input items keeps a
    /// declared native Responses surface only on `openai`, `azure`, `byo`
    /// and unset providers; every other vendor is bridged. Without such
    /// items every key keeps its native surface.
    #[test]
    fn additional_tools_bridge_every_provider_but_openai_azure_and_byo() {
        for (provider, native_with_tools) in [
            ("openai", true),
            ("azure", true),
            ("byo", true),
            ("", true),
            ("deepseek", false),
            ("openrouter", false),
            ("my-vllm", false),
        ] {
            let snap = snapshot_with_pk_json(
                "pk-1",
                &format!(
                    r#"{{"display_name":"k","api_key":"k","api_base":"https://up/v1","provider":"{provider}","adapter":"openai","apis":{{"responses":{{}}}}}}"#
                ),
            );
            let m = model_on(provider, "pk-1");
            assert!(responses_served_natively(&snap, &m, false), "{provider:?}");
            assert_eq!(
                responses_served_natively(&snap, &m, true),
                native_with_tools,
                "{provider:?}"
            );
        }
    }

    /// AISIX-Cloud#1388: an OpenAI-compatible endpoint reached through the
    /// `openai` catalog vendor + a custom `api_base` has no `/v1/responses`
    /// route. Declaring `apis` without it makes the gateway translate
    /// instead of forwarding a request the upstream 404s.
    #[test]
    fn apis_without_responses_stops_the_verbatim_passthrough() {
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"o","api_key":"k","api_base":"https://vllm.internal/v1","provider":"openai","adapter":"openai","apis":{}}"#,
        );
        let m = model_on("openai", "pk-1");
        assert!(
            !serves_natively(&snap, &m, ApiSurface::Responses),
            "an apis map that omits responses is the operator saying the route is absent",
        );
    }

    /// The same key declaring the route keeps the verbatim passthrough —
    /// an OpenAI-compatible endpoint that does implement `/v1/responses`
    /// must not be downgraded just because it declared its surfaces.
    #[test]
    fn apis_listing_responses_keeps_the_verbatim_passthrough() {
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"o","api_key":"k","api_base":"https://vllm.internal/v1","provider":"byo","adapter":"openai","apis":{"responses":{}}}"#,
        );
        let m = model_on("byo", "pk-1");
        assert!(serves_natively(&snap, &m, ApiSurface::Responses));
    }

    /// The DeepSeek/Zhipu shape: one credential, an OpenAI-compatible path
    /// and an Anthropic-compatible one. Declaring `messages` adds the
    /// native Anthropic route to a key whose adapter is `openai`, so
    /// `/v1/messages` stops being translated (which is what drops
    /// `cache_control` and thinking blocks).
    #[test]
    fn apis_adds_a_native_anthropic_route_to_an_openai_key() {
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"ds","api_key":"k","api_base":"https://api.deepseek.com/v1","provider":"deepseek","adapter":"openai",
                "apis":{"messages":{"base":"https://api.deepseek.com/anthropic"}}}"#,
        );
        let m = model_on("deepseek", "pk-1");
        assert!(serves_natively(&snap, &m, ApiSurface::Messages));
        // …and it does not accidentally imply the Responses route.
        assert!(!serves_natively(&snap, &m, ApiSurface::Responses));
    }

    /// An anthropic-adapter key keeps serving `/v1/messages` at `api_base`
    /// whatever else `apis` lists — that is what the adapter declares, and
    /// an unrelated entry must not turn it off.
    #[test]
    fn an_anthropic_adapter_keeps_its_own_surface_when_apis_lists_others() {
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"a","api_key":"k","api_base":"https://up","provider":"byo","adapter":"anthropic","apis":{"responses":{}}}"#,
        );
        let m = model_on("byo", "pk-1");
        assert!(serves_natively(&snap, &m, ApiSurface::Messages));
    }

    /// The first-party gate is narrower than the protocol gate, and every
    /// upstream that only *speaks* Anthropic falls on the other side of it.
    #[test]
    fn only_the_catalog_anthropic_vendor_is_first_party() {
        // The catalog vendor, even pointed at a proxied endpoint.
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"a","api_key":"k","api_base":"https://anthropic.corp-proxy/","provider":"anthropic","adapter":"anthropic"}"#,
        );
        let m = model_on("anthropic", "pk-1");
        assert!(is_first_party_anthropic(&snap, &m));

        // byo + anthropic adapter: speaks the protocol, is not Anthropic.
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"a","api_key":"k","api_base":"https://up","provider":"byo","adapter":"anthropic"}"#,
        );
        let m = model_on("byo", "pk-1");
        assert!(speaks_anthropic(&snap, &m));
        assert!(!is_first_party_anthropic(&snap, &m));

        // A vendor declaring `apis.messages`: same answer.
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"ds","api_key":"k","api_base":"https://api.deepseek.com/v1","provider":"deepseek","adapter":"openai",
                "apis":{"messages":{"base":"https://api.deepseek.com/anthropic"}}}"#,
        );
        let m = model_on("deepseek", "pk-1");
        assert!(speaks_anthropic(&snap, &m));
        assert!(!is_first_party_anthropic(&snap, &m));

        // An OpenAI-compatible upstream reached through the bridge.
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"o","api_key":"k","api_base":"https://up/v1","provider":"openai","adapter":"openai"}"#,
        );
        let m = model_on("openai", "pk-1");
        assert!(!is_first_party_anthropic(&snap, &m));

        // A hand-written file can name the anthropic vendor in front of a
        // platform key. That request is translated onto Bedrock's own
        // route, so it is not first-party either.
        let snap = snapshot_with_pk_json(
            "pk-1",
            r#"{"display_name":"b","api_key":"{}","api_base":"https://up","provider":"anthropic","adapter":"bedrock"}"#,
        );
        let m = model_on("anthropic", "pk-1");
        assert!(!is_first_party_anthropic(&snap, &m));
    }

    /// A platform adapter never takes a native path, declaration or not:
    /// its own routes are not these paths, and its credential is a JSON
    /// tuple the verbatim dispatch would send as a bearer token. Azure's
    /// v1 Responses API is the one exception, covered below.
    #[test]
    fn a_platform_adapter_never_serves_a_declared_surface() {
        for adapter in ["bedrock", "vertex", "azure-openai"] {
            let snap = snapshot_with_pk_json(
                "pk-1",
                &format!(
                    r#"{{"display_name":"p","api_key":"{{}}","api_base":"https://up","provider":"byo","adapter":"{adapter}","apis":{{"responses":{{}},"messages":{{}},"gemini":{{}}}}}}"#
                ),
            );
            let m = model_on("byo", "pk-1");
            for surface in [
                ApiSurface::Responses,
                ApiSurface::Messages,
                ApiSurface::Gemini,
            ] {
                assert_eq!(
                    serves_natively(&snap, &m, surface),
                    adapter == "azure-openai" && surface == ApiSurface::Responses,
                    "{adapter} on {surface:?}"
                );
            }
        }
    }

    /// An `azure-openai` key serves `/v1/responses` natively whatever its
    /// vendor id, and keeps Codex's `additional_tools` requests native on
    /// the vendor ids the control plane pairs with that adapter.
    #[test]
    fn an_azure_key_serves_responses_natively() {
        for vendor in ["azure", "byo"] {
            let snap = snapshot_with_pk_json(
                "pk-1",
                &format!(
                    r#"{{"display_name":"p","api_key":"k","api_base":"https://acme.openai.azure.com","provider":"{vendor}","adapter":"azure-openai"}}"#
                ),
            );
            let m = model_on(vendor, "pk-1");
            assert!(
                serves_natively(&snap, &m, ApiSurface::Responses),
                "{vendor}"
            );
            assert!(responses_served_natively(&snap, &m, true), "{vendor}");
            assert!(
                !serves_natively(&snap, &m, ApiSurface::Messages),
                "{vendor}"
            );
        }
    }

    /// The platform guard has to cover the fallback too. cp-api pairs an
    /// adapter with a vendor id from its own catalog, but a hand-written
    /// resources file can name a vendor the vendor-id inference treats as
    /// native in front of a platform key — and that path would send a
    /// JSON credential tuple as a bearer token to a route that does not
    /// exist.
    #[test]
    fn a_platform_adapter_is_not_rescued_by_the_vendor_fallback() {
        for (adapter, vendor, surface) in [
            ("azure-openai", "anthropic", ApiSurface::Messages),
            ("bedrock", "openai", ApiSurface::Responses),
            ("vertex", "anthropic", ApiSurface::Messages),
        ] {
            let snap = snapshot_with_pk_json(
                "pk-1",
                &format!(
                    r#"{{"display_name":"p","api_key":"{{}}","api_base":"https://up","provider":"{vendor}","adapter":"{adapter}"}}"#
                ),
            );
            let m = model_on(vendor, "pk-1");
            assert!(
                !serves_natively(&snap, &m, surface),
                "{adapter} + vendor {vendor} must not reach a verbatim path",
            );
        }
    }

    #[test]
    fn declared_gemini_without_any_base_uses_the_google_api() {
        let key: ProviderKey =
            serde_json::from_str(r#"{"display_name":"google","api_key":"k","apis":{"gemini":{}}}"#)
                .unwrap();
        assert_eq!(
            resolve_base_url_for(&key, ApiSurface::Gemini).unwrap(),
            "https://generativelanguage.googleapis.com/v1beta"
        );
    }

    /// An empty `base` resolves as "no override" rather than building a
    /// URL from an empty string. The read schema deliberately allows it
    /// through (see `ApiEndpoint::base`), so this is the only thing
    /// standing between a cleared field and a malformed upstream URL.
    #[test]
    fn an_empty_surface_base_falls_back_to_api_base() {
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"ds","api_key":"k","api_base":"https://api.deepseek.com/v1","provider":"deepseek","apis":{"messages":{"base":"   "}}}"#,
        )
        .unwrap();
        assert_eq!(
            resolve_base_url_for(&pk, ApiSurface::Messages).unwrap(),
            "https://api.deepseek.com/v1",
        );
    }

    /// A surface entry's own `base` is what the URL is built from, and it
    /// gets the same endpoint-suffix tolerance `api_base` has. Anything the
    /// entry does not override falls back to `api_base`.
    #[test]
    fn surface_base_overrides_api_base_only_for_the_declared_surface() {
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"ds","api_key":"k","api_base":"https://api.deepseek.com/v1","provider":"deepseek","adapter":"openai",
                "apis":{"messages":{"base":"https://api.deepseek.com/anthropic/v1/messages"}}}"#,
        )
        .unwrap();
        assert_eq!(
            resolve_base_url_for(&pk, ApiSurface::Messages).unwrap(),
            "https://api.deepseek.com/anthropic/v1",
            "a pasted full endpoint URL loses the endpoint, keeping the version segment \
             exactly as api_base does",
        );
        assert_eq!(
            build_anthropic_url(
                &resolve_base_url_for(&pk, ApiSurface::Messages).unwrap(),
                "/messages"
            ),
            "https://api.deepseek.com/anthropic/v1/messages",
        );
        assert_eq!(
            resolve_base_url_for(&pk, ApiSurface::Responses).unwrap(),
            "https://api.deepseek.com/v1",
        );
    }

    /// The cached-URL fingerprint has to carry the per-surface override, or
    /// editing an `apis` entry would keep serving the URL built from the
    /// previous one.
    #[test]
    fn surface_fingerprint_changes_when_the_entry_changes() {
        let base: ProviderKey = serde_json::from_str(
            r#"{"display_name":"ds","api_key":"k","api_base":"https://api.deepseek.com/v1","provider":"deepseek","apis":{"messages":{"base":"https://a.example/anthropic"}}}"#,
        )
        .unwrap();
        let edited: ProviderKey = serde_json::from_str(
            r#"{"display_name":"ds","api_key":"k","api_base":"https://api.deepseek.com/v1","provider":"deepseek","apis":{"messages":{"base":"https://b.example/anthropic"}}}"#,
        )
        .unwrap();
        assert_ne!(
            pk_surface_url_fingerprint(&base, ApiSurface::Messages),
            pk_surface_url_fingerprint(&edited, ApiSurface::Messages),
        );
        // A surface the map does not cover still fingerprints on api_base.
        assert_eq!(
            pk_surface_url_fingerprint(&base, ApiSurface::Responses)[1..],
            pk_url_fingerprint(&base)[..],
        );
    }

    fn routing_model() -> Model {
        serde_json::from_str(
            r#"{
                "display_name": "router-1",
                "routing": {
                    "strategy": "round_robin",
                    "targets": [{"model": "my-gpt4"}]
                }
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn resolve_provider_key_happy_path() {
        let snap = snapshot_with("pk-1");
        let m = direct_model("pk-1");
        let entry = resolve_provider_key(&snap, &m).unwrap();
        assert_eq!(entry.value.display_name, "openai-prod");
    }

    #[test]
    fn resolve_provider_key_unknown_id_is_400_with_helpful_message() {
        let snap = snapshot_with("pk-1");
        let m = direct_model("pk-MISSING");
        let err = resolve_provider_key(&snap, &m).unwrap_err();
        match err {
            ProxyError::InvalidRequest(msg) => {
                assert!(msg.contains("provider_key_id"), "{msg}");
                assert!(msg.contains("my-gpt4"), "{msg}");
            }
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    #[test]
    fn resolve_provider_key_routing_model_is_400() {
        let snap = snapshot_with("pk-1");
        let m = routing_model();
        let err = resolve_provider_key(&snap, &m).unwrap_err();
        assert!(matches!(err, ProxyError::InvalidRequest(_)));
    }

    #[test]
    fn require_provider_returns_provider_for_direct_model() {
        let m = direct_model("pk-1");
        assert_eq!(require_provider(&m).unwrap(), "openai");
    }

    #[test]
    fn require_provider_rejects_routing_model() {
        let m = routing_model();
        assert!(require_provider(&m).is_err());
    }

    #[test]
    fn resolve_base_url_uses_override_when_set() {
        let snap = snapshot_with("pk-1");
        let m = direct_model("pk-1");
        let pk_entry = resolve_provider_key(&snap, &m).unwrap();
        let base = resolve_base_url(&pk_entry.value).unwrap();
        assert_eq!(base, "https://proxy.example.com/v1");
    }

    /// Empty `api_base` on the PK is now an error — the DP no longer
    /// fabricates per-vendor defaults. cp-api populates api_base for
    /// every catalog vendor (handlers.go createProviderKey gate +
    /// featured `default_base_url`); refusing here turns any cp-api
    /// admission gap into a loud 400 instead of a silent mis-route.
    #[test]
    fn resolve_base_url_errors_when_api_base_missing() {
        // No provider (legacy row) — must NOT get the openai default:
        // sending an unknown vendor's credential to api.openai.com is
        // worse than the 400.
        let pk: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k"}"#).unwrap();
        let err = resolve_base_url(&pk).unwrap_err();
        match err {
            ProxyError::Bridge(BridgeError::InvalidUpstreamEndpoint { message, .. }) => {
                assert!(
                    message.contains("api_base"),
                    "error must mention api_base; got: {message}"
                );
            }
            other => panic!("expected InvalidUpstreamEndpoint, got {other:?}"),
        }
    }

    /// #1017: the `openai` vendor is the one built-in default base — a
    /// key with no `api_base` resolves to the same base the specialized
    /// bridge and the videos route fall back to, so an OpenAI key
    /// behaves identically on every route family.
    #[test]
    fn resolve_base_url_openai_vendor_falls_back_to_default_base() {
        let pk: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k","provider":"openai"}"#)
                .unwrap();
        assert_eq!(
            resolve_base_url(&pk).unwrap(),
            aisix_provider_openai::OPENAI_DEFAULT_BASE
        );
    }

    /// #1019: the legacy empty-vendor row on the `openai` adapter is
    /// the shape chat already sends to the default base through the
    /// OpenAI family bridge; the direct-HTTP routes must agree instead of
    /// answering 400.
    #[test]
    fn resolve_base_url_legacy_empty_vendor_openai_adapter_falls_back() {
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"x","api_key":"k","provider":"","adapter":"openai"}"#,
        )
        .unwrap();
        assert_eq!(
            resolve_base_url(&pk).unwrap(),
            aisix_provider_openai::OPENAI_DEFAULT_BASE
        );
    }

    /// The empty-vendor fallback is keyed on the adapter: the same legacy
    /// shape on any other adapter keeps requiring `api_base`, so its
    /// credential never reaches api.openai.com through the messages
    /// passthrough or any other resolver-fed route.
    #[test]
    fn resolve_base_url_legacy_empty_vendor_other_adapter_still_errors() {
        for adapter in aisix_core::Adapter::ALL
            .into_iter()
            .filter(|a| *a != aisix_core::Adapter::Openai)
        {
            let pk: ProviderKey = serde_json::from_str(&format!(
                r#"{{"display_name":"x","api_key":"k","provider":"","adapter":"{}"}}"#,
                adapter.wire_protocol()
            ))
            .unwrap();
            assert!(
                resolve_base_url(&pk).is_err(),
                "adapter {adapter:?} must not fall back to the OpenAI default base"
            );
        }
    }

    /// The adapter is a resolver input, so it is a fingerprint input: a
    /// legacy row cached on the `openai` adapter (default base) must not
    /// keep serving api.openai.com once it is edited to another adapter.
    #[test]
    fn cached_url_rebuilds_when_adapter_changes_without_api_base() {
        let openai_pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"legacy","api_key":"k","provider":"","adapter":"openai"}"#,
        )
        .unwrap();
        let anthropic_pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"legacy","api_key":"k2","provider":"","adapter":"anthropic"}"#,
        )
        .unwrap();
        let resource_id = "test-1019-fingerprint-adapter";
        for (surface_pk, expect_ok) in [(&openai_pk, true), (&anthropic_pk, false)] {
            let url = aisix_gateway::url_cache::cached_endpoint_url(
                resource_id,
                "test/1019-fingerprint",
                &pk_url_fingerprint(surface_pk),
                || {
                    let base = resolve_base_url(surface_pk)?;
                    Ok::<_, ProxyError>(build_openai_url(&base, "/responses"))
                },
            );
            assert_eq!(url.is_ok(), expect_ok, "adapter edit must rebuild the URL");
        }
    }

    /// The Anthropic counterpart of #1019: a key the Anthropic bridge
    /// sends to its default base on chat resolves to the same base on the
    /// verbatim Anthropic-wire routes, and only on those.
    #[test]
    fn resolve_base_url_for_messages_falls_back_to_anthropic_default() {
        for doc in [
            r#"{"display_name":"x","api_key":"k","provider":"anthropic","adapter":"anthropic"}"#,
            r#"{"display_name":"x","api_key":"k","provider":" Anthropic "}"#,
            r#"{"display_name":"x","api_key":"k","provider":"","adapter":"anthropic","api_base":" "}"#,
            r#"{"display_name":"x","api_key":"k","provider":"anthropic","apis":{"messages":{}}}"#,
        ] {
            let pk: ProviderKey = serde_json::from_str(doc).unwrap();
            assert_eq!(
                resolve_base_url_for(&pk, ApiSurface::Messages).unwrap(),
                aisix_provider_anthropic::ANTHROPIC_DEFAULT_BASE,
                "{doc}"
            );
            assert!(
                resolve_base_url_for(&pk, ApiSurface::Responses).is_err(),
                "the Anthropic default is not an OpenAI-wire base: {doc}"
            );
        }
    }

    /// Everything else keeps its existing answer on the Anthropic wire:
    /// an OpenAI-compatible or unknown vendor still requires `api_base`,
    /// an empty vendor on another adapter too, and a configured base wins.
    #[test]
    fn resolve_base_url_for_messages_keeps_non_anthropic_keys() {
        for doc in [
            r#"{"display_name":"x","api_key":"k","provider":"deepseek","adapter":"anthropic"}"#,
            r#"{"display_name":"x","api_key":"k","provider":"","adapter":"bedrock"}"#,
            r#"{"display_name":"x","api_key":"k","provider":""}"#,
        ] {
            let pk: ProviderKey = serde_json::from_str(doc).unwrap();
            assert!(
                resolve_base_url_for(&pk, ApiSurface::Messages).is_err(),
                "{doc}"
            );
        }
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"x","api_key":"k","provider":"anthropic","api_base":"https://proxy.example.com/"}"#,
        )
        .unwrap();
        assert_eq!(
            resolve_base_url_for(&pk, ApiSurface::Messages).unwrap(),
            "https://proxy.example.com"
        );
    }

    /// The vendor match is trim + case-insensitive (operator-typed
    /// declarative rows), and a whitespace-only `api_base` counts as
    /// unset — same emptiness rule as the error arm.
    #[test]
    fn resolve_base_url_openai_fallback_tolerates_case_and_blank_base() {
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"x","api_key":"k","provider":" OpenAI ","api_base":"   "}"#,
        )
        .unwrap();
        assert_eq!(
            resolve_base_url(&pk).unwrap(),
            aisix_provider_openai::OPENAI_DEFAULT_BASE
        );
    }

    /// #1016: the multipart prompt UTF-8 gate — invalid bytes in a
    /// `prompt` part reject; binary bytes in other parts (the image
    /// itself) pass through untouched.
    #[test]
    fn require_utf8_prompt_fields_rejects_only_invalid_prompt() {
        use bytes::Bytes;
        let valid = vec![
            ("model".to_string(), None, None, Bytes::from_static(b"m")),
            ("prompt".to_string(), None, None, Bytes::from_static(b"ok")),
            (
                "image".to_string(),
                Some("a.png".to_string()),
                Some("image/png".to_string()),
                Bytes::from_static(&[0xFF, 0xD8, 0xFF]),
            ),
        ];
        assert!(require_utf8_prompt_fields(&valid).is_ok());

        let invalid = vec![(
            "prompt".to_string(),
            None,
            None,
            Bytes::from_static(&[0xFF, b'h', b'i']),
        )];
        assert!(matches!(
            require_utf8_prompt_fields(&invalid).unwrap_err(),
            ProxyError::InvalidRequest(_)
        ));
    }

    /// #1017 HIGH-1 regression: the cached-URL fingerprint at every
    /// resolver-fed call site must include the vendor. Simulated here at
    /// the cache level with the exact fingerprint shape those sites use:
    /// a row cached under `provider: "openai"` (no api_base → default
    /// base) must NOT keep serving that URL after the row is repurposed
    /// to another vendor — the rebuild must run and surface the 400,
    /// or the repurposed vendor's credential would flow to
    /// api.openai.com until restart.
    #[test]
    fn cached_url_rebuilds_when_provider_changes_without_api_base() {
        let openai_pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"repurpose","api_key":"k","provider":"openai"}"#,
        )
        .unwrap();
        let deepseek_pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"repurpose","api_key":"k2","provider":"deepseek","adapter":"openai"}"#,
        )
        .unwrap();
        let resource_id = "test-1017-fingerprint-repurpose";

        let first = aisix_gateway::url_cache::cached_endpoint_url(
            resource_id,
            "test/1017-fingerprint",
            &pk_url_fingerprint(&openai_pk),
            || {
                let base = resolve_base_url(&openai_pk)?;
                Ok::<_, ProxyError>(build_openai_url(&base, "/responses"))
            },
        )
        .unwrap();
        assert!(format!("{first:?}").contains("api.openai.com"));

        // Same resource id + endpoint, vendor edited: the fingerprint
        // mismatch must force a rebuild, which errors — the stale
        // api.openai.com URL must not be served.
        let second = aisix_gateway::url_cache::cached_endpoint_url(
            resource_id,
            "test/1017-fingerprint",
            &pk_url_fingerprint(&deepseek_pk),
            || {
                let base = resolve_base_url(&deepseek_pk)?;
                Ok::<_, ProxyError>(build_openai_url(&base, "/responses"))
            },
        );
        assert!(
            second.is_err(),
            "repurposed vendor must rebuild and surface the 400, not the cached URL"
        );
    }

    /// An OpenAI-COMPATIBLE vendor is not OpenAI: it still requires
    /// `api_base`, mirroring the family bridge's refusal to fall back —
    /// a DeepSeek credential must never be sent to api.openai.com.
    #[test]
    fn resolve_base_url_openai_compatible_vendor_still_errors() {
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"x","api_key":"k","provider":"deepseek","adapter":"openai"}"#,
        )
        .unwrap();
        assert!(resolve_base_url(&pk).is_err());
    }

    fn pk_with_base(api_base: &str) -> ProviderKey {
        let cfg = format!(r#"{{"display_name":"x","api_key":"k","api_base":"{api_base}"}}"#);
        serde_json::from_str(&cfg).unwrap()
    }

    /// Every OpenAI-shape paste an operator might make must, when fed
    /// to `build_openai_url(base, "/<endpoint>")`, produce the canonical
    /// upstream URL. The intermediate `resolve_base_url` result may be
    /// either bare-host or `<host>/v1` — `build_openai_url` accepts both
    /// — so the assertion is on the final URL the handler dispatches to,
    /// not on the intermediate base.
    ///
    /// Without suffix stripping, pasting `…/v1/audio/transcriptions`
    /// into `api_base` produces `…/v1/audio/transcriptions/v1/audio/transcriptions`.
    #[test]
    fn resolve_base_url_strips_openai_endpoint_suffixes() {
        let cases: &[(&str, &str)] = &[
            ("https://api.openai.com/v1", "/responses"),
            ("https://api.openai.com/v1/", "/responses"),
            ("https://api.openai.com/v1/responses", "/responses"),
            (
                "https://api.openai.com/v1/audio/transcriptions",
                "/audio/transcriptions",
            ),
            (
                "https://api.openai.com/v1/audio/translations",
                "/audio/translations",
            ),
            ("https://api.openai.com/v1/audio/speech", "/audio/speech"),
            (
                "https://api.openai.com/v1/chat/completions",
                "/chat/completions",
            ),
            ("https://api.openai.com/v1/completions", "/completions"),
            ("https://api.openai.com/v1/embeddings", "/embeddings"),
            (
                "https://api.openai.com/v1/images/generations",
                "/images/generations",
            ),
            ("https://api.openai.com/v1/rerank", "/rerank"),
        ];
        for (paste, endpoint) in cases {
            let pk = pk_with_base(paste);
            let base = resolve_base_url(&pk).unwrap();
            let url = build_openai_url(&base, endpoint);
            let expected = format!("https://api.openai.com/v1{endpoint}");
            assert_eq!(
                url, expected,
                "paste {paste:?} + endpoint {endpoint:?} must build to {expected:?}",
            );
        }
    }

    /// DeepSeek serves OpenAI-compatible endpoints at the host root.
    /// Same contract: every paste must build to the canonical URL.
    #[test]
    fn resolve_base_url_strips_deepseek_endpoint_suffixes() {
        for paste in [
            "https://api.deepseek.com",
            "https://api.deepseek.com/",
            "https://api.deepseek.com/chat/completions",
            "https://api.deepseek.com/embeddings",
        ] {
            let pk = pk_with_base(paste);
            let base = resolve_base_url(&pk).unwrap();
            let url = build_openai_url(&base, "/chat/completions");
            assert_eq!(
                url, "https://api.deepseek.com/v1/chat/completions",
                "paste {paste:?} must build to the canonical chat-completions URL",
            );
        }
    }

    /// Anthropic: the messages handler builds `…/v1/messages`. A paste
    /// of the full upstream URL must strip so
    /// `build_anthropic_url("/messages")` does not produce
    /// `…/v1/messages/v1/messages`.
    #[test]
    fn resolve_base_url_strips_anthropic_messages_suffix() {
        for paste in [
            "https://api.anthropic.com",
            "https://api.anthropic.com/",
            "https://api.anthropic.com/v1",
            "https://api.anthropic.com/v1/messages",
            "https://api.anthropic.com/v1/messages/",
        ] {
            let pk = pk_with_base(paste);
            let base = resolve_base_url(&pk).unwrap();
            assert_eq!(
                build_anthropic_url(&base, "/messages"),
                "https://api.anthropic.com/v1/messages",
                "paste {paste:?} must build to the canonical messages URL",
            );
        }
    }

    /// Non-canonical hosts (corporate proxies, test mocks) pass through
    /// after suffix-stripping. The operator's path on a non-default
    /// host is trusted as-is.
    #[test]
    fn resolve_base_url_passes_non_canonical_hosts_through() {
        let pk = pk_with_base("https://proxy.example.com/openai-shim");
        assert_eq!(
            resolve_base_url(&pk).unwrap(),
            "https://proxy.example.com/openai-shim",
        );

        // Suffix stripping still applies on non-canonical hosts —
        // operator pasting the full upstream URL is still recovered.
        // Only the bare `/responses` is stripped, so the `/v1` the
        // operator wrote survives into the rebuilt URL.
        let pk = pk_with_base("https://proxy.example.com/openai-shim/v1/responses");
        let base = resolve_base_url(&pk).unwrap();
        assert_eq!(base, "https://proxy.example.com/openai-shim/v1");
        assert_eq!(
            build_openai_url(&base, "/responses"),
            "https://proxy.example.com/openai-shim/v1/responses",
        );
    }

    /// Whitespace trim must compose with suffix stripping.
    #[test]
    fn resolve_base_url_trims_whitespace_and_endpoint_suffix() {
        let pk = pk_with_base("  https://api.openai.com/v1/chat/completions/  ");
        let base = resolve_base_url(&pk).unwrap();
        assert_eq!(
            build_openai_url(&base, "/chat/completions"),
            "https://api.openai.com/v1/chat/completions",
        );
    }

    // ---------------------------------------------------------------
    // build_openai_url — the path-doubling regression fixture.
    // ---------------------------------------------------------------

    #[test]
    fn build_openai_url_appends_v1_only_for_a_bare_host() {
        // Bare-host convention: the operator pasted
        // `https://api.openai.com` without the trailing `/v1`, or the
        // vendor default ships that form (deepseek, cohere, runwayml).
        assert_eq!(
            build_openai_url("https://api.openai.com", "/responses"),
            "https://api.openai.com/v1/responses",
        );
        assert_eq!(
            build_openai_url("https://api.deepseek.com", "/chat/completions"),
            "https://api.deepseek.com/v1/chat/completions",
        );
        // Host:port with no path is still a bare host.
        assert_eq!(
            build_openai_url("http://127.0.0.1:8080", "/rerank"),
            "http://127.0.0.1:8080/v1/rerank",
        );
    }

    #[test]
    fn build_openai_url_preserves_v1_base_without_doubling() {
        // Customer follows the OpenAI SDK convention + the dashboard's
        // provider-keys form pre-fill (`https://api.openai.com/v1`).
        // A naive `format!("{base}/v1/responses")` would produce
        // `https://api.openai.com/v1/v1/responses` and 404 upstream.
        assert_eq!(
            build_openai_url("https://api.openai.com/v1", "/responses"),
            "https://api.openai.com/v1/responses",
        );
    }

    /// AISIX-Cloud#1244: an `api_base` whose root is not `/v1` must be
    /// preserved verbatim. Synthesizing `/v1` built `…/v2/v1/responses`,
    /// which the upstream 404s. Every value here is a real upstream root
    /// — three of them ship as CP catalog defaults.
    #[test]
    fn build_openai_url_preserves_non_v1_roots() {
        let cases: &[(&str, &str, &str)] = &[
            // Baidu Qianfan — the reported customer config.
            (
                "https://qianfan.baidubce.com/v2",
                "/responses",
                "https://qianfan.baidubce.com/v2/responses",
            ),
            // Zhipu — CP catalog default.
            (
                "https://open.bigmodel.cn/api/paas/v4",
                "/audio/speech",
                "https://open.bigmodel.cn/api/paas/v4/audio/speech",
            ),
            // Volcengine Ark — CP catalog default.
            (
                "https://ark.cn-beijing.volces.com/api/v3",
                "/files",
                "https://ark.cn-beijing.volces.com/api/v3/files",
            ),
            // Gemini's OpenAI-compat surface — CP catalog default, and
            // the case a "does the last segment look like a version?"
            // heuristic would miss.
            (
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "/realtime",
                "https://generativelanguage.googleapis.com/v1beta/openai/realtime",
            ),
            // Alibaba DashScope's compatible mode.
            (
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "/rerank",
                "https://dashscope.aliyuncs.com/compatible-mode/v1/rerank",
            ),
        ];
        for (base, path, expected) in cases {
            assert_eq!(
                &build_openai_url(base, path),
                expected,
                "base {base:?} + path {path:?}",
            );
        }
    }

    #[test]
    fn build_openai_url_strips_trailing_slash() {
        assert_eq!(
            build_openai_url("https://api.openai.com/", "/rerank"),
            "https://api.openai.com/v1/rerank",
        );
        assert_eq!(
            build_openai_url("https://api.openai.com/v1/", "/rerank"),
            "https://api.openai.com/v1/rerank",
        );
        // A trailing slash must not make a bare host look path-bearing.
        assert_eq!(
            build_openai_url("https://api.deepseek.com/", "/embeddings"),
            "https://api.deepseek.com/v1/embeddings",
        );
    }

    #[test]
    fn build_openai_url_handles_nested_paths() {
        // /audio/speech, /audio/transcriptions, /audio/translations all
        // pass nested paths — make sure the helper doesn't try to be
        // clever about them.
        assert_eq!(
            build_openai_url("https://api.openai.com", "/audio/speech"),
            "https://api.openai.com/v1/audio/speech",
        );
        assert_eq!(
            build_openai_url("https://api.openai.com/v1", "/audio/transcriptions"),
            "https://api.openai.com/v1/audio/transcriptions",
        );
    }

    #[test]
    #[should_panic(expected = "build_openai_url path must start with /")]
    fn build_openai_url_rejects_path_without_leading_slash() {
        // Misuse — handlers should always pass a `/`-prefixed path.
        let _ = build_openai_url("https://api.openai.com", "responses");
    }

    // ---------------------------------------------------------------
    // build_anthropic_url — the mirror-image convention: `/v1` belongs
    // to the endpoint, so it is synthesized for a path-bearing base too.
    // ---------------------------------------------------------------

    #[test]
    fn build_anthropic_url_synthesizes_v1_for_every_base_shape() {
        assert_eq!(
            build_anthropic_url("https://api.anthropic.com", "/messages"),
            "https://api.anthropic.com/v1/messages",
        );
        assert_eq!(
            build_anthropic_url("https://api.anthropic.com/", "/messages"),
            "https://api.anthropic.com/v1/messages",
        );
        // Operator importing the OpenAI habit — must not double.
        assert_eq!(
            build_anthropic_url("https://api.anthropic.com/v1", "/messages"),
            "https://api.anthropic.com/v1/messages",
        );
        // A self-hosted Anthropic-compatible gateway mounted under a
        // path still serves `<mount>/v1/messages` — unlike the OpenAI
        // family, the path here does NOT suppress the `/v1`.
        assert_eq!(
            build_anthropic_url("https://gw.corp.example/anthropic", "/messages"),
            "https://gw.corp.example/anthropic/v1/messages",
        );
        assert_eq!(
            build_anthropic_url(
                "https://gw.corp.example/anthropic",
                "/messages/count_tokens"
            ),
            "https://gw.corp.example/anthropic/v1/messages/count_tokens",
        );
    }

    #[test]
    #[should_panic(expected = "build_anthropic_url path must start with /")]
    fn build_anthropic_url_rejects_path_without_leading_slash() {
        let _ = build_anthropic_url("https://api.anthropic.com", "messages");
    }

    // --- resolve_bridge tests -------------------------------------
    //
    // Cover the reachable outcomes of resolve_bridge:
    //   1. specialized hit — pk.provider matches a specialized entry
    //   2. family hit       — pk.adapter matches a family entry,
    //                          specialized misses
    //   3. none miss        — neither tier matches (misconfigured PK)
    //
    // A minimal Bridge stub is used so the test doesn't need reqwest
    // or a real upstream.

    mod resolve_bridge_tests {
        use super::*;
        use aisix_core::models::Adapter;
        use aisix_gateway::{
            Bridge, BridgeContext, BridgeError, ChatChunkStream, ChatFormat, ChatMessage,
            ChatResponse, EmbeddingRequest, EmbeddingResponse, FinishReason, Hub, UsageStats,
        };
        use async_trait::async_trait;
        use futures::stream;

        /// Minimal Bridge that records its identity via `name()`. Lets
        /// resolve_bridge tests verify which Bridge was returned without
        /// dragging in reqwest.
        struct StubBridge {
            name: &'static str,
        }

        #[async_trait]
        impl Bridge for StubBridge {
            fn name(&self) -> &'static str {
                self.name
            }

            async fn chat(
                &self,
                req: &ChatFormat,
                _ctx: &BridgeContext,
            ) -> Result<ChatResponse, BridgeError> {
                Ok(ChatResponse {
                    provider_fields: Default::default(),
                    logprobs: None,
                    more_choices: Vec::new(),
                    id: "stub".into(),
                    model: req.model.clone(),
                    message: ChatMessage::assistant("stub"),
                    finish_reason: FinishReason::Stop,
                    usage: UsageStats::new(0, 0),
                    service_tier: None,
                })
            }

            async fn chat_stream(
                &self,
                _req: &ChatFormat,
                _ctx: &BridgeContext,
            ) -> Result<ChatChunkStream, BridgeError> {
                Ok(Box::pin(stream::iter(Vec::new())))
            }

            async fn embed(
                &self,
                _req: &EmbeddingRequest,
                _ctx: &BridgeContext,
            ) -> Result<EmbeddingResponse, BridgeError> {
                Err(BridgeError::Config("stub".into()))
            }
        }

        /// Build a ProviderKey JSON with the new-shape fields. `adapter`
        /// is passed as the kebab-case wire string (`"openai"` /
        /// `"azure-openai"` etc.) rather than the enum, to keep the
        /// helper independent of any `as_str()` method on `Adapter`.
        fn pk_with_provider_and_adapter(provider: &str, adapter: Option<&str>) -> ProviderKey {
            let adapter_json = match adapter {
                Some(a) => format!(", \"adapter\":\"{a}\""),
                None => String::new(),
            };
            let cfg = format!(
                r#"{{"display_name":"x","api_key":"k","provider":"{provider}"{adapter_json}}}"#
            );
            serde_json::from_str(&cfg).unwrap()
        }

        #[test]
        fn specialized_hit_wins_over_family() {
            let hub = Hub::new();
            hub.register_specialized(
                "deepseek",
                Arc::new(StubBridge {
                    name: "specialized",
                }),
            );
            hub.register_family(Adapter::Openai, Arc::new(StubBridge { name: "family" }));

            let pk = pk_with_provider_and_adapter("deepseek", Some("openai"));
            let bridge = resolve_bridge(&hub, &pk).unwrap();
            assert_eq!(bridge.name(), "specialized");
        }

        #[test]
        fn family_hit_when_specialized_misses() {
            let hub = Hub::new();
            hub.register_family(Adapter::Openai, Arc::new(StubBridge { name: "family" }));

            // pk.provider = "unknown-vendor" → no specialized; pk.adapter
            // = Openai → family hit.
            let pk = pk_with_provider_and_adapter("unknown-vendor", Some("openai"));
            let bridge = resolve_bridge(&hub, &pk).unwrap();
            assert_eq!(bridge.name(), "family");
        }

        /// A PK whose `provider` matches no specialized entry and whose
        /// `adapter` matches no family entry has nothing to dispatch on
        /// — caller surfaces 503. cp-api always writes both fields, so
        /// this is a genuine misconfiguration, not a migration gap.
        #[test]
        fn none_when_neither_tier_matches() {
            let hub = Hub::new();
            hub.register_specialized("openai", Arc::new(StubBridge { name: "vendor" }));
            let pk = pk_with_provider_and_adapter("unknown-vendor", Some("anthropic"));
            assert!(resolve_bridge(&hub, &pk).is_none());
        }

        /// A PK with empty `provider` AND no `adapter` (the malformed
        /// shape the removed compat shim used to rescue) now resolves to
        /// nothing — 503.
        #[test]
        fn none_when_provider_and_adapter_both_empty() {
            let hub = Hub::new();
            hub.register_specialized("openai", Arc::new(StubBridge { name: "vendor" }));
            let pk = pk_with_provider_and_adapter("", None);
            assert!(resolve_bridge(&hub, &pk).is_none());
        }

        #[test]
        fn none_when_nothing_registered() {
            let hub = Hub::new();
            let pk = pk_with_provider_and_adapter("openai", Some("openai"));
            assert!(resolve_bridge(&hub, &pk).is_none());
        }

        /// A PK with a non-empty `provider` and an `adapter` whose
        /// family isn't registered misses both tiers authoritatively —
        /// it is NOT rescued by any fallback. If a future PR drops the
        /// `Adapter::Openai` family registration in `build_hub()`, this
        /// fires instead of silently routing elsewhere.
        #[test]
        fn none_when_adapter_family_not_registered() {
            let hub = Hub::new();
            hub.register_specialized(
                "openai",
                Arc::new(StubBridge {
                    name: "specialized-openai",
                }),
            );
            // `vendor-without-specialized` has no specialized entry;
            // `Adapter::Openai` has no family entry → None.
            let pk = pk_with_provider_and_adapter("vendor-without-specialized", Some("openai"));
            assert!(resolve_bridge(&hub, &pk).is_none());
        }
    }

    /// The relays used to pick their streaming branch from the REQUEST's
    /// `stream` flag alone, so a JSON body answering `stream: true` entered
    /// the SSE hold-back — unscanned, and released with a `\n\n` appended.
    /// Only an explicitly-JSON content type routes such a body away from
    /// the SSE path; everything else stays on it, so an SSE upstream with
    /// an unfamiliar label is never buffered into a `.json()` decode error.
    #[test]
    fn only_a_json_content_type_says_the_upstream_did_not_stream() {
        let ct = |v: &str| {
            let mut h = axum::http::HeaderMap::new();
            h.insert(
                axum::http::header::CONTENT_TYPE,
                axum::http::HeaderValue::from_str(v).unwrap(),
            );
            h
        };
        for json in [
            "application/json",
            "application/json; charset=utf-8",
            "Application/JSON",
            "application/vnd.openai+json",
        ] {
            assert!(!upstream_body_is_sse(&ct(json)), "{json} is not a stream");
        }
        for streamed in [
            "text/event-stream",
            "text/event-stream; charset=utf-8",
            "application/octet-stream",
            "text/plain",
        ] {
            assert!(
                upstream_body_is_sse(&ct(streamed)),
                "{streamed} stays on the streaming path"
            );
        }
        // No content-type at all: stay on the streaming path.
        assert!(upstream_body_is_sse(&axum::http::HeaderMap::new()));
    }
}
