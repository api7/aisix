//! The upstream a usage event's attempt was addressed to, for the OTLP span
//! encoder (`gen_ai.provider.name`, `gen_ai.request.model`,
//! `server.address` / `server.port`).
//!
//! Read off the request's own snapshot at the emission chokepoint rather
//! than threaded through every dispatch path: each event already names the
//! concrete Model row its attempt used (`model_id`) and the ProviderKey it
//! authenticated with, and the snapshot is the one dispatch resolved them
//! from, so the two cannot disagree. Nothing here writes to the request's
//! attribution cell — an event for a failed attempt is emitted after later
//! attempts resolved theirs, and must not move the cell's "last target".

use aisix_core::{AisixSnapshot, ApiSurface, Model, ProviderKey};
use aisix_obs::{
    clip_model_name, genai_provider_name, InternalCallPurpose, UpstreamFacts, UsageEvent,
};

/// The event's upstream, or `None` when it names none the snapshot holds:
/// a pre-dispatch failure on a Model Group, a deleted row, a route with no
/// upstream resource.
pub(crate) fn upstream_facts(
    snap: &AisixSnapshot,
    event: &UsageEvent,
    provider_key_id: &str,
    // The request declares tools in `additional_tools` input items, which
    // bridges a Responses attempt on most keys.
    declares_additional_tools: bool,
) -> Option<UpstreamFacts> {
    match event.operation.as_str() {
        "mcp" => {
            let server = snap.mcp_servers.get_by_name(&event.mcp_server_name)?;
            return Some(UpstreamFacts::default().with_base_url(&server.value.url));
        }
        "a2a" => {
            // A remote agent has no GenAI provider the gateway can name, but
            // the attribute is required on an `invoke_agent` span as the
            // telemetry-flavour discriminator: the protocol is the flavour.
            let facts = UpstreamFacts {
                provider_name: "a2a".into(),
                ..UpstreamFacts::default()
            };
            return Some(match snap.a2a_agents.get_by_name(&event.a2a_agent_name) {
                Some(agent) => facts.with_base_url(&agent.value.url),
                None => facts,
            });
        }
        "passthrough" => return passthrough_facts(snap, event, provider_key_id),
        _ => {}
    }
    if let Some(row) = snap.models.get_by_id(&event.model_id) {
        let model = &row.value;
        if model.is_routing() || model.is_ensemble() || model.is_semantic() {
            return None;
        }
        let pk = model
            .provider_key_id
            .as_deref()
            .and_then(|id| snap.provider_keys.get_by_id(id));
        let pk = pk.as_ref().map(|e| &e.value);
        let vendor = pk
            .map(|p| p.provider.as_str())
            .filter(|v| !v.is_empty())
            .or(model.provider.as_deref())
            .unwrap_or_default();
        let facts = UpstreamFacts {
            provider_name: genai_provider_name(vendor, pk.and_then(|p| p.adapter)),
            request_model: request_model(model, event)
                .map(|name| clip_model_name(&name).to_string())
                .unwrap_or_default(),
            request_model_caller_named: model.display_name.contains('*'),
            ..UpstreamFacts::default()
        };
        return Some(
            match pk.and_then(|p| {
                if p.provider == "google"
                    && event.operation == crate::operation::DECISIONS.operation
                    && event.internal_call_purpose
                        == Some(InternalCallPurpose::SemanticRouteDecision)
                {
                    return crate::gemini::native::decisions_endpoint(p)
                        .ok()
                        .map(String::from);
                }
                upstream_base(
                    model,
                    p,
                    &event.operation,
                    &event.inbound_protocol,
                    declares_additional_tools,
                )
            }) {
                Some(base) => facts.with_base_url(&base),
                None => facts,
            },
        );
    }
    None
}

/// A passthrough route relays to its own `target_url`; the ProviderKey it
/// may name only supplies the credential, so it says which provider but not
/// where. A `preserve_host` route relays to whatever host the caller
/// addressed, which no resource records — no address then.
fn passthrough_facts(
    snap: &AisixSnapshot,
    event: &UsageEvent,
    provider_key_id: &str,
) -> Option<UpstreamFacts> {
    let route = snap
        .passthrough_routes
        .get_by_name(&event.passthrough_route_name)?;
    let route = &route.value;
    let facts = UpstreamFacts {
        provider_name: snap
            .provider_keys
            .get_by_id(provider_key_id)
            .map(|pk| genai_provider_name(&pk.value.provider, pk.value.adapter))
            .unwrap_or_default(),
        ..UpstreamFacts::default()
    };
    Some(match route.target_url.as_deref() {
        Some(target) if !route.preserve_host => facts.with_base_url(target),
        _ => facts,
    })
}

/// The model name sent upstream. A wildcard row's own `model_name` is a
/// template; the concrete name is the one the caller's alias substitutes
/// into it, exactly as `model_resolve::resolve_model` built it for
/// dispatch.
fn request_model(model: &Model, event: &UsageEvent) -> Option<String> {
    if !model.display_name.contains('*') {
        return model.model_name.clone();
    }
    // A routing target names the row itself, not a concrete alias, so only
    // a direct request carries the name the template was filled from.
    if !event.attempt_model.is_empty() {
        return None;
    }
    crate::model_resolve::wildcard_upstream_model(model, &event.requested_model)
}

/// The base URL the attempt was sent to, by the same resolution the
/// dispatch paths use. `None` where the upstream URL is not a function of
/// the key alone (Bedrock's and Vertex's regional endpoints) or the key
/// cannot be resolved.
fn upstream_base(
    model: &Model,
    pk: &ProviderKey,
    operation: &str,
    inbound_protocol: &str,
    declares_additional_tools: bool,
) -> Option<String> {
    use aisix_core::Adapter;
    if matches!(
        pk.adapter,
        Some(Adapter::Bedrock) | Some(Adapter::Vertex) | Some(Adapter::AzureOpenai)
    ) {
        return pk
            .api_base
            .as_deref()
            .map(str::trim)
            .filter(|b| !b.is_empty())
            .map(str::to_string);
    }
    if operation == crate::operation::COUNT_TOKENS.operation {
        return crate::count_tokens::upstream_base(model, pk, inbound_protocol);
    }
    let native = match operation {
        "chat" if inbound_protocol == "gemini" => Some(ApiSurface::Gemini)
            .filter(|s| crate::dispatch::serves_natively_with(model, Some(pk), *s)),
        "messages" => Some(ApiSurface::Messages)
            .filter(|s| crate::dispatch::serves_natively_with(model, Some(pk), *s)),
        "responses" => Some(ApiSurface::Responses).filter(|_| {
            crate::dispatch::responses_served_natively_with(
                model,
                Some(pk),
                declares_additional_tools,
            )
        }),
        _ => None,
    };
    if native.is_none() && matches!(operation, "chat" | "messages" | "responses") {
        use crate::dispatch::ChatUpstream;
        match crate::dispatch::chat_upstream(pk) {
            ChatUpstream::Gemini => {
                return crate::dispatch::configured_base_url(pk, Some(ApiSurface::Gemini));
            }
            ChatUpstream::Responses => {
                return crate::dispatch::configured_base_url(pk, Some(ApiSurface::Responses));
            }
            ChatUpstream::Unavailable => return None,
            ChatUpstream::DefaultBridge => {
                if crate::dispatch::served_by_anthropic_bridge(pk) {
                    return crate::dispatch::configured_base_url(pk, Some(ApiSurface::Messages));
                }
                if let Some(base) = pk.openai_chat_endpoint().and_then(|api| api.enabled_base()) {
                    return Some(base.to_owned());
                }
            }
        }
    }
    crate::dispatch::configured_base_url(pk, native)
}

/// Record the caller's GenAI request parameters on the request's trace
/// bundle, for the inference span. A body that is not a JSON object (the
/// extractor already refused anything else) records nothing.
///
/// `params` runs only for a request whose spans are recorded. Any other keeps
/// just whether it streams, for readers of the bundle besides the exporters.
pub(crate) fn note_request(
    client: &crate::client_ip::ClientContext,
    stream: bool,
    params: impl FnOnce() -> Option<aisix_obs::GenAiRequestParams>,
) {
    let Some(trace) = &client.trace else {
        return;
    };
    let params = if trace.sampling().is_some_and(|s| s.records_spans()) {
        params()
    } else {
        stream.then(|| aisix_obs::GenAiRequestParams {
            stream,
            ..Default::default()
        })
    };
    if let Some(params) = params {
        trace.set_genai_request(params);
    }
}

/// [`aisix_obs::GenAiRequestParams::from_openai_chat`] over the typed chat
/// body: its typed fields plus the extras that name a parameter, without
/// cloning the rest of the request.
pub(crate) fn chat_params(req: &aisix_gateway::ChatFormat) -> aisix_obs::GenAiRequestParams {
    use serde_json::Value;
    let mut body = serde_json::Map::new();
    for key in [
        "max_completion_tokens",
        "top_k",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "n",
        "service_tier",
    ] {
        if let Some(v) = req.extra.get(key) {
            body.insert(key.to_string(), v.clone());
        }
    }
    if let Some(kind) = req.extra.get("response_format").and_then(|f| f.get("type")) {
        body.insert(
            "response_format".into(),
            serde_json::json!({ "type": kind }),
        );
    }
    if let Some(v) = req.temperature {
        body.insert("temperature".into(), Value::from(v));
    }
    if let Some(v) = req.top_p {
        body.insert("top_p".into(), Value::from(v));
    }
    if let Some(v) = req.top_k {
        body.insert("top_k".into(), Value::from(v));
    }
    if let Some(v) = req.max_tokens {
        body.insert("max_tokens".into(), Value::from(v));
    }
    if let Some(v) = req.stream {
        body.insert("stream".into(), Value::from(v));
    }
    aisix_obs::GenAiRequestParams::from_openai_chat(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_params_read_top_k_from_the_typed_field_and_the_extras() {
        let request = |body| serde_json::from_value::<aisix_gateway::ChatFormat>(body).unwrap();
        let mut req = request(serde_json::json!({"model": "m", "messages": []}));
        assert_eq!(chat_params(&req).top_k, None);
        req.top_k = Some(40);
        assert_eq!(chat_params(&req).top_k, Some(40.0));
        let extra = serde_json::json!({"model": "m", "messages": [], "top_k": 7});
        assert_eq!(chat_params(&request(extra)).top_k, Some(7.0));
    }

    #[test]
    fn reports_the_selected_chat_surface_address() {
        let mut pk: ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "k", "api_key": "k", "provider": "byo", "adapter": "openai",
            "api_base": "https://shared.example/v1", "apis": {
                "chat_completions": {"base": "https://chat.example/v2", "enabled": false},
                "gemini": {"base": "https://gemini.example/v1"},
                "messages": {"base": "https://messages.example"},
            }
        }))
        .unwrap();
        let model: Model = serde_json::from_str(
            r#"{"display_name":"m","provider":"byo","model_name":"x","provider_key_id":"pk"}"#,
        )
        .unwrap();
        assert_eq!(
            upstream_base(&model, &pk, "chat", "openai", false).as_deref(),
            Some("https://gemini.example/v1")
        );
        assert_eq!(
            upstream_base(&model, &pk, "messages", "anthropic", false).as_deref(),
            Some("https://messages.example")
        );
        pk.apis
            .as_mut()
            .unwrap()
            .chat_completions
            .as_mut()
            .unwrap()
            .enabled = true;
        assert_eq!(
            upstream_base(&model, &pk, "chat", "openai", false).as_deref(),
            Some("https://chat.example/v2")
        );
    }

    /// The Anthropic bridge dials `apis.messages.base` for every surface it
    /// serves. An `openai` key goes to the OpenAI bridge whatever its adapter.
    #[test]
    fn reports_the_address_the_anthropic_bridge_dials() {
        let model: Model = serde_json::from_str(
            r#"{"display_name":"m","provider":"byo","model_name":"x","provider_key_id":"pk"}"#,
        )
        .unwrap();
        for (provider, base) in [
            ("anthropic", "https://messages.example"),
            ("byo", "https://messages.example"),
            ("openai", "https://shared.example"),
        ] {
            let pk: ProviderKey = serde_json::from_value(serde_json::json!({
                "display_name": "k", "api_key": "k", "provider": provider,
                "adapter": "anthropic", "api_base": "https://shared.example",
                "apis": {"messages": {"base": "https://messages.example"}}
            }))
            .unwrap();
            assert_eq!(
                upstream_base(&model, &pk, "chat", "openai", false).as_deref(),
                Some(base),
                "{provider}"
            );
        }
    }

    /// A Responses attempt rerouted to the bridge because the request
    /// declares `additional_tools` reports the address the bridge dialled,
    /// not the key's declared native Responses base.
    #[test]
    fn a_bridged_lite_attempt_reports_the_bridge_address() {
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"k","api_key":"k","api_base":"https://chat.example/v1","provider":"deepseek","adapter":"openai","apis":{"responses":{"base":"https://native.example/v1"}}}"#,
        )
        .unwrap();
        let model: Model = serde_json::from_str(
            r#"{"display_name":"m","provider":"deepseek","model_name":"x","provider_key_id":"pk"}"#,
        )
        .unwrap();
        assert_eq!(
            upstream_base(&model, &pk, "responses", "openai", false).as_deref(),
            Some("https://native.example/v1")
        );
        assert_eq!(
            upstream_base(&model, &pk, "responses", "openai", true).as_deref(),
            Some("https://chat.example/v1")
        );
    }
}
