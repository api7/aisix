//! Counting one request on one resolved target: which upstream API counts
//! it, the body that API is sent, or the local estimate where none does.

use std::borrow::Cow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aisix_core::{Adapter, AisixSnapshot, ApiSurface, Model, ProviderKey, RequestOverrides};
use aisix_gateway::media_fetch::{fetch_urls, Encoding};
use aisix_gateway::{Bridge, BridgeContext, BridgeError, ChatFormat};
use aisix_provider_anthropic::platform::{self, Platform};
use aisix_provider_anthropic::wire::CacheMarkers;
use axum::http::{HeaderName, HeaderValue};
use bytes::Bytes;
use serde_json::Value;

use super::{CountRequest, Payload};
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::gemini;
use crate::messages::ANTHROPIC_VERSION;
use crate::responses_upstream::CountApi;
use crate::state::ProxyState;
use crate::token_estimate::{Estimator, PromptInput};

/// A count, as its caller's endpoint may answer it.
pub(super) enum Answer {
    Tokens(u64),
    /// The upstream's own body, in the wire the caller speaks.
    Body {
        bytes: Bytes,
        content_type: HeaderValue,
    },
}

impl Answer {
    fn json(value: &Value) -> Self {
        Self::Body {
            bytes: value.to_string().into(),
            content_type: HeaderValue::from_static("application/json"),
        }
    }
}

/// What a target resolved to, for the request-metric label set — which has
/// to match what the generation endpoints report (AISIX-Cloud#1234) — and
/// for the terminal `UsageEvent`.
pub(super) struct Counted {
    pub answer: Answer,
    pub provider: String,
    pub upstream_model: String,
    pub provider_key_id: String,
    /// The gateway estimated the count itself and called no upstream.
    pub local: bool,
    pub elapsed: Duration,
}

/// One attempt at counting `request` on `model`.
pub(super) struct Attempt<'a> {
    pub state: &'a ProxyState,
    pub snapshot: &'a AisixSnapshot,
    pub request: &'a CountRequest,
    pub model_name: &'a str,
    pub model: &'a Model,
    pub model_id: &'a str,
    /// The end-to-end deadline: a count never streams.
    pub timeout: Option<Duration>,
    pub request_id: &'a str,
    pub client: &'a ClientContext,
}

/// The upstream API that counts for a provider key whose adapter is not a
/// platform's, and the key as that API is called with it.
enum Vendor<'k> {
    /// Anthropic's `/v1/messages/count_tokens`.
    Anthropic(Box<Cow<'k, ProviderKey>>),
    /// `/v1/responses/input_tokens`.
    Responses(CountApi),
    /// AI Studio's `:countTokens`.
    Gemini(Box<ProviderKey>),
}

/// Who counts for `key`, decided by what the key declares and by the
/// vendor's own API host: an endpoint that only speaks a vendor's protocol
/// need not serve its counting API. `None` when nobody does.
fn vendor<'k>(model: &Model, key: &'k ProviderKey) -> Option<Vendor<'k>> {
    if crate::dispatch::serves_natively_with(model, Some(key), ApiSurface::Messages) {
        return Some(Vendor::Anthropic(Box::new(Cow::Borrowed(key))));
    }
    if matches!(
        key.adapter,
        Some(Adapter::Bedrock | Adapter::Vertex | Adapter::AzureOpenai)
    ) {
        return None;
    }
    let base = |surface| {
        let base = crate::dispatch::configured_base_url(key, surface)?;
        reqwest::Url::parse(&base).ok()
    };
    if let Some(api) =
        base(Some(ApiSurface::Responses)).and_then(|url| url.host_str().and_then(CountApi::of_host))
    {
        return Some(Vendor::Responses(api));
    }
    let serves_gemini = crate::dispatch::serves_natively_with(model, Some(key), ApiSurface::Gemini);
    let mut url = base(serves_gemini.then_some(ApiSurface::Gemini))?;
    match url.host_str()? {
        gemini::native::AI_STUDIO_HOST => {
            // The overrides of a key whose chat goes to the Gemini API are
            // written for it.
            let mut key = match crate::dispatch::chat_upstream(key) {
                crate::dispatch::ChatUpstream::Gemini => key.clone(),
                _ => without_body_overrides(key),
            };
            if crate::dispatch::surface_base(&key, ApiSurface::Gemini).is_none() {
                gemini::native::address_ai_studio(&mut key, &url);
            }
            Some(Vendor::Gemini(Box::new(key)))
        }
        // DeepSeek counts only on its Anthropic-compatible API, which every
        // key of the vendor reaches.
        // <https://api-docs.deepseek.com/guides/anthropic_api>
        "api.deepseek.com" => {
            url.set_path("/anthropic");
            let mut key = without_body_overrides(key);
            key.api_base = Some(url.into());
            key.apis = None;
            Some(Vendor::Anthropic(Box::new(Cow::Owned(key))))
        }
        _ => None,
    }
}

/// `key` for a counting API that speaks another protocol than the one its
/// body overrides are written for.
fn without_body_overrides(key: &ProviderKey) -> ProviderKey {
    let mut key = key.clone();
    if let Some(r) = key.request.as_mut() {
        *r = RequestOverrides {
            default_headers: std::mem::take(&mut r.default_headers),
            literal_headers: std::mem::take(&mut r.literal_headers),
            forward_client_headers: std::mem::take(&mut r.forward_client_headers),
            ..Default::default()
        };
    }
    key
}

/// The base URL a count for this model is sent to, for the span's upstream
/// facts. `None` when the gateway estimates it. Not for a platform adapter,
/// whose URL is no function of the key alone.
pub(crate) fn upstream_base(
    model: &Model,
    key: &ProviderKey,
    inbound_protocol: &str,
) -> Option<String> {
    if inbound_protocol == "gemini"
        && crate::dispatch::serves_natively_with(model, Some(key), ApiSurface::Gemini)
    {
        return crate::dispatch::configured_base_url(key, Some(ApiSurface::Gemini));
    }
    match vendor(model, key)? {
        Vendor::Anthropic(key) => {
            crate::dispatch::configured_base_url(&key, Some(ApiSurface::Messages))
        }
        Vendor::Responses(_) => {
            crate::dispatch::configured_base_url(key, Some(ApiSurface::Responses))
        }
        Vendor::Gemini(key) => crate::dispatch::configured_base_url(&key, Some(ApiSurface::Gemini)),
    }
}

enum Counter<'k> {
    Vendor(Vendor<'k>),
    /// Claude on a platform, on the platform's own token-counting API.
    PlatformClaude(Arc<dyn Bridge>),
    /// Any other Bedrock model.
    Bedrock(Arc<dyn Bridge>),
    /// A Gemini model: on the caller's own key, or on Vertex AI.
    Gemini(Option<Arc<dyn Bridge>>),
    Local,
}

impl Attempt<'_> {
    pub(super) async fn count(&self) -> Result<Counted, ProxyError> {
        let started = Instant::now();
        // The order `/v1/responses` checks its target in.
        if matches!(self.request.payload, Payload::Responses(_)) {
            self.require_provider()?;
        }
        let pk = crate::dispatch::resolve_provider_key(self.snapshot, self.model)?;
        let counter = self.counter(&pk.value)?;
        let upstream_model = crate::dispatch::require_upstream_model(self.model)?.to_string();
        let local = matches!(counter, Counter::Local);
        let answer = if local {
            crate::attribution::note_attempt_answered_locally();
            Answer::Tokens(self.estimate(&pk.id, &pk.value, &upstream_model).await?)
        } else {
            // Cooldown and health are generation's: a counting API fails and
            // recovers on its own.
            self.count_upstream(counter, &pk.id, &pk.value).await?
        };
        Ok(Counted {
            answer,
            // The target model's own vendor id, as every other endpoint
            // labels it.
            provider: self
                .model
                .provider
                .as_deref()
                .unwrap_or("unknown")
                .to_ascii_lowercase(),
            upstream_model,
            provider_key_id: pk.id.clone(),
            local,
            elapsed: started.elapsed(),
        })
    }

    fn require_provider(&self) -> Result<(), ProxyError> {
        if self.model.provider.is_some() {
            return Ok(());
        }
        Err(ProxyError::InvalidRequest(format!(
            "model `{}` has no provider prefix",
            self.model_name
        )))
    }

    /// Whether this target is a model platform's, whose token-counting API
    /// may refuse a model or region its generation routes serve: Claude on
    /// Vertex AI, or any Bedrock model.
    pub(super) fn platform_may_not_count(&self) -> bool {
        crate::dispatch::anthropic_platform_bridge(&self.state.hub, self.snapshot, self.model)
            .is_some()
            || self
                .model
                .provider_key_id
                .as_deref()
                .and_then(|id| self.snapshot.provider_keys.get_by_id(id))
                .is_some_and(|pk| pk.value.adapter == Some(Adapter::Bedrock))
    }

    /// Who counts this request on this target, or the refusal its
    /// generation endpoint gives the target.
    fn counter<'k>(&self, key: &'k ProviderKey) -> Result<Counter<'k>, ProxyError> {
        use crate::chat::ChatTarget;
        let model = self.model;
        let native = match &self.request.payload {
            Payload::Gemini(_) => {
                crate::dispatch::require_provider(model)?;
                match ChatTarget::resolve(self.state, model, key, Some(&self.request.body)) {
                    None => return Err(ProxyError::ProviderUnavailable),
                    Some(ChatTarget::Gemini { platform, .. }) => {
                        return Ok(Counter::Gemini(platform))
                    }
                    Some(ChatTarget::Bridge(_)) => true,
                }
            }
            payload => {
                if let Some(bridge) = crate::dispatch::anthropic_platform_bridge(
                    &self.state.hub,
                    self.snapshot,
                    model,
                ) {
                    return Ok(Counter::PlatformClaude(bridge));
                }
                match payload {
                    Payload::Responses(_) => crate::dispatch::responses_served_natively_with(
                        model,
                        Some(key),
                        aisix_gateway::tool_calls::responses_declares_additional_tools(
                            &self.request.body,
                        ),
                    ),
                    _ => crate::dispatch::serves_natively_with(
                        model,
                        Some(key),
                        ApiSurface::Messages,
                    ),
                }
            }
        };
        let bridge = crate::dispatch::resolve_chat_bridge(&self.state.hub, key);
        if !native {
            self.require_provider()?;
            if bridge.is_none() {
                return Err(ProxyError::ProviderUnavailable);
            }
        }
        if let Some(vendor) = vendor(model, key) {
            return Ok(Counter::Vendor(vendor));
        }
        Ok(match (key.adapter, bridge) {
            (Some(Adapter::Bedrock), Some(bridge)) => Counter::Bedrock(bridge),
            (Some(Adapter::Vertex), Some(bridge))
                if model
                    .upstream_model()
                    .is_some_and(|m| bridge.serves_gemini_generate_content(m)) =>
            {
                Counter::Gemini(Some(bridge))
            }
            _ => Counter::Local,
        })
    }

    async fn count_upstream(
        &self,
        counter: Counter<'_>,
        pk_id: &str,
        key: &ProviderKey,
    ) -> Result<Answer, ProxyError> {
        match counter {
            Counter::Vendor(Vendor::Anthropic(mut counted)) => {
                // A Messages API the key declares itself gets the headers
                // `/v1/messages` sends it.
                let client = match counted.as_mut() {
                    Cow::Owned(counted) => self.keep_one_credential(key, counted, "x-api-key"),
                    Cow::Borrowed(_) => None,
                };
                self.with_client(client.as_ref().unwrap_or(self.client))
                    .count_anthropic(pk_id, &counted)
                    .await
            }
            Counter::Vendor(Vendor::Responses(api)) => {
                let ctx = self.ctx(pk_id, key.clone());
                let native = crate::dispatch::responses_served_natively_with(
                    self.model,
                    Some(key),
                    self.request.additional_tools(),
                );
                let tokens =
                    if let (Payload::Responses(affinity), true) = (&self.request.payload, native) {
                        let readable = affinity.body_for_target(
                            self.snapshot,
                            &self.request.body,
                            self.model_id,
                            Some(pk_id),
                        );
                        let body = readable.as_ref().unwrap_or(&self.request.body);
                        let stripped = crate::responses_affinity::strip_state_envelopes(body);
                        let body = stripped.as_ref().unwrap_or(body);
                        let body = crate::effort_mapping::responses_request(body, self.model);
                        api.count_native(&body, &ctx).await
                    } else {
                        api.count_chat(Cow::Owned(self.chat(&ctx)?), &ctx).await
                    };
                Ok(Answer::Tokens(tokens.map_err(ProxyError::Bridge)?))
            }
            Counter::Vendor(Vendor::Gemini(mut counted)) => {
                let client = self.keep_one_credential(key, &mut counted, "x-goog-api-key");
                self.with_client(client.as_ref().unwrap_or(self.client))
                    .count_gemini(pk_id, *counted, None)
                    .await
            }
            Counter::Gemini(platform) => {
                self.count_gemini(pk_id, key.clone(), platform.as_deref())
                    .await
            }
            Counter::PlatformClaude(bridge) => {
                self.count_platform_claude(&*bridge, pk_id, key).await
            }
            Counter::Bedrock(bridge) => {
                let ctx = self.ctx(pk_id, key.clone());
                bridge
                    .count_chat_tokens(Cow::Owned(self.chat(&ctx)?), &ctx)
                    .await
                    .map(Answer::Tokens)
                    .map_err(ProxyError::Bridge)
            }
            Counter::Local => unreachable!("the caller estimates"),
        }
    }

    fn ctx(&self, pk_id: &str, key: ProviderKey) -> BridgeContext {
        // A cache marker changes no count, and not every counting API takes
        // one.
        let mut model = self.model.clone();
        model.auto_prompt_caching = None;
        let ctx = crate::dispatch::bridge_ctx(
            self.request_id,
            self.model_id,
            Arc::new(model),
            pk_id,
            Arc::new(key),
            Some(self.client),
        );
        match self.timeout {
            Some(deadline) => ctx.with_deadline(deadline),
            None => ctx,
        }
    }

    /// The request in the chat form its generation endpoint translates it
    /// to for a target that does not speak the caller's protocol.
    fn chat(&self, ctx: &BridgeContext) -> Result<ChatFormat, ProxyError> {
        let pk_id = &ctx.provider_key_id;
        let envelope_key = crate::job_ids::envelope_key(self.state, self.snapshot);
        match &self.request.payload {
            Payload::Messages => {
                let body =
                    aisix_provider_anthropic::strip_billing_header_attribution(&self.request.body);
                let (body, mapped_effort) =
                    crate::effort_mapping::anthropic_request(&body, self.model);
                crate::messages::inbound_chat(
                    &body,
                    mapped_effort,
                    CacheMarkers::Drop,
                    aisix_provider_anthropic::EnvelopeReplay {
                        key: envelope_key.as_ref(),
                        provider_key: pk_id,
                    },
                    self.model_name,
                )
            }
            Payload::Responses(affinity) => {
                let readable = affinity.body_for_target(
                    self.snapshot,
                    &self.request.body,
                    self.model_id,
                    Some(pk_id),
                );
                crate::responses::inbound_chat(
                    self.model_name,
                    readable.as_ref().unwrap_or(&self.request.body),
                    self.model,
                    pk_id,
                    envelope_key.as_ref(),
                )
            }
            Payload::Gemini(chat) if chat.messages.is_empty() => {
                Err(ProxyError::Bridge(BridgeError::InvalidRequest(
                    "contents has no messages representable in Chat Completions".into(),
                )))
            }
            Payload::Gemini(chat) => Ok(crate::chat::upstream_chat_request(chat, ctx).into_owned()),
        }
    }

    /// The gateway's own estimate, over the inbound body. A body the
    /// generation endpoint cannot translate is refused as it refuses it.
    async fn estimate(
        &self,
        pk_id: &str,
        key: &ProviderKey,
        upstream_model: &str,
    ) -> Result<u64, ProxyError> {
        let body = &self.request.body;
        let input = match &self.request.payload {
            Payload::Messages => {
                self.chat(&self.ctx(pk_id, key.clone()))?;
                PromptInput::Anthropic(
                    aisix_provider_anthropic::strip_billing_header_attribution(body).into_owned(),
                )
            }
            Payload::Responses(_) => PromptInput::Responses(body.clone()),
            Payload::Gemini(_) => {
                PromptInput::Chat(Box::new(self.chat(&self.ctx(pk_id, key.clone()))?))
            }
        };
        let estimator = Estimator::new(upstream_model, input);
        Ok(estimator.count_prompt_pooled().await.into())
    }

    /// Leave the credential generation uses, and no other, on `counted`: `key`
    /// addressed to a vendor's counting API that reads it from `slot` where
    /// generation sends `authorization`. A generation request to `key` may
    /// carry the caller's own `authorization` in place of the key's secret;
    /// that value moves to `slot`, for `counted` to forward.
    fn keep_one_credential(
        &self,
        key: &ProviderKey,
        counted: &mut ProviderKey,
        slot: &'static str,
    ) -> Option<ClientContext> {
        let surface = self.request.credential_surface();
        if surface.slot(self.model, key) != Some("authorization") {
            return None;
        }
        let request = counted.request.get_or_insert_default();
        // In generation the credential shadows a static header of its name.
        request
            .default_headers
            .retain(|name, _| !name.eq_ignore_ascii_case("authorization"));
        let ctx = aisix_gateway::UpstreamHeaderContext::from_overrides(key.request.as_ref())
            .with_client_headers(&self.client.headers);
        if !aisix_gateway::ForwardedClientHeaders::resolve(&ctx).claims("authorization") {
            return None;
        }
        request
            .forward_client_headers
            .retain(|name| !name.eq_ignore_ascii_case(slot));
        let mut client = self.client.clone();
        let headers = Arc::make_mut(&mut client.headers);
        let sent = headers.remove(axum::http::header::AUTHORIZATION)?;
        let secret = match sent.as_bytes().split_at_checked(7) {
            Some((scheme, token)) if scheme.eq_ignore_ascii_case(b"bearer ") => token.trim_ascii(),
            _ => sent.as_bytes(),
        };
        headers.insert(slot, HeaderValue::from_bytes(secret).ok()?);
        request.forward_client_headers.push(slot.to_string());
        Some(client)
    }

    fn with_client<'c>(&'c self, client: &'c ClientContext) -> Attempt<'c> {
        Attempt { client, ..*self }
    }

    async fn count_gemini(
        &self,
        pk_id: &str,
        key: ProviderKey,
        platform: Option<&dyn Bridge>,
    ) -> Result<Answer, ProxyError> {
        let ctx = self.ctx(pk_id, key);
        if let Payload::Gemini(_) = &self.request.payload {
            let body = gemini::with_model_effort(&self.request.body, self.model);
            return gemini::native::count(&ctx, &body, platform)
                .await
                .map(|answer| Answer::json(&answer))
                .map_err(ProxyError::Bridge);
        }
        gemini::native::count_chat(Cow::Owned(self.chat(&ctx)?), &ctx, platform)
            .await
            .map(Answer::Tokens)
            .map_err(ProxyError::Bridge)
    }

    /// Claude on Bedrock or Vertex AI: the caller's Messages body with the
    /// rewrites `/v1/messages` gives that target, or the Messages body the
    /// request converts to.
    async fn count_platform_claude(
        &self,
        bridge: &dyn Bridge,
        pk_id: &str,
        key: &ProviderKey,
    ) -> Result<Answer, ProxyError> {
        let ctx = self.ctx(pk_id, key.clone());
        let messages = matches!(self.request.payload, Payload::Messages);
        let mut charged = Cow::Borrowed(&ctx);
        let mut outbound = if messages {
            let body = crate::dispatch::replay_native_envelopes(
                self.state,
                self.snapshot,
                self.model,
                true,
                &self.request.body,
            );
            let body = aisix_provider_anthropic::strip_billing_header_attribution(&body);
            let body = aisix_provider_anthropic::claude_history(&body);
            let (body, _) = crate::effort_mapping::anthropic_request(&body, self.model);
            let mut body = body.into_owned();
            if let Some(messages) = body.get_mut("messages") {
                aisix_gateway::tool_calls::strip_thought_signatures_in_body(messages);
            }
            body
        } else {
            let name = match key.adapter {
                Some(Adapter::Vertex) => "Claude on Vertex AI",
                _ => "Claude on Amazon Bedrock",
            };
            let (body, left) = self.converted_messages_body(&ctx, Some(name)).await?;
            charged = left;
            body
        };
        // The platform bridge applies `drop_params` again after its own
        // shaping.
        if let (true, Some(r)) = (messages, key.request.as_ref()) {
            aisix_provider_openai::overrides::apply_request_body_overrides(&mut outbound, r);
        }
        if messages {
            let fetched = fetch_urls(platform::media_urls(&outbound), &ctx, Encoding::Base64)
                .await
                .map_err(ProxyError::Bridge)?;
            let platform = match key.adapter {
                Some(Adapter::Vertex) => Platform::Vertex,
                _ => Platform::Bedrock,
            };
            platform::inline_media(&mut outbound, platform, &fetched)
                .map_err(|e| ProxyError::Bridge(BridgeError::InvalidRequest(e)))?;
            charged = fetched.charge(&ctx);
        }
        let counted = bridge
            .anthropic_count_tokens(outbound, &charged)
            .await
            .map_err(ProxyError::Bridge)?;
        if messages {
            Ok(Answer::json(&counted))
        } else {
            input_tokens(&counted)
        }
    }

    /// The Messages body this request converts to, with the provider key's
    /// overrides, and `ctx` less the time spent downloading its media. They are written for generation too, so the fields a count
    /// does not take go last.
    async fn converted_messages_body<'c>(
        &self,
        ctx: &'c BridgeContext,
        platform: Option<&'static str>,
    ) -> Result<(Value, Cow<'c, BridgeContext>), ProxyError> {
        let chat = Cow::Owned(self.chat(ctx)?);
        let (mut body, charged) = aisix_provider_anthropic::count_tokens_body(chat, ctx, platform)
            .await
            .map_err(ProxyError::Bridge)?;
        if let Some(r) = ctx.provider_key.request.as_ref() {
            aisix_provider_openai::overrides::apply_request_body_overrides(&mut body, r);
        }
        // Bedrock takes the betas a request relies on in its body, and
        // refuses the ones it does not know.
        let betas = body
            .as_object_mut()
            .filter(|_| ctx.provider_key.adapter == Some(Adapter::Bedrock))
            .and_then(|fields| {
                aisix_provider_anthropic::platform::retain_bedrock_betas(fields);
                fields.shift_remove("anthropic_beta")
            });
        aisix_provider_anthropic::retain_counted_fields(&mut body);
        if let Some(betas) = betas {
            body["anthropic_beta"] = betas;
        }
        Ok((body, charged))
    }

    /// An Anthropic-protocol upstream's own count_tokens route. It is a
    /// sub-route of `/v1/messages` and rides the same declaration, so it
    /// resolves against that surface's own base when the Provider Key names
    /// one and against `api_base` otherwise.
    async fn count_anthropic(&self, pk_id: &str, key: &ProviderKey) -> Result<Answer, ProxyError> {
        crate::attribution::note_egress_protocol(
            self.model_id,
            pk_id,
            Adapter::Anthropic.wire_protocol(),
        );
        let api_key = crate::dispatch::require_api_key(key, self.model)?;
        let messages = matches!(self.request.payload, Payload::Messages);
        let mut beta = None;
        let mut timeout = self.timeout;
        let body = if messages {
            self.native_messages_body(key)?
        } else {
            // The conversion reads the upstream's address off `api_base`.
            let mut addressed = key.clone();
            addressed.api_base = Some(crate::dispatch::resolve_base_url_for(
                key,
                ApiSurface::Messages,
            )?);
            let ctx = self.ctx(pk_id, addressed);
            let (converted, charged) = self.converted_messages_body(&ctx, None).await?;
            timeout = charged.deadline;
            beta = converted
                .as_object()
                .and_then(aisix_provider_anthropic::platform::thinking_binding_beta);
            crate::util::outbound_json(&converted)?
        };

        // `build_anthropic_url` tolerates an api_base with or without `/v1`
        // (the Anthropic dashboard placeholder and copy-pasted full URLs
        // both resolve to `…/v1/messages/count_tokens`).
        let url = aisix_gateway::url_cache::cached_endpoint_url(
            pk_id,
            "proxy/messages/count_tokens",
            // Every resolve_base_url_for input (#1017) via the shared constructor.
            &crate::dispatch::pk_surface_url_fingerprint(key, ApiSurface::Messages),
            || {
                let base = crate::dispatch::resolve_base_url_for(key, ApiSurface::Messages)?;
                Ok::<_, ProxyError>(crate::dispatch::build_anthropic_url(
                    &base,
                    "/messages/count_tokens",
                ))
            },
        )?;

        // The bridge-owned headers go in first; `apply_request_headers`
        // skips keys already present and the reserved auth-header blacklist
        // (`x-api-key`), so neither operator defaults nor allowlisted client
        // headers can clobber auth here (ai-gateway#337). Anthropic auth
        // shape: `x-api-key` + `anthropic-version`, NOT `Authorization`.
        let config = |e: String| ProxyError::Bridge(BridgeError::Config(e));
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            HeaderName::from_static("x-api-key"),
            HeaderValue::from_str(api_key)
                .map_err(|e| config(format!("api key contains invalid header chars: {e}")))?,
        );
        headers.insert(
            HeaderName::from_static("anthropic-version"),
            HeaderValue::from_static(ANTHROPIC_VERSION),
        );
        headers.insert(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        headers.insert(
            HeaderName::from_static("x-aisix-request-id"),
            HeaderValue::from_str(self.request_id)
                .map_err(|e| config(format!("request_id contains invalid header chars: {e}")))?,
        );
        aisix_gateway::apply_request_headers(
            &mut headers,
            &crate::dispatch::upstream_header_ctx(
                key,
                pk_id,
                self.model,
                self.model_id,
                self.client,
            ),
            "x-api-key",
        );
        if messages {
            crate::messages::forward_client_anthropic_beta(&mut headers, self.client);
        }
        if let Some(beta) = beta {
            aisix_provider_anthropic::platform::add_header_beta(&mut headers, beta);
        }

        let client = crate::http_client::client_for(key.upstream_connection().as_ref());
        let mut req = url.post_on(&client).headers(headers).body(body);
        // #554: a count is non-streaming; apply the E2E request timeout.
        if let Some(d) = timeout {
            req = req.timeout(d);
        }
        let send_started = Instant::now();
        let resp = req.send().await.map_err(|e| {
            ProxyError::Bridge(crate::dispatch::reqwest_error_to_bridge(&e, send_started))
        })?;
        let resp = aisix_gateway::tap_upstream_response(resp);
        let status = resp.status();
        if !status.is_success() {
            return Err(ProxyError::Bridge(
                aisix_provider_anthropic::map_http_error(status, resp).await,
            ));
        }
        let content_type = resp
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .cloned()
            .unwrap_or_else(|| HeaderValue::from_static("application/json"));
        let bytes = aisix_gateway::upstream_body(resp).await.map_err(|e| {
            ProxyError::Bridge(aisix_gateway::upstream_body_read_error(&e, send_started))
        })?;
        if let Some(err) = aisix_gateway::in_band_error_body(&bytes)
            .as_ref()
            .and_then(aisix_provider_anthropic::wire::body_in_band_error)
        {
            return Err(ProxyError::Bridge(err));
        }
        if messages {
            return Ok(Answer::Body {
                bytes,
                content_type,
            });
        }
        let counted: Value = serde_json::from_slice(&bytes).map_err(|e| {
            ProxyError::Bridge(BridgeError::upstream_json_decode("token count answer", &e))
        })?;
        input_tokens(&counted)
    }

    /// The caller's Messages body as `/v1/messages` would forward it to this
    /// target, so the count is the count for that request.
    fn native_messages_body(&self, key: &ProviderKey) -> Result<Bytes, ProxyError> {
        let upstream_model = crate::dispatch::require_upstream_model(self.model)?;
        let body = crate::dispatch::replay_native_envelopes(
            self.state,
            self.snapshot,
            self.model,
            false,
            &self.request.body,
        );
        let body = if crate::dispatch::is_first_party_anthropic(self.snapshot, self.model) {
            aisix_provider_anthropic::claude_history(&body)
        } else {
            aisix_provider_anthropic::strip_billing_header_attribution(&body)
        };
        // The upstream reads the mapped effort itself, so the mapping
        // outcome a translation needs has no consumer here.
        let (mapped, _) = crate::effort_mapping::anthropic_request(body.as_ref(), self.model);
        let body = match mapped {
            Cow::Owned(mapped) => Cow::Owned(mapped),
            Cow::Borrowed(_) => body,
        };
        let only_model_renamed = match &body {
            Cow::Borrowed(body) => crate::util::model_only_fields(body, key, Some("messages")),
            _ => None,
        };
        if let Some(fields) = only_model_renamed {
            return crate::util::outbound_json(&crate::util::ModelRenamed {
                fields,
                model: upstream_model,
            });
        }
        let mut body = body.into_owned();
        if let Some(m) = body.get_mut("model") {
            *m = Value::String(upstream_model.to_owned());
        }
        // A Gemini thought signature riding in a tool id is for Gemini only.
        if let Some(messages) = body.get_mut("messages") {
            aisix_gateway::tool_calls::strip_thought_signatures_in_body(messages);
        }
        if let Some(r) = key.request.as_ref() {
            aisix_provider_openai::overrides::apply_request_body_overrides(&mut body, r);
        }
        crate::util::outbound_json(&body)
    }
}

fn input_tokens(counted: &Value) -> Result<Answer, ProxyError> {
    counted
        .get("input_tokens")
        .and_then(Value::as_u64)
        .map(Answer::Tokens)
        .ok_or_else(|| {
            ProxyError::Bridge(BridgeError::UpstreamDecode(
                "token count answer carries no input_tokens".into(),
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_read_from_a_secret_store_stays_literal() {
        let mut key: ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "k",
            "api_key": "sk",
            "request": {
                "default_headers": {"x-auth": "p${w"},
                "default_body_fields": {"a": 1},
            },
        }))
        .unwrap();
        let literal: std::collections::HashSet<_> = ["x-auth".to_owned()].into();
        key.request.as_mut().unwrap().literal_headers = literal.clone();
        let request = without_body_overrides(&key).request.unwrap();
        assert_eq!(request.default_headers["x-auth"], "p${w");
        assert_eq!(request.literal_headers, literal);
        assert!(request.default_body_fields.is_empty());
    }
}
