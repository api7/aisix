use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aisix_core::AisixSnapshot;
use aisix_gateway::headroom::{self, Compression, IntermediateRound, Observer, Policy, Wire};
use aisix_gateway::{chat::UsageStats, BridgeError};
use aisix_ratelimit::MultiReservation;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::attribution::{InternalCall, RequestAttribution, Resolved};
use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::quota::{RedriveQuota, TargetGate};
use crate::request_metrics::{self, Caller, Upstream};
use crate::token_estimate::{self, CancelledUsage, Estimator, PromptInput, RateCommit};
use crate::ProxyState;

/// The guardrail that has this request compressed, which it is charged for
/// from here on. An error when that much is not to be had.
pub(crate) fn policy(
    chain: &aisix_guardrails::GuardrailChain,
    client: &ClientContext,
) -> Result<Option<Arc<Policy>>, ProxyError> {
    if client
        .headers
        .get("x-headroom-bypass")
        .and_then(|h| h.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        return Ok(None);
    }
    let policy = chain.headroom().cloned();
    if policy.is_some() {
        crate::json_admission::admit_compression()?;
    }
    Ok(policy)
}

pub(crate) struct Attempt<'a> {
    pub state: &'a ProxyState,
    pub snapshot: &'a AisixSnapshot,
    pub client: &'a ClientContext,
    pub auth: &'a AuthenticatedKey,
    pub target_gate: &'a TargetGate<'a>,
    pub model: &'a aisix_core::Model,
    pub model_id: &'a str,
    pub provider_key_id: &'a str,
    pub reservations: [Option<&'a MultiReservation>; 2],
    pub streaming: bool,
}

impl Attempt<'_> {
    pub(crate) fn bind(&self, policy: Option<&Arc<Policy>>) -> Option<Arc<AttemptObserver>> {
        let policy = policy?;
        let attribution = crate::attribution::handle();
        if let Some(attribution) = &attribution {
            attribution.set_headroom_prompt(None);
        }
        Some(Arc::new(AttemptObserver {
            policy: Arc::clone(policy),
            state: self.state.clone(),
            attribution,
            model_id: self.model_id.to_owned(),
            provider_key_id: self.provider_key_id.to_owned(),
            client: self.client.clone(),
            caller: Caller::from_api_key_id(self.snapshot, &self.client.caller.api_key_id),
            rate: RateCommit::new(&self.state.limiter, self.reservations, committed_tokens),
            redrive_quota: (!self.streaming).then(|| {
                self.target_gate.redrive_quota(
                    self.state,
                    self.snapshot,
                    self.auth,
                    self.model,
                    self.model_id,
                    self.client,
                )
            }),
            streaming: self.streaming,
        }))
    }
}

pub(crate) async fn scope<T>(
    attempt: Option<Arc<AttemptObserver>>,
    work: impl Future<Output = T>,
) -> T {
    match attempt {
        Some(observer) => {
            let policy = Arc::clone(&observer.policy);
            let streaming = observer.streaming;
            headroom::scope(policy, observer, streaming, work).await
        }
        None => work.await,
    }
}

pub(crate) struct AttemptObserver {
    policy: Arc<Policy>,
    state: ProxyState,
    attribution: Option<Arc<RequestAttribution>>,
    model_id: String,
    provider_key_id: String,
    client: ClientContext,
    caller: request_metrics::Owned,
    rate: Option<RateCommit>,
    redrive_quota: Option<RedriveQuota>,
    streaming: bool,
}

#[async_trait::async_trait]
impl Observer for AttemptObserver {
    fn compression_started(&self) {
        if let Some(attribution) = &self.attribution {
            attribution.note_headroom_compression();
        }
    }

    fn outbound(&self, wire: Wire, body: bytes::Bytes) {
        if let Some(attribution) = &self.attribution {
            attribution.set_headroom_prompt(wire_prompt(wire, body));
        }
    }

    async fn admit_redrive(&self) -> Result<(), BridgeError> {
        match &self.redrive_quota {
            Some(quota) => quota.reserve(&self.state).await,
            None => Ok(()),
        }
    }

    fn compressed(&self, elapsed: Duration, stats: Option<Compression>) {
        self.state
            .metrics
            .record_guardrail_execution(&aisix_core::GuardrailExecution {
                guardrail_name: &self.policy.name,
                kind: "headroom",
                phase: "input",
                result: if stats.is_some() {
                    "compressed"
                } else {
                    "error"
                },
                error_type: stats.is_none().then_some("headroom_unavailable"),
                elapsed,
            });
        if let Some(stats) = stats {
            self.state
                .metrics
                .record_headroom_tokens(stats.before, stats.after, stats.saved);
        } else if let Some(attribution) = &self.attribution {
            attribution.headroom_compression_failed();
        }
    }

    async fn intermediate(&self, round: IntermediateRound<'_>) {
        let target = self.target();
        let usage = read_usage(round.wire, round.response).unwrap_or_default();
        let accounting =
            if let Some((est, output)) = estimate_input(&round, &target.upstream_model, &usage) {
                let filled = token_estimate::fill_missing_pooled(
                    est,
                    usage.reported_prompt_tokens(),
                    usage.reported_completion_tokens(),
                    output,
                )
                .await;
                filled_accounting(usage, filled)
            } else {
                CancelledUsage {
                    usage,
                    ..Default::default()
                }
            };
        self.record(round, target, accounting);
    }

    fn intermediate_on_drop(&self, round: IntermediateRound<'_>) {
        let target = self.target();
        let usage = read_usage(round.wire, round.response).unwrap_or_default();
        let accounting =
            if let Some((est, output)) = estimate_input(&round, &target.upstream_model, &usage) {
                let filled = token_estimate::fill_missing(
                    &est,
                    usage.reported_prompt_tokens(),
                    usage.reported_completion_tokens(),
                    output.as_deref(),
                );
                filled_accounting(usage, filled)
            } else {
                CancelledUsage {
                    usage,
                    ..Default::default()
                }
            };
        self.record(round, target, accounting);
    }
}

impl AttemptObserver {
    fn target(&self) -> Resolved {
        self.attribution
            .as_ref()
            .map_or_else(Resolved::default, |a| a.get())
    }

    fn record(&self, round: IntermediateRound<'_>, target: Resolved, accounting: CancelledUsage) {
        let usage = &accounting.usage;
        let status_code = 200;
        crate::attempt::RoutingTelemetry::record_deployment(
            &self.state,
            &self.model_id,
            status_code,
        );
        let pk = crate::usage_attr::ResolvedPk::resolve(
            &self.state.snapshot.load(),
            &self.provider_key_id,
        );
        request_metrics::record_usage(
            &self.state,
            self.client.endpoint,
            self.caller.as_caller(),
            Upstream {
                provider: &target.provider,
                model: &target.requested_model,
                upstream_model: &target.upstream_model,
                pk: pk.labels(),
                ..Default::default()
            },
            request_metrics::Tokens {
                input: usage.prompt_tokens,
                output: usage.completion_tokens,
                total: committed_tokens(usage).min(u64::from(u32::MAX)) as u32,
                cached: usage.cached_prompt_tokens,
                cache_read: usage.cache_read_tokens,
                cache_creation: usage.cache_creation_tokens,
                client_type: self.client.client_type(),
            },
        );
        if let Some(rate) = &self.rate {
            rate.commit(&accounting);
        }
        if let Some(attribution) = &self.attribution {
            let operation = crate::operation::surface_for_endpoint(self.client.endpoint)
                .unwrap_or(crate::operation::CHAT)
                .operation;
            let request_id = crate::usage_attr::provider_response_id(round.response);
            let request_id = if request_id.is_empty() {
                crate::usage_attr::sanitize_provider_response_id(
                    round
                        .headers
                        .get("x-request-id")
                        .or_else(|| round.headers.get("request-id"))
                        .and_then(|value| value.to_str().ok())
                        .unwrap_or_default(),
                )
            } else {
                request_id
            };
            let service_tier = match round.wire {
                Wire::Messages => {
                    aisix_gateway::chat::anthropic_usage_service_tier(&round.response["usage"])
                }
                _ => round.response["service_tier"].as_str().map(str::to_owned),
            }
            .map(crate::chat::sanitize_tag)
            .filter(|value| !value.is_empty());
            attribution.record_headroom_call(
                InternalCall {
                    purpose: Some(aisix_obs::InternalCallPurpose::HeadroomRedrive),
                    operation,
                    model_id: self.model_id.clone(),
                    model_name: target.requested_model,
                    provider_key_id: self.provider_key_id.clone(),
                    dispatched: true,
                    caller_credential: attribution.used_caller_credential(),
                    completed_at: aisix_obs::UsageEvent::occurred_at_now(),
                    status_code,
                    latency_ms: crate::attempt::measured_ms(round.elapsed),
                    settled_at: Some(Instant::now()),
                    provider_request_id: request_id,
                    provider_model_version: round.response["model"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned(),
                    ..Default::default()
                },
                crate::attribution::HeadroomCallUsage {
                    accounting,
                    requested_model_id: target.requested_model_id,
                    route_target_model_id: target.route_target_model_id,
                    service_tier,
                },
            );
        }
    }
}

fn estimate_input(
    round: &IntermediateRound<'_>,
    model: &str,
    usage: &UsageStats,
) -> Option<(Estimator, Option<String>)> {
    let missing_prompt = usage.reported_prompt_tokens().is_none();
    let output = usage
        .reported_completion_tokens()
        .is_none()
        .then(|| match round.wire {
            Wire::Chat => aisix_provider_openai::wire::OpenAiResponse::deserialize(round.response)
                .ok()
                .map(aisix_provider_openai::wire::response_into_chat_response)
                .map(|answer| crate::chat::estimation_output_text(&answer))
                .unwrap_or_default(),
            Wire::Messages => crate::messages::anthropic_estimation_output_text(round.response),
            Wire::Responses => crate::responses::responses_output_text(round.response),
            Wire::Gemini | Wire::Converse => String::new(),
        })
        .filter(|text| !text.is_empty());
    if !missing_prompt && output.is_none() {
        return None;
    }
    let wire = if missing_prompt {
        bytes::Bytes::copy_from_slice(round.request)
    } else {
        bytes::Bytes::new()
    };
    let prompt = wire_prompt(round.wire, wire)?;
    Some((Estimator::new(model, prompt), output))
}

fn wire_prompt(wire: Wire, bytes: bytes::Bytes) -> Option<PromptInput> {
    Some(match wire {
        Wire::Chat => PromptInput::ChatWire(bytes),
        Wire::Messages => PromptInput::AnthropicWire(bytes),
        Wire::Responses => PromptInput::ResponsesWire(bytes),
        Wire::Gemini | Wire::Converse => return None,
    })
}

pub(crate) fn final_prompt(fallback: impl FnOnce() -> PromptInput) -> PromptInput {
    crate::attribution::take_headroom_prompt().unwrap_or_else(fallback)
}

fn filled_accounting(usage: UsageStats, filled: token_estimate::Filled) -> CancelledUsage {
    let mut accounting = CancelledUsage::filled(usage, filled, None);
    if filled.estimated {
        accounting.usage.total_tokens = filled
            .prompt_tokens
            .saturating_add(filled.completion_tokens);
    }
    accounting
}

fn committed_tokens(usage: &UsageStats) -> u64 {
    u64::from(usage.upstream_total_tokens).max(crate::usage_attr::total_tokens_with_cache(
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cache_creation_tokens,
        usage.cache_read_tokens,
    ))
}

fn read_usage(wire: Wire, body: &Value) -> Option<UsageStats> {
    match wire {
        Wire::Chat => {
            let parsed = serde_json::from_value(body.get("usage")?.clone()).ok()?;
            Some(aisix_provider_openai::wire::into_usage(parsed))
        }
        Wire::Messages => crate::messages::anthropic_usage_stats(body),
        Wire::Responses => {
            let mut usage = crate::responses::response_usage_with_partial_counts(body)?;
            if usage.upstream_total_tokens > 0 {
                usage.total_tokens = usage.upstream_total_tokens;
            }
            Some(usage)
        }
        Wire::Gemini | Wire::Converse => None,
    }
}

pub(crate) fn add_wire_usage(wire: Wire, body: &mut Value) {
    if !headroom::is_active() {
        return;
    }
    let Some(extra) = crate::attribution::headroom_usage() else {
        return;
    };
    let total = combine_client_usage(&read_usage(wire, body).unwrap_or_default(), &extra);
    if !body["usage"].is_object() {
        body["usage"] = json!({});
    }
    let usage = &mut body["usage"];
    match wire {
        Wire::Messages => {
            usage["input_tokens"] = json!(total.anthropic_input_tokens());
            usage["output_tokens"] = json!(total.completion_tokens);
            if total.anthropic_cache_read_input_tokens() != 0 {
                usage["cache_read_input_tokens"] = json!(total.anthropic_cache_read_input_tokens());
            }
            if total.anthropic_cache_creation_input_tokens() != 0 {
                usage["cache_creation_input_tokens"] =
                    json!(total.anthropic_cache_creation_input_tokens());
            }
            let details = total.cache_creation_ttl.anthropic_details();
            if !details.is_empty() {
                if let Some(existing) = usage["cache_creation"].as_object_mut() {
                    existing.extend(details);
                } else {
                    usage["cache_creation"] = Value::Object(details);
                }
            }
        }
        Wire::Responses => {
            usage["input_tokens"] = json!(total.openai_prompt_tokens());
            usage["output_tokens"] = json!(total.completion_tokens);
            usage["total_tokens"] = json!(total.openai_total_tokens());
            if total.openai_cached_tokens() != 0 {
                usage["input_tokens_details"]["cached_tokens"] =
                    json!(total.openai_cached_tokens());
            }
            if total.reasoning_tokens != 0 {
                usage["output_tokens_details"]["reasoning_tokens"] = json!(total.reasoning_tokens);
            }
            for (side, audio, image) in [
                (
                    "input_tokens_details",
                    total.modality.prompt_audio_tokens,
                    total.modality.prompt_image_tokens,
                ),
                (
                    "output_tokens_details",
                    total.modality.completion_audio_tokens,
                    total.modality.completion_image_tokens,
                ),
            ] {
                for (name, count) in [("audio_tokens", audio), ("image_tokens", image)] {
                    if let Some(count) = count {
                        usage[side][name] = json!(count);
                    }
                }
            }
            crate::responses_bridge::add_cache_write_details(usage, &total);
        }
        _ => {}
    }
}

pub(crate) fn combine_client_usage(last: &UsageStats, previous: &UsageStats) -> UsageStats {
    UsageStats {
        total_tokens: last
            .openai_total_tokens()
            .saturating_add(previous.openai_total_tokens()),
        ..last.saturating_add(previous)
    }
}
