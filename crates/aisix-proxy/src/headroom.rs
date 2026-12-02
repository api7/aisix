use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aisix_core::AisixSnapshot;
use aisix_gateway::chat::UsageStats;
use aisix_gateway::headroom::{self, Compression, Observer, Policy, Wire};
use aisix_ratelimit::MultiReservation;
use axum::http;
use serde_json::{json, Value};

use crate::attribution::{InternalCall, RequestAttribution};
use crate::client_ip::ClientContext;
use crate::request_metrics::{self, Caller, Upstream};
use crate::token_estimate::{CancelledUsage, RateCommit};
use crate::ProxyState;

pub(crate) fn policy(
    chain: &aisix_guardrails::GuardrailChain,
    client: &ClientContext,
) -> Option<Arc<Policy>> {
    if client
        .headers
        .get("x-headroom-bypass")
        .and_then(|h| h.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        return None;
    }
    chain.headroom().cloned()
}

pub(crate) struct Attempt<'a> {
    pub state: &'a ProxyState,
    pub snapshot: &'a AisixSnapshot,
    pub client: &'a ClientContext,
    pub model_id: &'a str,
    pub provider_key_id: &'a str,
    pub reservations: [Option<&'a MultiReservation>; 2],
    pub streaming: bool,
}

impl Attempt<'_> {
    pub(crate) fn bind(&self, policy: Option<&Arc<Policy>>) -> Option<Arc<AttemptObserver>> {
        let policy = policy?;
        Some(Arc::new(AttemptObserver {
            policy: Arc::clone(policy),
            state: self.state.clone(),
            attribution: crate::attribution::handle(),
            targets: crate::attribution::current().unwrap_or_default(),
            model_id: self.model_id.to_owned(),
            provider_key_id: self.provider_key_id.to_owned(),
            client: self.client.clone(),
            caller: Caller::from_api_key_id(self.snapshot, &self.client.caller.api_key_id),
            rate: RateCommit::new(&self.state.limiter, self.reservations, committed_tokens),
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
    targets: crate::attribution::Resolved,
    model_id: String,
    provider_key_id: String,
    client: ClientContext,
    caller: request_metrics::Owned,
    rate: Option<RateCommit>,
    streaming: bool,
}

impl Observer for AttemptObserver {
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

    fn intermediate(
        &self,
        wire: Wire,
        headers: &http::HeaderMap,
        elapsed: Duration,
        response: &Value,
    ) {
        let usage = read_usage(wire, response).unwrap_or_default();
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
                provider: &self.targets.provider,
                model: &self.targets.requested_model,
                upstream_model: &self.targets.upstream_model,
                pk: pk.labels(),
                ..Default::default()
            },
            request_metrics::Tokens {
                input: usage.prompt_tokens,
                output: usage.completion_tokens,
                total: committed_tokens(&usage).min(u64::from(u32::MAX)) as u32,
                cached: usage.cached_prompt_tokens,
                cache_read: usage.cache_read_tokens,
                cache_creation: usage.cache_creation_tokens,
                client_type: self.client.client_type(),
            },
        );
        if let Some(rate) = &self.rate {
            rate.commit(&CancelledUsage {
                usage: usage.clone(),
                ..Default::default()
            });
        }
        if let Some(attribution) = &self.attribution {
            let operation = crate::operation::surface_for_endpoint(self.client.endpoint)
                .unwrap_or(crate::operation::CHAT)
                .operation;
            let request_id = headers
                .get("x-request-id")
                .or_else(|| headers.get("request-id"))
                .and_then(|value| value.to_str().ok())
                .map_or_else(
                    || crate::usage_attr::provider_response_id(response),
                    str::to_owned,
                );
            let service_tier = match wire {
                Wire::Messages => {
                    aisix_gateway::chat::anthropic_usage_service_tier(&response["usage"])
                }
                _ => response["service_tier"].as_str().map(str::to_owned),
            };
            attribution.record_headroom_call(
                InternalCall {
                    purpose: Some(aisix_obs::InternalCallPurpose::HeadroomRedrive),
                    operation,
                    model_id: self.model_id.clone(),
                    model_name: self.targets.requested_model.clone(),
                    provider_key_id: self.provider_key_id.clone(),
                    dispatched: true,
                    caller_credential: aisix_gateway::response_tap::upstream_used_caller_credential(
                    ),
                    completed_at: aisix_obs::UsageEvent::occurred_at_now(),
                    status_code,
                    latency_ms: crate::attempt::measured_ms(elapsed),
                    settled_at: Some(Instant::now()),
                    provider_request_id: request_id,
                    provider_model_version: response["model"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned(),
                    ..Default::default()
                },
                crate::attribution::HeadroomCallUsage {
                    usage,
                    requested_model_id: self.targets.requested_model_id.clone(),
                    route_target_model_id: self.targets.route_target_model_id.clone(),
                    service_tier,
                },
            );
        }
    }
}

fn committed_tokens(usage: &UsageStats) -> u64 {
    crate::usage_attr::total_tokens_with_cache(
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cache_creation_tokens,
        usage.cache_read_tokens,
    )
}

fn read_usage(wire: Wire, body: &Value) -> Option<UsageStats> {
    match wire {
        Wire::Chat => {
            let parsed = serde_json::from_value(body.get("usage")?.clone()).ok()?;
            Some(aisix_provider_openai::wire::into_usage(parsed))
        }
        Wire::Messages => crate::messages::anthropic_usage_stats(body),
        Wire::Responses => crate::responses::response_usage_stats(body),
        Wire::Gemini | Wire::Converse => None,
    }
}

pub(crate) fn add_chat_usage(usage: &mut UsageStats) {
    if let Some(extra) = crate::attribution::headroom_usage() {
        *usage = usage.saturating_add(&extra);
    }
}

pub(crate) fn add_wire_usage(wire: Wire, body: &mut Value) {
    if !headroom::is_active() {
        return;
    }
    let Some(extra) = crate::attribution::headroom_usage() else {
        return;
    };
    let total = read_usage(wire, body)
        .unwrap_or_default()
        .saturating_add(&extra);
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
        }
        _ => {}
    }
}
