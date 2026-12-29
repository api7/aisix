//! kind=bedrock guardrail dispatcher — calls AWS Bedrock's
//! `ApplyGuardrail` API on every chat request and translates the
//! response into a [`GuardrailVerdict`].
//!
//! PRD-09c §6 Phase 2. The control plane stores the secret
//! envelope-encrypted and delivers it to the gateway decrypted,
//! so this module only handles plaintext credentials. We never log
//! the secret.
//!
//! Behavior matrix (failure modes). The effective `fail_open` is the
//! outer `Guardrail::fail_open` on the INPUT hook and the independent
//! `BedrockConfig::output_fail_open` (default fail-closed) on the OUTPUT
//! hook, so a Bedrock outage can't release unscanned model output by
//! default:
//!
//! | Bedrock response                | `fail_open` | Verdict                        |
//! |---------------------------------|-------------|--------------------------------|
//! | `action=NONE`                   | n/a         | Allow                          |
//! | intervened, hard block          | n/a         | Block { reason }               |
//! | intervened, ANONYMIZED only     | n/a         | masked write-back on the segment path (`moderate_*_segments`); released and reported on the blob path (`check_*`, no write-back channel) |
//! | 5xx / IO error                  | true        | Bypass { "bedrock_5xx" }       |
//! | 5xx / IO error                  | false       | Block { "bedrock unavailable" } |
//! | timeout (`latency_mode=timed`)  | true        | Bypass { "bedrock_timeout" }   |
//! | timeout (`latency_mode=timed`)  | false       | Block { "bedrock timeout" }    |
//! | throttle (ThrottlingException or 429) | true  | Bypass { "bedrock_throttled" } |
//! | throttle                        | false       | Block { "bedrock throttled" }  |
//! | other 4xx, or credentials refused before signing | true | Bypass { "bedrock_config_error" } |
//! | other 4xx, or credentials refused before signing | false | Block { "bedrock unavailable" } |
//! | payload refused for its size    | n/a         | re-sent in pieces; only a refusal that cannot be made smaller surfaces, as Bypass { "bedrock_too_large" } / Block |
//!
//! `latency_mode=serial` waits unconditionally — the timeout row
//! never fires.

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use aisix_core::models::{
    BedrockAWSCredentials, BedrockConfig, BedrockLatencyMode, GuardrailHookPoint,
};
use aisix_gateway::aws_auth::{AssumeRole, AwsAuth, AwsAuthMode, AwsAuthSpec};
use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use aws_sdk_bedrockruntime::config::timeout::TimeoutConfig;
use aws_sdk_bedrockruntime::config::{BehaviorVersion, Region};
use aws_sdk_bedrockruntime::operation::apply_guardrail::{
    ApplyGuardrailError, ApplyGuardrailOutput,
};
use aws_sdk_bedrockruntime::types::{
    GuardrailAction, GuardrailAssessment, GuardrailContentBlock, GuardrailContentSource,
    GuardrailSensitiveInformationPolicyAction, GuardrailTextBlock,
};
use aws_sdk_bedrockruntime::Client;
use aws_smithy_runtime_api::client::result::SdkError;
use aws_smithy_runtime_api::http::Response;
use futures::StreamExt;
use tokio::sync::Semaphore;

use crate::joined::{by_lines, groups, Joined};
use crate::{Guardrail, GuardrailVerdict, SegmentMark, SegmentsOutcome, MAX_CONCURRENT_CALLS};

/// Batch size, in characters, used to re-send content AWS has already
/// refused as too large.
///
/// Not a limit: AWS's real per-request ceiling is a service quota that
/// varies by region, by policy type, by tier, and is adjustable per
/// account (25–1 000 text units of 1 000 characters each), so it cannot
/// be known here — see `crate::too_large`. Requests AWS accepts are
/// always sent whole, in a single call, and this value only takes effect
/// after a refusal. 25 000 is the smallest ceiling any region publishes
/// (25 text units), so a batch built to it is one AWS will take
/// everywhere; a batch that is somehow still refused is split again, so
/// the value trades round trips against batch size and cannot fail a
/// request on its own.
const BEDROCK_REFUSAL_BATCH_CHARS: usize = 25_000;

/// One Bedrock guardrail row, materialised into a request-time
/// dispatcher. Built once per snapshot from
/// [`aisix_core::models::Guardrail`] + plaintext credentials.
pub struct BedrockGuardrail {
    /// Operator-facing row name. Kept for log labels; the trait's
    /// static `name()` returns "bedrock" so the metric cardinality
    /// stays bounded.
    pub row_name: String,
    pub guardrail_id: String,
    pub guardrail_version: String,
    pub hook_point: GuardrailHookPoint,
    pub latency_mode: BedrockLatencyMode,
    /// Fail-open policy for the INPUT hook (the outer `Guardrail::fail_open`).
    pub fail_open: bool,
    /// Fail-open policy for the OUTPUT hook (`BedrockConfig::output_fail_open`,
    /// default fail-closed). Kept separate so a Bedrock outage can't release
    /// unscanned model output by default.
    pub output_fail_open: bool,
    /// AWS SDK client, pre-configured with the row's region and
    /// static credentials. Wrapped in `Arc` so swapping snapshots
    /// doesn't drop a client mid-request.
    client: Arc<Client>,
    /// Why no call can be made with the configured credentials or endpoint.
    unusable: Option<String>,
}

/// The HTTP stack this guardrail's SDK client is built on.
///
/// One pool for the process is right for the gateway, which runs a
/// single tokio runtime for as long as it lives, and wrong for this
/// crate's test binary, where each `#[tokio::test]` owns a runtime and
/// drops it while the process-wide pool keeps the connections spawned
/// on it — a later test handed one gets hyper's `DispatchGone` instead
/// of the upstream's answer. Under test, one pool per client. Same
/// reasoning, same shape, as the Bedrock provider bridge.
#[cfg(not(test))]
fn sdk_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aisix_gateway::upstream_tls::aws_http_client()
}

#[cfg(test)]
fn sdk_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aisix_gateway::upstream_tls::build_aws_http_client()
}

/// How a guardrail's `aws_credentials` authenticate, in its region.
/// AssumeRole options without a `role_arn` have no role to apply to and
/// are not used.
fn auth_spec(cfg: &BedrockConfig) -> AwsAuthSpec {
    let assume = |role_arn: &Option<String>,
                  external_id: &Option<String>,
                  role_session_name: &Option<String>| {
        role_arn.as_ref().map(|role_arn| AssumeRole {
            role_arn: role_arn.clone(),
            external_id: external_id.clone(),
            role_session_name: role_session_name.clone(),
        })
    };
    let (mode, assume_role) = match &cfg.aws_credentials {
        BedrockAWSCredentials::Static {
            access_key_id,
            secret_access_key,
            session_token,
            role_arn,
            external_id,
            role_session_name,
        } => (
            AwsAuthMode::AccessKey {
                access_key_id: access_key_id.clone(),
                secret_access_key: secret_access_key.clone(),
                session_token: session_token.clone(),
            },
            assume(role_arn, external_id, role_session_name),
        ),
        BedrockAWSCredentials::ApiKey { api_key } => (AwsAuthMode::ApiKey(api_key.clone()), None),
        BedrockAWSCredentials::DefaultChain {
            role_arn,
            external_id,
            role_session_name,
        } => (
            AwsAuthMode::DefaultChain,
            assume(role_arn, external_id, role_session_name),
        ),
    };
    AwsAuthSpec {
        mode,
        assume_role,
        region: cfg.region.clone(),
    }
}

impl BedrockGuardrail {
    /// Build the dispatcher from a parsed [`BedrockConfig`]. Caller
    /// owns the row's `name`, `hook_point`, and `fail_open` (they
    /// live on the outer Guardrail struct, not on the kind config),
    /// plus the optional deployment-wide `endpoint_url` override
    /// (sourced from `aisix_core::Config::bedrock_endpoint_url` —
    /// `None` means the SDK default, i.e. real AWS Bedrock).
    ///
    /// Empty-string overrides are treated as unset by the caller so
    /// a `docker run -e AISIX_BEDROCK_ENDPOINT_URL=` doesn't
    /// accidentally redirect; this constructor doesn't filter again.
    ///
    /// Synchronous on purpose: the snapshot rebuild path is sync (a
    /// blocking call from inside the etcd-watch supervisor's
    /// `arc_swap::store`), and `aws_config::defaults().load().await`
    /// is only async because of credential-source discovery (env,
    /// IMDS, file). Discovery is left to the credentials provider,
    /// which runs it on the first call and refreshes it after, so the
    /// `SdkConfig` is composed directly via the builder.
    pub fn new(
        row_name: impl Into<String>,
        cfg: &BedrockConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
        endpoint_url: Option<String>,
    ) -> Self {
        let row_name = row_name.into();
        if let Some(url) = endpoint_url.as_ref() {
            // At INFO so an operator diagnosing at that level sees
            // "Bedrock isn't talking to AWS" without having to grep
            // env. Prints once per BedrockGuardrail materialised from
            // the snapshot, which is rare (snapshot rebuild only).
            tracing::info!(
                guardrail_name = %row_name,
                endpoint = %url,
                bedrock_guardrail_id = %cfg.guardrail_id,
                "BedrockGuardrail using endpoint URL override (Config.bedrock_endpoint_url)",
            );
        }
        Self::with_endpoint(row_name, cfg, hook_point, fail_open, endpoint_url)
    }

    /// Internal constructor that accepts an optional `endpoint_url`
    /// override. Production calls `new()` with the value forwarded
    /// from `Config::bedrock_endpoint_url`; tests pass a wiremock
    /// URL to point the SDK at a local canned-response server.
    fn with_endpoint(
        row_name: impl Into<String>,
        cfg: &BedrockConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
        endpoint_url: Option<String>,
    ) -> Self {
        let spec = auth_spec(cfg);
        let unusable = match spec.unsendable_credential() {
            Some(field) => Some(format!(
                "`{field}` contains characters an HTTP header cannot carry"
            )),
            None => endpoint_url
                .as_deref()
                .and_then(aisix_gateway::aws_auth::unusable_endpoint)
                .map(|reason| format!("`bedrock_endpoint_url` {reason}")),
        };
        let auth = aisix_gateway::aws_auth::resolve(&spec);
        // The dial budget the operator configured, exactly as the
        // provider bridge applies it. Without a `TimeoutConfig` the SDK's
        // default plugins substitute their own 3.1s and
        // `upstream.connect_timeout` never reaches this client at all.
        // `0` (disabled) has to be passed on explicitly, or those same
        // plugins put the 3.1s back.
        let mut timeouts = TimeoutConfig::builder();
        match aisix_gateway::upstream_http::config().connect_timeout {
            Some(d) => timeouts = timeouts.connect_timeout(d),
            None => timeouts = timeouts.disable_connect_timeout(),
        }
        let mut builder = aws_config::SdkConfig::builder()
            .behavior_version(BehaviorVersion::latest())
            .region(Region::new(cfg.region.clone()))
            .timeout_config(timeouts.build())
            // Same HTTP stack as the Bedrock provider bridge, so
            // `upstream.tls.ca_file` covers the guardrail call too and
            // pooled connections expire on `upstream.pool_idle_timeout`.
            .http_client(sdk_http_client())
            // The retry sleep_impl is needed for the SDK's built-in
            // retries; aws-config's default features set this when
            // the rt-tokio feature is on (see workspace Cargo.toml).
            .sleep_impl(aws_smithy_async::rt::sleep::SharedAsyncSleep::new(
                aws_smithy_async::rt::sleep::TokioSleep::new(),
            ));
        if let AwsAuth::SigV4(provider) = &auth {
            builder = builder.credentials_provider(provider.clone());
        }
        if let Some(url) = endpoint_url {
            builder = builder.endpoint_url(url);
        }
        let sdk_cfg = builder.build();
        let mut conf = aws_sdk_bedrockruntime::config::Builder::from(&sdk_cfg);
        if let AwsAuth::Bearer(token) = auth {
            conf = conf
                .bearer_token(aws_sdk_bedrockruntime::config::Token::new(token, None))
                .auth_scheme_preference([
                    aws_smithy_runtime_api::client::auth::http::HTTP_BEARER_AUTH_SCHEME_ID,
                ]);
        }
        let client = Client::from_conf(conf.build());
        Self {
            row_name: row_name.into(),
            guardrail_id: cfg.guardrail_id.clone(),
            guardrail_version: cfg.guardrail_version.clone(),
            hook_point,
            latency_mode: cfg.latency_mode.clone(),
            fail_open,
            output_fail_open: cfg.output_fail_open,
            client: Arc::new(client),
            unusable,
        }
    }

    /// Fail-open policy that governs `source`. The input hook follows the
    /// outer `fail_open`; the output hook follows `output_fail_open` (default
    /// fail-closed) so a Bedrock outage can't release unscanned model output.
    fn fail_open_for(&self, source: &GuardrailContentSource) -> bool {
        match source {
            GuardrailContentSource::Output => self.output_fail_open,
            _ => self.fail_open,
        }
    }

    /// One `ApplyGuardrail` call carrying `texts` as one content block
    /// each (positional — `outputs[i]` aligns with `texts[i]` when
    /// Bedrock anonymizes), wrapped with `latency_mode` enforcement.
    async fn send(
        &self,
        source: GuardrailContentSource,
        texts: &[&str],
    ) -> Result<ApplyGuardrailOutput, BedrockFailure> {
        if let Some(detail) = &self.unusable {
            return Err(BedrockFailure::ConfigError {
                detail: detail.clone(),
                source: None,
            });
        }
        let mut req = self
            .client
            .apply_guardrail()
            .guardrail_identifier(&self.guardrail_id)
            .guardrail_version(&self.guardrail_version)
            .source(source);
        for text in texts {
            req = req.content(GuardrailContentBlock::Text(
                GuardrailTextBlock::builder()
                    .text(*text)
                    .build()
                    .expect("GuardrailTextBlock requires text — set above"),
            ));
        }

        match self.latency_mode {
            BedrockLatencyMode::Serial => req.send().await.map_err(BedrockFailure::from_sdk),
            BedrockLatencyMode::Timed { timeout_ms } => {
                match tokio::time::timeout(Duration::from_millis(timeout_ms as u64), req.send())
                    .await
                {
                    Ok(Ok(resp)) => Ok(resp),
                    Ok(Err(e)) => Err(BedrockFailure::from_sdk(e)),
                    Err(_) => Err(BedrockFailure::Timeout),
                }
            }
        }
    }

    /// `send`, splitting the payload only if AWS refuses it as too large.
    ///
    /// The whole payload goes first, so a request AWS would have accepted
    /// still costs exactly one call. Packing into fixed batches up front
    /// instead would split conversations AWS was happy to take whole and
    /// multiply both billed text units and guardrail latency on traffic
    /// that never had a size problem — and no fixed budget could avoid
    /// that, because the real ceiling is account-specific and unknowable
    /// here (see [`BEDROCK_REFUSAL_BATCH_CHARS`]).
    ///
    /// Once a refusal proves the payload is over the ceiling, a
    /// multi-slot payload is re-sent as batches of whole slots. Batching
    /// by slot rather than bisecting is what keeps the mask write-back
    /// aligned: each batch's `outputs[]` lines up with the slots that
    /// batch carried, so concatenating the batches reproduces a vector
    /// aligned with `texts`. A single slot that is itself over the
    /// ceiling has no slots left to divide, so its own text is split and
    /// the pieces' replacements are joined back into that one slot.
    ///
    /// A real block on any piece returns immediately: callers must not
    /// lose that verdict by continuing with the rest.
    ///
    /// A failure on a part of a payload sent in parts is [`Self::apply_part`]'s.
    async fn apply_split<'t>(
        &self,
        source: GuardrailContentSource,
        texts: &[&'t str],
        check: &Check,
    ) -> Result<SplitOutcome<'t>, BedrockFailure> {
        let sent = {
            let _permit = check.open.acquire().await;
            // Another part may have failed while this one waited.
            if check.stopped.load(Ordering::Relaxed) {
                return Ok(SplitOutcome::Allow {
                    masked: as_sent(texts),
                    counts: Default::default(),
                    unplaced: None,
                });
            }
            self.send(source.clone(), texts).await
        };
        match sent {
            Ok(resp) => {
                match SplitOutcome::from_response(&resp, texts, &self.guardrail_id, &self.row_name)
                {
                    Some(outcome) => Ok(outcome),
                    None => {
                        self.apply_groups(source, texts, &anonymized_counts(&resp), check)
                            .await
                    }
                }
            }
            Err(BedrockFailure::TooLarge { detail }) => {
                let batches = batch_by_chars(texts, BEDROCK_REFUSAL_BATCH_CHARS);
                if batches.len() > 1 {
                    tracing::warn!(
                        guardrail_name = %self.row_name,
                        bedrock_guardrail_id = %self.guardrail_id,
                        slots = texts.len(),
                        batches = batches.len(),
                        budget = BEDROCK_REFUSAL_BATCH_CHARS,
                        detail = %detail,
                        "bedrock refused the payload as too large; re-sending in batches",
                    );
                    let mut combined = SplitOutcome::Allow {
                        masked: Vec::new(),
                        counts: Default::default(),
                        unplaced: None,
                    };
                    for batch in batches {
                        let part = self.apply_part(&source, &texts[batch], check).await?;
                        combined = match combined.merge(part) {
                            Some(c) => c,
                            None => return Ok(SplitOutcome::Block),
                        };
                    }
                    return Ok(combined);
                }
                if texts.len() > 1 {
                    // Bin-packing made no progress: the account's real
                    // ceiling is below our batch budget, which we cannot
                    // know (see BEDROCK_REFUSAL_BATCH_CHARS). Halve the
                    // slot list instead. This is also what guarantees
                    // termination — a payload that packs back to itself
                    // keeps halving until one slot is left, and that slot
                    // is divided by its own text below.
                    let (left, right) = texts.split_at(texts.len() / 2);
                    tracing::warn!(
                        guardrail_name = %self.row_name,
                        bedrock_guardrail_id = %self.guardrail_id,
                        slots = texts.len(),
                        detail = %detail,
                        "bedrock refused a payload already inside the batch budget; \
                         halving the content blocks",
                    );
                    let a = self.apply_part(&source, left, check).await?;
                    let b = self.apply_part(&source, right, check).await?;
                    return Ok(a.merge(b).unwrap_or(SplitOutcome::Block));
                }
                // One slot, still too large: divide its own text.
                let [only] = texts else {
                    // Zero slots and a refusal: nothing to divide.
                    return Err(BedrockFailure::TooLarge { detail });
                };
                // Aim for the batch budget, but never for a target that
                // would leave the text in one piece: a slot already
                // inside the budget and still refused has to be halved,
                // for the same reason the slot list above does — the
                // real ceiling is lower than anything we can assume.
                let len = only.chars().count();
                if len < 2 {
                    return Err(BedrockFailure::TooLarge { detail });
                }
                let target = BEDROCK_REFUSAL_BATCH_CHARS.min(len.div_ceil(2));
                let pieces = crate::chunk::chunk_text(only, target);
                let count = pieces.clone().count();
                if count < 2 {
                    return Err(BedrockFailure::TooLarge { detail });
                }
                tracing::warn!(
                    guardrail_name = %self.row_name,
                    bedrock_guardrail_id = %self.guardrail_id,
                    pieces = count,
                    budget = BEDROCK_REFUSAL_BATCH_CHARS,
                    detail = %detail,
                    "bedrock refused a single content block as too large; splitting its text",
                );
                // The slot with its pieces' replacements, once there is one.
                let mut rebuilt: Option<String> = None;
                let mut at = 0;
                let mut counts: std::collections::BTreeMap<String, u32> = Default::default();
                let mut unplaced = None;
                for piece in pieces {
                    let start = at;
                    at += piece.len();
                    if crate::chunk::is_blank(piece) {
                        if let Some(rebuilt) = &mut rebuilt {
                            rebuilt.push_str(piece);
                        }
                        continue;
                    }
                    let part = self.apply_part(&source, &[piece], check).await?;
                    match part {
                        SplitOutcome::Block => return Ok(SplitOutcome::Block),
                        SplitOutcome::Allow {
                            masked,
                            counts: more,
                            unplaced: left,
                        } => {
                            merge_unplaced(&mut unplaced, left);
                            match masked.first() {
                                // A piece AWS rewrote contributes its
                                // replacement; one it left alone contributes
                                // its original text, so the slot is rebuilt
                                // whole either way.
                                Some(m) if m != piece => {
                                    for (k, v) in more {
                                        *counts.entry(k).or_insert(0) += v;
                                    }
                                    rebuilt
                                        .get_or_insert_with(|| only[..start].to_owned())
                                        .push_str(m);
                                }
                                _ => {
                                    if let Some(rebuilt) = &mut rebuilt {
                                        rebuilt.push_str(piece);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(SplitOutcome::Allow {
                    masked: vec![rebuilt.map_or(Cow::Borrowed(*only), Cow::Owned)],
                    counts,
                    unplaced,
                })
            }
            Err(other) => Err(other),
        }
    }

    /// [`Self::apply_split`] for one part of a payload sent in parts. Failing
    /// open, a part whose call failed goes out as it was and the outcomes of
    /// the others stand; no further part is sent then, unless the part was
    /// refused for its size, which says nothing about the others.
    async fn apply_part<'t>(
        &self,
        source: &GuardrailContentSource,
        texts: &[&'t str],
        check: &Check,
    ) -> Result<SplitOutcome<'t>, BedrockFailure> {
        let unchecked = || SplitOutcome::Allow {
            masked: as_sent(texts),
            counts: Default::default(),
            unplaced: None,
        };
        if check.stopped.load(Ordering::Relaxed) {
            return Ok(unchecked());
        }
        match Box::pin(self.apply_split(source.clone(), texts, check)).await {
            Err(failure) if self.fail_open_for(source) => {
                if !matches!(failure, BedrockFailure::TooLarge { .. }) {
                    check.stopped.store(true, Ordering::Relaxed);
                }
                let _ = check.bypass.set(self.handle_failure(failure, true));
                Ok(unchecked())
            }
            answered => answered,
        }
    }

    /// Send the slots in [`groups`], for a mask whose outputs cannot be told
    /// apart by slot. The first group that blocks or fails decides. What AWS
    /// `found` in the slots together and in no group of them is `unplaced`.
    async fn apply_groups<'t>(
        &self,
        source: GuardrailContentSource,
        texts: &[&'t str],
        found: &std::collections::BTreeMap<String, u32>,
        check: &Check,
    ) -> Result<SplitOutcome<'t>, BedrockFailure> {
        let mut combined = SplitOutcome::Allow {
            masked: Vec::new(),
            counts: Default::default(),
            unplaced: None,
        };
        // A single slot has nothing to be told apart from.
        if let [only] = texts {
            combined = SplitOutcome::Allow {
                masked: vec![Cow::Borrowed(*only)],
                counts: Default::default(),
                unplaced: None,
            };
        } else {
            let calls: Vec<_> = groups(texts.len())
                .map(|group| self.apply_part(&source, &texts[group], check))
                .collect();
            let mut answers = futures::stream::iter(calls).buffered(MAX_CONCURRENT_CALLS);
            while let Some(part) = answers.next().await {
                combined = match combined.merge(part?) {
                    Some(c) => c,
                    None => return Ok(SplitOutcome::Block),
                };
            }
        }
        let rewrote = combined.rewrote(texts);
        if let SplitOutcome::Allow {
            counts, unplaced, ..
        } = &mut combined
        {
            let missing: std::collections::BTreeMap<String, u32> = found
                .iter()
                .map(|(name, n)| {
                    let placed = counts.get(name).copied().unwrap_or(0);
                    (name.clone(), n.saturating_sub(placed))
                })
                .filter(|(_, n)| *n > 0)
                .collect();
            if !rewrote || !missing.is_empty() {
                // Beside what a slot could not be rewritten for on its own,
                // less the names `missing` has already.
                unplaced.get_or_insert_default().extend(missing);
            }
            if let Some(unplaced) = unplaced {
                tracing::warn!(
                    guardrail_name = %self.row_name,
                    bedrock_guardrail_id = %self.guardrail_id,
                    slots = texts.len(),
                    ?unplaced,
                    "bedrock anonymized content in a way that cannot be attributed to the \
                     texts sent; releasing that part as it was",
                );
            }
        }
        Ok(combined)
    }

    /// Blob-mode `ApplyGuardrail`: one content block with all of `texts`, one
    /// per line. The rewrite Bedrock returns of it is read back by its line
    /// breaks; when it does not line up, the texts are sent as a block each
    /// ([`Self::apply_segments`]).
    async fn apply_joined(
        &self,
        source: GuardrailContentSource,
        texts: &[String],
    ) -> SegmentsOutcome {
        let joined = Joined::of(texts).text;
        if crate::chunk::is_blank(&joined) {
            // Empty content is a no-op — Bedrock would 400 on it
            // and we'd needlessly burn a call.
            return SegmentsOutcome::allow();
        }
        let outcome = self
            .apply_segments(source.clone(), std::slice::from_ref(&joined))
            .await;
        if outcome.masked.is_none() && outcome.unplaced.is_none() {
            return outcome;
        }
        // Intervened for nothing it says it anonymized: a disposition that
        // cannot be read, not a mask to place or to release.
        let named = match (&outcome.masked, &outcome.unplaced) {
            (None, Some(unplaced)) => unplaced,
            _ => &outcome.counts,
        };
        if named.is_empty() {
            return SegmentsOutcome::from_verdict(self.intervened());
        }
        // Empty texts are not in it.
        let sent: Vec<String> = texts.iter().filter(|t| !t.is_empty()).cloned().collect();
        let rewrites = match (&outcome.masked, &outcome.unplaced) {
            // A single text has nothing to be told apart from.
            (None, Some(_)) if sent.len() == 1 => return outcome,
            (Some(rewritten), None) => by_lines(&sent, &rewritten[0]),
            _ => None,
        };
        let Some(rewrites) = rewrites else {
            let mut apart = self.apply_segments(source, texts).await;
            if !apart.verdict.is_block() {
                // What is found in the texts joined and in none of them.
                let mut missing = named.clone();
                missing.retain(|name, n| {
                    for found in [Some(&apart.counts), apart.unplaced.as_ref()] {
                        *n =
                            n.saturating_sub(found.and_then(|f| f.get(name)).copied().unwrap_or(0));
                    }
                    *n > 0
                });
                if !missing.is_empty() {
                    merge_unplaced(&mut apart.unplaced, Some(missing));
                }
            }
            return apart;
        };
        let mut rewrites = rewrites.into_iter();
        let masked = texts
            .iter()
            .map(|t| match t.is_empty() {
                true => String::new(),
                false => rewrites.next().unwrap_or_else(|| t.clone()),
            })
            .collect();
        SegmentsOutcome {
            verdict: outcome.verdict,
            ..mask_outcome(texts, masked, outcome.counts, None)
        }
    }

    /// Segment-mode `ApplyGuardrail`: one content block per text slot,
    /// verdict + positional mask write-back. On an ANONYMIZE disposition
    /// Bedrock returns one `outputs[]` entry per input block; when that
    /// alignment holds the masked texts are returned for write-back.
    /// When it doesn't, [`Self::apply_groups`] sends fewer at a time:
    /// masked content is never applied to the wrong slot, and what still
    /// cannot be placed is released as it was.
    async fn apply_segments(
        &self,
        source: GuardrailContentSource,
        texts: &[String],
    ) -> SegmentsOutcome {
        let fail_open = self.fail_open_for(&source);
        // Whitespace-only slots are not sent; they keep their place as is.
        let sent: Vec<&str> = texts
            .iter()
            .map(String::as_str)
            .filter(|t| !crate::chunk::is_blank(t))
            .collect();
        let check = Check {
            open: Semaphore::new(MAX_CONCURRENT_CALLS),
            stopped: AtomicBool::new(false),
            bypass: OnceLock::new(),
        };
        match self.apply_split(source, &sent, &check).await {
            Ok(SplitOutcome::Block) => SegmentsOutcome::from_verdict(self.intervened()),
            Ok(mut outcome) => {
                let verdict = check.bypass.into_inner().unwrap_or(GuardrailVerdict::Allow);
                if !outcome.rewrote(&sent) {
                    return SegmentsOutcome {
                        verdict,
                        unplaced: outcome.take_unplaced(),
                        ..SegmentsOutcome::allow()
                    };
                }
                let SplitOutcome::Allow {
                    masked,
                    counts,
                    unplaced,
                } = outcome
                else {
                    unreachable!("Block handled above")
                };
                let mut masked = masked.into_iter();
                let masked: Vec<String> = texts
                    .iter()
                    .map(|t| {
                        if crate::chunk::is_blank(t) {
                            t.clone()
                        } else {
                            masked.next().map_or_else(|| t.clone(), Cow::into_owned)
                        }
                    })
                    .collect();
                SegmentsOutcome {
                    verdict,
                    ..mask_outcome(texts, masked, counts, unplaced)
                }
            }
            Err(failure) => SegmentsOutcome::from_verdict(self.handle_failure(failure, fail_open)),
        }
    }

    fn intervened(&self) -> GuardrailVerdict {
        GuardrailVerdict::block(format!(
            "bedrock guardrail {} intervened",
            self.guardrail_id
        ))
    }

    /// [`Self::apply_joined`] on one hook.
    async fn moderate_joined(&self, texts: &[String], input: bool) -> SegmentsOutcome {
        let (runs, source) = if input {
            (self.runs_on_input(), GuardrailContentSource::Input)
        } else {
            (self.runs_on_output(), GuardrailContentSource::Output)
        };
        if !runs {
            return SegmentsOutcome::allow();
        }
        self.apply_joined(source, texts).await
    }

    fn handle_failure(&self, failure: BedrockFailure, fail_open: bool) -> GuardrailVerdict {
        let (reason, error_detail, error_source) = failure.log_fields();
        tracing::warn!(
            guardrail_name = %self.row_name,
            bedrock_guardrail_id = %self.guardrail_id,
            failure_tag = reason,
            error = error_detail,
            source = error_source,
            fail_open = fail_open,
            "bedrock ApplyGuardrail call failed",
        );
        if fail_open {
            GuardrailVerdict::Bypass {
                reason: reason.into(),
            }
        } else {
            GuardrailVerdict::block_unavailable(format!("bedrock unavailable ({reason})"), reason)
        }
    }
}

/// Allow with `masked` in place of `texts`, `counts` being what AWS reported
/// for all of them.
fn mask_outcome(
    texts: &[String],
    masked: Vec<String>,
    counts: std::collections::BTreeMap<String, u32>,
    unplaced: Option<std::collections::BTreeMap<String, u32>>,
) -> SegmentsOutcome {
    SegmentsOutcome {
        slot_counts: texts
            .iter()
            .zip(&masked)
            .map(|(text, masked)| placeholder_counts(text, masked, counts.keys()))
            .collect(),
        masked: Some(masked),
        counts,
        unplaced,
        ..SegmentsOutcome::allow()
    }
}

/// What the calls one check takes share.
struct Check {
    /// Holds the calls open at a time to [`MAX_CONCURRENT_CALLS`].
    open: Semaphore,
    /// Whether a part failed in a way that the next would too.
    stopped: AtomicBool,
    /// The Bypass of the first part that went out unchecked.
    bypass: OnceLock<GuardrailVerdict>,
}

/// The result of one `apply_split` call, carrying enough to rebuild a
/// mask vector aligned with the slots it covered.
///
/// `Allow.masked[i]` is always present and always corresponds to slot
/// `i` — it holds AWS's replacement where one was returned and the
/// original text where it was not. Keeping unchanged slots in the vector
/// (rather than an `Option` per slot) is what lets batches concatenate:
/// merging two batches is appending their vectors, with no index
/// arithmetic to get wrong.
#[derive(Debug, PartialEq, Eq)]
enum SplitOutcome<'t> {
    Block,
    Allow {
        masked: Vec<Cow<'t, str>>,
        /// Entity-type counts AWS reported, summed across every call the
        /// split took. Names only — never matched values (#932).
        counts: std::collections::BTreeMap<String, u32>,
        /// See [`SegmentsOutcome::unplaced`].
        unplaced: Option<std::collections::BTreeMap<String, u32>>,
    },
}

/// `texts` as they were sent, for [`SplitOutcome::Allow`].
fn as_sent<'t>(texts: &[&'t str]) -> Vec<Cow<'t, str>> {
    texts.iter().copied().map(Cow::Borrowed).collect()
}

impl<'t> SplitOutcome<'t> {
    /// `None` when AWS anonymized the content and its outputs do not say how:
    /// not one per slot, or none that differs from what was sent.
    fn from_response(
        resp: &ApplyGuardrailOutput,
        texts: &[&'t str],
        guardrail_id: &str,
        row_name: &str,
    ) -> Option<Self> {
        Some(match classify_response(resp, guardrail_id, row_name) {
            BedrockOutcome::Allow => Self::Allow {
                masked: as_sent(texts),
                counts: Default::default(),
                unplaced: None,
            },
            BedrockOutcome::Block => Self::Block,
            BedrockOutcome::Mask(outputs) => {
                if outputs.len() == texts.len() && outputs != texts {
                    Self::Allow {
                        masked: outputs.into_iter().map(Cow::Owned).collect(),
                        counts: anonymized_counts(resp),
                        unplaced: None,
                    }
                } else {
                    tracing::warn!(
                        guardrail_name = %row_name,
                        bedrock_guardrail_id = %guardrail_id,
                        expected = texts.len(),
                        got = outputs.len(),
                        "bedrock masked outputs don't align with input blocks",
                    );
                    return None;
                }
            }
        })
    }

    fn take_unplaced(&mut self) -> Option<std::collections::BTreeMap<String, u32>> {
        match self {
            Self::Block => None,
            Self::Allow { unplaced, .. } => unplaced.take(),
        }
    }

    /// Append `other`'s slots after this one's. `None` means the merge
    /// hit a block, which ends the whole scan.
    fn merge(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Block, _) | (_, Self::Block) => None,
            (
                Self::Allow {
                    mut masked,
                    mut counts,
                    mut unplaced,
                },
                Self::Allow {
                    masked: rest,
                    counts: more,
                    unplaced: left,
                },
            ) => {
                masked.extend(rest);
                for (k, v) in more {
                    *counts.entry(k).or_insert(0) += v;
                }
                merge_unplaced(&mut unplaced, left);
                Some(Self::Allow {
                    masked,
                    counts,
                    unplaced,
                })
            }
        }
    }

    /// Whether any slot came back rewritten, i.e. whether the write-back
    /// is worth doing at all.
    fn rewrote(&self, texts: &[&str]) -> bool {
        match self {
            Self::Block => false,
            Self::Allow { masked, .. } => masked.len() == texts.len() && masked != texts,
        }
    }
}

/// Group `texts` into batches whose combined length stays within
/// `budget` characters, keeping every slot whole and in order.
///
/// A slot longer than the budget on its own becomes its own batch — it
/// cannot be made smaller by grouping, and `apply_split` divides its
/// text instead.
fn batch_by_chars(texts: &[&str], budget: usize) -> Vec<std::ops::Range<usize>> {
    let mut batches = Vec::new();
    let mut start = 0usize;
    let mut used = 0usize;
    for (i, text) in texts.iter().enumerate() {
        let len = text.chars().count();
        if i > start && used + len > budget {
            batches.push(start..i);
            start = i;
            used = 0;
        }
        used += len;
    }
    if start < texts.len() {
        batches.push(start..texts.len());
    }
    batches
}

/// The masking-aware interpretation of an `ApplyGuardrail` response.
///
/// Bedrock reports `action = GUARDRAIL_INTERVENED` for BOTH a hard block
/// AND a PII anonymization (mask). The two are told apart by the
/// per-policy actions inside `assessments`: a topic/content/word/
/// contextual-grounding policy hit, or a PII/regex entity with
/// `action = BLOCKED`, is a hard block; a PII/regex entity with
/// `action = ANONYMIZED` (and nothing blocking) is a mask, whose
/// replacement text Bedrock returns in `outputs[].text`. Mirrors
/// LiteLLM's `_should_raise_guardrail_blocked_exception` (raise iff any
/// assessment entry is BLOCKED; otherwise apply the masked output).
#[derive(Debug, PartialEq, Eq)]
enum BedrockOutcome {
    /// `action = NONE` — nothing detected.
    Allow,
    /// A hard block: some policy blocked (topic/content/word/contextual)
    /// or a PII/regex entity had `action = BLOCKED`.
    Block,
    /// Only anonymization occurred. Carries the masked replacement text
    /// per `outputs[]` block, in order and WITHOUT dropping empty entries
    /// — `outputs[i]` must keep aligning with the i-th input content
    /// block for the segment write-back.
    Mask(Vec<String>),
}

/// Classify an `ApplyGuardrail` response into allow / block / mask.
/// Secure by default: an intervention that is neither a recognizable
/// block nor accompanied by masked output is treated as a block.
fn classify_response(
    resp: &ApplyGuardrailOutput,
    guardrail_id: &str,
    row_name: &str,
) -> BedrockOutcome {
    match resp.action() {
        GuardrailAction::None => BedrockOutcome::Allow,
        GuardrailAction::GuardrailIntervened => {
            if resp.assessments().iter().any(assessment_has_hard_block) {
                return BedrockOutcome::Block;
            }
            let masked: Vec<String> = resp
                .outputs()
                .iter()
                .map(|o| o.text().unwrap_or_default().to_owned())
                .collect();
            if masked.iter().all(String::is_empty) {
                // Intervened, no recognizable hard block, no masked
                // output — block rather than risk releasing content whose
                // disposition we can't read.
                BedrockOutcome::Block
            } else {
                BedrockOutcome::Mask(masked)
            }
        }
        other => {
            // Forward-compat: an unknown enum variant from a future SDK
            // upgrade. `intervened` is the active signal, so an unknown
            // action is treated as no-intervention (Allow).
            tracing::warn!(
                guardrail_name = %row_name,
                bedrock_guardrail_id = %guardrail_id,
                action = ?other,
                "unknown ApplyGuardrail action; treating as Allow",
            );
            BedrockOutcome::Allow
        }
    }
}

fn merge_unplaced(
    into: &mut Option<std::collections::BTreeMap<String, u32>>,
    more: Option<std::collections::BTreeMap<String, u32>>,
) {
    if let Some(more) = more {
        crate::Redaction::merge_counts(into.get_or_insert_default(), &more);
    }
}

/// Per-entity counts of what Bedrock ANONYMIZED, for
/// `redacted_entity_counts` telemetry. Keys are the PII entity TYPE
/// (`EMAIL`, `PHONE`, …) or the operator's configured regex name —
/// config-level metadata, never matched values, so the map is safe to
/// log and attach to telemetry (#153 / #932 no-leak criterion). The
/// assessment's `match` fields are deliberately never read.
fn anonymized_counts(resp: &ApplyGuardrailOutput) -> std::collections::BTreeMap<String, u32> {
    let mut counts = std::collections::BTreeMap::new();
    for a in resp.assessments() {
        let Some(sip) = a.sensitive_information_policy() else {
            continue;
        };
        for e in sip.pii_entities() {
            if *e.action() == GuardrailSensitiveInformationPolicyAction::Anonymized {
                *counts.entry(e.r#type().as_str().to_owned()).or_insert(0) += 1;
            }
        }
        for r in sip.regexes() {
            if *r.action() == GuardrailSensitiveInformationPolicyAction::Anonymized {
                let name = r.name().unwrap_or("regex").to_owned();
                *counts.entry(name).or_insert(0) += 1;
            }
        }
    }
    counts
}

/// How many placeholders of each of `names` Bedrock put into `masked`, the
/// rewrite of `text`. The assessment counts a whole call without saying
/// which content block an entity was in, and each masked value reads
/// `{NAME}` in the output: the entity type, or the regex's name.
fn placeholder_counts<'a>(
    text: &str,
    masked: &str,
    names: impl Iterator<Item = &'a String>,
) -> std::collections::BTreeMap<String, u32> {
    names
        .filter_map(|name| {
            let tag = format!("{{{name}}}");
            let new = masked
                .matches(&tag)
                .count()
                .saturating_sub(text.matches(&tag).count());
            (new > 0).then(|| (name.clone(), u32::try_from(new).unwrap_or(u32::MAX)))
        })
        .collect()
}

/// True if the assessment carries any BLOCKING disposition — a
/// topic/content/word/contextual-grounding entry whose `action` is
/// BLOCKED, or a PII/regex entity whose action is BLOCKED (as opposed to
/// ANONYMIZED). Every policy family also has a detect-only mode
/// (`action = NONE`): entries are returned for observability but nothing
/// was suppressed, so their mere presence must NOT be read as a block —
/// mirrors LiteLLM's per-entry BLOCKED check.
fn assessment_has_hard_block(a: &GuardrailAssessment) -> bool {
    use aws_sdk_bedrockruntime::types::{
        GuardrailContentPolicyAction, GuardrailTopicPolicyAction, GuardrailWordPolicyAction,
    };
    let topic_blocked = a.topic_policy().is_some_and(|p| {
        p.topics()
            .iter()
            .any(|t| *t.action() == GuardrailTopicPolicyAction::Blocked)
    });
    let content_blocked = a.content_policy().is_some_and(|p| {
        p.filters()
            .iter()
            .any(|f| *f.action() == GuardrailContentPolicyAction::Blocked)
    });
    let word_blocked = a.word_policy().is_some_and(|p| {
        p.custom_words()
            .iter()
            .any(|w| *w.action() == GuardrailWordPolicyAction::Blocked)
            || p.managed_word_lists()
                .iter()
                .any(|w| *w.action() == GuardrailWordPolicyAction::Blocked)
    });
    let grounding_blocked = a.contextual_grounding_policy().is_some_and(|p| {
        p.filters().iter().any(|f| {
            *f.action()
                == aws_sdk_bedrockruntime::types::GuardrailContextualGroundingPolicyAction::Blocked
        })
    });
    let pii_blocked = a.sensitive_information_policy().is_some_and(|sip| {
        sip.pii_entities()
            .iter()
            .any(|e| *e.action() == GuardrailSensitiveInformationPolicyAction::Blocked)
            || sip
                .regexes()
                .iter()
                .any(|r| *r.action() == GuardrailSensitiveInformationPolicyAction::Blocked)
    });
    topic_blocked || content_blocked || word_blocked || grounding_blocked || pii_blocked
}

/// Failure cause buckets that map onto `guardrail_bypassed_reason`
/// telemetry tags. `ConfigError` is every non-`429` `4xx` AWS answered
/// with (`AccessDeniedException`, `ValidationException`,
/// `ResourceNotFoundException`, …), and credentials the provider chain
/// reports missing or refused before the call is signed — a credential,
/// role, guardrail id or region the operator has to fix, tagged
/// `bedrock_config_error` like
/// the other kinds' `_config_error`. `Other` collapses the rest — 5xx,
/// transport, a response the SDK could not read — onto `bedrock_5xx` so
/// an unrecognised AWS error doesn't leak its internal shape into our
/// wire schema. Both carry the original SDK error detail for the failure
/// log line (#106).
#[derive(Debug)]
enum BedrockFailure {
    Timeout,
    Throttled,
    /// AWS refused the payload for its size. Its own detail is kept so
    /// the log still names the exception; the variant exists separately
    /// because it is the one failure the dispatcher can act on — the
    /// content is re-sent in smaller pieces rather than the request
    /// simply failing (AISIX-Cloud#1386).
    TooLarge {
        detail: String,
    },
    ConfigError {
        detail: String,
        source: Option<String>,
    },
    Other {
        /// Human-readable detail for logs: the modeled service error
        /// (carries the exception code, e.g. AccessDeniedException) or
        /// the dispatch/transport error Display.
        detail: String,
        /// The underlying cause (hyper/rustls/sigv4) when present.
        source: Option<String>,
    },
}

/// Whether `err` carries a credential provider's verdict that the
/// configured credentials are missing or refused.
fn credentials_refused(err: &(dyn std::error::Error + 'static)) -> bool {
    use aws_credential_types::provider::error::CredentialsError;
    let mut cur = Some(err);
    while let Some(e) = cur {
        if let Some(c) = e.downcast_ref::<CredentialsError>() {
            return aisix_gateway::aws_auth::credentials_refused(c);
        }
        cur = e.source();
    }
    false
}

impl BedrockFailure {
    fn from_sdk(err: SdkError<ApplyGuardrailError, Response>) -> Self {
        // ThrottlingException is the SDK's named throttle variant.
        if let SdkError::ServiceError(svc) = &err {
            // Surface the modeled service error — its Debug carries the
            // exception code (AccessDeniedException, ValidationException,
            // …) so the failure log is greppable.
            let detail = format!("{:?}", svc.err());
            // An exhausted per-second quota names text units as a refusal for
            // size does ("... policy text units per second limit exceeded"),
            // but smaller pieces would only spend more of it.
            if detail.to_ascii_lowercase().contains("per second") {
                return Self::Throttled;
            }
            // Size first, and by MESSAGE rather than by exception type:
            // AWS's per-request ceiling is a service quota, so the
            // refusal arrives as a ValidationException in the documented
            // case and has been observed as a throttle in practice —
            // the wording is the reliable signal, not the variant.
            if crate::too_large::body_says_too_large(&detail) {
                return Self::TooLarge { detail };
            }
            let status = svc.raw().status().as_u16();
            if matches!(svc.err(), ApplyGuardrailError::ThrottlingException(_)) || status == 429 {
                return Self::Throttled;
            }
            let source = std::error::Error::source(&err).map(|s| s.to_string());
            if (400..500).contains(&status) {
                return Self::ConfigError { detail, source };
            }
            return Self::Other { detail, source };
        }
        // Missing or refused credentials (a denied sts:AssumeRole, an
        // empty default chain) never reach ApplyGuardrail: they surface
        // while the request is being signed, as the credential provider's
        // own error somewhere in the source chain. The provider bridge
        // reads the same two variants as a credential problem.
        if credentials_refused(&err) {
            return Self::ConfigError {
                detail: err.to_string(),
                source: std::error::Error::source(&err).map(|s| s.to_string()),
            };
        }
        // Dispatch / response / construction / timeout: the SdkError
        // Display names only the variant ("dispatch failure"), and the
        // connector error under it only its kind ("io error"); the cause
        // is further down.
        let detail = match aisix_gateway::upstream_http::transport_diagnostic(&err) {
            Some(cause) => format!("{cause}: {err}"),
            None => err.to_string(),
        };
        // Only a dispatch failure's chain is logged whole: a response
        // error's can quote the screened content from the body.
        let source = std::error::Error::source(&err).map(|s| match err {
            SdkError::DispatchFailure(_) => aisix_gateway::error_with_causes(s),
            _ => s.to_string(),
        });
        Self::Other { detail, source }
    }

    fn bypass_tag(&self) -> &'static str {
        match self {
            Self::Timeout => "bedrock_timeout",
            Self::Throttled => "bedrock_throttled",
            Self::TooLarge { .. } => "bedrock_too_large",
            Self::ConfigError { .. } => "bedrock_config_error",
            Self::Other { .. } => "bedrock_5xx",
        }
    }

    /// Fields for the failure log line: the wire-stable tag plus, for
    /// `ConfigError` and `Other`, the captured SDK error detail and
    /// underlying source.
    fn log_fields(&self) -> (&'static str, Option<&str>, Option<&str>) {
        match self {
            Self::ConfigError { detail, source } | Self::Other { detail, source } => {
                (self.bypass_tag(), Some(detail.as_str()), source.as_deref())
            }
            Self::TooLarge { detail } => (self.bypass_tag(), Some(detail.as_str()), None),
            _ => (self.bypass_tag(), None, None),
        }
    }
}

#[async_trait]
impl Guardrail for BedrockGuardrail {
    /// Its streamed-output hold-back policy applies only when it inspects
    /// output (#466); an input-only attachment must not buffer the response.
    fn runs_on_output(&self) -> bool {
        matches!(
            self.hook_point,
            GuardrailHookPoint::Output | GuardrailHookPoint::Both
        )
    }

    fn runs_on_input(&self) -> bool {
        matches!(
            self.hook_point,
            GuardrailHookPoint::Input | GuardrailHookPoint::Both
        )
    }

    fn fails_closed_on_input(&self) -> bool {
        !self.fail_open
    }

    fn fails_closed_on_output(&self) -> bool {
        !self.output_fail_open
    }

    fn name(&self) -> &'static str {
        // Static name keeps metric cardinality bounded; the row's
        // own name is logged via tracing fields when we hit a
        // failure path.
        "bedrock"
    }

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        self.check_input_unmaskable(req).await.verdict
    }

    async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
        self.check_output_unmaskable(resp).await.verdict
    }

    async fn check_input_unmaskable(&self, req: &ChatFormat) -> SegmentsOutcome {
        self.moderate_joined(&[collect_input_text(req)], true)
            .await
            .release_mask()
    }

    async fn check_output_unmaskable(&self, resp: &ChatResponse) -> SegmentsOutcome {
        self.moderate_joined(&[resp.guardrail_output_text()], false)
            .await
            .release_mask()
    }

    /// Bedrock moderates via the segment pass on call sites that support
    /// mask write-back; those sites pair `moderate_*_segments` with
    /// `check_*_non_segment`, so the guardrail is called exactly once.
    fn moderates_segments(&self) -> bool {
        true
    }

    async fn moderate_input_segments(&self, texts: &[String]) -> SegmentsOutcome {
        if !matches!(
            self.hook_point,
            GuardrailHookPoint::Input | GuardrailHookPoint::Both
        ) {
            return SegmentsOutcome::allow();
        }
        if texts.iter().all(|t| crate::chunk::is_blank(t)) {
            // Nothing to scan — Bedrock would 400 on empty content.
            return SegmentsOutcome::allow();
        }
        self.apply_segments(GuardrailContentSource::Input, texts)
            .await
    }

    async fn moderate_output_segments(&self, texts: &[String]) -> SegmentsOutcome {
        if !matches!(
            self.hook_point,
            GuardrailHookPoint::Output | GuardrailHookPoint::Both
        ) {
            return SegmentsOutcome::allow();
        }
        if texts.iter().all(|t| crate::chunk::is_blank(t)) {
            return SegmentsOutcome::allow();
        }
        self.apply_segments(GuardrailContentSource::Output, texts)
            .await
    }

    async fn moderate_joined_segments(
        &self,
        texts: &[String],
        marks: &[SegmentMark],
        input: bool,
        _model: Option<&str>,
    ) -> SegmentsOutcome {
        self.moderate_joined(texts, input)
            .await
            .settle_unwritable(texts, marks)
    }
}

/// Concatenate the request's user-visible message contents into one
/// blob. Bedrock's `ApplyGuardrail` takes a single text block per
/// call — combining the messages here avoids paying for one call
/// per turn while keeping the same semantic coverage.
fn collect_input_text(req: &ChatFormat) -> String {
    req.messages
        .iter()
        .map(crate::message_scan_text)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    impl BedrockGuardrail {
        async fn apply(&self, source: GuardrailContentSource, text: String) -> GuardrailVerdict {
            self.apply_joined(source, &[text]).await.verdict
        }
    }
    use aisix_core::models::{BedrockAWSCredentials, BedrockConfig, BedrockLatencyMode};

    // --- classify_response: block vs mask vs allow (#932 bedrock) ---------
    mod classify {
        use super::super::{assessment_has_hard_block, classify_response, BedrockOutcome};
        use aws_sdk_bedrockruntime::operation::apply_guardrail::ApplyGuardrailOutput;
        use aws_sdk_bedrockruntime::types::{
            GuardrailAction, GuardrailAssessment, GuardrailOutputContent, GuardrailPiiEntityFilter,
            GuardrailPiiEntityType, GuardrailSensitiveInformationPolicyAction as PiiAction,
            GuardrailSensitiveInformationPolicyAssessment, GuardrailTopic,
            GuardrailTopicPolicyAction, GuardrailTopicPolicyAssessment, GuardrailTopicType,
        };

        fn resp(
            action: GuardrailAction,
            outputs: Vec<&str>,
            assessments: Vec<GuardrailAssessment>,
        ) -> ApplyGuardrailOutput {
            ApplyGuardrailOutput::builder()
                .action(action)
                .set_outputs(Some(
                    outputs
                        .into_iter()
                        .map(|t| GuardrailOutputContent::builder().text(t).build())
                        .collect(),
                ))
                .set_assessments(Some(assessments))
                .build()
                .expect("action/outputs/assessments all set")
        }

        fn pii(action: PiiAction) -> GuardrailAssessment {
            let entity = GuardrailPiiEntityFilter::builder()
                .r#match("alice@example.com")
                .r#type(GuardrailPiiEntityType::Email)
                .action(action)
                .build()
                .unwrap();
            let sip = GuardrailSensitiveInformationPolicyAssessment::builder()
                .pii_entities(entity)
                .set_regexes(Some(vec![]))
                .build()
                .unwrap();
            GuardrailAssessment::builder()
                .sensitive_information_policy(sip)
                .build()
        }

        fn topic_with(action: GuardrailTopicPolicyAction) -> GuardrailAssessment {
            let t = GuardrailTopic::builder()
                .name("blocked-topic")
                .r#type(GuardrailTopicType::Deny)
                .action(action)
                .build()
                .unwrap();
            let tp = GuardrailTopicPolicyAssessment::builder()
                .topics(t)
                .build()
                .unwrap();
            GuardrailAssessment::builder().topic_policy(tp).build()
        }

        fn topic() -> GuardrailAssessment {
            topic_with(GuardrailTopicPolicyAction::Blocked)
        }

        #[test]
        fn action_none_is_allow() {
            let r = resp(GuardrailAction::None, vec![], vec![]);
            assert_eq!(classify_response(&r, "gid", "row"), BedrockOutcome::Allow);
        }

        #[test]
        fn anonymized_pii_with_masked_output_is_mask() {
            let r = resp(
                GuardrailAction::GuardrailIntervened,
                vec!["contact {EMAIL} about the order"],
                vec![pii(PiiAction::Anonymized)],
            );
            assert_eq!(
                classify_response(&r, "gid", "row"),
                BedrockOutcome::Mask(vec!["contact {EMAIL} about the order".to_owned()])
            );
        }

        #[test]
        fn blocked_pii_is_block() {
            let r = resp(
                GuardrailAction::GuardrailIntervened,
                vec!["irrelevant"],
                vec![pii(PiiAction::Blocked)],
            );
            assert_eq!(classify_response(&r, "gid", "row"), BedrockOutcome::Block);
        }

        #[test]
        fn topic_policy_hit_is_block_even_with_masked_output() {
            // A hard block (topic) wins even if masked output is present.
            let r = resp(
                GuardrailAction::GuardrailIntervened,
                vec!["masked text"],
                vec![topic()],
            );
            assert_eq!(classify_response(&r, "gid", "row"), BedrockOutcome::Block);
        }

        #[test]
        fn mixed_anonymized_and_blocked_is_block() {
            let r = resp(
                GuardrailAction::GuardrailIntervened,
                vec!["masked"],
                vec![pii(PiiAction::Anonymized), pii(PiiAction::Blocked)],
            );
            assert_eq!(classify_response(&r, "gid", "row"), BedrockOutcome::Block);
        }

        #[test]
        fn intervened_without_hard_block_or_masked_output_is_block() {
            // Secure default: an intervention we can't read as a mask blocks.
            let r = resp(GuardrailAction::GuardrailIntervened, vec![], vec![]);
            assert_eq!(classify_response(&r, "gid", "row"), BedrockOutcome::Block);
        }

        #[test]
        fn hard_block_helper_only_true_for_blocking_dispositions() {
            assert!(!assessment_has_hard_block(&pii(PiiAction::Anonymized)));
            assert!(assessment_has_hard_block(&pii(PiiAction::Blocked)));
            assert!(assessment_has_hard_block(&topic()));
            // Detect-only (`action=NONE`) entries are observability
            // metadata, not a block.
            assert!(!assessment_has_hard_block(&topic_with(
                GuardrailTopicPolicyAction::None
            )));
        }

        /// A detect-mode (`action=NONE`) topic entry alongside an
        /// ANONYMIZED PII entity must classify as Mask — the topic
        /// policy observed but did not suppress anything.
        #[test]
        fn detect_only_topic_does_not_turn_mask_into_block() {
            let r = resp(
                GuardrailAction::GuardrailIntervened,
                vec!["contact {EMAIL}"],
                vec![
                    topic_with(GuardrailTopicPolicyAction::None),
                    pii(PiiAction::Anonymized),
                ],
            );
            assert_eq!(
                classify_response(&r, "gid", "row"),
                BedrockOutcome::Mask(vec!["contact {EMAIL}".to_owned()])
            );
        }

        /// Positional integrity: an empty `outputs[]` entry is preserved,
        /// not dropped — `outputs[i]` must keep aligning with the i-th
        /// input content block for the segment write-back.
        #[test]
        fn mask_preserves_empty_output_positions() {
            let r = resp(
                GuardrailAction::GuardrailIntervened,
                vec!["", "masked tail"],
                vec![pii(PiiAction::Anonymized)],
            );
            assert_eq!(
                classify_response(&r, "gid", "row"),
                BedrockOutcome::Mask(vec![String::new(), "masked tail".to_owned()])
            );
        }

        /// The anonymized-entity counts read TYPE/name metadata only —
        /// the matched value ("alice@example.com" in the fixture) never
        /// appears in a key.
        #[test]
        fn anonymized_counts_carry_types_not_values() {
            let r = resp(
                GuardrailAction::GuardrailIntervened,
                vec!["{EMAIL}"],
                vec![pii(PiiAction::Anonymized), pii(PiiAction::Anonymized)],
            );
            let counts = super::super::anonymized_counts(&r);
            assert_eq!(counts.get("EMAIL"), Some(&2));
            assert_eq!(counts.len(), 1);
            assert!(
                !counts.keys().any(|k| k.contains("alice")),
                "matched values must never leak into count keys",
            );
        }

        /// BLOCKED entities don't show up in the anonymize counts.
        #[test]
        fn anonymized_counts_skip_blocked_entities() {
            let r = resp(
                GuardrailAction::GuardrailIntervened,
                vec![],
                vec![pii(PiiAction::Blocked)],
            );
            assert!(super::super::anonymized_counts(&r).is_empty());
        }
    }

    fn cfg() -> BedrockConfig {
        BedrockConfig {
            guardrail_id: "abcdefgh1234".into(),
            guardrail_version: "DRAFT".into(),
            region: "us-east-1".into(),
            aws_credentials: BedrockAWSCredentials::Static {
                access_key_id: "AKIAEXAMPLE".into(),
                secret_access_key: "TEST".into(),
                session_token: None,
                role_arn: None,
                external_id: None,
                role_session_name: None,
            },
            latency_mode: BedrockLatencyMode::Serial,
            // Default fail-closed output (cp-api omits the field when unset).
            output_fail_open: false,
        }
    }

    /// Pin the failure-tag mapping. Operators see these strings in
    /// `usage_events.guardrail_bypassed_reason`; a regression that
    /// renames `bedrock_5xx` to `bedrock_5xx_error` would
    /// retroactively hide bypass events from the dashboard's filter.
    #[test]
    fn bypass_tags_match_wire_contract() {
        assert_eq!(BedrockFailure::Timeout.bypass_tag(), "bedrock_timeout");
        assert_eq!(BedrockFailure::Throttled.bypass_tag(), "bedrock_throttled");
        assert_eq!(
            BedrockFailure::Other {
                detail: "x".into(),
                source: None,
            }
            .bypass_tag(),
            "bedrock_5xx",
        );
        assert_eq!(
            BedrockFailure::ConfigError {
                detail: "x".into(),
                source: None,
            }
            .bypass_tag(),
            "bedrock_config_error",
        );
    }

    /// #106: the `Other` bucket keeps the wire-stable `bedrock_5xx`
    /// tag but surfaces the captured SDK error detail + source so the
    /// failure log line is greppable. The non-`Other` buckets carry no
    /// extra detail.
    #[test]
    fn other_failure_log_fields_carry_detail_and_source() {
        let f = BedrockFailure::Other {
            detail: "InternalServerException(...)".into(),
            source: Some("dispatch failure: connection refused".into()),
        };
        let (tag, detail, source) = f.log_fields();
        assert_eq!(tag, "bedrock_5xx");
        assert_eq!(detail, Some("InternalServerException(...)"));
        assert_eq!(source, Some("dispatch failure: connection refused"));

        let (tag, detail, source) = BedrockFailure::Timeout.log_fields();
        assert_eq!(tag, "bedrock_timeout");
        assert_eq!(detail, None);
        assert_eq!(source, None);
    }

    /// `handle_failure` is the integration point between the SDK
    /// error mapper and the verdict — this test pins both
    /// `fail_open` paths without needing a live Bedrock client.
    /// We construct a BedrockGuardrail with a placeholder client
    /// that we never actually call (.apply() is what would call it).
    #[tokio::test]
    async fn timeout_with_fail_open_true_returns_bypass() {
        let g = build_test(true);
        let v = g.handle_failure(BedrockFailure::Timeout, g.fail_open);
        match v {
            GuardrailVerdict::Bypass { reason } => assert_eq!(reason, "bedrock_timeout"),
            other => panic!("expected Bypass, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn timeout_with_fail_open_false_returns_block() {
        let g = build_test(false);
        let v = g.handle_failure(BedrockFailure::Timeout, g.fail_open);
        assert!(v.is_block(), "expected Block, got {v:?}");
    }

    #[tokio::test]
    async fn throttle_with_fail_open_true_tags_throttled() {
        let g = build_test(true);
        let v = g.handle_failure(BedrockFailure::Throttled, g.fail_open);
        match v {
            GuardrailVerdict::Bypass { reason } => assert_eq!(reason, "bedrock_throttled"),
            other => panic!("expected Bypass, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn other_5xx_with_fail_open_true_tags_5xx() {
        let g = build_test(true);
        let v = g.handle_failure(
            BedrockFailure::Other {
                detail: "InternalServerException(...)".into(),
                source: None,
            },
            g.fail_open,
        );
        match v {
            GuardrailVerdict::Bypass { reason } => assert_eq!(reason, "bedrock_5xx"),
            other => panic!("expected Bypass, got {other:?}"),
        }
    }

    /// The OUTPUT hook follows `output_fail_open`, which defaults to
    /// fail-closed even when the input-side `fail_open` is true. A Bedrock
    /// outage on the output side must therefore Block, not release unscanned
    /// model output. This is the P1-3 fix: the single `fail_open` no longer
    /// governs both hooks.
    #[tokio::test]
    async fn output_hook_defaults_fail_closed_even_when_input_fail_open() {
        // build_test sets input fail_open=true; cfg() leaves output_fail_open
        // at its serde default (false).
        let g = build_test(true);
        assert!(g.fail_open, "input fail_open is true in this fixture");
        assert!(!g.output_fail_open, "output must default fail-closed");
        // Input side bypasses (fail_open=true)...
        assert!(g
            .handle_failure(
                BedrockFailure::Timeout,
                g.fail_open_for(&GuardrailContentSource::Input)
            )
            .is_bypass());
        // ...output side blocks (output_fail_open=false).
        assert!(g
            .handle_failure(
                BedrockFailure::Timeout,
                g.fail_open_for(&GuardrailContentSource::Output),
            )
            .is_block());
    }

    /// Operators can still opt the output hook back into fail-open by setting
    /// `output_fail_open: true` — then an outage bypasses on output too. The
    /// input policy here is the opposite (`fail_open=false`) so the test
    /// proves the output hook uses its OWN policy, not the input one.
    #[tokio::test]
    async fn output_fail_open_true_bypasses_on_output() {
        let mut c = cfg();
        c.output_fail_open = true;
        let g = BedrockGuardrail::new("row", &c, GuardrailHookPoint::Both, false, None);
        // Output opted into fail-open → bypass.
        assert!(g
            .handle_failure(
                BedrockFailure::Timeout,
                g.fail_open_for(&GuardrailContentSource::Output),
            )
            .is_bypass());
        // Input still fails closed → block (proves the two policies are split).
        assert!(g
            .handle_failure(
                BedrockFailure::Timeout,
                g.fail_open_for(&GuardrailContentSource::Input),
            )
            .is_block());
    }

    /// Hook-point gating: an Output-only row must allow input checks
    /// without ever hitting AWS. We assert via Allow, never reaching
    /// the apply() codepath.
    #[tokio::test]
    async fn output_only_row_skips_input_check() {
        let mut g = build_test(true);
        g.hook_point = GuardrailHookPoint::Output;
        let req = ChatFormat::new("m", vec![aisix_gateway::ChatMessage::user("hello")]);
        // If apply() were reached with bad creds, the SDK would
        // panic at runtime; Allow proves we short-circuited at the
        // hook-point gate.
        let v = g.check_input(&req).await;
        assert_eq!(v, GuardrailVerdict::Allow);
    }

    fn build_test(fail_open: bool) -> BedrockGuardrail {
        // None → SDK default endpoint (we never call .apply() in
        // these tests, so it doesn't matter that it would point at
        // real AWS).
        BedrockGuardrail::new(
            "test-row",
            &cfg(),
            GuardrailHookPoint::Both,
            fail_open,
            None,
        )
    }

    // --- wiremock integration tests --------------------------------
    //
    // The unit tests above exercise the failure-mapping logic
    // (`handle_failure`) directly. These tests stand up a local
    // wiremock server, point the SDK client at it via
    // `endpoint_url`, and exercise `apply()` end-to-end including:
    //
    //   * SDK-level request serialization (ApplyGuardrail HTTP body)
    //   * sigv4 signing + transport
    //   * Response deserialization back into the SDK's typed shape
    //   * Verdict translation (Allow / Block / Bypass)
    //
    // We don't try to assert on the exact HTTP path — different SDK
    // versions encode the URL slightly differently (the v1 shape is
    // POST /guardrail/{id}/version/{ver}/apply); broad path matching
    // keeps the test robust to SDK upgrades.

    use aws_sdk_bedrockruntime::types::GuardrailContentSource;
    use serde_json::json;
    use wiremock::matchers::{method, path_regex};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// The guardrail's Bedrock client is the process's second AWS SDK
    /// client, and it used to carry no `TimeoutConfig` at all — so the
    /// SDK's default plugins quietly substituted their own 3.1s dial
    /// budget in place of `upstream.connect_timeout`. Nothing else
    /// notices: the call still works, it just dials on a budget the
    /// operator never set.
    #[test]
    fn the_guardrail_client_dials_on_the_configured_connect_timeout() {
        let configured = aisix_gateway::upstream_http::config().connect_timeout;
        assert!(configured.is_some(), "the default must bound the dial");
        let g = build_with_endpoint("http://127.0.0.1:1".into(), false);
        assert_eq!(
            g.client
                .config()
                .timeout_config()
                .and_then(|t| t.connect_timeout()),
            configured,
        );
    }

    fn build_with_endpoint(endpoint: String, fail_open: bool) -> BedrockGuardrail {
        BedrockGuardrail::with_endpoint(
            "wiremock-test",
            &cfg(),
            GuardrailHookPoint::Both,
            fail_open,
            Some(endpoint),
        )
    }

    // --- reactive split on an over-limit refusal (AISIX-Cloud#1386) ------
    //
    // AWS's per-request ceiling is a service quota that varies by region,
    // policy type and tier and is adjustable per account, so it cannot be
    // known here and cannot be enforced ahead of the call. These mocks
    // stand in for whatever ceiling the account has: they refuse a body
    // over `LIMIT` the way AWS does — a ValidationException whose message
    // names text units — and accept anything under it.

    const MOCK_LIMIT: usize = 4_000;

    fn clean_body() -> serde_json::Value {
        json!({
            "action": "NONE",
            "outputs": [],
            "assessments": [],
            "usage": {
                "topicPolicyUnits": 0, "contentPolicyUnits": 0, "wordPolicyUnits": 0,
                "sensitiveInformationPolicyUnits": 0,
                "sensitiveInformationPolicyFreeUnits": 0,
                "contextualGroundingPolicyUnits": 0
            }
        })
    }

    /// Refuses any request body over `MOCK_LIMIT` bytes with AWS's
    /// size wording; otherwise answers clean. Records every body it saw
    /// so a test can prove the whole content was submitted.
    struct SizeLimitedBedrock {
        seen: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        refused: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl wiremock::Respond for SizeLimitedBedrock {
        fn respond(&self, request: &wiremock::Request) -> ResponseTemplate {
            let body = String::from_utf8_lossy(&request.body).to_string();
            if body.len() > MOCK_LIMIT {
                self.refused
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                return ResponseTemplate::new(400)
                    .append_header("x-amzn-errortype", "ValidationException")
                    .set_body_json(json!({
                        "message": "Input is too long: the request exceeds the maximum \
                                    input size in text units for this guardrail"
                    }));
            }
            self.seen.lock().unwrap().push(body);
            ResponseTemplate::new(200).set_body_json(clean_body())
        }
    }

    /// The whole point: content AWS refuses is re-sent in pieces until it
    /// is all scanned, instead of the request simply failing. Every
    /// segment must appear in something the mock accepted.
    #[tokio::test]
    async fn over_limit_payload_is_resent_in_batches_until_all_scanned() {
        let server = MockServer::builder().start().await;
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let refused = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(SizeLimitedBedrock {
                seen: seen.clone(),
                refused: refused.clone(),
            })
            .mount(&server)
            .await;

        // Four slots, each well under the ceiling alone but far over it
        // together, plus a distinct marker per slot.
        let texts: Vec<String> = (0..4)
            .map(|i| format!("MARKER{i}{}", "x".repeat(1_500)))
            .collect();

        let g = build_with_endpoint(server.uri(), false);
        let outcome = g
            .apply_segments(GuardrailContentSource::Input, &texts)
            .await;

        assert_eq!(
            outcome.verdict,
            GuardrailVerdict::Allow,
            "a clean split must not fail the request",
        );
        assert!(
            refused.load(std::sync::atomic::Ordering::SeqCst) > 0,
            "the payload was never refused — this test would pass without any split",
        );
        let accepted = seen.lock().unwrap().concat();
        for i in 0..4 {
            assert!(
                accepted.contains(&format!("MARKER{i}")),
                "slot {i} never reached the provider — it was dropped, not split",
            );
        }
    }

    /// A single slot bigger than the ceiling has no other slots to group
    /// with, so its own text must be divided rather than the request
    /// failing.
    #[tokio::test]
    async fn single_over_limit_slot_has_its_text_split() {
        let server = MockServer::builder().start().await;
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let refused = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(SizeLimitedBedrock {
                seen: seen.clone(),
                refused: refused.clone(),
            })
            .mount(&server)
            .await;

        // One slot, several times the ceiling, whitespace-separated so
        // the split has boundaries to prefer. Sized well past MOCK_LIMIT
        // so the refusal path is certain to fire — the assertion below
        // pins that it did.
        let text = (0..2_000)
            .map(|i| format!("token{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let g = build_with_endpoint(server.uri(), false);
        let v = g.apply(GuardrailContentSource::Input, text.clone()).await;

        assert_eq!(v, GuardrailVerdict::Allow);
        assert!(
            refused.load(std::sync::atomic::Ordering::SeqCst) > 0,
            "the slot was never refused — this test would pass without any split",
        );
        let accepted = seen.lock().unwrap().concat();
        assert!(
            accepted.contains("token0") && accepted.contains("token1999"),
            "both ends of the oversized slot must be scanned",
        );
    }

    /// A block found in any piece ends the scan — the split must not let
    /// a later clean piece overwrite an earlier refusal.
    #[tokio::test]
    async fn a_block_in_any_piece_blocks_the_request() {
        let server = MockServer::builder().start().await;
        struct BlockOnMarker;
        impl wiremock::Respond for BlockOnMarker {
            fn respond(&self, request: &wiremock::Request) -> ResponseTemplate {
                let body = String::from_utf8_lossy(&request.body).to_string();
                if body.len() > MOCK_LIMIT {
                    return ResponseTemplate::new(400)
                        .append_header("x-amzn-errortype", "ValidationException")
                        .set_body_json(json!({ "message": "exceeds the maximum input size" }));
                }
                if body.contains("FORBIDDEN") {
                    return ResponseTemplate::new(200).set_body_json(json!({
                        "action": "GUARDRAIL_INTERVENED",
                        "outputs": [{ "text": "blocked" }],
                        "assessments": [{
                            "topicPolicy": { "topics": [
                                { "name": "t", "type": "DENY", "action": "BLOCKED" }
                            ]}
                        }],
                        "usage": {
                            "topicPolicyUnits": 1, "contentPolicyUnits": 0,
                            "wordPolicyUnits": 0, "sensitiveInformationPolicyUnits": 0,
                            "sensitiveInformationPolicyFreeUnits": 0,
                            "contextualGroundingPolicyUnits": 0
                        }
                    }));
                }
                ResponseTemplate::new(200).set_body_json(clean_body())
            }
        }
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(BlockOnMarker)
            .mount(&server)
            .await;

        // The offending content sits in the LAST slot, so a split that
        // stopped early would miss it.
        let mut texts: Vec<String> = (0..3)
            .map(|i| format!("clean{i}{}", "x".repeat(1_500)))
            .collect();
        texts.push("FORBIDDEN".to_owned());

        let g = build_with_endpoint(server.uri(), false);
        let outcome = g
            .apply_segments(GuardrailContentSource::Input, &texts)
            .await;
        assert!(
            outcome.verdict.is_block(),
            "a block in the final batch must still block the request",
        );
    }

    /// A payload AWS accepts must still cost exactly one call — the
    /// split is reactive, so it must not add round trips to traffic that
    /// never had a size problem.
    #[tokio::test]
    async fn accepted_payload_is_still_a_single_call() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(clean_body()))
            .expect(1)
            .mount(&server)
            .await;
        let g = build_with_endpoint(server.uri(), false);
        let texts = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let outcome = g
            .apply_segments(GuardrailContentSource::Input, &texts)
            .await;
        assert_eq!(outcome.verdict, GuardrailVerdict::Allow);
    }

    /// A refusal we cannot make smaller still fails — and fails as a size
    /// problem, not as an outage or a throttle, so the operator is told
    /// what actually to change.
    #[tokio::test]
    async fn unsplittable_refusal_reports_too_large() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(
                ResponseTemplate::new(400)
                    .append_header("x-amzn-errortype", "ValidationException")
                    .set_body_json(json!({ "message": "exceeds the maximum input size" })),
            )
            .mount(&server)
            .await;
        let g = build_with_endpoint(server.uri(), true);
        // A single short slot: nothing to batch, nothing to divide.
        let v = g.apply(GuardrailContentSource::Input, "hi".into()).await;
        match v {
            GuardrailVerdict::Bypass { reason } => assert_eq!(reason, "bedrock_too_large"),
            other => panic!("expected a size-tagged bypass, got {other:?}"),
        }
    }

    /// `fail_open: true`: a part of a divided payload whose call fails goes
    /// out as it was, beside the masks and blocks of the other parts.
    #[tokio::test]
    async fn failing_open_on_one_part_keeps_what_the_others_found() {
        struct R;
        impl wiremock::Respond for R {
            fn respond(&self, request: &wiremock::Request) -> ResponseTemplate {
                let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
                let blocks = body["content"].as_array().unwrap();
                let text = blocks[0]["text"]["text"].as_str().unwrap();
                if blocks.len() > 1 || (text.contains("a@b.c") && text.contains("outage")) {
                    return ResponseTemplate::new(400)
                        .append_header("x-amzn-errortype", "ValidationException")
                        .set_body_json(json!({ "message": "exceeds the maximum input size" }));
                }
                if text.contains("outage") {
                    return ResponseTemplate::new(403)
                        .append_header("x-amzn-errortype", "AccessDeniedException")
                        .set_body_json(json!({ "message": "no" }));
                }
                let masked = text.replace("a@b.c", "{EMAIL}");
                ResponseTemplate::new(200).set_body_json(match masked == text {
                    true => json!({ "action": "NONE", "outputs": [], "assessments": [] }),
                    false => anonymized_body(vec![&masked]),
                })
            }
        }
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(R)
            .mount(&server)
            .await;
        let texts = ["mail to a@b.c", "outage today"].map(str::to_owned);
        let masked = Some(vec![
            "mail to {EMAIL}".to_owned(),
            "outage today".to_owned(),
        ]);
        let source = GuardrailContentSource::Input;

        let open = build_with_endpoint(server.uri(), true);
        for out in [
            open.apply_segments(source.clone(), &texts).await,
            open.apply_joined(source.clone(), &texts).await,
        ] {
            assert_eq!(out.verdict.bypass_reason(), Some("bedrock_config_error"));
            assert_eq!(out.masked, masked);
        }
        let closed = build_with_endpoint(server.uri(), false);
        let out = closed.apply_segments(source, &texts).await;
        assert!(out.verdict.is_block() && out.masked.is_none(), "{out:?}");
    }

    /// An exhausted per-second quota is a throttle, though it names text
    /// units: sending the content again in pieces spends more of it.
    #[tokio::test]
    async fn a_text_unit_rate_refusal_is_a_throttle_and_not_split() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(ResponseTemplate::new(429).set_body_json(json!({
                "__type": "ThrottlingException",
                "message": "Content filter policy text units per second limit exceeded"
            })))
            .mount(&server)
            .await;
        let g = build_with_endpoint(server.uri(), true);
        let texts = ["first text", "second text"].map(str::to_owned);
        let out = g
            .apply_segments(GuardrailContentSource::Input, &texts)
            .await;
        assert_eq!(out.verdict.bypass_reason(), Some("bedrock_throttled"));
        for request in server.received_requests().await.unwrap() {
            let body = String::from_utf8(request.body).unwrap();
            assert!(
                body.contains("first text") && body.contains("second text"),
                "split: {body}"
            );
        }
    }

    #[test]
    fn batching_keeps_slots_whole_and_ordered() {
        let (a, b, c) = ("a".repeat(60), "b".repeat(60), "c".repeat(10));
        // 60+60 exceeds 100, so it must split; every slot is in one batch.
        assert_eq!(batch_by_chars(&[&a, &b, &c], 100), [0..1, 1..3]);
        // A slot bigger than the budget becomes its own batch rather than
        // being dropped — apply_split divides its text instead.
        assert_eq!(batch_by_chars(&[&"z".repeat(500)], 100).len(), 1);
    }

    /// Happy-path: Bedrock returns `action=NONE` → Allow. This is the
    /// most common production response (the operator's guardrail
    /// didn't fire). Also pins that the request actually hits
    /// `apply_guardrail` — wiremock's mounted matcher requires
    /// exactly one POST under `/guardrail/.../apply`.
    #[tokio::test]
    async fn apply_returns_allow_on_action_none() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "action": "NONE",
                "outputs": [],
                "assessments": [],
                "usage": {
                    "topicPolicyUnits": 0,
                    "contentPolicyUnits": 0,
                    "wordPolicyUnits": 0,
                    "sensitiveInformationPolicyUnits": 0,
                    "sensitiveInformationPolicyFreeUnits": 0,
                    "contextualGroundingPolicyUnits": 0
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let g = build_with_endpoint(server.uri(), true);
        let v = g.apply(GuardrailContentSource::Input, "hello".into()).await;
        assert_eq!(v, GuardrailVerdict::Allow);
    }

    /// `action=GUARDRAIL_INTERVENED` → Block. Operator's policy
    /// fired (PII / topic / word filter etc.) and the request
    /// should never reach the upstream LLM.
    #[tokio::test]
    async fn apply_returns_block_on_action_intervened() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "action": "GUARDRAIL_INTERVENED",
                "outputs": [{ "text": "I cannot help with that request." }],
                "assessments": [],
                "usage": {
                    "topicPolicyUnits": 1,
                    "contentPolicyUnits": 0,
                    "wordPolicyUnits": 0,
                    "sensitiveInformationPolicyUnits": 0,
                    "sensitiveInformationPolicyFreeUnits": 0,
                    "contextualGroundingPolicyUnits": 0
                }
            })))
            .mount(&server)
            .await;

        let g = build_with_endpoint(server.uri(), true);
        let v = g
            .apply(GuardrailContentSource::Input, "leak something".into())
            .await;
        match v {
            GuardrailVerdict::Block { reason, .. } => {
                assert!(
                    reason.contains("abcdefgh1234"),
                    "block reason should mention guardrail_id, got {reason}",
                );
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    /// HTTP 500 + `fail_open=true` → Bypass tagged `bedrock_5xx`.
    /// The SDK retries 500s a couple of times by default (we set
    /// `sleep_impl` for that). wiremock returns 500 every time, so
    /// the SDK gives up and we map the failure.
    #[tokio::test]
    async fn apply_5xx_with_fail_open_true_returns_bypass() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "__type": "InternalServerException",
                "message": "Bedrock is having a bad day"
            })))
            .mount(&server)
            .await;

        let g = build_with_endpoint(server.uri(), true);
        let v = g
            .apply(GuardrailContentSource::Input, "anything".into())
            .await;
        match v {
            GuardrailVerdict::Bypass { reason } => assert_eq!(reason, "bedrock_5xx"),
            other => panic!("expected Bypass, got {other:?}"),
        }
    }

    /// HTTP 500 + `fail_open=false` → Block. Operator chose to
    /// block on Bedrock outage (correctness over availability).
    #[tokio::test]
    async fn apply_5xx_with_fail_open_false_returns_block() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "__type": "InternalServerException",
                "message": "Bedrock is having a bad day"
            })))
            .mount(&server)
            .await;

        let g = build_with_endpoint(server.uri(), false);
        let v = g
            .apply(GuardrailContentSource::Input, "anything".into())
            .await;
        assert!(v.is_block(), "expected Block, got {v:?}");
    }

    /// 429 ThrottlingException → tagged `bedrock_throttled`. Distinct
    /// from generic 5xx because operators triage AWS-quota issues
    /// differently from Bedrock service outages.
    #[tokio::test]
    async fn apply_429_throttling_with_fail_open_tags_throttled() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(ResponseTemplate::new(429).set_body_json(json!({
                "__type": "ThrottlingException",
                "message": "Rate exceeded"
            })))
            .mount(&server)
            .await;

        let g = build_with_endpoint(server.uri(), true);
        let v = g
            .apply(GuardrailContentSource::Input, "anything".into())
            .await;
        match v {
            GuardrailVerdict::Bypass { reason } => assert_eq!(reason, "bedrock_throttled"),
            other => panic!("expected Bypass(bedrock_throttled), got {other:?}"),
        }
    }

    // The endpoint-override pass-through (Config field →
    // BedrockGuardrail::new → with_endpoint) is exercised by the
    // wiremock tests above, which thread the URL in via the public
    // `new()` constructor. The Config-loading side (env var
    // `AISIX_BEDROCK_ENDPOINT_URL` → `Config::bedrock_endpoint_url`)
    // is covered by `aisix-core`'s config tests. The end-to-end
    // contract — operator sets env var, DP redirects Bedrock calls —
    // is verified by the downstream e2e suite against a real
    // fakecloud sidecar.

    /// `latency_mode=timed` + Bedrock takes longer than the timeout
    /// → tagged `bedrock_timeout`. wiremock's `set_delay` makes the
    /// server hang past our 100ms timeout.
    #[tokio::test]
    async fn apply_timed_mode_aborts_at_timeout_and_tags_timeout() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_millis(800))
                    .set_body_json(json!({
                        "action": "NONE",
                        "outputs": [],
                        "assessments": [],
                        "usage": {
                            "topicPolicyUnits": 0,
                            "contentPolicyUnits": 0,
                            "wordPolicyUnits": 0,
                            "sensitiveInformationPolicyUnits": 0,
                            "sensitiveInformationPolicyFreeUnits": 0,
                            "contextualGroundingPolicyUnits": 0
                        }
                    })),
            )
            .mount(&server)
            .await;

        let mut tight = cfg();
        tight.latency_mode = BedrockLatencyMode::Timed { timeout_ms: 100 };
        let g = BedrockGuardrail::with_endpoint(
            "timed-test",
            &tight,
            GuardrailHookPoint::Both,
            /* fail_open */ true,
            Some(server.uri()),
        );
        let v = g
            .apply(GuardrailContentSource::Input, "anything".into())
            .await;
        match v {
            GuardrailVerdict::Bypass { reason } => assert_eq!(reason, "bedrock_timeout"),
            other => panic!("expected Bypass(bedrock_timeout), got {other:?}"),
        }
    }

    // --- segment mode (mask write-back, #932 bedrock follow-up) ----------

    fn anonymized_body(outputs: Vec<&str>) -> serde_json::Value {
        json!({
            "action": "GUARDRAIL_INTERVENED",
            "outputs": outputs.into_iter().map(|t| json!({"text": t})).collect::<Vec<_>>(),
            "assessments": [{
                "sensitiveInformationPolicy": {
                    "piiEntities": [
                        {"match": "alice@example.com", "type": "EMAIL", "action": "ANONYMIZED"}
                    ],
                    "regexes": []
                }
            }],
            "usage": {
                "topicPolicyUnits": 0,
                "contentPolicyUnits": 0,
                "wordPolicyUnits": 0,
                "sensitiveInformationPolicyUnits": 1,
                "sensitiveInformationPolicyFreeUnits": 0,
                "contextualGroundingPolicyUnits": 0
            }
        })
    }

    /// Segment mode sends ONE call with one content block per text slot,
    /// and an aligned ANONYMIZED response comes back as positional masked
    /// texts + entity-type counts.
    #[tokio::test]
    async fn apply_segments_keeps_a_blank_slot_without_sending_it() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(anonymized_body(vec!["seg one", "mail {EMAIL} now"])),
            )
            .expect(1)
            .mount(&server)
            .await;

        let g = build_with_endpoint(server.uri(), true);
        let texts = vec![
            "seg one".to_owned(),
            "\n\n".to_owned(),
            "mail alice@example.com now".to_owned(),
        ];
        let outcome = g
            .apply_segments(GuardrailContentSource::Output, &texts)
            .await;

        assert_eq!(outcome.verdict, GuardrailVerdict::Allow);
        assert_eq!(
            outcome.masked,
            Some(vec![
                "seg one".to_owned(),
                "\n\n".to_owned(),
                "mail {EMAIL} now".to_owned()
            ]),
        );
        let sent = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&sent[0].body).unwrap();
        assert_eq!(body["content"].as_array().map(Vec::len), Some(2), "{body}");
    }

    #[tokio::test]
    async fn apply_segments_sends_one_block_per_text_and_masks_positionally() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(anonymized_body(vec!["seg one", "mail {EMAIL} now"])),
            )
            .expect(1)
            .mount(&server)
            .await;

        let g = build_with_endpoint(server.uri(), true);
        let texts = vec![
            "seg one".to_owned(),
            "mail alice@example.com now".to_owned(),
        ];
        let outcome = g
            .apply_segments(GuardrailContentSource::Input, &texts)
            .await;

        assert_eq!(outcome.verdict, GuardrailVerdict::Allow);
        assert_eq!(
            outcome.masked,
            Some(vec!["seg one".to_owned(), "mail {EMAIL} now".to_owned()]),
        );
        assert_eq!(outcome.counts.get("EMAIL"), Some(&1));

        // The single request must carry the two slots as two content
        // blocks (positional contract with `outputs[]`).
        let reqs = server.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 1);
        let body: serde_json::Value = serde_json::from_slice(&reqs[0].body).unwrap();
        let content = body.get("content").and_then(|c| c.as_array()).unwrap();
        assert_eq!(content.len(), 2, "one content block per text slot");
        assert_eq!(
            content[0].pointer("/text/text").and_then(|v| v.as_str()),
            Some("seg one"),
        );
        assert_eq!(
            content[1].pointer("/text/text").and_then(|v| v.as_str()),
            Some("mail alice@example.com now"),
        );
    }

    /// Outputs that cannot be told apart by slot are not applied to the wrong
    /// one: each slot is sent on its own, and what is found in none is released.
    #[tokio::test]
    async fn misaligned_outputs_send_each_slot_on_its_own() {
        // One merged output per call; `alone` answers a call of one slot.
        struct R(fn(&str) -> serde_json::Value);
        impl wiremock::Respond for R {
            fn respond(&self, request: &wiremock::Request) -> ResponseTemplate {
                let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
                let content = body["content"].as_array().unwrap();
                ResponseTemplate::new(200).set_body_json(match content.as_slice() {
                    [one] => (self.0)(one["text"]["text"].as_str().unwrap()),
                    [_, name] if name["text"]["text"] == "mail a@b.c, jane" => {
                        let mut body = anonymized_body(vec!["one blob"]);
                        body["assessments"][0]["sensitiveInformationPolicy"]["piiEntities"]
                            .as_array_mut()
                            .unwrap()
                            .push(json!({"match": "jane", "type": "NAME", "action": "ANONYMIZED"}));
                        body
                    }
                    _ => anonymized_body(vec!["one blob"]),
                })
            }
        }
        async fn run(
            second: &str,
            alone: fn(&str) -> serde_json::Value,
        ) -> (SegmentsOutcome, usize) {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .and(path_regex(r"^/guardrail/.+/apply$"))
                .respond_with(R(alone))
                .mount(&server)
                .await;
            let g = build_with_endpoint(server.uri(), true);
            let texts = ["a".to_owned(), second.to_owned()];
            let outcome = g
                .apply_segments(GuardrailContentSource::Input, &texts)
                .await;
            (outcome, server.received_requests().await.unwrap().len())
        }
        fn email_only(text: &str) -> serde_json::Value {
            if text.contains('@') {
                anonymized_body(vec!["mail {EMAIL}"])
            } else {
                json!({"action": "NONE", "outputs": [], "assessments": []})
            }
        }
        let (outcome, calls) = run("mail a@b.c", email_only).await;
        assert_eq!(outcome.verdict, GuardrailVerdict::Allow);
        assert_eq!(outcome.masked.unwrap(), ["a", "mail {EMAIL}"]);
        assert_eq!(outcome.unplaced, None);
        assert_eq!(calls, 3);
        let left = |name: &str| Some([(name.to_owned(), 1)].into());

        // Nothing to mask in any one slot, or no usable output for one.
        let (outcome, _) = run(
            "mail a@b.c",
            |_| json!({"action": "NONE", "outputs": [], "assessments": []}),
        )
        .await;
        assert_eq!(outcome.verdict, GuardrailVerdict::Allow);
        assert_eq!((outcome.masked, outcome.unplaced), (None, left("EMAIL")));
        let (outcome, _) = run("mail a@b.c", |_| anonymized_body(vec!["x", "y"])).await;
        assert_eq!(outcome.verdict, GuardrailVerdict::Allow);
        assert_eq!((outcome.masked, outcome.unplaced), (None, left("EMAIL")));

        // An entity found in the slots together and in none on its own.
        let (outcome, _) = run("mail a@b.c, jane", email_only).await;
        assert_eq!(outcome.verdict, GuardrailVerdict::Allow);
        assert_eq!(outcome.masked.unwrap(), ["a", "mail {EMAIL}"]);
        assert_eq!(outcome.counts, [("EMAIL".to_owned(), 1)].into());
        assert_eq!(outcome.unplaced, left("NAME"));

        // An entity found in a slot on its own only, with no usable output.
        let (outcome, _) = run("mail a@b.c", |text| {
            if !text.contains('@') {
                return json!({"action": "NONE", "outputs": [], "assessments": []});
            }
            let mut body = anonymized_body(vec!["x", "y"]);
            body["assessments"][0]["sensitiveInformationPolicy"]["piiEntities"][0]["type"] =
                json!("PHONE");
            body
        })
        .await;
        assert_eq!(outcome.verdict, GuardrailVerdict::Allow);
        let both = ["EMAIL", "PHONE"].map(|name| (name.to_owned(), 1));
        assert_eq!(
            (outcome.masked, outcome.unplaced),
            (None, Some(both.into()))
        );
    }

    /// A hard block (BLOCKED PII entity) on the segment path still
    /// blocks — masking never bypasses a blocking disposition.
    #[tokio::test]
    async fn apply_segments_hard_block_still_blocks() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "action": "GUARDRAIL_INTERVENED",
                "outputs": [{"text": "blocked message"}],
                "assessments": [{
                    "sensitiveInformationPolicy": {
                        "piiEntities": [
                            {"match": "x", "type": "EMAIL", "action": "BLOCKED"}
                        ],
                        "regexes": []
                    }
                }],
                "usage": {
                    "topicPolicyUnits": 0,
                    "contentPolicyUnits": 0,
                    "wordPolicyUnits": 0,
                    "sensitiveInformationPolicyUnits": 1,
                    "sensitiveInformationPolicyFreeUnits": 0,
                    "contextualGroundingPolicyUnits": 0
                }
            })))
            .mount(&server)
            .await;

        let g = build_with_endpoint(server.uri(), true);
        let outcome = g
            .apply_segments(GuardrailContentSource::Input, &["x".to_owned()])
            .await;
        assert!(outcome.verdict.is_block());
        assert_eq!(outcome.masked, None);
    }

    /// Blob mode (`check_*`, the families with no write-back channel)
    /// releases what Bedrock anonymized and names it, whether or not the
    /// rewrite it returned lines up with the text.
    #[tokio::test]
    async fn blob_check_releases_and_names_an_anonymized_text() {
        for outputs in [vec!["{EMAIL}"], vec!["{EMAIL}", "extra"]] {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .and(path_regex(r"^/guardrail/.+/apply$"))
                .respond_with(
                    ResponseTemplate::new(200).set_body_json(anonymized_body(outputs.clone())),
                )
                .expect(1)
                .mount(&server)
                .await;
            let g = build_with_endpoint(server.uri(), true);
            let req = ChatFormat::new(
                "m",
                vec![aisix_gateway::ChatMessage::user("alice@example.com")],
            );
            let out = g.check_input_unmaskable(&req).await;
            assert_eq!(out.verdict, GuardrailVerdict::Allow);
            assert_eq!(out.masked, None);
            assert_eq!(out.unplaced, Some([("EMAIL".to_owned(), 1)].into()));
        }
    }

    /// The texts of an endpoint that is no conversation go as one block; a
    /// rewrite whose lines are not theirs sends a block each instead.
    #[tokio::test]
    async fn joined_texts_are_masked_by_line_or_sent_apart() {
        for (whole, calls) in [("clean\n{EMAIL}", 1), ("{EMAIL}", 2)] {
            let server = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .respond_with(move |req: &wiremock::Request| {
                    let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                    let outputs = match body["content"].as_array().unwrap().len() {
                        1 => vec![whole],
                        _ => vec!["clean", "{EMAIL}"],
                    };
                    ResponseTemplate::new(200).set_body_json(anonymized_body(outputs))
                })
                .expect(calls)
                .mount(&server)
                .await;
            let g = build_with_endpoint(server.uri(), true);
            let texts = ["clean", "", "alice@example.com"].map(str::to_owned);
            let out = g.moderate_joined(&texts, true).await;
            assert_eq!(out.verdict, GuardrailVerdict::Allow);
            assert_eq!(out.masked.unwrap(), ["clean", "", "{EMAIL}"]);
            assert_eq!(out.counts, [("EMAIL".to_owned(), 1)].into());
        }
    }

    /// What Bedrock finds in the texts joined and in none of them on its own
    /// is released and named.
    #[tokio::test]
    async fn a_mask_of_the_joined_texts_alone_is_released_and_named() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(|req: &wiremock::Request| {
                let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                let answer = match body["content"].as_array().unwrap().len() {
                    1 => anonymized_body(vec!["one line"]),
                    _ => json!({ "action": "NONE", "outputs": [], "assessments": [] }),
                };
                ResponseTemplate::new(200).set_body_json(answer)
            })
            .expect(2)
            .mount(&server)
            .await;
        let g = build_with_endpoint(server.uri(), true);
        let texts = ["a", "b"].map(str::to_owned);
        let out = g.moderate_joined(&texts, true).await;
        assert_eq!(
            out,
            SegmentsOutcome::released([("EMAIL".to_owned(), 1)].into())
        );
    }

    /// Another value of the same name that is masked does not hide it.
    #[tokio::test]
    async fn a_mask_across_two_texts_is_named_beside_one_that_is_placed() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(|req: &wiremock::Request| {
                let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                let answer = match body["content"].as_array().unwrap().len() {
                    1 => {
                        let mut both = anonymized_body(vec!["by {NAME}, cc {NAME}"]);
                        let found = both["assessments"][0].clone();
                        both["assessments"].as_array_mut().unwrap().push(found);
                        both
                    }
                    _ => anonymized_body(vec!["by John", "Smith, cc {NAME}"]),
                };
                ResponseTemplate::new(200).set_body_json(answer)
            })
            .expect(2)
            .mount(&server)
            .await;
        let g = build_with_endpoint(server.uri(), true);
        let texts = ["by John", "Smith, cc Mary"].map(str::to_owned);
        let out = g.moderate_joined(&texts, true).await;
        assert_eq!(
            out.masked,
            Some(vec!["by John".to_owned(), "Smith, cc {NAME}".to_owned()])
        );
        assert_eq!(out.counts, [("EMAIL".to_owned(), 1)].into());
        assert_eq!(out.unplaced, Some([("EMAIL".to_owned(), 1)].into()));
    }

    /// Outputs that never line up cost calls for the text the mask is on, not
    /// for each of the texts.
    #[tokio::test]
    async fn finding_the_masked_text_is_bounded_by_the_hits() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(|req: &wiremock::Request| {
                let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                let blocks = body["content"].as_array().unwrap();
                let hit = blocks
                    .iter()
                    .any(|b| b["text"]["text"].as_str().unwrap().contains('@'));
                ResponseTemplate::new(200).set_body_json(if hit {
                    anonymized_body(vec!["{EMAIL}"])
                } else {
                    json!({ "action": "NONE", "outputs": [], "assessments": [] })
                })
            })
            .mount(&server)
            .await;
        let g = build_with_endpoint(server.uri(), true);
        let mut texts: Vec<String> = (0..2048).map(|i| format!("text {i}")).collect();
        texts[700] = "a@b.io".to_owned();
        let out = g.moderate_joined(&texts, true).await;
        texts[700] = "{EMAIL}".to_owned();
        assert_eq!(out.masked.as_ref(), Some(&texts));
        assert_eq!(out.unplaced, None);
        // All joined, a block each, then 8 groups of 256, 32, 4 and 4 of one.
        assert_eq!(server.received_requests().await.unwrap().len(), 2 + 28);
    }

    /// Segment-path failures keep the fail-open/closed contract: a 5xx
    /// with `fail_open=false` blocks, with `fail_open=true` bypasses.
    #[tokio::test]
    async fn apply_segments_5xx_honors_fail_open() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/guardrail/.+/apply$"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "__type": "InternalServerException",
                "message": "boom"
            })))
            .mount(&server)
            .await;

        let open = build_with_endpoint(server.uri(), true);
        let outcome = open
            .apply_segments(GuardrailContentSource::Input, &["x".to_owned()])
            .await;
        assert!(outcome.verdict.is_bypass());

        let closed = build_with_endpoint(server.uri(), false);
        let outcome = closed
            .apply_segments(GuardrailContentSource::Input, &["x".to_owned()])
            .await;
        assert!(outcome.verdict.is_block());
    }

    /// Hook-point gating carries over to the segment hooks: an
    /// Output-only row must not scan input segments (Allow without ever
    /// hitting AWS), mirroring `output_only_row_skips_input_check`.
    #[tokio::test]
    async fn output_only_row_skips_input_segments() {
        let mut g = build_test(true);
        g.hook_point = GuardrailHookPoint::Output;
        let outcome = g.moderate_input_segments(&["hello".to_owned()]).await;
        assert_eq!(outcome, SegmentsOutcome::allow());
    }

    /// A mask of a text that is forwarded as it was is not counted.
    #[tokio::test]
    async fn a_mask_that_is_not_applied_is_not_counted() {
        let server = MockServer::builder().start().await;
        let mut body = anonymized_body(vec!["mail {EMAIL}", "{EMAIL} {EMAIL}", "sign {EMAIL}"]);
        let entities = &mut body["assessments"][0]["sensitiveInformationPolicy"]["piiEntities"];
        *entities = vec![entities[0].clone(); 3].into();
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&server)
            .await;
        let g = build_with_endpoint(server.uri(), true);
        let (texts, marks) = crate::one_writable_of_three();
        let mut texts = texts;
        texts[1] = "{EMAIL} a@b.c".to_owned();
        for input in [true, false] {
            let out = g
                .moderate_marked_segments(&texts, &marks, input, None)
                .await;
            let masked = out.masked.expect("masked");
            assert_eq!(masked, ["mail {EMAIL}", &texts[1], &texts[2]]);
            assert_eq!(out.counts, [("EMAIL".to_owned(), 1)].into());
        }
    }
}
