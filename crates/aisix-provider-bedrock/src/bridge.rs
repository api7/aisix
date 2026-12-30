//! `BedrockBridge` — family Bridge for [`Adapter::Bedrock`].
//!
//! Multi-publisher dispatch backed by `aws-sdk-bedrockruntime`. The
//! SDK handles SigV4 signing, retries, and (for the streaming
//! follow-up D7.2.b) the binary event-stream framing. Per-publisher
//! request bodies + response decoding live in this crate.
//!
//! **Currently wired:** `anthropic.*` (Claude on Bedrock) chat. Other
//! publishers + streaming surface clear `not yet implemented` errors
//! referencing D7.x follow-ups — see crate-level docs.
//!
//! Credentials: `ProviderKey.api_key` is a JSON-encoded
//! [`BedrockSecret`] whose `auth_type` selects access keys, a Bedrock
//! API key, or the default credential chain, optionally exchanged for a
//! role. The bridge parses it per request (cheap — strings only),
//! resolves the credentials through a cache shared by every request on
//! the same configuration, and constructs a per-call SDK client. `ProviderKey.api_base` (if
//! set) is forwarded as the SDK's `endpoint_url` so operators can
//! point at a private deployment / VPC endpoint.

use aisix_gateway::aws_auth::{AssumeRole, AwsAuth, AwsAuthMode, AwsAuthSpec};
use aisix_gateway::instructions;
use aisix_gateway::reasoning_state::{
    Publisher, ReasoningBlock, ReasoningDelta, ReasoningItem, ReasoningOrigin,
};
use aisix_gateway::{
    Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream, ChatDelta, ChatFormat,
    ChatMessage, ChatResponse, EmbeddingObject, EmbeddingRequest, EmbeddingResponse,
    EmbeddingUsage, EmbeddingUsageSource, EmbeddingVector, FinishReason, Role, ServiceTier,
    UpstreamHeaderContext, UsageStats,
};
use async_trait::async_trait;
use aws_credential_types::provider::SharedCredentialsProvider;
use aws_credential_types::Credentials;
use aws_sdk_bedrockruntime::config::{BehaviorVersion, Region};
use aws_sdk_bedrockruntime::error::SdkError;
use aws_sdk_bedrockruntime::primitives::Blob;
use aws_sdk_bedrockruntime::types::error::ConverseStreamOutputError;
use aws_sdk_bedrockruntime::types::{
    AnyToolChoice, AudioBlock, AudioFormat, AudioSource, CachePointBlock, CachePointType, CacheTtl,
    ContentBlock, ContentBlockDelta, ContentBlockStart, ConversationRole, ConverseStreamOutput,
    DocumentBlock, DocumentFormat, DocumentSource, ImageBlock, ImageFormat, ImageSource,
    InferenceConfiguration, JsonSchemaDefinition, Message as BedrockMessage, OutputConfig,
    OutputFormat, OutputFormatStructure, OutputFormatType, ReasoningContentBlock,
    ReasoningContentBlockDelta, ReasoningTextBlock, SpecificToolChoice,
    StopReason as SdkStopReason, SystemContentBlock, Tool, ToolChoice, ToolConfiguration,
    ToolInputSchema, ToolResultBlock, ToolResultContentBlock, ToolResultStatus, ToolSpecification,
    ToolUseBlock, VideoBlock, VideoFormat, VideoSource,
};
use aws_sdk_bedrockruntime::Client as BedrockClient;
use aws_smithy_json::deserialize::{
    json_token_iter, token::expect_number_as_string_or_null, JsonTokenIterator, Token,
};
use base64::Engine as _;
use reqwest::Client as HttpClient;

use aisix_gateway::content_part::{display_uri, translate_user_parts_with, Media, MediaSource};
use aisix_gateway::media_fetch::{fetch_media_urls, user_and_tool_turns, Encoding, FetchedMedia};
use serde::Deserialize;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::time::Instant;

use crate::json_tool::{
    response_into_stream_chunks, unwrap_json_tool_call, JSON_TOOL_DESCRIPTION, JSON_TOOL_NAME,
};
use crate::response_fields::ResponseFields;
use aisix_provider_anthropic::wire::{
    anthropic_needs_fetch, apply_auto_prompt_caching, auto_prompt_caching_ttl, build_request,
    claude_media_kind, claude_strict_schema, keeps_mid_system, message_cache_control,
    response_into_chat_response_from, retain_cache_control_fields, split_system_with,
    structured_output_schema, tool_message_cache_control, translate_reasoning_effort_to_anthropic,
    write_thinking_budget, AnthropicResponse, MediaUrls,
};

// Per-`ProviderKey` request override pipeline (#302 §5 / #340). The JSON-body
// transforms reuse the shared primitives the OpenAI / Vertex bridges call;
// `default_headers` and forwarded client headers ride a pre-signing
// interceptor (see [`DefaultHeadersInterceptor`]) so they land inside the
// SigV4-signed canonical request rather than being appended after the
// signature is computed.
use aisix_core::ParamConstraints;
use aisix_provider_openai::overrides::{
    apply_content_list_to_string, apply_default_body_fields, apply_drop_params,
    apply_param_constraints, apply_param_renames,
};
use aws_sdk_bedrockruntime::config::interceptors::{
    AfterDeserializationInterceptorContextRef, BeforeDeserializationInterceptorContextRef,
    BeforeTransmitInterceptorContextMut, BeforeTransmitInterceptorContextRef,
};
use aws_sdk_bedrockruntime::config::{ConfigBag, Intercept, RuntimeComponents};
use aws_smithy_runtime_api::box_error::BoxError;

use crate::convert::{document_to_json, json_to_document};
use crate::wire;

/// Anthropic-on-Bedrock body-shape version pin per
/// <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages.html>.
/// Used by the legacy /invoke Anthropic non-stream path
/// ([`BedrockBridge::chat_anthropic`]); the Converse path doesn't
/// need it (the SDK shapes the body).
const BEDROCK_ANTHROPIC_VERSION: &str = "bedrock-2023-05-31";

/// Family Bridge for AWS Bedrock Runtime.
pub struct BedrockBridge {
    /// Static `name()` returned to the Hub. Stable across upgrades so
    /// metrics dashboards keep their existing `provider="bedrock"`
    /// filters working.
    name: &'static str,
    /// HTTP client for the operation the SDK has no call for — the
    /// runtime's OpenAI-compatible Chat Completions endpoint.
    pub(crate) http: HttpClient,
    /// Test-only endpoint URL override. When set, the SDK config's
    /// `endpoint_url` is pinned to this value so wiremock can stand
    /// in for `bedrock-runtime.<region>.amazonaws.com`. Credentials,
    /// region, and SigV4 signing still run normally.
    #[cfg(test)]
    endpoint_url_override: Option<String>,
}

impl BedrockBridge {
    /// Construct a Bedrock bridge with the canonical name
    /// `"bedrock"`. Matches the Adapter enum's wire form.
    pub fn new() -> Self {
        Self {
            name: "bedrock",
            http: aisix_gateway::client_builder()
                .build()
                .unwrap_or_else(|_| HttpClient::new()),
            #[cfg(test)]
            endpoint_url_override: None,
        }
    }

    /// Test-only seam: rewrite the SDK's endpoint URL so wiremock can
    /// stand in for AWS. Credentials / region / SigV4 paths all run
    /// normally; only the host is different.
    #[cfg(test)]
    pub(crate) fn with_endpoint_override(mut self, url: impl Into<String>) -> Self {
        self.endpoint_url_override = Some(url.into());
        self
    }
}

impl Default for BedrockBridge {
    fn default() -> Self {
        Self::new()
    }
}

/// The set of Bedrock publishers the bridge will dispatch to.
/// Public so cp-api / dashboard can surface "which Bedrock
/// publishers are supported" without re-deriving the list from the
/// model id parser.
///
/// New publishers MUST be handled in [`BedrockPublisher::from_model_id`]
/// and the per-publisher request builder match in `chat` /
/// `chat_stream`.
///
/// Source: AWS Bedrock model catalog
/// <https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html>.
///
/// **MVP coverage** (the variants with per-publisher dispatch already
/// planned in D7.2 / D7.3 / D7.4):
///
/// - [`Self::Anthropic`] — `anthropic.claude-*` (wired in this PR)
/// - [`Self::Meta`] — `meta.llama*` (D7.3)
/// - [`Self::Mistral`] — `mistral.*` (D7.4)
/// - [`Self::AmazonTitan`] — `amazon.titan-*` (D7.4)
/// - [`Self::AmazonNova`] — `amazon.nova-*` (D7.4)
/// - [`Self::Cohere`] — `cohere.command*` (D7.4)
/// - [`Self::Ai21`] — `ai21.jamba-*` (D7.4)
///
/// **Catch-all** ([`Self::Other`]) — every other Bedrock publisher
/// AWS hosts but we haven't pinned wire-shape dispatch for yet:
/// DeepSeek, Writer (Palmyra), Stability AI, Google (Gemma on
/// Bedrock), NVIDIA, Qwen, Moonshot AI, MiniMax, Z.AI, TwelveLabs,
/// OpenAI (gpt-oss on Bedrock). Resolver returns `Other` for these
/// so a customer registering e.g. `deepseek.r1-v1:0` doesn't get a
/// confusing "publisher unknown" at registration time — the bridge
/// knows it's a Bedrock id, dispatch just isn't wired yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BedrockPublisher {
    /// `anthropic.claude-*` — Claude on Bedrock. Wire shape is
    /// Anthropic Messages with `anthropic_version: "bedrock-2023-05-31"`
    /// in the body (not header).
    Anthropic,
    /// `meta.llama*` — Llama 3 / 3.1 / 3.2 / 3.3 on Bedrock. Flat
    /// `prompt / max_gen_len / temperature` body shape.
    Meta,
    /// `mistral.mistral-*` / `mistral.mixtral-*` — Mistral on Bedrock.
    Mistral,
    /// `amazon.titan-*` — Titan Text / Embed. Uses
    /// `inputText + textGenerationConfig` body shape.
    AmazonTitan,
    /// `amazon.nova-*` — Nova Pro / Nova Lite / Nova Micro. Uses
    /// Converse API natively.
    AmazonNova,
    /// `cohere.command-*` — Cohere Command R / R+ on Bedrock.
    Cohere,
    /// `ai21.jamba-*` — AI21 Jamba on Bedrock.
    Ai21,
    /// Recognized Bedrock publisher we haven't wired per-publisher
    /// dispatch for yet. Includes DeepSeek, Writer, Stability AI,
    /// Google Gemma, NVIDIA, Qwen, Moonshot AI, MiniMax, Z.AI,
    /// TwelveLabs, OpenAI gpt-oss. `chat()` returns
    /// `BridgeError::Config("not yet implemented")` referencing
    /// #302 Phase G follow-ups.
    Other,
}

/// Publisher tags recognized as second-segment (or first-after-region)
/// Bedrock-catalog identifiers.
const KNOWN_PUBLISHER_TAGS: &[&str] = &[
    // MVP publishers (per-publisher dispatch planned in D7.2/3/4)
    "anthropic",
    "meta",
    "mistral",
    "amazon",
    "cohere",
    "ai21",
    // Other catalog publishers (resolve to BedrockPublisher::Other
    // until per-publisher dispatch lands)
    "deepseek",
    "writer",
    "stability",
    "google",
    "nvidia",
    "qwen",
    "moonshotai",
    "moonshot",
    "minimaxai",
    "minimax",
    "zai-org",
    "zai",
    "twelvelabs",
    "openai",
    "xai",
];

impl BedrockPublisher {
    /// Resolve the publisher from the Bedrock model id, tolerating
    /// cross-region inference profile prefixes (`us.`, `eu.`, `apac.`,
    /// `global.`, `us-gov.`, `au.`, `ca.`, `jp.`, …) — see
    /// [`strip_region_prefix`] for the exact rule.
    pub fn from_model_id(model_id: &str) -> Option<Self> {
        let capability = capability_id(model_id);
        let stripped = strip_region_prefix(&capability);
        let (publisher_tag, _rest) = stripped.split_once('.')?;
        let tag_lower = publisher_tag.to_ascii_lowercase();
        let body_lower = stripped.to_ascii_lowercase();

        Some(match tag_lower.as_str() {
            "anthropic" => Self::Anthropic,
            "meta" => Self::Meta,
            "mistral" => Self::Mistral,
            "amazon" if body_lower.starts_with("amazon.nova-") => Self::AmazonNova,
            "amazon" if body_lower.starts_with("amazon.titan-") => Self::AmazonTitan,
            "amazon" => Self::Other,
            "cohere" => Self::Cohere,
            "ai21" => Self::Ai21,
            "deepseek" | "writer" | "stability" | "google" | "nvidia" | "qwen" | "moonshotai"
            | "moonshot" | "minimaxai" | "minimax" | "zai-org" | "zai" | "twelvelabs"
            | "openai" | "xai" => Self::Other,
            _ => return None,
        })
    }

    /// Human-readable name. Was used by the old "publisher-not-
    /// implemented" error path; kept after Phase G Step 3's Converse
    /// dispatch wiring made the legacy path obsolete because the same
    /// label is still useful for telemetry tagging follow-ups.
    #[allow(dead_code)]
    fn name(&self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::Meta => "meta",
            Self::Mistral => "mistral",
            Self::AmazonTitan => "amazon.titan",
            Self::AmazonNova => "amazon.nova",
            Self::Cohere => "cohere",
            Self::Ai21 => "ai21",
            Self::Other => "<unspecified>",
        }
    }
}

/// The model id that decides what a Bedrock model id gets: an
/// inference-profile ARN's last path segment (the profile id,
/// `us.anthropic.claude-…`), the model an application inference profile
/// routes to once [`crate::profile`] has resolved it, and a bare model id
/// as it is. An unresolved application inference profile or a provisioned
/// throughput ARN ends in an opaque id, which names no publisher.
pub(crate) fn capability_id(model_id: &str) -> std::borrow::Cow<'_, str> {
    if let Some(resolved) = crate::profile::resolved(model_id) {
        return std::borrow::Cow::Owned(resolved.to_string());
    }
    std::borrow::Cow::Borrowed(if is_arn(model_id) {
        model_id.rsplit('/').next().unwrap_or(model_id)
    } else {
        model_id
    })
}

pub(crate) fn is_arn(model_id: &str) -> bool {
    model_id.starts_with("arn:")
}

/// Resolve the publisher of the model a request dispatches to. An ARN whose
/// last segment names no publisher (an application inference profile, a
/// provisioned throughput) is still a Bedrock model, and is served by
/// Converse, which needs no publisher; any other unrecognised id is a
/// misconfigured model and is refused without spending a retry.
fn resolve_publisher(upstream_id: &str) -> Result<Option<BedrockPublisher>, BridgeError> {
    match BedrockPublisher::from_model_id(upstream_id) {
        Some(p) => Ok(Some(p)),
        None if is_arn(upstream_id) => Ok(None),
        None => Err(BridgeError::InvalidUpstreamConfig(format!(
            "bedrock publisher unknown for model id {upstream_id:?}; \
             expected a Bedrock model id such as anthropic.claude-* / meta.llama* / \
             amazon.nova-* / openai.* / xai.* (optionally prefixed with a cross-region \
             inference profile like us. / eu. / global.), or a Bedrock ARN"
        ))),
    }
}

/// Strip a leading cross-region inference profile prefix.
///
/// Rather than hardcode AWS's region list (which grows over time),
/// this strips any leading 2–7 char `[a-z0-9-]` token that is
/// immediately followed by a known publisher tag. That covers every
/// documented cross-region prefix without a code change when AWS adds
/// a new region: `us.`, `eu.`, `apac.`, `global.`, `us-gov.`, `au.`
/// (Australia), `ca.` (Canada), `jp.` (Japan), … The publisher-tag
/// gate means a token that isn't a real prefix (no known publisher
/// after it) is left untouched, so a plain `anthropic.claude-…` id is
/// never mangled.
pub(crate) fn strip_region_prefix(model_id: &str) -> &str {
    let Some((maybe_region, rest)) = model_id.split_once('.') else {
        return model_id;
    };
    let len = maybe_region.len();
    if !(2..=7).contains(&len) {
        return model_id;
    }
    if !maybe_region
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return model_id;
    }
    let next_tag = rest.split('.').next().unwrap_or("").to_ascii_lowercase();
    if KNOWN_PUBLISHER_TAGS.contains(&next_tag.as_str()) {
        rest
    } else {
        model_id
    }
}

/// Schema for `ProviderKey.api_key` on a Bedrock provider key.
///
/// The secret is a JSON object. `auth_type` selects how requests
/// authenticate, and decides which other fields belong:
///
/// - `access_key` (the default when absent): `access_key_id` and
///   `secret_access_key`, optionally `session_token`.
/// - `api_key`: `api_key`, a Bedrock API key sent as a bearer token.
/// - `default_chain`: no credential fields — the gateway's own AWS
///   environment supplies them (environment variables, web identity,
///   the ECS container endpoint, the instance profile).
///
/// `role_arn` (with optional `external_id` and `role_session_name`)
/// exchanges the `access_key` or `default_chain` credentials for that
/// role through `sts:AssumeRole`. `region` is required in every mode.
/// A field that belongs to another mode is a configuration error, so a
/// mode is never chosen by which fields happen to be present.
///
/// `endpoint_url` is intentionally NOT in here — that goes in
/// `ProviderKey.api_base` so the cp-api validator can apply normal
/// URL-shape rules.
#[derive(Debug, Clone)]
pub(crate) struct BedrockSecret {
    pub(crate) auth: AwsAuthSpec,
}

#[derive(Deserialize)]
struct RawBedrockSecret {
    #[serde(default)]
    auth_type: Option<String>,
    #[serde(default)]
    access_key_id: Option<String>,
    #[serde(default)]
    secret_access_key: Option<String>,
    #[serde(default)]
    session_token: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    role_arn: Option<String>,
    #[serde(default)]
    external_id: Option<String>,
    #[serde(default)]
    role_session_name: Option<String>,
    region: String,
}

const SECRET_SHAPE: &str = "{auth_type?, access_key_id, secret_access_key, session_token?, \
     api_key, role_arn?, external_id?, role_session_name?, region}";

fn secret_error(detail: &str) -> BridgeError {
    BridgeError::InvalidUpstreamCredentials(format!("bedrock provider_key.api_key {detail}"))
}

impl BedrockSecret {
    /// Parse and validate the JSON-encoded credential blob. Audit M1:
    /// error messages here MUST NOT echo the raw secret content — only
    /// field names and generic shape errors.
    pub(crate) fn parse(secret: &str) -> Result<Self, BridgeError> {
        if secret.trim().is_empty() {
            return Err(secret_error(&format!(
                "is empty — expected JSON {SECRET_SHAPE}"
            )));
        }
        // Intentionally do NOT include the underlying serde error
        // message — it can leak partial secret contents (e.g.
        // "invalid character 'X' at position N" reveals what's
        // in the JSON).
        let raw = serde_json::from_str::<RawBedrockSecret>(secret)
            .map_err(|_e| secret_error(&format!("must be valid JSON: {SECRET_SHAPE}")))?;
        let reject = |present: bool, field: &str, mode: &str| {
            if present {
                Err(secret_error(&format!(
                    "carries `{field}`, which does not apply to auth_type \"{mode}\""
                )))
            } else {
                Ok(())
            }
        };
        let auth_type = raw.auth_type.as_deref().unwrap_or("access_key");
        let mode = match auth_type {
            "access_key" => {
                reject(raw.api_key.is_some(), "api_key", auth_type)?;
                let (Some(access_key_id), Some(secret_access_key)) =
                    (raw.access_key_id, raw.secret_access_key)
                else {
                    return Err(secret_error(
                        "auth_type \"access_key\" requires `access_key_id` and `secret_access_key`",
                    ));
                };
                AwsAuthMode::AccessKey {
                    access_key_id,
                    secret_access_key,
                    session_token: raw.session_token,
                }
            }
            "api_key" => {
                for (present, field) in [
                    (raw.access_key_id.is_some(), "access_key_id"),
                    (raw.secret_access_key.is_some(), "secret_access_key"),
                    (raw.session_token.is_some(), "session_token"),
                    (raw.role_arn.is_some(), "role_arn"),
                    (raw.external_id.is_some(), "external_id"),
                    (raw.role_session_name.is_some(), "role_session_name"),
                ] {
                    reject(present, field, auth_type)?;
                }
                match raw.api_key {
                    Some(key) if !key.trim().is_empty() => AwsAuthMode::ApiKey(key),
                    _ => {
                        return Err(secret_error(
                            "auth_type \"api_key\" requires a non-empty `api_key`",
                        ))
                    }
                }
            }
            "default_chain" => {
                for (present, field) in [
                    (raw.access_key_id.is_some(), "access_key_id"),
                    (raw.secret_access_key.is_some(), "secret_access_key"),
                    (raw.session_token.is_some(), "session_token"),
                    (raw.api_key.is_some(), "api_key"),
                ] {
                    reject(present, field, auth_type)?;
                }
                AwsAuthMode::DefaultChain
            }
            _ => {
                return Err(secret_error(
                    "has an unknown `auth_type` — expected \"access_key\", \"api_key\" or \
                     \"default_chain\"",
                ))
            }
        };
        let assume_role = match raw.role_arn {
            Some(role_arn) if !role_arn.trim().is_empty() => Some(AssumeRole {
                role_arn,
                external_id: raw.external_id,
                role_session_name: raw.role_session_name,
            }),
            Some(_) => return Err(secret_error("has an empty `role_arn`")),
            None => {
                for (present, field) in [
                    (raw.external_id.is_some(), "external_id"),
                    (raw.role_session_name.is_some(), "role_session_name"),
                ] {
                    if present {
                        return Err(secret_error(&format!("sets `{field}` without `role_arn`")));
                    }
                }
                None
            }
        };
        let auth = AwsAuthSpec {
            mode,
            assume_role,
            region: raw.region,
        };
        if let Some(field) = auth.unsendable_credential() {
            return Err(secret_error(&format!(
                "has a `{field}` with characters an HTTP header cannot carry"
            )));
        }
        Ok(Self { auth })
    }

    pub(crate) fn region(&self) -> &str {
        &self.auth.region
    }
}

/// The HTTP stack every Bedrock SDK client is built on.
///
/// One pool for the process is right for the gateway, which runs a
/// single tokio runtime for as long as it lives. It is wrong for this
/// crate's test binary, where each `#[tokio::test]` owns a runtime and
/// drops it while the process-wide pool keeps the connections that were
/// spawned on it. A later test handed such a connection gets hyper's
/// `DispatchGone` — "runtime dropped the dispatch task" — which arrives
/// here as a transport error in place of whatever the upstream
/// answered. Under test, therefore, one pool per client.
#[cfg(not(test))]
fn sdk_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aisix_gateway::upstream_tls::aws_http_client()
}

#[cfg(test)]
fn sdk_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aisix_gateway::upstream_tls::build_aws_http_client()
}

/// What one request authenticates with, resolved before it is built.
pub(crate) enum RequestAuth {
    /// A Bedrock API key: `Authorization: Bearer`, no SigV4.
    Bearer(String),
    /// SigV4 with these credentials.
    SigV4(Credentials),
}

impl BedrockSecret {
    /// The credentials this request signs with, or the bearer token it
    /// carries. Fetched credentials (default chain, AssumeRole) come from a
    /// cache shared by every request on the same configuration, so this
    /// reaches AWS only when they are missing or about to expire.
    pub(crate) async fn request_auth(
        &self,
        deadline: Option<std::time::Duration>,
    ) -> Result<RequestAuth, BridgeError> {
        use aws_credential_types::provider::error::CredentialsError;
        use aws_credential_types::provider::ProvideCredentials as _;
        if self.region().trim().is_empty() {
            return Err(BridgeError::InvalidUpstreamConfig(
                "bedrock provider_key.api_key.region is empty — \
                 AWS Bedrock dispatch is region-keyed and requires e.g. \"us-west-2\""
                    .into(),
            ));
        }
        if !self
            .region()
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err(BridgeError::InvalidUpstreamConfig(
                "bedrock provider_key.api_key.region is not an AWS region name".into(),
            ));
        }
        let provider = match aisix_gateway::aws_auth::resolve(&self.auth) {
            AwsAuth::Bearer(token) => return Ok(RequestAuth::Bearer(token)),
            AwsAuth::SigV4(provider) => provider,
        };
        let started = Instant::now();
        let timed_out = |cause: &str| BridgeError::Timeout {
            elapsed_ms: started.elapsed().as_millis() as u64,
            cause: cause.to_string(),
        };
        let fetched = match deadline {
            Some(d) => tokio::time::timeout(d, provider.provide_credentials())
                .await
                .map_err(|_| timed_out(""))?,
            None => provider.provide_credentials().await,
        };
        // The cause is in the gateway log, not in the caller's error: an
        // STS refusal names the gateway's own account and role.
        fetched.map(RequestAuth::SigV4).map_err(|e| {
            let msg = format!(
                "bedrock: could not obtain AWS credentials for auth_type \"{}\"{} — \
                 the gateway log has the cause",
                self.auth.mode_name(),
                if self.auth.assume_role.is_some() {
                    " with role_arn"
                } else {
                    ""
                },
            );
            match e {
                // Missing or refused credentials: the configuration's to fix.
                e if aisix_gateway::aws_auth::credentials_refused(&e) => {
                    BridgeError::InvalidUpstreamCredentials(msg)
                }
                CredentialsError::ProviderTimedOut(_) => timed_out("obtaining AWS credentials"),
                // A credential service that failed (STS 5xx, IMDS
                // unreachable) may answer the next attempt.
                _ => BridgeError::Transport(msg),
            }
        })
    }
}

/// The headers that authenticate a request the SDK has no operation for:
/// the bearer token, or the SigV4 signature over `method`, `url`, `headers`
/// and `body` (service `bedrock`).
pub(crate) fn auth_headers(
    auth: &RequestAuth,
    region: &str,
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: &[u8],
) -> Result<Vec<(String, String)>, BridgeError> {
    let creds = match auth {
        RequestAuth::Bearer(token) => {
            return Ok(vec![(
                "authorization".to_string(),
                format!("Bearer {token}"),
            )])
        }
        RequestAuth::SigV4(creds) => creds,
    };
    aisix_gateway::sigv4::sign_headers(creds, "bedrock", region, method, url, headers, body)
}

/// Build a Bedrock SDK Client from the resolved authentication plus the
/// optional endpoint override.
fn build_client(
    auth: &RequestAuth,
    region: &str,
    endpoint_url: Option<&str>,
    hdr: &UpstreamHeaderContext<'_>,
    claude: bool,
    deadline: Option<std::time::Duration>,
) -> Result<BedrockClient, BridgeError> {
    // The SDK enforces the deadlines the other bridges get from
    // `tokio::time::timeout` wrappers: the shared `upstream.connect_timeout`
    // bounds the dial (explicitly disabled when the operator set `0`, or
    // the SDK's default plugins would quietly restore their own 3.1 s),
    // and the resolved per-request deadline cancels the whole operation
    // (SdkError::TimeoutError → BridgeError::Timeout in `map_sdk_error`).
    // Without an operation timeout nothing bounds the call after connect —
    // a silent upstream holds the request open past the model's `timeout`,
    // which used to matter only for post-hoc error relabelling.
    // `operation_timeout` covers send + response headers for
    // converse_stream (the event-stream body is bounded per-chunk by the
    // proxy's read-timeout wrapper, same as every other bridge) and the
    // full body read for non-streaming operations.
    let mut timeouts = aws_smithy_types::timeout::TimeoutConfig::builder();
    match aisix_gateway::upstream_http::config().connect_timeout {
        Some(d) => timeouts = timeouts.connect_timeout(d),
        None => timeouts = timeouts.disable_connect_timeout(),
    }
    if let Some(d) = deadline {
        timeouts = timeouts.operation_timeout(d);
    }
    let mut builder = aws_config::SdkConfig::builder()
        .behavior_version(BehaviorVersion::latest())
        .region(Region::new(region.to_string()))
        .timeout_config(timeouts.build())
        // The HTTP stack carrying `upstream.tls.ca_file`, so a
        // Bedrock-compatible endpoint behind a private CA is reachable
        // on the same setting every other upstream uses. Shared across
        // the process in production; see `sdk_http_client`.
        .http_client(sdk_http_client())
        // Retries belong to the gateway's own budget
        // (`routing::effective_retries`), which emits per-attempt telemetry
        // and honours per-model config. Left at its default the SDK would
        // add a hidden standard-mode retry layer (3 attempts) underneath,
        // grinding the upstream invisibly — no other bridge's HTTP client
        // retries on its own.
        .retry_config(aws_smithy_types::retry::RetryConfig::disabled())
        .sleep_impl(aws_smithy_async::rt::sleep::SharedAsyncSleep::new(
            aws_smithy_async::rt::sleep::TokioSleep::new(),
        ));
    if let RequestAuth::SigV4(creds) = auth {
        builder = builder.credentials_provider(SharedCredentialsProvider::new(creds.clone()));
    }
    if let Some(url) = endpoint_url {
        builder = builder.endpoint_url(url);
    }
    let sdk_cfg = builder.build();

    // Register the extra-headers interceptor only when the PK actually
    // contributes (non-SigV4-owned) headers, so the common no-override path
    // builds the client byte-for-byte as before. The interceptor injects at
    // `modify_before_signing`, so the headers are covered by the SigV4
    // signature (#340).
    let mut conf = aws_sdk_bedrockruntime::config::Builder::from(&sdk_cfg);
    if let RequestAuth::Bearer(token) = auth {
        conf = conf
            .bearer_token(aws_sdk_bedrockruntime::config::Token::new(
                token.clone(),
                None,
            ))
            .auth_scheme_preference([
                aws_smithy_runtime_api::client::auth::http::HTTP_BEARER_AUTH_SCHEME_ID,
            ]);
    }
    let headers = filtered_extra_headers(hdr, claude);
    if !headers.is_empty() {
        conf = conf.interceptor(DefaultHeadersInterceptor { headers });
    }
    conf = conf.interceptor(ResponseHeadersInterceptor);
    Ok(BedrockClient::from_conf(conf.build()))
}

/// Resolve the ProviderKey's extra headers (rendered `default_headers` plus
/// forwarded client headers) and drop the SigV4-owned names
/// ([`wire::reserved_sigv4_headers`]) before they reach the signing
/// interceptor. Matching is case-insensitive (HTTP header names are).
///
/// This is the ONE place SigV4's inputs are protected. Everywhere else in
/// the gateway an operator who names a header on a specific upstream gets
/// it, credential slots included — but here the signer DERIVES
/// `authorization` and the `x-amz-*` inputs from the canonical request, so
/// a supplied value does not authenticate anyone: it either loses to the
/// signer or breaks the signature. The interceptor that consumes this list
/// is FIRST-WINS (see `intercept` below), the opposite of every other
/// delivery site, so the value would vanish with no failure to look at.
/// It is dropped here instead, with a warning, so the operator can see it.
///
/// For Claude, `anthropic-beta` is dropped too: Bedrock reads Claude's
/// betas from the body, and its paths carry these values there (see
/// [`header_betas`]).
fn filtered_extra_headers(hdr: &UpstreamHeaderContext<'_>, claude: bool) -> Vec<(String, String)> {
    let reserved = wire::reserved_sigv4_headers();
    // An operator's `default_headers` entry is a standing misconfiguration
    // and warns. A forwarded CLIENT header is not — the caller chooses
    // whether to send one, so a warning there is a log-volume lever in the
    // caller's hand rather than something the operator can act on.
    let forwarded = aisix_gateway::ForwardedClientHeaders::resolve(hdr);
    aisix_gateway::resolve_extra_headers(hdr)
        .into_iter()
        .filter(|(name, _)| !(claude && name.as_str() == ANTHROPIC_BETA))
        .filter(|(name, _)| {
            if reserved.contains(&name.as_str()) {
                let dropped = "header not sent to a Bedrock upstream: AWS SigV4 derives \
                               this header from the request it signs, so a supplied \
                               value would break the signature rather than reach the \
                               upstream";
                if forwarded.claims(name.as_str()) {
                    tracing::debug!(header = %name, "{dropped}");
                } else {
                    tracing::warn!(header = %name, "{dropped}");
                }
                return false;
            }
            true
        })
        .map(|(name, value)| {
            (
                name.as_str().to_string(),
                String::from_utf8_lossy(value.as_bytes()).into_owned(),
            )
        })
        .collect()
}

const ANTHROPIC_BETA: &str = "anthropic-beta";

/// The `anthropic-beta` values the ProviderKey's headers carry — its
/// `default_headers` and a client header `forward_client_headers` admits.
/// No `anthropic-beta` header is sent to Claude on Bedrock, which reads
/// betas from the body, so a Claude request carries these in
/// `anthropic_beta`, filtered to the ones Bedrock takes like the caller's
/// own.
pub(crate) fn header_betas(ctx: &BridgeContext) -> Vec<String> {
    let mut headers = http::HeaderMap::new();
    for (name, value) in aisix_gateway::resolve_extra_headers(&ctx.header_ctx()) {
        if name.as_str() == ANTHROPIC_BETA {
            headers.append(name, value);
        }
    }
    aisix_provider_anthropic::platform::header_betas(Some(&headers))
}

/// Add `betas` to a Claude body's `anthropic_beta`, ahead of
/// [`aisix_provider_anthropic::platform::retain_bedrock_betas`]. A single
/// string there is read as a one-value list.
fn fold_betas(obj: &mut serde_json::Map<String, serde_json::Value>, betas: Vec<String>) {
    if betas.is_empty() {
        return;
    }
    let mut list = match obj.shift_remove("anthropic_beta") {
        Some(serde_json::Value::Array(list)) => list,
        Some(serde_json::Value::String(one)) => vec![serde_json::Value::String(one)],
        _ => Vec::new(),
    };
    list.extend(betas.into_iter().map(serde_json::Value::String));
    obj.insert("anthropic_beta".to_string(), serde_json::Value::Array(list));
}

/// Apply the per-`ProviderKey` request/response **body** override pipeline to
/// an already-serialized JSON body, mirroring `OpenAiBridge`'s order:
/// `param_renames` -> `param_constraints` -> `default_body_fields` ->
/// (`content_list_to_string`, when the response override sets it). Header
/// overrides are NOT applied here — Bedrock signs via the AWS SDK, so
/// `default_headers` ride [`DefaultHeadersInterceptor`] instead.
///
/// Only the `invoke_model` (Anthropic) path carries a JSON body; the Converse
/// path builds its request through the SDK's typed `InferenceConfiguration`
/// builder, which has no JSON body for these top-level-key transforms to act
/// on. (`param_constraints`'s temperature clamp IS still re-applied on the
/// Converse path via `build_inference_config` — see #463 — but `param_renames`
/// / `default_body_fields` / `content_list_to_string` have no Converse target.)
/// `drop_params` is not applied here: the InvokeModel caller applies it after
/// its own shaping, and Converse in [`StableJsonBodyInterceptor`].
pub(crate) fn apply_body_overrides(body: &mut serde_json::Value, ctx: &BridgeContext) {
    if let Some(r) = ctx.provider_key.request.as_ref() {
        apply_param_renames(body, &r.param_renames);
        if let Some(constraints) = &r.param_constraints {
            apply_param_constraints(body, constraints);
        }
        apply_default_body_fields(body, &r.default_body_fields);
    }
    if ctx
        .provider_key
        .response
        .as_ref()
        .is_some_and(|r| r.content_list_to_string)
    {
        apply_content_list_to_string(body);
    }
}

/// The InvokeModel body of an embedding request, with the Provider Key's
/// `request.*` body overrides applied. A key that rewrites nothing keeps
/// the typed serialization.
fn embed_body<T: serde::Serialize>(body: &T, ctx: &BridgeContext) -> Result<Vec<u8>, BridgeError> {
    let serialized = match ctx
        .provider_key
        .request
        .as_ref()
        .filter(|r| r.rewrites_body())
    {
        None => aisix_gateway::json_body(body),
        Some(overrides) => serde_json::to_value(body).and_then(|mut value| {
            aisix_gateway::body_overrides::apply_request_body_overrides(&mut value, overrides);
            aisix_gateway::json_body(&value)
        }),
    };
    serialized
        .map(Vec::from)
        .map_err(|e| BridgeError::Config(format!("serialize embedding request body: {e}")))
}

/// Injects `request.default_headers` into the outbound Bedrock request at
/// `modify_before_signing`, so the headers are part of the SigV4-signed
/// canonical request (#302 §5 / #340). The header list is pre-filtered by
/// [`filtered_default_headers`] (SigV4-owned names removed) at construction.
/// A header already present on the request is left untouched (the SDK / caller
/// wins); names or values that fail header parsing are skipped silently — the
/// block came from cp-api validation and an unparseable entry is a config
/// error one layer up, not a runtime failure the dispatch should hard-fail on.
#[derive(Debug)]
struct DefaultHeadersInterceptor {
    headers: Vec<(String, String)>,
}

impl Intercept for DefaultHeadersInterceptor {
    fn name(&self) -> &'static str {
        "AisixBedrockDefaultHeaders"
    }

    fn modify_before_signing(
        &self,
        context: &mut BeforeTransmitInterceptorContextMut<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let request = context.request_mut();
        for (name, value) in &self.headers {
            if request.headers().contains_key(name.as_str()) {
                continue;
            }
            // `try_insert` returns Err on a non-ASCII name / non-UTF-8 value;
            // we already guarded `contains_key`, so a parse failure just skips
            // this one entry rather than failing the whole request.
            let _ = request
                .headers_mut()
                .try_insert(name.clone(), value.clone());
        }
        Ok(())
    }
}

/// Re-serializes the Converse body with sorted keys before signing. Smithy
/// `Document` objects (and `requestMetadata`) are `HashMap`s, so tool
/// schemas, `toolUse.input` and `additionalModelRequestFields` otherwise
/// change key order per request and Bedrock prompt caching (exact prefix
/// match, tools first) never hits.
///
/// Runs once before the retry loop, not per attempt: the SDK checkpoints
/// the request right after this hook, so every attempt signs and sends the
/// rewritten bytes and the original body is not kept alongside them.
///
/// Reference: <https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html>
///
/// It also writes the caller's `temperature` / `top_p` into
/// `inferenceConfig` exactly: the SDK types those slots as `f32`, which
/// would send a client's `0.7` as `0.699999988079071`.
///
/// And it removes the Provider Key's `request.drop_params`, the one body
/// override Converse honours: this is the only point where the body the SDK
/// built exists as JSON.
#[derive(Debug, Default, Clone)]
pub(crate) struct StableJsonBodyInterceptor {
    sampling: ExactSampling,
    drop_params: Vec<String>,
}

impl StableJsonBodyInterceptor {
    fn new(sampling: ExactSampling, ctx: &BridgeContext) -> Self {
        Self {
            sampling,
            drop_params: ctx
                .provider_key
                .request
                .as_ref()
                .map(|r| r.drop_params.clone())
                .unwrap_or_default(),
        }
    }

    /// For CountTokens, which nests the Converse body under `input`.
    pub(crate) fn for_converse_count(ctx: &BridgeContext) -> Self {
        let mut hook = Self::new(ExactSampling::default(), ctx);
        for path in &mut hook.drop_params {
            path.insert_str(0, "input.converse.");
        }
        hook
    }
}

/// The `inferenceConfig` sampling values as the caller sent them.
#[derive(Debug, Default, Clone, Copy)]
struct ExactSampling {
    temperature: Option<f64>,
    top_p: Option<f64>,
}

impl Intercept for StableJsonBodyInterceptor {
    fn name(&self) -> &'static str {
        "AisixBedrockStableJsonBody"
    }

    fn modify_before_retry_loop(
        &self,
        context: &mut BeforeTransmitInterceptorContextMut<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let request = context.request_mut();
        let Some(body) = request
            .body()
            .bytes()
            .and_then(|b| stable_json_with(b, &self.sampling, &self.drop_params))
        else {
            return Ok(());
        };
        request
            .headers_mut()
            .insert("content-length", body.len().to_string());
        *request.body_mut() = aws_smithy_types::body::SdkBody::from(body);
        Ok(())
    }
}

/// `body` with every object's keys sorted, or `None` when it is not JSON.
/// Only keys are re-encoded; every scalar is copied as its original bytes, so
/// numbers keep their exact digits and large inline media strings are never
/// materialized.
#[cfg(test)]
fn stable_json(body: &[u8]) -> Option<Vec<u8>> {
    stable_json_with(body, &ExactSampling::default(), &[])
}

/// [`stable_json`], with `inferenceConfig.temperature` / `topP` written
/// from `sampling` where it holds a value, and each `drop_params` path
/// removed from the body and from its `additionalModelRequestFields`.
fn stable_json_with(
    body: &[u8],
    sampling: &ExactSampling,
    drop_params: &[String],
) -> Option<Vec<u8>> {
    // Leave room for the SDK envelope around nested caller JSON.
    const MAX_NESTING: usize = 256;
    let mut tokens = json_token_iter(body);
    let mut root = JsonValue::read(tokens.next()?.ok()?, &mut tokens, body, MAX_NESTING)?;
    if tokens.next().is_some() {
        return None;
    }
    for path in drop_params {
        root.drop_path(path);
        if let JsonValue::Object(members) = &mut root {
            if let Some(native) = members.get_mut("additionalModelRequestFields") {
                native.drop_path(path);
            }
        }
    }
    let mut out = Vec::with_capacity(body.len());
    write_sorted(root, &mut out, Slot::Root(sampling)).ok()?;
    Some(out)
}

enum JsonValue<'a> {
    Object(BTreeMap<Cow<'a, str>, JsonValue<'a>>),
    Array(Vec<JsonValue<'a>>),
    Scalar(&'a [u8]),
}

impl<'a> JsonValue<'a> {
    fn read(
        token: Token<'a>,
        tokens: &mut JsonTokenIterator<'a>,
        body: &'a [u8],
        remaining_nesting: usize,
    ) -> Option<Self> {
        Some(match token {
            Token::StartObject { .. } => {
                let remaining_nesting = remaining_nesting.checked_sub(1)?;
                let mut members = BTreeMap::new();
                loop {
                    match tokens.next()?.ok()? {
                        Token::EndObject { .. } => break,
                        Token::ObjectKey { key, .. } => {
                            let value =
                                Self::read(tokens.next()?.ok()?, tokens, body, remaining_nesting)?;
                            members.insert(key.to_unescaped().ok()?, value);
                        }
                        _ => return None,
                    }
                }
                Self::Object(members)
            }
            Token::StartArray { .. } => {
                let remaining_nesting = remaining_nesting.checked_sub(1)?;
                let mut items = Vec::new();
                loop {
                    let token = tokens.next()?.ok()?;
                    if matches!(token, Token::EndArray { .. }) {
                        break;
                    }
                    items.push(Self::read(token, tokens, body, remaining_nesting)?);
                }
                Self::Array(items)
            }
            Token::ValueString { offset, value } => {
                let end = offset.0 + value.as_escaped_str().len() + 2;
                Self::Scalar(body.get(offset.0..end)?)
            }
            number @ Token::ValueNumber { .. } => Self::Scalar(
                expect_number_as_string_or_null(Some(Ok(number)), body)
                    .ok()??
                    .as_bytes(),
            ),
            Token::ValueBool { value: true, .. } => Self::Scalar(b"true"),
            Token::ValueBool { value: false, .. } => Self::Scalar(b"false"),
            Token::ValueNull { .. } => Self::Scalar(b"null"),
            _ => return None,
        })
    }

    /// Remove the member a dot-separated key path names, as
    /// `apply_drop_params` does on a `serde_json::Value`.
    fn drop_path(&mut self, path: &str) {
        let mut keys = path.split('.');
        let Some(mut last) = keys.next() else {
            return;
        };
        let mut node = Some(self);
        for key in keys {
            node = node.and_then(|n| match n {
                Self::Object(members) => members.get_mut(last),
                _ => None,
            });
            last = key;
        }
        if let Some(Self::Object(members)) = node {
            members.remove(last);
        }
    }
}

/// Where in the body [`write_sorted`] is, as far as the exact sampling
/// values care.
#[derive(Clone, Copy)]
enum Slot<'a> {
    Root(&'a ExactSampling),
    InferenceConfig(&'a ExactSampling),
    Other,
}

fn write_sorted(value: JsonValue<'_>, out: &mut Vec<u8>, slot: Slot<'_>) -> serde_json::Result<()> {
    match value {
        JsonValue::Object(map) => {
            out.push(b'{');
            for (i, (k, v)) in map.into_iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                let k = k.as_ref();
                serde_json::to_writer(&mut *out, k)?;
                out.push(b':');
                let exact = match (slot, k) {
                    (Slot::InferenceConfig(s), "temperature") => s.temperature,
                    (Slot::InferenceConfig(s), "topP") => s.top_p,
                    _ => None,
                };
                if let Some(exact) = exact {
                    serde_json::to_writer(&mut *out, &exact)?;
                    continue;
                }
                let inner = match (slot, k) {
                    (Slot::Root(s), "inferenceConfig") => Slot::InferenceConfig(s),
                    _ => Slot::Other,
                };
                write_sorted(v, out, inner)?;
            }
            out.push(b'}');
        }
        JsonValue::Array(items) => {
            out.push(b'[');
            for (i, v) in items.into_iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_sorted(v, out, Slot::Other)?;
            }
            out.push(b']');
        }
        JsonValue::Scalar(raw) => out.extend_from_slice(raw),
    }
    Ok(())
}

/// Hands the response head and any buffered payload to telemetry before the
/// bridge sees the SDK's typed output.
#[derive(Debug)]
struct ResponseHeadersInterceptor;

impl Intercept for ResponseHeadersInterceptor {
    fn name(&self) -> &'static str {
        "AisixBedrockResponseHeaders"
    }

    fn read_before_transmit(
        &self,
        _context: &BeforeTransmitInterceptorContextRef<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        aisix_gateway::response_tap::clear_upstream_body();
        Ok(())
    }

    fn read_before_deserialization(
        &self,
        context: &BeforeDeserializationInterceptorContextRef<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let mut headers = http::HeaderMap::new();
        for (name, value) in context.response().headers() {
            if let (Ok(name), Ok(value)) = (
                http::HeaderName::from_bytes(name.as_bytes()),
                http::HeaderValue::from_str(value),
            ) {
                headers.append(name, value);
            }
        }
        aisix_gateway::note_upstream_response(&headers);
        Ok(())
    }

    fn read_after_deserialization(
        &self,
        context: &AfterDeserializationInterceptorContextRef<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let response = context.response();
        if let Some(bytes) = response.body().bytes().filter(|bytes| !bytes.is_empty()) {
            if let Some(capture) = aisix_gateway::tap_upstream_body(
                response.status().is_success(),
                aisix_gateway::UpstreamBodyFormat::Text,
            ) {
                capture.push(bytes);
            }
        }
        Ok(())
    }
}

/// Pull the upstream model id off the BridgeContext.
pub(crate) fn upstream_model(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    ctx.model
        .model_name
        .as_deref()
        .ok_or_else(|| BridgeError::InvalidUpstreamConfig("model.model_name missing".into()))
}

/// **Audit M2** — defense-in-depth check on the upstream model id
/// before it's URL-encoded into the Bedrock `/model/<id>/invoke`
/// path. The SDK encodes reserved characters, but pinning the
/// allowed set at the gateway layer prevents log-injection /
/// dashboard-label corruption (the model id propagates into metrics
/// labels) and forces typos to fail loudly at registration time.
///
/// Bedrock model ids are documented as
/// `<publisher>.<family>-<version>:<revision>` with all-ASCII tokens.
pub(crate) fn validate_model_id_chars(model_id: &str) -> Result<(), BridgeError> {
    if !model_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':' | '_' | '/'))
    {
        return Err(BridgeError::InvalidUpstreamConfig(format!(
            "bedrock model id {model_id:?} contains unexpected characters — \
             only [A-Za-z0-9._:/-] are allowed"
        )));
    }
    Ok(())
}

#[async_trait]
impl Bridge for BedrockBridge {
    fn name(&self) -> &'static str {
        self.name
    }

    fn wire_protocol(&self) -> &'static str {
        aisix_core::Adapter::Bedrock.wire_protocol()
    }

    fn reads_cache_markers(&self, ctx: &BridgeContext) -> bool {
        upstream_model(ctx).is_ok_and(|id| {
            !matches!(
                CachePoints::for_publisher(BedrockPublisher::from_model_id(id)),
                CachePoints::Off
            )
        })
    }

    async fn chat(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        self.chat_cow(std::borrow::Cow::Borrowed(req), ctx).await
    }

    async fn prepare_model(&self, provider_key: &aisix_core::ProviderKey, upstream_model: &str) {
        crate::profile::resolve(&self.http, provider_key, upstream_model).await;
    }

    fn serves_anthropic_messages(&self, upstream_model: &str) -> bool {
        crate::native::serves_anthropic_messages(upstream_model)
    }

    async fn anthropic_messages(
        &self,
        body: serde_json::Value,
        ctx: &BridgeContext,
    ) -> Result<aisix_gateway::NativeMessages, BridgeError> {
        self.native_messages(body, ctx).await
    }

    async fn anthropic_count_tokens(
        &self,
        body: serde_json::Value,
        ctx: &BridgeContext,
    ) -> Result<serde_json::Value, BridgeError> {
        self.native_count_tokens(body, ctx).await
    }

    /// `CountTokens` with the `converse` input: the messages, system prompt
    /// and tools [`Self::chat_converse`] sends. The API takes no other
    /// Converse field that shapes the prompt, and Bedrock refuses the models
    /// it cannot count.
    async fn count_chat_tokens(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<u64, BridgeError> {
        let req = aisix_gateway::tool_calls::chat_without_google_fields(req);
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        crate::profile::resolve(&self.http, &ctx.provider_key, upstream_id).await;
        let publisher = resolve_publisher(upstream_id)?;
        let (req, _) = aisix_gateway::tool_calls::legacy_functions_as_tools(req)?;
        let (req, _) = crate::tool_names::shorten(req);
        let fetched =
            fetch_media_urls(&req, ctx, Encoding::Bytes, user_and_tool_turns, |_| true).await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        aisix_gateway::structured_output::response_format(&req)?;
        let structured = bedrock_structured_output(&req, upstream_id);
        let tool_config = build_tool_config(&req, publisher, structured.as_ref())?;
        let guarded = crate::converse_req::NativeBlocks::from_request(&req)?
            .guardrail
            .is_some();
        let parts = ConverseParts::build(
            &req,
            upstream_id,
            &fetched,
            tool_config.as_ref(),
            guarded,
            ctx,
        )?;
        drop(req);
        self.count_converse_tokens(parts.systems, parts.messages, tool_config, ctx, upstream_id)
            .await
    }

    async fn chat_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        let req = aisix_gateway::tool_calls::chat_without_google_fields(req);
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        crate::profile::resolve(&self.http, &ctx.provider_key, upstream_id).await;
        let publisher = resolve_publisher(upstream_id)?;
        if crate::openai_compat::serves(&req, upstream_id) {
            let endpoint = self.chat_completions_endpoint(ctx)?;
            return crate::openai_compat::chat(endpoint, req, ctx, upstream_id).await;
        }
        // InvokeModel and Converse take tools, not the legacy fields.
        let (req, legacy) = aisix_gateway::tool_calls::legacy_functions_as_tools(req)?;
        // Claude answers a non-streamed request through InvokeModel, in
        // Anthropic Messages shape; every other publisher, and every
        // streamed request, through Converse.
        // InvokeModel has no place for `requestMetadata`, a Bedrock
        // `outputConfig`, `additionalModelResponseFieldPaths` or
        // `promptVariables`, so a Claude request carrying one is served by
        // Converse, as it is when streamed.
        let needs_converse = [
            "requestMetadata",
            "outputConfig",
            "additionalModelResponseFieldPaths",
            "promptVariables",
        ]
        .iter()
        .any(|k| req.extra.get(*k).is_some_and(|v| !v.is_null()));
        match publisher {
            Some(BedrockPublisher::Anthropic) if !needs_converse => {
                self.chat_anthropic(req, ctx, upstream_id).await
            }
            _ => self.chat_converse(req, ctx, upstream_id).await,
        }
        .map(|resp| legacy.reply(resp))
    }

    async fn chat_stream(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        self.chat_stream_cow(std::borrow::Cow::Borrowed(req), ctx)
            .await
    }

    async fn chat_stream_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        let req = aisix_gateway::tool_calls::chat_without_google_fields(req);
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        crate::profile::resolve(&self.http, &ctx.provider_key, upstream_id).await;
        resolve_publisher(upstream_id)?;
        if crate::openai_compat::serves(&req, upstream_id) {
            let endpoint = self.chat_completions_endpoint(ctx)?;
            return crate::openai_compat::chat_stream(endpoint, req, ctx, upstream_id).await;
        }
        // InvokeModel and Converse take tools, not the legacy fields.
        let (req, legacy) = aisix_gateway::tool_calls::legacy_functions_as_tools(req)?;
        // The synthetic tool's JSON only exists once its call is complete,
        // so that request runs non-streaming, under the budget a
        // non-streaming call gets, and its answer is replayed as a stream.
        if matches!(
            bedrock_structured_output(&req, upstream_id),
            Some(StructuredOutput::Tool { .. })
        ) {
            let chunks = response_into_stream_chunks(
                self.chat_converse(req, &ctx.non_streaming_ctx(), upstream_id)
                    .await?,
            );
            return Ok(
                legacy.reply_stream(Box::pin(futures::stream::iter(chunks.into_iter().map(Ok))))
            );
        }
        self.chat_converse_stream(req, ctx, upstream_id)
            .await
            .map(|stream| legacy.reply_stream(stream))
    }

    async fn rerank(
        &self,
        request: &serde_json::Value,
        ctx: &BridgeContext,
    ) -> Result<bytes::Bytes, BridgeError> {
        let model_id = upstream_model(ctx)?;
        validate_model_id_chars(model_id)?;
        crate::profile::resolve(&self.http, &ctx.provider_key, model_id).await;
        if !strip_region_prefix(&capability_id(model_id)).starts_with("cohere.rerank-") {
            return Err(BridgeError::InvalidRequest(
                "Amazon Bedrock reranking requires a Cohere Rerank model".into(),
            ));
        }
        let body = {
            let mut body = aisix_provider_openai::cohere::native_rerank_body(
                request,
                ctx.provider_key.request.as_ref(),
            );
            // InvokeModel selects the model in the URL and takes the Cohere
            // version as a number in the JSON body.
            // https://docs.opensearch.org/latest/tutorials/reranking/reranking-cohere-bedrock/
            body["api_version"] = 2.into();
            serde_json::to_vec(&body)
                .map_err(|e| BridgeError::Config(format!("serialize Bedrock rerank body: {e}")))?
        };
        let (client, auth_wait) = self.build_client_from_ctx(ctx).await?;
        let started = Instant::now() - auth_wait;
        let response = client
            .invoke_model()
            .model_id(model_id)
            .content_type("application/json")
            .accept("application/json")
            .body(Blob::new(body))
            .send()
            .await
            .map_err(|e| crate::errors::sdk_error(e, started, ctx.deadline))?;
        Ok(bytes::Bytes::from(response.body.into_inner()))
    }

    /// Native Bedrock embeddings (#723), LiteLLM `litellm/llms/bedrock/embed/`
    /// parity: `amazon.titan-embed-*` (Titan G1/V2 — the model embeds ONE
    /// text per InvokeModel, so batch inputs loop; LiteLLM iterates the
    /// same way) and `cohere.embed-*` (whole batch in one call). Other
    /// publishers expose no embedding models on Bedrock.
    async fn embed(
        &self,
        req: &EmbeddingRequest,
        ctx: &BridgeContext,
    ) -> Result<EmbeddingResponse, BridgeError> {
        req.require_text_input()?;
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        // An ARN names its model indirectly; the request still addresses it.
        crate::profile::resolve(&self.http, &ctx.provider_key, upstream_id).await;
        let capability = capability_id(upstream_id);
        let base_id = strip_region_prefix(&capability);
        let (client, auth_wait) = self.build_client_from_ctx(ctx).await?;
        let started = Instant::now() - auth_wait;
        let deadline = ctx.deadline;

        let mut data = Vec::with_capacity(req.input.len());
        let mut prompt_tokens: u64 = 0;
        let mut usage_reported = false;

        if base_id.starts_with("amazon.titan-embed") {
            usage_reported = !req.input.is_empty();
            for (i, text) in req.input.iter().enumerate() {
                let mut body = serde_json::json!({"inputText": text});
                // Multimodal G1 takes `embeddingConfig.outputEmbeddingLength`;
                // Text V2 takes `dimensions`, `normalize` and
                // `embeddingTypes`; Text G1 has none of them and rejects
                // unknown keys.
                if base_id.starts_with("amazon.titan-embed-image") {
                    if let Some(dims) = req.dimensions {
                        body["embeddingConfig"] =
                            serde_json::json!({"outputEmbeddingLength": dims});
                    }
                } else if base_id.contains("v2") {
                    if let Some(dims) = req.dimensions {
                        body["dimensions"] = dims.into();
                    }
                    if let Some(normalize) = req.extra.get("normalize") {
                        body["normalize"] = normalize.clone();
                    }
                    let types = req.embedding_types.as_ref();
                    if let Some(types) = types.or_else(|| req.extra.get("embeddingTypes")) {
                        body["embeddingTypes"] = types.clone();
                    }
                }
                let embedded = async {
                    let resp = client
                        .invoke_model()
                        .model_id(upstream_id)
                        .content_type("application/json")
                        .accept("application/json")
                        .body(Blob::new(embed_body(&body, ctx)?))
                        .send()
                        .await
                        .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
                    let parsed: TitanEmbedResponse = serde_json::from_slice(resp.body().as_ref())
                        .map_err(|e| {
                        BridgeError::upstream_json_decode("Bedrock Titan embedding response", &e)
                    })?;
                    parsed.into_parts()
                };
                // The deadline covers the batch, not each text.
                let embedded = async {
                    let Some(d) = deadline else {
                        return embedded.await;
                    };
                    tokio::time::timeout(d.saturating_sub(started.elapsed()), embedded)
                        .await
                        .unwrap_or_else(|_| {
                            Err(BridgeError::Timeout {
                                elapsed_ms: started.elapsed().as_millis() as u64,
                                cause: String::new(),
                            })
                        })
                };
                let (embedding, token_count) = embedded.await.inspect_err(|_| {
                    // The texts before this one were embedded and charged.
                    aisix_gateway::response_tap::note_billed_prompt_tokens(
                        prompt_tokens.min(u64::from(u32::MAX)) as u32,
                    );
                })?;
                if let Some(token_count) = token_count {
                    prompt_tokens += token_count;
                } else {
                    usage_reported = false;
                }
                data.push(EmbeddingObject {
                    index: i as u32,
                    object: "embedding".to_string(),
                    embedding: EmbeddingVector::Float(embedding),
                });
            }
        } else if base_id.starts_with("cohere.embed") {
            // Borrows the texts rather than copying them into a `Value`:
            // the body is what the SDK holds for the whole upstream wait.
            #[derive(serde::Serialize)]
            struct CohereEmbedRequest<'a> {
                texts: &'a [String],
                input_type: &'a str,
                #[serde(skip_serializing_if = "Option::is_none")]
                embedding_types: Option<serde_json::Value>,
                #[serde(skip_serializing_if = "Option::is_none")]
                output_dimension: Option<u32>,
                #[serde(skip_serializing_if = "Option::is_none")]
                truncate: Option<&'a serde_json::Value>,
                #[serde(skip_serializing_if = "Option::is_none")]
                max_tokens: Option<&'a serde_json::Value>,
            }
            // Bedrock has no base64 vectors, so a caller that wants them is
            // answered from the floats (the embeddings handler encodes them).
            // https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v4.html
            let embed_v4 = base_id.contains("embed-v4");
            let embedding_types = req.embedding_types.clone().or_else(|| {
                req.encoding_format.as_deref().map(|f| {
                    let f = if f == "base64" { "float" } else { f };
                    serde_json::json!([f])
                })
            });
            let body_bytes = embed_body(
                &CohereEmbedRequest {
                    texts: &req.input,
                    // The caller's purpose; `search_document` when it gave none.
                    input_type: req.input_type.as_deref().unwrap_or("search_document"),
                    embedding_types,
                    // Embed v4 takes a vector length; v3 has a fixed one.
                    output_dimension: req.dimensions.filter(|_| embed_v4),
                    truncate: req.extra.get("truncate"),
                    max_tokens: req.extra.get("max_tokens").filter(|_| embed_v4),
                },
                ctx,
            )?;
            let resp = client
                .invoke_model()
                .model_id(upstream_id)
                .content_type("application/json")
                .accept("application/json")
                .body(Blob::new(body_bytes))
                .send()
                .await
                .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
            let parsed: CohereEmbedResponse = serde_json::from_slice(resp.body().as_ref())
                .map_err(|e| {
                    BridgeError::upstream_json_decode("Bedrock Cohere embedding response", &e)
                })?;
            for (i, values) in parsed.embeddings.into_vectors().into_iter().enumerate() {
                data.push(EmbeddingObject {
                    index: i as u32,
                    object: "embedding".to_string(),
                    embedding: EmbeddingVector::Float(values),
                });
            }
            // Cohere reports billed tokens under `meta.billed_units` when it
            // reports any; without them the count is unavailable, never a
            // zero presented as reported.
            if let Some(tokens) = parsed
                .meta
                .and_then(|m| m.billed_units)
                .and_then(|b| b.input_tokens)
            {
                prompt_tokens = tokens;
                usage_reported = true;
            }
        } else {
            return Err(BridgeError::InvalidUpstreamConfig(format!(
                "bedrock embeddings support amazon.titan-embed-* and cohere.embed-* \
                 model ids; got {upstream_id:?}"
            )));
        }

        let tokens = prompt_tokens.min(u32::MAX as u64) as u32;
        let source = if usage_reported {
            EmbeddingUsageSource::Reported
        } else {
            EmbeddingUsageSource::Unavailable
        };
        Ok(EmbeddingResponse {
            object: "list".to_string(),
            model: req.model.clone(),
            data,
            usage: EmbeddingUsage {
                prompt_tokens: tokens,
                total_tokens: tokens,
                // The upstream reports no total; the one above is the prompt
                // count, filled for the client.
                upstream_total_tokens: 0,
                prompt_reported: matches!(source, EmbeddingUsageSource::Reported),
                total_reported: false,
                source,
            },
        })
    }
}

/// Titan embed response per the Amazon Titan Embeddings docs: the vector
/// and `inputTextTokenCount`. Text V2 names the vector `embedding` unless
/// only `binary` was requested, when it is in `embeddingsByType` alone.
#[derive(Debug, Deserialize)]
struct TitanEmbedResponse {
    embedding: Option<Vec<f32>>,
    #[serde(rename = "embeddingsByType", default)]
    by_type: std::collections::BTreeMap<String, Vec<f32>>,
    #[serde(rename = "inputTextTokenCount")]
    input_text_token_count: Option<u64>,
}

impl TitanEmbedResponse {
    /// The vector of the response, `float` when both types came back, and
    /// its token count.
    fn into_parts(mut self) -> Result<(Vec<f32>, Option<u64>), BridgeError> {
        let vector = self
            .embedding
            .or_else(|| self.by_type.remove("float"))
            .or_else(|| self.by_type.into_values().next())
            .ok_or_else(|| {
                BridgeError::UpstreamDecode(
                    "Bedrock Titan embedding response carries no embedding".into(),
                )
            })?;
        Ok((vector, self.input_text_token_count))
    }
}

/// Cohere-on-Bedrock embed response: `embeddings` is one vector per text
/// (`embeddings_floats`), or an object keyed by embedding type
/// (`embeddings_by_type`, the Embed v4 shape when types are requested).
#[derive(Debug, Deserialize)]
struct CohereEmbedResponse {
    embeddings: CohereEmbeddings,
    #[serde(default)]
    meta: Option<CohereMeta>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CohereEmbeddings {
    Floats(Vec<Vec<f32>>),
    ByType(std::collections::BTreeMap<String, Vec<Vec<f32>>>),
}

impl CohereEmbeddings {
    /// The vectors of the response, `float` first when several types came
    /// back.
    fn into_vectors(self) -> Vec<Vec<f32>> {
        match self {
            Self::Floats(v) => v,
            Self::ByType(mut by_type) => by_type
                .remove("float")
                .or_else(|| by_type.into_values().next())
                .unwrap_or_default(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct CohereMeta {
    #[serde(default)]
    billed_units: Option<CohereBilledUnits>,
}

#[derive(Debug, Deserialize)]
struct CohereBilledUnits {
    #[serde(default)]
    input_tokens: Option<u64>,
}

/// Fit the Anthropic Messages body InvokeModel sends to what Bedrock's
/// Claude takes: the Bedrock-native blocks come off the body (they travel
/// as request headers), and the caller's `additionalModelRequestFields`
/// join it, as Converse does for Claude. `stop`, `stop_sequences` and
/// `max_completion_tokens` are not touched here: the body keeps what the
/// shared Anthropic builder (and any body override) put there, so a value
/// the builder cannot map reaches the upstream as sent.
fn shape_invoke_body(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    req: &ChatFormat,
    header_betas: Vec<String>,
) {
    for key in [
        "guardrailConfig",
        "performanceConfig",
        "serviceTier",
        "service_tier",
        "requestMetadata",
        "outputConfig",
        "additionalModelRequestFields",
    ] {
        obj.shift_remove(key);
    }
    if let Some(serde_json::Value::Object(fields)) = req.extra.get("additionalModelRequestFields") {
        let mut fields = fields.clone();
        aisix_gateway::conversation_fields::drop_conversation_fields(
            &mut fields,
            aisix_gateway::conversation_fields::Wire::Anthropic,
        );
        obj.extend(fields);
    }
    aisix_provider_anthropic::platform::retain_bedrock_thinking_display(obj);
    fold_betas(obj, header_betas);
    aisix_provider_anthropic::platform::retain_bedrock_betas(obj);
}

impl BedrockBridge {
    /// Dispatch Anthropic-on-Bedrock chat via the legacy /invoke
    /// path. Body shape per
    /// <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages.html>:
    /// the Anthropic Messages JSON minus the `model` field (Bedrock
    /// keys dispatch off the URL) plus `anthropic_version:
    /// "bedrock-2023-05-31"`. Kept alongside `chat_converse` because
    /// the existing customer deployments + e2e tests pin the
    /// Anthropic-shape outbound body; future PR can fold this into
    /// the Converse path once cp-api / dashboard tests have been
    /// updated to assert the Converse envelope instead.
    async fn chat_anthropic(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatResponse, BridgeError> {
        // The caller's cap goes in as `max_tokens` under either name.
        let mut req = req;
        if req.max_tokens.is_none() {
            if let Some(cap) = crate::converse_req::max_tokens(&req) {
                req.to_mut().max_tokens = Some(cap);
            }
        }
        // Every intermediate stays inside this block, so only the wire
        // bytes are alive while the upstream is awaited.
        let urls = MediaUrls::Refused("Claude on Amazon Bedrock");
        let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, user_and_tool_turns, |m| {
            anthropic_needs_fetch(m, urls)
        })
        .await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let (client, auth_wait) = self.build_client_from_ctx(ctx).await?;
        let positional_system;
        let body_bytes = {
            let (system, messages) =
                split_system_with(&req, true, keeps_mid_system(&ctx.model), urls, &fetched)
                    .map_err(|e| BridgeError::InvalidRequest(format!("{e}")))?;
            positional_system = aisix_provider_anthropic::wire::has_positional_system(&messages);
            // The `model` field is stripped below: /invoke keys the model
            // off the URL.
            let mut anthropic_req = build_request(&req, upstream_id, system, messages, false)?;
            apply_auto_prompt_caching(&mut anthropic_req, &ctx.model);
            let mut body_value = serde_json::to_value(&anthropic_req).map_err(|e| {
                BridgeError::Config(format!("serialize Anthropic request body: {e}"))
            })?;
            if let (Some(obj), Some(overrides)) =
                (body_value.as_object_mut(), &ctx.provider_key.request)
            {
                if anthropic_req.yields_max_tokens_to(overrides) {
                    obj.shift_remove("max_tokens");
                }
            }
            drop(anthropic_req);
            // Bedrock takes a marker's `type` and `ttl` and nothing else.
            retain_cache_control_fields(&mut body_value, |k| matches!(k, "type" | "ttl"));
            // Apply the per-ProviderKey body override pipeline (#340) BEFORE the
            // Vertex-style Bedrock shaping below, so the `model`/`stream` strip
            // keeps the final say and an override can never reintroduce a
            // URL-borne `model` into the /invoke body.
            apply_body_overrides(&mut body_value, ctx);
            if let Some(obj) = body_value.as_object_mut() {
                shape_invoke_body(obj, &req, header_betas(ctx));
                obj.shift_remove("model");
                obj.shift_remove("stream");
                obj.insert(
                    "anthropic_version".to_string(),
                    serde_json::Value::String(BEDROCK_ANTHROPIC_VERSION.to_string()),
                );
            }
            // After the shaping, which merges the caller's
            // `additionalModelRequestFields` into the body.
            if let Some(constraints) = pk_param_constraints(ctx) {
                apply_param_constraints(&mut body_value, constraints);
            }
            if let Some(r) = ctx.provider_key.request.as_ref() {
                apply_drop_params(&mut body_value, &r.drop_params);
            }
            aisix_gateway::json_body(&body_value).map_err(|e| {
                BridgeError::Config(format!("serialize Anthropic request body bytes: {e}"))
            })?
        };

        let native = crate::converse_req::NativeBlocks::from_request(&req)?;
        native.check_header_values()?;
        // The owned request is not needed past its wire bytes.
        drop(req);
        let body_bytes = aisix_gateway::headroom::marker_free_body(
            aisix_gateway::headroom::Wire::Messages,
            upstream_id,
            body_bytes,
        )
        .await?;
        let started = Instant::now() - auth_wait;
        let deadline = ctx.deadline;
        let mut call = client
            .invoke_model()
            .model_id(upstream_id)
            .content_type("application/json")
            .accept("application/json")
            .body(Blob::new(Vec::from(body_bytes)));
        // InvokeModel takes the Bedrock-native blocks as request headers.
        if let Some(g) = native.guardrail.as_ref() {
            let field = |k: &str| g.get(k).and_then(|v| v.as_str()).map(str::to_string);
            call = call
                .set_guardrail_identifier(field("guardrailIdentifier"))
                .set_guardrail_version(field("guardrailVersion"));
            if let Some(trace) = field("trace") {
                call = call.trace(aws_sdk_bedrockruntime::types::Trace::from(
                    trace.to_ascii_uppercase().as_str(),
                ));
            }
        }
        if let Some(p) = native.performance.as_ref() {
            call = call.performance_config_latency(p.latency().clone());
        }
        if let Some(tier) = native.service_tier.as_ref() {
            call = call.service_tier(tier.r#type().clone());
        }
        let resp = call.send().await.map_err(|e| {
            aisix_gateway::instructions::with_system_placement_hint(
                crate::errors::sdk_error(e, started, deadline),
                positional_system,
                &ctx.model,
            )
        })?;
        let request_id = aws_sdk_bedrockruntime::operation::RequestId::request_id(&resp)
            .unwrap_or_default()
            .to_string();

        let parsed: AnthropicResponse = serde_json::from_slice(resp.body().as_ref())
            .map_err(|e| BridgeError::upstream_json_decode("Bedrock Anthropic response", &e))?;
        let mut chat = response_into_chat_response_from(
            parsed,
            &reasoning_origin(Some(BedrockPublisher::Anthropic), ctx),
        );
        if chat.id.is_empty() {
            chat.id = request_id;
        }
        if chat.service_tier.is_none() {
            chat.service_tier =
                ServiceTier::native(resp.service_tier().map(|t| t.as_str().to_owned()));
        }
        if native.traces_guardrail() {
            const TRACE: &str = "amazon-bedrock-trace";
            let body = serde_json::from_slice::<serde_json::Value>(resp.body().as_ref());
            if let Some(trace) = body
                .ok()
                .and_then(|mut b| b.get_mut(TRACE).map(|t| t.take()))
            {
                chat.provider_fields
                    .response
                    .insert(TRACE.to_string(), trace);
            }
        }
        Ok(chat)
    }

    /// The Chat Completions endpoint for this provider key: its parsed
    /// credentials, its `api_base` (or the region's host), and the extra
    /// headers the SigV4 signature covers.
    fn chat_completions_endpoint(
        &self,
        ctx: &BridgeContext,
    ) -> Result<crate::openai_compat::Endpoint, BridgeError> {
        let creds = BedrockSecret::parse(&ctx.provider_key.api_key)?;
        #[cfg(test)]
        let base = self
            .endpoint_url_override
            .clone()
            .or_else(|| ctx.provider_key.api_base.clone());
        #[cfg(not(test))]
        let base = ctx.provider_key.api_base.clone();
        Ok(crate::openai_compat::Endpoint {
            client: aisix_gateway::upstream_tls::client_for_provider_key(
                &self.http,
                ctx.provider_key.upstream_connection().as_ref(),
            ),
            creds,
            base,
            extra_headers: filtered_extra_headers(&ctx.header_ctx(), false),
        })
    }

    /// The provider key's `api_base`, where an empty one is none: that is
    /// how an override is cleared.
    fn api_base<'a>(&'a self, ctx: &'a BridgeContext) -> Result<Option<&'a str>, BridgeError> {
        let configured = ctx.provider_key.api_base.as_deref();
        #[cfg(test)]
        let configured = self.endpoint_url_override.as_deref().or(configured);
        let Some(base) = configured.filter(|b| !b.trim().is_empty()) else {
            return Ok(None);
        };
        match aisix_gateway::aws_auth::unusable_endpoint(base) {
            Some(reason) => Err(BridgeError::invalid_upstream_endpoint(
                &format!("bedrock api_base {reason}"),
                base,
                None,
            )),
            None => Ok(Some(crate::openai_compat::runtime_root(base))),
        }
    }

    /// Resolve credentials + build an SDK client. Pulled out of
    /// `chat_converse` / `chat_converse_stream` because both methods
    /// need it and the body is identical.
    ///
    /// The second value is how long the credentials took: it counts against
    /// the request's deadline, so a caller starts its clock that much
    /// earlier.
    pub(crate) async fn build_client_from_ctx(
        &self,
        ctx: &BridgeContext,
    ) -> Result<(BedrockClient, std::time::Duration), BridgeError> {
        if ctx
            .provider_key
            .tls
            .as_ref()
            .and_then(|t| t.post_quantum_key_exchange)
            == Some(false)
        {
            // Once per provider key: this runs on every request.
            static WARNED: std::sync::LazyLock<
                std::sync::Mutex<std::collections::HashSet<String>>,
            > = std::sync::LazyLock::new(Default::default);
            let first = WARNED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(ctx.provider_key_id.to_string());
            if first {
                tracing::warn!(
                    provider_key_id = %ctx.provider_key_id,
                    "provider_key.tls.post_quantum_key_exchange=false is not applied to native AWS Bedrock SDK requests; the process-wide SDK TLS client is used"
                );
            }
        }
        // Parse credentials per-request to keep the bridge stateless —
        // credential rotation lands as soon as the PK snapshot
        // refreshes, no client cache invalidation needed.
        let creds = BedrockSecret::parse(&ctx.provider_key.api_key)?;
        let endpoint_url = self.api_base(ctx)?;
        // Converse paths carry no JSON body, but default_headers still apply
        // (header-level, publisher-agnostic) via the signing interceptor.
        let asked = Instant::now();
        let auth = creds.request_auth(ctx.deadline).await?;
        let auth_wait = asked.elapsed();
        let claude = upstream_model(ctx).is_ok_and(|id| {
            BedrockPublisher::from_model_id(id) == Some(BedrockPublisher::Anthropic)
        });
        build_client(
            &auth,
            creds.region(),
            endpoint_url,
            &ctx.header_ctx(),
            claude,
            ctx.deadline.map(|d| d.saturating_sub(auth_wait)),
        )
        .map(|client| (client, auth_wait))
    }

    /// Dispatch Bedrock chat via the unified Converse API.
    ///
    /// Request: `POST /model/<modelId>/converse`. The SDK builds the
    /// Converse JSON envelope from typed builders, signs SigV4, and POSTs
    /// to the resolved endpoint. Converse uses ONE wire shape for every
    /// Bedrock publisher.
    ///
    /// Reference: <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html>
    async fn chat_converse(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatResponse, BridgeError> {
        let (req, short_names) = crate::tool_names::shorten(req);
        let fetched =
            fetch_media_urls(&req, ctx, Encoding::Bytes, user_and_tool_turns, |_| true).await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let (client, auth_wait) = self.build_client_from_ctx(ctx).await?;
        let publisher = BedrockPublisher::from_model_id(upstream_id);
        let native = crate::converse_req::NativeBlocks::from_request(&req)?;
        aisix_gateway::structured_output::response_format(&req)?;
        let structured = bedrock_structured_output(&req, upstream_id);
        let tool_config = build_tool_config(&req, publisher, structured.as_ref())?;
        let mut parts = ConverseParts::build(
            &req,
            upstream_id,
            &fetched,
            tool_config.as_ref(),
            native.guardrail.is_some(),
            ctx,
        )?;
        parts.compress(upstream_id).await?;

        let started = Instant::now() - auth_wait;
        let deadline = ctx.deadline;
        let interceptor = StableJsonBodyInterceptor::new(parts.sampling, ctx);
        let fields = ResponseFields::requested(&native);
        let mut call = client.converse().model_id(upstream_id);
        for sb in parts.systems {
            call = call.system(sb);
        }
        for mb in parts.messages {
            call = call.messages(mb);
        }
        if let Some(cfg) = parts.inference {
            call = call.inference_config(cfg);
        }
        if let Some(fields) = parts.additional {
            call = call.additional_model_request_fields(fields);
        }
        let output_config = native.output_config.clone().or_else(|| match &structured {
            Some(StructuredOutput::Native(schema)) => build_output_config(&req, schema),
            _ => None,
        });
        if let Some(cfg) = output_config {
            call = call.output_config(cfg);
        }
        if let Some(tc) = tool_config {
            call = call.tool_config(tc);
        }
        if let Some(g) = native.converse_guardrail() {
            call = call.guardrail_config(g);
        }
        if let Some(p) = native.performance {
            call = call.performance_config(p);
        }
        if let Some(t) = native.service_tier {
            call = call.service_tier(t);
        }
        for (k, v) in native.request_metadata {
            call = call.request_metadata(k, v);
        }
        for (k, v) in native.prompt_variables {
            call = call.prompt_variables(k, v);
        }
        call = call.set_additional_model_response_field_paths(native.response_field_paths);

        // Neither the owned request nor its schema is needed past the wire
        // bytes.
        drop(req);
        let answers_through_tool = matches!(structured, Some(StructuredOutput::Tool { .. }));
        drop(structured);
        let mut call = call.customize().interceptor(interceptor);
        if let Some(fields) = &fields {
            call = call.interceptor(fields.clone());
        }
        let resp = call
            .send()
            .await
            .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
        let request_id = aws_sdk_bedrockruntime::operation::RequestId::request_id(&resp)
            .unwrap_or_default()
            .to_string();
        let mut chat =
            converse_output_into_chat_response(resp, upstream_id, reasoning_origin(publisher, ctx));
        chat.id = request_id;
        if let Some(fields) = fields {
            chat.provider_fields.response = fields.take();
        }
        if answers_through_tool {
            unwrap_json_tool_call(&mut chat);
        }
        Ok(short_names.reply(chat))
    }

    /// Dispatch Bedrock chat via the unified Converse stream API.
    ///
    /// Request: `POST /model/<modelId>/converse-stream`. The SDK
    /// reads the binary `vnd.amazon.eventstream` body internally and
    /// yields typed [`ConverseStreamOutput`] events through the
    /// returned stream; each maps to zero, one, or two [`ChatChunk`]s —
    /// see [`emit_converse_chunk`].
    ///
    /// Reference: <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStream.html>
    async fn chat_converse_stream(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatChunkStream, BridgeError> {
        let (req, short_names) = crate::tool_names::shorten(req);
        let fetched =
            fetch_media_urls(&req, ctx, Encoding::Bytes, user_and_tool_turns, |_| true).await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let (client, auth_wait) = self.build_client_from_ctx(ctx).await?;
        let publisher = BedrockPublisher::from_model_id(upstream_id);
        let native = crate::converse_req::NativeBlocks::from_request(&req)?;
        // `chat_stream_cow` serves the synthetic-tool shape before this.
        aisix_gateway::structured_output::response_format(&req)?;
        let structured = bedrock_structured_output(&req, upstream_id);
        let tool_config = build_tool_config(&req, publisher, structured.as_ref())?;
        let mut parts = ConverseParts::build(
            &req,
            upstream_id,
            &fetched,
            tool_config.as_ref(),
            native.guardrail.is_some(),
            ctx,
        )?;
        parts.compress(upstream_id).await?;

        let started = Instant::now() - auth_wait;
        let deadline = ctx.deadline;
        let interceptor = StableJsonBodyInterceptor::new(parts.sampling, ctx);
        let fields = ResponseFields::requested(&native);
        let mut call = client.converse_stream().model_id(upstream_id);
        for sb in parts.systems {
            call = call.system(sb);
        }
        for mb in parts.messages {
            call = call.messages(mb);
        }
        if let Some(cfg) = parts.inference {
            call = call.inference_config(cfg);
        }
        if let Some(fields) = parts.additional {
            call = call.additional_model_request_fields(fields);
        }
        let output_config = native.output_config.clone().or_else(|| match &structured {
            Some(StructuredOutput::Native(schema)) => build_output_config(&req, schema),
            _ => None,
        });
        if let Some(cfg) = output_config {
            call = call.output_config(cfg);
        }
        if let Some(tc) = tool_config {
            call = call.tool_config(tc);
        }
        if let Some(g) = native.stream_guardrail() {
            call = call.guardrail_config(g);
        }
        if let Some(p) = native.performance {
            call = call.performance_config(p);
        }
        if let Some(t) = native.service_tier {
            call = call.service_tier(t);
        }
        for (k, v) in native.request_metadata {
            call = call.request_metadata(k, v);
        }
        for (k, v) in native.prompt_variables {
            call = call.prompt_variables(k, v);
        }
        call = call.set_additional_model_response_field_paths(native.response_field_paths);

        // Neither the owned request nor its schema is needed past the wire
        // bytes.
        drop(req);
        drop(structured);
        let mut call = call.customize().interceptor(interceptor);
        if let Some(fields) = &fields {
            call = call.interceptor(fields.clone());
        }
        let mut resp = call
            .send()
            .await
            .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
        let request_id = aws_sdk_bedrockruntime::operation::RequestId::request_id(&resp)
            .unwrap_or_default()
            .to_string();

        let upstream_id_owned = upstream_id.to_string();
        let origin = reasoning_origin(publisher, ctx);
        let error_capture =
            aisix_gateway::tap_upstream_body(true, aisix_gateway::UpstreamBodyFormat::Text);
        let stream = async_stream::try_stream! {
            let mut state = ConverseStreamState {
                origin: Some(origin),
                ..ConverseStreamState::default()
            };
            // The trace arrives in the `metadata` event, after the finish
            // reason: a request that asked for fields gets its finish chunk
            // once that event, or the end of the stream, is in.
            let mut finish: Option<ChatChunk> = None;
            let release = |finish: &mut Option<ChatChunk>| {
                let mut chunk = finish.take()?;
                chunk.provider_fields.response = fields.as_ref().map(ResponseFields::take).unwrap_or_default();
                Some(chunk)
            };
            loop {
                let event = resp.stream.recv().await;
                if let Some(chunk) = release(&mut finish) {
                    yield chunk;
                }
                match event {
                    Ok(Some(event)) => {
                        aisix_gateway::response_tap::note_upstream_read();
                        for mut chunk in emit_converse_chunk(event, &upstream_id_owned, &mut state) {
                            chunk.id = request_id.clone();
                            if fields.is_some() && chunk.finish_reason.is_some() {
                                finish = Some(chunk);
                            } else {
                                yield chunk;
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        if let (Some(capture), Some(payload)) =
                            (&error_capture, crate::errors::stream_error_payload(&e))
                        {
                            capture.push(payload);
                        }
                        Err(map_converse_stream_event_error(e))?;
                    }
                }
            }
        };
        Ok(short_names.reply_stream(Box::pin(stream)))
    }
}

/// The parts of a Converse request built from the chat request, shared by
/// Converse and ConverseStream so the two cannot drift.
struct ConverseParts {
    systems: Vec<SystemContentBlock>,
    messages: Vec<BedrockMessage>,
    inference: Option<InferenceConfiguration>,
    additional: Option<aws_smithy_types::Document>,
    sampling: ExactSampling,
}

impl ConverseParts {
    async fn compress(&mut self, model: &str) -> Result<(), BridgeError> {
        use aisix_gateway::headroom;
        use serde_json::Value;
        if !headroom::is_active() {
            return Ok(());
        }
        let body = aisix_gateway::json_body(&self.headroom_projection())
            .map_err(|_| BridgeError::Config("could not encode Converse context".into()))?;
        let body = headroom::marker_free_body(headroom::Wire::Converse, model, body).await?;
        let compressed: Value = serde_json::from_slice(&body)
            .map_err(|_| BridgeError::Config("could not decode Converse context".into()))?;
        for (i, message) in self.messages.iter_mut().enumerate() {
            for (j, block) in message.content.iter_mut().enumerate() {
                let from = &compressed["messages"][i]["content"][j];
                match block {
                    ContentBlock::Text(text) => {
                        if let Some(value) = from["text"].as_str() {
                            *text = value.to_owned();
                        }
                    }
                    ContentBlock::ToolResult(tool) => {
                        for (k, part) in tool.content.iter_mut().enumerate() {
                            if let (ToolResultContentBlock::Text(text), Some(value)) =
                                (part, from["toolResult"]["content"][k]["text"].as_str())
                            {
                                *text = value.to_owned();
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// The textual slots of the request and what decides how they may be
    /// compressed: its tool and cache structure and Claude's thinking. The SDK
    /// serializes and signs the original typed request with the slots
    /// updated, keeping media and other blocks in their original forms.
    fn headroom_projection(&self) -> serde_json::Value {
        use serde_json::json;
        let messages = self
            .messages
            .iter()
            .map(|row| {
                let content = row
                    .content()
                    .iter()
                    .map(|block| match block {
                        ContentBlock::Text(text) => json!({"text": text}),
                        ContentBlock::ToolUse(tool) => json!({"toolUse": {
                            "toolUseId": tool.tool_use_id(), "name": tool.name(),
                        }}),
                        ContentBlock::ToolResult(tool) => json!({"toolResult": {
                            "toolUseId": tool.tool_use_id(),
                            "content": tool.content().iter().map(|part| match part {
                                ToolResultContentBlock::Text(text) => json!({"text": text}),
                                _ => json!({}),
                            }).collect::<Vec<_>>(),
                        }}),
                        ContentBlock::CachePoint(_) => json!({"cachePoint": {}}),
                        ContentBlock::ReasoningContent(reasoning) => json!({
                            "reasoningContent": match reasoning {
                                ReasoningContentBlock::ReasoningText(text) => json!({
                                    "reasoningText": {"signature": text.signature()},
                                }),
                                ReasoningContentBlock::RedactedContent(_) => {
                                    json!({"redactedContent": ""})
                                }
                                _ => json!({}),
                            },
                        }),
                        _ => json!({}),
                    })
                    .collect::<Vec<_>>();
                json!({"role": row.role().as_str(), "content": content})
            })
            .collect::<Vec<_>>();
        let mut projected = json!({"messages": messages});
        // Claude places this checkpoint itself, after the final message.
        if let Some(fields) = self.additional.as_ref().and_then(|d| d.as_object()) {
            if fields.contains_key("cache_control") {
                projected["cache_control"] = json!({});
            }
            if let Some(kind) = fields
                .get("thinking")
                .and_then(|thinking| thinking.as_object()?.get("type")?.as_string())
            {
                projected["additionalModelRequestFields"] = json!({"thinking": {"type": kind}});
            }
        }
        projected
    }

    fn build(
        req: &ChatFormat,
        upstream_id: &str,
        fetched: &FetchedMedia,
        tool_config: Option<&ToolConfiguration>,
        guarded: bool,
        ctx: &BridgeContext,
    ) -> Result<Self, BridgeError> {
        check_history_tool_calls(req)?;
        let auto_cache_ttl = auto_prompt_caching_ttl(&ctx.model);
        let publisher = BedrockPublisher::from_model_id(upstream_id);
        // Converse rejects tool blocks in a request without a
        // `toolConfig`, so with no tools to send the history is rewritten.
        let neutralized = tool_config
            .is_none()
            .then(|| crate::converse_req::neutralize_tool_history(req))
            .flatten();
        let history = neutralized.as_ref().unwrap_or(req);
        let (systems, messages) =
            build_converse_inputs(history, publisher, fetched, auto_cache_ttl, guarded)?;
        let (additional, thinking_max_tokens) =
            build_converse_additional_model_request_fields(req, upstream_id, tool_config, ctx)?;
        let inference = build_inference_config(
            req,
            upstream_id,
            thinking_max_tokens,
            pk_param_constraints(ctx),
        )?;
        let sampling = ExactSampling {
            temperature: clamped_temperature(req, pk_param_constraints(ctx)),
            top_p: req.top_p,
        };
        Ok(Self {
            systems,
            messages,
            inference,
            additional,
            sampling,
        })
    }
}

/// Translate the gateway [`ChatFormat`] into the SDK's typed
/// `(Vec<SystemContentBlock>, Vec<Message>)` Converse inputs.
///
/// System and developer messages → top-level `system[]` blocks
/// (Converse splits instructions out of `messages[]` per AWS spec).
/// User messages → `messages[]` with a text content block.
/// Assistant messages → a text block plus a `toolUse` block per OpenAI
/// `tool_calls` entry (#560, multi-turn history).
/// `role:"tool"` results → `toolResult` blocks carried in a user
/// message; consecutive results coalesce into one (Converse requires all
/// of a turn's results in a single user message). A request with no turn
/// leaves `messages[]` empty, and Bedrock answers it.
fn build_converse_inputs(
    req: &ChatFormat,
    publisher: Option<BedrockPublisher>,
    fetched: &FetchedMedia,
    auto_cache_ttl: Option<&str>,
    guarded: bool,
) -> Result<(Vec<SystemContentBlock>, Vec<BedrockMessage>), BridgeError> {
    let claude = publisher == Some(BedrockPublisher::Anthropic);
    let cache = CachePoints::for_publisher(publisher);
    let (prefix, conversation) = instructions::split_leading(&req.messages);
    let mut systems = Vec::new();
    for msg in prefix {
        let before = systems.len();
        if marked_text_parts(msg, cache).is_some() {
            for (text, point) in converse_instruction_parts(msg, cache) {
                systems.push(SystemContentBlock::Text(text.to_string()));
                if let Some(point) = point {
                    systems.push(SystemContentBlock::CachePoint(point));
                }
            }
        } else {
            let text = msg.content_str();
            if !text.trim().is_empty() {
                systems.push(SystemContentBlock::Text(text.into_owned()));
            }
        }
        if let Some(point) = cache.point(message_cache_control(msg)) {
            if systems.len() > before && matches!(systems.last(), Some(SystemContentBlock::Text(_)))
            {
                systems.push(SystemContentBlock::CachePoint(point));
            }
        }
    }
    let mut messages: Vec<BedrockMessage> = Vec::new();
    // Parallel tool calls return in one Converse user message, their
    // results first and the results' images after them.
    let mut pending_tool_results: Vec<ContentBlock> = Vec::new();
    let mut pending_tool_images: Vec<ContentBlock> = Vec::new();
    // Where in `messages` a tool output sent as a user turn landed.
    let mut tool_outputs: Vec<usize> = Vec::new();

    // Converse rejects a turn with nothing in it, so skip those before
    // grouping adjacent tool results. One holding only Claude's signed
    // thinking goes back to Claude, unless it would end the request.
    let last = conversation.len().saturating_sub(1);
    let conversation = conversation.iter().enumerate().filter(|(index, msg)| {
        !msg.is_silent_turn()
            || (claude && *index < last && replayed_reasoning(msg, claude).next().is_some())
    });
    for (index, msg) in instructions::tool_results_first(conversation) {
        let index = prefix.len() + index;
        if !matches!(msg.role, Role::Tool | Role::Function) && !pending_tool_results.is_empty() {
            let mut blocks = std::mem::take(&mut pending_tool_results);
            blocks.append(&mut pending_tool_images);
            messages.push(build_message(ConversationRole::User, blocks)?);
        }
        match msg.role {
            Role::System | Role::Developer => {
                let mut blocks = Vec::new();
                for (text, point) in converse_instruction_parts(msg, cache) {
                    blocks.push(ContentBlock::Text(text.to_string()));
                    if let Some(point) = point {
                        blocks.push(ContentBlock::CachePoint(point));
                    }
                }
                instructions::annotate_user(&mut blocks, |text| {
                    ContentBlock::Text(text.to_string())
                });
                if !blocks.is_empty() {
                    mark_end_of_turn(&mut blocks, cache, msg);
                    messages.push(build_message(ConversationRole::User, blocks)?);
                }
            }
            Role::User => {
                let mut blocks = user_content_blocks(msg, index, claude, cache, fetched)?;
                mark_end_of_turn(&mut blocks, cache, msg);
                if req.tool_output_turns.binary_search(&index).is_ok() {
                    tool_outputs.push(messages.len());
                }
                messages.push(build_message(ConversationRole::User, blocks)?);
            }
            Role::Assistant => {
                let mut blocks = assistant_content_blocks(msg, cache, claude)?;
                mark_end_of_turn(&mut blocks, cache, msg);
                messages.push(build_message(ConversationRole::Assistant, blocks)?);
            }
            Role::Tool | Role::Function => {
                // #560: `role:"tool"` → Converse `toolResult` block. The
                // correlation id rides `tool_call_id`, the result rides
                // `content`. A result that names no call still goes
                // upstream under a generated id, and Bedrock decides what
                // to make of it rather than the turn vanishing here.
                let id = msg
                    .tool_call_id
                    .clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
                // Converse documents `status` for Claude and Nova only.
                let failed = (claude || cache == CachePoints::Nova)
                    && req.failed_tool_results.binary_search(&index).is_ok();
                let (result, images) = tool_result_block(msg, index, id, failed, claude, fetched)?;
                pending_tool_results.push(result);
                // The result's breakpoint covers its images too.
                let point = cache
                    .point(tool_message_cache_control(msg))
                    .map(ContentBlock::CachePoint);
                if images.is_empty() {
                    pending_tool_results.extend(point);
                } else {
                    pending_tool_images.extend(images);
                    pending_tool_images.extend(point);
                }
            }
        }
    }
    // Flush any trailing tool results (a conversation ending on a result).
    if !pending_tool_results.is_empty() {
        pending_tool_results.append(&mut pending_tool_images);
        messages.push(build_message(ConversationRole::User, pending_tool_results)?);
    }
    if cache == CachePoints::Nova {
        for message in &mut messages {
            let kept = without_rejected_nova_points(message.content());
            if kept.len() < message.content().len() {
                *message = build_message(message.role().clone(), kept)?;
            }
        }
    }
    if guarded {
        guard_trailing_user_text(&mut messages, &tool_outputs)?;
    }
    // Converse requires the roles to alternate, so consecutive turns of
    // one role — tool results followed by a user message, two user or two
    // assistant messages in a row — are merged into one turn.
    let mut messages = merge_consecutive_roles(messages);
    // `auto_prompt_caching` is a Claude setting; Nova honours only the
    // caller's own markers.
    if let Some(ttl) = auto_cache_ttl
        .filter(|_| cache == CachePoints::Claude && !carries_cache_points(&systems, &messages, req))
    {
        inject_cache_points(&mut systems, &mut messages, cache, ttl)?;
    }
    Ok((systems, messages))
}

fn converse_instruction_parts(
    message: &ChatMessage,
    cache: CachePoints,
) -> impl Iterator<Item = (&str, Option<CachePointBlock>)> {
    instructions::text_parts(message)
        .filter(|(text, _)| !text.trim().is_empty())
        .map(move |(text, part)| (text, cache.point(part.and_then(|p| p.get("cache_control")))))
}

/// Which Converse prompt-cache checkpoints a publisher's models take
/// (<https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html>):
/// Claude takes them in `system`, `messages` and `tools`, with a `ttl`;
/// Amazon Nova in `system` and `messages`, without one, and only where
/// [`without_rejected_nova_points`] leaves them. Every other
/// publisher gets none, so a caller's `cache_control` marker is not
/// forwarded to it — OpenAI models on Bedrock, for one, have no explicit
/// caching on Converse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CachePoints {
    Off,
    Nova,
    Claude,
}

impl CachePoints {
    fn for_publisher(publisher: Option<BedrockPublisher>) -> Self {
        // Only Claude and Nova accept a `cachePoint`; other publishers'
        // models reject one with a 403.
        match publisher {
            Some(BedrockPublisher::Anthropic) => Self::Claude,
            Some(BedrockPublisher::AmazonNova) => Self::Nova,
            _ => Self::Off,
        }
    }

    /// The checkpoint a `cache_control` marker becomes, carrying the
    /// marker's `ttl` (`5m` or `1h`) as written, for Claude only: Nova takes
    /// the five-minute default alone and rejects the field.
    fn point(self, marker: Option<&serde_json::Value>) -> Option<CachePointBlock> {
        let marker = marker.filter(|m| !m.is_null())?;
        let ttl = marker.get("ttl").and_then(|t| t.as_str());
        self.point_at(ttl)
    }

    fn point_at(self, ttl: Option<&str>) -> Option<CachePointBlock> {
        let mut builder = match self {
            Self::Off => return None,
            Self::Nova | Self::Claude => CachePointBlock::builder().r#type(CachePointType::Default),
        };
        if self == Self::Claude {
            match ttl {
                Some("5m") => builder = builder.ttl(CacheTtl::FiveMinutes),
                Some("1h") => builder = builder.ttl(CacheTtl::OneHour),
                _ => {}
            }
        }
        builder.build().ok()
    }

    fn tool_point(self, marker: Option<&serde_json::Value>) -> Option<CachePointBlock> {
        if self == Self::Claude {
            self.point(marker)
        } else {
            None
        }
    }
}

/// `blocks` without the checkpoints Amazon Nova rejects. It takes one only
/// after text or a plain-text or spreadsheet document; after an image, a
/// PDF or Word document, a `toolUse` or a `toolResult` it refuses the whole
/// request.
fn without_rejected_nova_points(blocks: &[ContentBlock]) -> Vec<ContentBlock> {
    let mut kept: Vec<ContentBlock> = Vec::with_capacity(blocks.len());
    for block in blocks {
        let accepted = match kept.last() {
            Some(ContentBlock::Text(t)) => !t.trim().is_empty(),
            Some(ContentBlock::Document(d)) => matches!(
                d.format(),
                DocumentFormat::Txt
                    | DocumentFormat::Csv
                    | DocumentFormat::Xlsx
                    | DocumentFormat::Md
            ),
            _ => false,
        };
        if accepted || !matches!(block, ContentBlock::CachePoint(_)) {
            kept.push(block.clone());
        }
    }
    kept
}

/// A message-level `cache_control` marker as a checkpoint after the turn's
/// last block — unless that block is already one, or is blank text.
fn mark_end_of_turn(blocks: &mut Vec<ContentBlock>, cache: CachePoints, msg: &ChatMessage) {
    let Some(point) = cache.point(message_cache_control(msg)) else {
        return;
    };
    let ends_on_content = match blocks.last() {
        None | Some(ContentBlock::CachePoint(_)) => false,
        Some(ContentBlock::Text(t)) => !t.trim().is_empty(),
        Some(_) => true,
    };
    if ends_on_content {
        blocks.push(ContentBlock::CachePoint(point));
    }
}

/// A message's content parts when checkpoints apply and one of its text
/// parts carries a marker: the text is then sent part by part, so each
/// checkpoint follows exactly the text it marks. `None` keeps the
/// message's text as the one block it has always been.
fn marked_text_parts(msg: &ChatMessage, cache: CachePoints) -> Option<&[serde_json::Value]> {
    let parts = msg.content_blocks.as_deref()?;
    (cache != CachePoints::Off
        && parts.iter().any(|p| {
            part_text(p).is_some() && p.get("cache_control").is_some_and(|m| !m.is_null())
        }))
    .then_some(parts)
}

/// The text of a non-empty `text` part. Converse rejects a blank text block.
fn part_text(part: &serde_json::Value) -> Option<&str> {
    (part.get("type").and_then(|t| t.as_str()) == Some("text"))
        .then(|| part.get("text").and_then(|t| t.as_str()))
        .flatten()
        .filter(|t| !t.trim().is_empty())
}

/// Whether the caller's own markers put a checkpoint in the request — at
/// the top level, in the system prompt, a message, or (marked tool definitions always become
/// one for Claude) the tools. The gateway's `auto_prompt_caching` stands down
/// for such a request, as it does on every Claude rail; a marker that placed
/// no checkpoint does not count, matching the rails that look at the body
/// they send.
fn carries_cache_points(
    systems: &[SystemContentBlock],
    messages: &[BedrockMessage],
    req: &ChatFormat,
) -> bool {
    let marked = |v: &serde_json::Value| {
        v.get("cache_control")
            .is_some_and(|marker| !marker.is_null())
    };
    req.extra
        .get("cache_control")
        .is_some_and(|marker| !marker.is_null())
        || systems
            .iter()
            .any(|b| matches!(b, SystemContentBlock::CachePoint(_)))
        || messages.iter().any(|m| {
            m.content()
                .iter()
                .any(|b| matches!(b, ContentBlock::CachePoint(_)))
        })
        || req
            .extra
            .get("tools")
            .and_then(|v| v.as_array())
            .is_some_and(|tools| {
                tools
                    .iter()
                    .any(|t| marked(t) || t.get("function").is_some_and(marked))
            })
}

/// `auto_prompt_caching` on Converse for Claude: the two breakpoints the Anthropic
/// rails inject — after the system prompt and after the final message's
/// last block — as checkpoints, never after a blank text block.
fn inject_cache_points(
    systems: &mut Vec<SystemContentBlock>,
    messages: &mut [BedrockMessage],
    cache: CachePoints,
    ttl: &str,
) -> Result<(), BridgeError> {
    // The marker the Anthropic rails inject: bare for the 5-minute default,
    // an explicit `ttl` for `1h`.
    let Some(point) = cache.point_at((ttl == "1h").then_some(ttl)) else {
        return Ok(());
    };
    aisix_gateway::headroom::note_auto_cache_markers();
    if matches!(systems.last(), Some(SystemContentBlock::Text(t)) if !t.trim().is_empty()) {
        systems.push(SystemContentBlock::CachePoint(point.clone()));
    }
    if let Some(last) = messages.last_mut() {
        let blank =
            matches!(last.content().last(), Some(ContentBlock::Text(t)) if t.trim().is_empty());
        if !blank && !last.content().is_empty() {
            let mut content = last.content().to_vec();
            content.push(ContentBlock::CachePoint(point));
            *last = build_message(last.role().clone(), content)?;
        }
    }
    Ok(())
}

/// A user turn's content parts as Converse blocks, in the caller's order.
/// Converse takes media only as bytes in the request, so a URL part gets
/// the bytes the gateway downloaded for it, or is refused when there are
/// none. A Claude model on this rail takes what it takes through
/// InvokeModel — images and PDFs — so the two rails refuse the same parts.
///
/// Converse rejects a user message that carries a document but no text,
/// so such a message gets a one-character text block after its media.
fn user_content_blocks(
    msg: &ChatMessage,
    index: usize,
    claude: bool,
    cache: CachePoints,
    fetched: &FetchedMedia,
) -> Result<Vec<ContentBlock>, BridgeError> {
    let Some(parts) = msg.content_blocks.as_deref() else {
        return Ok(vec![ContentBlock::Text(msg.content_str().to_string())]);
    };
    let family = if claude { "Claude" } else { "Amazon Bedrock" };
    let mut blocks = translate_user_parts_with(
        parts,
        index,
        family,
        ContentBlock::Text,
        |media, part_index| {
            converse_media_block(
                media,
                claude,
                fetched,
                &format!("document-{index}-{part_index}"),
            )
        },
        |part| {
            cache
                .point(part.get("cache_control"))
                .map(ContentBlock::CachePoint)
        },
    )
    .map_err(BridgeError::InvalidRequest)?;
    drop_blank_text(&mut blocks);
    let has_document = blocks
        .iter()
        .any(|b| matches!(b, ContentBlock::Document(_)));
    let has_text = blocks.iter().any(|b| matches!(b, ContentBlock::Text(_)));
    if has_document && !has_text {
        blocks.push(ContentBlock::Text(".".to_string()));
    }
    Ok(blocks)
}

/// Drop the blank text of a message that also holds something else, with
/// the checkpoint that marked it: Converse rejects a blank text block. A
/// message that is blank text alone keeps it, for the upstream to answer.
fn drop_blank_text(blocks: &mut Vec<ContentBlock>) {
    fn blank(block: &ContentBlock) -> bool {
        matches!(block, ContentBlock::Text(t) if t.trim().is_empty())
    }
    let says_something = |b: &ContentBlock| !blank(b) && !matches!(b, ContentBlock::CachePoint(_));
    if !blocks.iter().any(blank) || !blocks.iter().any(says_something) {
        return;
    }
    let mut dropped = false;
    blocks.retain(|block| {
        dropped = blank(block) || (dropped && matches!(block, ContentBlock::CachePoint(_)));
        !dropped
    });
}

/// Line-wrapped or unpadded base64 is common in callers' payloads; the
/// upstreams that take base64 text accept it, so the bytes decoded for
/// Converse must too.
const LENIENT_BASE64: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::GeneralPurposeConfig::new()
        .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
);

/// One media part — inline, or a URL the gateway downloaded — as a
/// Converse `image` / `document` / `audio` / `video` block, chosen by its
/// media type. A Claude model takes only what it takes through
/// InvokeModel: images and PDFs.
fn converse_media_block(
    media: &Media<'_>,
    claude: bool,
    fetched: &FetchedMedia,
    document_name: &str,
) -> Result<ContentBlock, String> {
    enum Payload<'a> {
        Base64(&'a str),
        Bytes(Vec<u8>),
    }
    let (mime_type, payload) = match &media.source {
        MediaSource::Inline { mime_type, data } => (mime_type.clone(), Payload::Base64(data)),
        MediaSource::Uri { uri, .. } => match fetched.take(uri) {
            Some(download) => (
                download.mime_type,
                Payload::Bytes(download.data.into_bytes()),
            ),
            None => {
                let upstream = if claude {
                    "Claude on Amazon Bedrock"
                } else {
                    "Amazon Bedrock"
                };
                return Err(format!(
                    "{upstream} does not read media from a URL, and the gateway did not \
                     download {}; send the content inline as a base64 data: URL",
                    display_uri(uri)
                ));
            }
        },
    };
    let mime_type = mime_type.as_str();
    if claude {
        claude_media_kind(mime_type)?;
    }
    let unsupported = || format!("Amazon Bedrock does not accept media of type {mime_type:?}");
    let bytes = move || match payload {
        Payload::Bytes(bytes) => Ok(Blob::new(bytes)),
        Payload::Base64(data) => {
            let compact: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
            LENIENT_BASE64
                .decode(compact)
                .map(Blob::new)
                .map_err(|_| "the media data is not valid base64".to_string())
        }
    };
    let built = |e: aws_smithy_types::error::operation::BuildError| {
        format!("bedrock converse: build media block: {e}")
    };
    let subtype = mime_type.split_once('/').map_or("", |(_, sub)| sub);
    if mime_type.starts_with("image/") {
        let format = match subtype {
            "png" => ImageFormat::Png,
            "jpeg" | "jpg" => ImageFormat::Jpeg,
            "gif" => ImageFormat::Gif,
            "webp" => ImageFormat::Webp,
            _ => return Err(unsupported()),
        };
        let block = ImageBlock::builder()
            .format(format)
            .source(ImageSource::Bytes(bytes()?))
            .build()
            .map_err(built)?;
        return Ok(ContentBlock::Image(block));
    }
    if mime_type.starts_with("audio/") {
        let format = match subtype {
            "wav" | "x-wav" => AudioFormat::Wav,
            "mp3" | "mpeg" => AudioFormat::Mp3,
            "aac" => AudioFormat::Aac,
            "flac" => AudioFormat::Flac,
            "ogg" => AudioFormat::Ogg,
            "opus" => AudioFormat::Opus,
            "webm" => AudioFormat::Webm,
            "m4a" | "mp4" => AudioFormat::M4A,
            "pcm" => AudioFormat::Pcm,
            _ => return Err(unsupported()),
        };
        let block = AudioBlock::builder()
            .format(format)
            .source(AudioSource::Bytes(bytes()?))
            .build()
            .map_err(built)?;
        return Ok(ContentBlock::Audio(block));
    }
    if mime_type.starts_with("video/") {
        let format = match subtype {
            "mp4" => VideoFormat::Mp4,
            "mov" | "quicktime" => VideoFormat::Mov,
            "webm" => VideoFormat::Webm,
            "x-matroska" => VideoFormat::Mkv,
            "mpeg" => VideoFormat::Mpeg,
            "x-flv" => VideoFormat::Flv,
            "wmv" | "x-ms-wmv" => VideoFormat::Wmv,
            "3gpp" => VideoFormat::ThreeGp,
            _ => return Err(unsupported()),
        };
        let block = VideoBlock::builder()
            .format(format)
            .source(VideoSource::Bytes(bytes()?))
            .build()
            .map_err(built)?;
        return Ok(ContentBlock::Video(block));
    }
    let format = match mime_type {
        "application/pdf" => DocumentFormat::Pdf,
        "text/plain" => DocumentFormat::Txt,
        "text/csv" => DocumentFormat::Csv,
        "text/html" => DocumentFormat::Html,
        "text/markdown" => DocumentFormat::Md,
        "application/msword" => DocumentFormat::Doc,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => {
            DocumentFormat::Docx
        }
        "application/vnd.ms-excel" => DocumentFormat::Xls,
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => DocumentFormat::Xlsx,
        _ => return Err(unsupported()),
    };
    let block = DocumentBlock::builder()
        .name(document_name)
        .format(format)
        .source(DocumentSource::Bytes(bytes()?))
        .build()
        .map_err(built)?;
    Ok(ContentBlock::Document(block))
}

/// The text a tool result keeps when its only content was images moved
/// beside it.
const TOOL_RESULT_IMAGE_PLACEHOLDER: &str =
    "[Tool returned an image - see the images after the tool results]";

/// One `role:"tool"` message as a Converse `toolResult` block — its text,
/// documents and video — and its images, which go beside the result in the
/// same user message for every model: several publishers' models reject an
/// image inside `toolResult.content`, and every model takes one beside it.
fn tool_result_block(
    msg: &ChatMessage,
    index: usize,
    id: String,
    failed: bool,
    claude: bool,
    fetched: &FetchedMedia,
) -> Result<(ContentBlock, Vec<ContentBlock>), BridgeError> {
    let parts: Vec<ContentBlock> = match msg.content_blocks.as_deref() {
        None => vec![ContentBlock::Text(msg.content_str().to_string())],
        Some(blocks) => {
            let family = if claude { "Claude" } else { "Amazon Bedrock" };
            translate_user_parts_with(
                blocks,
                index,
                family,
                ContentBlock::Text,
                |media, part_index| {
                    converse_media_block(
                        media,
                        claude,
                        fetched,
                        &format!("document-{index}-{part_index}"),
                    )
                },
                |_| None,
            )
            .map_err(BridgeError::InvalidRequest)?
        }
    };
    let mut content: Vec<ToolResultContentBlock> = Vec::new();
    let mut siblings: Vec<ContentBlock> = Vec::new();
    for part in parts {
        match part {
            ContentBlock::Text(t) => content.push(ToolResultContentBlock::Text(t)),
            ContentBlock::Image(img) => siblings.push(ContentBlock::Image(img)),
            ContentBlock::Document(doc) => content.push(ToolResultContentBlock::Document(doc)),
            ContentBlock::Video(video) => content.push(ToolResultContentBlock::Video(video)),
            _ => {
                return Err(BridgeError::InvalidRequest(format!(
                    "messages[{index}]: a tool result on Amazon Bedrock can carry text, \
                     images, documents and video only; send the media in a user message instead"
                )))
            }
        }
    }
    if content.is_empty() {
        content.push(ToolResultContentBlock::Text(if siblings.is_empty() {
            String::new()
        } else {
            TOOL_RESULT_IMAGE_PLACEHOLDER.to_string()
        }));
    }
    let block = ToolResultBlock::builder()
        .tool_use_id(id)
        .set_content(Some(content))
        .set_status(failed.then_some(ToolResultStatus::Error))
        .build()
        .map_err(|e| BridgeError::Config(format!("bedrock converse: build tool_result: {e}")))?;
    Ok((ContentBlock::ToolResult(block), siblings))
}

/// Merge adjacent Converse messages of the same role, keeping their blocks
/// in order. A blank turn merged with another adds nothing to it.
fn merge_consecutive_roles(messages: Vec<BedrockMessage>) -> Vec<BedrockMessage> {
    let mut out: Vec<BedrockMessage> = Vec::with_capacity(messages.len());
    let mut merged: Vec<usize> = Vec::new();
    for message in messages {
        match out.last_mut() {
            Some(last) if last.role == message.role => {
                last.content.extend(message.content);
                merged.push(out.len() - 1);
            }
            _ => out.push(message),
        }
    }
    merged.dedup();
    for i in merged {
        drop_blank_text(&mut out[i].content);
    }
    out
}

/// With a guardrail configured, the trailing user turn's text is sent as
/// `guardContent`, so the guardrail evaluates the newest input rather than
/// the whole history. Tool output is not that input, in a `toolResult` or
/// in the messages `tool_outputs` points at.
fn guard_trailing_user_text(
    messages: &mut [BedrockMessage],
    tool_outputs: &[usize],
) -> Result<(), BridgeError> {
    use aws_sdk_bedrockruntime::types::{
        GuardrailConverseContentBlock, GuardrailConverseTextBlock,
    };
    let start = messages
        .iter()
        .rposition(|m| m.role() != &ConversationRole::User)
        .map_or(0, |i| i + 1);
    let turn = &mut messages[start..];
    if turn
        .iter()
        .flat_map(|m| m.content())
        .any(|b| matches!(b, ContentBlock::GuardContent(_)))
    {
        return Ok(());
    }
    for (i, message) in turn.iter_mut().enumerate() {
        if tool_outputs.binary_search(&(start + i)).is_ok() {
            continue;
        }
        let mut content = Vec::with_capacity(message.content().len());
        for block in message.content() {
            match block {
                ContentBlock::Text(t) if !t.trim().is_empty() => content.push(
                    ContentBlock::GuardContent(GuardrailConverseContentBlock::Text(
                        GuardrailConverseTextBlock::builder()
                            .text(t.clone())
                            .build()
                            .map_err(|e| {
                                BridgeError::Config(format!(
                                    "bedrock converse: build guardContent: {e}"
                                ))
                            })?,
                    )),
                ),
                other => content.push(other.clone()),
            }
        }
        *message = build_message(ConversationRole::User, content)?;
    }
    Ok(())
}

/// Build a Converse [`BedrockMessage`] from a role and its content blocks.
fn build_message(
    role: ConversationRole,
    blocks: Vec<ContentBlock>,
) -> Result<BedrockMessage, BridgeError> {
    let mut builder = BedrockMessage::builder().role(role);
    for block in blocks {
        builder = builder.content(block);
    }
    builder
        .build()
        .map_err(|e| BridgeError::Config(format!("bedrock converse: build message: {e}")))
}

/// The reasoning a turn carries that the target takes back: a Claude model
/// Claude's signed thinking, any other model the signed reasoning its own
/// provider key returned (the restore already dropped another key's).
fn replayed_reasoning(
    msg: &ChatMessage,
    claude: bool,
) -> impl Iterator<Item = aisix_gateway::reasoning_state::ClaudeBlock<'_>> {
    msg.reasoning_blocks
        .iter()
        .filter(move |item| (item.origin.publisher == Publisher::Claude) == claude)
        .filter_map(ReasoningItem::signed_block)
}

/// Translate an assistant [`ChatMessage`] into Converse content blocks:
/// the assistant text (when it has any, see [`ChatMessage::answer_text`])
/// followed by a `toolUse` block per OpenAI `tool_calls` entry (#560,
/// multi-turn history).
fn assistant_content_blocks(
    msg: &ChatMessage,
    cache: CachePoints,
    claude: bool,
) -> Result<Vec<ContentBlock>, BridgeError> {
    let tool_calls = msg
        .extra
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .filter(|calls| !calls.is_empty());
    // It leads the turn, as it was produced.
    let mut blocks: Vec<ContentBlock> = replayed_reasoning(msg, claude)
        .map(converse_reasoning_block)
        .collect::<Result<_, _>>()?;
    let before_text = blocks.len();
    for part in marked_text_parts(msg, cache).into_iter().flatten() {
        if let Some(text) = part_text(part) {
            blocks.push(ContentBlock::Text(text.to_string()));
        }
        if let Some(point) = cache.point(part.get("cache_control")) {
            if matches!(blocks.last(), Some(ContentBlock::Text(_))) {
                blocks.push(ContentBlock::CachePoint(point));
            }
        }
    }
    if blocks.len() == before_text {
        blocks.extend(
            msg.answer_text()
                .map(|text| ContentBlock::Text(text.into_owned())),
        );
    }
    let Some(tool_calls) = tool_calls else {
        return Ok(blocks);
    };
    for call in tool_calls {
        let function = call.get("function");
        let id = call.get("id").and_then(|v| v.as_str()).unwrap_or_default();
        let name = function
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        // OpenAI `arguments` is a JSON-ENCODED STRING; parse it back to a
        // value for the Document. Converse takes only an object there:
        // anything else, a blank or invalid string included, is `{}`.
        let arguments = function
            .and_then(|f| f.get("arguments"))
            .and_then(|v| v.as_str())
            .unwrap_or("{}");
        let parsed = serde_json::from_str(arguments.trim())
            .ok()
            .filter(serde_json::Value::is_object)
            .unwrap_or_else(|| serde_json::json!({}));
        blocks.push(ContentBlock::ToolUse(
            ToolUseBlock::builder()
                .tool_use_id(id)
                .name(name)
                .input(json_to_document(&parsed))
                .build()
                .map_err(|e| {
                    BridgeError::Config(format!("bedrock converse: build tool_use: {e}"))
                })?,
        ));
        if let Some(point) = cache.point(call.get("cache_control")) {
            blocks.push(ContentBlock::CachePoint(point));
        }
    }
    Ok(blocks)
}

/// Translate a Converse response into the gateway [`ChatResponse`].
/// Text content blocks are concatenated; `toolUse` blocks become OpenAI
/// `tool_calls` (#560); image / document blocks (rare in chat scenarios)
/// are skipped.
fn converse_output_into_chat_response(
    resp: aws_sdk_bedrockruntime::operation::converse::ConverseOutput,
    upstream_id: &str,
    origin: ReasoningOrigin,
) -> ChatResponse {
    let (message, finish) = match resp.output() {
        Some(aws_sdk_bedrockruntime::types::ConverseOutput::Message(msg)) => {
            let mut text = String::new();
            let mut tool_calls: Vec<serde_json::Value> = Vec::new();
            let mut reasoning: Vec<&str> = Vec::new();
            let mut reasoning_blocks = Vec::new();
            for block in msg.content() {
                match block {
                    ContentBlock::Text(t) => text.push_str(t),
                    // #560: translate Converse `toolUse` → OpenAI `tool_calls`.
                    ContentBlock::ToolUse(tu) => tool_calls.push(tool_use_to_openai(tu)),
                    // Same shape as the Claude `/invoke` path: the text,
                    // blocks joined by a newline, is the reasoning; text,
                    // signature and redacted ciphertext are kept as the
                    // turn's reasoning state.
                    ContentBlock::ReasoningContent(ReasoningContentBlock::ReasoningText(r)) => {
                        if !r.text().is_empty() {
                            reasoning.push(r.text());
                        }
                        reasoning_blocks.push(ReasoningItem::thinking(
                            origin.clone(),
                            r.text().to_owned(),
                            r.signature().map(str::to_owned),
                        ));
                    }
                    ContentBlock::ReasoningContent(ReasoningContentBlock::RedactedContent(
                        blob,
                    )) => reasoning_blocks.extend(
                        redacted_data(blob)
                            .map(|data| ReasoningItem::redacted(origin.clone(), data)),
                    ),
                    _ => {}
                }
            }
            let mut message = build_assistant_message(text, tool_calls);
            message.reasoning_blocks = reasoning_blocks;
            if !reasoning.is_empty() {
                message.extra.insert(
                    "reasoning_content".to_string(),
                    serde_json::Value::String(reasoning.join("\n")),
                );
            }
            (message, map_stop_reason(resp.stop_reason()))
        }
        _ => (ChatMessage::assistant(String::new()), FinishReason::Stop),
    };
    // Converse reports prompt-cache tokens as counters SEPARATE from
    // `inputTokens`, the Anthropic accounting shape — so they map onto
    // the Anthropic-shape `UsageStats` fields, not `cached_prompt_tokens`
    // (AISIX-Cloud#1404). Absent for models and regions with no prompt
    // caching, which reads as 0 and emits no series.
    let usage = resp
        .usage()
        .map(|u| UsageStats {
            reported: aisix_gateway::ReportedCounts::BOTH,
            prompt_tokens: u.input_tokens().max(0) as u32,
            completion_tokens: u.output_tokens().max(0) as u32,
            total_tokens: u.total_tokens().max(0) as u32,
            upstream_total_tokens: u.total_tokens().max(0) as u32,
            cache_read_tokens: u.cache_read_input_tokens().unwrap_or(0).max(0) as u32,
            openai_details: cache_read_details(u.cache_read_input_tokens()),
            cache_creation_tokens: u.cache_write_input_tokens().unwrap_or(0).max(0) as u32,
            cache_creation_ttl: converse_cache_creation_ttl(
                u.cache_details(),
                u.cache_write_input_tokens(),
            ),
            ..Default::default()
        })
        .unwrap_or_default();
    ChatResponse {
        provider_fields: Default::default(),
        logprobs: None,
        more_choices: Vec::new(),
        id: String::new(),
        model: upstream_id.to_string(),
        message,
        finish_reason: finish,
        usage,
        service_tier: converse_service_tier(resp.service_tier()),
    }
}

/// Marks a reported cache hit count, `0` included.
fn cache_read_details(cache_read: Option<i32>) -> aisix_gateway::OpenAiUsageDetails {
    aisix_gateway::OpenAiUsageDetails {
        cached_tokens_reported: cache_read.is_some(),
        ..Default::default()
    }
}

/// Converse `usage.cacheDetails`, the cache writes by lifetime.
fn converse_cache_creation_ttl(
    details: &[aws_sdk_bedrockruntime::types::CacheDetail],
    cache_write_input_tokens: Option<i32>,
) -> aisix_gateway::CacheCreationTtl {
    aisix_gateway::CacheCreationTtl::from_converse_details(
        details.iter().map(|d| (d.ttl().as_str(), d.input_tokens())),
        cache_write_input_tokens.unwrap_or(0).max(0) as u32,
    )
}

/// Converse `serviceTier.type`, verbatim (an SDK-unknown value keeps its
/// raw string).
fn converse_service_tier(
    tier: Option<&aws_sdk_bedrockruntime::types::ServiceTier>,
) -> Option<ServiceTier> {
    ServiceTier::native(tier.map(|t| t.r#type().as_str().to_owned()))
}

/// Translate a Converse `toolUse` content block into an OpenAI
/// `tool_calls[]` entry (#560). `arguments` MUST be a JSON-**encoded
/// string** per the OpenAI Chat Completions spec — SDK consumers do
/// `JSON.parse(toolCall.function.arguments)`, so passing the parsed
/// object would break every OpenAI-SDK caller.
/// <https://platform.openai.com/docs/api-reference/chat/object>
fn tool_use_to_openai(tu: &ToolUseBlock) -> serde_json::Value {
    let arguments =
        serde_json::to_string(&document_to_json(tu.input())).unwrap_or_else(|_| "{}".to_string());
    serde_json::json!({
        "id": tu.tool_use_id(),
        "type": "function",
        "function": { "name": tu.name(), "arguments": arguments },
    })
}

/// Build the assistant [`ChatMessage`] for a Converse response, folding
/// any translated `tool_calls` into the `extra["tool_calls"]` slot the
/// rest of the gateway already reads (output guardrails, response
/// rendering). When tool calls are present with no prose, `content` is
/// surfaced as `null` (`None`) to mirror OpenAI's
/// assistant-with-tool_calls shape (#395 / #514).
fn build_assistant_message(text: String, tool_calls: Vec<serde_json::Value>) -> ChatMessage {
    let mut message = ChatMessage::assistant(text);
    if tool_calls.is_empty() {
        return message;
    }
    if message.content.as_deref() == Some("") {
        message.content = None;
    }
    message.extra.insert(
        "tool_calls".to_string(),
        serde_json::Value::Array(tool_calls),
    );
    message
}

/// Map AWS Converse `StopReason` to the gateway's [`FinishReason`]
/// taxonomy; `model_context_window_exceeded` is the context-window form of
/// running out of tokens. Reference:
/// <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html#API_runtime_Converse_ResponseSyntax>
fn map_stop_reason(stop: &SdkStopReason) -> FinishReason {
    match stop {
        SdkStopReason::EndTurn => FinishReason::Stop,
        SdkStopReason::MaxTokens | SdkStopReason::ModelContextWindowExceeded => {
            FinishReason::Length
        }
        SdkStopReason::ContentFiltered | SdkStopReason::GuardrailIntervened => {
            FinishReason::ContentFilter
        }
        SdkStopReason::ToolUse => FinishReason::ToolCalls,
        SdkStopReason::StopSequence => FinishReason::Stop,
        _ => FinishReason::Stop,
    }
}

/// Who the reasoning state a Bedrock model returns comes from: Claude for
/// an Anthropic model (an inference profile or ARN included), anyone else
/// otherwise.
fn reasoning_origin(publisher: Option<BedrockPublisher>, ctx: &BridgeContext) -> ReasoningOrigin {
    let publisher = if publisher == Some(BedrockPublisher::Anthropic) {
        Publisher::Claude
    } else {
        Publisher::Other
    };
    ReasoningOrigin::new(publisher, &ctx.provider_key_id)
}

/// Converse carries Claude's `redacted_thinking.data` string as the bytes
/// of `redactedContent`. Bytes that are not that string could not be
/// written back as they came, so they are not kept.
fn redacted_data(blob: &Blob) -> Option<String> {
    std::str::from_utf8(blob.as_ref()).ok().map(str::to_owned)
}

/// The Converse reasoning block for a Claude thinking item.
fn converse_reasoning_block(
    block: aisix_gateway::reasoning_state::ClaudeBlock<'_>,
) -> Result<ContentBlock, BridgeError> {
    use aisix_gateway::reasoning_state::ClaudeBlock;
    Ok(ContentBlock::ReasoningContent(match block {
        ClaudeBlock::Thinking { text, signature } => ReasoningContentBlock::ReasoningText(
            ReasoningTextBlock::builder()
                .text(text)
                .signature(signature)
                .build()
                .map_err(|e| {
                    BridgeError::Config(format!("bedrock converse: build reasoning: {e}"))
                })?,
        ),
        ClaudeBlock::Redacted { data } => {
            ReasoningContentBlock::RedactedContent(Blob::new(data.as_bytes()))
        }
    }))
}

/// Per-stream state for [`emit_converse_chunk`].
#[derive(Default)]
struct ConverseStreamState {
    emitted_role: bool,
    /// Each tool-use block's Converse `contentBlockIndex` in arrival order;
    /// a block's position here is its dense 0-based OpenAI
    /// `tool_calls[].index`, so a leading text block at index 0 doesn't
    /// shift the first tool call (#560).
    tool_blocks: Vec<i32>,
    /// The `contentBlockIndex` of the last reasoning block that streamed
    /// text, so a second block starts on a new line — the non-streaming
    /// Claude path joins thinking blocks with `\n`.
    reasoning_block: Option<i32>,
    /// Who the stream's reasoning state comes from; `None` reads as a
    /// publisher other than Claude with no provider key.
    origin: Option<ReasoningOrigin>,
    /// The `contentBlockIndex` of each reasoning item in arrival order; a
    /// position here is the item's [`ReasoningDelta::index`].
    reasoning_items: Vec<i32>,
    /// The `tool_blocks` that have received arguments.
    tools_with_arguments: Vec<i32>,
}

impl ConverseStreamState {
    fn reasoning_delta(&mut self, block_index: i32, block: ReasoningBlock) -> Vec<ReasoningDelta> {
        let index = match self.reasoning_items.iter().position(|&i| i == block_index) {
            Some(index) => index,
            None => {
                self.reasoning_items.push(block_index);
                self.reasoning_items.len() - 1
            }
        };
        vec![ReasoningDelta {
            index: index as u32,
            item: ReasoningItem {
                origin: self
                    .origin
                    .clone()
                    .unwrap_or_else(|| ReasoningOrigin::new(Publisher::Other, "")),
                block,
            },
        }]
    }

    fn reasoning_chunk(
        &mut self,
        upstream_id: &str,
        block_index: i32,
        block: ReasoningBlock,
    ) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: String::new(),
            model: upstream_id.to_string(),
            delta: ChatDelta {
                reasoning_blocks: self.reasoning_delta(block_index, block),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }
    }
}

/// Translate one Converse stream event into zero, one, or two
/// [`ChatChunk`]s.
///
/// - `MessageStart` → role chunk (role=assistant)
/// - `ContentBlockStart` (toolUse) → tool_call delta opening the call
///   with `id` + `function.name` (#560)
/// - `ContentBlockDelta` (text) → content chunk
/// - `ContentBlockDelta` (toolUse) → tool_call delta carrying an
///   `arguments` fragment (#560)
/// - `ContentBlockDelta` (reasoningContent text) → `reasoning_content`
///   chunk, in the shape the non-streaming Claude path (`/invoke`)
///   returns it: the signature and redacted ciphertext are dropped
/// - `MessageStop` → finish-reason chunk
/// - `Metadata` → usage chunk
/// - `ContentBlockStop` of a tool call that streamed no arguments → an
///   `arguments` fragment of `{}`
/// - Other variants (image deltas) → no chunk.
fn emit_converse_chunk(
    event: ConverseStreamOutput,
    upstream_id: &str,
    state: &mut ConverseStreamState,
) -> Vec<ChatChunk> {
    let mut out = Vec::new();
    match event {
        ConverseStreamOutput::MessageStart(_m) => {
            if !state.emitted_role {
                state.emitted_role = true;
                out.push(ChatChunk {
                    provider_fields: Default::default(),
                    choice_index: 0,
                    logprobs: None,
                    id: String::new(),
                    model: upstream_id.to_string(),
                    delta: ChatDelta {
                        role: Some(Role::Assistant),
                        ..Default::default()
                    },
                    finish_reason: None,
                    usage: None,
                    service_tier: None,
                    accounting_usage: None,
                });
            }
        }
        // #560: a tool-use block opens — emit the OpenAI tool_call delta
        // carrying `id` + `function.name`. Arguments stream in via the
        // subsequent ContentBlockDelta(toolUse) events.
        ConverseStreamOutput::ContentBlockStart(s) => {
            let block_index = s.content_block_index;
            if let Some(ContentBlockStart::ToolUse(tu)) = s.start {
                let oai_index = state.tool_blocks.len() as i32;
                state.tool_blocks.push(block_index);
                out.push(tool_call_chunk(
                    upstream_id,
                    oai_index,
                    Some(tu.tool_use_id()),
                    Some(tu.name()),
                    "",
                ));
            }
        }
        ConverseStreamOutput::ContentBlockDelta(d) => {
            let block_index = d.content_block_index;
            match d.delta {
                Some(ContentBlockDelta::Text(text)) => {
                    out.push(ChatChunk {
                        provider_fields: Default::default(),
                        choice_index: 0,
                        logprobs: None,
                        id: String::new(),
                        model: upstream_id.to_string(),
                        delta: ChatDelta {
                            content: Some(text),
                            ..Default::default()
                        },
                        finish_reason: None,
                        usage: None,
                        service_tier: None,
                        accounting_usage: None,
                    });
                }
                // #560: a tool-use `arguments` fragment. Correlate to the
                // call opened by ContentBlockStart via the block index.
                Some(ContentBlockDelta::ToolUse(tu)) => {
                    if let Some(pos) = state.tool_blocks.iter().position(|&i| i == block_index) {
                        if !tu.input().trim().is_empty() {
                            state.tools_with_arguments.push(block_index);
                        }
                        out.push(tool_call_chunk(
                            upstream_id,
                            pos as i32,
                            None,
                            None,
                            tu.input(),
                        ));
                    }
                }
                Some(ContentBlockDelta::ReasoningContent(ReasoningContentBlockDelta::Text(
                    text,
                ))) if !text.is_empty() => {
                    let new_block = state
                        .reasoning_block
                        .is_some_and(|last| last != block_index);
                    state.reasoning_block = Some(block_index);
                    let reasoning_blocks = state.reasoning_delta(
                        block_index,
                        ReasoningBlock::Thinking {
                            text: text.clone(),
                            signature: None,
                        },
                    );
                    out.push(ChatChunk {
                        provider_fields: Default::default(),
                        choice_index: 0,
                        logprobs: None,
                        id: String::new(),
                        model: upstream_id.to_string(),
                        delta: ChatDelta {
                            reasoning_content: Some(if new_block {
                                format!("\n{text}")
                            } else {
                                text
                            }),
                            reasoning_blocks,
                            ..Default::default()
                        },
                        finish_reason: None,
                        usage: None,
                        service_tier: None,
                        accounting_usage: None,
                    });
                }
                Some(ContentBlockDelta::ReasoningContent(
                    ReasoningContentBlockDelta::Signature(signature),
                )) if !signature.is_empty() => out.push(state.reasoning_chunk(
                    upstream_id,
                    block_index,
                    ReasoningBlock::Thinking {
                        text: String::new(),
                        signature: Some(signature),
                    },
                )),
                Some(ContentBlockDelta::ReasoningContent(
                    ReasoningContentBlockDelta::RedactedContent(blob),
                )) => out.extend(redacted_data(&blob).map(|data| {
                    state.reasoning_chunk(
                        upstream_id,
                        block_index,
                        ReasoningBlock::Redacted { data },
                    )
                })),
                _ => {}
            }
        }
        ConverseStreamOutput::MessageStop(m) => {
            out.push(ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: String::new(),
                model: upstream_id.to_string(),
                delta: ChatDelta::default(),
                finish_reason: Some(map_stop_reason(&m.stop_reason)),
                usage: None,
                service_tier: None,
                accounting_usage: None,
            });
        }
        ConverseStreamOutput::Metadata(m) => {
            // The tier rides the usage chunk; a metadata event without usage
            // yields no chunk, as before, so no empty frame trails the finish.
            let service_tier = converse_service_tier(m.service_tier());
            if let Some(u) = m.usage {
                out.push(ChatChunk {
                    provider_fields: Default::default(),
                    choice_index: 0,
                    logprobs: None,
                    id: String::new(),
                    model: upstream_id.to_string(),
                    delta: ChatDelta::default(),
                    finish_reason: None,
                    usage: Some(UsageStats {
                        reported: aisix_gateway::ReportedCounts::BOTH,
                        prompt_tokens: u.input_tokens.max(0) as u32,
                        completion_tokens: u.output_tokens.max(0) as u32,
                        total_tokens: u.total_tokens.max(0) as u32,
                        upstream_total_tokens: u.total_tokens.max(0) as u32,
                        // Same mapping as the non-streaming branch — the
                        // metadata event carries the identical shape.
                        cache_read_tokens: u.cache_read_input_tokens.unwrap_or(0).max(0) as u32,
                        openai_details: cache_read_details(u.cache_read_input_tokens),
                        cache_creation_tokens: u.cache_write_input_tokens.unwrap_or(0).max(0)
                            as u32,
                        cache_creation_ttl: converse_cache_creation_ttl(
                            u.cache_details(),
                            u.cache_write_input_tokens,
                        ),
                        ..Default::default()
                    }),
                    service_tier,
                    accounting_usage: None,
                });
            }
        }
        // A call without arguments streams none; `{}` is what the
        // non-streaming answer carries, and what a client can parse.
        ConverseStreamOutput::ContentBlockStop(s) => {
            let block_index = s.content_block_index;
            if let Some(pos) = state.tool_blocks.iter().position(|&i| i == block_index) {
                if !state.tools_with_arguments.contains(&block_index) {
                    out.push(tool_call_chunk(upstream_id, pos as i32, None, None, "{}"));
                }
            }
        }
        // The catch-all is non-exhaustive because the SDK enum is
        // non_exhaustive — future AWS event types fall here safely.
        _ => {}
    }
    out
}

/// Build a streaming OpenAI `tool_calls` delta chunk (#560). The opening
/// chunk for a call carries `id` + `function.name` (+ an empty
/// `arguments`); subsequent chunks carry only an `arguments` fragment.
/// `index` is the call's dense 0-based position in the `tool_calls`
/// array. Reference:
/// <https://platform.openai.com/docs/api-reference/chat/streaming>
fn tool_call_chunk(
    upstream_id: &str,
    index: i32,
    id: Option<&str>,
    name: Option<&str>,
    arguments: &str,
) -> ChatChunk {
    let mut function = serde_json::Map::new();
    if let Some(name) = name {
        function.insert(
            "name".to_string(),
            serde_json::Value::String(name.to_string()),
        );
    }
    function.insert(
        "arguments".to_string(),
        serde_json::Value::String(arguments.to_string()),
    );
    let mut call = serde_json::Map::new();
    call.insert("index".to_string(), serde_json::Value::from(index));
    if let Some(id) = id {
        call.insert("id".to_string(), serde_json::Value::String(id.to_string()));
        call.insert(
            "type".to_string(),
            serde_json::Value::String("function".to_string()),
        );
    }
    call.insert("function".to_string(), serde_json::Value::Object(function));
    ChatChunk {
        provider_fields: Default::default(),
        choice_index: 0,
        logprobs: None,
        id: String::new(),
        model: upstream_id.to_string(),
        delta: ChatDelta {
            tool_calls: Some(vec![serde_json::Value::Object(call)]),
            ..Default::default()
        },
        finish_reason: None,
        usage: None,
        service_tier: None,
        accounting_usage: None,
    }
}

/// Map a mid-stream `ConverseStream` receiver failure. The AWS event
/// stream carries modeled exceptions *inside* the committed 200
/// response — throttling, internal failures, and model stream errors
/// arrive as event-stream messages, not HTTP statuses — so surface
/// them as [`BridgeError::UpstreamInBand`] with the AWS exception code
/// and the upstream's own message (AISIX-Cloud#1222 scenario 3).
/// Non-service failures (transport, event-stream decode) keep the
/// Transport mapping.
fn map_converse_stream_event_error(
    e: SdkError<ConverseStreamOutputError, aws_smithy_types::event_stream::RawMessage>,
) -> BridgeError {
    let Some(svc) = e.as_service_error() else {
        return crate::errors::stream_transport_error("converse-stream", &e);
    };
    let status: Option<u16> = match svc {
        ConverseStreamOutputError::InternalServerException(_) => Some(500),
        // The exception relays the model backend's own status when it
        // has one; 502 otherwise (an unspecified upstream fault).
        ConverseStreamOutputError::ModelStreamErrorException(inner) => inner
            .original_status_code()
            .and_then(|c| u16::try_from(c).ok())
            .or(Some(502)),
        ConverseStreamOutputError::ThrottlingException(_) => Some(429),
        ConverseStreamOutputError::ValidationException(_) => Some(400),
        ConverseStreamOutputError::ServiceUnavailableException(_) => Some(503),
        _ => None,
    };
    crate::errors::in_band_error(
        status,
        svc.meta().code(),
        svc.meta().message().unwrap_or_default().to_string(),
    )
}

/// Pull the PK's `request.param_constraints` off the context — the single
/// source both Converse dispatch paths read, so they cannot drift in how the
/// clamp input is resolved (#463).
fn pk_param_constraints(ctx: &BridgeContext) -> Option<&ParamConstraints> {
    ctx.provider_key
        .request
        .as_ref()
        .and_then(|r| r.param_constraints.as_ref())
}

/// Build an `InferenceConfiguration` from the gateway's
/// [`ChatFormat`] knobs, or `None` if no knobs are set. Caller
/// only attaches when `Some` so we don't ship an empty
/// `inferenceConfig: {}` to Bedrock (some publishers tolerate it,
/// others 400).
///
/// `constraints` is the PK's `request.param_constraints` (#463). The
/// Converse path carries no JSON body, so the `/invoke` body clamp
/// (`apply_param_constraints`) never runs for it; we re-apply the
/// `temperature_{min,max}` guardrail here against Converse's typed
/// `inferenceConfig.temperature` so the clamp is uniform across every
/// publisher routed through the PK. Applied as two independent
/// comparisons (NOT `f32::clamp`, which panics when `min > max`) to
/// mirror `apply_param_constraints` and stay panic-safe on a
/// misconfigured `min > max`. `ParamConstraints` is temperature-only
/// today, so `max_tokens` / `top_p` are forwarded unclamped (no
/// constraint field exists for them).
/// `thinking_max_tokens` is the `max_tokens` a translated thinking budget
/// needs when the caller sent none; see [`write_thinking_budget`].
fn build_inference_config(
    req: &ChatFormat,
    upstream_id: &str,
    thinking_max_tokens: Option<u32>,
    constraints: Option<&ParamConstraints>,
) -> Result<Option<InferenceConfiguration>, BridgeError> {
    crate::converse_req::check_max_completion_tokens(req)?;
    let max_tokens = crate::converse_req::max_tokens(req).or(thinking_max_tokens);
    let stop_sequences = crate::converse_req::stop_sequences(req, upstream_id)?;
    if req.temperature.is_none()
        && max_tokens.is_none()
        && req.top_p.is_none()
        && stop_sequences.is_none()
    {
        return Ok(None);
    }
    let mut b = InferenceConfiguration::builder();
    if let Some(t) = clamped_temperature(req, constraints) {
        // The SDK's inference config is `f32`; the exact value is written
        // over it on the wire (`StableJsonBodyInterceptor`).
        b = b.temperature(t as f32);
    }
    if let Some(m) = max_tokens {
        // Bedrock's API uses i32; ChatFormat's u32 is always non-negative.
        let clamped = i32::try_from(m).unwrap_or(i32::MAX);
        b = b.max_tokens(clamped);
    }
    if let Some(p) = req.top_p {
        b = b.top_p(p as f32);
    }
    if let Some(stops) = stop_sequences {
        b = b.set_stop_sequences(Some(stops));
    }
    Ok(Some(b.build()))
}

/// The caller's `temperature`, held inside the provider key's
/// `temperature_{min,max}` (max first, as on the `/invoke` path).
fn clamped_temperature(req: &ChatFormat, constraints: Option<&ParamConstraints>) -> Option<f64> {
    let mut next = req.temperature?;
    if let Some(c) = constraints {
        if let Some(max) = c.temperature_max {
            if next > max {
                next = max;
            }
        }
        if let Some(min) = c.temperature_min {
            if next < min {
                next = min;
            }
        }
    }
    Some(next)
}

/// `additionalModelRequestFields` for a Converse request: the caller's own
/// model-specific fields (see
/// [`crate::converse_req::caller_additional_fields`]), then what the
/// gateway translates into it — Claude's thinking controls, another
/// publisher's `reasoning_effort` shape, `top_k`, and Claude's
/// disable-parallel-tool-use switch. The gateway's translation wins over a
/// caller field of the same name, except inside a caller's own
/// `output_config`, whose members it only fills in.
///
/// The second value is the `max_tokens` a translated Claude thinking budget
/// needs when the caller sent none.
fn build_converse_additional_model_request_fields(
    req: &ChatFormat,
    upstream_id: &str,
    tool_config: Option<&ToolConfiguration>,
    ctx: &BridgeContext,
) -> Result<(Option<aws_smithy_types::Document>, Option<u32>), BridgeError> {
    let mut fields = crate::converse_req::caller_additional_fields(req, upstream_id);
    let mut thinking_max_tokens = None;
    let claude = BedrockPublisher::from_model_id(upstream_id) == Some(BedrockPublisher::Anthropic);
    if claude {
        let mut extras = req.extra.clone();
        thinking_max_tokens = write_thinking_budget(req, &mut extras);
        translate_reasoning_effort_to_anthropic(&mut extras)?;
        for name in ["thinking", "output_config", "anthropic_beta"] {
            let Some(value) = extras.shift_remove(name) else {
                continue;
            };
            // A caller's native `output_config` is the more specific
            // statement: the translation only fills what it left out.
            match (fields.get_mut(name), value) {
                (
                    Some(serde_json::Value::Object(native)),
                    serde_json::Value::Object(translated),
                ) if name == "output_config" => {
                    for (key, value) in translated {
                        native.entry(key).or_insert(value);
                    }
                }
                (_, value) => {
                    fields.insert(name.to_string(), value);
                }
            }
        }
        // The request-level marker, which Claude honours here as it does at
        // the top level of its own body. Bedrock takes `type` and `ttl`.
        if let Some(marker) = req
            .extra
            .get("cache_control")
            .and_then(serde_json::Value::as_object)
        {
            fields.entry("cache_control").or_insert_with(|| {
                let kept = marker
                    .iter()
                    .filter(|(k, _)| matches!(k.as_str(), "type" | "ttl"));
                serde_json::Value::Object(kept.map(|(k, v)| (k.clone(), v.clone())).collect())
            });
        }
        aisix_provider_anthropic::platform::retain_bedrock_thinking_display(&mut fields);
        fold_betas(&mut fields, header_betas(ctx));
        aisix_provider_anthropic::platform::retain_bedrock_betas(&mut fields);
    } else if let Some((name, value)) = crate::converse_req::reasoning_field(req, upstream_id)? {
        // GPT's `reasoning` holds more than the effort (`summary`): a
        // caller's own object keeps its members.
        match (fields.get_mut(name), value) {
            (Some(serde_json::Value::Object(native)), serde_json::Value::Object(translated))
                if name == "reasoning" =>
            {
                for (key, value) in translated {
                    native.entry(key).or_insert(value);
                }
            }
            (_, value) => {
                fields.insert(name.to_string(), value);
            }
        }
    }
    if strict_text_format(req, upstream_id) {
        let object = || serde_json::Value::Object(Default::default());
        let text = fields.entry("text").or_insert_with(object);
        if let Some(text) = text.as_object_mut() {
            let format = text.entry("format").or_insert_with(object);
            if let Some(format) = format.as_object_mut() {
                format.entry("strict").or_insert(true.into());
            }
        }
    }
    if let Some((name, value)) = crate::converse_req::top_k_field(req, upstream_id) {
        // Nova's `inferenceConfig` may already hold the caller's own knobs.
        match (fields.get_mut(name), value) {
            (Some(serde_json::Value::Object(existing)), serde_json::Value::Object(add)) => {
                existing.extend(add)
            }
            (_, value) => {
                fields.insert(name.to_string(), value);
            }
        }
    }
    // Claude takes the switch beside `toolConfig`; Converse rejects a
    // `type` there once `toolConfig.toolChoice` names one.
    if let (true, Some(tc), Some(parallel)) = (
        claude,
        tool_config,
        req.extra
            .get("parallel_tool_calls")
            .and_then(|v| v.as_bool()),
    ) {
        let mut choice = serde_json::Map::new();
        if tc.tool_choice().is_none() {
            choice.insert("type".into(), "auto".into());
        }
        choice.insert("disable_parallel_tool_use".into(), (!parallel).into());
        fields.insert("tool_choice".into(), serde_json::Value::Object(choice));
    }
    // The top-level `temperature` is clamped where it is written; a caller
    // can also name one here.
    let mut fields = serde_json::Value::Object(fields);
    if let Some(constraints) = pk_param_constraints(ctx) {
        apply_param_constraints(&mut fields, constraints);
        if let Some(config) = fields.get_mut("inferenceConfig") {
            apply_param_constraints(config, constraints);
        }
    }
    let fields = fields
        .as_object()
        .is_some_and(|f| !f.is_empty())
        .then(|| json_to_document(&fields));
    Ok((fields, thinking_max_tokens))
}

/// Whether the request's `json_schema` format is strict on a model that
/// takes the switch as `text.format.strict` beside `outputConfig`.
fn strict_text_format(req: &ChatFormat, upstream_id: &str) -> bool {
    let native = |key: &str| req.extra.get(key).is_some_and(|v| !v.is_null());
    crate::openai_compat::takes_strict_text_format(&capability_id(upstream_id))
        && !native("outputConfig")
        && req.extra.get("response_format").is_some_and(|format| {
            format.get("type").and_then(|t| t.as_str()) == Some("json_schema")
                && format
                    .pointer("/json_schema/strict")
                    .and_then(|s| s.as_bool())
                    == Some(true)
        })
}

/// What a request's OpenAI `response_format` schema becomes on Converse.
#[derive(Debug, Clone, PartialEq)]
enum StructuredOutput {
    /// `outputConfig.textFormat` carrying the schema.
    Native(serde_json::Value),
    /// The synthetic [`JSON_TOOL_NAME`] tool carrying the schema, named in
    /// `toolChoice.tool` when `forced`.
    Tool {
        schema: serde_json::Value,
        forced: bool,
    },
}

/// The shape a request's OpenAI `response_format` takes on Converse, keyed
/// on the publisher the model id names. Amazon's and Meta's models take no
/// `outputConfig` on Converse, so their schema rides the synthetic tool:
/// forced for Amazon, whose models take a specific-tool `toolChoice`, and
/// only offered to Meta's, which take none. Every other publisher gets
/// `outputConfig.textFormat`. Claude, and an ARN naming no publisher, get
/// the Anthropic crate's schema — sealed and within Claude's subset; a
/// model of another publisher gets the caller's schema with only the
/// `additionalProperties: false` Bedrock requires on every object added
/// where the caller left it out, since Claude's subset is not its contract.
fn bedrock_structured_output(req: &ChatFormat, upstream_id: &str) -> Option<StructuredOutput> {
    if matches!(
        BedrockPublisher::from_model_id(upstream_id),
        None | Some(BedrockPublisher::Anthropic)
    ) {
        return structured_output_schema(req).map(StructuredOutput::Native);
    }
    let mut schema = req
        .extra
        .get("response_format")
        .and_then(aisix_gateway::structured_output::json_schema_from_response_format)?;
    if req.gateway_strict_schema && strict_text_format(req, upstream_id) {
        aisix_gateway::structured_output::close_object_schemas(&mut schema);
    }
    let capability = capability_id(upstream_id);
    let publisher = strip_region_prefix(&capability)
        .split_once('.')
        .map(|(tag, _)| tag.to_ascii_lowercase());
    Some(match publisher.as_deref() {
        Some("amazon") => StructuredOutput::Tool {
            schema,
            forced: true,
        },
        Some("meta") => StructuredOutput::Tool {
            schema,
            forced: false,
        },
        _ => {
            aisix_gateway::structured_output::close_unstated_object_schemas(&mut schema);
            StructuredOutput::Native(schema)
        }
    })
}

/// The `outputConfig` carrying a schema Bedrock constrains decoding to.
///
/// Converse takes the schema as a JSON **string**, not as an object —
/// `jsonSchema.schema` is typed `String` in the API. `name` is the
/// caller's own schema name where they sent one, since it is what they
/// see quoted back in a schema-compilation error.
fn build_output_config(req: &ChatFormat, schema: &serde_json::Value) -> Option<OutputConfig> {
    let json_schema = req.extra.get("response_format")?.get("json_schema");
    let mut definition = JsonSchemaDefinition::builder().schema(schema.to_string());
    definition = definition.name(
        json_schema
            .and_then(|j| j.get("name"))
            .and_then(|n| n.as_str())
            .unwrap_or(DEFAULT_JSON_SCHEMA_NAME),
    );
    if let Some(description) = json_schema
        .and_then(|j| j.get("description"))
        .and_then(|d| d.as_str())
    {
        definition = definition.description(description);
    }
    let format = OutputFormat::builder()
        .r#type(OutputFormatType::JsonSchema)
        .structure(OutputFormatStructure::JsonSchema(definition.build().ok()?))
        .build()
        .ok()?;
    Some(OutputConfig::builder().text_format(format).build())
}

/// Schema name sent when the caller did not name theirs. `name` is
/// required on the wire even though the SDK models it as optional.
const DEFAULT_JSON_SCHEMA_NAME: &str = "structured_output";

/// Build a Converse [`ToolConfiguration`] from the OpenAI `tools` /
/// `tool_choice` the caller sent — they arrive in [`ChatFormat::extra`]
/// (the gateway captures unknown top-level request fields there). Returns
/// `None` when there are no usable tools (#560).
///
/// OpenAI → Converse `tool_choice` mapping. Converse's `toolChoice` is
/// `auto | any | tool`, with no `none`; `auto` is Converse's default, so
/// the common cases send no explicit `toolChoice` (which also avoids the
/// field on publishers that only accept the default):
///   * `tool_choice:"none"` → no toolConfig at all (model answers in prose)
///   * `tool_choice:"auto"` / omitted → tools sent, `toolChoice` omitted
///   * `tool_choice:"required"` → `toolChoice:{any:{}}`
///   * `tool_choice:{function:{name}}` → `toolChoice:{tool:{name}}`
///
/// Forcing (`any` / `tool`) is only honoured by models that support it
/// (per AWS, specific-tool choice is Anthropic Claude 3 + Amazon Nova
/// only); on other publishers Bedrock returns a validation error, which
/// is the correct surface for an explicit unsupported force.
/// References:
/// <https://platform.openai.com/docs/api-reference/chat/create#chat-create-tool_choice>,
/// <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolChoice.html>
///
/// A [`StructuredOutput::Tool`] appends the synthetic [`JSON_TOOL_NAME`]
/// tool and, when `forced`, names it in `toolChoice` — unless the caller
/// set a `tool_choice` of their own or asked for extended thinking (which
/// rejects a forced choice); the tool then stays on offer under the
/// model's own `auto`.
fn build_tool_config(
    req: &ChatFormat,
    publisher: Option<BedrockPublisher>,
    structured: Option<&StructuredOutput>,
) -> Result<Option<ToolConfiguration>, BridgeError> {
    let json_tool = match structured {
        Some(StructuredOutput::Tool { schema, forced }) => Some((schema, *forced)),
        _ => None,
    };
    // OpenAI `tool_choice:"none"` means "don't call any tool this turn".
    // Converse has no `none`, so send no toolConfig — the model answers
    // in prose, honouring the user-visible contract (no tool call). Tool
    // visibility is lost, but that matches the intent of "none".
    //
    // Beside a `response_format` that rides the synthetic tool, the schema
    // wins: only that tool is sent, and it is not forced.
    let allowed = aisix_gateway::tool_calls::allowed_tools_only(&req.extra)?;
    let (declared_tools, tool_choice) = match &allowed {
        Some((tools, choice)) => (Some(tools), Some(choice)),
        None => (req.extra.get("tools"), req.extra.get("tool_choice")),
    };
    let caller_forbade_tools = tool_choice.and_then(|v| v.as_str()) == Some("none");
    if caller_forbade_tools && json_tool.is_none() {
        return Ok(None);
    }
    let tools_json = match declared_tools {
        _ if caller_forbade_tools => &[][..],
        None | Some(serde_json::Value::Null) => &[][..],
        Some(serde_json::Value::Array(tools)) => tools.as_slice(),
        Some(_) => return Err(BridgeError::InvalidRequest("tools must be an array".into())),
    };
    let mut tools: Vec<Tool> = Vec::new();
    for (i, entry) in tools_json.iter().enumerate() {
        // A `custom` tool takes free-form text, which Converse has no tool
        // shape for.
        if entry
            .get("type")
            .and_then(|v| v.as_str())
            .is_some_and(|ty| ty != "function")
        {
            continue;
        }
        let invalid = |what: &str| BridgeError::InvalidRequest(format!("tools[{i}].{what}"));
        let function = entry
            .get("function")
            .filter(|f| f.is_object())
            .ok_or_else(|| invalid("function is required"))?;
        let name = function
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| invalid("function.name is required"))?;
        let mut spec = ToolSpecification::builder().name(name);
        // Converse refuses an empty description.
        let description = function.get("description").and_then(|v| v.as_str());
        if let Some(description) = description.filter(|d| !d.is_empty()) {
            spec = spec.description(description);
        }
        if let Some(strict) = function.get("strict").and_then(|v| v.as_bool()) {
            spec = spec.strict(strict);
        }
        // OpenAI `parameters` is a JSON Schema object, an empty object
        // schema when omitted.
        let mut parameters = match function.get("parameters") {
            Some(serde_json::Value::Object(p)) if !p.is_empty() => {
                let mut p = p.clone();
                if p.contains_key("properties") {
                    p.entry("type").or_insert_with(|| "object".into());
                }
                serde_json::Value::Object(p)
            }
            Some(serde_json::Value::Object(_)) | None => {
                serde_json::json!({"type": "object", "properties": {}})
            }
            Some(_) => return Err(invalid("function.parameters must be an object")),
        };
        // Claude refuses in a strict tool what it refuses in a structured
        // output's schema; as there, an ARN naming no publisher counts.
        if matches!(publisher, None | Some(BedrockPublisher::Anthropic))
            && function.get("strict").and_then(serde_json::Value::as_bool) == Some(true)
        {
            claude_strict_schema(&mut parameters);
        }
        spec = spec.input_schema(ToolInputSchema::Json(json_to_document(&parameters)));
        if let Ok(spec) = spec.build() {
            tools.push(Tool::ToolSpec(spec));
            let marker = entry
                .get("cache_control")
                .filter(|marker| !marker.is_null())
                .or_else(|| function.get("cache_control"));
            if let Some(point) = CachePoints::for_publisher(publisher).tool_point(marker) {
                tools.push(Tool::CachePoint(point));
            }
        }
    }
    if let Some((schema, _)) = json_tool {
        // The publishers that take this tool refuse `toolSpec.strict`, so the
        // `strict` of the caller's `response_format` stays off it.
        if let Ok(spec) = ToolSpecification::builder()
            .name(JSON_TOOL_NAME)
            .description(JSON_TOOL_DESCRIPTION)
            .input_schema(ToolInputSchema::Json(json_to_document(schema)))
            .build()
        {
            tools.push(Tool::ToolSpec(spec));
        }
    }
    // Checked even when no tool is sent, so an illegal choice is refused
    // the same way on every request.
    let choice = map_tool_choice(tool_choice)?;
    if tools.is_empty() {
        return Ok(None);
    }
    let mut config = ToolConfiguration::builder().set_tools(Some(tools));
    let thinking_enabled = req
        .extra
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(|t| t.as_str())
        .is_some_and(|t| t != "disabled");
    let force_json_tool = json_tool.is_some_and(|(_, forced)| forced)
        && tool_choice.is_none_or(serde_json::Value::is_null)
        && !thinking_enabled;
    if force_json_tool {
        if let Ok(choice) = SpecificToolChoice::builder().name(JSON_TOOL_NAME).build() {
            config = config.tool_choice(ToolChoice::Tool(choice));
        }
    } else if let Some(choice) = choice {
        config = config.tool_choice(choice);
    }
    Ok(config.build().ok())
}

/// Map an OpenAI `tool_choice` to a Converse [`ToolChoice`], or `None` to
/// leave it unset (Converse then applies its `auto` default). `"none"` is
/// handled by the caller (no toolConfig at all), and the shapes naming
/// something Converse cannot be offered — a `custom` tool, an
/// `allowed_tools` subset with none of the declared functions — set no
/// choice. Any other shape is not a valid OpenAI
/// `tool_choice` and is refused, naming the field.
fn map_tool_choice(choice: Option<&serde_json::Value>) -> Result<Option<ToolChoice>, BridgeError> {
    let invalid = || {
        BridgeError::InvalidRequest(
            "tool_choice must be \"none\", \"auto\", \"required\" or a \
             {\"type\": \"function\", \"function\": {\"name\": …}} object"
                .into(),
        )
    };
    match choice {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => match s.as_str() {
            "required" => Ok(Some(ToolChoice::Any(AnyToolChoice::builder().build()))),
            // "auto" is Converse's default — omit rather than send an
            // explicit field some publishers reject.
            "auto" | "none" => Ok(None),
            _ => Err(invalid()),
        },
        Some(serde_json::Value::Object(map)) => match map.get("type").and_then(|t| t.as_str()) {
            Some("function") => {
                let name = map
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .filter(|n| !n.is_empty())
                    .ok_or_else(|| {
                        BridgeError::InvalidRequest("tool_choice.function.name is required".into())
                    })?;
                Ok(SpecificToolChoice::builder()
                    .name(name)
                    .build()
                    .ok()
                    .map(ToolChoice::Tool))
            }
            Some("allowed_tools" | "custom") => Ok(None),
            _ => Err(invalid()),
        },
        Some(_) => Err(invalid()),
    }
}

/// A replayed assistant `tool_calls[]` entry needs the `id` its tool
/// result answers and the function `name` a `toolUse` block requires;
/// without either the turn cannot be written.
fn check_history_tool_calls(req: &ChatFormat) -> Result<(), BridgeError> {
    let present = |v: Option<&serde_json::Value>| {
        v.and_then(serde_json::Value::as_str)
            .is_some_and(|s| !s.is_empty())
    };
    for (index, msg) in req.messages.iter().enumerate() {
        if !matches!(msg.role, Role::Assistant) {
            continue;
        }
        let Some(calls) = msg.extra.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for (i, call) in calls.iter().enumerate() {
            if !present(call.get("id")) {
                return Err(BridgeError::InvalidRequest(format!(
                    "messages[{index}].tool_calls[{i}].id is required"
                )));
            }
            if !present(call.get("function").and_then(|f| f.get("name"))) {
                return Err(BridgeError::InvalidRequest(format!(
                    "messages[{index}].tool_calls[{i}].function.name is required"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    #[test]
    fn stable_json_sorts_nested_keys() {
        let a = br#"{"toolConfig":{"tools":[{"toolSpec":{"inputSchema":{"json":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"include":{"type":"string"}}}}}}]},"modelId":"m"}"#;
        assert_eq!(
            String::from_utf8(stable_json(a).unwrap()).unwrap(),
            r#"{"modelId":"m","toolConfig":{"tools":[{"toolSpec":{"inputSchema":{"json":{"properties":{"include":{"type":"string"},"path":{"type":"string"},"pattern":{"type":"string"}},"type":"object"}}}}]}}"#
        );
    }

    #[test]
    fn stable_json_keeps_scalar_bytes() {
        let a = br#"{"z":{"x":380693.66128071636,"e":1.603964615428183e143,"s":"q\"\u00e9\/","n":-5,"t":null},"a":[{"b":1,"a":2},3]}"#;
        assert_eq!(
            String::from_utf8(stable_json(a).unwrap()).unwrap(),
            r#"{"a":[{"a":2,"b":1},3],"z":{"e":1.603964615428183e143,"n":-5,"s":"q\"\u00e9\/","t":null,"x":380693.66128071636}}"#
        );
        assert_eq!(stable_json(b"not json"), None);
    }

    #[test]
    fn stable_json_keeps_tool_schema_properties_and_exact_sampling() {
        let body = br#"{
            "toolConfig": {"tools": [{"toolSpec": {"inputSchema": {"json": {
                "type": "object",
                "properties": {"$serde_json::private::RawValue": {"type": "string"}}
            }}}}]},
            "inferenceConfig": {"topP": 0.8999999761581421, "temperature": 0.699999988079071}
        }"#;
        let sampling = ExactSampling {
            temperature: Some(0.7),
            top_p: Some(0.9),
        };
        let expected = concat!(
            r#"{"inferenceConfig":{"temperature":0.7,"topP":0.9},"toolConfig":{"tools":[{"toolSpec":{"inputSchema":{"json":{"#,
            r#""properties":{"$serde_json::private::RawValue":{"type":"string"}},"type":"object"}}}}]}}"#,
        );
        assert_eq!(
            stable_json_with(body, &sampling, &[]).as_deref(),
            Some(expected.as_bytes())
        );
    }

    async fn consume_invalid_mock_stream(result: Result<ChatChunkStream, BridgeError>) {
        match result {
            Err(BridgeError::Transport(message)) => {
                assert!(
                    !message.is_empty(),
                    "transport error must explain the failure"
                );
            }
            Err(other) => panic!("unexpected mock stream error: {other:?}"),
            Ok(mut stream) => {
                while let Some(chunk) = stream.next().await {
                    assert!(
                        chunk.is_err(),
                        "a non-eventstream mock must not yield a valid chat chunk"
                    );
                }
            }
        }
    }

    // ─── Mid-stream event errors (AISIX-Cloud#1222) ──────────────────

    /// The Converse event stream carries modeled exceptions inside the
    /// committed 200 response. They must surface as typed in-band
    /// errors (status derived per exception family, AWS code in the
    /// view, canned message — never the raw AWS text), not as a
    /// generic Transport failure.
    #[test]
    fn converse_stream_modeled_exceptions_map_to_in_band_errors() {
        use aws_smithy_types::error::metadata::ErrorMetadata;

        let meta = |code: &str| ErrorMetadata::builder().code(code).build();
        let cases: Vec<(ConverseStreamOutputError, Option<u16>)> = vec![
            (
                ConverseStreamOutputError::ThrottlingException(
                    aws_sdk_bedrockruntime::types::error::ThrottlingException::builder()
                        .message("Too many requests for arn:aws:secret")
                        .meta(meta("ThrottlingException"))
                        .build(),
                ),
                Some(429),
            ),
            (
                ConverseStreamOutputError::InternalServerException(
                    aws_sdk_bedrockruntime::types::error::InternalServerException::builder()
                        .meta(meta("InternalServerException"))
                        .build(),
                ),
                Some(500),
            ),
            (
                ConverseStreamOutputError::ServiceUnavailableException(
                    aws_sdk_bedrockruntime::types::error::ServiceUnavailableException::builder()
                        .meta(meta("ServiceUnavailableException"))
                        .build(),
                ),
                Some(503),
            ),
            (
                ConverseStreamOutputError::ModelStreamErrorException(
                    aws_sdk_bedrockruntime::types::error::ModelStreamErrorException::builder()
                        .original_status_code(529)
                        .meta(meta("ModelStreamErrorException"))
                        .build(),
                ),
                Some(529),
            ),
            (
                ConverseStreamOutputError::ModelStreamErrorException(
                    aws_sdk_bedrockruntime::types::error::ModelStreamErrorException::builder()
                        .meta(meta("ModelStreamErrorException"))
                        .build(),
                ),
                Some(502),
            ),
        ];
        for (svc, want_status) in cases {
            let want_kind = svc.meta().code().map(str::to_string);
            let e = SdkError::service_error(
                svc,
                aws_smithy_types::event_stream::RawMessage::invalid(None),
            );
            match map_converse_stream_event_error(e) {
                BridgeError::UpstreamInBand {
                    status,
                    message,
                    parsed,
                    wire,
                } => {
                    assert_eq!(status, want_status);
                    assert_eq!(parsed.expect("view").kind, want_kind);
                    assert!(matches!(wire, aisix_gateway::UpstreamWire::Bedrock));
                    assert!(
                        !message.contains("arn:"),
                        "raw AWS text must not leak: {message}"
                    );
                }
                other => panic!("unexpected: {other:?}"),
            }
        }
    }

    /// Non-service receiver failures (event-stream decode, transport)
    /// keep the historical Transport classification.
    #[test]
    fn converse_stream_non_service_error_stays_transport() {
        let e: SdkError<ConverseStreamOutputError, aws_smithy_types::event_stream::RawMessage> =
            SdkError::construction_failure("boom");
        assert!(matches!(
            map_converse_stream_event_error(e),
            BridgeError::Transport(_)
        ));
    }

    /// A connection lost mid-stream is named to the caller, and the
    /// diagnostic keeps the chain.
    #[test]
    fn converse_stream_connection_loss_names_the_cause() {
        use aws_smithy_runtime_api::client::result::ConnectorError;

        let cause = std::io::Error::new(std::io::ErrorKind::ConnectionReset, "diagnostic marker");
        let e: SdkError<ConverseStreamOutputError, aws_smithy_types::event_stream::RawMessage> =
            SdkError::dispatch_failure(ConnectorError::io(Box::new(cause)));
        let BridgeError::TransportWithDiagnostic {
            message,
            diagnostic,
        } = map_converse_stream_event_error(e)
        else {
            panic!("expected a classified transport failure");
        };
        assert_eq!(message, "connection reset");
        assert!(diagnostic.contains("bedrock converse-stream"));
        assert!(diagnostic.contains("diagnostic marker"));
    }

    // ─── Publisher resolution (preserved from skeleton) ───────────────

    #[test]
    fn publisher_resolves_anthropic_claude_on_bedrock() {
        assert_eq!(
            BedrockPublisher::from_model_id("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            Some(BedrockPublisher::Anthropic),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("anthropic.claude-3-haiku-20240307-v1:0"),
            Some(BedrockPublisher::Anthropic),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("anthropic.opus-4-1-20250805-v1:0"),
            Some(BedrockPublisher::Anthropic),
        );
    }

    #[test]
    fn publisher_resolves_meta_llama_variants() {
        assert_eq!(
            BedrockPublisher::from_model_id("meta.llama3-3-70b-instruct-v1:0"),
            Some(BedrockPublisher::Meta),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("meta.llama3-405b-instruct-v1:0"),
            Some(BedrockPublisher::Meta),
        );
    }

    #[test]
    fn publisher_resolves_mistral_and_mixtral() {
        assert_eq!(
            BedrockPublisher::from_model_id("mistral.mistral-large-2402-v1:0"),
            Some(BedrockPublisher::Mistral),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("mistral.mixtral-8x7b-instruct-v0:1"),
            Some(BedrockPublisher::Mistral),
        );
    }

    #[test]
    fn publisher_resolves_amazon_titan_and_nova_distinctly() {
        assert_eq!(
            BedrockPublisher::from_model_id("amazon.nova-pro-v1:0"),
            Some(BedrockPublisher::AmazonNova),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("amazon.titan-text-premier-v1:0"),
            Some(BedrockPublisher::AmazonTitan),
        );
    }

    #[test]
    fn publisher_resolves_cohere_command_r() {
        assert_eq!(
            BedrockPublisher::from_model_id("cohere.command-r-plus-v1:0"),
            Some(BedrockPublisher::Cohere),
        );
    }

    #[test]
    fn publisher_resolves_ai21_jamba_on_bedrock() {
        assert_eq!(
            BedrockPublisher::from_model_id("ai21.jamba-1-5-large-v1:0"),
            Some(BedrockPublisher::Ai21),
        );
    }

    #[test]
    fn publisher_strips_cross_region_us_prefix() {
        assert_eq!(
            BedrockPublisher::from_model_id("us.anthropic.claude-3-5-sonnet-20241022-v2:0"),
            Some(BedrockPublisher::Anthropic),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("eu.anthropic.claude-3-5-sonnet-20241022-v2:0"),
            Some(BedrockPublisher::Anthropic),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("apac.anthropic.claude-3-5-sonnet-20241022-v2:0"),
            Some(BedrockPublisher::Anthropic),
        );
    }

    #[test]
    fn publisher_strips_global_and_us_gov_prefixes() {
        assert_eq!(
            BedrockPublisher::from_model_id("global.anthropic.claude-opus-4-5-20251101-v1:0"),
            Some(BedrockPublisher::Anthropic),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("us-gov.anthropic.claude-3-5-sonnet-20241022-v2:0"),
            Some(BedrockPublisher::Anthropic),
        );
    }

    #[test]
    fn publisher_strips_au_ca_jp_cross_region_prefixes() {
        // #412: Australia/Canada/Japan cross-region inference profiles
        // must resolve to their publisher, same as us./eu./apac.
        assert_eq!(
            BedrockPublisher::from_model_id("au.meta.llama3-1-70b-instruct-v1:0"),
            Some(BedrockPublisher::Meta),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("ca.anthropic.claude-3-5-sonnet-20241022-v2:0"),
            Some(BedrockPublisher::Anthropic),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("jp.amazon.nova-pro-v1:0"),
            Some(BedrockPublisher::AmazonNova),
        );
    }

    #[test]
    fn publisher_resolves_catalog_others_to_other_variant() {
        assert_eq!(
            BedrockPublisher::from_model_id("deepseek.r1-v1:0"),
            Some(BedrockPublisher::Other),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("writer.palmyra-x5-v1:0"),
            Some(BedrockPublisher::Other),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("us.deepseek.r1-v1:0"),
            Some(BedrockPublisher::Other),
        );
    }

    #[test]
    fn publisher_does_not_strip_publisher_segment_as_region() {
        assert_eq!(
            BedrockPublisher::from_model_id("amazon.titan-text-premier-v1:0"),
            Some(BedrockPublisher::AmazonTitan),
        );
        assert_eq!(
            BedrockPublisher::from_model_id("cohere.command-r-v1:0"),
            Some(BedrockPublisher::Cohere),
        );
    }

    #[test]
    fn publisher_unknown_id_returns_none() {
        assert_eq!(BedrockPublisher::from_model_id("gpt-4o"), None);
        assert_eq!(BedrockPublisher::from_model_id(""), None);
        assert_eq!(
            BedrockPublisher::from_model_id("truly-unknown.foo-v1:0"),
            None,
        );
    }

    #[test]
    fn bridge_name_is_stable() {
        assert_eq!(BedrockBridge::new().name(), "bedrock");
    }

    // ─── BedrockSecret parsing ────────────────────────────────────────

    #[test]
    fn bedrock_secret_parses_full_form() {
        let json =
            r#"{"access_key_id":"AKIA-test","secret_access_key":"sk-test","region":"us-west-2"}"#;
        let s = BedrockSecret::parse(json).unwrap();
        assert_eq!(s.region(), "us-west-2");
        assert!(s.auth.assume_role.is_none());
        match &s.auth.mode {
            AwsAuthMode::AccessKey {
                access_key_id,
                secret_access_key,
                session_token,
            } => {
                assert_eq!(access_key_id, "AKIA-test");
                assert_eq!(secret_access_key, "sk-test");
                assert!(session_token.is_none());
            }
            _ => panic!("an absent auth_type is access_key"),
        }
    }

    #[test]
    fn bedrock_secret_parses_with_session_token() {
        let json = r#"{"access_key_id":"AKIA","secret_access_key":"sk","region":"us-west-2","session_token":"AQo..."}"#;
        let s = BedrockSecret::parse(json).unwrap();
        assert!(matches!(
            &s.auth.mode,
            AwsAuthMode::AccessKey { session_token: Some(t), .. } if t == "AQo..."
        ));
    }

    #[test]
    fn bedrock_secret_parses_each_auth_type() {
        let s = BedrockSecret::parse(
            r#"{"auth_type":"api_key","api_key":"ABSK-test","region":"us-east-1"}"#,
        )
        .unwrap();
        assert!(matches!(&s.auth.mode, AwsAuthMode::ApiKey(k) if k == "ABSK-test"));

        let s = BedrockSecret::parse(
            r#"{"auth_type":"default_chain","region":"us-east-1",
                "role_arn":"arn:aws:iam::123456789012:role/B","external_id":"x",
                "role_session_name":"gw"}"#,
        )
        .unwrap();
        assert!(matches!(s.auth.mode, AwsAuthMode::DefaultChain));
        let role = s.auth.assume_role.expect("role_arn assumes a role");
        assert_eq!(role.role_arn, "arn:aws:iam::123456789012:role/B");
        assert_eq!(role.external_id.as_deref(), Some("x"));
        assert_eq!(role.role_session_name.as_deref(), Some("gw"));

        let s = BedrockSecret::parse(
            r#"{"auth_type":"access_key","access_key_id":"a","secret_access_key":"b",
                "region":"us-east-1","role_arn":"arn:aws:iam::123456789012:role/B"}"#,
        )
        .unwrap();
        assert!(s.auth.assume_role.is_some());
    }

    /// A secret whose fields do not match its `auth_type` is refused with
    /// a 401 that names the offending field and never the secret value.
    #[test]
    fn bedrock_secret_rejects_fields_of_another_mode() {
        let cases = [
            (r#"{"auth_type":"api_key","region":"r"}"#, "api_key"),
            (
                r#"{"auth_type":"api_key","api_key":"  ","region":"r"}"#,
                "api_key",
            ),
            (
                r#"{"auth_type":"api_key","api_key":"SECRET-MARKER","role_arn":"arn:aws:iam::1:role/x","region":"r"}"#,
                "role_arn",
            ),
            (
                r#"{"auth_type":"api_key","api_key":"SECRET-MARKER","access_key_id":"a","region":"r"}"#,
                "access_key_id",
            ),
            (
                r#"{"auth_type":"default_chain","access_key_id":"a","secret_access_key":"SECRET-MARKER","region":"r"}"#,
                "access_key_id",
            ),
            (
                r#"{"auth_type":"default_chain","api_key":"SECRET-MARKER","region":"r"}"#,
                "api_key",
            ),
            (
                r#"{"access_key_id":"a","secret_access_key":"b","api_key":"SECRET-MARKER","region":"r"}"#,
                "api_key",
            ),
            (
                r#"{"auth_type":"access_key","access_key_id":"a","region":"r"}"#,
                "secret_access_key",
            ),
            (
                r#"{"access_key_id":"a","secret_access_key":"SECRET-MARKER","external_id":"e","region":"r"}"#,
                "external_id",
            ),
            (
                r#"{"auth_type":"default_chain","role_session_name":"s","region":"r"}"#,
                "role_session_name",
            ),
            (
                r#"{"auth_type":"default_chain","role_arn":"","region":"r"}"#,
                "role_arn",
            ),
            (r#"{"auth_type":"iam","region":"r"}"#, "auth_type"),
        ];
        for (json, field) in cases {
            let err = BedrockSecret::parse(json).unwrap_err();
            assert_eq!(err.http_status(), 401, "{json}");
            let msg = err.to_string();
            assert!(msg.contains(field), "{json}: {msg}");
            assert!(!msg.contains("SECRET-MARKER"), "{json}: {msg}");
        }
    }

    #[test]
    fn bedrock_secret_rejects_empty() {
        let err = BedrockSecret::parse("").unwrap_err();
        assert_eq!(err.http_status(), 401);
        match err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(
                    msg.contains("api_key is empty"),
                    "must mention the empty api_key; got {msg}"
                );
                assert!(
                    msg.contains("access_key_id"),
                    "must hint at required JSON shape; got {msg}"
                );
            }
            other => panic!("expected InvalidUpstreamCredentials error, got {other:?}"),
        }
    }

    #[test]
    fn bedrock_secret_rejects_non_json() {
        let err = BedrockSecret::parse("AKIA-test").unwrap_err();
        assert_eq!(err.http_status(), 401);
        match err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(
                    msg.contains("must be valid JSON"),
                    "must mention JSON requirement; got {msg}"
                );
            }
            other => panic!("expected InvalidUpstreamCredentials error, got {other:?}"),
        }
    }

    /// Audit M1: the error path must not echo the raw secret content
    /// — serde error messages include "invalid character X at
    /// position N" which reveals partial secret bytes.
    #[test]
    fn bedrock_secret_error_does_not_leak_secret_content() {
        let secret_with_distinctive_bytes = "X-DISTINCTIVE-LEAK-MARKER-Y";
        let err = BedrockSecret::parse(secret_with_distinctive_bytes).unwrap_err();
        match err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(
                    !msg.contains("X-DISTINCTIVE-LEAK-MARKER-Y"),
                    "error must NOT echo raw secret bytes; got {msg}"
                );
                assert!(
                    !msg.contains("DISTINCTIVE"),
                    "error must NOT leak partial secret bytes; got {msg}"
                );
            }
            other => panic!("expected InvalidUpstreamCredentials error, got {other:?}"),
        }
    }

    #[test]
    fn bedrock_secret_rejects_missing_region() {
        // serde rejects missing required field — bridge surfaces
        // the generic shape-error, not the field name (defense in
        // depth against accidental field-name leakage to customer
        // error path; the operator-side schema docs say what's
        // required).
        let json = r#"{"access_key_id":"AKIA","secret_access_key":"sk"}"#;
        let err = BedrockSecret::parse(json).unwrap_err();
        assert!(matches!(err, BridgeError::InvalidUpstreamCredentials(_)));
    }

    // ─── Pre-dispatch validation tests ─────────────────────────────────

    use aisix_core::{Model, ProviderKey};
    use aisix_gateway::ChatMessage;
    use std::sync::Arc;

    fn sample_model_with(model_name: &str) -> Arc<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "customer-facing-name",
                "provider": "openai",
                "model_name": {model_name:?},
                "provider_key_id": "11111111-1111-1111-1111-111111111111"
            }}"#
        );
        Arc::new(serde_json::from_str(&cfg).unwrap())
    }

    /// Build a PK with a valid Bedrock-shape secret. `endpoint_url`
    /// arg is the test-only override path — set this to a wiremock
    /// URI to drive `bridge.chat()` end-to-end.
    fn sample_pk_with_secret(secret_json: &str) -> Arc<ProviderKey> {
        let cfg = format!(
            r#"{{"display_name": "bedrock-prod", "api_key": {}}}"#,
            serde_json::to_string(secret_json).unwrap()
        );
        Arc::new(serde_json::from_str(&cfg).unwrap())
    }

    fn valid_secret_json() -> &'static str {
        r#"{"access_key_id":"AKIA-test","secret_access_key":"sk-test","region":"us-west-2"}"#
    }

    #[tokio::test]
    async fn chat_rejects_unknown_publisher() {
        let bridge = BedrockBridge::new();
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("totally-bogus-model-id"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("customer-facing-name", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(msg.contains("bedrock publisher unknown"));
                assert!(msg.contains("totally-bogus-model-id"));
            }
            other => panic!("expected InvalidUpstreamConfig error, got {other:?}"),
        }
    }

    // Removed `chat_rejects_non_anthropic_publishers_with_publisher_named`:
    // Phase G Step 3 wires non-Anthropic publishers via Converse, so the
    // "not yet implemented" error path it pinned no longer exists.
    // Coverage replaced by the new Converse-path tests in this module.

    #[tokio::test]
    async fn chat_with_invalid_secret_errors_before_dispatch() {
        let bridge = BedrockBridge::new();
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret("not-valid-json"),
        );
        let req = ChatFormat::new("customer-facing", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(msg.contains("must be valid JSON"));
            }
            other => panic!("expected InvalidUpstreamCredentials error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_with_empty_secret_errors_before_dispatch() {
        let bridge = BedrockBridge::new();
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(""),
        );
        let req = ChatFormat::new("customer-facing", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        assert_eq!(err.http_status(), 401);
        match err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(msg.contains("api_key is empty"));
            }
            other => panic!("expected InvalidUpstreamCredentials error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_with_missing_model_name_errors_before_dispatch() {
        let bridge = BedrockBridge::new();
        let pk = sample_pk_with_secret(valid_secret_json());
        let model_no_name: Arc<Model> = Arc::new(
            serde_json::from_str(
                r#"{
                    "display_name": "no-upstream-id",
                    "provider": "openai",
                    "provider_key_id": "11111111-1111-1111-1111-111111111111"
                }"#,
            )
            .unwrap(),
        );
        let ctx = BridgeContext::new("req-1", model_no_name, pk);
        let req = ChatFormat::new("customer-facing", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(msg.contains("model_name missing"));
            }
            other => panic!("expected InvalidUpstreamConfig error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_ignores_req_model_and_uses_ctx_model_name() {
        // D6 audit HIGH-1 regression: dispatch must read upstream id
        // from ctx.model.model_name, NOT from req.model. Phase G
        // Step 3 wires Converse for all known publishers, so the old
        // "publisher-not-implemented" proof path is gone — we now use
        // an UNKNOWN publisher prefix on ctx.model.model_name so the
        // chat call hits the publisher-resolution error AND the error
        // message echoes the unknown id (proving model_name was the
        // source). req.model is set to a known Anthropic id; if
        // dispatch had used req.model the call would have routed
        // successfully or hit a different error class.
        let bridge = BedrockBridge::new();
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("unknown-publisher.foo-bar-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new(
            "anthropic.claude-3-5-sonnet-20241022-v2:0",
            vec![ChatMessage::user("hi")],
        );
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(
                    msg.contains("publisher unknown"),
                    "must hit publisher-resolution error (proving model_name was used); got {msg}"
                );
                assert!(
                    msg.contains("unknown-publisher.foo-bar-v1:0"),
                    "must echo the ctx.model.model_name value (NOT req.model); got {msg}"
                );
            }
            other => panic!("expected InvalidUpstreamConfig error, got {other:?}"),
        }
    }

    // Removed `chat_stream_returns_clear_not_implemented_error`:
    // Phase G Step 3 wires Converse streaming for all publishers; the
    // "streaming not yet implemented" error path it pinned no longer
    // exists. The new chat_converse_stream-side tests in this module
    // exercise the actual streaming path.

    // ─── Dispatch end-to-end against wiremock via endpoint_url override ──

    use wiremock::matchers::{method, path_regex};
    use wiremock::{Mock, MockServer, Request as MockRequest, Respond, ResponseTemplate};

    // Audit lesson from D6 PR #319: drive the **real**
    // `bridge.chat()` entry point via the `endpoint_url_override`
    // seam — credentials, region, SigV4 signing, body shaping all
    // run normally; only the destination host is rewritten to
    // wiremock.

    /// Recording responder: captures request body + headers so tests
    /// can assert what reached the wire. Always returns the canned
    /// default response — tests that need a custom response use the
    /// standard `ResponseTemplate` arg to `Mock::given(...).respond_with(...)`
    /// without capture (no need for both modes in one helper).
    #[derive(Clone, Default)]
    struct CapturingResponder {
        captured_body: std::sync::Arc<std::sync::Mutex<Option<serde_json::Value>>>,
        captured_headers: std::sync::Arc<std::sync::Mutex<Option<http::HeaderMap>>>,
    }

    impl Respond for CapturingResponder {
        fn respond(&self, req: &MockRequest) -> ResponseTemplate {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
            *self.captured_body.lock().unwrap() = Some(body);
            *self.captured_headers.lock().unwrap() = Some(req.headers.clone());
            default_anthropic_response_template()
        }
    }

    fn default_anthropic_response_template() -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "msg_01",
            "model": "claude-3-5-sonnet-20241022-v2",
            "content": [{"type": "text", "text": "hello from bedrock"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 4}
        }))
    }

    #[tokio::test]
    async fn chat_anthropic_dispatches_via_invoke_model_url() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        // Bedrock's InvokeModel URL: `/model/<urlencoded_id>/invoke`.
        // The `:` in `anthropic.claude-3-5-sonnet-20241022-v2:0` gets
        // percent-encoded to `%3A`; we use a regex to stay tolerant
        // across SDK version upgrades.
        Mock::given(method("POST"))
            .and(path_regex(
                r"^/model/anthropic\.claude-3-5-sonnet-20241022-v2(:0|%3A0)/invoke$",
            ))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(chat.message.content_str(), "hello from bedrock");
        assert_eq!(chat.usage.total_tokens, 9);
    }

    /// A non-Claude model is counted from the Converse request it would be
    /// sent, on its base model id, and Bedrock's refusal is the answer.
    #[tokio::test]
    async fn count_chat_tokens_asks_bedrock_with_the_converse_request() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(
                r"^/model/amazon\.nova-lite-v1(:0|%3A0)/count-tokens$",
            ))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"inputTokens": 42})),
            )
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/meta\..+/count-tokens$"))
            .respond_with(
                ResponseTemplate::new(400)
                    .insert_header("x-amzn-errortype", "ValidationException")
                    .set_body_json(serde_json::json!({"message": "not supported"})),
            )
            .mount(&server)
            .await;
        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let mut key = (*sample_pk_with_secret(valid_secret_json())).clone();
        key.request = Some(aisix_core::RequestOverrides {
            drop_params: vec!["system".into()],
            ..Default::default()
        });
        let key = std::sync::Arc::new(key);
        let count = |model: &str| {
            let ctx = BridgeContext::new("req-1", sample_model_with(model), key.clone());
            let req = ChatFormat::new(
                "m",
                vec![ChatMessage::system("dropped"), ChatMessage::user("hi")],
            );
            let bridge = &bridge;
            async move {
                bridge
                    .count_chat_tokens(std::borrow::Cow::Owned(req), &ctx)
                    .await
            }
        };

        assert_eq!(count("us.amazon.nova-lite-v1:0").await.unwrap(), 42);
        let sent: serde_json::Value =
            serde_json::from_slice(&server.received_requests().await.unwrap()[0].body).unwrap();
        assert_eq!(
            sent["input"]["converse"]["messages"][0]["content"][0]["text"],
            "hi"
        );
        // `drop_params` addresses the Converse body, as it does for a chat.
        assert!(sent["input"]["converse"].get("system").is_none(), "{sent}");

        let refused = count("us.meta.llama3-3-70b-instruct-v1:0").await;
        assert!(
            matches!(
                refused,
                Err(BridgeError::UpstreamStatus { status: 400, .. })
            ),
            "{refused:?}"
        );
    }

    /// The model's deadline must CANCEL a silent Bedrock call, not just
    /// relabel an error after the fact. Before the SDK `timeout_config`
    /// wiring, this call sat through the upstream's full 8 s delay and
    /// came back `Ok` — the deadline was consulted only inside
    /// `map_sdk_error`, which never ran on success.
    #[tokio::test]
    async fn chat_deadline_cancels_a_silent_upstream() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(
                default_anthropic_response_template().set_delay(std::time::Duration::from_secs(8)),
            )
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-deadline",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        )
        .with_deadline(std::time::Duration::from_millis(300));
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);

        let started = std::time::Instant::now();
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        assert!(
            matches!(err, BridgeError::Timeout { .. }),
            "expected Timeout, got {err:?}"
        );
        // Generous CI margin, but far below the 8 s the upstream stalls:
        // proves cancellation, not post-hoc relabelling.
        assert!(
            started.elapsed() < std::time::Duration::from_secs(4),
            "deadline did not cancel the call: took {:?}",
            started.elapsed()
        );
    }

    /// A retryable upstream failure must reach the gateway's routing
    /// budget after exactly ONE wire attempt. Before
    /// `RetryConfig::disabled()` the SDK's standard mode re-hit the
    /// upstream up to 3 times transparently — invisible to per-attempt
    /// telemetry and stacked under the gateway's own retry budget.
    #[tokio::test]
    async fn sdk_does_not_retry_on_its_own() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(
                ResponseTemplate::new(500)
                    .set_body_json(serde_json::json!({"message": "internal failure"})),
            )
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-retry",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);

        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        assert!(
            matches!(err, BridgeError::UpstreamStatus { status: 500, .. }),
            "expected UpstreamStatus 500, got {err:?}"
        );
        assert_eq!(
            server.received_requests().await.unwrap().len(),
            1,
            "the SDK must not retry on its own",
        );
    }

    #[tokio::test]
    async fn chat_anthropic_body_contains_bedrock_anthropic_version_and_no_model_field() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        bridge.chat(&req, &ctx).await.unwrap();

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        // Bedrock-Anthropic body shape pins:
        //   1. `anthropic_version` MUST be present + the canonical
        //      `bedrock-2023-05-31` string (per AWS docs URL above).
        //   2. `model` MUST be absent — Bedrock dispatches off URL path.
        //   3. `stream` MUST be absent — InvokeModel is non-streaming;
        //      Bedrock would error on a stream:true with the wrong op.
        //   4. `messages` must be the translated user turn.
        assert_eq!(
            body.get("anthropic_version").and_then(|v| v.as_str()),
            Some("bedrock-2023-05-31"),
            "body must carry anthropic_version=bedrock-2023-05-31; body={body}"
        );
        assert!(
            body.get("model").is_none(),
            "body must NOT carry `model` (Bedrock dispatches via URL); body={body}"
        );
        assert!(
            body.get("stream").is_none(),
            "body must NOT carry `stream` (InvokeModel is non-streaming); body={body}"
        );
        let messages = body.get("messages").and_then(|v| v.as_array()).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].get("role").and_then(|v| v.as_str()),
            Some("user")
        );
    }

    #[tokio::test]
    async fn chat_anthropic_maps_max_completion_tokens_and_stop() {
        let send = |extra: serde_json::Value, max_tokens: Option<u32>| async move {
            let server = MockServer::builder().start().await;
            let responder = CapturingResponder::default();
            Mock::given(method("POST"))
                .and(path_regex(r"^/model/.+/invoke$"))
                .respond_with(responder.clone())
                .expect(1)
                .mount(&server)
                .await;
            let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
            let ctx = BridgeContext::new(
                "req-1",
                sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
                sample_pk_with_secret(valid_secret_json()),
            );
            let req = ChatFormat {
                max_tokens,
                extra: extra.as_object().unwrap().clone(),
                ..ChatFormat::new("my-claude", vec![ChatMessage::user("hi")])
            };
            bridge.chat(&req, &ctx).await.unwrap();
            let body = responder.captured_body.lock().unwrap().clone().unwrap();
            body
        };

        // `max_completion_tokens` outranks `max_tokens`, as on Converse;
        // an empty stop sequence is forwarded, for the upstream to judge.
        let body = send(
            serde_json::json!({"max_completion_tokens": 77, "stop": ["", "END"]}),
            Some(33),
        )
        .await;
        assert_eq!(body["max_tokens"], 77, "body={body}");
        assert_eq!(
            body["stop_sequences"],
            serde_json::json!(["", "END"]),
            "body={body}"
        );
        assert!(body.get("stop").is_none() && body.get("max_completion_tokens").is_none());

        // A native `stop_sequences` wins over `stop`.
        let body = send(
            serde_json::json!({"stop": ["a"], "stop_sequences": ["b"]}),
            None,
        )
        .await;
        assert_eq!(
            body["stop_sequences"],
            serde_json::json!(["b"]),
            "body={body}"
        );
        assert!(body.get("stop").is_none(), "body={body}");

        // A string becomes a one-element array, the empty one included.
        let body = send(serde_json::json!({"stop": ""}), None).await;
        assert_eq!(
            body["stop_sequences"],
            serde_json::json!([""]),
            "body={body}"
        );
        assert!(body.get("stop").is_none(), "body={body}");

        // `null` and an empty array set nothing.
        for stop in [serde_json::Value::Null, serde_json::json!([])] {
            let body = send(serde_json::json!({ "stop": stop }), None).await;
            assert!(
                body.get("stop").is_none() && body.get("stop_sequences").is_none(),
                "body={body}"
            );
        }

        // A value OpenAI's contract does not allow is refused, naming the
        // field, before the upstream is called.
        for (extra, field) in [
            (serde_json::json!({"stop": 5}), "stop"),
            (
                serde_json::json!({"max_completion_tokens": "many"}),
                "max_completion_tokens",
            ),
        ] {
            let bridge = BedrockBridge::new().with_endpoint_override("http://127.0.0.1:9");
            let ctx = BridgeContext::new(
                "req-1",
                sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
                sample_pk_with_secret(valid_secret_json()),
            );
            let req = ChatFormat {
                extra: extra.as_object().unwrap().clone(),
                ..ChatFormat::new("my-claude", vec![ChatMessage::user("hi")])
            };
            let err = bridge.chat(&req, &ctx).await.unwrap_err();
            assert!(
                matches!(&err, BridgeError::InvalidRequest(m) if m.starts_with(field)),
                "{err:?}"
            );
        }
    }

    #[tokio::test]
    async fn anthropic_effort_reaches_both_invoke_and_converse_stream_wires() {
        let server = MockServer::builder().start().await;
        let invoke = CapturingResponder::default();
        let stream = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(invoke.clone())
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse-stream$"))
            .respond_with(stream.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-effort",
            sample_model_with("anthropic.claude-opus-4-5-20251101-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let mut req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        req.extra
            .insert("reasoning_effort".to_string(), serde_json::json!("high"));

        bridge.chat(&req, &ctx).await.unwrap();
        consume_invalid_mock_stream(bridge.chat_stream(&req, &ctx).await).await;

        let invoke_body = invoke.captured_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            invoke_body
                .pointer("/output_config/effort")
                .and_then(|v| v.as_str()),
            Some("high"),
            "legacy non-streaming wire lost reasoning effort; body={invoke_body}"
        );
        let stream_body = stream.captured_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            stream_body
                .pointer("/additionalModelRequestFields/output_config/effort")
                .and_then(|v| v.as_str()),
            Some("high"),
            "ConverseStream wire must carry the same Anthropic effort; body={stream_body}"
        );
        assert!(
            stream_body.pointer("/reasoning_effort").is_none(),
            "OpenAI-shaped reasoning_effort must not leak onto the Bedrock wire; body={stream_body}"
        );
    }

    #[tokio::test]
    async fn chat_anthropic_uses_sigv4_authorization_header() {
        // The SDK signs with SigV4: `Authorization: AWS4-HMAC-SHA256 ...`.
        // This is a wire-level pin that the SDK actually signed (vs.
        // sending unauthenticated). If a future bug accidentally
        // bypassed the SDK, the canned auth header would change.
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        bridge.chat(&req, &ctx).await.unwrap();

        let headers = responder.captured_headers.lock().unwrap().clone().unwrap();
        let auth = headers
            .get("authorization")
            .and_then(|v: &http::HeaderValue| v.to_str().ok())
            .unwrap_or("");
        assert!(
            auth.starts_with("AWS4-HMAC-SHA256"),
            "expected AWS SigV4 Authorization header; got {auth:?}"
        );
        // The SDK must include x-amz-date for SigV4.
        assert!(
            headers.contains_key("x-amz-date"),
            "SigV4 requires x-amz-date; headers={headers:?}"
        );
        // Body hash header should be set by the SDK.
        assert!(
            headers.contains_key("x-amz-content-sha256") || headers.contains_key("content-length"),
            "expected x-amz-content-sha256 or content-length on a SigV4 request; got {headers:?}"
        );
    }

    #[tokio::test]
    async fn chat_anthropic_handles_tool_use_response_blocks() {
        // Anthropic on Bedrock returns `tool_use` content blocks for
        // tool-call responses. The bridge's reused
        // `response_into_chat_response` must translate them to
        // OpenAI's `tool_calls` shape so downstream agents work.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_02",
                "model": "claude-3-5-sonnet-20241022-v2",
                "content": [
                    {"type": "text", "text": "calling tool"},
                    {
                        "type": "tool_use",
                        "id": "toolu_01abc",
                        "name": "get_weather",
                        "input": {"city": "SF"}
                    }
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 8, "output_tokens": 12}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(chat.message.content_str(), "calling tool");
        // Tool calls translated into OpenAI shape via the reused
        // anthropic crate's converter.
        let tool_calls = chat
            .message
            .extra
            .get("tool_calls")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(
            tool_calls[0].get("type").and_then(|v| v.as_str()),
            Some("function")
        );
        assert_eq!(
            tool_calls[0]
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str()),
            Some("get_weather")
        );
        // Audit H4: `arguments` MUST be a JSON-encoded STRING per the
        // OpenAI Chat Completions spec, not a parsed object. SDK
        // consumers do `JSON.parse(toolCall.function.arguments)` — a
        // future refactor that passes the parsed object would silently
        // break every OpenAI-SDK caller against an Anthropic upstream.
        let args = tool_calls[0]
            .get("function")
            .and_then(|f| f.get("arguments"))
            .and_then(|v| v.as_str())
            .expect("arguments must be a JSON-encoded STRING per OpenAI spec");
        let parsed: serde_json::Value =
            serde_json::from_str(args).expect("arguments string must itself be valid JSON");
        assert_eq!(parsed.get("city").and_then(|v| v.as_str()), Some("SF"));
    }

    #[tokio::test]
    async fn chat_maps_upstream_4xx_to_the_upstream_message() {
        // The caller receives the upstream's own error message, even
        // where the SDK cannot model the exception.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(
                ResponseTemplate::new(400).set_body_json(serde_json::json!({
                    "message": "Operation cannot be performed by IAM role arn:aws:iam::123456789012:role/internal-leaky-role"
                })),
            )
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status, message, ..
            } => {
                assert_eq!(status, 400);
                assert_eq!(
                    message,
                    "Operation cannot be performed by IAM role arn:aws:iam::123456789012:role/internal-leaky-role"
                );
            }
            other => panic!("expected UpstreamStatus, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_maps_upstream_429_with_retry_after_and_upstream_message() {
        // Audit H1: Bedrock's `Retry-After` header on 429 must reach
        // the cooldown layer. Collapsing it to `None` silently
        // degrades multi-region / burst behavior.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "42")
                    .set_body_json(serde_json::json!({
                        "message": "Too many requests for account 123456789012"
                    })),
            )
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status,
                message,
                retry_after,
                wire,
                parsed,
                ..
            } => {
                assert_eq!(status, 429);
                assert_eq!(message, "Too many requests for account 123456789012");
                // Audit H1 pin: the SDK / smithy headers must round-trip
                // Retry-After into the BridgeError so the cooldown
                // layer sees the upstream's hint instead of falling
                // back to a configured default.
                assert_eq!(
                    retry_after,
                    Some(std::time::Duration::from_secs(42)),
                    "Retry-After must reach BridgeError::UpstreamStatus"
                );
                // Audit fix (PR #323 MEDIUM-2): pin `wire` so a
                // refactor that breaks cross-wire translation fails
                // here. `parsed.kind` should carry the AWS exception
                // name (the SDK derives this from `__type` /
                // X-Amzn-ErrorType). `parsed.message` carries the
                // upstream's own text.
                assert_eq!(wire, aisix_gateway::UpstreamWire::Bedrock);
                assert_eq!(
                    parsed.and_then(|v| v.message).as_deref(),
                    Some("Too many requests for account 123456789012")
                );
            }
            other => panic!("expected UpstreamStatus with retry_after, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn chat_with_cross_region_inference_profile_dispatches_correctly() {
        // The `us.` cross-region inference profile is a real Bedrock
        // routing detail — the publisher's wire shape is identical
        // regardless. Critical: the URL path must include the FULL
        // model id with the region prefix; only the publisher resolver
        // strips it.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(
                r"^/model/us\.anthropic\.claude-3-5-sonnet-20241022-v2(:0|%3A0)/invoke$",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_xr", "model": "claude-3-5-sonnet",
                "content": [{"type": "text", "text": "cross-region ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("us.anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(chat.message.content_str(), "cross-region ok");
    }

    /// Audit M6: cross-region dispatch coverage was only `us.`; the
    /// historically-broken case (`us-gov.` with hyphen) and `global.`
    /// (exactly 6 chars — accidentally working under the old matcher)
    /// need real dispatch-path tests so a future regression in
    /// `strip_region_prefix` is caught at the wire layer, not just at
    /// the unit-test layer.
    #[tokio::test]
    async fn chat_with_us_gov_cross_region_prefix_dispatches_with_full_model_id() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(
                r"^/model/us-gov\.anthropic\.claude-3-5-sonnet-20241022-v2(:0|%3A0)/invoke$",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_xr", "model": "claude-3-5-sonnet",
                "content": [{"type": "text", "text": "us-gov ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("us-gov.anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(chat.message.content_str(), "us-gov ok");
    }

    #[tokio::test]
    async fn chat_with_global_cross_region_prefix_dispatches_with_full_model_id() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(
                r"^/model/global\.anthropic\.claude-3-5-sonnet-20241022-v2(:0|%3A0)/invoke$",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_xr", "model": "claude-3-5-sonnet",
                "content": [{"type": "text", "text": "global ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("global.anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(chat.message.content_str(), "global ok");
    }

    // Removed `chat_publisher_not_implemented_error_includes_model_id_and_publisher_name`
    // (and its preceding doc comment about the H2 regression):
    // Phase G Step 3 wires Converse for all non-Anthropic publishers,
    // so the "not yet implemented" error path the test pinned no
    // longer exists. New Converse-path tests below cover the
    // non-Anthropic dispatch contract.

    /// Audit M2 regression: defense-in-depth model-id char check.
    /// Even though the AWS SDK URL-encodes reserved chars, the gateway
    /// layer must reject upfront so the model id can't carry
    /// log-injection / dashboard-corruption payloads (it propagates
    /// into metrics labels).
    #[tokio::test]
    async fn chat_rejects_model_id_with_path_injection_chars() {
        let bridge = BedrockBridge::new();
        // Whitespace + tab — would corrupt metrics labels even if the
        // SDK URL-encoded the path correctly.
        let evil_model = "anthropic.claude\t evil model";
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with(evil_model),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("customer-facing", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(
                    msg.contains("unexpected characters"),
                    "must reject invalid model id chars; got {msg}"
                );
            }
            other => panic!("expected InvalidUpstreamConfig error, got {other:?}"),
        }
    }

    // Removed `chat_stream_anthropic_returns_d7_2_b_specific_error`
    // and `chat_stream_non_anthropic_publisher_returns_d7_3_specific_error`:
    // Phase G Step 3 wires Converse streaming for all publishers, so
    // the "not yet implemented" error paths these tests pinned no
    // longer exist. New chat_converse_stream-path tests below cover
    // the actual streaming dispatch.

    #[tokio::test]
    async fn chat_anthropic_translates_system_messages_to_system_field() {
        // Anthropic's Messages API takes `system` as a top-level
        // field, NOT a role in `messages[]`. The reused
        // `split_system` helper from aisix-provider-anthropic must
        // pull system turns out of the messages array into the
        // top-level `system` field.
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new(
            "my-claude",
            vec![
                ChatMessage::system("you are a helpful assistant"),
                ChatMessage::user("hi"),
            ],
        );
        bridge.chat(&req, &ctx).await.unwrap();

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            body.get("system").and_then(|v| v.as_str()),
            Some("you are a helpful assistant"),
            "system role must become top-level `system` field; body={body}"
        );
        let messages = body.get("messages").and_then(|v| v.as_array()).unwrap();
        assert_eq!(
            messages.len(),
            1,
            "system role must NOT appear in messages[]; body={body}"
        );
        assert_eq!(
            messages[0].get("role").and_then(|v| v.as_str()),
            Some("user")
        );
    }

    // ─── Phase G Step 3 — Converse path tests ──────────────────────

    /// Canned Converse non-stream response body. Shape per AWS docs:
    /// <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html#API_runtime_Converse_ResponseSyntax>.
    fn default_converse_response_template() -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "hello from converse"}]
                }
            },
            "stopReason": "end_turn",
            "usage": {
                "inputTokens": 7,
                "outputTokens": 3,
                "totalTokens": 10
            },
            "metrics": {"latencyMs": 1}
        }))
    }

    #[tokio::test]
    async fn chat_meta_publisher_dispatches_via_converse_url() {
        // Non-Anthropic publisher: Phase G Step 3 wires Meta (and the
        // other 4 publishers) through the unified Converse API.
        // Asserts URL path is `/model/<id>/converse` (NOT /invoke) and
        // the SDK's typed response decodes into the gateway's
        // ChatResponse correctly.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(
                r"^/model/meta\.llama3-3-70b-instruct-v1(:0|%3A0)/converse$",
            ))
            .respond_with(default_converse_response_template())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(chat.message.content_str(), "hello from converse");
        assert_eq!(chat.usage.prompt_tokens, 7);
        assert_eq!(chat.usage.completion_tokens, 3);
        assert_eq!(chat.usage.total_tokens, 10);
        assert_eq!(chat.finish_reason, FinishReason::Stop);
    }

    #[tokio::test]
    async fn chat_amazon_nova_publisher_dispatches_via_converse_url() {
        // Second non-Anthropic publisher — Amazon Nova. Same Converse
        // dispatch as Meta, different model id prefix; pins that the
        // dispatch is genuinely uniform across publishers (regression
        // guard against a future change that hard-codes per-publisher
        // routing inside chat_converse itself).
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(
                r"^/model/amazon\.nova-pro-v1(:0|%3A0)/converse$",
            ))
            .respond_with(default_converse_response_template())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("amazon.nova-pro-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-nova", vec![ChatMessage::user("hi")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();
        assert_eq!(chat.message.content_str(), "hello from converse");
    }

    #[tokio::test]
    async fn chat_stream_for_anthropic_dispatches_via_converse_stream_url() {
        // Stream dispatch goes through Converse for ALL publishers
        // including Anthropic (the legacy /invoke path never had a
        // stream variant). Wiremock here only needs to acknowledge
        // the request — full event-stream binary frame decode is
        // exercised at the SDK level, beyond the scope of unit
        // tests; this guard just verifies the URL routing.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(
                r"^/model/anthropic\.claude-3-5-sonnet-20241022-v2(:0|%3A0)/converse-stream$",
            ))
            // Returning a 200 with an empty body causes the SDK to
            // emit a transport / decode error which we catch below.
            // The test's job is to pin the URL pattern, not to
            // exercise the eventstream decoder.
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        // Either the chat_stream() call returns Ok (and the stream
        // errors on first .next() because the empty body isn't a
        // valid eventstream) OR returns Err directly from the SDK.
        // Both prove the dispatch reached wiremock — wiremock's
        // `.expect(1)` enforces this on drop.
        consume_invalid_mock_stream(bridge.chat_stream(&req, &ctx).await).await;
    }

    #[tokio::test]
    async fn chat_stream_for_meta_dispatches_via_converse_stream_url() {
        // Same as the Anthropic-stream test but for a non-Anthropic
        // publisher — pins that chat_stream wiring is uniform across
        // publishers.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(
                r"^/model/meta\.llama3-3-70b-instruct-v1(:0|%3A0)/converse-stream$",
            ))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        consume_invalid_mock_stream(bridge.chat_stream(&req, &ctx).await).await;
    }

    /// Audit HIGH-1+HIGH-2 (PR #389): Converse 4xx must preserve
    /// `wire: Bedrock`, parse `Retry-After` into `retry_after`, and
    /// extract the AWS error code into `parsed.kind` — matching the
    /// legacy /invoke path's `map_service_error`. Without this fix,
    /// non-Anthropic publishers and all streaming silently regress
    /// `wire` to `Unknown` (breaks error_translate) and drop the
    /// Retry-After hint (breaks cooldown auto-tuning).
    #[tokio::test]
    async fn chat_converse_maps_upstream_429_with_retry_after_and_bedrock_wire() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/meta\..+/converse$"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("Retry-After", "42")
                    .insert_header("x-amzn-ErrorType", "ThrottlingException")
                    .set_body_json(serde_json::json!({
                        "__type": "ThrottlingException",
                        "message": "Rate exceeded"
                    })),
            )
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status,
                message,
                wire,
                retry_after,
                parsed,
                ..
            } => {
                assert_eq!(status, 429);
                assert_eq!(message, "Rate exceeded", "the upstream's own message");
                assert_eq!(
                    wire,
                    aisix_gateway::UpstreamWire::Bedrock,
                    "must preserve Bedrock wire for error_translate"
                );
                assert_eq!(
                    retry_after,
                    Some(std::time::Duration::from_secs(42)),
                    "must propagate upstream Retry-After to cooldown layer"
                );
                let parsed = parsed.expect("must expose AWS error kind to error_translate");
                assert_eq!(
                    parsed.kind.as_deref(),
                    Some("ThrottlingException"),
                    "must extract AWS error code into parsed.kind"
                );
            }
            other => panic!("expected UpstreamStatus, got {other:?}"),
        }
    }

    /// A Converse 4xx that isn't 429 carries the upstream's own message
    /// and the Bedrock wire, matching the /invoke path.
    #[tokio::test]
    async fn chat_converse_maps_upstream_4xx_to_upstream_message_with_bedrock_wire() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/meta\..+/converse$"))
            .respond_with(
                ResponseTemplate::new(403)
                    .insert_header("x-amzn-ErrorType", "AccessDeniedException")
                    .set_body_json(serde_json::json!({
                        "__type": "AccessDeniedException",
                        "message": "User: arn:aws:iam::123:user/x is not authorized"
                    })),
            )
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status,
                message,
                wire,
                parsed,
                ..
            } => {
                assert_eq!(status, 403);
                assert_eq!(message, "User: arn:aws:iam::123:user/x is not authorized");
                assert_eq!(wire, aisix_gateway::UpstreamWire::Bedrock);
                let parsed = parsed.expect("must expose AWS error kind");
                assert_eq!(parsed.kind.as_deref(), Some("AccessDeniedException"));
            }
            other => panic!("expected UpstreamStatus, got {other:?}"),
        }
    }

    /// Audit MEDIUM-2 (PR #389): ChatFormat.temperature /
    /// .max_tokens / .top_p must flow through to Converse's
    /// InferenceConfiguration. Dropping them silently is a
    /// behavioural regression for every non-Anthropic Bedrock
    /// customer who was setting these knobs via the gateway.
    #[tokio::test]
    async fn chat_converse_wires_temperature_max_tokens_top_p_into_inference_config() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let mut req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        // Pick values that survive the f32 → JSON → f64 round-trip
        // cleanly (powers of 1/2 / 1/4 / 1/8 ...). Avoids brittle
        // `0.7 ≠ 0.6999999881` precision-comparison failures.
        req.temperature = Some(0.5);
        req.max_tokens = Some(128);
        req.top_p = Some(0.75);
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let _ = bridge.chat(&req, &ctx).await;

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        let cfg = body
            .get("inferenceConfig")
            .and_then(|v| v.as_object())
            .expect("inferenceConfig must be set when ChatFormat carries knobs");
        // Bedrock uses camelCase per AWS spec.
        assert_eq!(
            cfg.get("temperature").and_then(|v| v.as_f64()),
            Some(0.5),
            "temperature must propagate; body={body}"
        );
        assert_eq!(
            cfg.get("maxTokens").and_then(|v| v.as_i64()),
            Some(128),
            "maxTokens (camelCase) must propagate; body={body}"
        );
        assert_eq!(
            cfg.get("topP").and_then(|v| v.as_f64()),
            Some(0.75),
            "topP (camelCase) must propagate; body={body}"
        );
    }

    /// Companion to the wires-temperature test: when no knobs are
    /// set, inferenceConfig must be OMITTED from the body — sending
    /// an empty `{}` causes some Bedrock publishers to 400.
    #[tokio::test]
    async fn chat_converse_omits_inference_config_when_no_knobs_set() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        // ChatFormat::new leaves temperature/max_tokens/top_p None.
        let req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let _ = bridge.chat(&req, &ctx).await;

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        assert!(
            body.get("inferenceConfig").is_none(),
            "inferenceConfig must be absent when ChatFormat has no knobs; body={body}"
        );
    }

    #[tokio::test]
    async fn chat_converse_request_body_uses_text_content_block_shape() {
        // Pin the outbound request body shape: Converse expects
        // `messages: [{role, content: [{text: "..."}]}]`. A
        // regression that emitted Anthropic-shape `messages: [{role,
        // content: "..."}]` (string instead of typed block array)
        // would 400 upstream. We use Meta here so the test routes
        // through chat_converse (the Anthropic publisher would route
        // through legacy /invoke and skip the Converse body shape).
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new(
            "my-llama",
            vec![
                ChatMessage::system("you are concise"),
                ChatMessage::user("hi"),
            ],
        );
        let _ = bridge.chat(&req, &ctx).await;

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        // System message must be lifted to top-level `system` array
        // (Converse splits systems out of `messages` per AWS spec).
        let system = body.get("system").and_then(|v| v.as_array()).unwrap();
        assert_eq!(system.len(), 1, "system block must be present; body={body}");
        assert_eq!(
            system[0].get("text").and_then(|v| v.as_str()),
            Some("you are concise")
        );
        // messages[] must use typed content-block shape, NOT Anthropic-
        // style flat string.
        let messages = body.get("messages").and_then(|v| v.as_array()).unwrap();
        assert_eq!(messages.len(), 1);
        let content = messages[0]
            .get("content")
            .and_then(|v| v.as_array())
            .expect("content must be an array of typed blocks");
        assert_eq!(content.len(), 1);
        assert_eq!(
            content[0].get("text").and_then(|v| v.as_str()),
            Some("hi"),
            "content block must carry `text` field; body={body}"
        );
        // Per Bedrock Converse spec, the `model` field is NOT part of
        // the body — model id flows via URL path. The SDK should not
        // emit it.
        assert!(
            body.get("model").is_none(),
            "Converse body must NOT carry top-level `model` field; body={body}"
        );
    }

    // ─── #560 Bedrock Converse tool calling ────────────────────────────
    //
    // OpenAI `tools` / `tool_choice` (carried in ChatFormat.extra) must
    // reach Converse's `toolConfig`, and Converse `toolUse` blocks must
    // come back as OpenAI `tool_calls`. Before #560 the Converse builder
    // never set `toolConfig`, so every non-Anthropic publisher silently
    // dropped tool calling and improvised the call as prose.

    /// Build a tools-bearing request whose `tools` / `tool_choice` land in
    /// `ChatFormat.extra` exactly as an inbound OpenAI request would.
    fn tools_request(tool_choice: serde_json::Value) -> ChatFormat {
        serde_json::from_value(serde_json::json!({
            "model": "my-llama",
            "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"]
                    }
                }
            }],
            "tool_choice": tool_choice,
        }))
        .expect("tools request deserializes")
    }

    /// Capture the outbound Converse body for a tools-bearing request.
    async fn capture_converse_body(req: &ChatFormat) -> serde_json::Value {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;
        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let _ = bridge.chat(req, &ctx).await;
        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        body
    }

    #[tokio::test]
    async fn chat_converse_forwards_tools_and_forced_tool_choice() {
        // Root cause of #560: the Converse builder never set `toolConfig`.
        // Pin that OpenAI `tools` translate to `toolConfig.tools[].toolSpec`
        // (schema verbatim) and a forced `tool_choice` to `toolChoice.tool`.
        let req = tools_request(serde_json::json!({
            "type": "function",
            "function": {"name": "get_weather"}
        }));
        let body = capture_converse_body(&req).await;

        let tool_config = body
            .get("toolConfig")
            .unwrap_or_else(|| panic!("toolConfig must be present; body={body}"));
        let tools = tool_config
            .get("tools")
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("toolConfig.tools must be an array; body={body}"));
        assert_eq!(tools.len(), 1);
        let spec = tools[0]
            .get("toolSpec")
            .unwrap_or_else(|| panic!("tool must be a toolSpec; body={body}"));
        assert_eq!(
            spec.get("name").and_then(|v| v.as_str()),
            Some("get_weather")
        );
        assert_eq!(
            spec.get("description").and_then(|v| v.as_str()),
            Some("Get the current weather for a city.")
        );
        let schema = spec
            .get("inputSchema")
            .and_then(|s| s.get("json"))
            .unwrap_or_else(|| panic!("inputSchema.json must carry the params; body={body}"));
        assert_eq!(schema.get("type").and_then(|v| v.as_str()), Some("object"));
        assert!(
            schema
                .get("properties")
                .and_then(|p| p.get("location"))
                .is_some(),
            "OpenAI parameters JSON Schema must round-trip into inputSchema.json; schema={schema}"
        );
        assert_eq!(
            tool_config
                .get("toolChoice")
                .and_then(|c| c.get("tool"))
                .and_then(|t| t.get("name"))
                .and_then(|v| v.as_str()),
            Some("get_weather"),
            "forced tool_choice must map to toolChoice.tool; body={body}"
        );
    }

    #[tokio::test]
    async fn chat_converse_maps_required_tool_choice_to_any() {
        let body = capture_converse_body(&tools_request(serde_json::json!("required"))).await;
        let tool_config = body.get("toolConfig").unwrap();
        assert!(
            tool_config
                .get("toolChoice")
                .and_then(|c| c.get("any"))
                .is_some(),
            "tool_choice:required must map to toolChoice.any; body={body}"
        );
    }

    #[tokio::test]
    async fn chat_converse_auto_tool_choice_omits_explicit_choice() {
        // "auto" is Converse's default; we send the tools but omit an
        // explicit toolChoice so publishers that only accept the default
        // aren't rejected.
        let body = capture_converse_body(&tools_request(serde_json::json!("auto"))).await;
        let tool_config = body.get("toolConfig").unwrap();
        assert!(
            tool_config.get("tools").is_some(),
            "tools must still be sent"
        );
        assert!(
            tool_config.get("toolChoice").is_none(),
            "auto must omit an explicit toolChoice (Converse default); body={body}"
        );
    }

    #[tokio::test]
    async fn chat_converse_tool_choice_none_sends_no_tool_config() {
        // Converse has no `none`; the only faithful mapping is to send no
        // toolConfig at all so the model answers in prose.
        let body = capture_converse_body(&tools_request(serde_json::json!("none"))).await;
        assert!(
            body.get("toolConfig").is_none(),
            "tool_choice:none must send no toolConfig; body={body}"
        );
    }

    // ─── Structured outputs: chat `response_format` → Bedrock ─────────

    /// The schema shape a caller sends, and the Bedrock spellings of one
    /// Claude model id.
    fn structured_request(schema: serde_json::Value) -> ChatFormat {
        let mut req = ChatFormat::new("my-model", vec![ChatMessage::user("who are you")]);
        req.extra.insert(
            "response_format".into(),
            serde_json::json!({
                "type": "json_schema",
                "json_schema": {"name": "person", "schema": schema, "strict": true},
            }),
        );
        req
    }

    fn person_schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "nickname": {"type": "string"},
            },
            "required": ["name"],
        })
    }

    /// Drive the real dispatch against wiremock and hand back what
    /// reached the wire. `route` is the Bedrock operation suffix
    /// (`invoke`, `converse`, `converse-stream`); the canned reply is
    /// deliberately not a valid one for every route — the request is
    /// captured before the response is decoded.
    async fn capture_bedrock_body(
        model_id: &str,
        route: &str,
        req: &ChatFormat,
        streaming: bool,
    ) -> serde_json::Value {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(format!(r"^/model/.+/{route}$")))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;
        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with(model_id),
            sample_pk_with_secret(valid_secret_json()),
        );
        if streaming {
            let _ = bridge.chat_stream(req, &ctx).await;
        } else {
            let _ = bridge.chat(req, &ctx).await;
        }
        let body = responder.captured_body.lock().unwrap().clone();
        body.unwrap_or_else(|| panic!("no {route} request was captured"))
    }

    #[tokio::test]
    async fn converse_sends_the_callers_temperature_and_top_p_exactly() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let mut req = ChatFormat::new("m", vec![ChatMessage::user("hi")]);
        req.temperature = Some(0.7);
        req.top_p = Some(0.9);
        let _ = bridge.chat(&req, &ctx).await;
        let sent = server.received_requests().await.unwrap();
        let raw = String::from_utf8_lossy(&sent[0].body).into_owned();
        assert!(
            raw.contains(r#""inferenceConfig":{"temperature":0.7,"topP":0.9}"#),
            "{raw}"
        );
    }

    #[test]
    fn every_model_gets_a_structured_output_schema() {
        // Claude, and an ARN naming no publisher, get the Claude-safe
        // sealed schema; every other publisher the caller's schema, closed.
        let req = structured_request(person_schema());
        let mut closed = person_schema();
        closed["additionalProperties"] = false.into();
        for id in [
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "us.anthropic.claude-3-5-sonnet-20240620-v1:0",
            "arn:aws:bedrock:us-east-1:1234:inference-profile/us.anthropic.claude-sonnet-4-5-v1:0",
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcd1234",
        ] {
            let Some(StructuredOutput::Native(schema)) = bedrock_structured_output(&req, id) else {
                panic!("{id}");
            };
            assert_eq!(schema["additionalProperties"], false, "{id}");
        }
        for id in [
            "mistral.mistral-large-3-675b-instruct",
            "qwen.qwen3-vl-235b-a22b",
            "openai.gpt-oss-120b-1:0",
        ] {
            assert_eq!(
                bedrock_structured_output(&req, id),
                Some(StructuredOutput::Native(closed.clone())),
                "{id}"
            );
        }
        // Amazon's and Meta's models take the synthetic tool instead, with
        // the publisher read through a cross-region prefix.
        for (id, forced) in [
            ("amazon.nova-pro-v1:0", true),
            ("us.amazon.nova-2-lite-v1:0", true),
            ("meta.llama3-3-70b-instruct-v1:0", false),
            ("us.meta.llama4-maverick-17b-instruct-v1:0", false),
        ] {
            assert_eq!(
                bedrock_structured_output(&req, id),
                Some(StructuredOutput::Tool {
                    schema: person_schema(),
                    forced
                }),
                "{id}"
            );
        }
    }

    #[tokio::test]
    async fn invoke_path_carries_the_schema_in_output_config_for_every_claude() {
        // Claude on Bedrock answers non-streaming over the Anthropic
        // Messages wire at /invoke, whose native control is
        // `output_config.format` — AWS documents it on that route.
        for id in [
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "anthropic.claude-3-5-sonnet-20240620-v1:0",
        ] {
            let body =
                capture_bedrock_body(id, "invoke", &structured_request(person_schema()), false)
                    .await;
            let format = &body["output_config"]["format"];
            assert_eq!(format["type"], "json_schema", "{id}");
            assert_eq!(format["schema"]["additionalProperties"], false);
            // A caller's optional property stays optional.
            assert_eq!(format["schema"]["required"], serde_json::json!(["name"]));
            assert!(body.get("response_format").is_none(), "body={body}");
            assert!(body.get("tools").is_none(), "body={body}");
            assert!(body.get("tool_choice").is_none(), "body={body}");
        }
    }

    #[tokio::test]
    async fn a_messages_request_to_bedrock_claude_keeps_its_optional_properties() {
        // The `/v1/messages` inbound translation used to apply OpenAI
        // strict mode's all-required promotion before any bridge saw the
        // request, which made a caller's optional property mandatory on
        // this edge. The promotion now happens at the OpenAI edge only.
        let mut extra = serde_json::json!({
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "nickname": {"type": "string"},
                        },
                        "required": ["name"],
                    },
                }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        aisix_provider_anthropic::wire::translate_extras_to_openai_shape(
            &mut extra,
            aisix_core::MappedEffort::AsWritten,
        );
        let mut req = ChatFormat::new("my-model", vec![ChatMessage::user("who are you")]);
        req.extra = extra;

        let body = capture_bedrock_body(
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "invoke",
            &req,
            false,
        )
        .await;
        let schema = &body["output_config"]["format"]["schema"];
        assert_eq!(schema["required"], serde_json::json!(["name"]));
        // Sealing still happens — Bedrock rejects an open object.
        assert_eq!(schema["additionalProperties"], false);
    }

    #[tokio::test]
    async fn converse_stream_carries_the_schema_as_a_json_string_in_output_config() {
        // Streaming goes through Converse for every publisher, and
        // Converse takes the schema as a STRING, not as an object.
        let body = capture_bedrock_body(
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "converse-stream",
            &structured_request(person_schema()),
            true,
        )
        .await;
        let text_format = &body["outputConfig"]["textFormat"];
        assert_eq!(text_format["type"], "json_schema");
        let definition = &text_format["structure"]["jsonSchema"];
        // The caller's own schema name, so a compilation error quotes
        // something they recognise.
        assert_eq!(definition["name"], "person");
        let schema: serde_json::Value = serde_json::from_str(
            definition["schema"]
                .as_str()
                .expect("schema is a JSON string"),
        )
        .expect("schema string parses back");
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["required"], serde_json::json!(["name"]));
        assert!(body.get("toolConfig").is_none(), "body={body}");
    }

    #[tokio::test]
    async fn converse_output_config_carries_the_narrowed_schema() {
        // Bedrock documents the same unsupported-keyword set as
        // Anthropic for its structured outputs, so what goes into the
        // `outputConfig` string has already been narrowed.
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"name": {"type": "string", "maxLength": 20}},
        });
        let mut req = structured_request(schema);
        req.stream = Some(true);
        let body = capture_bedrock_body(
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "converse-stream",
            &req,
            true,
        )
        .await;
        let sent: serde_json::Value = serde_json::from_str(
            body["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert!(sent["properties"]["name"].get("maxLength").is_none());
        assert_eq!(sent["properties"]["name"]["description"], "maxLength: 20");
    }

    #[tokio::test]
    async fn other_publishers_get_the_schema_in_converse_output_config() {
        for model in [
            "qwen.qwen3-next-80b-a3b",
            "mistral.mistral-large-3-675b-instruct",
            "openai.gpt-oss-120b-1:0",
        ] {
            let body = capture_bedrock_body(
                model,
                "converse",
                &structured_request(person_schema()),
                false,
            )
            .await;
            let definition = &body["outputConfig"]["textFormat"]["structure"]["jsonSchema"];
            // Another publisher gets the caller's schema closed, not
            // Claude's subset.
            let schema: serde_json::Value =
                serde_json::from_str(definition["schema"].as_str().unwrap()).unwrap();
            let mut closed = person_schema();
            closed["additionalProperties"] = false.into();
            assert_eq!(schema, closed, "{model}");
            assert!(body.get("toolConfig").is_none(), "{model}: {body}");
        }
    }

    #[tokio::test]
    async fn amazon_and_meta_get_the_schema_as_a_synthetic_tool() {
        for (model, forced) in [
            ("us.amazon.nova-lite-v1:0", true),
            ("meta.llama3-3-70b-instruct-v1:0", false),
        ] {
            for (path, stream) in [("converse", false), ("converse", true)] {
                let mut req = structured_request(person_schema());
                req.stream = Some(stream);
                let body = capture_bedrock_body(model, path, &req, stream).await;
                assert!(body.get("outputConfig").is_none(), "{model}: {body}");
                let tools = body["toolConfig"]["tools"].as_array().unwrap();
                assert_eq!(tools.len(), 1, "{model}: {body}");
                assert_eq!(tools[0]["toolSpec"]["name"], JSON_TOOL_NAME);
                assert_eq!(tools[0]["toolSpec"]["inputSchema"]["json"], person_schema());
                assert_eq!(
                    body["toolConfig"].get("toolChoice"),
                    forced
                        .then(|| serde_json::json!({"tool": {"name": JSON_TOOL_NAME}}))
                        .as_ref(),
                    "{model}: {body}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_strict_response_format_leaves_strict_off_the_synthetic_tool() {
        let mut req = structured_request(person_schema());
        req.extra["response_format"]["json_schema"]["strict"] = true.into();
        req.extra.insert(
            "tools".into(),
            serde_json::json!([{
                "type": "function",
                "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object"}},
            }]),
        );
        for model in ["amazon.nova-pro-v1:0", "meta.llama3-3-70b-instruct-v1:0"] {
            let body = capture_bedrock_body(model, "converse", &req, false).await;
            let tools = body["toolConfig"]["tools"].as_array().unwrap();
            assert_eq!(tools[0]["toolSpec"]["strict"], true, "{model}: {body}");
            assert_eq!(tools[1]["toolSpec"]["name"], JSON_TOOL_NAME);
            assert!(
                tools[1]["toolSpec"].get("strict").is_none(),
                "{model}: {body}"
            );
        }
    }

    #[tokio::test]
    async fn the_synthetic_tool_yields_to_the_callers_tools_and_choice() {
        let mut req = structured_request(person_schema());
        req.extra.insert(
            "tools".into(),
            serde_json::json!([{
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}},
            }]),
        );
        req.extra.insert(
            "tool_choice".into(),
            serde_json::json!({"type": "function", "function": {"name": "get_weather"}}),
        );
        let body = capture_bedrock_body("amazon.nova-pro-v1:0", "converse", &req, false).await;
        let tools = body["toolConfig"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["toolSpec"]["name"], "get_weather");
        assert_eq!(tools[1]["toolSpec"]["name"], JSON_TOOL_NAME);
        assert_eq!(
            body["toolConfig"]["toolChoice"]["tool"]["name"],
            "get_weather"
        );

        // "none" sends the synthetic tool alone, unforced.
        req.extra.insert("tool_choice".into(), "none".into());
        let body = capture_bedrock_body("amazon.nova-pro-v1:0", "converse", &req, false).await;
        let tools = body["toolConfig"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1, "{body}");
        assert_eq!(tools[0]["toolSpec"]["name"], JSON_TOOL_NAME);
        assert!(body["toolConfig"].get("toolChoice").is_none(), "{body}");
    }

    #[tokio::test]
    async fn converse_offers_only_the_tools_an_allowed_tools_choice_names() {
        let function =
            |name: &str| serde_json::json!({"type": "function", "function": {"name": name}});
        let mut req = ChatFormat::new("my-model", vec![ChatMessage::user("hi")]);
        req.extra.insert(
            "tools".into(),
            serde_json::json!([function("a"), function("b")]),
        );
        req.extra.insert(
            "tool_choice".into(),
            serde_json::json!({"type": "allowed_tools",
                "allowed_tools": {"mode": "required", "tools": [function("b")]}}),
        );
        let body = capture_bedrock_body("amazon.nova-pro-v1:0", "converse", &req, false).await;
        let tools = body["toolConfig"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1, "{body}");
        assert_eq!(tools[0]["toolSpec"]["name"], "b");
        assert!(body["toolConfig"]["toolChoice"]["any"].is_object());
    }

    /// Converse documents a tool result's `status` for Claude and Nova.
    #[tokio::test]
    async fn converse_marks_a_failed_tool_result_where_the_publisher_reads_it() {
        for (model, status) in [
            ("amazon.nova-pro-v1:0", Some("error")),
            ("mistral.mistral-large-3-675b-instruct", None),
        ] {
            let mut req: ChatFormat = serde_json::from_value(serde_json::json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": null, "tool_calls": [
                        {"id": "call_1", "type": "function",
                         "function": {"name": "get_weather", "arguments": "{}"}}
                    ]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "boom"}
                ]
            }))
            .unwrap();
            req.failed_tool_results = vec![2];
            req.extra.insert(
                "tools".into(),
                serde_json::json!([{"type": "function", "function": {"name": "get_weather"}}]),
            );
            let body = capture_bedrock_body(model, "converse", &req, false).await;
            let result = &body["messages"][2]["content"][0]["toolResult"];
            assert_eq!(result["toolUseId"], "call_1", "{body}");
            assert_eq!(result["status"].as_str(), status, "{model}");
        }
    }

    #[tokio::test]
    async fn converse_structured_output_leaves_the_callers_tools_and_choice_alone() {
        let mut req = structured_request(person_schema());
        req.extra.insert(
            "tools".into(),
            serde_json::json!([{
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}},
            }]),
        );
        req.extra.insert(
            "tool_choice".into(),
            serde_json::json!({"type": "function", "function": {"name": "get_weather"}}),
        );
        let body = capture_bedrock_body(
            "mistral.mistral-large-3-675b-instruct",
            "converse",
            &req,
            false,
        )
        .await;
        let tools = body["toolConfig"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["toolSpec"]["name"], "get_weather");
        assert_eq!(
            body["toolConfig"]["toolChoice"]["tool"]["name"],
            "get_weather"
        );
        assert!(body["outputConfig"]["textFormat"].is_object(), "{body}");

        // "none" still sends no tools at all.
        req.extra.insert("tool_choice".into(), "none".into());
        let body = capture_bedrock_body(
            "mistral.mistral-large-3-675b-instruct",
            "converse",
            &req,
            false,
        )
        .await;
        assert!(body.get("toolConfig").is_none(), "body={body}");
        assert!(body["outputConfig"]["textFormat"].is_object(), "{body}");
    }

    #[tokio::test]
    async fn a_thinking_display_bedrock_refuses_is_dropped_on_both_chat_paths() {
        let claude = "anthropic.claude-sonnet-4-5-20250929-v1:0";
        for (display, kept) in [("updates", false), ("summarized", true)] {
            let mut req = ChatFormat::new("my-model", vec![ChatMessage::user("hi")]);
            req.max_tokens = Some(4096);
            req.extra.insert(
                "thinking".into(),
                serde_json::json!({"type": "enabled", "budget_tokens": 2048, "display": display}),
            );
            let invoke = capture_bedrock_body(claude, "invoke", &req, false).await;
            let converse = capture_bedrock_body(claude, "converse-stream", &req, true).await;
            for thinking in [
                &invoke["thinking"],
                &converse["additionalModelRequestFields"]["thinking"],
            ] {
                assert_eq!(
                    thinking["budget_tokens"], 2048,
                    "{display}: {invoke} {converse}"
                );
                assert_eq!(
                    thinking.get("display").is_some(),
                    kept,
                    "{display}: {invoke} {converse}"
                );
            }
        }
    }

    #[tokio::test]
    async fn json_object_without_a_schema_emits_nothing_on_either_bedrock_path() {
        let mut req = ChatFormat::new("my-model", vec![ChatMessage::user("hi")]);
        req.extra.insert(
            "response_format".into(),
            serde_json::json!({"type": "json_object"}),
        );
        let invoke = capture_bedrock_body(
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "invoke",
            &req,
            false,
        )
        .await;
        assert!(invoke.get("output_config").is_none(), "body={invoke}");
        assert!(invoke.get("tools").is_none(), "body={invoke}");
        assert!(invoke.get("response_format").is_none(), "body={invoke}");

        let converse = capture_bedrock_body("amazon.nova-pro-v1:0", "converse", &req, false).await;
        assert!(converse.get("outputConfig").is_none(), "body={converse}");
        assert!(converse.get("toolConfig").is_none(), "body={converse}");
    }

    #[tokio::test]
    async fn chat_converse_translates_tool_use_response_to_tool_calls() {
        // The other half of #560: a Converse `toolUse` content block must
        // surface as an OpenAI `tool_calls` entry with `arguments` as a
        // JSON-encoded STRING, and `content: null` when there's no prose.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"message": {"role": "assistant", "content": [
                    {"toolUse": {
                        "toolUseId": "tooluse_abc",
                        "name": "get_weather",
                        "input": {"location": "Paris"}
                    }}
                ]}},
                "stopReason": "tool_use",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                "metrics": {"latencyMs": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-llama", vec![ChatMessage::user("weather in Paris?")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();

        assert_eq!(chat.finish_reason, FinishReason::ToolCalls);
        let tool_calls = chat
            .message
            .extra
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .expect("tool_calls must be present");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(
            tool_calls[0].get("id").and_then(|v| v.as_str()),
            Some("tooluse_abc")
        );
        assert_eq!(
            tool_calls[0].get("type").and_then(|v| v.as_str()),
            Some("function")
        );
        assert_eq!(
            tool_calls[0]
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str()),
            Some("get_weather")
        );
        let arguments = tool_calls[0]
            .get("function")
            .and_then(|f| f.get("arguments"))
            .and_then(|v| v.as_str())
            .expect("arguments MUST be a JSON-encoded STRING per the OpenAI spec");
        let parsed: serde_json::Value =
            serde_json::from_str(arguments).expect("arguments string must itself be valid JSON");
        assert_eq!(
            parsed.get("location").and_then(|v| v.as_str()),
            Some("Paris")
        );
        assert!(
            chat.message.content.is_none(),
            "content must be null alongside tool_calls when there is no prose"
        );
    }

    /// AISIX-Cloud#1404: Converse reports prompt-cache tokens as
    /// counters SEPARATE from `inputTokens` — the Anthropic accounting
    /// shape — so they must land on the Anthropic-shape `UsageStats`
    /// fields and leave `inputTokens` alone. Before this mapping the
    /// bridge discarded them, and every Bedrock prompt-cache series read
    /// as a permanent zero.
    #[tokio::test]
    async fn chat_converse_maps_prompt_cache_tokens_beside_the_input_count() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"message": {"role": "assistant", "content": [{"text": "cached"}]}},
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": 40,
                    "outputTokens": 11,
                    "totalTokens": 51,
                    "cacheReadInputTokens": 800,
                    "cacheWriteInputTokens": 200,
                    "cacheDetails": [
                        {"ttl": "5m", "inputTokens": 50},
                        {"ttl": "1h", "inputTokens": 150}
                    ]
                },
                "serviceTier": {"type": "priority"},
                "metrics": {"latencyMs": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        // Nova rather than Claude: Anthropic-on-Bedrock dispatches
        // through the legacy `/invoke` path, so Converse is only
        // reachable with a publisher `chat()` routes there.
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("amazon.nova-lite-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-nova", vec![ChatMessage::user("cached prompt")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();

        assert_eq!(chat.usage.cache_read_tokens, 800);
        assert_eq!(chat.usage.cache_creation_tokens, 200);
        assert_eq!(
            chat.usage.cache_creation_ttl,
            aisix_gateway::CacheCreationTtl {
                cache_creation_5m_tokens: Some(50),
                cache_creation_1h_tokens: Some(150),
                ..aisix_gateway::CacheCreationTtl::NONE
            }
        );
        assert_eq!(
            chat.service_tier,
            Some(ServiceTier::Native("priority".into()))
        );
        // The upstream's own input and total counts pass through
        // untouched — the cache counters sit beside them, and adding
        // them in here would double-count against the gateway's
        // cache-inclusive total.
        assert_eq!(chat.usage.prompt_tokens, 40);
        assert_eq!(chat.usage.total_tokens, 51);
        // Bedrock reports no OpenAI-shape cached subset.
        assert_eq!(chat.usage.cached_prompt_tokens, 0);

        // …and because they sit beside `inputTokens`, a client asking in
        // OpenAI accounting must be told the full 1040 input, not the 40
        // (AISIX-Cloud#1447). Converse's own `totalTokens` excludes the
        // cache entirely, which is why the client-facing total is
        // recomputed rather than echoed.
        assert_eq!(chat.usage.openai_prompt_tokens(), 1040);
        assert_eq!(chat.usage.openai_cached_tokens(), 800);
        assert_eq!(chat.usage.openai_total_tokens(), 1051);
        assert_eq!(chat.usage.anthropic_input_tokens(), 40);
    }

    /// Claude on Bedrock dispatches through the legacy `/invoke` path,
    /// not Converse, so that is where Bedrock prompt-cache traffic
    /// actually lands today. The Anthropic wire decoder already carries
    /// the two counters; this pins that they survive the Bedrock
    /// envelope rather than being dropped on the way through.
    #[tokio::test]
    async fn chat_invoke_anthropic_carries_prompt_cache_tokens() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_bedrock_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-haiku-20241022",
                "content": [{"type": "text", "text": "cached"}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 40,
                    "output_tokens": 11,
                    "cache_read_input_tokens": 800,
                    "cache_creation_input_tokens": 200,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 0,
                        "ephemeral_1h_input_tokens": 200
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-haiku-20241022-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let chat = bridge
            .chat(
                &ChatFormat::new("my-claude", vec![ChatMessage::user("cached prompt")]),
                &ctx,
            )
            .await
            .unwrap();

        assert_eq!(chat.usage.cache_read_tokens, 800);
        assert_eq!(chat.usage.cache_creation_tokens, 200);
        assert_eq!(
            chat.usage.cache_creation_ttl,
            aisix_gateway::CacheCreationTtl {
                cache_creation_5m_tokens: Some(0),
                cache_creation_1h_tokens: Some(200),
                ..aisix_gateway::CacheCreationTtl::NONE
            }
        );
        assert_eq!(chat.usage.prompt_tokens, 40);
        // The cache-inclusive total folds them in (#906), and the
        // OpenAI-shape subset stays empty.
        assert_eq!(chat.usage.total_tokens, 40 + 11 + 800 + 200);
        assert_eq!(chat.usage.cached_prompt_tokens, 0);
    }

    /// A model or region without prompt caching omits both fields, which
    /// must read as zero rather than as an inferred value.
    #[tokio::test]
    async fn chat_converse_without_cache_fields_reports_no_cache_tokens() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 5, "outputTokens": 4, "totalTokens": 9},
                "metrics": {"latencyMs": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("amazon.nova-lite-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let chat = bridge
            .chat(
                &ChatFormat::new("my-nova", vec![ChatMessage::user("hi")]),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(chat.usage.cache_read_tokens, 0);
        assert_eq!(chat.usage.cache_creation_tokens, 0);
        assert!(chat.usage.cache_creation_ttl.is_empty());
    }

    /// A replayed turn that holds only `reasoning_content` is skipped
    /// rather than sent as a blank text block, which leaves the history
    /// alternating the way Converse requires.
    #[test]
    fn build_converse_inputs_skips_a_reasoning_only_assistant_turn() {
        let req: ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather in Paris?"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "15C"},
                {"role": "assistant", "content": null, "reasoning_content": "it is mild"},
                {"role": "assistant", "content": "15C in Paris."}
            ]
        }))
        .unwrap();
        let (_systems, messages) =
            build_converse_inputs(&req, None, &FetchedMedia::default(), None, false).unwrap();
        let roles: Vec<ConversationRole> = messages.iter().map(|m| m.role().clone()).collect();
        assert_eq!(
            roles,
            [
                ConversationRole::User,
                ConversationRole::Assistant,
                ConversationRole::User,
                ConversationRole::Assistant,
            ]
        );
        assert!(matches!(
            messages[3].content(),
            [ContentBlock::Text(t)] if t == "15C in Paris."
        ));
    }

    /// Converse rejects a blank text block: blank text beside something
    /// else is dropped, an empty assistant turn is skipped, and a turn that
    /// only refused is sent as the refusal.
    #[test]
    fn build_converse_inputs_sends_no_blank_text() {
        let req: ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": " "},
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": null, "refusal": "I can't."},
                {"role": "user", "content": "q3"},
                {"role": "assistant", "content": "\n\n", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "done"}
            ]
        }))
        .unwrap();
        let (_systems, messages) =
            build_converse_inputs(&req, None, &FetchedMedia::default(), None, false).unwrap();
        let texts: Vec<Vec<&str>> = messages
            .iter()
            .map(|m| {
                m.content()
                    .iter()
                    .map(|block| match block {
                        ContentBlock::Text(t) => t.as_str(),
                        ContentBlock::ToolUse(_) => "<tool use>",
                        ContentBlock::ToolResult(_) => "<tool result>",
                        other => panic!("{other:?}"),
                    })
                    .collect()
            })
            .collect();
        assert_eq!(
            texts,
            [
                vec!["q1", "q2"],
                vec!["I can't."],
                vec!["q3"],
                vec!["<tool use>"],
                vec!["<tool result>"],
            ]
        );
    }

    /// Blank text goes with the checkpoint that marked it, wherever in a run
    /// of same-role messages it sits; a run that is blank throughout stays.
    #[test]
    fn merged_turns_drop_blank_text_with_its_checkpoint() {
        let text = |t: &str| ContentBlock::Text(t.to_owned());
        let checkpoint = || {
            ContentBlock::CachePoint(
                CachePointBlock::builder()
                    .r#type(CachePointType::Default)
                    .build()
                    .unwrap(),
            )
        };
        let turn = |role: ConversationRole, blocks: Vec<ContentBlock>| {
            BedrockMessage::builder()
                .role(role)
                .set_content(Some(blocks))
                .build()
                .unwrap()
        };
        let merged = merge_consecutive_roles(vec![
            turn(ConversationRole::User, vec![text(" "), checkpoint()]),
            turn(ConversationRole::User, vec![text("a"), checkpoint()]),
            turn(ConversationRole::User, vec![text(""), checkpoint()]),
            turn(ConversationRole::User, vec![text("b")]),
            turn(ConversationRole::Assistant, vec![text(" ")]),
            turn(ConversationRole::Assistant, vec![text("")]),
        ]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].content, [text("a"), checkpoint(), text("b")]);
        assert_eq!(merged[1].content, [text(" "), text("")]);
    }

    /// Headroom decides on the projection alone, so it has to say that Claude
    /// thinks and which blocks it signed.
    #[test]
    fn the_headroom_projection_shows_claude_s_thinking() {
        let parts = |content: Vec<ContentBlock>, additional: serde_json::Value| ConverseParts {
            systems: Vec::new(),
            messages: vec![BedrockMessage::builder()
                .role(ConversationRole::Assistant)
                .set_content(Some(content))
                .build()
                .unwrap()],
            inference: None,
            additional: Some(json_to_document(&additional)),
            sampling: Default::default(),
        };
        let shown = parts(
            vec![
                ContentBlock::ReasoningContent(ReasoningContentBlock::ReasoningText(
                    ReasoningTextBlock::builder()
                        .text("t")
                        .signature("s")
                        .build()
                        .unwrap(),
                )),
                ContentBlock::ReasoningContent(ReasoningContentBlock::RedactedContent(Blob::new(
                    b"d",
                ))),
                ContentBlock::Text("a".into()),
            ],
            serde_json::json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
        )
        .headroom_projection();
        assert_eq!(
            shown,
            serde_json::json!({
                "messages": [{"role": "assistant", "content": [
                    {"reasoningContent": {"reasoningText": {"signature": "s"}}},
                    {"reasoningContent": {"redactedContent": ""}},
                    {"text": "a"},
                ]}],
                "additionalModelRequestFields": {"thinking": {"type": "enabled"}},
            })
        );
    }

    /// The same skip for a turn whose only payload is reasoning content
    /// parts (Mistral `thinking`, Databricks `reasoning`).
    #[test]
    fn build_converse_inputs_skips_a_reasoning_parts_only_assistant_turn() {
        for parts in [
            serde_json::json!([{"type": "thinking", "thinking": [{"type": "text", "text": "t"}]}]),
            serde_json::json!([{"type": "thinking", "thinking": "t", "signature": "s"}]),
            serde_json::json!([{"type": "reasoning",
                "summary": [{"type": "summary_text", "text": "t", "signature": "s"}]}]),
        ] {
            let req: ChatFormat = serde_json::from_value(serde_json::json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": parts.clone()},
                    {"role": "assistant", "content": "a"}
                ]
            }))
            .unwrap();
            let (_systems, messages) =
                build_converse_inputs(&req, None, &FetchedMedia::default(), None, false).unwrap();
            let roles: Vec<ConversationRole> = messages.iter().map(|m| m.role().clone()).collect();
            assert_eq!(
                roles,
                [ConversationRole::User, ConversationRole::Assistant],
                "{parts}"
            );
            assert!(matches!(
                messages[1].content(),
                [ContentBlock::Text(t)] if t == "a"
            ));
        }
    }

    #[test]
    fn build_converse_inputs_lifts_developer_to_system_blocks() {
        let req = ChatFormat::new(
            "m",
            vec![
                ChatMessage::developer("follow application instructions"),
                ChatMessage::user("hello"),
            ],
        );

        let (systems, messages) =
            build_converse_inputs(&req, None, &FetchedMedia::default(), None, false).unwrap();
        assert_eq!(systems.len(), 1);
        assert_eq!(
            systems[0],
            SystemContentBlock::Text("follow application instructions".into())
        );
        assert_eq!(messages.len(), 1);
        assert_eq!(*messages[0].role(), ConversationRole::User);
    }

    #[test]
    fn build_converse_inputs_translates_tool_history_and_coalesces_results() {
        // Multi-turn replay: an assistant `tool_calls` history entry must
        // become `toolUse` blocks, and consecutive `role:"tool"` results
        // (parallel calls) must coalesce into ONE Converse user message.
        let req: ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather in Paris and Tokyo?"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}},
                    {"id": "call_2", "type": "function",
                     "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "15C"},
                {"role": "tool", "tool_call_id": "call_2", "content": "20C"}
            ]
        }))
        .unwrap();

        let (systems, messages) =
            build_converse_inputs(&req, None, &FetchedMedia::default(), None, false).unwrap();
        assert!(systems.is_empty());
        // user → assistant(2× toolUse) → user(2× toolResult, coalesced)
        assert_eq!(
            messages.len(),
            3,
            "two consecutive tool results must coalesce into one user message"
        );

        assert_eq!(*messages[1].role(), ConversationRole::Assistant);
        let tool_uses: Vec<_> = messages[1]
            .content()
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolUse(tu) => Some(tu),
                _ => None,
            })
            .collect();
        assert_eq!(
            tool_uses.len(),
            2,
            "both tool_calls must become toolUse blocks"
        );
        assert_eq!(tool_uses[0].tool_use_id(), "call_1");
        assert_eq!(tool_uses[0].name(), "get_weather");

        assert_eq!(*messages[2].role(), ConversationRole::User);
        let results: Vec<_> = messages[2]
            .content()
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolResult(tr) => Some(tr),
                _ => None,
            })
            .collect();
        assert_eq!(
            results.len(),
            2,
            "both tool results must share ONE user message"
        );
        assert_eq!(results[0].tool_use_id(), "call_1");
        assert_eq!(results[1].tool_use_id(), "call_2");
    }

    #[test]
    fn converse_stream_metadata_reports_the_served_tier() {
        use aws_sdk_bedrockruntime::types::{
            ConverseStreamMetadataEvent, ServiceTier as SdkTier, ServiceTierType, TokenUsage,
        };
        let mut state = ConverseStreamState::default();
        let usage = || {
            TokenUsage::builder()
                .input_tokens(3)
                .output_tokens(1)
                .total_tokens(4)
                .build()
                .unwrap()
        };
        let meta = |tier: Option<ServiceTierType>, with_usage: bool| {
            ConverseStreamOutput::Metadata(
                ConverseStreamMetadataEvent::builder()
                    .set_usage(with_usage.then(usage))
                    .set_service_tier(tier.map(|t| SdkTier::builder().r#type(t).build().unwrap()))
                    .build(),
            )
        };
        let chunks = emit_converse_chunk(meta(Some(ServiceTierType::Flex), true), "m", &mut state);
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            chunks[0].service_tier,
            Some(ServiceTier::Native("flex".into()))
        );
        assert_eq!(chunks[0].usage.as_ref().unwrap().prompt_tokens, 3);
        // A value this SDK release does not model keeps its raw string.
        let chunks = emit_converse_chunk(
            meta(Some(ServiceTierType::from("turbo")), true),
            "m",
            &mut state,
        );
        assert_eq!(
            chunks[0].service_tier,
            Some(ServiceTier::Native("turbo".into()))
        );
        assert_eq!(
            emit_converse_chunk(meta(None, true), "m", &mut state)[0].service_tier,
            None
        );
        // No usage, no chunk: nothing trails the finish frame.
        assert!(
            emit_converse_chunk(meta(Some(ServiceTierType::Flex), false), "m", &mut state)
                .is_empty()
        );
    }

    #[test]
    fn emit_converse_chunk_streams_tool_call_deltas() {
        use aws_sdk_bedrockruntime::types::{
            ContentBlockDeltaEvent, ContentBlockStartEvent, ToolUseBlockDelta, ToolUseBlockStart,
        };
        let mut state = ConverseStreamState::default();

        // A tool-use block opens at contentBlockIndex 0.
        let start = ConverseStreamOutput::ContentBlockStart(
            ContentBlockStartEvent::builder()
                .content_block_index(0)
                .start(ContentBlockStart::ToolUse(
                    ToolUseBlockStart::builder()
                        .tool_use_id("tooluse_1")
                        .name("get_weather")
                        .build()
                        .unwrap(),
                ))
                .build()
                .unwrap(),
        );
        let chunks = emit_converse_chunk(start, "m", &mut state);
        assert_eq!(chunks.len(), 1);
        let call = &chunks[0].delta.tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.get("index").and_then(|v| v.as_i64()), Some(0));
        assert_eq!(call.get("id").and_then(|v| v.as_str()), Some("tooluse_1"));
        assert_eq!(call.get("type").and_then(|v| v.as_str()), Some("function"));
        assert_eq!(
            call.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str()),
            Some("get_weather")
        );

        // Arguments stream in via a ToolUse delta on the same block index.
        let delta = ConverseStreamOutput::ContentBlockDelta(
            ContentBlockDeltaEvent::builder()
                .content_block_index(0)
                .delta(ContentBlockDelta::ToolUse(
                    ToolUseBlockDelta::builder()
                        .input("{\"location\":\"Paris\"}")
                        .build()
                        .unwrap(),
                ))
                .build()
                .unwrap(),
        );
        let chunks = emit_converse_chunk(delta, "m", &mut state);
        assert_eq!(chunks.len(), 1);
        let call = &chunks[0].delta.tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.get("index").and_then(|v| v.as_i64()), Some(0));
        assert!(
            call.get("id").is_none(),
            "an arguments-continuation chunk carries no id/type"
        );
        assert_eq!(
            call.get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|v| v.as_str()),
            Some("{\"location\":\"Paris\"}")
        );
    }

    #[test]
    fn emit_converse_chunk_streams_reasoning_text_and_keeps_the_opaque_parts_as_state() {
        use aws_sdk_bedrockruntime::types::ContentBlockDeltaEvent;
        let mut state = ConverseStreamState {
            origin: Some(ReasoningOrigin::new(Publisher::Claude, "pk")),
            ..ConverseStreamState::default()
        };
        let mut reasoning = |index: i32, delta: ReasoningContentBlockDelta| {
            let event = ConverseStreamOutput::ContentBlockDelta(
                ContentBlockDeltaEvent::builder()
                    .content_block_index(index)
                    .delta(ContentBlockDelta::ReasoningContent(delta))
                    .build()
                    .unwrap(),
            );
            emit_converse_chunk(event, "m", &mut state)
                .into_iter()
                .map(|c| (c.delta.reasoning_content, c.delta.reasoning_blocks))
                .collect::<Vec<_>>()
        };
        let thinking = |text: &str, signature: Option<&str>| ReasoningBlock::Thinking {
            text: text.into(),
            signature: signature.map(Into::into),
        };
        let item = |index: u32, block: ReasoningBlock| ReasoningDelta {
            index,
            item: ReasoningItem {
                origin: ReasoningOrigin::new(Publisher::Claude, "pk"),
                block,
            },
        };
        assert_eq!(
            reasoning(0, ReasoningContentBlockDelta::Text("17 * 23".into())),
            [(
                Some("17 * 23".into()),
                vec![item(0, thinking("17 * 23", None))]
            )]
        );
        assert!(reasoning(0, ReasoningContentBlockDelta::Text(String::new())).is_empty());
        assert_eq!(
            reasoning(0, ReasoningContentBlockDelta::Signature("sig".into())),
            [(None, vec![item(0, thinking("", Some("sig")))])]
        );
        assert_eq!(
            reasoning(
                1,
                ReasoningContentBlockDelta::RedactedContent(Blob::new(b"opaque".to_vec()))
            ),
            [(
                None,
                vec![item(
                    1,
                    ReasoningBlock::Redacted {
                        data: "opaque".into()
                    }
                )]
            )]
        );
        // A second reasoning block starts on its own line, as the blocks
        // of a non-streamed reply are joined; its state keeps the text.
        assert_eq!(
            reasoning(2, ReasoningContentBlockDelta::Text("again".into())),
            [(
                Some("\nagain".into()),
                vec![item(2, thinking("again", None))]
            )]
        );
    }

    #[test]
    fn emit_converse_chunk_tool_call_index_is_dense_despite_leading_text() {
        // The headline streaming claim: a leading text block (contentBlockIndex
        // 0) must NOT shift the first tool call's OpenAI index, and parallel
        // tool calls must get dense 0-based indices (0, 1) — not their raw
        // Converse block indices (1, 2).
        use aws_sdk_bedrockruntime::types::{
            ContentBlockDeltaEvent, ContentBlockStartEvent, ToolUseBlockDelta, ToolUseBlockStart,
        };
        let mut state = ConverseStreamState::default();

        // A text block streams first at contentBlockIndex 0.
        let text = ConverseStreamOutput::ContentBlockDelta(
            ContentBlockDeltaEvent::builder()
                .content_block_index(0)
                .delta(ContentBlockDelta::Text("Let me check. ".to_string()))
                .build()
                .unwrap(),
        );
        let chunks = emit_converse_chunk(text, "m", &mut state);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].delta.content.as_deref(), Some("Let me check. "));

        // Two tool-use blocks open at contentBlockIndex 1 and 2.
        let mut open_indices = Vec::new();
        for (block_index, id) in [(1, "tu_a"), (2, "tu_b")] {
            let start = ConverseStreamOutput::ContentBlockStart(
                ContentBlockStartEvent::builder()
                    .content_block_index(block_index)
                    .start(ContentBlockStart::ToolUse(
                        ToolUseBlockStart::builder()
                            .tool_use_id(id)
                            .name("get_weather")
                            .build()
                            .unwrap(),
                    ))
                    .build()
                    .unwrap(),
            );
            let chunks = emit_converse_chunk(start, "m", &mut state);
            open_indices.push(
                chunks[0].delta.tool_calls.as_ref().unwrap()[0]["index"]
                    .as_i64()
                    .unwrap(),
            );
        }
        assert_eq!(
            open_indices,
            vec![0, 1],
            "tool calls must get dense 0-based indices despite the leading text block at index 0"
        );

        // An arguments fragment on block 2 must correlate to dense index 1.
        let frag = ConverseStreamOutput::ContentBlockDelta(
            ContentBlockDeltaEvent::builder()
                .content_block_index(2)
                .delta(ContentBlockDelta::ToolUse(
                    ToolUseBlockDelta::builder().input("{}").build().unwrap(),
                ))
                .build()
                .unwrap(),
        );
        let chunks = emit_converse_chunk(frag, "m", &mut state);
        assert_eq!(
            chunks[0].delta.tool_calls.as_ref().unwrap()[0]["index"].as_i64(),
            Some(1),
            "the second tool call's argument fragments must carry dense index 1"
        );
    }

    #[tokio::test]
    async fn chat_converse_preserves_prose_alongside_tool_calls() {
        // When a Converse response carries BOTH a text block and a toolUse
        // block, the assistant `content` must be preserved (non-null)
        // alongside tool_calls — the OpenAI prose-plus-tool_calls shape.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"message": {"role": "assistant", "content": [
                    {"text": "On it."},
                    {"toolUse": {
                        "toolUseId": "tu_1",
                        "name": "get_weather",
                        "input": {"location": "Paris"}
                    }}
                ]}},
                "stopReason": "tool_use",
                "usage": {"inputTokens": 9, "outputTokens": 4, "totalTokens": 13},
                "metrics": {"latencyMs": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new("my-llama", vec![ChatMessage::user("weather in Paris?")]);
        let chat = bridge.chat(&req, &ctx).await.unwrap();

        assert_eq!(
            chat.message.content.as_deref(),
            Some("On it."),
            "prose must be preserved as content when tool_calls are also present"
        );
        let tool_calls = chat
            .message
            .extra
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .expect("tool_calls must be present");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(chat.finish_reason, FinishReason::ToolCalls);
    }

    #[tokio::test]
    async fn chat_converse_refuses_a_malformed_tool_naming_it() {
        let bridge = BedrockBridge::new().with_endpoint_override("http://127.0.0.1:9");
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        for (tools, want) in [
            (
                serde_json::json!([{"type": "function", "function": {"name": "bad", "parameters": 42}}]),
                "tools[0].function.parameters",
            ),
            (
                serde_json::json!([{"type": "function"}]),
                "tools[0].function",
            ),
            (
                serde_json::json!([{"type": "function", "function": {}}]),
                "tools[0].function.name",
            ),
            (
                serde_json::json!({"type": "function"}),
                "tools must be an array",
            ),
        ] {
            let req: ChatFormat = serde_json::from_value(serde_json::json!({
                "model": "my-llama",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
            }))
            .expect("request deserializes");
            let err = bridge.chat(&req, &ctx).await.unwrap_err();
            assert!(
                matches!(&err, BridgeError::InvalidRequest(m) if m.starts_with(want)),
                "{want}: {err:?}"
            );
        }
    }

    // ─── RequestOverrides applied on the wire (#340) ───────────────────
    //
    // Pin that the per-`ProviderKey` override pipeline actually reshapes the
    // OUTBOUND Bedrock request. Body transforms ride the `/invoke` (Anthropic)
    // JSON body; `default_headers` ride the pre-signing interceptor and land
    // inside the SigV4-signed request on BOTH the /invoke and Converse paths.

    /// Build a Bedrock `ProviderKey` carrying a `request` override block.
    fn sample_pk_with_request_overrides(request: serde_json::Value) -> Arc<ProviderKey> {
        Arc::new(
            serde_json::from_value(serde_json::json!({
                "display_name": "bedrock-prod",
                "api_key": valid_secret_json(),
                "request": request,
            }))
            .expect("provider_key with request overrides deserializes"),
        )
    }

    /// Build a Bedrock `ProviderKey` carrying a `response` override block.
    fn sample_pk_with_response_overrides(response: serde_json::Value) -> Arc<ProviderKey> {
        Arc::new(
            serde_json::from_value(serde_json::json!({
                "display_name": "bedrock-prod",
                "api_key": valid_secret_json(),
                "response": response,
            }))
            .expect("provider_key with response overrides deserializes"),
        )
    }

    /// Capturing responder for the Converse path: records request headers and
    /// returns the canned Converse envelope so the SDK call succeeds.
    #[derive(Clone, Default)]
    struct CapturingConverseResponder {
        captured_headers: std::sync::Arc<std::sync::Mutex<Option<http::HeaderMap>>>,
    }

    impl Respond for CapturingConverseResponder {
        fn respond(&self, req: &MockRequest) -> ResponseTemplate {
            *self.captured_headers.lock().unwrap() = Some(req.headers.clone());
            default_converse_response_template()
        }
    }

    #[tokio::test]
    async fn bedrock_applies_param_renames() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "param_renames": { "temperature": "temperature_legacy" }
            })),
        );
        let mut req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        req.temperature = Some(0.5);
        bridge.chat(&req, &ctx).await.unwrap();

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            body.get("temperature_legacy").and_then(|v| v.as_f64()),
            Some(0.5),
            "param_renames must move `temperature` to the renamed key on the /invoke body; got {body}",
        );
        assert!(
            body.get("temperature").is_none(),
            "the source key must be gone after the rename; got {body}",
        );
    }

    #[tokio::test]
    async fn bedrock_clamps_temperature_via_param_constraints() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "param_constraints": { "temperature_max": 1.0 }
            })),
        );
        let mut req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        req.temperature = Some(1.9);
        bridge.chat(&req, &ctx).await.unwrap();

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            body.get("temperature").and_then(|v| v.as_f64()),
            Some(1.0),
            "param_constraints must clamp the over-max temperature; got {body}",
        );
    }

    #[tokio::test]
    async fn bedrock_fills_default_body_fields_when_caller_omits() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "default_body_fields": { "top_k": 5 }
            })),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        bridge.chat(&req, &ctx).await.unwrap();

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            body.get("top_k").and_then(|v| v.as_u64()),
            Some(5),
            "default_body_fields must inject the absent key into the /invoke body; got {body}",
        );
    }

    #[tokio::test]
    async fn bedrock_injects_default_headers() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "default_headers": { "x-corp-trace": "abc123" }
            })),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        bridge.chat(&req, &ctx).await.unwrap();

        let headers = responder.captured_headers.lock().unwrap().clone().unwrap();
        assert_eq!(
            headers.get("x-corp-trace").and_then(|v| v.to_str().ok()),
            Some("abc123"),
            "default_headers must reach the outbound Bedrock request",
        );
        // The custom header must NOT have broken signing: a valid SigV4
        // Authorization header is still present on the captured request.
        let auth = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .expect("a SigV4 Authorization header");
        assert!(
            auth.starts_with("AWS4-HMAC-SHA256"),
            "the request must still carry a valid SigV4 Authorization; got {auth}",
        );
        // Prove the injected header was SIGNED — it appears in the SigV4
        // `SignedHeaders=` list — rather than merely appended after signing.
        // A post-signing injection would leave a valid-looking Authorization
        // but omit `x-corp-trace` from SignedHeaders, so this assertion is
        // what actually pins `modify_before_signing` ordering. (#462 audit LOW-1)
        assert!(
            auth.contains("SignedHeaders=") && auth.contains("x-corp-trace"),
            "the injected default header must be covered by the SigV4 signature \
             (present in SignedHeaders); auth={auth}",
        );
    }

    #[tokio::test]
    async fn bedrock_default_headers_cannot_overwrite_x_amz_date() {
        // SigV4 timestamp guard: an operator default_headers entry naming the
        // reserved `x-amz-date` must be dropped, leaving the SDK's own signed
        // timestamp intact. A non-reserved companion header still applies.
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "default_headers": {
                    "x-amz-date": "20200101T000000Z",
                    "x-ok": "1"
                }
            })),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        bridge.chat(&req, &ctx).await.unwrap();

        let headers = responder.captured_headers.lock().unwrap().clone().unwrap();
        let amz_date = headers.get("x-amz-date").and_then(|v| v.to_str().ok());
        assert!(
            amz_date.is_some() && amz_date != Some("20200101T000000Z"),
            "the SDK's signed x-amz-date must survive a reserved-header override; got {amz_date:?}",
        );
        assert_eq!(
            headers.get("x-ok").and_then(|v| v.to_str().ok()),
            Some("1"),
            "the non-reserved companion default header still applies",
        );
    }

    #[tokio::test]
    async fn bedrock_default_headers_apply_on_converse_path() {
        // The interceptor is registered on the client config, so default
        // headers reach the Converse path (non-Anthropic publishers) too.
        let server = MockServer::builder().start().await;
        let responder = CapturingConverseResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "default_headers": { "x-corp-trace": "xyz789" }
            })),
        );
        let req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        bridge.chat(&req, &ctx).await.unwrap();

        let headers = responder.captured_headers.lock().unwrap().clone().unwrap();
        assert_eq!(
            headers.get("x-corp-trace").and_then(|v| v.to_str().ok()),
            Some("xyz789"),
            "default_headers must reach the Converse path too",
        );
        assert!(
            headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|a| a.starts_with("AWS4-HMAC-SHA256")),
            "Converse request must still carry a valid SigV4 Authorization; headers={headers:?}",
        );
    }

    #[tokio::test]
    async fn bedrock_overrides_run_before_model_strip() {
        // The body pipeline runs BEFORE the Bedrock model/stream strip, so a
        // default_body_fields block can never reintroduce a URL-borne model
        // into the /invoke body — while a genuine extra field still lands.
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "default_body_fields": { "model": "should-be-stripped", "top_k": 5 }
            })),
        );
        let req = ChatFormat::new("my-claude", vec![ChatMessage::user("hi")]);
        bridge.chat(&req, &ctx).await.unwrap();

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        let obj = body.as_object().unwrap();
        assert!(
            !obj.contains_key("model"),
            "model must stay stripped even when default_body_fields tries to set it; got {body}",
        );
        assert_eq!(
            obj.get("top_k").and_then(|v| v.as_u64()),
            Some(5),
            "a genuine extra default body field still lands; got {body}",
        );
        assert_eq!(
            obj.get("anthropic_version").and_then(|v| v.as_str()),
            Some(BEDROCK_ANTHROPIC_VERSION),
            "the Bedrock anthropic_version shaping still runs after overrides; got {body}",
        );
    }

    #[tokio::test]
    async fn bedrock_response_content_list_to_string_flattens_outbound_body() {
        // The `content_list_to_string` branch is gated on the response
        // override block and flattens array content to a string on the body.
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_response_overrides(serde_json::json!({
                "content_list_to_string": true
            })),
        );
        let mut msg = ChatMessage::user("abc");
        msg.content_blocks = Some(vec![
            serde_json::json!({"type": "text", "text": "a"}),
            serde_json::json!({"type": "text", "text": "b"}),
            serde_json::json!({"type": "text", "text": "c"}),
        ]);
        let req = ChatFormat::new("my-claude", vec![msg]);
        bridge.chat(&req, &ctx).await.unwrap();

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            body["messages"][0]["content"].as_str(),
            Some("abc"),
            "response.content_list_to_string must flatten array content to a string; got {body}",
        );
    }

    // ─── #463: param_constraints temperature clamp on the Converse path ───
    //
    // The /invoke body path runs apply_param_constraints; the Converse path
    // builds a typed inferenceConfig and must re-apply the same clamp so a
    // Bedrock-wide temperature ceiling holds for non-Anthropic publishers too.
    // These mirror the existing Converse wires-temperature test: drive a real
    // SDK Converse round-trip, ignore the response, assert the CAPTURED request
    // body's inferenceConfig.temperature.

    #[tokio::test]
    async fn chat_converse_clamps_temperature_via_param_constraints() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(responder.clone())
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let mut req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        req.temperature = Some(1.9); // over the ceiling
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"), // Converse publisher
            sample_pk_with_request_overrides(serde_json::json!({
                "param_constraints": { "temperature_max": 1.0 }
            })),
        );
        let _ = bridge.chat(&req, &ctx).await;

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        let cfg = body
            .get("inferenceConfig")
            .and_then(|v| v.as_object())
            .expect("inferenceConfig must be set when temperature is carried");
        assert_eq!(
            cfg.get("temperature").and_then(|v| v.as_f64()),
            Some(1.0),
            "Converse temperature must be clamped to temperature_max; body={body}",
        );
    }

    #[tokio::test]
    async fn chat_converse_clamps_temperature_min_via_param_constraints() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(responder.clone())
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let mut req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        req.temperature = Some(0.1); // under the floor
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "param_constraints": { "temperature_min": 0.5 }
            })),
        );
        let _ = bridge.chat(&req, &ctx).await;

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        let cfg = body
            .get("inferenceConfig")
            .and_then(|v| v.as_object())
            .expect("inferenceConfig must be set when temperature is carried");
        assert_eq!(
            cfg.get("temperature").and_then(|v| v.as_f64()),
            Some(0.5),
            "Converse temperature must be clamped up to temperature_min; body={body}",
        );
    }

    #[tokio::test]
    async fn chat_converse_temperature_clamp_does_not_panic_on_min_gt_max() {
        // Panic-safety regression: a misconfigured `temperature_min >
        // temperature_max` must NOT panic the request (`f32::clamp` would).
        // The two-`if` clamp applies max then min, so min wins — matching the
        // /invoke path's `apply_param_constraints`. The test merely completing
        // (no panic) is the core assertion; the value pins the max-then-min order.
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(responder.clone())
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let mut req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        req.temperature = Some(0.5);
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "param_constraints": { "temperature_min": 1.0, "temperature_max": 0.0 }
            })),
        );
        let _ = bridge.chat(&req, &ctx).await;

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        let cfg = body
            .get("inferenceConfig")
            .and_then(|v| v.as_object())
            .expect("inferenceConfig must be set when temperature is carried");
        assert_eq!(
            cfg.get("temperature").and_then(|v| v.as_f64()),
            Some(1.0),
            "max-then-min order: min wins on a misconfigured min>max; body={body}",
        );
    }

    #[tokio::test]
    async fn chat_converse_stream_clamps_temperature_via_param_constraints() {
        // #468 audit MEDIUM-1: the stream path (`chat_converse_stream`) wires
        // the same clamp as `chat_converse` but lacked a regression guard.
        // Capture the outbound `/converse-stream` body and assert the clamp
        // reached the wire. (The SDK sends + wiremock captures before the
        // eventstream decode fails on the non-eventstream response, so the
        // ignored `chat_stream` result is fine — same pattern as the
        // non-stream clamp tests.)
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse-stream$"))
            .respond_with(responder.clone())
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let mut req = ChatFormat::new("my-llama", vec![ChatMessage::user("hi")]);
        req.temperature = Some(1.9); // over the ceiling
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("meta.llama3-3-70b-instruct-v1:0"),
            sample_pk_with_request_overrides(serde_json::json!({
                "param_constraints": { "temperature_max": 1.0 }
            })),
        );
        consume_invalid_mock_stream(bridge.chat_stream(&req, &ctx).await).await;

        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        let cfg = body
            .get("inferenceConfig")
            .and_then(|v| v.as_object())
            .expect("inferenceConfig must be set when temperature is carried");
        assert_eq!(
            cfg.get("temperature").and_then(|v| v.as_f64()),
            Some(1.0),
            "stream-path Converse temperature must be clamped to temperature_max; body={body}",
        );
    }

    // ─── #723: native embeddings via InvokeModel ──────────────────────

    #[tokio::test]
    async fn titan_embed_loops_one_invoke_per_input() {
        use wiremock::matchers::{method as wm_method, path as wm_path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/model/amazon.titan-embed-text-v1/invoke"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "embedding": [0.25, 0.5],
                "inputTextTokenCount": 4
            })))
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("amazon.titan-embed-text-v1"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = EmbeddingRequest {
            extra: Default::default(),
            token_input: None,
            model: "customer-facing-name".into(),
            input: vec!["a".into(), "b".into()],
            input_was_single: false,
            encoding_format: None,
            dimensions: None,
            input_type: None,
            embedding_types: None,
            reject_truncation: false,
        };
        let resp = bridge.embed(&req, &ctx).await.expect("titan embed");
        assert_eq!(resp.data.len(), 2);
        assert_eq!(resp.data[1].index, 1);
        assert_eq!(resp.usage.prompt_tokens, 8, "4 tokens per input, summed");
        assert_eq!(resp.usage.source, EmbeddingUsageSource::Reported);

        // Titan embeds ONE text per call -> two upstream invokes, in order.
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2);
        let first: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(first, serde_json::json!({"inputText": "a"}));
        // SigV4 signing ran (SDK path) — the Authorization header carries
        // the AWS algorithm marker.
        assert!(received[0]
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .contains("AWS4-HMAC-SHA256"));
    }

    #[tokio::test]
    async fn titan_embed_without_input_token_count_keeps_vector_and_marks_usage_unavailable() {
        use wiremock::matchers::{method as wm_method, path as wm_path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/model/amazon.titan-embed-text-v1/invoke"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "embedding": [0.25, 0.5]
            })))
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("amazon.titan-embed-text-v1"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = EmbeddingRequest {
            extra: Default::default(),
            token_input: None,
            model: "customer-facing-name".into(),
            input: vec!["a".into()],
            input_was_single: true,
            encoding_format: None,
            dimensions: None,
            input_type: None,
            embedding_types: None,
            reject_truncation: false,
        };

        let resp = bridge.embed(&req, &ctx).await.expect("titan embed");
        assert_eq!(resp.data.len(), 1);
        let EmbeddingVector::Float(vector) = &resp.data[0].embedding else {
            panic!("Titan must return a float vector");
        };
        assert_eq!(vector, &[0.25, 0.5]);
        assert_eq!(resp.usage.prompt_tokens, 0);
        assert_eq!(resp.usage.total_tokens, 0);
        assert_eq!(resp.usage.source, EmbeddingUsageSource::Unavailable);
    }

    #[tokio::test]
    async fn titan_v2_embed_forwards_dimensions_but_g1_does_not() {
        use wiremock::matchers::method as wm_method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "embedding": [0.1],
                "inputTextTokenCount": 1
            })))
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let req = EmbeddingRequest {
            extra: Default::default(),
            token_input: None,
            model: "customer-facing-name".into(),
            input: vec!["a".into()],
            input_was_single: true,
            encoding_format: None,
            dimensions: Some(512),
            input_type: None,
            embedding_types: None,
            reject_truncation: false,
        };

        // V2: dimensions forwards.
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("amazon.titan-embed-text-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        bridge.embed(&req, &ctx).await.expect("v2 embed");
        // G1: dimensions must be omitted (Titan G1 rejects unknown keys).
        let ctx = BridgeContext::new(
            "req-2",
            sample_model_with("amazon.titan-embed-text-v1"),
            sample_pk_with_secret(valid_secret_json()),
        );
        bridge.embed(&req, &ctx).await.expect("g1 embed");

        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2);
        let v2_body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(v2_body["dimensions"], 512);
        let g1_body: serde_json::Value = serde_json::from_slice(&received[1].body).unwrap();
        assert!(g1_body.get("dimensions").is_none());
    }

    #[tokio::test]
    async fn cohere_embed_sends_whole_batch_in_one_call() {
        use wiremock::matchers::{method as wm_method, path as wm_path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/model/cohere.embed-english-v3/invoke"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "embeddings": [[0.1, 0.2], [0.3, 0.4]]
            })))
            .mount(&server)
            .await;

        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("cohere.embed-english-v3"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = EmbeddingRequest {
            extra: Default::default(),
            token_input: None,
            model: "customer-facing-name".into(),
            input: vec!["a".into(), "b".into()],
            input_was_single: false,
            encoding_format: None,
            dimensions: None,
            input_type: None,
            embedding_types: None,
            reject_truncation: false,
        };
        let resp = bridge.embed(&req, &ctx).await.expect("cohere embed");
        assert_eq!(resp.data.len(), 2);
        assert_eq!(resp.usage.prompt_tokens, 0);
        assert_eq!(resp.usage.total_tokens, 0);
        assert_eq!(resp.usage.source, EmbeddingUsageSource::Unavailable);

        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 1, "cohere batches in a single call");
        let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(body["texts"], serde_json::json!(["a", "b"]));
        assert_eq!(body["input_type"], "search_document");
    }

    #[tokio::test]
    async fn embed_rejects_non_embedding_publishers() {
        let bridge = BedrockBridge::new();
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-3-5-sonnet-20241022-v2:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = EmbeddingRequest {
            extra: Default::default(),
            token_input: None,
            model: "customer-facing-name".into(),
            input: vec!["a".into()],
            input_was_single: true,
            encoding_format: None,
            dimensions: None,
            input_type: None,
            embedding_types: None,
            reject_truncation: false,
        };
        let err = bridge.embed(&req, &ctx).await.unwrap_err();
        match err {
            BridgeError::InvalidUpstreamConfig(msg) => {
                assert!(msg.contains("amazon.titan-embed-"));
                assert!(msg.contains("cohere.embed-"));
            }
            other => panic!("expected InvalidUpstreamConfig, got {other:?}"),
        }
    }
    #[test]
    fn a_streamed_tool_call_without_arguments_ends_on_an_empty_object() {
        use aws_sdk_bedrockruntime::types::{
            ContentBlockDeltaEvent, ContentBlockStartEvent, ContentBlockStopEvent,
            ToolUseBlockDelta, ToolUseBlockStart,
        };
        let mut state = ConverseStreamState::default();
        let mut arguments = vec![String::new(); 2];
        for (block, input) in [(0, Some("")), (1, Some("{\"a\":1}"))] {
            let events = [
                Some(ConverseStreamOutput::ContentBlockStart(
                    ContentBlockStartEvent::builder()
                        .content_block_index(block)
                        .start(ContentBlockStart::ToolUse(
                            ToolUseBlockStart::builder()
                                .tool_use_id("t")
                                .name("f")
                                .build()
                                .unwrap(),
                        ))
                        .build()
                        .unwrap(),
                )),
                input.map(|input| {
                    ConverseStreamOutput::ContentBlockDelta(
                        ContentBlockDeltaEvent::builder()
                            .content_block_index(block)
                            .delta(ContentBlockDelta::ToolUse(
                                ToolUseBlockDelta::builder().input(input).build().unwrap(),
                            ))
                            .build()
                            .unwrap(),
                    )
                }),
                Some(ConverseStreamOutput::ContentBlockStop(
                    ContentBlockStopEvent::builder()
                        .content_block_index(block)
                        .build()
                        .unwrap(),
                )),
            ];
            for event in events.into_iter().flatten() {
                for chunk in emit_converse_chunk(event, "m", &mut state) {
                    for call in chunk.delta.tool_calls.unwrap_or_default() {
                        let index = call["index"].as_u64().unwrap() as usize;
                        arguments[index] += call["function"]["arguments"].as_str().unwrap();
                    }
                }
            }
        }
        assert_eq!(arguments, ["{}", "{\"a\":1}"]);
    }

    fn chat_request(body: serde_json::Value) -> ChatFormat {
        serde_json::from_value(body).unwrap()
    }

    #[tokio::test]
    async fn converse_gets_values_it_takes_for_empty_and_null_ones() {
        let body = capture_cache_body(
            "amazon.nova-pro-v1:0",
            None,
            &chat_request(serde_json::json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": [
                        {"type": "text", "text": "a", "cache_control": null},
                        {"type": "text", "text": "b"},
                    ]},
                    {"role": "assistant", "content": null, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "null"}},
                    ]},
                    {"role": "tool", "tool_call_id": "c1", "content": "done"},
                ],
                "tools": [
                    {"type": "function", "function": {"name": "f", "description": "", "parameters": {}}},
                    {"type": "function", "function": {"name": "g",
                        "parameters": {"properties": {"x": {"type": "string"}}}}},
                    {"type": "function", "function": {"name": "h",
                        "parameters": {"$ref": "#/$defs/a", "$defs": {"a": {"type": "object"}}}}},
                ],
            })),
            false,
        )
        .await;
        assert!(!body.to_string().contains("cachePoint"), "{body}");
        assert_eq!(
            body["messages"][1]["content"][0]["toolUse"]["input"],
            serde_json::json!({})
        );
        let tools = &body["toolConfig"]["tools"];
        assert_eq!(
            tools[0]["toolSpec"],
            serde_json::json!({"name": "f",
                "inputSchema": {"json": {"type": "object", "properties": {}}}})
        );
        assert_eq!(
            tools[1]["toolSpec"]["inputSchema"]["json"]["type"],
            "object"
        );
        assert!(tools[2]["toolSpec"]["inputSchema"]["json"]
            .get("type")
            .is_none());
    }

    #[tokio::test]
    async fn tool_result_media_stays_when_the_history_is_rewritten_as_text() {
        let body = capture_cache_body(
            "amazon.nova-pro-v1:0",
            None,
            &chat_request(serde_json::json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": "look"},
                    {"role": "assistant", "content": null, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    ]},
                    {"role": "tool", "tool_call_id": "c1", "content": [
                        {"type": "text", "text": "shot"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ]},
                ],
            })),
            false,
        )
        .await;
        let turn = &body["messages"][2]["content"];
        assert_eq!(turn[0]["text"], "[tool result for c1: shot]");
        assert_eq!(turn[1]["image"]["format"], "png", "{body}");
    }

    #[tokio::test]
    async fn gpt_on_converse_keeps_strict_and_the_callers_reasoning_object() {
        let request = |strict: Option<bool>| {
            let mut format = serde_json::json!({"type": "json_schema", "json_schema": {
                "name": "out",
                "schema": {"type": "object", "properties": {"x": {"type": "string"}}},
            }});
            if let Some(strict) = strict {
                format["json_schema"]["strict"] = strict.into();
            }
            chat_request(serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "low",
                "reasoning": {"summary": "auto"},
                "response_format": format,
            }))
        };
        let sent = |model: &'static str, req: ChatFormat| async move {
            capture_cache_body(model, None, &req, false).await
        };
        let body = sent("openai.gpt-6-sol", request(Some(true))).await;
        let fields = &body["additionalModelRequestFields"];
        assert_eq!(
            fields["reasoning"],
            serde_json::json!({"effort": "low", "summary": "auto"})
        );
        assert_eq!(fields["text"]["format"]["strict"], true, "{body}");
        let schema = |body: &serde_json::Value| -> serde_json::Value {
            let text = &body["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"];
            serde_json::from_str(text.as_str().unwrap()).unwrap()
        };
        assert!(schema(&body).get("required").is_none(), "{body}");

        // The gateway's own `strict` comes with the schema strict mode needs.
        let mut own = request(Some(true));
        own.gateway_strict_schema = true;
        let body = sent("openai.gpt-6-sol", own).await;
        assert_eq!(schema(&body)["required"], serde_json::json!(["x"]));

        for (model, strict) in [
            ("openai.gpt-6-sol", None),
            ("openai.gpt-6-sol", Some(false)),
            ("openai.gpt-5.5", Some(true)),
        ] {
            let body = sent(model, request(strict)).await;
            assert!(
                body["additionalModelRequestFields"].get("text").is_none(),
                "{model} {strict:?}: {body}"
            );
        }
    }

    #[tokio::test]
    async fn a_temperature_limit_covers_the_additional_fields() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .respond_with(responder.clone())
            .mount(&server)
            .await;
        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let mut key = (*sample_pk_with_secret(valid_secret_json())).clone();
        key.request = Some(
            serde_json::from_value(serde_json::json!({
                "param_constraints": {"temperature_max": 0.5}
            }))
            .unwrap(),
        );
        let key = Arc::new(key);
        for (model, field) in [
            ("anthropic.claude-haiku-4-5-20251001-v1:0", "/temperature"),
            (
                "amazon.nova-pro-v1:0",
                "/additionalModelRequestFields/temperature",
            ),
        ] {
            let ctx = BridgeContext::new("req-1", sample_model_with(model), key.clone());
            let req = chat_request(serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "additionalModelRequestFields": {"temperature": 0.9},
            }));
            let _ = bridge.chat(&req, &ctx).await;
            let body = responder.captured_body.lock().unwrap().clone().unwrap();
            assert_eq!(body.pointer(field).unwrap(), 0.5, "{model}: {body}");
        }
    }

    #[tokio::test]
    async fn invoke_model_reports_the_tier_and_refuses_unsendable_header_values() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                default_anthropic_response_template()
                    .insert_header("X-Amzn-Bedrock-Service-Tier", "reserved"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let ctx = BridgeContext::new(
            "req-1",
            sample_model_with("anthropic.claude-haiku-4-5-20251001-v1:0"),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = |tier: &str| {
            chat_request(serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "serviceTier": {"type": tier},
            }))
        };
        let answer = bridge.chat(&req("reserved"), &ctx).await.unwrap();
        assert_eq!(
            answer.service_tier,
            Some(ServiceTier::Native("reserved".into()))
        );
        match bridge.chat(&req("re\nserved"), &ctx).await.unwrap_err() {
            BridgeError::InvalidRequest(m) => assert!(m.contains("serviceTier.type"), "{m}"),
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn embeddings_take_an_arn_and_one_deadline_covers_the_batch() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(
                        serde_json::json!({"embedding": [0.5], "inputTextTokenCount": 1}),
                    )
                    .set_delay(std::time::Duration::from_millis(300)),
            )
            .mount(&server)
            .await;
        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let arn = "arn:aws:bedrock:us-west-2::foundation-model/amazon.titan-embed-text-v2:0";
        let mut ctx = BridgeContext::new(
            "req-1",
            sample_model_with(arn),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = |texts: usize| EmbeddingRequest {
            extra: Default::default(),
            token_input: None,
            model: "m".into(),
            input: vec!["a".into(); texts],
            input_was_single: false,
            encoding_format: None,
            dimensions: None,
            input_type: None,
            embedding_types: None,
            reject_truncation: false,
        };
        assert_eq!(bridge.embed(&req(1), &ctx).await.unwrap().data.len(), 1);
        ctx.deadline = Some(std::time::Duration::from_millis(700));
        let started = Instant::now();
        let err = bridge.embed(&req(10), &ctx).await.unwrap_err();
        assert!(matches!(err, BridgeError::Timeout { .. }), "{err:?}");
        assert!(started.elapsed() < std::time::Duration::from_millis(2000));
    }

    #[tokio::test]
    async fn the_sdk_routes_hang_off_the_root_of_a_chat_completions_base() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/converse$"))
            .respond_with(default_converse_response_template())
            .expect(2)
            .mount(&server)
            .await;
        for suffix in ["/openai/v1", "/openai/v1/chat/completions"] {
            let bridge =
                BedrockBridge::new().with_endpoint_override(format!("{}{suffix}", server.uri()));
            let ctx = BridgeContext::new(
                "req-1",
                sample_model_with("amazon.nova-pro-v1:0"),
                sample_pk_with_secret(valid_secret_json()),
            );
            let req = ChatFormat::new("m", vec![ChatMessage::user("hi")]);
            bridge.chat(&req, &ctx).await.unwrap();
        }
    }

    /// The body one Converse(Stream) call sends for `model_id`, with the
    /// model's `auto_prompt_caching` set to `apc` (JSON) when given.
    async fn capture_cache_body(
        model_id: &str,
        apc: Option<serde_json::Value>,
        req: &ChatFormat,
        streaming: bool,
    ) -> serde_json::Value {
        let route = if streaming {
            "converse-stream"
        } else {
            "converse"
        };
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(format!(r"^/model/.+/{route}$")))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;
        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let mut model = serde_json::json!({
            "display_name": "customer-facing-name",
            "provider": "bedrock",
            "model_name": model_id,
            "provider_key_id": "11111111-1111-1111-1111-111111111111"
        });
        if let Some(apc) = apc {
            model["auto_prompt_caching"] = apc;
        }
        let ctx = BridgeContext::new(
            "req-1",
            Arc::new(serde_json::from_value(model).unwrap()),
            sample_pk_with_secret(valid_secret_json()),
        );
        if streaming {
            let _ = bridge.chat_stream(req, &ctx).await;
        } else {
            let _ = bridge.chat(req, &ctx).await;
        }
        let body = responder.captured_body.lock().unwrap().clone();
        body.unwrap_or_else(|| panic!("no {route} request was captured"))
    }

    /// A chat request carrying a marker on every slot one can sit on.
    fn marked_request() -> ChatFormat {
        let mut system = ChatMessage::system(String::new());
        system.content = None;
        system.content_blocks = Some(vec![
            serde_json::json!({"type": "text", "text": "stable rules"}),
            serde_json::json!({"type": "text", "text": "big context",
                "cache_control": {"type": "ephemeral", "ttl": "1h"}}),
            serde_json::json!({"type": "text", "text": "volatile"}),
        ]);
        let mut assistant = ChatMessage::assistant(String::new());
        assistant.content = None;
        assistant.extra.insert(
            "tool_calls".into(),
            serde_json::json!([{"id": "call_1", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
                "cache_control": {"type": "ephemeral"}}]),
        );
        let mut tool = ChatMessage::user("result text".to_string());
        tool.role = Role::Tool;
        tool.tool_call_id = Some("call_1".into());
        tool.extra.insert(
            "cache_control".into(),
            serde_json::json!({"type": "ephemeral"}),
        );
        let mut user = ChatMessage::user(String::new());
        user.content = None;
        user.content_blocks = Some(vec![
            serde_json::json!({"type": "text", "text": "first"}),
            serde_json::json!({"type": "text", "text": "second",
                "cache_control": {"type": "ephemeral", "ttl": "5m"}}),
            serde_json::json!({"type": "text", "text": "third"}),
        ]);
        let mut req = ChatFormat::new(
            "m",
            vec![
                system,
                ChatMessage::user("hi".to_string()),
                assistant,
                tool,
                user,
            ],
        );
        req.extra.insert(
            "tools".into(),
            serde_json::json!([{"type": "function", "cache_control": {"type": "ephemeral"},
                "function": {"name": "lookup", "parameters": {"type": "object"}}}]),
        );
        req
    }

    #[tokio::test]
    async fn converse_turns_claude_markers_into_cache_points_after_each_marked_slot() {
        // Claude streams through ConverseStream (non-streaming is /invoke).
        {
            let streaming = true;
            let body = capture_cache_body(
                "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                None,
                &marked_request(),
                streaming,
            )
            .await;
            assert_eq!(
                body["system"],
                serde_json::json!([
                    {"text": "stable rules"},
                    {"text": "big context"},
                    {"cachePoint": {"type": "default", "ttl": "1h"}},
                    {"text": "volatile"},
                ]),
                "streaming={streaming}"
            );
            let messages = body["messages"].as_array().unwrap();
            let assistant = &messages[1]["content"];
            assert!(assistant[0].get("toolUse").is_some(), "{assistant}");
            assert_eq!(
                assistant[1],
                serde_json::json!({"cachePoint": {"type": "default"}})
            );
            // The tool results and the user message after them are one
            // Converse turn: the roles must alternate.
            let results = &messages[2]["content"];
            assert!(results[0].get("toolResult").is_some(), "{results}");
            assert_eq!(
                results[1],
                serde_json::json!({"cachePoint": {"type": "default"}})
            );
            assert_eq!(
                results.as_array().unwrap()[2..],
                serde_json::json!([
                    {"text": "first\nsecond"},
                    {"cachePoint": {"type": "default", "ttl": "5m"}},
                    {"text": "third"},
                ])
                .as_array()
                .unwrap()[..]
            );
            assert_eq!(messages.len(), 3, "{messages:?}");
            let tools = body["toolConfig"]["tools"].as_array().unwrap();
            assert!(tools[0].get("toolSpec").is_some());
            assert_eq!(
                tools[1],
                serde_json::json!({"cachePoint": {"type": "default"}})
            );
        }
    }

    #[tokio::test]
    async fn converse_gives_nova_cache_points_without_ttl_and_none_on_tools() {
        for streaming in [false, true] {
            let body =
                capture_cache_body("amazon.nova-pro-v1:0", None, &marked_request(), streaming)
                    .await;
            assert_eq!(
                body["system"][2],
                serde_json::json!({"cachePoint": {"type": "default"}})
            );
            let tools = body["toolConfig"]["tools"].as_array().unwrap();
            assert_eq!(tools.len(), 1, "{tools:?}");
            assert!(!body.to_string().contains("\"ttl\""), "{body}");
        }
    }

    #[tokio::test]
    async fn converse_forwards_no_cache_point_to_other_publishers() {
        for model in ["openai.gpt-oss-120b-1:0", "meta.llama3-3-70b-instruct-v1:0"] {
            let body = capture_cache_body(
                model,
                Some(serde_json::json!({"enabled": true})),
                &marked_request(),
                true,
            )
            .await;
            assert!(!body.to_string().contains("cachePoint"), "{model}: {body}");
            assert_eq!(
                body["system"],
                serde_json::json!([{"text": "stable rules\nbig context\nvolatile"}]),
                "{model}"
            );
        }
    }

    #[tokio::test]
    async fn converse_injects_auto_prompt_caching_points_for_claude_only() {
        let req = ChatFormat::new(
            "m",
            vec![
                ChatMessage::system("be brief".to_string()),
                ChatMessage::user("hello".to_string()),
            ],
        );
        let apc = serde_json::json!({"enabled": true, "ttl": "1h"});
        {
            let streaming = true;
            let body = capture_cache_body(
                "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
                Some(apc.clone()),
                &req,
                streaming,
            )
            .await;
            let point = serde_json::json!({"cachePoint": {"type": "default", "ttl": "1h"}});
            assert_eq!(body["system"][1], point, "streaming={streaming}: {body}");
            assert_eq!(body["messages"][0]["content"][1], point, "{body}");
        }
        let nova = capture_cache_body("amazon.nova-lite-v1:0", Some(apc), &req, true).await;
        assert!(!nova.to_string().contains("cachePoint"), "{nova}");
        // A caller's own marker makes the injection stand down.
        let body = capture_cache_body(
            "anthropic.claude-3-7-sonnet-20250219-v1:0",
            Some(serde_json::json!({"enabled": true})),
            &marked_request(),
            true,
        )
        .await;
        assert_eq!(body.to_string().matches("cachePoint").count(), 5, "{body}");
    }

    #[test]
    fn adjacent_markers_place_one_cache_point_and_a_markerless_point_does_not_stand_down() {
        let ec = serde_json::json!({"type": "ephemeral"});
        let mut user = ChatMessage::user(String::new());
        user.content = None;
        user.content_blocks = Some(vec![
            serde_json::json!({"type": "text", "text": "a", "cache_control": ec}),
            serde_json::json!({"type": "text", "text": "", "cache_control": ec}),
        ]);
        let req = ChatFormat::new("m", vec![user]);
        let claude = Some(BedrockPublisher::Anthropic);
        let (_, messages) =
            build_converse_inputs(&req, claude, &FetchedMedia::default(), None, false).unwrap();
        let points = messages[0]
            .content()
            .iter()
            .filter(|b| matches!(b, ContentBlock::CachePoint(_)))
            .count();
        assert_eq!(points, 1, "{:?}", messages[0].content());

        // A marker with nothing before it places no checkpoint, so it does
        // not stand `auto_prompt_caching` down.
        let mut first = ChatMessage::user(String::new());
        first.content = None;
        first.content_blocks = Some(vec![serde_json::json!({"type": "text", "text": "",
            "cache_control": ec})]);
        let req = ChatFormat::new("m", vec![first, ChatMessage::user("q".to_string())]);
        let (_, messages) =
            build_converse_inputs(&req, claude, &FetchedMedia::default(), Some("5m"), false)
                .unwrap();
        assert!(matches!(
            messages.last().unwrap().content().last(),
            Some(ContentBlock::CachePoint(_))
        ));
    }

    #[test]
    fn a_message_level_marker_places_a_cache_point_after_the_turn() {
        let ec = serde_json::json!({"type": "ephemeral", "ttl": "1h"});
        let mut system = ChatMessage::system("rules".to_string());
        system.extra.insert("cache_control".into(), ec.clone());
        let mut user = ChatMessage::user("q".to_string());
        user.extra.insert("cache_control".into(), ec);
        let req = ChatFormat::new("m", vec![system, user]);
        let (systems, messages) = build_converse_inputs(
            &req,
            Some(BedrockPublisher::Anthropic),
            &FetchedMedia::default(),
            None,
            false,
        )
        .unwrap();
        assert!(
            matches!(systems.as_slice(), [SystemContentBlock::Text(_), SystemContentBlock::CachePoint(p)] if p.ttl() == Some(&CacheTtl::OneHour))
        );
        assert!(matches!(
            messages[0].content(),
            [ContentBlock::Text(_), ContentBlock::CachePoint(_)]
        ));
    }

    #[tokio::test]
    async fn invoke_injects_auto_prompt_caching_markers_for_claude() {
        let server = MockServer::builder().start().await;
        let responder = CapturingResponder::default();
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.+/invoke$"))
            .respond_with(responder.clone())
            .expect(1)
            .mount(&server)
            .await;
        let bridge = BedrockBridge::new().with_endpoint_override(server.uri());
        let model: Model = serde_json::from_value(serde_json::json!({
            "display_name": "c",
            "provider": "bedrock",
            "model_name": "anthropic.claude-3-5-haiku-20241022-v1:0",
            "provider_key_id": "11111111-1111-1111-1111-111111111111",
            "auto_prompt_caching": {"enabled": true}
        }))
        .unwrap();
        let ctx = BridgeContext::new(
            "req-1",
            Arc::new(model),
            sample_pk_with_secret(valid_secret_json()),
        );
        let req = ChatFormat::new(
            "m",
            vec![
                ChatMessage::system("be brief".to_string()),
                ChatMessage::user("hello".to_string()),
            ],
        );
        let _ = bridge.chat(&req, &ctx).await;
        let body = responder.captured_body.lock().unwrap().clone().unwrap();
        let marker = serde_json::json!({"type": "ephemeral"});
        assert_eq!(body["system"][0]["cache_control"], marker, "{body}");
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"], marker,
            "{body}"
        );
    }

    /// A provider key the gateway cannot address a request with is refused
    /// as configuration, before the request is built from it.
    #[tokio::test]
    async fn an_unusable_provider_key_is_refused_as_configuration() {
        let secret = |field: &str, value: &str| {
            let mut secret: serde_json::Value = serde_json::from_str(valid_secret_json()).unwrap();
            if field == "api_key" {
                secret = serde_json::json!({"auth_type": "api_key", "region": "us-east-1"});
            }
            secret[field] = value.into();
            secret.to_string()
        };
        let https = "https://bedrock.example.invalid";
        let cases = [
            ("not a url", valid_secret_json().into(), 400),
            (
                "ftp://bedrock.example.invalid",
                valid_secret_json().into(),
                400,
            ),
            (
                "bedrock.example.invalid:8443",
                valid_secret_json().into(),
                400,
            ),
            (https, secret("access_key_id", "AKIA\nEXAMPLE"), 401),
            (https, secret("session_token", "token\u{7f}"), 401),
            (https, secret("api_key", "key\r\n"), 401),
            (https, secret("region", "us-east-1 "), 400),
        ];
        for (api_base, secret, status) in cases {
            for model in [
                "anthropic.claude-3-5-haiku-20241022-v1:0",
                "amazon.nova-lite-v1:0",
                "us.openai.gpt-6-luna",
            ] {
                let mut key = (*sample_pk_with_secret(&secret)).clone();
                key.api_base = Some(api_base.into());
                let ctx = BridgeContext::new("r", sample_model_with(model), key.into());
                let req = ChatFormat::new("m", vec![ChatMessage::user("the prompt text")]);
                let bridge = BedrockBridge::new();
                let err = bridge.chat(&req, &ctx).await.unwrap_err();
                assert_eq!(err.http_status(), status, "{api_base} {secret}: {err:?}");
                assert!(!err.to_string().contains("the prompt text"), "{err}");
            }
        }
    }

    #[test]
    fn reads_cache_markers_only_for_claude_and_nova() {
        let bridge = BedrockBridge::new();
        for (id, reads) in [
            ("anthropic.claude-3-5-haiku-20241022-v1:0", true),
            ("eu.amazon.nova-pro-v1:0", true),
            ("openai.gpt-oss-120b-1:0", false),
            ("meta.llama3-3-70b-instruct-v1:0", false),
        ] {
            let ctx = BridgeContext::new(
                "r",
                sample_model_with(id),
                sample_pk_with_secret(valid_secret_json()),
            );
            assert_eq!(bridge.reads_cache_markers(&ctx), reads, "{id}");
        }
    }
}

#[cfg(test)]
mod forwarded_header_tests {
    use super::*;
    use aisix_core::RequestOverrides;
    use std::collections::HashMap;

    fn overrides(defaults: &[(&str, &str)], forward: &[&str]) -> RequestOverrides {
        RequestOverrides {
            default_headers: defaults
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect::<HashMap<_, _>>(),
            forward_client_headers: forward.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    fn header_map(pairs: &[(&str, &str)]) -> http::HeaderMap {
        let mut map = http::HeaderMap::new();
        for (k, v) in pairs {
            map.insert(
                k.parse::<http::HeaderName>().unwrap(),
                http::HeaderValue::from_str(v).unwrap(),
            );
        }
        map
    }

    #[test]
    fn a_forwarded_header_reaches_the_interceptor() {
        let r = overrides(&[], &["x-user-jwt"]);
        let inbound = header_map(&[("x-user-jwt", "callers-own")]);
        let ctx = UpstreamHeaderContext::from_overrides(Some(&r)).with_client_headers(&inbound);
        assert_eq!(
            filtered_extra_headers(&ctx, false),
            vec![("x-user-jwt".to_string(), "callers-own".to_string())]
        );
    }

    /// The interceptor that consumes this list is FIRST-WINS, unlike every
    /// other delivery site, so the two features must already be ordered by
    /// the time they get here: an operator's static header wins.
    #[test]
    fn an_operator_header_outranks_a_forwarded_one_of_the_same_name() {
        let r = overrides(&[("x-user-jwt", "static")], &["x-user-jwt"]);
        let inbound = header_map(&[("x-user-jwt", "callers-own")]);
        let ctx = UpstreamHeaderContext::from_overrides(Some(&r)).with_client_headers(&inbound);
        assert_eq!(
            filtered_extra_headers(&ctx, false),
            vec![("x-user-jwt".to_string(), "static".to_string())]
        );
    }

    /// A credential slot is the one name the forward takes from the static
    /// entry, here as on every other face. The signer-owned slots are
    /// dropped from this list entirely (below), so the names this actually
    /// reaches are the ones a Bedrock-compatible endpoint reads for itself.
    #[test]
    fn a_forwarded_credential_outranks_a_static_operator_one() {
        for slot in ["x-api-key", "cookie", "api-key"] {
            let r = overrides(&[(slot, "operator-static")], &[slot]);
            let inbound = header_map(&[(slot, "callers-own")]);
            let ctx = UpstreamHeaderContext::from_overrides(Some(&r)).with_client_headers(&inbound);
            assert_eq!(
                filtered_extra_headers(&ctx, false),
                vec![(slot.to_string(), "callers-own".to_string())],
                "{slot}"
            );
        }
    }

    /// The SigV4 filter is this bridge's own, narrower rule: the signer
    /// DERIVES these headers, so a configured value cannot authenticate
    /// anyone here — unlike every other upstream, where naming a credential
    /// slot is exactly the point.
    #[test]
    fn a_signed_slot_is_refused_from_both_sources() {
        for slot in ["authorization", "x-amz-date", "x-amz-content-sha256"] {
            let r = overrides(&[(slot, "static")], &[slot]);
            let inbound = header_map(&[(slot, "callers-own")]);
            let ctx = UpstreamHeaderContext::from_overrides(Some(&r)).with_client_headers(&inbound);
            assert!(filtered_extra_headers(&ctx, false).is_empty(), "{slot}");
        }
    }

    /// Claude's betas travel in the body, so the header is not sent to it
    /// from either source; another publisher's request keeps it.
    #[test]
    fn anthropic_beta_is_not_a_header_for_claude() {
        let r = overrides(
            &[("anthropic-beta", "context-1m-2025-08-07")],
            &["anthropic-beta"],
        );
        let inbound = header_map(&[("anthropic-beta", "files-api-2025-04-14")]);
        let ctx = UpstreamHeaderContext::from_overrides(Some(&r)).with_client_headers(&inbound);
        assert!(filtered_extra_headers(&ctx, true).is_empty());
        assert_eq!(
            filtered_extra_headers(&ctx, false),
            vec![(
                "anthropic-beta".to_string(),
                "context-1m-2025-08-07".to_string()
            )]
        );
    }
}
