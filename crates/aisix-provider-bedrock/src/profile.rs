//! Application inference profiles: a Bedrock model id that names no model.
//!
//! An application inference profile ARN
//! (`arn:aws:bedrock:<region>:<account>:application-inference-profile/<id>`)
//! ends in an opaque id, so nothing in it says which publisher serves it,
//! and every publisher-keyed decision (Converse or InvokeModel, the native
//! `/v1/messages` route, `cachePoint`, `top_k`, Claude's switches) would
//! otherwise treat it as an unknown model. The gateway asks Bedrock's
//! `GetInferenceProfile` with the provider key's own credentials which
//! model the profile routes to, once per ARN for the life of the process,
//! and [`crate::bridge::capability_id`] answers with that model id. The
//! request itself still addresses the ARN.
//!
//! A failed lookup (no `bedrock:GetInferenceProfile` permission, a network
//! error) leaves the ARN unresolved, so the request is served as it would
//! be without the lookup; the gateway warns once per ARN and asks again
//! after [`RETRY_AFTER`].
//! <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_GetInferenceProfile.html>

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, PoisonError, RwLock};
use std::time::{Duration, Instant};

use aisix_core::ProviderKey;
use aisix_gateway::BridgeError;
use serde::Deserialize;

use crate::bridge::{auth_headers, BedrockSecret};

/// How long a failed lookup stands before the next request asks again.
const RETRY_AFTER: Duration = Duration::from_secs(60);
/// Most profiles the process remembers. A model id can be caller-minted
/// (a wildcard model), so the map is bounded; past it a new ARN is served
/// unresolved.
const MAX_PROFILES: usize = 1024;
/// Bound on one lookup, credentials included; it delays only the first
/// request that names the profile.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

enum Entry {
    Resolved(Arc<str>),
    Failed(Instant),
}

static PROFILES: LazyLock<RwLock<HashMap<String, Entry>>> = LazyLock::new(Default::default);

pub(crate) fn is_application_profile(model_id: &str) -> bool {
    model_id.starts_with("arn:")
        && model_id.contains(":application-inference-profile/")
        && crate::bridge::validate_model_id_chars(model_id).is_ok()
}

/// The model id an application inference profile ARN was resolved to.
pub(crate) fn resolved(model_id: &str) -> Option<Arc<str>> {
    if !is_application_profile(model_id) {
        return None;
    }
    match PROFILES
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .get(model_id)
    {
        Some(Entry::Resolved(id)) => Some(id.clone()),
        _ => None,
    }
}

/// Resolve `model_id` if it is an application inference profile ARN the
/// process has not resolved yet.
pub(crate) async fn resolve(http: &reqwest::Client, provider_key: &ProviderKey, model_id: &str) {
    if !is_application_profile(model_id) {
        return;
    }
    let warned = {
        let profiles = PROFILES.read().unwrap_or_else(PoisonError::into_inner);
        match profiles.get(model_id) {
            Some(Entry::Resolved(_)) => return,
            Some(Entry::Failed(at)) if at.elapsed() < RETRY_AFTER => return,
            Some(Entry::Failed(_)) => true,
            None if profiles.len() >= MAX_PROFILES => return,
            None => false,
        }
    };
    let entry =
        match tokio::time::timeout(LOOKUP_TIMEOUT, lookup(http, provider_key, model_id)).await {
            Ok(Ok(id)) => Entry::Resolved(id.into()),
            Ok(Err(error)) => {
                if !warned {
                    tracing::warn!(
                        profile = model_id,
                        %error,
                        "could not resolve the Bedrock application inference profile; \
                         its requests are served as for a model of unknown publisher \
                         (the provider key needs bedrock:GetInferenceProfile)"
                    );
                }
                Entry::Failed(Instant::now())
            }
            Err(_) => {
                if !warned {
                    tracing::warn!(
                        profile = model_id,
                        timeout_secs = LOOKUP_TIMEOUT.as_secs(),
                        "timed out resolving the Bedrock application inference profile; \
                     its requests are served as for a model of unknown publisher"
                    );
                }
                Entry::Failed(Instant::now())
            }
        };
    PROFILES
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(model_id.to_string(), entry);
}

#[derive(Deserialize)]
struct InferenceProfile {
    #[serde(default)]
    models: Vec<ProfileModel>,
}

#[derive(Deserialize)]
struct ProfileModel {
    #[serde(rename = "modelArn", default)]
    model_arn: String,
}

async fn lookup(
    http: &reqwest::Client,
    provider_key: &ProviderKey,
    model_id: &str,
) -> Result<String, BridgeError> {
    let creds = BedrockSecret::parse(&provider_key.api_key)?;
    let auth = creds.request_auth(Some(LOOKUP_TIMEOUT)).await?;
    let profile_id = model_id.rsplit('/').next().unwrap_or(model_id);
    let url = format!(
        "{}/inference-profiles/{profile_id}",
        control_plane_base(provider_key.api_base.as_deref(), creds.region())
    );
    let mut headers = reqwest::header::HeaderMap::new();
    for (name, value) in auth_headers(&auth, creds.region(), "GET", &url, &[], &[])? {
        if let (Ok(name), Ok(value)) = (
            reqwest::header::HeaderName::from_bytes(name.as_bytes()),
            reqwest::header::HeaderValue::from_str(&value),
        ) {
            headers.insert(name, value);
        }
    }
    let client = aisix_gateway::upstream_tls::client_for_provider_key(
        http,
        provider_key.upstream_connection().as_ref(),
    );
    let resp = client
        .get(&url)
        .headers(headers)
        .send()
        .await
        .map_err(aisix_gateway::send_error)?;
    let status = resp.status();
    let body = resp
        .bytes()
        .await
        .map_err(|e| BridgeError::Transport(e.to_string()))?;
    if !status.is_success() {
        return Err(BridgeError::Transport(format!(
            "GetInferenceProfile answered HTTP {status}: {}",
            String::from_utf8_lossy(&body)
        )));
    }
    let profile: InferenceProfile = serde_json::from_slice(&body)
        .map_err(|e| BridgeError::upstream_json_decode("GetInferenceProfile response", &e))?;
    profile
        .models
        .iter()
        .find_map(|m| m.model_arn.rsplit_once('/').map(|(_, id)| id.to_string()))
        .filter(|id| !id.is_empty())
        .ok_or_else(|| BridgeError::Transport("GetInferenceProfile named no model".into()))
}

/// Bedrock's control-plane endpoint for the provider key: the region's
/// `bedrock` host, the same AWS host with `bedrock-runtime` swapped for
/// `bedrock` when the key's `api_base` names one, else the `api_base`
/// itself (a proxy that serves both).
fn control_plane_base(api_base: Option<&str>, region: &str) -> String {
    let Some(base) = api_base.map(str::trim).filter(|b| !b.is_empty()) else {
        return format!("https://bedrock.{region}.amazonaws.com");
    };
    let base = base.trim_end_matches('/');
    if let Some((scheme, rest)) = base.split_once("://") {
        for (runtime, control) in [
            ("bedrock-runtime-fips.", "bedrock-fips."),
            ("bedrock-runtime.", "bedrock."),
        ] {
            if let Some(host) = rest.strip_prefix(runtime) {
                if host.contains(".amazonaws.com") {
                    return format!("{scheme}://{control}{host}");
                }
            }
        }
    }
    base.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_application_profile_arns_are_looked_up() {
        assert!(is_application_profile(
            "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123"
        ));
        for id in [
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-v1:0",
            "arn:aws:bedrock:us-east-1:123456789012:provisioned-model/xyz",
            "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        ] {
            assert!(!is_application_profile(id), "{id}");
        }
    }

    #[test]
    fn the_control_plane_host_follows_the_runtime_host() {
        assert_eq!(
            control_plane_base(None, "us-west-2"),
            "https://bedrock.us-west-2.amazonaws.com"
        );
        assert_eq!(
            control_plane_base(
                Some("https://bedrock-runtime.eu-west-1.amazonaws.com/"),
                "x"
            ),
            "https://bedrock.eu-west-1.amazonaws.com"
        );
        assert_eq!(
            control_plane_base(
                Some("https://bedrock-runtime-fips.us-east-1.amazonaws.com"),
                "x"
            ),
            "https://bedrock-fips.us-east-1.amazonaws.com"
        );
        assert_eq!(
            control_plane_base(Some("http://127.0.0.1:9000"), "x"),
            "http://127.0.0.1:9000"
        );
    }
}
