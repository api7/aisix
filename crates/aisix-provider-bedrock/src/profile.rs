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
//! be without the lookup; the gateway warns once per ARN and provider key
//! and asks again after [`RETRY_AFTER`]. A resolution is never undone by a
//! later failure.
//! <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_GetInferenceProfile.html>

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use aisix_core::ProviderKey;
use aisix_gateway::shared_fetch::SharedFetch;
use aisix_gateway::BridgeError;
use serde::Deserialize;

use crate::bridge::{auth_headers, BedrockSecret};

/// How long a failed lookup stands before the next request asks again.
const RETRY_AFTER: Duration = Duration::from_secs(60);
/// Most profiles the process remembers resolved, and most failed lookups
/// it holds back at once. A model id can be caller-minted (a wildcard
/// model), so both are bounded: past the first a new ARN is served
/// unresolved; failed lookups older than [`RETRY_AFTER`] are dropped first.
const MAX_PROFILES: usize = 1024;
/// Bound on one lookup, credentials included; it delays only the requests
/// that arrive before the first lookup of the profile ends.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

/// Resolved profiles, shared by every provider key: an ARN names one profile.
static RESOLVED: LazyLock<RwLock<HashMap<String, Arc<str>>>> = LazyLock::new(Default::default);
/// Failed lookups, per ARN and provider key — another key may be allowed to
/// look the profile up — with when each failed.
static FAILED: LazyLock<Mutex<HashMap<FailureKey, Instant>>> = LazyLock::new(Default::default);
/// Lookups in progress: the requests that need one wait for it together.
static RUNNING: LazyLock<Mutex<HashMap<FailureKey, Arc<SharedFetch<()>>>>> =
    LazyLock::new(Default::default);

type FailureKey = (String, u64);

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
    RESOLVED
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .get(model_id)
        .cloned()
}

/// Which credentials a failed lookup used.
fn key_fingerprint(provider_key: &ProviderKey) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    provider_key.api_key.hash(&mut hasher);
    provider_key.api_base.hash(&mut hasher);
    hasher.finish()
}

/// Resolve `model_id` if it is an application inference profile ARN the
/// process has not resolved yet.
pub(crate) async fn resolve(http: &reqwest::Client, provider_key: &ProviderKey, model_id: &str) {
    if !is_application_profile(model_id) {
        return;
    }
    {
        let resolved = RESOLVED.read().unwrap_or_else(PoisonError::into_inner);
        // Full, a resolution could not be kept, so the lookup would repeat
        // on every request.
        if resolved.contains_key(model_id) || resolved.len() >= MAX_PROFILES {
            return;
        }
    }
    let failure_key: FailureKey = (model_id.to_string(), key_fingerprint(provider_key));
    let warned = match FAILED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&failure_key)
    {
        Some(at) if at.elapsed() < RETRY_AFTER => return,
        failed => failed.is_some(),
    };
    let fetch = {
        let mut running = RUNNING.lock().unwrap_or_else(PoisonError::into_inner);
        if !running.contains_key(&failure_key) && running.len() >= MAX_PROFILES {
            return;
        }
        Arc::clone(running.entry(failure_key.clone()).or_default())
    };
    let (http, provider_key) = (http.clone(), provider_key.clone());
    let lookup = async move {
        fetch
            .join(|| async move {
                look_up_once(&http, &provider_key, &failure_key).await;
                RUNNING
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .remove(&failure_key);
            })
            .await;
    };
    // A profile that could not be resolved a minute ago is served unresolved
    // while it is asked for again.
    if warned {
        tokio::spawn(lookup);
    } else {
        lookup.await;
    }
}

/// One lookup, its outcome recorded.
async fn look_up_once(
    http: &reqwest::Client,
    provider_key: &ProviderKey,
    failure_key: &FailureKey,
) {
    let model_id = failure_key.0.as_str();
    let warned = {
        let mut failed = FAILED.lock().unwrap_or_else(PoisonError::into_inner);
        match failed.get(failure_key) {
            Some(at) if at.elapsed() < RETRY_AFTER => return,
            Some(_) => true,
            None => {
                failed.retain(|_, at| at.elapsed() < RETRY_AFTER);
                if failed.len() >= MAX_PROFILES {
                    return;
                }
                false
            }
        }
    };
    if resolved(model_id).is_some() {
        return;
    }
    let answer = tokio::time::timeout(LOOKUP_TIMEOUT, lookup(http, provider_key, model_id)).await;
    let failure = match answer {
        Ok(Ok(id)) => {
            let mut resolved = RESOLVED.write().unwrap_or_else(PoisonError::into_inner);
            if resolved.len() < MAX_PROFILES {
                resolved.insert(model_id.to_string(), id.into());
            }
            drop(resolved);
            FAILED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(failure_key);
            None
        }
        Ok(Err(error)) => Some(error.to_string()),
        Err(_) => Some(format!("no answer within {}s", LOOKUP_TIMEOUT.as_secs())),
    };
    let Some(failure) = failure else { return };
    if !warned {
        tracing::warn!(
            profile = model_id,
            error = %failure,
            "could not resolve the Bedrock application inference profile; \
             its requests are served as for a model of unknown publisher \
             (the provider key needs bedrock:GetInferenceProfile)"
        );
    }
    FAILED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(failure_key.clone(), Instant::now());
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
    let started = Instant::now();
    let resp = client
        .get(&url)
        .headers(headers)
        .send()
        .await
        .map_err(aisix_gateway::send_error(started))?;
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
    let base = crate::openai_compat::runtime_root(base);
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

    #[tokio::test]
    async fn a_full_cache_does_not_look_up_new_profiles() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [{"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-x"}]
            })))
            .mount(&server)
            .await;
        {
            let mut resolved = RESOLVED.write().unwrap_or_else(PoisonError::into_inner);
            for i in resolved.len()..MAX_PROFILES {
                resolved.insert(format!("full-cache-filler-{i}"), Arc::from("x"));
            }
        }
        let key: ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "x",
            "api_key": r#"{"access_key_id":"AKIA-test","secret_access_key":"sk-test","region":"us-east-1"}"#,
            "api_base": server.uri(),
        }))
        .unwrap();
        let arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/full-cache";
        for _ in 0..2 {
            resolve(&reqwest::Client::new(), &key, arn).await;
        }
        assert!(resolved(arn).is_none());
        assert_eq!(server.received_requests().await.unwrap().len(), 0);
    }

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

    #[tokio::test]
    async fn requests_that_need_one_profile_share_a_lookup() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(500).set_delay(Duration::from_millis(200)))
            .mount(&server)
            .await;
        let key: ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "x",
            "api_key": r#"{"access_key_id":"AKIA-test","secret_access_key":"sk-shared","region":"us-east-1"}"#,
            "api_base": server.uri(),
        }))
        .unwrap();
        let arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/shared";
        let failure_key = (arn.to_string(), key_fingerprint(&key));
        let http = reqwest::Client::new();
        futures::future::join_all((0..8).map(|_| resolve(&http, &key, arn))).await;
        // The other test here may have filled the resolved cache first.
        if RESOLVED.read().unwrap().len() >= MAX_PROFILES {
            return;
        }
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
        assert!(RUNNING.lock().unwrap().is_empty());

        // Due again, it is asked for without holding the request.
        FAILED
            .lock()
            .unwrap()
            .insert(failure_key, Instant::now() - RETRY_AFTER);
        let started = Instant::now();
        resolve(&http, &key, arn).await;
        assert!(started.elapsed() < Duration::from_millis(150));
    }
}
