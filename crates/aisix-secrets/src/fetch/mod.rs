//! Reading one secret from one store.
//!
//! A store is a [`SecretFetcher`]. Adding a type is a module here and its
//! arm in [`connect`]: the caller bounds each read in time, limits how many
//! run at once per store, joins reads of one secret and schedules retries,
//! and a fetcher only reads the store as the gateway's login there, which
//! [`login`] keeps alive.

mod aws;
mod azure;
mod file;
mod gcp;
mod login;
mod vault;

use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use aisix_core::credential::trimmed;
use aisix_core::models::{SecretErrorClass, SecretStore, SecretStoreType};
use async_trait::async_trait;
use futures::FutureExt;
use reqwest::StatusCode;
use serde_json::{Map, Value};
use tokio::time::Instant;

pub(crate) use file::FileFetcher;
pub(crate) use vault::AppRoleLogins;

/// The largest secret, or answer of a store, that is read.
const MAX_BYTES: usize = 1024 * 1024;

#[async_trait]
pub trait SecretFetcher: Send + Sync {
    /// The current version of the secret called `name`, which the
    /// reference's store rules
    /// ([`SecretRef::validate_for`](aisix_core::models::SecretRef::validate_for))
    /// already hold for. Always asks the store.
    async fn fetch(&self, name: &str) -> Result<SecretValue, SecretError>;
}

/// The fetcher for a `secret_stores` row whose own credentials are resolved.
/// `logins` is shared by all of a gateway's stores; `edited` says that the row
/// has replaced another version of it.
pub(crate) fn connect(
    store: &SecretStore,
    logins: &AppRoleLogins,
    edited: bool,
) -> Arc<dyn SecretFetcher> {
    let fetcher = match store {
        SecretStore {
            store_type: SecretStoreType::Vault,
            vault: Some(config),
            ..
        } => vault::connect(config, logins, edited),
        SecretStore {
            store_type: SecretStoreType::Aws,
            aws: Some(config),
            ..
        } => aws::connect(config),
        SecretStore {
            store_type: SecretStoreType::Azure,
            azure: Some(config),
            ..
        } => azure::connect(config),
        SecretStore {
            store_type: SecretStoreType::Gcp,
            gcp: Some(config),
            ..
        } => gcp::connect(config),
        _ => Err(SecretError::new(
            SecretErrorClass::NotConfigured,
            "the store has no configuration for its type",
        )),
    };
    match fetcher {
        Ok(fetcher) => fetcher,
        Err(error) => Arc::new(Unusable(error)),
    }
}

/// A store that cannot be read as configured.
pub(crate) struct Unusable(pub(crate) SecretError);

#[async_trait]
impl SecretFetcher for Unusable {
    async fn fetch(&self, _name: &str) -> Result<SecretValue, SecretError> {
        Err(self.0.clone())
    }
}

/// Why a secret could not be read.
///
/// The message is shown to operators in logs and status. It is written from
/// what the gateway knows (a status code, a field name), never from a
/// response body or a parser's error, which can quote the secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecretError {
    pub class: SecretErrorClass,
    pub message: String,
    /// When the store may be asked again, if it has its own idea of that.
    pub retry_at: Option<Instant>,
    /// What is missing can still arrive by itself, as a pod's identity does a
    /// moment after the pod starts.
    may_arrive: bool,
}

impl SecretError {
    pub fn new(class: SecretErrorClass, message: impl Into<String>) -> Self {
        Self {
            class,
            message: message.into(),
            retry_at: None,
            may_arrive: false,
        }
    }

    pub(crate) fn that_may_arrive(self) -> Self {
        Self {
            may_arrive: true,
            ..self
        }
    }

    /// Whether this is about the secret or the configuration, rather than the
    /// store having no answer for now.
    pub fn is_answer(&self) -> bool {
        !self.may_arrive
            && !matches!(
                self.class,
                SecretErrorClass::Unreachable
                    | SecretErrorClass::Timeout
                    | SecretErrorClass::Throttled
            )
    }

    /// The attempt ended without saying how.
    fn broke_off() -> Self {
        Self::new(
            SecretErrorClass::Unreachable,
            "an internal error ended the attempt",
        )
    }

    /// A request that got no response.
    pub(crate) fn no_response(error: reqwest::Error) -> Self {
        if error.is_timeout() {
            return Self::new(
                SecretErrorClass::Timeout,
                "the store did not answer in time",
            );
        }
        Self::new(
            SecretErrorClass::Unreachable,
            format!(
                "the store could not be reached: {}",
                aisix_gateway::error_with_causes(&error.without_url())
            ),
        )
    }
}

/// `attempt`, failed when it panics: whatever waits for its end gets one.
pub(crate) async fn caught<T>(
    attempt: impl Future<Output = Result<T, SecretError>>,
) -> Result<T, SecretError> {
    AssertUnwindSafe(attempt)
        .catch_unwind()
        .await
        .unwrap_or_else(|_| Err(SecretError::broke_off()))
}

/// One version of a secret.
#[derive(Clone, PartialEq)]
pub enum SecretValue {
    /// A plain string, which may be a JSON object with members.
    Text(String),
    /// Named members alone, as a Vault secret has.
    Members(Map<String, Value>),
}

impl std::fmt::Debug for SecretValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretValue(<redacted>)")
    }
}

impl SecretValue {
    /// The credential at `key`, or the whole value. Trimmed like a
    /// credential entered directly, and an error when nothing is left.
    pub fn select(&self, key: Option<&str>) -> Result<String, SecretError> {
        use SecretErrorClass::{InvalidReference, InvalidValue, KeyMissing};
        let member = |members: &Map<String, Value>, key: &str| match members.get(key) {
            Some(Value::String(value)) => Ok(trimmed(value).to_owned()),
            Some(_) => Err(SecretError::new(
                InvalidValue,
                "the secret's value at the referenced key is not a string",
            )),
            None => Err(SecretError::new(
                KeyMissing,
                "the secret has no value at the referenced key",
            )),
        };
        let value = match (self, key) {
            (Self::Text(text), None) => trimmed(text).to_owned(),
            (Self::Text(text), Some(key)) => match serde_json::from_str(trimmed(text)) {
                Ok(Value::Object(members)) => member(&members, key)?,
                _ => {
                    return Err(SecretError::new(
                        InvalidValue,
                        "the reference names a key and the secret is not a JSON object",
                    ))
                }
            },
            (Self::Members(members), Some(key)) => member(members, key)?,
            (Self::Members(_), None) => {
                return Err(SecretError::new(
                    InvalidReference,
                    "a reference to this store needs `#<key>`",
                ))
            }
        };
        if value.is_empty() {
            return Err(SecretError::new(
                InvalidValue,
                "the secret's value is empty",
            ));
        }
        Ok(value)
    }
}

/// Delay before attempt number `failures + 1`: 1 s doubling to 60 s, less up
/// to a fifth so that many retries do not land together.
pub(crate) fn backoff(failures: u32) -> Duration {
    let full = Duration::from_secs((1 << failures.saturating_sub(1).min(6)).min(60));
    jittered(full)
}

/// `full`, less up to a fifth of it.
pub(crate) fn jittered(full: Duration) -> Duration {
    full.mul_f64(rand::Rng::gen_range(&mut rand::thread_rng(), 0.8..=1.0))
}

/// Read a response's body, which must fit [`MAX_BYTES`].
pub(crate) async fn read_body(mut response: reqwest::Response) -> Result<Vec<u8>, SecretError> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(SecretError::no_response)? {
        if body.len() + chunk.len() > MAX_BYTES {
            return Err(SecretError::new(
                SecretErrorClass::InvalidValue,
                "the store's answer is larger than 1 MiB",
            ));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// The store refuses to give the secret to the gateway's login. Without the
/// right to list secrets, that is also what most stores answer when there is
/// no such secret.
pub(crate) fn denied(store: &str, status: StatusCode) -> SecretError {
    SecretError::new(
        SecretErrorClass::PermissionDenied,
        format!(
            "{store} refused the read with HTTP {}: no permission, or the secret does not exist",
            status.as_u16()
        ),
    )
}

/// An answer that is neither the secret nor a failure the store explains.
pub(crate) fn unexpected(store: &str, status: StatusCode) -> SecretError {
    let class = match status {
        StatusCode::UNAUTHORIZED => SecretErrorClass::AuthFailed,
        StatusCode::FORBIDDEN => SecretErrorClass::PermissionDenied,
        StatusCode::TOO_MANY_REQUESTS => SecretErrorClass::Throttled,
        // Sealed, overloaded, or a proxy in front with nothing behind it.
        _ if status.is_server_error() => SecretErrorClass::Unreachable,
        _ => SecretErrorClass::NotConfigured,
    };
    SecretError::new(class, format!("{store} answered HTTP {}", status.as_u16()))
}

/// The client a cloud's API and login are called with. Neither redirects,
/// and a credential must not follow one.
pub(crate) fn http_client() -> Result<reqwest::Client, SecretError> {
    aisix_gateway::client_builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|_| {
            SecretError::new(
                SecretErrorClass::NotConfigured,
                "the gateway's outbound TLS settings are not usable",
            )
        })
}

/// The [`FileFetcher`] of a gateway with `secrets.file_dir` unset or set.
pub(crate) fn files(dir: Option<&Path>) -> Arc<dyn SecretFetcher> {
    match dir {
        Some(dir) => Arc::new(FileFetcher::new(dir)),
        None => Arc::new(Unusable(SecretError::new(
            SecretErrorClass::NotConfigured,
            "the gateway's `secrets.file_dir` is not set",
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn class(value: &SecretValue, key: Option<&str>) -> &'static str {
        let error = value.select(key).unwrap_err();
        assert!(!error.message.contains("canary"), "{error:?}");
        error.class.as_str()
    }

    #[test]
    fn a_value_is_the_whole_text_or_one_of_its_members() {
        let text = SecretValue::Text("\u{a0} {\"key\": \" sk-1\\n\"}\n".into());
        assert_eq!(text.select(None).unwrap(), "{\"key\": \" sk-1\\n\"}");
        assert_eq!(text.select(Some("key")).unwrap(), "sk-1");
        let members = SecretValue::Members(json!({"key": "sk-2"}).as_object().unwrap().clone());
        assert_eq!(members.select(Some("key")).unwrap(), "sk-2");
        let marked = "\u{feff}{\"key\": \"\u{200b}sk-3\u{feff}\"}\u{200b}";
        let text = SecretValue::Text(marked.into());
        assert_eq!(text.select(Some("key")).unwrap(), "sk-3");
        assert_eq!(
            text.select(None).unwrap(),
            "{\"key\": \"\u{200b}sk-3\u{feff}\"}"
        );
        let members = json!({"key": "\u{feff}sk-4"}).as_object().unwrap().clone();
        let members = SecretValue::Members(members);
        assert_eq!(members.select(Some("key")).unwrap(), "sk-4");
    }

    /// A parser's error quotes what it could not parse; ours must not.
    #[test]
    fn an_unusable_value_is_refused_without_quoting_it() {
        let text = |t: &str| SecretValue::Text(t.into());
        assert_eq!(class(&text(" \n"), None), "invalid_value");
        assert_eq!(class(&text("\u{feff}\u{200b}"), None), "invalid_value");
        assert_eq!(class(&text("canary"), Some("k")), "invalid_value");
        assert_eq!(class(&text("[\"canary\"]"), Some("k")), "invalid_value");
        assert_eq!(
            class(&text(r#"{"k": "canary""#), Some("k")),
            "invalid_value"
        );
        assert_eq!(class(&text(r#"{"a": "canary"}"#), Some("k")), "key_missing");
        assert_eq!(
            class(&text(r#"{"k": ["canary"]}"#), Some("k")),
            "invalid_value"
        );
        assert_eq!(class(&text(r#"{"k": ""}"#), Some("k")), "invalid_value");
        let members = SecretValue::Members(json!({"k": 7}).as_object().unwrap().clone());
        assert_eq!(class(&members, Some("k")), "invalid_value");
        assert_eq!(class(&members, None), "invalid_reference");
        assert!(!format!("{:?}", text("canary")).contains("canary"));
    }

    #[test]
    fn backoff_doubles_to_a_minute() {
        for (failures, full) in [(1, 1), (2, 2), (3, 4), (6, 32), (7, 60), (100, 60)] {
            let delay = backoff(failures).as_secs_f64();
            assert!(
                (0.8 * f64::from(full)..=f64::from(full)).contains(&delay),
                "{failures}: {delay}"
            );
        }
    }
}
