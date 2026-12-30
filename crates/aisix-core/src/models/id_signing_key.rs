//! `IdSigningKey` — the environment's secret for signing the resource ids
//! the gateway hands out on the files, batches, fine-tuning and videos
//! surfaces.

use serde::{Deserialize, Serialize};

use super::oidc_provider::{HmacSecret, HMAC_SECRET_MIN_BYTES};
use crate::resource::Resource;

/// The secret the gateway signs the ids of files, batches, fine-tuning
/// jobs and videos with, so that an id names the API key that created
/// the object and only that key, or another key of the same team, can use
/// it.
///
/// At most one document exists per environment, keyed by the environment
/// id, and every gateway of the environment must read the same one: an id
/// signed by one gateway is verified by whichever gateway serves the next
/// request. Without it the gateway falls back to its startup
/// `id_signing_key`, and with neither the files, batches, fine-tuning and
/// videos endpoints answer 503. Replacing the secret invalidates every id signed
/// with the old one.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct IdSigningKey {
    /// The signing secret, used as raw bytes (no base64 decoding). At
    /// least 32 bytes long; generate it from a cryptographically secure
    /// random source.
    pub secret: HmacSecret,

    /// Set by the loader from the key's id segment. Not part of the wire
    /// shape.
    #[serde(skip)]
    pub(crate) runtime_id: String,
}

impl IdSigningKey {
    /// Reject a secret too short to sign with, or one kept elsewhere. Names the rule, never the
    /// secret.
    pub fn validate_semantics(&self) -> Result<(), String> {
        if self.secret.is_secret_reference() {
            return Err(
                "`secret` must be the secret itself: a secret reference is not accepted here"
                    .to_string(),
            );
        }
        if self.secret.len_bytes() < HMAC_SECRET_MIN_BYTES {
            return Err(format!(
                "`secret` must be at least {HMAC_SECRET_MIN_BYTES} bytes long (got {})",
                self.secret.len_bytes()
            ));
        }
        Ok(())
    }
}

impl Resource for IdSigningKey {
    fn id(&self) -> &str {
        &self.runtime_id
    }

    /// Fixed identity: the row is a per-environment singleton.
    fn name(&self) -> &str {
        "id_signing_key"
    }

    fn kind() -> &'static str {
        "id_signing_key"
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::IdSigningKey;
    use crate::models::{validate_id_signing_key, validate_id_signing_key_lenient};

    const SECRET: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn secret_is_required_on_both_sets() {
        for validate in [validate_id_signing_key, validate_id_signing_key_lenient] {
            assert!(validate(&json!({ "secret": SECRET })).is_ok());
            assert!(validate(&json!({})).is_err());
            assert!(validate(&json!({ "secret": 7 })).is_err());
        }
    }

    #[test]
    fn unknown_fields_are_refused_on_write_and_tolerated_on_load() {
        let doc = json!({ "secret": SECRET, "later": 1 });
        assert!(validate_id_signing_key(&doc).is_err());
        assert!(validate_id_signing_key_lenient(&doc).is_ok());
    }

    #[test]
    fn a_short_secret_fails_semantics_without_echoing_it() {
        let ok: IdSigningKey = serde_json::from_value(json!({ "secret": SECRET })).unwrap();
        assert!(ok.validate_semantics().is_ok());
        let short: IdSigningKey =
            serde_json::from_value(json!({ "secret": "too-short-secret" })).unwrap();
        let err = short.validate_semantics().unwrap_err();
        assert!(!err.contains("too-short-secret"), "{err}");
        assert!(!format!("{short:?}").contains("too-short-secret"));
    }
}
