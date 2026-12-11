//! Owner-bound ids of the files / batches / fine-tuning surface.
//!
//! Every id the gateway hands out there is `aisix-<payload>.<tag>`. The
//! payload names the provider's own id, the Model the object routes
//! through, and the API key that created the object with that key's team;
//! the tag is an HMAC-SHA256 over it under the environment's signing secret
//! (`id_signing_key`). Nothing is stored: the id itself proves who may use
//! it, so every gateway of the environment verifies what any other minted.
//!
//! A caller may use an id when it is the creating key, or when both keys
//! belong to the same team. Anything else — another key's id, a tampered
//! one, a provider's raw id, an id minted before ids were signed — is
//! answered as an object that does not exist.
//!
//! Lists cannot carry the proof in an id the caller already holds, so a
//! batch or fine-tuning job is created with an owner token in its
//! `metadata` ([`OWNER_METADATA_KEY`]), signed the same way under a
//! separate domain so a token can never pass as an id or the reverse.

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use hmac::{Hmac, Mac};
use sha2::Sha256;

use crate::auth::AuthenticatedKey;
use crate::error::ProxyError;
use crate::state::ProxyState;

/// Prefix of every gateway-minted id.
pub(crate) const ID_PREFIX: &str = "aisix-";

/// The `metadata` key a batch or fine-tuning job carries its owner token
/// under. Reserved: a caller-supplied value is overwritten at create.
pub(crate) const OWNER_METADATA_KEY: &str = "aisix_owner";

/// Bytes of the HMAC-SHA256 output kept as the tag.
const TAG_LEN: usize = 16;

const ID_DOMAIN: &[u8] = b"aisix/jobs/id\0";
const OWNER_DOMAIN: &[u8] = b"aisix/jobs/owner\0";
const CURSOR_DOMAIN: &[u8] = b"aisix/jobs/cursor\0";

/// Prefix of a list cursor: a position in the upstream list, valid only as
/// `after` for the key it was issued to.
const CURSOR_PREFIX: &str = "aisix-cursor-";

/// The API key an object belongs to, with the team it belonged to when the
/// object was created.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Owner {
    pub key_id: String,
    pub team_id: Option<String>,
}

impl Owner {
    pub(crate) fn of(auth: &AuthenticatedKey) -> Self {
        Self {
            key_id: auth.entry.id.clone(),
            team_id: auth.key().team_id.clone(),
        }
    }

    /// The same key, or two keys of one team.
    pub(crate) fn admits(&self, auth: &AuthenticatedKey) -> bool {
        self.key_id == auth.entry.id
            || matches!(
                (self.team_id.as_deref(), auth.key().team_id.as_deref()),
                (Some(owner), Some(caller)) if owner == caller
            )
    }
}

/// A verified id: the provider's id, the routing Model and the owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OwnedId {
    pub raw: String,
    pub model: String,
    pub owner: Owner,
}

/// Mints and verifies ids under one environment's secret.
#[derive(Clone)]
pub(crate) struct IdSigner {
    mac: Hmac<Sha256>,
}

impl IdSigner {
    /// The signer for a request: the snapshot's `id_signing_key` row, else
    /// the startup `id_signing_key`. Neither (or two rows, which only a
    /// stale key leaves behind) is a 503 — the surface never falls back to
    /// ids it cannot verify.
    pub(crate) fn resolve(
        state: &ProxyState,
        snapshot: &aisix_core::AisixSnapshot,
    ) -> Result<Self, ProxyError> {
        let rows = snapshot.id_signing_key.entries();
        match rows.as_slice() {
            [row] => Ok(Self::new(row.value.secret.as_bytes())),
            [] => state
                .id_signing_key
                .as_ref()
                .map(|secret| Self::new(secret.as_bytes()))
                .ok_or(ProxyError::IdSigningKeyUnavailable),
            _ => {
                tracing::warn!(
                    rows = rows.len(),
                    "multiple id_signing_key rows in snapshot; files, batches and fine-tuning \
                     stay unavailable until exactly one remains",
                );
                Err(ProxyError::IdSigningKeyUnavailable)
            }
        }
    }

    pub(crate) fn new(secret: &[u8]) -> Self {
        Self {
            mac: Hmac::<Sha256>::new_from_slice(secret).expect("HMAC accepts any key length"),
        }
    }

    fn tag(&self, domain: &[u8], payload: &str) -> String {
        let mut mac = self.mac.clone();
        mac.update(domain);
        mac.update(payload.as_bytes());
        URL_SAFE_NO_PAD.encode(&mac.finalize().into_bytes()[..TAG_LEN])
    }

    /// The payload of `signed` (`<payload>.<tag>`) when its tag verifies.
    fn verified_payload(&self, domain: &[u8], signed: &str) -> Option<Vec<u8>> {
        let (payload, tag) = signed.rsplit_once('.')?;
        let tag = URL_SAFE_NO_PAD.decode(tag).ok()?;
        if tag.len() != TAG_LEN {
            return None;
        }
        let mut mac = self.mac.clone();
        mac.update(domain);
        mac.update(payload.as_bytes());
        mac.verify_truncated_left(&tag).ok()?;
        URL_SAFE_NO_PAD.decode(payload).ok()
    }

    fn seal(&self, domain: &[u8], payload: &serde_json::Value) -> String {
        let payload = URL_SAFE_NO_PAD.encode(payload.to_string());
        let tag = self.tag(domain, &payload);
        format!("{payload}.{tag}")
    }

    /// The id handed to the caller for provider id `raw`.
    pub(crate) fn sign_id(&self, raw: &str, model: &str, owner: &Owner) -> String {
        let payload = serde_json::json!([raw, model, owner.key_id, owner.team_id]);
        format!("{ID_PREFIX}{}", self.seal(ID_DOMAIN, &payload))
    }

    /// Verify an id's signature, whoever asks.
    pub(crate) fn open_id(&self, id: &str) -> Option<OwnedId> {
        let sealed = id.strip_prefix(ID_PREFIX)?;
        let payload = self.verified_payload(ID_DOMAIN, sealed)?;
        let (raw, model, key_id, team_id): (String, String, String, Option<String>) =
            serde_json::from_slice(&payload).ok()?;
        (!raw.is_empty() && !model.is_empty() && !key_id.is_empty()).then_some(OwnedId {
            raw,
            model,
            owner: Owner { key_id, team_id },
        })
    }

    /// The one check every id-addressed call goes through: a verified id
    /// the caller may use, or a 404 that reads the same for every reason.
    pub(crate) fn open_for(
        &self,
        id: &str,
        auth: &AuthenticatedKey,
    ) -> Result<OwnedId, ProxyError> {
        match self.open_id(id) {
            Some(owned) if owned.owner.admits(auth) => Ok(owned),
            _ => Err(ProxyError::JobObjectNotFound(id.to_string())),
        }
    }

    /// The owner token a batch or fine-tuning job carries in its metadata:
    /// the Model it routes through and its owner.
    pub(crate) fn sign_owner(&self, model: &str, owner: &Owner) -> String {
        let payload = serde_json::json!([model, owner.key_id, owner.team_id]);
        self.seal(OWNER_DOMAIN, &payload)
    }

    /// A list position the caller can resume from when a page ran out of
    /// scan budget before finding its own entries. It names an upstream
    /// position, never an object, and opens only for the key it was issued
    /// to.
    pub(crate) fn sign_cursor(&self, raw: &str, auth: &AuthenticatedKey) -> String {
        let payload = serde_json::json!([raw, auth.entry.id]);
        format!("{CURSOR_PREFIX}{}", self.seal(CURSOR_DOMAIN, &payload))
    }

    /// The upstream position `after` names: a cursor issued to this key, or
    /// an id the caller may use.
    pub(crate) fn open_after(
        &self,
        after: &str,
        auth: &AuthenticatedKey,
    ) -> Result<String, ProxyError> {
        if let Some(sealed) = after.strip_prefix(CURSOR_PREFIX) {
            let opened = self
                .verified_payload(CURSOR_DOMAIN, sealed)
                .and_then(|p| serde_json::from_slice::<(String, String)>(&p).ok());
            return match opened {
                Some((raw, key_id)) if key_id == auth.entry.id && !raw.is_empty() => Ok(raw),
                _ => Err(ProxyError::JobObjectNotFound(after.to_string())),
            };
        }
        self.open_for(after, auth).map(|owned| owned.raw)
    }

    pub(crate) fn open_owner(&self, token: &str) -> Option<(String, Owner)> {
        let payload = self.verified_payload(OWNER_DOMAIN, token)?;
        let (model, key_id, team_id): (String, String, Option<String>) =
            serde_json::from_slice(&payload).ok()?;
        (!model.is_empty() && !key_id.is_empty()).then_some((model, Owner { key_id, team_id }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: &[u8] = b"0123456789abcdef0123456789abcdef";

    fn owner(key: &str, team: Option<&str>) -> Owner {
        Owner {
            key_id: key.into(),
            team_id: team.map(str::to_string),
        }
    }

    #[test]
    fn an_id_round_trips_and_carries_its_owner() {
        let signer = IdSigner::new(SECRET);
        let id = signer.sign_id("file-abc", "jobs-a", &owner("k1", Some("t1")));
        assert!(id.starts_with(ID_PREFIX));
        assert_eq!(
            signer.open_id(&id),
            Some(OwnedId {
                raw: "file-abc".into(),
                model: "jobs-a".into(),
                owner: owner("k1", Some("t1")),
            })
        );
    }

    #[test]
    fn a_tampered_foreign_or_unsigned_id_does_not_open() {
        let signer = IdSigner::new(SECRET);
        let id = signer.sign_id("file-abc", "jobs-a", &owner("k1", None));

        // Another environment's secret.
        assert_eq!(
            IdSigner::new(b"another-secret-another-secret-xx").open_id(&id),
            None
        );
        // Payload swapped for another key's, tag kept.
        let (_, tag) = id.rsplit_once('.').unwrap();
        let forged = format!(
            "{ID_PREFIX}{}.{tag}",
            URL_SAFE_NO_PAD.encode(r#"["file-abc","jobs-a","k2",null]"#)
        );
        assert_eq!(signer.open_id(&forged), None);
        // The unsigned shape ids had before they carried an owner.
        let legacy = format!(
            "{ID_PREFIX}{}",
            URL_SAFE_NO_PAD.encode("file-abc;model,jobs-a")
        );
        assert_eq!(signer.open_id(&legacy), None);
        // A provider's raw id.
        assert_eq!(signer.open_id("file-abc"), None);
        // An owner token is never an id, nor the reverse.
        let token = signer.sign_owner("jobs-a", &owner("k1", None));
        assert_eq!(signer.open_id(&format!("{ID_PREFIX}{token}")), None);
        assert_eq!(signer.open_owner(id.strip_prefix(ID_PREFIX).unwrap()), None);
    }

    #[test]
    fn an_owner_token_round_trips() {
        let signer = IdSigner::new(SECRET);
        let token = signer.sign_owner("jobs-a", &owner("k1", Some("t1")));
        assert_eq!(
            signer.open_owner(&token),
            Some(("jobs-a".to_string(), owner("k1", Some("t1"))))
        );
        assert_eq!(signer.open_owner("garbage"), None);
    }
}
