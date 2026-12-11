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

/// The providers' limit on one metadata value.
const MAX_METADATA_VALUE_CHARS: usize = 512;

/// `[raw, model, key_id, team_id, jwt]`.
type IdPayload = (String, String, String, Option<String>, Option<CreatorJwt>);
/// `[model, key_id, team_id, jwt]`.
type OwnerPayload = (String, String, Option<String>, Option<CreatorJwt>);

/// The first `n` elements of a payload array as `T`. Elements past them are
/// ignored, so a later release can append a field without the ids it signs
/// turning into 404s on a gateway still running this one.
fn leading<T: serde::de::DeserializeOwned>(payload: &[u8], n: usize) -> Option<T> {
    let mut fields: Vec<serde_json::Value> = serde_json::from_slice(payload).ok()?;
    if fields.len() < n {
        return None;
    }
    fields.truncate(n);
    serde_json::from_value(serde_json::Value::Array(fields)).ok()
}

/// Bytes of the HMAC-SHA256 output kept as the tag.
const TAG_LEN: usize = 16;

const ID_DOMAIN: &[u8] = b"aisix/jobs/id\0";
const OWNER_DOMAIN: &[u8] = b"aisix/jobs/owner\0";
const CURSOR_DOMAIN: &[u8] = b"aisix/jobs/cursor\0";
const VIDEO_DOMAIN: &[u8] = b"aisix/videos/id\0";

/// Prefix of a list cursor: a position in the upstream list, valid only as
/// `after` for the key it was issued to.
const CURSOR_PREFIX: &str = "aisix-cursor-";

/// The API key an object belongs to, with the team it belonged to when the
/// object was created — kept as recorded then, so a key that later moves
/// teams, or is deleted, does not change who shares its objects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Owner {
    pub key_id: String,
    pub team_id: Option<String>,
    /// The token identity that created the object, when it authenticated
    /// with a JWT. Usage attribution only: access stays key- and team-based.
    pub jwt: Option<CreatorJwt>,
}

/// What a JWT caller's usage rows carry beyond its key: the subject, the
/// trust provider, the claim mapping that chose the key, and the tags the
/// token's `tag_claims` set over the key's own (only those, so the payload
/// stays small).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct CreatorJwt {
    #[serde(rename = "s")]
    pub subject: String,
    #[serde(rename = "p")]
    pub provider: String,
    #[serde(rename = "m", default, skip_serializing_if = "Option::is_none")]
    pub claim_mapping: Option<String>,
    #[serde(rename = "t", default, skip_serializing_if = "Tags::is_empty")]
    pub tags: Tags,
}

type Tags = aisix_core::models::Tags;

impl Owner {
    pub(crate) fn of(auth: &AuthenticatedKey) -> Self {
        let jwt = auth.jwt.as_ref().map(|jwt| {
            let own = auth.owner.effective_tags(auth.key());
            CreatorJwt {
                subject: jwt.subject.clone(),
                provider: jwt.provider.clone(),
                claim_mapping: jwt.claim_mapping.clone(),
                tags: auth
                    .tags
                    .iter()
                    .filter(|(k, v)| own.get(*k) != Some(*v))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            }
        });
        Self {
            key_id: auth.entry.id.clone(),
            team_id: auth.key().team_id.clone(),
            jwt,
        }
    }

    fn without_jwt(&self) -> Self {
        Self {
            jwt: None,
            ..self.clone()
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

/// The environment's signing secret: the snapshot's one `id_signing_key`
/// row, else the startup `id_signing_key`. `None` when there is neither, or
/// more than one row.
pub(crate) fn environment_secret(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
) -> Option<Vec<u8>> {
    match snapshot.id_signing_key.entries().as_slice() {
        [row] => Some(row.value.secret.as_bytes().to_vec()),
        [] => state.id_signing_key.as_ref().map(|s| s.as_bytes().to_vec()),
        _ => None,
    }
}

/// The key `/v1/responses` seals carried reasoning state under
/// ([`aisix_gateway::reasoning_envelope`]); `None` without a signing secret,
/// in which case no state is carried.
pub(crate) fn envelope_key(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
) -> Option<aisix_gateway::reasoning_envelope::EnvelopeKey> {
    environment_secret(state, snapshot)
        .map(|secret| aisix_gateway::reasoning_envelope::EnvelopeKey::derive(&secret))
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
        if let Some(secret) = environment_secret(state, snapshot) {
            return Ok(Self::new(&secret));
        }
        let rows = snapshot.id_signing_key.entries().len();
        if rows > 1 {
            tracing::warn!(
                rows,
                "multiple id_signing_key rows in snapshot; files, batches, fine-tuning and \
                 videos stay unavailable until exactly one remains",
            );
        }
        Err(ProxyError::IdSigningKeyUnavailable)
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
        let payload = serde_json::json!([raw, model, owner.key_id, owner.team_id, owner.jwt]);
        format!("{ID_PREFIX}{}", self.seal(ID_DOMAIN, &payload))
    }

    /// Verify an id's signature, whoever asks.
    pub(crate) fn open_id(&self, id: &str) -> Option<OwnedId> {
        let sealed = id.strip_prefix(ID_PREFIX)?;
        let payload = self.verified_payload(ID_DOMAIN, sealed)?;
        let (raw, model, key_id, team_id, jwt): IdPayload = leading(&payload, 5)?;
        (!raw.is_empty() && !model.is_empty() && !key_id.is_empty()).then_some(OwnedId {
            raw,
            model,
            owner: Owner {
                key_id,
                team_id,
                jwt,
            },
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
    ///
    /// Providers cap a metadata value at 512 characters. A JWT identity too
    /// long to fit is left out of the token (the object's id still carries
    /// it), so the create is never refused for it.
    pub(crate) fn sign_owner(&self, model: &str, owner: &Owner) -> String {
        let seal = |owner: &Owner| {
            let payload = serde_json::json!([model, owner.key_id, owner.team_id, owner.jwt]);
            self.seal(OWNER_DOMAIN, &payload)
        };
        let token = seal(owner);
        if token.len() <= MAX_METADATA_VALUE_CHARS || owner.jwt.is_none() {
            return token;
        }
        tracing::warn!(
            api_key_id = %owner.key_id,
            "JWT identity too long for the owner token; a list-settled batch is attributed \
             to the key alone",
        );
        seal(&owner.without_jwt())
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
                .and_then(|p| leading::<(String, String)>(&p, 2));
            return match opened {
                Some((raw, key_id)) if key_id == auth.entry.id && !raw.is_empty() => Ok(raw),
                _ => Err(ProxyError::JobObjectNotFound(after.to_string())),
            };
        }
        self.open_for(after, auth).map(|owned| owned.raw)
    }

    /// A `/v1/videos` id: the Model entry that accepted the task, the model
    /// name the caller addressed, the provider's task id, and the owner.
    /// Signed under its own domain, so it never passes as a jobs id or the
    /// reverse. Videos are billed at submit, so no token identity rides in
    /// it.
    pub(crate) fn sign_video_id(
        &self,
        entry_id: &str,
        alias: &str,
        task_id: &str,
        owner: &Owner,
    ) -> String {
        let payload = serde_json::json!([entry_id, alias, task_id, owner.key_id, owner.team_id]);
        self.seal(VIDEO_DOMAIN, &payload)
    }

    /// `(entry_id, alias, task_id)` of a video id the caller may use, or
    /// `None` for every other id alike.
    pub(crate) fn open_video_for(
        &self,
        id: &str,
        auth: &AuthenticatedKey,
    ) -> Option<(String, String, String)> {
        let (entry_id, alias, task_id, owner) = self.open_video(id)?;
        owner.admits(auth).then_some((entry_id, alias, task_id))
    }

    /// Verify a video id's signature, whoever asks.
    pub(crate) fn open_video(&self, id: &str) -> Option<(String, String, String, Owner)> {
        let payload = self.verified_payload(VIDEO_DOMAIN, id)?;
        let (entry_id, alias, task_id, key_id, team_id): (
            String,
            String,
            String,
            String,
            Option<String>,
        ) = leading(&payload, 5)?;
        let owner = Owner {
            key_id,
            team_id,
            jwt: None,
        };
        (!entry_id.is_empty()
            && !alias.is_empty()
            && !task_id.is_empty()
            && !owner.key_id.is_empty())
        .then_some((entry_id, alias, task_id, owner))
    }

    pub(crate) fn open_owner(&self, token: &str) -> Option<(String, Owner)> {
        let payload = self.verified_payload(OWNER_DOMAIN, token)?;
        let (model, key_id, team_id, jwt): OwnerPayload = leading(&payload, 4)?;
        (!model.is_empty() && !key_id.is_empty()).then_some((
            model,
            Owner {
                key_id,
                team_id,
                jwt,
            },
        ))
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
            jwt: None,
        }
    }

    fn jwt_owner(subject: &str) -> Owner {
        Owner {
            jwt: Some(CreatorJwt {
                subject: subject.into(),
                provider: "corp-sso".into(),
                claim_mapping: Some("by-group".into()),
                tags: [("cost_center".to_string(), "r&d".to_string())].into(),
            }),
            ..owner("k1", Some("t1"))
        }
    }

    #[test]
    fn a_jwt_creator_rides_in_the_id_and_the_token() {
        let signer = IdSigner::new(SECRET);
        let creator = jwt_owner("alice@example.com");
        let id = signer.sign_id("batch_1", "jobs-a", &creator);
        assert_eq!(signer.open_id(&id).unwrap().owner, creator);
        let token = signer.sign_owner("jobs-a", &creator);
        assert_eq!(signer.open_owner(&token).unwrap().1, creator);
    }

    #[test]
    fn an_owner_token_too_long_for_metadata_drops_only_the_jwt_identity() {
        let signer = IdSigner::new(SECRET);
        let creator = jwt_owner(&"s".repeat(400));
        let token = signer.sign_owner("jobs-a", &creator);
        assert!(token.len() <= MAX_METADATA_VALUE_CHARS);
        assert_eq!(
            signer.open_owner(&token).unwrap().1,
            owner("k1", Some("t1"))
        );
        // The id has no such limit and keeps it.
        let id = signer.sign_id("batch_1", "jobs-a", &creator);
        assert_eq!(signer.open_id(&id).unwrap().owner, creator);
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
            URL_SAFE_NO_PAD.encode(r#"["file-abc","jobs-a","k2",null,null]"#)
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
    fn a_video_id_round_trips_and_is_no_jobs_id() {
        let signer = IdSigner::new(SECRET);
        let creator = owner("k1", Some("t1"));
        // An alias or task id carrying `:` or `.` cannot break the framing.
        let id = signer.sign_video_id("m-1", "weird:alias", "ns:task.9", &creator);
        assert_eq!(
            signer.open_video(&id),
            Some((
                "m-1".into(),
                "weird:alias".into(),
                "ns:task.9".into(),
                creator.clone()
            ))
        );
        assert_eq!(signer.open_id(&format!("{ID_PREFIX}{id}")), None);
        let jobs = signer.sign_id("file-1", "m", &creator);
        assert_eq!(
            signer.open_video(jobs.strip_prefix(ID_PREFIX).unwrap()),
            None
        );
        // The unsigned shape video ids had before.
        let legacy =
            URL_SAFE_NO_PAD.encode(format!("m-1:{}:task-1", URL_SAFE_NO_PAD.encode("my-video")));
        assert_eq!(signer.open_video(&legacy), None);
        assert_eq!(
            IdSigner::new(b"another-secret-another-secret-xx").open_video(&id),
            None
        );
    }

    #[test]
    fn a_field_appended_by_a_later_release_is_ignored() {
        let signer = IdSigner::new(SECRET);
        let payload = serde_json::json!(["file-1", "m", "k1", null, null, "from-the-future"]);
        let id = format!("{ID_PREFIX}{}", signer.seal(ID_DOMAIN, &payload));
        assert_eq!(
            signer.open_id(&id).map(|o| o.raw),
            Some("file-1".to_string())
        );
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
