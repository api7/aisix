//! Owner-bound ids of the files / batches / fine-tuning surface.
//!
//! Every id the gateway hands out there is `aisix-<sealed>`. The sealed
//! payload names the provider's own id, the Model the object routes
//! through (by name and by id, so a rename does not strand the object), and
//! the API key that created the object with that key's team (and, for a JWT
//! caller, the token identity), encrypted and authenticated
//! with AES-256 key wrap with padding (RFC 5649) under a key derived from
//! the environment's secret (`id_signing_key`). The holder of an id learns
//! nothing from it, and nobody without the secret can mint or alter one.
//! Nothing is stored: the id itself proves who may use it, so every gateway
//! of the environment opens what any other minted.
//!
//! Sealing is deterministic, so the same object always gets the same id, as
//! callers that compare ids across responses expect. Two ids are equal
//! exactly when their payloads are, and that is all a sealed id reveals.
//! That holds within one format: an object whose id was issued in the earlier
//! format (below) is returned under a new id after the upgrade, and the old
//! id still opens. An id issued before ids carried the Model's own id keeps
//! being returned as it was.
//!
//! Each kind of sealed value — an id, an owner token, a list cursor, a video
//! id, a `/v1/responses` id — has a key of its own, derived (HKDF-SHA256)
//! under its own label, so one can never pass as another.
//!
//! A sealed value of the current format starts with [`SEALED_PREFIX`]. The
//! earlier format — ChaCha20-Poly1305 with a keyed hash of the payload as the
//! nonce, the kind as associated data — is still opened by every build but
//! the FIPS one, so an id issued before the upgrade keeps working.
//!
//! A caller may use an id when it is the creating key, or when both keys
//! belong to the same team. Anything else — another key's id, a tampered
//! one, a provider's raw id, an id of an unknown format — is answered as an
//! object that does not exist.
//!
//! A `/v1/responses` id is sealed the same way, with one difference: a raw
//! provider id is still accepted there, since ids were handed out unsealed
//! before and a client may hold one the provider issued to it directly.
//!
//! Lists cannot carry the proof in an id the caller already holds, so a
//! batch or fine-tuning job is created with an owner token in its
//! `metadata` ([`OWNER_METADATA_KEY`]), sealed the same way.

use aws_lc_rs::hkdf;
use aws_lc_rs::key_wrap::{AesKek, KeyWrapPadded, AES_256};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;

use crate::auth::AuthenticatedKey;
use crate::error::ProxyError;
use crate::state::ProxyState;

/// Prefix of every gateway-minted id.
pub(crate) const ID_PREFIX: &str = "aisix-";

/// The `metadata` key a batch or fine-tuning job carries its owner token
/// under. Reserved: a caller-supplied value is overwritten at create.
pub(crate) const OWNER_METADATA_KEY: &str = "aisix_owner";

/// Prefix of a `/v1/responses` id the gateway sealed. It keeps the provider's
/// `resp_`, which clients check to tell a response id from another one.
const RESPONSE_ID_PREFIX: &str = "resp_aisix-";

/// The providers' limit on one metadata value.
const MAX_METADATA_VALUE_CHARS: usize = 512;

/// `[raw, model, key_id, team_id, jwt]`, then the Model's id.
type IdPayload = (String, String, String, Option<String>, Option<CreatorJwt>);
/// `[model, key_id, team_id, jwt]`, then the Model's id.
type OwnerPayload = (String, String, Option<String>, Option<CreatorJwt>);

/// The first `n` elements of a payload array as `T`. Elements past them are
/// ignored, so a later release can append a field without the ids it signs
/// turning into 404s on a gateway still running this one.
fn leading<T: serde::de::DeserializeOwned>(payload: &[u8], n: usize) -> Option<T> {
    leading_and_next(payload, n).map(|(leading, _)| leading)
}

/// [`leading`], and the string after those elements when there is one.
fn leading_and_next<T: serde::de::DeserializeOwned>(
    payload: &[u8],
    n: usize,
) -> Option<(T, Option<String>)> {
    let mut fields: Vec<serde_json::Value> = serde_json::from_slice(payload).ok()?;
    if fields.len() < n {
        return None;
    }
    let next = fields.get(n).and_then(|v| v.as_str()).map(str::to_owned);
    fields.truncate(n);
    let leading = serde_json::from_value(serde_json::Value::Array(fields)).ok()?;
    Some((leading, next))
}

/// HKDF salt of every key derived from the secret, and the label of the
/// current format's keys.
const KDF_SALT: &[u8] = b"aisix/id-signing-key";
const WRAP_KEY_LABEL: &[u8] = b"aisix/ids/kwp-key/v2/";

/// What the sealed part of a value of the current format starts with. The
/// earlier format is bare base64url, which never contains a `.`.
const SEALED_PREFIX: &str = "v2.";

/// The kinds of sealed value, each sealed under a key of its own.
#[derive(Clone, Copy)]
enum Domain {
    Id,
    Owner,
    Cursor,
    Video,
    Response,
}

impl Domain {
    /// The kind's label: the associated data of the earlier format, and
    /// part of the key derivation of the current one.
    fn label(self) -> &'static [u8] {
        match self {
            Self::Id => b"aisix/jobs/id\0",
            Self::Owner => b"aisix/jobs/owner\0",
            Self::Cursor => b"aisix/jobs/cursor\0",
            Self::Video => b"aisix/videos/id\0",
            Self::Response => b"aisix/responses/id\0",
        }
    }
}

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

/// The Model an object routes through, as recorded when it was created.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JobModel {
    /// The name the creator addressed.
    pub name: String,
    /// The Model's own id. `None` in what an earlier release issued.
    pub id: Option<String>,
}

impl JobModel {
    fn append_id(&self, mut payload: serde_json::Value) -> serde_json::Value {
        if let (Some(id), Some(fields)) = (&self.id, payload.as_array_mut()) {
            fields.push(id.as_str().into());
        }
        payload
    }

    fn without_id(&self) -> Self {
        Self {
            name: self.name.clone(),
            id: None,
        }
    }
}

/// A verified id: the provider's id, the routing Model and the owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OwnedId {
    pub raw: String,
    pub model: JobModel,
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

/// Mints and opens ids under one environment's secret.
#[derive(Clone)]
pub(crate) struct IdSigner {
    id: WrapKey,
    owner: WrapKey,
    cursor: WrapKey,
    video: WrapKey,
    response: WrapKey,
    #[cfg(not(feature = "fips"))]
    legacy: legacy::Opener,
}

/// An AES-256 key-wrap key.
#[derive(Clone)]
struct WrapKey([u8; 32]);

struct WrapKeyLen;

impl hkdf::KeyType for WrapKeyLen {
    fn len(&self) -> usize {
        32
    }
}

impl WrapKey {
    fn derive(prk: &hkdf::Prk, domain: Domain) -> Self {
        let mut key = [0u8; 32];
        prk.expand(&[WRAP_KEY_LABEL, domain.label()], WrapKeyLen)
            .and_then(|okm| okm.fill(&mut key))
            .expect("one AES-256 key is within HKDF's output bound");
        Self(key)
    }

    fn kek(&self) -> AesKek {
        AesKek::new(&AES_256, &self.0).expect("a 32-byte key is an AES-256 key")
    }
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
        let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, KDF_SALT).extract(secret);
        Self {
            id: WrapKey::derive(&prk, Domain::Id),
            owner: WrapKey::derive(&prk, Domain::Owner),
            cursor: WrapKey::derive(&prk, Domain::Cursor),
            video: WrapKey::derive(&prk, Domain::Video),
            response: WrapKey::derive(&prk, Domain::Response),
            #[cfg(not(feature = "fips"))]
            legacy: legacy::Opener::new(secret),
        }
    }

    fn key(&self, domain: Domain) -> &WrapKey {
        match domain {
            Domain::Id => &self.id,
            Domain::Owner => &self.owner,
            Domain::Cursor => &self.cursor,
            Domain::Video => &self.video,
            Domain::Response => &self.response,
        }
    }

    /// `v2.` and the base64url of `payload` wrapped under `domain`'s key.
    fn seal(&self, domain: Domain, payload: &serde_json::Value) -> String {
        let plaintext = payload.to_string().into_bytes();
        let mut out = vec![0u8; plaintext.len() + 15];
        let len = self
            .key(domain)
            .kek()
            .wrap_with_padding(&plaintext, &mut out)
            .expect("an id payload is far below key wrap's length limit")
            .len();
        out.truncate(len);
        format!("{SEALED_PREFIX}{}", URL_SAFE_NO_PAD.encode(out))
    }

    /// The payload of `sealed` when it opens under `domain`.
    fn opened_payload(&self, domain: Domain, sealed: &str) -> Option<Vec<u8>> {
        let Some(wrapped) = sealed.strip_prefix(SEALED_PREFIX) else {
            #[cfg(not(feature = "fips"))]
            return self.legacy.open(domain, sealed);
            #[cfg(feature = "fips")]
            return None;
        };
        let wrapped = URL_SAFE_NO_PAD.decode(wrapped).ok()?;
        let mut out = vec![0u8; wrapped.len()];
        let plaintext = self
            .key(domain)
            .kek()
            .unwrap_with_padding(&wrapped, &mut out)
            .ok()?;
        Some(plaintext.to_vec())
    }

    /// The id handed to the caller for provider id `raw`.
    pub(crate) fn sign_id(&self, raw: &str, model: &JobModel, owner: &Owner) -> String {
        let payload = model.append_id(serde_json::json!([
            raw,
            model.name,
            owner.key_id,
            owner.team_id,
            owner.jwt
        ]));
        format!("{ID_PREFIX}{}", self.seal(Domain::Id, &payload))
    }

    /// Open an id, whoever asks.
    pub(crate) fn open_id(&self, id: &str) -> Option<OwnedId> {
        let sealed = id.strip_prefix(ID_PREFIX)?;
        let payload = self.opened_payload(Domain::Id, sealed)?;
        let ((raw, name, key_id, team_id, jwt), id): (IdPayload, _) =
            leading_and_next(&payload, 5)?;
        (!raw.is_empty() && !name.is_empty() && !key_id.is_empty()).then_some(OwnedId {
            raw,
            model: JobModel { name, id },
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
    /// Providers cap a metadata value at 512 characters, so the create is
    /// never refused for the token: what does not fit is left out — the
    /// Model's id, then the JWT identity, then the Model name (all stay in
    /// the object's id). Without the Model a list still shows the object to
    /// its owner and team, but leaves billing a finished batch to a retrieve
    /// by id.
    pub(crate) fn sign_owner(&self, model: &JobModel, owner: &Owner) -> String {
        let seal = |model: &JobModel, owner: &Owner| {
            let payload = model.append_id(serde_json::json!([
                model.name,
                owner.key_id,
                owner.team_id,
                owner.jwt
            ]));
            self.seal(Domain::Owner, &payload)
        };
        let fits = |token: &String| token.len() <= MAX_METADATA_VALUE_CHARS;
        let named = model.without_id();
        if let Some(token) = [model, &named]
            .map(|m| seal(m, owner))
            .into_iter()
            .find(fits)
        {
            return token;
        }
        let owner = owner.without_jwt();
        if let Some(token) = [model, &named]
            .map(|m| seal(m, &owner))
            .into_iter()
            .find(fits)
        {
            tracing::warn!(
                api_key_id = %owner.key_id,
                "JWT identity too long for the owner token; a list-settled batch is attributed \
                 to the key alone",
            );
            return token;
        }
        tracing::warn!(
            api_key_id = %owner.key_id,
            "Model name too long for the owner token; a finished batch is billed when it is \
             retrieved by id rather than when it is listed",
        );
        let unnamed = JobModel {
            name: String::new(),
            id: None,
        };
        seal(&unnamed, &owner)
    }

    /// A list position the caller can resume from when a page ran out of
    /// scan budget before finding its own entries. It names an upstream
    /// position, never an object, and opens only for the key it was issued
    /// to.
    pub(crate) fn sign_cursor(&self, raw: &str, auth: &AuthenticatedKey) -> String {
        let payload = serde_json::json!([raw, auth.entry.id]);
        format!("{CURSOR_PREFIX}{}", self.seal(Domain::Cursor, &payload))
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
                .opened_payload(Domain::Cursor, sealed)
                .and_then(|p| leading::<(String, String)>(&p, 2));
            return match opened {
                Some((raw, key_id)) if key_id == auth.entry.id && !raw.is_empty() => Ok(raw),
                _ => Err(ProxyError::JobObjectNotFound(after.to_string())),
            };
        }
        self.open_for(after, auth).map(|owned| owned.raw)
    }

    /// A `/v1/videos` id: the Model entry that accepted the task, the model
    /// the caller addressed, the provider's task id, and the owner.
    /// Sealed under its own domain, so it never passes as a jobs id or the
    /// reverse. Videos are billed at submit, so no token identity rides in
    /// it.
    pub(crate) fn sign_video_id(
        &self,
        entry_id: &str,
        addressed: &JobModel,
        task_id: &str,
        owner: &Owner,
    ) -> String {
        let payload = addressed.append_id(serde_json::json!([
            entry_id,
            addressed.name,
            task_id,
            owner.key_id,
            owner.team_id
        ]));
        self.seal(Domain::Video, &payload)
    }

    /// `(entry_id, addressed, task_id)` of a video id the caller may use, or
    /// `None` for every other id alike.
    pub(crate) fn open_video_for(
        &self,
        id: &str,
        auth: &AuthenticatedKey,
    ) -> Option<(String, JobModel, String)> {
        let (entry_id, addressed, task_id, owner) = self.open_video(id)?;
        owner.admits(auth).then_some((entry_id, addressed, task_id))
    }

    /// Open a video id, whoever asks.
    pub(crate) fn open_video(&self, id: &str) -> Option<(String, JobModel, String, Owner)> {
        let payload = self.opened_payload(Domain::Video, id)?;
        let ((entry_id, name, task_id, key_id, team_id), id): (
            (String, String, String, String, Option<String>),
            _,
        ) = leading_and_next(&payload, 5)?;
        let owner = Owner {
            key_id,
            team_id,
            jwt: None,
        };
        (!entry_id.is_empty()
            && !name.is_empty()
            && !task_id.is_empty()
            && !owner.key_id.is_empty())
        .then_some((entry_id, JobModel { name, id }, task_id, owner))
    }

    /// The `/v1/responses` id handed to the caller for `inner` — the id it
    /// would get unsealed, a routing group's context tag included — served
    /// by Model `model`. Access is key- and team-based, so no token identity
    /// rides in it.
    pub(crate) fn sign_response_id(&self, inner: &str, model: &str, owner: &Owner) -> String {
        let payload = serde_json::json!([inner, model, owner.key_id, owner.team_id]);
        format!(
            "{RESPONSE_ID_PREFIX}{}",
            self.seal(Domain::Response, &payload)
        )
    }

    fn open_response(&self, id: &str) -> Option<(String, Owner)> {
        let sealed = id.strip_prefix(RESPONSE_ID_PREFIX)?;
        let payload = self.opened_payload(Domain::Response, sealed)?;
        let (inner, _model, key_id, team_id): (String, String, String, Option<String>) =
            leading(&payload, 4)?;
        (!inner.is_empty() && !key_id.is_empty()).then_some((
            inner,
            Owner {
                key_id,
                team_id,
                jwt: None,
            },
        ))
    }

    /// The Model (when the token had room for it) and the owner.
    pub(crate) fn open_owner(&self, token: &str) -> Option<(Option<JobModel>, Owner)> {
        let payload = self.opened_payload(Domain::Owner, token)?;
        let ((name, key_id, team_id, jwt), id): (OwnerPayload, _) = leading_and_next(&payload, 4)?;
        (!key_id.is_empty()).then_some((
            (!name.is_empty()).then_some(JobModel { name, id }),
            Owner {
                key_id,
                team_id,
                jwt,
            },
        ))
    }
}

/// Opens the sealed ids inside one caller's request, under the environment's
/// secret. A deployment without a secret issues no sealed id, so there one
/// that claims to be sealed never verifies.
pub(crate) struct IdOpener<'a> {
    state: &'a ProxyState,
    snapshot: &'a aisix_core::AisixSnapshot,
    auth: &'a AuthenticatedKey,
    /// Derived when the first sealed id is met: most requests carry none,
    /// a batch file may carry one a line.
    signer: std::sync::OnceLock<Option<IdSigner>>,
}

impl<'a> IdOpener<'a> {
    pub(crate) fn new(
        state: &'a ProxyState,
        snapshot: &'a aisix_core::AisixSnapshot,
        auth: &'a AuthenticatedKey,
    ) -> Self {
        Self {
            state,
            snapshot,
            auth,
            signer: std::sync::OnceLock::new(),
        }
    }

    fn signer(&self) -> Option<&IdSigner> {
        self.signer
            .get_or_init(|| {
                environment_secret(self.state, self.snapshot).map(|secret| IdSigner::new(&secret))
            })
            .as_ref()
    }

    /// The id a sealed `/v1/responses` id wraps, once the caller is found to
    /// be its owner. `Ok(None)` for an id that is not sealed, which is used
    /// as sent; a sealed one that does not verify or belongs to someone else
    /// reads as a response that does not exist.
    pub(crate) fn response_id(&self, id: &str) -> Result<Option<String>, ProxyError> {
        if !id.starts_with(RESPONSE_ID_PREFIX) {
            return Ok(None);
        }
        match self.signer().and_then(|s| s.open_response(id)) {
            Some((inner, owner)) if owner.admits(self.auth) => Ok(Some(inner)),
            _ => Err(ProxyError::PreviousResponseNotFound(id.to_string())),
        }
    }

    /// Whether `id` is sealed under this environment's secret, whoever owns
    /// it. A passthrough upstream may be a gateway that seals ids of its own.
    pub(crate) fn sealed_here(&self, id: &str) -> bool {
        id.starts_with(RESPONSE_ID_PREFIX)
            && self.signer().is_some_and(|s| s.open_response(id).is_some())
    }

    /// Replace a Files API id with the provider's own. An id the gateway did
    /// not issue stays as sent; one the caller may not use is refused as the
    /// Files API refuses it.
    pub(crate) fn open_file_id(&self, slot: &mut serde_json::Value) -> Result<(), ProxyError> {
        let Some(id) = slot.as_str().filter(|id| id.starts_with(ID_PREFIX)) else {
            return Ok(());
        };
        let owned = match self.signer() {
            Some(signer) => signer.open_for(id, self.auth)?,
            None => return Err(ProxyError::JobObjectNotFound(id.to_string())),
        };
        *slot = serde_json::Value::String(owned.raw);
        Ok(())
    }
}

/// Whether a string is a sealed id of either kind, whether or not it opens.
pub(crate) fn is_sealed(text: &str) -> bool {
    text.starts_with(ID_PREFIX) || text.starts_with(RESPONSE_ID_PREFIX)
}

/// Whether `text` could hold a sealed `/v1/responses` id.
pub(crate) fn mentions_sealed_response_id(text: &[u8]) -> bool {
    mentions(text, RESPONSE_ID_PREFIX)
}

/// Whether `text` could hold a sealed file or `/v1/responses` id: the
/// prefix of the second contains the first's.
pub(crate) fn mentions_sealed_id(text: &[u8]) -> bool {
    mentions(text, ID_PREFIX)
}

/// JSON may spell any character of the prefix as an escape, so a text that
/// escapes an ASCII one could hold it too.
fn mentions(text: &[u8], prefix: &str) -> bool {
    text.windows(prefix.len()).any(|w| w == prefix.as_bytes())
        || text
            .windows(5)
            .any(|w| w.starts_with(b"\\u00") && matches!(w[4], b'2'..=b'7'))
}

/// Seals the ids of the responses one caller is given.
#[derive(Clone)]
pub(crate) struct ResponseSealer {
    signer: IdSigner,
    owner: Owner,
}

/// Written out so the key can never be printed.
impl std::fmt::Debug for ResponseSealer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ResponseSealer")
    }
}

impl ResponseSealer {
    /// `None` without a signing secret: ids then leave as they are.
    pub(crate) fn new(
        state: &ProxyState,
        snapshot: &aisix_core::AisixSnapshot,
        auth: &AuthenticatedKey,
    ) -> Option<Self> {
        environment_secret(state, snapshot).map(|secret| Self {
            signer: IdSigner::new(&secret),
            owner: Owner::of(auth),
        })
    }

    pub(crate) fn seal(&self, inner: &str, model: &str) -> String {
        self.signer.sign_response_id(inner, model, &self.owner)
    }
}

/// The earlier format: ChaCha20-Poly1305, keyed by HKDF-SHA256 of the secret,
/// with the payload's keyed hash as the nonce and the kind as associated
/// data. Opened so that ids issued before the upgrade keep working; never
/// written. The FIPS build has no ChaCha20-Poly1305 and does not open it.
#[cfg(not(feature = "fips"))]
mod legacy {
    use aws_lc_rs::aead::{Aad, LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305, NONCE_LEN};
    use aws_lc_rs::hkdf;
    #[cfg(test)]
    use aws_lc_rs::hmac;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine as _;

    use super::{Domain, KDF_SALT};

    const AEAD_KEY_LABEL: &[u8] = b"aisix/ids/aead-key/v1";
    #[cfg(test)]
    const NONCE_KEY_LABEL: &[u8] = b"aisix/ids/nonce-key/v1";

    #[derive(Clone)]
    pub(super) struct Opener {
        aead: std::sync::Arc<LessSafeKey>,
        #[cfg(test)]
        nonce_key: hmac::Key,
    }

    impl Opener {
        pub(super) fn new(secret: &[u8]) -> Self {
            let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, KDF_SALT).extract(secret);
            let aead: UnboundKey = prk
                .expand(&[AEAD_KEY_LABEL], &CHACHA20_POLY1305)
                .expect("one AEAD key is within HKDF's output bound")
                .into();
            #[cfg(test)]
            let nonce_key: hmac::Key = prk
                .expand(&[NONCE_KEY_LABEL], hmac::HMAC_SHA256)
                .expect("one HMAC key is within HKDF's output bound")
                .into();
            Self {
                aead: std::sync::Arc::new(LessSafeKey::new(aead)),
                #[cfg(test)]
                nonce_key,
            }
        }

        pub(super) fn open(&self, domain: Domain, sealed: &str) -> Option<Vec<u8>> {
            let bytes = URL_SAFE_NO_PAD.decode(sealed).ok()?;
            if bytes.len() < NONCE_LEN {
                return None;
            }
            let (nonce, ciphertext) = bytes.split_at(NONCE_LEN);
            let nonce = Nonce::try_assume_unique_for_key(nonce).ok()?;
            let mut buf = ciphertext.to_vec();
            let plaintext = self
                .aead
                .open_in_place(nonce, Aad::from(domain.label()), &mut buf)
                .ok()?;
            Some(plaintext.to_vec())
        }

        /// What a release before the current format handed out.
        #[cfg(test)]
        pub(super) fn seal(&self, domain: Domain, payload: &serde_json::Value) -> String {
            let mut sealed = payload.to_string().into_bytes();
            let mut ctx = hmac::Context::with_key(&self.nonce_key);
            ctx.update(domain.label());
            ctx.update(&sealed);
            let mut nonce = [0u8; NONCE_LEN];
            nonce.copy_from_slice(&ctx.sign().as_ref()[..NONCE_LEN]);
            self.aead
                .seal_in_place_append_tag(
                    Nonce::assume_unique_for_key(nonce),
                    Aad::from(domain.label()),
                    &mut sealed,
                )
                .unwrap();
            let mut out = nonce.to_vec();
            out.append(&mut sealed);
            URL_SAFE_NO_PAD.encode(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Model as an earlier release recorded it.
    fn named(name: &str) -> JobModel {
        JobModel {
            name: name.into(),
            id: None,
        }
    }

    #[test]
    fn a_sealed_id_is_noticed_however_json_spells_it() {
        for text in [
            r#""resp_aisix-v2.x""#,
            r#""\u0072esp_aisix-v2.x""#,
            r#""resp\u005faisix\u002dv2.x""#,
        ] {
            assert!(mentions_sealed_response_id(text.as_bytes()), "{text}");
            assert!(mentions_sealed_id(text.as_bytes()), "{text}");
        }
        assert!(!mentions_sealed_response_id(br#""resp_1 caf\u00e9\n""#));
    }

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

    /// What an id or a token decodes to, for a holder without the secret.
    fn decoded(sealed: &str) -> String {
        let sealed = sealed.strip_prefix(ID_PREFIX).unwrap_or(sealed);
        let bytes = URL_SAFE_NO_PAD
            .decode(sealed.strip_prefix(SEALED_PREFIX).unwrap())
            .unwrap();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[test]
    fn a_sealed_id_or_token_reveals_nothing_of_its_owner() {
        let signer = IdSigner::new(SECRET);
        let creator = Owner {
            key_id: "key-of-alice".into(),
            team_id: Some("team-of-alice".into()),
            ..jwt_owner("alice@example.com")
        };
        let sealed = [
            signer.sign_id("batch_1", &named("jobs-a"), &creator),
            signer.sign_owner(&named("jobs-a"), &creator),
            signer.sign_video_id("m-1", &named("my-video"), "task-1", &creator),
            signer.seal(
                Domain::Cursor,
                &serde_json::json!(["batch_1", "key-of-alice"]),
            ),
        ];
        for s in &sealed {
            let plain = decoded(s);
            for secret in [
                "alice",
                "corp-sso",
                "by-group",
                "cost_center",
                "batch_1",
                "jobs-a",
                "task-1",
            ] {
                assert!(!plain.contains(secret), "{s} decodes to {secret:?}");
            }
        }
    }

    /// The e2e harness seals ids itself (`tests/e2e/src/harness/job-ids.ts`);
    /// these are its outputs, so the two cannot drift apart unnoticed.
    #[test]
    fn ids_match_the_e2e_harness() {
        let signer = IdSigner::new(SECRET);
        assert_eq!(
            signer.sign_id("file-abc", &named("jobs-a"), &owner("k1", Some("t1"))),
            "aisix-v2.KYIwHSBA_E1Ea0cAVbiGDTKjq9j8P1h6Zq4CW8ckp7uMHHyR_nNpIfqgKKyE8T52"
        );
        assert_eq!(
            signer.sign_video_id("m-1", &named("my-video"), "task-1", &owner("k1", None)),
            "v2.znZaX_qFqcncVovyM4vTHPNLNHpC1IMw-Ml71IvkE6mAVTeEYv7AlLmuhAYBDr8Z"
        );
    }

    /// What the release before the current format handed out, under
    /// [`SECRET`].
    const LEGACY_ID: &str =
        "aisix-0gljyWBjVfJvDptzNlCl7c4lz2DDDHpvgT4LflOECZFh-Er6gN2LvzQM5uyh613V3xeGn-xWYPB_Qljcb9P9XQ";
    const LEGACY_VIDEO_ID: &str =
        "dzOYURTR5rJHpU8F5qMVglSO2QbUJRS-yfW0p9wPHZp8B1d3M9Vg25X07hOxMofzjRzAqcGm3kOSW4jrpidq0g0";

    /// Every build but the FIPS one opens what an earlier release issued.
    #[test]
    fn an_id_of_the_earlier_format_opens_except_in_the_fips_build() {
        let signer = IdSigner::new(SECRET);
        let opened = signer.open_id(LEGACY_ID);
        let video = signer.open_video(LEGACY_VIDEO_ID);
        if cfg!(feature = "fips") {
            assert_eq!(opened, None);
            assert_eq!(video, None);
            return;
        }
        assert_eq!(
            opened,
            Some(OwnedId {
                raw: "file-abc".into(),
                model: named("jobs-a"),
                owner: owner("k1", Some("t1")),
            })
        );
        assert_eq!(
            video,
            Some((
                "m-1".into(),
                named("my-video"),
                "task-1".into(),
                owner("k1", None)
            ))
        );
    }

    /// An owner token and a cursor of the earlier format open too, each
    /// only as its own kind.
    #[cfg(not(feature = "fips"))]
    #[test]
    fn a_token_and_a_cursor_of_the_earlier_format_open() {
        let signer = IdSigner::new(SECRET);
        let creator = jwt_owner("alice@example.com");
        let token = signer.legacy.seal(
            Domain::Owner,
            &serde_json::json!(["jobs-a", creator.key_id, creator.team_id, creator.jwt]),
        );
        assert_eq!(
            signer.open_owner(&token),
            Some((Some(named("jobs-a")), creator))
        );
        assert_eq!(signer.open_id(&format!("{ID_PREFIX}{token}")), None);
        let cursor = signer
            .legacy
            .seal(Domain::Cursor, &serde_json::json!(["batch_9", "k1"]));
        assert_eq!(
            signer.opened_payload(Domain::Cursor, &cursor),
            Some(br#"["batch_9","k1"]"#.to_vec())
        );
        assert_eq!(signer.open_owner(&cursor), None);
        // The vectors above are this sealing's own output.
        assert_eq!(
            format!(
                "{ID_PREFIX}{}",
                signer.legacy.seal(
                    Domain::Id,
                    &serde_json::json!(["file-abc", "jobs-a", "k1", "t1", null])
                )
            ),
            LEGACY_ID
        );
    }

    #[test]
    fn the_same_object_always_gets_the_same_id() {
        let signer = IdSigner::new(SECRET);
        let creator = owner("k1", Some("t1"));
        assert_eq!(
            signer.sign_id("file-1", &named("m"), &creator),
            IdSigner::new(SECRET).sign_id("file-1", &named("m"), &creator)
        );
        assert_ne!(
            signer.sign_id("file-1", &named("m"), &creator),
            signer.sign_id("file-2", &named("m"), &creator)
        );
    }

    #[test]
    fn a_jwt_creator_rides_in_the_id_and_the_token() {
        let signer = IdSigner::new(SECRET);
        let creator = jwt_owner("alice@example.com");
        let id = signer.sign_id("batch_1", &named("jobs-a"), &creator);
        assert_eq!(signer.open_id(&id).unwrap().owner, creator);
        let token = signer.sign_owner(&named("jobs-a"), &creator);
        assert_eq!(signer.open_owner(&token).unwrap().1, creator);
    }

    #[test]
    fn an_owner_token_never_exceeds_the_metadata_limit() {
        let signer = IdSigner::new(SECRET);
        // 120 characters, the longest name the control plane accepts, of
        // three bytes each.
        let model = "模".repeat(120);
        let creator = Owner {
            key_id: "c3a5f1de-2b7e-4c1a-9a0e-5d4b2f8e6a71".into(),
            team_id: Some("0f9e8d7c-6b5a-4938-8271-605f4e3d2c1b".into()),
            ..jwt_owner(&"s".repeat(200))
        };
        let token = signer.sign_owner(&named(&model), &creator);
        assert!(token.len() <= MAX_METADATA_VALUE_CHARS, "{}", token.len());
        let (opened_model, opened_owner) = signer.open_owner(&token).unwrap();
        assert_eq!(opened_model, None);
        assert_eq!(opened_owner, creator.without_jwt());
        // A name that fits is kept once the JWT identity is dropped.
        let token = signer.sign_owner(&named("jobs-a"), &creator);
        assert!(token.len() <= MAX_METADATA_VALUE_CHARS);
        assert_eq!(signer.open_owner(&token).unwrap().0, Some(named("jobs-a")));
    }

    #[test]
    fn an_owner_token_too_long_for_metadata_drops_only_the_jwt_identity() {
        let signer = IdSigner::new(SECRET);
        let creator = jwt_owner(&"s".repeat(400));
        let token = signer.sign_owner(&named("jobs-a"), &creator);
        assert!(token.len() <= MAX_METADATA_VALUE_CHARS);
        assert_eq!(
            signer.open_owner(&token).unwrap().1,
            owner("k1", Some("t1"))
        );
        // The id has no such limit and keeps it.
        let id = signer.sign_id("batch_1", &named("jobs-a"), &creator);
        assert_eq!(signer.open_id(&id).unwrap().owner, creator);
    }

    /// The Model's id is appended after what the earlier releases read, and
    /// is the first thing an owner token gives up when it runs out of room.
    #[test]
    fn an_id_and_a_token_carry_the_models_own_id() {
        let signer = IdSigner::new(SECRET);
        let model = JobModel {
            name: "jobs-a".into(),
            id: Some("6f1c2d3e-4b5a-4687-9a8b-7c6d5e4f3a2b".into()),
        };
        let creator = jwt_owner("alice@example.com");
        let id = signer.sign_id("file-1", &model, &creator);
        assert_eq!(signer.open_id(&id).unwrap().model, model);
        let sealed = id.strip_prefix(ID_PREFIX).unwrap();
        let payload = signer.opened_payload(Domain::Id, sealed).unwrap();
        let (raw, name, ..): IdPayload = leading(&payload, 5).unwrap();
        assert_eq!((raw.as_str(), name.as_str()), ("file-1", "jobs-a"));

        let token = signer.sign_owner(&model, &creator);
        assert_eq!(
            signer.open_owner(&token),
            Some((Some(model.clone()), creator))
        );
        let long = jwt_owner(&"s".repeat(260));
        let token = signer.sign_owner(&model, &long);
        assert!(token.len() <= MAX_METADATA_VALUE_CHARS);
        assert_eq!(
            signer.open_owner(&token),
            Some((Some(named("jobs-a")), long))
        );
    }

    #[test]
    fn an_id_round_trips_and_carries_its_owner() {
        let signer = IdSigner::new(SECRET);
        let id = signer.sign_id("file-abc", &named("jobs-a"), &owner("k1", Some("t1")));
        assert!(id.starts_with(ID_PREFIX));
        assert_eq!(
            signer.open_id(&id),
            Some(OwnedId {
                raw: "file-abc".into(),
                model: named("jobs-a"),
                owner: owner("k1", Some("t1")),
            })
        );
    }

    #[test]
    fn a_tampered_foreign_or_unsigned_id_does_not_open() {
        let signer = IdSigner::new(SECRET);
        let id = signer.sign_id("file-abc", &named("jobs-a"), &owner("k1", None));

        // Another environment's secret.
        assert_eq!(
            IdSigner::new(b"another-secret-another-secret-xx").open_id(&id),
            None
        );
        // Any flipped byte.
        let wrapped = id
            .strip_prefix(ID_PREFIX)
            .unwrap()
            .strip_prefix(SEALED_PREFIX)
            .unwrap();
        let bytes = URL_SAFE_NO_PAD.decode(wrapped).unwrap();
        for i in [0, bytes.len() / 2, bytes.len() - 1] {
            let mut forged = bytes.clone();
            forged[i] ^= 1;
            let forged = format!(
                "{ID_PREFIX}{SEALED_PREFIX}{}",
                URL_SAFE_NO_PAD.encode(forged)
            );
            assert_eq!(signer.open_id(&forged), None, "byte {i} flipped");
        }
        // The current format's body without its marker.
        assert_eq!(signer.open_id(&format!("{ID_PREFIX}{wrapped}")), None);
        // The readable, HMAC-tagged shape an earlier build issued.
        let readable = format!(
            "{ID_PREFIX}{}.{}",
            URL_SAFE_NO_PAD.encode(r#"["file-abc","jobs-a","k1",null,null]"#),
            URL_SAFE_NO_PAD.encode([0u8; 16])
        );
        assert_eq!(signer.open_id(&readable), None);
        // The unsigned shape ids had before they carried an owner.
        let legacy = format!(
            "{ID_PREFIX}{}",
            URL_SAFE_NO_PAD.encode("file-abc;model,jobs-a")
        );
        assert_eq!(signer.open_id(&legacy), None);
        // A provider's raw id.
        assert_eq!(signer.open_id("file-abc"), None);
        // An owner token is never an id, nor the reverse.
        let token = signer.sign_owner(&named("jobs-a"), &owner("k1", None));
        assert_eq!(signer.open_id(&format!("{ID_PREFIX}{token}")), None);
        assert_eq!(signer.open_owner(id.strip_prefix(ID_PREFIX).unwrap()), None);
    }

    #[test]
    fn a_video_id_round_trips_and_is_no_jobs_id() {
        let signer = IdSigner::new(SECRET);
        let creator = owner("k1", Some("t1"));
        // An alias or task id carrying `:` or `.` cannot break the framing.
        let addressed = JobModel {
            name: "weird:alias".into(),
            id: Some("g-1".into()),
        };
        let id = signer.sign_video_id("m-1", &addressed, "ns:task.9", &creator);
        assert_eq!(
            signer.open_video(&id),
            Some((
                "m-1".into(),
                addressed.clone(),
                "ns:task.9".into(),
                creator.clone()
            ))
        );
        assert_eq!(signer.open_id(&format!("{ID_PREFIX}{id}")), None);
        let jobs = signer.sign_id("file-1", &named("m"), &creator);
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
        let payload =
            serde_json::json!(["file-1", "m", "k1", null, null, "m-1", "from-the-future"]);
        let id = format!("{ID_PREFIX}{}", signer.seal(Domain::Id, &payload));
        assert!(id.starts_with("aisix-v2."));
        assert_eq!(
            signer.open_id(&id).map(|o| o.raw),
            Some("file-1".to_string())
        );
    }

    #[test]
    fn an_owner_token_round_trips() {
        let signer = IdSigner::new(SECRET);
        let token = signer.sign_owner(&named("jobs-a"), &owner("k1", Some("t1")));
        assert_eq!(
            signer.open_owner(&token),
            Some((Some(named("jobs-a")), owner("k1", Some("t1"))))
        );
        assert_eq!(signer.open_owner("garbage"), None);
    }
}
