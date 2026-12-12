//! The opaque carrier for an assistant turn's reasoning state on an ingress
//! protocol that has no place of its own for it.
//!
//! When the gateway converts protocols, what an upstream returned and the
//! ingress cannot render — the turn's [`ReasoningItem`]s and, for the
//! message fields, whatever the ingress does not show — is packed into one
//! string the client echoes back unchanged (the Responses API's
//! `encrypted_content`). On the next request the string is unpacked and the
//! state goes back only to a target that can read it
//! ([`TurnState::restore_onto`]). The gateway does not need to know the
//! fields: what it does not render rides along.
//!
//! Wire shape: [`PREFIX`] followed by the URL-safe, unpadded base64 of a
//! 12-byte random nonce and the ChaCha20-Poly1305 sealing of the JSON of a
//! [`TurnState`], under a key derived (HKDF-SHA256) from the environment's
//! `id_signing_key`, with the prefix as associated data. The client can
//! neither read nor forge it; one that does not open (tampered, sealed in
//! another environment, unknown version) carries nothing. Without a key no
//! envelope is written and none is read.
//!
//! The prefix stays inside the context-affinity family (`aisix_enc_v1:`)
//! and the sealed part never contains `;`: gateways that predate the
//! envelope read such a value as an affinity tag that does not decode and
//! strip it, so an envelope reaching one in a rolling upgrade or after a
//! rollback degrades to the readable reasoning text instead of reaching
//! an upstream.
//!
//! An envelope never reaches an upstream: it is unpacked on a converting
//! ingress and removed from a body forwarded natively.

use base64::Engine as _;
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305, NONCE_LEN};
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::chat::ChatMessage;
use crate::reasoning_state::{RawWire, ReasoningBlock, ReasoningItem};

/// The prefix of every envelope this release writes.
pub const PREFIX: &str = "aisix_enc_v1:state_v1.";

/// What every envelope version starts with: a later version is still
/// recognised (and removed) here even though it does not open.
const VERSION_FAMILY: &str = "aisix_enc_v1:state_";

fn b64() -> base64::engine::GeneralPurpose {
    base64::engine::general_purpose::URL_SAFE_NO_PAD
}

/// Whether a string is an envelope of any version (whether or not it opens).
pub fn is_envelope(value: &str) -> bool {
    value.starts_with(VERSION_FAMILY)
}

/// The key envelopes are sealed under, derived from the environment's
/// signing secret.
#[derive(Clone)]
pub struct EnvelopeKey(LessSafeKey);

impl std::fmt::Debug for EnvelopeKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EnvelopeKey(..)")
    }
}

impl EnvelopeKey {
    pub fn derive(secret: &[u8]) -> Self {
        // The salt every key derived from this secret shares; the label
        // keeps this key apart from the job-id keys derived beside it.
        let unbound: UnboundKey =
            ring::hkdf::Salt::new(ring::hkdf::HKDF_SHA256, b"aisix/id-signing-key")
                .extract(secret)
                .expand(&[b"aisix/reasoning-state/aead-key/v1"], &CHACHA20_POLY1305)
                .expect("an HKDF output of one AEAD key is within bounds")
                .into();
        Self(LessSafeKey::new(unbound))
    }
}

/// Message fields the gateway models itself. An envelope never sets them:
/// they are the turn the client replayed, not state an upstream left on it.
const MODELLED_FIELDS: &[&str] = &[
    "role",
    "content",
    "content_blocks",
    "name",
    "tool_call_id",
    "tool_calls",
    "function_call",
    "thinking_blocks",
    "reasoning_content",
];

/// `null` or an empty string, array or object: what an upstream writes on
/// every message (`refusal: null`, `annotations: []`) whatever it returned,
/// so it is not state.
pub fn holds_nothing(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}

/// One assistant turn's carried state.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnState {
    /// The turn's reasoning items, in upstream order, each with its origin.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<ReasoningItem>,
    /// The assistant message's fields the ingress has no place for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<CarriedFields>,
}

/// Assistant message fields kept verbatim, and the provider key whose
/// upstream returned them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarriedFields {
    pub provider_key: String,
    pub fields: Map<String, Value>,
}

impl CarriedFields {
    /// The fields of `extra` the ingress does not render (`rendered`), as
    /// returned by `provider_key`'s upstream. `None` when none is left.
    pub fn unrendered(
        extra: &Map<String, Value>,
        rendered: &[&str],
        provider_key: &str,
    ) -> Option<Self> {
        let fields: Map<String, Value> = extra
            .iter()
            .filter(|(k, v)| !rendered.contains(&k.as_str()) && !holds_nothing(v))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        (!fields.is_empty() && !provider_key.is_empty()).then(|| Self {
            provider_key: provider_key.to_owned(),
            fields,
        })
    }

    /// Fold one streamed fragment of a field: strings and arrays continue
    /// the value streamed so far, anything else replaces it. A `null`
    /// fragment carries nothing.
    pub fn merge_streamed(fields: &mut Map<String, Value>, key: &str, value: &Value) {
        if holds_nothing(value) {
            return;
        }
        match (fields.get_mut(key), value) {
            (Some(Value::String(so_far)), Value::String(more)) => so_far.push_str(more),
            (Some(Value::Array(so_far)), Value::Array(more)) => so_far.extend(more.iter().cloned()),
            _ => {
                fields.insert(key.to_owned(), value.clone());
            }
        }
    }
}

impl TurnState {
    pub fn is_empty(&self) -> bool {
        self.items.is_empty() && self.fields.is_none()
    }

    /// The envelope sealed under `key`, `None` for an empty state.
    pub fn seal(&self, key: &EnvelopeKey) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        // A Gemini answer part's text is the answer the client already
        // holds, after any output masking; the envelope keeps its signature
        // only, so it never carries text the client was not shown.
        let mut state = self.clone();
        for item in &mut state.items {
            if let ReasoningBlock::Raw {
                wire: RawWire::Gemini,
                block,
            } = &mut item.block
            {
                *block = crate::gemini::response::without_answer_text(block);
            }
        }
        let mut sealed = serde_json::to_vec(&state).ok()?;
        let mut nonce = [0u8; NONCE_LEN];
        SystemRandom::new().fill(&mut nonce).ok()?;
        key.0
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(PREFIX.as_bytes()),
                &mut sealed,
            )
            .ok()?;
        let mut out = nonce.to_vec();
        out.append(&mut sealed);
        Some(format!("{PREFIX}{}", b64().encode(out)))
    }

    /// The state an envelope sealed under `key` carries; `None` for any
    /// other string and for an envelope that does not open.
    pub fn open(value: &str, key: &EnvelopeKey) -> Option<Self> {
        let bytes = b64().decode(value.strip_prefix(PREFIX)?).ok()?;
        if bytes.len() < NONCE_LEN {
            return None;
        }
        let (nonce, sealed) = bytes.split_at(NONCE_LEN);
        let mut sealed = sealed.to_vec();
        let plain = key
            .0
            .open_in_place(
                Nonce::try_assume_unique_for_key(nonce).ok()?,
                Aad::from(PREFIX.as_bytes()),
                &mut sealed,
            )
            .ok()?;
        serde_json::from_slice(plain).ok()
    }

    /// Give `message` the part of this state the target served by
    /// `target_provider_key` can read: a signed Claude item for any target
    /// (only a Claude target renders it), every other item and the carried
    /// fields only when the target's provider key is the one they came
    /// from. Carried fields go back onto the message as they were; a field
    /// the message already holds from an earlier envelope of the same turn
    /// is continued, as a stream that sealed it in parts would have folded
    /// it ([`CarriedFields::merge_streamed`]). The rest is dropped; the
    /// turn's readable reasoning text travels separately.
    pub fn restore_onto(self, message: &mut ChatMessage, target_provider_key: &str) {
        let same_key =
            |key: Option<&str>| !target_provider_key.is_empty() && key == Some(target_provider_key);
        message
            .reasoning_blocks
            .extend(self.items.into_iter().filter(|item| {
                item.claude_block().is_some() || same_key(item.origin.provider_key.as_deref())
            }));
        if let Some(carried) = self.fields.filter(|c| same_key(Some(&c.provider_key))) {
            for (key, value) in carried.fields {
                if !MODELLED_FIELDS.contains(&key.as_str()) {
                    CarriedFields::merge_streamed(&mut message.extra, &key, &value);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning_state::{Publisher, ReasoningOrigin};
    use serde_json::json;

    fn state() -> TurnState {
        let claude = ReasoningOrigin::new(Publisher::Claude, "pk-a");
        let other = ReasoningOrigin::new(Publisher::Other, "pk-a");
        TurnState {
            items: vec![
                ReasoningItem::thinking(claude.clone(), "t".into(), Some("sig".into())),
                ReasoningItem::raw(claude, RawWire::Anthropic, json!({"type": "x"})),
                ReasoningItem::raw(
                    other,
                    RawWire::Gemini,
                    json!({"text": "t", "thought": true, "thoughtSignature": "g"}),
                ),
            ],
            fields: Some(CarriedFields {
                provider_key: "pk-a".into(),
                fields: Map::from_iter([("reasoning_details".into(), json!([{"k": 1}]))]),
            }),
        }
    }

    fn key() -> EnvelopeKey {
        EnvelopeKey::derive(b"environment-secret")
    }

    #[test]
    fn an_envelope_round_trips_and_nothing_else_opens() {
        let s = state();
        let env = s.seal(&key()).unwrap();
        assert!(is_envelope(&env));
        assert!(env.starts_with("aisix_enc_v1:") && !env.contains(';'));
        assert_eq!(TurnState::open(&env, &key()), Some(s));
        assert_eq!(TurnState::default().seal(&key()), None);
        assert_eq!(TurnState::open("gAAAA", &key()), None);
        assert_eq!(TurnState::open("aisix_enc_v1:state_v1.!!", &key()), None);
        assert_eq!(TurnState::open("aisix_enc_v1:abc;x", &key()), None);
    }

    /// The client can neither read an envelope nor write one: a changed
    /// byte, another environment's key and a hand-written plain JSON
    /// payload all open to nothing.
    #[test]
    fn a_tampered_foreign_or_forged_envelope_does_not_open() {
        let env = state().seal(&key()).unwrap();
        assert!(!env.contains("reasoning_details"));

        let mut raw = b64().decode(env.strip_prefix(PREFIX).unwrap()).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 1;
        let tampered = format!("{PREFIX}{}", b64().encode(raw));
        assert_eq!(TurnState::open(&tampered, &key()), None);

        assert_eq!(
            TurnState::open(&env, &EnvelopeKey::derive(b"another-environment")),
            None
        );

        let forged = format!(
            "{PREFIX}{}",
            b64().encode(serde_json::to_vec(&state()).unwrap())
        );
        assert_eq!(TurnState::open(&forged, &key()), None);
        let unsealed_v1 = format!(
            "aisix_state_v1:{}",
            b64().encode(serde_json::to_vec(&state()).unwrap())
        );
        assert!(!is_envelope(&unsealed_v1));
        assert_eq!(TurnState::open(&unsealed_v1, &key()), None);
    }

    /// The answer a client was shown, masked or not, is never repeated in
    /// the envelope; a signed thought is kept whole.
    #[test]
    fn a_gemini_answer_part_travels_without_its_text() {
        let origin = ReasoningOrigin::new(Publisher::Other, "pk");
        let s = TurnState {
            items: vec![ReasoningItem::raw(
                origin.clone(),
                RawWire::Gemini,
                json!({"text": "secret answer", "thoughtSignature": "g"}),
            )],
            fields: None,
        };
        let back = TurnState::open(&s.seal(&key()).unwrap(), &key()).unwrap();
        assert_eq!(
            back.items,
            vec![ReasoningItem::raw(
                origin,
                RawWire::Gemini,
                json!({"thoughtSignature": "g"})
            )]
        );
    }

    #[test]
    fn claude_state_goes_anywhere_the_rest_only_to_its_own_key() {
        let mut same = ChatMessage::assistant("a");
        state().restore_onto(&mut same, "pk-a");
        assert_eq!(same.reasoning_blocks.len(), 3);
        assert_eq!(same.extra["reasoning_details"], json!([{"k": 1}]));

        let mut other = ChatMessage::assistant("a");
        state().restore_onto(&mut other, "pk-b");
        assert_eq!(other.reasoning_blocks.len(), 1);
        assert!(other.reasoning_blocks[0].claude_block().is_some());
        assert!(!other.extra.contains_key("reasoning_details"));

        let mut keyless = ChatMessage::assistant("a");
        state().restore_onto(&mut keyless, "");
        assert_eq!(keyless.reasoning_blocks.len(), 1);
    }

    /// A field a stream sealed in two parts comes back whole.
    #[test]
    fn a_field_sealed_in_parts_is_restored_whole() {
        let part = |text: &str| TurnState {
            items: Vec::new(),
            fields: Some(CarriedFields {
                provider_key: "pk-a".into(),
                fields: Map::from_iter([("encrypted_content".into(), json!(text))]),
            }),
        };
        let mut message = ChatMessage::assistant("a");
        part("cipher").restore_onto(&mut message, "pk-a");
        part("text").restore_onto(&mut message, "pk-a");
        assert_eq!(message.extra["encrypted_content"], json!("ciphertext"));
    }

    #[test]
    fn streamed_fields_continue_strings_and_arrays() {
        let mut f = Map::new();
        for (k, v) in [
            ("a", json!("x")),
            ("a", json!("y")),
            ("b", json!([1])),
            ("b", json!([2])),
            ("c", json!({"n": 1})),
            ("c", json!({"n": 2})),
            ("d", Value::Null),
        ] {
            CarriedFields::merge_streamed(&mut f, k, &v);
        }
        assert_eq!(
            Value::Object(f),
            json!({"a": "xy", "b": [1, 2], "c": {"n": 2}})
        );
    }
}
