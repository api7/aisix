//! Context affinity for `/v1/responses`.
//!
//! A follow-up turn can carry context only the upstream that produced it can
//! read: a reasoning item's `encrypted_content` (stateless clients echo it
//! back) and `previous_response_id` (the upstream stored the response). Sent
//! to another deployment or account, the first is rejected with
//! `invalid_encrypted_content` and the second is not found.
//!
//! So the gateway tags what a model produced, in the values the client
//! echoes back unchanged:
//!
//! - `encrypted_content` → `aisix_enc_v1:<base64url("<target id>;<provider key id>")>;<original>`,
//!   the key id empty when the target has none — on every response, a direct
//!   model's included. Ciphertext is bound to the account that issued it.
//!   The gateway cannot see accounts, only provider keys, so it treats the
//!   origin model and the keys it can tie to that account as able to read
//!   it: the key that served it, and the origin model's current key. The
//!   origin model itself always reads it, even after its key changed — a
//!   key rotated to a new key on the same account must not cost an ongoing
//!   conversation its context, so a model moved to another account's key is
//!   left to the upstream's 400, which a group falls through only when its
//!   `fallback_on_statuses` lists 400. The client-addressed model plays no
//!   part: it can be a group one turn and a direct model the next.
//! - response `id` → `resp_` + base64url(`aisix:v1;<target id>;<original>`),
//!   for a group's target only: a direct model has nothing to pin. With a
//!   signing secret, a natively served response's id is then sealed for the
//!   caller ([`crate::job_ids`]), this tag inside; a request opens the seal
//!   first ([`ContextAffinity::open_request`]).
//!
//! Gateways before the key was recorded read the first ciphertext segment as
//! a bare model id. Keeping the prefix and the segment boundary makes them
//! see an id no model has, so they strip the ciphertext rather than forward
//! it or a tag. Their own tags (a bare model id) still decode here, and are
//! judged by the origin model and its current key. The response id cannot degrade
//! that way — those gateways forward its original unconditionally and would
//! lose the pin — so it keeps recording the model only.
//!
//! On every request the tags are removed before anything else reads the
//! body, so a tagged value never reaches an upstream; every attempt whose
//! target — a group's or a direct model — cannot read an item's ciphertext
//! gets the item without it ([`ContextAffinity::body_for_target`]), and for
//! a group the decoded origin also pins the attempt order
//! ([`crate::routing`]).
//!
//! Who can read one origin's context is its [`Boundary`].

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use base64::Engine as _;
use memchr::memmem::Finder;
use serde_json::Value;

use crate::json_splice::PathSeg;

const ENC_PREFIX: &str = "aisix_enc_v1:";
const ENCRYPTED_CONTENT: &str = "encrypted_content";
const RESP_ID_PREFIX: &str = "resp_";
const RESP_ID_TAG: &str = "aisix:v1;";

fn b64() -> base64::engine::GeneralPurpose {
    base64::engine::general_purpose::URL_SAFE_NO_PAD
}

pub(crate) fn mark_encrypted_content(
    target_id: &str,
    provider_key_id: Option<&str>,
    original: &str,
) -> String {
    let origin = format!("{target_id};{}", provider_key_id.unwrap_or_default());
    format!("{ENC_PREFIX}{};{original}", b64().encode(origin))
}

pub(crate) fn mark_response_id(target_id: &str, original: &str) -> String {
    format!(
        "{RESP_ID_PREFIX}{}",
        b64().encode(format!("{RESP_ID_TAG}{target_id};{original}"))
    )
}

/// The target that produced a piece of context, as its tag recorded it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Origin {
    pub(crate) model_id: String,
    /// The provider key that served it; `None` when the tag recorded only
    /// the model, or it was served without a key.
    pub(crate) key: Option<String>,
}

impl Origin {
    pub(crate) fn model(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            key: None,
        }
    }
}

enum EncryptedContent {
    /// Not a gateway tag: forwarded as the client sent it.
    Plain,
    Marked {
        origin: Origin,
        original: String,
    },
    /// Carries the tag prefix but does not decode.
    Undecodable,
}

fn decode_encrypted_content(value: &str) -> EncryptedContent {
    let Some(rest) = value.strip_prefix(ENC_PREFIX) else {
        return EncryptedContent::Plain;
    };
    let decoded = rest.split_once(';').and_then(|(origin, original)| {
        let origin = String::from_utf8(b64().decode(origin).ok()?).ok()?;
        let origin = match origin.split_once(';') {
            Some((model_id, key)) => Origin {
                model_id: model_id.to_string(),
                key: (!key.is_empty()).then(|| key.to_string()),
            },
            None => Origin::model(origin),
        };
        (!origin.model_id.is_empty()).then(|| (origin, original.to_string()))
    });
    match decoded {
        Some((origin, original)) => EncryptedContent::Marked { origin, original },
        None => EncryptedContent::Undecodable,
    }
}

/// `(origin target id, original id)` of a tagged response id; `None` for any
/// other id, which is forwarded unchanged.
fn decode_response_id(value: &str) -> Option<(String, String)> {
    let raw = b64().decode(value.strip_prefix(RESP_ID_PREFIX)?).ok()?;
    let text = String::from_utf8(raw).ok()?;
    let (origin, original) = text.strip_prefix(RESP_ID_TAG)?.split_once(';')?;
    (!origin.is_empty()).then(|| (origin.to_string(), original.to_string()))
}

/// Whether a string is something this module tagged, or carried reasoning
/// state, whether or not it decodes.
pub(crate) fn is_tagged(text: &str) -> bool {
    text.starts_with(ENC_PREFIX)
        || aisix_gateway::reasoning_envelope::is_envelope(text)
        || decode_response_id(text).is_some()
}

/// The targets that can read context produced by one origin: the origin
/// model itself, whatever key it is on now; every target on the provider key
/// the tag recorded, whether or not the origin still exists; and every
/// target on the origin's current key, read from its own model document so
/// it resolves even when the origin is not a member of the group the
/// request addressed. A tag without a recorded key (older gateways, keyless
/// targets, and every response id) has only the first and the last.
#[derive(Debug, Clone)]
pub(crate) struct Boundary {
    origin_id: String,
    keys: Vec<String>,
}

impl Boundary {
    pub(crate) fn of(snapshot: &aisix_core::AisixSnapshot, origin: &Origin) -> Self {
        let current = snapshot
            .models
            .get_by_id(&origin.model_id)
            .and_then(|m| m.value.provider_key_id.clone());
        Self {
            origin_id: origin.model_id.clone(),
            keys: origin.key.iter().cloned().chain(current).collect(),
        }
    }

    pub(crate) fn is_origin(&self, target_id: &str) -> bool {
        self.origin_id == target_id
    }

    pub(crate) fn contains(&self, target_id: &str, target_provider_key_id: Option<&str>) -> bool {
        self.is_origin(target_id)
            || target_provider_key_id.is_some_and(|k| self.keys.iter().any(|key| key == k))
    }
}

/// What a request's tags said, recorded while removing them.
#[derive(Debug, Default)]
pub(crate) struct ContextAffinity {
    previous_origin: Option<Origin>,
    /// `(original, as the client sent it)` for a tagged `previous_response_id`,
    /// so the Response object can echo back the value the client sent.
    previous_echo: Option<(String, String)>,
    /// Index into `input[]` of each item whose ciphertext was tagged, with
    /// its origin. Items whose tag did not decode were already stripped.
    encrypted: Vec<(usize, Origin)>,
    /// Tagged values nested deeper inside an item (a Codex
    /// `function_call_output.output[]` or `agent_message.content[]` part):
    /// the item's index, the path to the field holding the value, and its
    /// origin. A target that cannot read one gets the item without the
    /// part holding it.
    nested: Vec<(usize, Vec<PathSeg>, Origin)>,
}

/// Untag every gateway marker nested inside one input item — the
/// `encrypted_content` fields below the item's own, which
/// [`ContextAffinity::unwrap_request`] judges as a whole (Codex re-embeds
/// ciphertext in `agent_message.content[]` and `function_call_output.output[]`
/// parts). Only those fields are read: the gateway writes its markers
/// nowhere else, and text that merely starts with a prefix is the user's.
/// A tagged value is restored and recorded; a part whose tag does not
/// decode, or that carries a carried-state envelope, is removed whole (a
/// part left as a bare `{"type": "encrypted_content"}` is no valid part).
/// A container emptied that way stays, empty: OpenAI accepts an empty
/// `output` or `content` list.
fn unwrap_nested(
    item: &mut Value,
    item_index: usize,
    nested: &mut Vec<(usize, Vec<PathSeg>, Origin)>,
) {
    /// Whether `value`, an array element, is a part to remove.
    fn walk(
        value: &mut Value,
        path: &mut Vec<PathSeg>,
        item_index: usize,
        nested: &mut Vec<(usize, Vec<PathSeg>, Origin)>,
    ) -> bool {
        match value {
            Value::Object(map) => {
                if !path.is_empty() {
                    if let Some(Value::String(s)) = map.get_mut(ENCRYPTED_CONTENT) {
                        let unreadable = aisix_gateway::reasoning_envelope::is_envelope(s)
                            || match decode_encrypted_content(s) {
                                EncryptedContent::Plain => false,
                                EncryptedContent::Undecodable => true,
                                EncryptedContent::Marked { origin, original } => {
                                    *s = original;
                                    let mut at = path.clone();
                                    at.push(PathSeg::Key(ENCRYPTED_CONTENT.to_string()));
                                    nested.push((item_index, at, origin));
                                    false
                                }
                            };
                        if unreadable {
                            if matches!(path.last(), Some(PathSeg::Index(_))) {
                                return true;
                            }
                            map.shift_remove(ENCRYPTED_CONTENT);
                        }
                    }
                }
                for (key, slot) in map.iter_mut() {
                    if key == ENCRYPTED_CONTENT {
                        continue;
                    }
                    path.push(PathSeg::Key(key.clone()));
                    walk(slot, path, item_index, nested);
                    path.pop();
                }
                false
            }
            Value::Array(items) => {
                for v in std::mem::take(items) {
                    let mut v = v;
                    let recorded = nested.len();
                    path.push(PathSeg::Index(items.len()));
                    let remove = walk(&mut v, path, item_index, nested);
                    path.pop();
                    if remove {
                        nested.truncate(recorded);
                    } else {
                        items.push(v);
                    }
                }
                false
            }
            _ => false,
        }
    }
    walk(item, &mut Vec::new(), item_index, nested);
}

/// Whether an `encrypted_content` field anywhere inside `value` carries a
/// gateway marker.
fn carries_marker(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(carries_marker),
        Value::Object(map) => map.iter().any(|(key, v)| match v {
            Value::String(s) => key == ENCRYPTED_CONTENT && s.starts_with(ENC_PREFIX),
            other => carries_marker(other),
        }),
        _ => false,
    }
}

/// Remove what holds the `encrypted_content` field `path` names inside
/// `item`: the part when the field's object is an array element, else the
/// field alone (see [`unwrap_nested`]).
fn remove_part_at(item: &mut Value, path: &[PathSeg]) {
    let Some((PathSeg::Key(field), parents)) = path.split_last() else {
        return;
    };
    let (target, parents) = match parents.split_last() {
        Some((PathSeg::Index(i), rest)) => (Err(*i), rest),
        _ => (Ok(field), parents),
    };
    let mut cur = item;
    for seg in parents {
        cur = match (seg, cur) {
            (PathSeg::Key(k), Value::Object(m)) => match m.get_mut(k) {
                Some(v) => v,
                None => return,
            },
            (PathSeg::Index(i), Value::Array(a)) => match a.get_mut(*i) {
                Some(v) => v,
                None => return,
            },
            _ => return,
        };
    }
    match (target, cur) {
        (Ok(field), Value::Object(m)) => {
            m.shift_remove(field);
        }
        (Err(i), Value::Array(a)) if i < a.len() => {
            a.remove(i);
        }
        _ => {}
    }
}

/// Remove, inside `item`, what holds each of the `encrypted_content` fields
/// `paths` name ([`remove_part_at`]). A part inside another part being
/// removed goes with it, and later parts of an array are removed before
/// earlier ones, so every path still names what it named.
fn remove_parts(item: &mut Value, paths: &[&[PathSeg]]) {
    fn part(path: &[PathSeg]) -> &[PathSeg] {
        match path {
            [rest @ .., PathSeg::Index(_), PathSeg::Key(_)] => &path[..rest.len() + 1],
            _ => path,
        }
    }
    fn cmp(a: &[PathSeg], b: &[PathSeg]) -> std::cmp::Ordering {
        for (x, y) in a.iter().zip(b) {
            let order = match (x, y) {
                (PathSeg::Index(x), PathSeg::Index(y)) => x.cmp(y),
                (PathSeg::Key(x), PathSeg::Key(y)) => x.cmp(y),
                (PathSeg::Index(_), PathSeg::Key(_)) => std::cmp::Ordering::Less,
                (PathSeg::Key(_), PathSeg::Index(_)) => std::cmp::Ordering::Greater,
            };
            if order.is_ne() {
                return order;
            }
        }
        a.len().cmp(&b.len())
    }
    let mut sorted = paths.to_vec();
    sorted.sort_by(|a, b| cmp(part(a), part(b)).then_with(|| cmp(a, b)));
    // A part sorts right before everything inside it, so the last part kept
    // is the only one that can enclose the next.
    let mut kept: Vec<&[PathSeg]> = Vec::with_capacity(sorted.len());
    for path in sorted {
        let inner = part(path);
        let enclosed = kept.last().is_some_and(|last| {
            let outer = part(last);
            outer.len() < inner.len() && inner.starts_with(outer)
        });
        if !enclosed {
            kept.push(path);
        }
    }
    for path in kept.into_iter().rev() {
        remove_part_at(item, path);
    }
}

impl ContextAffinity {
    /// Restore every tagged value in a `/v1/responses` request body to the
    /// upstream's original bytes, and strip ciphertext whose tag does not
    /// decode (its origin is unknowable, so no upstream can be trusted to
    /// read it).
    pub(crate) fn unwrap_request(body: &mut Value) -> Self {
        let mut affinity = Self::default();
        if let Some(slot) = body.get_mut("previous_response_id") {
            if let Some((origin, original)) = slot.as_str().and_then(decode_response_id) {
                let sent = std::mem::replace(slot, Value::String(original.clone()));
                if let Value::String(sent) = sent {
                    affinity.previous_echo = Some((original, sent));
                }
                affinity.previous_origin = Some(Origin::model(origin));
            }
        }
        let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) else {
            return affinity;
        };
        if !input.iter().any(carries_marker) {
            return affinity;
        }
        let items = std::mem::take(input);
        for mut item in items {
            let mut nested = Vec::new();
            unwrap_nested(&mut item, input.len(), &mut nested);
            // A carried-state envelope stays for the converting ingress to
            // open; a natively served attempt removes it
            // ([`strip_state_envelopes`]).
            let decoded = item
                .get(ENCRYPTED_CONTENT)
                .and_then(Value::as_str)
                .filter(|s| !aisix_gateway::reasoning_envelope::is_envelope(s))
                .map(decode_encrypted_content);
            match decoded {
                Some(EncryptedContent::Marked { origin, original }) => {
                    item[ENCRYPTED_CONTENT] = Value::String(original);
                    affinity.encrypted.push((input.len(), origin));
                }
                Some(EncryptedContent::Undecodable) => match strip_ciphertext(item) {
                    Some(kept) => item = kept,
                    None => continue,
                },
                Some(EncryptedContent::Plain) | None => {}
            }
            affinity.nested.extend(nested);
            input.push(item);
        }
        affinity
    }

    /// [`Self::unwrap_request`] for a request the caller sent: the ids the
    /// gateway sealed for a caller — a stored response's, an uploaded
    /// file's — are checked and replaced with what they wrap first. The
    /// refusal of an id the caller may not use comes beside the affinity
    /// rather than instead of it, so the body is free of tags either way.
    pub(crate) fn open_request(
        body: &mut Value,
        ids: &crate::job_ids::IdOpener<'_>,
    ) -> (Self, Result<(), crate::error::ProxyError>) {
        let previous = body
            .get("previous_response_id")
            .and_then(Value::as_str)
            .map(|sent| ids.response_id(sent).map(|inner| (inner, sent.to_string())))
            .transpose();
        let (sent, opened) = match previous {
            Ok(Some((Some(inner), sent))) => {
                body["previous_response_id"] = Value::String(inner);
                (Some(sent), Ok(()))
            }
            Ok(_) => (None, Ok(())),
            Err(refused) => (None, Err(refused)),
        };
        let mut affinity = Self::unwrap_request(body);
        if let Some(sent) = sent {
            let original = body["previous_response_id"].as_str().unwrap_or_default();
            affinity.previous_echo = Some((original.to_string(), sent));
        }
        let opened = opened
            .and_then(|()| open_comparison_id(body, ids))
            .and_then(|()| crate::request_file_ids::open_responses(body, ids));
        (affinity, opened)
    }

    /// What this request pins routing to ([`crate::context_pin`]): the
    /// stored `previous_response_id`'s origin first, else whatever the
    /// latest input item carrying reasoning state names — a tagged
    /// ciphertext's origin (at any depth of the item), an envelope's
    /// provider key, or a thought signature's; nothing when that item's
    /// state is a signed Claude block. `body` is the request with its tags
    /// removed ([`Self::unwrap_request`]).
    pub(crate) fn pin(
        &self,
        body: &Value,
        envelope_key: Option<&aisix_gateway::reasoning_envelope::EnvelopeKey>,
    ) -> Option<crate::context_pin::PinOrigin> {
        use crate::context_pin::PinOrigin;
        if let Some(origin) = &self.previous_origin {
            return Some(PinOrigin::Target(origin.clone()));
        }
        let tagged = self
            .encrypted
            .iter()
            .map(|(idx, origin)| (*idx, origin))
            .chain(self.nested.iter().map(|(idx, _, origin)| (*idx, origin)))
            .max_by_key(|(idx, _)| *idx);
        let after = tagged.map_or(0, |(idx, _)| idx + 1);
        let newer = body
            .get("input")
            .and_then(Value::as_array)
            .and_then(|input| {
                input
                    .iter()
                    .skip(after)
                    .rev()
                    .find_map(|item| crate::context_pin::responses_item(item, envelope_key))
            });
        match newer {
            Some(found) => found.pin(),
            None => tagged.map(|(_, origin)| PinOrigin::Target(origin.clone())),
        }
    }

    /// The body one attempt sends: `None` when every tagged
    /// ciphertext is readable by `target`, else a copy without the items
    /// it cannot read.
    pub(crate) fn body_for_target(
        &self,
        snapshot: &aisix_core::AisixSnapshot,
        body: &Value,
        target_id: &str,
        target_provider_key_id: Option<&str>,
    ) -> Option<Value> {
        let unreadable: HashSet<usize> = self
            .encrypted
            .iter()
            .filter(|(_, origin)| {
                !Boundary::of(snapshot, origin).contains(target_id, target_provider_key_id)
            })
            .map(|(idx, _)| *idx)
            .collect();
        let mut unreadable_nested: HashMap<usize, Vec<&[PathSeg]>> = HashMap::new();
        for (idx, path, origin) in &self.nested {
            if !Boundary::of(snapshot, origin).contains(target_id, target_provider_key_id) {
                unreadable_nested.entry(*idx).or_default().push(path);
            }
        }
        if unreadable.is_empty() && unreadable_nested.is_empty() {
            return None;
        }
        let mut body = body.clone();
        if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
            for (idx, item) in input.iter_mut().enumerate() {
                if let Some(paths) = unreadable_nested.get(&idx) {
                    remove_parts(item, paths);
                }
            }
            let items = std::mem::take(input);
            for (idx, item) in items.into_iter().enumerate() {
                if !unreadable.contains(&idx) {
                    input.push(item);
                } else if let Some(kept) = strip_ciphertext(item) {
                    input.push(kept);
                }
            }
        }
        Some(body)
    }

    /// How a response to this request is tagged: its ciphertext with the
    /// model that served it and that model's provider key, and — only when
    /// it is a routing group's target (`routed`) — its response id.
    pub(crate) fn response_mark(
        &self,
        target_id: &str,
        target_provider_key_id: Option<&str>,
        routed: bool,
    ) -> ResponseMark {
        ResponseMark {
            target_id: Some(target_id.to_string()),
            target_provider_key_id: target_provider_key_id.map(str::to_string),
            tags_response_id: routed,
            previous_echo: self.previous_echo.clone(),
            seal: None,
        }
    }
}

/// Open the sealed ids in a request body that waits in a file for the
/// provider to run it, be it a chat or a Responses one. No attempt of the
/// gateway's follows, so what a group's id says about routing is dropped.
pub(crate) fn open_stored_body(
    body: &mut Value,
    ids: &crate::job_ids::IdOpener<'_>,
) -> Result<(), crate::error::ProxyError> {
    if let Some(slot) = body.get_mut("previous_response_id") {
        open_response_id(slot, ids)?;
    }
    open_comparison_id(body, ids)?;
    crate::request_file_ids::open_chat_body(body, ids)?;
    crate::request_file_ids::open_responses(body, ids)
}

/// `prompt_cache_options.comparison_response_id`, the other request field
/// that names a stored response.
fn open_comparison_id(
    body: &mut Value,
    ids: &crate::job_ids::IdOpener<'_>,
) -> Result<(), crate::error::ProxyError> {
    match body.pointer_mut("/prompt_cache_options/comparison_response_id") {
        Some(slot) => open_response_id(slot, ids),
        None => Ok(()),
    }
}

fn open_response_id(
    slot: &mut Value,
    ids: &crate::job_ids::IdOpener<'_>,
) -> Result<(), crate::error::ProxyError> {
    if let Some(id) = slot.as_str().map(|id| provider_response_id(id, ids)) {
        if let Some(id) = id? {
            *slot = Value::String(id);
        }
    }
    Ok(())
}

/// The provider's own id for a sealed response id, without the routing tag
/// a group's response carries inside. `None` for an id that is not sealed.
fn provider_response_id(
    id: &str,
    ids: &crate::job_ids::IdOpener<'_>,
) -> Result<Option<String>, crate::error::ProxyError> {
    Ok(ids
        .response_id(id)?
        .map(|inner| match decode_response_id(&inner) {
            Some((_, original)) => original,
            None => inner,
        }))
}

/// [`provider_response_id`] on a passthrough route, where a sealed id this
/// gateway did not issue is left for the upstream, which may have.
fn passthrough_response_id(
    id: &str,
    ids: &crate::job_ids::IdOpener<'_>,
) -> Result<Option<String>, crate::error::ProxyError> {
    if ids.sealed_here(id) {
        provider_response_id(id, ids)
    } else {
        Ok(None)
    }
}

/// The path of a passthrough request with every segment that is a sealed
/// response id replaced by the provider's own; `None` when there is none. A
/// segment is read as the upstream would read it, percent-encoding resolved.
pub(crate) fn passthrough_path(
    path: &str,
    ids: &crate::job_ids::IdOpener<'_>,
) -> Result<Option<String>, crate::error::ProxyError> {
    let mut opened = false;
    let mut segments = Vec::new();
    for segment in path.split('/') {
        let decoded = percent_encoding::percent_decode_str(segment).decode_utf8_lossy();
        match passthrough_response_id(&decoded, ids)? {
            Some(id) => {
                // It becomes part of the upstream URL.
                crate::jobs::require_safe_upstream_id(&id).map_err(|_| {
                    crate::error::ProxyError::PreviousResponseNotFound(decoded.to_string())
                })?;
                opened = true;
                segments.push(std::borrow::Cow::Owned(id));
            }
            None => segments.push(std::borrow::Cow::Borrowed(segment)),
        }
    }
    Ok(opened.then(|| segments.join("/")))
}

/// A passthrough request body with the sealed response ids it names opened,
/// every other byte as sent. `None` when it names none.
pub(crate) fn passthrough_response_ids(
    body: &[u8],
    ids: &crate::job_ids::IdOpener<'_>,
) -> Result<Option<Vec<u8>>, crate::error::ProxyError> {
    if !crate::job_ids::mentions_sealed_response_id(body) {
        return Ok(None);
    }
    let names_response = |path: &[PathSeg]| match path {
        [field] => field.is_key("previous_response_id"),
        [options, field] => {
            options.is_key("prompt_cache_options") && field.is_key("comparison_response_id")
        }
        _ => false,
    };
    let mut refused = None;
    let rewritten = crate::json_splice::rewrite_string_values(body, names_response, |id| {
        passthrough_response_id(id, ids).unwrap_or_else(|e| {
            refused.get_or_insert(e);
            None
        })
    });
    match refused {
        Some(refused) => Err(refused),
        // A body that is not JSON names no response.
        None => Ok(rewritten.unwrap_or_default()),
    }
}

/// The body a natively served attempt sends when the input replays a
/// reasoning item a converted turn carried its state in (see
/// [`aisix_gateway::reasoning_envelope`]): such an item loses the envelope
/// and the id the gateway minted for it, and is dropped when nothing
/// readable is left. `None` when the input replays none.
pub(crate) fn strip_state_envelopes(body: &Value) -> Option<Value> {
    let carries = |item: &Value| {
        item.get("encrypted_content")
            .and_then(Value::as_str)
            .is_some_and(aisix_gateway::reasoning_envelope::is_envelope)
    };
    if !body
        .get("input")
        .and_then(Value::as_array)
        .is_some_and(|input| input.iter().any(carries))
    {
        return None;
    }
    let mut body = body.clone();
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        let items = std::mem::take(input);
        input.extend(items.into_iter().filter_map(|item| {
            if carries(&item) {
                strip_ciphertext(item)
            } else {
                Some(item)
            }
        }));
    }
    Some(body)
}

/// A configured passthrough route's Responses body without the gateway's
/// markers: tagged ciphertext is untagged when the route's provider key can
/// read it and removed otherwise, a tagged response id is restored, and a
/// carried-state envelope is removed. `None` when the body carries no
/// marker (the route then relays it byte for byte) or is not JSON.
pub(crate) fn passthrough_body(
    snapshot: &aisix_core::AisixSnapshot,
    body: &[u8],
    provider_key_id: Option<&str>,
) -> Option<Vec<u8>> {
    let tagged_response_id = format!("\"{RESP_ID_PREFIX}{}", b64().encode(RESP_ID_TAG));
    let contains = |needle: &[u8]| body.windows(needle.len()).any(|w| w == needle);
    if !contains(ENC_PREFIX.as_bytes()) && !contains(tagged_response_id.as_bytes()) {
        return None;
    }
    let sent: Value = serde_json::from_slice(body).ok()?;
    let mut value = sent.clone();
    let affinity = ContextAffinity::unwrap_request(&mut value);
    // A route is no model, so only its provider key can read tagged context.
    let value = affinity
        .body_for_target(snapshot, &value, "", provider_key_id)
        .unwrap_or(value);
    let value = strip_state_envelopes(&value).unwrap_or(value);
    // A prefix in plain text is no marker: such a body keeps its bytes.
    (value != sent).then(|| serde_json::to_vec(&value).ok())?
}

/// An item without its ciphertext and the item id the ciphertext belongs to;
/// `None` when nothing readable is left to send.
fn strip_ciphertext(mut item: Value) -> Option<Value> {
    let obj = item.as_object_mut()?;
    obj.shift_remove("encrypted_content");
    obj.shift_remove("id");
    let readable = ["summary", "content"].iter().any(|key| {
        obj.get(*key)
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts.iter().any(|p| {
                    p.get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|t| !t.is_empty())
                })
            })
    });
    readable.then_some(item)
}

/// The tags one response carries back to the client.
#[derive(Debug, Clone, Default)]
pub(crate) struct ResponseMark {
    target_id: Option<String>,
    target_provider_key_id: Option<String>,
    tags_response_id: bool,
    previous_echo: Option<(String, String)>,
    /// Seals the response id for the caller, naming the Model that served
    /// it. `None` when nothing is stored upstream under the id, or the
    /// environment has no signing secret.
    seal: Option<(crate::job_ids::ResponseSealer, String)>,
}

#[derive(Clone, Copy)]
enum Slot {
    ResponseId,
    PreviousResponseId,
    EncryptedContent,
}

impl ResponseMark {
    /// Seal the response id with `sealer`, for a response `model` serves
    /// natively.
    pub(crate) fn sealed(
        mut self,
        sealer: Option<crate::job_ids::ResponseSealer>,
        model: &str,
    ) -> Self {
        self.seal = sealer.map(|s| (s, model.to_string()));
        self
    }

    fn is_noop(&self) -> bool {
        self.target_id.is_none() && self.previous_echo.is_none() && self.seal.is_none()
    }

    /// The `previous_response_id` as the client sent it, when it was tagged:
    /// what a Response object the gateway builds itself echoes.
    pub(crate) fn previous_response_id_sent(&self) -> Option<&str> {
        self.previous_echo.as_ref().map(|(_, sent)| sent.as_str())
    }

    /// A response id the gateway minted itself (the bridged path).
    pub(crate) fn response_id(&self, id: String) -> String {
        match self.response_id_target() {
            Some(target) => mark_response_id(target, &id),
            None => id,
        }
    }

    fn response_id_target(&self) -> Option<&str> {
        self.target_id.as_deref().filter(|_| self.tags_response_id)
    }

    fn rewrite(&self, slot: Slot, value: &str) -> Option<String> {
        match slot {
            Slot::ResponseId if value.is_empty() => None,
            Slot::ResponseId => {
                let tagged = self
                    .response_id_target()
                    .map(|t| mark_response_id(t, value));
                match &self.seal {
                    Some((sealer, model)) => {
                        Some(sealer.seal(tagged.as_deref().unwrap_or(value), model))
                    }
                    None => tagged,
                }
            }
            // Carried state is judged by its own origins when it comes back
            // (`reasoning_envelope`), never pinned to the model that served it.
            Slot::EncryptedContent => self
                .target_id
                .as_deref()
                .filter(|_| {
                    !value.is_empty() && !aisix_gateway::reasoning_envelope::is_envelope(value)
                })
                .map(|t| mark_encrypted_content(t, self.target_provider_key_id.as_deref(), value)),
            Slot::PreviousResponseId => self
                .previous_echo
                .as_ref()
                .filter(|(original, _)| original == value)
                .map(|(_, sent)| sent.clone()),
        }
    }

    /// Tag a parsed (non-streaming) Response object.
    pub(crate) fn apply_to_body(&self, body: &mut Value) {
        if self.is_noop() {
            return;
        }
        for (key, slot) in [
            ("id", Slot::ResponseId),
            ("previous_response_id", Slot::PreviousResponseId),
        ] {
            if let Some(v) = body.get_mut(key) {
                if let Some(new) = v.as_str().and_then(|s| self.rewrite(slot, s)) {
                    *v = Value::String(new);
                }
            }
        }
        if let Some(items) = body.get_mut("output").and_then(Value::as_array_mut) {
            for item in items {
                if let Some(v) = item.get_mut("encrypted_content") {
                    if let Some(new) = v
                        .as_str()
                        .and_then(|s| self.rewrite(Slot::EncryptedContent, s))
                    {
                        *v = Value::String(new);
                    }
                }
            }
        }
    }

    /// Tag one Responses SSE event payload, byte-preserving: the Response
    /// object of the snapshot events (`response.created` / `.in_progress` /
    /// `.queued` / `.completed` / `.incomplete` / `.failed`) and the item of
    /// `response.output_item.added` / `.done`.
    fn apply_to_event_json(&self, payload: &[u8]) -> Option<Vec<u8>> {
        let slot = std::cell::Cell::new(Slot::ResponseId);
        let select = |path: &[PathSeg]| {
            let picked = match path {
                [PathSeg::Key(r), PathSeg::Key(k)] if r == "response" => match k.as_str() {
                    "id" => Some(Slot::ResponseId),
                    "previous_response_id" => Some(Slot::PreviousResponseId),
                    _ => None,
                },
                [PathSeg::Key(r), PathSeg::Key(o), PathSeg::Index(_), PathSeg::Key(e)]
                    if r == "response" && o == "output" && e == "encrypted_content" =>
                {
                    Some(Slot::EncryptedContent)
                }
                [PathSeg::Key(i), PathSeg::Key(e)] if i == "item" && e == "encrypted_content" => {
                    Some(Slot::EncryptedContent)
                }
                _ => None,
            };
            if let Some(s) = picked {
                slot.set(s);
            }
            picked.is_some()
        };
        match crate::json_splice::rewrite_string_values(payload, select, |v| {
            self.rewrite(slot.get(), v)
        }) {
            Ok(rewritten) => rewritten,
            Err(error) => {
                tracing::debug!(%error, "responses context tag skipped; forwarding verbatim");
                None
            }
        }
    }

    /// Tag one SSE frame; `None` forwards it unchanged.
    pub(crate) fn apply_to_sse_frame(&self, frame: &[u8]) -> Option<Vec<u8>> {
        // As in `restamp_sse_frame`: every value the tags go on is inside one
        // of these two.
        static KEYS: LazyLock<[Finder<'static>; 2]> =
            LazyLock::new(|| ["\"response\"", "\"item\""].map(Finder::new));
        if self.is_noop()
            || !tracing::enabled!(tracing::Level::DEBUG)
                && !crate::model_echo::may_have_key(frame, &KEYS.each_ref())
        {
            return None;
        }
        crate::model_echo::splice_sse_frame(frame, |payload| self.apply_to_event_json(payload))
    }

    /// Tag every frame of a complete, buffered SSE document.
    pub(crate) fn apply_to_sse_buffer(&self, buf: Vec<u8>) -> Vec<u8> {
        if self.is_noop() {
            return buf;
        }
        crate::model_echo::splice_sse_buffer(&buf, |payload| self.apply_to_event_json(payload))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_log::logs_at;
    use serde_json::json;

    #[test]
    fn tags_round_trip_and_foreign_values_are_plain() {
        let enc = mark_encrypted_content("m-1", Some("pk-1"), "gAAAA;x");
        assert!(enc.starts_with("aisix_enc_v1:"));
        assert!(matches!(
            decode_encrypted_content(&enc),
            EncryptedContent::Marked { origin, original }
                if origin == Origin { model_id: "m-1".into(), key: Some("pk-1".into()) }
                    && original == "gAAAA;x"
        ));
        assert!(matches!(
            decode_encrypted_content(&mark_encrypted_content("m-1", None, "CT")),
            EncryptedContent::Marked { origin, .. }
                if origin == Origin { model_id: "m-1".into(), key: None }
        ));
        // A tag written before the key was recorded: the bare model id.
        let v1 = format!("aisix_enc_v1:{};CT", b64().encode("m-1"));
        assert!(matches!(
            decode_encrypted_content(&v1),
            EncryptedContent::Marked { origin, .. } if origin == Origin::model("m-1")
        ));
        assert!(matches!(
            decode_encrypted_content("gAAAA"),
            EncryptedContent::Plain
        ));
        assert!(matches!(
            decode_encrypted_content("aisix_enc_v1:!!;x"),
            EncryptedContent::Undecodable
        ));

        let id = mark_response_id("m-1", "resp_abc");
        assert!(id.starts_with("resp_"));
        assert_eq!(
            decode_response_id(&id),
            Some(("m-1".into(), "resp_abc".into()))
        );
        assert_eq!(decode_response_id("resp_abc"), None);
        assert_eq!(decode_response_id("resp_68af0c1e2b"), None);
    }

    /// Gateways from before the key was recorded (1.7.0 through 1.10.0)
    /// decode the first segment as a bare model id, verbatim below. A new tag
    /// must still decode there, and to an id no model has, so a routing group
    /// strips the ciphertext instead of forwarding the whole tag upstream.
    #[test]
    fn a_new_tag_decodes_to_an_unknown_model_on_older_gateways() {
        fn released_decode(value: &str) -> Option<(String, String)> {
            let rest = value.strip_prefix("aisix_enc_v1:")?;
            rest.split_once(';').and_then(|(origin, original)| {
                let origin = String::from_utf8(b64().decode(origin).ok()?).ok()?;
                (!origin.is_empty()).then(|| (origin, original.to_string()))
            })
        }
        for key in [Some("pk-1"), None] {
            let (origin, original) =
                released_decode(&mark_encrypted_content("m-1", key, "gAAAA;x")).unwrap();
            assert_ne!(origin, "m-1");
            assert!(origin.starts_with("m-1;"));
            assert_eq!(original, "gAAAA;x");
        }
    }

    /// Gateways from 1.9.0 through 1.13.0 judge only an item's own
    /// `encrypted_content`, with the decoder verbatim below, and strip the
    /// field (dropping an item left with no readable text) when it carries
    /// the prefix but does not decode. A carried-state envelope must land
    /// there, never pass as a foreign value they would forward upstream.
    #[test]
    fn a_state_envelope_is_stripped_by_older_gateways() {
        fn released_decode(value: &str) -> Option<Option<(String, String)>> {
            let rest = value.strip_prefix("aisix_enc_v1:")?;
            Some(rest.split_once(';').and_then(|(origin, original)| {
                let origin = String::from_utf8(b64().decode(origin).ok()?).ok()?;
                (!origin.is_empty()).then(|| (origin, original.to_string()))
            }))
        }
        let key = aisix_gateway::reasoning_envelope::EnvelopeKey::derive(b"secret");
        let state = aisix_gateway::reasoning_envelope::TurnState {
            items: Vec::new(),
            fields: Some(aisix_gateway::reasoning_envelope::CarriedFields {
                provider_key: "pk".into(),
                fields: serde_json::Map::from_iter([("k".into(), json!("v".repeat(300)))]),
            }),
        };
        for _ in 0..64 {
            let envelope = state.seal(&key).unwrap();
            assert_eq!(released_decode(&envelope), Some(None), "{envelope}");
        }
    }

    fn origin_on(id: &str, provider_key_id: &str) -> aisix_core::AisixSnapshot {
        let model: aisix_core::models::Model = serde_json::from_value(json!({
            "display_name": id,
            "provider": "openai",
            "model_name": "up",
            "provider_key_id": provider_key_id,
        }))
        .unwrap();
        let table = aisix_core::snapshot::ResourceTable::default();
        table.insert(aisix_core::ResourceEntry::new(id.to_string(), model, 1));
        aisix_core::AisixSnapshot {
            models: table.into(),
            ..Default::default()
        }
    }

    #[test]
    fn a_boundary_is_the_origin_its_recorded_key_and_its_current_key() {
        let recorded = Origin {
            model_id: "m-1".into(),
            key: Some("pk-1".into()),
        };
        // The origin moved to pk-2 after it served the context.
        let moved = origin_on("m-1", "pk-2");
        let b = Boundary::of(&moved, &recorded);
        assert!(b.contains("m-1", Some("pk-2")));
        assert!(b.contains("m-2", Some("pk-1")));
        assert!(b.contains("m-3", Some("pk-2")));
        assert!(!b.contains("m-4", Some("pk-3")));
        assert!(!b.contains("m-4", None));
        // The origin is gone: its recorded key still reads.
        let gone = Boundary::of(&aisix_core::AisixSnapshot::default(), &recorded);
        assert!(gone.contains("m-2", Some("pk-1")));
        assert!(!gone.contains("m-3", Some("pk-2")));
        // No key recorded (older tags, keyless targets): the origin and its
        // current key.
        let bare = Boundary::of(&moved, &Origin::model("m-1"));
        assert!(bare.contains("m-1", Some("pk-3")));
        assert!(bare.contains("m-3", Some("pk-2")));
        assert!(!bare.contains("m-2", Some("pk-1")));
        assert!(!bare.contains("m-2", None));
    }

    #[test]
    fn the_latest_context_item_pins_and_a_tagged_response_id_wins() {
        use crate::context_pin::PinOrigin;
        let key = aisix_gateway::reasoning_envelope::EnvelopeKey::derive(b"secret");
        let envelope = aisix_gateway::reasoning_envelope::TurnState {
            items: Vec::new(),
            fields: Some(aisix_gateway::reasoning_envelope::CarriedFields {
                provider_key: "pk-b".into(),
                fields: serde_json::Map::from_iter([("x".into(), json!(1))]),
            }),
        }
        .seal(&key)
        .unwrap();
        let call = json!({"type": "function_call", "name": "f", "arguments": "{}",
            "call_id": aisix_gateway::tool_calls::signed_id("c", "c2ln", "pk-a")});
        let tagged = json!({"type": "reasoning", "summary": [],
            "encrypted_content": mark_encrypted_content("m-t", Some("pk-t"), "CT")});
        let carried = json!({"type": "reasoning", "summary": [], "encrypted_content": envelope});
        let pin = |input: Vec<Value>, previous: bool| {
            let mut body = json!({"input": input});
            if previous {
                body["previous_response_id"] = json!(mark_response_id("m-p", "resp_up"));
            }
            let a = ContextAffinity::unwrap_request(&mut body);
            a.pin(&body, Some(&key))
        };
        let target = |id: &str, key: Option<&str>| {
            Some(PinOrigin::Target(Origin {
                model_id: id.into(),
                key: key.map(str::to_string),
            }))
        };
        assert_eq!(
            pin(vec![call.clone(), tagged.clone(), carried.clone()], false),
            Some(PinOrigin::ProviderKey("pk-b".into()))
        );
        assert_eq!(
            pin(vec![call.clone(), tagged.clone()], false),
            target("m-t", Some("pk-t"))
        );
        assert_eq!(
            pin(vec![tagged.clone(), call.clone()], false),
            Some(PinOrigin::ProviderKeyTag(
                aisix_gateway::tool_calls::thought_signature_origin("pk-a").unwrap()
            ))
        );
        assert_eq!(
            pin(vec![call, tagged, carried], true),
            Some(PinOrigin::Target(Origin::model("m-p")))
        );
    }

    #[test]
    fn unwrap_restores_tags_and_strips_undecodable_ciphertext() {
        let mut body = json!({
            "previous_response_id": mark_response_id("m-1", "resp_up"),
            "input": [
                {"type": "reasoning", "id": "rs_1", "summary": [],
                 "encrypted_content": "aisix_enc_v1:%%;junk"},
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "reasoning", "id": "rs_2", "summary": [],
                 "encrypted_content": mark_encrypted_content("m-2", Some("pk-2"), "CT")},
            ]
        });
        let a = ContextAffinity::unwrap_request(&mut body);
        assert_eq!(body["previous_response_id"], "resp_up");
        assert_eq!(body["input"].as_array().unwrap().len(), 2);
        assert_eq!(body["input"][1]["encrypted_content"], "CT");
        assert_eq!(
            a.pin(&body, None),
            Some(crate::context_pin::PinOrigin::Target(Origin::model("m-1")))
        );
        assert_eq!(
            a.encrypted,
            vec![(
                1,
                Origin {
                    model_id: "m-2".into(),
                    key: Some("pk-2".into())
                }
            )]
        );
    }

    /// Codex nests ciphertext in `function_call_output.output[]` and
    /// `agent_message.content[]`; a newer one there decides over an older
    /// turn's envelope or signed call.
    #[test]
    fn a_newer_nested_ciphertext_pins_over_an_older_envelope_or_signed_call() {
        use crate::context_pin::PinOrigin;
        let key = aisix_gateway::reasoning_envelope::EnvelopeKey::derive(b"secret");
        let envelope = aisix_gateway::reasoning_envelope::TurnState {
            items: Vec::new(),
            fields: Some(aisix_gateway::reasoning_envelope::CarriedFields {
                provider_key: "pk-env".into(),
                fields: serde_json::Map::from_iter([("x".into(), json!(1))]),
            }),
        }
        .seal(&key)
        .unwrap();
        let part = |ct: &str| json!({"type": "encrypted_content", "encrypted_content": ct});
        let nested = mark_encrypted_content("m-nested", Some("pk-nested"), "CT");
        let older = [
            json!({"type": "reasoning", "summary": [], "encrypted_content": envelope}),
            json!({"type": "function_call", "name": "f", "arguments": "{}",
                   "call_id": aisix_gateway::tool_calls::signed_id("c", "c2ln", "pk-gemini")}),
        ];
        let newer = [
            json!({"type": "function_call_output", "call_id": "c",
                   "output": [{"type": "input_text", "text": "ok"}, part(&nested)]}),
            json!({"type": "agent_message", "author": "a", "recipient": "b",
                   "content": [part(&nested)]}),
        ];
        for old in &older {
            for new in &newer {
                let mut body = json!({"input": [old, new, {"role": "user", "content": "go"}]});
                let affinity = ContextAffinity::unwrap_request(&mut body);
                assert_eq!(
                    affinity.pin(&body, Some(&key)),
                    Some(PinOrigin::Target(Origin {
                        model_id: "m-nested".into(),
                        key: Some("pk-nested".into()),
                    })),
                    "{old} then {new}"
                );
            }
        }
    }

    /// Parts inside a removed part, parts beside one, fields whose keys start
    /// alike, and two fields of one part.
    #[test]
    fn removed_parts_take_what_they_enclose_and_nothing_beside_them() {
        let path = |segs: &str| -> Vec<PathSeg> {
            segs.split('.')
                .map(|s| match s.parse() {
                    Ok(i) => PathSeg::Index(i),
                    Err(_) => PathSeg::Key(s.to_string()),
                })
                .collect()
        };
        let mut item = json!({"content": [
            {"x": 0, "in": [{"y": 0}, {"y": 1}]},
            {"x": 1, "in": [{"y": 0, "z": {"e": 1}}, {"y": 1}, {"y": 2}]},
            {"x": 2},
            {"x": 3},
        ], "e": 1, "extra": {"e": 1, "k": 1}});
        let paths = [
            "content.3.e",
            "content.1.in.1.e",
            "content.0.in.1.z.e",
            "extra.e",
            "content.0.in.0.e",
            "content.0.e",
            "e",
            "content.1.in.0.z.e",
            "content.3.e",
        ]
        .map(path);
        let paths: Vec<&[PathSeg]> = paths.iter().map(Vec::as_slice).collect();
        remove_parts(&mut item, &paths[..8]);
        assert_eq!(
            item,
            json!({"content": [
                {"x": 1, "in": [{"y": 0, "z": {}}, {"y": 2}]},
                {"x": 2},
            ], "extra": {"k": 1}})
        );
    }

    #[test]
    fn a_nested_part_nobody_can_read_goes_whole() {
        let tagged = mark_encrypted_content("m-1", Some("pk-1"), "CT");
        let envelope = format!("{}AAAA", aisix_gateway::reasoning_envelope::PREFIX);
        let part = |ct: &str| json!({"type": "encrypted_content", "encrypted_content": ct});
        let text = json!({"type": "input_text", "text": "reply"});
        let mut body = json!({"input": [
            {"type": "function_call_output", "call_id": "c", "output": [
                part("aisix_enc_v1:%%;junk"), text, part(&envelope), part(&tagged), part(&tagged)
            ]},
            {"type": "agent_message", "author": "a", "recipient": "b",
             "content": [part(&envelope)]},
        ]});
        let affinity = ContextAffinity::unwrap_request(&mut body);
        assert_eq!(
            body["input"],
            json!([
                {"type": "function_call_output", "call_id": "c",
                 "output": [text, part("CT"), part("CT")]},
                {"type": "agent_message", "author": "a", "recipient": "b", "content": []},
            ])
        );

        let snapshot = origin_on("m-1", "pk-1");
        assert!(affinity
            .body_for_target(&snapshot, &body, "m-1", Some("pk-1"))
            .is_none());
        let other = affinity
            .body_for_target(&snapshot, &body, "m-2", Some("pk-2"))
            .unwrap();
        assert_eq!(other["input"][0]["output"], json!([text]));
    }

    #[test]
    fn strip_keeps_readable_reasoning_without_its_ciphertext() {
        let kept = strip_ciphertext(json!({
            "type": "reasoning", "id": "rs_1", "encrypted_content": "CT",
            "summary": [{"type": "summary_text", "text": "why"}]
        }))
        .unwrap();
        assert_eq!(
            kept,
            json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": "why"}]})
        );
        assert!(strip_ciphertext(
            json!({"type": "reasoning", "summary": [], "encrypted_content": "CT"})
        )
        .is_none());
    }

    #[test]
    fn sse_frame_tags_snapshot_and_item_events() {
        // At debug level the search for the keys does not decide.
        let tag = |mark: &ResponseMark, frame: &[u8]| {
            logs_at(tracing::Level::INFO, || mark.apply_to_sse_frame(frame)).0
        };
        let mark = ResponseMark {
            target_id: Some("m-1".into()),
            target_provider_key_id: Some("pk-1".into()),
            tags_response_id: true,
            previous_echo: Some(("resp_prev".into(), "resp_SENT".into())),
            seal: None,
        };
        let frame = b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_up\",\"previous_response_id\":\"resp_prev\",\"output\":[{\"type\":\"reasoning\",\"encrypted_content\":\"CT\"}]}}\n\n";
        let out = tag(&mark, frame).unwrap();
        let payload: Value = serde_json::from_slice(
            crate::redact::frame_payload(&out)
                .unwrap()
                .trim()
                .as_bytes(),
        )
        .unwrap();
        assert_eq!(
            payload["response"]["id"],
            mark_response_id("m-1", "resp_up")
        );
        assert_eq!(payload["response"]["previous_response_id"], "resp_SENT");
        assert_eq!(
            payload["response"]["output"][0]["encrypted_content"],
            mark_encrypted_content("m-1", Some("pk-1"), "CT")
        );
        let item = b"data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"encrypted_content\":\"CT\"}}\n\n";
        let out = tag(&mark, item).unwrap();
        assert!(String::from_utf8(out).unwrap().contains("aisix_enc_v1:"));
        for escaped in [
            &b"data: {\"\\u0069tem\":{\"encrypted_content\":\"CT\"}}\n\n"[..],
            b"data: {\"respons\\u0065\":{\"id\":\"resp_up\"}}\n\n",
        ] {
            assert!(tag(&mark, escaped).is_some());
        }
        let delta = b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n\n";
        assert!(tag(&mark, delta).is_none());
        for (level, lines) in [(tracing::Level::DEBUG, 1), (tracing::Level::INFO, 0)] {
            let (out, logs) = logs_at(level, || mark.apply_to_sse_frame(b"data: {\"a\":\n\n"));
            assert!(out.is_none());
            assert_eq!(
                logs.matches("responses context tag skipped").count(),
                lines,
                "{logs}"
            );
        }
        let direct = ContextAffinity::default().response_mark("m-1", Some("pk-1"), false);
        assert!(tag(&direct, delta).is_none());
        let out = String::from_utf8(tag(&direct, frame).unwrap()).unwrap();
        assert!(out.contains("\"id\":\"resp_up\""));
        assert!(!out.contains("\"encrypted_content\":\"CT\""));
    }
}
