//! The text of a configured credential.

use serde::{Deserialize, Deserializer};

use crate::models::SecretRef;

/// `value` without what comes along when a credential is pasted or copied
/// out of a file: whitespace, Unicode included, a byte order mark and
/// zero-width spaces, at both ends. The control plane strips the same set
/// when it saves a credential.
pub fn trimmed(value: &str) -> &str {
    value.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{feff}' | '\u{200b}'))
}

/// Whether a credential is a JSON document rather than a plain key: it has to
/// parse as one, and its text is never sent anywhere.
pub fn is_json_document(value: &str) -> bool {
    trimmed(value).starts_with('{')
}

/// Reads a credential field [`trimmed`]. A secret reference with something
/// around it stays as written, since it has to be the whole value.
pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let value = String::deserialize(d)?;
    let text = trimmed(&value);
    if text.len() == value.len() || SecretRef::is_reference(text) {
        return Ok(value);
    }
    Ok(text.to_owned())
}
