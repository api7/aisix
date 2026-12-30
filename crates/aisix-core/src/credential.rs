//! The text of a configured credential.

use crate::models::{CredentialFields, SecretRef};

/// `value` without what comes along when a credential is pasted or copied
/// out of a file: whitespace, Unicode included, a byte order mark and
/// zero-width spaces, at both ends. The control plane strips the same set
/// when it saves a credential.
pub fn trimmed(value: &str) -> &str {
    value.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{feff}' | '\u{200b}'))
}

/// Whether a provider credential is a JSON document rather than a plain key.
/// Anything else in front of the brace that no key starts with, such as a
/// quote or another invisible character, makes it a broken document: the
/// document's text must not be taken for a key and sent.
pub fn is_json_document(value: &str) -> bool {
    value
        .trim_start_matches(|c: char| !c.is_ascii_graphic() || matches!(c, '"' | '\''))
        .starts_with('{')
}

/// Leaves the credentials of a row [`trimmed`]. A secret reference with
/// something around it stays as written, since it has to be the whole value.
pub fn trim_fields<T: CredentialFields>(row: &mut T) {
    row.visit_credentials(&mut |path, value| {
        // Members of a JSON credential, and text of the request body.
        if path.starts_with("api_key.") || path.starts_with("request.default_body_fields.") {
            return;
        }
        let text = trimmed(value);
        if text.len() != value.len() && !SecretRef::is_reference(text) {
            *value = text.to_owned();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ProviderKey;
    use serde_json::json;

    #[test]
    fn a_row_keeps_nothing_around_its_credentials() {
        for around in [
            "\u{feff}",
            "\u{200b}",
            "\u{a0}",
            " \r\n",
            "\u{feff} \u{200b}\n",
        ] {
            let read = |api_key: &str| {
                let mut key: ProviderKey = serde_json::from_value(json!({
                    "display_name": "k",
                    "api_key": format!("{around}{api_key}{around}"),
                    "request": {
                        "default_headers": {"x-key": format!("{around}h{around}")},
                        "default_body_fields": {"stop": around},
                    },
                }))
                .unwrap();
                trim_fields(&mut key);
                let request = key.request.unwrap();
                assert_eq!(request.default_headers["x-key"], "h");
                assert_eq!(request.default_body_fields["stop"], around);
                key.api_key
            };
            for text in [
                "sk-1 a\u{feff}b",
                r#"{"region": "$secret://file/r", "private_key": "pem\n"}"#,
                r#"{"cut": "off""#,
            ] {
                assert_eq!(read(text), text);
            }
            // Refused as a reference, which is the whole value or none.
            let reference = "$secret://file/a";
            assert_eq!(read(reference), format!("{around}{reference}{around}"));
        }
    }

    #[test]
    fn a_document_is_told_from_a_key_whatever_stands_in_front() {
        for front in ["", "\u{feff}", "\u{200e}", "\u{2060} ", "'", "\"", "\0"] {
            assert!(is_json_document(&format!("{front}{{\"a\": 1}}")));
            assert!(!is_json_document(&format!("{front}sk-{{1}}")));
        }
    }
}
