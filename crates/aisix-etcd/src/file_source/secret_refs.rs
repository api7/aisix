//! The `$secret://` references of a resources file.
//!
//! A reference that cannot work whatever the stores answer — malformed, to a
//! store the file does not have, or in a field that takes none — or a store
//! that would send the gateway's own Azure identity elsewhere is a mistake in
//! the file, so it fails the load like an unset `${VAR}` does. A row that does
//! not parse is left to the loader, which rejects it.

use std::collections::{BTreeSet, HashMap};

use aisix_core::models::{
    A2aAgent, CredentialFields, Guardrail, McpServer, ObservabilityExporter, OidcProvider,
    ProviderKey, SecretRef, SecretStore, SecretStoreType, FILE_STORE,
};
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::{ChannelError, ENV_PREFIX};
use crate::provider::RawEntry;

pub(super) fn check(entries: &[RawEntry]) -> Vec<ChannelError> {
    let rows: Vec<(&str, &str, Value)> = entries
        .iter()
        .filter_map(|entry| {
            let (kind, id) = entry
                .key
                .strip_prefix(ENV_PREFIX)?
                .strip_prefix('/')?
                .split_once('/')?;
            Some((kind, id, serde_json::from_slice(&entry.value).ok()?))
        })
        .collect();
    let mut errors = Vec::new();
    let mut stores: HashMap<String, SecretStoreType> = HashMap::new();
    for (kind, id, document) in &rows {
        if *kind != "secret_stores" {
            continue;
        }
        let Ok(store) = serde_json::from_value::<SecretStore>(document.clone()) else {
            continue;
        };
        if let Some(Err(message)) = store
            .azure
            .as_ref()
            .map(|azure| azure.check_default_chain())
        {
            errors.push(ChannelError {
                scope: format!("secret_stores[{id}]"),
                message: message.to_owned(),
            });
        }
        if stores
            .insert(store.name.clone(), store.store_type)
            .is_some()
        {
            errors.push(ChannelError {
                scope: format!("secret_stores[{id}]"),
                message: format!("another secret store is named {:?}", store.name),
            });
        }
    }
    for (kind, id, document) in &rows {
        let allowed = match *kind {
            "provider_keys" => credentials::<ProviderKey>(document),
            "mcp_servers" => credentials::<McpServer>(document),
            "a2a_agents" => credentials::<A2aAgent>(document),
            "guardrails" => credentials::<Guardrail>(document).map(|mut fields| {
                // The loader makes a Headroom guardrail of a row that carries
                // one's settings beside another kind.
                let key = document.pointer("/headroom/api_key");
                if let Some(key) = key.and_then(Value::as_str) {
                    fields.push(("headroom.api_key".to_owned(), key.to_owned()));
                }
                fields
            }),
            "observability_exporters" => credentials::<ObservabilityExporter>(document),
            "oidc_providers" => credentials::<OidcProvider>(document),
            "secret_stores" => credentials::<SecretStore>(document),
            _ => Some(Vec::new()),
        };
        let Some(allowed) = allowed else { continue };
        let mut report = |field: &str, message: String| {
            errors.push(ChannelError {
                scope: format!("{kind}[{id}]"),
                message: format!("field `{field}`: {message}"),
            });
        };
        for (field, value) in &allowed {
            if SecretRef::is_mentioned(value) {
                if let Err(message) = check_reference(value, *kind == "secret_stores", &stores) {
                    report(field, message);
                }
            }
        }
        let allowed: BTreeSet<&str> = allowed.iter().map(|(field, _)| field.as_str()).collect();
        for field in references(document) {
            if !allowed.contains(field.as_str()) {
                report(&field, "a secret reference is not accepted here".into());
            }
        }
    }
    errors
}

fn check_reference(
    value: &str,
    in_store: bool,
    stores: &HashMap<String, SecretStoreType>,
) -> Result<(), String> {
    let reference = SecretRef::parse(value)?;
    let store = if reference.store == FILE_STORE {
        None
    } else if in_store {
        return Err(format!(
            "a secret store's own credential can only refer to `{FILE_STORE}`"
        ));
    } else {
        Some(*stores.get(&reference.store).ok_or_else(|| {
            format!(
                "there is no secret store named {:?} in `secret_stores`",
                reference.store
            )
        })?)
    };
    Ok(reference.validate_for(store)?)
}

/// The credential fields of a row and their values; `None` when it does not
/// parse.
fn credentials<T>(document: &Value) -> Option<Vec<(String, String)>>
where
    T: CredentialFields + DeserializeOwned,
{
    let mut row: T = serde_json::from_value(document.clone()).ok()?;
    let mut fields = Vec::new();
    row.visit_credentials(&mut |field, value| fields.push((field.to_owned(), value.clone())));
    Some(fields)
}

/// The paths of the strings in `document` that are written as a reference.
fn references(document: &Value) -> Vec<String> {
    fn walk(path: &str, value: &Value, found: &mut Vec<String>) {
        let join = |name: &str| match path {
            "" => name.to_owned(),
            _ => format!("{path}.{name}"),
        };
        match value {
            Value::String(text) if SecretRef::is_reference(text) => found.push(path.to_owned()),
            Value::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    walk(&join(&index.to_string()), item, found);
                }
            }
            Value::Object(members) => {
                for (name, member) in members {
                    walk(&join(name), member, found);
                }
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    walk("", document, &mut found);
    found
}

#[cfg(test)]
mod tests {
    use super::super::read_str;

    const STORES: &str = r#"
secret_stores:
  - id: 0b6f3c1e-2f0a-4c5e-9d55-7d1a8b0c2e11
    name: vault
    type: vault
    vault: {address: "https://vault:8200", auth: {type: token, token: "$secret://file/token"}}
  - id: 0b6f3c1e-2f0a-4c5e-9d55-7d1a8b0c2e12
    name: azure
    type: azure
    azure: {vault_url: "https://a.vault.azure.net", auth: {type: default_chain}}
"#;

    fn errors(resources: &str) -> Vec<String> {
        match read_str(
            &format!("_format_version: \"2\"\n{STORES}{resources}"),
            "test.yaml",
            1,
            &|_| None,
        ) {
            Ok(_) => Vec::new(),
            Err(e) => e.errors.into_iter().map(|e| e.message).collect(),
        }
    }

    fn provider_key(fields: &str) -> Vec<String> {
        errors(&format!(
            "provider_keys:\n  - {{id: 0b6f3c1e-2f0a-4c5e-9d55-7d1a8b0c2e13, display_name: k, {fields}}}\n"
        ))
    }

    #[test]
    fn a_reference_that_can_be_read_loads() {
        for api_key in [
            "$secret://vault/team/openai#key",
            "$secret://azure/openai",
            "$secret://file/openai/key",
            r#"{\"access_key_id\": \"$secret://vault/aws#id\"}"#,
        ] {
            assert_eq!(
                provider_key(&format!("api_key: \"{api_key}\"")),
                [""; 0],
                "{api_key}"
            );
        }
    }

    #[test]
    fn a_headroom_row_written_beside_another_kind_loads() {
        let errors = errors(
            r#"
guardrails:
  - id: 0b6f3c1e-2f0a-4c5e-9d55-7d1a8b0c2e13
    name: h
    kind: pii
    hook_point: input
    headroom: {api_base: "http://headroom.test", api_key: "$secret://vault/h#k"}
"#,
        );
        assert_eq!(errors, [""; 0]);
    }

    #[test]
    fn a_reference_that_can_never_be_read_fails_the_load() {
        for (fields, expected) in [
            (
                r#"api_key: "$secret://other/a#k""#,
                "no secret store named \"other\"",
            ),
            (r#"api_key: "$secret://vault/a""#, "needs `#<key>`"),
            (
                r#"api_key: "$secret://azure/a/v1""#,
                "not an Azure Key Vault",
            ),
            (r#"api_key: "$secret://file/../a""#, "segment"),
            (r#"api_key: " $secret://file/a""#, "whole value"),
            (
                r#"api_key: k, request: {default_headers: {x-auth: "Bearer $secret://file/a"}}"#,
                "whole value",
            ),
            (
                r#"api_key: k, api_base: "$secret://file/a""#,
                "not accepted here",
            ),
        ] {
            let errors = provider_key(fields);
            assert_eq!(errors.len(), 1, "{fields}: {errors:?}");
            assert!(errors[0].contains(expected), "{fields}: {errors:?}");
        }
    }

    #[test]
    fn verification_keys_and_store_credentials_take_no_store_reference() {
        for resources in [
            r#"
oidc_providers:
  - {id: 0b6f3c1e-2f0a-4c5e-9d55-7d1a8b0c2e13, name: o, hmac_secret: "$secret://vault/a-long-enough-reference#k"}
"#,
            r#"
id_signing_key:
  - {id: 0b6f3c1e-2f0a-4c5e-9d55-7d1a8b0c2e13, secret: "$secret://vault/a-long-enough-reference#k"}
"#,
        ] {
            let errors = errors(resources);
            assert_eq!(errors.len(), 1, "{errors:?}");
            assert!(errors[0].contains("not accepted here"), "{errors:?}");
        }
        let chained = STORES.replace("$secret://file/token", "$secret://azure/token");
        let result = read_str(
            &format!("_format_version: \"2\"\n{chained}"),
            "test.yaml",
            1,
            &|_| None,
        );
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("can only refer to `file`"));
    }

    #[test]
    fn the_gateways_own_azure_identity_is_only_for_azure_key_vault() {
        for (from, to) in [
            ("a.vault.azure.net", "vault.example.com"),
            ("https://a.vault", "http://a.vault"),
        ] {
            let elsewhere = STORES.replace(from, to);
            let result = read_str(
                &format!("_format_version: \"2\"\n{elsewhere}"),
                "test.yaml",
                1,
                &|_| None,
            );
            let error = result.unwrap_err().to_string();
            assert!(error.contains("Azure Key Vault domain"), "{to}: {error}");
        }
    }
}
