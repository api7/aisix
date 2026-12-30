//! Render an [`ExportDocument`] as a resources-file YAML string.
//!
//! Emission uses `yaml-rust2`'s own `YamlEmitter` — the same crate whose
//! `YamlLoader` the file source parses with — so the output is guaranteed
//! to re-parse to an equivalent tree. In particular the emitter quotes
//! scalars that would otherwise change type (the mandatory
//! `_format_version: "2"` re-parses as the string `"2"`, not the integer
//! `2`), and quotes the `${VAR}` secret placeholders as needed.
//!
//! The top-level mapping is built directly so the header sits first and
//! collections follow in the file's fixed kind order; per-entry field
//! order is whatever `serde_json` produced (deterministic).

use serde_json::Value;
use yaml_rust2::yaml::Hash;
use yaml_rust2::{Yaml, YamlEmitter};

use super::document::ExportDocument;

use aisix_etcd::file_source::{FORMAT_VERSION, GLOBAL_SECTION};

/// Serialize the document to a resources-file YAML string.
pub fn emit_yaml(document: &ExportDocument) -> Result<String, String> {
    let mut root = Hash::new();
    root.insert(
        Yaml::String("_format_version".into()),
        Yaml::String(FORMAT_VERSION.into()),
    );
    insert_collections(&mut root, &document.collections);
    if !document.global_collections.is_empty() {
        let mut global = Hash::new();
        insert_collections(&mut global, &document.global_collections);
        root.insert(Yaml::String(GLOBAL_SECTION.into()), Yaml::Hash(global));
    }

    let mut out = String::new();
    YamlEmitter::new(&mut out)
        .dump(&Yaml::Hash(root))
        .map_err(|e| format!("YAML emit failed: {e}"))?;
    // The emitter writes a leading `---` document marker but no trailing
    // newline; add one so the file is POSIX-clean.
    out.push('\n');
    Ok(out)
}

fn insert_collections(into: &mut Hash, collections: &[(&'static str, Vec<Value>)]) {
    for (kind, entries) in collections {
        let array = Yaml::Array(entries.iter().map(json_to_yaml).collect());
        into.insert(Yaml::String((*kind).into()), array);
    }
}

/// Convert a JSON value to the `yaml-rust2` tree, object keys in
/// alphabetical order so two exports compare line by line. Numbers that
/// exceed `i64` fall back to their textual form as a YAML real, which
/// re-parses to the same number.
fn json_to_yaml(value: &Value) -> Yaml {
    match value {
        Value::Null => Yaml::Null,
        Value::Bool(b) => Yaml::Boolean(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Yaml::Integer(i)
            } else {
                Yaml::Real(n.to_string())
            }
        }
        Value::String(s) => Yaml::String(s.clone()),
        Value::Array(items) => Yaml::Array(items.iter().map(json_to_yaml).collect()),
        Value::Object(map) => {
            let mut hash = Hash::new();
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_by_key(|(key, _)| *key);
            for (key, child) in entries {
                hash.insert(Yaml::String(key.clone()), json_to_yaml(child));
            }
            Yaml::Hash(hash)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use yaml_rust2::YamlLoader;

    fn doc_with(collections: Vec<(&'static str, Vec<Value>)>) -> ExportDocument {
        ExportDocument {
            collections,
            global_collections: Vec::new(),
            secret_placeholders: Vec::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn format_version_reparses_as_a_string_not_an_integer() {
        let yaml = emit_yaml(&doc_with(vec![])).unwrap();
        let docs = YamlLoader::load_from_str(&yaml).unwrap();
        assert_eq!(docs.len(), 1, "must be a single document");
        // The loader keys off `Yaml::String("2")`; an unquoted `2` would
        // parse as an integer and be rejected.
        assert_eq!(
            docs[0]["_format_version"],
            Yaml::String("2".into()),
            "emitted:\n{yaml}"
        );
    }

    #[test]
    fn fields_are_written_in_alphabetical_order_at_every_level() {
        let row = json!({"zeta": {"b": 1, "a": 2}, "alpha": [{"d": 1, "c": 2}]});
        let yaml = emit_yaml(&doc_with(vec![("models", vec![row])])).unwrap();
        let keys: Vec<&str> = yaml
            .lines()
            .filter_map(|line| line.trim_start_matches([' ', '-']).split_once(':'))
            .map(|(key, _)| key)
            .skip_while(|key| *key != "models")
            .collect();
        assert_eq!(
            keys,
            ["models", "alpha", "c", "d", "zeta", "a", "b"],
            "{yaml}"
        );
    }

    #[test]
    fn secret_placeholder_scalar_round_trips_intact() {
        let collections = vec![(
            "provider_keys",
            vec![json!({
                "display_name": "openai-prod",
                "api_key": "${AISIXSECRET_PROVIDER_KEY_OPENAI_PROD_API_KEY}"
            })],
        )];
        let yaml = emit_yaml(&doc_with(collections)).unwrap();
        let docs = YamlLoader::load_from_str(&yaml).unwrap();
        let pk = &docs[0]["provider_keys"][0];
        assert_eq!(
            pk["api_key"],
            Yaml::String("${AISIXSECRET_PROVIDER_KEY_OPENAI_PROD_API_KEY}".into()),
            "emitted:\n{yaml}"
        );
        assert_eq!(pk["display_name"], Yaml::String("openai-prod".into()));
    }

    #[test]
    fn scalar_types_and_nesting_survive_a_round_trip() {
        let collections = vec![(
            "rate_limit_policies",
            vec![json!({
                "name": "cap",
                "scope": "model",
                "scope_ref": "6efd592d-a73b-573d-8e2c-e9e103692f92",
                "window": "minute",
                "max_requests": 300,
                "enabled": true
            })],
        )];
        let yaml = emit_yaml(&doc_with(collections)).unwrap();
        let docs = YamlLoader::load_from_str(&yaml).unwrap();
        let p = &docs[0]["rate_limit_policies"][0];
        // Integer stays an integer; string stays a string; bool a bool.
        assert_eq!(p["max_requests"], Yaml::Integer(300));
        assert_eq!(
            p["scope_ref"],
            Yaml::String("6efd592d-a73b-573d-8e2c-e9e103692f92".into())
        );
        assert_eq!(p["enabled"], Yaml::Boolean(true));
    }

    #[test]
    fn collections_are_emitted_in_the_supplied_order() {
        let yaml = emit_yaml(&doc_with(vec![
            (
                "provider_keys",
                vec![json!({"display_name": "pk", "api_key": "x"})],
            ),
            (
                "models",
                vec![json!({"display_name": "m", "provider_key_id": "pk"})],
            ),
        ]))
        .unwrap();
        let pk_at = yaml.find("provider_keys:").expect("has provider_keys");
        let models_at = yaml.find("models:").expect("has models");
        assert!(pk_at < models_at, "provider_keys before models:\n{yaml}");
    }
}
