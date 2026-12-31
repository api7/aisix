//! References to secrets kept outside the configuration.
//!
//! A credential field may hold `$secret://<store>/<name>[#<key>]` instead of
//! the credential. The gateway reads the value from the named store and puts
//! it into the row before anything else sees the row; see the
//! `aisix-secrets` crate. This module holds what the row types need to know:
//! the syntax, which fields may carry a reference
//! ([`CredentialFields`]), and how a row says its credential could not be
//! read ([`UnresolvedSecret`]).

use serde_json::Value;

use super::guardrail::{BedrockAWSCredentials, Guardrail, GuardrailKind};
use super::{
    A2aAgent, ExporterKind, McpServer, ObservabilityExporter, OidcClientSecret, OidcProvider,
    ProviderKey, SecretStore, SecretStoreType,
};
use crate::credential::trimmed;
use crate::resource::Resource;

/// What every reference starts with.
const PREFIX: &str = "$secret://";

/// The store name that reads files below the gateway's `secrets.file_dir`.
/// It needs no `secret_stores` entry, and none may take its name.
pub const FILE_STORE: &str = "file";

/// A parsed `$secret://<store>/<name>[#<key>]`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SecretRef {
    /// Name of the `secret_stores` entry, or [`FILE_STORE`].
    pub store: String,
    /// The secret's name in that store. May contain `/`.
    pub name: String,
    /// The member of the secret to use; the whole value when absent.
    pub key: Option<String>,
}

impl SecretRef {
    /// Whether `value` mentions a reference anywhere. A credential that does
    /// but does not [`parse`](Self::parse) cannot be read, and is never the
    /// credential itself.
    pub fn is_mentioned(value: &str) -> bool {
        value.contains(PREFIX)
    }

    /// Whether `value` starts as a reference.
    pub fn is_reference(value: &str) -> bool {
        value.starts_with(PREFIX)
    }

    /// Parse a value for which [`Self::is_mentioned`] holds. The error names
    /// the broken rule and does not repeat the value.
    pub fn parse(value: &str) -> Result<Self, &'static str> {
        let rest = value
            .strip_prefix(PREFIX)
            .ok_or("a secret reference must be the whole value")?;
        // Reserved, so that escapes or parameters can be added without
        // changing what a stored reference means.
        if rest.contains(['%', '?']) || rest.contains(char::is_control) {
            return Err("a secret reference has no `%`, `?` or control character");
        }
        let (rest, key) = match rest.split_once('#') {
            Some((_, key)) if key.contains('#') => {
                return Err("a secret reference has at most one `#`")
            }
            Some((_, "")) => return Err("the key after `#` in a secret reference is empty"),
            Some((rest, key)) => (rest, Some(key.to_owned())),
            None => (rest, None),
        };
        let (store, name) = rest
            .split_once('/')
            .ok_or("a secret reference names a store and a secret")?;
        if !is_store_name(store) {
            return Err("the store name in a secret reference is not valid");
        }
        if name.is_empty() {
            return Err("the secret name in a secret reference is empty");
        }
        Ok(Self {
            store: store.to_owned(),
            name: name.to_owned(),
            key,
        })
    }

    /// The rules of the store the reference names: `None` is
    /// [`FILE_STORE`].
    pub fn validate_for(&self, store: Option<SecretStoreType>) -> Result<(), &'static str> {
        let only = |allowed: fn(char) -> bool| self.name.chars().all(allowed);
        let length = self.name.len();
        match store {
            None | Some(SecretStoreType::Vault) => {
                if self
                    .name
                    .split('/')
                    .any(|segment| matches!(segment, "" | "." | ".."))
                {
                    return Err("the secret name has an empty, `.` or `..` segment");
                }
                if store.is_some() && self.key.is_none() {
                    return Err("a reference to a Vault secret needs `#<key>`");
                }
            }
            // A name or an ARN.
            Some(SecretStoreType::Aws) => {
                if length > 2048 || !only(|c| c.is_ascii_alphanumeric() || "/_+=.@-:".contains(c)) {
                    return Err("the secret name is not an AWS Secrets Manager name or ARN");
                }
            }
            Some(SecretStoreType::Azure) => {
                if length > 127 || !only(|c| c.is_ascii_alphanumeric() || c == '-') {
                    return Err("the secret name is not an Azure Key Vault secret name");
                }
            }
            Some(SecretStoreType::Gcp) => {
                if length > 255 || !only(|c| c.is_ascii_alphanumeric() || "_-".contains(c)) {
                    return Err("the secret name is not a Google Secret Manager secret ID");
                }
            }
        }
        Ok(())
    }
}

impl std::fmt::Display for SecretRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{PREFIX}{}/{}", self.store, self.name)?;
        match &self.key {
            Some(key) => write!(f, "#{key}"),
            None => Ok(()),
        }
    }
}

/// `^[a-z0-9][a-z0-9_-]{0,62}$`, the pattern of a store's name.
fn is_store_name(name: &str) -> bool {
    let lower_alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    (1..=63).contains(&name.len())
        && name.bytes().next().is_some_and(lower_alnum)
        && name
            .bytes()
            .all(|b| lower_alnum(b) || matches!(b, b'_' | b'-'))
}

/// Why a secret could not be read. A closed set: it is a metric label and
/// part of the message a caller gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SecretErrorClass {
    /// The store refused the gateway's own login, or the gateway has none.
    AuthFailed,
    /// The login works but may not read this secret.
    PermissionDenied,
    /// The store has no such secret.
    NotFound,
    /// The secret has no member of the referenced name.
    KeyMissing,
    /// The secret's value is not usable as a credential.
    InvalidValue,
    /// The reference itself is malformed.
    InvalidReference,
    /// The store could not be reached or failed to answer.
    Unreachable,
    /// The store did not answer in time.
    Timeout,
    /// The store limits how often it may be read.
    Throttled,
    /// The referenced store does not exist or cannot be used as configured.
    NotConfigured,
}

impl SecretErrorClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AuthFailed => "auth_failed",
            Self::PermissionDenied => "permission_denied",
            Self::NotFound => "not_found",
            Self::KeyMissing => "key_missing",
            Self::InvalidValue => "invalid_value",
            Self::InvalidReference => "invalid_reference",
            Self::Unreachable => "unreachable",
            Self::Timeout => "timeout",
            Self::Throttled => "throttled",
            Self::NotConfigured => "not_configured",
        }
    }
}

/// Set on a row whose credential is a reference with no value yet.
/// The fields that held the reference are empty, and whoever would use the
/// credential fails instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnresolvedSecret {
    /// The store the reference names; empty when it could not be parsed.
    pub store: String,
    /// The credential field, as it is spelled in the document.
    pub field: String,
    /// `None` until the first read has finished.
    pub class: Option<SecretErrorClass>,
}

impl std::fmt::Display for UnresolvedSecret {
    /// Names the store and the field, and not the secret: this reaches the
    /// caller of the gateway.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.store.is_empty() {
            write!(f, "`{}` is not a valid secret reference", self.field)
        } else {
            write!(
                f,
                "`{}` could not be read from secret store \"{}\" ({})",
                self.field,
                self.store,
                self.class.map_or("not read yet", SecretErrorClass::as_str)
            )
        }
    }
}

/// Called with each credential field's path in the document and its value.
pub type VisitCredential<'a> = dyn FnMut(&str, &mut String) + 'a;

/// A row type with credential fields that accept a [`SecretRef`].
///
/// `oidc_providers.hmac_secret` and `id_signing_key` are not among them, and
/// [`OidcProvider::validate_semantics`] and
/// [`IdSigningKey::validate_semantics`](super::IdSigningKey::validate_semantics)
/// refuse one there: whoever knows a reference used as a verification key
/// could forge what it verifies.
pub trait CredentialFields: Resource + Clone {
    fn visit_credentials(&mut self, visit: &mut VisitCredential<'_>);

    fn unresolved_secret_mut(&mut self) -> &mut Option<UnresolvedSecret>;

    /// Whether the row is in use. Switching one off takes effect at once,
    /// whatever its references; `true` for a kind that has no switch.
    fn is_enabled(&self) -> bool;
}

/// Whether the credential field at `path` is sent as the value of an HTTP
/// header it names itself.
pub fn is_header_field(path: &str) -> bool {
    path.starts_with("request.default_headers.") || path.starts_with("headers.")
}

/// Every string below `value`, at any depth.
fn visit_strings(path: &str, value: &mut Value, visit: &mut VisitCredential<'_>) {
    match value {
        Value::String(text) => visit(path, text),
        Value::Array(items) => {
            for (index, item) in items.iter_mut().enumerate() {
                visit_strings(&format!("{path}.{index}"), item, visit);
            }
        }
        Value::Object(members) => {
            for (name, member) in members.iter_mut() {
                visit_strings(&format!("{path}.{name}"), member, visit);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

impl CredentialFields for ProviderKey {
    fn visit_credentials(&mut self, visit: &mut VisitCredential<'_>) {
        // Bedrock, Vertex and Azure credentials are a JSON document in the
        // same field, and its members may be references.
        let text = trimmed(&self.api_key);
        match serde_json::from_str::<Value>(text) {
            Ok(mut document @ Value::Object(_)) => {
                let before = document.clone();
                visit_strings("api_key", &mut document, visit);
                self.api_key = if document != before {
                    document.to_string()
                } else {
                    text.to_owned()
                };
            }
            _ => visit("api_key", &mut self.api_key),
        }
        let Some(request) = &mut self.request else {
            return;
        };
        for (name, value) in &mut request.default_headers {
            let written = value.clone();
            visit(&format!("request.default_headers.{name}"), value);
            if SecretRef::is_mentioned(&written) && *value != written {
                request.literal_headers.insert(name.clone());
            }
        }
        for (name, value) in &mut request.default_body_fields {
            visit_strings(&format!("request.default_body_fields.{name}"), value, visit);
        }
    }

    fn unresolved_secret_mut(&mut self) -> &mut Option<UnresolvedSecret> {
        &mut self.unresolved_secret
    }

    fn is_enabled(&self) -> bool {
        true
    }
}

impl CredentialFields for McpServer {
    fn visit_credentials(&mut self, visit: &mut VisitCredential<'_>) {
        if let Some(secret) = &mut self.secret {
            visit("secret", secret);
        }
    }

    fn unresolved_secret_mut(&mut self) -> &mut Option<UnresolvedSecret> {
        &mut self.unresolved_secret
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }
}

impl CredentialFields for A2aAgent {
    fn visit_credentials(&mut self, visit: &mut VisitCredential<'_>) {
        if let Some(secret) = &mut self.secret {
            visit("secret", secret);
        }
    }

    fn unresolved_secret_mut(&mut self) -> &mut Option<UnresolvedSecret> {
        &mut self.unresolved_secret
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }
}

impl CredentialFields for Guardrail {
    fn visit_credentials(&mut self, visit: &mut VisitCredential<'_>) {
        // Exhaustive, so a new kind says whether it has a credential.
        match &mut self.config {
            GuardrailKind::Keyword(_)
            | GuardrailKind::Pii(_)
            | GuardrailKind::Presidio(_)
            | GuardrailKind::Semantic(_) => {}
            GuardrailKind::Bedrock(cfg) => match &mut cfg.aws_credentials {
                BedrockAWSCredentials::Static {
                    access_key_id,
                    secret_access_key,
                    session_token,
                    ..
                } => {
                    visit("aws_credentials.access_key_id", access_key_id);
                    visit("aws_credentials.secret_access_key", secret_access_key);
                    if let Some(token) = session_token {
                        visit("aws_credentials.session_token", token);
                    }
                }
                BedrockAWSCredentials::ApiKey { api_key } => {
                    visit("aws_credentials.api_key", api_key);
                }
                BedrockAWSCredentials::DefaultChain { .. } => {}
            },
            GuardrailKind::AzureContentSafety(cfg) => visit("api_key", &mut cfg.api_key),
            GuardrailKind::AzureContentSafetyTextModeration(cfg) => {
                visit("api_key", &mut cfg.api_key);
            }
            GuardrailKind::AliyunTextModeration(cfg) => {
                visit("access_key_id", &mut cfg.access_key_id);
                visit("access_key_secret", &mut cfg.access_key_secret);
            }
            GuardrailKind::AliyunAiGuardrail(cfg) => {
                visit("access_key_id", &mut cfg.access_key_id);
                visit("access_key_secret", &mut cfg.access_key_secret);
            }
            GuardrailKind::Lakera(cfg) => visit("api_key", &mut cfg.api_key),
            GuardrailKind::OpenaiModeration(cfg) => visit("api_key", &mut cfg.api_key),
            GuardrailKind::Custom(cfg) => {
                for (name, value) in &mut cfg.secrets {
                    visit(&format!("secrets.{name}"), value);
                }
            }
            GuardrailKind::Headroom(cfg) => {
                if let Some(api_key) = &mut cfg.api_key {
                    visit("api_key", api_key);
                }
            }
        }
    }

    fn unresolved_secret_mut(&mut self) -> &mut Option<UnresolvedSecret> {
        &mut self.unresolved_secret
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }
}

impl CredentialFields for ObservabilityExporter {
    fn visit_credentials(&mut self, visit: &mut VisitCredential<'_>) {
        match &mut self.kind {
            ExporterKind::OtlpHttp(cfg) => {
                for (name, value) in &mut cfg.headers {
                    visit(&format!("headers.{name}"), value);
                }
            }
            // These name their credential (`credential_ref`) and hold none.
            ExporterKind::AliyunSls(_)
            | ExporterKind::ObjectStore(_)
            | ExporterKind::Datadog(_) => {}
        }
    }

    fn unresolved_secret_mut(&mut self) -> &mut Option<UnresolvedSecret> {
        &mut self.unresolved_secret
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }
}

impl CredentialFields for OidcProvider {
    fn visit_credentials(&mut self, visit: &mut VisitCredential<'_>) {
        let secret = self
            .login
            .as_mut()
            .and_then(|login| login.client_secret.as_mut());
        if let Some(secret) = secret {
            let mut value = secret.expose().to_owned();
            visit("login.client_secret", &mut value);
            *secret = OidcClientSecret::from(value);
        }
    }

    fn unresolved_secret_mut(&mut self) -> &mut Option<UnresolvedSecret> {
        &mut self.unresolved_secret
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }
}

/// Its own credentials, which accept a reference to [`FILE_STORE`] alone.
impl CredentialFields for SecretStore {
    fn visit_credentials(&mut self, visit: &mut VisitCredential<'_>) {
        self.visit_own_credentials(visit);
    }

    fn unresolved_secret_mut(&mut self) -> &mut Option<UnresolvedSecret> {
        &mut self.unresolved_secret
    }

    fn is_enabled(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parsed(text: &str) -> Result<(String, String, Option<String>), &'static str> {
        SecretRef::parse(text).map(|r| (r.store, r.name, r.key))
    }

    #[test]
    fn a_reference_splits_into_store_name_and_key() {
        for (text, store, name, key) in [
            ("$secret://vault/openai", "vault", "openai", None),
            (
                "$secret://corp-vault_1/team/a/openai#api_key",
                "corp-vault_1",
                "team/a/openai",
                Some("api_key"),
            ),
            ("$secret://v/a#b/c d", "v", "a", Some("b/c d")),
            ("$secret://aws//lead//a", "aws", "/lead//a", None),
            ("$secret://file/pki/key.txt", "file", "pki/key.txt", None),
        ] {
            assert_eq!(
                parsed(text),
                Ok((store.into(), name.into(), key.map(str::to_owned))),
                "{text}"
            );
        }
    }

    #[test]
    fn a_malformed_reference_is_still_a_reference() {
        for text in [
            "$secret://",
            "$secret://vault",
            "$secret://vault/",
            "$secret:///name",
            "$secret://Vault/name",
            "$secret://-vault/name",
            "$secret://vault/a%2fb#key",
            "$secret://vault/a?version=2#key",
            "$secret://vault/a#b#c",
            "$secret://vault/a#b?",
            "$secret://vault/a\n#key",
            "$secret://vault/a#",
            "$secret://vault/#key",
        ] {
            assert!(SecretRef::is_reference(text), "{text}");
            assert!(SecretRef::parse(text).is_err(), "{text}");
        }
        let long = format!("$secret://{}/n", "a".repeat(64));
        assert!(SecretRef::parse(&long).is_err());
    }

    #[test]
    fn a_reference_is_the_whole_value() {
        for text in [
            "Bearer $secret://v/n",
            " $secret://v/n",
            "{\"a\": \"$secret://v/n",
        ] {
            assert!(SecretRef::is_mentioned(text), "{text}");
            assert!(!SecretRef::is_reference(text), "{text}");
            assert!(SecretRef::parse(text).is_err(), "{text}");
        }
        for text in ["sk-1", "$SECRET://v/n", "$secret:/v/n"] {
            assert!(!SecretRef::is_mentioned(text), "{text}");
        }
    }

    #[test]
    fn a_name_follows_the_rules_of_its_store() {
        use SecretStoreType::{Aws, Azure, Gcp, Vault};
        for (store, name, ok) in [
            (Some(Vault), "team a/open.ai#k", true),
            (Some(Vault), "team/openai", false),
            (Some(Vault), "a//b#k", false),
            (Some(Vault), "a/../b#k", false),
            (Some(Vault), "./b#k", false),
            (Some(Vault), "a/#k", false),
            (None, "pki/tls.key", true),
            (None, "..data/key", true),
            (None, "../key", false),
            (None, "/etc/passwd", false),
            (Some(Aws), "/prod//openai", true),
            (
                Some(Aws),
                "arn:aws:secretsmanager:us-east-1:1:secret:a-AbC",
                true,
            ),
            (Some(Aws), "a b", false),
            (Some(Azure), "openai-key", true),
            (Some(Azure), "openai/0123", false),
            (Some(Azure), "open_ai", false),
            (Some(Gcp), "open_ai-key", true),
            (Some(Gcp), "projects/p/secrets/s", false),
        ] {
            let reference = SecretRef::parse(&format!("$secret://s/{name}")).unwrap();
            assert_eq!(
                reference.validate_for(store).is_ok(),
                ok,
                "{store:?} {name}"
            );
            assert_eq!(reference.to_string(), format!("$secret://s/{name}"));
        }
    }

    fn fields<T: CredentialFields>(row: &mut T) -> Vec<(String, String)> {
        let mut seen = Vec::new();
        row.visit_credentials(&mut |path, value| seen.push((path.to_owned(), value.clone())));
        seen.sort();
        seen
    }

    fn paths<T: CredentialFields + serde::de::DeserializeOwned>(row: Value) -> Vec<String> {
        let mut row: T = serde_json::from_value(row).expect("fixture deserializes");
        fields(&mut row).into_iter().map(|(path, _)| path).collect()
    }

    #[test]
    fn every_provider_key_credential_is_visited() {
        assert_eq!(
            paths::<ProviderKey>(json!({
                "display_name": "k",
                "api_key": "sk",
                "request": {
                    "default_headers": {"x-auth": "h"},
                    "default_body_fields": {"extra": {"list": ["a", 1], "deep": {"token": "t"}}, "n": 1}
                }
            })),
            [
                "api_key",
                "request.default_body_fields.extra.deep.token",
                "request.default_body_fields.extra.list.0",
                "request.default_headers.x-auth",
            ]
        );
    }

    #[test]
    fn members_of_a_json_credential_are_visited_one_by_one() {
        let document = r#"{"region": "us-east-1", "access_key_id": "$secret://v/a#id"}"#;
        let mut key: ProviderKey =
            serde_json::from_value(json!({"display_name": "k", "api_key": document})).unwrap();
        assert_eq!(
            fields(&mut key),
            [
                ("api_key.access_key_id".into(), "$secret://v/a#id".into()),
                ("api_key.region".into(), "us-east-1".to_owned()),
            ]
        );
        assert_eq!(
            key.api_key, document,
            "an unchanged document keeps its text"
        );

        key.visit_credentials(&mut |path, value| {
            if path == "api_key.access_key_id" {
                *value = "AK\"1".into();
            }
        });
        assert_eq!(
            serde_json::from_str::<Value>(&key.api_key).unwrap(),
            json!({"region": "us-east-1", "access_key_id": "AK\"1"})
        );
    }

    #[test]
    fn every_guardrail_credential_is_visited_and_needs_only_to_be_non_empty() {
        let row = |config: Value| {
            let mut row = json!({"name": "g", "hook_point": "input"});
            row.as_object_mut()
                .unwrap()
                .extend(config.as_object().unwrap().clone());
            row
        };
        for (config, expected) in [
            (
                json!({"kind": "bedrock", "guardrail_id": "g", "guardrail_version": "1",
                       "region": "us-east-1", "latency_mode": {"kind": "serial"},
                       "aws_credentials": {"kind": "static", "access_key_id": "a",
                                           "secret_access_key": "s", "session_token": "t"}}),
                vec![
                    "aws_credentials.access_key_id",
                    "aws_credentials.secret_access_key",
                    "aws_credentials.session_token",
                ],
            ),
            (
                json!({"kind": "bedrock", "guardrail_id": "g", "guardrail_version": "1",
                       "region": "us-east-1", "latency_mode": {"kind": "serial"},
                       "aws_credentials": {"kind": "api_key", "api_key": "a"}}),
                vec!["aws_credentials.api_key"],
            ),
            (
                json!({"kind": "azure_content_safety", "endpoint": "https://a", "api_key": "k"}),
                vec!["api_key"],
            ),
            (
                json!({"kind": "azure_content_safety_text_moderation", "endpoint": "https://a",
                       "api_key": "k"}),
                vec!["api_key"],
            ),
            (
                json!({"kind": "aliyun_text_moderation", "region": "cn-shanghai",
                       "access_key_id": "a", "access_key_secret": "s"}),
                vec!["access_key_id", "access_key_secret"],
            ),
            (
                json!({"kind": "aliyun_ai_guardrail", "region": "cn-shanghai",
                       "access_key_id": "a", "access_key_secret": "s"}),
                vec!["access_key_id", "access_key_secret"],
            ),
            (json!({"kind": "lakera", "api_key": "k"}), vec!["api_key"]),
            (
                json!({"kind": "openai_moderation", "api_key": "k"}),
                vec!["api_key"],
            ),
            (
                json!({"kind": "custom", "script": "x", "secrets": {"A": "1", "B": "2"}}),
                vec!["secrets.A", "secrets.B"],
            ),
            (
                json!({"kind": "headroom", "api_base": "http://h", "api_key": "k"}),
                vec!["api_key"],
            ),
            (json!({"kind": "keyword", "patterns": []}), vec![]),
        ] {
            assert_eq!(
                paths::<Guardrail>(row(config.clone())),
                expected,
                "{config}"
            );
            // The schemas ask no more of a credential than that it is not
            // empty, so a value read from a store needs no other check.
            for path in expected {
                let mut document = row(config.clone());
                let field = format!("/{}", path.replace('.', "/"));
                *document.pointer_mut(&field).unwrap() = json!("\u{1} é");
                crate::models::validate_guardrail_lenient(&document).unwrap();
            }
        }
    }

    #[test]
    fn the_other_credentials_are_visited() {
        assert_eq!(
            paths::<McpServer>(json!({"name": "s", "url": "https://x", "secret": "k"})),
            ["secret"]
        );
        assert_eq!(
            paths::<A2aAgent>(json!({"name": "s", "url": "https://x", "secret": "k"})),
            ["secret"]
        );
        assert_eq!(
            paths::<ObservabilityExporter>(json!({
                "name": "e", "kind": "otlp_http", "endpoint": "https://x",
                "headers": {"authorization": "k"}
            })),
            ["headers.authorization"]
        );
        let mut provider: OidcProvider = serde_json::from_value(json!({
            "name": "o", "hmac_secret": "$secret://v/n",
            "login": {"client_id": "c", "client_secret": "s"}
        }))
        .unwrap();
        assert_eq!(
            fields(&mut provider),
            [("login.client_secret".to_owned(), "s".to_owned())]
        );
        provider.visit_credentials(&mut |_, value| *value = "new".into());
        let secret = provider.login.unwrap().client_secret.unwrap();
        assert_eq!(secret.expose(), "new");
    }
}
