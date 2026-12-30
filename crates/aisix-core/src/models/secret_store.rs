//! `SecretStore` entity — an external store credentials are read from,
//! stored in etcd under `secret_stores/<uuid>`.
//!
//! A credential field anywhere in the configuration names a secret in it
//! with [`SecretRef`](super::secret_ref::SecretRef), by the store's `name`.
//! The gateway reads the store; nothing else does.

use serde::{Deserialize, Serialize};

use super::secret_ref::VisitCredential;
use crate::resource::Resource;

/// Which external store a `secret_stores` entry connects to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SecretStoreType {
    /// HashiCorp Vault, KV secrets engine.
    Vault,
    /// AWS Secrets Manager.
    Aws,
    /// Azure Key Vault.
    Azure,
    /// Google Secret Manager.
    Gcp,
}

impl SecretStoreType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vault => "vault",
            Self::Aws => "aws",
            Self::Azure => "azure",
            Self::Gcp => "gcp",
        }
    }
}

/// How the gateway signs in to HashiCorp Vault.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VaultAuth {
    /// A Vault token. The gateway renews a renewable token before it expires.
    Token {
        /// The token. Accepts a `$secret://file/<path>` reference to a file
        /// in the gateway's `secrets.file_dir`. The gateway does not log the
        /// plaintext value.
        #[schemars(length(min = 1))]
        token: String,
        /// Vault Enterprise namespace to sign in to. Defaults to the store's
        /// `namespace`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        namespace: Option<String>,
    },
    /// The AppRole auth method.
    Approle {
        /// RoleID of the AppRole.
        #[schemars(length(min = 1))]
        role_id: String,
        /// SecretID of the AppRole. Accepts a `$secret://file/<path>`
        /// reference to a file in the gateway's `secrets.file_dir`. The
        /// gateway does not log the plaintext value.
        #[schemars(length(min = 1))]
        secret_id: String,
        /// Path the auth method is mounted at.
        #[serde(default = "default_approle_mount")]
        #[schemars(length(min = 1))]
        mount: String,
        /// Vault Enterprise namespace to sign in to. Defaults to the store's
        /// `namespace`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        namespace: Option<String>,
    },
    /// The Kubernetes auth method, with the service account token of the pod
    /// the gateway runs in.
    Kubernetes {
        /// Vault role to sign in as.
        #[schemars(length(min = 1))]
        role: String,
        /// Path the auth method is mounted at.
        #[serde(default = "default_kubernetes_mount")]
        #[schemars(length(min = 1))]
        mount: String,
        /// Vault Enterprise namespace to sign in to. Defaults to the store's
        /// `namespace`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        namespace: Option<String>,
    },
}

/// Connection to HashiCorp Vault.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct VaultStoreConfig {
    /// HTTP(S) address of the Vault server, such as
    /// `https://vault.example.com:8200`.
    #[schemars(length(min = 1))]
    pub address: String,

    /// Vault Enterprise namespace that holds the secrets engine, and the auth
    /// method unless `auth` names another.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub namespace: Option<String>,

    /// Path the KV secrets engine is mounted at.
    #[serde(default = "default_vault_mount")]
    #[schemars(length(min = 1))]
    pub mount: String,

    /// Version of the KV secrets engine.
    #[serde(default = "default_kv_version")]
    #[schemars(range(min = 1, max = 2))]
    pub kv_version: u8,

    /// Path prepended to the secret name of every reference to this store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub path_prefix: Option<String>,

    /// PEM-encoded certificate authority certificates trusted for this
    /// server, in addition to the gateway's trust store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub ca_cert: Option<String>,

    /// How the gateway signs in.
    pub auth: VaultAuth,
}

/// How the gateway signs in to AWS Secrets Manager.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AwsStoreAuth {
    /// Credentials from the gateway's own AWS environment: environment
    /// variables, web identity (for example IRSA on EKS), the ECS container
    /// credentials endpoint, or the EC2 instance profile.
    DefaultChain {
        /// ARN of an IAM role to assume with these credentials.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_arn: Option<String>,
        /// External ID the role's trust policy requires. Requires `role_arn`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        external_id: Option<String>,
    },
    /// A fixed access key pair.
    Static {
        /// AWS access key ID. Accepts a `$secret://file/<path>` reference to
        /// a file in the gateway's `secrets.file_dir`.
        #[schemars(length(min = 1))]
        access_key_id: String,
        /// AWS secret access key. Accepts a `$secret://file/<path>`
        /// reference to a file in the gateway's `secrets.file_dir`. The
        /// gateway does not log the plaintext value.
        #[schemars(length(min = 1))]
        secret_access_key: String,
        /// AWS session token that accompanies temporary access keys. Accepts
        /// a `$secret://file/<path>` reference to a file in the gateway's
        /// `secrets.file_dir`. The gateway does not log the plaintext value.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        session_token: Option<String>,
        /// ARN of an IAM role to assume with these credentials.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_arn: Option<String>,
        /// External ID the role's trust policy requires. Requires `role_arn`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        external_id: Option<String>,
    },
}

/// Connection to AWS Secrets Manager.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AwsStoreConfig {
    /// AWS region of the secrets.
    #[schemars(length(min = 1))]
    pub region: String,

    /// HTTP(S) endpoint of Secrets Manager to use instead of the region's
    /// public one, such as a VPC endpoint. AWS STS is not reached through it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub endpoint_url: Option<String>,

    /// How the gateway signs in.
    pub auth: AwsStoreAuth,
}

/// The domains of Azure Key Vault's vaults, in the public, China and US
/// Government clouds:
/// <https://learn.microsoft.com/en-us/azure/key-vault/general/about-keys-secrets-certificates#dns-suffixes-for-object-identifiers>
const AZURE_VAULT_DOMAINS: [&str; 3] = [
    ".vault.azure.net",
    ".vault.azure.cn",
    ".vault.usgovcloudapi.net",
];

/// How the gateway signs in to Azure Key Vault.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AzureStoreAuth {
    /// Credentials from the gateway's own Azure environment, such as a
    /// managed identity or workload identity. Requires an `https` `vault_url`
    /// in an Azure Key Vault domain: `vault.azure.net`, `vault.azure.cn` or
    /// `vault.usgovcloudapi.net`.
    DefaultChain,
    /// A Microsoft Entra application with a client secret.
    ClientSecret {
        /// Microsoft Entra tenant ID.
        #[schemars(length(min = 1))]
        tenant_id: String,
        /// Application (client) ID.
        #[schemars(length(min = 1))]
        client_id: String,
        /// Client secret. Accepts a `$secret://file/<path>` reference to a
        /// file in the gateway's `secrets.file_dir`. The gateway does not log
        /// the plaintext value.
        #[schemars(length(min = 1))]
        client_secret: String,
    },
}

/// Connection to Azure Key Vault.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AzureStoreConfig {
    /// HTTP(S) URL of the vault, such as `https://my-vault.vault.azure.net`.
    #[schemars(length(min = 1))]
    pub vault_url: String,

    /// How the gateway signs in.
    pub auth: AzureStoreAuth,
}

impl AzureStoreConfig {
    /// Refuse to send the token of the gateway's own identity to a host that
    /// is not Azure Key Vault's, or in the clear.
    pub fn check_default_chain(&self) -> Result<(), &'static str> {
        if self.auth != AzureStoreAuth::DefaultChain {
            return Ok(());
        }
        let is_vault = url::Url::parse(self.vault_url.trim()).is_ok_and(|url| {
            url.scheme() == "https"
                && url.host_str().is_some_and(|host| {
                    AZURE_VAULT_DOMAINS
                        .iter()
                        .any(|domain| host.ends_with(domain))
                })
        });
        if is_vault {
            Ok(())
        } else {
            Err(
                "`auth.type: default_chain` needs an `https` `azure.vault_url` in an Azure Key \
                 Vault domain (vault.azure.net, vault.azure.cn or vault.usgovcloudapi.net)",
            )
        }
    }
}

/// How the gateway signs in to Google Secret Manager.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GcpStoreAuth {
    /// Application Default Credentials from the gateway's own Google Cloud
    /// environment, such as Workload Identity.
    DefaultChain,
    /// A service account key.
    ServiceAccount {
        /// The service account key file's JSON content, as a string. Accepts
        /// a `$secret://file/<path>` reference to a file in the gateway's
        /// `secrets.file_dir`. The gateway does not log the plaintext value.
        #[schemars(length(min = 1))]
        service_account_json: String,
    },
}

/// Connection to Google Secret Manager.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GcpStoreConfig {
    /// Google Cloud project ID that holds the secrets.
    #[schemars(length(min = 1))]
    pub project_id: String,

    /// How the gateway signs in.
    pub auth: GcpStoreAuth,
}

/// An external secret store. Credential fields of other resources read from
/// it with `$secret://<name>/<secret name>[#<key>]` in place of the
/// credential; the gateway refreshes what it read every
/// `refresh_interval_seconds` and keeps the last value it read while the
/// store cannot be read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SecretStore {
    /// Name that references use, unique within the environment. `file` is
    /// reserved for files in the gateway's `secrets.file_dir`.
    #[schemars(regex(pattern = r"^[a-z0-9][a-z0-9_-]{0,62}$"))]
    pub name: String,

    /// Kind of store. The configuration object of the same name is required.
    #[serde(rename = "type")]
    pub store_type: SecretStoreType,

    /// How often the gateway reads the referenced secrets again, in seconds.
    #[serde(default = "default_refresh_interval_seconds")]
    #[schemars(range(min = 30, max = 86400))]
    pub refresh_interval_seconds: u32,

    /// HashiCorp Vault connection, for `type: vault`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<VaultStoreConfig>,

    /// AWS Secrets Manager connection, for `type: aws`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws: Option<AwsStoreConfig>,

    /// Azure Key Vault connection, for `type: azure`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub azure: Option<AzureStoreConfig>,

    /// Google Secret Manager connection, for `type: gcp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gcp: Option<GcpStoreConfig>,

    /// Set while a credential of this row is a secret reference with no value.
    /// Never part of the document.
    #[serde(skip)]
    pub unresolved_secret: Option<super::UnresolvedSecret>,

    /// etcd-key uuid. Filled by the loader and never included in the
    /// JSON payload.
    #[serde(skip)]
    pub(crate) runtime_id: String,
}

fn default_approle_mount() -> String {
    "approle".to_owned()
}

fn default_kubernetes_mount() -> String {
    "kubernetes".to_owned()
}

fn default_vault_mount() -> String {
    "secret".to_owned()
}

fn default_kv_version() -> u8 {
    2
}

fn default_refresh_interval_seconds() -> u32 {
    300
}

/// What a derived `Debug` would print of an auth object, without its
/// credentials.
macro_rules! debug_as_type {
    ($($ty:ident { $($variant:ident => $name:literal),+ $(,)? })+) => {$(
        impl std::fmt::Debug for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(match self {
                    $(Self::$variant { .. } => concat!(stringify!($ty), "(", $name, ")"),)+
                })
            }
        }
    )+};
}

debug_as_type! {
    VaultAuth { Token => "token", Approle => "approle", Kubernetes => "kubernetes" }
    AwsStoreAuth { DefaultChain => "default_chain", Static => "static" }
    AzureStoreAuth { DefaultChain => "default_chain", ClientSecret => "client_secret" }
    GcpStoreAuth { DefaultChain => "default_chain", ServiceAccount => "service_account" }
}

impl SecretStore {
    /// The store's own credentials: the fields that accept a
    /// `$secret://file/…` reference. A row may carry the configuration of
    /// another type too, which nothing reads.
    pub(super) fn visit_own_credentials(&mut self, visit: &mut VisitCredential<'_>) {
        if let (SecretStoreType::Vault, Some(vault)) = (self.store_type, &mut self.vault) {
            match &mut vault.auth {
                VaultAuth::Token { token, .. } => visit("vault.auth.token", token),
                VaultAuth::Approle { secret_id, .. } => visit("vault.auth.secret_id", secret_id),
                VaultAuth::Kubernetes { .. } => {}
            }
        }
        if let (SecretStoreType::Aws, Some(aws)) = (self.store_type, &mut self.aws) {
            match &mut aws.auth {
                AwsStoreAuth::DefaultChain { .. } => {}
                AwsStoreAuth::Static {
                    access_key_id,
                    secret_access_key,
                    session_token,
                    ..
                } => {
                    visit("aws.auth.access_key_id", access_key_id);
                    visit("aws.auth.secret_access_key", secret_access_key);
                    if let Some(token) = session_token {
                        visit("aws.auth.session_token", token);
                    }
                }
            }
        }
        if let (SecretStoreType::Azure, Some(azure)) = (self.store_type, &mut self.azure) {
            match &mut azure.auth {
                AzureStoreAuth::DefaultChain => {}
                AzureStoreAuth::ClientSecret { client_secret, .. } => {
                    visit("azure.auth.client_secret", client_secret);
                }
            }
        }
        if let (SecretStoreType::Gcp, Some(gcp)) = (self.store_type, &mut self.gcp) {
            match &mut gcp.auth {
                GcpStoreAuth::DefaultChain => {}
                GcpStoreAuth::ServiceAccount {
                    service_account_json,
                } => visit("gcp.auth.service_account_json", service_account_json),
            }
        }
    }
}

impl Resource for SecretStore {
    fn id(&self) -> &str {
        &self.runtime_id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn kind() -> &'static str {
        "secret_stores"
    }
}

/// The rules between fields: each type needs its own configuration object,
/// and `file` is not a store's name.
pub(super) fn secret_store_coupling() -> serde_json::Value {
    let mut rules: Vec<_> = ["vault", "aws", "azure", "gcp"]
        .iter()
        .map(|name| {
            serde_json::json!({
                "if": { "properties": { "type": { "const": name } }, "required": ["type"] },
                "then": { "required": [name] }
            })
        })
        .collect();
    rules.push(serde_json::json!({
        "properties": { "name": { "not": { "const": super::secret_ref::FILE_STORE } } }
    }));
    rules.into()
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;
    use crate::models::{validate_secret_store, validate_secret_store_lenient};

    fn vault(auth: Value) -> Value {
        json!({"name": "v", "type": "vault",
               "vault": {"address": "https://vault:8200", "auth": auth}})
    }

    fn documents() -> Vec<Value> {
        vec![
            vault(json!({"type": "token", "token": "t"})),
            vault(json!({"type": "approle", "role_id": "r", "secret_id": "$secret://file/id"})),
            vault(json!({"type": "kubernetes", "role": "gw"})),
            json!({"name": "a", "type": "aws", "aws": {"region": "us-east-1",
                "auth": {"type": "default_chain"}}}),
            json!({"name": "a", "type": "aws", "aws": {"region": "us-east-1",
                "auth": {"type": "static", "access_key_id": "i", "secret_access_key": "s",
                         "role_arn": "arn", "external_id": "e"}}}),
            json!({"name": "z", "type": "azure", "azure": {"vault_url": "https://z.vault.azure.net",
                "auth": {"type": "default_chain"}}}),
            json!({"name": "z", "type": "azure", "azure": {"vault_url": "https://z.vault.azure.net",
                "auth": {"type": "client_secret", "tenant_id": "t", "client_id": "c",
                         "client_secret": "s"}}}),
            json!({"name": "g", "type": "gcp", "gcp": {"project_id": "p",
                "auth": {"type": "default_chain"}}}),
            json!({"name": "g", "type": "gcp", "gcp": {"project_id": "p",
                "auth": {"type": "service_account", "service_account_json": "{}"}}}),
        ]
    }

    #[test]
    fn every_type_loads_from_what_the_write_schema_accepts() {
        for document in documents() {
            validate_secret_store(&document).unwrap_or_else(|e| panic!("{document}: {e}"));
            validate_secret_store_lenient(&document).unwrap_or_else(|e| panic!("{document}: {e}"));
            serde_json::from_value::<SecretStore>(document.clone())
                .unwrap_or_else(|e| panic!("{document}: {e}"));
        }
    }

    #[test]
    fn the_write_schema_keeps_the_gateways_azure_identity_to_key_vault() {
        let store = |url: &str, auth: &Value| {
            validate_secret_store(&json!({"name": "z", "type": "azure",
                "azure": {"vault_url": url, "auth": auth}}))
        };
        let own = json!({"type": "default_chain"});
        let application = json!({"type": "client_secret", "tenant_id": "t", "client_id": "c",
                                 "client_secret": "s"});
        for url in [
            "https://z.vault.azure.net/",
            "https://z.vault.azure.cn",
            "https://z.vault.usgovcloudapi.net:443",
        ] {
            store(url, &own).unwrap_or_else(|e| panic!("{url}: {e}"));
        }
        for url in [
            "http://z.vault.azure.net",
            "https://evilvault.azure.net",
            "https://z.vault.azure.net.example.com",
            "https://z.vault.azure.net@example.com",
            "https://example.com/z.vault.azure.net",
            "https://example.com#.vault.azure.net",
            "https://example.com\\.vault.azure.net",
        ] {
            assert!(store(url, &own).is_err(), "{url}");
            store(url, &application).unwrap_or_else(|e| panic!("{url}: {e}"));
            let config = |auth: &Value| -> AzureStoreConfig {
                serde_json::from_value(json!({"vault_url": url, "auth": auth})).unwrap()
            };
            assert!(config(&own).check_default_chain().is_err(), "{url}");
            config(&application).check_default_chain().unwrap();
        }
    }

    #[test]
    fn defaults_are_the_documented_ones() {
        let store: SecretStore =
            serde_json::from_value(vault(json!({"type": "kubernetes", "role": "gw"}))).unwrap();
        assert_eq!(store.refresh_interval_seconds, 300);
        let vault = store.vault.unwrap();
        assert_eq!((vault.mount.as_str(), vault.kv_version), ("secret", 2));
        assert_eq!(
            vault.auth,
            VaultAuth::Kubernetes {
                role: "gw".into(),
                mount: "kubernetes".into(),
                namespace: None,
            }
        );
    }

    #[test]
    fn a_store_that_nothing_could_read_from_is_refused_on_both_sets() {
        let base = vault(json!({"type": "token", "token": "t"}));
        let with = |pointer: &str, value: Value| {
            let mut doc = base.clone();
            match doc.pointer_mut(pointer) {
                Some(slot) => *slot = value,
                None => {
                    doc[pointer.trim_start_matches('/')] = value;
                }
            }
            doc
        };
        let mut missing_config = base.clone();
        missing_config
            .as_object_mut()
            .unwrap()
            .shift_remove("vault");
        for bad in [
            with("/name", json!("file")),
            with("/name", json!("Upper")),
            with("/name", json!("a".repeat(64))),
            with("/type", json!("other")),
            with("/type", json!("aws")),
            with("/refresh_interval_seconds", json!(29)),
            with("/refresh_interval_seconds", json!(86401)),
            with("/vault/auth", json!({"type": "token"})),
            with("/vault/auth", json!({"type": "ldap"})),
            missing_config,
        ] {
            assert!(validate_secret_store(&bad).is_err(), "{bad}");
            assert!(validate_secret_store_lenient(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn write_only_rules_do_not_drop_a_stored_store() {
        let mut other_config = vault(json!({"type": "token", "token": "t"}));
        other_config["gcp"] = json!({"project_id": "p", "auth": {"type": "default_chain"}});
        let mut unknown = vault(json!({"type": "token", "token": "t", "later": 1}));
        unknown["vault"]["later"] = json!(1);
        let mut external_id = documents()[4].clone();
        external_id["aws"]["auth"]
            .as_object_mut()
            .unwrap()
            .shift_remove("role_arn");
        let mut address = vault(json!({"type": "token", "token": "t"}));
        address["vault"]["address"] = json!("vault:8200");
        let mut identity = documents()[5].clone();
        identity["azure"]["vault_url"] = json!("https://vault.example.com");
        for document in [other_config, unknown, external_id, address, identity] {
            assert!(validate_secret_store(&document).is_err(), "{document}");
            validate_secret_store_lenient(&document).unwrap_or_else(|e| panic!("{document}: {e}"));
            serde_json::from_value::<SecretStore>(document).expect("stored row loads");
        }
    }

    #[test]
    fn the_configuration_of_another_type_holds_no_credential_of_the_store() {
        let mut document = vault(json!({"type": "token", "token": "t"}));
        document["gcp"] = json!({"project_id": "p", "auth": {
            "type": "service_account", "service_account_json": "$secret://file/absent",
        }});
        let mut store: SecretStore = serde_json::from_value(document).unwrap();
        let mut seen = Vec::new();
        crate::models::CredentialFields::visit_credentials(&mut store, &mut |path, _| {
            seen.push(path.to_owned());
        });
        assert_eq!(seen, ["vault.auth.token"]);
    }

    #[test]
    fn credentials_are_visited_and_never_debug_printed() {
        let mut seen = Vec::new();
        for document in documents() {
            let mut store: SecretStore = serde_json::from_value(document).unwrap();
            crate::models::CredentialFields::visit_credentials(&mut store, &mut |path, value| {
                *value = "s3cr3t-value".into();
                seen.push(path.to_owned());
            });
            assert!(!format!("{store:?}").contains("s3cr3t-value"));
        }
        assert_eq!(
            seen,
            [
                "vault.auth.token",
                "vault.auth.secret_id",
                "aws.auth.access_key_id",
                "aws.auth.secret_access_key",
                "azure.auth.client_secret",
                "gcp.auth.service_account_json",
            ]
        );
    }
}
