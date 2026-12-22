//! The handshake policy of a TLS block — `min_version` and
//! `key_exchange_groups` — turned into the rustls `CryptoProvider` that
//! enforces it.
//!
//! A provider is the one place both settings can be enforced for every
//! client stack the gateway links: rustls offers a protocol version only
//! when the provider carries a cipher suite for it, and offers exactly the
//! provider's key-exchange groups. A stack that accepts no `ClientConfig`
//! of ours (redis-rs, tonic, `object_store`'s reqwest) builds on the
//! process-default provider, which `main` installs from `upstream.tls`.

use std::sync::Arc;

use aisix_core::config::{TlsMinVersion, UpstreamTlsConfig};
use aisix_core::TlsConfig;
use rustls::crypto::{CryptoProvider, SupportedKxGroup};
use rustls::NamedGroup;

/// IANA TLS Supported Groups names this gateway recognises, with the
/// rustls identifier each names. Whether a recognised group can be used
/// is a separate question, answered by [`offered_groups`].
const GROUP_NAMES: &[(&str, NamedGroup)] = &[
    ("secp256r1", NamedGroup::secp256r1),
    ("secp384r1", NamedGroup::secp384r1),
    ("secp521r1", NamedGroup::secp521r1),
    ("x25519", NamedGroup::X25519),
    ("x448", NamedGroup::X448),
    ("ffdhe2048", NamedGroup::FFDHE2048),
    ("ffdhe3072", NamedGroup::FFDHE3072),
    ("ffdhe4096", NamedGroup::FFDHE4096),
    ("ffdhe6144", NamedGroup::FFDHE6144),
    ("ffdhe8192", NamedGroup::FFDHE8192),
    ("MLKEM512", NamedGroup::MLKEM512),
    ("MLKEM768", NamedGroup::MLKEM768),
    ("MLKEM1024", NamedGroup::MLKEM1024),
    ("SecP256r1MLKEM768", NamedGroup::secp256r1MLKEM768),
    ("X25519MLKEM768", NamedGroup::X25519MLKEM768),
];

/// Whether this is the FIPS 140-3 build (the `fips` feature, the `-fips`
/// images): every TLS connection and the gateway's own cryptography run on
/// the AWS-LC FIPS module, restricted to what it approves.
pub const FIPS_BUILD: bool = cfg!(feature = "fips");

/// The crypto provider every TLS connection of this build is built on —
/// in the FIPS build, the FIPS provider.
///
/// Every provider the gateway uses derives from this one, through
/// [`TlsPolicy::provider`]: one built anywhere else escapes the
/// configured handshake policy.
pub fn base_provider() -> CryptoProvider {
    #[cfg(feature = "fips")]
    return rustls::crypto::default_fips_provider();
    #[cfg(not(feature = "fips"))]
    return rustls::crypto::aws_lc_rs::default_provider();
}

/// Every key-exchange group [`base_provider`]'s library implements,
/// including the ones it does not offer by default. The FIPS build offers
/// only the approved ones, so naming any other (`x25519`, say) in
/// `key_exchange_groups` is refused like a group the library lacks.
fn offered_groups() -> &'static [&'static dyn SupportedKxGroup] {
    #[cfg(feature = "fips")]
    {
        static APPROVED: std::sync::OnceLock<Vec<&'static dyn SupportedKxGroup>> =
            std::sync::OnceLock::new();
        APPROVED.get_or_init(|| {
            rustls::crypto::aws_lc_rs::ALL_KX_GROUPS
                .iter()
                .copied()
                .filter(|g| g.fips())
                .collect()
        })
    }
    #[cfg(not(feature = "fips"))]
    rustls::crypto::aws_lc_rs::ALL_KX_GROUPS
}

/// In the FIPS build, refuse a TLS configuration that does not report
/// itself FIPS-approved (`fips()` of a rustls `ServerConfig`, `ClientConfig`
/// or provider). Every configuration the gateway builds is held to it, so a
/// path that escaped the FIPS provider fails boot or the client build
/// instead of handshaking outside the module. Always `Ok` otherwise.
pub fn require_fips(what: &str, fips: bool) -> Result<(), String> {
    if FIPS_BUILD && !fips {
        return Err(format!(
            "{what}: the TLS configuration is not FIPS 140-3 approved, which the FIPS build \
             refuses"
        ));
    }
    Ok(())
}

/// The AWS-LC FIPS module this build runs on, as `AWS-LC FIPS <version>`;
/// `None` outside the FIPS build.
pub fn fips_module() -> Option<String> {
    FIPS_BUILD.then(|| format!("AWS-LC FIPS {}", aws_lc_rs::awslc_version()))
}

/// The FIPS build's own checks: the module is in FIPS mode, and the
/// configurations that are not built from a provider of ours — the process
/// default, and the AWS SDK's own connector — report themselves approved.
#[cfg(feature = "fips")]
fn verify_fips_module() -> Result<(), String> {
    aws_lc_rs::try_fips_mode()
        .map_err(|e| format!("the AWS-LC FIPS module is not in FIPS mode: {e}"))?;
    let default = CryptoProvider::get_default()
        .ok_or("no process-default TLS crypto provider is installed")?;
    require_fips("the process-default TLS crypto provider", default.fips())?;
    #[cfg(feature = "aws")]
    {
        // What the AWS SDK's connector builds with `CryptoMode::AwsLcFips`
        // when no handshake policy is set: the FIPS provider, its cipher
        // suites narrowed, the library's protocol versions.
        let sdk = rustls::ClientConfig::builder_with_provider(Arc::new(
            rustls::crypto::default_fips_provider(),
        ))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("the AWS SDK's TLS configuration: {e}"))?
        .with_root_certificates(rustls::RootCertStore::empty())
        .with_no_client_auth();
        require_fips("the AWS SDK's TLS configuration", sdk.fips())?;
    }
    Ok(())
}

/// The IANA name of a group, as the configuration spells it.
pub fn group_name(group: NamedGroup) -> Option<&'static str> {
    GROUP_NAMES
        .iter()
        .find(|(_, g)| *g == group)
        .map(|(name, _)| *name)
}

/// The names `key_exchange_groups` accepts in this build.
pub fn accepted_group_names() -> Vec<&'static str> {
    offered_groups()
        .iter()
        .filter_map(|g| group_name(g.name()))
        .collect()
}

/// A TLS block's `min_version` and `key_exchange_groups`, validated.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TlsPolicy {
    min_version: Option<TlsMinVersion>,
    key_exchange_groups: Option<Vec<NamedGroup>>,
}

impl TlsPolicy {
    /// Validate one block's settings. `block` is the configuration path
    /// (`upstream.tls`, `proxy.listeners[1].tls`) every error names.
    pub fn parse(
        block: &str,
        min_version: Option<TlsMinVersion>,
        key_exchange_groups: Option<&[String]>,
        post_quantum_key_exchange: bool,
    ) -> Result<Self, String> {
        let key_exchange_groups = match key_exchange_groups {
            None => None,
            Some([]) => {
                return Err(format!(
                    "{block}.key_exchange_groups: the list is empty; remove the key to use \
                     the default groups"
                ))
            }
            Some(names) => {
                if !post_quantum_key_exchange {
                    return Err(format!(
                        "{block}.key_exchange_groups cannot be combined with \
                         {block}.post_quantum_key_exchange: false; list the groups to offer \
                         in key_exchange_groups instead"
                    ));
                }
                let mut groups = Vec::with_capacity(names.len());
                for name in names {
                    let group = parse_group(block, name)?;
                    if !groups.contains(&group) {
                        groups.push(group);
                    }
                }
                Some(groups)
            }
        };
        Ok(Self {
            min_version,
            key_exchange_groups,
        })
    }

    /// The policy of an inbound listener's `tls` block.
    pub fn for_listener(block: &str, tls: &TlsConfig) -> Result<Self, String> {
        Self::parse(
            block,
            tls.min_version,
            tls.key_exchange_groups.as_deref(),
            tls.post_quantum_key_exchange,
        )
    }

    /// The policy of `upstream.tls`.
    pub fn for_upstream(tls: &UpstreamTlsConfig) -> Result<Self, String> {
        Self::parse(
            "upstream.tls",
            tls.min_version,
            tls.key_exchange_groups.as_deref(),
            tls.post_quantum_key_exchange,
        )
    }

    /// Whether neither setting is configured, so the TLS library's
    /// defaults apply.
    pub fn is_default(&self) -> bool {
        self.min_version.is_none() && self.key_exchange_groups.is_none()
    }

    /// Whether `key_exchange_groups` is set. While it is, the groups are
    /// exactly the configured ones whatever `post_quantum_key_exchange`
    /// says anywhere else.
    pub fn pins_groups(&self) -> bool {
        self.key_exchange_groups.is_some()
    }

    /// The provider enforcing this policy.
    ///
    /// `post_quantum_key_exchange` is the effective toggle of the block or
    /// of the override applied on top of it; `false` restricts the default
    /// groups to the classical ones. It has no effect while
    /// `key_exchange_groups` is set.
    pub fn provider(&self, post_quantum_key_exchange: bool) -> CryptoProvider {
        let mut provider = base_provider();
        match &self.key_exchange_groups {
            Some(groups) => {
                provider.kx_groups = groups
                    .iter()
                    .filter_map(|want| offered_groups().iter().find(|g| g.name() == *want))
                    .copied()
                    .collect();
            }
            None if !post_quantum_key_exchange => {
                provider.kx_groups.retain(|g| {
                    matches!(
                        g.name(),
                        NamedGroup::X25519
                            | NamedGroup::secp256r1
                            | NamedGroup::secp384r1
                            | NamedGroup::secp521r1
                    )
                });
            }
            None => {}
        }
        if self.min_version == Some(TlsMinVersion::Tls13) {
            // rustls offers and accepts a version only while the provider
            // carries a cipher suite for it.
            provider
                .cipher_suites
                .retain(|s| s.version().version == rustls::ProtocolVersion::TLSv1_3);
        }
        provider
    }

    /// [`Self::provider`], shared.
    pub fn provider_arc(&self, post_quantum_key_exchange: bool) -> Arc<CryptoProvider> {
        Arc::new(self.provider(post_quantum_key_exchange))
    }
}

fn parse_group(block: &str, name: &str) -> Result<NamedGroup, String> {
    let trimmed = name.trim();
    let Some((_, group)) = GROUP_NAMES
        .iter()
        .find(|(known, _)| known.eq_ignore_ascii_case(trimmed))
    else {
        return Err(format!(
            "{block}.key_exchange_groups: unknown key-exchange group {name:?}; this build \
             accepts {}",
            accepted_group_names().join(", ")
        ));
    };
    if !offered_groups().iter().any(|g| g.name() == *group) {
        return Err(format!(
            "{block}.key_exchange_groups: {name:?} is not offered by this build's crypto \
             provider; this build accepts {}",
            accepted_group_names().join(", ")
        ));
    }
    Ok(*group)
}

/// Validate every TLS block of `cfg` and install the process-default
/// crypto provider from `upstream.tls`, before anything opens a TLS
/// connection.
///
/// The default is what every client stack that takes no configuration of
/// ours builds on — Redis, etcd, object-store exports — so this is what
/// brings them under `upstream.tls.min_version` and
/// `upstream.tls.key_exchange_groups`. With neither set it is exactly the
/// library default provider.
pub fn install_process_default(cfg: &aisix_core::Config) -> Result<(), String> {
    let upstream = TlsPolicy::for_upstream(&cfg.upstream.tls)?;
    if let Some(tls) = &cfg.proxy.tls {
        TlsPolicy::for_listener("proxy.tls", tls)?;
    }
    for (i, listener) in cfg.proxy.listeners.iter().enumerate() {
        if let Some(tls) = &listener.tls {
            TlsPolicy::for_listener(&format!("proxy.listeners[{i}].tls"), tls)?;
        }
    }
    if let Some(tls) = &cfg.admin.tls {
        TlsPolicy::for_listener("admin.tls", tls)?;
    }
    // `post_quantum_key_exchange: false` keeps its documented reach (the
    // clients that take a `ClientConfig` of ours), so the default is built
    // with the toggle on.
    if upstream.provider(true).install_default().is_err() && !upstream.is_default() {
        return Err(
            "upstream.tls: a TLS crypto provider was already installed, so the handshake \
             policy cannot reach the clients built on the process default"
                .into(),
        );
    }
    #[cfg(feature = "fips")]
    verify_fips_module()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(groups: &[&str]) -> Result<TlsPolicy, String> {
        let groups: Vec<String> = groups.iter().map(|g| g.to_string()).collect();
        TlsPolicy::parse("upstream.tls", None, Some(&groups), true)
    }

    #[test]
    fn names_match_case_insensitively_and_keep_their_order() {
        let policy = parse(&["SECP384R1", "x25519mlkem768", "SecP256r1"]).unwrap();
        let names: Vec<_> = policy
            .provider(true)
            .kx_groups
            .iter()
            .map(|g| g.name())
            .collect();
        assert_eq!(
            names,
            [
                NamedGroup::secp384r1,
                NamedGroup::X25519MLKEM768,
                NamedGroup::secp256r1
            ]
        );
    }

    #[test]
    fn pinned_groups_ignore_the_classical_toggle() {
        let policy = parse(&["X25519MLKEM768"]).unwrap();
        let names: Vec<_> = policy
            .provider(false)
            .kx_groups
            .iter()
            .map(|g| g.name())
            .collect();
        assert_eq!(names, [NamedGroup::X25519MLKEM768]);
    }

    #[cfg(feature = "fips")]
    #[test]
    fn a_group_outside_the_fips_module_is_not_offered() {
        let err = parse(&["X25519MLKEM768", "x25519"]).unwrap_err();
        assert!(
            err.contains("upstream.tls.key_exchange_groups")
                && err.contains("\"x25519\" is not offered"),
            "{err}"
        );
    }

    #[test]
    fn invalid_lists_name_the_key() {
        let unknown = parse(&["secp256r1", "curve-nonsense"]).unwrap_err();
        assert!(
            unknown.contains("upstream.tls.key_exchange_groups")
                && unknown.contains("unknown key-exchange group"),
            "{unknown}"
        );
        let not_offered = parse(&["ffdhe2048"]).unwrap_err();
        assert!(
            not_offered.contains("upstream.tls.key_exchange_groups")
                && not_offered.contains("not offered"),
            "{not_offered}"
        );
        let empty = parse(&[]).unwrap_err();
        assert!(
            empty.contains("upstream.tls.key_exchange_groups"),
            "{empty}"
        );
        let conflict =
            TlsPolicy::parse("proxy.tls", None, Some(&["x25519".to_string()]), false).unwrap_err();
        assert!(
            conflict.contains("proxy.tls.key_exchange_groups")
                && conflict.contains("post_quantum_key_exchange"),
            "{conflict}"
        );
    }

    #[test]
    fn tls13_minimum_leaves_only_tls13_suites() {
        let policy =
            TlsPolicy::parse("upstream.tls", Some(TlsMinVersion::Tls13), None, true).unwrap();
        let provider = policy.provider(true);
        assert!(!provider.cipher_suites.is_empty());
        assert!(provider
            .cipher_suites
            .iter()
            .all(|s| s.version().version == rustls::ProtocolVersion::TLSv1_3));
        // The groups stay the library default.
        assert_eq!(provider.kx_groups.len(), base_provider().kx_groups.len());
    }

    #[test]
    fn the_default_policy_is_the_library_default_provider() {
        let policy = TlsPolicy::default();
        let built = policy.provider(true);
        let base = base_provider();
        assert_eq!(built.cipher_suites.len(), base.cipher_suites.len());
        let names = |p: &CryptoProvider| p.kx_groups.iter().map(|g| g.name()).collect::<Vec<_>>();
        assert_eq!(names(&built), names(&base));
    }
}
