use aisix_gateway::BridgeError;
use reqwest::Client;

use crate::aad_token_mint::{AadCredentials, TokenMinter};
use crate::entra_default_chain::EnvReader;

/// The gateway's Microsoft Entra login for an Azure service that is not a
/// provider. Tokens are not cached: the caller keeps them.
pub struct EntraLogin {
    minter: TokenMinter,
    /// `None` signs in with the default chain.
    credentials: Option<AadCredentials>,
}

impl EntraLogin {
    /// Sign in with what `env` describes. `authority` is the login host
    /// unless the environment names one.
    pub fn default_chain(
        http: Client,
        scope: &'static str,
        authority: String,
        env: EnvReader,
    ) -> Self {
        let mut minter = TokenMinter::new(http);
        minter.scope = Some(scope);
        minter.env = std::sync::Arc::new(move |name| {
            env(name).or_else(|| (name == "AZURE_AUTHORITY_HOST").then(|| authority.clone()))
        });
        Self {
            minter,
            credentials: None,
        }
    }

    /// Sign in as an application with a client secret.
    pub fn client_secret(
        http: Client,
        scope: &'static str,
        authority: String,
        tenant_id: &str,
        client_id: &str,
        client_secret: &str,
    ) -> Result<Self, BridgeError> {
        let credentials = AadCredentials {
            tenant_id: tenant_id.to_owned(),
            client_id: client_id.to_owned(),
            client_secret: client_secret.to_owned(),
            authority_host: Some(authority),
        };
        credentials.validate()?;
        let mut minter = TokenMinter::new(http);
        minter.scope = Some(scope);
        Ok(Self {
            minter,
            credentials: Some(credentials),
        })
    }

    /// A new access token and the seconds it lasts.
    pub async fn mint(&self) -> Result<(String, u64), BridgeError> {
        match &self.credentials {
            Some(credentials) => self.minter.mint(credentials).await,
            None => self.minter.mint_default_chain().await,
        }
    }
}
