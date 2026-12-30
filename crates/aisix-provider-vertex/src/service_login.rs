use aisix_gateway::BridgeError;
use reqwest::Client;

use crate::adc::{credential_error, EnvReader};
use crate::token_mint::{ServiceAccountKey, TokenMinter};

/// The gateway's Google login for a Google Cloud service that is not a
/// provider. Tokens have the `cloud-platform` scope and are not cached: the
/// caller keeps them.
pub struct GoogleLogin {
    minter: TokenMinter,
    /// `None` signs in with Application Default Credentials.
    key: Option<ServiceAccountKey>,
}

impl GoogleLogin {
    /// Sign in with what `env` describes.
    pub fn default_chain(http: Client, env: EnvReader) -> Self {
        let mut minter = TokenMinter::new(http);
        minter.env = env;
        Self { minter, key: None }
    }

    /// Sign in with the content of a service account key file.
    pub fn service_account(http: Client, json: &str) -> Result<Self, BridgeError> {
        // Never quote serde's message: it can carry the private key.
        let key: ServiceAccountKey = serde_json::from_str(json)
            .map_err(|_e| credential_error("not a service account key file"))?;
        key.validate()?;
        Ok(Self {
            minter: TokenMinter::new(http),
            key: Some(key),
        })
    }

    /// A new access token and the seconds it lasts.
    pub async fn mint(&self) -> Result<(String, u64), BridgeError> {
        match &self.key {
            Some(key) => self.minter.mint(key).await,
            None => self.minter.mint_default_chain().await,
        }
    }
}
