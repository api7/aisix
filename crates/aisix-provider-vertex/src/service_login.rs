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

    /// How long [`Self::mint`] may take where that is not the caller's to
    /// say: a credential file can name a command with a limit of its own.
    /// Anything else in a file keeps the ordinary bound of a mint.
    pub async fn own_time_limit(&self) -> Option<std::time::Duration> {
        if self.key.is_some() {
            return None;
        }
        self.minter.file_time_limit().await
    }

    /// A new access token and the seconds it lasts.
    pub async fn mint(&self) -> Result<(String, u64), BridgeError> {
        match &self.key {
            Some(key) => self.minter.mint(key).await,
            None => self.minter.mint_default_chain().await,
        }
    }
}
