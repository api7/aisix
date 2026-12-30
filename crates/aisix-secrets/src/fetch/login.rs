//! The gateway's own login at a store.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Mutex;
use std::time::Duration;

use aisix_core::models::SecretErrorClass;
use aisix_gateway::BridgeError;
use async_trait::async_trait;
use tokio::time::Instant;
use tracing::instrument::WithSubscriber;
use tracing::subscriber::NoSubscriber;

use super::{backoff, SecretError, SecretFetcher, SecretValue};

/// A plain refusal is answered with a new login, since what a login may do
/// can be fixed when it is issued. One that changes nothing is not repeated
/// for this long, doubling up to [`MAX_RELOGIN_DELAY`]: each costs a lease or
/// a token, and a secret that stays forbidden is asked for again every
/// minute.
const RELOGIN_DELAY: Duration = Duration::from_secs(60);
const MAX_RELOGIN_DELAY: Duration = Duration::from_secs(3600);

/// Bound on a login, or on renewing one. Below the read's own limit, so that
/// a server that hangs is remembered as failing here and not asked by every
/// secret in turn.
pub(super) const LOGIN_TIMEOUT: Duration = Duration::from_secs(8);

/// A store that is read as someone. [`SignedIn`] keeps the login.
#[async_trait]
pub(super) trait Service: Send + Sync {
    /// What a login gives and a read takes.
    type Session: Clone + PartialEq + Send + Sync;

    /// Whether another login could turn out different from the last one.
    fn can_log_in_again(&self) -> bool {
        true
    }

    async fn sign_in(&self) -> Result<Login<Self::Session>, SecretError>;

    /// Read `name`. `AuthFailed` says the session is no good, and
    /// `PermissionDenied` that it may not read this secret.
    async fn read(&self, name: &str, session: &Self::Session) -> Result<SecretValue, SecretError>;
}

pub(super) struct Login<S> {
    pub(super) session: S,
    /// `None` when it does not expire, or nothing says when.
    pub(super) expires_at: Option<Instant>,
    /// When the next read signs in again. A failure to do so leaves this one
    /// in use until it expires.
    pub(super) replace_at: Option<Instant>,
}

impl<S> Login<S> {
    /// One that lasts for `lifetime` and is replaced after two thirds of it.
    pub(super) fn lasting(session: S, lifetime: Duration) -> Self {
        let now = Instant::now();
        Self {
            session,
            expires_at: Some(now + lifetime),
            replace_at: Some(now + lifetime * 2 / 3),
        }
    }

    pub(super) fn is_live(&self) -> bool {
        self.expires_at.is_none_or(|at| Instant::now() < at)
    }

    fn is_due(&self) -> bool {
        self.replace_at.is_some_and(|at| Instant::now() >= at)
    }
}

pub(super) struct State<S> {
    pub(super) login: Option<Login<S>>,
    failures: u32,
    /// Why the last login failed, until it may be tried again.
    failed: Option<SecretError>,
}

/// A [`Service`] with its login, one at a time per store.
pub(super) struct SignedIn<T: Service> {
    pub(super) service: T,
    pub(super) state: tokio::sync::Mutex<State<T::Session>>,
    /// By secret: the logins its refusals have cost since it could last be
    /// read, and when the next one may be.
    relogins: Mutex<HashMap<String, (u32, Instant)>>,
}

impl<T: Service> SignedIn<T> {
    pub(super) fn new(service: T) -> Self {
        Self {
            service,
            state: tokio::sync::Mutex::new(State {
                login: None,
                failures: 0,
                failed: None,
            }),
            relogins: Mutex::default(),
        }
    }

    /// Whether the refusal to read `name` is worth another login by now.
    fn may_log_in_again(&self, name: &str) -> bool {
        let mut relogins = self.relogins.lock().expect("store relogins");
        let now = Instant::now();
        let (made, next) = relogins.entry(name.to_owned()).or_insert((0, now));
        if now < *next {
            return false;
        }
        let delay = RELOGIN_DELAY * 2u32.pow((*made).min(6));
        (*made, *next) = (*made + 1, now + delay.min(MAX_RELOGIN_DELAY));
        true
    }

    /// A session, signing in when there is none, it is `refused`, or it is
    /// due to be replaced.
    async fn session(&self, refused: Option<&T::Session>) -> Result<T::Session, SecretError> {
        let mut state = self.state.lock().await;
        let usable = state
            .login
            .as_ref()
            .filter(|login| login.is_live() && refused != Some(&login.session))
            .map(|login| (login.session.clone(), login.is_due()));
        if let Some((session, false)) = usable {
            return Ok(session);
        }
        let usable = usable.map(|(session, _)| session);
        if let Some(failed) = &state.failed {
            if failed.retry_at.is_some_and(|at| Instant::now() < at) {
                return usable.ok_or_else(|| failed.clone());
            }
        }
        match bounded(self.service.sign_in()).await {
            Ok(login) => {
                let session = login.session.clone();
                *state = State {
                    login: Some(login),
                    failures: 0,
                    failed: None,
                };
                Ok(session)
            }
            Err(mut failed) => {
                state.failures = state.failures.saturating_add(1);
                failed.retry_at = Some(Instant::now() + backoff(state.failures));
                state.failed = Some(failed.clone());
                usable.ok_or(failed)
            }
        }
    }
}

/// `login`, failed when it takes too long. The code it shares with
/// the providers logs every attempt; here only a change of state is logged.
async fn bounded<L>(login: impl Future<Output = Result<L, SecretError>>) -> Result<L, SecretError> {
    tokio::time::timeout(
        LOGIN_TIMEOUT,
        login.with_subscriber(NoSubscriber::default()),
    )
    .await
    .unwrap_or_else(|_| {
        Err(SecretError::new(
            SecretErrorClass::Timeout,
            "the login did not finish in time",
        ))
    })
}

#[async_trait]
impl<T: Service> SecretFetcher for SignedIn<T> {
    async fn fetch(&self, name: &str) -> Result<SecretValue, SecretError> {
        let class = |read: &Result<SecretValue, SecretError>| read.as_ref().err().map(|e| e.class);
        let session = self.session(None).await?;
        let mut read = self.service.read(name, &session).await;
        let log_in_again = self.service.can_log_in_again()
            && match class(&read) {
                Some(SecretErrorClass::AuthFailed) => true,
                Some(SecretErrorClass::PermissionDenied) => self.may_log_in_again(name),
                _ => false,
            };
        if log_in_again {
            let session = self.session(Some(&session)).await?;
            read = self.service.read(name, &session).await;
        }
        if !matches!(
            class(&read),
            Some(SecretErrorClass::AuthFailed | SecretErrorClass::PermissionDenied)
        ) {
            self.relogins.lock().expect("store relogins").remove(name);
        }
        read
    }
}

/// A login for an access token, given with the seconds it lasts.
pub(super) fn token_login(
    issuer: &str,
    minted: Result<(String, u64), BridgeError>,
) -> Result<Login<String>, SecretError> {
    let (token, seconds) = minted.map_err(|error| token_error(issuer, error))?;
    Ok(Login::lasting(token, Duration::from_secs(seconds)))
}

/// What the login code of the providers reports, whose messages hold known
/// codes and no response text.
pub(super) fn token_error(issuer: &str, error: BridgeError) -> SecretError {
    use SecretErrorClass::{AuthFailed, NotConfigured, Throttled, Timeout, Unreachable};
    let (class, message) = match error {
        BridgeError::TokenExchangeStatus {
            status, diagnostic, ..
        } => {
            let class = match status {
                429 => Throttled,
                400..=499 => AuthFailed,
                500.. => Unreachable,
                _ => NotConfigured,
            };
            // It starts with a provider's name for the exchange.
            let detail = diagnostic
                .split_once(" at ")
                .map_or("", |(_, detail)| detail);
            (class, format!("the {issuer} login failed: {detail}"))
        }
        BridgeError::InvalidUpstreamCredentials(reason) => {
            // Any other reason may quote a private key's parser.
            let reason = ["default_chain: ", "azure aad "]
                .iter()
                .find_map(|prefix| Some(reason.split_once(prefix)?.1))
                .unwrap_or("the credential is malformed");
            (
                NotConfigured,
                format!("the {issuer} login is not usable: {reason}"),
            )
        }
        BridgeError::Timeout { .. } => (
            Timeout,
            format!("the {issuer} login did not finish in time"),
        ),
        BridgeError::Transport(cause) => (
            Unreachable,
            format!("the {issuer} login could not be reached: {cause}"),
        ),
        BridgeError::TokenExchangeDecode(_) => (
            NotConfigured,
            format!("the answer to the {issuer} login is not a token"),
        ),
        _ => (NotConfigured, format!("the {issuer} login is not usable")),
    };
    SecretError::new(class, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Signs in as 1, 2, … for ten minutes each, unless told to fail, and
    /// reads anything.
    #[derive(Default)]
    struct Fake {
        logins: Mutex<u32>,
        failing: Mutex<Option<SecretErrorClass>>,
        hanging: Mutex<bool>,
    }

    #[async_trait]
    impl Service for Fake {
        type Session = u32;

        async fn sign_in(&self) -> Result<Login<u32>, SecretError> {
            let number = {
                let mut logins = self.logins.lock().unwrap();
                *logins += 1;
                *logins
            };
            if *self.hanging.lock().unwrap() {
                std::future::pending::<()>().await;
            }
            match *self.failing.lock().unwrap() {
                Some(class) => Err(SecretError::new(class, "it failed")),
                None => Ok(Login::lasting(number, Duration::from_secs(600))),
            }
        }

        async fn read(&self, _: &str, session: &u32) -> Result<SecretValue, SecretError> {
            Ok(SecretValue::Text(session.to_string()))
        }
    }

    async fn read(store: &SignedIn<Fake>) -> Result<String, &'static str> {
        match store.fetch("a").await {
            Ok(value) => Ok(value.select(None).unwrap()),
            Err(error) => Err(error.class.as_str()),
        }
    }

    fn logins(store: &SignedIn<Fake>) -> u32 {
        *store.service.logins.lock().unwrap()
    }

    #[tokio::test(start_paused = true)]
    async fn a_login_is_replaced_before_it_ends_and_used_until_then() {
        let store = SignedIn::new(Fake::default());
        for _ in 0..3 {
            assert_eq!(read(&store).await.unwrap(), "1");
        }
        tokio::time::advance(Duration::from_secs(401)).await;
        assert_eq!(read(&store).await.unwrap(), "2");

        *store.service.failing.lock().unwrap() = Some(SecretErrorClass::Unreachable);
        tokio::time::advance(Duration::from_secs(401)).await;
        for _ in 0..3 {
            assert_eq!(read(&store).await.unwrap(), "2");
        }
        assert_eq!(logins(&store), 3, "not tried by every read");
        tokio::time::advance(Duration::from_secs(200)).await;
        assert_eq!(read(&store).await, Err("unreachable"));
        *store.service.failing.lock().unwrap() = None;
        tokio::time::advance(Duration::from_secs(2)).await;
        assert_eq!(read(&store).await.unwrap(), "5");
    }

    #[tokio::test(start_paused = true)]
    async fn a_login_that_hangs_is_given_up_and_not_repeated_by_every_secret() {
        let store = SignedIn::new(Fake::default());
        *store.service.hanging.lock().unwrap() = true;
        let since = Instant::now();
        let reads = tokio::join!(read(&store), read(&store), read(&store));
        assert_eq!(reads, (Err("timeout"), Err("timeout"), Err("timeout")));
        assert_eq!(logins(&store), 1);
        assert_eq!(since.elapsed(), LOGIN_TIMEOUT);
    }

    #[test]
    fn a_failed_exchange_is_classified_and_named() {
        let status = |status| BridgeError::TokenExchangeStatus {
            status,
            retry_after: None,
            diagnostic: "vertex token mint at https://t/ returned HTTP".into(),
        };
        for (error, class, message) in [
            (status(400), "auth_failed", "https://t/ returned HTTP"),
            (status(429), "throttled", "https://t/ returned HTTP"),
            (status(503), "unreachable", "https://t/ returned HTTP"),
            (
                BridgeError::InvalidUpstreamCredentials("azure default_chain: no such file".into()),
                "not_configured",
                "not usable: no such file",
            ),
            (
                BridgeError::InvalidUpstreamCredentials("private_key: canary".into()),
                "not_configured",
                "not usable: the credential is malformed",
            ),
            (
                BridgeError::Transport("refused".into()),
                "unreachable",
                "refused",
            ),
            (
                BridgeError::TokenExchangeDecode("canary".into()),
                "not_configured",
                "is not a token",
            ),
        ] {
            let error = token_error("Google", error);
            assert_eq!(error.class.as_str(), class);
            assert!(error.message.ends_with(message), "{error:?}");
            assert!(!error.message.contains("vertex"), "{error:?}");
        }
    }
}
