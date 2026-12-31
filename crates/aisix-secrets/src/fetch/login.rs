//! The gateway's own login at a store.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use aisix_core::models::SecretErrorClass;
use aisix_gateway::bridge::NOT_A_TOKEN;
use aisix_gateway::BridgeError;
use async_trait::async_trait;
use tokio::sync::OwnedMutexGuard;
use tokio::time::Instant;
use tracing::instrument::WithSubscriber;
use tracing::level_filters::LevelFilter;
use tracing::Dispatch;
use tracing_subscriber::layer::SubscriberExt;

use super::{backoff, caught, SecretError, SecretFetcher, SecretValue};

/// A plain refusal is answered with a new login, since what a login may do
/// can be fixed when it is issued. One that changes nothing is not repeated
/// for this long, doubling up to [`MAX_RELOGIN_DELAY`]: each costs a lease or
/// a token, and a secret that stays forbidden is asked for again every
/// minute.
const RELOGIN_DELAY: Duration = Duration::from_secs(60);
const MAX_RELOGIN_DELAY: Duration = Duration::from_secs(3600);

/// Bound on a login, or on renewing one, unless the service has its own.
pub(super) const LOGIN_TIMEOUT: Duration = Duration::from_secs(8);

/// The longest a login is taken to last. A service may name any number of
/// seconds, and an [`Instant`] cannot be moved by all of them.
pub(super) const MAX_LIFETIME: Duration = Duration::from_secs(10 * 365 * 24 * 3600);

/// How often a store whose login is not repeated for longer than this is
/// looked at all the same, which costs no request: a login of another store may
/// have been accepted.
const LOOK_AGAIN: Duration = Duration::from_secs(60);

/// How long something lasts that a service says lasts `seconds`.
pub(super) fn lifetime(seconds: u64) -> Duration {
    Duration::from_secs(seconds).min(MAX_LIFETIME)
}

/// A store that is read as someone. [`SignedIn`] keeps the login.
#[async_trait]
pub(super) trait Service: Send + Sync + 'static {
    /// What a login gives and a read takes.
    type Session: Clone + PartialEq + Send + Sync + 'static;

    /// Whether another login could turn out different from the last one.
    fn can_log_in_again(&self) -> bool {
        true
    }

    async fn login_timeout(&self) -> Duration {
        LOGIN_TIMEOUT
    }

    /// Whether a login with the same credential was accepted since `failed`,
    /// which makes another one worthwhile at once.
    fn accepted_since(&self, _failed: Instant) -> bool {
        false
    }

    /// A failure is followed by another attempt after a [`backoff`], or at
    /// its `retry_at`.
    async fn sign_in(&self) -> Result<Login<Self::Session>, SecretError>;

    /// Read `name`. `AuthFailed` says the session is no good, and
    /// `PermissionDenied` that it may not read this secret.
    async fn read(&self, name: &str, session: &Self::Session) -> Result<SecretValue, SecretError>;
}

pub(super) struct Login<S> {
    pub(super) session: S,
    /// `None` when it does not expire, or nothing says when.
    pub(super) expires_at: Option<Instant>,
    /// When the next read starts another login. This one stays in use until
    /// that succeeds, or it expires.
    pub(super) replace_at: Option<Instant>,
}

impl<S> Login<S> {
    /// One that lasts for `lifetime` and is replaced after two thirds of it.
    pub(super) fn lasting(session: S, lifetime: Duration) -> Self {
        let now = Instant::now();
        let lifetime = lifetime.min(MAX_LIFETIME);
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
    /// When and why the last login failed, until it may be tried again.
    failed: Option<(Instant, SecretError)>,
}

/// A [`Service`] with its login, one at a time per store.
pub(super) struct SignedIn<T: Service> {
    pub(super) service: Arc<T>,
    pub(super) state: Arc<Mutex<State<T::Session>>>,
    /// Held while a login is made or renewed.
    pub(super) turn: Arc<tokio::sync::Mutex<()>>,
    /// By secret: the logins its refusals have cost since it could last be
    /// read, and when the next one may be.
    relogins: Mutex<HashMap<String, (u32, Instant)>>,
}

impl<T: Service> SignedIn<T> {
    pub(super) fn new(service: T) -> Self {
        Self {
            service: Arc::new(service),
            state: Arc::new(Mutex::new(State {
                login: None,
                failures: 0,
                failed: None,
            })),
            turn: Arc::default(),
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

    /// A session other than `refused`, signing in when there is none.
    async fn session(&self, refused: Option<&T::Session>) -> Result<T::Session, SecretError> {
        if let Some(held) = self.held(refused) {
            return held;
        }
        let turn = Arc::clone(&self.turn).lock_owned().await;
        if let Some(held) = self.held(refused) {
            return held;
        }
        self.log_in(turn)
            .await
            .unwrap_or_else(|_| Err(SecretError::broke_off()))
    }

    async fn session_or_look_again(
        &self,
        refused: Option<&T::Session>,
    ) -> Result<T::Session, SecretError> {
        self.session(refused).await.map_err(|mut failed| {
            let soon = Instant::now() + LOOK_AGAIN;
            failed.retry_at = failed.retry_at.map(|at| at.min(soon));
            failed
        })
    }

    /// What there is without waiting: a session, whose replacement is started
    /// when it is due, or why there can be none yet.
    fn held(&self, refused: Option<&T::Session>) -> Option<Result<T::Session, SecretError>> {
        let state = self.state.lock().expect("store login");
        let resting = (state.failed.as_ref())
            .filter(|(_, failed)| failed.retry_at.is_some_and(|at| Instant::now() < at))
            .filter(|(at, _)| !self.service.accepted_since(*at));
        let live = (state.login.as_ref())
            .filter(|login| login.is_live() && refused != Some(&login.session));
        let Some(login) = live else {
            return resting.map(|(_, failed)| Err(failed.clone()));
        };
        if login.is_due() && resting.is_none() {
            if let Ok(turn) = Arc::clone(&self.turn).try_lock_owned() {
                drop(self.log_in(turn));
            }
        }
        Some(Ok(login.session.clone()))
    }

    /// Sign in, in a task of its own: a read that is out of time must not
    /// take the login with it, which costs a lease and may be good.
    fn log_in(
        &self,
        turn: OwnedMutexGuard<()>,
    ) -> tokio::task::JoinHandle<Result<T::Session, SecretError>> {
        let service = Arc::clone(&self.service);
        let state = Arc::clone(&self.state);
        tokio::spawn(async move {
            let login =
                caught(async { bounded(service.login_timeout().await, service.sign_in()).await })
                    .await;
            let mut state = state.lock().expect("store login");
            let session = match login {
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
                    failed
                        .retry_at
                        .get_or_insert_with(|| Instant::now() + backoff(state.failures));
                    state.failed = Some((Instant::now(), failed.clone()));
                    Err(failed)
                }
            };
            drop(state);
            drop(turn);
            session
        })
    }
}

/// Drops what is logged under it. One for the whole process, and with a level
/// of its own: tracing caches per log call whether it is enabled, from the
/// subscribers there are. `Dispatch::none()` is not among them, so a call made
/// under it first stays disabled everywhere, and `NoSubscriber` has every
/// level enabled.
static QUIET: LazyLock<Dispatch> =
    LazyLock::new(|| Dispatch::new(tracing_subscriber::registry().with(LevelFilter::OFF)));

/// `login`, failed when it takes too long. The code it shares with the
/// providers logs every attempt; here only a change of state is logged.
pub(super) async fn bounded<L>(
    limit: Duration,
    login: impl Future<Output = Result<L, SecretError>>,
) -> Result<L, SecretError> {
    let login = login.with_subscriber(QUIET.clone());
    tokio::time::timeout(limit, login)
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
        let session = self.session_or_look_again(None).await?;
        let mut read = self.service.read(name, &session).await;
        let log_in_again = self.service.can_log_in_again()
            && match class(&read) {
                Some(SecretErrorClass::AuthFailed) => true,
                Some(SecretErrorClass::PermissionDenied) => self.may_log_in_again(name),
                _ => false,
            };
        if log_in_again {
            let session = self.session_or_look_again(Some(&session)).await?;
            read = self.service.read(name, &session).await;
        }
        // Any other failure does not tell whether it may be read by now.
        if matches!(class(&read), None | Some(SecretErrorClass::NotFound)) {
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
        BridgeError::TokenExchangeDecode(detail) if !detail.ends_with(NOT_A_TOKEN) => (
            Unreachable,
            format!("the answer to the {issuer} login broke off"),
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
        refusing: Mutex<Option<SecretErrorClass>>,
        hanging: Mutex<Option<Duration>>,
        panicking: Mutex<bool>,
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
            let hanging = *self.hanging.lock().unwrap();
            if let Some(hanging) = hanging {
                tokio::time::sleep(hanging).await;
            }
            let panicking = *self.panicking.lock().unwrap();
            assert!(!panicking, "a login that panics, on purpose");
            match *self.failing.lock().unwrap() {
                Some(class) => Err(SecretError::new(class, "it failed")),
                None => Ok(Login::lasting(number, Duration::from_secs(600))),
            }
        }

        async fn read(&self, _: &str, session: &u32) -> Result<SecretValue, SecretError> {
            match *self.refusing.lock().unwrap() {
                Some(class) => Err(SecretError::new(class, "it failed")),
                None => Ok(SecretValue::Text(session.to_string())),
            }
        }
    }

    async fn read(store: &SignedIn<Fake>) -> Result<String, &'static str> {
        match store.fetch("a").await {
            Ok(value) => Ok(value.select(None).unwrap()),
            Err(error) => Err(error.class.as_str()),
        }
    }

    async fn soon() {
        tokio::time::sleep(Duration::from_millis(1)).await;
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
        // No read waits for the replacement.
        assert_eq!(read(&store).await.unwrap(), "1");
        soon().await;
        assert_eq!(read(&store).await.unwrap(), "2");

        *store.service.failing.lock().unwrap() = Some(SecretErrorClass::Unreachable);
        tokio::time::advance(Duration::from_secs(401)).await;
        for _ in 0..3 {
            assert_eq!(read(&store).await.unwrap(), "2");
            soon().await;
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
        *store.service.hanging.lock().unwrap() = Some(Duration::MAX);
        let since = Instant::now();
        let reads = tokio::join!(read(&store), read(&store), read(&store));
        assert_eq!(reads, (Err("timeout"), Err("timeout"), Err("timeout")));
        assert_eq!(logins(&store), 1);
        assert_eq!(since.elapsed(), LOGIN_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn a_login_that_panics_is_a_failed_one() {
        let store = SignedIn::new(Fake::default());
        let panicking = |on| *store.service.panicking.lock().unwrap() = on;
        panicking(true);
        for _ in 0..3 {
            assert_eq!(read(&store).await, Err("unreachable"));
        }
        assert_eq!(logins(&store), 1, "not tried by every read");
        panicking(false);
        tokio::time::advance(Duration::from_secs(2)).await;
        assert_eq!(read(&store).await.unwrap(), "2");

        // The same for one made in the background, while its predecessor is
        // in use.
        panicking(true);
        tokio::time::advance(Duration::from_secs(401)).await;
        for _ in 0..3 {
            assert_eq!(read(&store).await.unwrap(), "2");
            soon().await;
        }
        assert_eq!(logins(&store), 3, "not tried by every read");
    }

    #[test]
    fn a_login_may_last_any_number_of_seconds() {
        for seconds in [u64::MAX, u64::MAX / 2, i64::MAX as u64] {
            let (token, minted) = ("t".to_owned(), "Google");
            let login = token_login(minted, Ok((token, seconds))).unwrap();
            assert!(login.is_live() && !login.is_due(), "{seconds}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_login_outlives_the_read_that_started_it() {
        let store = SignedIn::new(Fake::default());
        *store.service.hanging.lock().unwrap() = Some(Duration::from_secs(5));
        let read_for = |seconds| tokio::time::timeout(Duration::from_secs(seconds), read(&store));
        assert!(read_for(2).await.is_err());
        assert_eq!(read_for(4).await, Ok(Ok("1".into())));
        assert_eq!(logins(&store), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn only_a_read_that_is_allowed_forgets_the_refusals() {
        let store = SignedIn::new(Fake::default());
        let refuse = |class| *store.service.refusing.lock().unwrap() = class;
        refuse(Some(SecretErrorClass::PermissionDenied));
        assert_eq!(read(&store).await, Err("permission_denied"));
        assert_eq!(logins(&store), 2);
        for class in [
            SecretErrorClass::Unreachable,
            SecretErrorClass::Timeout,
            SecretErrorClass::Throttled,
        ] {
            refuse(Some(class));
            assert_eq!(read(&store).await, Err(class.as_str()));
        }
        refuse(Some(SecretErrorClass::PermissionDenied));
        assert_eq!(read(&store).await, Err("permission_denied"));
        assert_eq!(logins(&store), 2);
        refuse(None);
        read(&store).await.unwrap();
        refuse(Some(SecretErrorClass::PermissionDenied));
        assert_eq!(read(&store).await, Err("permission_denied"));
        assert_eq!(logins(&store), 3);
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
                BridgeError::TokenExchangeDecode("canary: connection reset".into()),
                "unreachable",
                "broke off",
            ),
            (
                BridgeError::TokenExchangeDecode(format!("canary: {NOT_A_TOKEN}")),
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
