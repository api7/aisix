//! Which authorization server a server's metadata leads to while some of it
//! cannot be read, and what happens to credentials when it leads elsewhere
//! than where they came from.

use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use super::*;
use crate::shared_store::MemoryStore;

const RESOURCE: &str = "/.well-known/oauth-protected-resource/mcp";
const ROOT: &str = "/.well-known/oauth-authorization-server";
const AS1: &str = "/.well-known/oauth-authorization-server/as1";
const AS2: &str = "/.well-known/oauth-authorization-server/as2";

/// One host with two authorization servers on it, answering what a test sets.
#[derive(Clone)]
struct Upstream {
    origin: String,
    documents: Arc<Mutex<HashMap<String, (u16, Value)>>>,
    token_requests: Arc<Mutex<Vec<String>>>,
}

impl Upstream {
    /// Publishes both authorization servers and names the first.
    async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream = Self {
            origin: format!("http://{}", listener.local_addr().unwrap()),
            documents: Arc::default(),
            token_requests: Arc::default(),
        };
        let served = upstream.clone();
        let app = axum::Router::new().fallback(move |request: axum::extract::Request| {
            let served = served.clone();
            async move {
                let path = request.uri().path().to_owned();
                let (status, body) = if path.ends_with("/token") {
                    served.token_requests.lock().unwrap().push(path);
                    (
                        200,
                        json!({"access_token": "new", "refresh_token": "r2", "expires_in": 3600}),
                    )
                } else {
                    let documents = served.documents.lock().unwrap();
                    documents.get(&path).cloned().unwrap_or((404, json!({})))
                };
                (
                    axum::http::StatusCode::from_u16(status).unwrap(),
                    axum::Json(body),
                )
            }
        });
        tokio::spawn(async move { axum::serve(listener, app).await });
        upstream.name(&["as1"]);
        upstream.set(AS1, 200, upstream.metadata("as1"));
        upstream.set(AS2, 200, upstream.metadata("as2"));
        upstream
    }

    fn set(&self, path: &str, status: u16, body: Value) {
        self.documents
            .lock()
            .unwrap()
            .insert(path.to_owned(), (status, body));
    }

    /// The server's metadata names these authorization servers.
    fn name(&self, issuers: &[&str]) {
        let issuers: Vec<_> = issuers.iter().map(|name| self.issuer(name)).collect();
        self.set(RESOURCE, 200, json!({ "authorization_servers": issuers }));
    }

    fn issuer(&self, name: &str) -> String {
        format!("{}/{name}", self.origin)
    }

    fn metadata(&self, name: &str) -> Value {
        let issuer = self.issuer(name);
        json!({
            "issuer": issuer,
            "authorization_endpoint": format!("{issuer}/authorize"),
            "token_endpoint": format!("{issuer}/token"),
        })
    }

    fn server(&self) -> UserOAuthServer {
        let row: McpServer = serde_json::from_value(json!({
            "name": "s",
            "url": format!("{}/mcp", self.origin),
            "auth_type": "oauth2_authorization_code",
            "client_id": "c",
        }))
        .unwrap();
        UserOAuthServer::new("server-id", &row)
    }

    fn token_requests(&self) -> Vec<String> {
        self.token_requests.lock().unwrap().clone()
    }

    async fn discover(
        &self,
        manager: &UserOAuthManager,
    ) -> Result<Option<String>, UserOAuthFailure> {
        let endpoints = manager.discovery.endpoints(&self.server()).await?;
        Ok(endpoints.issuer)
    }
}

fn manager(store: &Arc<MemoryStore>) -> Arc<UserOAuthManager> {
    Arc::new(UserOAuthManager::new(store.clone()))
}

#[tokio::test]
async fn a_server_whose_resource_metadata_always_fails_can_be_its_own_authorization_server() {
    let upstream = Upstream::start().await;
    let store = Arc::new(MemoryStore::default());
    let mut own = upstream.metadata("own");
    own["issuer"] = json!(upstream.origin);
    upstream.set(ROOT, 200, own);
    for status in [408, 429, 503] {
        upstream.set(RESOURCE, status, json!({}));
        sign_in(&upstream, &store).await;
        assert_eq!(
            manager(&store)
                .refresh_rejected(&upstream.server(), &UserSubject::member("u"), "new")
                .await
                .as_deref(),
            Ok("new"),
            "HTTP {status}"
        );
    }
    assert_eq!(upstream.token_requests(), ["/own/token"; 6]);
}

#[tokio::test]
async fn past_unreadable_resource_metadata_only_a_document_of_the_server_itself_counts() {
    let upstream = Upstream::start().await;
    let manager = manager(&Arc::default());
    upstream.set(RESOURCE, 503, json!({}));
    assert_eq!(
        upstream.discover(&manager).await,
        Err(UserOAuthFailure::Unavailable)
    );
    upstream.set(ROOT, 200, upstream.metadata("as2"));
    assert_eq!(
        upstream.discover(&manager).await,
        Err(UserOAuthFailure::Unavailable)
    );
}

#[tokio::test]
async fn a_failing_resource_metadata_neither_ends_a_sign_in_nor_sends_its_tokens_elsewhere() {
    let upstream = Upstream::start().await;
    let store = Arc::new(MemoryStore::default());
    sign_in(&upstream, &store).await;
    let mut own = upstream.metadata("own");
    own["issuer"] = json!(upstream.origin);
    upstream.set(ROOT, 200, own);
    upstream.set(RESOURCE, 503, json!({}));

    let manager = manager(&store);
    let (server, subject) = (upstream.server(), UserSubject::member("u"));
    assert_eq!(
        manager.refresh_rejected(&server, &subject, "new").await,
        Err(UserOAuthFailure::Unavailable)
    );
    assert_eq!(upstream.token_requests(), ["/as1/token"]);

    // What stood in meanwhile is not remembered.
    upstream.name(&["as1"]);
    assert_eq!(
        manager
            .refresh_rejected(&server, &subject, "new")
            .await
            .as_deref(),
        Ok("new")
    );
    assert_eq!(upstream.token_requests(), ["/as1/token", "/as1/token"]);
}

#[tokio::test]
async fn metadata_read_before_serves_while_it_cannot_be_read_again() {
    let upstream = Upstream::start().await;
    let manager = manager(&Arc::default());
    let as1 = Ok(Some(upstream.issuer("as1")));
    let as2 = Ok(Some(upstream.issuer("as2")));
    assert_eq!(upstream.discover(&manager).await, as1);

    // Neither a failure nor what would stand in for the document.
    manager.discovery.age(Duration::from_secs(301));
    upstream.set(AS1, 503, json!({}));
    assert_eq!(upstream.discover(&manager).await, as1);
    manager.discovery.age(Duration::from_secs(11));
    upstream.name(&["as1", "as2"]);
    assert_eq!(upstream.discover(&manager).await, as1);

    // An answer replaces it, at the next try.
    upstream.name(&["as2"]);
    assert_eq!(upstream.discover(&manager).await, as1);
    manager.discovery.age(Duration::from_secs(11));
    assert_eq!(upstream.discover(&manager).await, as2);
}

#[tokio::test]
async fn a_server_without_resource_metadata_is_its_own_authorization_server() {
    let upstream = Upstream::start().await;
    upstream.set(RESOURCE, 404, json!({}));
    upstream.set(ROOT, 200, upstream.metadata("own"));
    assert_eq!(
        upstream.discover(&manager(&Arc::default())).await,
        Ok(Some(upstream.issuer("own")))
    );
}

#[tokio::test]
async fn past_an_unreadable_location_only_a_document_of_that_issuer_counts() {
    let upstream = Upstream::start().await;
    let manager = manager(&Arc::default());
    upstream.set(AS1, 429, json!({}));
    upstream.set(ROOT, 200, upstream.metadata("as2"));
    assert_eq!(
        upstream.discover(&manager).await,
        Err(UserOAuthFailure::Unavailable)
    );
    upstream.set(ROOT, 200, upstream.metadata("as1"));
    assert_eq!(
        upstream.discover(&manager).await,
        Ok(Some(upstream.issuer("as1")))
    );
}

#[tokio::test]
async fn a_later_authorization_server_stands_in_only_while_the_first_cannot_be_read() {
    let upstream = Upstream::start().await;
    let manager = manager(&Arc::default());
    upstream.name(&["as1", "as2"]);
    upstream.set(AS1, 503, json!({}));
    assert_eq!(
        upstream.discover(&manager).await,
        Ok(Some(upstream.issuer("as2")))
    );
    upstream.set(AS1, 200, upstream.metadata("as1"));
    assert_eq!(
        upstream.discover(&manager).await,
        Ok(Some(upstream.issuer("as1")))
    );
}

/// Sign `u` in through a manager of its own, as another gateway would, so the
/// one under test has not looked at the upstream yet.
async fn sign_in(upstream: &Upstream, store: &Arc<MemoryStore>) {
    let manager = manager(store);
    let server = upstream.server();
    let (_, leg) = manager
        .begin_upstream(&server, "https://gw.example/callback", "s", "c", None)
        .await
        .unwrap();
    manager
        .exchange_upstream_code(&server, &UserSubject::member("u"), "code", leg, "v")
        .await
        .unwrap();
}

async fn stored(upstream: &Upstream, store: &MemoryStore) -> StoredRecord {
    let key = token_key(&upstream.server(), &UserSubject::member("u"));
    let value = store.get(NS_TOKEN, &key).await.unwrap().unwrap();
    let (record, version) = decode_versioned(&value).unwrap();
    StoredRecord {
        key,
        record,
        version,
    }
}

struct StoredRecord {
    key: String,
    record: TokenRecord,
    version: i64,
}

impl StoredRecord {
    /// Store `record` as edited.
    async fn write(self, store: &MemoryStore) {
        store
            .put(
                NS_TOKEN,
                &self.key,
                serde_json::to_vec(&self.record).unwrap(),
                TOKEN_TTL,
                &BTreeMap::new(),
                PutCondition::IfVersion(self.version),
            )
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn tokens_are_not_refreshed_at_an_authorization_server_that_did_not_issue_them() {
    let upstream = Upstream::start().await;
    let store = Arc::new(MemoryStore::default());
    let subject = UserSubject::member("u");
    sign_in(&upstream, &store).await;
    assert_eq!(
        stored(&upstream, &store).await.record.issuer,
        Some(upstream.issuer("as1"))
    );
    upstream.name(&["as2"]);

    // Another gateway is on it: it will not change the record, so this one
    // does not wait for that.
    let server = upstream.server();
    let key = token_key(&server, &subject);
    let lease = store
        .put(
            NS_LEASE,
            &key,
            b"1".to_vec(),
            LEASE_TTL,
            &BTreeMap::new(),
            PutCondition::CreateOnly,
        )
        .await
        .unwrap();
    let started = Instant::now();
    assert_eq!(
        manager(&store)
            .refresh_rejected(&server, &subject, "new")
            .await,
        Err(UserOAuthFailure::AuthorizationRequired)
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    store.delete(NS_LEASE, &key, Some(lease)).await.unwrap();

    // A token that still works goes on working, and the record stays.
    let mut current = stored(&upstream, &store).await;
    current.record.expires_at = Some(unix_now() + 30);
    current.write(&store).await;
    assert_eq!(
        manager(&store)
            .access_token(&server, &subject)
            .await
            .as_deref(),
        Ok("new")
    );
    assert_eq!(upstream.token_requests(), ["/as1/token"]);

    // Back where they came from, they are refreshed again.
    upstream.name(&["as1"]);
    assert_eq!(
        manager(&store)
            .refresh_rejected(&server, &subject, "new")
            .await
            .as_deref(),
        Ok("new")
    );
    assert_eq!(upstream.token_requests(), ["/as1/token", "/as1/token"]);
    assert_eq!(
        stored(&upstream, &store).await.record.issuer,
        Some(upstream.issuer("as1"))
    );
}

#[tokio::test]
async fn a_stand_in_authorization_server_neither_gets_tokens_nor_ends_the_sign_in() {
    let upstream = Upstream::start().await;
    let store = Arc::new(MemoryStore::default());
    sign_in(&upstream, &store).await;
    upstream.name(&["as1", "as2"]);
    upstream.set(AS1, 503, json!({}));
    assert_eq!(
        manager(&store)
            .refresh_rejected(&upstream.server(), &UserSubject::member("u"), "new")
            .await,
        Err(UserOAuthFailure::Unavailable)
    );
    assert_eq!(upstream.token_requests(), ["/as1/token"]);
}

#[tokio::test]
async fn tokens_stored_without_an_issuer_are_refreshed_as_before() {
    let upstream = Upstream::start().await;
    let store = Arc::new(MemoryStore::default());
    sign_in(&upstream, &store).await;
    let mut current = stored(&upstream, &store).await;
    current.record.issuer = None;
    current.write(&store).await;
    upstream.name(&["as2"]);
    assert_eq!(
        manager(&store)
            .refresh_rejected(&upstream.server(), &UserSubject::member("u"), "new")
            .await
            .as_deref(),
        Ok("new")
    );
    assert_eq!(upstream.token_requests(), ["/as1/token", "/as2/token"]);
}

#[tokio::test]
async fn a_code_is_not_redeemed_at_an_authorization_server_that_did_not_issue_it() {
    let upstream = Upstream::start().await;
    let store = Arc::new(MemoryStore::default());
    let server = upstream.server();
    let (_, leg) = manager(&store)
        .begin_upstream(&server, "https://gw.example/callback", "s", "c", None)
        .await
        .unwrap();
    upstream.name(&["as2"]);
    let redeemed = manager(&store)
        .exchange_upstream_code(&server, &UserSubject::member("u"), "code", leg, "v")
        .await;
    assert_eq!(redeemed, Err(RedeemError::InvalidGrant));
    assert!(upstream.token_requests().is_empty());
}
