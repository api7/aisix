//! Redis-backed semantic (embedding-similarity) store — the shared
//! counterpart of [`crate::MemorySemanticCache`], for `backend: redis`
//! policies. Requires a Redis server with the vector-search query
//! engine (Redis 8+; earlier versions need the search module). The
//! server bootstrap probes support once ([`RedisSemanticCache::probe`])
//! and only wires this store when the probe passes, so the per-request
//! path never re-checks capability.
//!
//! Layout per `(policy, generation, dims)`:
//! - one vector index `<prefix>:idx:<policy>:<gen>:<dims>` over HASH
//!   documents with prefix `<prefix>:doc:<policy>:<gen>:<dims>:`;
//! - one HASH document per exact wording, keyed by the exact-layer
//!   fingerprint — a refresh of the same wording overwrites in place
//!   (the upsert contract), and every document carries its own TTL, so
//!   growth is TTL-bounded and `max_entries` is intentionally ignored
//!   (see the trait docs).
//!
//! Purge / embedding-model changes rotate the index identity: a new
//! `(generation, dims)` gets a fresh index, and the previous one is
//! dropped (documents included) the next time this instance touches the
//! policy. Replicas that never touch it again leave only expired
//! documents plus an empty index definition behind.
//!
//! The candidate partition (`scope_fp`) is stored as a TAG field. TAG
//! values tokenize on punctuation, so the raw fingerprint string (which
//! contains `:` separators) is hashed to a plain hex token first.

use std::time::{Duration, Instant};

use aisix_core::RedisConnConfig;
use aisix_gateway::ChatResponse;
use aisix_obs::metrics::Metrics;
use aisix_redis::RedisConn;
use async_trait::async_trait;
use aws_lc_rs::digest;
use dashmap::DashMap;

use crate::cache::CacheError;
use crate::semantic::{SemanticCacheStore, SemanticHit};

/// Default key/index namespace. Distinct from the exact cache's
/// `aisix:cache` so `FT` index prefixes never overlap plain keys.
pub const DEFAULT_PREFIX: &str = "aisix:semcache";

/// One ensured index identity for a policy. A mismatch on either field
/// rotates the index (drop old, create new).
struct EnsuredIndex {
    generation: u32,
    dims: usize,
    index: String,
}

pub struct RedisSemanticCache {
    conn: RedisConn,
    prefix: String,
    /// Per-policy memo of the index this instance has ensured, so the
    /// hot path pays one `DashMap` read instead of an `FT.CREATE`
    /// round-trip per request.
    ensured: DashMap<String, EnsuredIndex>,
    /// Prometheus handle for `aisix_redis_failures_total`. A failed
    /// lookup degrades to an ordinary miss, so without this a broken
    /// vector store looks exactly like a cache nobody is hitting.
    metrics: Option<Metrics>,
}

impl std::fmt::Debug for RedisSemanticCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RedisSemanticCache")
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

/// Which kind of answer a failed probe command is.
///
/// An I/O error — a command timeout, a dropped connection, the
/// connection layer's cool-off — says nothing about whether the server
/// has the search module, and nor does a server that is not ready to
/// answer. Everything else is the server replying, which on these commands
/// means it cannot serve a vector index.
fn classify_probe_error(e: &redis::RedisError) -> ProbeOutcome {
    let not_ready = matches!(
        e.code(),
        Some("LOADING" | "MASTERDOWN" | "CLUSTERDOWN" | "TRYAGAIN" | "OOM" | "READONLY")
    );
    if e.is_io_error() || not_ready {
        ProbeOutcome::Inconclusive(CacheError::Backend(format!(
            "vector-search probe did not complete (cache.redis unreachable \
             or too slow; this does not mean the server lacks vector search): {e}"
        )))
    } else {
        ProbeOutcome::Unsupported(CacheError::Backend(format!(
            "vector search unsupported (requires Redis 8+ or the search module, \
             on a database that can hold an index): {e}"
        )))
    }
}

/// Create a vector index over the documents under `doc_prefix`; one that
/// another replica, or an earlier run, already created will do.
async fn create_index(
    conn: &mut aisix_redis::RedisConnHandle,
    index: &str,
    doc_prefix: &str,
    dims: usize,
) -> Result<(), redis::RedisError> {
    let created = redis::cmd("FT.CREATE")
        .arg(index)
        .arg("ON")
        .arg("HASH")
        .arg("PREFIX")
        .arg(1)
        .arg(doc_prefix)
        .arg("SCHEMA")
        .arg("scope_fp")
        .arg("TAG")
        .arg("embedding")
        .arg("VECTOR")
        .arg("HNSW")
        .arg(6)
        .arg("TYPE")
        .arg("FLOAT32")
        .arg("DIM")
        .arg(dims)
        .arg("DISTANCE_METRIC")
        .arg("COSINE")
        .query_async::<()>(conn)
        .await;
    match created {
        Err(e)
            if e.to_string()
                .to_ascii_lowercase()
                .contains("already exists") =>
        {
            Ok(())
        }
        created => created,
    }
}

/// What a vector-search probe learned.
///
/// Three states rather than two because the caller turns this into a
/// permanent decision, and "the server said no" and "the server did not
/// answer" must not become the same decision.
#[derive(Debug)]
pub enum ProbeOutcome {
    /// The server answered and speaks the vector-search family.
    Supported,
    /// The server answered and does not — or this connection is
    /// configured in a way the parser cannot read. Permanent.
    Unsupported(CacheError),
    /// The probe never reached an answer. Says nothing about the server,
    /// so a caller that records verdicts should ask again.
    Inconclusive(CacheError),
}

impl RedisSemanticCache {
    /// Connect on a policy of this store's own.
    ///
    /// Only for a standalone vector store. In the gateway this is the
    /// second connection of the cache subsystem and must share the exact
    /// cache's policy — use [`RedisSemanticCache::connect_with`].
    pub async fn connect(cfg: &RedisConnConfig) -> Result<Self, CacheError> {
        Self::connect_with(cfg, &aisix_redis::FailurePolicy::new(cfg)).await
    }

    /// Connect sharing `policy` with the exact cache.
    ///
    /// Same `cache.redis` config the exact cache uses, and still its OWN
    /// connection so the two do not serialize on one pipeline — only the
    /// failure policy is shared, so a request that already paid the
    /// command budget on the exact half short-circuits here instead of
    /// paying it again.
    pub async fn connect_with(
        cfg: &RedisConnConfig,
        policy: &aisix_redis::FailurePolicy,
    ) -> Result<Self, CacheError> {
        // `connect_bounded`, not `connect_with`: the gateway awaits this
        // before it binds a listener, and the driver's own retry schedule
        // for the initial connect runs for minutes against an unreachable
        // Redis — see `aisix_redis::connect_bounded`.
        let conn = aisix_redis::connect_bounded(cfg, policy)
            .await
            .map_err(|e| CacheError::Backend(format!("redis connect: {e}")))?;
        Ok(Self::from_conn(conn))
    }

    /// Build the store around a connection the caller already has — the
    /// bootstrap's, which it opened to ask whether this server does
    /// vector search at all before publishing the store anywhere.
    pub fn from_conn(conn: RedisConn) -> Self {
        Self {
            conn,
            prefix: DEFAULT_PREFIX.into(),
            ensured: DashMap::new(),
            metrics: None,
        }
    }

    /// Count Redis operation failures on `metrics` (#1060).
    pub fn with_metrics(mut self, metrics: Metrics) -> Self {
        self.metrics = Some(metrics);
        self
    }

    fn note_failure(&self, op: &str) {
        if let Some(m) = &self.metrics {
            m.record_redis_failure(op);
        }
    }

    /// Namespace by environment id, mirroring the exact cache's
    /// isolation on a shared user-provided Redis.
    pub fn with_env_namespace(mut self, env_id: &str) -> Self {
        if !env_id.is_empty() {
            self.prefix = format!("{}:{}", self.prefix, env_id);
        }
        self
    }

    /// One-shot capability probe: succeeds iff the server speaks the
    /// vector-search command family AND the connection talks RESP2.
    /// A plain Redis 6/7 — or a `?protocol=resp3` connection, whose
    /// `FT.SEARCH` replies use a nested map shape this parser does not
    /// speak — degrades semantic matching visibly, never silently at
    /// request time.
    ///
    /// Flattens [`Self::probe_outcome`]. Use that one wherever the
    /// answer is going to be recorded as permanent.
    pub async fn probe(&self) -> Result<(), CacheError> {
        match self.probe_outcome().await {
            ProbeOutcome::Supported => Ok(()),
            ProbeOutcome::Unsupported(e) | ProbeOutcome::Inconclusive(e) => Err(e),
        }
    }

    /// [`Self::probe`] with its two failures told apart.
    ///
    /// The caller records a PERMANENT verdict on this answer — an empty
    /// semantic cell means exact-only for the life of the process — so a
    /// probe that never reached an answer must not stand in for one that
    /// did. `Result<(), CacheError>` cannot express the difference, and
    /// it used to live only in the message text.
    pub async fn probe_outcome(&self) -> ProbeOutcome {
        let mut conn = match self.acquire().await {
            Ok(conn) => conn,
            Err(e) => return ProbeOutcome::Inconclusive(e),
        };
        let proto: redis::Value = redis::cmd("HELLO")
            .query_async(&mut conn)
            .await
            .unwrap_or(redis::Value::Nil);
        if let redis::Value::Map(_) = proto {
            // A map HELLO reply means the connection negotiated RESP3 —
            // a definite answer about how this deployment is configured,
            // not a blip.
            return ProbeOutcome::Unsupported(CacheError::Backend(
                "RESP3 connections are not supported by the semantic cache \
                 (FT.SEARCH reply parsing assumes RESP2); remove \
                 protocol=resp3 from cache.redis"
                    .into(),
            ));
        }
        match redis::cmd("FT._LIST").query_async::<()>(&mut conn).await {
            Ok(()) => {}
            Err(e) => return classify_probe_error(&e),
        }
        // A server can know the commands and still refuse the index: Redis
        // holds indexes on database 0 only.
        let index = format!("{}:probe", self.prefix);
        match create_index(&mut conn, &index, &format!("{index}:"), 1).await {
            Ok(()) => {
                // One left behind is empty, and the next probe takes it over.
                let _ = redis::cmd("FT.DROPINDEX")
                    .arg(&index)
                    .query_async::<()>(&mut conn)
                    .await;
                ProbeOutcome::Supported
            }
            Err(e) => classify_probe_error(&e),
        }
    }

    async fn acquire(&self) -> Result<aisix_redis::RedisConnHandle, CacheError> {
        self.conn.acquire().await.map_err(|e| {
            self.note_failure("semantic_acquire");
            CacheError::Backend(format!("redis acquire: {e}"))
        })
    }

    fn index_name(&self, policy_id: &str, generation: u32, dims: usize) -> String {
        format!("{}:idx:{policy_id}:{generation}:{dims}", self.prefix)
    }

    fn doc_prefix(&self, policy_id: &str, generation: u32, dims: usize) -> String {
        format!("{}:doc:{policy_id}:{generation}:{dims}:", self.prefix)
    }

    /// TAG-safe token for the partition fingerprint: TAG fields
    /// tokenize on punctuation and the raw value contains separators,
    /// so it is hashed to bare hex, as the cache fingerprints are.
    fn scope_tag(scope_fp: &str) -> String {
        crate::key::hex(digest::digest(&digest::SHA256, scope_fp.as_bytes()))
    }

    /// Make sure the index for `(policy, generation, dims)` exists,
    /// rotating (drop + recreate) when the identity moved FORWARD since
    /// this instance last saw the policy. Returns `Ok(None)` for a
    /// STALE caller — one whose generation is lower than the ensured
    /// one (an in-flight request holding a pre-purge policy snapshot):
    /// rotating backwards would recreate the old index empty and then
    /// drop the live one, documents included. Stale lookups miss, stale
    /// stores are dropped, mirroring the in-process store's contract.
    async fn ensure_index(
        &self,
        policy_id: &str,
        generation: u32,
        dims: usize,
    ) -> Result<Option<String>, CacheError> {
        if let Some(e) = self.ensured.get(policy_id) {
            if e.generation == generation && e.dims == dims {
                return Ok(Some(e.index.clone()));
            }
            if generation < e.generation {
                return Ok(None);
            }
        }
        let index = self.index_name(policy_id, generation, dims);
        let doc_prefix = self.doc_prefix(policy_id, generation, dims);
        let mut conn = self.acquire().await?;
        if let Err(e) = create_index(&mut conn, &index, &doc_prefix, dims).await {
            self.note_failure("semantic_index");
            return Err(CacheError::Backend(format!("redis FT.CREATE: {e}")));
        }
        // Publish under the entry lock, re-checking monotonicity: a
        // concurrent task may have ensured a NEWER identity while our
        // FT.CREATE was in flight (two generation bumps straddled by
        // slow requests). Whoever is newest wins; the loser's
        // just-created index is dropped, never the winner's — a plain
        // remove+insert here could regress the memo and delete the live
        // index. Decision happens under the lock, redis IO outside it.
        enum Rotate {
            Publish(Option<String>),
            LostRace,
        }
        let outcome = match self.ensured.entry(policy_id.to_string()) {
            dashmap::mapref::entry::Entry::Occupied(mut e) => {
                if generation < e.get().generation {
                    Rotate::LostRace
                } else {
                    let old = (e.get().index != index).then(|| e.get().index.clone());
                    e.insert(EnsuredIndex {
                        generation,
                        dims,
                        index: index.clone(),
                    });
                    Rotate::Publish(old)
                }
            }
            dashmap::mapref::entry::Entry::Vacant(v) => {
                v.insert(EnsuredIndex {
                    generation,
                    dims,
                    index: index.clone(),
                });
                Rotate::Publish(None)
            }
        };
        match outcome {
            Rotate::LostRace => {
                // Our index (re-created empty above) must not linger
                // beside the newer one that won.
                let _ = redis::cmd("FT.DROPINDEX")
                    .arg(&index)
                    .arg("DD")
                    .query_async::<()>(&mut conn)
                    .await;
                Ok(None)
            }
            Rotate::Publish(old) => {
                // Drop the rotated-away identity, documents included —
                // its entries belong to a purged generation or a
                // different vector space and must never serve again.
                if let Some(old) = old {
                    let _ = redis::cmd("FT.DROPINDEX")
                        .arg(&old)
                        .arg("DD")
                        .query_async::<()>(&mut conn)
                        .await;
                }
                Ok(Some(index))
            }
        }
    }

    /// Forget a memoized index after the server reported it missing:
    /// the server lost state (restart / failover to an empty replica /
    /// external cleanup / a concurrent boot sweep), so the next call
    /// must re-create instead of trusting the memo forever. Matches
    /// every known wording — redis 8 reports `Index not found`, older
    /// search modules `no such index` / `Unknown index name`.
    fn forget_missing_index(&self, policy_id: &str, err: &CacheError) {
        let msg = err.to_string().to_ascii_lowercase();
        if msg.contains("index not found")
            || msg.contains("no such index")
            || msg.contains("unknown index")
        {
            self.ensured.remove(policy_id);
        }
    }

    /// Boot-time GC: drop indexes under this instance's prefix whose
    /// document count is zero. Index DEFINITIONS never expire on their
    /// own, so deleted policies and rotated-away generations would
    /// otherwise accumulate empty definitions forever. Dropping a
    /// still-live empty index is safe: the next request that touches
    /// its policy re-creates it (the missing-index guard above clears
    /// any stale memo). Best-effort — errors are returned for the
    /// caller to log, never fatal.
    pub async fn sweep_empty_indexes(&self) -> Result<usize, CacheError> {
        let mut conn = self.acquire().await?;
        let names: Vec<String> = redis::cmd("FT._LIST")
            .query_async(&mut conn)
            .await
            .map_err(|e| CacheError::Backend(format!("redis FT._LIST: {e}")))?;
        let ours = format!("{}:idx:", self.prefix);
        let mut dropped = 0usize;
        for name in names.iter().filter(|n| n.starts_with(&ours)) {
            let info: redis::Value =
                match redis::cmd("FT.INFO").arg(name).query_async(&mut conn).await {
                    Ok(v) => v,
                    Err(_) => continue, // racing another sweep; skip
                };
            let redis::Value::Array(items) = info else {
                continue;
            };
            let mut it = items.iter();
            let mut num_docs: Option<i64> = None;
            while let (Some(k), Some(v)) = (it.next(), it.next()) {
                if value_name_eq(k, "num_docs") {
                    num_docs = match v {
                        redis::Value::Int(n) => Some(*n),
                        other => value_str(other).and_then(|s| s.parse().ok()),
                    };
                    break;
                }
            }
            if num_docs == Some(0)
                && redis::cmd("FT.DROPINDEX")
                    .arg(name)
                    .query_async::<()>(&mut conn)
                    .await
                    .is_ok()
            {
                dropped += 1;
            }
        }
        Ok(dropped)
    }
}

fn vector_blob(embedding: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(embedding.len() * 4);
    for f in embedding {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

/// Pull a named field out of an `FT.SEARCH` document field list
/// (`[name, value, name, value, …]`).
fn field<'a>(fields: &'a [redis::Value], name: &str) -> Option<&'a redis::Value> {
    let mut it = fields.iter();
    while let (Some(k), Some(v)) = (it.next(), it.next()) {
        if value_name_eq(k, name) {
            return Some(v);
        }
    }
    None
}

/// Field names in `FT.*` replies arrive as either simple or bulk
/// strings depending on the server version — match both.
fn value_name_eq(v: &redis::Value, name: &str) -> bool {
    match v {
        redis::Value::BulkString(b) => b == name.as_bytes(),
        redis::Value::SimpleString(s) => s == name,
        _ => false,
    }
}

fn value_str(v: &redis::Value) -> Option<String> {
    match v {
        redis::Value::BulkString(b) => String::from_utf8(b.clone()).ok(),
        redis::Value::SimpleString(s) => Some(s.clone()),
        _ => None,
    }
}

#[async_trait]
impl SemanticCacheStore for RedisSemanticCache {
    async fn lookup(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        embedding: &[f32],
        threshold: f32,
    ) -> Result<Option<SemanticHit>, CacheError> {
        let Some(index) = self
            .ensure_index(policy_id, generation, embedding.len())
            .await?
        else {
            // Stale generation: miss, never rotate backwards.
            return Ok(None);
        };
        let mut conn = self.acquire().await?;
        let query = format!(
            "(@scope_fp:{{{}}})=>[KNN 1 @embedding $vec AS dist]",
            Self::scope_tag(scope_fp)
        );
        let reply = redis::cmd("FT.SEARCH")
            .arg(&index)
            .arg(&query)
            .arg("PARAMS")
            .arg(2)
            .arg("vec")
            .arg(vector_blob(embedding))
            .arg("SORTBY")
            .arg("dist")
            .arg("RETURN")
            .arg(2)
            .arg("response")
            .arg("dist")
            .arg("LIMIT")
            .arg(0)
            .arg(1)
            .arg("DIALECT")
            .arg(2)
            .query_async::<redis::Value>(&mut conn)
            .await;
        let reply = match reply {
            Ok(v) => v,
            Err(e) => {
                self.note_failure("semantic_lookup");
                let err = CacheError::Backend(format!("redis FT.SEARCH: {e}"));
                self.forget_missing_index(policy_id, &err);
                return Err(err);
            }
        };
        // Reply shape: [total, key, [field, value, …], …].
        let redis::Value::Array(items) = reply else {
            return Err(CacheError::Backend(
                "redis FT.SEARCH: non-array reply".into(),
            ));
        };
        let (Some(doc_key), Some(redis::Value::Array(fields))) = (items.get(1), items.get(2))
        else {
            return Ok(None); // total == 0
        };
        let dist: f32 = field(fields, "dist")
            .and_then(value_str)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| CacheError::Backend("redis FT.SEARCH: missing dist".into()))?;
        let similarity = 1.0 - dist;
        if !(similarity + crate::semantic::ROUNDING >= threshold && similarity > 0.0) {
            return Ok(None);
        }
        let response: ChatResponse = field(fields, "response")
            .and_then(value_str)
            .and_then(|s| serde_json::from_str(&s).ok())
            .ok_or_else(|| CacheError::Backend("redis FT.SEARCH: bad response field".into()))?;
        // Remaining lifetime for the exact-layer backfill cap.
        let doc_key = value_str(doc_key)
            .ok_or_else(|| CacheError::Backend("redis FT.SEARCH: bad document key".into()))?;
        let pttl_ms: i64 = match redis::cmd("PTTL")
            .arg(&doc_key)
            .query_async(&mut conn)
            .await
        {
            Ok(v) => v,
            Err(e) => {
                self.note_failure("semantic_lookup");
                return Err(CacheError::Backend(format!("redis PTTL: {e}")));
            }
        };
        let expires_at = Instant::now() + Duration::from_millis(pttl_ms.max(0) as u64);
        Ok(Some(SemanticHit {
            response,
            similarity,
            expires_at,
        }))
    }

    async fn store(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        exact_key: &str,
        embedding: Vec<f32>,
        response: ChatResponse,
        ttl: Duration,
        _max_entries: u32,
    ) -> Result<(), CacheError> {
        let dims = embedding.len();
        if self
            .ensure_index(policy_id, generation, dims)
            .await?
            .is_none()
        {
            // Stale generation: drop the write, mirroring the
            // in-process store.
            return Ok(());
        }
        let doc_key = format!(
            "{}{exact_key}",
            self.doc_prefix(policy_id, generation, dims)
        );
        let json = serde_json::to_string(&response)
            .map_err(|e| CacheError::Backend(format!("redis encode: {e}")))?;
        let mut conn = self.acquire().await?;
        // One transaction: a document without its TTL would never expire.
        let mut pipe = redis::pipe();
        pipe.atomic();
        pipe.cmd("HSET")
            .arg(&doc_key)
            .arg("scope_fp")
            .arg(Self::scope_tag(scope_fp))
            .arg("response")
            .arg(json)
            .arg("embedding")
            .arg(vector_blob(&embedding))
            .ignore()
            .cmd("PEXPIRE")
            .arg(&doc_key)
            .arg(ttl.as_millis().max(1) as u64)
            .ignore();
        if let Err(e) = pipe.query_async::<()>(&mut conn).await {
            self.note_failure("semantic_store");
            let err = CacheError::Backend(format!("redis HSET: {e}"));
            self.forget_missing_index(policy_id, &err);
            return Err(err);
        }
        Ok(())
    }

    async fn invalidate_exact(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        exact_key: &str,
    ) -> Result<(), CacheError> {
        const CONDITIONAL_DEL_LUA: &str =
            "if redis.call('HGET', KEYS[1], 'scope_fp') == ARGV[1] then return redis.call('DEL', KEYS[1]) end return 0";

        let memo_index = match self.ensured.get(policy_id) {
            Some(e) if generation < e.generation => return Ok(()),
            Some(e) if e.generation == generation => Some(e.index.clone()),
            _ => None,
        };
        let mut conn = self.acquire().await?;
        let names: Vec<String> = match redis::cmd("FT._LIST").query_async(&mut conn).await {
            Ok(v) => v,
            Err(e) => {
                self.note_failure("semantic_store");
                return Err(CacheError::Backend(format!("redis FT._LIST: {e}")));
            }
        };
        if let Some(ref idx) = memo_index {
            if !names.iter().any(|n| n == idx) {
                // Another replica rotated dimensions or dropped this index.
                self.ensured.remove_if(policy_id, |_, v| &v.index == idx);
            }
        }
        let idx_prefix = format!("{}:idx:{policy_id}:{generation}:", self.prefix);
        let dims_list: Vec<usize> = names
            .into_iter()
            .filter_map(|n| n.strip_prefix(&idx_prefix)?.parse::<usize>().ok())
            .collect();
        if dims_list.is_empty() {
            return Ok(());
        }
        let expected_tag = Self::scope_tag(scope_fp);
        let script = redis::Script::new(CONDITIONAL_DEL_LUA);
        for dims in dims_list {
            let doc_key = format!(
                "{}{exact_key}",
                self.doc_prefix(policy_id, generation, dims)
            );
            if let Err(e) = script
                .key(&doc_key)
                .arg(&expected_tag)
                .invoke_async::<i64>(&mut conn)
                .await
            {
                self.note_failure("semantic_store");
                return Err(CacheError::Backend(format!("redis DEL: {e}")));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod scope_tag_tests {
    #[test]
    fn a_scope_tag_is_a_whole_sha256_digest() {
        assert_eq!(
            super::RedisSemanticCache::scope_tag("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}

#[cfg(test)]
mod probe_classification_tests {
    use super::*;

    // The caller turns this answer into a PERMANENT decision — an empty
    // semantic cell is exact-only for the life of the process — so a
    // probe that never reached the server must not be filed as one that
    // did. Collapse the two and a timeout becomes a capability verdict.
    #[test]
    fn a_probe_that_never_reached_an_answer_is_not_a_no() {
        let blip = redis::RedisError::from((
            redis::ErrorKind::IoError,
            "redis command timed out",
            "no reply within redis.timeout_secs (5s)".to_string(),
        ));
        assert!(
            matches!(classify_probe_error(&blip), ProbeOutcome::Inconclusive(_)),
            "an I/O failure says nothing about the search module"
        );

        for not_ready in [
            redis::ErrorKind::BusyLoadingError,
            redis::ErrorKind::MasterDown,
            redis::ErrorKind::ClusterDown,
            redis::ErrorKind::TryAgain,
            redis::ErrorKind::ReadOnly,
        ] {
            let err = redis::RedisError::from((not_ready, "not ready"));
            assert!(
                matches!(classify_probe_error(&err), ProbeOutcome::Inconclusive(_)),
                "{err}"
            );
        }

        // …while a server that answered has answered.
        let answered = redis::RedisError::from((
            redis::ErrorKind::ResponseError,
            "unknown command",
            "unknown command `FT._LIST`".to_string(),
        ));
        assert!(
            matches!(
                classify_probe_error(&answered),
                ProbeOutcome::Unsupported(_)
            ),
            "a server that replied to FT._LIST with an error does not have it"
        );
    }
}
