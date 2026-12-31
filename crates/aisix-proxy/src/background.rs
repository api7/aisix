use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use aisix_core::models::BackgroundModelCheck;
use aisix_core::snapshot::SnapshotHandle;
use aisix_core::{AisixSnapshot, Model};
use aisix_gateway::{BridgeError, ChatFormat, ChatMessage, Hub};
use tokio::sync::Semaphore;

use crate::dispatch;
use crate::health::ModelRuntimeStatusTracker;

/// How many background model checks may start at once. A deployment with 100
/// models would otherwise send 100 requests to its providers in the same
/// instant, enough to draw a 429 from a small account.
const MAX_CHECKS_STARTING: usize = 4;

/// How long a check counts as starting. It then makes room for the next one
/// whether or not it was answered, so upstreams that do not answer never hold
/// up the checks of the models that do.
const CHECK_START_WINDOW: Duration = Duration::from_secs(1);

/// How often the schedule looks for models due a check.
const SCHEDULE_TICK: Duration = Duration::from_secs(1);

/// Whether the chat probe can say anything about this model.
fn is_probeable(model: &Model) -> bool {
    !model.is_routing() && !model.is_embedding() && upstream_template_is_probeable(model)
}

/// Whether a direct model's upstream id is a concrete string the prober
/// can send. A wildcard alias row whose `model_name` template is itself a
/// glob (`openai/*` → `"*"`) or absent has no concrete id — probing would
/// send the `*` verbatim, burn real quota every interval, and pin the row
/// permanently Unhealthy. A wildcard alias pinned to a concrete template
/// (`gpt-*` → `gpt-4o`) probes that template safely and keeps its check.
fn upstream_template_is_probeable(model: &aisix_core::Model) -> bool {
    model
        .model_name
        .as_deref()
        .is_some_and(|m| !m.contains('*'))
}

/// Run the background check of every model that has one, each at its own
/// `interval_seconds`, until the future is dropped, which stops the checks
/// still running.
pub async fn run_background_model_checks(
    snapshot: SnapshotHandle<AisixSnapshot>,
    hub: Arc<Hub>,
    tracker: Arc<ModelRuntimeStatusTracker>,
) {
    let mut checks = BackgroundChecks::new(hub, tracker);
    loop {
        checks.start_due(&snapshot.load());
        tokio::time::sleep(SCHEDULE_TICK).await;
    }
}

struct BackgroundChecks {
    hub: Arc<Hub>,
    tracker: Arc<ModelRuntimeStatusTracker>,
    starting: Arc<Semaphore>,
    /// Aborts what is still running when dropped.
    tasks: tokio::task::JoinSet<()>,
    /// Each checked model's latest check, by model id.
    latest: HashMap<String, Check>,
}

struct Check {
    started: Instant,
    task: tokio::task::AbortHandle,
}

impl BackgroundChecks {
    fn new(hub: Arc<Hub>, tracker: Arc<ModelRuntimeStatusTracker>) -> Self {
        Self {
            hub,
            tracker,
            starting: Arc::new(Semaphore::new(MAX_CHECKS_STARTING)),
            tasks: tokio::task::JoinSet::new(),
            latest: HashMap::new(),
        }
    }

    /// Start the check of every model whose interval has passed since its last
    /// one started. A model's checks never overlap.
    fn start_due(&mut self, snapshot: &Arc<AisixSnapshot>) {
        while self.tasks.try_join_next().is_some() {}
        let entries = snapshot.models.entries();
        let mut checked = HashSet::new();
        for entry in &entries {
            let model = &entry.value;
            let Some(cfg) = model
                .background_model_check
                .as_ref()
                .filter(|cfg| cfg.enabled && is_probeable(model))
            else {
                // Nothing checks this model any more, so what an earlier check
                // found no longer applies.
                self.tracker.forget_failed_check(&entry.id);
                continue;
            };
            checked.insert(entry.id.as_str());
            // Without the credential there is nothing to check yet, and the
            // check is due as soon as it is there.
            let provider_key = (model.provider_key_id.as_deref())
                .and_then(|id| snapshot.provider_keys.get_by_id(id));
            if provider_key.is_some_and(|key| key.value.unresolved_secret.is_some()) {
                continue;
            }
            let interval = Duration::from_secs(cfg.interval_seconds);
            if self
                .latest
                .get(&entry.id)
                .is_some_and(|last| !last.task.is_finished() || last.started.elapsed() < interval)
            {
                continue;
            }
            let id = entry.id.clone();
            let model = model.clone();
            let cfg = cfg.clone();
            let snapshot = Arc::clone(snapshot);
            let hub = Arc::clone(&self.hub);
            let tracker = Arc::clone(&self.tracker);
            let starting = Arc::clone(&self.starting);
            let task = self.tasks.spawn(async move {
                let permit = starting.acquire_owned().await;
                let mut check = std::pin::pin!(run_one(
                    snapshot,
                    hub,
                    tracker,
                    &id,
                    &model,
                    &cfg,
                    "background-model-check",
                ));
                if tokio::time::timeout(CHECK_START_WINDOW, &mut check)
                    .await
                    .is_err()
                {
                    drop(permit);
                    check.await;
                }
            });
            self.latest.insert(
                entry.id.clone(),
                Check {
                    started: Instant::now(),
                    task,
                },
            );
        }
        self.latest.retain(|id, last| {
            let keep = checked.contains(id.as_str());
            if !keep {
                last.task.abort();
            }
            keep
        });
    }

    #[cfg(test)]
    async fn finish(&mut self) {
        while self.tasks.join_next().await.is_some() {}
    }
}

async fn run_one(
    snapshot: Arc<AisixSnapshot>,
    hub: Arc<Hub>,
    tracker: Arc<ModelRuntimeStatusTracker>,
    id: &str,
    model: &Model,
    cfg: &BackgroundModelCheck,
    request_id: &str,
) {
    let outcome = check_direct_model(&snapshot, &hub, id, model, cfg, request_id).await;
    match outcome {
        Ok(true) => tracker.record_passed_check(id),
        Ok(false) => tracker.clear_unhealthy(id),
        Err(err) => {
            let status = background_status_code(&err);
            if let Some(ignored) = status.filter(|s| cfg.ignore_statuses.contains(s)) {
                tracker.record_ignored_check(id, ignored, crate::health::IGNORED_TRANSIENT_ERROR);
            } else if tracker.mark_unhealthy(id, status, crate::health::BACKGROUND_CHECK_FAILED) {
                tracing::warn!(
                    model = %model.display_name,
                    status,
                    error = %crate::attempt::attempt_error_message(&err),
                    "background check failed; model marked unhealthy",
                );
            }
        }
    }
}

/// Whether the model was probed: `false` when its key serves no Chat API to
/// probe.
async fn check_direct_model(
    snapshot: &AisixSnapshot,
    hub: &Hub,
    model_id: &str,
    model: &Model,
    cfg: &BackgroundModelCheck,
    request_id: &str,
) -> Result<bool, BridgeError> {
    let _provider =
        dispatch::require_provider(model).map_err(|e| BridgeError::Config(e.to_string()))?;
    let pk_entry = dispatch::resolve_provider_key(snapshot, model).map_err(|e| match e {
        crate::error::ProxyError::Bridge(e) => e,
        e => BridgeError::Config(e.to_string()),
    })?;
    // A Chat probe cannot determine the health of a key serving only other APIs.
    let upstream = dispatch::chat_upstream(&pk_entry.value);
    if upstream == dispatch::ChatUpstream::Unavailable {
        return Ok(false);
    }
    // The Responses API refuses a `max_output_tokens` below 16, which would
    // fail every probe on the default cap.
    let max_tokens = if upstream == dispatch::ChatUpstream::Responses {
        cfg.max_tokens.max(16)
    } else {
        cfg.max_tokens
    };
    let bridge = dispatch::resolve_chat_bridge(hub, &pk_entry.value).ok_or_else(|| {
        BridgeError::Config(format!(
            "no bridge registered for provider_key provider={:?} adapter={:?}",
            pk_entry.value.provider, pk_entry.value.adapter
        ))
    })?;

    let req = ChatFormat {
        model: model.display_name.clone(),
        messages: vec![ChatMessage::user(cfg.prompt.clone())],
        max_tokens: Some(max_tokens),
        ..ChatFormat::new(model.display_name.clone(), vec![])
    };
    let ctx = dispatch::bridge_ctx(
        request_id,
        model_id,
        Arc::new(model.clone()),
        &pk_entry.id,
        Arc::new(pk_entry.value.clone()),
        None,
    )
    .with_deadline(timeout(cfg));

    let answer = bridge.chat(&req, &ctx).await?;
    answer.failure().map_or(Ok(true), Err)
}

fn timeout(cfg: &BackgroundModelCheck) -> Duration {
    Duration::from_secs(cfg.timeout_seconds)
}

fn background_status_code(err: &BridgeError) -> Option<u16> {
    match err {
        BridgeError::Timeout { .. } => Some(408),
        other => other
            .upstream_status_and_retry_after()
            .map(|(status, _)| status),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use aisix_core::resource::ResourceEntry;
    use aisix_provider_openai::OpenAiBridge;
    use reqwest::Client;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn check_once(
        snapshot: Arc<AisixSnapshot>,
        hub: Arc<Hub>,
        tracker: Arc<ModelRuntimeStatusTracker>,
    ) {
        let mut checks = BackgroundChecks::new(hub, tracker);
        checks.start_due(&snapshot);
        checks.finish().await;
    }

    #[test]
    fn upstream_template_probeability() {
        let model = |model_name: Option<&str>| -> aisix_core::Model {
            let mut v = serde_json::json!({
                "display_name": "d",
                "provider": "openai",
                "provider_key_id": "pk",
            });
            if let Some(m) = model_name {
                v["model_name"] = serde_json::json!(m);
            }
            serde_json::from_value(v).unwrap()
        };
        // Concrete template probes safely — including a wildcard ALIAS
        // pinned to a concrete upstream (`gpt-*` → `gpt-4o`).
        assert!(upstream_template_is_probeable(&model(Some("gpt-4o"))));
        // A glob template would send `*` verbatim — skip.
        assert!(!upstream_template_is_probeable(&model(Some("*"))));
        assert!(!upstream_template_is_probeable(&model(Some("gpt-*"))));
        // No upstream id at all — skip.
        assert!(!upstream_template_is_probeable(&model(None)));
    }

    fn openai_test_bridge() -> OpenAiBridge {
        let client = Client::builder()
            .user_agent("aisix-test/0.1")
            .no_proxy()
            .build()
            .unwrap();
        OpenAiBridge::with_client(client)
    }

    fn provider_key_entry(id: &str, api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let cfg = format!(
            r#"{{"display_name":"pk-{id}","api_key":"sk-upstream","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(id, pk, 1)
    }

    fn direct_model_entry(
        id: &str,
        name: &str,
        pk_id: &str,
        enabled: bool,
        ignore: &[u16],
    ) -> ResourceEntry<Model> {
        let cfg = serde_json::json!({
            "display_name": name,
            "provider": "openai",
            "model_name": "gpt-4o-mini",
            "provider_key_id": pk_id,
            "background_model_check": {
                "enabled": enabled,
                "interval_seconds": 30,
                "timeout_seconds": 10,
                "prompt": "Respond with OK",
                "max_tokens": 8,
                "ignore_statuses": ignore,
                "stale_after_seconds": 90
            }
        });
        let model: Model = serde_json::from_value(cfg).unwrap();
        ResourceEntry::new(id, model, 1)
    }

    #[tokio::test]
    async fn background_check_marks_unhealthy_on_failure() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_string("down"))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snapshot = Arc::new(AisixSnapshot::new());
        snapshot
            .provider_keys
            .insert(provider_key_entry("pk-1", &upstream.uri()));
        snapshot.models.insert(direct_model_entry(
            "m-1",
            "bg-model",
            "pk-1",
            true,
            &[408, 429],
        ));
        let tracker = Arc::new(ModelRuntimeStatusTracker::new());

        check_once(snapshot, hub, tracker.clone()).await;

        let status = tracker.status("m-1");
        assert_eq!(status.status, crate::RuntimeStatus::Unhealthy);
        assert_eq!(status.last_check_status, Some(503));
    }

    #[tokio::test]
    async fn a_model_without_its_credential_is_checked_once_it_is_there() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_string("down"))
            .expect(1)
            .mount(&upstream)
            .await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let tracker = Arc::new(ModelRuntimeStatusTracker::new());
        let mut checks = BackgroundChecks::new(hub, tracker.clone());

        let snapshot = Arc::new(AisixSnapshot::new());
        let resolved = provider_key_entry("pk-1", &upstream.uri());
        let mut unread = resolved.value.clone();
        unread.unresolved_secret = Some(aisix_core::models::UnresolvedSecret {
            store: "vault".into(),
            field: "api_key".into(),
            class: None,
        });
        snapshot
            .provider_keys
            .insert(ResourceEntry::new("pk-1", unread, 1));
        snapshot
            .models
            .insert(direct_model_entry("m-1", "bg-model", "pk-1", true, &[]));
        checks.start_due(&snapshot);
        checks.finish().await;
        assert_ne!(
            tracker.status("m-1").status,
            crate::RuntimeStatus::Unhealthy
        );

        // Well within the interval.
        snapshot.provider_keys.insert(resolved);
        checks.start_due(&snapshot);
        checks.finish().await;
        assert_eq!(tracker.status("m-1").last_check_status, Some(503));
    }

    #[tokio::test]
    async fn a_native_only_key_clears_stale_chat_probe_health() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_string("down"))
            .expect(1)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snapshot = Arc::new(AisixSnapshot::new());
        let key = provider_key_entry("pk-1", &upstream.uri());
        snapshot.provider_keys.insert(key.clone());
        snapshot
            .models
            .insert(direct_model_entry("m-1", "bg-model", "pk-1", true, &[]));
        let tracker = Arc::new(ModelRuntimeStatusTracker::new());
        check_once(snapshot.clone(), hub.clone(), tracker.clone()).await;
        assert_eq!(
            tracker.status("m-1").status,
            crate::RuntimeStatus::Unhealthy
        );

        let mut value = key.value.clone();
        value.apis = Some(
            serde_json::from_value(serde_json::json!({
                "chat_completions": {"enabled": false},
                "messages": {},
            }))
            .unwrap(),
        );
        snapshot
            .provider_keys
            .insert(ResourceEntry::new("pk-1", value, 2));
        check_once(snapshot, hub, tracker.clone()).await;

        let status = tracker.status("m-1");
        assert_eq!(status.status, crate::RuntimeStatus::Healthy);
        assert_eq!(status.last_check_status, Some(503));
    }

    #[tokio::test]
    async fn a_responses_key_is_probed_at_the_responses_minimum_cap() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(wiremock::matchers::body_partial_json(
                serde_json::json!({"max_output_tokens": 16}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_1", "object": "response", "status": "completed",
                "model": "gpt-4o-mini",
                "output": [{"type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": "OK", "annotations": []}]}],
                "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        let snapshot = Arc::new(AisixSnapshot::new());
        let mut key = provider_key_entry("pk-1", &upstream.uri());
        key.value.apis = Some(
            serde_json::from_value(serde_json::json!({
                "chat_completions": {"enabled": false},
                "responses": {},
            }))
            .unwrap(),
        );
        snapshot.provider_keys.insert(key);
        snapshot
            .models
            .insert(direct_model_entry("m-1", "bg-model", "pk-1", true, &[]));
        let tracker = Arc::new(ModelRuntimeStatusTracker::new());

        check_once(snapshot, hub, tracker.clone()).await;

        let status = tracker.status("m-1");
        assert_eq!(status.status, crate::RuntimeStatus::Healthy, "{status:?}");
    }

    #[tokio::test]
    async fn background_check_ignores_configured_transient_status() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_string("slow down"))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snapshot = Arc::new(AisixSnapshot::new());
        snapshot
            .provider_keys
            .insert(provider_key_entry("pk-1", &upstream.uri()));
        snapshot.models.insert(direct_model_entry(
            "m-1",
            "bg-model",
            "pk-1",
            true,
            &[408, 429],
        ));
        let tracker = Arc::new(ModelRuntimeStatusTracker::new());

        check_once(snapshot, hub, tracker.clone()).await;

        let status = tracker.status("m-1");
        assert_eq!(status.status, crate::RuntimeStatus::Healthy);
        assert_eq!(status.last_check_status, Some(429));
        assert_eq!(
            status.status_reason.as_deref(),
            Some("ignored_transient_error")
        );
    }
}
