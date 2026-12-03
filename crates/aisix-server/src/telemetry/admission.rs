use std::collections::HashSet;
use std::time::Duration;

use anyhow::{anyhow, Context};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio::time::Instant;
use uuid::Uuid;

use super::{
    drop_batch, is_retryable, Metrics, RetrySchedule, SendFailure, TelemetryConfig, UsageEvent,
};

const LEGACY_ADMISSION_TTL: Duration = Duration::from_secs(60);

#[derive(Debug, Default)]
pub(super) struct ClientState {
    // Older servers return 404 for this route. Probe again after the TTL
    // so a rolling upgrade does not leave the sender on the legacy wire.
    legacy_until: Option<Instant>,
}

pub(super) enum Decision {
    Unrestricted,
    Limited(HashSet<Uuid>),
}

#[derive(Serialize)]
struct AdmissionRequest<'a> {
    requests: Vec<LogicalRequest<'a>>,
}

#[derive(Serialize)]
struct LogicalRequest<'a> {
    usage_request_id: Uuid,
    occurred_at: &'a str,
}

#[derive(Deserialize)]
struct AdmissionAnswer {
    limited: bool,
    #[serde(default)]
    admitted: HashSet<Uuid>,
}

pub(super) async fn check(
    client: &reqwest::Client,
    cfg: &TelemetryConfig,
    metrics: &Metrics,
    state: &mut ClientState,
    events: &[&UsageEvent],
    mut schedule: RetrySchedule,
    cancel: &mut watch::Receiver<bool>,
) -> Result<Decision, ()> {
    if state
        .legacy_until
        .is_some_and(|until| Instant::now() < until)
    {
        return Ok(Decision::Unrestricted);
    }
    let mut seen = HashSet::with_capacity(events.len());
    let requests = events
        .iter()
        .filter_map(|event| {
            let request = event.usage_request.as_ref()?;
            let occurred_at = request.occurred_at()?;
            seen.insert(request.id).then_some(LogicalRequest {
                usage_request_id: request.id,
                occurred_at,
            })
        })
        .collect::<Vec<_>>();
    if requests.is_empty() {
        return Ok(Decision::Unrestricted);
    }
    let request = AdmissionRequest { requests };
    let url = format!("{}/admission", cfg.url);
    let batch_id = Uuid::new_v4();
    let mut attempts = 0;
    loop {
        attempts += 1;
        let failure = match post(client, &url, &request).await {
            Ok(Some(answer)) if answer.limited => return Ok(Decision::Limited(answer.admitted)),
            Ok(Some(_)) => return Ok(Decision::Unrestricted),
            Ok(None) => {
                state.legacy_until = Some(Instant::now() + LEGACY_ADMISSION_TTL);
                return Ok(Decision::Unrestricted);
            }
            Err(failure) => failure,
        };
        // Admission itself is idempotent by logical request UUID. The raw
        // delivery capability remains governed by /dp/telemetry responses.
        let may_resend = match &failure {
            SendFailure::Response { retryable, .. } => *retryable,
            SendFailure::NoResponse { .. } => true,
        };
        let wait = match schedule.next_delay(&failure, may_resend) {
            Ok(wait) => wait,
            Err(reason) => {
                drop_batch(metrics, reason, events, batch_id, attempts, Some(&failure));
                return Err(());
            }
        };
        if attempts == 1 {
            tracing::warn!(%batch_id, count = events.len(), error = %failure, "telemetry batch failed; re-sending admission request");
        }
        schedule.wait(wait, cancel).await;
    }
}

/// `None` is the 404 returned by a server without the admission route.
async fn post(
    client: &reqwest::Client,
    url: &str,
    request: &AdmissionRequest<'_>,
) -> Result<Option<AdmissionAnswer>, SendFailure> {
    let response = client
        .post(url)
        .json(request)
        .send()
        .await
        .with_context(|| format!("POST {url}"))
        .map_err(|error| SendFailure::NoResponse { error })?;
    let status = response.status();
    if status == StatusCode::NOT_FOUND {
        return Ok(None);
    }
    if status.is_success() {
        return response
            .json()
            .await
            .map(Some)
            .map_err(|error| SendFailure::Response {
                status,
                dedup: false,
                retryable: true,
                error: anyhow!(error).context("decode usage admission response"),
            });
    }
    let body = response.text().await.unwrap_or_default();
    Err(SendFailure::Response {
        status,
        dedup: false,
        retryable: is_retryable(status),
        error: anyhow!(
            "telemetry admission {url} returned {status} — {}",
            body.trim().chars().take(200).collect::<String>()
        ),
    })
}
