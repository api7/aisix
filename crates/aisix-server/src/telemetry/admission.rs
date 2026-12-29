use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio::time::Instant;
use uuid::Uuid;

use aisix_obs::{UsageAdmission, UsageRequest};

use super::{
    drop_batch, is_retryable, needs_admission, Metrics, RetrySchedule, SendFailure,
    TelemetryConfig, UsageEvent, TELEMETRY_LOG_TARGET,
};

const LEGACY_ADMISSION_TTL: Duration = Duration::from_secs(60);

/// Most logical requests the control plane decides in one call.
const MAX_ADMISSION_REQUESTS: usize = 100;

#[derive(Debug, Default)]
pub(super) struct ClientState {
    // Older servers return 404 for this route, and an organization without
    // a usage limit answers `limited: false`; either way every request is
    // Legacy. Ask again after the TTL so a rolling upgrade, or a limit that
    // starts to apply, does not leave the sender on the legacy wire.
    legacy_until: Option<Instant>,
    pub(super) failed: bool,
    /// The last batch of requests ended without any response.
    pub(super) unanswered: bool,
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

/// Set the first decision for each pending request. Returns whether a new
/// admission answer reached the sender. On `Err` the events still undecided
/// have been dropped and counted; those decided before the failure stand.
pub(super) async fn check(
    client: &reqwest::Client,
    cfg: &TelemetryConfig,
    metrics: &Metrics,
    state: &mut ClientState,
    events: &[&UsageEvent],
    mut schedule: RetrySchedule,
    cancel: &mut watch::Receiver<bool>,
) -> Result<bool, ()> {
    let mut seen = HashSet::with_capacity(events.len());
    let pending = events
        .iter()
        .filter_map(|event| {
            let request = event.usage_request.as_ref()?;
            let occurred_at = request.occurred_at()?;
            (request.admission().is_none() && seen.insert(request.id))
                .then_some((request, occurred_at))
        })
        .collect::<Vec<_>>();
    if pending.is_empty() {
        return Ok(false);
    }

    let mut fresh = false;
    for requests in pending.chunks(MAX_ADMISSION_REQUESTS) {
        fresh |= decide(
            client,
            cfg,
            metrics,
            state,
            events,
            requests,
            &mut schedule,
            cancel,
        )
        .await?;
    }
    Ok(fresh)
}

#[allow(clippy::too_many_arguments)]
async fn decide(
    client: &reqwest::Client,
    cfg: &TelemetryConfig,
    metrics: &Metrics,
    state: &mut ClientState,
    events: &[&UsageEvent],
    pending: &[(&Arc<UsageRequest>, &str)],
    schedule: &mut RetrySchedule,
    cancel: &mut watch::Receiver<bool>,
) -> Result<bool, ()> {
    let answer = if state
        .legacy_until
        .is_some_and(|until| Instant::now() < until)
    {
        None
    } else {
        let request = AdmissionRequest {
            requests: pending
                .iter()
                .map(|(usage, occurred_at)| LogicalRequest {
                    usage_request_id: usage.id,
                    occurred_at,
                })
                .collect(),
        };
        let url = format!("{}/admission", cfg.url);
        let batch_id = Uuid::new_v4();
        let mut attempts = 0;
        loop {
            attempts += 1;
            let failure = match post(client, &url, &request).await {
                Ok(answer) => {
                    state.failed = false;
                    schedule.note_answered();
                    if answer.as_ref().is_none_or(|answer| !answer.limited) {
                        state.legacy_until = Some(Instant::now() + LEGACY_ADMISSION_TTL);
                    }
                    break answer;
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
                    state.failed = true;
                    state.unanswered = matches!(failure, SendFailure::NoResponse { .. });
                    let undecided: Vec<_> = events
                        .iter()
                        .copied()
                        .filter(|event| needs_admission(event))
                        .collect();
                    drop_batch(
                        metrics,
                        reason,
                        &undecided,
                        batch_id,
                        attempts,
                        Some(&failure),
                    );
                    return Err(());
                }
            };
            if attempts == 1 {
                tracing::warn!(target: TELEMETRY_LOG_TARGET, %batch_id, count = pending.len(), error = %failure, "telemetry batch failed; re-sending admission request");
            }
            schedule.wait(wait, cancel).await;
        }
    };

    let limited = answer.as_ref().filter(|answer| answer.limited);
    for (request, _) in pending {
        let decision = match limited {
            Some(answer) if answer.admitted.contains(&request.id) => UsageAdmission::Granted,
            Some(_) => UsageAdmission::Suppressed,
            None => UsageAdmission::Legacy,
        };
        request.note_admission(decision);
    }
    Ok(answer.is_some())
}

/// `None` is the 404 returned by a server without the admission route.
async fn post(
    client: &reqwest::Client,
    url: &str,
    request: &AdmissionRequest<'_>,
) -> Result<Option<AdmissionAnswer>, SendFailure> {
    #[cfg(test)]
    let _on_the_wire = super::tests::OnTheWire::enter();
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
