//! `/v1/videos` — unified video-generation surface (AISIX-Cloud#1118 Phase 1).
//!
//! Three typed routes following the submit → poll → fetch contract
//! established by the upstream videos API
//! (<https://platform.openai.com/docs/api-reference/videos>; field shape
//! pinned against the official `openai-python` SDK `types/video.py`):
//!
//! 1. `POST /v1/videos` — submit a generation task. Returns the video
//!    job object (`object: "video"`, `status: "queued"`).
//! 2. `GET /v1/videos/:id` — poll the job. Statuses normalise to the
//!    four-value enum `queued` / `in_progress` / `completed` / `failed`.
//! 3. `GET /v1/videos/:id/content` — deliver the finished video once the
//!    task has succeeded, per the provider's content mode: `Redirect` (302
//!    to the provider's signed, credential-free URL — Alibaba / Zhipu /
//!    Volcengine / Runway) or `Proxy` (the gateway streams the bytes from
//!    the provider's authenticated content endpoint with the provider
//!    credential injected — OpenAI Sora), constant-memory, never buffering
//!    the whole file.
//!
//! **Stateless task addressing**: the gateway persists nothing. The
//! caller-visible id names the Model entry that accepted the task (for a
//! Model Group, the target), the model name the caller addressed, the
//! provider's task id and the API key that submitted it, signed under the
//! environment's `id_signing_key` (`job_ids::IdSigner::sign_video_id`) —
//! the GET routes verify it, answer 404 unless the caller is that key or a
//! key of its team, re-resolve the Model row (and thus the ProviderKey
//! credential) from the live snapshot, and call the provider's task
//! endpoint. Without a signing key the surface answers 503.
//!
//! **Phase 1 provider coverage** (dispatch by the Model's open
//! `provider` string, case-insensitive; any other provider returns 501
//! `not_implemented` on submit, folded to 404 on the GET routes):
//!
//! | provider | submit | poll | contract source |
//! |---|---|---|---|
//! | `alibaba` | `POST {root}/api/v1/services/aigc/video-generation/video-synthesis` (`X-DashScope-Async: enable` mandatory) | `GET {root}/api/v1/tasks/{task_id}` | <https://help.aliyun.com/zh/model-studio/text-to-video-api-reference> |
//! | `zhipuai` | `POST {root}/api/paas/v4/videos/generations` | `GET {root}/api/paas/v4/async-result/{id}` | <https://docs.bigmodel.cn/api-reference/%E6%A8%A1%E5%9E%8B-api/%E8%A7%86%E9%A2%91%E7%94%9F%E6%88%90%E5%BC%82%E6%AD%A5> |
//! | `volcengine` | `POST {root}/api/v3/contents/generations/tasks` | `GET {root}/api/v3/contents/generations/tasks/{id}` | official Ark SDK (`volcengine-python-sdk`, `volcenginesdkarkruntime/resources/content_generation/tasks.py` + `types/content_generation/content_generation_task.py`; the vendor doc pages render client-side only) |
//! | `runwayml` | `POST {root}/v1/text_to_video` (`X-Runway-Version` header mandatory on submit AND poll) | `GET {root}/v1/tasks/{id}` | official `runwayml` SDK (`sdk-python` `resources/text_to_video.py`, `resources/tasks.py`, `types/task_retrieve_response.py`) + <https://docs.dev.runwayml.com/api-details/versions/2024-11-06/> |
//! | `openai` | `POST {base}/v1/videos` (bearer; `base` defaults to `https://api.openai.com`) | `GET {base}/v1/videos/{id}` | official `openai-python` SDK (`resources/videos.py`, `types/video.py`, `types/video_create_params.py`) + <https://developers.openai.com/api/reference/resources/videos/> |
//!
//! Parameter mapping per provider (`seconds` / `size` from the unified
//! request; anything a provider does not support is omitted, never
//! guessed into a different parameter):
//!
//! | provider | `seconds` | `size` |
//! |---|---|---|
//! | `alibaba` | `parameters.duration` (int) | `parameters.size` `"W*H"` (early Wan families; wan2.7 tier fields are a tracked follow-up) |
//! | `zhipuai` | `duration` (int) | `size` `"WxH"` verbatim (the provider documents the same `WIDTHxHEIGHT` spelling) |
//! | `volcengine` | `duration` (int) | omitted — the provider expresses output dimensions as `resolution`/`ratio` quality tiers, which cannot represent an arbitrary `WIDTHxHEIGHT` without a lossy invented mapping |
//! | `runwayml` | `duration` (int) | `ratio` `"WIDTH:HEIGHT"` — the 2024-11-06 API expresses the output resolution as a `WIDTH:HEIGHT` string (a per-model enum of pixel resolutions, e.g. `"1280:720"`), so the unified `WIDTHxHEIGHT` maps losslessly by swapping the separator (mirrors the DashScope `x`→`*` treatment); the provider validates the value against its per-model enum |
//! | `openai` | `seconds` (string enum `"4"`/`"8"`/`"12"`) | `size` `"WIDTHxHEIGHT"` verbatim — the inbound surface is already OpenAI-shaped, so this is a near-identity mapping; the provider validates the concrete resolution enum |
//!
//! Status normalisation onto the unified four-value enum:
//!
//! | provider | queued | in_progress | completed | failed |
//! |---|---|---|---|---|
//! | `alibaba` | `PENDING` | `RUNNING` | `SUCCEEDED` | `FAILED` / `CANCELED` / `UNKNOWN` / other |
//! | `zhipuai` | — (no queued state) | `PROCESSING` | `SUCCESS` | `FAIL` / other |
//! | `volcengine` | `queued` | `running` | `succeeded` | `failed` / `cancelled` / `expired` / other |
//! | `runwayml` | `PENDING` / `THROTTLED` | `RUNNING` | `SUCCEEDED` | `FAILED` / `CANCELLED` / other |
//! | `openai` | `queued` | `in_progress` | `completed` | `failed` / other (1:1 — the SDK already types these four) |
//!
//! **Rate limiting**: submit enforces the model-level layers exactly like
//! chat / embeddings. The two GET routes deliberately pass `None` for the
//! model layer — normal client polling must not burn the model's RPM
//! (AISIX-Cloud#1118 decision 3). Key-level layers still apply.
//!
//! **Usage**: one zero-token UsageEvent per submit (mirrors the
//! passthrough / jobs convention). Per-second cost accounting is a
//! control-plane follow-up; the GET routes emit no usage events by
//! design (poll traffic would flood /logs with no billing signal).

use aisix_core::{AisixSnapshot, AppliedGuardrail, ProviderKey, ResourceEntry};
use aisix_obs::{AccessLog, UsageEvent};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::StreamExt as _;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::{not_implemented_response, ProxyError};
use crate::json::Json;
use crate::reject::AisixPath;
use crate::state::ProxyState;

/// DashScope video-synthesis submit path (relative to the ProviderKey's
/// `api_base`). Source: Alibaba Model Studio text-to-video API reference.
const DASHSCOPE_SUBMIT_PATH: &str = "/api/v1/services/aigc/video-generation/video-synthesis";
/// DashScope async task poll path prefix.
const DASHSCOPE_TASK_PATH: &str = "/api/v1/tasks";
/// Zhipu BigModel async video-generation submit path. Source:
/// <https://docs.bigmodel.cn/api-reference/%E6%A8%A1%E5%9E%8B-api/%E8%A7%86%E9%A2%91%E7%94%9F%E6%88%90%E5%BC%82%E6%AD%A5>.
const ZHIPU_SUBMIT_PATH: &str = "/api/paas/v4/videos/generations";
/// Zhipu BigModel async result poll path prefix (same doc).
const ZHIPU_TASK_PATH: &str = "/api/paas/v4/async-result";
/// Ark content-generation tasks path — submit POSTs it, poll GETs
/// `{path}/{id}`. Source: official Ark SDK,
/// `volcenginesdkarkruntime/resources/content_generation/tasks.py`
/// (`self._post("/contents/generations/tasks", ...)` relative to the
/// `…/api/v3` client base).
const ARK_TASKS_PATH: &str = "/api/v3/contents/generations/tasks";
/// Runway text-to-video submit path. Runway's documented API base is the
/// bare host `https://api.dev.runwayml.com`; the `/v1` segment belongs to
/// the endpoint path, not the base. Source: official `runwayml` SDK,
/// `src/runwayml/resources/text_to_video.py`
/// (`self._post("/v1/text_to_video", ...)`).
const RUNWAY_SUBMIT_PATH: &str = "/v1/text_to_video";
/// Runway task poll path prefix — poll GETs `{path}/{id}`. Source:
/// official SDK `src/runwayml/resources/tasks.py` (`/v1/tasks/{id}`).
const RUNWAY_TASK_PATH: &str = "/v1/tasks";
/// The Runway API version header, required on EVERY request (submit and
/// poll) — a missing/unknown value 400s. Unlike DashScope's submit-only
/// async marker, this header must ride the poll GETs too. Source: official
/// SDK `src/runwayml/_client.py` (`X-Runway-Version`, default `2024-11-06`)
/// and <https://docs.dev.runwayml.com/api-details/versions/2024-11-06/>.
const RUNWAY_VERSION_HEADER: &str = "X-Runway-Version";
const RUNWAY_VERSION_VALUE: &str = "2024-11-06";
/// OpenAI Sora videos base path (version-independent — `build_openai_url`
/// joins it onto the api_base). Submit POSTs it, poll GETs `{path}/{id}`, content
/// GETs `{path}/{id}/content`. Source: official `openai-python` SDK,
/// `resources/videos.py` (`self._post("/videos", …)`,
/// `self._get("/videos/{video_id}", …)`,
/// `self._get("/videos/{video_id}/content", …)`).
const OPENAI_VIDEOS_PATH: &str = "/videos";

// ─────────────────────────── id codec ───────────────────────────

// ─────────────────────── status normalisation ───────────────────────

/// Map a DashScope `task_status` onto the four-value status enum of the
/// unified contract. `CANCELED` and `UNKNOWN` (task expired / not found
/// upstream) collapse to `failed` — from the caller's viewpoint the job
/// will never produce a video. Unrecognised strings also map to `failed`
/// rather than leaking provider taxonomy through the typed surface.
fn map_task_status(task_status: &str) -> &'static str {
    match task_status {
        "PENDING" => "queued",
        "RUNNING" => "in_progress",
        "SUCCEEDED" => "completed",
        _ => "failed",
    }
}

/// Map a Zhipu BigModel `task_status` onto the unified enum. The
/// provider documents exactly three states — `PROCESSING` / `SUCCESS` /
/// `FAIL` — with no distinct queued phase, so an accepted-but-unstarted
/// task surfaces as `in_progress`.
fn map_zhipu_status(task_status: &str) -> &'static str {
    match task_status {
        "PROCESSING" => "in_progress",
        "SUCCESS" => "completed",
        _ => "failed",
    }
}

/// Map an Ark content-generation task `status` onto the unified enum.
/// The SDK documents `queued` / `running` / `succeeded` / `failed` /
/// `cancelled` (the task-list filter also admits `expired`); everything
/// terminal-but-unsuccessful collapses to `failed`.
fn map_ark_status(status: &str) -> &'static str {
    match status {
        "queued" => "queued",
        "running" => "in_progress",
        "succeeded" => "completed",
        _ => "failed",
    }
}

/// Map a Runway task `status` onto the unified enum. The official SDK
/// discriminated union (`types/task_retrieve_response.py`) documents six
/// states: `PENDING` / `THROTTLED` (both pre-run — the task is accepted
/// but not yet executing → queued), `RUNNING` (in_progress), `SUCCEEDED`
/// (completed), and `FAILED` / `CANCELLED` (failed). Unrecognised strings
/// collapse to `failed` rather than leaking provider taxonomy.
fn map_runway_status(status: &str) -> &'static str {
    match status {
        "PENDING" | "THROTTLED" => "queued",
        "RUNNING" => "in_progress",
        "SUCCEEDED" => "completed",
        _ => "failed",
    }
}

/// Map an OpenAI Sora video job `status` onto the unified enum. The SDK
/// (`openai-python` `types/video.py`) already types `status` as exactly the
/// four unified values — `queued` / `in_progress` / `completed` / `failed` —
/// so this is an identity map that additionally collapses any unrecognised
/// string to `failed` rather than leaking a novel state through the surface.
fn map_openai_status(status: &str) -> &'static str {
    match status {
        "queued" => "queued",
        "in_progress" => "in_progress",
        "completed" => "completed",
        _ => "failed",
    }
}

// ─────────────────────────── wire shapes ───────────────────────────

/// The request body accepted by `POST /v1/videos`. Field names and
/// semantics follow the upstream videos API (`VideoCreateParams` in the
/// official SDK): `prompt` required, `seconds` a duration in seconds,
/// `size` a `WIDTHxHEIGHT` resolution. `model` is required here (the
/// gateway has no default video model). Unknown fields (e.g.
/// `input_reference`) are ignored in Phase 1.
#[derive(Debug, Deserialize, Serialize)]
pub struct VideoCreateBody {
    pub model: String,
    pub prompt: String,
    #[serde(default)]
    pub seconds: Option<SecondsField>,
    #[serde(default)]
    pub size: Option<String>,
}

/// The upstream contract types `seconds` as a string enum (`"4"`, `"8"`,
/// `"12"`); accept a bare integer too so curl-first callers aren't
/// punished for the obvious spelling.
#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum SecondsField {
    Int(u64),
    Str(String),
}

impl SecondsField {
    /// Normalise to a positive integer number of seconds.
    fn as_secs(&self) -> Result<u64, ProxyError> {
        let n = match self {
            SecondsField::Int(n) => *n,
            SecondsField::Str(s) => s.trim().parse::<u64>().map_err(|_| {
                ProxyError::InvalidRequest(format!(
                    "`seconds` must be a positive integer, got {s:?}"
                ))
            })?,
        };
        if n == 0 {
            return Err(ProxyError::InvalidRequest(
                "`seconds` must be a positive integer".into(),
            ));
        }
        Ok(n)
    }
}

/// The video job object returned by all three routes — field names per
/// the upstream videos API (`Video` in the official SDK): `id`,
/// `object: "video"`, `model`, `status`, `progress`, `created_at`, plus
/// `seconds` / `size` / `error` when known. Optional fields are omitted
/// (not `null`) when the stateless gateway cannot recover them from the
/// provider's task response.
#[derive(Debug, Serialize)]
struct VideoObject {
    id: String,
    object: &'static str,
    model: String,
    status: &'static str,
    progress: u32,
    /// Unix seconds. Populated at submit time; the DashScope poll
    /// response reports no machine-readable creation timestamp and the
    /// gateway stores nothing, so poll responses carry 0.
    created_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    seconds: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<VideoErrorObject>,
}

/// `error` payload on a failed job: `{code, message}` per the upstream
/// contract (`VideoCreateError` in the official SDK).
#[derive(Debug, Serialize)]
struct VideoErrorObject {
    code: String,
    message: String,
}

// ─────────────────── normalised provider task views ───────────────────

/// A provider submit response reduced to what the unified surface needs.
struct SubmitView {
    task_id: String,
    /// Already-normalised unified status.
    status: &'static str,
}

/// A provider poll response reduced to what the unified surface needs.
struct PollView {
    /// Already-normalised unified status.
    status: &'static str,
    /// The downloadable video URL (set when the task succeeded and the
    /// provider reports one).
    video_url: Option<String>,
    /// Generated duration in seconds, when the provider reports it.
    seconds: Option<String>,
    /// Real completion percentage (0–100), when the provider reports a
    /// granular value (Sora, Runway). `None` for providers that expose no
    /// progress — those fall back to the binary 0/100 derived from `status`.
    progress: Option<u32>,
    /// `WIDTHxHEIGHT`, when the provider reports it.
    size: Option<String>,
    /// Failure detail, populated only when `status == "failed"`.
    error_code: Option<String>,
    error_message: Option<String>,
}

fn upstream_decode(msg: &str) -> ProxyError {
    ProxyError::Bridge(aisix_gateway::BridgeError::UpstreamDecode(msg.to_string()))
}

// ─────────────────────── DashScope param mapping ───────────────────────

/// Build the DashScope submit body from the unified request.
///
/// - `seconds` → `parameters.duration` (integer seconds).
/// - `size` `"WIDTHxHEIGHT"` → `parameters.size` `"WIDTH*HEIGHT"` — the
///   explicit-dimension parameter the Wan model families document. (The
///   wan2.7 line replaced `size` with `resolution`/`ratio` quality
///   tiers, which cannot represent an arbitrary WIDTHxHEIGHT without a
///   lossy invented mapping — callers targeting those models should omit
///   `size`; a tier mapping is a documented follow-up.)
/// - Unset params are omitted entirely; `parameters` itself is omitted
///   when empty.
fn dashscope_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    let mut parameters = serde_json::Map::new();
    if let Some(secs) = seconds {
        parameters.insert("duration".into(), serde_json::json!(secs));
    }
    if let Some(size) = size {
        parameters.insert("size".into(), serde_json::json!(map_size(size)?));
    }
    let mut body = serde_json::json!({
        "model": upstream_model,
        "input": { "prompt": prompt },
    });
    if !parameters.is_empty() {
        body["parameters"] = serde_json::Value::Object(parameters);
    }
    Ok(body)
}

/// `"1280x720"` → `"1280*720"`. Strict `WIDTHxHEIGHT` digits-only shape;
/// anything else is a 400 before the provider is contacted.
fn map_size(size: &str) -> Result<String, ProxyError> {
    let valid = size
        .split_once('x')
        .is_some_and(|(w, h)| is_dim(w) && is_dim(h));
    if !valid {
        return Err(ProxyError::InvalidRequest(format!(
            "`size` must be formatted as WIDTHxHEIGHT (e.g. \"1280x720\"), got {size:?}"
        )));
    }
    Ok(size.replacen('x', "*", 1))
}

fn is_dim(s: &str) -> bool {
    !s.is_empty() && s.len() <= 5 && s.bytes().all(|b| b.is_ascii_digit())
}

/// Validate the unified `WIDTHxHEIGHT` shape without rewriting it —
/// Zhipu documents the identical spelling (`"1920x1080"`, `"1280x720"`,
/// …), so the value passes through verbatim once validated.
fn require_wxh(size: &str) -> Result<&str, ProxyError> {
    let valid = size
        .split_once('x')
        .is_some_and(|(w, h)| is_dim(w) && is_dim(h));
    if !valid {
        return Err(ProxyError::InvalidRequest(format!(
            "`size` must be formatted as WIDTHxHEIGHT (e.g. \"1280x720\"), got {size:?}"
        )));
    }
    Ok(size)
}

/// Build the Zhipu BigModel submit body: flat `{model, prompt}` plus
/// optional `duration` (int seconds) and `size` (`WIDTHxHEIGHT`,
/// verbatim — the provider documents the same spelling as the unified
/// contract). Unset params are omitted.
fn zhipu_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    let mut body = serde_json::json!({
        "model": upstream_model,
        "prompt": prompt,
    });
    if let Some(secs) = seconds {
        body["duration"] = serde_json::json!(secs);
    }
    if let Some(size) = size {
        body["size"] = serde_json::json!(require_wxh(size)?);
    }
    Ok(body)
}

/// Build the Ark content-generation submit body: `{model, content:
/// [{type: "text", text: prompt}]}` plus optional top-level `duration`
/// (int seconds) — the exact field set of the official SDK's
/// `tasks.create(model=…, content=…, duration=…, resolution=…, …)`.
///
/// `size` is deliberately NOT forwarded: the provider expresses output
/// dimensions as `resolution` ("720p"/"1080p") + `ratio` ("16:9") tiers,
/// which cannot represent an arbitrary `WIDTHxHEIGHT` without a lossy
/// invented mapping (the same reasoning that keeps wan2.7 tier mapping a
/// follow-up). The provider default applies; a debug line records the
/// drop for operators.
fn ark_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    if let Some(size) = size {
        // Still validate the shape so a malformed value fails fast and
        // identically across providers.
        require_wxh(size)?;
        tracing::debug!(
            size = %size,
            "`size` is not forwarded to this provider (tier-based resolution/ratio \
             fields only); provider default applies"
        );
    }
    let mut body = serde_json::json!({
        "model": upstream_model,
        "content": [{ "type": "text", "text": prompt }],
    });
    if let Some(secs) = seconds {
        body["duration"] = serde_json::json!(secs);
    }
    Ok(body)
}

/// `"1280x720"` → `"1280:720"`. Runway's 2024-11-06 API expresses the
/// output resolution as `ratio` in `WIDTH:HEIGHT` form (a per-model enum
/// of pixel resolutions — e.g. `"1280:720"`, `"1920:1080"` — no longer an
/// aspect like `16:9`), so the unified `WIDTHxHEIGHT` maps losslessly by a
/// separator swap, mirroring the DashScope `x`→`*` treatment. The strict
/// digit shape is validated first (shared `require_wxh`) so a malformed
/// value 400s before the provider is contacted; the provider itself
/// validates the result against its per-model resolution enum.
fn map_runway_ratio(size: &str) -> Result<String, ProxyError> {
    Ok(require_wxh(size)?.replacen('x', ":", 1))
}

/// Build the Runway text-to-video submit body: `{model, promptText}` plus
/// optional `ratio` (from `size`, `WIDTH:HEIGHT`) and `duration` (int
/// seconds). Field names are the wire aliases the official SDK pins
/// (`src/runwayml/types/text_to_video_create_params.py`: `promptText`,
/// `ratio`, `duration`). Unset params are omitted; Runway requires `ratio`
/// for several models, so omitting `size` lets the provider return its own
/// "ratio required" 400 rather than the gateway inventing a default.
fn runway_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    let mut body = serde_json::json!({
        "model": upstream_model,
        "promptText": prompt,
    });
    if let Some(secs) = seconds {
        body["duration"] = serde_json::json!(secs);
    }
    if let Some(size) = size {
        body["ratio"] = serde_json::json!(map_runway_ratio(size)?);
    }
    Ok(body)
}

/// Build the OpenAI Sora submit body: `{model, prompt}` plus optional
/// `seconds` (rendered as the string enum `"4"`/`"8"`/`"12"` the create
/// param types) and `size` (`WIDTHxHEIGHT`, verbatim). The inbound surface
/// is already OpenAI-shaped, so this is a near-identity mapping — the only
/// transform is rendering the normalised integer `seconds` back to a string.
/// Field names/values pinned against the official `openai-python` SDK
/// (`types/video_create_params.py`: `model` = `sora-2` / `sora-2-pro`,
/// `prompt`, `seconds` = `Literal["4","8","12"]`, `size` = the
/// `WIDTHxHEIGHT` resolution enum). Unset params are omitted; `size` shape
/// is validated by the shared `require_wxh` so a malformed value 400s before
/// the provider is contacted, while the provider validates the concrete
/// resolution enum.
fn openai_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    let mut body = serde_json::json!({
        "model": upstream_model,
        "prompt": prompt,
    });
    if let Some(secs) = seconds {
        body["seconds"] = serde_json::json!(secs.to_string());
    }
    if let Some(size) = size {
        body["size"] = serde_json::json!(require_wxh(size)?);
    }
    Ok(body)
}

// ─────────────────────── provider dispatch ───────────────────────

/// The provider families the videos surface can drive. Dispatch is a
/// plain match on the Model's open `provider` string — three adapters do
/// not justify a trait registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoProvider {
    /// Alibaba Model Studio / DashScope (Wan). Provider string `alibaba`.
    Alibaba,
    /// Zhipu BigModel (CogVideoX family). Provider string `zhipuai` —
    /// the canonical vendor id the control-plane catalog uses.
    Zhipu,
    /// Volcengine Ark (Seedance family). Provider string `volcengine` —
    /// the vendor's own name (the public model catalog carries no
    /// canonical id for this vendor; the CP catalog entry is tracked
    /// follow-up work).
    Volcengine,
    /// Runway (Gen family plus Runway-hosted Veo, e.g. veo3/veo3.1, via the Runway Developer API — distinct from Google-direct Veo). Provider
    /// string `runwayml` — the models.dev canonical vendor id; the short
    /// `runway` spelling is accepted too (the zhipuai/zhipu precedent).
    /// First overseas provider on this surface: its task `output` is an
    /// array of signed, self-authenticating URLs, a clean fit for the 302
    /// content route.
    Runway,
    /// OpenAI Sora (`sora-2` / `sora-2-pro`). Provider string `openai`.
    /// First `Proxy`-delivery consumer: the finished video is fetched from
    /// `GET {base}/videos/{id}/content` with the provider credential (the
    /// job object carries no downloadable URL), so the gateway streams the
    /// bytes back rather than 302-redirecting. Also the first video provider
    /// WITH a built-in default base (`https://api.openai.com`, the same the
    /// chat path uses) — an openai video Model with no `api_base` falls back
    /// to it, unlike the other four (`api_base` required).
    Openai,
}

impl VideoProvider {
    fn from_provider(provider: &str) -> Option<Self> {
        if provider.eq_ignore_ascii_case("alibaba") {
            Some(Self::Alibaba)
        } else if provider.eq_ignore_ascii_case("zhipuai")
            // `zhipuai` is the catalog-canonical id; accept the common
            // short spelling too so an operator-typed `zhipu` Model
            // doesn't 501 on the one surface that dispatches by vendor.
            || provider.eq_ignore_ascii_case("zhipu")
        {
            Some(Self::Zhipu)
        } else if provider.eq_ignore_ascii_case("volcengine") {
            Some(Self::Volcengine)
        } else if provider.eq_ignore_ascii_case("runwayml")
            // `runwayml` is the models.dev-canonical id; accept the common
            // short spelling too (same tolerance as zhipuai/zhipu).
            || provider.eq_ignore_ascii_case("runway")
        {
            Some(Self::Runway)
        } else if provider.eq_ignore_ascii_case("openai") {
            Some(Self::Openai)
        } else {
            None
        }
    }

    /// The vendor host root for the native task endpoints, derived from
    /// the ProviderKey `api_base`. Each vendor's OpenAI-compatible base
    /// (what every chat example pre-fills) carries a version suffix that
    /// must not be doubled into the task paths; strip ONE known suffix.
    fn root(self, base: &str) -> &str {
        let trimmed = base.trim_end_matches('/');
        let suffixes: &[&str] = match self {
            Self::Alibaba => return crate::dispatch::dashscope_native_root(trimmed),
            // The CP catalog pre-fills `https://open.bigmodel.cn/api/paas/v4`.
            Self::Zhipu => &["/api/paas/v4"],
            // The common Ark base is `https://ark.cn-beijing.volces.com/api/v3`.
            Self::Volcengine => &["/api/v3"],
            // Runway's documented api_base is the bare host
            // `https://api.dev.runwayml.com` — the `/v1` lives in the
            // endpoint paths, not the base — so there is no version suffix
            // to strip (no stripper invented per the PR brief).
            Self::Runway => &[],
            // OpenAI composes its URLs via `build_openai_url`, which
            // preserves whatever root the api_base carries, so `root`
            // is never consulted for it.
            Self::Openai => &[],
        };
        for suffix in suffixes {
            if let Some(rest) = trimmed.strip_suffix(suffix) {
                return rest.trim_end_matches('/');
            }
        }
        trimmed
    }

    fn submit_url(self, base: &str) -> String {
        // OpenAI uses the version-independent `/videos` path under the
        // shared `build_openai_url` joiner; the other four compose the
        // vendor's versioned path onto the stripped host root.
        if self == Self::Openai {
            return crate::dispatch::build_openai_url(base, OPENAI_VIDEOS_PATH);
        }
        let root = self.root(base);
        match self {
            Self::Alibaba => format!("{root}{DASHSCOPE_SUBMIT_PATH}"),
            Self::Zhipu => format!("{root}{ZHIPU_SUBMIT_PATH}"),
            Self::Volcengine => format!("{root}{ARK_TASKS_PATH}"),
            Self::Runway => format!("{root}{RUNWAY_SUBMIT_PATH}"),
            Self::Openai => unreachable!("handled above"),
        }
    }

    fn poll_url(self, base: &str, task_id: &str) -> String {
        if self == Self::Openai {
            return crate::dispatch::build_openai_url(
                base,
                &format!("{OPENAI_VIDEOS_PATH}/{task_id}"),
            );
        }
        let root = self.root(base);
        match self {
            Self::Alibaba => format!("{root}{DASHSCOPE_TASK_PATH}/{task_id}"),
            Self::Zhipu => format!("{root}{ZHIPU_TASK_PATH}/{task_id}"),
            Self::Volcengine => format!("{root}{ARK_TASKS_PATH}/{task_id}"),
            Self::Runway => format!("{root}{RUNWAY_TASK_PATH}/{task_id}"),
            Self::Openai => unreachable!("handled above"),
        }
    }

    fn submit_body(
        self,
        upstream_model: &str,
        prompt: &str,
        seconds: Option<u64>,
        size: Option<&str>,
    ) -> Result<serde_json::Value, ProxyError> {
        match self {
            Self::Alibaba => dashscope_submit_body(upstream_model, prompt, seconds, size),
            Self::Zhipu => zhipu_submit_body(upstream_model, prompt, seconds, size),
            Self::Volcengine => ark_submit_body(upstream_model, prompt, seconds, size),
            Self::Runway => runway_submit_body(upstream_model, prompt, seconds, size),
            Self::Openai => openai_submit_body(upstream_model, prompt, seconds, size),
        }
    }

    /// DashScope alone requires the async-mode marker on submit
    /// (omitting it rejects video-synthesis calls outright).
    fn submit_headers_async(self) -> bool {
        self == Self::Alibaba
    }

    /// A provider header that must ride EVERY request — submit and poll
    /// alike — returned as `(name, value)`. Runway's API version header is
    /// mandatory on all calls (a missing value 400s), unlike DashScope's
    /// submit-only async marker. Returns `None` for providers that need no
    /// such header.
    fn all_request_header(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Runway => Some((RUNWAY_VERSION_HEADER, RUNWAY_VERSION_VALUE)),
            _ => None,
        }
    }

    /// Reduce a provider submit response to the task id + initial
    /// unified status.
    fn parse_submit(self, v: &serde_json::Value) -> Result<SubmitView, ProxyError> {
        match self {
            Self::Alibaba => {
                let output = v
                    .get("output")
                    .ok_or_else(|| upstream_decode("submit response has no `output` object"))?;
                let task_id = nonempty_str(output.get("task_id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                let status = map_task_status(
                    output
                        .get("task_status")
                        .and_then(|s| s.as_str())
                        .unwrap_or("PENDING"),
                );
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status,
                })
            }
            Self::Zhipu => {
                // `{model, id, request_id, task_status}` per the vendor doc.
                let task_id = nonempty_str(v.get("id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                let status = map_zhipu_status(
                    v.get("task_status")
                        .and_then(|s| s.as_str())
                        .unwrap_or("PROCESSING"),
                );
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status,
                })
            }
            Self::Volcengine => {
                // `ContentGenerationTaskID { id }` per the official SDK —
                // the create response carries no status; a just-created
                // task is queued.
                let task_id = nonempty_str(v.get("id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status: "queued",
                })
            }
            Self::Runway => {
                // `NewTaskCreatedResponse { id }` per the official SDK
                // (`types/text_to_video_create_response.py`) — the create
                // response carries no status; a just-created task is queued.
                let task_id = nonempty_str(v.get("id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status: "queued",
                })
            }
            Self::Openai => {
                // The OpenAI video job object `{id, status, progress, …}`
                // (`openai-python` `types/video.py`) — a real `status` rides
                // the create response (unlike Ark/Runway), so map it through
                // rather than assuming `queued`.
                let task_id = nonempty_str(v.get("id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                let status =
                    map_openai_status(v.get("status").and_then(|s| s.as_str()).unwrap_or("queued"));
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status,
                })
            }
        }
    }

    /// Reduce a provider poll response to the unified task view.
    fn parse_poll(self, v: &serde_json::Value) -> Result<PollView, ProxyError> {
        match self {
            Self::Alibaba => {
                let output = v
                    .get("output")
                    .ok_or_else(|| upstream_decode("task response has no `output` object"))?;
                let status = map_task_status(
                    output
                        .get("task_status")
                        .and_then(|s| s.as_str())
                        .unwrap_or("UNKNOWN"),
                );
                // Per-field `as_u64` so a present-but-null
                // `output_video_duration` still falls back to `duration`
                // (a bare `.get(..).or_else(..)` would see `Some(Null)`
                // and never try the fallback key).
                let seconds = v
                    .get("usage")
                    .and_then(|u| {
                        u.get("output_video_duration")
                            .and_then(|d| d.as_u64())
                            .or_else(|| u.get("duration").and_then(|d| d.as_u64()))
                            // wan2.5 and earlier.
                            .or_else(|| u.get("video_duration").and_then(|d| d.as_u64()))
                    })
                    .map(|d| d.to_string());
                Ok(PollView {
                    status,
                    video_url: nonempty_str(output.get("video_url")).map(str::to_string),
                    seconds,
                    progress: None,
                    size: None,
                    error_code: nonempty_str(output.get("code")).map(str::to_string),
                    error_message: nonempty_str(output.get("message")).map(str::to_string),
                })
            }
            Self::Zhipu => {
                // `{task_status, video_result: [{url, cover_image_url}]}`
                // per the vendor doc; no per-task failure detail is
                // documented, so a failed task carries the generic error.
                let status = map_zhipu_status(
                    v.get("task_status")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| upstream_decode("task response has no `task_status`"))?,
                );
                let video_url = v
                    .get("video_result")
                    .and_then(|r| r.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|first| nonempty_str(first.get("url")))
                    .map(str::to_string);
                Ok(PollView {
                    status,
                    video_url,
                    seconds: None,
                    progress: None,
                    size: None,
                    error_code: None,
                    error_message: None,
                })
            }
            Self::Volcengine => {
                // `ContentGenerationTask { status, content.video_url,
                // error {code, message}, duration, … }` per the official SDK.
                let status = map_ark_status(
                    v.get("status")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| upstream_decode("task response has no `status`"))?,
                );
                let seconds = v
                    .get("duration")
                    .and_then(|d| d.as_u64())
                    .map(|d| d.to_string());
                Ok(PollView {
                    status,
                    video_url: v
                        .get("content")
                        .and_then(|c| nonempty_str(c.get("video_url")))
                        .map(str::to_string),
                    seconds,
                    progress: None,
                    size: None,
                    error_code: v
                        .get("error")
                        .and_then(|e| nonempty_str(e.get("code")))
                        .map(str::to_string),
                    error_message: v
                        .get("error")
                        .and_then(|e| nonempty_str(e.get("message")))
                        .map(str::to_string),
                })
            }
            Self::Runway => {
                // `TaskRetrieveResponse { status, output: [url, …],
                // failure, failureCode }` per the official SDK
                // (`types/task_retrieve_response.py`). `output` is a bare
                // array of signed URLs, present only on SUCCEEDED — take
                // the first for the 302. Failure detail is the human
                // `failure` string + machine `failureCode` (camelCase wire
                // alias). No per-task duration is reported on the wire.
                let status = map_runway_status(
                    v.get("status")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| upstream_decode("task response has no `status`"))?,
                );
                let video_url = v
                    .get("output")
                    .and_then(|o| o.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|first| first.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                Ok(PollView {
                    status,
                    video_url,
                    seconds: None,
                    // 0 to 1, reported while the task runs.
                    progress: v
                        .get("progress")
                        .and_then(|p| p.as_f64())
                        .map(|p| (p * 100.0).round().clamp(0.0, 100.0) as u32),
                    size: None,
                    error_code: nonempty_str(v.get("failureCode")).map(str::to_string),
                    error_message: nonempty_str(v.get("failure")).map(str::to_string),
                })
            }
            Self::Openai => {
                // `Video { status, progress, seconds, size, error {code, message} }`
                // per the SDK (`openai-python` `types/video.py`). The job
                // object carries NO downloadable URL — the finished bytes come
                // from the separate `…/content` endpoint (Proxy delivery), so
                // `video_url` stays None. `progress` is a real 0–100 percentage
                // and is passed through (a provider that reports none gets a
                // binary 0/100 derived from status). `seconds` is a string on
                // the wire.
                let status = map_openai_status(
                    v.get("status")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| upstream_decode("task response has no `status`"))?,
                );
                let progress = v
                    .get("progress")
                    .and_then(|p| p.as_u64())
                    .map(|p| p.min(100) as u32);
                Ok(PollView {
                    status,
                    video_url: None,
                    seconds: nonempty_str(v.get("seconds")).map(str::to_string),
                    progress,
                    size: nonempty_str(v.get("size")).map(str::to_string),
                    error_code: v
                        .get("error")
                        .and_then(|e| nonempty_str(e.get("code")))
                        .map(str::to_string),
                    error_message: v
                        .get("error")
                        .and_then(|e| nonempty_str(e.get("message")))
                        .map(str::to_string),
                })
            }
        }
    }

    /// Decide how the content route delivers a **completed** task's video.
    ///
    /// - Signed-URL providers (Alibaba / Zhipu / Volcengine / Runway) return
    ///   [`ContentDelivery::Redirect`] carrying the poll-surfaced public URL —
    ///   the existing zero-bandwidth 302 path.
    /// - Proxy-delivery providers (OpenAI Sora; later Google-direct / Vertex
    ///   Veo, Azure Sora) return [`ContentDelivery::Proxy`] carrying the
    ///   provider's authenticated content endpoint. The job object exposes no
    ///   downloadable URL, so the gateway must fetch the bytes itself with the
    ///   provider credential and stream them back.
    ///
    /// The task id is charset-guarded before it is interpolated into the new
    /// content-proxy URL (the same guard `poll_task` applies before the poll
    /// URL) so an attacker-suppliable decoded id can never smuggle path
    /// segments into the upstream request.
    ///
    /// `variant` is which rendition the caller asks for, OpenAI's `video`,
    /// `thumbnail` or `spritesheet`; the upstream judges the value.
    fn content_delivery(
        self,
        base: &str,
        task_id: &str,
        poll: &PollView,
        variant: Option<&str>,
    ) -> Result<ContentDelivery, ProxyError> {
        match self {
            Self::Openai => {
                crate::jobs::require_safe_upstream_id(task_id)?;
                let mut url = crate::dispatch::build_openai_url(
                    base,
                    &format!("{OPENAI_VIDEOS_PATH}/{task_id}/content"),
                );
                if let Some(variant) = variant {
                    let query = url::form_urlencoded::Serializer::new(String::new())
                        .append_pair("variant", variant)
                        .finish();
                    url = format!("{url}?{query}");
                }
                Ok(ContentDelivery::Proxy { url })
            }
            _ => {
                let video_url = poll.video_url.as_deref().ok_or_else(|| {
                    ProxyError::Bridge(aisix_gateway::BridgeError::UpstreamDecode(
                        "completed task has no video URL".into(),
                    ))
                })?;
                Ok(ContentDelivery::Redirect(video_url.to_string()))
            }
        }
    }
}

/// How the content route delivers a completed task's finished video.
enum ContentDelivery {
    /// 302 to a signed, credential-free provider URL (existing path).
    Redirect(String),
    /// Gateway-mediated download: GET the provider's authenticated content
    /// endpoint with the provider credential and stream the bytes back to the
    /// caller with constant memory. The credential never reaches the client.
    Proxy { url: String },
}

/// A non-empty string field, if present.
fn nonempty_str(v: Option<&serde_json::Value>) -> Option<&str> {
    v.and_then(|v| v.as_str()).filter(|s| !s.is_empty())
}

/// The envelope of a non-2xx: OpenAI's, or the top-level `{code, message}`
/// DashScope answers with instead, or Runway's `{error, issues, reason}`, whose
/// `error` alone does not say which field is wrong. Any other shape's text is
/// the shared reader's, and carries no code.
fn video_error_view(body: &[u8]) -> Option<aisix_gateway::UpstreamErrorView> {
    if let Some(view) = aisix_provider_openai::parse_openai_error_envelope(body) {
        return Some(view);
    }
    let top: serde_json::Value = serde_json::from_slice(body).ok()?;
    if let Some(view) = runway_error_view(&top) {
        return Some(view);
    }
    Some(aisix_gateway::UpstreamErrorView {
        code: Some(nonempty_str(top.get("code"))?.to_string()),
        ..Default::default()
    })
}

/// <https://docs.dev.runwayml.com/errors/troubleshooting/>: each issue is
/// `{path: [..], message}`.
fn runway_error_view(top: &serde_json::Value) -> Option<aisix_gateway::UpstreamErrorView> {
    let error = nonempty_str(top.get("error"))?;
    let issues: Vec<String> = top
        .get("issues")
        .and_then(|i| i.as_array())
        .into_iter()
        .flatten()
        .filter_map(|issue| {
            let message = nonempty_str(issue.get("message"))?;
            let path: Vec<String> = issue
                .get("path")
                .and_then(|p| p.as_array())
                .into_iter()
                .flatten()
                .map(|seg| seg.as_str().map_or_else(|| seg.to_string(), str::to_string))
                .collect();
            Some(if path.is_empty() {
                message.to_string()
            } else {
                format!("{}: {message}", path.join("."))
            })
        })
        .collect();
    let reason = nonempty_str(top.get("reason"));
    if issues.is_empty() && reason.is_none() {
        return None;
    }
    let message = if issues.is_empty() {
        error.to_string()
    } else {
        format!("{error}: {}", issues.join("; "))
    };
    Some(aisix_gateway::UpstreamErrorView {
        message: Some(message),
        code: reason.map(str::to_string),
        ..Default::default()
    })
}

// ─────────────────────── resolved dispatch target ───────────────────────

/// Everything the three handlers need after resolving a Model for the
/// videos surface: entry identity for telemetry, PK credential, base URL.
struct VideoTarget {
    model_entry: std::sync::Arc<aisix_core::ResourceEntry<aisix_core::Model>>,
    pk_id: String,
    provider: VideoProvider,
    provider_label: String,
    base_url: String,
    secret: String,
    /// The ProviderKey's connection overrides, resolved with the target so
    /// every round-trip on this surface (submit, poll, content fetch)
    /// dials the endpoint the same way.
    conn: Option<aisix_core::models::provider_key::UpstreamConnection>,
    /// The ProviderKey's rendered `default_headers`, resolved once when the
    /// target is resolved so every round-trip on this surface (submit,
    /// poll, content fetch) sends the same set (AISIX-Cloud#1112).
    extra_headers: Vec<(axum::http::HeaderName, axum::http::HeaderValue)>,
    /// The client headers this ProviderKey's `forward_client_headers`
    /// admits, resolved from the same inbound request and reused on the
    /// same round-trips (AISIX-Cloud#1167). Kept beside `extra_headers`
    /// because it OVERWRITES its slots while `extra_headers` merges with
    /// skip-if-present — a forwarded credential is meant to displace the
    /// gateway's own.
    forwarded_client: aisix_gateway::ForwardedClientHeaders,
}

impl VideoTarget {
    fn display_name(&self) -> &str {
        &self.model_entry.value.display_name
    }
}

/// A provider `/v1/videos` has no mapping for, and what the 501 says about it.
struct UnsupportedProvider(String);

impl UnsupportedProvider {
    fn into_success(
        self,
        model_id: String,
        applied_guardrails: Vec<AppliedGuardrail>,
        monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    ) -> CreateSuccess {
        CreateSuccess {
            response: not_implemented_response(self.0.clone()),
            provider: "unknown".into(),
            model_id,
            provider_key_id: String::new(),
            applied_guardrails,
            monitor_hits,
            upstream_called: false,
            unsupported: Some(self.0),
        }
    }
}

/// Shared resolve → ACL → IP-allowlist → provider gate for a Model on the
/// videos surface. `acl_name` is the name the caller's key is checked
/// against (the requested alias on submit, the stored display name on the
/// GET routes).
fn resolve_video_target(
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_entry: std::sync::Arc<aisix_core::ResourceEntry<aisix_core::Model>>,
    acl_name: &str,
    client_ctx: &ClientContext,
) -> Result<Result<VideoTarget, UnsupportedProvider>, ProxyError> {
    if !auth.key().can_access(snapshot, acl_name) {
        return Err(ProxyError::ModelForbidden(acl_name.to_string()));
    }
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;

    let provider = crate::dispatch::require_provider(&model_entry.value)?.to_string();
    // Providers outside the mapped set get a typed 501 so callers can
    // tell "wrong provider" from "wrong request" (folded to 404 on the
    // GET routes by resolve_get_target). MiniMax (Files-API fetch
    // indirection) is the tracked Phase 2 follow-up.
    let Some(video_provider) = VideoProvider::from_provider(&provider) else {
        return Ok(Err(UnsupportedProvider(format!(
            "provider {provider:?} is not yet supported on /v1/videos"
        ))));
    };

    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, &model_entry.value)?;
    // Of the mapped vendors only OpenAI has a built-in default api_base (the
    // same one the chat path uses) — an openai video Model with no `api_base`
    // falls back to it. The other four express regional endpoints, so their
    // ProviderKey must carry `api_base`; a missing one surfaces the standard
    // error.
    let base_url = match crate::dispatch::resolve_base_url(&pk_entry.value) {
        Ok(b) => b,
        Err(_) if video_provider == VideoProvider::Openai => {
            aisix_provider_openai::OPENAI_DEFAULT_BASE.to_string()
        }
        Err(e) => return Err(e),
    };
    let secret = crate::dispatch::require_api_key(&pk_entry.value, &model_entry.value)?.to_string();

    let header_ctx = crate::dispatch::upstream_header_ctx(
        &pk_entry.value,
        &pk_entry.id,
        &model_entry.value,
        &model_entry.id,
        client_ctx,
    );
    let forwarded_client = aisix_gateway::ForwardedClientHeaders::resolve(&header_ctx);
    let extra_headers = aisix_gateway::resolve_default_headers(&header_ctx);
    Ok(Ok(VideoTarget {
        pk_id: pk_entry.id.to_string(),
        conn: pk_entry.value.upstream_connection(),
        provider: video_provider,
        provider_label: provider.to_ascii_lowercase(),
        base_url,
        secret,
        model_entry,
        extra_headers,
        forwarded_client,
    }))
}

// ─────────────────────── upstream plumbing ───────────────────────

struct VideoFollowup<'a> {
    state: &'a ProxyState,
    snapshot: &'a AisixSnapshot,
    auth: &'a AuthenticatedKey,
    model_tags: &'a aisix_core::Tags,
    provider_key: Option<Arc<ResourceEntry<ProviderKey>>>,
    budget: crate::budget::BudgetGate,
}

impl<'a> VideoFollowup<'a> {
    fn new(
        state: &'a ProxyState,
        snapshot: &'a AisixSnapshot,
        auth: &'a AuthenticatedKey,
        target: &'a VideoTarget,
    ) -> Self {
        let provider_key = if target.forwarded_client.brings_credential() {
            None
        } else {
            snapshot.provider_keys.get_by_id(&target.pk_id)
        };
        Self {
            state,
            snapshot,
            auth,
            model_tags: &target.model_entry.value.tags,
            provider_key,
            budget: crate::budget::gate(state, snapshot),
        }
    }

    async fn reserve_attempt(&self) -> Result<aisix_ratelimit::MultiReservation, ProxyError> {
        crate::quota::reserve_credential_attempt(
            self.state,
            self.snapshot,
            self.auth,
            self.provider_key.as_deref(),
            Some(self.model_tags),
        )
        .await
    }
}

/// One follow-up round-trip's `aisix_deployment_*` sample; the submit is
/// counted by its routing loop instead.
fn note_deployment(
    state: &ProxyState,
    target: &VideoTarget,
    outcome: Result<u16, &aisix_gateway::BridgeError>,
) {
    let status = match outcome {
        Ok(status) => status,
        Err(e) if e.reached_upstream() => e.http_status(),
        Err(_) => return,
    };
    crate::attempt::RoutingTelemetry::record_deployment(state, &target.model_entry.id, status);
}

/// Whether a failed round-trip may be replayed (same target or, on the
/// submit, the next target of a Model Group).
///
/// The submit POST creates a PAID generation task, so a failure after the
/// upstream answered 2xx (a body-read or parse failure — `UpstreamDecode`)
/// must not be replayed: the task exists upstream, its id
/// was in the lost body, and a retry would start a second one the caller
/// also can't see. Send-phase transport failures stay retryable for POST
/// too — whether the request arrived is unknowable, and the provider SDKs
/// make the same call for their own paid generation POSTs. GETs (poll /
/// content URL) retry everything.
fn retry_permit(method: &reqwest::Method, e: &aisix_gateway::BridgeError) -> bool {
    method == reqwest::Method::GET
        || !matches!(
            e,
            aisix_gateway::BridgeError::UpstreamDecode(_)
                | aisix_gateway::BridgeError::UpstreamBodyUnread { .. }
        )
}

/// One provider HTTP round-trip: Bearer auth (all three vendors),
/// provider-specific submit headers, the given E2E timeout, cooldown
/// accounting on transport failures (parity with jobs / passthrough,
/// #701). Non-2xx responses map to `BridgeError::UpstreamStatus` as a bridge
/// reads chat's. `note` stays per attempt (see rerank.rs).
fn provider_call_once<'a>(
    state: &'a ProxyState,
    target: &'a VideoTarget,
    method: reqwest::Method,
    url: &str,
    body: Option<bytes::Bytes>,
    request_id: &str,
    timeout: Option<Duration>,
) -> impl std::future::Future<Output = Result<serde_json::Value, aisix_gateway::BridgeError>> + 'a {
    let client = crate::http_client::client_for(target.conn.as_ref());
    let note = move |e: aisix_gateway::BridgeError| {
        crate::cooldown::note_failure(
            &state.runtime_status,
            &target.model_entry.id,
            target.model_entry.value.cooldown.as_ref(),
            e,
        )
    };
    // Gateway-owned headers go into the map first; the operator /
    // client set is merged on top and skips any name already there.
    // `RequestBuilder::header` APPENDS on a repeat name, so building
    // the map is what keeps a colliding operator header from putting
    // two values of e.g. `x-aisix-request-id` on the wire.
    let mut headers = axum::http::HeaderMap::new();
    if let Ok(v) = header::HeaderValue::from_str(&format!("Bearer {}", target.secret)) {
        headers.insert(header::AUTHORIZATION, v);
    }
    if let Ok(v) = header::HeaderValue::from_str(request_id) {
        headers.insert(header::HeaderName::from_static("x-aisix-request-id"), v);
    }
    if body.is_some() {
        headers.insert(
            header::CONTENT_TYPE,
            header::HeaderValue::from_static("application/json"),
        );
    }
    // A provider header required on every call (submit and poll) — e.g.
    // Runway's mandatory `X-Runway-Version`. Applied unconditionally,
    // before the submit-only body/header block below.
    if let Some((name, value)) = target.provider.all_request_header() {
        if let (Ok(n), Ok(v)) = (
            name.parse::<header::HeaderName>(),
            header::HeaderValue::from_str(value),
        ) {
            headers.insert(n, v);
        }
    }
    if target.provider.submit_headers_async() && body.is_some() {
        // DashScope requires the async-mode header — it rejects
        // synchronous video-synthesis calls outright.
        headers.insert(
            header::HeaderName::from_static("x-dashscope-async"),
            header::HeaderValue::from_static("enable"),
        );
    }
    for (name, value) in &target.extra_headers {
        if !headers.contains_key(name) {
            headers.insert(name.clone(), value.clone());
        }
    }
    // Last, and overwriting — see the field's doc comment.
    target.forwarded_client.apply(&mut headers, "authorization");
    target.forwarded_client.note_auth_source();

    let replayable = method == reqwest::Method::GET;
    let mut builder = client.request(method, url).headers(headers);
    if let Some(b) = body {
        builder = builder.body(b);
    }
    if let Some(d) = timeout {
        builder = builder.timeout(d);
    }
    async move {
        let started = Instant::now();
        let resp = builder
            .send()
            .await
            .map_err(|e| note(crate::dispatch::reqwest_error_to_bridge(&e, started)))?;
        let resp = aisix_gateway::tap_upstream_response(resp);
        if !resp.status().is_success() {
            return Err(note(
                aisix_gateway::upstream_status_parsed_from_response(
                    resp,
                    aisix_gateway::UpstreamWire::OpenAI,
                    video_error_view,
                )
                .await,
            ));
        }
        let bytes = aisix_gateway::upstream_body(resp).await.map_err(|e| {
            // A submit whose answer was cut short has created its task.
            note(if replayable {
                aisix_gateway::upstream_body_read_error(&e, started)
            } else {
                aisix_gateway::upstream_body_lost(&e)
            })
        })?;

        serde_json::from_slice(&bytes).map_err(|e| {
            aisix_gateway::BridgeError::UpstreamDecode(format!(
                "invalid task response from upstream: {e}"
            ))
        })
    }
}

/// Poll the provider task for a decoded video id and reduce it to the
/// unified view. Both GET routes are exempt from model layers and
/// reserve the caller's layers once (AISIX-Cloud#1118 decision 3).
async fn poll_task(
    gate: &VideoFollowup<'_>,
    target: &VideoTarget,
    task_id: &str,
    request_id: &str,
) -> Result<PollView, ProxyError> {
    let state = gate.state;
    let request_reservation =
        crate::quota::enforce_credential_request(state, gate.snapshot, gate.auth).await?;
    if let Err(error) = gate
        .budget
        .check_provider_key(&target.pk_id)
        .and_then(|()| crate::jobs::require_safe_upstream_id(task_id))
    {
        request_reservation.refund().await;
        return Err(error);
    }
    let url = target.provider.poll_url(&target.base_url, task_id);
    let timeout =
        crate::routing::effective_timeouts(&target.model_entry.value, None, state.default_timeouts)
            .request;
    let initial = match gate.reserve_attempt().await {
        Ok(reservation) => reservation,
        Err(error) => {
            request_reservation.refund().await;
            return Err(error);
        }
    };
    let mut first_attempt = Some(initial);
    let result =
        crate::routing::retrying_dispatch(state, &target.model_entry.value, "/v1/videos", || {
            let first = first_attempt.take();
            let url = &url;
            async move {
                let _reservation = match first {
                    Some(reservation) => reservation,
                    None => match gate.reserve_attempt().await {
                        Ok(reservation) => reservation,
                        Err(error) => return Ok(Err(error)),
                    },
                };
                let result = provider_call_once(
                    state,
                    target,
                    reqwest::Method::GET,
                    url,
                    None,
                    request_id,
                    timeout,
                )
                .await;
                note_deployment(state, target, result.as_ref().map(|_| 200));
                result.map(Ok)
            }
        })
        .await;
    request_reservation
        .commit_tokens(aisix_ratelimit::TokenCharge::NONE)
        .await;
    let value = result.map_err(ProxyError::Bridge)??;
    target.provider.parse_poll(&value)
}

/// Stream a Proxy-delivery provider's authenticated content endpoint back to
/// the caller with **constant memory**.
///
/// The gateway issues `GET <url>` with the provider bearer injected (the same
/// credential the submit used; it never reaches the client), then — crucially
/// — checks the upstream status BEFORE constructing any streaming body: a
/// non-2xx (403 expired/not-ready, 404, …) is read as a small body, mapped to
/// a typed [`ProxyError`], and returned as a JSON error envelope. It must
/// never be streamed back to the client labelled `video/mp4`.
///
/// On success, reqwest's chunked byte stream is bridged straight into an axum
/// streaming body (`reqwest::Response::bytes_stream()` → per-chunk read-timeout
/// wrapper → `axum::body::Body::from_stream`) — the whole file is never
/// buffered in memory (the explicit differentiator from gateways that read the
/// entire file before returning it). Connect and per-chunk reads are bounded by
/// the model's streaming budget via the same `#554` wrappers the raw
/// passthroughs use, so a slow/stalling upstream fails over or truncates
/// instead of hanging forever. Upstream `Content-Type` and `Content-Length`
/// (when present) are relayed and a download `Content-Disposition` is set.
async fn proxy_content(
    gate: &VideoFollowup<'_>,
    target: &VideoTarget,
    url: &str,
    request_id: &str,
) -> Result<Response, ProxyError> {
    let reservation = gate.reserve_attempt().await?;
    let state = gate.state;
    let client = crate::http_client::client_for(target.conn.as_ref());
    // Same map-then-merge shape as `provider_call_once` — see the comment there
    // on why the gateway-owned names cannot be appended to.
    let mut headers = axum::http::HeaderMap::new();
    if let Ok(v) = header::HeaderValue::from_str(&format!("Bearer {}", target.secret)) {
        headers.insert(header::AUTHORIZATION, v);
    }
    if let Ok(v) = header::HeaderValue::from_str(request_id) {
        headers.insert(header::HeaderName::from_static("x-aisix-request-id"), v);
    }
    // A provider header required on every call (e.g. Runway's version header) —
    // future-proofs Proxy mode for such vendors; a no-op for OpenAI.
    if let Some((name, value)) = target.provider.all_request_header() {
        if let (Ok(n), Ok(v)) = (
            name.parse::<header::HeaderName>(),
            header::HeaderValue::from_str(value),
        ) {
            headers.insert(n, v);
        }
    }
    for (name, value) in &target.extra_headers {
        if !headers.contains_key(name) {
            headers.insert(name.clone(), value.clone());
        }
    }
    // Last, and overwriting — see the field's doc comment.
    target.forwarded_client.apply(&mut headers, "authorization");

    let builder = client.get(url).headers(headers);

    let stream_budget =
        crate::routing::effective_timeouts(&target.model_entry.value, None, state.default_timeouts)
            .stream;
    let started = Instant::now();
    let note = |e: aisix_gateway::BridgeError| {
        crate::cooldown::note_failure(
            &state.runtime_status,
            &target.model_entry.id,
            target.model_entry.value.cooldown.as_ref(),
            e,
        )
    };
    let resp = crate::stream_timeout::send_with_deadline(builder, stream_budget, started)
        .await
        .inspect_err(|e| note_deployment(state, target, Err(e)))
        .map_err(&note)
        .map_err(ProxyError::Bridge)?;

    let status = resp.status();
    note_deployment(state, target, Ok(status.as_u16()));
    if !status.is_success() {
        // Status checked BEFORE any body is constructed: an expired /
        // not-ready content URL must surface as a typed error envelope, never
        // as a truncated `video/mp4` stream. The read is bounded by the same
        // per-request budget so a non-2xx upstream that then stalls its error
        // body cannot hang the handler (the success path is already bounded
        // per-chunk; this closes the error branch).
        let err = aisix_gateway::upstream_error_within(stream_budget, resp, |resp| {
            aisix_gateway::upstream_status_parsed_from_response(
                resp,
                aisix_gateway::UpstreamWire::OpenAI,
                video_error_view,
            )
        })
        .await;
        return Err(ProxyError::Bridge(note(err)));
    }

    // Relay the upstream content headers before consuming the response into a
    // byte stream. A `206` answers a `Range` the ProviderKey forwards, and
    // says nothing without its range. reqwest strips `Content-Length` when it
    // transparently decompresses, so it is relayed only when the upstream
    // sent it.
    let mut relayed = axum::http::HeaderMap::new();
    for name in [
        header::CONTENT_TYPE,
        header::CONTENT_LENGTH,
        header::CONTENT_RANGE,
        header::ACCEPT_RANGES,
        header::ETAG,
        header::LAST_MODIFIED,
    ] {
        if let Some(value) = resp.headers().get(&name) {
            relayed.insert(name, value.clone());
        }
    }
    let content_type = relayed
        .entry(header::CONTENT_TYPE)
        .or_insert(axum::http::HeaderValue::from_static("video/mp4"));
    // A thumbnail or spritesheet is no `video.mp4`.
    let is_image = content_type.as_bytes().starts_with(b"image/");
    if !is_image {
        relayed.insert(
            header::CONTENT_DISPOSITION,
            axum::http::HeaderValue::from_static("attachment; filename=\"video.mp4\""),
        );
    }
    let expected_len = relayed
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());

    let stalled = crate::stream_timeout::ReadTimeoutSignal::default();
    let chunks = crate::stream_timeout::with_read_timeout_bytes(
        aisix_gateway::upstream_body_stream(resp),
        stream_budget,
        stalled.clone(),
    );
    let stream_hold = reservation.into_stream_hold();
    let chunks = async_stream::stream! {
        let _hold = stream_hold;
        futures::pin_mut!(chunks);
        while let Some(chunk) = chunks.next().await {
            yield chunk;
        }
    };
    let model = target.display_name().to_string();
    let model_id = target.model_entry.id.clone();
    let state_c = state.clone();
    let body = crate::audio::relay_bytes(chunks, stalled, expected_len, None, move |outcome| {
        if let Some(failure) = outcome.failure {
            failure.count_against(&state_c, &model_id, started);
            tracing::warn!(
                model = %model,
                error = %failure.error_message,
                "video download ended early",
            );
        }
    });
    let mut response = Response::new(axum::body::Body::from_stream(body));
    *response.status_mut() = status;
    *response.headers_mut() = relayed;
    Ok(response)
}

/// Build the poll-shaped [`VideoObject`] from the unified task view.
fn video_object_from_poll(video_id: &str, model: &str, poll: &PollView) -> VideoObject {
    let error = (poll.status == "failed").then(|| VideoErrorObject {
        code: poll
            .error_code
            .clone()
            .unwrap_or_else(|| "video_generation_failed".into()),
        message: poll
            .error_message
            .clone()
            .unwrap_or_else(|| "video generation failed".into()),
    });
    VideoObject {
        id: video_id.to_string(),
        object: "video",
        model: model.to_string(),
        status: poll.status,
        // Pass through a provider-reported granular percentage;
        // otherwise fall back to the binary 0/100 derived from status.
        progress: poll
            .progress
            .unwrap_or(if poll.status == "completed" { 100 } else { 0 }),
        created_at: 0,
        seconds: poll.seconds.clone(),
        size: poll.size.clone(),
        error,
    }
}

// ─────────────────────── shared handler tail ───────────────────────

/// Success/error tail shared by the three handlers: access log + bounded
/// request metrics. The `model` metric label is the RESOLVED display
/// name (or the fixed `unresolved` sentinel) — never raw caller input,
/// which would let a caller explode metric cardinality (#451).
struct Telemetry<'a> {
    state: &'a ProxyState,
    method: &'static str,
    path: String,
    /// The `endpoint` metric label — the same collapsed route template
    /// `normalize_endpoint_label` produces, so the request families agree
    /// with `aisix_proxy_in_flight_requests`. Coarser than `path`, which
    /// keeps `/content` distinct for the access log.
    endpoint: &'static str,
    auth: &'a AuthenticatedKey,
    request_id: String,
    started: Instant,
    /// The content route's proxied delivery relays an open-ended body after
    /// this tail runs, so its access-log `duration` is measured to the end
    /// of that relay.
    duration_spans_body: bool,
}

impl Telemetry<'_> {
    fn finish(&self, status: u16, provider: &str, model_label: &str, error: Option<&ProxyError>) {
        self.finish_routed(
            status,
            provider,
            model_label,
            error,
            &crate::attempt::RoutingTelemetry::default(),
        );
    }

    /// A failure before the request had a target. `model` is the row it got
    /// as far as, if any; a video id itself is caller-controlled text and
    /// never a label.
    fn finish_without_target(&self, err: ProxyError, model: Option<&str>) -> Response {
        self.finish(
            err.status().as_u16(),
            "unknown",
            model.unwrap_or(crate::usage_attr::UNRESOLVED_MODEL_LABEL),
            Some(&err),
        );
        err.into_response()
    }

    /// [`Self::finish`] for the submit, whose dispatch can fail over to
    /// another Model Group target: the access log carries its routing
    /// summary, the request series its `is_fallback`.
    fn finish_routed(
        &self,
        status: u16,
        provider: &str,
        model_label: &str,
        error: Option<&ProxyError>,
        routing: &crate::attempt::RoutingTelemetry,
    ) {
        let elapsed = self.started.elapsed();
        let error_source = error.map_or_else(
            // A direct model's unsupported-provider 501 records no attempt.
            || {
                if status >= 400 {
                    aisix_obs::ErrorSource::Aisix
                } else {
                    crate::attempt::answered_error_source(false, routing)
                }
            },
            crate::attempt::error_source,
        );
        let (error_kind, error) = match error {
            Some(e) => {
                let (kind, msg) = crate::attempt::access_log_error(e);
                (Some(kind), Some(msg))
            }
            None => (None, None),
        };
        // AISIX-Cloud#1325: this tail never took `upstream_model` or the
        // ProviderKey pair, and its error sites pass `provider: "unknown"`.
        // All three come off the request's attribution cell, which the
        // dispatch filled when it selected the target — so a failed video
        // job is attributable to the same key its successes are.
        let snap = self.state.snapshot.load();
        let attributed = crate::attribution::current().unwrap_or_default();
        let last_target = crate::request_metrics::LastTarget::new(&snap, &attributed);
        let provider = if provider == "unknown" {
            last_target.provider()
        } else {
            provider
        };
        let log_target = crate::attribution::AccessLogTarget::current();
        let summary = routing.access_log_summary();
        let line = AccessLog {
            method: self.method,
            path: &self.path,
            status,
            latency: elapsed,
            duration: elapsed,
            provider: Some(provider).filter(|p| !p.is_empty()),
            model: Some(model_label),
            upstream_model: log_target.upstream_model(),
            provider_key_id: log_target.provider_key_id(),
            api_key_id: Some(&self.auth.entry.id),
            prompt_tokens: None,
            completion_tokens: None,
            total_tokens: None,
            request_id: &self.request_id,
            // The provider's video-job id is a handle to a resource the
            // caller keeps polling, not this call's response-object id;
            // recording it here would repeat one id across every poll of the
            // same job (AISIX-Cloud#1289). It already reaches the caller as
            // the job's own `id`.
            provider_request_id: None,
            served_by_model: summary.served_by_model,
            routing_attempt_count: summary.attempt_count,
            routing_fallback_count: summary.fallback_count,
            error_kind,
            error: error.as_deref(),
            mcp: None,
            cache: None,
            request_body_bytes: None,
            response_body_bytes: None,
        };
        if self.duration_spans_body {
            crate::attribution::emit_access_log_spanning_body(line, self.started);
        } else {
            crate::attribution::emit_access_log(line);
        }
        let caller = crate::request_metrics::Caller::new(self.auth);
        let upstream = crate::request_metrics::Upstream {
            provider,
            ..last_target.upstream(model_label, false, routing.fallback_count() > 0)
        };
        if self.duration_spans_body {
            crate::request_metrics::record_spanning_body(
                self.state,
                self.endpoint,
                caller,
                upstream,
                status,
                error_source,
                self.started,
            );
        } else {
            crate::request_metrics::record(
                self.state,
                self.endpoint,
                caller,
                upstream,
                status,
                error_source,
                elapsed,
            );
        }
    }
}

// ─────────────────────────── POST /v1/videos ───────────────────────────

pub async fn create_video(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    body: Result<Json<VideoCreateBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    let telemetry = Telemetry {
        state: &state,
        method: "POST",
        path: "/v1/videos".to_string(),
        endpoint: "/v1/videos",
        auth: &auth,
        request_id: client.request_id.clone(),
        started,
        duration_spans_body: false,
    };
    let body = match body {
        Ok(Json(b)) => b,
        Err(rej) => {
            // Same discriminate-then-map convention as embeddings (#401):
            // a missing `model`/`prompt` must be a 400 OpenAI-shaped
            // invalid_request_error, not axum's stock 422.
            let err =
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes);
            return telemetry.finish_without_target(err, None);
        }
    };
    let model_name = body.model.clone();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    // See `embeddings`: filled inside `dispatch_create` so the failure
    // branch — where a guardrail block lands — stamps the enforced hits
    // too (AISIX-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch_create(
        &state,
        &snapshot,
        &auth,
        body,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let status = success.response.status().as_u16();
            // The same label a failed submit gets: a wildcard Model accepts
            // unbounded alias strings, and raw caller input in the `model`
            // label is the #451 cardinality failure.
            let model_label = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            telemetry.finish_routed(
                status,
                &success.provider,
                model_label.as_ref(),
                None,
                &routing,
            );
            // One zero-token event per attempt that failed first (#655).
            // The route's own 501 is the terminal event below.
            let superseded = crate::usage_attr::split_route_refusal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::VIDEO_GENERATION,
                &client.request_id,
                &model_name,
                &auth.entry.id,
                &client,
                &success.applied_guardrails,
                superseded,
                false,
                false,
                &audit,
            );
            // One zero-token UsageEvent per accepted submit — visible in
            // /logs and the budget ledger like every other endpoint.
            // Per-second cost is computed control-plane-side once the
            // per-second cost schema lands (AISIX-Cloud#1118 decision 2);
            // token fields stay zero. The 501 unsupported-provider branch,
            // which made no upstream call, emits too.
            {
                emit_submit_usage_event(
                    &state,
                    &snapshot,
                    &client,
                    &auth.entry.id,
                    &success.model_id,
                    &model_name,
                    &success.provider_key_id,
                    &success.applied_guardrails,
                    success.monitor_hits.clone(),
                    status,
                    started.elapsed(),
                    &audit,
                    routing.attempts.last(),
                    success.upstream_called,
                    success.unsupported.as_deref(),
                );
            }
            success.response
        }
        Err(err) => {
            let status = err.status().as_u16();
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            telemetry.finish_routed(
                status,
                "unknown",
                metric_model.as_ref(),
                Some(&err),
                &routing,
            );
            // #655 parity: failed submits surface in Logs as zero-token
            // events instead of vanishing.
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            crate::usage_attr::note_client_error(&snapshot, &err);
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::VIDEO_GENERATION,
                &client.request_id,
                &model_name,
                &auth.entry.id,
                &client,
                &crate::usage_attr::applied_guardrails(&audit),
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                &audit,
            );
            // A failure no attempt answers for — pre-dispatch, or after the
            // winner — is one zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::VIDEO_GENERATION,
                    "openai",
                    &client.request_id,
                    &model_name,
                    &auth.entry.id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    err.is_guardrail_block(),
                    &client,
                    crate::usage_attr::applied_guardrails(&audit),
                    crate::usage_attr::enforced_hits(&audit),
                    crate::usage_attr::monitor_hits(&audit),
                    crate::usage_attr::guardrail_scores(&audit),
                    crate::usage_attr::bypass_reason(&audit),
                );
            }
            err.into_response()
        }
    }
}

struct CreateSuccess {
    response: Response,
    provider: String,
    model_id: String,
    provider_key_id: String,
    applied_guardrails: Vec<AppliedGuardrail>,
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// `false` on the 501 unsupported-provider branch: no upstream call
    /// happened, so its usage event exports no upstream span.
    upstream_called: bool,
    /// The 501's text, which names that row's failure.
    unsupported: Option<String>,
}

async fn dispatch_create(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    body: VideoCreateBody,
    client: &ClientContext,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
    routing_out: &mut crate::attempt::RoutingTelemetry,
) -> Result<CreateSuccess, ProxyError> {
    crate::usage_attr::note_failure_request(snapshot, || {
        serde_json::to_string(&body).unwrap_or_default()
    });
    // Before anything is submitted: a task whose id cannot be signed could
    // never be polled.
    let signer = crate::job_ids::IdSigner::resolve(state, snapshot)?;
    let model_entry = crate::model_resolve::resolve_model(snapshot, &body.model)
        .ok_or_else(|| ProxyError::ModelNotFound(body.model.clone()))?;
    let model_id = model_entry.id.to_string();

    // Validate the unified params before any upstream work.
    let seconds = body
        .seconds
        .as_ref()
        .map(SecondsField::as_secs)
        .transpose()?;
    if body.prompt.trim().is_empty() {
        return Err(ProxyError::InvalidRequest(
            "`prompt` must not be empty".into(),
        ));
    }

    // The caller-addressed entry's own gates run once, before guardrails.
    // A direct model is also its own only target, so its provider gate
    // (the 501 for an unmapped vendor) answers here too, before the request
    // is screened or burns a rate-limit slot; a Model Group's targets are
    // gated one by one in the dispatch below.
    if model_entry.value.routing.is_none() {
        if let Err(unsupported) =
            resolve_video_target(snapshot, auth, model_entry.clone(), &body.model, client)?
        {
            return Ok(unsupported.into_success(model_id, Vec::new(), Vec::new()));
        }
    } else {
        if !auth.key().can_access(snapshot, &body.model) {
            return Err(ProxyError::ModelForbidden(body.model.clone()));
        }
        crate::dispatch::check_ip_access(&model_entry.value, &client.source_ip)?;
    }

    // Input guardrail chain over the prompt — same resolution as chat /
    // embeddings, run BEFORE the rate-limit reservation so a policy
    // block doesn't burn an RPM slot (#542).
    let guardrail_ctx = aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        model_tags: Some(&model_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.resolve_guardrails(&guardrail_ctx);
    let applied_guardrails = resolved_chain.applied().to_vec();
    *audit_out = resolved_chain.audit_log();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    if !resolved_chain.is_empty() {
        let chat = aisix_gateway::ChatFormat::new(
            &body.model,
            vec![aisix_gateway::ChatMessage::user(body.prompt.clone())],
        );
        let (verdict, hits) =
            aisix_guardrails::Guardrail::check_input_unmaskable_observed(&resolved_chain, &chat)
                .await;
        monitor_hits.extend(hits);
        if let aisix_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            // Matched-pattern detail stays in ops logs only (#153).
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %body.model,
                reason = %reason,
                "guardrail blocked /v1/videos request",
            );
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            ));
        }
    }

    // Model-level rate limiting — the submit is a full typed endpoint
    // (AISIX-Cloud#1118 decision 3; the #1116 shape).
    let model_rl =
        crate::quota::ModelRateLimit::from_model(&body.model, &model_entry.id, &model_entry.value);
    let mut reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // A Model Group walks its targets (AISIX-Cloud#1111). The video id then
    // names the target that accepted the task, so the GET routes poll the
    // provider that holds it; the ACL they re-run is against the name the
    // caller addressed (the group), exactly as here.
    enum Submitted {
        Accepted(Box<VideoTarget>, serde_json::Value),
        Unsupported(UnsupportedProvider),
    }
    *routing_out = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client.trace.clone());
    let dispatched = crate::routing::dispatch_with_failover(
        state,
        snapshot,
        auth,
        &mut reservation,
        client,
        crate::dispatch::CredentialSurface::Bearer,
        &body.model,
        &model_entry,
        routing_out,
        |e| retry_permit(&reqwest::Method::POST, e),
        |submitted: &Submitted| {
            matches!(submitted, Submitted::Unsupported(_))
                .then(|| "provider is not yet supported on /v1/videos".to_string())
        },
        |attempt, timeouts| {
            let (body, revision) = (&body, model_entry.revision);
            async move {
                let entry = std::sync::Arc::new(aisix_core::ResourceEntry::new(
                    attempt.id,
                    attempt.model,
                    revision,
                ));
                let target = match resolve_video_target(snapshot, auth, entry, &body.model, client)?
                {
                    Ok(t) => t,
                    Err(unsupported) => return Ok(Submitted::Unsupported(unsupported)),
                };
                let upstream_model =
                    crate::dispatch::require_upstream_model(&target.model_entry.value)?.to_string();
                let submit_body = aisix_gateway::json_body(&target.provider.submit_body(
                    &upstream_model,
                    &body.prompt,
                    seconds,
                    body.size.as_deref(),
                )?)
                .expect("a serde_json::Value always serializes");
                let url = target.provider.submit_url(&target.base_url);
                let resp = provider_call_once(
                    state,
                    &target,
                    reqwest::Method::POST,
                    &url,
                    Some(submit_body),
                    &client.request_id,
                    timeouts.request,
                )
                .await
                .map_err(ProxyError::Bridge)?;
                Ok(Submitted::Accepted(Box::new(target), resp))
            }
        },
    )
    .await;
    let mut reservation = reservation;
    let submitted = match dispatched {
        Ok(d) => {
            if let Some(member) = d.member_reservation {
                reservation.merge(member);
            }
            d.value
        }
        Err(e) => {
            reservation
                .commit_tokens(aisix_ratelimit::TokenCharge::NONE)
                .await;
            return Err(e);
        }
    };
    // Zero tokens on the videos surface — commit releases the
    // concurrency permit and finalises RPM.
    reservation
        .commit_tokens(aisix_ratelimit::TokenCharge::NONE)
        .await;
    let (target, resp) = match submitted {
        Submitted::Accepted(target, resp) => (*target, resp),
        Submitted::Unsupported(unsupported) => {
            return Ok(unsupported.into_success(model_id, applied_guardrails, monitor_hits));
        }
    };

    state
        .health
        .record_success(&target.model_entry.value.display_name);
    state.runtime_status.mark_healthy(&target.model_entry.id);

    let submit = target.provider.parse_submit(&resp)?;

    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let video = VideoObject {
        id: signer.sign_video_id(
            &target.model_entry.id,
            &crate::job_ids::JobModel {
                name: body.model.clone(),
                id: Some(model_id),
            },
            &submit.task_id,
            &crate::job_ids::Owner::of(auth),
        ),
        object: "video",
        // Echo the caller's requested model name, like every other
        // typed endpoint (wildcard aliases included).
        model: body.model.clone(),
        status: submit.status,
        progress: if submit.status == "completed" { 100 } else { 0 },
        created_at,
        seconds: seconds.map(|s| s.to_string()),
        size: body.size.clone(),
        error: None,
    };

    Ok(CreateSuccess {
        response: Json(video).into_response(),
        provider: target.provider_label.clone(),
        // The target that accepted the task — the one pricing resolves
        // against, which for a Model Group is not the group itself.
        model_id: target.model_entry.id.to_string(),
        provider_key_id: target.pk_id.clone(),
        applied_guardrails,
        monitor_hits,
        upstream_called: true,
        unsupported: None,
    })
}

// ─────────────────────────── GET routes ───────────────────────────

/// Decode + resolve the target for a GET route. 404 for ids this gateway
/// could not have minted (undecodable, or naming a Model entry that no
/// longer exists in the snapshot).
///
/// The key ACL runs against the REQUESTED ALIAS carried inside the id —
/// the identical check the submit performed — so wildcard-alias journeys
/// (Model `wan/*`, key allowlisted for `wan/turbo`) can poll their own
/// tasks. A model renamed since is taken under its present name, found by the
/// id recorded beside the alias. An id from an earlier release records none:
/// once neither the row nor a group answers to its alias, a key that may use
/// the row under its present name keeps its tasks. Two deliberate 404 folds close a disclosure oracle on guessed
/// entry UUIDs: an ACL denial and the unsupported-provider case both
/// surface as `video_not_found`, because a 403 (which would echo a model
/// identity) or a 501 (which reveals the entry exists and names its
/// provider family) would let a caller probe the Model table by minting
/// crafted ids. The submit path keeps its distinct 403/501 — there the
/// caller already knows the model name they asked for, so there is
/// nothing to disclose.
///
/// Returns the resolved target, the provider-side task id, and the model
/// name the CALLER addressed at submit time, or that model's present name.
/// That last one is NOT the row's
/// `display_name`: a wildcard row serves many caller-minted names, and the
/// client-facing `model` echoes the one the caller used. Telemetry labels
/// use [`followup_label`].
fn resolve_get_target(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    video_id: &str,
    client_ctx: &ClientContext,
) -> Result<(VideoTarget, String, String), GetTargetFailure> {
    let not_found = || GetTargetFailure {
        err: ProxyError::VideoNotFound(video_id.to_string()),
        model: None,
    };
    let signer = crate::job_ids::IdSigner::resolve(state, snapshot)
        .map_err(|err| GetTargetFailure { err, model: None })?;
    // Another key's id, an unsigned one and a forged one all read as an id
    // this gateway never minted.
    let (entry_id, addressed, task_id) = signer
        .open_video_for(video_id, auth)
        .ok_or_else(not_found)?;
    let alias = match addressed.id.and_then(|id| snapshot.models.get_by_id(&id)) {
        Some(entry) if !crate::model_resolve::row_serves_name(&entry.value, &addressed.name) => {
            entry.value.display_name.clone()
        }
        _ => addressed.name,
    };
    let model_entry = snapshot.models.get_by_id(&entry_id).ok_or_else(not_found)?;
    let display_name = model_entry.value.display_name.clone();
    let renamed = !crate::model_resolve::row_serves_name(&model_entry.value, &alias)
        && !group_routes_to(snapshot, &alias, &display_name);
    let addressed = if renamed && !auth.key().can_access(snapshot, &alias) {
        &display_name
    } else {
        &alias
    };
    match resolve_video_target(snapshot, auth, model_entry, addressed, client_ctx) {
        Ok(Ok(target)) => Ok((target, task_id, alias)),
        // Unsupported provider → uniform 404 (oracle fold, see above).
        Ok(Err(_)) => Err(not_found()),
        // ACL denial → uniform 404 (oracle fold, see above).
        Err(ProxyError::ModelForbidden(_)) => Err(not_found()),
        Err(err) => Err(GetTargetFailure {
            err,
            model: Some(followup_label(snapshot, &alias, &display_name).to_string()),
        }),
    }
}

/// The model a follow-up's telemetry names: the Model Group the task was
/// submitted through, as its submit was labelled, else the row that holds it.
fn followup_label<'a>(
    snapshot: &aisix_core::AisixSnapshot,
    alias: &'a str,
    display_name: &'a str,
) -> &'a str {
    if group_routes_to(snapshot, alias, display_name) {
        alias
    } else {
        display_name
    }
}

/// Why a follow-up route has no target, and the model its telemetry names:
/// `None` for the outcomes answered as a uniform 404, so an id probing a
/// row the caller cannot use does not count as that row's traffic.
struct GetTargetFailure {
    err: ProxyError,
    model: Option<String>,
}

/// Whether `group` names a Model Group with `target` among its targets.
fn group_routes_to(snapshot: &aisix_core::AisixSnapshot, group: &str, target: &str) -> bool {
    snapshot.models.get_by_name(group).is_some_and(|entry| {
        entry
            .value
            .routing
            .as_ref()
            .is_some_and(|r| r.targets.iter().any(|t| t.model_ref(snapshot) == target))
    })
}

/// Polls a video job. Deliberately emits no usage event: polling a job is
/// not a recorded request (see `usage_attr::emit_usage`).
pub async fn get_video(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    AisixPath(video_id): AisixPath<String>,
) -> Response {
    let telemetry = Telemetry {
        state: &state,
        method: "GET",
        path: "/v1/videos/:id".to_string(),
        endpoint: "/v1/videos/:id",
        auth: &auth,
        request_id: client.request_id.clone(),
        started: crate::attribution::request_started(),
        duration_spans_body: false,
    };
    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    let (target, task_id, requested_alias) =
        match resolve_get_target(&state, &snapshot, &auth, &video_id, &client) {
            Ok(resolved) => resolved,
            Err(failure) => {
                return telemetry.finish_without_target(failure.err, failure.model.as_deref())
            }
        };

    let result: Result<Response, ProxyError> = async {
        let gate = VideoFollowup::new(&state, &snapshot, &auth, &target);
        let poll = poll_task(&gate, &target, &task_id, &client.request_id).await?;
        // Echo the name the caller submitted under, not the row's own — the
        // two differ for a wildcard row, and the submit response already
        // echoed the caller's (`model_echo`). But that name is decoded from a
        // CLIENT-SUPPLIED id, so echo it only when this row would actually
        // serve it: a forged id, or one left behind by a row renamed since
        // submit, falls back to the row's own name rather than being handed
        // back as though the gateway had attested it. A task submitted
        // through a Model Group is held by one of its targets, and the name
        // the caller submitted under is the group's.
        let echoed =
            if crate::model_resolve::row_serves_name(&target.model_entry.value, &requested_alias)
                || group_routes_to(&snapshot, &requested_alias, target.display_name())
            {
                requested_alias.as_str()
            } else {
                target.display_name()
            };
        let video = video_object_from_poll(&video_id, echoed, &poll);
        Ok(Json(video).into_response())
    }
    .await;

    let provider = &target.provider_label;
    let model_label = followup_label(&snapshot, &requested_alias, target.display_name());
    match result {
        Ok(resp) => {
            telemetry.finish(resp.status().as_u16(), provider, model_label, None);
            resp
        }
        Err(err) => {
            telemetry.finish(err.status().as_u16(), provider, model_label, Some(&err));
            err.into_response()
        }
    }
}

/// Retrieves a finished video. Deliberately emits no usage event, like
/// [`get_video`].
pub async fn video_content(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
    AisixPath(video_id): AisixPath<String>,
) -> Response {
    let mut telemetry = Telemetry {
        state: &state,
        method: "GET",
        path: "/v1/videos/:id/content".to_string(),
        // Collapsed with the metadata route, matching how
        // `normalize_endpoint_label` treats `/v1/files/:id/content`.
        endpoint: "/v1/videos/:id",
        auth: &auth,
        request_id: client.request_id.clone(),
        started: crate::attribution::request_started(),
        // Set below for the proxied delivery only: a redirect or an error
        // envelope is not a relay, and a slow reader must not stretch its
        // duration.
        duration_spans_body: false,
    };
    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    let (target, task_id, requested_alias) =
        match resolve_get_target(&state, &snapshot, &auth, &video_id, &client) {
            Ok(resolved) => resolved,
            Err(failure) => {
                return telemetry.finish_without_target(failure.err, failure.model.as_deref())
            }
        };

    let result: Result<(Response, bool), ProxyError> = async {
        let gate = VideoFollowup::new(&state, &snapshot, &auth, &target);
        let poll = poll_task(&gate, &target, &task_id, &client.request_id).await?;

        let mut relays_body = false;
        let response = match poll.status {
            // A completed task is delivered per the provider's content mode
            // (AISIX-Cloud#1118, content-proxy design):
            //   Redirect — 302 to a signed, credential-free provider URL
            //              (Alibaba / Zhipu / Volcengine / Runway), zero
            //              relay bandwidth.
            //   Proxy    — the gateway fetches the provider's authenticated
            //              content endpoint with the provider credential and
            //              streams the bytes back with constant memory
            //              (OpenAI Sora; later Google-direct / Vertex Veo).
            "completed" => {
                match target.provider.content_delivery(
                    &target.base_url,
                    &task_id,
                    &poll,
                    params.get("variant").map(String::as_str),
                )? {
                    ContentDelivery::Redirect(video_url) => {
                        // The redirect target is provider-supplied: require a
                        // well-formed absolute http(s) URL so a malformed or
                        // exotic-scheme value (javascript:, file:, data:) can
                        // never ride the Location header to the caller. The
                        // host itself remains operator-trusted upstream
                        // infrastructure — the gateway never fetches the URL.
                        let parsed = url::Url::parse(&video_url)
                            .ok()
                            .filter(|u| matches!(u.scheme(), "http" | "https"))
                            .ok_or_else(|| {
                                ProxyError::Bridge(aisix_gateway::BridgeError::UpstreamDecode(
                                    "completed task has a malformed or non-http video URL".into(),
                                ))
                            })?;
                        let location =
                            axum::http::HeaderValue::from_str(parsed.as_str()).map_err(|_| {
                                ProxyError::Bridge(aisix_gateway::BridgeError::UpstreamDecode(
                                    "completed task has a malformed video URL".into(),
                                ))
                            })?;
                        let mut resp = StatusCode::FOUND.into_response();
                        resp.headers_mut().insert(header::LOCATION, location);
                        resp
                    }
                    ContentDelivery::Proxy { url } => {
                        relays_body = true;
                        proxy_content(&gate, &target, &url, &client.request_id).await?
                    }
                }
            }
            "failed" => {
                let detail = poll
                    .error_message
                    .clone()
                    .or_else(|| poll.error_code.clone())
                    .unwrap_or_else(|| "video generation failed".into());
                return Err(ProxyError::InvalidRequest(format!(
                    "video generation failed: {detail}"
                )));
            }
            // queued / in_progress — not downloadable yet. 400
            // invalid_request_error is the closest fit in the existing
            // taxonomy; the message tells the caller to keep polling.
            other => {
                return Err(ProxyError::InvalidRequest(format!(
                    "video is not ready for download (status: {other}); poll \
                     GET /v1/videos/{{video_id}} until status is \"completed\""
                )));
            }
        };
        Ok((response, relays_body))
    }
    .await;

    let provider = &target.provider_label;
    let model_label = followup_label(&snapshot, &requested_alias, target.display_name());
    match result {
        Ok((resp, relays_body)) => {
            telemetry.duration_spans_body = relays_body;
            telemetry.finish(resp.status().as_u16(), provider, model_label, None);
            resp
        }
        Err(err) => {
            telemetry.finish(err.status().as_u16(), provider, model_label, Some(&err));
            err.into_response()
        }
    }
}

// ─────────────────────── telemetry plumbing ───────────────────────

/// One zero-token UsageEvent per accepted submit — the passthrough /
/// jobs shape (#699) with the resolved Model attributed and the
/// guardrail observability fields the chat family carries. Token fields
/// stay zero: video billing is duration-based and priced control-plane-
/// side once the per-second cost schema lands (AISIX-Cloud#1118
/// decision 2).
#[allow(clippy::too_many_arguments)]
fn emit_submit_usage_event(
    state: &ProxyState,
    // The request's snapshot, loaded once by the handler (#941).
    snap: &aisix_core::AisixSnapshot,
    client: &ClientContext,
    api_key_id: &str,
    model_id: &str,
    requested_model: &str,
    provider_key_id: &str,
    applied_guardrails: &[AppliedGuardrail],
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    status_code: u16,
    elapsed: Duration,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330).
    audit: &crate::usage_attr::GuardrailAudit,
    // The attempt that answered (#655).
    winner: Option<&crate::attempt::AttemptRecord>,
    // Whether the submit reached an upstream; the route's own 501 did not.
    dispatched: bool,
    // The route's own 501, in the wording it answered with.
    unsupported: Option<&str>,
) {
    let mut event = UsageEvent {
        request_id: client.request_id.clone(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: model_id.to_string(),
        api_key_id: api_key_id.to_string(),
        requested_model: requested_model.to_string(),
        status_code,
        // Narrowed to the winning attempt's own latency below
        // (`apply_winning_attempt`) once a failover put earlier attempts
        // in front of it; they emitted their own events.
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        inbound_protocol: "openai".to_string(),
        applied_guardrails: applied_guardrails.to_vec(),
        guardrail_monitor_hits,
        guardrail_enforced_hits: crate::usage_attr::enforced_hits(audit),
        guardrail_scores: crate::usage_attr::guardrail_scores(audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(audit),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        ..Default::default()
    };
    let pk = crate::usage_attr::ResolvedPk::resolve(snap, provider_key_id);
    crate::usage_attr::apply_pk_telemetry(&mut event, &pk);
    crate::usage_attr::apply_winning_attempt(&mut event, winner);
    if let Some(message) = unsupported {
        event.error_class = "config".to_string();
        event.error_message = message.to_string();
    }
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    crate::usage_attr::report_findings(&mut event, true, audit);
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    // Only the submission meters: the two GET routes poll and download a job
    // this event already accounted for, so `video_generation` counts video
    // work rather than polling traffic (AISIX-Cloud#1461).
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::VIDEO_GENERATION,
        event,
        crate::usage_attr::usage_attribution(&usage_model, &pk),
        None,
        client.trace.as_ref(),
        /* terminal */ true,
        dispatched,
    );
}

#[cfg(test)]
mod tests {
    const VIDEO_TEST_SECRET: &str = "videos-unit-test-signing-secret-0123456789";

    /// A video id the gateway would have handed key `k-1`.
    fn encode_video_id(model_entry_id: &str, alias: &str, task_id: &str) -> String {
        crate::job_ids::IdSigner::new(VIDEO_TEST_SECRET.as_bytes()).sign_video_id(
            model_entry_id,
            &crate::job_ids::JobModel {
                name: alias.into(),
                id: None,
            },
            task_id,
            &crate::job_ids::Owner {
                key_id: "k-1".into(),
                team_id: None,
                jwt: None,
            },
        )
    }

    fn decode_video_id(id: &str) -> Option<(String, String, String)> {
        crate::job_ids::IdSigner::new(VIDEO_TEST_SECRET.as_bytes())
            .open_video(id)
            .map(|(entry, model, task, _)| (entry, model.name, task))
    }

    use super::*;

    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use axum::body::to_bytes;
    use axum::http::Request;
    use std::sync::Arc;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    // ───────────────────────── pure-function tests ─────────────────────────

    #[test]
    fn response_body_read_failure_allows_a_poll_retry_but_not_a_resubmission() {
        let error = aisix_gateway::BridgeError::UpstreamBodyUnread {
            status: None,
            decode_error: "error decoding response body".into(),
            reason: "connection closed before the response finished".into(),
        };
        assert!(retry_permit(&reqwest::Method::GET, &error));
        assert!(!retry_permit(&reqwest::Method::POST, &error));
    }

    #[test]
    fn task_status_mapping_table() {
        // The full mapping pinned by AISIX-Cloud#1118: PENDING→queued,
        // RUNNING→in_progress, SUCCEEDED→completed, FAILED/CANCELED/
        // UNKNOWN→failed. Unrecognised provider strings also collapse
        // to failed instead of leaking provider taxonomy.
        assert_eq!(map_task_status("PENDING"), "queued");
        assert_eq!(map_task_status("RUNNING"), "in_progress");
        assert_eq!(map_task_status("SUCCEEDED"), "completed");
        assert_eq!(map_task_status("FAILED"), "failed");
        assert_eq!(map_task_status("CANCELED"), "failed");
        assert_eq!(map_task_status("UNKNOWN"), "failed");
        assert_eq!(map_task_status("SOMETHING_NEW"), "failed");
    }

    #[test]
    fn provider_roots_strip_known_api_base_suffixes() {
        use VideoProvider::*;
        // DashScope: the OpenAI-compatible base operators paste from
        // chat examples, plus native versioned roots.
        assert_eq!(
            Alibaba.root("https://dashscope.aliyuncs.com/compatible-mode/v1"),
            "https://dashscope.aliyuncs.com"
        );
        assert_eq!(
            Alibaba.root("https://dashscope.aliyuncs.com/compatible-mode/v1/"),
            "https://dashscope.aliyuncs.com"
        );
        assert_eq!(
            Alibaba.root("https://dashscope.aliyuncs.com/api/v1"),
            "https://dashscope.aliyuncs.com"
        );
        assert_eq!(
            Alibaba.root("https://dashscope.aliyuncs.com/v1"),
            "https://dashscope.aliyuncs.com"
        );
        // Bare host is untouched; only ONE suffix is stripped.
        assert_eq!(
            Alibaba.root("https://dashscope.aliyuncs.com"),
            "https://dashscope.aliyuncs.com"
        );
        assert_eq!(
            Alibaba.root("https://host/api/v1/api/v1"),
            "https://host/api/v1"
        );

        // Zhipu: the CP catalog pre-fills the /api/paas/v4 base.
        assert_eq!(
            Zhipu.root("https://open.bigmodel.cn/api/paas/v4"),
            "https://open.bigmodel.cn"
        );
        assert_eq!(
            Zhipu.root("https://open.bigmodel.cn/api/paas/v4/"),
            "https://open.bigmodel.cn"
        );
        assert_eq!(
            Zhipu.root("https://open.bigmodel.cn"),
            "https://open.bigmodel.cn"
        );

        // Ark: the common base carries /api/v3.
        assert_eq!(
            Volcengine.root("https://ark.cn-beijing.volces.com/api/v3"),
            "https://ark.cn-beijing.volces.com"
        );
        assert_eq!(
            Volcengine.root("https://ark.cn-beijing.volces.com"),
            "https://ark.cn-beijing.volces.com"
        );

        // Runway: documented base is the bare host — no version suffix is
        // stripped (the `/v1` belongs to the path); only a trailing slash
        // is trimmed.
        assert_eq!(
            Runway.root("https://api.dev.runwayml.com"),
            "https://api.dev.runwayml.com"
        );
        assert_eq!(
            Runway.root("https://api.dev.runwayml.com/"),
            "https://api.dev.runwayml.com"
        );
    }

    #[test]
    fn provider_urls_compose_root_and_documented_paths() {
        use VideoProvider::*;
        assert_eq!(
            Zhipu.submit_url("https://open.bigmodel.cn/api/paas/v4"),
            "https://open.bigmodel.cn/api/paas/v4/videos/generations"
        );
        assert_eq!(
            Zhipu.poll_url("https://open.bigmodel.cn/api/paas/v4", "t-1"),
            "https://open.bigmodel.cn/api/paas/v4/async-result/t-1"
        );
        assert_eq!(
            Volcengine.submit_url("https://ark.cn-beijing.volces.com/api/v3"),
            "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
        );
        assert_eq!(
            Volcengine.poll_url("https://ark.cn-beijing.volces.com/api/v3", "cgt-1"),
            "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks/cgt-1"
        );
        assert_eq!(
            Runway.submit_url("https://api.dev.runwayml.com"),
            "https://api.dev.runwayml.com/v1/text_to_video"
        );
        assert_eq!(
            Runway.poll_url("https://api.dev.runwayml.com", "t-r1"),
            "https://api.dev.runwayml.com/v1/tasks/t-r1"
        );
    }

    #[test]
    fn zhipu_status_mapping_table() {
        assert_eq!(map_zhipu_status("PROCESSING"), "in_progress");
        assert_eq!(map_zhipu_status("SUCCESS"), "completed");
        assert_eq!(map_zhipu_status("FAIL"), "failed");
        assert_eq!(map_zhipu_status("SOMETHING_NEW"), "failed");
    }

    #[test]
    fn ark_status_mapping_table() {
        assert_eq!(map_ark_status("queued"), "queued");
        assert_eq!(map_ark_status("running"), "in_progress");
        assert_eq!(map_ark_status("succeeded"), "completed");
        assert_eq!(map_ark_status("failed"), "failed");
        assert_eq!(map_ark_status("cancelled"), "failed");
        assert_eq!(map_ark_status("expired"), "failed");
    }

    #[test]
    fn runway_status_mapping_table() {
        // The six documented states (official SDK discriminated union):
        // PENDING/THROTTLED are both pre-run → queued.
        assert_eq!(map_runway_status("PENDING"), "queued");
        assert_eq!(map_runway_status("THROTTLED"), "queued");
        assert_eq!(map_runway_status("RUNNING"), "in_progress");
        assert_eq!(map_runway_status("SUCCEEDED"), "completed");
        assert_eq!(map_runway_status("FAILED"), "failed");
        assert_eq!(map_runway_status("CANCELLED"), "failed");
        assert_eq!(map_runway_status("SOMETHING_NEW"), "failed");
    }

    #[test]
    fn runway_ratio_maps_size_by_separator_swap() {
        // WIDTHxHEIGHT → WIDTH:HEIGHT (the 2024-11-06 `ratio` spelling).
        assert_eq!(map_runway_ratio("1280x720").unwrap(), "1280:720");
        assert_eq!(map_runway_ratio("1920x1080").unwrap(), "1920:1080");
        // Malformed values fail fast, identically to the other providers.
        for bad in [
            "1280*720", "1280:720", "1280", "x720", "1280x", "12a0x720", "",
        ] {
            assert!(
                map_runway_ratio(bad).is_err(),
                "ratio {bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn runway_submit_body_maps_prompt_duration_and_ratio() {
        let body = runway_submit_body("gen4.5", "a cat", Some(5), Some("1280x720")).unwrap();
        assert_eq!(body["model"], "gen4.5");
        // The wire field is `promptText`, not `prompt`.
        assert_eq!(body["promptText"], "a cat");
        assert!(body.get("prompt").is_none());
        assert_eq!(body["duration"], 5);
        assert_eq!(body["ratio"], "1280:720");

        // Unset params are omitted (Runway requires `ratio` for several
        // models, so the provider — not the gateway — decides the default).
        let body = runway_submit_body("gen4.5", "a cat", None, None).unwrap();
        assert!(body.get("duration").is_none());
        assert!(body.get("ratio").is_none());

        // A malformed size still fails fast before any upstream call.
        assert!(runway_submit_body("gen4.5", "a cat", None, Some("bogus")).is_err());
    }

    #[test]
    fn zhipu_submit_body_maps_duration_and_size_verbatim() {
        let body = zhipu_submit_body("cogvideox-3", "a cat", Some(10), Some("1920x1080")).unwrap();
        assert_eq!(body["model"], "cogvideox-3");
        assert_eq!(body["prompt"], "a cat");
        assert_eq!(body["duration"], 10);
        // The provider documents the unified WIDTHxHEIGHT spelling — no rewrite.
        assert_eq!(body["size"], "1920x1080");

        let body = zhipu_submit_body("cogvideox-3", "a cat", None, None).unwrap();
        assert!(body.get("duration").is_none());
        assert!(body.get("size").is_none());
    }

    #[test]
    fn ark_submit_body_maps_duration_and_drops_size() {
        let body = ark_submit_body("seedance-pro", "a cat", Some(5), Some("1280x720")).unwrap();
        assert_eq!(body["model"], "seedance-pro");
        assert_eq!(body["content"][0]["type"], "text");
        assert_eq!(body["content"][0]["text"], "a cat");
        assert_eq!(body["duration"], 5);
        // No explicit-dimension field exists upstream — `size` must not
        // be forwarded under any invented name.
        assert!(body.get("size").is_none());
        assert!(body.get("resolution").is_none());
        assert!(body.get("ratio").is_none());

        // A malformed size still fails fast, identically across providers.
        assert!(ark_submit_body("seedance-pro", "a cat", None, Some("bogus")).is_err());
    }

    #[test]
    fn submit_param_mapping() {
        // seconds → parameters.duration, size WIDTHxHEIGHT → size WIDTH*HEIGHT.
        let body = dashscope_submit_body("wan-x", "a cat", Some(8), Some("1280x720")).unwrap();
        assert_eq!(body["model"], "wan-x");
        assert_eq!(body["input"]["prompt"], "a cat");
        assert_eq!(body["parameters"]["duration"], 8);
        assert_eq!(body["parameters"]["size"], "1280*720");

        // Unset params are omitted entirely — no empty `parameters` object.
        let body = dashscope_submit_body("wan-x", "a cat", None, None).unwrap();
        assert!(body.get("parameters").is_none());

        // Partial: only duration.
        let body = dashscope_submit_body("wan-x", "a cat", Some(5), None).unwrap();
        assert_eq!(body["parameters"]["duration"], 5);
        assert!(body["parameters"].get("size").is_none());
    }

    #[test]
    fn size_validation_rejects_malformed_values() {
        assert!(map_size("1280x720").is_ok());
        for bad in [
            "1280*720",
            "1280",
            "x720",
            "1280x",
            "12a0x720",
            "1280x720x1",
            "",
        ] {
            assert!(map_size(bad).is_err(), "size {bad:?} must be rejected");
        }
    }

    #[test]
    fn seconds_field_accepts_string_and_int() {
        assert_eq!(SecondsField::Int(8).as_secs().unwrap(), 8);
        assert_eq!(SecondsField::Str("12".into()).as_secs().unwrap(), 12);
        assert!(SecondsField::Str("abc".into()).as_secs().is_err());
        assert!(SecondsField::Int(0).as_secs().is_err());
        assert!(SecondsField::Str("-4".into()).as_secs().is_err());
    }

    // ───────────────────────── handler tests ─────────────────────────

    fn cfg() -> ProxyConfig {
        ProxyConfig {
            addr: "127.0.0.1:0".into(),
            request_body_limit_bytes: 1_048_576,
            real_ip: Default::default(),
            request_id: Default::default(),
            url_rewrites: Vec::new(),
            expose_debug_headers: false,
            tls: None,
            listeners: Vec::new(),
            workers: None,
            max_connections_per_worker: 2048,
        }
    }

    const PK_ID: &str = "22222222-2222-2222-2222-222222222222";
    const MODEL_ID: &str = "m-video-1";

    fn model_entry_json(name: &str, provider: &str, extra: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "{provider}",
                "model_name": "wan-upstream",
                "provider_key_id": "{PK_ID}"
                {extra}
            }}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(MODEL_ID, m, 1)
    }

    fn new_snap(api_base: &str, provider: &str, model_extra: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        let pk_json = format!(
            r#"{{"display_name":"ali-up","api_key":"sk-up","api_base":"{api_base}","provider":"{provider}"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        snap.models
            .insert(model_entry_json("my-video", provider, model_extra));
        let key: ApiKey = serde_json::from_str(
            r#"{"key_hash": "8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891", "allowed_models": ["*"]}"#,
        )
        .unwrap();
        snap.apikeys.insert(ResourceEntry::new("k-1", key, 1));
        snap
    }

    fn build_app(snap: AisixSnapshot) -> axum::Router {
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_id_signing_key(Some(VIDEO_TEST_SECRET.to_string().into())),
        )
    }

    fn post_videos(body: serde_json::Value) -> Request<axum::body::Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/videos")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    fn get_uri(uri: &str) -> Request<axum::body::Body> {
        Request::builder()
            .method("GET")
            .uri(uri)
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap()
    }

    async fn body_json(resp: axum::response::Response) -> serde_json::Value {
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn pending_submit_response() -> serde_json::Value {
        serde_json::json!({
            "output": {"task_id": "task-123", "task_status": "PENDING"},
            "request_id": "req-1"
        })
    }

    #[tokio::test]
    async fn submit_happy_path_returns_video_object_and_maps_upstream_wire() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(pending_submit_response()))
            .expect(1)
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "alibaba", ""));
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({
                "model": "my-video",
                "prompt": "a cardboard city at night",
                "seconds": "8",
                "size": "1280x720"
            })),
        )
        .await
        .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["object"], "video");
        assert_eq!(v["status"], "queued");
        // The caller's requested model name echoes back, not the
        // upstream `model_name`.
        assert_eq!(v["model"], "my-video");
        assert_eq!(v["progress"], 0);
        assert!(v["created_at"].as_i64().unwrap() > 0);
        assert_eq!(v["seconds"], "8");
        assert_eq!(v["size"], "1280x720");
        assert!(v["error"].is_null() || v.get("error").is_none());
        // The id decodes to (model entry id, upstream task id).
        let id = v["id"].as_str().unwrap();
        assert_eq!(
            decode_video_id(id),
            Some((
                MODEL_ID.to_string(),
                "my-video".to_string(),
                "task-123".to_string()
            ))
        );

        // Upstream wire shape: async header + DashScope envelope with
        // the resolved upstream model id and mapped parameters.
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        let req = &received[0];
        assert_eq!(
            req.headers
                .get("x-dashscope-async")
                .map(|v| v.to_str().unwrap()),
            Some("enable")
        );
        let wire: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(wire["model"], "wan-upstream");
        assert_eq!(wire["input"]["prompt"], "a cardboard city at night");
        assert_eq!(wire["parameters"]["duration"], 8);
        assert_eq!(wire["parameters"]["size"], "1280*720");
    }

    /// A submit whose upstream returned 200 with an unparseable body must
    /// NOT be replayed: the paid task committed upstream — only its id was
    /// lost — and a retry would start a second one the caller also can't
    /// see. The `.expect(1)` is the assertion.
    #[tokio::test]
    async fn submit_decode_failure_is_not_replayed() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json"))
            .expect(1)
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "alibaba", ""));
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({
                "model": "my-video",
                "prompt": "a cardboard city at night"
            })),
        )
        .await
        .unwrap();

        // The caller gets the failure; the task upstream ran once.
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    /// A transient 5xx on submit IS retried (send it again is the whole
    /// point of the budget — no response committed, LiteLLM/OpenAI SDK
    /// retry their own paid generation POSTs the same way), and the
    /// second attempt recovers the request.
    #[tokio::test]
    async fn submit_transient_5xx_is_retried_then_succeeds() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded"))
            .up_to_n_times(1)
            .with_priority(1)
            .expect(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(pending_submit_response()))
            .with_priority(2)
            .expect(1)
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "alibaba", ""));
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({
                "model": "my-video",
                "prompt": "a cardboard city at night"
            })),
        )
        .await
        .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
    }

    /// A submit whose retry WON at the attempt level and then failed to
    /// parse: the failed first attempt has its row, and the request's
    /// terminal error row must follow it rather than repeat index 0 — the
    /// control plane counts a request by its one `attempt_index = 0` row.
    #[tokio::test]
    async fn failure_after_a_retried_winner_keeps_one_index_zero_row() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded"))
            .up_to_n_times(1)
            .with_priority(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            // JSON, so the attempt itself succeeds; it names no task, so
            // the submit fails afterwards.
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"request_id": "r-1"})),
            )
            .with_priority(2)
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let handle = SnapshotHandle::new(new_snap(&upstream.uri(), "alibaba", ""));
        let app = crate::build_router(
            crate::ProxyState::new(handle, Arc::new(Hub::new()), &cfg())
                .without_cache()
                .with_id_signing_key(Some(VIDEO_TEST_SECRET.to_string().into()))
                .with_usage_sink(UsageSink::new(tx)),
        );
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({"model": "my-video", "prompt": "a city"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(upstream.received_requests().await.unwrap().len(), 2);

        let mut events = Vec::new();
        while let Ok(Some(ev)) =
            tokio::time::timeout(std::time::Duration::from_millis(300), rx.recv()).await
        {
            events.push(ev);
        }
        assert_eq!(events.len(), 2, "{events:?}");
        let indices: Vec<u32> = events.iter().map(|e| e.attempt_index).collect();
        assert_eq!(indices, vec![0, 1], "{events:?}");
        assert_eq!(events[0].attempt_kind, "initial");
        assert_eq!(events[1].status_code, 502);
    }

    #[tokio::test]
    async fn poll_maps_running_to_in_progress() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{DASHSCOPE_TASK_PATH}/task-123")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"task_id": "task-123", "task_status": "RUNNING"},
                "request_id": "req-2"
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "alibaba", ""));
        let id = encode_video_id(MODEL_ID, "my-video", "task-123");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["object"], "video");
        assert_eq!(v["status"], "in_progress");
        assert_eq!(v["id"], id);
        assert_eq!(v["progress"], 0);
    }

    #[tokio::test]
    async fn poll_failed_task_carries_error_object() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{DASHSCOPE_TASK_PATH}/task-bad")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {
                    "task_id": "task-bad",
                    "task_status": "FAILED",
                    "code": "InvalidParameter",
                    "message": "prompt rejected"
                },
                "request_id": "req-3"
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "alibaba", ""));
        let id = encode_video_id(MODEL_ID, "my-video", "task-bad");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["status"], "failed");
        assert_eq!(v["error"]["code"], "InvalidParameter");
        assert_eq!(v["error"]["message"], "prompt rejected");
    }

    #[tokio::test]
    async fn content_redirects_302_to_provider_url_when_completed() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{DASHSCOPE_TASK_PATH}/task-123")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {
                    "task_id": "task-123",
                    "task_status": "SUCCEEDED",
                    "video_url": "https://cdn.example.com/out.mp4?sig=abc"
                },
                "usage": {"duration": 8},
                "request_id": "req-4"
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "alibaba", ""));
        let id = encode_video_id(MODEL_ID, "my-video", "task-123");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}/content")))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::FOUND);
        assert_eq!(
            resp.headers().get(header::LOCATION).unwrap(),
            "https://cdn.example.com/out.mp4?sig=abc"
        );
    }

    #[tokio::test]
    async fn content_not_ready_returns_400_invalid_request() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{DASHSCOPE_TASK_PATH}/task-123")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"task_id": "task-123", "task_status": "RUNNING"},
                "request_id": "req-5"
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "alibaba", ""));
        let id = encode_video_id(MODEL_ID, "my-video", "task-123");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}/content")))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not ready"));
    }

    #[tokio::test]
    async fn unknown_video_id_returns_404() {
        let app = build_app(new_snap("http://unused", "alibaba", ""));
        // Undecodable id.
        let resp = tower::ServiceExt::oneshot(app, get_uri("/v1/videos/not-a-real-id"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "video_not_found");

        // Decodable id naming a Model entry that doesn't exist.
        let app = build_app(new_snap("http://unused", "alibaba", ""));
        let ghost = encode_video_id("no-such-entry", "my-video", "task-1");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{ghost}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    /// The route's own 501 still records the request, at zero tokens.
    #[tokio::test]
    async fn unsupported_provider_returns_501_not_implemented() {
        use aisix_obs::UsageSink;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = crate::build_router(
            crate::ProxyState::new(
                SnapshotHandle::new(new_snap("http://unused", "minimax", "")),
                Arc::new(Hub::new()),
                &cfg(),
            )
            .without_cache()
            .with_id_signing_key(Some(VIDEO_TEST_SECRET.to_string().into()))
            .with_usage_sink(UsageSink::new(tx)),
        );
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({"model": "my-video", "prompt": "hi"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "not_implemented");
        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("the 501 must emit its zero-token UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.status_code, 501);
        assert_eq!(ev.error_class, "config", "{ev:?}");
        assert_eq!(ev.error_message, v["error"]["message"], "{ev:?}");
        assert_eq!((ev.prompt_tokens, ev.completion_tokens), (0, 0));
    }

    #[tokio::test]
    async fn submit_missing_prompt_returns_400_openai_envelope() {
        // Missing required field → 400 invalid_request_error (the #401
        // discriminate-then-map convention), not axum's stock 422.
        let app = build_app(new_snap("http://unused", "alibaba", ""));
        let resp =
            tower::ServiceExt::oneshot(app, post_videos(serde_json::json!({"model": "my-video"})))
                .await
                .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn submit_unknown_model_returns_404() {
        let app = build_app(new_snap("http://unused", "alibaba", ""));
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({"model": "nonexistent", "prompt": "hi"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "model_not_found");
    }

    #[tokio::test]
    async fn input_guardrail_blocks_prompt_and_upstream_is_never_called() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(pending_submit_response()))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri(), "alibaba", "");
        let g: aisix_core::Guardrail = serde_json::from_str(
            r#"{"name":"test-block","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{"kind":"literal","value":"BLOCKME"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-1", g, 1));

        let app = build_app(snap);
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({"model": "my-video", "prompt": "please BLOCKME now"})),
        )
        .await
        .unwrap();

        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "content_filter");
        // The matched literal must not leak into the wire message (#153).
        assert!(!v["error"]["message"].as_str().unwrap().contains("BLOCKME"));
    }

    #[tokio::test]
    async fn submit_hits_model_rpm_cap_but_polling_stays_exempt() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(pending_submit_response()))
            .expect(1)
            .mount(&upstream)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("{DASHSCOPE_TASK_PATH}/task-123")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"task_id": "task-123", "task_status": "RUNNING"},
                "request_id": "req-6"
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri(), "alibaba", r#", "rate_limit": {"rpm": 1}"#);
        let app = build_app(snap);
        let submit = serde_json::json!({"model": "my-video", "prompt": "hi"});

        // First submit consumes the model's single rpm slot.
        let first = tower::ServiceExt::oneshot(app.clone(), post_videos(submit.clone()))
            .await
            .unwrap();
        assert_eq!(first.status(), StatusCode::OK);
        let id = body_json(first).await["id"].as_str().unwrap().to_string();

        // Second submit inside the window → 429 with Retry-After; the
        // `.expect(1)` on the submit mock proves it never reached the
        // upstream.
        let second = tower::ServiceExt::oneshot(app.clone(), post_videos(submit))
            .await
            .unwrap();
        assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(second.headers().get("retry-after").is_some());
        let v = body_json(second).await;
        assert_eq!(v["error"]["type"], "rate_limit_exceeded");

        // Polling the submitted task is NOT gated by the exhausted
        // model bucket (AISIX-Cloud#1118 decision 3).
        for _ in 0..3 {
            let poll =
                tower::ServiceExt::oneshot(app.clone(), get_uri(&format!("/v1/videos/{id}")))
                    .await
                    .unwrap();
            assert_eq!(poll.status(), StatusCode::OK);
        }
    }

    #[tokio::test]
    async fn upstream_4xx_maps_to_error_envelope() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
                "code": "InvalidParameter",
                "message": "duration out of range",
                "request_id": "req-7"
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "alibaba", ""));
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({"model": "my-video", "prompt": "hi", "seconds": 999})),
        )
        .await
        .unwrap();

        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v = body_json(resp).await;
        assert_eq!(
            v["error"],
            serde_json::json!({
                "message": "duration out of range",
                "type": "upstream_error",
                "code": "InvalidParameter",
            })
        );
    }

    /// HIGH-1 (PR #811 audit): a GET on an id that resolves to a
    /// non-serving state must record the fixed `unresolved` metric
    /// label — never the caller-controlled video id, which would let an
    /// authenticated caller explode Prometheus cardinality by minting
    /// random ids against a known entry UUID.
    #[tokio::test]
    async fn get_error_paths_record_unresolved_metric_label_not_the_raw_id() {
        // A known entry UUID with a non-alibaba provider: pre-fix this
        // hit the unsupported-provider branch and recorded the raw id.
        let snap = new_snap("http://unused", "minimax", "");
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_id_signing_key(Some(VIDEO_TEST_SECRET.to_string().into()));
        let metrics = state.metrics.clone();
        let app = crate::build_router(state);

        let id = encode_video_id(MODEL_ID, "my-video", "task-zzz");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        // MED-3 fold: unsupported provider on a GET is a uniform 404.
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        let rendered = metrics.render();
        assert!(
            rendered.contains(&format!(
                "model=\"{}\"",
                crate::usage_attr::UNRESOLVED_MODEL_LABEL
            )),
            "GET error path must record the bounded sentinel label: {rendered}"
        );
        assert!(
            !rendered.contains(&id),
            "the caller-controlled video id must never appear as a metric label"
        );
    }

    /// The submit success path labels metrics by the RESOLVED entry's
    /// display name, never the caller's alias: a wildcard Model accepts
    /// unbounded alias strings, so labeling by the request would be the
    /// #451 cardinality failure on this route too.
    #[tokio::test]
    async fn submit_success_metric_label_is_resolved_display_name_not_alias() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(pending_submit_response()))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        let pk_json = format!(
            r#"{{"display_name":"ali-up","api_key":"sk-up","api_base":"{}","provider":"alibaba"}}"#,
            upstream.uri()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        let m: Model = serde_json::from_str(&format!(
            r#"{{
                "display_name": "wan/*",
                "provider": "alibaba",
                "model_name": "*",
                "provider_key_id": "{PK_ID}"
            }}"#
        ))
        .unwrap();
        snap.models.insert(ResourceEntry::new(MODEL_ID, m, 1));
        let key: ApiKey = serde_json::from_str(
            r#"{"key_hash": "8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891", "allowed_models": ["wan/turbo-cardinality-probe"]}"#,
        )
        .unwrap();
        snap.apikeys.insert(ResourceEntry::new("k-1", key, 1));

        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_id_signing_key(Some(VIDEO_TEST_SECRET.to_string().into()));
        let metrics = state.metrics.clone();
        let app = crate::build_router(state);

        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(
                serde_json::json!({"model": "wan/turbo-cardinality-probe", "prompt": "hi"}),
            ),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let rendered = metrics.render();
        assert!(
            rendered.contains("model=\"wan/*\""),
            "submit success must label by the resolved wildcard pattern: {rendered}"
        );
        assert!(
            !rendered.contains("wan/turbo-cardinality-probe"),
            "the caller alias must never appear as a metric label: {rendered}"
        );
    }

    /// MED-2 (PR #811 audit): wildcard-alias journey. The key is
    /// allowlisted for the concrete alias (`wan/turbo`), NOT the
    /// wildcard Model's display name (`wan/*`). The id carries the
    /// alias, so poll + content re-run the SAME ACL check the submit
    /// passed — pre-fix the GETs checked the display name and 403'd
    /// the caller's own task.
    #[tokio::test]
    async fn wildcard_alias_submit_poll_content_all_succeed() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(pending_submit_response()))
            .expect(1)
            .mount(&upstream)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("{DASHSCOPE_TASK_PATH}/task-123")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {
                    "task_id": "task-123",
                    "task_status": "SUCCEEDED",
                    "video_url": "https://cdn.example.com/wan-turbo.mp4"
                },
                "request_id": "req-w1"
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        let pk_json = format!(
            r#"{{"display_name":"ali-up","api_key":"sk-up","api_base":"{}","provider":"alibaba"}}"#,
            upstream.uri()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        let m: Model = serde_json::from_str(&format!(
            r#"{{
                "display_name": "wan/*",
                "provider": "alibaba",
                "model_name": "*",
                "provider_key_id": "{PK_ID}"
            }}"#
        ))
        .unwrap();
        snap.models.insert(ResourceEntry::new(MODEL_ID, m, 1));
        let key: ApiKey = serde_json::from_str(
            r#"{"key_hash": "8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891", "allowed_models": ["wan/turbo"]}"#,
        )
        .unwrap();
        snap.apikeys.insert(ResourceEntry::new("k-1", key, 1));

        let app = build_app(snap);
        let created = tower::ServiceExt::oneshot(
            app.clone(),
            post_videos(serde_json::json!({"model": "wan/turbo", "prompt": "hi"})),
        )
        .await
        .unwrap();
        assert_eq!(created.status(), StatusCode::OK);
        let v = body_json(created).await;
        assert_eq!(v["model"], "wan/turbo");
        let id = v["id"].as_str().unwrap().to_string();
        // The captured segment resolves the upstream model id.
        let received = upstream.received_requests().await.unwrap();
        let wire: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(wire["model"], "turbo");

        let poll = tower::ServiceExt::oneshot(app.clone(), get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        assert_eq!(poll.status(), StatusCode::OK);
        let polled = body_json(poll).await;
        assert_eq!(polled["status"], "completed");

        let content = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}/content")))
            .await
            .unwrap();
        assert_eq!(content.status(), StatusCode::FOUND);
    }

    /// MED-3 (PR #811 audit): a key NOT allowlisted for the model gets a
    /// uniform 404 on the GET routes — not a 403 echoing a model
    /// identity — and the upstream is never contacted. A crafted id
    /// must not turn the poll route into a Model-table existence probe.
    #[tokio::test]
    async fn restricted_key_gets_404_on_poll_and_upstream_untouched() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{DASHSCOPE_TASK_PATH}/task-123")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"task_id": "task-123", "task_status": "RUNNING"}
            })))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri(), "alibaba", "");
        // Overwrite the caller key with one that cannot access the model.
        let key: ApiKey = serde_json::from_str(
            r#"{"key_hash": "8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891", "allowed_models": ["other-model"]}"#,
        )
        .unwrap();
        snap.apikeys.insert(ResourceEntry::new("k-1", key, 1));

        let app = build_app(snap);
        let id = encode_video_id(MODEL_ID, "my-video", "task-123");
        for suffix in ["", "/content"] {
            let resp = tower::ServiceExt::oneshot(
                app.clone(),
                get_uri(&format!("/v1/videos/{id}{suffix}")),
            )
            .await
            .unwrap();
            assert_eq!(resp.status(), StatusCode::NOT_FOUND);
            let v = body_json(resp).await;
            assert_eq!(v["error"]["type"], "video_not_found");
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(
                !msg.contains("my-video"),
                "the model identity must not leak through the 404: {msg}"
            );
        }
    }

    /// MED-5 (PR #811 audit): an alibaba ProviderKey configured with the
    /// OpenAI-compatible base (`…/compatible-mode/v1` — what every chat
    /// example uses) must still reach the native task endpoints instead
    /// of producing `…/compatible-mode/v1/api/v1/services/…` 404s.
    #[tokio::test]
    async fn compatible_mode_api_base_reaches_native_dashscope_paths() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(DASHSCOPE_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(pending_submit_response()))
            .expect(1)
            .mount(&upstream)
            .await;

        let base = format!("{}/compatible-mode/v1", upstream.uri());
        let app = build_app(new_snap(&base, "alibaba", ""));
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({"model": "my-video", "prompt": "hi"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].url.path(), DASHSCOPE_SUBMIT_PATH);
    }

    /// MED-4 (PR #811 audit): the content redirect only forwards
    /// http(s) URLs — an exotic scheme from a misbehaving upstream must
    /// not ride the Location header to the caller.
    #[tokio::test]
    async fn content_rejects_non_http_video_url_scheme() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{DASHSCOPE_TASK_PATH}/task-123")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {
                    "task_id": "task-123",
                    "task_status": "SUCCEEDED",
                    "video_url": "javascript:alert(1)"
                }
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "alibaba", ""));
        let id = encode_video_id(MODEL_ID, "my-video", "task-123");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}/content")))
            .await
            .unwrap();
        assert_ne!(resp.status(), StatusCode::FOUND);
        assert!(resp.headers().get(header::LOCATION).is_none());
    }

    /// MED-6 (PR #811 audit): the model client-IP allowlist gates the
    /// GET routes too. With `allowed_cidrs` set and no resolvable
    /// source IP the request is rejected before any upstream contact.
    #[tokio::test]
    async fn allowed_cidrs_enforced_on_poll_route() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{DASHSCOPE_TASK_PATH}/task-123")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"task_id": "task-123", "task_status": "RUNNING"}
            })))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(
            &upstream.uri(),
            "alibaba",
            r#", "allowed_cidrs": ["203.0.113.0/24"]"#,
        );
        let app = build_app(snap);
        let id = encode_video_id(MODEL_ID, "my-video", "task-123");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["code"], "ip_restricted");
    }

    // ───────────────────── Zhipu (CogVideoX) journey ─────────────────────

    /// Zhipu happy path: submit maps `{model, prompt, duration, size}`
    /// onto the vendor's flat envelope (doc: BigModel async video
    /// generation API); poll maps `SUCCESS` + `video_result[0].url`;
    /// content 302s to that URL.
    #[tokio::test]
    async fn zhipu_submit_poll_content_journey() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(ZHIPU_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "wan-upstream",
                "id": "zp-task-1",
                "request_id": "req-zp-1",
                "task_status": "PROCESSING"
            })))
            .expect(1)
            .mount(&upstream)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("{ZHIPU_TASK_PATH}/zp-task-1")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "wan-upstream",
                "request_id": "req-zp-2",
                "task_status": "SUCCESS",
                "video_result": [{
                    "url": "https://cdn.example.com/cogvideo.mp4",
                    "cover_image_url": "https://cdn.example.com/cover.png"
                }]
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "zhipuai", ""));
        let created = tower::ServiceExt::oneshot(
            app.clone(),
            post_videos(serde_json::json!({
                "model": "my-video",
                "prompt": "a cat",
                "seconds": 10,
                "size": "1920x1080"
            })),
        )
        .await
        .unwrap();
        assert_eq!(created.status(), StatusCode::OK);
        let v = body_json(created).await;
        assert_eq!(v["object"], "video");
        // The vendor has no distinct queued state — an accepted task is
        // PROCESSING, which normalises to in_progress.
        assert_eq!(v["status"], "in_progress");
        assert_eq!(v["model"], "my-video");
        let id = v["id"].as_str().unwrap().to_string();
        assert_eq!(
            decode_video_id(&id),
            Some((
                MODEL_ID.to_string(),
                "my-video".to_string(),
                "zp-task-1".to_string()
            ))
        );

        // Wire shape: flat body, duration int, size verbatim, Bearer auth.
        let received = upstream.received_requests().await.unwrap();
        let sub = &received[0];
        let wire: serde_json::Value = serde_json::from_slice(&sub.body).unwrap();
        assert_eq!(wire["model"], "wan-upstream");
        assert_eq!(wire["prompt"], "a cat");
        assert_eq!(wire["duration"], 10);
        assert_eq!(wire["size"], "1920x1080");
        // No DashScope-only header bleeds across providers.
        assert!(!sub.headers.contains_key("x-dashscope-async"));

        let poll = tower::ServiceExt::oneshot(app.clone(), get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        assert_eq!(poll.status(), StatusCode::OK);
        let polled = body_json(poll).await;
        assert_eq!(polled["status"], "completed");
        assert_eq!(polled["progress"], 100);

        let content = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}/content")))
            .await
            .unwrap();
        assert_eq!(content.status(), StatusCode::FOUND);
        assert_eq!(
            content.headers().get(header::LOCATION).unwrap(),
            "https://cdn.example.com/cogvideo.mp4"
        );
    }

    // ──────────────────── Ark (Seedance) journey ────────────────────

    /// Ark happy path: submit maps onto `{model, content: [{type:
    /// "text", text}], duration}` (official SDK `tasks.create`); the
    /// create response carries only the task id (→ queued); poll maps
    /// `succeeded` + `content.video_url` + top-level `duration`;
    /// content 302s to the URL.
    #[tokio::test]
    async fn ark_submit_poll_content_journey() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(ARK_TASKS_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cgt-2026-0001"
            })))
            .expect(1)
            .mount(&upstream)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("{ARK_TASKS_PATH}/cgt-2026-0001")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cgt-2026-0001",
                "model": "wan-upstream",
                "status": "succeeded",
                "content": {
                    "video_url": "https://cdn.example.com/seedance.mp4"
                },
                "usage": { "completion_tokens": 108900 },
                "duration": 5,
                "resolution": "720p",
                "ratio": "16:9",
                "created_at": 1770000000,
                "updated_at": 1770000060
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "volcengine", ""));
        let created = tower::ServiceExt::oneshot(
            app.clone(),
            post_videos(serde_json::json!({
                "model": "my-video",
                "prompt": "a robot dances",
                "seconds": "5",
                "size": "1280x720"
            })),
        )
        .await
        .unwrap();
        assert_eq!(created.status(), StatusCode::OK);
        let v = body_json(created).await;
        assert_eq!(v["object"], "video");
        // The create response has no status — a just-created task is queued.
        assert_eq!(v["status"], "queued");
        let id = v["id"].as_str().unwrap().to_string();

        // Wire shape: content array with the text prompt, duration int,
        // and NO size under any name (tier fields are provider-side
        // defaults; forwarding an invented mapping is worse than the
        // provider default).
        let received = upstream.received_requests().await.unwrap();
        let sub = &received[0];
        let wire: serde_json::Value = serde_json::from_slice(&sub.body).unwrap();
        assert_eq!(wire["model"], "wan-upstream");
        assert_eq!(wire["content"][0]["type"], "text");
        assert_eq!(wire["content"][0]["text"], "a robot dances");
        assert_eq!(wire["duration"], 5);
        assert!(wire.get("size").is_none());
        assert!(wire.get("resolution").is_none());
        assert!(!sub.headers.contains_key("x-dashscope-async"));

        let poll = tower::ServiceExt::oneshot(app.clone(), get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        assert_eq!(poll.status(), StatusCode::OK);
        let polled = body_json(poll).await;
        assert_eq!(polled["status"], "completed");
        assert_eq!(polled["seconds"], "5");

        let content = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}/content")))
            .await
            .unwrap();
        assert_eq!(content.status(), StatusCode::FOUND);
        assert_eq!(
            content.headers().get(header::LOCATION).unwrap(),
            "https://cdn.example.com/seedance.mp4"
        );
    }

    /// A failed Ark task surfaces the SDK-documented `error {code,
    /// message}` through the unified error object on poll.
    #[tokio::test]
    async fn ark_failed_task_carries_error_object() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{ARK_TASKS_PATH}/cgt-bad")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cgt-bad",
                "status": "failed",
                "error": {
                    "code": "OutputVideoSensitiveContentDetected",
                    "message": "The request failed because the output video may contain sensitive information."
                }
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "volcengine", ""));
        let id = encode_video_id(MODEL_ID, "my-video", "cgt-bad");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["status"], "failed");
        assert_eq!(v["error"]["code"], "OutputVideoSensitiveContentDetected");
    }

    /// A Zhipu `FAIL` poll yields `status: "failed"` with the generic
    /// gateway error object — the vendor's task payload carries no
    /// per-task failure detail (its `VideoObject` has no error fields),
    /// so the documented behavior is the `video_generation_failed`
    /// fallback code.
    #[tokio::test]
    async fn zhipu_fail_status_yields_generic_error_object() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{ZHIPU_TASK_PATH}/zt-bad")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "zt-bad",
                "task_status": "FAIL"
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "zhipuai", ""));
        let id = encode_video_id(MODEL_ID, "my-video", "zt-bad");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["status"], "failed");
        assert_eq!(v["error"]["code"], "video_generation_failed");
    }

    /// A Zhipu-style nested `{error: {code, message}}` on a non-2xx
    /// submit passes through the standard 4xx envelope (the DashScope
    /// top-level shape is covered by upstream_4xx_maps_to_error_envelope).
    #[tokio::test]
    async fn zhipu_nested_error_envelope_maps_to_4xx_message() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(ZHIPU_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
                "error": { "code": "1210", "message": "model parameter invalid" }
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "zhipuai", ""));
        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({"model": "my-video", "prompt": "hi"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v = body_json(resp).await;
        assert_eq!(
            v["error"],
            serde_json::json!({
                "message": "model parameter invalid",
                "type": "upstream_error",
                "code": "1210",
            })
        );
    }

    // ──────────────────── Runway (Gen / Veo) journey ────────────────────

    /// Runway happy path: submit maps onto `{model, promptText, duration,
    /// ratio}` (official SDK `text_to_video` create); the create response
    /// carries only `{id}` (→ queued); poll maps `SUCCEEDED` + the first
    /// `output[]` signed URL; content 302s to it. The mandatory
    /// `X-Runway-Version` header must reach the upstream on BOTH the submit
    /// POST and the poll GET.
    #[tokio::test]
    async fn runway_submit_poll_content_journey_sends_version_header_on_both_legs() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(RUNWAY_SUBMIT_PATH))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "rw-task-1"
            })))
            .expect(1)
            .mount(&upstream)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("{RUNWAY_TASK_PATH}/rw-task-1")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "rw-task-1",
                "status": "SUCCEEDED",
                "createdAt": "2026-07-24T00:00:00Z",
                "output": ["https://cdn.runwayml.example/out.mp4?token=signed-jwt-blob"]
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "runwayml", ""));
        let created = tower::ServiceExt::oneshot(
            app.clone(),
            post_videos(serde_json::json!({
                "model": "my-video",
                "prompt": "a robot dances",
                "seconds": 5,
                "size": "1280x720"
            })),
        )
        .await
        .unwrap();
        assert_eq!(created.status(), StatusCode::OK);
        let v = body_json(created).await;
        assert_eq!(v["object"], "video");
        // The create response has no status — a just-created task is queued.
        assert_eq!(v["status"], "queued");
        assert_eq!(v["model"], "my-video");
        let id = v["id"].as_str().unwrap().to_string();
        assert_eq!(
            decode_video_id(&id),
            Some((
                MODEL_ID.to_string(),
                "my-video".to_string(),
                "rw-task-1".to_string()
            ))
        );

        // Submit wire shape: promptText, duration int, ratio W:H, Bearer
        // auth, and the mandatory version header. No DashScope marker.
        // Only the submit POST has hit the upstream at this point.
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        let sub = &received[0];
        let wire: serde_json::Value = serde_json::from_slice(&sub.body).unwrap();
        assert_eq!(wire["model"], "wan-upstream");
        assert_eq!(wire["promptText"], "a robot dances");
        assert_eq!(wire["duration"], 5);
        assert_eq!(wire["ratio"], "1280:720");
        assert!(wire.get("prompt").is_none());
        assert!(!sub.headers.contains_key("x-dashscope-async"));
        assert_eq!(
            sub.headers
                .get(RUNWAY_VERSION_HEADER)
                .map(|h| h.to_str().unwrap()),
            Some(RUNWAY_VERSION_VALUE),
            "submit must carry the X-Runway-Version header"
        );

        let poll = tower::ServiceExt::oneshot(app.clone(), get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        assert_eq!(poll.status(), StatusCode::OK);
        let polled = body_json(poll).await;
        assert_eq!(polled["status"], "completed");
        assert_eq!(polled["progress"], 100);

        // The poll GET must also carry the version header (Runway requires
        // it on every call, unlike DashScope's submit-only marker). The
        // second request the upstream saw is that poll GET.
        let after_poll = upstream.received_requests().await.unwrap();
        assert_eq!(after_poll.len(), 2);
        let poll_req = &after_poll[1];
        assert_eq!(
            poll_req
                .headers
                .get(RUNWAY_VERSION_HEADER)
                .map(|h| h.to_str().unwrap()),
            Some(RUNWAY_VERSION_VALUE),
            "poll must carry the X-Runway-Version header"
        );

        let content = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}/content")))
            .await
            .unwrap();
        assert_eq!(content.status(), StatusCode::FOUND);
        assert_eq!(
            content.headers().get(header::LOCATION).unwrap(),
            "https://cdn.runwayml.example/out.mp4?token=signed-jwt-blob"
        );
    }

    /// A failed Runway task surfaces the SDK-documented `failure` /
    /// `failureCode` fields through the unified error object on poll.
    #[tokio::test]
    async fn runway_failed_task_carries_failure_code_and_message() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(format!("{RUNWAY_TASK_PATH}/rw-bad")))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "rw-bad",
                "status": "FAILED",
                "failure": "The generation failed safety moderation.",
                "failureCode": "SAFETY.INPUT.TEXT"
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "runway", ""));
        let id = encode_video_id(MODEL_ID, "my-video", "rw-bad");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["status"], "failed");
        assert_eq!(v["error"]["code"], "SAFETY.INPUT.TEXT");
        assert_eq!(
            v["error"]["message"],
            "The generation failed safety moderation."
        );
    }

    // ──────────────────── OpenAI (Sora) journey ────────────────────

    #[test]
    fn openai_status_mapping_table() {
        // The SDK types `status` as exactly the four unified values, so the
        // map is identity; any unrecognised string collapses to failed.
        assert_eq!(map_openai_status("queued"), "queued");
        assert_eq!(map_openai_status("in_progress"), "in_progress");
        assert_eq!(map_openai_status("completed"), "completed");
        assert_eq!(map_openai_status("failed"), "failed");
        assert_eq!(map_openai_status("SOMETHING_NEW"), "failed");
    }

    #[test]
    fn openai_submit_body_is_near_identity_with_string_seconds() {
        // seconds → string enum, size verbatim WIDTHxHEIGHT, prompt/model flat.
        let body = openai_submit_body("sora-2", "a cat", Some(8), Some("1280x720")).unwrap();
        assert_eq!(body["model"], "sora-2");
        assert_eq!(body["prompt"], "a cat");
        // The create param types seconds as the string enum "4"/"8"/"12".
        assert_eq!(body["seconds"], "8");
        assert_eq!(body["size"], "1280x720");

        // Unset params are omitted.
        let body = openai_submit_body("sora-2", "a cat", None, None).unwrap();
        assert!(body.get("seconds").is_none());
        assert!(body.get("size").is_none());

        // A malformed size still fails fast before any upstream call.
        assert!(openai_submit_body("sora-2", "a cat", None, Some("bogus")).is_err());
    }

    #[test]
    fn openai_urls_compose_via_build_v1_and_content_path() {
        use VideoProvider::*;
        // Both the bare-host and the `…/v1` conventions land on the same URL.
        assert_eq!(
            Openai.submit_url("https://api.openai.com"),
            "https://api.openai.com/v1/videos"
        );
        assert_eq!(
            Openai.submit_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/videos"
        );
        assert_eq!(
            Openai.poll_url("https://api.openai.com/v1", "vid_123"),
            "https://api.openai.com/v1/videos/vid_123"
        );
    }

    #[test]
    fn content_mode_selection_openai_is_proxy_others_are_redirect() {
        // OpenAI → Proxy carrying the authenticated content endpoint (the
        // task id is charset-guarded into the URL); the other four → Redirect
        // carrying the poll-surfaced signed URL.
        let poll_with_url = PollView {
            status: "completed",
            video_url: Some("https://cdn.example.com/out.mp4".into()),
            seconds: None,
            progress: None,
            size: None,
            error_code: None,
            error_message: None,
        };
        for p in [
            VideoProvider::Alibaba,
            VideoProvider::Zhipu,
            VideoProvider::Volcengine,
            VideoProvider::Runway,
        ] {
            match p
                .content_delivery("https://host", "task-1", &poll_with_url, None)
                .unwrap()
            {
                ContentDelivery::Redirect(u) => {
                    assert_eq!(u, "https://cdn.example.com/out.mp4")
                }
                ContentDelivery::Proxy { .. } => panic!("{p:?} must be Redirect"),
            }
        }

        // OpenAI ignores the (absent) poll URL and builds the content
        // endpoint from base + task id.
        let poll_no_url = PollView {
            status: "completed",
            video_url: None,
            seconds: None,
            size: None,
            progress: Some(100),
            error_code: None,
            error_message: None,
        };
        match VideoProvider::Openai
            .content_delivery("https://api.openai.com/v1", "vid_123", &poll_no_url, None)
            .unwrap()
        {
            ContentDelivery::Proxy { url } => {
                assert_eq!(url, "https://api.openai.com/v1/videos/vid_123/content")
            }
            ContentDelivery::Redirect(_) => panic!("openai must be Proxy"),
        }

        // A task id that would smuggle path segments is rejected before the
        // URL is built.
        assert!(VideoProvider::Openai
            .content_delivery("https://api.openai.com/v1", "../secret", &poll_no_url, None)
            .is_err());
    }

    /// An openai video Model whose ProviderKey carries NO `api_base` falls
    /// back to the built-in OpenAI default (`https://api.openai.com`) — the
    /// submit therefore reaches `…/v1/videos`. The other four providers keep
    /// requiring `api_base`. Verified here by pointing the default at a mock
    /// via a full submit→poll journey is not possible (the default host is
    /// fixed), so this asserts the URL the fallback composes.
    #[test]
    fn openai_default_base_composes_videos_url() {
        assert_eq!(
            aisix_provider_openai::OPENAI_DEFAULT_BASE,
            "https://api.openai.com/v1"
        );
        assert_eq!(
            VideoProvider::Openai.submit_url(aisix_provider_openai::OPENAI_DEFAULT_BASE),
            "https://api.openai.com/v1/videos"
        );
    }

    /// Sora full journey against a mock upstream: submit maps onto
    /// `{model, prompt, seconds, size}`; poll passes through the real
    /// `progress` percentage; content is delivered by PROXY — the gateway
    /// GETs `…/videos/{id}/content` with the provider bearer and streams the
    /// MP4 bytes back with `video/mp4`, and the provider key never reaches the
    /// client.
    #[tokio::test]
    async fn openai_submit_poll_content_proxy_journey() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/videos"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "video_abc123",
                "object": "video",
                "model": "sora-2",
                "status": "queued",
                "progress": 0,
                "created_at": 1770000000
            })))
            .expect(1)
            .mount(&upstream)
            .await;
        // Poll returns in_progress with a granular progress percentage.
        Mock::given(method("GET"))
            .and(path("/v1/videos/video_abc123"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "video_abc123",
                "object": "video",
                "model": "sora-2",
                "status": "completed",
                "progress": 100,
                "seconds": "8",
                "created_at": 1770000000
            })))
            .mount(&upstream)
            .await;
        // The authenticated content endpoint serves the MP4 bytes.
        Mock::given(method("GET"))
            .and(path("/v1/videos/video_abc123/content"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "video/mp4")
                    .set_body_bytes(b"MP4-BYTES-SORA".to_vec()),
            )
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "openai", ""));
        let created = tower::ServiceExt::oneshot(
            app.clone(),
            post_videos(serde_json::json!({
                "model": "my-video",
                "prompt": "a cat",
                "seconds": "8",
                "size": "1280x720"
            })),
        )
        .await
        .unwrap();
        assert_eq!(created.status(), StatusCode::OK);
        let v = body_json(created).await;
        assert_eq!(v["object"], "video");
        assert_eq!(v["status"], "queued");
        assert_eq!(v["model"], "my-video");
        let id = v["id"].as_str().unwrap().to_string();

        // Submit wire shape: flat {model, prompt, seconds string, size}.
        let received = upstream.received_requests().await.unwrap();
        let wire: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(wire["model"], "wan-upstream");
        assert_eq!(wire["prompt"], "a cat");
        assert_eq!(wire["seconds"], "8");
        assert_eq!(wire["size"], "1280x720");

        // Poll passes the real progress percentage through.
        let poll = tower::ServiceExt::oneshot(app.clone(), get_uri(&format!("/v1/videos/{id}")))
            .await
            .unwrap();
        assert_eq!(poll.status(), StatusCode::OK);
        let polled = body_json(poll).await;
        assert_eq!(polled["status"], "completed");
        assert_eq!(polled["progress"], 100);

        // Content: PROXY streaming. The client gets the MP4 bytes and
        // video/mp4; the provider key never appears.
        let content = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}/content")))
            .await
            .unwrap();
        assert_eq!(content.status(), StatusCode::OK);
        assert_eq!(
            content
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("video/mp4")
        );
        assert!(content.headers().get(header::CONTENT_DISPOSITION).is_some());
        let body = to_bytes(content.into_body(), 65536).await.unwrap();
        assert_eq!(&body[..], b"MP4-BYTES-SORA");
        assert!(
            !body.windows(5).any(|w| w == b"sk-up"),
            "the provider key must never reach the client body"
        );

        // The upstream content GET carried the provider bearer.
        let all = upstream.received_requests().await.unwrap();
        let content_req = all
            .iter()
            .find(|r| r.url.path() == "/v1/videos/video_abc123/content")
            .expect("content endpoint must have been called");
        assert_eq!(
            content_req
                .headers
                .get("authorization")
                .map(|h| h.to_str().unwrap()),
            Some("Bearer sk-up"),
            "the gateway must inject the provider bearer on the content GET"
        );
    }

    /// PROXY content: when the upstream content GET returns a non-2xx (e.g.
    /// 403 expired/not-ready), the gateway maps it to a typed JSON error
    /// envelope — it must NOT stream an error body back as video/mp4.
    #[tokio::test]
    async fn openai_content_proxy_upstream_403_maps_to_error_envelope() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path("/v1/videos/video_x/content"))
            .respond_with(ResponseTemplate::new(403).set_body_json(serde_json::json!({
                "error": {"code": "expired", "message": "download URL has expired"}
            })))
            .mount(&upstream)
            .await;
        // The content route polls first; the task is completed.
        Mock::given(method("GET"))
            .and(path("/v1/videos/video_x"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "video_x",
                "object": "video",
                "model": "sora-2",
                "status": "completed",
                "progress": 100
            })))
            .mount(&upstream)
            .await;

        let app = build_app(new_snap(&upstream.uri(), "openai", ""));
        let id = encode_video_id(MODEL_ID, "my-video", "video_x");
        let resp = tower::ServiceExt::oneshot(app, get_uri(&format!("/v1/videos/{id}/content")))
            .await
            .unwrap();
        // Not a 2xx video stream — a typed error envelope.
        assert_ne!(resp.status(), StatusCode::OK);
        assert_ne!(resp.status(), StatusCode::FOUND);
        let ct = resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            !ct.contains("video/mp4"),
            "an upstream content error must not be labelled video/mp4"
        );
        let v = body_json(resp).await;
        assert_eq!(
            v["error"],
            serde_json::json!({
                "message": "download URL has expired",
                "type": "upstream_error",
                "code": "expired",
            })
        );
    }

    /// AISIX-Cloud#1330 / #1024: a guardrail BLOCK leaves this handler
    /// through `Err`, so the terminal usage event is the shared
    /// zero-token error event. That branch is the one an auditor reads —
    /// "which policy refused this request" — and a drain wired only into
    /// the success path misses it silently.
    #[tokio::test]
    async fn blocked_request_names_the_policy_on_the_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let snap = new_snap(&upstream.uri(), "alibaba", "");
        let g: aisix_core::Guardrail = serde_json::from_str(
            r#"{"name":"test-block","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{"kind":"literal","value":"BLOCKME"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-1", g, 1));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_id_signing_key(Some(VIDEO_TEST_SECRET.to_string().into()))
                .with_usage_sink(UsageSink::new(tx)),
        );

        let resp = tower::ServiceExt::oneshot(
            app,
            post_videos(serde_json::json!({"model": "my-video", "prompt": "please BLOCKME now"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for the refusal")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].guardrail_name, "test-block");
        assert_eq!(ev.guardrail_enforced_hits[0].hook, "input");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "blocked");
        let wire = serde_json::to_string(&ev).unwrap();
        assert!(!wire.contains("BLOCKME"), "{wire}");
    }
}
