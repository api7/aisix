import { harnessRequest } from "./http.js";

/**
 * Thin typed wrapper over the (read-only) Admin API. Keeps the test
 * surface readable — `await admin.listModels()` instead of inlined
 * fetch boilerplate. Resource writes go through `SeedClient` (direct
 * etcd documents), the same front door the control plane uses.
 */
export class AdminClient {
  constructor(
    private readonly baseUrl: string,
    private readonly adminKey: string,
    /**
     * Base URL of the dedicated metrics/status listener
     * (`app.metricsUrl`). Required by `listModelStatuses`, which reads
     * the per-model runtime health view from `GET /status/models` there.
     */
    private readonly metricsBaseUrl?: string,
  ) {}

  async listModels(): Promise<Array<Record<string, unknown>>> {
    // GET /admin/v1/models returns a bare JSON array of
    // ResourceEntry<Model> objects (`{id, value, revision}`).
    // Callers downstream usually only care about the inner value
    // (which carries `display_name`, `provider`, etc.), so unwrap it.
    const entries = await this.json<Array<{ id: string; value: Record<string, unknown> }>>(
      "GET",
      "/admin/v1/models",
    );
    return entries.map((entry) => entry.value);
  }

  async listModelStatuses(): Promise<Array<Record<string, unknown>>> {
    // Per-model runtime health is an operational read served by the
    // metrics/status listener (`GET /status/models`, unauthenticated —
    // same trust domain as `/status/config`). Same JSON as the admin
    // listener's `GET /admin/v1/models/status`; consumers keep their
    // assertions while exercising the status-listener endpoint.
    if (!this.metricsBaseUrl) {
      throw new Error(
        "listModelStatuses reads GET /status/models on the metrics/status listener — " +
          "construct AdminClient with the metricsBaseUrl argument (app.metricsUrl)",
      );
    }
    const res = await harnessRequest(`${this.metricsBaseUrl}/status/models`, {
      method: "GET",
    });
    const text = await res.body.text();
    if (res.statusCode >= 300) {
      throw new Error(`GET /status/models → ${res.statusCode}: ${text.slice(0, 512)}`);
    }
    return JSON.parse(text) as Array<Record<string, unknown>>;
  }

  async json<T = Record<string, unknown>>(
    method: string,
    path: string,
    body?: unknown,
  ): Promise<T> {
    const res = await harnessRequest(`${this.baseUrl}${path}`, {
      method,
      headers: {
        authorization: `Bearer ${this.adminKey}`,
        "content-type": "application/json",
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await res.body.text();
    if (res.statusCode >= 300) {
      throw new Error(
        `admin ${method} ${path} → ${res.statusCode}: ${text.slice(0, 512)}`,
      );
    }
    return text ? (JSON.parse(text) as T) : ({} as T);
  }
}

/**
 * Wait for the gateway's in-memory snapshot to catch up with seeded
 * config writes. The spec mandates a ≤500ms propagation budget, but CI
 * runners with slower etcd/disk can occasionally exceed that — when
 * one of those runners only partially propagates a multi-resource
 * seed batch, downstream tests see a snapshot with the Model but not
 * its referenced ProviderKey, and dispatch fails with `unknown
 * provider_key_id`.
 *
 * `condition` lets the caller provide a positive readiness probe; if
 * omitted, the helper falls back to the historical fixed-time wait.
 *
 * A connection the gateway refuses counts as "not yet": a managed gateway
 * opens its proxy only after applying its first configuration.
 *
 * Polls every 50ms, so in practice returns in 1-2s. The default
 * deadline is **30s** (raised from 10s) to tolerate slow CI runners
 * where multiple aisix instances share a single etcd and guardrail
 * resources (written last) take longer to propagate.
 */
export async function waitConfigPropagation(
  condition?: () => Promise<boolean>,
  timeoutMs = 30_000,
): Promise<void> {
  if (!condition) {
    await new Promise((r) => setTimeout(r, 500));
    return;
  }
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      if (await condition()) return;
    } catch (err) {
      if (!isConnectionRefused(err)) throw err;
    }
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`waitConfigPropagation: condition not met within ${timeoutMs}ms`);
}

/** Whether a client could not connect at all, however deep it wrapped that. */
function isConnectionRefused(err: unknown): boolean {
  for (let e = err; e instanceof Error; e = e.cause) {
    if ((e as NodeJS.ErrnoException).code === "ECONNREFUSED") return true;
  }
  return false;
}

/**
 * Sleep until the current wall-clock window — a minute by default, or
 * `windowSecs` (86_400 for the day counters, which roll at UTC midnight) —
 * has at least `headroomSecs` left.
 *
 * The rate limiter buckets on **fixed wall-clock windows** — see
 * `roll_if_stale` in `crates/aisix-ratelimit/src/window.rs`, which
 * computes `bucket_start = (now / window_secs) * window_secs`. A burst
 * that straddles a boundary therefore lands in two different buckets and
 * the later request silently gets a fresh allowance, so any "the next
 * call must be 429" assertion flaps depending on when in the minute CI
 * happened to run it.
 *
 * Call this immediately before a burst that must land inside one window,
 * with `headroomSecs` covering the burst. The wait can last up to
 * `headroomSecs`, so the calling test's timeout must allow for it; the
 * usual run pays nothing.
 */
export async function awaitWindowHeadroom(headroomSecs = 10, windowSecs = 60): Promise<void> {
  const secondsLeft = windowSecs - (Math.floor(Date.now() / 1000) % windowSecs);
  if (secondsLeft >= headroomSecs) return;
  await new Promise((r) => setTimeout(r, secondsLeft * 1000 + 100));
}
