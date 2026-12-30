import { configuredEtcdEndpoints } from "./forks.js";
import { harnessRequest } from "./http.js";

const DEFAULT_ETCD = "http://127.0.0.1:2379";

/**
 * True inside GitHub Actions (or anything else setting CI).
 *
 * `CI=false` and `CI=0` mean NOT on CI — a widely used way to turn CI
 * behaviour off — and a bare presence check reads them as true. That
 * would flip ping() to throwing for a developer who exports either,
 * across all 246 call sites, against the promise that a machine without
 * etcd keeps the quiet skip. Same test std-env uses.
 */
export function onCI(): boolean {
  return !["", "0", "false"].includes(process.env.CI ?? "");
}

/**
 * The etcd endpoint THIS vitest fork uses. Every etcd reference in the
 * suite must come from here — the spawned gateway's config, the seeder,
 * and any case that talks to etcd directly. A case that resolves the
 * endpoint itself will read a different cluster than the gateway it just
 * spawned the moment more than one is in play, and the failure looks
 * like a propagation bug rather than a wiring one.
 * (harness/etcd-endpoint.test.ts fails if a file resolves it itself.)
 *
 * With `AISIX_E2E_ETCD_ENDPOINTS` set to a comma-separated list, forks
 * are spread across the entries by `VITEST_POOL_ID`. Concurrency in this
 * suite was capped at two forks because 20+ files' gateways sharing one
 * etcd pushed watch-dispatch latency past `waitConfigPropagation` (#157);
 * one cluster per fork is what lifts that cap, the same way ports.ts
 * carves a disjoint port range per fork rather than serialising.
 *
 * Correctness never depends on the split — every spawned gateway already
 * gets a fresh random etcd prefix — so more forks than endpoints only
 * costs the contention back, and a single endpoint behaves exactly as
 * before.
 */
export function etcdEndpoint(): string {
  const poolId = Number(process.env.VITEST_POOL_ID);
  return etcdEndpointForPool(Number.isFinite(poolId) && poolId >= 0 ? poolId : process.pid);
}

/**
 * The endpoint a given VITEST_POOL_ID maps to.
 *
 * Exported so the global setup can probe exactly the clusters the run
 * will reach instead of re-deriving the mapping. Re-deriving is how the
 * two drift: `VITEST_POOL_ID` is ONE-based, so a 4-entry list running 2
 * forks uses entries 1 and 2 — not the first two — and a setup that
 * probed `slice(0, 2)` would clear an endpoint nobody touches while
 * leaving the one fork 2 depends on unchecked.
 */
export function etcdEndpointForPool(poolId: number): string {
  const list = configuredEtcdEndpoints();
  if (list.length === 0) return process.env.AISIX_E2E_ETCD ?? DEFAULT_ETCD;
  return list[poolId % list.length];
}

/** Whether this run has to reach etcd: on CI, or once it was told which one to use. */
export function etcdRequired(): boolean {
  return onCI() || configuredEtcdEndpoints().length > 0 || Boolean(process.env.AISIX_E2E_ETCD);
}

/**
 * Minimal etcd v3 helper that talks to the JSON gRPC-gateway
 * (`/v3/kv/*` endpoints). Avoids pulling a heavy etcd npm dependency.
 */
export class EtcdClient {
  constructor(private readonly endpoint: string = etcdEndpoint()) {}

  /**
   * Connectivity probe. Returns false when etcd isn't reachable — but
   * THROWS instead on CI, or when the endpoint was named in the environment.
   *
   * ~246 call sites read this as `if (!(await etcd.ping())) return;` or
   * `ctx.skip()`, which is right for a developer without etcd running
   * and wrong for CI, where a skipped file is a coverage hole that
   * still reports green. That mattered less when one dead cluster took
   * the whole suite down at once; with a cluster per fork it costs only
   * the files bound to that fork, so the run stays green while a
   * quarter of it silently evaporates. `file-resource-source-e2e`
   * already carried this rule for itself; it belongs here, once, for
   * everyone.
   *
   * Retries before concluding "down", and only then: a 1s one-shot
   * against a contended container is a coin flip under fork
   * concurrency, and a false negative reds the run rather than
   * quietly dropping a file. Otherwise the single probe keeps the skip
   * fast — retrying 226 files' worth of beforeAll hooks would not be.
   *
   * The SLEEP between attempts is the part that does the work. A
   * container that is restarting REFUSES the connection in about a
   * millisecond rather than hanging, so escalating only the abort
   * timeout spans nothing at all: three attempts against a closed port
   * complete in ~8ms and prove only that it was closed 8ms ago.
   */
  async ping(timeoutMs = 1000): Promise<boolean> {
    const required = etcdRequired();
    const attempts = required ? 3 : 1;
    for (let attempt = 1; attempt <= attempts; attempt++) {
      if (await this.reachable(timeoutMs * attempt)) return true;
      if (attempt < attempts) await new Promise((r) => setTimeout(r, 500 * attempt));
    }
    if (required) {
      throw new Error(
        `etcd not reachable at ${this.endpoint} after ${attempts} attempts. ` +
          "This fails the run instead of skipping the test, because a " +
          "skipped file contributes no assertions and still reports green.",
      );
    }
    return false;
  }

  /**
   * The raw probe: true when the endpoint answers as etcd.
   *
   * Beyond a 200 status we also confirm the response is JSON containing the
   * expected `header.cluster_id` field. A stray Docker port-mapping or a
   * dev-tool's "service unavailable" HTML page can return 200 to anything
   * on port 2379 and we don't want to misidentify those as etcd.
   *
   * Used directly by the global setup, which needs to report EVERY dead
   * endpoint rather than throw on the first.
   */
  async reachable(timeoutMs = 1000): Promise<boolean> {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const res = await harnessRequest(`${this.endpoint}/v3/maintenance/status`, {
        method: "POST",
        body: "{}",
        headers: { "content-type": "application/json" },
        signal: ctrl.signal,
      });
      // The timer stays armed until the BODY is consumed, not just until
      // the headers land. The 200 this method distrusts is exactly the
      // kind that can come from something that is not etcd, and one that
      // then never finishes its body would hang here forever with the
      // abort disarmed — blocking the global setup that probes every
      // endpoint at once, or a case file's beforeAll.
      if (res.statusCode !== 200) {
        await res.body.dump();
        return false;
      }
      const text = await res.body.text();
      try {
        const parsed = JSON.parse(text) as { header?: { cluster_id?: string } };
        return typeof parsed.header?.cluster_id === "string";
      } catch {
        return false;
      }
    } catch {
      return false;
    } finally {
      clearTimeout(t);
    }
  }

  /**
   * Put a single key/value (etcd v3 `/v3/kv/put`). Used to seed
   * resources the Admin API doesn't expose (e.g. rate_limit_policies),
   * written under `<prefix>/<kind>/<id>` so the DP loader picks them up.
   */
  async put(key: string, value: string): Promise<number> {
    return this.write(
      "/v3/kv/put",
      {
        key: Buffer.from(key, "utf8").toString("base64"),
        value: Buffer.from(value, "utf8").toString("base64"),
      },
      "put",
    );
  }

  /**
   * Put many key/values in as few round trips as etcd allows (etcd v3
   * `/v3/kv/txn`, whose `success` branch applies every op atomically).
   *
   * etcd caps a transaction at 128 operations (`--max-txn-ops`) and a
   * whole request at 1.5 MiB (`--max-request-bytes`), so entries are sent
   * in chunks of 128 and callers with large values may need smaller ones.
   * For a fixture of tens of thousands of keys, one `put` per key is tens
   * of thousands of round trips.
   */
  async putMany(entries: Array<[key: string, value: string]>): Promise<void> {
    const CHUNK = 128;
    for (let i = 0; i < entries.length; i += CHUNK) {
      const ops = entries.slice(i, i + CHUNK).map(([key, value]) => ({
        requestPut: {
          key: Buffer.from(key, "utf8").toString("base64"),
          value: Buffer.from(value, "utf8").toString("base64"),
        },
      }));
      await this.write("/v3/kv/txn", { success: ops }, "txn");
    }
  }

  /** Read one key's value (etcd v3 `/v3/kv/range`); undefined when absent. */
  async get(key: string): Promise<string | undefined> {
    const res = await harnessRequest(`${this.endpoint}/v3/kv/range`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ key: Buffer.from(key, "utf8").toString("base64") }),
    });
    if (res.statusCode >= 300) {
      const body = await res.body.text();
      throw new Error(`etcd range failed (${res.statusCode}): ${body}`);
    }
    const parsed = JSON.parse(await res.body.text()) as {
      kvs?: Array<{ value: string }>;
    };
    const v = parsed.kvs?.[0]?.value;
    return v === undefined ? undefined : Buffer.from(v, "base64").toString("utf8");
  }

  /**
   * Delete exactly one key (etcd v3 `/v3/kv/deleterange`). With
   * `range_end` omitted the DeleteRange request applies to only `key`
   * — the single-key form of the same RPC `deletePrefix` uses.
   */
  async delete(key: string): Promise<number> {
    return this.write(
      "/v3/kv/deleterange",
      { key: Buffer.from(key, "utf8").toString("base64") },
      "deleterange",
    );
  }

  /** The revision `key` was last written at; undefined when absent. */
  async modRevision(key: string): Promise<number | undefined> {
    const res = await harnessRequest(`${this.endpoint}/v3/kv/range`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ key: Buffer.from(key, "utf8").toString("base64"), keys_only: true }),
    });
    const text = await res.body.text();
    if (res.statusCode >= 300) throw new Error(`etcd range failed (${res.statusCode}): ${text}`);
    const rev = (JSON.parse(text) as { kvs?: Array<{ mod_revision: string }> }).kvs?.[0]?.mod_revision;
    return rev === undefined ? undefined : Number(rev);
  }

  /** The store's current revision (the header of an empty range read). */
  async currentRevision(): Promise<number> {
    const res = await harnessRequest(`${this.endpoint}/v3/kv/range`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ key: Buffer.from("\0", "utf8").toString("base64"), count_only: true }),
    });
    const text = await res.body.text();
    if (res.statusCode >= 300) throw new Error(`etcd range failed (${res.statusCode}): ${text}`);
    return Number((JSON.parse(text) as { header: { revision: string } }).header.revision);
  }

  /**
   * Discard every revision older than `revision` (etcd v3
   * `/v3/kv/compaction`). A watch that still has to catch up from before
   * it is cancelled by etcd with the compaction revision.
   */
  async compact(revision: number): Promise<void> {
    const res = await harnessRequest(`${this.endpoint}/v3/kv/compaction`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ revision: String(revision), physical: true }),
    });
    const text = await res.body.text();
    if (res.statusCode >= 300) throw new Error(`etcd compaction failed (${res.statusCode}): ${text}`);
  }

  /**
   * How many responses etcd has handed to watch streams, on every stream
   * in the cluster (`grpc_server_msg_sent_total` for `Watch`). Monotonic,
   * so a delta over an interval is exact; a send counts once gRPC has
   * taken the message, which stops when the stream's flow-control window
   * is full.
   */
  async watchResponsesSent(): Promise<number> {
    const res = await harnessRequest(`${this.endpoint}/metrics`, { method: "GET" });
    const text = await res.body.text();
    if (res.statusCode >= 300) throw new Error(`etcd /metrics failed (${res.statusCode})`);
    const m =
      /^grpc_server_msg_sent_total\{grpc_method="Watch",grpc_service="etcdserverpb\.Watch",grpc_type="bidi_stream"\} (\S+)$/m.exec(
        text,
      );
    if (!m) throw new Error("etcd /metrics carries no grpc_server_msg_sent_total for Watch");
    return Number(m[1]);
  }

  /** Delete every key under `prefix` (range delete in etcd v3 semantics). */
  async deletePrefix(prefix: string): Promise<void> {
    const key = Buffer.from(prefix, "utf8").toString("base64");
    const rangeEnd = prefixRangeEnd(prefix).toString("base64");
    await this.write("/v3/kv/deleterange", { key, range_end: rangeEnd }, "deleterange");
  }

  /**
   * POST one write, retrying while etcd answers 503 with gRPC code 14
   * (Unavailable: "request timed out", "leader changed") — the CI etcd
   * container stalling, not anything a gateway did. Every write here names
   * its keys and values outright, so repeating one whose outcome etcd could
   * not report leaves the same keys and values — though if the first attempt
   * did commit, the repeat adds one more revision and watch event. Any other
   * status fails at once.
   *
   * Resolves to the store revision the write left behind (the response
   * header's), which for a put or a delete that removed a key is the
   * write's own revision.
   */
  private async write(path: string, body: unknown, what: string): Promise<number> {
    const delaysMs = [1_000, 2_000, 4_000];
    for (let attempt = 0; ; attempt++) {
      const res = await harnessRequest(`${this.endpoint}${path}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      });
      if (res.statusCode < 300) {
        const text = await res.body.text();
        return Number((JSON.parse(text) as { header: { revision: string } }).header.revision);
      }
      const text = await res.body.text();
      if (res.statusCode !== 503 || !isUnavailable(text) || attempt >= delaysMs.length) {
        throw new Error(`etcd ${what} failed (${res.statusCode}): ${text}`);
      }
      console.warn(`etcd ${what} answered 503 (${text.trim()}); retrying in ${delaysMs[attempt]}ms`);
      await new Promise((r) => setTimeout(r, delaysMs[attempt]));
    }
  }
}

function isUnavailable(body: string): boolean {
  try {
    return (JSON.parse(body) as { code?: number }).code === 14;
  } catch {
    return false;
  }
}

/**
 * Calculate the etcd "range end" for a prefix scan: the prefix with its
 * last byte incremented by one. Returned as a Buffer because the
 * incremented byte may not be valid UTF-8.
 */
function prefixRangeEnd(prefix: string): Buffer {
  const bytes = Array.from(Buffer.from(prefix, "utf8"));
  for (let i = bytes.length - 1; i >= 0; i--) {
    if (bytes[i] < 0xff) {
      const head = bytes.slice(0, i);
      return Buffer.from([...head, bytes[i] + 1]);
    }
  }
  return Buffer.from([0]);
}
