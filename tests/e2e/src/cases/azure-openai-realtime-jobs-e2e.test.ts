import { createHash } from "node:crypto";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  signedJobId,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: an `azure-openai` Provider Key's `api_version` also picks the route
// for realtime sessions and the files / batches surface:
//
// - unset: `/openai/v1/realtime?model=<d>`, or for a client that opts into
//   the preview events (`OpenAI-Beta: realtime=v1`)
//   `/openai/realtime?api-version=2024-10-01-preview&deployment=<d>`; and
//   `/openai/files/<id>?api-version=2024-10-21`;
// - a dated value: the same routes with that version;
// - `v1`: `/openai/v1/realtime?model=<d>` and `/openai/v1/files/<id>`, no
//   api-version.
//
// Azure v1 API: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle
// Realtime over WebSockets: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/realtime-audio-websockets

const CALLER = "sk-azure-rt-jobs";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const SECRET = "az-resource-key";
const DATED = "2025-03-01-preview";
const DEPLOYMENT = "dep-realtime";

const VERSIONS = { unset: undefined, dated: DATED, v1: "v1" } as const;
type Version = keyof typeof VERSIONS;
const versions = Object.keys(VERSIONS) as Version[];

interface Handshake {
  url: string;
  headers: Record<string, string>;
}

async function startRealtimeUpstream(): Promise<{ port: number; handshakes: Handshake[]; close(): Promise<void> }> {
  const handshakes: Handshake[] = [];
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket, req) => {
    handshakes.push({
      url: req.url ?? "",
      headers: Object.fromEntries(
        Object.entries(req.headers).map(([k, v]) => [k.toLowerCase(), Array.isArray(v) ? v.join(",") : String(v ?? "")]),
      ),
    });
    socket.on("message", () => socket.send(JSON.stringify({ type: "session.updated" })));
  });
  await new Promise<void>((resolve) => wss.on("listening", resolve));
  const addr = wss.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    port: addr.port,
    handshakes,
    close: () => new Promise<void>((resolve, reject) => wss.close((e) => (e ? reject(e) : resolve()))),
  };
}

describe("azure-openai api_version on realtime and the files/batches surface", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let realtime: Awaited<ReturnType<typeof startRealtimeUpstream>> | undefined;
  let jobs: OpenAiUpstream | undefined;
  let callerId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    realtime = await startRealtimeUpstream();
    jobs = await startOpenAiUpstream({ 
      // Read as a batch, a finished one, so its output file is downloaded.
      nonStreamBody: { object: "list", data: [], has_more: false, status: "completed", output_file_id: "file-out" },
    });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [version, apiVersion] of Object.entries(VERSIONS) as [Version, string | undefined][]) {
      for (const [kind, base] of [
        ["rt", `http://127.0.0.1:${realtime.port}`],
        ["jobs", jobs.baseUrl],
      ] as const) {
        const pk = await seed.createProviderKey({
          display_name: `az-${kind}-${version}-pk`,
          provider: "azure",
          adapter: "azure-openai",
          api_key: SECRET,
          api_base: base,
          ...(apiVersion ? { api_version: apiVersion } : {}),
        });
        await seed.createModel({
          display_name: `az-${kind}-${version}`,
          provider: "azure",
          model_name: DEPLOYMENT,
          provider_key_id: pk.id,
        });
      }
    }
    callerId = (await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] })).id;
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.text();
      return res.status === 200;
    });
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await realtime?.close();
    await jobs?.close();
  });

  /** What the callers' own requests sent up, and the downloads of finished
   * batches' output that follow them in the background. */
  const sentSince = (before: number) => {
    const all = jobs!.receivedRequests.slice(before);
    const isOutput = (r: { path: string }) => r.path.includes("/file-out/");
    return { calls: all.filter((r) => !isOutput(r)), outputs: all.filter(isOutput).map((r) => r.path) };
  };

  async function handshake(version: Version, query = "", beta = false): Promise<Handshake> {
    const before = realtime!.handshakes.length;
    const c = new WsClient(`${app!.proxyUrl.replace("http://", "ws://")}/v1/realtime?model=az-rt-${version}${query}`, {
      headers: { authorization: `Bearer ${CALLER}`, ...(beta ? { "openai-beta": "realtime=v1" } : {}) },
    });
    const relayed = await new Promise<string>((resolve, reject) => {
      c.on("open", () => c.send(JSON.stringify({ type: "session.update" })));
      c.on("message", (d) => resolve(d.toString()));
      c.on("unexpected-response", (_q, res) => reject(new Error(`upgrade refused: ${res.statusCode}`)));
      c.on("error", (e) => reject(e));
    });
    c.terminate();
    expect(JSON.parse(relayed).type).toBe("session.updated");
    return realtime!.handshakes[before]!;
  }

  test.each([
    ["unset", false, `/openai/v1/realtime?model=${DEPLOYMENT}`],
    ["unset", true, `/openai/realtime?api-version=2024-10-01-preview&deployment=${DEPLOYMENT}`],
    ["dated", false, `/openai/realtime?api-version=${DATED}&deployment=${DEPLOYMENT}`],
    ["v1", false, `/openai/v1/realtime?model=${DEPLOYMENT}`],
    ["v1", true, `/openai/v1/realtime?model=${DEPLOYMENT}`],
  ] as [Version, boolean, string][])("realtime session (api_version %s, beta client %s)", async (version, beta, expected) => {
    if (!etcdReachable || !app || !realtime) return;
    const hs = await handshake(version, "", beta);
    expect(hs.url).toBe(expected);
    expect(hs.headers["api-key"]).toBe(SECRET);
    expect(hs.headers["authorization"]).toBeUndefined();
  });

  // The v1 route opens a transcription session when no model is named; it is
  // the default for one, whichever events the client speaks: the beta default
  // serves conversations.
  test.for(versions.flatMap((v) => [[v, false], [v, true]] as [Version, boolean][]))("realtime transcription session (%s, beta client %s)", async ([version, beta], ctx) => {
    if (!etcdReachable || !app || !realtime) return ctx.skip();
    const hs = await handshake(version, "&intent=transcription", beta);
    expect(hs.url).toBe(
      version === "dated"
        ? `/openai/realtime?api-version=${DATED}&deployment=${DEPLOYMENT}&intent=transcription`
        : "/openai/v1/realtime?intent=transcription",
    );
  });

  // The caller's `api-version` wins over the key's on every route; the v1
  // route takes none. Nothing else of its query goes up.
  test.for(versions)("the caller's api-version on every files, batches and fine-tuning call (%s)", async (version, ctx) => {
    if (!etcdReachable || !app || !jobs) return ctx.skip();
    const file = signedJobId("file-1", `az-jobs-${version}`, callerId);
    const start = jobs.receivedRequests.length;
    const job = signedJobId(`job-${version}`, `az-jobs-${version}`, callerId);
    const upload = new FormData();
    upload.set("model", `az-jobs-${version}`);
    upload.set("purpose", "batch");
    upload.set("file", new Blob(["{}\n"]), "in.jsonl");
    const json = (body: unknown): RequestInit => ({
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const calls: [string, string, RequestInit][] = [
      ["/files", "/files", { method: "POST", body: upload }],
      [`/files/${file}`, "/files/file-1", {}],
      [`/files/${file}`, "/files/file-1", { method: "DELETE" }],
      [`/files/${file}/content`, "/files/file-1/content", {}],
      ["/batches", "/batches", json({ input_file_id: file, endpoint: "/v1/chat/completions", completion_window: "24h" })],
      [`/batches/${job}`, `/batches/job-${version}`, {}],
      [`/batches/${job}/cancel`, `/batches/job-${version}/cancel`, { method: "POST" }],
      ["/fine_tuning/jobs", "/fine_tuning/jobs", json({ training_file: file, model: "gpt-4o" })],
      [`/fine_tuning/jobs/${job}`, `/fine_tuning/jobs/job-${version}`, {}],
      [`/fine_tuning/jobs/${job}/cancel`, `/fine_tuning/jobs/job-${version}/cancel`, { method: "POST" }],
    ];
    for (const [path, upstreamPath, init] of calls) {
      const before = jobs.receivedRequests.length;
      const res = await fetch(`${app.proxyUrl}/v1${path}?trace=1&api-version=2025-04-01-preview`, {
        ...init,
        headers: { ...init.headers, authorization: `Bearer ${CALLER}` },
      });
      expect(res.status, `${path}: ${await res.text()}`).toBe(200);
      expect(sentSince(before).calls.map((r) => r.path)).toEqual([
        version === "v1" ? `/openai/v1${upstreamPath}` : `/openai${upstreamPath}?api-version=2025-04-01-preview`,
      ]);
    }
    // The finished batch's output is read under the same version.
    await expect
      .poll(() => sentSince(start).outputs, { timeout: 10_000 })
      .toEqual([
        version === "v1"
          ? "/openai/v1/files/file-out/content"
          : "/openai/files/file-out/content?api-version=2025-04-01-preview",
      ]);
  });

  for (const route of ["files", "batches"] as const) {
    test.each(versions)(`${route} retrieve (%s)`, async (version) => {
      if (!etcdReachable || !app || !jobs) return;
      const before = jobs.receivedRequests.length;
      const id = signedJobId("obj-1", `az-jobs-${version}`, callerId);
      const res = await fetch(`${app.proxyUrl}/v1/${route}/${id}`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      const text = await res.text();
      expect(res.status, text).toBe(200);
      const sent = sentSince(before).calls;
      expect(sent).toHaveLength(1);
      const expected =
        version === "v1"
          ? `/openai/v1/${route}/obj-1`
          : `/openai/${route}/obj-1?api-version=${version === "dated" ? DATED : "2024-10-21"}`;
      expect(sent[0]!.path).toBe(expected);
      expect(sent[0]!.headers["api-key"]).toBe(SECRET);
      expect(sent[0]!.headers["authorization"]).toBeUndefined();
    });
  }
});
