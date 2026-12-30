import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  agentClaims,
  EtcdClient,
  legacyIds,
  SeedClient,
  signedJobId,
  signedVideoId,
  spawnApp,
  startMockIdp,
  waitConfigPropagation,
  type MockIdp,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: files, batches, fine-tuning jobs and videos belong to the API key
// that created them. An id the gateway hands out works for that key and for
// other keys of its team, and for nobody else; a provider's raw id and the
// unsigned id shape of earlier releases are not accepted at all. One object
// keeps one id across create, retrieve and list, and the ids, owner tokens
// and cursors the previous sealing issued keep working. An object follows
// its Model through a rename. Lists are
// narrowed the same way, `GET /v1/files` is refused, a completed batch is
// billed to its creator whoever observes it, and without a signing key the
// surface is unavailable rather than open.
//
// The signing key comes from the environment's `id_signing_key` resource,
// seeded into etcd the way the control plane projects it.

const SECRET = "jobs-owner-scope-e2e-signing-secret-0123456789";

/** Two teammates, two keys with no team, a key of another team. */
const CALLERS = {
  a: { plaintext: "sk-owner-a", team: "team-1" },
  b: { plaintext: "sk-owner-b", team: "team-1" },
  c: { plaintext: "sk-owner-c", team: null },
  d: { plaintext: "sk-owner-d", team: "team-2" },
  e: { plaintext: "sk-owner-e", team: null },
} as const;
type Caller = keyof typeof CALLERS;

const UTF8_MODEL = "账号一模型";
/** Models the caller's address may not use, and keys that may use one more
 * besides them and none. */
const IP_RESTRICTED = Array.from({ length: 12 }, (_, i) => `owner-ip-${i}`);
const IP_KEY = "sk-owner-ip";
const IP_REFUSED_KEY = "sk-owner-ip-refused";

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

interface StoredBatch {
  id: string;
  object: "batch";
  status: string;
  endpoint: string;
  input_file_id: string;
  output_file_id: string;
  metadata: Record<string, string> | null;
}

interface JobsUpstream {
  baseUrl: string;
  received: { method: string; path: string; query: string; body: string }[];
  /** A batch the provider holds, newest first, as if created elsewhere. */
  addBatch(batch: StoredBatch): void;
  close(): Promise<void>;
}

/** A stateful OpenAI jobs upstream: what is created can be read back and
 * listed, every batch completes at once, and the list also holds objects
 * the gateway never created. */
async function startJobsUpstream(): Promise<JobsUpstream> {
  const received: JobsUpstream["received"] = [];
  let seq = 0;
  const batches: StoredBatch[] = [
    // Created outside the gateway (no owner) and with a forged owner.
    {
      id: "batch-foreign",
      object: "batch",
      status: "completed",
      endpoint: "/v1/chat/completions",
      input_file_id: "file-foreign",
      output_file_id: "file-out-foreign",
      metadata: null,
    },
    {
      id: "batch-forged",
      object: "batch",
      status: "completed",
      endpoint: "/v1/chat/completions",
      input_file_id: "file-forged",
      output_file_id: "file-out-forged",
      metadata: { aisix_owner: "eyJmb3JnZWQiOnRydWV9.AAAAAAAAAAAAAAAAAAAAAA" },
    },
  ];
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      const [path, query = ""] = (req.url ?? "/").split("?");
      const method = req.method ?? "GET";
      received.push({ method, path, query, body });
      const json = (status: number, payload: unknown) => {
        res.statusCode = status;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(payload));
      };
      const seg = path.split("/");

      if (method === "POST" && path === "/v1/files") {
        return json(200, { id: `file-${++seq}`, object: "file", purpose: "batch" });
      }
      if (method === "GET" && seg[2] === "files" && seg[4] === "content") {
        res.statusCode = 200;
        res.setHeader("content-type", "application/jsonl");
        return res.end(
          JSON.stringify({
            custom_id: "r1",
            response: {
              status_code: 200,
              body: { model: "gpt-4o-2024-08-06", usage: { prompt_tokens: 9, completion_tokens: 3 } },
            },
          }) + "\n",
        );
      }
      if (method === "GET" && seg[2] === "files" && seg.length === 4) {
        return json(200, { id: seg[3], object: "file", purpose: "batch" });
      }
      if (method === "DELETE" && seg[2] === "files" && seg.length === 4) {
        return json(200, { id: seg[3], object: "file", deleted: true });
      }
      if (method === "POST" && path === "/v1/fine_tuning/jobs") {
        return json(200, { ...JSON.parse(body), id: `ftjob-${++seq}`, object: "fine_tuning.job" });
      }
      if (method === "POST" && path === "/v1/batches") {
        const parsed = JSON.parse(body);
        const n = ++seq;
        const batch: StoredBatch = {
          id: `batch-${n}`,
          object: "batch",
          status: "completed",
          endpoint: parsed.endpoint,
          input_file_id: parsed.input_file_id,
          output_file_id: `file-out-${n}`,
          metadata: parsed.metadata ?? null,
        };
        batches.unshift(batch);
        return json(200, batch);
      }
      if (method === "GET" && path === "/v1/batches") {
        const params = new URLSearchParams(query);
        const limit = Number(params.get("limit") ?? "20");
        const after = params.get("after");
        const start = after ? batches.findIndex((b) => b.id === after) + 1 : 0;
        const data = batches.slice(start, start + limit);
        return json(200, {
          object: "list",
          data,
          first_id: data[0]?.id ?? null,
          last_id: data[data.length - 1]?.id ?? null,
          has_more: start + limit < batches.length,
        });
      }
      if (seg[2] === "batches" && seg.length >= 4) {
        const batch = batches.find((b) => b.id === seg[3]);
        if (!batch) return json(404, { error: { message: `no batch ${seg[3]}` } });
        if (method === "POST" && seg[4] === "cancel") {
          return json(200, { ...batch, status: "cancelling" });
        }
        if (method === "GET") return json(200, batch);
      }
      if (method === "POST" && path === "/v1/videos") {
        return json(200, { id: `video_${++seq}`, object: "video", status: "queued", progress: 0 });
      }
      if (method === "GET" && seg[2] === "videos" && seg[4] === "content") {
        res.statusCode = 200;
        res.setHeader("content-type", "video/mp4");
        return res.end("mp4-bytes");
      }
      if (method === "GET" && seg[2] === "videos" && seg.length === 4) {
        return json(200, { id: seg[3], object: "video", status: "completed", progress: 100 });
      }
      return json(404, { error: { message: `no mock for ${method} ${path}` } });
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    received,
    addBatch: (batch) => void batches.unshift(batch),
    close: () =>
      new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}

describe("jobs e2e: objects are scoped to the API key that created them", () => {
  let app: SpawnedApp | undefined;
  let upstream: JobsUpstream | undefined;
  let otlp: MockOtlp | undefined;
  let idp: MockIdp | undefined;
  let etcdReachable = false;
  const keyIds = {} as Record<Caller, string>;
  let jwtKeyId = "";
  let videoModelId = "";
  let seed: SeedClient;
  let pkId = "";

  const call = (who: Caller, method: string, path: string, body?: unknown) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method,
      headers: {
        authorization: `Bearer ${CALLERS[who].plaintext}`,
        ...(body === undefined ? {} : { "content-type": "application/json" }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });

  const upload = async (who: Caller, model: string): Promise<string> => {
    const form = new FormData();
    form.set("purpose", "batch");
    form.set("model", model);
    form.set("file", new Blob(['{"custom_id":"r1"}\n']), "input.jsonl");
    const res = await fetch(`${app!.proxyUrl}/v1/files`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLERS[who].plaintext}` },
      body: form,
    });
    expect(res.status).toBe(200);
    return ((await res.json()) as { id: string }).id;
  };

  const createBatch = async (who: Caller, fileId: string, metadata?: unknown) => {
    const res = await call(who, "POST", "/v1/batches", {
      input_file_id: fileId,
      endpoint: "/v1/chat/completions",
      completion_window: "24h",
      ...(metadata === undefined ? {} : { metadata }),
    });
    expect(res.status).toBe(200);
    return (await res.json()) as { id: string; output_file_id: string; metadata?: Record<string, string> };
  };

  /** The upstream requests a step made, so a refused one can be shown to
   * have reached nothing. */
  const upstreamCallsDuring = async (step: () => Promise<void>) => {
    const before = upstream!.received.length;
    await step();
    return upstream!.received.slice(before);
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startJobsUpstream();
    otlp = await startMockOtlp();
    app = await spawnApp({ idSigningKey: null });
    seed = new SeedClient(etcd, app.etcdPrefix);

    await seed.update("id_signing_key", randomUUID(), { secret: SECRET });
    await seed.createObservabilityExporter({
      name: "jobs-owner-otlp",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlp.url,
    });
    const pk = await seed.createProviderKey({
      display_name: "jobs-owner-pk",
      api_key: "sk-upstream-owner",
      api_base: `${upstream.baseUrl}/v1`,
    });
    pkId = pk.id;
    for (const name of ["owner-m", "owner-get", "owner-list", "owner-jwt"]) {
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o",
        provider_key_id: pk.id,
      });
    }
    // Every answer and request through this Model is screened for a long
    // unbroken string, which the gateway's own ids and tokens are.
    const screened = await seed.createModel({
      display_name: "owner-screened",
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: pk.id,
    });
    for (const hook_point of ["input", "output"]) {
      const rule = await seed.createGuardrail(
        {
          name: `long-string-${hook_point}`,
          enabled: true,
          hook_point,
          kind: "keyword",
          patterns: [{ kind: "regex", value: "[A-Za-z0-9_-]{64,}" }],
        },
        { attach: false },
      );
      await seed.attachGuardrailToModel(rule.id, screened.id);
    }
    for (const name of [UTF8_MODEL, "owner-ip-open", ...IP_RESTRICTED]) {
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o",
        provider_key_id: pk.id,
        ...(IP_RESTRICTED.includes(name) ? { allowed_cidrs: ["203.0.113.0/24"] } : {}),
      });
    }
    await seed.createApiKey({ key_hash: sha256(IP_KEY), allowed_models: [...IP_RESTRICTED, "owner-ip-open"] });
    await seed.createApiKey({ key_hash: sha256(IP_REFUSED_KEY), allowed_models: IP_RESTRICTED });
    videoModelId = (await seed.createModel({
      display_name: "owner-video",
      provider: "openai",
      model_name: "sora-2-mock",
      provider_key_id: pk.id,
    })).id;
    // A token caller of team-1, whose `department` tag its token sets.
    idp = await startMockIdp();
    await seed.createOidcProvider({
      name: "owner-idp",
      issuer: idp.url,
      audiences: ["aisix-gateway"],
      jwks_uri: idp.jwksUrl,
      tag_claims: { department: "department" },
    });
    jwtKeyId = (
      await seed.createApiKey({
        key_hash: sha256("sk-owner-jwt-unused"),
        allowed_models: ["*"],
        jwt_subject: "alice",
        jwt_provider: "owner-idp",
        team_id: "team-1",
        tags: { department: "key-dept" },
      })
    ).id;
    for (const who of Object.keys(CALLERS) as Caller[]) {
      const { plaintext, team } = CALLERS[who];
      const key = await seed.createApiKey({
        key_hash: sha256(plaintext),
        allowed_models: ["*"],
        ...(team ? { team_id: team } : {}),
      });
      keyIds[who] = key.id;
    }

    // Key `e` is seeded last: once it authenticates, every row above
    // (the signing key included) is in the snapshot.
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLERS.e.plaintext}` },
      });
      await res.arrayBuffer();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await otlp?.close();
    await idp?.close();
  });

  test("another key cannot read, download or delete a file, nor batch it", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const file = await upload("c", "owner-m");

    const refused = await upstreamCallsDuring(async () => {
      for (const [method, path] of [
        ["GET", `/v1/files/${file}`],
        ["GET", `/v1/files/${file}/content`],
        ["DELETE", `/v1/files/${file}`],
      ] as const) {
        const res = await call("d", method, path);
        expect(res.status, `${method} ${path}`).toBe(404);
      }
      const batch = await call("d", "POST", "/v1/batches", {
        input_file_id: file,
        endpoint: "/v1/chat/completions",
        completion_window: "24h",
      });
      expect(batch.status).toBe(404);
    });
    expect(refused, "a refused id reaches no upstream").toEqual([]);

    // The owner keeps full use of it.
    expect((await call("c", "GET", `/v1/files/${file}`)).status).toBe(200);
    expect((await call("c", "DELETE", `/v1/files/${file}`)).status).toBe(200);
  });

  test("another key cannot retrieve or cancel a batch, nor a fine-tuning job", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const batch = await createBatch("c", await upload("c", "owner-m"));

    const refused = await upstreamCallsDuring(async () => {
      expect((await call("d", "GET", `/v1/batches/${batch.id}`)).status).toBe(404);
      expect((await call("d", "POST", `/v1/batches/${batch.id}/cancel`)).status).toBe(404);
      expect((await call("d", "GET", `/v1/files/${batch.output_file_id}/content`)).status).toBe(404);
      expect((await call("d", "GET", `/v1/fine_tuning/jobs/${batch.id}`)).status).toBe(404);
      expect((await call("d", "POST", `/v1/fine_tuning/jobs/${batch.id}/cancel`)).status).toBe(404);
    });
    expect(refused).toEqual([]);

    expect((await call("c", "POST", `/v1/batches/${batch.id}/cancel`)).status).toBe(200);
    // The batch's output file belongs to the batch's owner.
    expect((await call("c", "GET", `/v1/files/${batch.output_file_id}/content`)).status).toBe(200);
  });

  test("a teammate shares the objects; a key of another team does not", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const file = await upload("a", "owner-m");

    expect((await call("b", "GET", `/v1/files/${file}`)).status).toBe(200);
    const batch = await createBatch("b", file);
    expect((await call("a", "GET", `/v1/batches/${batch.id}`)).status).toBe(200);

    expect((await call("d", "GET", `/v1/files/${file}`)).status).toBe(404);
    expect((await call("c", "GET", `/v1/batches/${batch.id}`)).status).toBe(404);
  });

  test("a raw provider id, the unsigned id shape and a tampered id are not accepted", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const unsigned = `aisix-${Buffer.from("file-1;model,owner-m").toString("base64url")}`;
    const genuine = await upload("a", "owner-m");
    expect(genuine).toMatch(/^aisix-v2\.[A-Za-z0-9_-]+$/);
    const sealed = Buffer.from(genuine.slice("aisix-v2.".length), "base64url");
    sealed[sealed.length - 1] ^= 1;
    const tampered = `aisix-v2.${sealed.toString("base64url")}`;

    const refused = await upstreamCallsDuring(async () => {
      for (const id of ["file-1", unsigned, tampered]) {
        expect((await call("a", "GET", `/v1/files/${id}?model=owner-m`)).status, id).toBe(404);
        expect((await call("a", "GET", `/v1/files/${id}/content?model=owner-m`)).status, id).toBe(404);
        const batch = await call("a", "POST", "/v1/batches?model=owner-m", {
          input_file_id: id,
          endpoint: "/v1/chat/completions",
          completion_window: "24h",
        });
        expect(batch.status, id).toBe(404);
        const job = await call("a", "POST", "/v1/fine_tuning/jobs?model=owner-m", {
          model: "gpt-4o-mini-2024-07-18",
          training_file: id,
        });
        expect(job.status, id).toBe(404);
      }
      expect((await call("a", "GET", "/v1/batches/batch-foreign?model=owner-m")).status).toBe(404);
    });
    expect(refused).toEqual([]);
  });

  test("GET /v1/files is refused", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const refused = await upstreamCallsDuring(async () => {
      const res = await call("a", "GET", "/v1/files?model=owner-m");
      expect(res.status).toBe(403);
      const body = (await res.json()) as { error: { code: string; message: string } };
      expect(body.error.code).toBe("list_not_supported");
      expect(body.error.message).toMatch(/file/);
    });
    expect(refused).toEqual([]);
  });

  test("a completed batch is billed to its creator when a teammate observes it", async (ctx) => {
    if (!etcdReachable || !app || !otlp) return ctx.skip();
    const batch = await createBatch("a", await upload("a", "owner-get"));

    const got = await call("b", "GET", `/v1/batches/${batch.id}`);
    expect(got.status).toBe(200);
    expect(((await got.json()) as { status: string }).status).toBe("completed");

    const completion = () =>
      otlp!.spans.find(
        (s) =>
          s.attributes["aisix.operation"] === "batch_completion" &&
          s.attributes["aisix.requested_model"] === "owner-get",
      );
    await expect.poll(completion, { timeout: 15_000 }).toBeDefined();
    expect(completion()!.attributes["aisix.api_key_id"]).toBe(keyIds.a);
    expect(completion()!.attributes["aisix.team_id"]).toBe("team-1");
  });

  test("a batch created by a token caller is billed to that token identity", async (ctx) => {
    if (!etcdReachable || !app || !otlp || !idp) return ctx.skip();
    const token = idp.sign(agentClaims(idp.url, { sub: "alice", department: "claim-dept" }));
    const bearer = { authorization: `Bearer ${token}` };
    const form = new FormData();
    form.set("model", "owner-jwt");
    form.set("file", new Blob(['{"custom_id":"r1"}\n']), "input.jsonl");
    const uploaded = await fetch(`${app.proxyUrl}/v1/files`, { method: "POST", headers: bearer, body: form });
    expect(uploaded.status).toBe(200);
    const created = await fetch(`${app.proxyUrl}/v1/batches`, {
      method: "POST",
      headers: { ...bearer, "content-type": "application/json" },
      body: JSON.stringify({
        input_file_id: ((await uploaded.json()) as { id: string }).id,
        endpoint: "/v1/chat/completions",
        completion_window: "24h",
      }),
    });
    expect(created.status).toBe(200);
    const batch = (await created.json()) as { id: string };

    // Neither the id the caller can pass around nor the owner token the
    // provider stores names the person behind the token.
    const sentToProvider = upstream!.received.filter((r) => r.method === "POST" && r.path === "/v1/batches").at(-1)!;
    const ownerToken: string = JSON.parse(sentToProvider.body).metadata.aisix_owner;
    for (const opaque of [batch.id.slice("aisix-".length), ownerToken]) {
      const decoded = Buffer.from(opaque.replace(/^v2\./, ""), "base64url").toString("latin1");
      for (const identity of ["alice", "owner-idp", "claim-dept", jwtKeyId]) {
        expect(decoded, opaque).not.toContain(identity);
      }
    }

    // A teammate holding a plain key observes the completion.
    expect((await call("a", "GET", `/v1/batches/${batch.id}`)).status).toBe(200);

    const completion = () =>
      otlp!.spans.find(
        (s) =>
          s.attributes["aisix.operation"] === "batch_completion" &&
          s.attributes["aisix.requested_model"] === "owner-jwt",
      );
    await expect.poll(completion, { timeout: 15_000 }).toBeDefined();
    expect(completion()!.attributes).toMatchObject({
      "aisix.api_key_id": jwtKeyId,
      "aisix.jwt_subject": "alice",
      "aisix.jwt_provider": "owner-idp",
      "aisix.tags.department": "claim-dept",
    });
  });

  test("a video belongs to the key that submitted it and to its team", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const submitted = await call("a", "POST", "/v1/videos", { model: "owner-video", prompt: "a boat" });
    expect(submitted.status).toBe(200);
    const video = (await submitted.json()) as { id: string };

    const refused = await upstreamCallsDuring(async () => {
      for (const who of ["c", "d"] as const) {
        expect((await call(who, "GET", `/v1/videos/${video.id}`)).status, who).toBe(404);
        expect((await call(who, "GET", `/v1/videos/${video.id}/content`)).status, who).toBe(404);
      }
      // The unsigned id shape of earlier releases.
      const unsigned = Buffer.from(
        `${randomUUID()}:${Buffer.from("owner-video").toString("base64url")}:video_1`,
      ).toString("base64url");
      expect((await call("a", "GET", `/v1/videos/${unsigned}`)).status).toBe(404);
    });
    expect(refused).toEqual([]);

    // The submitter and a teammate poll and download it.
    for (const who of ["a", "b"] as const) {
      const polled = await call(who, "GET", `/v1/videos/${video.id}`);
      expect(polled.status, who).toBe(200);
      expect(((await polled.json()) as { status: string }).status).toBe("completed");
      const content = await call(who, "GET", `/v1/videos/${video.id}/content`);
      expect(content.status, who).toBe(200);
      expect(await content.text()).toBe("mp4-bytes");
    }
  });

  test("a batch list holds the caller's and its team's batches only, retrievable by their ids", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    // E creates batches in this case only, so its list is exactly these.
    const fileE = await upload("e", "owner-m");
    const mineE1 = await createBatch("e", fileE, { aisix_owner: "caller-supplied", note: "kept" });
    const mineE2 = await createBatch("e", fileE);
    const teamA = await createBatch("a", await upload("a", "owner-m"));
    const teamB = await createBatch("b", await upload("b", "owner-m"));

    // The owner token went upstream in place of the caller's value, and
    // the caller's own metadata reads back without it.
    const created = upstream.received.filter((r) => r.method === "POST" && r.path === "/v1/batches");
    const firstCreate = JSON.parse(created[created.length - 4]!.body);
    expect(firstCreate.metadata.note).toBe("kept");
    expect(firstCreate.metadata.aisix_owner).toBeTypeOf("string");
    expect(firstCreate.metadata.aisix_owner).not.toBe("caller-supplied");
    expect(mineE1.metadata).toEqual({ note: "kept" });

    const list = async (who: Caller, query = "") => {
      const res = await call(who, "GET", `/v1/batches?model=owner-m${query}`);
      expect(res.status).toBe(200);
      return (await res.json()) as {
        data: { id: string; metadata?: Record<string, string> | null }[];
        has_more: boolean;
      };
    };

    const ofE = await list("e");
    expect(ofE.data.map((b) => b.id).sort()).toEqual([mineE1.id, mineE2.id].sort());
    for (const entry of ofE.data) {
      expect(entry.metadata?.aisix_owner).toBeUndefined();
      expect((await call("e", "GET", `/v1/batches/${entry.id}`)).status).toBe(200);
    }

    const ofA = await list("a");
    const ids = ofA.data.map((b) => b.id);
    expect(ids).toContain(teamA.id);
    expect(ids).toContain(teamB.id);
    expect(ids).not.toContain(mineE1.id);
    expect(ids).not.toContain(mineE2.id);
    // Nothing the gateway did not create for this team: no foreign or
    // forged entry, no other key's.
    for (const id of ids) {
      expect((await call("a", "GET", `/v1/batches/${id}`)).status, id).toBe(200);
    }
    const ofD = await list("d");
    expect(ofD.data).toEqual([]);

    // Paging walks the caller's own entries.
    const page1 = await list("e", "&limit=1");
    expect(page1.data).toHaveLength(1);
    expect(page1.has_more).toBe(true);
    const page2 = await list("e", `&limit=1&after=${encodeURIComponent(page1.data[0]!.id)}`);
    expect(page2.data).toHaveLength(1);
    expect([page1.data[0]!.id, page2.data[0]!.id].sort()).toEqual([mineE1.id, mineE2.id].sort());

    // Another key's id is not a cursor.
    expect((await call("e", "GET", `/v1/batches?model=owner-m&after=${encodeURIComponent(teamA.id)}`)).status).toBe(404);
  });

  test("the gateway's own ids and owner token are not screened as anyone's text", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const file = await upload("c", "owner-screened");
    const batch = await createBatch("c", file, { note: "kept" });
    expect((await call("c", "GET", `/v1/batches/${batch.id}`)).status).toBe(200);
    expect((await call("c", "POST", `/v1/batches/${batch.id}/cancel`)).status).toBe(200);
    const listed = await call("c", "GET", "/v1/batches?model=owner-screened");
    expect(listed.status).toBe(200);
    const page = (await listed.json()) as { data: { id: string }[] };
    expect(page.data.map((b) => b.id)).toContain(batch.id);
    expect((await call("c", "POST", "/v1/fine_tuning/jobs", { training_file: file, model: "gpt-4o" })).status).toBe(200);

    // The caller's own text is.
    const refused = await call("c", "POST", "/v1/batches", {
      input_file_id: file,
      endpoint: "/v1/chat/completions",
      metadata: { note: "n".repeat(64) },
    });
    expect(refused.status).toBe(422);
  });

  test("an upload goes to the model its header names, or to one its address may use", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const send = async (key: string, model?: string) => {
      const form = new FormData();
      form.set("purpose", "batch");
      form.set("file", new Blob(['{"custom_id":"r1"}\n']), "input.jsonl");
      const res = await fetch(`${app!.proxyUrl}/v1/files`, {
        method: "POST",
        headers: {
          authorization: `Bearer ${key}`,
          // As curl sends it: the name's UTF-8 bytes.
          ...(model ? { "x-aisix-model": Buffer.from(model, "utf8").toString("latin1") } : {}),
        },
        body: form,
      });
      await res.arrayBuffer();
      return res.status;
    };
    expect(await send(CALLERS.a.plaintext, UTF8_MODEL)).toBe(200);
    expect(await send(CALLERS.a.plaintext, "账号二模型")).toBe(404);
    expect(await send(IP_KEY)).toBe(200);
    expect(await send(IP_REFUSED_KEY)).toBe(403);
  });

  test("an object keeps one id across create, retrieve and list", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const file = await upload("a", "owner-m");
    const retrievedFile = await call("a", "GET", `/v1/files/${file}`);
    expect(retrievedFile.status).toBe(200);
    expect(((await retrievedFile.json()) as { id: string }).id).toBe(file);

    const batch = await createBatch("a", file);
    for (const who of ["a", "b"] as const) {
      const retrieved = await call(who, "GET", `/v1/batches/${batch.id}`);
      expect(retrieved.status, who).toBe(200);
      expect(((await retrieved.json()) as { id: string }).id, who).toBe(batch.id);
    }
    const listed = await call("b", "GET", "/v1/batches?model=owner-m");
    expect(listed.status).toBe(200);
    const ids = ((await listed.json()) as { data: { id: string }[] }).data.map((b) => b.id);
    expect(ids.filter((id) => id === batch.id)).toHaveLength(1);
  });

  test("ids, owner tokens and cursors the previous sealing issued keep working", async (ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    // A file id, a batch id and a video id handed to key A (team-1) before
    // the upgrade.
    const file = legacyIds.jobId("file-legacy-1", "owner-m", keyIds.a, "team-1", SECRET);
    const video = legacyIds.videoId(videoModelId, "owner-video", "video_legacy_1", keyIds.a, "team-1", SECRET);
    const reached = await upstreamCallsDuring(async () => {
      for (const who of ["a", "b"] as const) {
        expect((await call(who, "GET", `/v1/files/${file}`)).status, who).toBe(200);
        expect((await call(who, "GET", `/v1/videos/${video}`)).status, who).toBe(200);
      }
    });
    expect(reached.map((r) => r.path)).toEqual([
      "/v1/files/file-legacy-1",
      "/v1/videos/video_legacy_1",
      "/v1/files/file-legacy-1",
      "/v1/videos/video_legacy_1",
    ]);
    // Still owned: another team's key is refused.
    const refused = await upstreamCallsDuring(async () => {
      expect((await call("d", "GET", `/v1/files/${file}`)).status).toBe(404);
      expect((await call("d", "GET", `/v1/videos/${video}`)).status).toBe(404);
    });
    expect(refused).toEqual([]);

    // A batch key C created before the upgrade, listed by its owner token.
    const listOfC = async () => {
      const res = await call("c", "GET", "/v1/batches?model=owner-m");
      expect(res.status).toBe(200);
      return ((await res.json()) as { data: { id: string }[] }).data.map((b) => b.id);
    };
    const before = await listOfC();
    upstream.addBatch({
      id: "batch-legacy-owner",
      object: "batch",
      status: "in_progress",
      endpoint: "/v1/chat/completions",
      input_file_id: "file-legacy-2",
      output_file_id: "file-out-legacy-2",
      metadata: { aisix_owner: legacyIds.ownerToken("owner-m", keyIds.c, null, SECRET) },
    });
    const added = (await listOfC()).filter((id) => !before.includes(id));
    expect(added).toHaveLength(1);
    const retrieved = await upstreamCallsDuring(async () => {
      expect((await call("c", "GET", `/v1/batches/${added[0]}`)).status).toBe(200);
    });
    expect(retrieved.map((r) => r.path)).toEqual(["/v1/batches/batch-legacy-owner"]);
    const listD = await call("d", "GET", "/v1/batches?model=owner-m");
    expect(((await listD.json()) as { data: unknown[] }).data).toEqual([]);

    // A list cursor issued to key C resumes where it pointed.
    const cursor = legacyIds.cursor("batch-legacy-owner", keyIds.c, SECRET);
    const resumed = await upstreamCallsDuring(async () => {
      const res = await call("c", "GET", `/v1/batches?model=owner-m&after=${encodeURIComponent(cursor)}`);
      expect(res.status).toBe(200);
      await res.arrayBuffer();
    });
    expect(new URLSearchParams(resumed[0]!.query).get("after")).toBe("batch-legacy-owner");
  });

  test("an object's id, its batches and their billing survive a rename of its model", async (ctx) => {
    if (!etcdReachable || !app || !upstream || !otlp) return ctx.skip();
    const RENAMER = "sk-owner-renamer";
    const as = (method: string, path: string, body?: unknown) =>
      fetch(`${app!.proxyUrl}${path}`, {
        method,
        headers: { authorization: `Bearer ${RENAMER}`, "content-type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    const row = { provider: "openai", model_name: "gpt-4o", provider_key_id: pkId };
    const model = await seed.createModel({ ...row, display_name: "rename-before" });
    // Its member stays out of the key's reach under its own name.
    const member = await seed.createModel({ ...row, display_name: "rename-member" });
    const routing = { strategy: "failover", targets: [{ model: "rename-member" }] };
    const group = await seed.createModel({ display_name: "rename-group-before", routing });
    const key = await seed.createApiKey({
      key_hash: sha256(RENAMER),
      allowed_models: [],
      allowed_model_ids: [model.id, group.id],
    });
    const modelNames = async () => {
      const res = await as("GET", "/v1/models");
      const body = (await res.json()) as { data?: { id: string }[] };
      return (body.data ?? []).map((m) => m.id).sort();
    };
    await expect.poll(modelNames, { timeout: 15_000 }).toEqual(["rename-before", "rename-group-before"]);

    const form = new FormData();
    form.set("model", "rename-before");
    form.set("file", new Blob(['{"custom_id":"r1"}\n']), "input.jsonl");
    const uploaded = await fetch(`${app.proxyUrl}/v1/files`, {
      method: "POST",
      headers: { authorization: `Bearer ${RENAMER}` },
      body: form,
    });
    expect(uploaded.status).toBe(200);
    const file = ((await uploaded.json()) as { id: string }).id;
    const newBatch = async () => {
      const res = await as("POST", "/v1/batches", {
        input_file_id: file,
        endpoint: "/v1/chat/completions",
        completion_window: "24h",
      });
      expect(res.status).toBe(200);
      return ((await res.json()) as { id: string }).id;
    };
    const batch = await newBatch();
    const newVideo = async (name: string) => {
      const res = await as("POST", "/v1/videos", { model: name, prompt: "a cat" });
      expect(res.status).toBe(200);
      return ((await res.json()) as { id: string }).id;
    };
    const video = await newVideo("rename-before");
    const groupVideo = await newVideo("rename-group-before");

    // The old name goes to a model of another account.
    await seed.update("models", model.id, { ...row, display_name: "rename-after" });
    await seed.update("models", group.id, { display_name: "rename-group-after", routing });
    const otherPk = await seed.createProviderKey({
      display_name: "rename-other-pk",
      api_key: "sk-other",
      api_base: "http://127.0.0.1:9/v1",
    });
    await seed.createModel({ ...row, display_name: "rename-before", provider_key_id: otherPk.id });
    await expect.poll(modelNames, { timeout: 15_000 }).toEqual(["rename-after", "rename-group-after"]);

    for (const [method, path] of [
      ["GET", `/v1/files/${file}`],
      ["GET", `/v1/files/${file}/content`],
      ["POST", `/v1/batches/${batch}/cancel`],
      ["GET", `/v1/videos/${video}`],
      ["GET", `/v1/videos/${groupVideo}`],
    ] as const) {
      const res = await as(method, path);
      expect(res.status, `${method} ${path}`).toBe(200);
      const text = await res.text();
      if (!path.endsWith("/content")) {
        expect(JSON.parse(text).id).toBe(path.split("/")[3]);
      }
    }
    const polled = async (id: string) => (await (await as("GET", `/v1/videos/${id}`)).json()) as { model: string };
    expect((await polled(video)).model).toBe("rename-after");
    expect((await polled(groupVideo)).model).toBe("rename-group-after");
    // The member's id is no way in: the key was never granted it.
    const direct = signedVideoId(member.id, "rename-member", "video_direct", key.id, null, SECRET);
    expect((await as("GET", `/v1/videos/${direct}`)).status).toBe(404);
    // An id that records its model by name alone finds the row's own name.
    const byName = signedVideoId(model.id, "rename-gone", "video_by_name", key.id, null, SECRET);
    expect((await as("GET", `/v1/videos/${byName}`)).status).toBe(200);
    const later = await newBatch();

    // Observed by a list only, both are billed to the model they ran on.
    const listed = await as("GET", "/v1/batches?model=rename-after");
    expect(listed.status).toBe(200);
    const ids = ((await listed.json()) as { data: { id: string }[] }).data.map((b) => b.id);
    expect(ids).toEqual([later, batch]);
    const billed = () =>
      otlp!.spans.filter(
        (s) =>
          s.attributes["aisix.operation"] === "batch_completion" &&
          s.attributes["aisix.api_key_id"] === key.id,
      );
    await expect.poll(() => billed().length, { timeout: 15_000 }).toBe(2);
    for (const span of billed()) {
      expect(span.attributes["aisix.requested_model"]).toBe("rename-after");
    }
  });

  test("an id that records its model by name alone keeps working, unchanged", async (ctx) => {
    if (!etcdReachable || !app) return ctx.skip();
    const id = signedJobId("file-by-name", "owner-m", keyIds.a, "team-1", SECRET);
    const reached = await upstreamCallsDuring(async () => {
      const res = await call("a", "GET", `/v1/files/${id}`);
      expect(res.status).toBe(200);
      expect(((await res.json()) as { id: string }).id).toBe(id);
    });
    expect(reached.map((r) => r.path)).toEqual(["/v1/files/file-by-name"]);
  });

  test("a list that observes a completed batch bills it to its creator", async (ctx) => {
    if (!etcdReachable || !app || !otlp) return ctx.skip();
    // Created by A and never retrieved: only a list can see it complete.
    await createBatch("a", await upload("a", "owner-list"));

    expect((await call("b", "GET", "/v1/batches?model=owner-m")).status).toBe(200);

    const completion = () =>
      otlp!.spans.find(
        (s) =>
          s.attributes["aisix.operation"] === "batch_completion" &&
          s.attributes["aisix.requested_model"] === "owner-list",
      );
    await expect.poll(completion, { timeout: 15_000 }).toBeDefined();
    expect(completion()!.attributes["aisix.api_key_id"]).toBe(keyIds.a);
  });
});

describe("jobs e2e: without a signing key the surface is unavailable", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const CALLER = "sk-owner-nokey";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    app = await spawnApp({ idSigningKey: null });
    seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "nokey-pk",
      api_key: "sk-unused",
      api_base: "http://127.0.0.1:9/v1",
    });
    await seed.createModel({
      display_name: "nokey-m",
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({ key_hash: sha256(CALLER), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      if (res.status !== 200) return false;
      const body = (await res.json()) as { data?: { id?: string }[] };
      return (body.data ?? []).some((m) => m.id === "nokey-m");
    });
  });

  afterAll(async () => {
    await app?.exit();
  });

  test("files, batches, fine-tuning and videos answer 503 until the environment has a key", async (ctx) => {
    if (!etcdReachable || !app || !seed) return ctx.skip();
    const auth = { authorization: `Bearer ${CALLER}` };
    const form = new FormData();
    form.set("model", "nokey-m");
    form.set("file", new Blob(["{}\n"]), "x.jsonl");

    const responses = [
      await fetch(`${app.proxyUrl}/v1/files`, { method: "POST", headers: auth, body: form }),
      await fetch(`${app.proxyUrl}/v1/files/aisix-x.y`, { headers: auth }),
      await fetch(`${app.proxyUrl}/v1/batches?model=nokey-m`, { headers: auth }),
      await fetch(`${app.proxyUrl}/v1/batches/aisix-x.y`, { headers: auth }),
      await fetch(`${app.proxyUrl}/v1/fine_tuning/jobs?model=nokey-m`, { headers: auth }),
      await fetch(`${app.proxyUrl}/v1/videos/x.y`, { headers: auth }),
      await fetch(`${app.proxyUrl}/v1/videos`, {
        method: "POST",
        headers: { ...auth, "content-type": "application/json" },
        body: JSON.stringify({ model: "nokey-m", prompt: "a boat" }),
      }),
    ];
    for (const res of responses) {
      expect(res.status, res.url).toBe(503);
      const body = (await res.json()) as { error: { code: string } };
      expect(body.error.code).toBe("id_signing_key_unavailable");
    }
    // Nothing else is affected.
    expect((await fetch(`${app.proxyUrl}/v1/models`, { headers: auth })).status).toBe(200);

    // The environment's key arrives: the surface opens.
    await seed.update("id_signing_key", randomUUID(), { secret: SECRET });
    await waitConfigPropagation(async () => {
      // An id this environment never signed: unknown once a key is loaded.
      const res = await fetch(`${app!.proxyUrl}/v1/files/aisix-x.y`, { headers: auth });
      return res.status === 404;
    });
  });
});
