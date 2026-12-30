// What a batch runs, and what it is billed for, is in its files.
//
// The lines of a batch's input file name the models it runs, so a key
// limited to certain models can only create a batch whose lines name models
// it may call, by the upstream name the provider knows them by. A line that
// is not JSON cannot be checked, so it refuses the batch too. The check reads the file as stored by the provider
// when the batch is created, because a teammate may have uploaded it. A line
// naming the Model the file was uploaded for is handed to the provider under
// the upstream name, and the sealed response and file ids a line names are
// opened for their owner, as in a direct request. A finished batch's usage is read from its output file,
// in the shape of whichever endpoint the lines ran on, over the account the
// batch ran on and however many batches one request observes; a file download
// is relayed as it arrives.
import { createHash } from "node:crypto";
import { createServer, type IncomingHttpHeaders, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  signedJobId,
  AdminClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

const LIMITED = "sk-batch-limited";
const LIMITED_MATE = "sk-batch-limited-mate";
const FREE = "sk-batch-free";
const OUTSIDER = "sk-batch-outsider";
const SETTLER = "sk-batch-settler";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

/** An upstream that stores the files it is sent and completes every batch. */
class BatchUpstream {
  readonly calls: string[] = [];
  readonly files = new Map<string, string>();
  /** Answers a file download in place of the stored bytes. */
  readonly downloads = new Map<string, (res: ServerResponse, headers: IncomingHttpHeaders) => void>();
  /** The output file of the batches created from now on. */
  outputFile = "";
  /** Their status. */
  status = "completed";
  /** The id of the next response. */
  responseId = "";
  private readonly batches = new Map<string, Record<string, unknown>>();
  private seq = 0;
  private constructor(private readonly server: Server) {}

  static async start(): Promise<BatchUpstream> {
    let self: BatchUpstream | undefined;
    const server = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => self!.answer(req.method ?? "GET", req.url ?? "/", Buffer.concat(chunks), res, req.headers));
    });
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    self = new BatchUpstream(server);
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    return self;
  }

  get baseUrl(): string {
    return `http://127.0.0.1:${(this.server.address() as AddressInfo).port}/v1`;
  }

  close(): Promise<void> {
    this.server.closeAllConnections();
    return new Promise((r) => this.server.close(() => r()));
  }

  private answer(
    method: string,
    url: string,
    body: Buffer,
    res: ServerResponse,
    headers: IncomingHttpHeaders,
  ): void {
    const path = url.split("?")[0];
    this.calls.push(`${method} ${path}`);
    const json = (status: number, payload: unknown) => {
      res.writeHead(status, { "content-type": "application/json" });
      res.end(JSON.stringify(payload));
    };
    const [, , kind, id, sub] = path.split("/");
    if (method === "POST" && path === "/v1/responses") {
      return json(200, { id: this.responseId, object: "response", status: "completed", model: "up-first", output: [] });
    }
    if (method === "POST" && path === "/v1/files") {
      const file = `file-${++this.seq}`;
      const text = body.toString("utf8");
      const part = text.slice(text.indexOf('name="file"'));
      const start = part.indexOf("\r\n\r\n") + 4;
      this.files.set(file, part.slice(start, part.indexOf("\r\n--", start)));
      return json(200, { id: file, object: "file", purpose: "batch" });
    }
    if (kind === "files" && sub === "content") {
      const scripted = this.downloads.get(id);
      if (scripted) return scripted(res, headers);
      const stored = this.files.get(id);
      if (stored === undefined) {
        return json(404, { error: { message: "No such File object", type: "invalid_request_error" } });
      }
      res.writeHead(200, { "content-type": "application/jsonl" });
      return void res.end(stored);
    }
    if (method === "POST" && path === "/v1/batches") {
      const { input_file_id, metadata } = JSON.parse(body.toString("utf8"));
      const batch = {
        id: `batch-${++this.seq}`,
        object: "batch",
        status: this.status,
        input_file_id,
        output_file_id: this.outputFile,
        metadata,
      };
      this.batches.set(batch.id, batch);
      return json(200, batch);
    }
    if (method === "GET" && path === "/v1/batches") {
      return json(200, { object: "list", data: [...this.batches.values()].reverse(), has_more: false });
    }
    const batch = kind === "batches" ? this.batches.get(id) : undefined;
    return batch ? json(200, batch) : json(404, { error: { message: `no mock for ${method} ${path}` } });
  }
}

describe("batch input models, output usage and file downloads", () => {
  let app: SpawnedApp | undefined;
  let fenced: SpawnedApp | undefined;
  let upstream: BatchUpstream | undefined;
  let otlp: MockOtlp | undefined;
  let etcdReachable = false;
  let limitedKeyId = "";
  let freeKeyId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await BatchUpstream.start();
    otlp = await startMockOtlp();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "batch-models-otlp",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlp.url,
      content_mode: "full",
    });
    const pk = async (name: string) =>
      (await seed.createProviderKey({ display_name: name, api_key: "sk-up", api_base: upstream!.baseUrl })).id;
    const near = await pk("batch-near");
    const far = await pk("batch-far");
    const model = (display_name: string, model_name: string, provider_key_id: string) =>
      seed.createModel({ display_name, provider: "openai", model_name, provider_key_id, cooldown: { enabled: true } });
    await model("bm-first", "up-first", near);
    await model("bm-second", "up-second", near);
    await model("bm-hidden", "up-hidden", near);
    await model("bm-tuned/*", "ft:*", near);
    await model("bm-tenant/*", "up-tenant", near);
    // The gateway's name of one model is the provider's name of another.
    await model("gpt-4o", "gpt-4o-mini", near);
    // Served under its own name, on another provider key.
    await model("bm-same", "bm-same", far);
    await seed.createModel({
      display_name: "bm-group",
      routing: { strategy: "failover", targets: [{ model: "bm-first" }], max_fallbacks: 0 },
    });
    // Callable, but on another provider key.
    await model("bm-far", "up-far", far);
    const org = await seed.createProviderKey({
      display_name: "batch-org",
      api_key: "sk-up",
      api_base: upstream.baseUrl,
      request: {
        default_headers: { "OpenAI-Organization": "org-batch" },
        forward_client_headers: ["x-caller-token"],
      },
    });
    await model("bm-org", "up-org", org.id);
    await seed.createApiKey({ key_hash: sha256(SETTLER), allowed_models: ["*"] });

    const limited = { allowed_models: ["bm-first", "bm-second", "bm-tuned/*", "bm-tenant/prod", "gpt-4o", "bm-same", "bm-far", "bm-gone", "bm-group"], team_id: "team-1" };
    limitedKeyId = (await seed.createApiKey({ key_hash: sha256(LIMITED), ...limited })).id;
    await seed.createApiKey({ key_hash: sha256(LIMITED_MATE), ...limited });
    await seed.createApiKey({ key_hash: sha256(OUTSIDER), allowed_models: ["*"], team_id: "team-2" });
    freeKeyId = (await seed.createApiKey({ key_hash: sha256(FREE), allowed_models: ["*"], team_id: "team-1" })).id;
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${FREE}` } });
      await res.arrayBuffer();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await fenced?.exit();
    await upstream?.close();
    await otlp?.close();
  });

  const upload = async (key: string, content: string, fields: Record<string, string>, on = app!): Promise<string> => {
    const form = new FormData();
    for (const [name, value] of Object.entries(fields)) form.set(name, value);
    form.set("file", new Blob([content]), "input.jsonl");
    const res = await fetch(`${on.proxyUrl}/v1/files`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}` },
      body: form,
    });
    expect(res.status).toBe(200);
    return ((await res.json()) as { id: string }).id;
  };
  const createBatch = async (key: string, fileId: string, from?: string, on = app!) => {
    const before = upstream!.calls.length;
    const res = await fetch(`${on.proxyUrl}/v1/batches`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${key}`,
        "content-type": "application/json",
        ...(from ? { "x-forwarded-for": from } : {}),
      },
      body: JSON.stringify({ input_file_id: fileId, endpoint: "/v1/responses", completion_window: "24h" }),
    });
    return { status: res.status, id: res.headers.get("x-aisix-request-id"), json: (await res.json()) as any, calls: upstream!.calls.slice(before) };
  };
  const line = (model: string, n = 1) =>
    JSON.stringify({ custom_id: `r${n}`, method: "POST", url: "/v1/responses", body: { model, input: "hi" } });
  const uploadFor = (key: string, content: string) => upload(key, content, { purpose: "batch", model: "bm-first" });
  const observe = async (path: string) => {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      headers: { authorization: `Bearer ${SETTLER}`, "x-caller-token": "observer" },
    });
    expect(res.status, path).toBe(200);
    await res.arrayBuffer();
  };
  /** Batches of the settler's, each with an output file that names `ran`. */
  const createRan = async (model: string, ran: string) => {
    const file = `file-out-${ran}`;
    upstream!.files.set(file, JSON.stringify({ response: { body: { model: ran, usage: { prompt_tokens: 1, completion_tokens: 1 } } } }));
    upstream!.outputFile = file;
    const created = await createBatch(SETTLER, await upload(SETTLER, line("up-first"), { model }));
    expect(created.status).toBe(200);
    return created.json.id as string;
  };
  const billedModels = (prefix: string) =>
    otlp!.spans
      .filter((s) => s.attributes["aisix.operation"] === "batch_completion")
      .map((s) => String(s.attributes["gen_ai.response.model"]))
      .filter((m) => m.startsWith(prefix))
      .sort();

  test("a limited key's batch may name the models the key may call", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const content = [
      line("up-first"), // the upstream name of the batch's own Model
      line("up-second"), // of another Model on the same provider key
      line("ft:custom"), // of a wildcard Model on it
      line("up-tenant"), // of one the key may call under a single alias
      line("gpt-4o-mini"),
      line("bm-same"), // a name that means the same model to both
      JSON.stringify({ custom_id: "no-model", body: { input: "hi" } }),
      "",
    ].join("\n");
    const created = await createBatch(LIMITED, await uploadFor(LIMITED, content));
    expect(created.status, JSON.stringify(created.json)).toBe(200);
  });

  test("any other model refuses the batch, naming the model and the line", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    for (const model of ["bm-hidden", "up-hidden", "up-far", "never-heard-of", "bm-gone", "bm-second", "gpt-4o"]) {
      const file = await uploadFor(LIMITED, [line("bm-first"), "", line(model)].join("\n"));
      const refused = await createBatch(LIMITED, file);
      expect(refused.status, model).toBe(403);
      expect(refused.json.error).toEqual({
        message: `API key is not allowed to use model "${model}" (line 3 of the batch input file)`,
        type: "permission_denied",
      });
      expect(refused.calls, "the batch is not created").not.toContain("POST /v1/batches");
    }
    // The records of the refusals hold the answer, not the file read for it.
    const records = () =>
      otlp!.spans.map((s) => JSON.stringify(s.attributes)).filter((a) => a.includes("batch input file"));
    await expect.poll(() => records().length, { timeout: 15_000 }).toBeGreaterThanOrEqual(5);
    expect(otlp!.spans.map((s) => JSON.stringify(s.attributes)).filter((a) => a.includes("custom_id"))).toEqual([]);
  });

  test("a line that is not JSON refuses a limited key's batch", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const nan = '{"custom_id":"r1","n":NaN,"body":{"model":"up-hidden"}}';
    for (const bad of ["not json", nan, `${line("up-first")} x`]) {
      const file = await uploadFor(LIMITED, [line("up-first"), "", bad].join("\n"));
      const refused = await createBatch(LIMITED, file);
      expect(refused.status, bad).toBe(400);
      expect(refused.json.error).toEqual({
        message: "line 3 of the batch input file could not be read as JSON, so its model could not be checked",
        type: "invalid_request_error",
      });
      expect(refused.calls).not.toContain("POST /v1/batches");
    }
    // The provider reports it to a key that may use every model.
    expect((await createBatch(FREE, await uploadFor(FREE, "not json"))).status).toBe(200);
  });

  test("a line's model is subject to the address limits of its Models", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    fenced = await spawnApp({ realIp: { trusted_proxies: ["127.0.0.1/32"], recursive: true } });
    const seed = new SeedClient(new EtcdClient(), fenced.etcdPrefix);
    const provider_key_id = (
      await seed.createProviderKey({ display_name: "fenced", api_key: "sk-up", api_base: upstream!.baseUrl })
    ).id;
    const model = (display_name: string, model_name: string, limits = {}) =>
      seed.createModel({ display_name, provider: "openai", model_name, provider_key_id, ...limits });
    const allowed_cidrs = ["10.0.0.0/8"];
    await model("ip-open", "up-open");
    await model("ip-fenced", "up-fenced", { allowed_cidrs });
    await model("ip-twice", "up-twice", { allowed_cidrs });
    await model("ip-twice-open", "up-twice");
    await seed.createApiKey({ key_hash: sha256(LIMITED), allowed_models: ["ip-open", "ip-fenced", "ip-twice", "ip-twice-open"] });
    await seed.createApiKey({ key_hash: sha256(FREE), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${fenced!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${FREE}` } });
      await res.arrayBuffer();
      return res.status === 200;
    });

    const [inside, outside] = ["10.1.2.3", "203.0.113.7"];
    const run = async (key: string, from: string, ...lines: string[]) => {
      const file = await upload(key, lines.join("\n"), { purpose: "batch", model: "ip-open" }, fenced);
      return createBatch(key, file, from, fenced);
    };
    for (const key of [LIMITED, FREE]) {
      const refused = await run(key, outside, line("up-open"), line("up-fenced"));
      expect(refused.status).toBe(403);
      expect(refused.json.error).toEqual({
        message: 'Access denied: your client IP is not allowed to access model "up-fenced" (line 2 of the batch input file)',
        type: "permission_denied",
        code: "ip_restricted",
      });
      expect(refused.calls).not.toContain("POST /v1/batches");
      expect((await run(key, inside, line("up-open"), line("up-fenced"))).status).toBe(200);
      // Another Model stands for the same upstream model without a limit.
      expect((await run(key, outside, line("up-open"), line("up-twice"))).status).toBe(200);
    }

    // What no Model stands for stays open to a key that may use every model.
    expect((await run(FREE, outside, line("never-heard-of"))).status).toBe(200);
    expect((await run(FREE, outside, "not json")).status).toBe(400);
    const admitted = await run(FREE, inside, "not json");
    expect(admitted.calls, "no limit excludes this caller, so the file is not read").toEqual(["POST /v1/batches"]);
  });

  test("the key that runs the file is the one checked", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    // Uploaded by a teammate that may use everything.
    const file = await uploadFor(FREE, line("up-hidden"));
    expect((await createBatch(LIMITED, file)).status).toBe(403);
    const free = await createBatch(FREE, file);
    expect(free.status).toBe(200);
    expect(free.calls, "an unlimited key costs no extra call").toEqual(["POST /v1/batches"]);
  });

  test("an input file that cannot be read creates no batch", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const gone = await createBatch(LIMITED, signedJobId("file-gone", "bm-first", limitedKeyId, "team-1"));
    expect(gone.status).toBe(404);
    expect(gone.json.error.message).toBe("No such File object");
    expect(gone.calls).toEqual(["GET /v1/files/file-gone/content"]);

    // Ends before its declared length: what was not read was not checked.
    upstream!.downloads.set("file-cut", (res) => {
      res.writeHead(200, { "content-type": "application/jsonl", "content-length": "1000" });
      res.write(`${line("up-first")}\n`, () => res.destroy());
    });
    const cut = await createBatch(LIMITED, signedJobId("file-cut", "bm-first", limitedKeyId, "team-1"));
    expect(cut.status).toBe(502);
    await expect.poll(() => otlp!.spans.filter((s) => s.attributes["aisix.request_id"] === cut.id).length, { timeout: 15_000 }).toBeGreaterThan(0);
    expect(otlp!.spans.map((s) => JSON.stringify(s.attributes)).filter((a) => a.includes("custom_id"))).toEqual([]);
    expect(cut.calls).toEqual(["GET /v1/files/file-cut/content"]);
  });

  test("a line naming the upload's Model is stored under the upstream name", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const other = '{ "custom_id":"b",\t"body": {"model":"bm-second","temperature":1.0} }\r\n';
    const spaced = '{"custom_id":"c", "body": { "model" : "bm-first", "n": 1.50, "input":"bm-first"} }\n';
    const content = `${line("bm-first")}\n${other}\nnot json bm-first\n${spaced}${line("up-first")}`;
    await uploadFor(FREE, content);
    expect([...upstream!.files.values()].at(-1)).toBe(
      `${line("up-first")}\n${other}\nnot json bm-first\n${spaced.replace('"model" : "bm-first"', '"model" : "up-first"')}${line("up-first")}`,
    );

    // Another purpose, or no named Model: the file is relayed as uploaded.
    for (const fields of [{ purpose: "user_data", model: "bm-first" }, { purpose: "batch" }]) {
      await upload(FREE, content, fields as Record<string, string>);
      expect([...upstream!.files.values()].at(-1)).toBe(content);
    }
  });

  test("the sealed ids a line names are stored as the provider's own", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    upstream!.responseId = "resp_up_1";
    const answered = await fetch(`${app!.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: { authorization: `Bearer ${LIMITED}`, "content-type": "application/json" },
      body: JSON.stringify({ model: "bm-group", input: "hi" }),
    });
    const response = ((await answered.json()) as { id: string }).id;
    expect(response).toMatch(/^resp_aisix-/);
    const file = await upload(LIMITED, "x", { purpose: "user_data", model: "bm-first" });
    const rawFile = [...upstream!.files.keys()].at(-1)!;

    // One line per place an id can stand, in spellings a re-encoding would
    // change, between lines that name none.
    const content = (responseId: string, fileId: string) =>
      [
        '{ "custom_id":"plain",\t"body": {"model":"up-first","temperature":1.0} }\r',
        `{"body": {"model":"bm-first","n":1.50, "previous_response_id" : "${responseId}","input":"\\u0068i"}}`,
        `{"body":{"prompt_cache_options":{"comparison_response_id":"${responseId}"}}}`,
        `{"body":{"messages":[{"role":"user","content":[{"type":"file","file":{"file_id":"${fileId}"}}]}]}}\r`,
        `{"body":{"input":[{"role":"user","content":[{"type":"input_file","file_id":"${fileId}"},{"type":"input_image","file_id":"${fileId}"}]}]}}`,
        `{"body":{"tools":[{"type":"code_interpreter","container":{"type":"auto","file_ids":["file-raw", "${fileId}"]}}]}}`,
        '{"body":{"previous_response_id":"resp_raw","input":"about aisix-gateway"}}',
        "not json aisix-",
        "",
      ].join("\n");
    const stored = () => [...upstream!.files.values()].at(-1);
    // A teammate's upload, without and with a named Model.
    await upload(FREE, content(response, file), { purpose: "batch" });
    expect(stored()).toBe(content("resp_up_1", rawFile));
    await uploadFor(FREE, content(response, file));
    expect(stored()).toBe(content("resp_up_1", rawFile).replace('"model":"bm-first"', '"model":"up-first"'));
    // Another purpose is no batch: its bytes are the caller's.
    await upload(FREE, content(response, file), { purpose: "user_data" });
    expect(stored()).toBe(content(response, file));

    for (const [body, message, code, param] of [
      [{ previous_response_id: response }, `Previous response with id '${response}' not found.`, "previous_response_not_found", "previous_response_id"],
      [{ input: [{ type: "input_file", file_id: file }] }, `No such object: ${file}`, "not_found", undefined],
      [{ messages: [{ role: "user", content: [{ type: "file", file: { file_id: file } }] }] }, `No such object: ${file}`, "not_found", undefined],
    ] as const) {
      const before = upstream!.calls.length;
      const form = new FormData();
      form.set("purpose", "batch");
      form.set("file", new Blob([`${line("up-first")}\n\n${JSON.stringify({ body })}\n`]), "input.jsonl");
      const refused = await fetch(`${app!.proxyUrl}/v1/files`, {
        method: "POST",
        headers: { authorization: `Bearer ${OUTSIDER}` },
        body: form,
      });
      expect(refused.status).toBe(404);
      expect(((await refused.json()) as any).error).toEqual({
        message: `${message} (line 3 of the batch input file)`,
        type: "invalid_request_error",
        code,
        ...(param ? { param } : {}),
      });
      expect(upstream!.calls.slice(before)).toEqual([]);
    }
  });

  test("usage is counted in the shape each line's endpoint reports it", async (ctx) => {
    if (!etcdReachable || !otlp) return ctx.skip();
    const out = (body: unknown) => JSON.stringify({ custom_id: "r", response: { status_code: 200, body } });
    upstream!.files.set(
      "file-out-mixed",
      [
        out({
          model: "resp-model",
          usage: { input_tokens: 100, output_tokens: 20, total_tokens: 120, input_tokens_details: { cached_tokens: 40 } },
        }),
        out({
          model: "resp-model",
          usage: { input_tokens: 11, output_tokens: 2, total_tokens: 13, input_tokens_details: { cached_tokens: 0 } },
        }),
        out({
          model: "chat-model",
          usage: { prompt_tokens: 7, completion_tokens: 5, total_tokens: 12, prompt_tokens_details: { cached_tokens: 3 } },
        }),
        JSON.stringify({ custom_id: "failed", response: null, error: { message: "x" } }),
      ].join("\n"),
    );
    upstream!.outputFile = "file-out-mixed";
    const batch = await createBatch(FREE, await uploadFor(FREE, line("up-second")));
    const got = await fetch(`${app!.proxyUrl}/v1/batches/${batch.json.id}`, {
      headers: { authorization: `Bearer ${FREE}` },
    });
    expect(got.status).toBe(200);
    await got.arrayBuffer();

    const rows = () =>
      otlp!.spans
        .filter((s) => s.attributes["aisix.operation"] === "batch_completion")
        .map((s) => [
          s.attributes["gen_ai.response.model"],
          s.attributes["gen_ai.usage.input_tokens"],
          s.attributes["gen_ai.usage.output_tokens"],
          s.attributes["gen_ai.usage.cache_read.input_tokens"],
        ])
        .sort();
    await expect.poll(() => rows().length, { timeout: 15_000 }).toBe(2);
    expect(rows()).toEqual([
      ["chat-model", 7, 5, 3],
      ["resp-model", 111, 22, 40],
    ]);
  });

  test("a batch is billed over the headers its provider key configures", async (ctx) => {
    if (!etcdReachable || !otlp) return ctx.skip();
    const seen: Record<string, unknown> = {};
    const strict = (ran: string) =>
      upstream!.downloads.set(`file-out-${ran}`, (res, headers) => {
        seen[ran] = headers["x-caller-token"];
        res.statusCode = headers["openai-organization"] === "org-batch" ? 200 : 401;
        res.end(upstream!.files.get(`file-out-${ran}`));
      });
    strict("org-listed");
    await createRan("bm-org", "org-listed");
    await observe("/v1/batches?model=bm-org");
    await expect.poll(() => billedModels("org-"), { timeout: 15_000 }).toEqual(["org-listed"]);

    strict("org-retrieved");
    await observe(`/v1/batches/${await createRan("bm-org", "org-retrieved")}`);
    await expect.poll(() => billedModels("org-"), { timeout: 15_000 }).toEqual(["org-listed", "org-retrieved"]);
    // Listed batches may be another caller's; a retrieved one is this call's.
    expect(seen).toEqual({ "org-listed": undefined, "org-retrieved": "observer" });
  });

  test("every finished batch one list observes is billed, however many there are", async (ctx) => {
    if (!etcdReachable || !otlp) return ctx.skip();
    const names = Array.from({ length: 12 }, (_, i) => `many-${String(i).padStart(2, "0")}`);
    const held: Array<() => void> = [];
    for (const name of names) {
      await createRan("bm-first", name);
      upstream!.downloads.set(`file-out-${name}`, (res) => {
        held.push(() => res.end(upstream!.files.get(`file-out-${name}`)));
      });
    }
    await observe("/v1/batches?model=bm-first&limit=100");
    await expect.poll(() => held.length, { timeout: 15_000 }).toBe(8);
    held.splice(0).forEach((finish) => finish());
    await expect.poll(() => held.length, { timeout: 15_000 }).toBe(4);
    held.splice(0).forEach((finish) => finish());
    await expect.poll(() => billedModels("many-"), { timeout: 15_000 }).toEqual(names);
  });

  test("a batch that ended early is billed for the lines it ran", async (ctx) => {
    if (!etcdReachable || !otlp) return ctx.skip();
    try {
      for (const status of ["in_progress", "cancelling", "expired", "cancelled", "failed"]) {
        upstream!.status = status;
        await observe(`/v1/batches/${await createRan("bm-first", `ended-${status}`)}`);
      }
    } finally {
      upstream!.status = "completed";
    }
    await expect
      .poll(() => billedModels("ended-"), { timeout: 15_000 })
      .toEqual(["ended-cancelled", "ended-expired", "ended-failed"]);
    expect(upstream!.calls).not.toContain("GET /v1/files/file-out-ended-cancelling/content");
  });

  test("a file download is relayed as it arrives", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    let finish = () => {};
    upstream!.downloads.set("file-slow", (res) => {
      res.writeHead(200, { "content-type": "application/x-custom", "content-length": "10" });
      res.write("first");
      finish = () => res.end("-last");
    });
    const get = (raw: string, init: RequestInit = {}) =>
      fetch(`${app!.proxyUrl}/v1/files/${signedJobId(raw, "bm-first", freeKeyId, "team-1")}/content`, {
        ...init,
        headers: { authorization: `Bearer ${FREE}` },
      });
    const recorded = (res: Response) =>
      expect.poll(() =>
        otlp!.spans
          .filter((s) => s.name === "files up-first" && s.attributes["aisix.request_id"] === res.headers.get("x-aisix-request-id"))
          .map((s) => [s.attributes["http.response.status_code"], s.attributes["aisix.error_class"]]),
      { timeout: 15_000 });
    // Answered while the upstream still holds the rest back.
    const res = await get("file-slow");
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toBe("application/x-custom");
    expect(res.headers.get("content-length")).toBe("10");
    const reader = res.body!.getReader();
    const received: Buffer[] = [];
    const text = () => Buffer.concat(received).toString();
    while (text().length < 5) received.push(Buffer.from((await reader.read()).value!));
    expect(text()).toBe("first");
    finish();
    for (let next = await reader.read(); !next.done; next = await reader.read()) {
      received.push(Buffer.from(next.value));
    }
    expect(text()).toBe("first-last");

    upstream!.downloads.set("file-empty", (empty) => {
      empty.writeHead(200, { "content-length": "0" }).end();
    });
    const empty = await get("file-empty");
    expect(await empty.text()).toBe("");
    await recorded(empty).toEqual([[200, undefined]]);
    upstream!.downloads.set("file-none", (none) => none.writeHead(204).end());
    await recorded(await get("file-none")).toEqual([[204, undefined]]);
    await recorded(await get("file-slow", { method: "HEAD" })).toEqual([[200, undefined]]);

    // A caller that leaves is no failure of the provider.
    const abort = new AbortController();
    const left = await get("file-slow", { signal: abort.signal });
    await left.body!.getReader().read();
    abort.abort();
    await recorded(left).toEqual([[499, "client_disconnected"]]);

    const status = async () =>
      (await new AdminClient(app!.adminUrl, app!.adminKey, app!.metricsUrl).listModelStatuses())
        .find((m) => m.display_name === "bm-first")?.status;
    expect(await status()).not.toBe("cooldown");

    // One that breaks off fails the download: it must not pass for complete.
    upstream!.downloads.set("file-broken", (broken) => {
      broken.writeHead(200, { "content-type": "application/jsonl" });
      broken.write("part", () => broken.destroy());
    });
    await expect(get("file-broken").then((r) => r.text())).rejects.toThrow();
    await expect.poll(status).toBe("cooldown");

    const gone = await get("file-gone");
    expect(gone.status).toBe(404);
    expect(((await gone.json()) as any).error.message).toBe("No such File object");
  });
});
