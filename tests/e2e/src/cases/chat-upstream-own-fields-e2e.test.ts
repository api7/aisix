import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, SeedClient, spawnApp, startOpenAiUpstream, waitConfigPropagation, type OpenAiUpstream, type SpawnedApp,
} from "../harness/index.js";

// E2E: the fields an OpenAI-compatible upstream answers with beyond the Chat
// Completions schema (Perplexity's `citations`, Azure's
// `prompt_filter_results` and `content_filter_results`, OpenAI's own
// `moderation`) reach the caller, on the answer, on its choices and on every
// streamed chunk, and a chunk that named no choice is relayed with none.

const CALLER = "sk-upstream-own-fields";
type Json = Record<string, any>;

const FILTER = { hate: { filtered: false, severity: "safe" } };
const TOP = {
  system_fingerprint: "fp_e2e",
  citations: ["https://example.com/a"],
  moderation: { flagged: false },
  // A name the Responses object defines, with a meaning of its own there.
  instructions: "not the caller's",
};
const META = { id: "chatcmpl-own", created: 1, model: "sonar" };
const BODY = {
  ...META, object: "chat.completion", ...TOP,
  choices: ["one", "two"].map((content, index) => ({
    index, message: { role: "assistant", content }, finish_reason: "stop", content_filter_results: FILTER,
  })),
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
};
const chunk = (rest: Json) => JSON.stringify({ ...META, object: "chat.completion.chunk", system_fingerprint: "fp_e2e", ...rest });
const EMAIL = "jane.doe@example.com";
const EVENTS = [
  chunk({ choices: [], prompt_filter_results: [{ prompt_index: 0, content_filter_results: FILTER }] }),
  chunk({ choices: [{ index: 0, delta: { role: "assistant", content: "one" }, finish_reason: null, content_filter_results: FILTER }], citations: TOP.citations }),
  chunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
  chunk({ choices: [], usage: BODY.usage, moderation: TOP.moderation }),
  "[DONE]",
];

describe("an OpenAI-compatible upstream's own response fields", () => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    app = await spawnApp({ exposeDebugHeaders: true });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [name, options] of [["own-body", { nonStreamBody: BODY }], ["own-stream", { streamEvents: EVENTS }]] as const) {
      const upstream = await startOpenAiUpstream(options);
      upstreams.push(upstream);
      const pk = await seed.createProviderKey({ display_name: name, provider: "perplexity", adapter: "openai", api_key: "sk-mock", api_base: `${upstream.baseUrl}/v1` });
      await seed.createModel({ display_name: name, provider: "perplexity", model_name: "sonar", provider_key_id: pk.id });
    }
    // Its first chunk quotes the answer in a field of its own.
    const quoting = await startOpenAiUpstream({ streamEvents: [chunk({ choices: [], trace: { quote: `Mail ${EMAIL}` } }), ...EVENTS] });
    upstreams.push(quoting);
    const quotingKey = await seed.createProviderKey({ display_name: "quoting", provider: "perplexity", adapter: "openai", api_key: "sk-mock", api_base: `${quoting.baseUrl}/v1` });
    for (const stream_processing_mode of ["window", "buffer_full"]) {
      const guard = await seed.createGuardrail(
        { name: `own-${stream_processing_mode}`, enabled: true, kind: "pii", hook_point: "output", stream_processing_mode, detectors: [{ type: "email", action: "mask" }] },
        { attach: false },
      );
      const model = await seed.createModel({ display_name: `own-${stream_processing_mode}`, provider: "perplexity", model_name: "sonar", provider_key_id: quotingKey.id });
      await seed.attachGuardrailToModel(guard.id, model.id);
    }
    await seed.createCachePolicy({ name: "own-fields", enabled: true, applies_to: "all" });
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  const post = (path: string, body: Json) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  const ask = (model: string, rest: Json = {}) => post("/v1/chat/completions", { model, messages: [{ role: "user", content: "hi" }], ...rest });

  test("reach the caller on the answer and on a cached copy of it", async (ctx) => {
    if (!app) return ctx.skip();
    for (const cache of ["miss", "hit"]) {
      const res = await ask("own-body", { n: 2 });
      const body = (await res.json()) as Json;
      expect(res.headers.get("x-aisix-cache")).toBe(cache);
      expect(body).toMatchObject(TOP);
      expect(body.object).toBe("chat.completion");
      expect(body.created).not.toBe(1);
      expect(body.choices.map((c: Json) => c.content_filter_results)).toEqual([FILTER, FILTER]);
    }
  });

  test.for([true, false])("reach the caller on the chunks that carry them (include_usage %s)", async (include_usage, ctx) => {
    if (!app) return ctx.skip();
    const raw = await (await ask("own-stream", { stream: true, stream_options: { include_usage } })).text();
    const chunks = raw.split("\n\n").filter((f) => f.startsWith("data: {")).map((f) => JSON.parse(f.slice(6)) as Json);
    expect(chunks[0]!.choices).toEqual([]);
    expect(chunks[0]!.prompt_filter_results).toHaveLength(1);
    expect(chunks[1]).toMatchObject({ citations: TOP.citations, choices: [{ delta: { content: "one" }, content_filter_results: FILTER }] });
    expect(chunks[2]!.choices[0].finish_reason).toBe("stop");
    // The usage chunk stays the caller's to ask for.
    expect(chunks).toHaveLength(include_usage ? 4 : 3);
    if (include_usage) expect(chunks[3]).toMatchObject({ choices: [], usage: { total_tokens: 5 }, moderation: TOP.moderation });
    for (const c of chunks) expect(c.system_fingerprint).toBe("fp_e2e");
  });

  test.for(["window", "buffer_full"])("are masked with the answer they quote (%s)", async (mode, ctx) => {
    if (!app) return ctx.skip();
    for (const [path, input] of [
      ["/v1/chat/completions", { messages: [{ role: "user", content: "hi" }] }],
      ["/v1/responses", { input: "hi" }],
    ] as const) {
      const raw = await (await post(path, { model: `own-${mode}`, stream: true, ...input })).text();
      expect(raw, path).toContain("Mail [EMAIL_REDACTED]");
      expect(raw, path).not.toContain(EMAIL);
    }
  });

  test.for([false, true])("sit beside the Responses fields without replacing one (stream %s)", async (stream, ctx) => {
    if (!app) return ctx.skip();
    const raw = await (await post("/v1/responses", { model: stream ? "own-stream" : "own-body", input: "hi", instructions: "Be brief.", stream })).text();
    const reply = stream
      ? (raw.split("\n\n").map((f) => f.split("data: ")[1]).filter(Boolean).map((d) => JSON.parse(d!) as Json).find((e) => e.type === "response.completed")!.response as Json)
      : (JSON.parse(raw) as Json);
    expect(reply.citations).toEqual(TOP.citations);
    expect(reply.instructions).toBe("Be brief.");
    expect(reply.object).toBe("response");
  });
});
