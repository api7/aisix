import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, beforeEach, describe, expect, test, vi } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// A request whose upstream speaks the client's protocol goes there as the
// client wrote it, down to its spaces and escapes, with only the name of the
// model replaced. That must never cost a feature: whatever has to read or
// change the content of the request still does, whichever way the request is
// written and whenever the feature was configured.
//
// Every request here is written with unusual spacing, so the bytes tell
// whether the client's own went on; what a feature did is told by what the
// upstream got and what the client was answered.
//
// Reference:
//   - <https://platform.claude.com/docs/en/api/messages>
//   - <https://platform.openai.com/docs/api-reference/responses/create>

const CALLER = "sk-original-bytes";
const sha256 = (text: string) => createHash("sha256").update(text).digest("hex");
const FORBIDDEN = "forbiddenword";
const EMAIL = "jane.doe@example.com";
const BILLING = "x-anthropic-billing-header: cc_version=2.1.0; cc_entrypoint=cli;";

interface Received {
  path: string;
  body: string;
}

interface Upstream {
  url: string;
  received: Received[];
  close(): Promise<void>;
}

/** An upstream for both protocols; a model named `down…` is out of order. */
async function startUpstream(): Promise<Upstream> {
  const received: Received[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      const path = req.url ?? "";
      const request = JSON.parse(body) as { model: string; stream?: boolean; input?: unknown };
      const json = (status: number, value: unknown) => {
        res.writeHead(status, { "content-type": "application/json" });
        res.end(JSON.stringify(value));
      };
      if (path === "/v1/embeddings") {
        const texts = [request.input].flat() as string[];
        json(200, {
          object: "list",
          model: request.model,
          data: texts.map((text, index) => ({
            object: "embedding",
            index,
            embedding: text.includes("contract") ? [1, 0] : [0, 1],
          })),
          usage: { prompt_tokens: 1, total_tokens: 1 },
        });
        return;
      }
      received.push({ path, body });
      if (request.model.startsWith("down")) {
        json(500, { type: "error", error: { type: "api_error", message: "out of order" } });
        return;
      }
      const counted = !request.model.startsWith("nousage");
      if (path === "/v1/chat/completions") {
        json(200, {
          id: "chatcmpl-1",
          object: "chat.completion",
          model: request.model,
          choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 7, completion_tokens: 2, total_tokens: 9 },
        });
        return;
      }
      const message = {
        id: "msg_1",
        type: "message",
        role: "assistant",
        model: request.model,
        content: [{ type: "text", text: "ok" }],
        stop_reason: "end_turn",
        ...(counted ? { usage: { input_tokens: 7, output_tokens: 2 } } : {}),
      };
      const response = {
        id: "resp_1",
        object: "response",
        status: "completed",
        model: request.model,
        output: [
          { type: "message", id: "m1", role: "assistant", content: [{ type: "output_text", text: "ok" }] },
        ],
        ...(counted ? { usage: { input_tokens: 7, output_tokens: 2, total_tokens: 9 } } : {}),
      };
      if (!request.stream) {
        json(200, path === "/v1/messages" ? message : response);
        return;
      }
      const events: Array<Record<string, unknown>> =
        path === "/v1/messages"
          ? [
              { type: "message_start", message: { ...message, content: [], stop_reason: null } },
              { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
              { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "ok" } },
              { type: "content_block_stop", index: 0 },
              { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 2 } },
              { type: "message_stop" },
            ]
          : [
              { type: "response.created", response: { ...response, status: "in_progress", output: [] } },
              { type: "response.output_text.delta", item_id: "m1", output_index: 0, content_index: 0, delta: "ok" },
              { type: "response.completed", response },
            ];
      res.writeHead(200, { "content-type": "text/event-stream" });
      for (const event of events) {
        res.write(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);
      }
      res.end();
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    received,
    close: () => new Promise((resolve) => server.close(() => resolve())),
  };
}

interface Surface {
  path: string;
  /** The vendor whose own API this is. */
  provider: string;
  /** What a caller asks, in an unusual spelling. `rest` is written as is. */
  request(model: string, content: string, rest?: string): string;
}

const MESSAGES: Surface = {
  path: "/v1/messages",
  provider: "anthropic",
  request: (model, content, rest = "") =>
    `{ "max_tokens" : 64,\n  "model" :  "${model}" ,${rest}\n  "metadata":{"model":"nested"},` +
    ` "messages" : [ {"content" : "caf\\u00e9 \\/ ${content}", "role":"user"} ]\n}\n`,
};

const RESPONSES: Surface = {
  path: "/v1/responses",
  provider: "openai",
  request: (model, content, rest = "") =>
    `{ "instructions" : "short",\n  "model" :  "${model}" ,${rest}\n  "metadata":{"model":"nested"},` +
    ` "input" : [ {"content" : "caf\\u00e9 \\/ ${content}", "role":"user"} ]\n}\n`,
};

/** `request` with another name for the model, everything else untouched. */
const renamed = (request: string, from: string, to: string) =>
  request.replace(`"model" :  "${from}"`, `"model" :  "${to}"`);

describe.each([MESSAGES, RESPONSES])("the client's own request on $path", (surface) => {
  let app: SpawnedApp | undefined;
  let upstream: Upstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const models: Record<string, string> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    // The Messages base carries no version, the OpenAI one does.
    const base = surface === MESSAGES ? upstream.url : `${upstream.url}/v1`;
    const key = async (name: string, more: Record<string, unknown> = {}) =>
      (
        await seed!.createProviderKey({
          display_name: name,
          api_key: "sk-mock",
          api_base: base,
          provider: surface.provider,
          adapter: surface.provider,
          ...more,
        })
      ).id;
    const own = await key("own");
    const rewriting = await key("rewriting", {
      request: { default_body_fields: { added_by_operator: "yes" } },
    });
    const chatOnly = await key("chat-only", {
      provider: "deepseek",
      adapter: "openai",
      api_base: `${upstream.url}/v1`,
    });

    const model = async (name: string, more: Record<string, unknown> = {}) => {
      const created = await seed!.createModel({
        display_name: name,
        provider: surface.provider,
        model_name: `up-${name}`,
        provider_key_id: own,
        ...more,
      });
      models[name] = created.id;
    };
    await model("plain");
    await model("same-name", { model_name: "same-name" });
    await model("no-usage", { model_name: "nousage-1" });
    await model("down-a", { model_name: "down-a" });
    await model("down-b", { model_name: "down-b" });
    await model("rewritten", { provider_key_id: rewriting });
    await model("effort", { effort_mapping: { "": "high" } });
    await model("chat-only", { provider: "deepseek", provider_key_id: chatOnly });
    await model("masked");
    await model("blocked");
    await model("later");
    await model("legal");
    await model("other");
    await model("forbidden");
    await model("fenced", { allowed_cidrs: ["10.0.0.0/8"] });
    const group = async (name: string, targets: string[]) =>
      seed!.createModel({
        display_name: name,
        routing: { strategy: "failover", targets: targets.map((target) => ({ model: target })) },
      });
    await group("group", ["down-a", "down-b", "plain"]);
    await group("mixed-group", ["down-a", "chat-only"]);

    const embedding = await seed.createProviderKey({
      display_name: "embedding",
      api_key: "sk-mock",
      api_base: `${upstream.url}/v1`,
    });
    await seed.createModel({
      display_name: "embedder",
      provider: "openai",
      model_name: "embedder",
      provider_key_id: embedding.id,
      embedding: { dimensions: 2, normalize: true },
    });
    await seed.createModel({
      display_name: "router",
      semantic: {
        embedding_model: "embedder",
        routes: [{ name: "legal", target: "legal", examples: ["read this contract"], threshold: 0.5 }],
        default: "other",
        match: { threshold: 0.5 },
      },
    });

    const mask = await seed.createGuardrail(
      {
        name: "mask",
        enabled: true,
        hook_point: "input",
        kind: "pii",
        detectors: [{ type: "email", action: "mask" }],
      },
      { attach: false },
    );
    await seed.attachGuardrailToModel(mask.id, models.masked!);
    const block = await seed.createGuardrail(
      {
        name: "block",
        enabled: true,
        hook_point: "input",
        kind: "keyword",
        patterns: [{ kind: "literal", value: FORBIDDEN }],
      },
      { attach: false },
    );
    models.blockGuardrail = block.id;
    await seed.attachGuardrailToModel(block.id, models.blocked!);

    // Last, so that a caller who is known finds everything above.
    await seed.createApiKey({
      key_hash: sha256(CALLER),
      allowed_models: [
        "plain", "same-name", "no-usage", "rewritten", "effort", "chat-only", "masked", "blocked",
        "later", "group", "mixed-group", "router", "legal", "other", "fenced",
      ],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  beforeEach((ctx) => {
    if (!etcdReachable) ctx.skip();
    upstream!.received.length = 0;
  });

  const send = async (body: string) => {
    const res = await fetch(`${app!.proxyUrl}${surface.path}`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${CALLER}` },
      body,
    });
    return { status: res.status, text: await res.text() };
  };
  /** The bodies the upstream got since the test began. */
  const got = () => upstream!.received.map((request) => request.body);
  const parsed = (body: string) => JSON.parse(body) as Record<string, unknown>;

  test("reaches the upstream as it was written, under the upstream's model name", async () => {
    const request = surface.request("plain", "hello");
    const answer = await send(request);
    expect(answer.status, answer.text).toBe(200);
    expect(parsed(answer.text).model).toBe("plain");
    expect(got()).toEqual([renamed(request, "plain", "up-plain")]);
    expect(upstream!.received[0]!.path).toBe(surface.path);
  });

  test("reaches the upstream as it was written when the model has the same name there", async () => {
    const request = surface.request("same-name", "hello");
    expect((await send(request)).status).toBe(200);
    expect(got()).toEqual([request]);
  });

  test("reaches the upstream as it was written when the answer is a stream", async () => {
    const request = surface.request("plain", "hello", ' "stream" : true ,');
    const answer = await send(request);
    expect(answer.status).toBe(200);
    expect(answer.text).toContain('"ok"');
    expect(got()).toEqual([renamed(request, "plain", "up-plain")]);
  });

  test("goes from one upstream to the next, to each under its own model name", async () => {
    const request = surface.request("group", "hello");
    const answer = await send(request);
    expect(answer.status, answer.text).toBe(200);
    expect(got()).toEqual(
      ["down-a", "down-b", "up-plain"].map((name) => renamed(request, "group", name)),
    );
  });

  test("is translated in full for an upstream of another protocol, also after a failure", async () => {
    for (const model of ["chat-only", "mixed-group"]) {
      upstream!.received.length = 0;
      const request = surface.request(model, "hello");
      const answer = await send(request);
      expect(answer.status, answer.text).toBe(200);
      expect(answer.text).toContain("ok");
      const last = upstream!.received.at(-1)!;
      expect(last.path).toBe("/v1/chat/completions");
      const chat = parsed(last.body);
      expect(chat.model).toBe("up-chat-only");
      expect(JSON.stringify(chat.messages)).toContain("café / hello");
      if (model === "mixed-group") {
        expect(got()[0]).toBe(renamed(request, "mixed-group", "down-a"));
      }
    }
  });

  test("counts the same tokens for one request in two spellings", async () => {
    const spaced = surface.request("no-usage", "hello");
    const compact = JSON.stringify(JSON.parse(spaced));
    const counts = [];
    for (const request of [spaced, compact]) {
      const answer = await send(request);
      expect(answer.status, answer.text).toBe(200);
      counts.push((parsed(answer.text).usage as { input_tokens: number }).input_tokens);
    }
    expect(counts[0]).toBeGreaterThan(0);
    expect(counts[0]).toBe(counts[1]);
  });

  test("gets the operator's overrides", async () => {
    const request = surface.request("rewritten", "hello");
    expect((await send(request)).status).toBe(200);
    expect(got().map(parsed)).toEqual([
      { ...parsed(request), model: "up-rewritten", added_by_operator: "yes" },
    ]);
  });

  test("gets the effort the model is configured with", async () => {
    const request = surface.request("effort", "hello");
    expect((await send(request)).status).toBe(200);
    const [body] = got().map(parsed);
    const effort = surface === MESSAGES ? body!.output_config : body!.reasoning;
    expect(effort).toMatchObject({ effort: "high" });
  });

  test("is masked by a guardrail", async () => {
    const answer = await send(surface.request("masked", `write to ${EMAIL}`));
    expect(answer.status, answer.text).toBe(200);
    expect(got()).toHaveLength(1);
    expect(got()[0]).not.toContain(EMAIL);
    expect(JSON.stringify(parsed(got()[0]!))).toContain("write to");
  });

  test("is refused by a guardrail, and by one that was attached a moment ago", async () => {
    expect((await send(surface.request("blocked", FORBIDDEN))).status).toBe(422);
    expect(got()).toEqual([]);

    const later = surface.request("later", FORBIDDEN);
    expect((await send(later)).status).toBe(200);
    expect(got()).toEqual([renamed(later, "later", "up-later")]);
    const attachment = await seed!.attachGuardrailToModel(models.blockGuardrail!, models.later!);
    await waitConfigPropagation(async () => (await send(later)).status === 422);
    upstream!.received.length = 0;
    expect((await send(later)).status).toBe(422);
    expect(got()).toEqual([]);

    await seed!.delete("guardrail_attachments", attachment.id);
    await waitConfigPropagation(async () => (await send(later)).status === 200);
    expect(got().at(-1)).toBe(renamed(later, "later", "up-later"));
  });

  test("is routed by what it says", async () => {
    for (const [content, target] of [
      ["read this contract", "up-legal"],
      ["tell a joke", "up-other"],
    ] as const) {
      upstream!.received.length = 0;
      const request = surface.request("router", content);
      expect((await send(request)).status).toBe(200);
      expect(got().map(parsed)).toEqual([{ ...parsed(request), model: target }]);
    }
  });

  test("cannot name a second model past the check of the first", async () => {
    const repeated = [
      ['"model" : "plain"', '"model" : "forbidden"'],
      ['"model" : "plain"', '"mod\\u0065l" : "forbidden"'],
      ['"mod\\u0065l" : "forbidden"', '"model" : "plain"'],
      ['"model" : "forbidden"', '"model" : "plain"'],
    ];
    for (const [first, second] of repeated) {
      const request = surface
        .request("x", "hello")
        .replace('"model" :  "x"', first!)
        .replace('"metadata":{"model":"nested"}', second!);
      upstream!.received.length = 0;
      const { status } = await send(request);
      // Whichever of the two the gateway checked is the one it asked for,
      // and the upstream is not told of another.
      expect([200, 403]).toContain(status);
      const names = got().map((body) => body.match(/"mod(e|\\u0065)l"\s*:\s*"[^"]*"/g));
      expect(names).toEqual(status === 200 ? [['"model":"up-plain"']] : []);
    }
  });

  test("counts against no upstream when the caller's address is not allowed", async () => {
    expect((await send(surface.request("fenced", "hello"))).status).toBe(403);
    expect((await send(surface.request("plain", "hello"))).status).toBe(200);
    expect(got()).toHaveLength(1);
    const metrics = await vi.waitFor(async () => {
      const text = await (await fetch(`${app!.metricsUrl}/metrics`)).text();
      expect(text).toContain('upstream_model="up-plain"');
      return text;
    });
    expect(metrics).not.toContain('upstream_model="up-fenced"');
  });

  test("finds its model however the name is written", async () => {
    const request = surface.request("\\u0070lain", "hello");
    expect((await send(request)).status).toBe(200);
    expect(got().map(parsed)).toEqual([{ ...parsed(request), model: "up-plain" }]);
  });

  test("goes nowhere when it is broken", async () => {
    const usual = surface.request("plain", "hello");
    for (const request of [
      usual.trimEnd().slice(0, -1),
      usual.replace("hello", "\\ud800"),
      usual.replace("hello", "a\nb"),
      usual.replace('"nested"', "1e999"),
      usual.replace('"nested"', "[".repeat(200) + "]".repeat(200)),
      usual.replace("}\n", ",}\n"),
    ]) {
      expect((await send(request)).status, request).toBe(400);
    }
    expect(got()).toEqual([]);
  });
});

describe("what a Messages upstream must not see", () => {
  let app: SpawnedApp | undefined;
  let upstream: Upstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const provider of ["anthropic", "byo"]) {
      const key = await seed.createProviderKey({
        display_name: provider,
        api_key: "sk-mock",
        api_base: upstream.url,
        provider,
        adapter: "anthropic",
      });
      await seed.createModel({
        display_name: provider,
        provider,
        model_name: `up-${provider}`,
        provider_key_id: key.id,
      });
    }
    await seed.createApiKey({ key_hash: sha256(CALLER), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  beforeEach((ctx) => {
    if (!etcdReachable) ctx.skip();
    upstream!.received.length = 0;
  });

  const send = async (body: string) => {
    const res = await fetch(`${app!.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-api-key": CALLER },
      body,
    });
    expect(res.status, await res.text()).toBe(200);
    expect(upstream!.received).toHaveLength(1);
    return upstream!.received[0]!.body;
  };

  test("the billing line of the client reaches Anthropic only", async () => {
    const system = ` "system" : [ {"type":"text", "text":"${BILLING}"} , {"type":"text","text":"Be brief."} ] ,`;
    const own = MESSAGES.request("anthropic", "hello", system);
    expect(await send(own)).toBe(renamed(own, "anthropic", "up-anthropic"));

    upstream!.received.length = 0;
    const other = await send(MESSAGES.request("byo", "hello", system));
    expect(other).not.toContain("billing-header");
    expect(JSON.stringify((JSON.parse(other) as { system: unknown }).system)).toContain("Be brief.");
  });

  test("a thinking block nobody signed does not reach Anthropic, a signed one does", async () => {
    const turn = (signature: string) =>
      `{"role":"assistant", "content":[ {"type":"thinking","thinking":"hm","signature":"${signature}"},` +
      ` {"type":"text","text":"sure"} ]} , `;
    const request = (model: string, signature: string) =>
      MESSAGES.request(model, "hello").replace('"messages" : [ ', `"messages" : [ ${turn(signature)}`);

    const signed = request("anthropic", "c2ln");
    expect(await send(signed)).toBe(renamed(signed, "anthropic", "up-anthropic"));

    upstream!.received.length = 0;
    const unsigned = await send(request("anthropic", ""));
    expect(unsigned).not.toContain('"thinking"');
    expect(unsigned).toContain('"sure"');
  });
});

describe("a request whose content is exported", () => {
  let app: SpawnedApp | undefined;
  let upstream: Upstream | undefined;
  let sls: MockSls | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const LOGSTORE = "original-bytes";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startUpstream();
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: { SLS_CRED_MOCK_AK_ID: "LTAI_mock_ak", SLS_CRED_MOCK_AK_SECRET: "mock_ak_secret" },
    });
    seed = new SeedClient(etcd, app.etcdPrefix);
    for (const { provider } of [MESSAGES, RESPONSES]) {
      const key = await seed.createProviderKey({
        display_name: provider,
        api_key: "sk-mock",
        api_base: provider === "anthropic" ? upstream.url : `${upstream.url}/v1`,
        provider,
        adapter: provider,
      });
      await seed.createModel({
        display_name: provider,
        provider,
        model_name: `up-${provider}`,
        provider_key_id: key.id,
      });
    }
    await seed.createApiKey({ key_hash: sha256(CALLER), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER}` },
      });
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await sls?.close();
  });

  test("is exported in full from the moment the exporter is there", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const send = async (surface: Surface, content: string) => {
      const request = surface.request(surface.provider, content);
      const res = await fetch(`${app!.proxyUrl}${surface.path}`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: `Bearer ${CALLER}` },
        body: request,
      });
      expect(res.status, await res.text()).toBe(200);
      return request;
    };
    for (const surface of [MESSAGES, RESPONSES]) {
      const request = await send(surface, "before");
      expect(upstream!.received.at(-1)!.body).toBe(
        renamed(request, surface.provider, `up-${surface.provider}`),
      );
    }

    await seed!.createObservabilityExporter({
      name: "full",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls!.url,
      project: "original-bytes",
      logstore: LOGSTORE,
      credential_ref: "mock",
      content_mode: "full",
    });
    for (const surface of [MESSAGES, RESPONSES]) {
      const said = (n: number) => `exported ${surface.provider} ${n}`;
      let n = 0;
      await waitConfigPropagation(async () => {
        await send(surface, said(++n));
        return waitForSlsLog(
          sls!,
          LOGSTORE,
          (log) => [...log.values()].some((value) => value.includes(`café / ${said(n)}`)),
          said(n),
          1_500,
        ).then(
          () => true,
          () => false,
        );
      });
    }
  });
});
