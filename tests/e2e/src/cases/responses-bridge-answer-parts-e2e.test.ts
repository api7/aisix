import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: how a chat-completions answer is rendered on `/v1/responses`, streamed
// and not: a refusal, an answer cut off at the output limit, a vendor's own
// finish reason and fields, and tools declared in namespaces.

const CALLER = "sk-bridge-answer-parts";
const EMAIL = "jane.doe@example.com";
const REFUSAL = `I cannot write to ${EMAIL}.`;
type Json = Record<string, any>;

interface Answer {
  message: Json;
  finish: string;
}
const call = (name: string, args: string) => ({
  id: "call_1", type: "function", function: { name, arguments: args },
});
const PATCH = 'line one\n"quoted" two';
/** The wrapper around a custom tool's input, cut inside an escape. */
const CUT_ARGS = `${JSON.stringify({ content: PATCH }).slice(0, -2)}\\u00`;

/** Guardrail services that judge the answer as one text. */
const MODERATED = {
  held: { kind: "openai_moderation" },
  window: { kind: "azure_content_safety_text_moderation", stream_processing_mode: "window" },
};

const ANSWERS: Record<string, Answer> = {
  refusal: { message: { content: null, refusal: REFUSAL }, finish: "stop" },
  text: { message: { content: "Hello" }, finish: "length" },
  tool: { message: { content: "Sure.", tool_calls: [call("get_weather", '{"city":"Pa')] }, finish: "length" },
  custom: { message: { content: null, tool_calls: [call("apply_patch", CUT_ARGS)] }, finish: "length" },
  whole: { message: { content: "Hello" }, finish: "stop" },
  flags: { message: { content: "Hello", prefix: false, token_id: 42 }, finish: "stop" },
  model_length: { message: { content: "Hello" }, finish: "model_length" },
  model_context_window_exceeded: { message: { content: "Hello" }, finish: "model_context_window_exceeded" },
  sensitive: { message: { content: "Hello" }, finish: "sensitive" },
};

describe("a chat answer rendered on /v1/responses", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let moderation: OpenAiUpstream | undefined;
  let connections = 0;
  const sent: Json[] = [];
  /** Answers with the tool the request offered last, for the name round trip. */
  let echoTool: ((names: string[]) => string) | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const body = JSON.parse(Buffer.concat(chunks).toString()) as Json;
        sent.push(body);
        const names = (body.tools ?? []).map((t: Json) => t.function.name);
        const { message, finish } =
          body.model === "echo"
            ? { message: { content: null, tool_calls: [call(echoTool!(names), "{}")] }, finish: "tool_calls" }
            : ANSWERS[body.model];
        const base = { id: "chatcmpl-ap", created: 1, model: body.model };
        const usage = { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 };
        if (!body.stream) {
          res.writeHead(200, { "content-type": "application/json" });
          return void res.end(
            JSON.stringify({
              ...base, object: "chat.completion", usage,
              choices: [{ index: 0, message: { role: "assistant", ...message }, finish_reason: finish }],
            }),
          );
        }
        const chunk = (choices: Json[], u: Json | null = null) =>
          `data: ${JSON.stringify({ ...base, object: "chat.completion.chunk", choices, usage: u })}\n\n`;
        const delta: Json = { role: "assistant", ...message };
        if (delta.tool_calls) delta.tool_calls = delta.tool_calls.map((t: Json, index: number) => ({ index, ...t }));
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.write(chunk([{ index: 0, delta, finish_reason: null }]));
        res.write(chunk([{ index: 0, delta: {}, finish_reason: finish }]));
        res.write(chunk([], usage));
        setTimeout(() => res.end("data: [DONE]\n\n"), 20);
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.on("connection", () => void connections++);
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.update("id_signing_key", randomUUID(), { secret: "bridge-answer-parts-signing-key-0123456789" });
    const pk = await seed.createProviderKey({
      display_name: "ap-pk", api_key: "sk-mock",
      api_base: `http://127.0.0.1:${(upstream.address() as AddressInfo).port}/v1`,
      apis: {},
    });
    for (const name of [...Object.keys(ANSWERS), "echo"]) {
      await seed.createModel({ display_name: name, provider: "openai", model_name: name, provider_key_id: pk.id });
    }
    const masked = await seed.createModel({
      display_name: "refusal-masked", provider: "openai", model_name: "refusal", provider_key_id: pk.id,
    });
    const blocked = await seed.createModel({
      display_name: "refusal-blocked", provider: "openai", model_name: "refusal", provider_key_id: pk.id,
    });
    for (const [id, row] of [
      [masked.id, { kind: "pii", detectors: [{ type: "email", action: "mask" }] }],
      [blocked.id, { kind: "keyword", patterns: [{ kind: "literal", value: "cannot write" }] }],
    ] as const) {
      const guard = await seed.createGuardrail(
        { name: `ap-${row.kind}`, enabled: true, hook_point: "output", ...row },
        { attach: false },
      );
      await seed.update("guardrail_attachments", randomUUID(), {
        guardrail_id: guard.id, scope_type: "model", scope_id: id, priority: 1,
      });
    }
    moderation = await startOpenAiUpstream({ 
      nonStreamBody: { results: [{ flagged: false, categories: {}, category_scores: {} }], categoriesAnalysis: [], blocklistsMatch: [] },
     });
    for (const [mode, row] of Object.entries(MODERATED)) {
      const model = await seed.createModel({
        display_name: `custom-${mode}`, provider: "openai", model_name: "custom", provider_key_id: pk.id,
      });
      const guard = await seed.createGuardrail(
        { name: `ap-${mode}`, enabled: true, hook_point: "output", api_key: "sk-mod", endpoint: moderation.baseUrl, ...row },
        { attach: false },
      );
      await seed.attachGuardrailToModel(guard.id, model.id);
    }
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await moderation?.close();
    upstream?.closeAllConnections();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  const post = (path: string, body: Json) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  /** The final response object, and the stream's events. */
  async function respond(model: string, stream: boolean, extra: Json = {}) {
    const res = await post("/v1/responses", { model, input: "hello", stream, ...extra });
    const raw = await res.text();
    expect(res.status, raw).toBe(200);
    if (!stream) return { response: JSON.parse(raw) as Json, events: [] as Json[], raw };
    const events = raw
      .split("\n")
      .filter((l) => l.startsWith("data: {"))
      .map((l) => JSON.parse(l.slice(6)) as Json);
    return { response: events.at(-1)!.response as Json, events, raw };
  }
  const TOOLS = {
    tools: [
      { type: "function", name: "get_weather", parameters: { type: "object", properties: {} } },
      { type: "custom", name: "apply_patch" },
    ],
  };

  for (const stream of [false, true]) {
    test(`a refusal is a refusal part, stream ${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      const { response, events } = await respond("refusal", stream);
      expect(response.status).toBe("completed");
      expect(response.output).toMatchObject([
        { type: "message", status: "completed", content: [{ type: "refusal", refusal: REFUSAL }] },
      ]);
      if (!stream) return;
      const of = (type: string) => events.filter((e) => e.type === type);
      expect(of("response.refusal.delta").map((e) => e.delta).join("")).toBe(REFUSAL);
      expect(of("response.refusal.done")).toMatchObject([{ refusal: REFUSAL }]);
      expect(of("response.content_part.added")).toMatchObject([{ part: { type: "refusal" } }]);
      expect(of("response.content_part.done")).toMatchObject([{ part: { type: "refusal", refusal: REFUSAL } }]);
      expect(of("response.output_text.delta")).toEqual([]);
    });

    test(`a refusal is masked and blocked like text, stream ${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      const { raw } = await respond("refusal-masked", stream);
      expect(raw).toContain("I cannot write to");
      expect(raw).not.toContain(EMAIL);
      const blocked = await (await post("/v1/responses", { model: "refusal-blocked", input: "hello", stream })).text();
      expect(blocked).not.toContain("I cannot write to");
      expect(blocked).toMatch(/guardrail/i);
    });

    test(`the item an answer was cut off in is incomplete, stream ${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      const statuses = async (model: string) => {
        const { response, events } = await respond(model, stream, TOOLS);
        const final = (response.output as Json[]).map((i) => [i.type, i.status]);
        if (stream) {
          const done = events.filter((e) => e.type === "response.output_item.done");
          expect(done.map((e) => [e.item.type, e.item.status])).toEqual(final);
        }
        return { status: response.status, final, output: response.output as Json[] };
      };
      expect(await statuses("text")).toMatchObject({ status: "incomplete", final: [["message", "incomplete"]] });
      expect(await statuses("tool")).toMatchObject({
        status: "incomplete",
        final: [["message", "completed"], ["function_call", "incomplete"]],
      });
      const custom = await statuses("custom");
      expect(custom.final).toEqual([["custom_tool_call", "incomplete"]]);
      expect(custom.output[0].input).toBe(PATCH);
      expect((await statuses("whole")).final).toEqual([["message", "completed"]]);
    });

    test(`a cut custom tool input is judged as the caller reads it, stream ${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      for (const mode of Object.keys(MODERATED)) {
        const before = moderation!.receivedRequests.length;
        const { response } = await respond(`custom-${mode}`, stream, TOOLS);
        expect(response.output[0].input).toBe(PATCH);
        const judged = moderation!.receivedRequests.slice(before).map((r) => r.body);
        expect(judged.join("\n"), mode).toContain(JSON.stringify(PATCH).slice(1, -1));
      }
    });

    test(`a vendor's own finish reason, stream ${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      for (const [model, reason, stop] of [
        ["model_length", "max_output_tokens", "max_tokens"],
        ["model_context_window_exceeded", "max_output_tokens", "max_tokens"],
        ["sensitive", "content_filter", "refusal"],
      ]) {
        const { response } = await respond(model, stream);
        expect([model, response.status, response.incomplete_details?.reason]).toEqual([model, "incomplete", reason]);
        const res = await post("/v1/messages", {
          model, stream, max_tokens: 64, messages: [{ role: "user", content: "hello" }],
        });
        expect(await res.text()).toContain(`"stop_reason":"${stop}"`);
      }
    });

    test(`a flag or a number of the vendor's adds no reasoning item, stream ${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      const { response } = await respond("flags", stream);
      expect((response.output as Json[]).map((i) => i.type)).toEqual(["message"]);
    });

    test(`a namespaced tool with a long name comes back under its own, stream ${stream}`, async (ctx) => {
      if (!app) return ctx.skip();
      const namespace = "mcp__internal_developer_portal";
      const names = ["list_open_pull_requests_by_repository", "list_open_pull_requests_by_repository_owner"];
      for (const [i, name] of names.entries()) {
        echoTool = (offered) => offered[i];
        const { response } = await respond("echo", stream, {
          tools: [{ type: "namespace", name: namespace, tools: names.map((n) => ({ type: "function", name: n })) }],
        });
        const offered = sent.at(-1)!.tools.map((t: Json) => t.function.name) as string[];
        expect(offered.every((n) => n.length <= 64)).toBe(true);
        expect(new Set(offered).size).toBe(2);
        expect(response.output).toMatchObject([{ type: "function_call", namespace, name }]);
      }
    });
  }

  test("a tool whose own name is another's namespaced name does not take its calls", async (ctx) => {
    if (!app) return ctx.skip();
    echoTool = () => "crm__get";
    const { response } = await respond("echo", false, {
      tools: [
        { type: "namespace", name: "crm", tools: [{ type: "function", name: "get" }] },
        { type: "namespace", name: "legacy", tools: [{ type: "function", name: "crm__get" }] },
      ],
    });
    expect(response.output).toMatchObject([{ namespace: "crm", name: "get" }]);
  });

  test("an earlier refusal stays in the conversation", async (ctx) => {
    if (!app) return ctx.skip();
    await respond("whole", false, {
      input: [
        { role: "user", content: "write to them" },
        { type: "message", role: "assistant", content: [{ type: "refusal", refusal: "I cannot." }] },
        { role: "user", content: "why?" },
      ],
    });
    expect(sent.at(-1)!.messages.map((m: Json) => m.role)).toEqual(["user", "assistant", "user"]);
    expect(JSON.stringify(sent.at(-1)!.messages[1])).toContain("I cannot.");
  });

  test("streams one after another share a connection", async (ctx) => {
    if (!app) return ctx.skip();
    for (const path of ["/v1/responses", "/v1/messages"]) {
      const before = connections;
      for (let i = 0; i < 6; i++) {
        const res = await post(path, {
          model: "whole", stream: true, max_tokens: 16,
          ...(path === "/v1/responses" ? { input: "hi" } : { messages: [{ role: "user", content: "hi" }] }),
        });
        await res.text();
        await new Promise((resolve) => setTimeout(resolve, 60));
      }
      expect([path, connections - before]).toEqual([path, expect.toSatisfy((n: number) => n <= 1)]);
    }
  });
});
