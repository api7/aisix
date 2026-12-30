import { createHash } from "node:crypto";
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

// E2E: the shapes a request may carry text in besides a string or a `text`
// part. Each is masked in what the upstream receives, with the rest of the
// request untouched, and refused by a blocking row. A passthrough route decides
// on a Responses body as `/v1/responses` does.

const KEY = "sk-input-content-shapes-e2e";
const PASSTHROUGH_KEY = "sk-input-content-shapes-passthrough";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const EMAIL = "jane.doe@example.com";
const MASKED = "[EMAIL_REDACTED]";
const PIXEL = "data:image/png;base64,iVBORw0KGgo=";

type Body = Record<string, unknown>;
const responses = (...input: unknown[]): [string, Body] => ["/v1/responses", { input }];
const call = (type: string, body: Body) => ({ type, call_id: "call_1", ...body });
const chat = (...messages: unknown[]): [string, Body] => ["/v1/chat/completions", { messages }];

const SHAPES: Record<string, [string, Body]> = {
  "a refusal part": responses(
    { type: "message", role: "assistant", content: [{ type: "refusal", refusal: `I will not mail ${EMAIL}.` }] },
    { type: "message", role: "user", content: "Why?" },
  ),
  "a function result that is an object": responses(
    call("function_call", { name: "lookup", arguments: "{}" }),
    call("function_call_output", { output: { user: { mail: EMAIL }, age: 41 } }),
  ),
  "a function result that is a list of records": responses(
    call("function_call", { name: "lookup", arguments: "{}" }),
    call("function_call_output", { output: [{ mail: EMAIL }, { mail: null }] }),
  ),
  "a function result that is a list of records with a text member": responses(
    call("function_call", { name: "lookup", arguments: "{}" }),
    call("function_call_output", { output: [{ text: "Refund policy", source: `kb/${EMAIL}` }] }),
  ),
  "a custom tool result that is an object with a text member": responses(
    call("custom_tool_call", { name: "lookup", input: "go" }),
    call("custom_tool_call_output", { output: { text: "Refund policy", source: { owner: EMAIL } } }),
  ),
  "a function result that is an object with a content part type": responses(
    call("function_call", { name: "lookup", arguments: "{}" }),
    call("function_call_output", { output: { type: "text", text: "Refund policy", source: EMAIL } }),
  ),
  "a function result of parts": responses(
    call("function_call", { name: "lookup", arguments: "{}" }),
    call("function_call_output", { output: [{ type: "input_text", text: EMAIL }, { type: "input_image", image_url: PIXEL }] }),
  ),
  "a function result of plain strings": responses(
    call("function_call", { name: "lookup", arguments: "{}" }),
    call("function_call_output", { output: [{ stdout: "done" }, EMAIL] }),
  ),
  "a custom tool result that is a list of records": responses(
    call("custom_tool_call", { name: "lookup", input: "go" }),
    call("custom_tool_call_output", { output: [{ stdout: `mail ${EMAIL}` }] }),
  ),
  "a custom tool result that is an object": responses(
    call("custom_tool_call", { name: "lookup", input: "go" }),
    call("custom_tool_call_output", { output: { mail: EMAIL } }),
  ),
  "a tool search's arguments": responses(
    call("tool_search_call", { execution: "client", status: "completed", arguments: { query: `mail ${EMAIL}` } }),
    call("tool_search_output", { execution: "client", status: "completed", tools: [] }),
  ),
  "Chat input_text and output_text parts": chat(
    { role: "user", content: [{ type: "input_text", text: `I am ${EMAIL}` }] },
    { role: "assistant", content: [{ type: "output_text", text: `Hello ${EMAIL}` }] },
    { role: "user", content: [{ type: "text", text: "Who am I?" }] },
  ),
};

/** What only a rule may refuse on, or nothing reads, on both paths. */
const DECISIONS: Record<string, [unknown, number]> = {
  "a member name in a function result": [call("function_call_output", { output: [{ [EMAIL]: true }] }), 422],
  "a function result without a match": [call("function_call_output", { output: [{ stdout: "clean", code: 0 }] }), 200],
  "an image in a function result": [call("function_call_output", { output: [{ type: "input_image", image_url: EMAIL }] }), 200],
  "a shell call's output": [
    call("shell_call_output", { output: [{ stdout: EMAIL, stderr: "", outcome: { type: "exit", exit_code: 0 } }] }), 200,
  ],
};

describe("guardrails read every shape a request carries text in", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "resp_1", object: "response", created_at: 1, status: "completed", model: "gpt-4o-mini",
        output: [{ id: "msg_1", type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text: "ok", annotations: [] }] }],
        choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
        usage: { input_tokens: 5, output_tokens: 1, prompt_tokens: 5, completion_tokens: 1, total_tokens: 6 },
      },
    });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({ display_name: "content-shapes", api_key: "sk-mock", api_base: `${upstream.baseUrl}/v1` });
    const guards = {
      mask: { kind: "pii", detectors: [{ type: "email", action: "mask" }] },
      block: { kind: "keyword", patterns: [{ kind: "literal", value: EMAIL }] },
    };
    await seed.createPassthroughRoute({
      name: "content-shapes", path_prefix: "/shapes", target_url: upstream.baseUrl, provider_key_id: pk.id,
    });
    const passthroughKey = await seed.createApiKey({
      key_hash: sha256(PASSTHROUGH_KEY), allowed_models: ["*"], allowed_routes: ["*"],
    });
    for (const [name, row] of Object.entries(guards)) {
      const guard = await seed.createGuardrail(
        { name: `content-shapes-${name}`, enabled: true, hook_point: "input", ...row }, { attach: false });
      const model = await seed.createModel({
        display_name: `shapes-${name}`, provider: "openai", model_name: "gpt-4o-mini", provider_key_id: pk.id,
      });
      await seed.attachGuardrailToModel(guard.id, model.id);
      // DeepSeek speaks Chat Completions, so its Responses requests are translated.
      const chatOnly = await seed.createModel({
        display_name: `shapes-${name}-chat-only`, provider: "deepseek", model_name: "deepseek-chat", provider_key_id: pk.id,
      });
      await seed.attachGuardrailToModel(guard.id, chatOnly.id);
      if (name === "block") {
        await seed.update("guardrail_attachments", crypto.randomUUID(), {
          guardrail_id: guard.id, scope_type: "api_key", scope_id: passthroughKey.id, priority: 1,
        });
      }
    }
    // Seeded last: this key authenticating implies the whole seed set landed.
    await seed.createApiKey({ key_hash: sha256(KEY), allowed_models: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  }, 90_000);

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  const post = (path: string, body: Body, key = KEY) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });

  test.for(Object.entries(SHAPES))("%s", async ([, [path, body]], ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();

    const before = upstream.receivedRequests.length;
    const masked = await post(path, { model: "shapes-mask", ...body });
    expect(masked.status, await masked.text()).toBe(200);
    expect(upstream.receivedRequests).toHaveLength(before + 1);
    const sent = JSON.parse(upstream.receivedRequests.at(-1)!.body) as Body;
    expect(sent).toMatchObject(JSON.parse(JSON.stringify(body).replaceAll(EMAIL, MASKED)) as Body);

    const blocked = await post(path, { model: "shapes-block", ...body });
    expect(blocked.status, await blocked.text()).toBe(422);
    expect(upstream.receivedRequests).toHaveLength(before + 1);
  });

  const record = (source: string) => ({ text: "Refund policy", source });
  test.for<[string, unknown, string]>([
    ["a list of records", [record(EMAIL)], JSON.stringify([record(MASKED)])],
    ["a part and a record", [{ type: "input_text", text: "Found:" }, record(EMAIL)], `Found:\n${JSON.stringify(record(MASKED))}`],
    ["an object with a content part type", { type: "text", ...record(EMAIL) }, JSON.stringify({ type: "text", ...record(MASKED) })],
  ])("a function result that is %s reaches a Chat upstream whole and masked", async ([, output, expected], ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    const [path, body] = responses(
      call("function_call", { name: "lookup", arguments: "{}" }), call("function_call_output", { output }),
    );

    const before = upstream.receivedRequests.length;
    const masked = await post(path, { model: "shapes-mask-chat-only", ...body });
    expect(masked.status, await masked.text()).toBe(200);
    expect(upstream.receivedRequests).toHaveLength(before + 1);
    const sent = JSON.parse(upstream.receivedRequests.at(-1)!.body) as { messages: Body[] };
    expect(sent.messages.at(-1)).toMatchObject({ role: "tool", tool_call_id: "call_1", content: expected });

    const blocked = await post(path, { model: "shapes-block-chat-only", ...body });
    expect(blocked.status, await blocked.text()).toBe(422);
    expect(upstream.receivedRequests).toHaveLength(before + 1);
  });

  const RESPONSES_BODIES: [string, Body, number][] = [
    ...Object.entries(SHAPES).filter(([, [path]]) => path === "/v1/responses")
      .map(([name, [, body]]): [string, Body, number] => [name, body, 422]),
    ...Object.entries(DECISIONS).map(([name, [item, status]]): [string, Body, number] => [name, { input: [item] }, status]),
  ];
  test.for(RESPONSES_BODIES)("%s is decided alike on a passthrough route", async ([, body, status], ctx) => {
    if (!etcdReachable || !app || !upstream) return ctx.skip();
    const typed = await post("/v1/responses", { model: "shapes-block", ...body });
    expect(typed.status, await typed.text()).toBe(status);
    const relayed = await post("/shapes/v1/responses", { model: "gpt-4o-mini", ...body }, PASSTHROUGH_KEY);
    expect(relayed.status, await relayed.text()).toBe(status);
  });
});
