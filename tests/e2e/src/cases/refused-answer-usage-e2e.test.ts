import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, SeedClient, slsLogsFor, spawnApp, startMockSls, waitConfigPropagation, waitForSlsLog,
  type MockSls, type SpawnedApp,
} from "../harness/index.js";

// An answer the gateway receives and then refuses to pass on has already
// been paid for, so the request's usage event reports the tokens the
// upstream counted.

const CALLER = "sk-refused-answer";
const LOGSTORE = "refused-answer";
const FORBIDDEN = "refusedanswerword";
const USAGE = { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 };
const ANTHROPIC_USAGE = { input_tokens: 11, output_tokens: 7 };
const user = { role: "user", content: "hi" };

const chat = (message: object, finish_reason = "stop") => ({
  id: "chatcmpl-1", object: "chat.completion", created: 1, model: "m",
  choices: [{ index: 0, message: { role: "assistant", content: null, ...message }, finish_reason }], usage: USAGE,
});
const ANSWERS: Record<string, object> = {
  "/leaky/v1/chat/completions": chat({ content: `it is ${FORBIDDEN}` }),
  "/leaky/v1/completions": { id: "cmpl-1", object: "text_completion", created: 1, model: "m", choices: [{ index: 0, text: FORBIDDEN, finish_reason: "stop" }], usage: USAGE },
  "/leaky/v1/responses": {
    id: "resp_1", object: "response", status: "completed", model: "m",
    output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: FORBIDDEN }] }],
    usage: { ...ANTHROPIC_USAGE, total_tokens: 18 },
  },
  "/leaky/v1/messages": {
    id: "msg_1", type: "message", role: "assistant", model: "m", stop_reason: "end_turn",
    content: [{ type: "text", text: FORBIDDEN }], usage: ANTHROPIC_USAGE,
  },
  "/broken/v1/chat/completions": chat(
    { tool_calls: [{ id: "call_1", type: "function", function: { name: "f", arguments: '{"a": nope' } }] },
    "tool_calls",
  ),
};

/** model, what it is asked with, and the status the caller gets. */
const CASES: [name: string, provider: string, path: string, body: object, status: number][] = [
  ["chat", "openai", "/v1/chat/completions", { messages: [user] }, 422],
  ["completions", "openai", "/v1/completions", { prompt: "hi" }, 422],
  ["responses", "openai", "/v1/responses", { input: "hi" }, 422],
  ["responses-converted", "anthropic", "/v1/responses", { input: "hi" }, 422],
  ["gemini", "openai", "/v1beta/models/gemini:generateContent", { contents: [{ role: "user", parts: [{ text: "hi" }] }] }, 422],
  ["messages", "anthropic", "/v1/messages", { max_tokens: 9, messages: [user] }, 422],
  ["messages-converted", "openai", "/v1/messages", { max_tokens: 9, messages: [user] }, 422],
  ["messages-arguments", "openai", "/v1/messages", { max_tokens: 9, messages: [user] }, 502],
];

describe("usage of an answer the gateway refuses to pass on", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let upstream: Server | undefined;

  const post = (path: string, body: object) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    upstream = createServer((req, res) => {
      req.resume().on("end", () => {
        const answer = ANSWERS[req.url!];
        res.writeHead(answer ? 200 : 404, { "content-type": "application/json" }).end(JSON.stringify(answer ?? {}));
      });
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${(upstream.address() as AddressInfo).port}`;
    app = await spawnApp({ extraEnv: { SLS_CRED_MOCK_AK_ID: "ak", SLS_CRED_MOCK_AK_SECRET: "secret" } });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "refused-answer-sls", enabled: true, kind: "aliyun_sls", endpoint: sls.url, project: "refused-answer",
      logstore: LOGSTORE, credential_ref: "mock", content_mode: "metadata_only",
    });
    await seed.createGuardrail({
      name: "refused-answer-guard", enabled: true, hook_point: "output", kind: "keyword",
      patterns: [{ kind: "literal", value: FORBIDDEN }],
    });
    for (const [name, provider] of CASES) {
      const root = `${base}/${name === "messages-arguments" ? "broken" : "leaky"}`;
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`, provider, api_key: "sk-mock", api_base: provider === "openai" ? `${root}/v1` : root,
      });
      await seed.createModel({ display_name: name, provider, model_name: "m", provider_key_id: pk.id });
    }
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      return res.status === 200 && (await res.text()).includes("messages-arguments");
    });
  });

  afterAll(async () => {
    await app?.exit();
    await sls?.close();
    upstream?.closeAllConnections();
    await new Promise((resolve) => (upstream ? upstream.close(resolve) : resolve(undefined)));
  });

  test.for(CASES)("%s reports the tokens the upstream counted", async ([name, , path, body, status], ctx) => {
    if (!app || !sls) return ctx.skip();
    const res = await post(path, { model: name, ...body });
    const text = await res.text();
    expect(res.status, text).toBe(status);
    expect(text).not.toContain(FORBIDDEN);
    const isRow = (l: Map<string, string>) => l.get("requested_model") === name;
    const row = await waitForSlsLog(sls, LOGSTORE, isRow, `${name} usage row`);
    expect(Object.fromEntries(row)).toMatchObject({
      status_code: String(status),
      prompt_tokens: "11",
      completion_tokens: "7",
      guardrail_blocked: String(status === 422),
      error_class: status === 422 ? "content_filter" : "upstream_decode",
    });
    // Rows are exported in order: a later request's row follows every one of
    // this request's.
    const later = await post("/v1/chat/completions", { model: "no-such-model", messages: [user] });
    await later.text();
    const laterId = later.headers.get("x-aisix-request-id");
    await waitForSlsLog(sls, LOGSTORE, (l) => l.get("request_id") === laterId, `${name} later row`);
    expect(slsLogsFor(sls, LOGSTORE).filter(isRow)).toHaveLength(1);
  });
});
