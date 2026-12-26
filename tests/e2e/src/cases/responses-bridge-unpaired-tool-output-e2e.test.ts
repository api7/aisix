import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, beforeEach, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a `function_call_output` that answers no function call, sent to
// `/v1/responses` on a model whose upstream has no Responses API.
//
// The Responses API takes one: `call_id` is optional
// (https://platform.openai.com/docs/api-reference/responses/create). Codex
// sends its IDE context that way, right before the user's message, and keeps
// it in the thread. A chat upstream answers 400 to a tool result that names
// no call of the turn before it, so the mock does too.

const CALLER = "sk-responses-unpaired-output";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const CONTEXT = "# Context from my IDE setup:\n\n## Open tabs:\n- report.md\n";
const IDE_CONTEXT = {
  type: "function_call_output",
  id: "fco_019b5b1c",
  name: "ide_context",
  namespace: "agent",
  output: CONTEXT,
};
const user = (text: string) => ({ type: "message", role: "user", content: [{ type: "input_text", text }] });
const call = (call_id: string) => ({ type: "function_call", call_id, name: "shell", arguments: '{"command":"ls"}' });
const output = (call_id: string) => ({ type: "function_call_output", call_id, output: `result of ${call_id}` });
const TOOLS = [{
  type: "function",
  name: "shell",
  parameters: { type: "object", properties: { command: { type: "string" } }, required: ["command"] },
}];
const HISTORY = [
  user("list the files"),
  call("call_1"),
  output("call_1"),
  { type: "message", role: "assistant", content: [{ type: "output_text", text: "One file." }] },
];

type Json = Record<string, any>;

/** What a chat upstream says about results that do not answer the calls right before them. */
function toolResultError(messages: Json[]): string | undefined {
  let open: string[] = [];
  for (const [i, m] of messages.entries()) {
    if (m.role === "tool") {
      if (!open.includes(m.tool_call_id)) return `messages[${i}]: tool_call_id "${m.tool_call_id}" matches no preceding call`;
      open = open.filter((id) => id !== m.tool_call_id);
      continue;
    }
    if (open.length > 0) return `messages[${i}]: calls ${open.join(", ")} have no result`;
    open = (m.tool_calls ?? []).map((c: Json) => c.id);
  }
  return undefined;
}

function answer(path: string, body: Json): { status: number; body: unknown } {
  if (path === "/v1/chat/completions") {
    const message = toolResultError(body.messages);
    if (message) return { status: 400, body: { error: { message, type: "invalid_request_error" } } };
    return {
      status: 200,
      body: {
        id: "chatcmpl-1", object: "chat.completion", created: 1, model: body.model,
        choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 9, completion_tokens: 1, total_tokens: 10 },
      },
    };
  }
  if (path === "/v1/messages") {
    return {
      status: 200,
      body: {
        id: "msg_1", type: "message", role: "assistant", model: body.model,
        content: [{ type: "text", text: "ok" }], stop_reason: "end_turn",
        usage: { input_tokens: 9, output_tokens: 1 },
      },
    };
  }
  if (path === "/v1/responses") {
    return {
      status: 200,
      body: {
        id: "resp_1", object: "response", created_at: 1, status: "completed", model: body.model,
        output: [{ type: "message", id: "msg_1", role: "assistant", status: "completed", content: [{ type: "output_text", text: "ok", annotations: [] }] }],
        usage: { input_tokens: 9, output_tokens: 1, total_tokens: 10 },
      },
    };
  }
  return {
    status: 200,
    body: {
      candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }],
      usageMetadata: { promptTokenCount: 9, candidatesTokenCount: 1, totalTokenCount: 10 },
    },
  };
}

describe("/v1/responses: a tool output that answers no call", () => {
  let app: SpawnedApp | undefined;
  let server: Server | undefined;
  const received: Array<{ path: string; body: Json }> = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;

    server = createServer((req, res) => {
      let raw = "";
      req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
      req.on("end", () => {
        const path = req.url ?? "";
        const body = JSON.parse(raw) as Json;
        received.push({ path, body });
        const reply = answer(path, body);
        res.writeHead(reply.status, { "content-type": "application/json" });
        res.end(JSON.stringify(reply.body));
      });
    });
    await new Promise<void>((resolve) => server!.listen(0, "127.0.0.1", resolve));
    const { port } = server.address() as { port: number };
    const base = `http://127.0.0.1:${port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const targets: Array<[string, string, string, Json]> = [
      ["via-chat", "openai", "relay-model", { api_key: "sk-mock", api_base: `${base}/v1`, apis: {} }],
      ["native", "openai", "gpt-5", { api_key: "sk-mock", api_base: `${base}/v1` }],
      ["via-messages", "anthropic", "claude-sonnet-4-5", { adapter: "anthropic", api_key: "sk-mock", api_base: base }],
      ["via-gemini", "google", "gemini-2.5-flash", {
        adapter: "vertex",
        api_key: JSON.stringify({ access_token: "ya29.mock", project: "p", region: "us-central1" }),
        api_base: base,
      }],
    ];
    for (const [display_name, provider, model_name, key] of targets) {
      const pk = await seed.createProviderKey({ display_name: `${display_name}-pk`, provider, ...key } as never);
      await seed.createModel({ display_name, provider, model_name, provider_key_id: pk.id });
    }
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] });
    const probe = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  });

  beforeEach(() => {
    received.length = 0;
  });

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((resolve) => (server ? server.close(() => resolve()) : resolve()));
  });

  async function send(model: string, input: unknown[]): Promise<Json> {
    const res = await fetch(`${app!.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model, input, tools: TOOLS }),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    expect(received).toHaveLength(1);
    return received[0]!.body;
  }

  const CHAT_CALL = (id: string) => ({ id, type: "function", function: { name: "shell", arguments: '{"command":"ls"}' } });

  test("a chat upstream reads Codex's IDE context as a user message", async (ctx) => {
    if (!app) return void ctx.skip();
    const sent = await send("via-chat", [...HISTORY, IDE_CONTEXT, user("what is open?")]);
    expect(sent.messages).toEqual([
      { role: "user", content: "list the files" },
      { role: "assistant", content: null, tool_calls: [CHAT_CALL("call_1")] },
      { role: "tool", tool_call_id: "call_1", content: "result of call_1" },
      { role: "assistant", content: "One file." },
      { role: "user", content: CONTEXT },
      { role: "user", content: "what is open?" },
    ]);
  });

  test("context between two results of one turn follows both", async (ctx) => {
    if (!app) return void ctx.skip();
    const sent = await send("via-chat", [
      user("list the files"), call("call_1"), call("call_2"), output("call_1"), IDE_CONTEXT, output("call_2"),
    ]);
    expect(sent.messages).toEqual([
      { role: "user", content: "list the files" },
      { role: "assistant", content: null, tool_calls: [CHAT_CALL("call_1"), CHAT_CALL("call_2")] },
      { role: "tool", tool_call_id: "call_1", content: "result of call_1" },
      { role: "tool", tool_call_id: "call_2", content: "result of call_2" },
      { role: "user", content: CONTEXT },
    ]);
  });

  test("a Messages upstream reads it as text of the user turn", async (ctx) => {
    if (!app) return void ctx.skip();
    const sent = await send("via-messages", [...HISTORY, IDE_CONTEXT, user("what is open?")]);
    expect(sent.messages.at(-1)).toEqual({
      role: "user",
      content: [{ type: "text", text: CONTEXT }, { type: "text", text: "what is open?" }],
    });
    const results = sent.messages.flatMap((m: Json) => m.content).filter((b: Json) => b.type === "tool_result");
    expect(results.map((b: Json) => b.tool_use_id)).toEqual(["call_1"]);
  });

  test("a Gemini upstream reads it as text of the user turn", async (ctx) => {
    if (!app) return void ctx.skip();
    const sent = await send("via-gemini", [...HISTORY, IDE_CONTEXT, user("what is open?")]);
    const parts = sent.contents.flatMap((c: Json) => c.parts.map((p: Json) => ({ role: c.role, ...p })));
    expect(parts.slice(-2)).toEqual([
      { role: "user", text: CONTEXT },
      { role: "user", text: "what is open?" },
    ]);
    expect(parts.filter((p: Json) => p.functionResponse)).toHaveLength(1);
  });

  // The Gemini translation refuses a tool message whose call it cannot find.
  test("a result naming an unknown call reaches Gemini as user text", async (ctx) => {
    if (!app) return void ctx.skip();
    const sent = await send("via-gemini", [user("what is in the file?"), output("call_unknown")]);
    expect(sent.contents.flatMap((c: Json) => c.parts)).toEqual([
      { text: "what is in the file?" },
      { text: "result of call_unknown" },
    ]);
  });

  test("a Responses upstream gets the item as the client sent it", async (ctx) => {
    if (!app) return void ctx.skip();
    const input = [...HISTORY, IDE_CONTEXT, user("what is open?")];
    const sent = await send("native", input);
    expect(received[0]!.path).toBe("/v1/responses");
    expect(sent.input).toEqual(input);
  });
});
