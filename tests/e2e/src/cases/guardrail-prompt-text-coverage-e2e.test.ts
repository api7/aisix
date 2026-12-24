import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// Every place a request carries prompt text is read by an input guardrail,
// whichever of the two ways its kind reads a request: field by field, masking
// in place (`pii`), or as one text (`openai_moderation`, which records here
// what it was sent). Each case plants a marker and an address in one field.

const CALLER = "sk-prompt-text-coverage";
const MASK = "[EMAIL_REDACTED]";
const ADDRESS = "someone@corp.example";
/** The planted text of the field `name`. */
const planted = (name: string) => `${name}MARK ${ADDRESS}`;
const hi = { role: "user", content: "hi" };
const messages = (content: unknown[], before: unknown[] = []) => ({
  model: "claude",
  max_tokens: 16,
  messages: [...before, { role: "user", content }],
});
const document = (more: object) => ({ type: "document", ...more });
const searchResult = (name: string) => ({
  type: "search_result",
  source: "https://kb.example/1",
  title: planted(`${name}TITLE`),
  content: [{ type: "text", text: planted(`${name}TEXT`) }],
});

const bothSpellings = (call: string, response: string) => ({
  contents: [
    { role: "user", parts: [{ text: "hi" }] },
    {
      role: "model",
      parts: [{ functionCall: { name: "f", args: { q: planted(`${call}A`) } }, function_call: { name: "f", args: { q: planted(`${call}B`) } } }],
    },
    {
      role: "user",
      parts: [{ functionResponse: { name: "f", response: { r: planted(`${response}A`) } }, function_response: { name: "f", response: { r: planted(`${response}B`) } } }],
    },
  ],
});

const CASES: Record<string, { path: string; body: object; fields: string[] }> = {
  "messages: a text document": {
    path: "/v1/messages",
    body: messages([
      document({ title: planted("TITLE"), context: planted("CONTEXT"), source: { type: "text", media_type: "text/plain", data: planted("DATA") } }),
    ]),
    fields: ["TITLE", "CONTEXT", "DATA"],
  },
  "messages: a content document": {
    path: "/v1/messages",
    body: messages([
      document({ source: { type: "content", content: planted("STRING") } }),
      document({ source: { type: "content", content: [{ type: "text", text: planted("BLOCK") }] } }),
    ]),
    fields: ["STRING", "BLOCK"],
  },
  "messages: a document inside a tool result": {
    path: "/v1/messages",
    body: messages(
      [{ type: "tool_result", tool_use_id: "t1", content: [document({ source: { type: "text", media_type: "text/plain", data: planted("NESTED") } })] }],
      [hi, { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] }],
    ),
    fields: ["NESTED"],
  },
  "messages: a search result": {
    path: "/v1/messages",
    body: messages([searchResult("TOP")]),
    fields: ["TOPTITLE", "TOPTEXT"],
  },
  "messages: a search result inside a tool result": {
    path: "/v1/messages",
    body: messages(
      [{ type: "tool_result", tool_use_id: "t1", content: [searchResult("INNER")] }],
      [hi, { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "read", input: {} }] }],
    ),
    fields: ["INNERTITLE", "INNERTEXT"],
  },
  "messages: a replayed MCP call": {
    path: "/v1/messages",
    body: messages(
      [{ type: "text", text: "go on" }],
      [
        hi,
        {
          role: "assistant",
          content: [
            { type: "mcp_tool_use", id: "m1", name: "lookup", server_name: "crm", input: { q: planted("MCPIN") } },
            { type: "mcp_tool_result", tool_use_id: "m1", is_error: false, content: [{ type: "text", text: planted("MCPOUT") }] },
          ],
        },
      ],
    ),
    fields: ["MCPIN", "MCPOUT"],
  },
  "count_tokens: a text document": {
    path: "/v1/messages/count_tokens",
    body: messages([document({ source: { type: "text", media_type: "text/plain", data: planted("COUNTED") } })]),
    fields: ["COUNTED"],
  },
  "chat: a legacy function call": {
    path: "/v1/chat/completions",
    body: {
      model: "gpt",
      messages: [
        hi,
        { role: "assistant", content: null, function_call: { name: "mail", arguments: JSON.stringify({ to: planted("ARGS") }) } },
        { role: "function", name: "mail", content: "sent" },
      ],
    },
    fields: ["ARGS"],
  },
  "completions: suffix": {
    path: "/v1/completions",
    body: { model: "gpt", prompt: "write", suffix: planted("SUFFIX") },
    fields: ["SUFFIX"],
  },
  "speech: instructions": {
    path: "/v1/audio/speech",
    body: { model: "gpt", input: "hello", voice: "alloy", instructions: planted("INSTRUCTIONS") },
    fields: ["INSTRUCTIONS"],
  },
  "gemini: a null spelling hides nothing": {
    path: "/v1beta/models/gem:generateContent",
    body: { contents: [{ role: "user", parts: [{ text: null, inlineData: { mimeType: "image/png", data: "QUJD" } }] }], systemInstruction: null, system_instruction: { parts: [{ text: planted("SNAKE") }] } },
    fields: ["SNAKE"],
  },
  "gemini: both spellings of a call and its response": {
    path: "/v1beta/models/gem:generateContent",
    body: bothSpellings("CALL", "RESP"),
    fields: ["CALLA", "CALLB", "RESPA", "RESPB"],
  },
  "gemini countTokens: both spellings of a call and its response": {
    path: "/v1beta/models/gem:countTokens",
    body: bothSpellings("CALL", "RESP"),
    fields: ["CALLA", "CALLB", "RESPA", "RESPB"],
  },
  "gemini: both spellings of executed code": {
    path: "/v1beta/models/gem:generateContent",
    body: {
      contents: [
        { role: "user", parts: [{ text: "hi" }] },
        {
          role: "model",
          parts: [{ executableCode: { language: "PYTHON", code: planted("CODEA") }, executable_code: { language: "PYTHON", code: planted("CODEB") } }],
        },
      ],
    },
    fields: ["CODEA", "CODEB"],
  },
  "gemini: both spellings of the system instruction": {
    path: "/v1beta/models/gem:generateContent",
    body: {
      contents: [{ role: "user", parts: [{ text: "hi" }] }],
      systemInstruction: { parts: [{ text: planted("CAMEL") }] },
      system_instruction: { parts: [{ text: planted("OTHER") }] },
    },
    fields: ["CAMEL", "OTHER"],
  },
};

describe("input guardrails read all prompt text", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  const moderated: string[] = [];
  let sent: { path: string; body: string }[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const path = (req.url ?? "/").split("?")[0];
        const body = Buffer.concat(chunks).toString("utf8");
        res.setHeader("content-type", "application/json");
        if (path.endsWith("/moderations")) {
          moderated.push(String(JSON.parse(body).input));
          return res.end(JSON.stringify({ id: "m", model: "m", results: [{ flagged: false, categories: {}, category_scores: {} }] }));
        }
        sent.push({ path, body });
        if (path.endsWith("/count_tokens")) return res.end(JSON.stringify({ input_tokens: 3 }));
        if (path.endsWith("/messages")) {
          return res.end(
            JSON.stringify({
              id: "msg_1", type: "message", role: "assistant", model: "claude-x", stop_reason: "end_turn",
              content: [
                { type: "server_tool_use", id: "s1", name: "web_search", input: { query: `about ${ADDRESS}` } },
                { type: "mcp_tool_use", id: "m2", name: "lookup", server_name: "crm", input: { who: ADDRESS } },
                { type: "text", text: "ok" },
              ],
              usage: { input_tokens: 1, output_tokens: 1 },
            }),
          );
        }
        if (path.includes("countTokens")) return res.end(JSON.stringify({ totalTokens: 3 }));
        if (path.includes("generateContent")) {
          return res.end(JSON.stringify({ candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }] }));
        }
        const choice = { index: 0, finish_reason: "stop", text: "ok", message: { role: "assistant", content: "ok" } };
        res.end(JSON.stringify({ id: "c", object: "chat.completion", created: 1, model: "g", choices: [choice], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } }));
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${(upstream.address() as { port: number }).port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const providers = [
      { name: "gpt", provider: "openai", api_base: `${base}/v1` },
      { name: "claude", provider: "anthropic", api_base: base },
      { name: "gem", provider: "openai", api_base: `${base}/v1beta`, apis: { gemini: {} } },
    ];
    for (const { name, provider, ...pk } of providers) {
      const key = await seed.createProviderKey({ display_name: `${name}-pk`, api_key: "sk-mock", ...pk });
      await seed.createModel({ display_name: name, provider, model_name: `${name}-x`, provider_key_id: key.id });
    }
    await seed.createGuardrail({
      name: "coverage-pii", enabled: true, kind: "pii", hook_point: "both", detectors: [{ type: "email", action: "mask" }],
    });
    await seed.createGuardrail({
      name: "coverage-moderation", enabled: true, kind: "openai_moderation", hook_point: "input", fail_open: false,
      api_key: "sk-moderation", endpoint: base,
    });
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"), allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.text();
      return res.status === 200;
    });
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  const call = async (path: string, body: object) => {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json", "anthropic-version": "2023-06-01" },
      body: JSON.stringify(body),
    });
    return { status: res.status, raw: await res.text() };
  };

  for (const [name, { path, body, fields }] of Object.entries(CASES)) {
    test(name, async (ctx) => {
      if (!app) return ctx.skip();
      moderated.length = 0;
      sent = [];
      const res = await call(path, body);
      expect(res.status, res.raw).toBe(200);
      const read = moderated.join("\n");
      expect(sent).toHaveLength(1);
      expect(sent[0].body).not.toContain(ADDRESS);
      for (const field of fields) {
        expect(read, `${field} read as one text`).toContain(`${field}MARK`);
        expect(sent[0].body, `${field} masked in place`).toContain(`${field}MARK ${MASK}`);
      }
    });
  }

  test("messages: hosted and MCP tool inputs in an answer are masked", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("/v1/messages", messages([{ type: "text", text: "hi" }]));
    expect(res.status, res.raw).toBe(200);
    const { content } = JSON.parse(res.raw);
    expect(content[0].input).toEqual({ query: `about ${MASK}` });
    expect(content[1].input).toEqual({ who: MASK });
  });
});
