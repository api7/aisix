import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a streamed /v1/messages response held whole for an output row that
// judges the whole response text (an `openai_moderation` row, which reads the
// text the gateway assembles from the stream rather than the frames) is
// judged by the text each content block carries, whatever deltas it streamed
// in:
// - a flagged phrase split across two text deltas of one block blocks;
// - a flagged phrase split across two `partial_json` deltas of one tool call
//   blocks;
// - the same on a /v1/messages stream an OpenAI-shape upstream answers, its
//   tool call's arguments split across two chunks;
// - two blocks are separate texts: a phrase formed only by the end of one
//   block and the start of the next is not flagged.

const KEY = "sk-msg-stream-split-delta-e2e";
const KEYWORD = "forbidden-word";

const start = (content: object) =>
  JSON.stringify({
    type: "message_start",
    message: { id: "msg_s", role: "assistant", content: [], model: "claude-x", stop_reason: null, usage: { input_tokens: 5, output_tokens: 1 }, ...content },
  });
const blockStart = (index: number, block: object) =>
  JSON.stringify({ type: "content_block_start", index, content_block: block });
const text = (index: number, t: string) =>
  JSON.stringify({ type: "content_block_delta", index, delta: { type: "text_delta", text: t } });
const json = (index: number, t: string) =>
  JSON.stringify({ type: "content_block_delta", index, delta: { type: "input_json_delta", partial_json: t } });
const stop = (index: number) => JSON.stringify({ type: "content_block_stop", index });
const end = [
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 12 } }),
  JSON.stringify({ type: "message_stop" }),
];

// Flags any input containing KEYWORD, as the moderation API flags a
// harmful text.
async function startModerationMock(): Promise<{ baseUrl: string; inputs: string[]; close(): Promise<void> }> {
  const inputs: string[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const input = (JSON.parse(raw) as { input?: unknown }).input;
      const text = typeof input === "string" ? input : JSON.stringify(input);
      inputs.push(text);
      const flagged = text.includes(KEYWORD);
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          id: "modr-mock",
          model: "omni-moderation-latest",
          results: [
            {
              flagged,
              categories: { violence: flagged },
              category_scores: { violence: flagged ? 0.97 : 0.01 },
            },
          ],
        }),
      );
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = (server.address() as { port: number }).port;
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    inputs,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

const STREAMS: Record<string, string[]> = {
  "split-text": [
    start({}),
    blockStart(0, { type: "text", text: "" }),
    text(0, "the code is forbid"),
    text(0, "den-word, over."),
    stop(0),
    ...end,
  ],
  "split-tool-args": [
    start({}),
    blockStart(0, { type: "text", text: "" }),
    text(0, "calling the tool"),
    stop(0),
    blockStart(1, { type: "tool_use", id: "toolu_1", name: "lookup", input: {} }),
    json(1, '{"q":"forbid'),
    json(1, 'den-word"}'),
    stop(1),
    ...end,
  ],
  "across-blocks": [
    start({}),
    blockStart(0, { type: "text", text: "" }),
    text(0, "first block ends forbidden"),
    stop(0),
    blockStart(1, { type: "text", text: "" }),
    text(1, "-word starts the second"),
    stop(1),
    ...end,
  ],
};

// An OpenAI-shape upstream: one tool call whose arguments arrive in two
// chunks.
const chunk = (delta: object, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-split",
    object: "chat.completion.chunk",
    created: 1,
    model: "gpt-x",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
const CHAT_SPLIT_TOOL_ARGS = [
  chunk({ role: "assistant", content: null }),
  chunk({ tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "lookup", arguments: "" } }] }),
  chunk({ tool_calls: [{ index: 0, function: { arguments: '{"q":"forbid' } }] }),
  chunk({ tool_calls: [{ index: 0, function: { arguments: 'den-word"}' } }] }),
  chunk({}, "tool_calls"),
  "[DONE]",
];
// The same, with the call's first delta naming it and carrying no
// `arguments` key, as some OpenAI-compatible servers send it.
const CHAT_SPLIT_TOOL_ARGS_NAMED_FIRST = [
  chunk({ role: "assistant", content: null }),
  chunk({ tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "lookup" } }] }),
  ...CHAT_SPLIT_TOOL_ARGS.slice(2),
];

describe("a streamed /v1/messages response judged whole by an output row", () => {
  const upstreams: OpenAiUpstream[] = [];
  let proxyUrl = "";
  let etcdReachable = false;
  let spawned: SpawnedApp | undefined;
  let moderation: Awaited<ReturnType<typeof startModerationMock>> | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    moderation = await startModerationMock();
    spawned = await spawnApp();
    proxyUrl = spawned.proxyUrl;
    const seed = new SeedClient(etcd, spawned.etcdPrefix);
    const guard = await seed.createGuardrail(
      {
        name: "msg-split-delta-moderation",
        enabled: true,
        hook_point: "output",
        kind: "openai_moderation",
        api_key: "sk-moderation-key",
        endpoint: moderation.baseUrl,
      },
      { attach: false },
    );
    const upstreamStreams: Array<[string, string, string[]]> = [
      ...Object.entries(STREAMS).map(([name, events]): [string, string, string[]] => [name, "anthropic", events]),
      ["bridged-tool-args", "openai", CHAT_SPLIT_TOOL_ARGS],
      ["bridged-named-first", "openai", CHAT_SPLIT_TOOL_ARGS_NAMED_FIRST],
    ];
    for (const [name, provider, events] of upstreamStreams) {
      const upstream = await startOpenAiUpstream({ streamEvents: events, eventDelayMs: 2 });
      upstreams.push(upstream);
      const pk = await seed.createProviderKey({
        display_name: `msg-split-${name}-pk`,
        api_key: "sk-mock",
        api_base: upstream.baseUrl,
      });
      const model = await seed.createModel({
        display_name: `msg-split-${name}`,
        provider,
        model_name: provider === "openai" ? "gpt-x" : "claude-x",
        provider_key_id: pk.id,
      });
      await seed.attachGuardrailToModel(guard.id, model.id);
    }
    // Seeded last: this key authenticating implies the whole seed set landed.
    await seed.createApiKey({
      key_hash: createHash("sha256").update(KEY).digest("hex"),
      allowed_models: ["*"],
    });
    await waitConfigPropagation(
      async () =>
        (await fetch(`${proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${KEY}` } })).status === 200,
    );
  }, 90_000);

  afterAll(async () => {
    await spawned?.exit();
    for (const u of upstreams) await u.close();
    await moderation?.close();
  });

  const stream = async (model: string): Promise<string> => {
    const res = await fetch(`${proxyUrl}/v1/messages`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-api-key": KEY },
      body: JSON.stringify({
        model,
        max_tokens: 64,
        stream: true,
        messages: [{ role: "user", content: "go" }],
      }),
    });
    const body = await res.text();
    expect(res.status, body).toBe(200);
    return body;
  };

  test.for([
    ["msg-split-split-text", "forbid"],
    ["msg-split-split-tool-args", "forbid"],
    ["msg-split-bridged-tool-args", "forbid"],
    ["msg-split-bridged-named-first", "forbid"],
  ])("%s: a phrase split across one block's deltas is judged whole", async ([model, fragment], ctx) => {
    if (!etcdReachable || !spawned) return ctx.skip();
    const body = await stream(model!);
    expect(body, "the held content never reaches the client").not.toContain(fragment!);
    expect(body, "the stream ends with an error event").toContain("event: error");
    const frame = body.slice(body.lastIndexOf("event: error"));
    const payload = JSON.parse(
      frame.slice(frame.indexOf("data: ") + "data: ".length, frame.indexOf("\n\n")),
    ) as { error: { code?: string } };
    expect(payload.error.code).toBe("content_filter");
  });

  test("a phrase formed only across two blocks is not judged as one", async (ctx) => {
    if (!etcdReachable || !spawned) return ctx.skip();
    const body = await stream("msg-split-across-blocks");
    expect(body).not.toContain("event: error");
    expect(body).toContain("first block ends forbidden");
    expect(body).toContain("-word starts the second");
    expect(moderation!.inputs.some((i) => i.includes("first block ends forbidden"))).toBe(true);
  });
});
