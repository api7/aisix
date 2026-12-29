import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// An image, file or audio part a tool returned reaches the upstream when
// the gateway converts protocols, in the slot the target protocol has for
// it:
//   - Gemini (Vertex AI and AI Studio's native generateContent): inside
//     `functionResponse.parts`, with the result's text in `response`.
//   - Anthropic: inside the `tool_result` content, as image / document
//     blocks.
//   - Bedrock Converse: documents inside the `toolResult` content; images
//     beside the `toolResult` in the same user message, for every model,
//     since several models reject an image inside it.
//   - A Chat Completions upstream reached from /v1/responses or
//     /v1/messages: Chat's `tool` message carries text only, so the media
//     follow the run of tool messages in one user message that opens with a
//     sentence marking them as tool output; a tool message left with no
//     text says where its media went.
// A /v1/chat/completions request to a Chat Completions upstream is not
// converted, so its tool message is forwarded as the client sent it.
//
// Reference:
//   - <https://ai.google.dev/api/caching#FunctionResponse>
//   - <https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/implement-tool-use#handling-tool-use-and-tool-result-content-blocks>
//   - <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolResultContentBlock.html>
//   - <https://platform.openai.com/docs/api-reference/chat/create>

const CALLER = "sk-tool-result-media";
const PNG_B64 = "iVBORw0KGgo=";
const PNG_URL = `data:image/png;base64,${PNG_B64}`;
const WAV_B64 = "UklGRiQAAABXQVZF";
const PDF_B64 = "JVBERi0xLjQ=";
/** The opening text part of the user message that carries tool media. */
const BOUNDARY = { type: "text", text: expect.stringMatching(/tool output/i) };
/** What a tool message left with no text says instead. */
const PLACEHOLDER = expect.stringMatching(/\S/);

const GEMINI_REPLY = {
  candidates: [{ content: { role: "model", parts: [{ text: "red" }] }, finishReason: "STOP" }],
  usageMetadata: { promptTokenCount: 7, candidatesTokenCount: 1, totalTokenCount: 8 },
};
const ANTHROPIC_REPLY = {
  id: "msg_tool_media",
  type: "message",
  role: "assistant",
  model: "claude",
  content: [{ type: "text", text: "red" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 7, output_tokens: 1 },
};
const CONVERSE_REPLY = {
  output: { message: { role: "assistant", content: [{ text: "red" }] } },
  stopReason: "end_turn",
  usage: { inputTokens: 7, outputTokens: 1, totalTokens: 8 },
  metrics: { latencyMs: 1 },
};
const CHAT_REPLY = {
  id: "chatcmpl-tool-media",
  object: "chat.completion",
  created: 1,
  model: "upstream",
  choices: [{ index: 0, message: { role: "assistant", content: "red" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 7, completion_tokens: 1, total_tokens: 8 },
};

interface RecordingUpstream {
  baseUrl: string;
  received: Array<{ path: string; body: Record<string, any> }>;
  close(): Promise<void>;
}

/** One upstream for every protocol, answering in the shape the path asks for. */
async function startUpstream(): Promise<RecordingUpstream> {
  const received: RecordingUpstream["received"] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = (req.url ?? "/").split("?")[0];
      received.push({ path, body: JSON.parse(Buffer.concat(chunks).toString("utf8")) });
      const reply = path.endsWith(":generateContent")
        ? GEMINI_REPLY
        : path.endsWith("/converse")
          ? CONVERSE_REPLY
          : path.endsWith("/chat/completions")
            ? CHAT_REPLY
            : ANTHROPIC_REPLY;
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify(reply));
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
    close: () =>
      new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}

const TOOLS_CHAT = [
  { type: "function", function: { name: "shot", parameters: { type: "object", properties: {} } } },
];

/** A tool loop on /v1/responses whose tool returned `output`. */
const responsesLoop = (model: string, output: unknown[]) => ({
  model,
  tools: [{ type: "function", name: "shot", parameters: { type: "object", properties: {} } }],
  input: [
    { role: "user", content: [{ type: "input_text", text: "What colour is it?" }] },
    { type: "function_call", call_id: "call_1", name: "shot", arguments: "{}" },
    { type: "function_call_output", call_id: "call_1", output },
  ],
});

/** A tool loop on /v1/messages whose tool returned `content`. */
const messagesLoop = (model: string, content: unknown[]) => ({
  model,
  max_tokens: 16,
  tools: [{ name: "shot", input_schema: { type: "object", properties: {} } }],
  messages: [
    { role: "user", content: "What colour is it?" },
    { role: "assistant", content: [{ type: "tool_use", id: "call_1", name: "shot", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "call_1", content }] },
  ],
});

/** A tool loop on /v1/chat/completions whose tool returned `content`. */
const chatLoop = (model: string, content: unknown[]) => ({
  model,
  tools: TOOLS_CHAT,
  messages: [
    { role: "user", content: "What colour is it?" },
    {
      role: "assistant",
      content: null,
      tool_calls: [{ id: "call_1", type: "function", function: { name: "shot", arguments: "{}" } }],
    },
    { role: "tool", tool_call_id: "call_1", content },
  ],
});

const RESPONSES_OUTPUT = [
  { type: "input_text", text: "screenshot:" },
  { type: "input_image", image_url: PNG_URL },
];
const MESSAGES_CONTENT = [
  { type: "text", text: "screenshot:" },
  { type: "image", source: { type: "base64", media_type: "image/png", data: PNG_B64 } },
];
const CHAT_CONTENT = [
  { type: "text", text: "screenshot:" },
  { type: "image_url", image_url: { url: PNG_URL } },
];

describe("tool-result media across protocol conversion", () => {
  let app: SpawnedApp | undefined;
  let upstream: RecordingUpstream | undefined;
  let media: Server | undefined;
  let mediaPort = 0;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startUpstream();
    // Serves the image or PDF a request names by URL, on loopback:
    // allow-listed for the gateway's download. `/report` is a PDF whose
    // URL names no extension.
    media = createServer((req, res) => {
      const pdf = req.url === "/r.pdf" || req.url === "/report";
      res.setHeader("content-type", pdf ? "application/pdf" : "image/png");
      res.end(Buffer.from(pdf ? PDF_B64 : PNG_B64, "base64"));
    });
    media.keepAliveTimeout = 120_000;
    media.headersTimeout = 125_000;
    await new Promise<void>((resolve) => media!.listen(0, "127.0.0.1", resolve));
    mediaPort = (media.address() as { port: number }).port;
    app = await spawnApp({
      extra: { outbound: { ssrf_protection: { allowed_hosts: [`localhost:${mediaPort}`] } } },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const vertexPk = await seed.createProviderKey({
      display_name: "tool-media-vertex-pk",
      provider: "google",
      adapter: "vertex",
      api_key: JSON.stringify({
        access_token: "ya29.tool-media-e2e",
        project: "proj-e2e",
        region: "us-central1",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "tm-vertex-gemini",
      provider: "google",
      model_name: "gemini-2.5-flash",
      provider_key_id: vertexPk.id,
    });
    // Chat Completions off and generateContent declared: AI Studio's
    // native wire.
    const studioPk = await seed.createProviderKey({
      display_name: "tool-media-studio-pk",
      provider: "openai",
      api_key: "studio-key",
      api_base: `${upstream.baseUrl}/v1beta/openai`,
      apis: { chat_completions: { enabled: false }, gemini: { base: `${upstream.baseUrl}/v1beta` } },
    });
    await seed.createModel({
      display_name: "tm-studio-gemini",
      provider: "openai",
      model_name: "gemini-3.6-flash",
      provider_key_id: studioPk.id,
    });
    const anthropicPk = await seed.createProviderKey({
      display_name: "tool-media-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant-mock",
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "tm-claude",
      provider: "anthropic",
      model_name: "claude-sonnet-4-5",
      provider_key_id: anthropicPk.id,
    });
    const bedrockPk = await seed.createProviderKey({
      display_name: "tool-media-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      api_key: JSON.stringify({
        access_key_id: "AKIA-tool-media",
        secret_access_key: "sk-tool-media",
        region: "us-west-2",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "tm-nova",
      provider: "bedrock",
      model_name: "amazon.nova-pro-v1:0",
      provider_key_id: bedrockPk.id,
    });
    await seed.createModel({
      display_name: "tm-bedrock-claude",
      provider: "bedrock",
      model_name: "anthropic.claude-3-5-haiku-20241022-v1:0",
      provider_key_id: bedrockPk.id,
    });
    // Served by bedrock-runtime's OpenAI-compatible Chat Completions; Grok
    // there with tools too.
    for (const [display_name, model_name] of [
      ["tm-bedrock-gpt", "global.openai.gpt-6.1-sol"],
      ["tm-bedrock-grok", "us.xai.grok-4.6"],
    ]) {
      await seed.createModel({ display_name, provider: "bedrock", model_name, provider_key_id: bedrockPk.id });
    }
    const chatPk = await seed.createProviderKey({
      display_name: "tool-media-chat-pk",
      provider: "openai",
      api_key: "sk-chat-mock",
      api_base: `${upstream.baseUrl}/v1`,
      // Chat Completions only: /v1/responses and /v1/messages are converted.
      apis: { chat_completions: {} },
    });
    await seed.createModel({
      display_name: "tm-chat",
      provider: "openai",
      model_name: "deepseek-flash",
      provider_key_id: chatPk.id,
    });

    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: [
        "tm-vertex-gemini",
        "tm-studio-gemini",
        "tm-claude",
        "tm-bedrock-claude",
        "tm-nova",
        "tm-chat",
        "tm-bedrock-gpt",
        "tm-bedrock-grok",
      ],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await new Promise<void>((resolve) => (media ? media.close(() => resolve()) : resolve()));
  });

  const ready = (ctx: { skip: () => void }) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return false;
    }
    return true;
  };

  /** Sends `body` to `path` and returns the body the upstream received. */
  async function forwarded(path: string, body: unknown): Promise<Record<string, any>> {
    const before = upstream!.received.length;
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "x-api-key": CALLER,
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    expect(upstream!.received.length - before).toBe(1);
    return upstream!.received.at(-1)!.body;
  }

  const GEMINI_RESULT = {
    name: "shot",
    response: { content: "screenshot:" },
    parts: [{ inlineData: { mimeType: "image/png", data: PNG_B64 } }],
  };

  const GEMINI_CASES = [
    ["/v1/responses → Vertex AI", "/v1/responses", () => responsesLoop("tm-vertex-gemini", RESPONSES_OUTPUT)],
    ["/v1/responses → AI Studio", "/v1/responses", () => responsesLoop("tm-studio-gemini", RESPONSES_OUTPUT)],
    ["/v1/messages → Vertex AI", "/v1/messages", () => messagesLoop("tm-vertex-gemini", MESSAGES_CONTENT)],
    ["/v1/chat/completions → Vertex AI", "/v1/chat/completions", () => chatLoop("tm-vertex-gemini", CHAT_CONTENT)],
  ] as const;
  for (const [label, path, body] of GEMINI_CASES) {
    test(`gemini, ${label}: the image is nested in functionResponse.parts`, async (ctx) => {
      if (!ready(ctx)) return;
      const sent = await forwarded(path, body());
      expect(sent.contents).toHaveLength(3);
      expect(sent.contents[2].role).toBe("user");
      expect(sent.contents[2].parts).toHaveLength(1);
      expect(sent.contents[2].parts[0].functionResponse).toMatchObject(GEMINI_RESULT);
    });
  }

  const ANTHROPIC_CASES = [
    ["/v1/responses", () => responsesLoop("tm-claude", RESPONSES_OUTPUT)],
    ["/v1/chat/completions", () => chatLoop("tm-claude", CHAT_CONTENT)],
  ] as const;
  for (const [path, body] of ANTHROPIC_CASES) {
    test(`anthropic, ${path}: the image rides inside the tool_result`, async (ctx) => {
      if (!ready(ctx)) return;
      const sent = await forwarded(path, body());
      expect(sent.messages.at(-1)).toEqual({
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: "call_1",
            content: [
              { type: "text", text: "screenshot:" },
              { type: "image", source: { type: "base64", media_type: "image/png", data: PNG_B64 } },
            ],
          },
        ],
      });
    });
  }

  // An upstream that cannot read the URL gets the image the gateway
  // downloaded, as it would from a user turn.
  test("a tool result's image URL is downloaded for Claude on Bedrock and for Gemini", async (ctx) => {
    if (!ready(ctx)) return;
    const output = [
      { type: "input_text", text: "screenshot:" },
      { type: "input_image", image_url: `http://localhost:${mediaPort}/shot.png` },
    ];
    const claude = await forwarded("/v1/responses", responsesLoop("tm-bedrock-claude", output));
    expect(claude.messages.at(-1).content[0].content).toEqual([
      { type: "text", text: "screenshot:" },
      { type: "image", source: { type: "base64", media_type: "image/png", data: PNG_B64 } },
    ]);
    const gemini = await forwarded("/v1/responses", responsesLoop("tm-vertex-gemini", output));
    expect(gemini.contents[2].parts[0].functionResponse.parts).toEqual([
      { inlineData: { mimeType: "image/png", data: PNG_B64 } },
    ]);
  });

  const CONVERSE_CASES = [
    ["/v1/responses", () => responsesLoop("tm-nova", RESPONSES_OUTPUT)],
    ["/v1/messages", () => messagesLoop("tm-nova", MESSAGES_CONTENT)],
  ] as const;
  for (const [path, body] of CONVERSE_CASES) {
    test(`bedrock converse, ${path}: the image rides beside the toolResult`, async (ctx) => {
      if (!ready(ctx)) return;
      const sent = await forwarded(path, body());
      expect(sent.messages.at(-1).content).toEqual([
        { toolResult: { toolUseId: "call_1", content: [{ text: "screenshot:" }] } },
        { image: { format: "png", source: { bytes: PNG_B64 } } },
      ]);
    });
  }

  test("chat completions upstream, /v1/responses: tool media follow the tool messages in one user message", async (ctx) => {
    if (!ready(ctx)) return;
    const viaResponses = await forwarded("/v1/responses", responsesLoop("tm-chat", RESPONSES_OUTPUT));
    expect(viaResponses.messages.slice(2)).toEqual([
      { role: "tool", tool_call_id: "call_1", content: "screenshot:" },
      {
        role: "user",
        content: [
          BOUNDARY,
          { type: "image_url", image_url: { url: PNG_URL } },
        ],
      },
    ]);

    // A result made of media alone keeps its tool message, which says
    // where the media went.
    const mediaOnly = await forwarded(
      "/v1/responses",
      responsesLoop("tm-chat", [
        { type: "input_image", image_url: PNG_URL },
        { type: "input_audio", input_audio: { data: WAV_B64, format: "wav" } },
      ]),
    );
    expect(mediaOnly.messages.slice(2)).toEqual([
      { role: "tool", tool_call_id: "call_1", content: PLACEHOLDER },
      {
        role: "user",
        content: [
          BOUNDARY,
          { type: "image_url", image_url: { url: PNG_URL } },
          { type: "input_audio", input_audio: { data: WAV_B64, format: "wav" } },
        ],
      },
    ]);

  });

  test("chat completions upstream, /v1/messages: a media-only tool result leaves a placeholder", async (ctx) => {
    if (!ready(ctx)) return;
    const viaMessages = await forwarded(
      "/v1/messages",
      messagesLoop("tm-chat", [MESSAGES_CONTENT[1]]),
    );
    expect(viaMessages.messages.slice(2)).toEqual([
      { role: "tool", tool_call_id: "call_1", content: PLACEHOLDER },
      {
        role: "user",
        content: [
          BOUNDARY,
          { type: "image_url", image_url: { url: PNG_URL } },
        ],
      },
    ]);
  });

  test("a PDF a tool returned reaches each upstream in its document slot", async (ctx) => {
    if (!ready(ctx)) return;
    const output = [
      { type: "input_text", text: "report:" },
      { type: "input_file", filename: "r.pdf", file_data: `data:application/pdf;base64,${PDF_B64}` },
    ];
    const gemini = await forwarded("/v1/responses", responsesLoop("tm-vertex-gemini", output));
    expect(gemini.contents[2].parts[0].functionResponse.parts).toEqual([
      { inlineData: { mimeType: "application/pdf", data: PDF_B64 } },
    ]);
    const claude = await forwarded("/v1/responses", responsesLoop("tm-claude", output));
    expect(claude.messages.at(-1).content[0].content).toEqual([
      { type: "text", text: "report:" },
      {
        type: "document",
        title: "r.pdf",
        source: { type: "base64", media_type: "application/pdf", data: PDF_B64 },
      },
    ]);
    const converse = await forwarded("/v1/responses", responsesLoop("tm-nova", output));
    const result = converse.messages.at(-1).content[0].toolResult.content;
    expect(result[0]).toEqual({ text: "report:" });
    expect(result[1].document).toMatchObject({ format: "pdf", source: { bytes: PDF_B64 } });
  });

  test("chat completions upstream, /v1/messages: a URL PDF document is downloaded into a file part, from a user turn and from a tool", async (ctx) => {
    if (!ready(ctx)) return;
    const pdfFile = (filename: string) => ({
      type: "file",
      file: { file_data: `data:application/pdf;base64,${PDF_B64}`, filename },
    });
    for (const model of ["tm-chat", "tm-bedrock-grok"]) {
      const body = messagesLoop(model, [
        { type: "text", text: "report:" },
        { type: "document", source: { type: "url", url: `http://localhost:${mediaPort}/report` } },
      ]);
      body.messages[0] = {
        role: "user",
        content: [
          { type: "text", text: "Summarise this." },
          { type: "document", title: "q3.pdf", source: { type: "url", url: `http://localhost:${mediaPort}/r.pdf` } },
        ],
      } as never;
      const sent = await forwarded("/v1/messages", body);
      expect(sent.messages[0], model).toEqual({
        role: "user",
        content: [{ type: "text", text: "Summarise this." }, pdfFile("q3.pdf")],
      });
      expect(sent.messages.slice(2), model).toEqual([
        { role: "tool", tool_call_id: "call_1", content: "report:" },
        { role: "user", content: [BOUNDARY, pdfFile("document.pdf")] },
      ]);
    }
  });

  test("bedrock chat completions: a PDF named by an image_url is downloaded into a file part", async (ctx) => {
    if (!ready(ctx)) return;
    const sent = await forwarded("/v1/chat/completions", {
      model: "tm-bedrock-gpt",
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "Summarise this." },
            { type: "image_url", image_url: { url: `http://localhost:${mediaPort}/r.pdf` } },
          ],
        },
      ],
    });
    expect(sent.messages[0].content[1]).toEqual({
      type: "file",
      file: { file_data: `data:application/pdf;base64,${PDF_B64}`, filename: "r.pdf" },
    });
  });

  test("chat completions upstream, /v1/messages: a PDF document arrives as a file part, from a user turn and from a tool", async (ctx) => {
    if (!ready(ctx)) return;
    const pdf = { type: "document", source: { type: "base64", media_type: "application/pdf", data: PDF_B64 } };
    const filePart = {
      type: "file",
      file: { file_data: `data:application/pdf;base64,${PDF_B64}`, filename: expect.any(String) },
    };
    const body = messagesLoop("tm-chat", [{ type: "text", text: "report:" }, pdf]);
    body.messages[0] = { role: "user", content: [{ type: "text", text: "Summarise this." }, pdf] } as never;
    const sent = await forwarded("/v1/messages", body);
    expect(sent.messages[0]).toEqual({
      role: "user",
      content: [{ type: "text", text: "Summarise this." }, filePart],
    });
    expect(sent.messages.slice(2)).toEqual([
      { role: "tool", tool_call_id: "call_1", content: "report:" },
      { role: "user", content: [BOUNDARY, filePart] },
    ]);
  });

  test("chat completions upstream: one media message follows a run of tool results, before the next user turn", async (ctx) => {
    if (!ready(ctx)) return;
    const sent = await forwarded("/v1/responses", {
      model: "tm-chat",
      input: [
        { role: "user", content: [{ type: "input_text", text: "Compare the two." }] },
        { type: "function_call", call_id: "call_1", name: "shot", arguments: "{}" },
        { type: "function_call", call_id: "call_2", name: "shot", arguments: "{}" },
        { type: "function_call_output", call_id: "call_1", output: [{ type: "input_image", image_url: PNG_URL }] },
        {
          type: "function_call_output",
          call_id: "call_2",
          output: [
            { type: "input_text", text: "second:" },
            { type: "input_audio", input_audio: { data: WAV_B64, format: "wav" } },
          ],
        },
        { role: "user", content: [{ type: "input_text", text: "Which is brighter?" }] },
      ],
    });
    expect(sent.messages.slice(2)).toEqual([
      { role: "tool", tool_call_id: "call_1", content: PLACEHOLDER },
      { role: "tool", tool_call_id: "call_2", content: "second:" },
      {
        role: "user",
        content: [
          BOUNDARY,
          { type: "image_url", image_url: { url: PNG_URL } },
          { type: "input_audio", input_audio: { data: WAV_B64, format: "wav" } },
        ],
      },
      { role: "user", content: "Which is brighter?" },
    ]);
  });

  test("chat completions upstream: a chat request's tool message is forwarded as sent", async (ctx) => {
    if (!ready(ctx)) return;
    const body = await forwarded("/v1/chat/completions", chatLoop("tm-chat", CHAT_CONTENT));
    expect(body.messages).toHaveLength(3);
    expect(body.messages[2]).toEqual({ role: "tool", tool_call_id: "call_1", content: CHAT_CONTENT });
  });
});
