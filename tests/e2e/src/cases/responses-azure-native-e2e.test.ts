import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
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

// E2E: `/v1/responses` through an `azure-openai` Provider Key is served by
// Azure's own v1 Responses API, `POST {endpoint}/openai/v1/responses`, with
// the request body forwarded as the caller sent it (only `model` becomes the
// deployment name) and the key's Azure credential: a resource key as the
// `api-key` header, a client-credentials secret as an Entra ID bearer
// token. Azure Chat Completions rejects function tools together with
// `reasoning_effort` and points callers at the Responses API, so a
// Codex-shaped request must not be translated to chat. Chat completions on
// the same key keep their deployment route.
//
// Azure REST reference:
// https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle

const CALLER = "sk-responses-azure-native";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const SECRET = "az-resource-key";
const DEPLOYMENT = "gpt-5.6-sol";
const ENTRA_TOKEN = "entra-token";

interface Received {
  path: string;
  headers: IncomingMessage["headers"];
  body: any;
}

// An Azure resource: Responses on `/openai/v1/responses` (reasoning
// ciphertext bound to this resource, rejected otherwise as Azure does), chat
// completions on the deployment route. Any other path is a 404.
class AzureResource {
  readonly received: Received[] = [];
  private seq = 0;
  private constructor(private readonly server: Server) {}

  static async start(): Promise<AzureResource> {
    let self: AzureResource | undefined;
    const server = createServer((req, res) => {
      void self!.handle(req).then(({ status, body, sse }) => {
        res.writeHead(status, { "content-type": sse ? "text/event-stream" : "application/json" });
        res.end(sse ?? JSON.stringify(body));
      });
    });
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    self = new AzureResource(server);
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    return self;
  }

  get baseUrl(): string {
    return `http://127.0.0.1:${(this.server.address() as AddressInfo).port}`;
  }

  close(): Promise<void> {
    return new Promise((r) => this.server.close(() => r()));
  }

  private async handle(req: IncomingMessage): Promise<{ status: number; body?: unknown; sse?: string }> {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const body = raw ? JSON.parse(raw) : {};
    const path = req.url ?? "";
    this.received.push({ path, headers: req.headers, body });

    if (path.startsWith(`/openai/deployments/${DEPLOYMENT}/chat/completions`)) {
      return {
        status: 200,
        body: {
          id: "chatcmpl-azure",
          object: "chat.completion",
          created: 0,
          model: DEPLOYMENT,
          choices: [{ index: 0, message: { role: "assistant", content: "chat answer" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 },
        },
      };
    }
    if (path !== "/openai/v1/responses") {
      return { status: 404, body: { error: { code: "404", message: "Resource not found" } } };
    }
    for (const item of body.input ?? []) {
      if (typeof item?.encrypted_content === "string" && !item.encrypted_content.startsWith("enc:azure:")) {
        return {
          status: 400,
          body: {
            error: {
              message: "The encrypted content could not be verified.",
              type: "invalid_request_error",
              code: "invalid_encrypted_content",
            },
          },
        };
      }
    }
    const n = ++this.seq;
    const reasoning = {
      type: "reasoning",
      id: `rs_${n}`,
      summary: [],
      encrypted_content: `enc:azure:${n}`,
    };
    const call = {
      type: "function_call",
      id: `fc_${n}`,
      call_id: `call_${n}`,
      name: "shell",
      arguments: '{"command":["ls"]}',
      status: "completed",
    };
    const response = {
      id: `resp_azure_${n}`,
      object: "response",
      created_at: 0,
      status: "completed",
      model: body.model,
      output: [reasoning, call],
      usage: { input_tokens: 20, output_tokens: 7, total_tokens: 27 },
    };
    if (!body.stream) return { status: 200, body: response };
    const frame = (event: Record<string, unknown>) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;
    return {
      status: 200,
      sse:
        frame({ type: "response.created", response: { ...response, status: "in_progress", output: [] } }) +
        frame({ type: "response.output_item.done", output_index: 0, item: reasoning }) +
        frame({ type: "response.output_item.done", output_index: 1, item: call }) +
        frame({ type: "response.completed", response }),
    };
  }
}

const SHELL_TOOL = {
  type: "function",
  name: "shell",
  description: "Runs a shell command.",
  strict: false,
  parameters: { type: "object", properties: { command: { type: "array", items: { type: "string" } } } },
};
const USER_TURN = { type: "message", role: "user", content: [{ type: "input_text", text: "list the files" }] };

function codexRequest(model: string, extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    model,
    instructions: "You are a coding agent.",
    input: [USER_TURN],
    tools: [SHELL_TOOL],
    tool_choice: "auto",
    parallel_tool_calls: false,
    reasoning: { effort: "high", summary: "auto" },
    store: false,
    stream: false,
    include: ["reasoning.encrypted_content"],
    prompt_cache_key: "session-1",
    ...extra,
  };
}

// The model each key is reached through: no `api_version`, a dated one (which
// still leaves Responses on the v1 API), and an Entra ID secret.
const KEYS = {
  "az-unset": { apiVersion: undefined, entra: false },
  "az-dated": { apiVersion: "2025-04-01-preview", entra: false },
  "az-entra": { apiVersion: undefined, entra: true },
} as const;
type ModelName = keyof typeof KEYS;

describe("/v1/responses on an azure-openai key uses Azure's v1 Responses API", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let entra: OpenAiUpstream | undefined;
  const resources = new Map<ModelName, AzureResource>();

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    entra = await startOpenAiUpstream({
      nonStreamBody: { access_token: ENTRA_TOKEN, expires_in: 3600, token_type: "Bearer" },
    });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [model, spec] of Object.entries(KEYS) as [ModelName, (typeof KEYS)[ModelName]][]) {
      const resource = await AzureResource.start();
      resources.set(model, resource);
      const pk = await seed.createProviderKey({
        display_name: `${model}-pk`,
        provider: "azure",
        adapter: "azure-openai",
        api_base: resource.baseUrl,
        api_key: spec.entra
          ? JSON.stringify({
              tenant_id: "e2e-tenant",
              client_id: "e2e-client-id",
              client_secret: "e2e-client-secret",
              authority_host: entra.baseUrl,
            })
          : SECRET,
        ...(spec.apiVersion ? { api_version: spec.apiVersion } : {}),
      });
      await seed.createModel({
        display_name: model,
        provider: "azure",
        model_name: DEPLOYMENT,
        provider_key_id: pk.id,
      });
    }
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: ["*"] });
    const probe = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  }, 60_000);

  afterAll(async () => {
    await app?.exit();
    await entra?.close();
    for (const r of resources.values()) await r.close();
  });

  async function post(path: string, body: unknown): Promise<Response> {
    return fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  async function sentFor(model: ModelName, call: () => Promise<Response>): Promise<{ res: Response; text: string; sent: Received }> {
    const resource = resources.get(model)!;
    const before = resource.received.length;
    const res = await call();
    const text = await res.text();
    const sent = resource.received.slice(before);
    expect(sent, text).toHaveLength(1);
    return { res, text, sent: sent[0]! };
  }

  function expectAzureResponsesCall(sent: Received, request: Record<string, unknown>, model: ModelName) {
    expect(sent.path).toBe("/openai/v1/responses");
    if (KEYS[model].entra) {
      expect(sent.headers.authorization).toBe(`Bearer ${ENTRA_TOKEN}`);
      expect(sent.headers["api-key"]).toBeUndefined();
    } else {
      expect(sent.headers["api-key"]).toBe(SECRET);
      expect(sent.headers.authorization).toBeUndefined();
    }
    expect(sent.body).toEqual({ ...request, model: DEPLOYMENT });
  }

  function decodeTag(value: string): string | undefined {
    if (!value.startsWith("aisix_enc_v1:")) return undefined;
    const rest = value.slice("aisix_enc_v1:".length);
    return rest.slice(rest.indexOf(";") + 1);
  }

  test.for(Object.keys(KEYS) as ModelName[])("a Codex-shaped request reaches Azure verbatim (%s)", async (model, ctx) => {
    if (!etcdReachable || !app) return void ctx.skip();
    const request = codexRequest(model);
    const { res, text, sent } = await sentFor(model, () => post("/v1/responses", request));
    expect(res.status, text).toBe(200);
    expectAzureResponsesCall(sent, request, model);

    const body = JSON.parse(text);
    expect(body.object).toBe("response");
    expect(body.output.map((i: { type: string }) => i.type)).toEqual(["reasoning", "function_call"]);
    // The reasoning ciphertext comes back tagged with where it was produced.
    expect(decodeTag(body.output[0].encrypted_content)).toMatch(/^enc:azure:\d+$/);
    expect(body.usage).toMatchObject({ input_tokens: 20, output_tokens: 7 });
  });

  test("streaming: a Codex-shaped request reaches Azure verbatim and relays its events", async (ctx) => {
    if (!etcdReachable || !app) return void ctx.skip();
    const request = codexRequest("az-unset", { stream: true });
    const { res, text, sent } = await sentFor("az-unset", () => post("/v1/responses", request));
    expect(res.status, text).toBe(200);
    expect(res.headers.get("content-type")).toContain("text/event-stream");
    expectAzureResponsesCall(sent, request, "az-unset");
    expect(text).toContain("event: response.completed");
    const done = text
      .split("\n")
      .filter((l) => l.startsWith("data: "))
      .map((l) => JSON.parse(l.slice(6)))
      .find((e) => e.type === "response.output_item.done" && e.item.type === "reasoning");
    expect(decodeTag(done.item.encrypted_content)).toMatch(/^enc:azure:\d+$/);
  });

  test("a follow-up turn replays the tagged reasoning to Azure untagged", async (ctx) => {
    if (!etcdReachable || !app) return void ctx.skip();
    const first = await post("/v1/responses", codexRequest("az-unset"));
    expect(first.status).toBe(200);
    const output = (await first.json()).output as Array<Record<string, any>>;
    const original = decodeTag(output[0]!.encrypted_content);
    const followUp = codexRequest("az-unset", {
      input: [
        USER_TURN,
        ...output,
        { type: "function_call_output", call_id: output[1]!.call_id, output: "README.md" },
      ],
    });
    const { res, text, sent } = await sentFor("az-unset", () => post("/v1/responses", followUp));
    expect(res.status, text).toBe(200);
    expect(sent.path).toBe("/openai/v1/responses");
    expect(sent.body.input[1].encrypted_content).toBe(original);
    expect(JSON.stringify(sent.body)).not.toContain("aisix_enc_v1");
  });

  test("Codex lite mode's additional_tools stay on the native path", async (ctx) => {
    if (!etcdReachable || !app) return void ctx.skip();
    const additionalTools = {
      type: "additional_tools",
      role: "developer",
      tools: [{ type: "namespace", name: "functions", description: "Agent tools.", tools: [SHELL_TOOL] }],
    };
    const request = codexRequest("az-unset", { input: [additionalTools, USER_TURN] });
    delete request.tools;
    const { res, text, sent } = await sentFor("az-unset", () => post("/v1/responses", request));
    expect(res.status, text).toBe(200);
    expectAzureResponsesCall(sent, request, "az-unset");
  });

  test("chat completions on the same key keep the deployment route", async (ctx) => {
    if (!etcdReachable || !app) return void ctx.skip();
    const { res, text, sent } = await sentFor("az-unset", () =>
      post("/v1/chat/completions", { model: "az-unset", messages: [{ role: "user", content: "hi" }] }),
    );
    expect(res.status, text).toBe(200);
    expect(sent.path).toBe(`/openai/deployments/${DEPLOYMENT}/chat/completions?api-version=2024-10-21`);
    expect(sent.headers["api-key"]).toBe(SECRET);
    expect(JSON.parse(text).choices[0].message.content).toBe("chat answer");
  });
});
