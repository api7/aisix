import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type OpenAiUpstreamOptions,
  type SpawnedApp,
} from "../harness/index.js";

// OpenAI's hosted image tool draws with another model than the one that
// answers, and reports what it spent under `tool_usage`, outside the answer's
// `usage`. That spend is a usage row of its own beside the request's, on the
// same provider key and naming the image model.

const CALLER = "sk-image-tool-usage";
const LOGSTORE = "image-tool-usage";
const IMAGE_MODEL = "gpt-image-2.6-sunburst";
const IMAGE_TOOL = { type: "image_generation", model: IMAGE_MODEL };

const answer = (image_gen: object, tools: object[] = [IMAGE_TOOL]) => ({
  id: "resp_image_tool",
  object: "response",
  status: "completed",
  model: "gpt-6-luna",
  output: [{ id: "ig_1", type: "image_generation_call", status: "completed", result: "AAAA" }],
  tools,
  tool_usage: { image_gen, web_search: { num_requests: 0 } },
  usage: { input_tokens: 1645, output_tokens: 54, total_tokens: 1699 },
});
const SPENT = {
  input_tokens: 41,
  input_tokens_details: { image_tokens: 7, text_tokens: 34 },
  output_tokens: 824,
  output_tokens_details: { image_tokens: 824, text_tokens: 0 },
  total_tokens: 865,
};
const TEXT = { type: "message", role: "assistant", content: [{ type: "output_text", text: "a red dot" }] };
const UNUSED = { input_tokens: 0, output_tokens: 0, total_tokens: 0 };

const events = (response: ReturnType<typeof answer>) => [
  JSON.stringify({
    type: "response.created",
    response: { ...response, status: "in_progress", output: [], tool_usage: { image_gen: UNUSED }, usage: null },
  }),
  JSON.stringify({ type: "response.completed", response }),
];

// The buffered answer leaves its tools out, so the request names the model.
const UPSTREAMS: Record<string, OpenAiUpstreamOptions> = {
  "tool-buffered": { nonStreamBody: answer(SPENT, []) },
  "tool-streamed": { streamEvents: events(answer(SPENT)) },
  "tool-unused": { nonStreamBody: answer(UNUSED) },
  // Answers a chat request over the Responses API; the last event is large
  // enough to be read in part.
  "tool-chat-buffered": { nonStreamBody: answer(SPENT, []) },
  // The key adds the tool, so only the body sent upstream names the model.
  "tool-default": { nonStreamBody: answer(SPENT, []) },
  // The caller's own credential pays.
  "tool-chat-forwarded-streamed": { streamEvents: events(answer(SPENT)) },
  "tool-chat-plain": { nonStreamBody: { ...answer(UNUSED, []), output: [TEXT] } },
  "tool-chat-streamed": {
    streamEvents: events({ ...answer(SPENT), instructions: "x".repeat(20_000) } as ReturnType<typeof answer>),
  },
};

describe("the hosted image tool of a Responses answer", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  const upstreams: OpenAiUpstream[] = [];
  const keys: Record<string, string> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: { SLS_CRED_IMAGETOOL_AK_ID: "mock-akid", SLS_CRED_IMAGETOOL_AK_SECRET: "mock-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "image-tool-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "image-tool-e2e",
      logstore: LOGSTORE,
      credential_ref: "imagetool",
    });
    for (const [name, opts] of Object.entries(UPSTREAMS)) {
      const upstream = await startOpenAiUpstream(opts);
      upstreams.push(upstream);
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        api_key: "sk-mock",
        api_base: `${upstream.baseUrl}/v1`,
        ...(name.startsWith("tool-chat")
          ? { apis: { chat_completions: { enabled: false }, responses: {} } }
          : {}),
        ...(name === "tool-chat-buffered" || name === "tool-default"
          ? { request: { default_body_fields: { tools: [IMAGE_TOOL] } } }
          : name === "tool-chat-forwarded-streamed"
            ? { request: { forward_client_headers: ["authorization"] } }
            : {}),
      });
      keys[name] = pk.id;
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-6-luna",
        provider_key_id: pk.id,
      });
      await seed.createPassthroughRoute({
        name,
        path_prefix: `/${name}`,
        target_url: upstream.baseUrl,
        provider_key_id: pk.id,
      });
    }
    // One member draws; the judge, on another key, does not.
    await seed.createModel({
      display_name: "tool-ensemble",
      ensemble: {
        panel: [{ model: "tool-chat-buffered" }, { model: "tool-chat-plain" }],
        judge: { model: "tool-chat-plain" },
        min_responses: 2,
      },
    });
    // Seeded last: the key authenticating implies the whole set is live.
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: ["*"],
      allowed_routes: ["*"],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      await res.arrayBuffer();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
    await sls?.close();
  });

  async function rows(path: string, name: string) {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({
        model: name,
        ...(path.endsWith("/chat/completions")
          ? { messages: [{ role: "user", content: "Draw a red dot." }] }
          : { input: "Draw a red dot." }),
        stream: name.endsWith("streamed"),
        // An ensemble takes no tools of its caller's; its member's key adds one.
        ...(name === "tool-ensemble" || name === "tool-default" ? {} : { tools: [IMAGE_TOOL] }),
      }),
    });
    const text = await res.text();
    expect(res.status, text).toBe(200);
    const requestId = res.headers.get("x-aisix-request-id") ?? "";
    const own = await waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId && l.get("is_final_attempt") === "true",
      name,
    );
    // Rows are exported in order: a later request's row follows every one of
    // this request's.
    const later = await fetch(`${app!.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({ model: "tool-none", input: "hi" }),
    });
    await later.arrayBuffer();
    const laterId = later.headers.get("x-aisix-request-id");
    await waitForSlsLog(sls!, LOGSTORE, (l) => l.get("request_id") === laterId, "the later request");
    const children = slsLogsFor(sls!, LOGSTORE).filter(
      (l) => l.get("request_id") === requestId && l.get("is_final_attempt") !== "true",
    );
    return { own, children };
  }

  test.concurrent.for([
    ["/v1/responses", "tool-buffered"],
    ["/v1/responses", "tool-streamed"],
    ["/tool-buffered/v1/responses", "tool-buffered"],
    ["/tool-streamed/v1/responses", "tool-streamed"],
    ["/v1/chat/completions", "tool-chat-buffered"],
    ["/v1/chat/completions", "tool-chat-streamed"],
  ])("is recorded beside the request on %s: %s", async ([path, name], ctx) => {
    if (!app || !sls) return ctx.skip();
    const { own, children } = await rows(path, name);
    expect(own.get("prompt_tokens")).toBe("1645");
    expect(own.get("completion_tokens")).toBe("54");
    expect(own.has("internal_call_purpose")).toBe(false);
    expect(children).toHaveLength(1);
    const [child] = children;
    expect(child.get("internal_call_purpose")).toBe("image_generation_tool");
    expect(child.get("requested_model")).toBe(IMAGE_MODEL);
    expect(child.get("model_id") ?? "").toBe("");
    expect(child.get("provider_key_id")).toBe(keys[name]);
    expect(child.get("api_key_id")).toBe(own.get("api_key_id"));
    expect(child.get("status_code")).toBe("200");
    expect(child.get("prompt_tokens")).toBe("41");
    expect(child.get("completion_tokens")).toBe("824");
    expect(child.get("total_tokens")).toBe("865");
    expect(child.get("prompt_image_tokens")).toBe("7");
    expect(child.get("completion_image_tokens")).toBe("824");
  });

  test.concurrent("is recorded for the ensemble member that used it, on its key", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const { children } = await rows("/v1/chat/completions", "tool-ensemble");
    const drawn = children.filter((l) => l.get("internal_call_purpose") === "image_generation_tool");
    expect(drawn).toHaveLength(1);
    expect(drawn[0].get("provider_key_id")).toBe(keys["tool-chat-buffered"]);
    expect(drawn[0].get("completion_tokens")).toBe("824");
  });

  test.concurrent("names the model of a tool the provider key adds", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const { children } = await rows("/v1/responses", "tool-default");
    expect(children.map((l) => l.get("requested_model"))).toEqual([IMAGE_MODEL]);
  });

  test.concurrent("names no provider key when the caller's own credential went upstream", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const { own, children } = await rows("/v1/chat/completions", "tool-chat-forwarded-streamed");
    expect(children).toHaveLength(1);
    expect([own, ...children].map((l) => l.get("provider_key_id") ?? "")).toEqual(["", ""]);
  });

  test.concurrent("leaves no row when the tool was not used", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const { children } = await rows("/v1/responses", "tool-unused");
    expect(children).toEqual([]);
  });
});
