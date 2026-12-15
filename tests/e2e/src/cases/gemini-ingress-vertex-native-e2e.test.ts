import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, SeedClient, spawnApp, startMockSls, startOpenAiUpstream,
  taggedThoughtSignature, waitConfigPropagation, waitForSlsLog,
  type MockSls, type OpenAiUpstream, type SpawnedApp,
} from "../harness/index.js";

// E2E: the Gemini generateContent ingress reaches a Gemini model on Vertex AI
// natively. The caller's Gemini body goes to the model's Vertex
// `:generateContent` / `:streamGenerateContent` route with the provider key's
// project, location and bearer token, and Vertex's Gemini answer comes back
// as Vertex sent it — parts, thought signatures, unknown fields, usage and
// error details included. A Claude model on the same key stays refused.

const CALLER = "vertex-native-gemini-caller";
const LOGSTORE = "vertex-gemini-usage";
const ACCESS_TOKEN = "ya29.vertex-native";
const PROJECT = "proj-e2e";
const LOCATION = "us-central1";
const UPSTREAM_MODEL = "gemini-2.5-pro";
const CLIENT_HEADERS = {
  "x-aisix-api-key": CALLER,
  "x-goog-api-key": "client-google-key",
  "user-agent": "antigravity-test/1",
  "x-goog-api-client": "gl-test/1",
};
const ASK = {
  contents: [{ role: "user", parts: [{ text: "Check the weather." }] }],
  tools: [{ functionDeclarations: [{ name: "weather", parameters: {
    type: "OBJECT", properties: { city: { type: "STRING" } },
  } }] }],
  generationConfig: { temperature: 0, thinkingConfig: { includeThoughts: true } },
  futureRequestField: { enabled: true },
};
const SIGNATURE = "c2lnbmF0dXJl";
const CALL_CONTENT = {
  role: "model", parts: [
    { thought: true, text: "Plan", thoughtSignature: "YQo=" },
    { functionCall: { name: "weather", args: { city: "Singapore" } }, thoughtSignature: SIGNATURE },
    { futurePart: ["opaque"] },
  ],
};
const USAGE = {
  promptTokenCount: 12, candidatesTokenCount: 3, thoughtsTokenCount: 2,
  totalTokenCount: 17, trafficType: "ON_DEMAND",
};
const ANSWER = {
  candidates: [{ index: 0, content: CALL_CONTENT, finishReason: "STOP", futureCandidateField: 7 }],
  usageMetadata: USAGE, modelVersion: UPSTREAM_MODEL, responseId: "vertex-response",
  createTime: "2026-12-15T00:00:00Z",
};
const FINAL = {
  candidates: [{ content: { role: "model", parts: [{ text: "31 °C." }] }, finishReason: "STOP" }],
  usageMetadata: USAGE, modelVersion: UPSTREAM_MODEL,
};
const STREAM = [
  { candidates: [{ content: { role: "model", parts: [{ thought: true, text: "Plan", thoughtSignature: "YQo=" }] } }] },
  { candidates: [{ content: { role: "model", parts: [
    { functionCall: { name: "weather", args: { city: "Singapore" } }, thoughtSignature: SIGNATURE },
  ] }, finishReason: "STOP" }], usageMetadata: USAGE, modelVersion: UPSTREAM_MODEL },
];
const VERTEX_ERROR = {
  error: {
    code: 400, status: "INVALID_ARGUMENT", message: "Invalid function declaration.",
    details: [{ "@type": "type.googleapis.com/google.rpc.BadRequest", fieldViolations: [
      { field: "tools[0]", description: "Invalid parameter type" },
    ] }],
  },
};

function route(model: string, method: string): string {
  return `/v1/projects/${PROJECT}/locations/${LOCATION}/publishers/google/models/${model}:${method}`;
}

describe("Gemini ingress: Gemini on Vertex AI", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  const upstreams: Record<string, OpenAiUpstream> = {};
  const keyIds: Record<string, string> = {};
  let releaseFirstEvent: () => void = () => {};

  /** `value` with every `thoughtSignature` as the gateway tags it for `alias`'s provider key. */
  function tagged<T>(value: T, alias: string): T {
    return JSON.parse(JSON.stringify(value), (name, v) =>
      name === "thoughtSignature" && typeof v === "string" ? taggedThoughtSignature(v, keyIds[alias]) : v);
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: { SLS_CRED_VERTEX_AK_ID: "mock-akid", SLS_CRED_VERTEX_AK_SECRET: "mock-secret" },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "vertex-gemini-usage", enabled: true, kind: "aliyun_sls", endpoint: sls.url,
      project: "vertex-e2e", logstore: LOGSTORE, credential_ref: "vertex", content_mode: "metadata_only",
    });
    upstreams.tools = await startOpenAiUpstream({
      scriptedResponses: [{ nonStreamBody: ANSWER }, { nonStreamBody: FINAL }],
    });
    upstreams.stream = await startOpenAiUpstream({
      streamEvents: STREAM.map((f) => JSON.stringify(f)),
      afterFirstEvent: new Promise<void>((resolve) => { releaseFirstEvent = resolve; }),
    });
    upstreams.error = await startOpenAiUpstream({ status: 400, errorBody: VERTEX_ERROR });
    upstreams.claude = await startOpenAiUpstream({});
    upstreams.enterprise = await startOpenAiUpstream({ nonStreamBody: FINAL });
    for (const [alias, up] of Object.entries(upstreams)) {
      const pk = await seed.createProviderKey({
        display_name: "vertex-native-" + alias, provider: "google-vertex", adapter: "vertex",
        api_key: JSON.stringify({ access_token: ACCESS_TOKEN, project: PROJECT, region: LOCATION }),
        api_base: up.baseUrl,
      });
      keyIds[alias] = pk.id;
      await seed.createModel({
        display_name: "vertex-" + alias, provider: "google-vertex", provider_key_id: pk.id,
        model_name: alias === "claude" ? "claude-sonnet-4-5@20250929" : UPSTREAM_MODEL,
      });
    }
    await seed.createModel({
      display_name: "vertex-group", routing: {
        strategy: "failover",
        targets: [{ model: "vertex-claude" }, { model: "vertex-enterprise" }],
      },
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: [...Object.keys(upstreams).map((a) => "vertex-" + a), "vertex-group"],
    });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    releaseFirstEvent();
    await app?.exit();
    await Promise.all(Object.values(upstreams).map((u) => u.close()));
    await sls?.close();
  });

  function call(path: string, body: unknown) {
    return fetch(app!.proxyUrl + path, {
      method: "POST", headers: { "content-type": "application/json", ...CLIENT_HEADERS },
      body: JSON.stringify(body),
    });
  }

  test("a tool turn round-trips its thought signature through Vertex's generateContent", async (ctx) => {
    if (!app || !sls) return ctx.skip();
    const first = await call("/v1beta/models/vertex-tools:generateContent", ASK);
    expect(first.status).toBe(200);
    const answer = await first.json();
    expect(answer).toEqual(tagged(ANSWER, "tools"));

    const [sent] = upstreams.tools.receivedRequests;
    expect(sent.path).toBe(route(UPSTREAM_MODEL, "generateContent"));
    expect(sent.headers.authorization).toBe(`Bearer ${ACCESS_TOKEN}`);
    expect(sent.headers["x-goog-api-key"]).toBeUndefined();
    expect(sent.headers["x-aisix-api-key"]).toBeUndefined();
    expect(sent.headers["user-agent"]).toBe(CLIENT_HEADERS["user-agent"]);
    expect(sent.headers["x-goog-api-client"]).toBe(CLIENT_HEADERS["x-goog-api-client"]);
    expect(JSON.parse(sent.body)).toEqual(ASK);

    // The client replays the model turn exactly as the gateway returned it.
    const followUp = {
      ...ASK,
      contents: [
        ...ASK.contents, answer.candidates[0].content,
        { role: "user", parts: [{ functionResponse: { name: "weather", response: { temperature: 31 } } }] },
      ],
    };
    const second = await call("/v1beta/models/vertex-tools:generateContent", followUp);
    expect(second.status).toBe(200);
    expect(await second.json()).toEqual(FINAL);
    const replayed = JSON.parse(upstreams.tools.receivedRequests[1].body);
    expect(replayed.contents[1]).toEqual(CALL_CONTENT);

    const requestId = second.headers.get("x-aisix-request-id");
    const row = await waitForSlsLog(sls, LOGSTORE, (l) => l.get("request_id") === requestId, "vertex unary");
    expect(row.get("status_code")).toBe("200");
    expect(row.get("inbound_protocol")).toBe("gemini");
    expect(row.get("provider_key_id")).toBe(keyIds.tools);
    expect(row.get("prompt_tokens")).toBe("12");
    expect(row.get("completion_tokens")).toBe("3");
  });

  test("streamGenerateContent relays Vertex's SSE frames with their signatures", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("/v1beta/models/vertex-stream:streamGenerateContent?alt=sse", ASK);
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toMatch(/text\/event-stream/);
    const reader = res.body!.pipeThrough(new TextDecoderStream()).getReader();
    let wire = "";
    try {
      // Vertex holds its second frame until the first one reached the client.
      while (!/^data:[^\n]*\r?\n\r?\n/m.test(wire)) {
        const { done, value } = await reader.read();
        expect(done).toBe(false);
        wire += value;
      }
      expect(JSON.parse(wire.match(/^data:([^\n]*)/m)![1])).toEqual(tagged(STREAM[0], "stream"));
    } finally {
      releaseFirstEvent();
    }
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      wire += value;
    }
    const frames = wire.split(/\r?\n/).filter((l) => l.startsWith("data:"))
      .map((l) => JSON.parse(l.slice(5)));
    expect(frames).toEqual(tagged(STREAM, "stream"));
    const [sent] = upstreams.stream.receivedRequests;
    expect(sent.path).toBe(route(UPSTREAM_MODEL, "streamGenerateContent?alt=sse"));
    expect(sent.headers.authorization).toBe(`Bearer ${ACCESS_TOKEN}`);
    expect(JSON.parse(sent.body)).toEqual(ASK);
  });

  test.for(["generateContent", "streamGenerateContent?alt=sse"])(
    "%s returns Vertex's error with its details", async (method, ctx) => {
      if (!app) return ctx.skip();
      const res = await call(`/v1beta/models/vertex-error:${method}`, ASK);
      expect(res.status).toBe(400);
      expect(await res.json()).toEqual(VERTEX_ERROR);
    },
  );

  test("the enterprise-gateway path reaches Vertex too", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call(
      "/v1beta1/projects/client-project/locations/global/publishers/google/models/vertex-enterprise:generateContent",
      ASK,
    );
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual(FINAL);
    const sent = upstreams.enterprise.receivedRequests.at(-1)!;
    expect(sent.path).toBe(route(UPSTREAM_MODEL, "generateContent"));
  });

  test("a routing group selects its Vertex Gemini target and skips Claude on Vertex", async (ctx) => {
    if (!app) return ctx.skip();
    const before = upstreams.enterprise.receivedRequests.length;
    const res = await call("/v1beta/models/vertex-group:generateContent", ASK);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual(FINAL);
    expect(upstreams.enterprise.receivedRequests).toHaveLength(before + 1);
    expect(upstreams.claude.receivedRequests).toHaveLength(0);
  });

  test("Claude on Vertex stays refused on the Gemini ingress", async (ctx) => {
    if (!app) return ctx.skip();
    const res = await call("/v1beta/models/vertex-claude:generateContent", ASK);
    expect(res.status).toBe(400);
    expect(await res.json()).toMatchObject({ error: { code: 400, status: "INVALID_ARGUMENT" } });
    expect(upstreams.claude.receivedRequests).toHaveLength(0);
  });
});
