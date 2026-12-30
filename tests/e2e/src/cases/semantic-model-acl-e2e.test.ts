import { createHash, randomUUID } from "node:crypto";
import { createServer } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";
import { pickFreePort } from "../harness/ports.js";

const JEV = "acl-jev";
const GEMINI = "acl-gemini";
const EMBEDDING = "acl-embedding";
const GROUP_ROUTER = "acl-group-router";
const AVAILABILITY_ROUTER = "acl-availability";
const CACHE_ROUTER = "acl-cache-router";
const PREMIUM = "acl-premium";
const CODE = "acl-code-current";
const DEFAULT = "acl-default";
const FAILURE = "acl-failure";
const COOLED = "acl-cooled";
const FENCED = "acl-fenced";
const CODE_EXAMPLE = "example programming request";
const PREMIUM_EXAMPLE = "example specialist request";
const PROMPT = "review this program";

const ALL_KEY = "sk-acl-all";
const CODE_KEY = "sk-acl-code";
const EMPTY_KEY = "sk-acl-default-only";
const QUOTA_KEY = "sk-acl-default-only-limited";
const GEMINI_KEY = "sk-acl-code-glob";
const GROUP_KEY = "sk-acl-group-entry";

const hash = (key: string) => createHash("sha256").update(key).digest("hex");
const user = (content: string) => [{ role: "user", content }];

const QUOTA_REQUESTS = [
  ["/v1/messages", { model: JEV, messages: user(PROMPT), max_tokens: 64 }, "permission_error"],
  ["/v1/messages/count_tokens", { model: JEV, messages: user(PROMPT) }, "permission_error"],
  ["/v1/responses", { model: JEV, input: PROMPT }, "permission_denied"],
] as const;

function vector(text: string): number[] {
  if (text === CODE_EXAMPLE) return [0.8, 0.6];
  if (text === PREMIUM_EXAMPLE || text === PROMPT) return [1, 0];
  return [0, 1];
}

interface DecisionCall {
  path: string;
  prompt: string;
  type?: string;
  criteria: Record<string, string>;
}

/** A local upstream for the three decision mechanisms and downstream chat. */
async function startUpstream() {
  const decisions: DecisionCall[] = [];
  const batches: string[][] = [];
  const chatModels: string[] = [];
  const heldDecisions = new Map<string, Promise<void>>();
  const server = createServer(async (req, res) => {
    req.setEncoding("utf8");
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const body = JSON.parse(raw) as {
      model: string;
      input?: string | string[];
      state?: string;
      questions?: { route: { type: string; criteria: Record<string, string> } };
    };
    const reply = (status: number, json: unknown) => {
      res.writeHead(status, { "content-type": "application/json" });
      res.end(JSON.stringify(json));
    };
    switch (req.url) {
      case "/v1/systemone":
      case "/v1beta/decisions": {
        const prompt = body.state ?? String(body.input);
        const criteria = body.questions?.route.criteria ?? {};
        decisions.push({ path: req.url, prompt, type: body.questions?.route.type, criteria });
        await heldDecisions.get(prompt);
        if (prompt === "decision service unavailable") {
          reply(503, { error: { message: "temporarily unavailable" } });
          return;
        }
        if (req.url === "/v1beta/decisions" && Object.keys(criteria).length < 2) {
          reply(400, { error: { message: "a choice requires two options" } });
          return;
        }
        const preferred = prompt === "what is the weather" ? "no_match"
          : prompt === "network question" ? "network" : undefined;
        const choice = preferred && preferred in criteria
          ? preferred : Object.keys(criteria).find((key) => key !== "no_match");
        reply(200, {
          answers: { route: { type: "choice", choice, confidence: prompt === "uncertain" ? 0.4 : 0.95 } },
        });
        return;
      }
      case "/v1/embeddings": {
        const inputs = Array.isArray(body.input) ? body.input : [String(body.input)];
        batches.push(inputs);
        reply(200, {
          object: "list",
          model: body.model,
          data: inputs.map((text, index) => ({ object: "embedding", index, embedding: vector(text) })),
          usage: { prompt_tokens: inputs.length, total_tokens: inputs.length },
        });
        return;
      }
      case "/v1/chat/completions":
        chatModels.push(body.model);
        if (body.model === COOLED) {
          reply(500, { error: { message: "target unavailable", type: "server_error" } });
          return;
        }
        reply(200, {
          id: "chatcmpl-acl",
          object: "chat.completion",
          created: 0,
          model: body.model,
          choices: [{ index: 0, message: { role: "assistant", content: body.model }, finish_reason: "stop" }],
          usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 },
        });
        return;
      default:
        reply(404, { error: { message: "unknown test endpoint" } });
    }
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    decisions,
    batches,
    chatModels,
    holdDecision(prompt: string) {
      let release!: () => void;
      heldDecisions.set(prompt, new Promise<void>((resolve) => { release = resolve; }));
      return release;
    },
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

describe("semantic router model ACL", () => {
  let app: SpawnedApp;
  let seed: SeedClient;
  let upstream: Awaited<ReturnType<typeof startUpstream>>;
  const ids: Record<string, string> = {};

  beforeAll(async () => {
    expect(await new EtcdClient().ping(), "this e2e requires etcd").toBe(true);
    app = await spawnApp({ exposeDebugHeaders: true });
    seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
    upstream = await startUpstream();
    const openai = await seed.createProviderKey({
      display_name: "acl-openai-key",
      api_key: "mock-openai",
      api_base: `${upstream.baseUrl}/v1`,
    });
    for (const [name, config] of [
      [PREMIUM, {}], [CODE, {}], [DEFAULT, {}], [FAILURE, {}],
      [COOLED, { cooldown: { enabled: true, default_seconds: 120 } }],
      [FENCED, { allowed_cidrs: ["10.0.0.0/8"] }],
    ] as const) {
      ids[name] = (await seed.createModel({
        display_name: name, provider: "openai", model_name: name, provider_key_id: openai.id, ...config,
      })).id;
    }
    const embedder = await seed.createModel({
      display_name: "acl-embedder", provider: "openai", model_name: "text-embedding-3-small",
      provider_key_id: openai.id, embedding: { dimensions: 2, normalize: true },
    });
    const typesafe = await seed.createProviderKey({
      display_name: "acl-typesafe-key",
      provider: "typesafe", adapter: undefined, api_key: "mock-typesafe",
      api_base: upstream.baseUrl,
    });
    const google = await seed.createProviderKey({
      display_name: "acl-google-key",
      provider: "google", api_key: "mock-google",
      apis: { gemini: { base: `${upstream.baseUrl}/v1beta/` } },
    });
    const decision = await seed.createModel({
      display_name: "acl-gemini-decision", provider: "google", model_name: "gemini-decision-1",
      provider_key_id: google.id,
    });
    const codeRoute = { name: "code", target: "acl-code-former", target_id: ids[CODE] };
    const premiumRoute = { name: "premium", target_id: ids[PREMIUM] };
    const classifierRoutes = [
      { ...premiumRoute, description: "specialist requests" },
      { ...codeRoute, description: "programming requests" },
    ];
    for (const [name, semantic] of [
      [JEV, {
        classifier: {
          type: "jev", provider_key_id: typesafe.id, min_confidence: 0.7, timeout_ms: 45_000,
          on_failure: { target_id: ids[FAILURE] },
        },
        routes: classifierRoutes,
        session_affinity: { enabled: true },
      }],
      [GEMINI, {
        classifier: { type: "gemini_decision", model_id: decision.id, min_confidence: 0.7, on_failure: "fail" },
        routes: classifierRoutes,
      }],
      [EMBEDDING, {
        embedding_model_id: embedder.id, match: { threshold: 0.75 },
        routes: [
          { ...premiumRoute, examples: [PREMIUM_EXAMPLE] },
          { ...codeRoute, examples: [CODE_EXAMPLE] },
        ],
      }],
      [AVAILABILITY_ROUTER, {
        classifier: { type: "jev", provider_key_id: typesafe.id },
        routes: [
          { name: "general", target_id: ids[COOLED], description: "general questions" },
          { name: "network", target_id: ids[FENCED], description: "network questions" },
        ],
      }],
    ] as const) {
      ids[name] = (await seed.createModel({
        display_name: name, semantic: { ...semantic, default_id: ids[DEFAULT] },
      })).id;
    }
    await seed.createModel({
      display_name: "acl-group", routing: { strategy: "failover", targets: [{ model: PREMIUM }] },
    });
    await seed.createModel({
      display_name: GROUP_ROUTER,
      semantic: {
        classifier: { type: "jev", provider_key_id: typesafe.id },
        routes: [{ name: "group", target: "acl-group", description: "group requests" }],
        default: "acl-group",
      },
    });
    const nativeKey = await seed.createProviderKey({
      display_name: "acl-native-only-key",
      provider: "byo", adapter: undefined, api_key: "mock-native",
      api_base: `${upstream.baseUrl}/v1beta`,
      apis: { gemini: {} },
    });
    const nativeDefault = await seed.createModel({
      display_name: "acl-native-default", provider: "openai", model_name: "native-default",
      provider_key_id: nativeKey.id,
    });
    ids[CACHE_ROUTER] = (await seed.createModel({
      display_name: CACHE_ROUTER,
      semantic: {
        classifier: { type: "jev", provider_key_id: typesafe.id },
        routes: [classifierRoutes[1]],
        default_id: nativeDefault.id,
      },
    })).id;
    await seed.createCachePolicy({ name: "acl-chat-cache", enabled: true, applies_to: `model:${CACHE_ROUTER}` });

    await seed.createApiKey({ key_hash: hash(ALL_KEY), allow_all_models: true, allowed_model_ids: [] });
    await seed.createApiKey({
      key_hash: hash(CODE_KEY),
      allowed_model_ids: [
        ids[JEV], ids[EMBEDDING], ids[CODE], ids[AVAILABILITY_ROUTER], ids[COOLED], ids[FENCED], ids[CACHE_ROUTER],
      ],
      allowed_models: ["*"],
    });
    await seed.createApiKey({
      key_hash: hash(EMPTY_KEY), allowed_model_ids: [ids[JEV], ids[EMBEDDING], ids[DEFAULT], ids[FAILURE]],
    });
    await seed.createApiKey({
      key_hash: hash(QUOTA_KEY), allowed_model_ids: [ids[JEV], ids[DEFAULT]], rate_limit: { rpm: 1 },
    });
    await seed.createApiKey({ key_hash: hash(GEMINI_KEY), allowed_models: [GEMINI, "acl-code-*", DEFAULT] });
    await seed.createApiKey({ key_hash: hash(GROUP_KEY), allowed_models: [GROUP_ROUTER] });
    const probe = new ProxyClient(app.proxyUrl, GROUP_KEY);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  function post(key: string, path: string, body: object, session?: string) {
    return fetch(`${app.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${key}`, "content-type": "application/json",
        ...(session ? { "x-aisix-session-id": session } : {}),
      },
      body: JSON.stringify(body),
    });
  }

  const chat = (key: string, model: string, prompt: string, session?: string) =>
    post(key, "/v1/chat/completions", { model, messages: user(prompt) }, session);

  async function served(response: Response, model: string, route: string | null) {
    const body = await response.json();
    expect(response.status, JSON.stringify(body)).toBe(200);
    expect(body.choices[0].message.content).toBe(model);
    expect(response.headers.get("x-aisix-route")).toBe(route);
  }

  async function forbidden(response: Response, model: string, type = "permission_denied") {
    const body = await response.json();
    expect(response.status, JSON.stringify(body)).toBe(403);
    const message = `API key is not allowed to use model "${model}"`;
    expect(body.error).toMatchObject(type === "PERMISSION_DENIED" ? { status: type, message } : { type, message });
    expect(response.headers.get("x-aisix-route")).toBeNull();
  }

  test.each([
    ["/v1/chat/completions", { model: JEV, messages: user(PROMPT) }, "permission_denied"],
    ...QUOTA_REQUESTS,
    [`/v1beta/models/${JEV}:generateContent`, { contents: [{ parts: [{ text: PROMPT }] }] }, "PERMISSION_DENIED"],
    [`/v1beta/models/${JEV}:streamGenerateContent?alt=sse`, { contents: [{ parts: [{ text: PROMPT }] }] }, "PERMISSION_DENIED"],
  ] as const)("refuses an empty candidate pool before decision on %s", async (path, body, type) => {
    const { decisions, chatModels } = upstream;
    const before = [decisions.length, chatModels.length];
    await forbidden(await post(EMPTY_KEY, path, body), JEV, type);
    expect([decisions.length, chatModels.length]).toEqual(before);
  });

  test("lists a router only for a key that may use one of its routes", async () => {
    const listed = async (key: string) =>
      ((await new ProxyClient(app.proxyUrl, key).listModels()).body as { data: { id: string }[] }).data.map((m) => m.id);
    expect(await listed(CODE_KEY)).toContain(JEV);
    const withoutRoute = await listed(EMPTY_KEY);
    expect(withoutRoute).toContain(DEFAULT);
    expect(withoutRoute).not.toContain(JEV);
  });

  test("refuses an empty candidate pool before charging or enforcing the key's shared RPM", async () => {
    await awaitWindowHeadroom(10);
    for (const [path, body, type] of QUOTA_REQUESTS) {
      await forbidden(await post(QUOTA_KEY, path, body), JEV, type);
    }
    await served(await chat(QUOTA_KEY, DEFAULT, PROMPT), DEFAULT, null);
    const over = await chat(QUOTA_KEY, DEFAULT, PROMPT);
    expect(over.status).toBe(429);
    await over.arrayBuffer();
    for (const [path, body, type] of QUOTA_REQUESTS) {
      await forbidden(await post(QUOTA_KEY, path, body), JEV, type);
    }
  });

  test("classifies only authorized route descriptions and gives configured ids precedence", async () => {
    await served(await chat(CODE_KEY, JEV, PROMPT), CODE, "code");
    expect(upstream.decisions.at(-1)?.criteria).toEqual({ code: "programming requests" });

    await served(await chat(ALL_KEY, JEV, PROMPT), PREMIUM, "premium");
    expect(Object.keys(upstream.decisions.at(-1)!.criteria)).toEqual(["premium", "code"]);
  });

  test.each(["   ", "uncertain", "decision service unavailable"])(
    "requires permission on a default or explicit failure target for %j",
    async (prompt) => {
      const { decisions, chatModels } = upstream;
      const before = [decisions.length, chatModels.length];
      await forbidden(await chat(CODE_KEY, JEV, prompt), JEV);
      expect([decisions.length, chatModels.length]).toEqual([before[0] + Number(!!prompt.trim()), before[1]]);
    },
  );

  test.each([
    [PROMPT, CODE, "code"],
    ["what is the weather", DEFAULT, null],
    ["uncertain", DEFAULT, null],
  ] as const)("Gemini Decision classifies one authorized route for %j", async (prompt, model, route) => {
    await served(await chat(GEMINI_KEY, GEMINI, prompt), model, route);
    expect(upstream.decisions.at(-1)).toMatchObject({ path: "/v1beta/decisions", prompt, type: "choice" });
    const criteria = upstream.decisions.at(-1)!.criteria;
    expect(Object.keys(criteria).sort()).toEqual(["no_match", "route_000"]);
    expect(criteria.route_000).toContain("programming requests");
  });

  test("Gemini skips the warm Chat cache when an unauthorized default uses a native wire", async () => {
    for (const expected of ["miss", "hit"]) {
      const response = await post(CODE_KEY, "/v1/chat/completions", {
        model: CACHE_ROUTER, messages: user(PROMPT), stream: false,
      });
      expect(response.status).toBe(200);
      expect(response.headers.get("x-aisix-cache")).toBe(expected);
      expect((await response.json()).choices[0].message.content).toBe(CODE);
    }
    const before = upstream.chatModels.length;
    const response = await post(CODE_KEY, `/v1beta/models/${CACHE_ROUTER}:generateContent`, {
      contents: [{ parts: [{ text: PROMPT }] }],
    });
    const body = await response.json();
    expect(response.status, JSON.stringify(body)).toBe(200);
    expect(body.candidates[0].content.parts).toEqual([{ text: CODE }]);
    expect(response.headers.get("x-aisix-cache")).toBeNull();
    expect(upstream.chatModels.slice(before)).toEqual([CODE]);
  });

  test("embeds and scores only authorized examples while sharing cached vectors across keys", async () => {
    const before = upstream.batches.length;
    await forbidden(await chat(EMPTY_KEY, EMBEDDING, PROMPT), EMBEDDING);
    expect(upstream.batches).toHaveLength(before);

    await served(await chat(CODE_KEY, EMBEDDING, PROMPT), CODE, "code");
    await served(await chat(ALL_KEY, EMBEDDING, PROMPT), PREMIUM, "premium");
    await served(await chat(CODE_KEY, EMBEDDING, PROMPT), CODE, "code");
    await forbidden(await chat(CODE_KEY, EMBEDDING, "no relevant example"), EMBEDDING);
    expect(upstream.batches.slice(before)).toEqual([
      [PROMPT, CODE_EXAMPLE], [PROMPT, PREMIUM_EXAMPLE], [PROMPT], ["no relevant example"],
    ]);
  });

  test("preserves model group selection for a named route and for default", async () => {
    await served(await chat(GROUP_KEY, GROUP_ROUTER, PROMPT), PREMIUM, "group");
    await served(await chat(GROUP_KEY, GROUP_ROUTER, "   "), PREMIUM, null);
  });

  test("tries an authorized target in cooldown without using the unauthorized default", async () => {
    const first = await chat(CODE_KEY, AVAILABILITY_ROUTER, PROMPT);
    expect(first.status).toBeGreaterThanOrEqual(500);
    await first.arrayBuffer();
    await served(await chat(ALL_KEY, AVAILABILITY_ROUTER, PROMPT), DEFAULT, null);

    const before = upstream.chatModels.length;
    const inCooldown = await chat(CODE_KEY, AVAILABILITY_ROUTER, PROMPT);
    expect(inCooldown.status).toBeGreaterThanOrEqual(500);
    await inCooldown.arrayBuffer();
    expect(new Set(upstream.chatModels.slice(before))).toEqual(new Set([COOLED]));
  });

  test("keeps the target's IP refusal when its only default is unauthorized", async () => {
    const before = upstream.chatModels.length;
    const response = await chat(CODE_KEY, AVAILABILITY_ROUTER, "network question");
    expect(response.status).toBe(403);
    expect((await response.json()).error).toMatchObject({ type: "permission_denied", code: "ip_restricted" });
    expect(upstream.chatModels).toHaveLength(before);
  });

  async function setPinGrants(key: string, id: string, targetIds: string[]) {
    await seed.update("api_keys", id, {
      key_hash: hash(key), allowed_model_ids: [ids[JEV], ids[DEFAULT], ...targetIds],
    });
    const probe = new ProxyClient(app.proxyUrl, key);
    await waitConfigPropagation(async () => {
      const r = await probe.listModels();
      const listed = JSON.stringify(r.body);
      return r.status === 200 && listed.includes(JEV) === (targetIds.length > 0)
        && listed.includes(PREMIUM) === targetIds.includes(ids[PREMIUM])
        && listed.includes(CODE) === targetIds.includes(ids[CODE]);
    });
  }

  async function pinCaller() {
    const key = `sk-acl-session-${randomUUID()}`;
    const grants = [ids[PREMIUM], ids[CODE]];
    const { id } = await seed.createApiKey({ key_hash: hash(key), allowed_model_ids: [ids[JEV], ids[DEFAULT], ...grants] });
    const probe = new ProxyClient(app.proxyUrl, key);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
    return { key, id, session: randomUUID() };
  }

  test("reclassifies a pinned session after its target grant is revoked", async () => {
    const { key, id, session } = await pinCaller();
    await served(await chat(key, JEV, PROMPT, session), PREMIUM, "premium");
    const before = upstream.decisions.length;
    await setPinGrants(key, id, []);
    await forbidden(await chat(key, JEV, PROMPT, session), JEV);
    expect(upstream.decisions).toHaveLength(before);

    await setPinGrants(key, id, [ids[CODE]]);
    await served(await chat(key, JEV, PROMPT, session), CODE, "code");
    expect(upstream.decisions).toHaveLength(before + 1);
    await served(await chat(key, JEV, PROMPT, session), CODE, "code");
    expect(upstream.decisions).toHaveLength(before + 1);
  });

  test("rechecks the concurrent pin winner against the request's authorized candidates", async () => {
    const { key, id, session } = await pinCaller();
    const oldPrompt = "first turn";
    const newPrompt = "second turn";
    const releaseOld = upstream.holdDecision(oldPrompt);
    const releaseNew = upstream.holdDecision(newPrompt);
    const received = (prompt: string) =>
      waitConfigPropagation(async () => upstream.decisions.some((call) => call.prompt === prompt));
    const inFlight = [chat(key, JEV, oldPrompt, session)];
    try {
      await received(oldPrompt);
      await setPinGrants(key, id, [ids[CODE]]);
      inFlight.push(chat(key, JEV, newPrompt, session));
      await received(newPrompt);
      releaseOld();
      await served(await inFlight[0], PREMIUM, "premium");
      releaseNew();
      await served(await inFlight[1], CODE, "code");
    } finally {
      releaseOld();
      releaseNew();
      await Promise.allSettled(inFlight);
    }
  });
});
