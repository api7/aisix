import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type ReceivedRequest,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the two decision endpoints.
//
//   POST /v1/systemone — System One format: `state` + NAMED questions
//     (noul / choice / score), answered by an object keyed by name.
//   POST /v1/decisions — OpenAI Decisions format: `input` + an ORDERED
//     array of questions (predicate / choice / score), answered in order.
//
// The model's provider key decides the upstream: typesafe, azure (Microsoft
// Foundry) and openrouter speak System One; openai speaks Decisions. A
// request in the upstream's own format must reach it untouched but for
// `model`, and come back untouched but for `model` — so fields the gateway
// does not know pass in both directions. A request in the other format is
// converted both ways, and whatever cannot be represented is refused up
// front rather than silently changing the question being asked.
//
// Upstream wire shapes are the documented ones:
//   https://developers.openai.com/api/reference/resources/decisions
//   TypeSafe System One `POST /v1/systemone`.

const CALLER = "sk-decisions-e2e-caller";
const TPM_CALLER = "sk-decisions-e2e-tpm";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aisix-e2e-obs";
const LOGSTORE = "decision-events";

/** A System One answer document, as TypeSafe returns it. */
const SYSTEMONE_ANSWER = {
  model: "jev-1.13.0",
  answers: {
    is_bug: { type: "noul", noul: 0.92 },
    team: {
      type: "choice",
      choice: "engineering",
      confidence: 1.0,
      probabilities: { billing: 0.0, engineering: 1.0 },
    },
    severity: {
      type: "score",
      score: 2.0,
      confidence: 1.0,
      legend: { "0": "low", "1": "medium: degraded service", "2": "high" },
      probabilities: { "1": 0.25, "2": 0.75 },
    },
    // Positional keys, for questions that carry no usable names.
    "0": { type: "noul", noul: 0.4 },
    "1": {
      type: "choice",
      choice: "true",
      confidence: 0.7,
      probabilities: { true: 0.7, false: 0.3 },
    },
  },
  usage: { input_tokens: 381, output_tokens: 62 },
  vendor_extension: { kept: true },
};

/** An OpenAI Decisions answer document. */
const DECISIONS_ANSWER = {
  model: "gpt-6-luna",
  answers: [
    { type: "predicate", name: "is_bug", probability: 0.99 },
    { type: "refusal", name: "team" },
    {
      type: "score",
      name: "severity",
      score: 1.98,
      probabilities: [
        { value: 0, label: "low", probability: 0.0 },
        { value: 1, label: "medium", probability: 0.02 },
        { value: 2, label: "high", probability: 0.98 },
      ],
      confidence: 0.97,
    },
  ],
  usage: {
    input_tokens: 388,
    input_tokens_details: { cached_tokens: 100, cache_write_tokens: 7 },
    output_tokens: 20,
    output_tokens_details: { reasoning_tokens: 5 },
    total_tokens: 408,
  },
  vendor_extension: "kept",
};

/** OpenRouter's System One answer adds an id, a provider and a cost. */
const OPENROUTER_ANSWER = {
  model: "typesafe/jev-1.13-20260917",
  answers: { is_bug: { type: "noul", noul: 0.93 } },
  usage: { input_tokens: 381, output_tokens: 62, cost: 0.000016002 },
  id: "gen-dec-1791966046",
  provider: "TypeSafe",
};

/**
 * OpenRouter answering with only the fields its schema requires, one question
 * refused by the provider behind it, and part of the prompt served from cache.
 * https://openrouter.ai/docs/guides/features/decisions-schema
 */
const OPENROUTER_SPARSE_ANSWER = {
  model: "typesafe/jev-1.13-20260917",
  answers: {
    is_bug: { type: "refusal" },
    team: { type: "choice", choice: "engineering" },
    severity: { type: "score", score: 2 },
  },
  usage: { input_tokens: 381, output_tokens: 62, input_tokens_details: { cached_tokens: 300 } },
};

/** {@link SYSTEMONE_ANSWER} with one answer replaced or removed. */
function systemOneAnswerWith(answers: Record<string, unknown>) {
  return { ...SYSTEMONE_ANSWER, answers: { ...SYSTEMONE_ANSWER.answers, ...answers } };
}

const { confidence: _c, ...TEAM_WITHOUT_CONFIDENCE } = SYSTEMONE_ANSWER.answers.team;
const { probabilities: _p, ...SEVERITY_WITHOUT_PROBABILITIES } = SYSTEMONE_ANSWER.answers.severity;

/** The canonical System One request used across the suite. */
function systemOneBody(model: string, extra: Record<string, unknown> = {}) {
  return {
    model,
    state: "The API returns 500 on every call since this morning.",
    questions: {
      is_bug: {
        type: "noul",
        instructions: "Is this a software bug report?",
        criteria: { true: "the software misbehaves", false: null },
      },
      team: {
        type: "choice",
        instructions: "Which team should handle this?",
        criteria: { billing: "Charges, invoices, refunds", engineering: "Bugs, errors, outages" },
      },
      severity: {
        type: "score",
        instructions: "How severe is this?",
        criteria: ["low", { level: "medium" }, "high"],
      },
    },
    ...extra,
  };
}

/** The canonical Decisions request used across the suite. */
function decisionsBody(model: string, extra: Record<string, unknown> = {}) {
  return {
    model,
    input: "The API returns 500 on every call since this morning.",
    questions: [
      { type: "predicate", name: "is_bug", instructions: "Is this a software bug report?" },
      {
        type: "choice",
        name: "team",
        instructions: "Which team should handle this?",
        choices: [
          { value: "billing", description: "Charges, invoices, refunds" },
          { value: "engineering", description: "Bugs, errors, outages" },
        ],
      },
      {
        type: "score",
        name: "severity",
        instructions: "How severe is this?",
        levels: [
          { label: "low" },
          { label: "medium", description: "degraded service" },
          { label: "high" },
        ],
      },
    ],
    ...extra,
  };
}

/** A one-pixel GIF, as a data URL. */
const GIF_B64 = "R0lGODlhAQABAAAAACw=";
/** The bytes the local image server answers with, as `image/png`. */
const PNG_BYTES = Buffer.from("89504e470d0a1a0a0000000d49484452", "hex");
const OPT_IN = { "TypeSafe-Danger-Zone-Images": "true" };

/** A System One box answer for the question `mug`. */
const SYSTEMONE_BOX_ANSWER = {
  model: "jev-1.13.0",
  answers: {
    mug: {
      type: "box",
      box: { top: 0.1, bottom: 0.5, left: 0.2, right: 0.6, unit: "ratio" },
      confidence: 0.8,
      found: 0.95,
    },
  },
  usage: { input_tokens: 900, output_tokens: 12 },
};

/** The same answer from an OpenAI Decisions upstream. */
const DECISIONS_BOX_ANSWER = {
  model: "gpt-6-luna",
  answers: [
    {
      type: "box",
      name: "mug",
      box: { top: 0.1, bottom: 0.5, left: 0.2, right: 0.6 },
      confidence: 0.7,
    },
  ],
  usage: { input_tokens: 900, output_tokens: 12, total_tokens: 912 },
};

/** A Decisions request asking about two images, one of them twice. */
function imageDecisionsBody(model: string, imageUrl: string) {
  return {
    model,
    input: [
      {
        role: "user",
        content: [
          { type: "input_text", text: "first photo:" },
          { type: "input_image", image_url: `data:image/gif;base64,${GIF_B64}`, detail: "low" },
          { type: "input_text", text: "second photo:" },
          { type: "input_image", image_url: imageUrl },
        ],
      },
      {
        role: "user",
        content: [{ type: "input_image", image_url: `data:image/gif;base64,${GIF_B64}` }],
      },
    ],
    questions: [{ type: "predicate", name: "is_bug", instructions: "Is there a cat?" }],
  };
}

/** What a System One upstream receives for {@link imageDecisionsBody}. */
function imageSystemOneRequest(model: string) {
  return {
    model,
    state: "first photo:\n\naisix_image_1\n\nsecond photo:\n\naisix_image_2\n\naisix_image_1",
    assets: {
      aisix_image_1: { type: "image", format: "gif", data_base64: GIF_B64 },
      aisix_image_2: { type: "image", format: "png", data_base64: PNG_BYTES.toString("base64") },
    },
    questions: { is_bug: { type: "noul", instructions: "Is there a cat?" } },
  };
}

interface Posted {
  status: number;
  body: any;
  requestId: string;
}

describe("decision endpoints e2e: /v1/systemone + /v1/decisions", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let typesafe: OpenAiUpstream | undefined;
  let openai: OpenAiUpstream | undefined;
  let foundry: OpenAiUpstream | undefined;
  let openrouter: OpenAiUpstream | undefined;
  let openrouterSparse: OpenAiUpstream | undefined;
  let failing: OpenAiUpstream | undefined;
  let rejecting: OpenAiUpstream | undefined;
  let anthropic: OpenAiUpstream | undefined;
  let noConfidence: OpenAiUpstream | undefined;
  let noProbabilities: OpenAiUpstream | undefined;
  let partial: OpenAiUpstream | undefined;
  let openaiNoConfidence: OpenAiUpstream | undefined;
  let openaiNoUsage: OpenAiUpstream | undefined;
  let typesafeBox: OpenAiUpstream | undefined;
  let openaiBox: OpenAiUpstream | undefined;
  let media: Server | undefined;
  let mediaPort = 0;

  async function post(
    path: string,
    body: unknown,
    caller = CALLER,
    headers: Record<string, string> = {},
  ): Promise<Posted> {
    const form = body instanceof FormData;
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${caller}`,
        ...(form ? {} : { "content-type": "application/json" }),
        ...headers,
      },
      body: form ? body : JSON.stringify(body),
    });
    const text = await res.text();
    let parsed: unknown = text;
    try {
      parsed = JSON.parse(text);
    } catch {
      // Left as text: the assertion that reads it will say what came back.
    }
    return {
      status: res.status,
      body: parsed,
      requestId: res.headers.get("x-aisix-request-id") ?? "",
    };
  }

  /** The single upstream call `upstream` received since `from`. */
  function onlyCallSince(upstream: OpenAiUpstream, from: number): ReceivedRequest {
    const calls = upstream.receivedRequests.slice(from);
    expect(calls).toHaveLength(1);
    return calls[0]!;
  }

  async function rowFor(requestId: string): Promise<Map<string, string>> {
    expect(requestId).not.toBe("");
    return waitForSlsLog(
      sls!,
      LOGSTORE,
      (log) => log.get("request_id") === requestId && log.get("status_code") === "200",
      `the usage row of ${requestId}`,
    );
  }

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    typesafe = await startOpenAiUpstream({ nonStreamBody: SYSTEMONE_ANSWER });
    openai = await startOpenAiUpstream({ nonStreamBody: DECISIONS_ANSWER });
    foundry = await startOpenAiUpstream({ nonStreamBody: SYSTEMONE_ANSWER });
    openrouter = await startOpenAiUpstream({ nonStreamBody: OPENROUTER_ANSWER });
    openrouterSparse = await startOpenAiUpstream({ nonStreamBody: OPENROUTER_SPARSE_ANSWER });
    failing = await startOpenAiUpstream({
      status: 503,
      errorBody: { detail: "overloaded" },
    });
    rejecting = await startOpenAiUpstream({
      status: 400,
      errorBody: { detail: "Noul question must have criteria or instructions: is_bug" },
    });
    anthropic = await startOpenAiUpstream({ nonStreamBody: SYSTEMONE_ANSWER });
    noConfidence = await startOpenAiUpstream({
      nonStreamBody: systemOneAnswerWith({ team: TEAM_WITHOUT_CONFIDENCE }),
    });
    noProbabilities = await startOpenAiUpstream({
      nonStreamBody: systemOneAnswerWith({ severity: SEVERITY_WITHOUT_PROBABILITIES }),
    });
    // `team` answered as the wrong question type, `severity` not at all.
    partial = await startOpenAiUpstream({
      nonStreamBody: {
        model: "jev-1.13.0",
        answers: { is_bug: { type: "noul", noul: 0.92 }, team: { type: "noul", noul: 0.3 } },
        usage: { input_tokens: 381, output_tokens: 62 },
      },
    });
    const { usage: _u, ...DECISIONS_WITHOUT_USAGE } = DECISIONS_ANSWER;
    openaiNoUsage = await startOpenAiUpstream({ nonStreamBody: DECISIONS_WITHOUT_USAGE });
    openaiNoConfidence = await startOpenAiUpstream({
      nonStreamBody: {
        ...DECISIONS_ANSWER,
        answers: DECISIONS_ANSWER.answers.map((a) => {
          if (a.type !== "score") return a;
          const { confidence: _, ...rest } = a as Record<string, unknown>;
          return rest;
        }),
      },
    });
    typesafeBox = await startOpenAiUpstream({ nonStreamBody: SYSTEMONE_BOX_ANSWER });
    openaiBox = await startOpenAiUpstream({ nonStreamBody: DECISIONS_BOX_ANSWER });
    sls = await startMockSls();
    // Serves the image a request names by URL, on loopback: allow-listed
    // for the gateway's download.
    media = createServer((_req, res) => {
      res.setHeader("content-type", "image/png");
      res.end(PNG_BYTES);
    });
    media.keepAliveTimeout = 120_000;
    media.headersTimeout = 125_000;
    await new Promise<void>((resolve) => media!.listen(0, "127.0.0.1", resolve));
    mediaPort = (media.address() as { port: number }).port;

    app = await spawnApp({
      extra: { outbound: { ssrf_protection: { allowed_hosts: [`localhost:${mediaPort}`] } } },
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-decisions",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });

    const direct = async (
      name: string,
      modelName: string,
      pk: Record<string, unknown>,
      extra: Record<string, unknown> = {},
    ) => {
      const key = await seed.createProviderKey({ display_name: `${name}-pk`, ...pk });
      await seed.createModel({
        display_name: name,
        provider: pk.provider,
        model_name: modelName,
        provider_key_id: key.id,
        ...extra,
      });
    };
    await direct("dec-typesafe", "jev-latest", {
      provider: "typesafe",
      adapter: undefined,
      api_key: "ts-secret",
      api_base: typesafe.baseUrl,
    });
    await direct("dec-openai", "gpt-6-luna", {
      provider: "openai",
      api_key: "sk-openai",
      api_base: `${openai.baseUrl}/v1`,
    });
    await direct("dec-foundry", "jev-foundry-deployment", {
      provider: "azure",
      adapter: "azure-openai",
      api_key: "foundry-resource-key",
      api_base: `${foundry.baseUrl}/api/projects/proj-1`,
    });
    await direct("dec-openrouter", "typesafe/jev-1.13", {
      provider: "openrouter",
      api_key: "sk-or",
      api_base: `${openrouter.baseUrl}/api/v1`,
    });
    await direct("dec-openrouter-sparse", "typesafe/jev-1.13", {
      provider: "openrouter",
      api_key: "sk-or",
      api_base: `${openrouterSparse.baseUrl}/api/v1`,
    });
    await direct("dec-typesafe-opted-in", "jev-latest", {
      provider: "typesafe",
      adapter: undefined,
      api_key: "ts-secret",
      api_base: typesafe.baseUrl,
      request: { default_headers: OPT_IN },
    });
    await direct("dec-typesafe-box", "jev-latest", {
      provider: "typesafe",
      adapter: undefined,
      api_key: "ts-secret",
      api_base: typesafeBox.baseUrl,
    });
    await direct("dec-openai-box", "gpt-6-luna", {
      provider: "openai",
      api_key: "sk-openai",
      api_base: `${openaiBox.baseUrl}/v1`,
    });
    await direct("dec-failing", "jev-latest", {
      provider: "typesafe",
      adapter: undefined,
      api_key: "ts-secret",
      api_base: failing.baseUrl,
    });
    await direct("dec-rejecting", "jev-latest", {
      provider: "typesafe",
      adapter: undefined,
      api_key: "ts-secret",
      api_base: rejecting.baseUrl,
    });
    await direct("dec-anthropic", "claude-haiku-4-5", {
      provider: "anthropic",
      adapter: "anthropic",
      api_key: "sk-ant",
      api_base: anthropic.baseUrl,
    });
    const typesafeAt = (upstream: OpenAiUpstream) => ({
      provider: "typesafe",
      adapter: undefined,
      api_key: "ts-secret",
      api_base: upstream.baseUrl,
    });
    await direct("dec-no-confidence", "jev-latest", typesafeAt(noConfidence));
    await direct("dec-no-probabilities", "jev-latest", typesafeAt(noProbabilities));
    await direct("dec-partial", "jev-latest", typesafeAt(partial));
    await direct("dec-no-confidence-cooled", "jev-latest", typesafeAt(noConfidence), {
      cooldown: { enabled: true, default_seconds: 120 },
    });
    await direct("dec-openai-no-usage", "gpt-6-luna", {
      provider: "openai",
      api_key: "sk-openai",
      api_base: `${openaiNoUsage.baseUrl}/v1`,
    });
    await direct("dec-openai-no-confidence", "gpt-6-luna", {
      provider: "openai",
      api_key: "sk-openai",
      api_base: `${openaiNoConfidence.baseUrl}/v1`,
    });
    await direct(
      "dec-embedding",
      "text-embedding-3-small",
      { provider: "openai", api_key: "sk-openai", api_base: `${openai.baseUrl}/v1` },
      { embedding: { dimensions: 4, normalize: true } },
    );
    await seed.createModel({
      display_name: "dec-group",
      routing: {
        strategy: "failover",
        targets: [{ model: "dec-failing" }, { model: "dec-typesafe" }],
        max_fallbacks: 1,
      },
    });
    await direct("dec-foundry-no-base", "jev-1", { provider: "azure", adapter: "azure-openai", api_key: "az-secret" });
    await seed.createModel({
      display_name: "dec-no-base-group",
      routing: { strategy: "failover", targets: [{ model: "dec-foundry-no-base" }, { model: "dec-typesafe" }] },
    });
    await seed.createModel({
      display_name: "dec-incomplete-group",
      routing: {
        strategy: "failover",
        targets: [{ model: "dec-no-confidence-cooled" }, { model: "dec-typesafe" }],
        max_fallbacks: 1,
      },
    });
    await seed.createModel({
      display_name: "dec-semantic",
      semantic: {
        embedding_model: "dec-embedding",
        routes: [
          { name: "bugs", target: "dec-typesafe", examples: ["the api is down"], threshold: 0.5 },
        ],
        default: "dec-typesafe",
        match: { threshold: 0.5 },
      },
    });
    await seed.createModel({
      display_name: "dec-ensemble",
      ensemble: {
        panel: [{ model: "dec-typesafe" }, { model: "dec-openai" }],
        judge: { model: "dec-openai" },
        min_responses: 2,
      },
    });

    // Caller keys last: the gate on the last one implies everything above.
    await seed.createApiKey({ key_hash: hash(CALLER), allowed_models: ["*"] });
    await seed.createApiKey({
      key_hash: hash(TPM_CALLER),
      allowed_models: ["dec-typesafe"],
      rate_limit: { tpm: 400 },
    });
    const probe = new ProxyClient(app.proxyUrl, TPM_CALLER);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    for (const u of [
      typesafe,
      openai,
      foundry,
      openrouter,
      openrouterSparse,
      failing,
      rejecting,
      anthropic,
      noConfidence,
      noProbabilities,
      partial,
      openaiNoConfidence,
      openaiNoUsage,
      typesafeBox,
      openaiBox,
    ]) {
      await u?.close();
    }
    await sls?.close();
    await new Promise<void>((resolve) => (media ? media.close(() => resolve()) : resolve()));
  });

  const ready = (ctx: { skip: () => void }) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return false;
    }
    return true;
  };

  test("System One to a System One upstream: verbatim both ways but for model", async (ctx) => {
    if (!ready(ctx)) return;
    const from = typesafe!.receivedRequests.length;
    const sent = systemOneBody("dec-typesafe", { x_trace: "abc" });
    const res = await post("/v1/systemone", sent);

    expect(res.status).toBe(200);
    const call = onlyCallSince(typesafe!, from);
    expect(call.path).toBe("/v1/systemone");
    expect(call.headers["authorization"]).toBe("Bearer ts-secret");
    expect(JSON.parse(call.body)).toEqual({ ...sent, model: "jev-latest" });

    expect(res.body).toEqual({ ...SYSTEMONE_ANSWER, model: "dec-typesafe" });

    const row = await rowFor(res.requestId);
    expect(row.get("operation")).toBe("systemone");
    expect(row.get("prompt_tokens")).toBe("381");
    expect(row.get("completion_tokens")).toBe("62");
    expect(row.get("provider_model_version")).toBe("jev-1.13.0");
    expect(row.get("requested_model")).toBe("dec-typesafe");
  });

  test("a Foundry target without api_base answers 400 alone and is passed over in a group", async (ctx) => {
    if (!ready(ctx)) return;
    const alone = await post("/v1/systemone", systemOneBody("dec-foundry-no-base"));
    expect(alone.status, JSON.stringify(alone.body)).toBe(400);
    expect(JSON.stringify(alone.body)).toContain("no api_base configured");
    const served = await post("/v1/systemone", systemOneBody("dec-no-base-group"));
    expect(served.status, JSON.stringify(served.body)).toBe(200);
  });

  test("Decisions to an OpenAI upstream: verbatim both ways but for model", async (ctx) => {
    if (!ready(ctx)) return;
    const from = openai!.receivedRequests.length;
    const sent = decisionsBody("dec-openai", { safety_identifier: "user-7", x_trace: "abc" });
    const res = await post("/v1/decisions", sent);

    expect(res.status).toBe(200);
    const call = onlyCallSince(openai!, from);
    expect(call.path).toBe("/v1/decisions");
    expect(call.headers["authorization"]).toBe("Bearer sk-openai");
    expect(JSON.parse(call.body)).toEqual({ ...sent, model: "gpt-6-luna" });

    expect(res.body).toEqual({ ...DECISIONS_ANSWER, model: "dec-openai" });

    const row = await rowFor(res.requestId);
    expect(row.get("operation")).toBe("decisions");
    expect(row.get("prompt_tokens")).toBe("388");
    expect(row.get("completion_tokens")).toBe("20");
    expect(row.get("cached_prompt_tokens")).toBe("100");
    expect(row.get("cache_write_tokens")).toBe("7");
    expect(row.get("reasoning_tokens")).toBe("5");
    expect(row.get("total_tokens")).toBe("408");
    expect(row.get("provider_model_version")).toBe("gpt-6-luna");
  });

  test("Decisions to a System One upstream: converted request and answers", async (ctx) => {
    if (!ready(ctx)) return;
    const from = typesafe!.receivedRequests.length;
    const res = await post("/v1/decisions", decisionsBody("dec-typesafe"));

    expect(res.status).toBe(200);
    const call = onlyCallSince(typesafe!, from);
    expect(call.path).toBe("/v1/systemone");
    // Names are distinct, so they become the keys; score levels travel as
    // `label: description`; nothing the System One format lacks is sent.
    expect(JSON.parse(call.body)).toEqual({
      model: "jev-latest",
      state: "The API returns 500 on every call since this morning.",
      questions: {
        is_bug: { type: "noul", instructions: "Is this a software bug report?" },
        team: {
          type: "choice",
          instructions: "Which team should handle this?",
          criteria: { billing: "Charges, invoices, refunds", engineering: "Bugs, errors, outages" },
        },
        severity: {
          type: "score",
          instructions: "How severe is this?",
          criteria: ["low", "medium: degraded service", "high"],
        },
      },
    });

    // Answers come back in question order, labelled from the request, with a
    // level the upstream gave no probability reported as 0.
    expect(res.body).toEqual({
      model: "dec-typesafe",
      answers: [
        { type: "predicate", name: "is_bug", probability: 0.92 },
        {
          type: "choice",
          name: "team",
          choice: "engineering",
          probabilities: [
            { value: "billing", probability: 0 },
            { value: "engineering", probability: 1 },
          ],
          confidence: 1,
        },
        {
          type: "score",
          name: "severity",
          score: 2,
          probabilities: [
            { value: 0, label: "low", probability: 0 },
            { value: 1, label: "medium", probability: 0.25 },
            { value: 2, label: "high", probability: 0.75 },
          ],
          confidence: 1,
        },
      ],
      usage: {
        input_tokens: 381,
        input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
        output_tokens: 62,
        output_tokens_details: { reasoning_tokens: 0 },
        total_tokens: 443,
      },
    });

    const row = await rowFor(res.requestId);
    expect(row.get("operation")).toBe("decisions");
    expect(row.get("prompt_tokens")).toBe("381");
    expect(row.get("completion_tokens")).toBe("62");
  });

  test.concurrent("Decisions to OpenRouter: optional fields left out, one refusal, cache hits counted", async (ctx) => {
    if (!ready(ctx)) return;
    const res = await post("/v1/decisions", decisionsBody("dec-openrouter-sparse"));

    expect(res.status).toBe(200);
    expect(res.body.answers).toEqual([
      { type: "refusal", name: "is_bug" },
      { type: "choice", name: "team", choice: "engineering", probabilities: [], confidence: null },
      { type: "score", name: "severity", score: 2, probabilities: [], confidence: null },
    ]);
    expect(res.body.usage.input_tokens_details.cached_tokens).toBe(300);
    const row = await rowFor(res.requestId);
    expect(row.get("cached_prompt_tokens")).toBe("300");
  });

  test("Decisions without distinct names: positional keys, typed booleans, missing answer refused", async (ctx) => {
    if (!ready(ctx)) return;
    const from = typesafe!.receivedRequests.length;
    const res = await post("/v1/decisions", {
      model: "dec-typesafe",
      input: [
        {
          role: "user",
          content: [
            { type: "input_text", text: "first part" },
            { type: "input_text", text: "second part" },
          ],
        },
        { role: "user", content: "third part" },
      ],
      questions: [
        { type: "predicate", name: "dup", instructions: "Is it urgent?" },
        {
          type: "choice",
          name: "dup",
          instructions: "Should we page someone?",
          choices: [{ value: true, description: "yes, now" }, { value: false }],
        },
        {
          type: "score",
          instructions: "How confident is the reporter?",
          levels: [{ label: "unsure" }, { label: "certain" }],
        },
      ],
    });

    expect(res.status).toBe(200);
    const sent = JSON.parse(onlyCallSince(typesafe!, from).body);
    expect(sent.state).toBe("first part\n\nsecond part\n\nthird part");
    expect(Object.keys(sent.questions)).toEqual(["0", "1", "2"]);
    expect(sent.questions["1"].criteria).toEqual({ true: "yes, now", false: null });

    expect(res.body.answers).toEqual([
      { type: "predicate", name: "dup", probability: 0.4 },
      {
        type: "choice",
        name: "dup",
        choice: true,
        probabilities: [
          { value: true, probability: 0.7 },
          { value: false, probability: 0.3 },
        ],
        confidence: 0.7,
      },
      // The upstream answered no "2".
      { type: "refusal", name: null },
    ]);
  });

  test("System One to an OpenAI upstream: converted request, refusal omitted", async (ctx) => {
    if (!ready(ctx)) return;
    const from = openai!.receivedRequests.length;
    const res = await post("/v1/systemone", systemOneBody("dec-openai"));

    expect(res.status).toBe(200);
    const call = onlyCallSince(openai!, from);
    expect(call.path).toBe("/v1/decisions");
    expect(JSON.parse(call.body)).toEqual({
      model: "gpt-6-luna",
      input: "The API returns 500 on every call since this morning.",
      questions: [
        {
          type: "predicate",
          name: "is_bug",
          instructions: "Is this a software bug report?\n\nAnswer true when: the software misbehaves",
        },
        {
          type: "choice",
          name: "team",
          instructions: "Which team should handle this?",
          choices: [
            { value: "billing", description: "Charges, invoices, refunds" },
            { value: "engineering", description: "Bugs, errors, outages" },
          ],
        },
        {
          type: "score",
          name: "severity",
          instructions: "How severe is this?",
          levels: [{ label: "low" }, { label: '{"level":"medium"}' }, { label: "high" }],
        },
      ],
    });

    // `team` was refused upstream, so it is absent; the score legend carries
    // the request's own criteria.
    expect(res.body).toEqual({
      model: "dec-openai",
      answers: {
        is_bug: { type: "noul", noul: 0.99 },
        severity: {
          type: "score",
          score: 1.98,
          confidence: 0.97,
          legend: { "0": "low", "1": { level: "medium" }, "2": "high" },
          probabilities: { "0": 0, "1": 0.02, "2": 0.98 },
        },
      },
      usage: { input_tokens: 388, output_tokens: 20 },
    });

    const row = await rowFor(res.requestId);
    expect(row.get("operation")).toBe("systemone");
    expect(row.get("cached_prompt_tokens")).toBe("100");
  });

  test("conversions that would change the question are refused before the upstream", async (ctx) => {
    if (!ready(ctx)) return;
    const tsFrom = typesafe!.receivedRequests.length;
    const oaFrom = openai!.receivedRequests.length;

    const sid = await post("/v1/decisions", decisionsBody("dec-typesafe", { safety_identifier: "u1" }));
    expect(sid.status).toBe(400);
    expect(sid.body.error.message).toContain("safety_identifier");

    const single = await post("/v1/systemone", {
      model: "dec-openai",
      state: "x",
      questions: { pick: { type: "choice", criteria: { only: null } } },
    });
    expect(single.status).toBe(400);
    expect(single.body.error.message).toContain("at least 2");

    expect(typesafe!.receivedRequests.length).toBe(tsFrom);
    expect(openai!.receivedRequests.length).toBe(oaFrom);
  });

  test("Decisions images reach a System One upstream as named assets under the opt-in header", async (ctx) => {
    if (!ready(ctx)) return;
    const from = typesafe!.receivedRequests.length;
    const url = `http://localhost:${mediaPort}/cat`;
    const res = await post("/v1/decisions", imageDecisionsBody("dec-typesafe", url), CALLER, {
      "TypeSafe-Danger-Zone-Images": "true",
      "typesafe-danger-zone-experiments": "on",
    });

    expect(res.status).toBe(200);
    const call = onlyCallSince(typesafe!, from);
    // Each image stands in the state under its asset name; the repeated
    // GIF is one asset; the URL was downloaded and inlined; a GIF is sent
    // as it is, for the upstream to judge.
    expect(JSON.parse(call.body)).toEqual(imageSystemOneRequest("jev-latest"));
    expect(call.headers["typesafe-danger-zone-images"]).toBe("true");
    expect(call.headers["typesafe-danger-zone-experiments"]).toBe("on");
    expect(res.body.answers).toEqual([{ type: "predicate", name: "is_bug", probability: 0.92 }]);
  });

  test("Decisions images without the opt-in header are refused naming it", async (ctx) => {
    if (!ready(ctx)) return;
    const from = typesafe!.receivedRequests.length;
    const body = imageDecisionsBody("dec-typesafe", `data:image/png;base64,${GIF_B64}`);
    for (const headers of [{}, { "TypeSafe-Danger-Zone-Images": "false" }] as Record<string, string>[]) {
      const res = await post("/v1/decisions", body, CALLER, headers);
      expect(res.status).toBe(400);
      expect(res.body.error.type).toBe("invalid_request_error");
      expect(res.body.error.message).toContain("TypeSafe-Danger-Zone-Images: true");
    }
    expect(typesafe!.receivedRequests.length).toBe(from);

    // The Provider Key's own header opts in as well.
    const opted = await post("/v1/decisions", { ...body, model: "dec-typesafe-opted-in" });
    expect(opted.status).toBe(200);
    const call = onlyCallSince(typesafe!, from);
    expect(call.headers["typesafe-danger-zone-images"]).toBe("true");
    expect(Object.keys(JSON.parse(call.body).assets)).toEqual(["aisix_image_1", "aisix_image_2"]);
  });

  test("System One assets reach a System One upstream verbatim, with the opt-in header", async (ctx) => {
    if (!ready(ctx)) return;
    const from = typesafe!.receivedRequests.length;
    const sent = {
      model: "dec-typesafe",
      state: "photo",
      assets: { photo: { type: "image", format: "gif", data_base64: GIF_B64 } },
      questions: { is_bug: { type: "noul", instructions: "Cat?" } },
    };
    const res = await post("/v1/systemone", sent, CALLER, OPT_IN);

    expect(res.status).toBe(200);
    const call = onlyCallSince(typesafe!, from);
    expect(JSON.parse(call.body)).toEqual({ ...sent, model: "jev-latest" });
    expect(call.headers["typesafe-danger-zone-images"]).toBe("true");

    // Never to an OpenAI upstream, which does not speak the header.
    const oaFrom = openai!.receivedRequests.length;
    const dec = await post("/v1/decisions", decisionsBody("dec-openai"), CALLER, OPT_IN);
    expect(dec.status).toBe(200);
    expect(onlyCallSince(openai!, oaFrom).headers["typesafe-danger-zone-images"]).toBeUndefined();
  });

  test("a multipart System One request reaches the upstream as JSON with its assets inlined", async (ctx) => {
    if (!ready(ctx)) return;
    const from = typesafe!.receivedRequests.length;
    const request = {
      model: "dec-typesafe",
      state: "look at photo",
      assets: { photo: { type: "image", part: "file_1", format: "jpg" } },
      questions: { is_bug: { type: "noul", instructions: "Cat?" } },
    };
    const form = new FormData();
    form.append("request", JSON.stringify(request));
    form.append("file_1", new Blob([PNG_BYTES], { type: "application/octet-stream" }), "p.bin");
    const res = await post("/v1/systemone", form, CALLER, OPT_IN);

    expect(res.status).toBe(200);
    const call = onlyCallSince(typesafe!, from);
    expect(call.headers["content-type"]).toBe("application/json");
    // The format comes from the bytes, which are a PNG.
    expect(JSON.parse(call.body)).toEqual({
      ...request,
      model: "jev-latest",
      assets: {
        photo: { type: "image", format: "png", data_base64: PNG_BYTES.toString("base64") },
      },
    });

    const unmatched = new FormData();
    unmatched.append("request", JSON.stringify(request));
    unmatched.append("file_2", new Blob([PNG_BYTES]), "p.png");
    const bad = await post("/v1/systemone", unmatched, CALLER, OPT_IN);
    expect(bad.status).toBe(400);
    expect(bad.body.error.message).toContain("file_1");
    expect(typesafe!.receivedRequests.length).toBe(from + 1);
  });

  test("System One assets reach an OpenAI upstream as input_image parts where the state names them", async (ctx) => {
    if (!ready(ctx)) return;
    const from = openai!.receivedRequests.length;
    const res = await post("/v1/systemone", {
      model: "dec-openai",
      state: "before img_a and img_b, then img_a",
      assets: {
        img_a: { type: "image", format: "jpg", data_base64: "/9j/4A==" },
        img_b: { format: "gif", data_base64: GIF_B64 },
      },
      questions: { is_bug: { type: "noul", instructions: "Cat?" } },
    });

    expect(res.status).toBe(200);
    const sent = JSON.parse(onlyCallSince(openai!, from).body);
    const img = (url: string) => ({ type: "input_image", image_url: url });
    const text = (t: string) => ({ type: "input_text", text: t });
    expect(sent.input).toEqual([
      {
        role: "user",
        content: [
          text("before "),
          img("data:image/jpeg;base64,/9j/4A=="),
          text(" and "),
          img(`data:image/gif;base64,${GIF_B64}`),
          text(", then "),
          img("data:image/jpeg;base64,/9j/4A=="),
        ],
      },
    ]);

    // In an object state only string values name assets; keys stay text.
    const objFrom = openai!.receivedRequests.length;
    const obj = await post("/v1/systemone", {
      model: "dec-openai",
      state: { img_a: "img_a", note: "a cat" },
      assets: { img_a: { format: "png", data_base64: "iVBO" } },
      questions: { is_bug: { type: "noul", instructions: "Cat?" } },
    });
    expect(obj.status).toBe(200);
    expect(JSON.parse(onlyCallSince(openai!, objFrom).body).input).toEqual([
      {
        role: "user",
        content: [text('{"img_a":'), img("data:image/png;base64,iVBO"), text(',"note":"a cat"}')],
      },
    ]);

    const inQuestion = await post("/v1/systemone", {
      model: "dec-openai",
      state: "img_a",
      assets: { img_a: { format: "png", data_base64: "iVBO" } },
      questions: { is_bug: { type: "noul", instructions: "Is img_a a cat?" } },
    });
    expect(inQuestion.status).toBe(400);
    expect(inQuestion.body.error.message).toContain("img_a");
    const unreferenced = await post("/v1/systemone", {
      model: "dec-openai",
      state: "img_a",
      assets: {
        img_a: { format: "png", data_base64: "iVBO" },
        img_z: { format: "png", data_base64: "iVBO" },
      },
      questions: { is_bug: { type: "noul", instructions: "Cat?" } },
    });
    expect(unreferenced.status).toBe(400);
    expect(unreferenced.body.error.message).toContain("img_z");
    expect(openai!.receivedRequests.length).toBe(from + 2);
  });

  test("box questions and answers convert in both directions", async (ctx) => {
    if (!ready(ctx)) return;
    const tsFrom = typesafeBox!.receivedRequests.length;
    const boxQuestion = { type: "box", name: "mug", instructions: "the coffee mug" };
    const refused = await post("/v1/decisions", {
      model: "dec-typesafe-box",
      input: "a kitchen",
      questions: [boxQuestion],
    });
    expect(refused.status).toBe(400);
    expect(refused.body.error.message).toContain("TypeSafe-Danger-Zone-Images: true");

    const dec = await post(
      "/v1/decisions",
      { model: "dec-typesafe-box", input: "a kitchen", questions: [boxQuestion] },
      CALLER,
      OPT_IN,
    );
    expect(dec.status).toBe(200);
    expect(JSON.parse(onlyCallSince(typesafeBox!, tsFrom).body).questions).toEqual({
      mug: { type: "box", instructions: "the coffee mug" },
    });
    expect(dec.body.answers).toEqual([
      {
        type: "box",
        name: "mug",
        box: { top: 0.1, bottom: 0.5, left: 0.2, right: 0.6, unit: "ratio" },
        confidence: 0.8,
        found: 0.95,
      },
    ]);

    const oaFrom = openaiBox!.receivedRequests.length;
    const s1 = await post("/v1/systemone", {
      model: "dec-openai-box",
      state: "a kitchen",
      questions: { mug: { type: "box", instructions: { find: "the coffee mug" } } },
    });
    expect(s1.status).toBe(200);
    expect(JSON.parse(onlyCallSince(openaiBox!, oaFrom).body).questions).toEqual([
      { type: "box", name: "mug", instructions: '{"find":"the coffee mug"}' },
    ]);
    expect(s1.body.answers).toEqual({
      mug: { type: "box", box: { top: 0.1, bottom: 0.5, left: 0.2, right: 0.6 }, confidence: 0.7 },
    });
  });

  test("Microsoft Foundry and OpenRouter convert images exactly as TypeSafe does", async (ctx) => {
    if (!ready(ctx)) return;
    const url = `http://localhost:${mediaPort}/cat`;
    for (const [model, upstream, upstreamModel] of [
      ["dec-foundry", foundry!, "jev-foundry-deployment"],
      ["dec-openrouter", openrouter!, "typesafe/jev-1.13"],
    ] as const) {
      const from = upstream.receivedRequests.length;
      const res = await post("/v1/decisions", imageDecisionsBody(model, url), CALLER, OPT_IN);
      expect(res.status, model).toBe(200);
      const call = onlyCallSince(upstream, from);
      expect(JSON.parse(call.body)).toEqual(imageSystemOneRequest(upstreamModel));
      expect(call.headers["typesafe-danger-zone-images"]).toBe("true");
    }
  });

  test("Microsoft Foundry: derived endpoint, api-key auth, deployment as model", async (ctx) => {
    if (!ready(ctx)) return;
    const from = foundry!.receivedRequests.length;
    const res = await post("/v1/systemone", systemOneBody("dec-foundry"));

    expect(res.status).toBe(200);
    const call = onlyCallSince(foundry!, from);
    expect(call.path).toBe("/providers/microsoft/v1/systemone");
    expect(call.headers["api-key"]).toBe("foundry-resource-key");
    expect(call.headers["authorization"]).toBeUndefined();
    expect(JSON.parse(call.body).model).toBe("jev-foundry-deployment");
    expect(res.body.model).toBe("dec-foundry");
  });

  test("OpenRouter: its extra response fields are tolerated on both entries", async (ctx) => {
    if (!ready(ctx)) return;
    const from = openrouter!.receivedRequests.length;
    const s1 = await post("/v1/systemone", {
      model: "dec-openrouter",
      state: "x",
      questions: { is_bug: { type: "noul", instructions: "Bug?" } },
    });
    expect(s1.status).toBe(200);
    expect(s1.body).toEqual({ ...OPENROUTER_ANSWER, model: "dec-openrouter" });
    const call = onlyCallSince(openrouter!, from);
    expect(call.path).toBe("/api/v1/systemone");
    expect(call.headers["authorization"]).toBe("Bearer sk-or");

    const dec = await post("/v1/decisions", {
      model: "dec-openrouter",
      input: "x",
      questions: [{ type: "predicate", name: "is_bug", instructions: "Bug?" }],
    });
    expect(dec.status).toBe(200);
    expect(dec.body.answers).toEqual([{ type: "predicate", name: "is_bug", probability: 0.93 }]);
    expect(dec.body.usage.total_tokens).toBe(443);
  });

  test("a model group fails over a 5xx target to the next one", async (ctx) => {
    if (!ready(ctx)) return;
    const failFrom = failing!.receivedRequests.length;
    const okFrom = typesafe!.receivedRequests.length;
    const res = await post("/v1/systemone", systemOneBody("dec-group"));

    expect(res.status).toBe(200);
    expect(failing!.receivedRequests.length).toBeGreaterThan(failFrom);
    expect(typesafe!.receivedRequests.length).toBe(okFrom + 1);
    expect(res.body.model).toBe("dec-group");
  });

  test("a converted answer missing a field its type requires fails the whole request", async (ctx) => {
    if (!ready(ctx)) return;
    for (const [model, field] of [
      ["dec-no-confidence", "answers.team.confidence"],
      ["dec-no-probabilities", "answers.severity.probabilities"],
    ]) {
      const res = await post("/v1/decisions", decisionsBody(model));
      expect(res.status, model).toBe(502);
      expect(res.body.error.message).toContain("unexpected decision response");
      expect(res.body.error.message).toContain(field);
    }

    // The other direction: an OpenAI answer read for a System One caller.
    const res = await post("/v1/systemone", systemOneBody("dec-openai-no-confidence"));
    expect(res.status).toBe(502);
    expect(res.body.error.message).toContain("unexpected decision response");
    expect(res.body.error.message).toContain("answers[2].confidence");

    // An OpenAI-format response must report its usage.
    const noUsage = await post("/v1/systemone", systemOneBody("dec-openai-no-usage"));
    expect(noUsage.status).toBe(502);
    expect(noUsage.body.error.message).toContain("unexpected decision response");
    expect(noUsage.body.error.message).toContain("`usage`");
  });

  // The upstream already answered — and billed — the request, so an
  // incomplete answer is neither re-dispatched to another target nor
  // counted toward cooldown.
  test("a model group neither fails over an incomplete answer nor cools its target down", async (ctx) => {
    if (!ready(ctx)) return;
    const badFrom = noConfidence!.receivedRequests.length;
    const okFrom = typesafe!.receivedRequests.length;
    for (const attempt of [1, 2]) {
      const res = await post("/v1/decisions", decisionsBody("dec-incomplete-group"));
      expect(res.status, `attempt ${attempt}`).toBe(502);
      expect(res.body.error.message).toContain("unexpected decision response");
      expect(noConfidence!.receivedRequests.length).toBe(badFrom + attempt);
    }
    expect(typesafe!.receivedRequests.length).toBe(okFrom);
  });

  test("an absent answer and one of another question type are still refusals", async (ctx) => {
    if (!ready(ctx)) return;
    const res = await post("/v1/decisions", decisionsBody("dec-partial"));
    expect(res.status).toBe(200);
    expect(res.body.answers).toEqual([
      { type: "predicate", name: "is_bug", probability: 0.92 },
      { type: "refusal", name: "team" },
      { type: "refusal", name: "severity" },
    ]);
  });

  test("an upstream 4xx reaches the caller with the upstream's message", async (ctx) => {
    if (!ready(ctx)) return;
    const res = await post("/v1/systemone", systemOneBody("dec-rejecting"));
    expect(res.status).toBe(400);
    expect(res.body.error.message).toBe(
      "Noul question must have criteria or instructions: is_bug",
    );
  });

  test("unsupported kinds and providers are refused with a 400 that names them", async (ctx) => {
    if (!ready(ctx)) return;
    for (const [model, kind] of [
      ["dec-semantic", "a `semantic`"],
      ["dec-ensemble", "an `ensemble`"],
      ["dec-embedding", "an `embedding`"],
    ]) {
      for (const path of ["/v1/systemone", "/v1/decisions"]) {
        const res = await post(path, { model, state: "x", input: "x", questions: {} });
        expect(res.status, `${path} ${model}`).toBe(400);
        expect(res.body.error.type).toBe("invalid_request_error");
        expect(res.body.error.message).toBe(
          `request payload is invalid: model \`${model}\` is ${kind} model; ${path} serves direct and routing models only`,
        );
      }
    }

    const from = anthropic!.receivedRequests.length;
    const res = await post("/v1/decisions", decisionsBody("dec-anthropic"));
    expect(res.status).toBe(400);
    expect(res.body.error.type).toBe("invalid_request_error");
    expect(res.body.error.message).toContain("anthropic");
    expect(res.body.error.message).toContain("/v1/decisions");
    expect(anthropic!.receivedRequests.length).toBe(from);
  });

  test("the reported tokens are committed against the caller's TPM", async (ctx) => {
    if (!ready(ctx)) return;
    // 381 + 62 = 443 tokens against a 400-token minute: the first call is
    // admitted, and only a committed count can refuse the second.
    await awaitWindowHeadroom();
    const first = await post("/v1/systemone", systemOneBody("dec-typesafe"), TPM_CALLER);
    expect(first.status).toBe(200);
    const second = await post("/v1/systemone", systemOneBody("dec-typesafe"), TPM_CALLER);
    expect(second.status).toBe(429);
  });
});

describe("System One assets to an OpenAI upstream count against proxy.request_body_limit_bytes", () => {
  // Each reference to an asset writes its image again into the upstream
  // body. Two references to this asset fit the limit with the inbound body;
  // four take the request past it only because the inbound body counts too.
  const LIMIT = 8192;
  const ASSET = "A".repeat(2000);
  const LIMIT_CALLER = "sk-decisions-e2e-body-limit";
  let app: SpawnedApp | undefined;
  let openai: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    openai = await startOpenAiUpstream({ nonStreamBody: DECISIONS_ANSWER });
    app = await spawnApp({ requestBodyLimitBytes: LIMIT });
    const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "dec-limit-openai-pk",
      provider: "openai",
      api_key: "sk-openai",
      api_base: `${openai.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "dec-limit-openai",
      provider: "openai",
      model_name: "gpt-6-luna",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: createHash("sha256").update(LIMIT_CALLER).digest("hex"),
      allowed_models: ["dec-limit-openai"],
    });
    const probe = new ProxyClient(app.proxyUrl, LIMIT_CALLER);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await openai?.close();
  });

  const send = async (references: number) => {
    const res = await fetch(`${app!.proxyUrl}/v1/systemone`, {
      method: "POST",
      headers: { authorization: `Bearer ${LIMIT_CALLER}`, "content-type": "application/json" },
      body: JSON.stringify({
        model: "dec-limit-openai",
        state: Array(references).fill("img_a").join(" "),
        assets: { img_a: { format: "png", data_base64: ASSET } },
        questions: { is_bug: { type: "noul", instructions: "Cat?" } },
      }),
    });
    return { status: res.status, body: await res.json() };
  };

  test("a request within the limit is forwarded and one past it is a 413", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const ok = await send(2);
    expect(ok.status).toBe(200);
    expect(openai!.receivedRequests).toHaveLength(1);
    const content = JSON.parse(openai!.receivedRequests[0]!.body).input[0].content;
    expect(content.filter((p: { type: string }) => p.type === "input_image")).toHaveLength(2);

    const tooLarge = await send(4);
    expect(tooLarge.status).toBe(413);
    expect(tooLarge.body.error.message).toContain(`${LIMIT}`);
    expect(openai!.receivedRequests).toHaveLength(1);
  });
});
