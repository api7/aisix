import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: non-streaming /v1/messages runs OUTPUT guardrails (#448 #22).
// Pre-fix the /v1/messages response was returned without any output
// check. Here a cross-provider /v1/messages request (Anthropic protocol →
// OpenAI bridge) gets the mock's canned "mock reply"; an output guardrail
// blocking the literal "reply" must reject the response rather than
// return it.

const CALLER = "sk-msgout-gr-caller";
const HASH = createHash("sha256").update(CALLER).digest("hex");
const LOGSTORE = "msgout-gr";

describe("/v1/messages output guardrail (#448)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let anthropic: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    sls = await startMockSls();
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "chatcmpl-msgout",
        object: "chat.completion",
        created: 1_700_000_000,
        model: "gpt-4o-mini",
        choices: [
          { index: 0, message: { role: "assistant", content: "mock reply" }, finish_reason: "stop" },
        ],
        usage: { prompt_tokens: 21, completion_tokens: 9, total_tokens: 30 },
      },
    });
    anthropic = await startOpenAiUpstream({
      nonStreamBody: {
        id: "msg_msgout",
        type: "message",
        role: "assistant",
        model: "claude-haiku-4-5",
        content: [{ type: "text", text: "mock reply" }],
        stop_reason: "end_turn",
        usage: { input_tokens: 21, output_tokens: 9 },
      },
    });
    app = await spawnApp({
      extraEnv: { SLS_CRED_MOCK_AK_ID: "mock-ak", SLS_CRED_MOCK_AK_SECRET: "mock-secret" },
    });
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "msgout-gr-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aisix-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: "mock",
      content_mode: "full",
    });
    const nativePk = await seed.createProviderKey({
      display_name: "msgout-gr-native-pk",
      api_key: "sk-mock",
      api_base: anthropic.baseUrl,
    });
    await seed.createModel({
      display_name: "msgout-gr-native",
      provider: "anthropic",
      model_name: "claude-haiku-4-5",
      provider_key_id: nativePk.id,
    });
    const pk = await seed.createProviderKey({
      display_name: "msgout-gr-pk",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    // OpenAI-provider model → /v1/messages takes the cross-provider path
    // (Anthropic protocol translated to the OpenAI bridge).
    await seed.createModel({
      display_name: "msgout-gr",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({ key_hash: HASH, allowed_models: ["msgout-gr", "msgout-gr-native"] });
    await seed.createGuardrail({
      name: "msgout-gr-output-keyword",
      enabled: true,
      hook_point: "output",
      kind: "keyword",
      patterns: [{ kind: "literal", value: "reply" }],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await anthropic?.close();
    await sls?.close();
  });

  const messages = (content: string, model = "msgout-gr") =>
    fetch(`${app!.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-api-key": CALLER },
      body: JSON.stringify({
        model,
        max_tokens: 64,
        messages: [{ role: "user", content }],
      }),
    });

  test("a forbidden response is blocked on /v1/messages (non-streaming)", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }
    // The mock always replies "mock reply", so once the output guardrail
    // is live every /v1/messages call is blocked. Gate specifically on the
    // guardrail block (422), not any 4xx, so transient propagation errors
    // don't satisfy the gate.
    await waitConfigPropagation(async () => (await messages("ready-probe")).status === 422);

    const res = await messages("anything at all");
    // ContentFiltered → 422; on the Anthropic /v1/messages envelope a 422
    // maps to error.type "invalid_request_error" (not OpenAI's
    // "content_filter") — see error.rs anthropic_error_type.
    expect(res.status, "output guardrail must block the forbidden reply").toBe(422);
    const json = (await res.json()) as { type?: string; error?: { type?: string; message?: string } };
    expect(json.type).toBe("error");
    expect(json.error?.type).toBe("invalid_request_error");
    expect(json.error?.message ?? "").toContain("content policy");
  });

  for (const model of ["msgout-gr", "msgout-gr-native"]) {
    test(`a blocked ${model} answer is recorded with the tokens the upstream billed`, async (ctx) => {
      if (!etcdReachable || !app || !sls) {
        ctx.skip();
        return;
      }
      await waitConfigPropagation(async () => (await messages("ready-probe", model)).status === 422);
      const marker = `billed-${model}-marker`;
      const res = await messages(marker, model);
      expect(res.status).toBe(422);

      const row = await waitForSlsLog(
        sls,
        LOGSTORE,
        (l) => [...l.values()].some((v) => v.includes(marker)),
        "the blocked request's usage row",
      );
      expect(row.get("status_code")).toBe("422");
      expect(row.get("guardrail_blocked")).toBe("true");
      expect(row.get("error_class")).toBe("content_filter");
      expect(row.get("prompt_tokens")).toBe("21");
      expect(row.get("completion_tokens")).toBe("9");
      expect(row.get("requested_model")).toBe(model);
      // The refusal is what the caller received; the refused answer is not.
      expect(row.get("response")).toContain("content policy");
      expect([...row.values()].join("\n")).not.toContain("mock reply");
    });
  }
});
