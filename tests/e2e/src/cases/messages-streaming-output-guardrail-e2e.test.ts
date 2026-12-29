import { createHash } from "node:crypto";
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

// E2E: STREAMING /v1/messages runs output guardrails at end-of-stream
// (#448 #22). The Anthropic passthrough forwards bytes verbatim, so a
// blocked response is signalled with a terminal `error` event (mirroring
// /v1/chat/completions and the common streaming-guardrail pattern). We stream
// Anthropic SSE whose text_delta carries a forbidden token and require
// the response to end with an Anthropic-shape `error` event.

const CALLER = "sk-msgstream-gr-caller";
const HASH = createHash("sha256").update(CALLER).digest("hex");
const FORBIDDEN = "forbiddenstreamtoken";
const STREAM_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: { id: "msg_s", role: "assistant", content: [], model: "claude-3-5-haiku-20241022", stop_reason: null, usage: { input_tokens: 5, output_tokens: 1 } },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: `here is ${FORBIDDEN} in the stream` } }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 12 } }),
  JSON.stringify({ type: "message_stop" }),
];

describe("streaming /v1/messages output guardrail (#448)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let refusing: OpenAiUpstream | undefined;
  let moderation: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream({ streamEvents: STREAM_EVENTS, eventDelayMs: 2 });
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "msgstream-gr-pk",
      api_key: "sk-anth-mock",
      api_base: upstream.baseUrl,
    });
    const native = await seed.createModel({
      display_name: "msgstream-gr",
      provider: "anthropic",
      model_name: "claude-3-5-haiku-20241022",
      provider_key_id: pk.id,
    });
    // A Chat upstream streams a refusal beside its content; the client reads
    // it as answer text.
    refusing = await startOpenAiUpstream({
      streamEvents: [
        ...["I cannot repeat forbidden", "streamtoken here."].map((refusal) => ({ refusal })), {},
      ].map((delta, i) => JSON.stringify({
        id: "chatcmpl-r", object: "chat.completion.chunk", created: 1, model: "gpt-4o",
        choices: [{ index: 0, delta, finish_reason: i === 2 ? "stop" : null }],
      })).concat("[DONE]"),
    });
    const chatPk = await seed.createProviderKey({ display_name: "msgstream-refusal-pk", api_key: "sk-mock", api_base: `${refusing.baseUrl}/v1` });
    const model = await seed.createModel({ display_name: "msgstream-refusal", provider: "openai", model_name: "gpt-4o", provider_key_id: chatPk.id });
    moderation = await startOpenAiUpstream({ nonStreamBody: { results: [{ flagged: true, categories: { violence: true }, category_scores: { violence: 1 } }] } });
    const row = await seed.createGuardrail(
      { name: "msgstream-refusal", kind: "openai_moderation", enabled: true, hook_point: "output", stream_processing_mode: "buffer_full", api_key: "sk-mod", endpoint: moderation.baseUrl },
      { attach: false },
    );
    await seed.attachGuardrailToModel(row.id, model.id);
    await seed.createApiKey({ key_hash: HASH, allowed_models: ["msgstream-gr", "msgstream-refusal"] });
    await seed.createGuardrail({
      name: "msgstream-gr-output-keyword",
      enabled: true,
      hook_point: "output",
      kind: "keyword",
      patterns: [{ kind: "literal", value: FORBIDDEN }],
    }, { attach: false }).then((row) => seed!.attachGuardrailToModel(row.id, native.id));
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await Promise.all([refusing?.close(), moderation?.close()]);
  });

  const stream = (model = "msgstream-gr") =>
    fetch(`${app!.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-api-key": CALLER },
      body: JSON.stringify({
        model,
        max_tokens: 64,
        stream: true,
        messages: [{ role: "user", content: "go" }],
      }),
    });

  test("a forbidden streamed response ends with an anthropic-shape error event", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }
    await waitConfigPropagation(async () => {
      const r = await stream();
      const b = await r.text();
      return b.includes("event: error");
    });

    const res = await stream();
    expect(res.status).toBe(200); // stream starts 200; the block is in-band
    const body = await res.text();
    // #932 / #466-class: keyword output guardrails carry the BufferFull
    // hold-back policy, so /v1/messages streaming now withholds the whole
    // response until it scans clean — the matched content must NOT reach
    // the wire (pre-fix it was forwarded verbatim before the error frame).
    expect(body, "hold-back keeps the matched content off the wire").not.toContain(FORBIDDEN);
    // The terminal frame carries `error.type = "invalid_request_error"` —
    // the same value the HTTP 422 half of this endpoint renders. Anthropic's
    // `error.type` is a closed enum with no `content_filter` member, so the
    // two halves had been disagreeing and the SDK's typed parse rejected the
    // streaming one. The refusal is named by `error.code` instead
    // (AISIX-Cloud#726).
    expect(body, "stream must end with an SSE error event").toContain("event: error");
    const frame = body.slice(body.lastIndexOf("event: error"));
    const payload = JSON.parse(
      frame.slice(frame.indexOf("data: ") + "data: ".length, frame.indexOf("\n\n")),
    ) as { type: string; error: { type: string; code?: string; message: string } };
    expect(payload.type).toBe("error");
    expect(payload.error.type).toBe("invalid_request_error");
    expect(payload.error.code).toBe("content_filter");
  });

  test("a refusal held back from the client is moderated like any answer", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }
    await waitConfigPropagation(async () => (await stream()).text().then((b) => b.includes("event: error")));
    const body = await (await stream("msgstream-refusal")).text();
    expect(moderation!.receivedRequests.at(-1)?.body).toContain(`I cannot repeat ${FORBIDDEN} here.`);
    expect(body).toContain("event: error");
    expect(body).not.toContain("I cannot");
  });
});
