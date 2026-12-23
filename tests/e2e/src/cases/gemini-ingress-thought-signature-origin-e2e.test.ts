// The Gemini `generateContent` ingress hands every thought signature to the
// client tagged with the provider key that issued it, and a replayed
// signature goes back only to that key: Gemini backends refuse each other's
// signatures (AI Studio and Vertex AI answer 400), and accept Google's
// placeholder. Covered on the native route (the client's body relayed to a
// Gemini API key) and the bridged one (a Chat Completions key), unary and
// streamed. No upstream ever receives a tagged value.
import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, afterEach, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, PLACEHOLDER_THOUGHT_SIGNATURE, ProxyClient, SeedClient, spawnApp,
  TAGGED_THOUGHT_SIGNATURE_PREFIX, taggedThoughtSignature, waitConfigPropagation, type SpawnedApp,
} from "../harness/index.js";

const CALLER = "gemini-signature-origin-caller";
const THOUGHT_SIG = Buffer.from("native-thought").toString("base64");
const TEXT_SIG = Buffer.from("native-text").toString("base64");
const CALL_SIG = Buffer.from("native-call").toString("base64");
const CHAT_SIG = Buffer.from("chat-call").toString("base64");
const UNTAGGED_SIG = Buffer.from("from-elsewhere").toString("base64");

const TOOLS = [{ functionDeclarations: [{ name: "weather", parameters: {
  type: "OBJECT", properties: { city: { type: "STRING" } } } }] }];
const ASK = { role: "user", parts: [{ text: "Weather in Paris and Rome?" }] };
const NATIVE_PARTS = [
  { thought: true, text: "Plan", thoughtSignature: THOUGHT_SIG },
  { text: "Checking.", thoughtSignature: TEXT_SIG },
  { functionCall: { name: "weather", args: { city: "Paris" } }, thoughtSignature: CALL_SIG },
  { functionCall: { name: "weather", args: { city: "Rome" } } },
];
const RESULTS = { role: "user", parts: [
  { functionResponse: { name: "weather", response: { c: 20 } } },
  { functionResponse: { name: "weather", response: { c: 25 } } },
] };
const CHAT_CALL = { id: "up-1", type: "function", function: { name: "weather", arguments: '{"city":"Paris"}' },
  extra_content: { google: { thought_signature: CHAT_SIG } } };

const RELAYED_CALL = { id: `up-1__thought__${Buffer.from("chat-call").toString("base64url")}`, type: "function",
  function: { name: "weather", arguments: '{"city":"Paris"}' },
  provider_specific_fields: { thought_signature: CHAT_SIG } };

type Received = { path: string; raw: string; body: any };

describe("Gemini ingress thought-signature origin", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server;
  const received: Received[] = [];
  const keyIds: Record<string, string> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    if (!(await etcd.ping())) return;
    upstream = createServer(async (req, res) => {
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(chunk);
      const raw = Buffer.concat(chunks).toString();
      const body = JSON.parse(raw);
      const path = req.url!;
      received.push({ path, raw, body });
      if (path.startsWith("/fail/")) {
        res.writeHead(503, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { code: 503, status: "UNAVAILABLE", message: "try another key" } }));
        return;
      }
      if (path.includes(":countTokens")) {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ totalTokens: 7 }));
        return;
      }
      if (path.startsWith("/native/")) {
        const answered = body.contents.some((t: any) => t.parts.some((p: any) => p.functionResponse));
        const parts = answered ? [{ text: "Sunny." }] : NATIVE_PARTS;
        if (path.includes(":streamGenerateContent")) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          const frames = answered
            ? [{ candidates: [{ index: 0, content: { role: "model", parts }, finishReason: "STOP" }] }]
            : [
              { candidates: [{ index: 0, content: { role: "model", parts: parts.slice(0, 2) } }] },
              { candidates: [{ index: 0, content: { role: "model", parts: parts.slice(2) }, finishReason: "STOP" }] },
            ];
          for (const frame of frames) res.write(`data: ${JSON.stringify(frame)}\n\n`);
          res.end();
          return;
        }
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ candidates: [{ index: 0, content: { role: "model", parts }, finishReason: "STOP" }] }));
        return;
      }
      const answered = body.messages.some((m: any) => m.role === "tool");
      // An upstream that already carries the signature in its call id.
      const call = path.startsWith("/relay/") ? RELAYED_CALL : CHAT_CALL;
      const meta = { id: "chatcmpl-1", model: "gemini-upstream", created: 1 };
      if (body.stream) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        const event = (delta: object, finish_reason: string | null = null) => res.write(`data: ${JSON.stringify({
          ...meta, object: "chat.completion.chunk", choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
        if (answered) {
          event({ role: "assistant", content: "Sunny." }, "stop");
        } else {
          event({ role: "assistant", tool_calls: [{ ...call, index: 0 }] });
          event({}, "tool_calls");
        }
        res.end("data: [DONE]\n\n");
        return;
      }
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ...meta, object: "chat.completion", choices: [{ index: 0,
        message: answered ? { role: "assistant", content: "Sunny." }
          : { role: "assistant", content: null, tool_calls: [call] },
        finish_reason: answered ? "stop" : "tool_calls" }] }));
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((r) => upstream.listen(0, "127.0.0.1", r));
    const base = `http://127.0.0.1:${(upstream.address() as AddressInfo).port}`;
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const alias of ["native-a", "native-a2", "native-down", "chat-b", "chat-b2", "relay"]) {
      const native = alias.startsWith("native");
      const root = alias === "native-down" ? "fail" : native ? "native" : alias === "relay" ? "relay" : "chat";
      const pk = await seed.createProviderKey({
        display_name: alias, api_key: "upstream-key",
        ...(native
          ? { api_base: `${base}/${root}/v1beta`, apis: { gemini: {} } }
          : { api_base: `${base}/${root}/v1` }),
      });
      keyIds[alias] = pk.id;
      if (alias === "native-a" || alias === "native-a2") {
        await seed.createPassthroughRoute({ name: `${alias}-route`, path_prefix: `/${alias}-route`,
          target_url: `${base}/native/v1beta`, provider_key_id: pk.id });
      }
      await seed.createModel({ display_name: alias, provider: "openai", provider_key_id: pk.id, model_name: "gemini-upstream" });
    }
    await seed.createModel({ display_name: "failover",
      routing: { strategy: "failover", targets: [{ model: "native-down" }, { model: "native-a" }] } });
    await seed.createApiKey({ key_hash: createHash("sha256").update(CALLER).digest("hex"),
      allowed_models: [...Object.keys(keyIds), "failover"], allowed_routes: ["*"] });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterEach(() => {
    for (const { path, raw } of received) {
      expect(raw, `a tagged signature reached ${path}`).not.toContain(TAGGED_THOUGHT_SIGNATURE_PREFIX);
    }
  });

  afterAll(async () => {
    await app?.exit();
    if (upstream) await new Promise<void>((r) => upstream.close(() => r()));
  });

  async function generate(alias: string, contents: unknown[], stream = false): Promise<any[]> {
    const method = stream ? "streamGenerateContent?alt=sse" : "generateContent";
    const res = await fetch(`${app!.proxyUrl}/v1beta/models/${alias}:${method}`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-goog-api-key": CALLER },
      body: JSON.stringify({ contents, tools: TOOLS }),
    });
    expect(res.status).toBe(200);
    if (!stream) return (await res.json()).candidates[0].content.parts;
    const wire = await res.text();
    return wire.split("\n").filter((l) => l.startsWith("data:"))
      .flatMap((l) => JSON.parse(l.slice(5)).candidates?.flatMap((c: any) => c.content?.parts ?? []) ?? []);
  }

  /** The model turn the upstream received last, as Gemini parts. */
  function lastNativeTurn(): any[] {
    const last = received.at(-1)!;
    expect(last.path).toMatch(/^\/native\//);
    return last.body.contents.find((t: any) => t.role === "model").parts;
  }

  /** The assistant tool calls the Chat Completions upstream received last. */
  function lastChatCalls(): any[] {
    const last = received.at(-1)!;
    expect(last.path).toMatch(/^\/(chat|relay)\/v1\/chat\/completions$/);
    return last.body.messages.find((m: any) => m.tool_calls).tool_calls;
  }

  const signatures = (parts: any[]) => parts.map((p) => p.thoughtSignature);

  for (const stream of [false, true]) {
    const mode = stream ? "streamed" : "unary";

    test(`native ${mode}: every signature is tagged, restored on its key, replaced on another`, async (ctx) => {
      if (!app) return ctx.skip();
      const parts = await generate("native-a", [ASK], stream);
      const tag = (s: string) => taggedThoughtSignature(s, keyIds["native-a"]);
      expect(signatures(parts)).toEqual([tag(THOUGHT_SIG), tag(TEXT_SIG), tag(CALL_SIG), undefined]);
      const history = [ASK, { role: "model", parts }, RESULTS];

      await generate("native-a", history, stream);
      expect(signatures(lastNativeTurn())).toEqual([THOUGHT_SIG, TEXT_SIG, CALL_SIG, undefined]);

      await generate("native-a2", history, stream);
      expect(signatures(lastNativeTurn())).toEqual([undefined, undefined, PLACEHOLDER_THOUGHT_SIGNATURE, undefined]);

      await generate("chat-b", history, stream);
      const calls = lastChatCalls();
      expect(calls[0].extra_content).toEqual({ google: { thought_signature: PLACEHOLDER_THOUGHT_SIGNATURE } });
      expect(calls[1].extra_content).toBeUndefined();
    });

    test(`bridged ${mode}: the signature is tagged, restored on its key, replaced on another`, async (ctx) => {
      if (!app) return ctx.skip();
      const parts = (await generate("chat-b", [ASK], stream)).filter((p) => p.functionCall);
      expect(parts).toEqual([{
        functionCall: { id: "up-1", name: "weather", args: { city: "Paris" } },
        thoughtSignature: taggedThoughtSignature(CHAT_SIG, keyIds["chat-b"]),
      }]);
      const history = [ASK, { role: "model", parts }, { role: "user", parts: [RESULTS.parts[0]] }];

      await generate("chat-b", history, stream);
      expect(lastChatCalls()[0].extra_content).toEqual({ google: { thought_signature: CHAT_SIG } });

      await generate("chat-b2", history, stream);
      expect(lastChatCalls()[0].extra_content).toEqual({ google: { thought_signature: PLACEHOLDER_THOUGHT_SIGNATURE } });

      await generate("native-a", history, stream);
      expect(signatures(lastNativeTurn())).toEqual([PLACEHOLDER_THOUGHT_SIGNATURE]);
    });
  }

  for (const stream of [false, true]) {
    test(`bridged ${stream ? "streamed" : "unary"}: a signature the upstream carried in its call id is tagged with the answering key`, async (ctx) => {
      if (!app) return ctx.skip();
      const parts = (await generate("relay", [ASK], stream)).filter((p) => p.functionCall);
      expect(parts).toEqual([{
        functionCall: { id: "up-1", name: "weather", args: { city: "Paris" } },
        thoughtSignature: taggedThoughtSignature(CHAT_SIG, keyIds.relay),
      }]);
      const history = [ASK, { role: "model", parts }, { role: "user", parts: [RESULTS.parts[0]] }];
      await generate("relay", history, stream);
      expect(lastChatCalls()[0].extra_content).toEqual({ google: { thought_signature: CHAT_SIG } });
    });
  }

  test("each failover attempt gets what its own key accepts", async (ctx) => {
    if (!app) return ctx.skip();
    const attemptsFor = async (issuer: string) => {
      const parts = await generate(issuer, [ASK]);
      const before = received.length;
      await generate("failover", [ASK, { role: "model", parts }, RESULTS]);
      return received.slice(before).map((r) => ({
        path: r.path.split("/")[1],
        signatures: signatures(r.body.contents.find((t: any) => t.role === "model").parts),
      }));
    };
    // Issued by a key outside the group: every attempt gets the placeholder.
    expect(await attemptsFor("native-a2")).toEqual([
      { path: "fail", signatures: [undefined, undefined, PLACEHOLDER_THOUGHT_SIGNATURE, undefined] },
      { path: "native", signatures: [undefined, undefined, PLACEHOLDER_THOUGHT_SIGNATURE, undefined] },
    ]);
    // Issued by a member's key: that member is tried first, with the originals.
    expect(await attemptsFor("native-a")).toEqual([
      { path: "native", signatures: [THOUGHT_SIG, TEXT_SIG, CALL_SIG, undefined] },
    ]);
  });

  async function countTokens(route: string, body: string) {
    const res = await fetch(`${app!.proxyUrl}/${route}/models/gemini-upstream:countTokens`, {
      method: "POST", headers: { "content-type": "application/json", authorization: `Bearer ${CALLER}` }, body,
    });
    expect(res.status, await res.clone().text()).toBe(200);
    expect(received.at(-1)!.path).toBe("/native/v1beta/models/gemini-upstream:countTokens");
    return received.at(-1)!;
  }

  test("a passthrough route resolves tagged signatures for its own provider key", async (ctx) => {
    if (!app) return ctx.skip();
    const parts = await generate("native-a", [ASK]);
    const history = [ASK, { role: "model", parts }, RESULTS];
    const modelTurn = (body: any) => body.contents.find((t: any) => t.role === "model").parts;

    const same = await countTokens("native-a-route", JSON.stringify({ contents: history }));
    expect(signatures(modelTurn(same.body))).toEqual([THOUGHT_SIG, TEXT_SIG, CALL_SIG, undefined]);

    const other = await countTokens("native-a2-route", JSON.stringify({ contents: history }));
    expect(signatures(modelTurn(other.body))).toEqual([undefined, undefined, PLACEHOLDER_THOUGHT_SIGNATURE, undefined]);

    const nested = await countTokens("native-a2-route",
      JSON.stringify({ generateContentRequest: { model: "models/gemini-upstream", contents: history } }));
    expect(signatures(modelTurn(nested.body.generateContentRequest)))
      .toEqual([undefined, undefined, PLACEHOLDER_THOUGHT_SIGNATURE, undefined]);
  });

  test("a passthrough route relays a body without tagged signatures byte for byte", async (ctx) => {
    if (!app) return ctx.skip();
    const body = `{ "contents" : [ ${JSON.stringify(ASK)}, {"role":"model","parts":[{"text":"x","thoughtSignature":"${UNTAGGED_SIG}"}]} ] }`;
    expect((await countTokens("native-a2-route", body)).raw).toBe(body);
  });

  test("an untagged signature is replayed as it is to every key", async (ctx) => {
    if (!app) return ctx.skip();
    const history = [ASK, { role: "model", parts: [
      { text: "Checking.", thoughtSignature: UNTAGGED_SIG },
      { functionCall: { name: "weather", args: { city: "Paris" } }, thoughtSignature: UNTAGGED_SIG },
    ] }, { role: "user", parts: [RESULTS.parts[0]] }];
    await generate("native-a", history);
    expect(signatures(lastNativeTurn())).toEqual([UNTAGGED_SIG, UNTAGGED_SIG]);
    await generate("chat-b", history);
    expect(lastChatCalls()[0].extra_content).toEqual({ google: { thought_signature: UNTAGGED_SIG } });
  });

  test("a tagged signature an SDK sent back URL-safe still resolves", async (ctx) => {
    if (!app) return ctx.skip();
    const urlSafe = Buffer.from(taggedThoughtSignature(CALL_SIG, keyIds["native-a"]), "base64").toString("base64url");
    const history = [ASK, { role: "model", parts: [
      { functionCall: { name: "weather", args: { city: "Paris" } }, thoughtSignature: urlSafe },
    ] }, { role: "user", parts: [RESULTS.parts[0]] }];
    await generate("native-a", history);
    expect(signatures(lastNativeTurn())).toEqual([CALL_SIG]);
    await generate("chat-b", history);
    expect(lastChatCalls()[0].extra_content).toEqual({ google: { thought_signature: PLACEHOLDER_THOUGHT_SIGNATURE } });
  });
});
