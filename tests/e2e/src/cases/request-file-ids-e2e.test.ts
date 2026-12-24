// Files uploaded through the gateway, referenced from a model request.
//
// `/v1/files` hands out ids sealed for the uploading key, which no provider
// knows. Wherever a chat or Responses request names a file, the owner's id
// becomes the provider's own before the request leaves; someone else's is
// refused as the Files API refuses it, and any other id goes as sent.
import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  signedJobId,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const OWNER = "sk-file-ref-owner";
const MATE = "sk-file-ref-mate";
const OTHER = "sk-file-ref-other";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

describe("file ids in chat and Responses requests", () => {
  let app: SpawnedApp | undefined;
  let chat: OpenAiUpstream | undefined;
  let failing: OpenAiUpstream | undefined;
  let etcdReachable = false;
  let ownerKeyId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    chat = await startOpenAiUpstream({
      nonStreamBody: {
        id: "x",
        object: "response",
        status: "completed",
        model: "gpt-4o",
        output: [],
        choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
      },
    });
    failing = await startOpenAiUpstream({ status: 503, errorBody: { error: { message: "down" } } });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    for (const [name, upstream] of [
      ["file-ref", chat],
      ["file-ref-down", failing],
    ] as const) {
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        api_key: "sk-up",
        api_base: `${upstream.baseUrl}/v1`,
      });
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o",
        provider_key_id: pk.id,
      });
    }
    await seed.createModel({
      display_name: "file-ref-group",
      routing: {
        strategy: "failover",
        targets: [{ model: "file-ref-down" }, { model: "file-ref" }],
        max_fallbacks: 1,
      },
    });
    ownerKeyId = (
      await seed.createApiKey({ key_hash: sha256(OWNER), allowed_models: ["*"], team_id: "team-1" })
    ).id;
    await seed.createApiKey({ key_hash: sha256(MATE), allowed_models: ["*"], team_id: "team-1" });
    await seed.createApiKey({ key_hash: sha256(OTHER), allowed_models: ["*"], team_id: "team-2" });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${OTHER}` } });
      await res.arrayBuffer();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await chat?.close();
    await failing?.close();
  });

  const sealed = (raw: string) => signedJobId(raw, "file-ref", ownerKeyId, "team-1");
  const post = (key: string, path: string, body: unknown) =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });

  /** Each place a request can name a file, with `id` naming a file there. */
  const requests: [string, string, (id: (raw: string) => string) => Record<string, unknown>][] = [
    [
      "chat file parts",
      "/v1/chat/completions",
      (id) => ({
        messages: [
          { role: "user", content: [{ type: "file", file: { file_id: id("file-1") } }] },
          { role: "assistant", content: "seen" },
          {
            role: "user",
            content: [
              { type: "text", text: "and" },
              { type: "file", file: { file_id: id("file-2") } },
            ],
          },
        ],
      }),
    ],
    [
      "Responses input items",
      "/v1/responses",
      (id) => ({
        input: [
          {
            role: "user",
            content: [
              { type: "input_file", file_id: id("file-1") },
              { type: "input_image", file_id: id("file-2"), detail: "auto" },
            ],
          },
          { type: "function_call", call_id: "c1", name: "f", arguments: "{}" },
          {
            type: "function_call_output",
            call_id: "c1",
            output: [{ type: "input_file", file_id: id("file-3") }],
          },
        ],
      }),
    ],
    [
      "Responses tool containers",
      "/v1/responses",
      (id) => ({
        input: "hi",
        tools: [{ type: "code_interpreter", container: { type: "auto", file_ids: [id("file-1"), "file-raw"] } }],
      }),
    ],
  ];

  for (const [name, path, build] of requests) {
    test(`${name}: the owner's id reaches the provider as its own, another key's is refused`, async (ctx) => {
      if (!etcdReachable || !chat || !failing) return ctx.skip();
      for (const key of [OWNER, MATE]) {
        const res = await post(key, path, { model: "file-ref", ...build(sealed) });
        expect(res.status, await res.text()).toBe(200);
        expect(JSON.parse(chat.receivedRequests.at(-1)!.body)).toMatchObject(build((raw) => raw));
      }

      const before = chat.receivedRequests.length;
      const refused = await post(OTHER, path, { model: "file-ref", ...build(sealed) });
      expect(refused.status).toBe(404);
      expect(((await refused.json()) as any).error).toEqual({
        message: `No such object: ${sealed("file-1")}`,
        type: "invalid_request_error",
        code: "not_found",
      });
      expect(chat.receivedRequests.length).toBe(before);

      // An id the gateway did not issue is the provider's to judge.
      const raw = await post(OTHER, path, { model: "file-ref", ...build((id) => id) });
      expect(raw.status).toBe(200);
      expect(JSON.parse(chat.receivedRequests.at(-1)!.body)).toMatchObject(build((id) => id));
    });

    test(`${name}: every attempt sends the provider's id`, async (ctx) => {
      if (!etcdReachable || !chat || !failing) return ctx.skip();
      const res = await post(OWNER, path, { model: "file-ref-group", ...build(sealed) });
      expect(res.status, await res.text()).toBe(200);
      for (const upstream of [failing, chat]) {
        expect(JSON.parse(upstream.receivedRequests.at(-1)!.body)).toMatchObject(build((raw) => raw));
      }
    });
  }
});
