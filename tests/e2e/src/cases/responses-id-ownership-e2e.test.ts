// A response id belongs to the API key it was handed to.
//
// `/v1/responses` returns the id of a response the provider stores, and that
// id is all it takes to continue the conversation, read it or delete it. The
// gateway therefore seals the id for the calling key: that key and its team
// can use it anywhere an id is taken — `previous_response_id` on
// `/v1/responses` and `/v1/responses/input_tokens`, the body and the path of
// a passthrough route — and to anyone else it reads as a response that does
// not exist. The provider only ever sees its own ids. An id that was never
// sealed (handed out before, or by the provider directly) still works, and
// without a signing key nothing is sealed.
import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  openResponseId,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

const CALLERS = {
  a: { plaintext: "sk-resp-own-a", team: "team-1" },
  b: { plaintext: "sk-resp-own-b", team: "team-1" },
  c: { plaintext: "sk-resp-own-c", team: null },
  d: { plaintext: "sk-resp-own-d", team: "team-2" },
} as const;
type Caller = keyof typeof CALLERS;

/** An upstream that stores the responses of each account, as OpenAI does. */
class ResponsesUpstream {
  readonly received: { method: string; path: string; body: any; raw: string }[] = [];
  private readonly stored = new Map<string, string>();
  private seq = 0;
  private constructor(private readonly server: Server) {}

  static async start(): Promise<ResponsesUpstream> {
    let self: ResponsesUpstream | undefined;
    const server = createServer((req, res) => {
      void self!.answer(req).then(({ status, body, sse }) => {
        res.writeHead(status, { "content-type": sse ? "text/event-stream" : "application/json" });
        res.end(sse ?? JSON.stringify(body));
      });
    });
    server.keepAliveTimeout = 120_000;
    server.headersTimeout = 125_000;
    self = new ResponsesUpstream(server);
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    return self;
  }

  get baseUrl(): string {
    return `http://127.0.0.1:${(this.server.address() as AddressInfo).port}/v1`;
  }

  close(): Promise<void> {
    return new Promise((r) => this.server.close(() => r()));
  }

  private async answer(req: IncomingMessage): Promise<{ status: number; body?: unknown; sse?: string }> {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const account = (req.headers.authorization ?? "").replace(/^Bearer /, "");
    const path = (req.url ?? "/").split("?")[0];
    const body = raw ? JSON.parse(raw) : {};
    this.received.push({ method: req.method ?? "GET", path, body, raw });

    const unknown = (id: string) => ({
      status: 404,
      body: {
        error: {
          message: `Previous response with id '${id}' not found.`,
          type: "invalid_request_error",
          param: "previous_response_id",
          code: "previous_response_not_found",
        },
      },
    });
    const previous = body.previous_response_id;
    if (previous && this.stored.get(previous) !== account) return unknown(previous);

    if (path === "/v1/responses/input_tokens") {
      return { status: 200, body: { object: "response.input_tokens", input_tokens: 7 } };
    }
    if (req.method === "POST" && path === "/v1/responses") {
      const id = `resp_${account}_${++this.seq}`;
      this.stored.set(id, account);
      const response = (status: string) => ({
        id,
        object: "response",
        created_at: 1,
        status,
        model: body.model,
        previous_response_id: previous ?? null,
        output:
          status === "completed"
            ? [
                {
                  id: "msg_1",
                  type: "message",
                  role: "assistant",
                  status: "completed",
                  content: [{ type: "output_text", text: "hello", annotations: [] }],
                },
              ]
            : [],
        usage: status === "completed" ? { input_tokens: 3, output_tokens: 1, total_tokens: 4 } : null,
      });
      if (!body.stream) return { status: 200, body: response("completed") };
      const event = (type: string, extra: Record<string, unknown>) =>
        `event: ${type}\ndata: ${JSON.stringify({ type, ...extra })}\n\n`;
      return {
        status: 200,
        sse:
          event("response.created", { response: response("in_progress") }) +
          event("response.in_progress", { response: response("in_progress") }) +
          event("response.output_text.delta", { item_id: "msg_1", output_index: 0, content_index: 0, delta: "hello" }) +
          event("response.completed", { response: response("completed") }),
      };
    }
    // /v1/responses/{id}, /cancel, /input_items
    const [, , , id, sub] = path.split("/");
    if (this.stored.get(id) !== account) return unknown(id);
    if (req.method === "DELETE") return { status: 200, body: { id, object: "response", deleted: true } };
    return { status: 200, body: { id, object: "response", status: sub === "cancel" ? "cancelled" : "completed" } };
  }
}

const events = (text: string): any[] =>
  text
    .split("\n")
    .filter((l) => l.startsWith("data: {"))
    .map((l) => JSON.parse(l.slice(6)));

describe("/v1/responses: a response id belongs to the key it was handed to", () => {
  let sealing: SpawnedApp | undefined;
  let plain: SpawnedApp | undefined;
  let upstream: ResponsesUpstream | undefined;
  let etcdReachable = false;
  const keyIds = {} as Record<Caller, string>;

  async function seedGateway(app: SpawnedApp, etcd: EtcdClient): Promise<Record<Caller, string>> {
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const targets: string[] = [];
    for (const account of ["one", "two"]) {
      const pk = await seed.createProviderKey({
        display_name: `resp-own-${account}`,
        api_key: account,
        api_base: upstream!.baseUrl,
      });
      await seed.createModel({
        display_name: `own-${account}`,
        provider: "openai",
        model_name: "gpt-4o",
        provider_key_id: pk.id,
      });
      targets.push(`own-${account}`);
      if (account === "one") {
        await seed.createPassthroughRoute({
          name: "resp-own-route",
          path_prefix: "/passthrough/openai",
          target_url: upstream!.baseUrl,
          provider_key_id: pk.id,
        });
      }
    }
    await seed.createModel({
      display_name: "own-group",
      routing: { strategy: "round_robin", targets: targets.map((model) => ({ model })), max_fallbacks: 1 },
    });
    const ids = {} as Record<Caller, string>;
    for (const who of Object.keys(CALLERS) as Caller[]) {
      const { plaintext, team } = CALLERS[who];
      ids[who] = (
        await seed.createApiKey({
          key_hash: createHash("sha256").update(plaintext).digest("hex"),
          allowed_models: ["*"],
          allowed_routes: ["*"],
          ...(team ? { team_id: team } : {}),
        })
      ).id;
    }
    // The last key authenticating means every row above has landed.
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLERS.d.plaintext}` },
      });
      await res.arrayBuffer();
      return res.status === 200;
    });
    return ids;
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await ResponsesUpstream.start();
    sealing = await spawnApp();
    plain = await spawnApp({ idSigningKey: null });
    Object.assign(keyIds, await seedGateway(sealing, etcd));
    await seedGateway(plain, etcd);
  });

  afterAll(async () => {
    await Promise.allSettled([sealing?.exit(), plain?.exit(), upstream?.close()]);
    for (const r of upstream?.received ?? []) {
      expect(`${r.path} ${r.raw}`, "no sealed id reaches an upstream").not.toContain("resp_aisix-");
    }
  });

  const call = async (who: Caller, method: string, path: string, body?: unknown, app = sealing!) => {
    const res = await fetch(`${app.proxyUrl}${path}`, {
      method,
      headers: {
        authorization: `Bearer ${CALLERS[who].plaintext}`,
        ...(body === undefined ? {} : { "content-type": "application/json" }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await res.text();
    let json: any;
    try {
      json = JSON.parse(text);
    } catch {
      json = undefined;
    }
    return { status: res.status, text, json };
  };
  const respond = (who: Caller, body: Record<string, unknown>, app?: SpawnedApp) =>
    call(who, "POST", "/v1/responses", { model: "own-one", input: "hi", ...body }, app);

  /** Refused as an unknown response, with nothing sent upstream. */
  const expectUnknown = async (id: string, step: () => ReturnType<typeof call>) => {
    const before = upstream!.received.length;
    const refused = await step();
    expect(refused.status).toBe(404);
    expect(refused.json.error).toEqual({
      message: `Previous response with id '${id}' not found.`,
      type: "invalid_request_error",
      param: "previous_response_id",
      code: "previous_response_not_found",
    });
    expect(upstream!.received.slice(before)).toEqual([]);
  };

  test("the id is sealed for the caller, whose team can continue from it", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const first = await respond("a", {});
    expect(first.status).toBe(200);
    const id: string = first.json.id;
    expect(openResponseId(id)).toEqual({
      id: expect.stringMatching(/^resp_one_\d+$/),
      model: "own-one",
      keyId: keyIds.a,
      teamId: "team-1",
    });

    for (const who of ["a", "b"] as const) {
      const next = await respond(who, { previous_response_id: id });
      expect(next.status, who).toBe(200);
      expect(upstream!.received.at(-1)!.body.previous_response_id).toBe(openResponseId(id)!.id);
      expect(next.json.previous_response_id).toBe(id);
      expect(openResponseId(next.json.id)?.keyId).toBe(keyIds[who]);
    }
  });

  test("to any other key the id is a response that does not exist", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const teamId: string = (await respond("a", {})).json.id;
    const ownId: string = (await respond("c", {})).json.id;
    const tampered = `${teamId.slice(0, -2)}${teamId.endsWith("AA") ? "BB" : "AA"}`;

    for (const [who, id] of [
      ["c", teamId],
      ["d", teamId],
      ["a", ownId],
      ["a", tampered],
      ["a", "resp_aisix-"],
    ] as const) {
      await expectUnknown(id, () => respond(who, { previous_response_id: id }));
      await expectUnknown(id, () => respond(who, { previous_response_id: id, stream: true }));
      await expectUnknown(id, () =>
        call(who, "POST", "/v1/responses/input_tokens", { model: "own-one", input: "hi", previous_response_id: id }),
      );
    }
    const counted = await call("c", "POST", "/v1/responses/input_tokens", {
      model: "own-one",
      input: "hi",
      previous_response_id: ownId,
    });
    expect(counted.status).toBe(200);
  });

  test("the other field that names a stored response is checked the same way", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const id: string = (await respond("c", {})).json.id;
    const options = (comparison: string) => ({ prompt_cache_options: { comparison_response_id: comparison } });
    await expectUnknown(id, () => respond("d", options(id)));
    expect((await respond("c", options(id))).status).toBe(200);
    expect(upstream!.received.at(-1)!.body.prompt_cache_options.comparison_response_id).toBe(openResponseId(id)!.id);
  });

  test("every event of a stream carries one sealed id and the previous id as sent", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    for (const model of ["own-one", "own-group"]) {
      const previous: string = (await respond("a", { model })).json.id;
      const streamed = await respond("a", { model, stream: true, previous_response_id: previous });
      expect(streamed.status).toBe(200);
      const snapshots = events(streamed.text).filter((e) => e.response);
      expect(snapshots.map((e) => e.type)).toEqual([
        "response.created",
        "response.in_progress",
        "response.completed",
      ]);
      const ids = new Set<string>(snapshots.map((e) => e.response.id));
      expect(ids.size).toBe(1);
      expect(openResponseId([...ids][0])?.keyId).toBe(keyIds.a);
      for (const e of snapshots) expect(e.response.previous_response_id).toBe(previous);
      expect((await respond("b", { model, previous_response_id: [...ids][0] })).status).toBe(200);
    }
  });

  test("a group's conversation stays on the account that stores it", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    // Consecutive picks land on different targets, so without the routing
    // tag inside the seal half of these would reach the wrong account.
    for (let i = 0; i < 4; i++) {
      const first = await respond("a", { model: "own-group" });
      const next = await respond("a", { model: "own-group", previous_response_id: first.json.id });
      expect(next.status, next.text).toBe(200);
      await expectUnknown(first.json.id, () =>
        respond("d", { model: "own-group", previous_response_id: first.json.id }),
      );
    }
  });

  test("an id that was never sealed is used as sent", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const raw = openResponseId((await respond("a", {})).json.id)!.id;
    const next = await respond("d", { previous_response_id: raw });
    expect(next.status).toBe(200);
    expect(next.json.previous_response_id).toBe(raw);
    expect(upstream!.received.at(-1)!.body.previous_response_id).toBe(raw);
  });

  test("a passthrough route opens the ids in its path and body for their owner only", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const id: string = (await respond("a", {})).json.id;
    const raw = openResponseId(id)!.id;
    const encoded = `%72${id.slice(1).replace("-", "%2D")}`;
    const base = "/passthrough/openai/responses";

    for (const spelled of [id, encoded]) {
      for (const [method, sub] of [
        ["GET", ""],
        ["GET", "/input_items"],
        ["POST", "/cancel"],
      ] as const) {
        await expectUnknown(id, () => call("d", method, `${base}/${spelled}${sub}`));
        const got = await call("b", method, `${base}/${spelled}${sub}`);
        expect(got.status, `${method} ${spelled}${sub}`).toBe(200);
        expect(got.json.id, "passthrough answers stay the upstream's").toBe(raw);
        expect(upstream!.received.at(-1)!.path).toBe(`/v1/responses/${raw}${sub}`);
      }
    }
    await expectUnknown(id, () => call("d", "DELETE", `${base}/${id}`));
    expect((await call("a", "DELETE", `${base}/${id}`)).json.deleted).toBe(true);
    expect((await call("d", "GET", `${base}/${raw}`)).status).toBe(200);

    const body = { model: "gpt-4o", input: "hi", previous_response_id: id };
    await expectUnknown(id, () => call("d", "POST", base, body));
    expect((await call("a", "POST", base, body)).status).toBe(200);
    expect(upstream!.received.at(-1)!.raw).toBe(JSON.stringify({ ...body, previous_response_id: raw }));
  });

  test("a passthrough route leaves an id another gateway sealed to its upstream", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const foreign = `resp_aisix-v2.${"A".repeat(120)}`;
    const base = "/passthrough/openai/responses";
    await call("a", "GET", `${base}/${foreign}`);
    expect(upstream!.received.at(-1)!.path).toBe(`/v1/responses/${foreign}`);
    const body = { model: "gpt-4o", input: "hi", previous_response_id: foreign };
    await call("a", "POST", base, body);
    expect(upstream!.received.at(-1)!.raw).toBe(JSON.stringify(body));
    // Not this gateway's, so not for the check after the last case.
    upstream!.received.splice(-2);
    await expectUnknown(foreign, () => respond("a", { previous_response_id: foreign }));
  });

  test("a group's id is retrievable through a passthrough route too", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    let id = "";
    while (!id) {
      const res = await respond("a", { model: "own-group" });
      expect(res.status).toBe(200);
      if (upstream!.received.at(-1)!.path === "/v1/responses" && openResponseId(res.json.id)!.model === "own-one") {
        id = res.json.id;
      }
    }
    const got = await call("a", "GET", `/passthrough/openai/responses/${id}`);
    expect(got.status).toBe(200);
    expect(got.json.id).toMatch(/^resp_one_\d+$/);
  });

  test("without a signing key ids leave as they are, and a sealed one is unknown", async (ctx) => {
    if (!etcdReachable) return ctx.skip();
    const first = await respond("a", {}, plain);
    expect(first.json.id).toMatch(/^resp_one_\d+$/);
    const next = await respond("d", { previous_response_id: first.json.id }, plain);
    expect(next.status).toBe(200);
    const sealed: string = (await respond("a", {})).json.id;
    await expectUnknown(sealed, () => respond("a", { previous_response_id: sealed }, plain));
  });
});
