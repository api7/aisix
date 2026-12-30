import { createHash } from "node:crypto";
import { request } from "node:http";
import { connect } from "node:net";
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

// E2E: caller-authentication baseline. The six user journeys
// pinned here are the gateway's entry contract — every other
// e2e test assumes the caller is authenticated, but nothing
// previously verified what happens when the auth handshake fails.
//
// Pinned scenarios (all caller-side, all expecting the endpoint's
// own error envelope without the upstream ever being touched):
//
//   1. No `Authorization` header at all
//   2. `Authorization` header present but malformed (not `Bearer …`)
//   3. `Bearer <plaintext>` where the plaintext is not a registered
//      ApiKey hash
//   4. The admin API rejects a wrong admin bearer
//   5. A refused key is answered while the request body is still
//      being sent, on the endpoints in BODY_ENDPOINTS
//   6. A caller that goes on uploading after that answer keeps its
//      connection, on the Anthropic endpoints
//
// Reference:
// - OpenAI Chat Completions API spec
//   <https://platform.openai.com/docs/api-reference/chat/create>
// - OpenAI authentication doc
//   <https://platform.openai.com/docs/api-reference/authentication>
// - Anthropic error envelope
//   <https://docs.anthropic.com/en/api/errors>
// - RFC 6750 §3 Bearer token error format
//   <https://datatracker.ietf.org/doc/html/rfc6750#section-3>

const VALID_PLAINTEXT = "sk-auth-baseline-valid";
const VALID_KEY_HASH = createHash("sha256")
  .update(VALID_PLAINTEXT)
  .digest("hex");
const UNKNOWN_PLAINTEXT = "sk-auth-baseline-unregistered";

// The endpoints that take a body and authenticate with the gateway key.
const ANTHROPIC_ENDPOINTS = ["/v1/messages", "/v1/messages/count_tokens"];
const BODY_ENDPOINTS = [
  ...ANTHROPIC_ENDPOINTS,
  "/v1/chat/completions",
  "/v1/completions",
  "/v1/responses",
  "/v1/responses/input_tokens",
  "/v1beta/models/auth-baseline:generateContent",
  "/v1beta/models/auth-baseline:countTokens",
  "/v1/models/auth-baseline:generateContent",
  "/v1/embeddings",
  "/v1/rerank",
  "/v1/systemone",
  "/v1/decisions",
  "/v1/images/generations",
  "/v1/images/edits",
  "/v1/audio/speech",
  "/v1/audio/transcriptions",
  "/v1/audio/translations",
  "/v1/videos",
  "/v1/files",
  "/v1/batches",
  "/v1/fine_tuning/jobs",
  "/mcp",
  "/a2a/some-agent",
];

/** POST the start of a body, never the rest, and resolve with the answer. */
function postUnfinished(
  url: string,
  headers: Record<string, string>,
): Promise<{ status?: number; body: string }> {
  return new Promise((resolve, reject) => {
    const req = request(
      url,
      {
        method: "POST",
        headers: { "content-type": "application/json", "content-length": 1024, ...headers },
        timeout: 10_000,
      },
      (res) => {
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk: string) => (body += chunk));
        res.on("error", reject);
        res.on("end", () => {
          req.destroy();
          resolve({ status: res.statusCode, body });
        });
      },
    );
    req.on("timeout", () => req.destroy(new Error("no answer while the body was unfinished")));
    req.on("error", reject);
    req.write('{"model":"auth-baseline",');
  });
}

describe("auth baseline e2e: missing/malformed/unknown bearer all fail closed", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    // Held-back: this test drives the Admin API surface itself, so it
    // keeps the admin listener bound (the suite default is now admin-off).
    app = await spawnApp({ admin: true });
    seed = new SeedClient(etcd, app.etcdPrefix);

    // A single Model + ProviderKey + ApiKey configured. The valid
    // ApiKey is what makes the negative cases meaningful: failing
    // auth must happen even though a valid key exists; failing auth
    // must NOT degrade to "any-key-works".
    const pk = await seed.createProviderKey({
      display_name: "auth-baseline-pk",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "auth-baseline",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: VALID_KEY_HASH,
      allowed_models: ["auth-baseline"],
    });

    // Confirm config has propagated by exercising the happy path
    // with the valid bearer once. If this never goes 200, the
    // negative tests below would race against propagation and
    // produce 401-from-no-snapshot rather than 401-from-bad-auth.
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
        method: "POST",
        headers: {
          authorization: `Bearer ${VALID_PLAINTEXT}`,
          "content-type": "application/json",
        },
        body: JSON.stringify({
          model: "auth-baseline",
          messages: [{ role: "user", content: "ready-probe" }],
        }),
      });
      await res.text();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("missing Authorization header → 401, upstream untouched", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }

    const upstreamHitsBefore = upstream.receivedRequests.length;
    const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "auth-baseline",
        messages: [{ role: "user", content: "no auth header" }],
      }),
    });

    expect(res.status).toBe(401);
    const body = (await res.json()) as { error?: { type?: unknown; message?: unknown } };
    // OpenAI error envelope: `error.type` is a non-empty string,
    // `error.message` is human-readable. Don't pin specific values
    // (the gateway's exact vocabulary is its own contract); just
    // verify the SDK-required shape is honoured.
    expect(typeof body.error?.type).toBe("string");
    expect((body.error?.type as string).length).toBeGreaterThan(0);
    expect(typeof body.error?.message).toBe("string");
    expect((body.error?.message as string).length).toBeGreaterThan(0);

    // Hard contract: an unauthenticated request must never reach
    // the upstream. A regression that authenticated post-dispatch
    // (or that 401'd only after burning an upstream call) would
    // inflate this counter.
    expect(upstream.receivedRequests.length).toBe(upstreamHitsBefore);
  });

  test("malformed Authorization (not 'Bearer …') → 401, upstream untouched", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }

    const upstreamHitsBefore = upstream.receivedRequests.length;
    // Three malformed shapes a real client might emit by accident:
    // raw token (no scheme), wrong scheme (Basic), and Bearer with
    // empty token. Per RFC 6750, only `Bearer <token>` is valid for
    // OpenAI-compatible APIs.
    const malformed = [
      VALID_PLAINTEXT, // raw, no scheme
      `Basic ${Buffer.from(`${VALID_PLAINTEXT}:`).toString("base64")}`, // wrong scheme
      "Bearer ", // empty token
    ];

    for (const auth of malformed) {
      const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
        method: "POST",
        headers: {
          authorization: auth,
          "content-type": "application/json",
        },
        body: JSON.stringify({
          model: "auth-baseline",
          messages: [{ role: "user", content: "malformed auth" }],
        }),
      });
      expect(res.status, `auth=${JSON.stringify(auth)}`).toBe(401);
      await res.text();
    }

    expect(upstream.receivedRequests.length).toBe(upstreamHitsBefore);
  });

  test("Bearer with unregistered token → 401 (distinct from 403 disallowed-model)", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }

    const upstreamHitsBefore = upstream.receivedRequests.length;
    const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${UNKNOWN_PLAINTEXT}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({
        // Targets a registered model — this rules out "401 because
        // we couldn't even resolve the model" and pins that the
        // 401 originates from the auth layer specifically.
        model: "auth-baseline",
        messages: [{ role: "user", content: "unknown caller key" }],
      }),
    });

    // 401 (not 403) is the correct status: 403 is reserved for
    // "authenticated but not authorized for this resource", which
    // is what allowed-models-e2e covers. A regression that 403'd
    // here would be visible to clients as "your key works but you
    // can't use this model" — misleading and would mask key-rotation
    // mistakes during incident response.
    expect(res.status).toBe(401);
    const body = (await res.json()) as {
      error?: { type?: unknown; message?: unknown };
    };
    expect(typeof body.error?.type).toBe("string");
    // Discriminate auth-layer 401 from a snapshot-not-loaded 401 or
    // a model-resolution 401. Same envelope-discrimination pattern
    // allowed-models-e2e uses. The error message must NOT read like
    // "model not found" — that would mean the test passed because
    // the gateway couldn't even resolve the model, not because the
    // auth layer rejected the unregistered token.
    expect(typeof body.error?.message).toBe("string");
    expect((body.error?.message as string).toLowerCase()).not.toContain(
      "not found",
    );

    expect(upstream.receivedRequests.length).toBe(upstreamHitsBefore);
  });

  test("admin API rejects wrong admin bearer → 401", async (ctx) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return;
    }

    const res = await fetch(`${app.adminUrl}/admin/v1/models`, {
      method: "GET",
      headers: { authorization: "Bearer not-the-admin-key" },
    });
    expect(res.status).toBe(401);
    await res.text();

    // No bearer at all — same outcome.
    const noAuthRes = await fetch(`${app.adminUrl}/admin/v1/models`, {
      method: "GET",
    });
    expect(noAuthRes.status).toBe(401);
    await noAuthRes.text();
  });

  test.for(BODY_ENDPOINTS)(
    "POST %s: a refused key is answered before the body is complete",
    async (path, ctx) => {
      if (!etcdReachable || !app || !upstream) {
        ctx.skip();
        return;
      }

      const upstreamHitsBefore = upstream.receivedRequests.length;
      const refused: Array<Record<string, string>> = [
        {},
        { authorization: `Bearer ${UNKNOWN_PLAINTEXT}` },
      ];
      for (const headers of refused) {
        const res = await postUnfinished(`${app.proxyUrl}${path}`, headers);
        expect(res.status, res.body).toBe(401);
        const body = JSON.parse(res.body);
        expect(body.error?.message, res.body).toEqual(expect.any(String));
        if (ANTHROPIC_ENDPOINTS.includes(path)) {
          expect(body).toMatchObject({ type: "error", error: { type: "authentication_error" } });
        }
      }

      expect(upstream.receivedRequests.length).toBe(upstreamHitsBefore);
    },
  );

  // Closing the connection under a caller that is still sending makes
  // some SDKs report a connection error instead of the 401.
  test.for(ANTHROPIC_ENDPOINTS)(
    "POST %s: a caller still uploading when refused keeps its connection",
    async (path, ctx) => {
      if (!etcdReachable || !app) {
        ctx.skip();
        return;
      }

      const { hostname, port } = new URL(app.proxyUrl);
      const socket = connect(Number(port), hostname);
      let received = "";
      let broken: string | undefined;
      socket.setEncoding("utf8").on("data", (chunk: string) => (received += chunk));
      socket.on("end", () => (broken ??= "closed by the gateway"));
      socket.on("error", (e) => (broken ??= e.message));
      const answers = () => [...received.matchAll(/^HTTP\/1\.1 (\d{3})/gm)].map((m) => m[1]);
      const answered = (n: number) =>
        expect.poll(() => broken ?? answers().length, { timeout: 10_000 }).toBe(n);

      const body = "x".repeat(256 * 1024);
      socket.write(
        `POST ${path} HTTP/1.1\r\nHost: gateway\r\nAuthorization: Bearer ${UNKNOWN_PLAINTEXT}\r\n` +
          `Content-Type: application/json\r\nContent-Length: ${body.length}\r\n\r\n` +
          body.slice(0, 1024),
      );
      await answered(1);
      socket.write(
        `${body.slice(1024)}GET /v1/models HTTP/1.1\r\nHost: gateway\r\n` +
          `Authorization: Bearer ${VALID_PLAINTEXT}\r\n\r\n`,
      );
      await answered(2);
      expect(answers()).toEqual(["401", "200"]);
      socket.destroy();
    },
  );
});
