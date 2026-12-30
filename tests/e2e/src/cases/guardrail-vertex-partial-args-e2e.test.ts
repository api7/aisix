import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// Output guardrails over Vertex AI's streamed function-call arguments
// (`streamFunctionCallArguments`), replayed from live Vertex responses
// (fixtures/vertex-partial-args, thought signatures shortened):
//
// - a call's name and id ride on its first frame, which carries no
//   `partialArgs`; every later frame carries `partialArgs` and
//   `willContinue`, and the call's last frame is the one without it;
// - a string is split at any character and ends with an empty
//   `stringValue` lacking `willContinue`; numbers and booleans are one entry;
// - value-less entries close containers (`$.customer{}`, `$.tags[]`);
// - parallel calls follow one another on the same candidate.
//
// Both stream modes: every string is read whole per call and path, each
// `jsonPath`'s member names and each number are read as labels, booleans and
// container closers add nothing, and nothing is read across two calls.

const CALLER = "sk-vertex-partial-args";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const FIXTURES = ["single", "parallel", "nested"] as const;
type Fixture = (typeof FIXTURES)[number];
const fixture = (name: Fixture) => readFileSync(new URL(`./fixtures/vertex-partial-args/${name}.sse`, import.meta.url), "utf8");

const MODES = ["window", "buffer_full"] as const;
const PHONE = { name: "phone", regex: "\\+1-\\d{3}-\\d{3}-\\d{4}", action: "mask" };
const block = (regex: string) => ({ custom_patterns: [{ name: "flag", regex, action: "block" }] });

interface Case {
  fixture: Fixture;
  row: Record<string, unknown>;
  refused: boolean;
}
const CASES: Record<string, Case> = {
  // Split values, masked whole.
  "mask-single": { fixture: "single", row: { detectors: [{ type: "email", action: "mask" }], custom_patterns: [PHONE] }, refused: false },
  "mask-nested": { fixture: "nested", row: { detectors: [{ type: "email", action: "mask" }] }, refused: false },
  "mask-parallel": { fixture: "parallel", row: { detectors: [{ type: "email", action: "mask" }] }, refused: false },
  // Member names, nested and under an array element, are labels.
  "name-nested": { fixture: "nested", row: block("\\bcity\\b"), refused: true },
  "name-array": { fixture: "nested", row: block("\\bsku\\b"), refused: true },
  // A path is never read as written: no `$`, closers or indices.
  "path-syntax": { fixture: "nested", row: block("\\$|\\{\\}|\\[\\]|\\[\\d*\\]|\\{|\\}"), refused: false },
  // Numbers are labels; booleans are not read.
  number: { fixture: "nested", row: block("\\b9\\.5\\b"), refused: true },
  bool: { fixture: "nested", row: block("\\btrue\\b|\\bfalse\\b"), refused: false },
  // Each call's text is its own: the first body's end never meets the second's start.
  "two-calls": { fixture: "parallel", row: block("regards,\\s*Hi"), refused: false },
};

const events = (body: string): Record<string, any>[] =>
  body
    .split(/\r?\n/)
    .filter((l) => l.startsWith("data:"))
    .map((l) => l.slice(5).trim())
    .filter(Boolean)
    // Every frame the gateway sends must parse.
    .map((l) => JSON.parse(l));

// Each call's strings, joined per `jsonPath`, in stream order.
const calls = (body: string) => {
  const out: Record<string, string>[] = [];
  for (const e of events(body)) {
    for (const part of e.candidates?.[0]?.content?.parts ?? []) {
      const fc = part.functionCall;
      if (!fc) continue;
      if (fc.name) out.push({});
      for (const a of fc.partialArgs ?? []) {
        if (typeof a.stringValue === "string") out.at(-1)![a.jsonPath] = (out.at(-1)![a.jsonPath] ?? "") + a.stringValue;
      }
    }
  }
  return out;
};
const refusedBy = (name: string) => `response blocked by content policy (guardrail '${name}')`;
const refusal = (body: string, name: string) =>
  events(body).some((e) => e.error?.code === 422 && e.error?.status === "INVALID_ARGUMENT" && e.error?.message === refusedBy(name));
const finished = (body: string) => events(body).some((e) => e.candidates?.[0]?.finishReason === "STOP");

describe("output guardrails over Vertex AI streamed function-call arguments", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      req.resume();
      req.on("end", () => {
        const name = FIXTURES.find((f) => (req.url ?? "").includes(`vx-${f}`));
        if (!name || !(req.url ?? "").includes(":streamGenerateContent")) {
          res.statusCode = 404;
          res.end("{}");
          return;
        }
        res.setHeader("content-type", "text/event-stream");
        res.end(fixture(name));
      });
    });
    upstream.keepAliveTimeout = 120_000;
    upstream.headersTimeout = 125_000;
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const base = `http://127.0.0.1:${(upstream.address() as { port: number }).port}`;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const key = await seed.createProviderKey({ display_name: "vx-gemini", api_key: "sk-mock", api_base: `${base}/v1beta`, apis: { gemini: {} } });
    const models: string[] = [];
    for (const [name, c] of Object.entries(CASES)) {
      for (const mode of MODES) {
        const alias = `vx-${name}-${mode}`;
        const guardrail = await seed.createGuardrail(
          {
            name: alias,
            enabled: true,
            hook_point: "output",
            kind: "pii",
            stream_processing_mode: mode,
            ...(mode === "window" ? { window_size: 64, window_overlap_size: 32 } : {}),
            ...c.row,
          },
          { attach: false },
        );
        const model = await seed.createModel({ display_name: alias, provider: "openai", model_name: `vx-${c.fixture}`, provider_key_id: key.id });
        await seed.attachGuardrailToModel(guardrail.id, model.id);
        models.push(alias);
      }
    }
    await seed.createApiKey({ key_hash: CALLER_HASH, allowed_models: models });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, { headers: { authorization: `Bearer ${CALLER}` } });
      const body = await res.text();
      return res.status === 200 && models.every((m) => body.includes(m));
    });
  }, 120_000);

  afterAll(async () => {
    await app?.exit();
    await new Promise<void>((resolve) => (upstream ? upstream.close(() => resolve()) : resolve()));
  });

  async function stream(alias: string) {
    const res = await fetch(`${app!.proxyUrl}/v1beta/models/${alias}:streamGenerateContent?alt=sse`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "x-goog-api-key": CALLER, "content-type": "application/json" },
      body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: "go" }] }] }),
    });
    expect(res.status).toBe(200);
    return res.text();
  }

  for (const mode of MODES) {
    for (const [name, c] of Object.entries(CASES)) {
      const alias = `vx-${name}-${mode}`;
      test(`${mode}: ${name}`, async (ctx) => {
        if (!etcdReachable || !app) return ctx.skip();
        const body = await stream(alias);
        if (c.refused) {
          expect(refusal(body, alias), body).toBe(true);
          return;
        }
        expect(refusal(body, alias), body).toBe(false);
        expect(events(body).some((e) => e.error), body).toBe(false);
        expect(finished(body), body).toBe(true);
        const got = calls(body);
        if (name === "mask-single") {
          expect(got).toHaveLength(1);
          expect(got[0]!["$.to"]).toBe("[EMAIL_REDACTED]");
          expect(got[0]!["$.body"]).toContain("Bob Smith at [EMAIL_REDACTED] or");
          expect(got[0]!["$.body"]).not.toMatch(/415-555-0198|contoso/);
        } else if (name === "mask-nested") {
          expect(got).toHaveLength(1);
          expect(got[0]!["$.customer.email"]).toBe("[EMAIL_REDACTED]");
          expect(got[0]!["$.customer.name"]).toBe("Dana Lee");
          expect(body).not.toContain("dana@");
        } else if (name === "mask-parallel") {
          // Each call's address is masked in that call.
          expect(got.map((g) => g["$.to"])).toEqual(["[EMAIL_REDACTED]", "[EMAIL_REDACTED]"]);
          expect(got[1]!["$.body"]).toMatch(/^Hi Carol,/);
          expect(body).not.toMatch(/alice@|carol@/);
        } else {
          // Nothing flagged: every call goes out as the upstream sent it.
          expect(got).toEqual(calls(fixture(c.fixture)));
        }
      });
    }
  }
});
