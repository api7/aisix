import { execFile as execFileCb } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { stringify } from "yaml";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  fileId,
  keyHash,
  pickFreePorts,
  scrapeMetrics,
  startOpenAiUpstream,
  suiteThreadPerCore,
  sumMetric,
  type OpenAiUpstream,
} from "../harness/index.js";

// A JSON body made of many small values takes far more memory once it is
// parsed than its length says. The gateway estimates that before it parses a
// request, and gives the large requests it is working on half of the memory
// it may use between them:
//
//   - one that needs more than that alone is refused with a 413, as it would
//     be every time;
//   - one that fits, but not beside the requests already there, gets a 503
//     saying when to retry, and is served once those are over: a stream when
//     it has ended, an abandoned request when its caller has left;
//   - small requests are served all the while;
//   - what a large request freed is back with the system before the next one
//     is let in, so those served one after another do not add up.
//
// The gateway reads the memory it may use off its cgroup, so it runs in a
// container with a limit here. The bodies are about 1 MB at most, which a
// container of this size has room for even when they are parsed unchecked.

const execFile = promisify(execFileCb);

const REPO_ROOT = join(process.cwd(), "..", "..");
const BINARY = process.env.AISIX_BIN ?? join(REPO_ROOT, "target", "debug", "aisix");
const CALLER = "sk-request-memory-caller";
/** Answers at once. */
const MODEL = "request-memory";
/** Streams its first event, and the rest when the test says so. */
const SLOW_MODEL = "request-memory-slow";
const MEMORY_LIMIT = "256m";
/** Tool definitions a gateway of that size can hold once, but not twice. */
const MANY_TOOLS = 3_250;
/** More than it can hold at all. */
const TOO_MANY_TOOLS = 7_500;

const docker = async (...args: string[]) =>
  (await execFile("docker", args, { maxBuffer: 64 * 1024 * 1024 })).stdout.trim();

const hasDocker = await docker("version", "--format", "{{.Server.Version}}").then(
  () => true,
  () => false,
);
if (!hasDocker && process.env.CI) throw new Error("this spec needs a docker daemon, and CI has one");

const PATHS = ["/v1/chat/completions", "/v1/messages", "/v1/responses"] as const;
type Path = (typeof PATHS)[number];

const STRING = { type: "string" };
const PARAMETERS = { type: "object", properties: { a: STRING, b: STRING, c: STRING } };

function request(path: Path, text: string, tools: number) {
  const messages = [{ role: "user", content: text }];
  const list = <T>(tool: (name: string) => T) =>
    Array.from({ length: tools }, (_, i) => tool(`tool_${i}`));
  switch (path) {
    case "/v1/chat/completions":
      return {
        model: MODEL,
        messages,
        tools: list((name) => ({ type: "function", function: { name, parameters: PARAMETERS } })),
      };
    case "/v1/messages":
      return {
        model: MODEL,
        max_tokens: 16,
        messages,
        tools: list((name) => ({ name, input_schema: PARAMETERS })),
      };
    case "/v1/responses":
      return {
        model: MODEL,
        input: text,
        tools: list((name) => ({ type: "function", name, parameters: PARAMETERS })),
      };
  }
}

// The gateway binary goes into a Linux container as it is.
describe.skipIf(!hasDocker || process.platform !== "linux")("memory of parsed requests e2e", () => {
  const container = `aisix-e2e-request-memory-${randomUUID().slice(0, 8)}`;
  let started = false;
  let dir: string | undefined;
  const upstreams: OpenAiUpstream[] = [];
  let endStreams = () => {};
  let proxyUrl = "";
  let metricsUrl = "";

  beforeAll(async () => {
    const upstream = await startOpenAiUpstream();
    const slowUpstream = await startOpenAiUpstream({
      streamEvents: [
        JSON.stringify({
          id: "c",
          object: "chat.completion.chunk",
          model: "gpt-4o",
          choices: [{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: null }],
        }),
        JSON.stringify({
          id: "c",
          object: "chat.completion.chunk",
          model: "gpt-4o",
          choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        }),
        "[DONE]",
      ],
      afterFirstEvent: new Promise((resolve) => (endStreams = resolve)),
    });
    upstreams.push(upstream, slowUpstream);
    const [proxyPort, metricsPort] = await pickFreePorts(2);
    proxyUrl = `http://127.0.0.1:${proxyPort}`;
    metricsUrl = `http://127.0.0.1:${metricsPort}`;
    dir = await mkdtemp(join(tmpdir(), "aisix-e2e-request-memory-"));
    await writeFile(
      join(dir, "config.yaml"),
      stringify({
        resources_file: "/etc/aisix/resources.yaml",
        proxy: {
          addr: `127.0.0.1:${proxyPort}`,
          ...(suiteThreadPerCore !== undefined ? { thread_per_core: suiteThreadPerCore } : {}),
        },
        admin: { enabled: false },
        observability: {
          metrics: { prometheus: { addr: `127.0.0.1:${metricsPort}` } },
          debug: { enabled: false },
        },
      }),
    );
    const targets = [
      { name: MODEL, api_base: `${upstream.baseUrl}/v1` },
      { name: SLOW_MODEL, api_base: `${slowUpstream.baseUrl}/v1` },
    ];
    await writeFile(
      join(dir, "resources.yaml"),
      stringify({
        _format_version: "2",
        provider_keys: targets.map(({ name, api_base }) => ({
          id: fileId(`provider_keys/${name}`),
          display_name: name,
          provider: "openai",
          api_key: "sk-mock",
          api_base,
        })),
        models: targets.map(({ name }) => ({
          id: fileId(`models/${name}`),
          display_name: name,
          provider: "openai",
          model_name: "gpt-4o",
          provider_key_id: fileId(`provider_keys/${name}`),
        })),
        api_keys: [
          { id: fileId("api_keys/request-memory"), key_hash: keyHash(CALLER), allowed_models: ["*"] },
        ],
      }),
    );
    // The image the gateway ships on, whose glibc runs a binary built here.
    const dockerfile = await readFile(join(REPO_ROOT, "Dockerfile"), "utf8");
    const image = /^FROM (\S+)/m.exec(dockerfile)![1];
    started = true;
    await docker(
      "run",
      "--detach",
      "--name",
      container,
      "--memory",
      MEMORY_LIMIT,
      "--network",
      "host",
      "--volume",
      `${BINARY}:/aisix:ro`,
      "--volume",
      `${dir}:/etc/aisix:ro`,
      image,
      "/aisix",
      "--config",
      "/etc/aisix/config.yaml",
    );
    const until = Date.now() + 30_000;
    for (;;) {
      // Connection refused is the normal state until the listener binds.
      const status = await call("GET", "/v1/models").then((r) => r.status, () => undefined);
      if (status === 200) break;
      if (Date.now() > until) throw new Error(`gateway never became ready (${status}): ${await logs()}`);
      await new Promise((r) => setTimeout(r, 200));
    }
  }, 180_000);

  afterAll(async () => {
    endStreams();
    if (started) await docker("rm", "--force", container);
    if (dir !== undefined) await rm(dir, { recursive: true, force: true });
    for (const upstream of upstreams) await upstream.close();
  }, 60_000);

  const logs = async () => {
    const { stdout, stderr } = await execFile("docker", ["logs", container]);
    return stdout + stderr;
  };

  const call = (method: string, path: string, body?: unknown, signal?: AbortSignal) =>
    fetch(`${proxyUrl}${path}`, {
      method,
      signal,
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });

  const post = async (path: Path, body: unknown) => {
    const res = await call("POST", path, body);
    return { status: res.status, headers: res.headers, body: await res.json() };
  };

  /** Requests the gateway has answered with `status`. */
  const answered = async (status: number) =>
    sumMetric(await scrapeMetrics(metricsUrl), "aisix_requests_total", { status: `${status}` });

  /** A streamed request with many tools, its first frame received. */
  const openStream = async (signal?: AbortSignal) => {
    const chat = "/v1/chat/completions";
    const body = { ...request(chat, "hi", MANY_TOOLS), model: SLOW_MODEL, stream: true };
    let res!: Response;
    // The request before it may be over only a moment after its answer.
    const status = async () => (res = await call("POST", chat, body, signal)).status;
    await expect.poll(status, { timeout: 10_000 }).toBe(200);
    const reader = res.body!.getReader();
    expect((await reader.read()).done).toBe(false);
    return reader;
  };

  test.each([
    ["/v1/chat/completions", { type: "invalid_request_error", code: "request_memory_exceeded" }],
    ["/v1/messages", { type: "request_too_large" }],
    ["/v1/responses", { type: "invalid_request_error", code: "request_memory_exceeded" }],
  ] as const)("%s refuses a request that alone needs too much", async (path, error) => {
    const tooMany = request(path, "hi", TOO_MANY_TOOLS);
    const length = JSON.stringify(tooMany).length;
    const before = await answered(413);
    const refused = await post(path, tooMany);
    expect(refused.status, JSON.stringify(refused.body)).toBe(413);
    expect(refused.body.error).toMatchObject(error);
    expect(refused.body.error.message).toMatch(/memory/);
    expect(await answered(413)).toBe(before + 1);

    // Not for its length: a text as long is served.
    const served = await post(path, request(path, "lorem ipsum ".repeat(length / 12), 0));
    expect(served.status, JSON.stringify(served.body)).toBe(200);
  });

  test("a request that finds no room is told to retry, and served once there is", async () => {
    const abandoned = new AbortController();
    await openStream(abandoned.signal);

    const before = await answered(503);
    for (const path of PATHS) {
      const crowded = await post(path, request(path, "hi", MANY_TOOLS));
      expect(crowded.status, `${path}: ${JSON.stringify(crowded.body)}`).toBe(503);
      expect(Number(crowded.headers.get("retry-after")), path).toBeGreaterThan(0);
      const small = await post(path, request(path, "hi", 3));
      expect(small.status, `${path}: ${JSON.stringify(small.body)}`).toBe(200);
    }
    expect(await answered(503)).toBe(before + PATHS.length);

    // The caller leaves: its request is over, as soon as the gateway notices.
    abandoned.abort();
    const again = async () =>
      (await post("/v1/chat/completions", request("/v1/chat/completions", "hi", MANY_TOOLS))).status;
    await expect.poll(again, { timeout: 10_000, interval: 200 }).toBe(200);

    // A stream delivered to its end.
    const reader = await openStream();
    expect(await again()).toBe(503);
    endStreams();
    let read = await reader.read();
    while (!read.done) read = await reader.read();
    await expect.poll(again, { timeout: 10_000, interval: 200 }).toBe(200);
  });

  test("large requests served one after another do not add up", async () => {
    const path = "/v1/chat/completions";
    const body = request(path, "hi", MANY_TOOLS);
    for (let n = 0; n < 7; n += 1) {
      const serve = async () => (await post(path, body)).status;
      await expect.poll(serve, { timeout: 10_000 }).toBe(200);
    }
    // What the allocator still holds of the system's memory and nothing uses.
    const samples = await scrapeMetrics(metricsUrl);
    const bytes = (stat: string) => sumMetric(samples, "aisix_allocator_bytes", { stat });
    expect((bytes("resident") - bytes("allocated")) / 2 ** 20, "MiB").toBeLessThan(30);
  });
});
