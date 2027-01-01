import { createHash } from "node:crypto";
import { afterEach, describe, expect, test } from "vitest";
import {
  fileId,
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `observability.log_format` (`text` | `json`) and
// `observability.log_output` (`stderr` | `stdout`) control the encoding and
// output stream of process and access logs against the real gateway binary.

const ACCESS_LINE = "proxy request completed";
const BOOT_LINE = "tracing initialised";
const CALLER_PLAINTEXT = "sk-log-format-output-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const MODEL = "log-format-output-e2e";

const CHAT_COMPLETION = {
  id: "chatcmpl-log-format-output",
  object: "chat.completion",
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
};

function resources(upstreamBase: string): string {
  return `
_format_version: "2"
provider_keys:
  - id: ${fileId("provider_keys/log-format-openai")}
    display_name: log-format-openai
    provider: openai
    api_key: sk-mock
    api_base: ${upstreamBase}/v1
models:
  - id: ${fileId(`models/${MODEL}`)}
    display_name: ${MODEL}
    provider: openai
    model_name: gpt-4o-mini
    provider_key_id: ${fileId("provider_keys/log-format-openai")}
api_keys:
  - id: ${fileId("api_keys/log-format-caller")}
    display_name: log-format-caller
    key_hash: ${CALLER_KEY_HASH}
    allowed_models: ["${MODEL}"]
`;
}

async function chat(app: SpawnedApp): Promise<string> {
  const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: { authorization: `Bearer ${CALLER_PLAINTEXT}`, "content-type": "application/json" },
    body: JSON.stringify({ model: MODEL, messages: [{ role: "user", content: "hello" }] }),
  });
  await res.text();
  expect(res.status).toBe(200);
  const id = res.headers.get("x-aisix-request-id");
  expect(id, "every response carries x-aisix-request-id").toBeTruthy();
  return id!;
}

async function waitForStreamLine(
  read: () => string,
  match: (line: string) => boolean,
  what: string,
  timeoutMs = 10_000,
): Promise<string> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const lines = read().split("\n");
    lines.pop();
    const hit = lines.find(match);
    if (hit !== undefined) return hit;
    if (Date.now() >= deadline) {
      throw new Error(`timed out waiting for ${what}; stream output was:\n${read()}`);
    }
    await new Promise((r) => setTimeout(r, 50));
  }
}

async function stopAndDrain(app: SpawnedApp): Promise<void> {
  await app.stop();
  await app.waitForStreamsClosed();
}

function parseLines(raw: string): Array<Record<string, any>> {
  return raw
    .split("\n")
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line) as Record<string, any>);
}

describe("observability.log_format and observability.log_output", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;

  afterEach(async () => {
    await app?.exit();
    app = undefined;
    await upstream?.close();
    upstream = undefined;
  });

  test("defaults to plain text on stderr with empty stdout", async () => {
    upstream = await startOpenAiUpstream({ nonStreamBody: CHAT_COMPLETION });
    app = await spawnApp({
      resourcesFile: resources(upstream.baseUrl),
      logLevel: "info",
    });

    const id = await chat(app);
    const access = await waitForStreamLine(
      () => app!.stderr(),
      (line) => line.includes(ACCESS_LINE) && line.includes(`request_id="${id}"`),
      "plain-text access-log line on stderr",
    );
    await stopAndDrain(app);
    expect(access).toContain("status_code=200");
    expect(access).not.toContain("\x1b[");
    expect(() => JSON.parse(access)).toThrow();
    expect(app.stderr()).toContain(BOOT_LINE);
    expect(app.stderr()).not.toContain("\x1b[");
    expect(app.stdout()).toBe("");
  });

  test("log_format: json keeps default stderr output with empty stdout", async () => {
    upstream = await startOpenAiUpstream({ nonStreamBody: CHAT_COMPLETION });
    app = await spawnApp({
      resourcesFile: resources(upstream.baseUrl),
      logLevel: "info",
      logFormat: "json",
    });

    const id = await chat(app);
    await waitForStreamLine(
      () => app!.stderr(),
      (line) => line.includes(ACCESS_LINE) && line.includes(id),
      "JSON access-log line on stderr",
    );
    await stopAndDrain(app);

    expect(app.stderr()).not.toContain("\x1b[");
    const access = parseLines(app.stderr()).find(
      (entry) => entry.fields?.message === ACCESS_LINE && entry.fields?.request_id === id,
    );
    expect(access).toBeDefined();
    expect(access!.fields.status_code).toBe(200);
    expect(app.stdout()).toBe("");
  });

  test("log_output: stdout keeps default text format with empty stderr", async () => {
    upstream = await startOpenAiUpstream({ nonStreamBody: CHAT_COMPLETION });
    app = await spawnApp({
      resourcesFile: resources(upstream.baseUrl),
      logLevel: "info",
      logOutput: "stdout",
    });

    const id = await chat(app);
    const access = await waitForStreamLine(
      () => app!.stdout(),
      (line) => line.includes(ACCESS_LINE) && line.includes(`request_id="${id}"`),
      "plain-text access-log line on stdout",
    );
    await stopAndDrain(app);
    expect(access).toContain("status_code=200");
    expect(access).not.toContain("\x1b[");
    expect(() => JSON.parse(access)).toThrow();
    expect(app.stdout()).not.toContain("\x1b[");
    expect(app.stderr()).toBe("");
  });

  test("ignored-key warnings respect log_format: json and log_output: stdout even at log_level: error", async () => {
    app = await spawnApp({
      resourcesFile: '_format_version: "2"\n',
      logLevel: "error",
      logFormat: "json",
      logOutput: "stdout",
      extraEnv: { AISIX_ADMIN__TSL: "on" },
    });

    await waitForStreamLine(
      () => app!.stdout(),
      (line) => line.includes("AISIX_ADMIN__TSL"),
      "JSON ignored-key warning on stdout",
    );
    await stopAndDrain(app);
    expect(app.stdout()).not.toContain("\x1b[");
    const warning = parseLines(app.stdout()).find((entry) =>
      String(entry.fields?.message ?? "").includes("AISIX_ADMIN__TSL"),
    );
    expect(warning).toBeDefined();
    expect(warning!.level).toBe("WARN");
    expect(warning!.target).toBe("aisix::config");
    expect(app.stderr()).toBe("");
  });

  test("YAML log_format: json and log_output: stdout emit single-line JSON to stdout only", async () => {
    upstream = await startOpenAiUpstream({ nonStreamBody: CHAT_COMPLETION });
    app = await spawnApp({
      resourcesFile: resources(upstream.baseUrl),
      logLevel: "info",
      logFormat: "json",
      logOutput: "stdout",
    });

    const id = await chat(app);
    await waitForStreamLine(
      () => app!.stdout(),
      (line) => line.includes(ACCESS_LINE) && line.includes(id),
      "JSON access-log line on stdout",
    );
    await stopAndDrain(app);

    const rawStdout = app.stdout();
    expect(rawStdout).not.toContain("\x1b[");
    const parsed = parseLines(rawStdout);

    const boot = parsed.find((entry) => entry.fields?.message === BOOT_LINE);
    expect(boot, "boot line must be present").toBeDefined();
    expect(boot!.level).toBe("INFO");
    expect(boot!.fields.format).toBe("json");
    expect(boot!.fields.output).toBe("stdout");
    expect(boot!.fields.level).toBe("info");

    const access = parsed.find(
      (entry) => entry.fields?.message === ACCESS_LINE && entry.fields?.request_id === id,
    );
    expect(access, "access-log line must be present").toBeDefined();
    expect(access!.target).toBe("aisix_obs::access_log");
    expect(access!.fields.status_code).toBe(200);
    expect(access!.fields.request_id).toBe(id);
    expect(access!.span?.peer).toMatch(/^127\.0\.0\.1:\d+$/);

    expect(app.stderr()).toBe("");
  });

  test("env vars override defaults to emit JSON on stdout only", async () => {
    upstream = await startOpenAiUpstream({ nonStreamBody: CHAT_COMPLETION });
    app = await spawnApp({
      resourcesFile: resources(upstream.baseUrl),
      logLevel: "info",
      extraEnv: {
        AISIX_OBSERVABILITY__LOG_FORMAT: "json",
        AISIX_OBSERVABILITY__LOG_OUTPUT: "stdout",
      },
    });

    const id = await chat(app);
    await waitForStreamLine(
      () => app!.stdout(),
      (line) => line.includes(ACCESS_LINE) && line.includes(id),
      "env-overridden JSON access-log line on stdout",
    );
    await stopAndDrain(app);

    expect(app.stdout()).not.toContain("\x1b[");
    const parsed = parseLines(app.stdout());
    const access = parsed.find(
      (entry) => entry.fields?.message === ACCESS_LINE && entry.fields?.request_id === id,
    );
    expect(access).toBeDefined();
    expect(access!.fields.status_code).toBe(200);
    expect(app.stderr()).toBe("");
  });

  test("rejects invalid log_format and log_output env values at startup", async () => {
    await expect(
      spawnApp({
        resourcesFile: '_format_version: "2"\n',
        extraEnv: { AISIX_OBSERVABILITY__LOG_FORMAT: "xml" },
      }),
    ).rejects.toThrow(/observability\.log_format.*AISIX_OBSERVABILITY__LOG_FORMAT/);

    await expect(
      spawnApp({
        resourcesFile: '_format_version: "2"\n',
        extraEnv: { AISIX_OBSERVABILITY__LOG_OUTPUT: "file" },
      }),
    ).rejects.toThrow(/observability\.log_output.*AISIX_OBSERVABILITY__LOG_OUTPUT/);
  });
});
