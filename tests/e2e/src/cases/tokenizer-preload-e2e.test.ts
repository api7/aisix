import { readdir, readFile } from "node:fs/promises";
import { setTimeout as sleep } from "node:timers/promises";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  fileId,
  keyHash,
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the first request whose tokens the gateway counts itself does not pay
// for loading the tokenizer table. The gateway loads the table that most
// models use in the background when it starts; loaded by the first count, it
// would hold up every other connection of the worker that counts.
//
// How long a load takes depends on the machine and on the build, so the
// yardstick is another load in the same process: `gpt-4` needs a table of its
// own, which is loaded at its first use and takes about half as long. A first
// count that loads the default table takes longer than gpt-4's first count,
// one that finds it loaded takes a small fraction of it.

const CALLER_PLAINTEXT = "sk-tokenizer-preload";
// A name no tokenizer table is known for, like those of most vendors.
const VENDOR_MODEL = "tokenizer-preload-vendor";
const MODELS = [VENDOR_MODEL, "gpt-oss-20b", "gpt-4"];

const ANSWER = {
  id: "chatcmpl-tokenizer-preload",
  object: "chat.completion",
  created: 1,
  model: "relay",
  choices: [
    { index: 0, message: { role: "assistant", content: "Hello world" }, finish_reason: "stop" },
  ],
};

let upstream: OpenAiUpstream | undefined;
let app: SpawnedApp | undefined;

beforeAll(async () => {
  upstream = await startOpenAiUpstream({
    // The first answer reports its usage, all others leave it to the gateway.
    scriptedResponses: [
      {
        nonStreamBody: {
          ...ANSWER,
          usage: { prompt_tokens: 8, completion_tokens: 2, total_tokens: 10 },
        },
      },
    ],
    nonStreamBody: ANSWER,
  });
  app = await spawnApp({
    workers: 1,
    resourcesFile: `
_format_version: "2"
provider_keys:
  - id: ${fileId("provider_keys/tokenizer-preload")}
    display_name: tokenizer-preload
    provider: openai
    api_key: sk-mock
    api_base: ${upstream.baseUrl}/v1
models:
${MODELS.map(
  (model) => `  - id: ${fileId(`models/${model}`)}
    display_name: ${model}
    provider: openai
    model_name: ${model}
    provider_key_id: ${fileId("provider_keys/tokenizer-preload")}
`,
).join("")}api_keys:
  - id: ${fileId("api_keys/tokenizer-preload")}
    display_name: tokenizer-preload
    key_hash: ${keyHash(CALLER_PLAINTEXT)}
    allowed_models: ["*"]
`,
  });
});

afterAll(async () => {
  await app?.exit();
  await upstream?.close();
});

/** Waits until the loading thread is gone. It only takes its name once it runs, hence the 250 ms. */
async function loadingDone(pid: number): Promise<void> {
  for (let gone = 0; gone < 5; ) {
    await sleep(50);
    const tasks = await readdir(`/proc/${pid}/task`);
    const names = await Promise.all(
      tasks.map((task) => readFile(`/proc/${pid}/task/${task}/comm`, "utf8").catch(() => "")),
    );
    gone = names.includes("token-preload\n") ? 0 : gone + 1;
  }
}

/** Milliseconds until the answer is there, usage included. */
async function chat(model: string): Promise<number> {
  const start = performance.now();
  const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({ model, messages: [{ role: "user", content: "hi" }] }),
  });
  const text = await res.text();
  const took = performance.now() - start;
  expect(res.status, text).toBe(200);
  expect(JSON.parse(text).usage?.total_tokens, text).toBeGreaterThan(0);
  return took;
}

describe.runIf(process.platform === "linux")("tokenizer table preload", () => {
  test("the first count of a fresh gateway finds the default table loaded", async () => {
    await loadingDone(app!.pid);
    // Nothing to count here. It takes the other first-time costs, such as
    // opening the connections.
    await chat(VENDOR_MODEL);

    const vendor = await chat(VENDOR_MODEL);
    const gptOss = await chat("gpt-oss-20b");
    const gpt4 = await chat("gpt-4");
    const took = `first counts in ms: ${vendor} (vendor), ${gptOss} (gpt-oss), ${gpt4} (gpt-4)`;
    expect(vendor, took).toBeLessThan(gpt4 / 2);
    expect(gptOss, took).toBeLessThan(gpt4 / 2);
  });
});
