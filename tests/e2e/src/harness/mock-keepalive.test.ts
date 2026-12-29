import { Agent, createServer, get } from "node:http";
import { createServer as createTlsServer } from "node:https";
import type { AddressInfo } from "node:net";
import { expect, test } from "vitest";

test("a mock server outlasts a test's pauses without closing idle connections", () => {
  for (const server of [createServer(), createTlsServer()]) {
    expect(server.keepAliveTimeout).toBeGreaterThanOrEqual(60_000);
  }
});

test("closing a mock server while it finishes a response does not wait for the client to drop the connection", async () => {
  let finish = () => {};
  const server = createServer((_req, res) => {
    res.write("data: [DONE]\n\n");
    finish = () => res.end();
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const agent = new Agent({ keepAlive: true });
  try {
    const { port } = server.address() as AddressInfo;
    let body = "";
    let closed: Promise<void> | undefined;
    const ended = new Promise<void>((resolve, reject) => {
      get({ host: "127.0.0.1", port, agent }, (res) => {
        res.on("data", (chunk: Buffer) => {
          body += chunk.toString();
          // The client has its answer; the mock has not ended the response.
          closed = new Promise((done) => server.close(() => done()));
          finish();
        });
        res.on("end", resolve);
      }).on("error", reject);
    });
    await ended;
    await closed;
    expect(body).toBe("data: [DONE]\n\n");
  } finally {
    agent.destroy();
  }
}, 5_000);
