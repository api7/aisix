import { createServer } from "node:http";
import { createServer as createTlsServer } from "node:https";
import { expect, test } from "vitest";

test("a mock server outlasts a test's pauses without closing idle connections", () => {
  for (const server of [createServer(), createTlsServer()]) {
    expect(server.keepAliveTimeout).toBeGreaterThanOrEqual(60_000);
  }
});
