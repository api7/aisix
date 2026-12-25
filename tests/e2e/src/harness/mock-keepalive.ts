import http from "node:http";
import https from "node:https";
import { syncBuiltinESMExports } from "node:module";

// Vitest setup file. Node closes a server's idle connection after a few
// seconds. A test that pauses that long races the close against the gateway
// reusing the connection from its pool, and the request that loses fails as
// "connection closed before message completed": a 502, or a retry the test did
// not ask for. So every mock server a case file creates keeps idle connections
// open for longer than any test pauses; one that needs a timeout sets its own.
for (const module of [http, https]) {
  const create = module.createServer as (...args: unknown[]) => http.Server;
  Object.assign(module, {
    createServer: (...args: unknown[]) => {
      const server = create(...args);
      server.keepAliveTimeout = 120_000;
      server.headersTimeout = 125_000;
      return server;
    },
  });
}
syncBuiltinESMExports();
