import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, expect, test } from "vitest";
import { EtcdClient } from "./etcd.js";

// The JSON gateway's answer when a proposal is not committed in time.
const TIMED_OUT = JSON.stringify({
  error: "etcdserver: request timed out",
  code: 14,
  message: "etcdserver: request timed out",
});

let server: Server | undefined;

afterEach(async () => {
  await new Promise<void>((r) => (server ? server.close(() => r()) : r()));
  server = undefined;
});

/** A stand-in etcd that answers each request with the next queued reply. */
async function fakeEtcd(replies: Array<[status: number, body: string]>) {
  const seen: string[] = [];
  server = createServer((req, res) => {
    let body = "";
    req.on("data", (c: Buffer) => (body += c.toString("utf8")));
    req.on("end", () => {
      seen.push(`${req.url} ${body}`);
      const [status, reply] = replies.shift() ?? [200, JSON.stringify({ header: { revision: "7" } })];
      res.writeHead(status, { "content-type": "application/json" }).end(reply);
    });
  });
  await new Promise<void>((r) => server!.listen(0, "127.0.0.1", () => r()));
  const { port } = server.address() as AddressInfo;
  return { client: new EtcdClient(`http://127.0.0.1:${port}`), seen };
}

test("a write etcd could not commit in time is sent again", async () => {
  const { client, seen } = await fakeEtcd([[503, TIMED_OUT]]);
  expect(await client.put("/k", "v")).toBe(7);
  expect(seen).toHaveLength(2);
  expect(seen[1]).toBe(seen[0]);
});

test("a write etcd rejects for any other reason fails at once", async () => {
  const { client, seen } = await fakeEtcd([[400, JSON.stringify({ code: 3, message: "bad" })]]);
  await expect(client.put("/k", "v")).rejects.toThrow("etcd put failed (400)");
  expect(seen).toHaveLength(1);
});

test("etcd that stays unavailable fails the write after a bounded wait", async () => {
  const { client, seen } = await fakeEtcd(Array.from({ length: 10 }, () => [503, TIMED_OUT]));
  await expect(client.delete("/k")).rejects.toThrow("etcd deleterange failed (503)");
  expect(seen).toHaveLength(4);
}, 15_000);
