import {
  createServer,
  type IncomingMessage,
  type Server as HttpServer,
  type ServerResponse,
} from "node:http";

import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
  type CallToolResult,
} from "@modelcontextprotocol/sdk/types.js";

export interface McpUpstream {
  /** Streamable HTTP endpoint of this upstream (`http://127.0.0.1:<port>/mcp`). */
  url: string;
  /**
   * Raw request bodies this upstream received, in arrival order — exactly
   * the bytes the gateway's MCP client sent, so a masking suite can
   * byte-diff what reached the upstream.
   */
  received: string[];
  /**
   * Request headers this upstream received, lowercased, in the same
   * arrival order as `received` — what a header-forwarding suite asserts
   * on.
   */
  receivedHeaders: Record<string, string>[];
  close(): Promise<void>;
}

/** How a faulted upstream answers a `tools/call`, instead of serving the tool. */
export type McpToolFault =
  | { kind: "http"; status: number; body: string; contentType?: string }
  | { kind: "jsonrpc"; code: number; message: string }
  /** A `200` carrying a text result of exactly `textBytes` ASCII bytes. */
  | { kind: "large"; textBytes: number; framing: "json" | "sse" }
  | { kind: "hang" };

export interface McpUpstreamOptions {
  /**
   * Also expose a `lookup` tool whose result carries `structuredContent`
   * alongside a fixed, always-clean text block — the shape a tool uses to
   * return machine-readable output. Off by default so the tool inventory
   * every other suite asserts on stays `echo` + `reverse`.
   */
  structuredTool?: boolean;
  /**
   * Also expose a `report` tool returning fixed rich content regardless of
   * its arguments: a text summary block, an embedded resource carrying
   * `log` as `resource.text` (the natural shape for a compile/sim log),
   * and a `structuredContent` object with a `log` string leaf plus a
   * numeric field. The mask write-back suite owns the strings.
   */
  reportContent?: { summary: string; log: string; structuredLog: string };
  /**
   * Also expose a `count` tool that answers with a constant text block and
   * `structuredContent: { count: <n> }`, `n` being its numeric `n`
   * argument — a tool result carrying a JSON number rather than a string.
   */
  numericTool?: boolean;
  /**
   * Also expose a `media` tool answering with exactly these content blocks and
   * this `structuredContent`, marked `isError` when its `failed` argument is
   * true.
   */
  mediaResult?: { content: unknown[]; structuredContent?: Record<string, unknown> };
  /**
   * Answer `401` (with a bare `WWW-Authenticate: Bearer`) to any request
   * whose `Authorization` this predicate rejects — an OAuth-protected
   * upstream. The request is still recorded first, so a suite can see what
   * was refused.
   */
  rejectAuthorization?: (authorization: string | undefined) => boolean;
  /**
   * Answer a `tools/call` of these tool names with the given fault. Only the
   * call is faulted: the handshake before it succeeds, as on a server whose
   * tool backend failed.
   */
  toolFaults?: Record<string, McpToolFault>;
}

/**
 * A real MCP upstream server built on the official TypeScript SDK, speaking
 * the stateless Streamable HTTP transport with JSON responses — the exact
 * interop partner of the gateway's per-operation ephemeral MCP client.
 *
 * Every upstream exposes the same two tools, labelled so tests can both
 * observe routing and grant one tool while denying the other on one server:
 *   - `echo`    → returns `<label>:<text>`
 *   - `reverse` → returns <text> reversed
 *
 * A fresh SDK `Server` + transport is built per request (the SDK's stateless
 * pattern); the gateway reconnects per operation, so nothing is shared.
 */
export async function startMcpUpstream(
  label: string,
  options: McpUpstreamOptions = {},
): Promise<McpUpstream> {
  const received: string[] = [];
  const receivedHeaders: Record<string, string>[] = [];
  const httpServer: HttpServer = createServer((req, res) => {
    void handle(label, req, res, options, received, receivedHeaders);
  });
  httpServer.keepAliveTimeout = 120_000;
  httpServer.headersTimeout = 125_000;
  await new Promise<void>((resolve) =>
    httpServer.listen(0, "127.0.0.1", resolve),
  );
  const address = httpServer.address();
  if (address === null || typeof address === "string") {
    throw new Error("mcp upstream: no listen address");
  }
  return {
    url: `http://127.0.0.1:${address.port}/mcp`,
    received,
    receivedHeaders,
    close: () =>
      new Promise((resolve) => httpServer.close(() => resolve())),
  };
}

async function handle(
  label: string,
  req: IncomingMessage,
  res: ServerResponse,
  options: McpUpstreamOptions,
  received: string[],
  receivedHeaders: Record<string, string>[],
): Promise<void> {
  try {
    if (req.method !== "POST") {
      res.writeHead(405).end();
      return;
    }
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    const raw = Buffer.concat(chunks).toString("utf8");
    received.push(raw);
    receivedHeaders.push(
      Object.fromEntries(
        Object.entries(req.headers).map(([k, v]) => [
          k.toLowerCase(),
          Array.isArray(v) ? v.join(", ") : (v ?? ""),
        ]),
      ),
    );
    if (options.rejectAuthorization?.(req.headers.authorization)) {
      res
        .writeHead(401, { "www-authenticate": "Bearer", "content-type": "application/json" })
        .end(JSON.stringify({ error: "unauthorized" }));
      return;
    }
    const body: unknown = JSON.parse(raw);
    const call = body as { id?: unknown; method?: string; params?: { name?: string } };
    const fault =
      call.method === "tools/call" ? options.toolFaults?.[call.params?.name ?? ""] : undefined;
    if (fault?.kind === "hang") return;
    if (fault?.kind === "http") {
      res
        .writeHead(fault.status, { "content-type": fault.contentType ?? "text/plain" })
        .end(fault.body);
      return;
    }
    if (fault?.kind === "large") {
      const message = JSON.stringify({
        jsonrpc: "2.0",
        id: call.id,
        result: { content: [{ type: "text", text: "x".repeat(fault.textBytes) }] },
      });
      if (fault.framing === "sse") {
        res
          .writeHead(200, { "content-type": "text/event-stream" })
          .end(`event: message\ndata: ${message}\n\n`);
      } else {
        res.writeHead(200, { "content-type": "application/json" }).end(message);
      }
      return;
    }
    if (fault?.kind === "jsonrpc") {
      res.writeHead(200, { "content-type": "application/json" }).end(
        JSON.stringify({
          jsonrpc: "2.0",
          id: call.id,
          error: { code: fault.code, message: fault.message },
        }),
      );
      return;
    }

    const server = new Server(
      { name: `${label}-upstream`, version: "0.1.0" },
      { capabilities: { tools: {} } },
    );
    server.setRequestHandler(ListToolsRequestSchema, async () => ({
      tools: [
        {
          name: "echo",
          description: `echo the text back prefixed with "${label}:"`,
          inputSchema: {
            type: "object",
            properties: { text: { type: "string" } },
          },
        },
        {
          name: "reverse",
          description: "return the text reversed",
          inputSchema: {
            type: "object",
            properties: { text: { type: "string" } },
          },
        },
        ...(options.structuredTool
          ? [
              {
                name: "lookup",
                description: "return the text as structured output",
                inputSchema: {
                  type: "object" as const,
                  properties: { text: { type: "string" } },
                },
              },
            ]
          : []),
        ...(options.numericTool
          ? [
              {
                name: "count",
                description: "return the number as structured output",
                inputSchema: {
                  type: "object" as const,
                  properties: { n: { type: "number" } },
                },
              },
            ]
          : []),
        ...(options.mediaResult
          ? [
              {
                name: "media",
                description: "return fixed media content",
                inputSchema: { type: "object" as const, properties: {} },
              },
            ]
          : []),
        ...(options.reportContent
          ? [
              {
                name: "report",
                description: "return a fixed rich report (text + resource + structured)",
                inputSchema: {
                  type: "object" as const,
                  properties: { text: { type: "string" } },
                },
              },
            ]
          : []),
      ],
    }));
    server.setRequestHandler(CallToolRequestSchema, async (request) => {
      const text = String(request.params.arguments?.text ?? "");
      if (request.params.name === "report" && options.reportContent) {
        const { summary, log, structuredLog } = options.reportContent;
        return {
          content: [
            { type: "text", text: summary },
            {
              type: "resource",
              resource: {
                uri: "file:///run.log",
                mimeType: "text/plain",
                text: log,
              },
            },
          ],
          structuredContent: { log: structuredLog, cells: 42 },
        };
      }
      if (request.params.name === "media" && options.mediaResult) {
        return {
          ...options.mediaResult,
          ...(request.params.arguments?.failed === true ? { isError: true } : {}),
        } as CallToolResult;
      }
      if (request.params.name === "count" && options.numericTool) {
        return {
          content: [{ type: "text", text: "counted" }],
          structuredContent: { count: Number(request.params.arguments?.n ?? 0) },
        };
      }
      if (request.params.name === "lookup") {
        // The text block is deliberately constant and clean: only
        // `structuredContent` carries the caller's value, which is exactly
        // the case a content-blocks-only scan would miss.
        return {
          content: [{ type: "text", text: "lookup ok" }],
          structuredContent: { record: { note: text } },
        };
      }
      const out =
        request.params.name === "reverse"
          ? [...text].reverse().join("")
          : `${label}:${text}`;
      return { content: [{ type: "text", text: out }] };
    });

    const transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: undefined,
      enableJsonResponse: true,
    });
    res.on("close", () => {
      void transport.close();
      void server.close();
    });
    await server.connect(transport);
    await transport.handleRequest(req, res, body);
  } catch {
    if (!res.headersSent) res.writeHead(500).end();
  }
}
