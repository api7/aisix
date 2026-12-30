import { createServer, type Server } from "node:http";
import { pickFreePort } from "./ports.js";

// Letters survive percent-encoding inside the signed form body, so
// plain-letter markers are detectable in the raw request the mock receives.
export const RISKY_MARKER = "aigblockmarker";
export const WATCH_MARKER = "aigwatchmarker";
export const MASK_MARKER = "aigmaskmarker";
/** Answered `mask` with no `Desensitization`: nothing to rewrite with. */
export const BARE_MASK_MARKER = "aigbaremaskmarker";
/** Masked like MASK_MARKER, but only in a call that carries a `sessionId`
 * (the windows of a stream, not the pass at its end). */
export const SESSION_MASK_MARKER = "aigsessionmkr";

export interface AigMockRequest {
  action: string;
  service: string;
  sessionId?: string;
  chatId?: string;
  content: string;
  raw: string;
}

export interface AigMockOptions {
  /** Delay the answer to a call that carries no `sessionId` (the pass at a
   * stream's end, or a non-streamed check). */
  sessionlessDelayMs?: number;
}

export interface AigMock {
  baseUrl: string;
  requests: AigMockRequest[];
  close(): Promise<void>;
}

// Minimal mock of the green-cip MultiModalGuard RPC endpoint. Parses the
// form-urlencoded body, extracts Action + Service + the ServiceParameters
// JSON (content / sessionId / chatId), and answers the documented
// response shape with an overall Data.Suggestion. It does NOT verify the
// signature — signature correctness is pinned by a known-vector unit
// test in the dispatcher crate.
export async function startAigMock(opts: AigMockOptions = {}): Promise<AigMock> {
  const requests: AigMockRequest[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const params = new URLSearchParams(raw);
      const action = params.get("Action") ?? "";
      const service = params.get("Service") ?? "";
      let content = "";
      let sessionId: string | undefined;
      let chatId: string | undefined;
      try {
        const sp = JSON.parse(params.get("ServiceParameters") ?? "{}");
        content = typeof sp.content === "string" ? sp.content : "";
        sessionId = typeof sp.sessionId === "string" ? sp.sessionId : undefined;
        chatId = typeof sp.chatId === "string" ? sp.chatId : undefined;
      } catch {
        // leave defaults
      }
      requests.push({ action, service, sessionId, chatId, content, raw });
      // The real service refuses whitespace-only content as a business
      // error on an HTTP 200.
      if (content.trim() === "") {
        res.statusCode = 200;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify({ Code: 400, Message: "content is blank", RequestId: "mock-aig-blank" }));
        return;
      }

      const bare = content.includes(BARE_MASK_MARKER);
      const suggestion = content.includes(RISKY_MARKER)
        ? "block"
        : content.includes(MASK_MARKER) || bare || (sessionId !== undefined && content.includes(SESSION_MASK_MARKER))
          ? "mask"
          : content.includes(WATCH_MARKER)
            ? "watch"
            : "pass";
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      const detail =
        suggestion === "mask"
          ? {
              Type: "sensitiveData",
              Level: "S2",
              Suggestion: "mask",
              Result: [
                {
                  Label: "1814",
                  Level: "S2",
                  // The doc-shaped desensitized rewrite of the submitted
                  // content — what the DP must write back into the body.
                  Ext: bare
                    ? { SensitiveData: [BARE_MASK_MARKER] }
                    : {
                        Desensitization: content
                          .replaceAll(MASK_MARKER, "[MASKED]")
                          .replaceAll(SESSION_MASK_MARKER, "[MASKED]"),
                        // Each distinct value once, however often it occurs.
                        SensitiveData: [MASK_MARKER, SESSION_MASK_MARKER].filter((m) => content.includes(m)),
                      },
                },
              ],
            }
          : {
              Type: "contentModeration",
              Level: suggestion === "block" ? "high" : "none",
              Suggestion: suggestion,
              Result: [
                {
                  Label:
                    suggestion === "block" ? "violent_incidents" : "nonLabel",
                  Level: suggestion === "block" ? "high" : "none",
                },
              ],
            };
      const answer = () => res.end(
        JSON.stringify({
          Code: 200,
          Message: "OK",
          RequestId: "mock-aig-req-1",
          Data: {
            Detail: [detail],
            Suggestion: suggestion,
          },
        }),
      );
      if (sessionId === undefined && opts.sessionlessDelayMs) setTimeout(answer, opts.sessionlessDelayMs);
      else answer();
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    requests,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

