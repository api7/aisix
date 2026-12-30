import { createServer, type Server } from "node:http";
import { pickFreePort } from "./ports.js";

/** The guardrail kinds whose mask comes from the check itself. */
export const MASK_KINDS = ["custom", "bedrock", "lakera", "presidio", "aliyun_ai_guardrail"] as const;
export type MaskKind = (typeof MASK_KINDS)[number];

/** A text with this in it is blocked by every kind; an email is masked. */
export const BLOCK_WORD = "KILLME";
/** Presidio masks a text with this in it without naming what it masked. */
export const UNNAMED_WORD = "UNNAMED";
const EMAIL = "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}";

/** What each kind writes in place of an email, and the name it counts it by. */
export const MASKS: Record<MaskKind, { mask: string; label: string }> = {
  custom: { mask: "<CUSTOM>", label: "custom" },
  bedrock: { mask: "{EMAIL}", label: "EMAIL" },
  lakera: { mask: "[MASKED EMAIL]", label: "EMAIL" },
  presidio: { mask: "<EMAIL_ADDRESS>", label: "EMAIL_ADDRESS" },
  aliyun_ai_guardrail: { mask: "[AIG_EMAIL]", label: "1786" },
};

const SCRIPT = `
  const check = (ctx) => {
    if (ctx.text.includes("${BLOCK_WORD}")) return { action: "block", reason: "word" };
    if (!/${EMAIL}/.test(ctx.text)) return { action: "none" };
    return { action: "mask", segments: ctx.segments.map((s) => s.replace(/${EMAIL}/g, "<CUSTOM>")) };
  };
  export const checkInput = check;
  export const checkOutput = check;
`;

export interface MaskServices {
  url: string;
  /** Every call received, by the kind of guardrail service it was for. */
  calls: { kind: MaskKind; path: string; texts: string[] }[];
  /** The provider part of a guardrail row of `kind` that asks this mock. */
  row(kind: MaskKind): Record<string, unknown>;
  close(): Promise<void>;
}

/**
 * One mock answering for each guardrail service in its own documented shape.
 * Spawn the gateway with `extra: { bedrock_endpoint_url: url }` for `bedrock`.
 */
export async function startMaskServices(): Promise<MaskServices> {
  const calls: MaskServices["calls"] = [];
  const emails = (text: string) => [...text.matchAll(new RegExp(EMAIL, "g"))];
  const answer = (path: string, raw: string): unknown => {
    if (path === "/analyze") {
      const { text } = JSON.parse(raw) as { text: string };
      calls.push({ kind: "presidio", path, texts: [text] });
      const at = (i: number) => [...text.slice(0, i)].length;
      const found = (entity_type: string, start: number, value: string) => ({
        entity_type, start: at(start), end: at(start + value.length), score: 0.9,
      });
      const word = text.indexOf(BLOCK_WORD);
      return [
        ...emails(text).map((m) => found("EMAIL_ADDRESS", m.index, m[0])),
        ...(word >= 0 ? [found("US_SSN", word, BLOCK_WORD)] : []),
      ];
    }
    if (path === "/anonymize") {
      const { text, analyzer_results } = JSON.parse(raw) as {
        text: string;
        analyzer_results: { entity_type: string; start: number; end: number }[];
      };
      calls.push({ kind: "presidio", path, texts: [text] });
      const chars = [...text];
      for (const r of [...analyzer_results].sort((a, b) => b.start - a.start)) {
        chars.splice(r.start, r.end - r.start, `<${r.entity_type}>`);
      }
      if (text.includes(UNNAMED_WORD)) return { text: chars.join("") };
      return { text: chars.join(""), items: analyzer_results.map((r) => ({ entity_type: r.entity_type })) };
    }
    if (path === "/v2/guard") {
      const texts = (JSON.parse(raw) as { messages: { content: string }[] }).messages.map((m) => m.content);
      calls.push({ kind: "lakera", path, texts });
      const payload = texts.flatMap((t, message_id) =>
        emails(t).map((m) => {
          const start = [...t.slice(0, m.index)].length;
          return { message_id, start, end: start + m[0].length, detector_type: "pii/email" };
        }),
      );
      const blocked = texts.some((t) => t.includes(BLOCK_WORD));
      return {
        flagged: blocked || payload.length > 0,
        payload,
        breakdown: [
          { detector_type: "pii/email", detected: payload.length > 0 },
          { detector_type: "prompt_attack", detected: blocked },
        ],
      };
    }
    if (path.startsWith("/guardrail/")) {
      const texts = (JSON.parse(raw) as { content: { text: { text: string } }[] }).content.map((c) => c.text.text);
      calls.push({ kind: "bedrock", path, texts });
      const entities = [
        ...texts.flatMap(emails).map((m) => ({ match: m[0], type: "EMAIL", action: "ANONYMIZED" })),
        ...(texts.some((t) => t.includes(BLOCK_WORD)) ? [{ match: BLOCK_WORD, type: "NAME", action: "BLOCKED" }] : []),
      ];
      if (entities.length === 0) return { action: "NONE", outputs: [], assessments: [] };
      return {
        action: "GUARDRAIL_INTERVENED",
        outputs: texts.map((t) => ({ text: t.replace(new RegExp(EMAIL, "g"), "{EMAIL}") })),
        assessments: [{ sensitiveInformationPolicy: { piiEntities: entities, regexes: [] } }],
      };
    }
    const { content } = JSON.parse(new URLSearchParams(raw).get("ServiceParameters") ?? "{}") as { content: string };
    calls.push({ kind: "aliyun_ai_guardrail", path, texts: [content] });
    // The service lists a value once, however often the text has it.
    const found = [...new Set(emails(content).map((m) => m[0]))];
    const suggestion = content.includes(BLOCK_WORD) ? "block" : found.length > 0 ? "mask" : "pass";
    const detail = {
      Type: "sensitiveData", Level: "S2", Suggestion: suggestion,
      Result: [{
        Label: "1786", Level: "S2",
        Ext: { Desensitization: content.replace(new RegExp(EMAIL, "g"), "[AIG_EMAIL]"), SensitiveData: found },
      }],
    };
    return {
      Code: 200, Message: "OK", RequestId: "mock-aig",
      Data: { Suggestion: suggestion, Detail: suggestion === "pass" ? [] : [detail] },
    };
  };
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const body = JSON.stringify(answer(req.url ?? "/", Buffer.concat(chunks).toString("utf8")));
      res.setHeader("content-type", "application/json");
      res.end(body);
    });
  });
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  const url = `http://127.0.0.1:${port}`;
  const rows: Record<MaskKind, Record<string, unknown>> = {
    custom: { script: SCRIPT, timeout_ms: 5000 },
    bedrock: {
      guardrail_id: "maskservices",
      guardrail_version: "DRAFT",
      region: "us-east-1",
      aws_credentials: { kind: "static", access_key_id: "AKIDMASKSERVICES0001", secret_access_key: "mock" },
      latency_mode: { kind: "serial" },
    },
    lakera: { api_key: "mock", endpoint: url },
    presidio: {
      analyzer_url: url,
      anonymizer_url: url,
      entities: [{ type: "EMAIL_ADDRESS", action: "mask" }, { type: "US_SSN", action: "block" }],
      operator: "replace",
    },
    aliyun_ai_guardrail: {
      region: "cn-shanghai", endpoint: url, access_key_id: "LTAI_E2E", access_key_secret: "mock",
    },
  };
  return {
    url,
    calls,
    row: (kind) => ({ kind, ...rows[kind] }),
    close: () => new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}
