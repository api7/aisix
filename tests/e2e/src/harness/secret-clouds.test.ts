import { expect, test } from "vitest";
import { errorCodes } from "./secret-clouds.js";

test("a cloud's refusal is named by its codes and nothing else of its answer", () => {
  const text = "canary";
  for (const [answer, shown] of [
    [{ __type: "AccessDeniedException", Message: text }, " (AccessDeniedException)"],
    [{ error: "invalid_client", error_description: text, error_codes: [7000222] }, " (invalid_client, 7000222)"],
    [
      { error: { code: "Forbidden", message: text, innererror: { code: "ForbiddenByRbac" } } },
      " (Forbidden, ForbiddenByRbac)",
    ],
    [
      { error: { code: 403, message: text, status: "PERMISSION_DENIED", details: [{ reason: "SERVICE_DISABLED" }, {}] } },
      " (403, PERMISSION_DENIED, SERVICE_DISABLED)",
    ],
    [{ __type: `not a code: ${text}` }, ""],
    [null, ""],
  ] as const) {
    expect(errorCodes(JSON.stringify(answer))).toBe(shown);
  }
  expect(errorCodes(`<html>${text}`)).toBe("");
});
