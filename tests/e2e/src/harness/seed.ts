import { randomUUID } from "node:crypto";

import { waitConfigPropagation } from "./admin.js";
import { EtcdClient } from "./etcd.js";

/**
 * Seeds resources by writing canonical resource documents straight to
 * etcd — the same front door the control plane uses in managed mode,
 * where the Admin API is not in the write path. The
 * interface mirrors `AdminClient`'s create methods (same body shapes,
 * same `{id, value}` return with a generated id), so call sites migrate
 * mechanically: `admin.createModel({...})` → `seed.createModel({...})`.
 *
 * The document written is exactly the caller-supplied body — the
 * canonical resource shape from `schemas/resources/`. The loader fills
 * serde defaults on load, so a sparse document loads with the same
 * defaults the schema documents.
 *
 * There is no synchronous validation on this path: a malformed
 * document is silently skipped by the loader and the test then times
 * out in `waitConfigPropagation`. Keep seed bodies aligned with the
 * schemas, and probe propagation with a positive condition.
 */
export class SeedClient {
  constructor(
    private readonly etcd: EtcdClient,
    private readonly prefix: string,
  ) {}

  async createModel(
    model: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("models", model);
  }

  async createApiKey(
    key: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("api_keys", key);
  }

  async createProviderKey(
    pk: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    // Same defaulting as AdminClient.createProviderKey: cp-api always
    // writes `provider` + `adapter`, so the seeded document carries the
    // OpenAI-compatible pair unless a test overrides them.
    return this.put("provider_keys", { provider: "openai", adapter: "openai", ...pk });
  }

  /**
   * Seeds a `pricing` document under this client's prefix.
   *
   * Which prefix the client was built with is the whole point: an
   * environment-prefix client writes the environment's own price, a
   * client built on `<prefix>/global` writes the shared catalog entry.
   * The gateway prefers the former.
   */
  async createPricing(
    pricing: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("pricing", pricing);
  }

  /** The raw etcd bytes of a seeded document, for round-trip checks. */
  async raw(kind: string, id: string): Promise<string | undefined> {
    return this.etcd.get(`${this.prefix}/${kind}/${id}`);
  }

  async createObservabilityExporter(
    exporter: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("observability_exporters", exporter);
  }

  /**
   * Seeds a guardrail and, unless `attach` is false, the env-scoped
   * attachment that puts it in force.
   *
   * A guardrail's scope comes only from its attachments — an unattached
   * one governs nothing (AISIX-Cloud#1450 retired the fallback that used
   * to apply a zero-attachment guardrail to the whole environment, because
   * keying on the ABSENCE of rows made removing a guardrail's last
   * attachment WIDEN it). Attaching by default mirrors the console, which
   * always writes an attachment alongside the guardrail; a test that
   * manages its own scope passes `{ attach: false }` and writes the
   * attachment it wants.
   */
  async createGuardrail(
    guardrail: Record<string, unknown>,
    opts: { attach?: boolean } = {},
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    const created = await this.put("guardrails", guardrail);
    if (opts.attach !== false) {
      await this.attachGuardrailToEnv(created.id);
    }
    return created;
  }

  /** Env-scope attachment: the guardrail applies to every request. */
  async attachGuardrailToEnv(
    guardrailID: string,
    priority = 100,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("guardrail_attachments", {
      guardrail_id: guardrailID,
      scope_type: "env",
      priority,
    });
  }

  /** Model-scope attachment: the guardrail applies to one model's traffic. */
  async attachGuardrailToModel(
    guardrailID: string,
    modelID: string,
    priority = 100,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("guardrail_attachments", {
      guardrail_id: guardrailID,
      scope_type: "model",
      scope_id: modelID,
      priority,
    });
  }

  async createCachePolicy(
    policy: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("cache_policies", policy);
  }

  async createRateLimitPolicy(
    policy: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("rate_limit_policies", policy);
  }

  async createOidcProvider(
    provider: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("oidc_providers", provider);
  }

  async createClaimMapping(
    mapping: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("claim_mappings", mapping);
  }

  /** Route-scope attachment: the guardrail applies to one passthrough route's traffic. */
  async attachGuardrailToRoute(
    guardrailID: string,
    routeID: string,
    priority = 100,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("guardrail_attachments", {
      guardrail_id: guardrailID,
      scope_type: "passthrough_route",
      scope_id: routeID,
      priority,
    });
  }

  async createPassthroughRoute(
    route: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    return this.put("passthrough_routes", route);
  }

  /**
   * Overwrite the document at `<prefix>/<kind>/<id>` — the seed-side
   * equivalent of an Admin API PUT. Propagation is asynchronous; probe
   * it with the case's `waitConfigPropagation` condition as with
   * creates.
   */
  async update(
    kind: string,
    id: string,
    value: Record<string, unknown>,
  ): Promise<void> {
    await this.etcd.put(`${this.prefix}/${kind}/${id}`, JSON.stringify(value));
  }

  /** Remove `<prefix>/<kind>/<id>` so the loader drops the resource. */
  async delete(kind: string, id: string): Promise<void> {
    await this.etcd.delete(`${this.prefix}/${kind}/${id}`);
  }

  /**
   * Write and delete a throwaway `pricing` row under this prefix and
   * resolve to the delete's etcd revision. The gateway's applied
   * revision reaching it means this prefix's watch has processed every
   * earlier write, and the row leaves nothing behind in the snapshot.
   */
  async revisionMarker(): Promise<number> {
    const id = randomUUID();
    const key = `${this.prefix}/pricing/${id}`;
    await this.etcd.put(key, JSON.stringify({ key: `e2e-sync/${id}`, input_per_1k: 0, output_per_1k: 0 }));
    return this.etcd.delete(key);
  }

  private async put(
    kind: string,
    value: Record<string, unknown>,
  ): Promise<{ id: string; value: Record<string, unknown> }> {
    // The Admin API generates a UUID server-side; here the harness is
    // the writer, so it generates one — the id lives in the key
    // (`<prefix>/<kind>/<id>`), not in the document.
    const id = randomUUID();
    await this.etcd.put(`${this.prefix}/${kind}/${id}`, JSON.stringify(value));
    return { id, value };
  }
}

/**
 * Resolve once `GET /status/config` reflects every write made so far
 * under each of `seeds`' prefixes.
 *
 * The gateway publishes a snapshot before it records the status of that
 * snapshot, so a request served from a new row does not mean
 * `/status/config` counts it yet. `applied.applied_revision` and
 * `applied.resource_counts` are recorded together, so once the applied
 * revision reaches a marker written after the writes in question, the
 * counts read with it include them.
 *
 * Each watched prefix has its own watch stream and the applied revision
 * is the highest any stream has applied, so the prefixes are marked one
 * at a time: a marker only proves its own stream caught up, and with no
 * concurrent writer nothing reaches an earlier prefix after its marker.
 */
export async function waitStatusConfigSynced(
  metricsUrl: string,
  ...seeds: SeedClient[]
): Promise<StatusConfigApplied> {
  let applied: StatusConfigApplied | undefined;
  for (const seed of seeds) {
    const marker = await seed.revisionMarker();
    await waitConfigPropagation(async () => {
      const res = await fetch(`${metricsUrl}/status/config`);
      if (!res.ok) return false;
      applied = ((await res.json()) as { applied?: StatusConfigApplied }).applied;
      return (applied?.applied_revision ?? 0) >= marker;
    });
  }
  if (!applied) throw new Error("waitStatusConfigSynced: no seed client given");
  return applied;
}

/** The `applied` block of `GET /status/config`. */
export interface StatusConfigApplied {
  applied_revision?: number;
  resource_counts: Record<string, number>;
}
