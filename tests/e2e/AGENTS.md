# AGENTS.md — end-to-end specs

Applies to specs under `src/cases/`. The repo root `AGENTS.md` carries the
general testing policy; this file covers what is specific to this harness.

## A readiness gate must imply everything the spec then asserts

Seeded resources reach the gateway as etcd watch events applied in revision
order, so waiting on resource *N* proves only that everything written up to *N*
has landed. Gating on a resource seeded in the middle of `beforeAll` and then
asserting on ones written after it is a race — and test ordering hides it,
because a later test in the same file runs against an already-warm snapshot.

Seed every caller API key after every other resource, then gate on that key
authenticating (`GET /v1/models` returning `200`). That single condition implies
the whole seed set is in the snapshot.

Two things the gate must not be:

- **A request that exercises the behavior under test.** The gate would then
  fail by exhausting its timeout instead of by an assertion, hiding what
  actually broke.
- **Wrapped in a catch-all that swallows every error.** A `401` before the key
  propagates is the normal transient state, but an upstream, transport, or
  invalid-response failure must surface as itself rather than as a timeout.
  Prefer a gate that cannot throw (`ProxyClient.listModels`) over a `try/catch`
  around an SDK call.

## `/status/config` lags the snapshot requests are served from

The supervisor publishes a batch's snapshot before it records that batch in
`/status/config`, so a request that sees a new row says nothing about the
status counts. Read `applied.resource_counts` through
`waitStatusConfigSynced(app.metricsUrl, ...seeds)` (`harness/seed.ts`), passing
a `SeedClient` for every prefix written to: it returns counts that include
every write made under those prefixes before the call. Polling a count until
it reaches an expected value is fine; a baseline read once and later compared
against is the race.

## A log line is never readable when the request that produced it returns

The gateway hands every event to a bounded queue drained by a dedicated
writer thread, so the request path never blocks on the log descriptor
(`crates/aisix-obs/src/log_writer.rs`); the harness then drains the child's
pipe from its own event loop. Neither hop is ordered against the HTTP
response, so `app.output()` read straight after a request routinely does
not contain that request's access-log line — the read passes only when the
machine happens to be idle.

Wait for it: `waitForLogLine(app, pred, what)`, or `waitForLogLines` for a
lower bound on how many. Reading `output()` once is correct for a line the
gateway wrote before `spawnApp` resolved (a boot warning, a configuration
rejected at startup), and for one that the queue and its writer — both
FIFO — must have delivered before a line the spec has already waited for.

**`waitForLogLines(…, n, …)` returns the moment the *n*th line is visible,
so it bounds a count from below and never from above.** A spec asserting
"exactly *n*" — one line per request, one warning per outage — needs a
barrier that provably follows the last line it is counting, not a wait for
the first. The barrier is a later request's own access-log line: whatever
that request's predecessors wrote is ahead of it in the queue.

## A test that waits for an exported event belongs in `test.concurrent`

The gateway's exporters flush on an interval, so a test that reads its usage
event back waits most of a second for it, and a file with hundreds of them
runs for minutes one at a time. Give each test its own model, key or request
id to find its event by, and mark it concurrent; a test that asserts over
everything a mock received has to stay sequential.

## etcd is per-fork, and on CI it must be there

CI runs one etcd cluster per vitest fork and hands each fork its own
(`AISIX_E2E_ETCD_ENDPOINTS`, mapped by `VITEST_POOL_ID`). Two
consequences a spec author cannot see from the call sites they would
otherwise copy:

- `etcdEndpoint()` is the only permitted way to name an etcd; any other
  pins one fork's cluster while the spawned gateway talks to its own.
  `harness/etcd-endpoint.test.ts` fails the build on reading
  `AISIX_E2E_ETCD*` or writing a loopback literal on a port CI publishes
  its etcd clusters on; any other port passes it.

- **`ping()` throws on CI**, and locally once an endpoint is named in the
  environment, so the familiar
  `if (!(await etcd.ping())) ctx.skip()` prologue is an escape hatch only
  for a developer with no etcd running; do not add a second
  `if (process.env.CI) throw` beside it. On CI a
  skipped file contributes no assertions while the leg still reports
  green, and with a cluster per fork one dead endpoint would take out
  only the share of the suite bound to it — quietly.
