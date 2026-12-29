# Releasing

How an AISIX OSS release is cut.

## 1. Tag

```bash
git tag vX.Y.Z <commit>
git push origin vX.Y.Z
```

Pushing the tag triggers two workflows:

- **`docker-image.yml`** builds and publishes
  `ghcr.io/api7/aisix:X.Y.Z` (plus `:sha-<short>`, and `:latest` when
  `X.Y.Z` is the highest stable tag — an older line's patch leaves it,
  except on `release/1.10` and earlier: before tagging a patch there, remove
  the steps in that branch's `docker-image.yml` that move `:latest` and
  `openapi-latest.json`; a version
  tag is published in full only, with no `:X.Y` or `:X` abbreviation),
  mirrors the release tag to `docker.io/api7/aisix` for private/offline
  deployments, signs the images with cosign, and stamps the version into the
  binary so a running gateway self-reports `X.Y.Z` (`--version`, `Server`
  header) and `X.Y.Z+sha-<short>` in its managed-mode heartbeat. Every tag
  is a `linux/amd64` + `linux/arm64` manifest list: one native runner per
  architecture, assembled and signed by the workflow's `merge` job, which
  fails if a published tag is missing either platform. Each of those tags
  also ships a `-fips` twin (`:X.Y.Z-fips`, `:latest-fips`, ...), the FIPS
  140-3 build, from its own legs of the same workflow. A failing `-fips` leg
  does not hold back the default images, so check that `:X.Y.Z-fips` was
  published before announcing the release. The `-fips` binary names its
  module in `--version` (`aisix X.Y.Z (AWS-LC FIPS <version>)`) and logs
  `FIPS 140-3 mode is on` at startup whatever the log level.
- **`release-draft.yml`** creates a **draft** GitHub Release for the tag. The
  draft already leads with a version-stamped **Get started + Download** header
  (from [`.github/release-notes-header.md`](.github/release-notes-header.md):
  docs, gateway quickstart, and the `docker pull` command), then a commented
  curated-notes scaffold to fill in, then GitHub's auto-generated **What's
  Changed** list as a starting skeleton.

### PGO applies to the stable release tag only — and it is fail-closed there

The `vX.Y.Z` image is profile-guided-optimized (#967): the image build
(`scripts/build-image-binary.sh pgo`, run natively on each architecture's
runner) compiles an instrumented gateway, drives the committed training matrix
(`bench/pgo-training/`) against it, and rebuilds with the merged profile.
Any phase failing — instrumented build, training, profile merge, optimized
build — fails the image build; there is no fallback to a plain build. After
the push, the workflow asserts the `pgo-verified.json` proof marker inside
the image (shape count, profile size) before signing. If a release build
fails in a PGO phase, fix the cause; never ship around it. Each architecture
trains and asserts its own profile on its own native runner — an instrumented
binary cannot self-train under emulation, which is why the workflow builds
natively rather than under QEMU. To inspect a shipped image's marker (the
command runs the image, so read the other architecture's from a host of that
architecture):

```bash
docker run --rm --entrypoint cat ghcr.io/api7/aisix:X.Y.Z \
  /usr/local/share/aisix/pgo-verified.json
```

**`-rc.N` and `:dev` images are NOT PGO'd** — PGO cost ~20 min on every
one of the ~40 main pushes per cycle and none of those images are what a
customer runs. `-rc.N` builds the same `release` profile (fat LTO) as the
stable tag; `:dev` builds the `release-thin` profile (thin LTO). Two things
follow, and both belong to the release flow:

- **The QA'd candidate is not bit-identical to the shipped image.** PGO
  changes code layout, inlining and block ordering — never semantics; the
  workspace contains no `unsafe`, so there is no undefined behaviour for a
  different inlining decision to expose. The functional QA result therefore
  still describes the shipped build. What it does *not* describe is the
  released image's performance: any perf number must come from a `vX.Y.Z`
  image or a local `scripts/build-image-binary.sh pgo` build, never from
  `:dev` or an rc.
- **The release tag is the first build to run the PGO pipeline on that
  commit**, so a training-shape regression surfaces *after* QA has passed —
  the most expensive moment to find it, since the fix moves the commit and
  costs a fresh rc plus a re-run of QA. Pre-flight it instead, and do it
  **concurrently, not as a gate before tagging**: the check needs only the
  candidate's commit, which `vX.Y.Z-rc.N` already fixes, so fire it as soon
  as the candidate is cut and read the verdict when you come to tag. It
  builds the exact three-phase path and asserts the proof marker, publishing
  only a scratch `:ci-test-<short>` tag that moves no pointer — and it finishes well
  inside the QA window, so it costs no extra wall clock. Blocking on it at
  tag time would put ~30 minutes on the critical path of every release for a
  result that was already knowable hours earlier.

`--ref` takes a **branch or tag name, never a raw commit SHA**, so dispatch on
the release line's branch — at this point its HEAD *is* the candidate commit.
Do NOT dispatch on the `vX.Y.Z-rc.N` tag: a tag ref makes metadata-action
re-emit the candidate's own image tags, republishing the very artifact QA is
testing as a PGO'd build QA never saw. A branch ref publishes one GHCR
`:ci-test-<short>` and nothing else (never `:sha-*`, which the resident
environments' image updaters follow).

```bash
# when the candidate is cut — fire and carry on
gh workflow run docker-image.yml --ref release/<X.Y> -f pgo=true
# confirm it caught the candidate commit and not a later push to the branch
gh run list --workflow=docker-image.yml --limit 1 --json databaseId,headSha --jq '.[0]'
# when you come to tag — a lookup, not a wait
gh run view <run-id> --json conclusion --jq .conclusion
```

Local note: each retrained profile is content-addressed, so repeated local
PGO builds accumulate artifacts in `target-pgo-gen/` and `target-pgo/`;
delete them to reclaim.

## 2. Polish the release notes

Edit the draft before publishing. The Get-started/Download header and the
full-changelog link are already in place, and a commented **curated-notes
scaffold** sits between the header's `---` divider and the What's Changed list —
fill it in, then delete the comment. House style (see the
[published releases](https://github.com/api7/aisix/releases) for examples):

- Lead with a short narrative line when the release has one (e.g. "AISIX
  becomes a gateway for AI agents"), then 3–6 **highlights** in plain
  language. Group the remainder under themed sections (routing, guardrails,
  API surface, security, observability).
- **Breaking changes get their own ⚠️ section**, with the old → new config
  spelling and what to update.
- Reference only public artifacts: this repo's PR numbers are fine; never
  cite internal issue trackers.
- Describe each feature by its own function — no comparisons against other
  products.
- Keep the download/install details in the header block; don't hand-add a
  second install snippet at the bottom.

If the header text itself needs to change (new docs URL, extra image
registry), edit `.github/release-notes-header.md` — not each release by hand.

## 3. Publish

Publish the draft and mark it **Latest**. Give it a descriptive title when the
release has a headline feature (e.g. `v0.2.0 — Semantic routing`), or just the
version for patch releases.
