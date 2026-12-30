#!/usr/bin/env bash
# Build the `aisix` binary the container image ships, on the host, for the
# host's own architecture, and stage it where the Dockerfile copies it from:
#
#   bin/aisix-<amd64|arm64>               the binary
#   bin/pgo-verified-<amd64|arm64>.json   PGO proof marker (pgo mode only)
#
# Usage: scripts/build-image-binary.sh <thin|release|pgo> [fips]
#
#   thin     `release-thin` profile (thin LTO) — main/:dev images, local images
#   release  `release` profile (fat LTO, codegen-units 1) — `-rc.N` tags
#   pgo      `release` profile, profile-guided (#967) — stable `vX.Y.Z` tags
#
#   fips     the `-fips` image's binary: the `fips` feature, with the AWS
#            SDK's own crypto restricted to its AWS-LC FIPS backend
#            (`--cfg aws_sdk_fips_only`), in every phase of every mode.
#            Building the AWS-LC FIPS module needs CMake and Go on the host.
#
# The version stamps are read from the environment and compiled in:
# AISIX_BUILD_SHA (short sha) and AISIX_BUILD_VERSION (release tags only); see
# crates/aisix-core/src/version.rs. The cargo target dir is always this
# checkout's own `target/`, never one shared with another worktree.
#
# pgo runs the three phases, FAIL-CLOSED — any phase failing fails the script
# and no binary is staged:
#   A. instrumented build (-Cprofile-generate) in target-pgo-gen/, with
#      LLVM's MachineOutliner off (see the phase A build line below);
#   B. train.sh drives the committed shape matrix through it and merges the
#      .profraw files with the pinned toolchain's own llvm-profdata;
#   C. optimized build (-Cprofile-use) in target-pgo/, so profile builds never
#      share cargo fingerprints with each other or with plain builds. The merged profile
#      is content-addressed (merged-<sha>.profdata) because cargo fingerprints
#      the -Cprofile-use PATH, not the file content.
# The proof marker is written only after phase C succeeds; the docker-image
# workflow asserts it inside the pushed image. Training runs the instrumented
# binary, so a pgo build must run natively on the target architecture.
set -euo pipefail

MODE="${1:?usage: build-image-binary.sh <thin|release|pgo> [fips]}"
VARIANT="${2:-}"
case "$VARIANT" in
    "") FEATURES=(); CFG="" ;;
    fips) FEATURES=(--features fips); CFG="--cfg aws_sdk_fips_only" ;;
    *) echo "unsupported variant: '$VARIANT' (use fips or nothing)" >&2; exit 2 ;;
esac
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." >/dev/null && pwd)"
cd "$ROOT"

# The image is Linux, and the binary links this host's glibc, which must not
# be newer than the runtime image's (the Dockerfile's install step runs it).
[ "$(uname -s)" = Linux ] || { echo "build-image-binary.sh must run on a Linux host" >&2; exit 2; }
case "$(uname -m)" in
    x86_64) ARCH=amd64 ;;
    aarch64) ARCH=arm64 ;;
    *) echo "unsupported host architecture: $(uname -m)" >&2; exit 2 ;;
esac

# jemalloc bakes the build host's page size into the binary, so a 4K-page
# arm64 build aborts at startup on a 64K-page kernel; lg-page 16 runs on both
# (AISIX-Cloud#903, see crates/aisix-server/src/main.rs).
if [ "$ARCH" = arm64 ]; then export JEMALLOC_SYS_WITH_LG_PAGE=16; fi

export AISIX_BUILD_SHA="${AISIX_BUILD_SHA:-}"
export AISIX_BUILD_VERSION="${AISIX_BUILD_VERSION:-}"
export CARGO_TARGET_DIR="$ROOT/target"
# Set explicitly, so a developer's cargo config `build.rustflags` (say
# -Ctarget-cpu=native) cannot reach an image; the PGO phases add their own.
export RUSTFLAGS="$CFG"
unset CARGO_BUILD_RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

OUT="$ROOT/bin"
mkdir -p "$OUT"
rm -f "$OUT/aisix-$ARCH" "$OUT/pgo-verified-$ARCH.json"

# `--locked` fails fast on a stale Cargo.lock instead of resolving fresh deps.
case "$MODE" in
    thin)
        cargo build --locked --profile release-thin -p aisix-server --bin aisix "${FEATURES[@]}"
        install -m 0755 target/release-thin/aisix "$OUT/aisix-$ARCH"
        ;;
    release)
        cargo build --locked --release -p aisix-server --bin aisix "${FEATURES[@]}"
        install -m 0755 target/release/aisix "$OUT/aisix-$ARCH"
        ;;
    pgo)
        PGO_DIR="$ROOT/target-pgo-data"
        # LLVM runs its MachineOutliner on AArch64 by default. It only
        # outlines `minsize` functions (std's `#[optimize(size)]` cold paths),
        # but as a module pass it holds every function's machine code until
        # the whole module is done, and under fat LTO the module is the whole
        # binary: the instrumented compile peaks near 19 GB on arm64 with it
        # and about 9 GB without, as on amd64. The outliner runs after the
        # IR-level counters are placed, so turning it off here changes neither
        # what the profile records nor the shipped binary, which phase C still
        # builds with LLVM's defaults. x86 has no default outlining, so amd64
        # is unaffected. Measured and checked against LLVM's source on Rust
        # 1.93.1 (LLVM 21); recheck on a toolchain bump.
        RUSTFLAGS="$CFG -Cprofile-generate=$PGO_DIR -Cllvm-args=-enable-machine-outliner=never" CARGO_TARGET_DIR="$ROOT/target-pgo-gen" \
            cargo build --locked --release -p aisix-server --bin aisix "${FEATURES[@]}"
        CARGO_TARGET_DIR="$ROOT/bench/pgo-training/trainer/target" cargo build --locked --release \
            --manifest-path bench/pgo-training/trainer/Cargo.toml
        bash bench/pgo-training/train.sh "$ROOT/target-pgo-gen/release/aisix" "$PGO_DIR"
        PROFDATA="$(ls "$PGO_DIR"/merged-*.profdata)"
        RUSTFLAGS="$CFG -Cprofile-use=$PROFDATA" CARGO_TARGET_DIR="$ROOT/target-pgo" \
            cargo build --locked --release -p aisix-server --bin aisix "${FEATURES[@]}"
        install -m 0755 target-pgo/release/aisix "$OUT/aisix-$ARCH"
        install -m 0644 "$PGO_DIR/train-manifest.json" "$OUT/pgo-verified-$ARCH.json"
        ;;
    *)
        echo "unsupported mode: '$MODE' (use thin|release|pgo)" >&2
        exit 2
        ;;
esac

ls -l "$OUT"
