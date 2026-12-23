#!/usr/bin/env bash
# Build the kind=pii detection engine as a WebAssembly ES module for the
# console's in-browser guardrail test: crates/aisix-pii-wasm, compiled for
# wasm32-unknown-unknown with the toolchain rust-toolchain.toml pins, and
# bound with the wasm-bindgen CLI of the exact version Cargo.lock locks (the
# one on PATH when it is that version, else installed under target/ on first
# use). Source paths are remapped so the
# module does not depend on where it was built.
#
# Writes target/pii-wasm/: aisix_pii_wasm.js (the module to import),
# aisix_pii_wasm_bg.wasm (fetched by it from beside itself), and their .d.ts.
#
# Usage: scripts/build-pii-wasm.sh [--check-size]
#   --check-size  fail when the gzipped .wasm exceeds GZIP_BUDGET_BYTES.
set -euo pipefail

# About 354 KiB at introduction; the headroom covers detectors added later.
GZIP_BUDGET_BYTES=$((450 * 1024))

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." >/dev/null && pwd)"
cd "$ROOT"
OUT="$ROOT/target/pii-wasm"
# Where cargo writes, however it is configured (environment or config file).
TARGET_DIR="$(cargo metadata --no-deps --format-version 1 | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')"
TARGET=wasm32-unknown-unknown

TOOLCHAIN="$(sed -n 's/^channel = "\(.*\)"$/\1/p' rust-toolchain.toml)"
rustup target add --toolchain "$TOOLCHAIN" "$TARGET" >/dev/null

BINDGEN_VERSION="$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/version = |"/, ""); print }' Cargo.lock)"
BINDGEN=wasm-bindgen
if [ "$(wasm-bindgen --version 2>/dev/null)" != "wasm-bindgen $BINDGEN_VERSION" ]; then
  BINDGEN_ROOT="$ROOT/target/wasm-tools/wasm-bindgen-$BINDGEN_VERSION"
  BINDGEN="$BINDGEN_ROOT/bin/wasm-bindgen"
  if [ ! -x "$BINDGEN" ]; then
    cargo install wasm-bindgen-cli --version "$BINDGEN_VERSION" --locked --root "$BINDGEN_ROOT"
  fi
fi

CARGO_HOME_DIR="${CARGO_HOME:-$HOME/.cargo}"
RUSTFLAGS="--remap-path-prefix=$ROOT=/aisix --remap-path-prefix=$CARGO_HOME_DIR=/cargo" \
  cargo build --locked -p aisix-pii-wasm --target "$TARGET" --profile wasm
rm -rf "$OUT"
"$BINDGEN" --target web --remove-name-section --remove-producers-section \
  --out-dir "$OUT" "$TARGET_DIR/$TARGET/wasm/aisix_pii_wasm.wasm"

WASM="$OUT/aisix_pii_wasm_bg.wasm"
GZIP_BYTES="$(gzip -9 -n -c "$WASM" | wc -c)"
echo "built $OUT: $(wc -c <"$WASM") bytes, $GZIP_BYTES gzipped (budget $GZIP_BUDGET_BYTES)"
if [ "${1:-}" = "--check-size" ] && [ "$GZIP_BYTES" -gt "$GZIP_BUDGET_BYTES" ]; then
  echo "::error::aisix_pii_wasm_bg.wasm is $GZIP_BYTES bytes gzipped, over the $GZIP_BUDGET_BYTES budget in scripts/build-pii-wasm.sh" >&2
  exit 1
fi
