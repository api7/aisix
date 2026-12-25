#!/usr/bin/env python3
"""Fail-closed SPDX license compliance check for the AISIX gateway build graphs.

Evaluates `cargo metadata --format-version 1 --locked` across:
1. Default runtime build graph (`aisix-server` / `--bin aisix`)
2. FIPS runtime build graph (`--features aisix-server/fips`)
3. Browser PII WebAssembly module build graph (`aisix-pii-wasm`)

Excludes `dev-dependencies` and excluded `bench/` workspaces.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

PERMITTED_LICENSES: frozenset[str] = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "0BSD",
        "MIT-0",
        "Zlib",
        "Unicode-3.0",
        "Unicode-DFS-2016",
        "CDLA-Permissive-2.0",
        "BSL-1.0",
        "Unlicense",
        "CC0-1.0",
    }
)

FIPS_OPENSSL_PACKAGE = "aws-lc-fips-sys"

_TOKEN_RE = re.compile(r"\s*(\(|\)|/|[A-Za-z0-9.\-]+\+?)\s*")


class LicenseParseError(ValueError):
    """Raised when an SPDX license expression is empty or syntactically invalid."""


def tokenize_spdx(expr: str) -> list[str]:
    if not expr or not expr.strip():
        raise LicenseParseError("empty license expression")
    tokens: list[str] = []
    pos = 0
    while pos < len(expr):
        match = _TOKEN_RE.match(expr, pos)
        if not match:
            raise LicenseParseError(
                f"unexpected character at offset {pos} in {expr!r}"
            )
        tokens.append(match.group(1))
        pos = match.end()
    if not tokens:
        raise LicenseParseError("empty license expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str], allow_atom: Callable[[str], bool]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._allow_atom = allow_atom

    def _peek(self) -> str | None:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _next(self) -> str:
        tok = self._peek()
        if tok is None:
            raise LicenseParseError("unexpected end of license expression")
        self._pos += 1
        return tok

    def parse(self) -> bool:
        result = self._parse_or()
        if self._peek() is not None:
            raise LicenseParseError(f"unexpected trailing token {self._peek()!r}")
        return result

    def _parse_or(self) -> bool:
        results = [self._parse_and()]
        while self._peek() in ("OR", "/"):
            self._next()
            results.append(self._parse_and())
        return any(results)

    def _parse_and(self) -> bool:
        results = [self._parse_atom()]
        while self._peek() == "AND":
            self._next()
            results.append(self._parse_atom())
        return all(results)

    def _parse_atom(self) -> bool:
        tok = self._next()
        if tok == "(":
            val = self._parse_or()
            if self._peek() != ")":
                raise LicenseParseError("missing closing parenthesis ')'")
            self._next()
            if self._peek() == "WITH":
                raise LicenseParseError("'WITH' cannot apply to a parenthesized expression")
            return val
        if tok in (")", "AND", "OR", "/", "WITH"):
            raise LicenseParseError(f"unexpected operator or delimiter {tok!r}")
        atom = tok
        if self._peek() == "WITH":
            self._next()
            exc = self._next()
            if exc in ("(", ")", "AND", "OR", "/", "WITH"):
                raise LicenseParseError(f"invalid exception identifier {exc!r} after 'WITH'")
            atom = f"{atom} WITH {exc}"
        return self._allow_atom(atom)


def is_license_permitted(
    package_name: str,
    license_expr: str | None,
    *,
    fips_graph: bool = False,
) -> tuple[bool, str]:
    """Evaluate whether `license_expr` is permitted for `package_name`."""
    if license_expr is None or not license_expr.strip():
        return False, "missing license metadata"
    stripped = license_expr.strip()
    if stripped.upper() in ("NOASSERTION", "NONE", "UNKNOWN"):
        return False, f"unasserted license {stripped!r}"

    def allow_atom(atom: str) -> bool:
        if atom in PERMITTED_LICENSES:
            return True
        if atom == "OpenSSL" and fips_graph and package_name == FIPS_OPENSSL_PACKAGE:
            return True
        return False

    try:
        tokens = tokenize_spdx(stripped)
        allowed = _Parser(tokens, allow_atom).parse()
    except LicenseParseError as exc:
        return False, f"invalid SPDX expression {stripped!r}: {exc}"

    if not allowed:
        return False, f"disallowed license expression {stripped!r}"
    return True, "ok"


def collect_runtime_packages(
    metadata: dict,
    repo_root: Path,
    *,
    root_name: str = "aisix-server",
) -> list[dict]:
    """Return all packages reachable from `root_name` via non-dev dependencies."""
    packages_by_id = {pkg["id"]: pkg for pkg in metadata.get("packages", [])}
    workspace_ids = set(metadata.get("workspace_members", []))
    resolve = metadata.get("resolve") or {}
    nodes_by_id = {node["id"]: node for node in resolve.get("nodes", [])}

    roots = [
        pid
        for pid in workspace_ids
        if packages_by_id.get(pid, {}).get("name") == root_name
    ]
    if len(roots) != 1:
        raise RuntimeError(
            f"expected unique workspace root {root_name!r}, found {len(roots)}"
        )

    bench_prefix = str((repo_root / "bench").resolve()) + os.sep
    visited: set[str] = set()
    stack = list(roots)

    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        node = nodes_by_id.get(current)
        if node is None:
            raise RuntimeError(f"missing resolve node for package id {current!r}")
        for dep in node.get("deps", []):
            dep_kinds = dep.get("dep_kinds") or []
            # Exclude dev-dependencies (`kind == "dev"`). Keep normal (`None`)
            # and build (`"build"`) dependencies across all target platforms.
            if any(dk.get("kind") in (None, "build") for dk in dep_kinds):
                stack.append(dep["pkg"])

    result: list[dict] = []
    for pid in sorted(visited):
        pkg = packages_by_id[pid]
        manifest_path = str(Path(pkg["manifest_path"]).resolve())
        if manifest_path.startswith(bench_prefix):
            raise RuntimeError(
                f"excluded bench crate {pkg['name']} unexpectedly entered runtime graph"
            )
        result.append(pkg)
    return result


def evaluate_metadata(
    metadata: dict,
    repo_root: Path,
    *,
    fips_graph: bool,
    root_name: str = "aisix-server",
) -> list[str]:
    """Validate all runtime packages reachable from `root_name`."""
    workspace_ids = set(metadata.get("workspace_members", []))
    packages = collect_runtime_packages(metadata, repo_root, root_name=root_name)
    violations: list[str] = []

    for pkg in packages:
        name = pkg["name"]
        version = pkg["version"]
        lic = pkg.get("license")
        if pkg["id"] in workspace_ids:
            if lic != "Apache-2.0":
                violations.append(
                    f"{name}@{version} (workspace): expected license 'Apache-2.0', got {lic!r}"
                )
            continue
        ok, reason = is_license_permitted(name, lic, fips_graph=fips_graph)
        if not ok:
            lic_file = pkg.get("license_file")
            if lic_file:
                reason = f"{reason} (license_file={lic_file!r} without SPDX license field)"
            violations.append(f"{name}@{version}: {reason}")

    return violations


def run_cargo_metadata(repo_root: Path, extra_args: list[str]) -> dict:
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked", *extra_args]
    out = subprocess.check_output(cmd, cwd=repo_root)
    return json.loads(out)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    graphs = [
        ("default (--bin aisix)", (), False, "aisix-server"),
        ("fips (--features aisix-server/fips)", ("--features", "aisix-server/fips"), True, "aisix-server"),
        ("pii-wasm (-p aisix-pii-wasm)", (), False, "aisix-pii-wasm"),
    ]

    metadata_cache: dict[tuple[str, ...], dict] = {}
    all_violations: list[str] = []
    for label, extra_args, fips_graph, root_name in graphs:
        if extra_args not in metadata_cache:
            metadata_cache[extra_args] = run_cargo_metadata(repo_root, list(extra_args))
        metadata = metadata_cache[extra_args]
        pkgs = collect_runtime_packages(metadata, repo_root, root_name=root_name)
        violations = evaluate_metadata(
            metadata, repo_root, fips_graph=fips_graph, root_name=root_name
        )
        if violations:
            for v in violations:
                all_violations.append(f"[{label}] {v}")
        else:
            print(f"OK [{label}]: verified {len(pkgs)} runtime packages")

    if all_violations:
        print("License compliance check FAILED:", file=sys.stderr)
        for v in all_violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
