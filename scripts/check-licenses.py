#!/usr/bin/env python3
"""Fail-closed SPDX license compliance check for the AISIX gateway build graphs.

Evaluates active non-dev build graphs (using `cargo tree --locked -e normal,build
--target all` paired with `cargo metadata --format-version 1 --locked`) across:
1. Default runtime build graph (`aisix-server` / `--bin aisix`)
2. FIPS runtime build graph (`--features aisix-server/fips`)
3. Browser PII WebAssembly module build graph (`aisix-pii-wasm`)

Excludes `dev-dependencies`, dev-only feature activations, and excluded `bench/`
workspaces. Also verifies `LICENSE-aws-lc-fips` matches the locked
`aws-lc-fips-sys` version and contains all required upstream license sections.
"""

from __future__ import annotations

import argparse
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
EXPECTED_AWS_LC_FIPS_SYS_VERSION = "0.14.6"
AWS_LC_FIPS_LICENSE_FILENAME = "LICENSE-aws-lc-fips"
REQUIRED_AWS_LC_FIPS_SECTIONS: tuple[str, ...] = (
    "OpenSSL License",
    "This product includes software developed by the OpenSSL Project",
    "Original SSLeay License",
    "This product includes cryptographic software written by Eric Young",
    "ISC license",
    "third_party/fiat carries the MIT license",
    "Apache 2.0 license",
)

UNASSERTED_TOKENS: frozenset[str] = frozenset(
    {"NOASSERTION", "NONE", "UNKNOWN", "UNLICENSED"}
)

_TOKEN_RE = re.compile(r"\s*(\(|\)|/|[A-Za-z0-9.\-]+\+?)\s*")
_CARGO_TREE_LINE_RE = re.compile(r"^([A-Za-z0-9_\-]+)\s+v(\S+)(?:\s+(.*))?$")
_CARGO_TREE_PATH_RE = re.compile(r"\((/[^()]+)\)")


class LicenseParseError(ValueError):
    """Raised when an SPDX license expression is empty, unasserted, or invalid."""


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
        # Eagerly evaluate all branches so unasserted/invalid tokens on any branch
        # (e.g. "MIT OR NOASSERTION" or "MIT OR NONE") fail closed immediately.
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
        if tok.upper() in UNASSERTED_TOKENS:
            raise LicenseParseError(f"unasserted license token {tok!r}")
        atom = tok
        if self._peek() == "WITH":
            self._next()
            exc = self._next()
            if exc in ("(", ")", "AND", "OR", "/", "WITH"):
                raise LicenseParseError(f"invalid exception identifier {exc!r} after 'WITH'")
            if exc.upper() in UNASSERTED_TOKENS:
                raise LicenseParseError(f"unasserted exception token {exc!r}")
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
    if stripped.upper() in UNASSERTED_TOKENS:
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


def run_cargo_metadata(repo_root: Path, extra_args: list[str]) -> dict:
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked", *extra_args]
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or "<empty stderr>"
        raise RuntimeError(
            f"cargo metadata failed (exit {proc.returncode}) in {repo_root} "
            f"for command {' '.join(cmd)!r}: {stderr}"
        )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"cargo metadata produced malformed JSON in {repo_root} "
            f"for command {' '.join(cmd)!r}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError("cargo metadata root JSON value must be an object")
    return data


def run_cargo_tree_active_packages(
    repo_root: Path,
    root_name: str,
    extra_args: list[str],
) -> set[tuple[str, str, str | None]]:
    """Resolve active non-dev packages via `cargo tree -e normal,build --target all`.

    Unlike `cargo metadata`'s workspace-wide `resolve`, `cargo tree -e normal,build`
    computes feature unification with `[dev-dependencies]` excluded, preventing
    dev-only features on shared crates from pulling optional dependencies into the
    production license check.
    """
    cmd = [
        "cargo",
        "tree",
        "--locked",
        "-e",
        "normal,build",
        "--target",
        "all",
        "--prefix",
        "none",
        "-p",
        root_name,
        *extra_args,
    ]
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or "<empty stderr>"
        raise RuntimeError(
            f"cargo tree failed (exit {proc.returncode}) in {repo_root} "
            f"for command {' '.join(cmd)!r}: {stderr}"
        )

    active: set[tuple[str, str, str | None]] = set()
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _CARGO_TREE_LINE_RE.match(line)
        if not match:
            raise RuntimeError(f"unable to parse cargo tree line: {line!r}")
        name, version, tail = match.group(1), match.group(2), match.group(3) or ""
        path_match = _CARGO_TREE_PATH_RE.search(tail)
        pkg_dir = str(Path(path_match.group(1)).resolve()) if path_match else None
        active.add((name, version, pkg_dir))

    if not active:
        raise RuntimeError(f"cargo tree returned zero packages for {root_name!r}")
    return active


def collect_runtime_packages(
    metadata: dict,
    repo_root: Path,
    *,
    root_name: str = "aisix-server",
    active_packages: set[tuple[str, str, str | None]] | None = None,
) -> list[dict]:
    """Return all packages reachable from `root_name` via non-dev dependencies."""
    packages_by_id = {pkg["id"]: pkg for pkg in metadata.get("packages", [])}
    workspace_ids = set(metadata.get("workspace_members", []))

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

    if active_packages is not None:
        by_name_ver: dict[tuple[str, str], list[dict]] = {}
        for pkg in metadata.get("packages", []):
            by_name_ver.setdefault((pkg["name"], pkg["version"]), []).append(pkg)

        selected_by_id: dict[str, dict] = {}
        for name, version, pkg_dir in sorted(active_packages):
            candidates = by_name_ver.get((name, version), [])
            if not candidates:
                raise RuntimeError(
                    f"package {name}@{version} from cargo tree missing in cargo metadata"
                )
            if pkg_dir is not None and len(candidates) > 1:
                matched = [
                    c
                    for c in candidates
                    if str(Path(c["manifest_path"]).resolve().parent) == pkg_dir
                ]
                if matched:
                    candidates = matched
            for pkg in candidates:
                selected_by_id[pkg["id"]] = pkg
        visited_pkgs = [selected_by_id[pid] for pid in sorted(selected_by_id)]
    else:
        resolve = metadata.get("resolve") or {}
        nodes_by_id = {node["id"]: node for node in resolve.get("nodes", [])}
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
                if any(dk.get("kind") in (None, "build") for dk in dep_kinds):
                    stack.append(dep["pkg"])
        visited_pkgs = [packages_by_id[pid] for pid in sorted(visited)]

    result: list[dict] = []
    for pkg in visited_pkgs:
        manifest_path = str(Path(pkg["manifest_path"]).resolve())
        if manifest_path.startswith(bench_prefix):
            raise RuntimeError(
                f"excluded bench crate {pkg['name']} unexpectedly entered runtime graph"
            )
        result.append(pkg)
    return result


def verify_aws_lc_fips_license_file(
    repo_root: Path,
    packages: list[dict],
    *,
    expected_version: str = EXPECTED_AWS_LC_FIPS_SYS_VERSION,
) -> list[str]:
    """Verify `LICENSE-aws-lc-fips` exists, is complete, and matches locked version."""
    violations: list[str] = []
    fips_pkgs = [pkg for pkg in packages if pkg["name"] == FIPS_OPENSSL_PACKAGE]
    if not fips_pkgs:
        return violations

    for pkg in fips_pkgs:
        if pkg["version"] != expected_version:
            violations.append(
                f"{FIPS_OPENSSL_PACKAGE}@{pkg['version']}: version drifted from "
                f"reviewed {expected_version!r}; refresh and re-verify {AWS_LC_FIPS_LICENSE_FILENAME}"
            )

    lic_path = repo_root / AWS_LC_FIPS_LICENSE_FILENAME
    if not lic_path.is_file():
        violations.append(
            f"missing {AWS_LC_FIPS_LICENSE_FILENAME} at repository root (required for {FIPS_OPENSSL_PACKAGE})"
        )
        return violations

    content = lic_path.read_text(encoding="utf-8", errors="replace")
    if not content.strip():
        violations.append(f"{AWS_LC_FIPS_LICENSE_FILENAME} is empty")
        return violations

    for marker in REQUIRED_AWS_LC_FIPS_SECTIONS:
        if marker not in content:
            violations.append(
                f"{AWS_LC_FIPS_LICENSE_FILENAME} is incomplete: missing section/notice {marker!r}"
            )
    return violations


def evaluate_metadata(
    metadata: dict,
    repo_root: Path,
    *,
    fips_graph: bool,
    root_name: str = "aisix-server",
    active_packages: set[tuple[str, str, str | None]] | None = None,
) -> list[str]:
    """Validate all runtime packages reachable from `root_name`."""
    workspace_ids = set(metadata.get("workspace_members", []))
    packages = collect_runtime_packages(
        metadata,
        repo_root,
        root_name=root_name,
        active_packages=active_packages,
    )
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
            if lic_file and not (lic and lic.strip()):
                reason = f"{reason} (license_file={lic_file!r} without SPDX license field)"
            violations.append(f"{name}@{version}: {reason}")

    if fips_graph:
        violations.extend(verify_aws_lc_fips_license_file(repo_root, packages))

    return violations


def discover_graphs(
    base_metadata: dict,
) -> list[tuple[str, tuple[str, ...], bool, str]]:
    """Return the build graphs to evaluate for `base_metadata`."""
    packages_by_id = {pkg["id"]: pkg for pkg in base_metadata.get("packages", [])}
    ws_pkgs = [
        packages_by_id[pid]
        for pid in base_metadata.get("workspace_members", [])
        if pid in packages_by_id
    ]
    ws_by_name = {pkg["name"]: pkg for pkg in ws_pkgs}

    if "aisix-server" in ws_by_name and "aisix-pii-wasm" in ws_by_name:
        return [
            ("default (--bin aisix)", (), False, "aisix-server"),
            (
                "fips (--features aisix-server/fips)",
                ("--features", "aisix-server/fips"),
                True,
                "aisix-server",
            ),
            ("pii-wasm (-p aisix-pii-wasm)", (), False, "aisix-pii-wasm"),
        ]

    graphs: list[tuple[str, tuple[str, ...], bool, str]] = []
    for pkg in sorted(ws_pkgs, key=lambda p: p["name"]):
        name = pkg["name"]
        graphs.append((f"{name} (-p {name})", (), False, name))
        if "fips" in (pkg.get("features") or {}):
            graphs.append(
                (
                    f"{name}-fips (--features {name}/fips)",
                    ("--features", f"{name}/fips"),
                    True,
                    name,
                )
            )
    return graphs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the Cargo workspace root (defaults to repository root).",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    metadata_cache: dict[tuple[str, ...], dict] = {
        (): run_cargo_metadata(repo_root, [])
    }
    graphs = discover_graphs(metadata_cache[()])

    all_violations: list[str] = []
    for label, extra_args, fips_graph, root_name in graphs:
        if extra_args not in metadata_cache:
            metadata_cache[extra_args] = run_cargo_metadata(repo_root, list(extra_args))
        metadata = metadata_cache[extra_args]
        active = run_cargo_tree_active_packages(repo_root, root_name, list(extra_args))
        pkgs = collect_runtime_packages(
            metadata,
            repo_root,
            root_name=root_name,
            active_packages=active,
        )
        violations = evaluate_metadata(
            metadata,
            repo_root,
            fips_graph=fips_graph,
            root_name=root_name,
            active_packages=active,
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
