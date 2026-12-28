#!/usr/bin/env python3
"""Fail-closed SPDX license compliance check for the AISIX gateway build graphs.

Evaluates active non-dev build graphs (using `cargo tree --locked -e normal,build
--no-dedupe` scoped to shipped target triples and paired 1-to-1 with
`cargo metadata --format-version 1 --locked`) across:
1. Default Linux gateway build graph (`-p aisix-server --bin aisix` on x86_64/aarch64 Linux)
2. FIPS Linux gateway build graph (`-p aisix-server --bin aisix --features aisix-server/fips`)
3. Browser PII WebAssembly module build graph (`-p aisix-pii-wasm` on `wasm32-unknown-unknown`)

Excludes `dev-dependencies`, dev-only feature activations, non-shipped OS target
branches, and excluded `bench/` workspaces. Also verifies `LICENSE-aws-lc-fips`
matches the exact SHA-256 and required sections of locked crates.io
`aws-lc-fips-sys 0.14.6`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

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

# Curated SPDX license identifier registry used to validate every branch of
# compound `OR` / `AND` expressions so bogus tokens like `MIT OR NotAnSPDXLicense`
# fail closed instead of short-circuiting past an invalid branch.
KNOWN_SPDX_IDENTIFIERS: frozenset[str] = frozenset(
    {
        # Approved permissive base identifiers:
        "MIT",
        "Apache-2.0",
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
        # Scoped FIPS cryptographic exception identifier:
        "OpenSSL",
        # Standard SPDX identifiers (recognized for syntax validation, then
        # evaluated against PERMITTED_LICENSES by policy):
        "Apache-1.0",
        "Apache-1.1",
        "BSD-1-Clause",
        "BSD-2-Clause-Patent",
        "BSD-2-Clause-Views",
        "BSD-3-Clause-Clear",
        "BSD-3-Clause-No-Nuclear-License",
        "BSD-4-Clause",
        "MPL-1.1",
        "MPL-2.0",
        "MPL-2.0-no-copyleft-exception",
        "GPL-1.0-only",
        "GPL-1.0-or-later",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.0",
        "LGPL-2.0-only",
        "LGPL-2.0-or-later",
        "LGPL-2.1",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "AGPL-3.0",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "SSPL-1.0",
        "BUSL-1.1",
        "EPL-1.0",
        "EPL-2.0",
        "CPL-1.0",
        "CDDL-1.0",
        "CDDL-1.1",
        "EUPL-1.1",
        "EUPL-1.2",
        "OSL-3.0",
        "Artistic-1.0",
        "Artistic-2.0",
        "PSF-2.0",
        "Python-2.0",
        "PostgreSQL",
        "OFL-1.1",
        "BlueOak-1.0.0",
        "WTFPL",
        "FTL",
        "Libpng",
        "NCSA",
        "MulanPSL-2.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC-BY-SA-3.0",
        "CC-BY-SA-4.0",
        "CC-BY-NC-4.0",
        "CC-BY-ND-4.0",
    }
)

KNOWN_SPDX_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "LLVM-exception",
        "Classpath-exception-2.0",
        "GCC-exception-3.1",
        "Autoconf-exception-2.0",
        "Bison-exception-2.2",
        "Font-exception-2.0",
        "Linux-syscall-note",
    }
)

SHIPPED_LINUX_TARGETS: tuple[str, ...] = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
)
SHIPPED_WASM_TARGETS: tuple[str, ...] = ("wasm32-unknown-unknown",)

CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
FIPS_OPENSSL_PACKAGE = "aws-lc-fips-sys"
EXPECTED_AWS_LC_FIPS_SYS_VERSION = "0.14.6"
EXPECTED_AWS_LC_FIPS_SYS_SOURCE = CRATES_IO_SOURCE
EXPECTED_AWS_LC_FIPS_SYS_CHECKSUM = (
    "708c33c9f830c40f2960065e1aaf8ffb6876b9a1fbf1d16fbbeb6be6aa9dcbfd"
)
AWS_LC_FIPS_LICENSE_FILENAME = "LICENSE-aws-lc-fips"
EXPECTED_AWS_LC_FIPS_LICENSE_SHA256 = (
    "5df09a98cac8843239a4d8f48a85089de6b68ed106612afcd2aa37a6453c2e3f"
)
REQUIRED_AWS_LC_FIPS_SECTIONS: tuple[str, ...] = (
    "OpenSSL License",
    "This product includes software developed by the OpenSSL Project",
    "Original SSLeay License",
    "This product includes cryptographic software written by Eric Young",
    "ISC license",
    "third_party/fiat carries the MIT license",
    "third_party/jitterentropy is distributed under the 3-Clause BSD",
    "Apache 2.0 license",
)

UNASSERTED_TOKENS: frozenset[str] = frozenset(
    {"NOASSERTION", "NONE", "UNKNOWN", "UNLICENSED"}
)

_IDENT_TOKEN_RE = re.compile(r"[A-Za-z0-9.\-]+\+?")
_LOCK_KV_RE = re.compile(r'^([A-Za-z0-9_\-]+)\s*=\s*"([^"]*)"\s*$')


class LicenseParseError(ValueError):
    """Raised when an SPDX license expression is empty, unasserted, or invalid."""


def tokenize_spdx(expr: str) -> list[str]:
    """Tokenize an SPDX expression while enforcing Annex D.1 word-token boundaries.

    Self-delimiting tokens are `(`, `)`, and legacy `/`. Any identifier or word
    operator (`AND`, `OR`, `WITH`, or license ID including trailing `+`) must be
    followed by end-of-input, whitespace, `(`, `)`, or `/` — rejecting malformed
    concatenations such as `GPL-2.0+OR MIT` or `GPL-2.0+WITH ...`.
    """
    if not expr or not expr.strip():
        raise LicenseParseError("empty license expression")
    tokens: list[str] = []
    pos = 0
    length = len(expr)
    while pos < length:
        ch = expr[pos]
        if ch.isspace():
            pos += 1
            continue
        if ch in ("(", ")", "/"):
            tokens.append(ch)
            pos += 1
            continue
        match = _IDENT_TOKEN_RE.match(expr, pos)
        if not match:
            raise LicenseParseError(
                f"unexpected character at offset {pos} in {expr!r}"
            )
        tok = match.group(0)
        if tok in ("AND+", "OR+", "WITH+"):
            raise LicenseParseError(f"invalid operator token {tok!r} in {expr!r}")
        next_pos = match.end()
        if next_pos < length:
            next_ch = expr[next_pos]
            if not next_ch.isspace() and next_ch not in ("(", ")", "/"):
                raise LicenseParseError(
                    f"missing whitespace or delimiter after {tok!r} at offset {next_pos} in {expr!r}"
                )
        tokens.append(tok)
        pos = next_pos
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
        # (e.g. "MIT OR NOASSERTION+", "MIT OR NotAnSPDXLicense") fail closed.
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
        base_id = tok.rstrip("+")
        if not base_id or base_id.upper() in UNASSERTED_TOKENS:
            raise LicenseParseError(f"unasserted license token {tok!r}")
        if base_id not in KNOWN_SPDX_IDENTIFIERS:
            raise LicenseParseError(f"unknown SPDX license identifier {tok!r}")
        atom = tok
        if self._peek() == "WITH":
            self._next()
            exc = self._next()
            if exc in ("(", ")", "AND", "OR", "/", "WITH"):
                raise LicenseParseError(f"invalid exception identifier {exc!r} after 'WITH'")
            exc_base = exc.rstrip("+")
            if not exc_base or exc_base.upper() in UNASSERTED_TOKENS:
                raise LicenseParseError(f"unasserted exception token {exc!r}")
            if exc not in KNOWN_SPDX_EXCEPTIONS:
                raise LicenseParseError(
                    f"unknown SPDX exception identifier {exc!r} after 'WITH'"
                )
            atom = f"{atom} WITH {exc}"
        return self._allow_atom(atom)


def is_license_permitted(
    package_name: str,
    license_expr: str | None,
    *,
    fips_graph: bool = False,
    package_version: str | None = None,
    package_source: str | None = None,
) -> tuple[bool, str]:
    """Evaluate whether `license_expr` is permitted for `package_name`."""
    if license_expr is None or not license_expr.strip():
        return False, "missing license metadata"
    stripped = license_expr.strip()
    if stripped.rstrip("+").upper() in UNASSERTED_TOKENS:
        return False, f"unasserted license {stripped!r}"

    def allow_atom(atom: str) -> bool:
        if atom in PERMITTED_LICENSES:
            return True
        if (
            atom == "OpenSSL"
            and fips_graph
            and package_name == FIPS_OPENSSL_PACKAGE
            and package_version == EXPECTED_AWS_LC_FIPS_SYS_VERSION
            and package_source == EXPECTED_AWS_LC_FIPS_SYS_SOURCE
        ):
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


def run_cargo_tree_active_lines(
    repo_root: Path,
    root_name: str,
    extra_args: list[str],
    *,
    targets: tuple[str, ...] = SHIPPED_LINUX_TARGETS,
) -> set[str]:
    """Resolve active non-dev package identities via `cargo tree -e normal,build`.

    Uses `--no-dedupe --prefix none --format "{p}"` across the specified target
    triples so full package source identity (including local paths containing
    parentheses and distinct Git repository URLs/commits) is preserved verbatim.
    """
    target_args: list[str] = []
    if targets:
        for triple in targets:
            target_args.extend(["--target", triple])
    else:
        target_args.extend(["--target", "all"])

    cmd = [
        "cargo",
        "tree",
        "--locked",
        "-e",
        "normal,build",
        "--no-dedupe",
        *target_args,
        "--prefix",
        "none",
        "--format",
        "{p}",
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

    lines = {raw.strip() for raw in proc.stdout.splitlines() if raw.strip()}
    if not lines:
        raise RuntimeError(f"cargo tree returned zero packages for {root_name!r}")
    return lines


def pkg_matches_cargo_tree_line(pkg: dict, raw_line: str) -> bool:
    """Check whether `cargo tree --format '{p}'` line `raw_line` identifies `pkg`."""
    candidates_to_test = [raw_line]
    if raw_line.endswith(" (*)"):
        candidates_to_test.append(raw_line[:-4])

    is_proc_macro = any(
        "proc-macro" in (t.get("kind") or []) for t in (pkg.get("targets") or [])
    )
    pm_suffixes = (" (proc-macro)", "") if is_proc_macro else ("",)
    prefix = f"{pkg['name']} v{pkg['version']}"
    src = pkg.get("source")

    for cand in candidates_to_test:
        for pm_suffix in pm_suffixes:
            if src is None:
                manifest_path = Path(pkg["manifest_path"])
                raw_dir = str(manifest_path.parent)
                resolved_dir = str(manifest_path.resolve().parent)
                if cand in (
                    f"{prefix} ({raw_dir}){pm_suffix}",
                    f"{prefix} ({resolved_dir}){pm_suffix}",
                ):
                    return True
            elif src == CRATES_IO_SOURCE:
                if cand == f"{prefix}{pm_suffix}":
                    return True
            elif isinstance(src, str) and src.startswith("git+"):
                git_spec = src[len("git+") :]
                if "#" in git_spec:
                    git_url, full_sha = git_spec.rsplit("#", 1)
                    head = f"{prefix} ({git_url}#"
                    tail = f"){pm_suffix}"
                    if cand.startswith(head) and cand.endswith(tail):
                        sha_frag = cand[len(head) : len(cand) - len(tail)]
                        if len(sha_frag) >= 7 and full_sha.startswith(sha_frag):
                            return True
                else:
                    if cand == f"{prefix} ({git_spec}){pm_suffix}":
                        return True
            elif isinstance(src, str) and src.startswith("registry+"):
                reg_url = src[len("registry+") :]
                if cand in (
                    f"{prefix} ({reg_url}){pm_suffix}",
                    f"{prefix} (registry {reg_url}){pm_suffix}",
                ):
                    return True
    return False


def resolve_tree_lines_to_packages(
    active_tree_lines: set[str],
    all_packages: list[dict],
) -> list[dict]:
    """Map each `cargo tree` package line 1-to-1 onto a `cargo metadata` package.

    Fails closed (`RuntimeError`) if any line matches zero packages or more than
    one package in `cargo metadata`.
    """
    selected_by_id: dict[str, dict] = {}
    for line in sorted(active_tree_lines):
        matches = [pkg for pkg in all_packages if pkg_matches_cargo_tree_line(pkg, line)]
        if len(matches) == 0:
            raise RuntimeError(
                f"unresolved cargo tree package line {line!r}: matched 0 packages in cargo metadata"
            )
        if len(matches) > 1:
            matched_ids = [m["id"] for m in matches]
            raise RuntimeError(
                f"ambiguous cargo tree package line {line!r}: matched {len(matches)} packages in cargo metadata ({matched_ids})"
            )
        pkg = matches[0]
        selected_by_id[pkg["id"]] = pkg
    return [selected_by_id[pid] for pid in sorted(selected_by_id)]


def collect_runtime_packages(
    metadata: dict,
    repo_root: Path,
    *,
    root_name: str = "aisix-server",
    active_tree_lines: set[str] | None = None,
) -> list[dict]:
    """Return all packages reachable from `root_name` via non-dev dependencies."""
    all_packages = metadata.get("packages", [])
    packages_by_id = {pkg["id"]: pkg for pkg in all_packages}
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

    if active_tree_lines is not None:
        visited_pkgs = resolve_tree_lines_to_packages(active_tree_lines, all_packages)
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


def parse_cargo_lock_packages(lock_path: Path) -> list[dict[str, str]]:
    """Parse `[[package]]` entries from `Cargo.lock`."""
    raw = lock_path.read_text(encoding="utf-8")
    if tomllib is not None:
        parsed = tomllib.loads(raw)
        entries = parsed.get("package", [])
        return [
            {
                k: str(v)
                for k, v in entry.items()
                if isinstance(k, str) and isinstance(v, str)
            }
            for entry in entries
            if isinstance(entry, dict)
        ]

    packages: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if line == "[[package]]":
            if current is not None:
                packages.append(current)
            current = {}
            continue
        if line.startswith("[") and current is not None:
            packages.append(current)
            current = None
            continue
        if current is not None:
            kv = _LOCK_KV_RE.match(line)
            if kv:
                current[kv.group(1)] = kv.group(2)
    if current is not None:
        packages.append(current)
    return packages


def verify_aws_lc_fips_license_file(
    repo_root: Path,
    packages: list[dict],
    *,
    expected_version: str = EXPECTED_AWS_LC_FIPS_SYS_VERSION,
    expected_source: str = EXPECTED_AWS_LC_FIPS_SYS_SOURCE,
    expected_checksum: str = EXPECTED_AWS_LC_FIPS_SYS_CHECKSUM,
    expected_sha256: str = EXPECTED_AWS_LC_FIPS_LICENSE_SHA256,
    require_license_file: bool = False,
) -> list[str]:
    """Verify `LICENSE-aws-lc-fips` SHA-256 and `aws-lc-fips-sys` version/source/checksum."""
    violations: list[str] = []
    fips_pkgs = [pkg for pkg in packages if pkg["name"] == FIPS_OPENSSL_PACKAGE]
    if not fips_pkgs and not require_license_file:
        return violations

    for pkg in fips_pkgs:
        if pkg.get("version") != expected_version:
            violations.append(
                f"{FIPS_OPENSSL_PACKAGE}@{pkg.get('version')}: version drifted from "
                f"reviewed {expected_version!r}; refresh and re-verify {AWS_LC_FIPS_LICENSE_FILENAME}"
            )
        if pkg.get("source") != expected_source:
            violations.append(
                f"{FIPS_OPENSSL_PACKAGE}@{pkg.get('version')}: untrusted source "
                f"{pkg.get('source')!r}; expected {expected_source!r}"
            )

    lock_path = repo_root / "Cargo.lock"
    if fips_pkgs and lock_path.is_file():
        try:
            lock_pkgs = parse_cargo_lock_packages(lock_path)
        except Exception as exc:
            violations.append(f"failed to parse Cargo.lock: {exc}")
            lock_pkgs = []
        else:
            matching_lock = [
                entry
                for entry in lock_pkgs
                if entry.get("name") == FIPS_OPENSSL_PACKAGE
            ]
            if not matching_lock:
                violations.append(
                    f"Cargo.lock is missing [[package]] entry for {FIPS_OPENSSL_PACKAGE}"
                )
            for entry in matching_lock:
                ver = entry.get("version")
                src = entry.get("source")
                cksum = entry.get("checksum")
                if ver != expected_version:
                    violations.append(
                        f"Cargo.lock {FIPS_OPENSSL_PACKAGE} version {ver!r} != {expected_version!r}"
                    )
                if src != expected_source:
                    violations.append(
                        f"Cargo.lock {FIPS_OPENSSL_PACKAGE} source {src!r} != {expected_source!r}"
                    )
                if cksum != expected_checksum:
                    violations.append(
                        f"Cargo.lock {FIPS_OPENSSL_PACKAGE} checksum {cksum!r} != {expected_checksum!r}"
                    )

    lic_path = repo_root / AWS_LC_FIPS_LICENSE_FILENAME
    if not lic_path.is_file():
        violations.append(
            f"missing {AWS_LC_FIPS_LICENSE_FILENAME} at repository root (required for {FIPS_OPENSSL_PACKAGE})"
        )
        return violations

    raw_bytes = lic_path.read_bytes()
    content = raw_bytes.decode("utf-8", errors="replace")
    if not content.strip():
        violations.append(f"{AWS_LC_FIPS_LICENSE_FILENAME} is empty")
        return violations

    for marker in REQUIRED_AWS_LC_FIPS_SECTIONS:
        if marker not in content:
            violations.append(
                f"{AWS_LC_FIPS_LICENSE_FILENAME} is incomplete: missing section/notice {marker!r}"
            )

    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        violations.append(
            f"{AWS_LC_FIPS_LICENSE_FILENAME} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    return violations


def evaluate_metadata(
    metadata: dict,
    repo_root: Path,
    *,
    fips_graph: bool,
    root_name: str = "aisix-server",
    active_tree_lines: set[str] | None = None,
    require_fips_license_file: bool = False,
) -> list[str]:
    """Validate all runtime packages reachable from `root_name`."""
    workspace_ids = set(metadata.get("workspace_members", []))
    packages = collect_runtime_packages(
        metadata,
        repo_root,
        root_name=root_name,
        active_tree_lines=active_tree_lines,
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
        ok, reason = is_license_permitted(
            name,
            lic,
            fips_graph=fips_graph,
            package_version=version,
            package_source=pkg.get("source"),
        )
        if not ok:
            lic_file = pkg.get("license_file")
            if lic_file and not (lic and lic.strip()):
                reason = f"{reason} (license_file={lic_file!r} without SPDX license field)"
            violations.append(f"{name}@{version}: {reason}")

    if fips_graph:
        violations.extend(
            verify_aws_lc_fips_license_file(
                repo_root,
                packages,
                require_license_file=require_fips_license_file,
            )
        )

    return violations


def discover_graphs(
    base_metadata: dict,
) -> list[tuple[str, tuple[str, ...], bool, str, tuple[str, ...]]]:
    """Return `(label, extra_args, fips_graph, root_name, targets)` tuples."""
    packages_by_id = {pkg["id"]: pkg for pkg in base_metadata.get("packages", [])}
    ws_pkgs = [
        packages_by_id[pid]
        for pid in base_metadata.get("workspace_members", [])
        if pid in packages_by_id
    ]
    ws_by_name = {pkg["name"]: pkg for pkg in ws_pkgs}

    if "aisix-server" in ws_by_name and "aisix-pii-wasm" in ws_by_name:
        return [
            (
                "default (-p aisix-server --bin aisix)",
                (),
                False,
                "aisix-server",
                SHIPPED_LINUX_TARGETS,
            ),
            (
                "fips (-p aisix-server --bin aisix --features aisix-server/fips)",
                ("--features", "aisix-server/fips"),
                True,
                "aisix-server",
                SHIPPED_LINUX_TARGETS,
            ),
            (
                "pii-wasm (-p aisix-pii-wasm)",
                (),
                False,
                "aisix-pii-wasm",
                SHIPPED_WASM_TARGETS,
            ),
        ]

    graphs: list[tuple[str, tuple[str, ...], bool, str, tuple[str, ...]]] = []
    for pkg in sorted(ws_pkgs, key=lambda p: p["name"]):
        name = pkg["name"]
        targets = SHIPPED_WASM_TARGETS if "wasm" in name else SHIPPED_LINUX_TARGETS
        graphs.append((f"{name} (-p {name})", (), False, name, targets))
        if "fips" in (pkg.get("features") or {}):
            graphs.append(
                (
                    f"{name}-fips (--features {name}/fips)",
                    ("--features", f"{name}/fips"),
                    True,
                    name,
                    targets,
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
    for label, extra_args, fips_graph, root_name, targets in graphs:
        if extra_args not in metadata_cache:
            metadata_cache[extra_args] = run_cargo_metadata(repo_root, list(extra_args))
        metadata = metadata_cache[extra_args]
        active_lines = run_cargo_tree_active_lines(
            repo_root,
            root_name,
            list(extra_args),
            targets=targets,
        )
        pkgs = collect_runtime_packages(
            metadata,
            repo_root,
            root_name=root_name,
            active_tree_lines=active_lines,
        )
        violations = evaluate_metadata(
            metadata,
            repo_root,
            fips_graph=fips_graph,
            root_name=root_name,
            active_tree_lines=active_lines,
            require_fips_license_file=fips_graph,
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
