#!/usr/bin/env python3
"""Test suite for scripts/check-licenses.py and build-script package scoping.

Divided into two distinct layers:
1. Unit Tests (`SpdxAndMetadataUnitTests`): Fast, deterministic in-process tests
   covering SPDX expression parsing, Annex D.1 whitespace/operator boundary
   enforcement, unknown SPDX ID / exception rejection across all branches,
   `NOASSERTION+` / `NONE` compound rejection, `OpenSSL` FIPS package/version/
   source/checksum pinning, `LICENSE-aws-lc-fips` exact SHA-256 verification,
   1-to-1 `cargo tree` to `cargo metadata` source disambiguation, build-script
   `-p aisix-server --bin aisix` scoping, `license_file` error formatting, and
   `run_cargo_metadata` failure diagnostics.
2. CLI E2E Integration Tests (`CheckLicensesCliE2ETests`): End-to-end subprocess
   tests running `python3 scripts/check-licenses.py --repo-root <tmp>` against
   disposable Cargo workspaces (production `aisix-server` + `aisix-pii-wasm`
   layout, virtual workspace with sibling feature isolation, colliding Git-vs-Git
   and parenthesized-path `dep (copy)` sources, Windows-vs-Linux target-specific
   dependencies, and an offline local-registry `Cargo.lock` checksum mutation).
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRIPT_PATH = Path(__file__).resolve().parent / "check-licenses.py"
_REPO_ROOT = _SCRIPT_PATH.parent.parent
_REAL_AWS_LC_FIPS_LICENSE = _REPO_ROOT / "LICENSE-aws-lc-fips"
_BUILD_IMAGE_BINARY_SH = _REPO_ROOT / "scripts" / "build-image-binary.sh"

_SPEC = importlib.util.spec_from_file_location("check_licenses", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
check_licenses = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_licenses)


# ---------------------------------------------------------------------------
# Layer 1: In-process Unit Tests
# ---------------------------------------------------------------------------


class SpdxAndMetadataUnitTests(unittest.TestCase):
    def test_permitted_single_and_compound_expressions(self) -> None:
        permitted = [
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
            "MIT OR Apache-2.0",
            "MIT/Apache-2.0",
            "Apache-2.0 / MIT",
            "(Apache-2.0 OR MIT) AND BSD-3-Clause",
            "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT",
            # Dual/tri-licensed where at least one option is genuine permissive SPDX:
            "Apache-2.0 OR GPL-2.0",
            "MIT OR Apache-2.0 OR LGPL-2.1-or-later",
            "MIT OR GPL-2.0-only WITH Classpath-exception-2.0",
        ]
        for expr in permitted:
            with self.subTest(expr=expr):
                ok, reason = check_licenses.is_license_permitted("some-crate", expr)
                self.assertTrue(ok, f"expected {expr!r} to pass, got: {reason}")

    def test_rejected_copyleft_unasserted_and_invalid_expressions(self) -> None:
        rejected = [
            None,
            "",
            "   ",
            "NOASSERTION",
            "NOASSERTION+",
            "NONE",
            "NONE+",
            "Unknown",
            "UNLICENSED",
            # NOASSERTION / NONE (including trailing +) anywhere inside compound
            # OR/AND expressions must fail closed:
            "MIT OR NOASSERTION",
            "MIT OR NOASSERTION+",
            "NOASSERTION OR MIT",
            "NOASSERTION+ OR Apache-2.0",
            "MIT OR NONE",
            "MIT OR NONE+",
            "NONE OR Apache-2.0",
            "MIT OR Unknown",
            "(Apache-2.0 OR NOASSERTION) AND MIT",
            "Apache-2.0 WITH NOASSERTION",
            "Apache-2.0 WITH NOASSERTION+",
            # Unknown SPDX license identifiers or exceptions on ANY branch must fail closed:
            "NotAnSPDXLicense",
            "MIT OR NotAnSPDXLicense",
            "NotAnSPDXLicense OR Apache-2.0",
            "MIT OR Apache-2.0 WITH Bogus-exception",
            "Apache-2.0 WITH Bogus-exception OR MIT",
            "Apache-2.0 WITH Unknown-exception",
            # Malformed SPDX Annex D.1 missing operator boundary whitespace after `+`:
            "GPL-2.0+OR MIT",
            "GPL-2.0+WITH Classpath-exception-2.0 OR MIT",
            "MIT OR GPL-2.0+AND GPL-3.0-only",
            "MIT+OR Apache-2.0",
            # Copyleft and source-available:
            "GPL-2.0-only",
            "GPL-2.0+",
            "GPL-3.0",
            "GPL-3.0-or-later",
            "LGPL-2.1-only",
            "LGPL-3.0-or-later",
            "AGPL-3.0",
            "AGPL-3.0-only",
            "SSPL-1.0",
            "BUSL-1.1",
            "MPL-2.0",
            "CC-BY-SA-4.0",
            # Conjunctive AND requires EVERY branch to be permitted:
            "Apache-2.0 AND GPL-2.0",
            "MIT AND MPL-2.0",
            "ISC AND (Apache-2.0 OR GPL-3.0) AND LGPL-2.1-only",
            # Disallowed WITH exceptions:
            "GPL-2.0 WITH Classpath-exception-2.0",
            # Malformed SPDX syntax must fail closed:
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT Apache-2.0",
            "(MIT OR Apache-2.0) WITH LLVM-exception",
        ]
        for expr in rejected:
            with self.subTest(expr=expr):
                ok, _ = check_licenses.is_license_permitted(
                    "some-crate", expr, fips_graph=True
                )
                self.assertFalse(ok, f"expected {expr!r} to be rejected")

    def test_openssl_scoped_exclusively_to_crates_io_aws_lc_fips_sys_0_14_6_in_fips_graph(
        self,
    ) -> None:
        expr = "ISC AND (Apache-2.0 OR ISC) AND OpenSSL"

        ok, reason = check_licenses.is_license_permitted(
            "aws-lc-fips-sys",
            expr,
            fips_graph=True,
            package_version=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION,
            package_source=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_SOURCE,
        )
        self.assertTrue(ok, reason)

        ok, _ = check_licenses.is_license_permitted(
            "aws-lc-fips-sys",
            expr,
            fips_graph=False,
            package_version=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION,
            package_source=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_SOURCE,
        )
        self.assertFalse(ok)

        for untrusted_source in (
            None,
            "git+https://example.com/aws-lc-fips-sys.git",
            "registry+https://evil.example/index",
        ):
            ok, _ = check_licenses.is_license_permitted(
                "aws-lc-fips-sys",
                expr,
                fips_graph=True,
                package_version=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION,
                package_source=untrusted_source,
            )
            self.assertFalse(
                ok, f"OpenSSL must be rejected for source={untrusted_source!r}"
            )

        for unreviewed_ver in (None, "0.14.5", "0.15.0"):
            ok, _ = check_licenses.is_license_permitted(
                "aws-lc-fips-sys",
                expr,
                fips_graph=True,
                package_version=unreviewed_ver,
                package_source=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_SOURCE,
            )
            self.assertFalse(
                ok, f"OpenSSL must be rejected for version={unreviewed_ver!r}"
            )

        for other_pkg in ("openssl-sys", "openssl", "aws-lc-sys", "some-crate"):
            ok, _ = check_licenses.is_license_permitted(
                other_pkg,
                expr,
                fips_graph=True,
                package_version=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION,
                package_source=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_SOURCE,
            )
            self.assertFalse(ok, f"OpenSSL must be rejected for {other_pkg}")

    def test_build_image_binary_script_scopes_all_gateway_builds_to_aisix_server(
        self,
    ) -> None:
        script_text = _BUILD_IMAGE_BINARY_SH.read_text(encoding="utf-8")
        bin_build_lines = [
            line.strip()
            for line in script_text.splitlines()
            if not line.strip().startswith("#")
            and "cargo build" in line
            and "--bin aisix" in line
        ]
        self.assertEqual(
            len(bin_build_lines),
            4,
            f"expected 4 gateway `cargo build ... --bin aisix` invocations in build-image-binary.sh, found: {bin_build_lines}",
        )
        for line in bin_build_lines:
            self.assertRegex(
                line,
                r"(?:^|\s)-p\s+aisix-server(?:\s|$)",
                f"gateway build command missing `-p aisix-server`: {line!r}",
            )

    def test_fips_missing_license_boundary_and_license_file_diagnostic_formatting(
        self,
    ) -> None:
        repo_root = Path("/repo")
        metadata = {
            "workspace_members": [
                "aisix-server 0.0.0 (path+file:///repo/crates/aisix-server)"
            ],
            "packages": [
                {
                    "id": "aisix-server 0.0.0 (path+file:///repo/crates/aisix-server)",
                    "name": "aisix-server",
                    "version": "0.0.0",
                    "license": "Apache-2.0",
                    "manifest_path": "/repo/crates/aisix-server/Cargo.toml",
                },
                {
                    "id": "fips-only-dep 0.2.0",
                    "name": "fips-only-dep",
                    "version": "0.2.0",
                    "license": "   ",
                    "license_file": "LICENSE.custom",
                    "manifest_path": "/cargo/fips-only-dep/Cargo.toml",
                },
            ],
            "resolve": {
                "nodes": [
                    {
                        "id": "aisix-server 0.0.0 (path+file:///repo/crates/aisix-server)",
                        "deps": [
                            {"pkg": "fips-only-dep 0.2.0", "dep_kinds": [{"kind": None}]}
                        ],
                    },
                    {"id": "fips-only-dep 0.2.0", "deps": []},
                ]
            },
        }
        violations = check_licenses.evaluate_metadata(
            metadata, repo_root, fips_graph=True
        )
        self.assertEqual(len(violations), 1)
        self.assertIn("fips-only-dep@0.2.0", violations[0])
        self.assertIn("without SPDX license field", violations[0])

        metadata["packages"][1]["license"] = "MPL-2.0"
        violations_non_empty = check_licenses.evaluate_metadata(
            metadata, repo_root, fips_graph=True
        )
        self.assertEqual(len(violations_non_empty), 1)
        self.assertIn("disallowed license expression 'MPL-2.0'", violations_non_empty[0])
        self.assertNotIn("without SPDX license field", violations_non_empty[0])

    def test_verify_aws_lc_fips_license_sha256_source_and_cargo_lock_checksum(
        self,
    ) -> None:
        real_bytes = _REAL_AWS_LC_FIPS_LICENSE.read_bytes()
        real_text = real_bytes.decode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkgs = [
                {
                    "name": "aws-lc-fips-sys",
                    "version": check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION,
                    "source": check_licenses.EXPECTED_AWS_LC_FIPS_SYS_SOURCE,
                }
            ]
            valid_lock = (
                "version = 4\n\n"
                "[[package]]\n"
                'name = "aws-lc-fips-sys"\n'
                f'version = "{check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION}"\n'
                f'source = "{check_licenses.EXPECTED_AWS_LC_FIPS_SYS_SOURCE}"\n'
                f'checksum = "{check_licenses.EXPECTED_AWS_LC_FIPS_SYS_CHECKSUM}"\n'
            )
            (root / "Cargo.lock").write_text(valid_lock, encoding="utf-8")

            # 1. Missing file -> fails closed
            missing_err = check_licenses.verify_aws_lc_fips_license_file(root, pkgs)
            self.assertEqual(len(missing_err), 1)
            self.assertIn("missing LICENSE-aws-lc-fips", missing_err[0])

            # 2. Exact verbatim LICENSE-aws-lc-fips + matching Cargo.lock -> passes
            (root / "LICENSE-aws-lc-fips").write_bytes(real_bytes)
            self.assertEqual(
                check_licenses.verify_aws_lc_fips_license_file(root, pkgs), []
            )

            # 3. Truncated subcomponent body with section headings intact -> MUST fail SHA-256!
            heading = "The code in third_party/fiat carries the MIT license:"
            after_fiat = "The code in third_party/jitterentropy is distributed"
            h_idx = real_text.index(heading)
            j_idx = real_text.index(after_fiat)
            stripped_fiat_body = (
                real_text[: h_idx + len(heading)] + "\n\n" + real_text[j_idx:]
            )
            for marker in check_licenses.REQUIRED_AWS_LC_FIPS_SECTIONS:
                self.assertIn(marker, stripped_fiat_body)
            (root / "LICENSE-aws-lc-fips").write_text(
                stripped_fiat_body, encoding="utf-8"
            )
            sha_err = check_licenses.verify_aws_lc_fips_license_file(root, pkgs)
            self.assertTrue(
                any("SHA-256 mismatch" in e for e in sha_err),
                f"expected SHA-256 mismatch when fiat MIT body is deleted, got: {sha_err}",
            )

            (root / "LICENSE-aws-lc-fips").write_bytes(real_bytes)

            # 4. Local path dependency named `aws-lc-fips-sys` 0.14.6 (`source: None`) -> fails
            local_path_pkgs = [
                {
                    "name": "aws-lc-fips-sys",
                    "version": check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION,
                    "source": None,
                }
            ]
            src_err = check_licenses.verify_aws_lc_fips_license_file(
                root, local_path_pkgs
            )
            self.assertTrue(any("untrusted source" in e for e in src_err), src_err)

            # 5. Tampered checksum in Cargo.lock -> fails
            (root / "Cargo.lock").write_text(
                valid_lock.replace(
                    check_licenses.EXPECTED_AWS_LC_FIPS_SYS_CHECKSUM, "0" * 64
                ),
                encoding="utf-8",
            )
            cksum_err = check_licenses.verify_aws_lc_fips_license_file(root, pkgs)
            self.assertTrue(
                any("Cargo.lock aws-lc-fips-sys checksum" in e for e in cksum_err),
                cksum_err,
            )

    def test_resolve_tree_lines_disambiguates_parenthesized_paths_git_urls_and_rejects_unresolved(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            paren_dir = root / "dep (copy)"
            paren_dir.mkdir(parents=True)
            ws_id = f"path+file://{root}#aisix-server@0.1.0"
            reg_id = "registry+https://github.com/rust-lang/crates.io-index#same@1.0.0"
            paren_path_id = f"path+file://{paren_dir}#same@1.0.0"
            git_a_id = "git+file:///tmp/git-a#same@1.0.0"
            git_b_id = "git+file:///tmp/git-b#same@1.0.0"

            all_pkgs = [
                {
                    "id": ws_id,
                    "name": "aisix-server",
                    "version": "0.1.0",
                    "license": "Apache-2.0",
                    "source": None,
                    "manifest_path": str(root / "Cargo.toml"),
                },
                {
                    "id": reg_id,
                    "name": "same",
                    "version": "1.0.0",
                    "license": "MIT",
                    "source": "registry+https://github.com/rust-lang/crates.io-index",
                    "manifest_path": "/cargo/registry/same-1.0.0/Cargo.toml",
                },
                {
                    "id": paren_path_id,
                    "name": "same",
                    "version": "1.0.0",
                    "license": "GPL-3.0-only",
                    "source": None,
                    "manifest_path": str(paren_dir / "Cargo.toml"),
                },
                {
                    "id": git_a_id,
                    "name": "same",
                    "version": "1.0.0",
                    "license": "MIT",
                    "source": "git+file:///tmp/git-a#aaaaaaaa11111111222222223333333344444444",
                    "manifest_path": "/cargo/git/git-a/Cargo.toml",
                },
                {
                    "id": git_b_id,
                    "name": "same",
                    "version": "1.0.0",
                    "license": "GPL-3.0-only",
                    "source": "git+file:///tmp/git-b#bbbbbbbb11111111222222223333333344444444",
                    "manifest_path": "/cargo/git/git-b/Cargo.toml",
                },
            ]

            # Exact selection of Git A + parenthesized path, excluding registry & Git B:
            resolved = check_licenses.resolve_tree_lines_to_packages(
                {
                    f"aisix-server v0.1.0 ({root})",
                    f"same v1.0.0 ({paren_dir})",
                    "same v1.0.0 (file:///tmp/git-a#aaaaaaaa)",
                },
                all_pkgs,
            )
            self.assertEqual(
                {p["id"] for p in resolved}, {ws_id, paren_path_id, git_a_id}
            )

            # Unresolved line -> fails closed with RuntimeError
            with self.assertRaises(RuntimeError) as ctx_zero:
                check_licenses.resolve_tree_lines_to_packages(
                    {"same v1.0.0 (file:///tmp/git-unknown#cccccccc)"}, all_pkgs
                )
            self.assertIn("matched 0 packages", str(ctx_zero.exception))

            # Ambiguous duplicate metadata entries -> fails closed with RuntimeError
            with self.assertRaises(RuntimeError) as ctx_amb:
                check_licenses.resolve_tree_lines_to_packages(
                    {"same v1.0.0"}, [*all_pkgs, dict(all_pkgs[1], id="dup-reg-id")]
                )
            self.assertIn("ambiguous cargo tree package line", str(ctx_amb.exception))

    def test_run_cargo_metadata_error_diagnostics(self) -> None:
        repo_root = Path("/tmp/fake-cargo-workspace")

        failed_proc = subprocess.CompletedProcess(
            args=["cargo", "metadata"],
            returncode=101,
            stdout="",
            stderr="error: lock file Cargo.lock needs to be updated but --locked was passed",
        )
        with mock.patch.object(subprocess, "run", return_value=failed_proc):
            with self.assertRaises(RuntimeError) as ctx_exit:
                check_licenses.run_cargo_metadata(repo_root, ["--features", "fips"])
            self.assertIn("cargo metadata failed (exit 101)", str(ctx_exit.exception))
            self.assertIn("--locked", str(ctx_exit.exception))

        bad_json_proc = subprocess.CompletedProcess(
            args=["cargo", "metadata"],
            returncode=0,
            stdout="{not-valid-json",
            stderr="",
        )
        with mock.patch.object(subprocess, "run", return_value=bad_json_proc):
            with self.assertRaises(RuntimeError) as ctx_json:
                check_licenses.run_cargo_metadata(repo_root, [])
            self.assertIn("malformed JSON", str(ctx_json.exception))


# ---------------------------------------------------------------------------
# Layer 2: Subprocess CLI E2E Integration Tests
# ---------------------------------------------------------------------------


class CheckLicensesCliE2ETests(unittest.TestCase):
    """Drives `scripts/check-licenses.py` as a real CLI subprocess against
    disposable Cargo workspaces exercising production graph names, virtual
    workspace package isolation, colliding Git/Git & parenthesized-path
    dependencies, target-scoped evaluation, and `Cargo.lock` checksum mutation.
    """

    def _run_cli(self, ws_root: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(_SCRIPT_PATH), "--repo-root", str(ws_root)],
            capture_output=True,
            text=True,
            check=False,
        )

    def _write_disposable_workspace(
        self,
        base_dir: Path,
        *,
        fips_dep_name: str = "fips-only-dep",
        fips_dep_version: str = "0.1.0",
        fips_dep_license: str = "MIT",
        wasm_dep_license: str = "MIT OR Apache-2.0",
        windows_only_gpl: bool = False,
        linux_arm64_only_gpl: bool = False,
        license_fips_override: str | None = None,
    ) -> Path:
        root = base_dir / "repo"
        vendor = base_dir / "vendor"
        if root.exists():
            shutil.rmtree(root)
        if vendor.exists():
            shutil.rmtree(vendor)

        for rel in (
            "src",
            "crates/aisix-pii-wasm/src",
            "crates/shared-core/src",
        ):
            (root / rel).mkdir(parents=True, exist_ok=True)
        for rel in (
            "fips-dep/src",
            "wasm-dep/src",
            "dev-only-gpl/src",
            "win-only-gpl/src",
            "arm64-linux-gpl/src",
        ):
            (vendor / rel).mkdir(parents=True, exist_ok=True)

        if license_fips_override is None:
            shutil.copyfile(_REAL_AWS_LC_FIPS_LICENSE, root / "LICENSE-aws-lc-fips")
        elif license_fips_override != "":
            (root / "LICENSE-aws-lc-fips").write_text(
                license_fips_override, encoding="utf-8"
            )

        target_sections = ""
        if windows_only_gpl:
            target_sections += (
                "\n[target.'cfg(windows)'.dependencies]\n"
                'win-only-gpl = { path = "../vendor/win-only-gpl" }\n'
            )
        if linux_arm64_only_gpl:
            target_sections += (
                "\n[target.'cfg(all(target_os = \"linux\", target_arch = \"aarch64\"))'.dependencies]\n"
                'arm64-linux-gpl = { path = "../vendor/arm64-linux-gpl" }\n'
            )

        (root / "Cargo.toml").write_text(
            f"""[workspace]
resolver = "2"
members = [".", "crates/aisix-pii-wasm", "crates/shared-core"]

[package]
name = "aisix-server"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[dependencies]
shared-core = {{ path = "crates/shared-core" }}
{fips_dep_name} = {{ path = "../vendor/fips-dep", optional = true }}

[features]
fips = ["dep:{fips_dep_name}"]

[dev-dependencies]
shared-core = {{ path = "crates/shared-core", features = ["test-gpl-helper"] }}
{target_sections}""",
            encoding="utf-8",
        )
        (root / "src/lib.rs").write_text("pub fn run() {}\n", encoding="utf-8")

        for crate_dir, crate_name, crate_ver, crate_lic in (
            ("fips-dep", fips_dep_name, fips_dep_version, fips_dep_license),
            ("wasm-dep", "wasm-only-dep", "0.1.0", wasm_dep_license),
            ("dev-only-gpl", "dev-only-gpl", "0.1.0", "GPL-3.0-only"),
            ("win-only-gpl", "win-only-gpl", "0.1.0", "GPL-3.0-only"),
            ("arm64-linux-gpl", "arm64-linux-gpl", "0.1.0", "GPL-3.0-only"),
        ):
            (vendor / crate_dir / "Cargo.toml").write_text(
                f"""[workspace]

[package]
name = "{crate_name}"
version = "{crate_ver}"
edition = "2021"
license = "{crate_lic}"
""",
                encoding="utf-8",
            )
            (vendor / crate_dir / "src/lib.rs").write_text("", encoding="utf-8")

        (root / "crates/shared-core/Cargo.toml").write_text(
            """[package]
name = "shared-core"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[dependencies]
dev-only-gpl = { path = "../../../vendor/dev-only-gpl", optional = true }

[features]
test-gpl-helper = ["dep:dev-only-gpl"]
""",
            encoding="utf-8",
        )
        (root / "crates/shared-core/src/lib.rs").write_text("", encoding="utf-8")

        (root / "crates/aisix-pii-wasm/Cargo.toml").write_text(
            """[package]
name = "aisix-pii-wasm"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[dependencies]
shared-core = { path = "../shared-core" }
wasm-only-dep = { path = "../../../vendor/wasm-dep" }
""",
            encoding="utf-8",
        )
        (root / "crates/aisix-pii-wasm/src/lib.rs").write_text("", encoding="utf-8")

        subprocess.run(
            ["cargo", "generate-lockfile"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        return root

    def test_cli_production_graphs_targets_and_failure_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)

            # 1. Passing run with a Windows-only GPL target dep and dev-only GPL feature:
            # Neither enters Linux x86_64/aarch64 or wasm32 production builds.
            ws_root = self._write_disposable_workspace(base, windows_only_gpl=True)
            ok_run = self._run_cli(ws_root)
            self.assertEqual(
                ok_run.returncode,
                0,
                f"expected exit 0, got {ok_run.returncode}\nstdout: {ok_run.stdout}\nstderr: {ok_run.stderr}",
            )
            self.assertIn("OK [default (-p aisix-server --bin aisix)]:", ok_run.stdout)
            self.assertIn(
                "OK [fips (-p aisix-server --bin aisix --features aisix-server/fips)]:",
                ok_run.stdout,
            )
            self.assertIn("OK [pii-wasm (-p aisix-pii-wasm)]:", ok_run.stdout)

            # 2. Linux aarch64-only GPL dependency MUST be caught even on non-Linux hosts!
            ws_root = self._write_disposable_workspace(base, linux_arm64_only_gpl=True)
            arm_bad = self._run_cli(ws_root)
            self.assertEqual(arm_bad.returncode, 1)
            self.assertIn("arm64-linux-gpl@0.1.0", arm_bad.stderr)

            # 3. FIPS-only violation
            ws_root = self._write_disposable_workspace(
                base, fips_dep_license="GPL-3.0-only"
            )
            fips_bad = self._run_cli(ws_root)
            self.assertEqual(fips_bad.returncode, 1)
            self.assertIn("OK [default (-p aisix-server --bin aisix)]:", fips_bad.stdout)
            self.assertIn("fips-only-dep@0.1.0", fips_bad.stderr)

            # 4. Local path crate spoofing `aws-lc-fips-sys` 0.14.6 with `OpenSSL`
            ws_root = self._write_disposable_workspace(
                base,
                fips_dep_name="aws-lc-fips-sys",
                fips_dep_version="0.14.6",
                fips_dep_license="ISC AND (Apache-2.0 OR ISC) AND OpenSSL",
            )
            spoof_bad = self._run_cli(ws_root)
            self.assertEqual(spoof_bad.returncode, 1)
            self.assertIn("aws-lc-fips-sys@0.14.6", spoof_bad.stderr)

            # 5. WASM-only violation
            ws_root = self._write_disposable_workspace(
                base, wasm_dep_license="GPL-3.0-only"
            )
            wasm_bad = self._run_cli(ws_root)
            self.assertEqual(wasm_bad.returncode, 1)
            self.assertIn(
                "[pii-wasm (-p aisix-pii-wasm)] wasm-only-dep@0.1.0",
                wasm_bad.stderr,
            )

            # 6. Missing `LICENSE-aws-lc-fips`
            ws_root = self._write_disposable_workspace(base, license_fips_override="")
            missing_lic = self._run_cli(ws_root)
            self.assertEqual(missing_lic.returncode, 1)
            self.assertIn("missing LICENSE-aws-lc-fips", missing_lic.stderr)

    def test_cli_virtual_workspace_package_scoping_matches_p_aisix_server(
        self,
    ) -> None:
        """Virtual workspace where an unshipped sibling crate enables a prohibited
        optional dependency on `shared-core`. Scoping builds and `cargo tree` to
        `-p aisix-server` isolates `aisix-server` from the sibling's feature set,
        while enabling that feature on `aisix-server` fails closed.
        """
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = base / "virtual-ws"
            vendor = base / "vendor"
            for rel in (
                "crates/aisix-server/src",
                "crates/aisix-pii-wasm/src",
                "crates/shared-core/src",
                "crates/unshipped-tool/src",
            ):
                (ws / rel).mkdir(parents=True)
            (vendor / "gpl-opt/src").mkdir(parents=True)
            shutil.copyfile(_REAL_AWS_LC_FIPS_LICENSE, ws / "LICENSE-aws-lc-fips")

            (ws / "Cargo.toml").write_text(
                """[workspace]
resolver = "2"
members = [
    "crates/aisix-server",
    "crates/aisix-pii-wasm",
    "crates/shared-core",
    "crates/unshipped-tool",
]
""",
                encoding="utf-8",
            )
            (vendor / "gpl-opt/Cargo.toml").write_text(
                """[workspace]

[package]
name = "gpl-opt"
version = "0.1.0"
edition = "2021"
license = "GPL-3.0-only"
""",
                encoding="utf-8",
            )
            (vendor / "gpl-opt/src/lib.rs").write_text("", encoding="utf-8")

            (ws / "crates/shared-core/Cargo.toml").write_text(
                """[package]
name = "shared-core"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[dependencies]
gpl-opt = { path = "../../../vendor/gpl-opt", optional = true }

[features]
enable-gpl = ["dep:gpl-opt"]
""",
                encoding="utf-8",
            )
            (ws / "crates/shared-core/src/lib.rs").write_text("", encoding="utf-8")

            (ws / "crates/unshipped-tool/Cargo.toml").write_text(
                """[package]
name = "unshipped-tool"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[dependencies]
shared-core = { path = "../shared-core", features = ["enable-gpl"] }
""",
                encoding="utf-8",
            )
            (ws / "crates/unshipped-tool/src/lib.rs").write_text("", encoding="utf-8")

            (ws / "crates/aisix-pii-wasm/Cargo.toml").write_text(
                """[package]
name = "aisix-pii-wasm"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"
""",
                encoding="utf-8",
            )
            (ws / "crates/aisix-pii-wasm/src/lib.rs").write_text("", encoding="utf-8")

            server_manifest = ws / "crates/aisix-server/Cargo.toml"
            server_manifest.write_text(
                """[package]
name = "aisix-server"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[[bin]]
name = "aisix"
path = "src/main.rs"

[dependencies]
shared-core = { path = "../shared-core" }

[features]
fips = []
""",
                encoding="utf-8",
            )
            (ws / "crates/aisix-server/src/main.rs").write_text(
                "fn main() {}\n", encoding="utf-8"
            )

            subprocess.run(
                ["cargo", "generate-lockfile"],
                cwd=ws,
                check=True,
                capture_output=True,
                text=True,
            )

            # Unscoped workspace-wide tree pulls `gpl-opt`, whereas `-p aisix-server`
            # (matching both `build-image-binary.sh` and `check-licenses.py`) excludes it:
            ws_tree = subprocess.check_output(
                ["cargo", "tree", "--locked", "-e", "normal", "--workspace"],
                cwd=ws,
                text=True,
            )
            self.assertIn("gpl-opt v0.1.0", ws_tree)
            scoped_tree = subprocess.check_output(
                ["cargo", "tree", "--locked", "-e", "normal", "-p", "aisix-server"],
                cwd=ws,
                text=True,
            )
            self.assertNotIn("gpl-opt v0.1.0", scoped_tree)

            ok_res = self._run_cli(ws)
            self.assertEqual(ok_res.returncode, 0, ok_res.stderr)

            # When `aisix-server` itself enables `shared-core/enable-gpl`, the checker MUST fail:
            server_manifest.write_text(
                server_manifest.read_text(encoding="utf-8").replace(
                    'shared-core = { path = "../shared-core" }',
                    'shared-core = { path = "../shared-core", features = ["enable-gpl"] }',
                ),
                encoding="utf-8",
            )
            bad_res = self._run_cli(ws)
            self.assertEqual(bad_res.returncode, 1)
            self.assertIn("gpl-opt@0.1.0", bad_res.stderr)

    def test_cli_disambiguates_colliding_git_and_parenthesized_path_sources(
        self,
    ) -> None:
        """Exercises real Git-vs-Git and parenthesized-path `dep (copy)`-vs-Git
        collisions sharing the exact same crate name and version.
        """
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)

            def make_git_crate(rel_name: str, lic: str) -> str:
                gdir = base / rel_name
                (gdir / "src").mkdir(parents=True)
                (gdir / "Cargo.toml").write_text(
                    f"""[package]
name = "colliding-dep"
version = "0.1.0"
edition = "2021"
license = "{lic}"
""",
                    encoding="utf-8",
                )
                (gdir / "src/lib.rs").write_text("", encoding="utf-8")
                subprocess.run(["git", "init", "-q"], cwd=gdir, check=True)
                subprocess.run(
                    ["git", "-c", "user.email=t@e.st", "-c", "user.name=t", "add", "."],
                    cwd=gdir,
                    check=True,
                )
                subprocess.run(
                    [
                        "git",
                        "-c",
                        "user.email=t@e.st",
                        "-c",
                        "user.name=t",
                        "commit",
                        "-qm",
                        "init",
                    ],
                    cwd=gdir,
                    check=True,
                )
                return gdir.resolve().as_uri()

            git_mit_url = make_git_crate("git-mit", "MIT")
            git_gpl_url = make_git_crate("git-gpl", "GPL-3.0-only")

            paren_gpl_dir = base / "dep (copy)"
            (paren_gpl_dir / "src").mkdir(parents=True)
            (paren_gpl_dir / "Cargo.toml").write_text(
                """[workspace]

[package]
name = "colliding-dep"
version = "0.1.0"
edition = "2021"
license = "GPL-3.0-only"
""",
                encoding="utf-8",
            )
            (paren_gpl_dir / "src/lib.rs").write_text("", encoding="utf-8")

            def run_collision_case(runtime_spec: str, dev_spec: str) -> subprocess.CompletedProcess[str]:
                ws = base / "ws"
                if ws.exists():
                    shutil.rmtree(ws)
                (ws / "src").mkdir(parents=True)
                (ws / "crates/aisix-pii-wasm/src").mkdir(parents=True)
                shutil.copyfile(_REAL_AWS_LC_FIPS_LICENSE, ws / "LICENSE-aws-lc-fips")
                (ws / "Cargo.toml").write_text(
                    f"""[workspace]
resolver = "2"
members = [".", "crates/aisix-pii-wasm"]

[package]
name = "aisix-server"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[dependencies]
runtime_dep = {{ package = "colliding-dep", {runtime_spec} }}

[dev-dependencies]
dev_dep = {{ package = "colliding-dep", {dev_spec} }}

[features]
fips = []
""",
                    encoding="utf-8",
                )
                (ws / "src/lib.rs").write_text("", encoding="utf-8")
                (ws / "crates/aisix-pii-wasm/Cargo.toml").write_text(
                    """[package]
name = "aisix-pii-wasm"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"
""",
                    encoding="utf-8",
                )
                (ws / "crates/aisix-pii-wasm/src/lib.rs").write_text(
                    "", encoding="utf-8"
                )
                subprocess.run(
                    ["cargo", "generate-lockfile"],
                    cwd=ws,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return self._run_cli(ws)

            # 1. Runtime = MIT Git A, Dev = GPL Git B -> MUST PASS (exit 0)
            res_git_ok = run_collision_case(
                f'git = "{git_mit_url}"', f'git = "{git_gpl_url}"'
            )
            self.assertEqual(
                res_git_ok.returncode,
                0,
                f"MIT Git A runtime + GPL Git B dev failed:\n{res_git_ok.stderr}",
            )

            # 2. Runtime = GPL Git B, Dev = MIT Git A -> MUST FAIL (exit 1)
            res_git_bad = run_collision_case(
                f'git = "{git_gpl_url}"', f'git = "{git_mit_url}"'
            )
            self.assertEqual(res_git_bad.returncode, 1)
            self.assertIn("colliding-dep@0.1.0", res_git_bad.stderr)
            self.assertIn("GPL-3.0-only", res_git_bad.stderr)

            # 3. Runtime = GPL path `dep (copy)` (with parentheses!), Dev = MIT Git A -> MUST FAIL (exit 1)
            res_paren_bad = run_collision_case(
                'path = "../dep (copy)"', f'git = "{git_mit_url}"'
            )
            self.assertEqual(
                res_paren_bad.returncode,
                1,
                f"GPL parenthesized path runtime + MIT Git dev unexpectedly passed:\n{res_paren_bad.stdout}",
            )
            self.assertIn("colliding-dep@0.1.0", res_paren_bad.stderr)
            self.assertIn("GPL-3.0-only", res_paren_bad.stderr)

            # 4. Runtime = MIT Git A, Dev = GPL path `dep (copy)` -> MUST PASS (exit 0)
            res_paren_ok = run_collision_case(
                f'git = "{git_mit_url}"', 'path = "../dep (copy)"'
            )
            self.assertEqual(res_paren_ok.returncode, 0, res_paren_ok.stderr)

    def test_cli_rejects_tampered_aws_lc_fips_sys_checksum_in_cargo_lock(self) -> None:
        """Offline local-registry CLI regression test verifying `main()` enforces
        the pinned `Cargo.lock` archive checksum for crates.io `aws-lc-fips-sys 0.14.6`.
        """
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            reg_dir = base / "local-reg"
            index_dir = reg_dir / "index" / "aw" / "s-"
            index_dir.mkdir(parents=True)

            # Build a minimal valid `.crate` tarball for `aws-lc-fips-sys 0.14.6`
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                manifest_bytes = (
                    '[package]\nname = "aws-lc-fips-sys"\nversion = "0.14.6"\n'
                    'edition = "2021"\nlicense = "ISC AND (Apache-2.0 OR ISC) AND OpenSSL"\n'
                ).encode("utf-8")
                ti_toml = tarfile.TarInfo("aws-lc-fips-sys-0.14.6/Cargo.toml")
                ti_toml.size = len(manifest_bytes)
                tf.addfile(ti_toml, io.BytesIO(manifest_bytes))

                lib_bytes = b"pub fn fips_stub() {}\n"
                ti_lib = tarfile.TarInfo("aws-lc-fips-sys-0.14.6/src/lib.rs")
                ti_lib.size = len(lib_bytes)
                tf.addfile(ti_lib, io.BytesIO(lib_bytes))

            crate_bytes = buf.getvalue()
            tampered_cksum = hashlib.sha256(crate_bytes).hexdigest()
            self.assertNotEqual(
                tampered_cksum, check_licenses.EXPECTED_AWS_LC_FIPS_SYS_CHECKSUM
            )
            (reg_dir / "aws-lc-fips-sys-0.14.6.crate").write_bytes(crate_bytes)
            (index_dir / "aws-lc-fips-sys").write_text(
                json.dumps(
                    {
                        "name": "aws-lc-fips-sys",
                        "vers": "0.14.6",
                        "deps": [],
                        "cksum": tampered_cksum,
                        "features": {},
                        "yanked": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            ws = base / "ws"
            (ws / "src").mkdir(parents=True)
            (ws / "crates/aisix-pii-wasm/src").mkdir(parents=True)
            (ws / ".cargo").mkdir(parents=True)
            shutil.copyfile(_REAL_AWS_LC_FIPS_LICENSE, ws / "LICENSE-aws-lc-fips")

            (ws / ".cargo/config.toml").write_text(
                """[source.crates-io]
replace-with = "test-local-registry"

[source.test-local-registry]
local-registry = "../local-reg"
""",
                encoding="utf-8",
            )
            (ws / "Cargo.toml").write_text(
                """[workspace]
resolver = "2"
members = [".", "crates/aisix-pii-wasm"]

[package]
name = "aisix-server"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[dependencies]
aws-lc-fips-sys = { version = "=0.14.6", optional = true }

[features]
fips = ["dep:aws-lc-fips-sys"]
""",
                encoding="utf-8",
            )
            (ws / "src/lib.rs").write_text("", encoding="utf-8")
            (ws / "crates/aisix-pii-wasm/Cargo.toml").write_text(
                """[package]
name = "aisix-pii-wasm"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"
""",
                encoding="utf-8",
            )
            (ws / "crates/aisix-pii-wasm/src/lib.rs").write_text("", encoding="utf-8")

            subprocess.run(
                ["cargo", "generate-lockfile", "--offline"],
                cwd=ws,
                check=True,
                capture_output=True,
                text=True,
            )

            # `aws-lc-fips-sys` has canonical crates.io source, version 0.14.6, and
            # OpenSSL license, and `LICENSE-aws-lc-fips` has exact SHA-256 — so ONLY
            # `Cargo.lock` checksum verification on the production CLI path catches this!
            res = self._run_cli(ws)
            self.assertEqual(
                res.returncode,
                1,
                f"expected CLI to reject tampered Cargo.lock checksum, got exit 0:\n{res.stdout}",
            )
            self.assertIn("Cargo.lock aws-lc-fips-sys checksum", res.stderr)
            self.assertIn(tampered_cksum, res.stderr)


if __name__ == "__main__":
    unittest.main()
