#!/usr/bin/env python3
"""Test suite for scripts/check-licenses.py.

Divided into two distinct layers:
1. Unit Tests (`SpdxAndMetadataUnitTests`): Fast, deterministic in-process tests
   covering SPDX expression parsing, `NOASSERTION`/`NONE` compound rejection,
   `OpenSSL` FIPS package scoping, `LICENSE-aws-lc-fips` integrity checks,
   `license_file` error formatting, and `run_cargo_metadata` failure diagnostics.
2. CLI E2E Integration Tests (`CheckLicensesCliE2ETests`): End-to-end subprocess
   tests running `python3 scripts/check-licenses.py --repo-root <tmp>` against a
   real temporary Cargo workspace (with a root package, `crates/pii-wasm`
   member, and dev-only feature edges), exercising `cargo`, `main()`, and
   `sys.exit(main())`.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRIPT_PATH = Path(__file__).resolve().parent / "check-licenses.py"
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
            "NONE",
            "Unknown",
            "UNLICENSED",
            # NOASSERTION / NONE anywhere inside compound OR/AND expressions must fail closed:
            "MIT OR NOASSERTION",
            "NOASSERTION OR MIT",
            "MIT OR NONE",
            "NONE OR Apache-2.0",
            "MIT OR Unknown",
            "(Apache-2.0 OR NOASSERTION) AND MIT",
            "Apache-2.0 WITH NOASSERTION",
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
            "Apache-2.0 WITH Unknown-exception",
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

    def test_openssl_scoped_exclusively_to_aws_lc_fips_sys_in_fips_graph(self) -> None:
        expr = "ISC AND (Apache-2.0 OR ISC) AND OpenSSL"

        ok, reason = check_licenses.is_license_permitted(
            "aws-lc-fips-sys", expr, fips_graph=True
        )
        self.assertTrue(ok, reason)

        ok, _ = check_licenses.is_license_permitted(
            "aws-lc-fips-sys", expr, fips_graph=False
        )
        self.assertFalse(ok)

        for other_pkg in ("openssl-sys", "openssl", "aws-lc-sys", "some-crate"):
            ok, _ = check_licenses.is_license_permitted(
                other_pkg, expr, fips_graph=True
            )
            self.assertFalse(ok, f"OpenSSL must be rejected for {other_pkg}")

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
        # Boundary: blank/empty license on a FIPS-only runtime dependency must fail closed
        # and mention license_file without SPDX license field.
        violations = check_licenses.evaluate_metadata(
            metadata, repo_root, fips_graph=True
        )
        self.assertEqual(len(violations), 1)
        self.assertIn("fips-only-dep@0.2.0", violations[0])
        self.assertIn("without SPDX license field", violations[0])

        # Bug regression: when `license` IS populated (e.g. "MPL-2.0") alongside `license_file`,
        # it must still fail closed on "MPL-2.0" WITHOUT falsely saying "without SPDX license field".
        metadata["packages"][1]["license"] = "MPL-2.0"
        violations_non_empty = check_licenses.evaluate_metadata(
            metadata, repo_root, fips_graph=True
        )
        self.assertEqual(len(violations_non_empty), 1)
        self.assertIn("disallowed license expression 'MPL-2.0'", violations_non_empty[0])
        self.assertNotIn("without SPDX license field", violations_non_empty[0])

    def test_verify_aws_lc_fips_license_file_integrity_and_version_pin(self) -> None:
        complete_text = "\n".join(check_licenses.REQUIRED_AWS_LC_FIPS_SECTIONS)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkgs = [
                {
                    "name": "aws-lc-fips-sys",
                    "version": check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION,
                }
            ]

            # Missing file -> fails closed
            missing_err = check_licenses.verify_aws_lc_fips_license_file(root, pkgs)
            self.assertEqual(len(missing_err), 1)
            self.assertIn("missing LICENSE-aws-lc-fips", missing_err[0])

            # Truncated file missing SSLeay/OpenSSL sections -> fails closed
            (root / "LICENSE-aws-lc-fips").write_text("ISC license only\n", encoding="utf-8")
            trunc_err = check_licenses.verify_aws_lc_fips_license_file(root, pkgs)
            self.assertTrue(any("incomplete" in e for e in trunc_err), trunc_err)

            # Complete file + matching version -> passes
            (root / "LICENSE-aws-lc-fips").write_text(complete_text, encoding="utf-8")
            self.assertEqual(
                check_licenses.verify_aws_lc_fips_license_file(root, pkgs), []
            )

            # Version drift -> fails closed
            drifted_pkgs = [{"name": "aws-lc-fips-sys", "version": "0.15.0"}]
            drift_err = check_licenses.verify_aws_lc_fips_license_file(root, drifted_pkgs)
            self.assertEqual(len(drift_err), 1)
            self.assertIn("version drifted", drift_err[0])

    def test_run_cargo_metadata_error_diagnostics(self) -> None:
        repo_root = Path("/tmp/fake-cargo-workspace")

        # Non-zero cargo exit code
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

        # Malformed JSON output on exit 0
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
    """Drives `scripts/check-licenses.py` as a real CLI subprocess against a
    disposable Cargo workspace with a root package, `crates/pii-wasm` member,
    and a shared runtime crate carrying a dev-only feature that activates a
    GPL-3.0-only optional crate under `[dev-dependencies]`.
    """

    def _write_disposable_workspace(
        self, base_dir: Path, *, wasm_dep_license: str = "MIT OR Apache-2.0"
    ) -> Path:
        root = base_dir / "repo"
        vendor = base_dir / "vendor"
        for rel in (
            "src",
            "crates/pii-wasm/src",
            "crates/shared-core/src",
        ):
            (root / rel).mkdir(parents=True, exist_ok=True)
        for rel in ("wasm-dep/src", "dev-only-gpl/src"):
            (vendor / rel).mkdir(parents=True, exist_ok=True)

        (root / "Cargo.toml").write_text(
            """[workspace]
resolver = "2"
members = [".", "crates/pii-wasm", "crates/shared-core"]

[package]
name = "root-gateway"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[dependencies]
shared-core = { path = "crates/shared-core" }

[dev-dependencies]
shared-core = { path = "crates/shared-core", features = ["test-gpl-helper"] }
""",
            encoding="utf-8",
        )
        (root / "src/lib.rs").write_text("pub fn run() {}\n", encoding="utf-8")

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

        (vendor / "dev-only-gpl/Cargo.toml").write_text(
            """[workspace]

[package]
name = "dev-only-gpl"
version = "0.1.0"
edition = "2021"
license = "GPL-3.0-only"
""",
            encoding="utf-8",
        )
        (vendor / "dev-only-gpl/src/lib.rs").write_text("", encoding="utf-8")

        (root / "crates/pii-wasm/Cargo.toml").write_text(
            """[package]
name = "pii-wasm"
version = "0.1.0"
edition = "2021"
license = "Apache-2.0"

[dependencies]
shared-core = { path = "../shared-core" }
wasm-only-dep = { path = "../../../vendor/wasm-dep" }
""",
            encoding="utf-8",
        )
        (root / "crates/pii-wasm/src/lib.rs").write_text("", encoding="utf-8")

        (vendor / "wasm-dep/Cargo.toml").write_text(
            f"""[workspace]

[package]
name = "wasm-only-dep"
version = "0.1.0"
edition = "2021"
license = "{wasm_dep_license}"
""",
            encoding="utf-8",
        )
        (vendor / "wasm-dep/src/lib.rs").write_text("", encoding="utf-8")

        subprocess.run(
            ["cargo", "generate-lockfile"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        return root

    def test_cli_passes_with_dev_only_feature_and_fails_on_disallowed_wasm_dep(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # 1. All runtime dependencies permissive, while `[dev-dependencies]` enables
            # `shared-core/test-gpl-helper` -> `dev-only-gpl` (GPL-3.0-only).
            # Must exit 0 without false rejection!
            ws_root = self._write_disposable_workspace(base, wasm_dep_license="MIT")
            ok_run = subprocess.run(
                [sys.executable, str(_SCRIPT_PATH), "--repo-root", str(ws_root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                ok_run.returncode,
                0,
                f"expected exit 0, got {ok_run.returncode}\nstdout: {ok_run.stdout}\nstderr: {ok_run.stderr}",
            )
            self.assertIn("OK [root-gateway (-p root-gateway)]", ok_run.stdout)
            self.assertIn("OK [pii-wasm (-p pii-wasm)]", ok_run.stdout)

            # 2. Mutate WASM-only dependency to GPL-3.0-only -> CLI must exit 1
            # and name `pii-wasm` + `wasm-only-dep` in stderr.
            ws_root = self._write_disposable_workspace(
                base, wasm_dep_license="GPL-3.0-only"
            )
            bad_run = subprocess.run(
                [sys.executable, str(_SCRIPT_PATH), "--repo-root", str(ws_root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                bad_run.returncode,
                1,
                f"expected exit 1, got {bad_run.returncode}\nstdout: {bad_run.stdout}\nstderr: {bad_run.stderr}",
            )
            self.assertIn("pii-wasm", bad_run.stderr)
            self.assertIn("wasm-only-dep@0.1.0", bad_run.stderr)
            self.assertIn("GPL-3.0-only", bad_run.stderr)


if __name__ == "__main__":
    unittest.main()
