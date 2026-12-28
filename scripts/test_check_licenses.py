#!/usr/bin/env python3
"""Test suite for scripts/check-licenses.py.

Divided into two distinct layers:
1. Unit Tests (`SpdxAndMetadataUnitTests`): Fast, deterministic in-process tests
   covering SPDX expression parsing, unknown SPDX ID / exception rejection across
   all branches, `NOASSERTION+` / `NONE` compound rejection, `OpenSSL` FIPS
   package/version/source/checksum pinning, `LICENSE-aws-lc-fips` exact SHA-256
   integrity verification, `collect_runtime_packages` duplicate `(name, version)`
   disambiguation, `license_file` error formatting, and `run_cargo_metadata`
   failure diagnostics.
2. CLI E2E Integration Tests (`CheckLicensesCliE2ETests`): End-to-end subprocess
   tests running `python3 scripts/check-licenses.py --repo-root <tmp>` against a
   real temporary Cargo workspace using production crate names (`aisix-server`
   with `[features] fips` and `aisix-pii-wasm`), exercising all 3 production
   graph labels, FIPS-only violations, WASM-only violations, local-path
   `aws-lc-fips-sys` spoofing rejection, and `LICENSE-aws-lc-fips` corruption.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRIPT_PATH = Path(__file__).resolve().parent / "check-licenses.py"
_REPO_ROOT = _SCRIPT_PATH.parent.parent
_REAL_AWS_LC_FIPS_LICENSE = _REPO_ROOT / "LICENSE-aws-lc-fips"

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

        # Rejected outside fips_graph
        ok, _ = check_licenses.is_license_permitted(
            "aws-lc-fips-sys",
            expr,
            fips_graph=False,
            package_version=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION,
            package_source=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_SOURCE,
        )
        self.assertFalse(ok)

        # Rejected when source is None (local path crate) or git fork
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

        # Rejected on unreviewed version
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

        # Rejected for every other package name even with crates.io source
        for other_pkg in ("openssl-sys", "openssl", "aws-lc-sys", "some-crate"):
            ok, _ = check_licenses.is_license_permitted(
                other_pkg,
                expr,
                fips_graph=True,
                package_version=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_VERSION,
                package_source=check_licenses.EXPECTED_AWS_LC_FIPS_SYS_SOURCE,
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

            # 3. Codex repro: delete the fiat-crypto MIT body while keeping all
            # REQUIRED_AWS_LC_FIPS_SECTIONS heading markers -> MUST fail SHA-256!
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

            # Restore exact file for package/lockfile mutation checks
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

    def test_collect_runtime_packages_handles_mixed_pkg_dir_sorting_and_excludes_path_dev_dup(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            local_dup_dir = root / "dev-dup"
            local_dup_dir.mkdir(parents=True)
            ws_id = f"aisix-server 0.1.0 (path+file://{root})"
            reg_id = "dup-crate 1.0.0 (registry+https://github.com/rust-lang/crates.io-index)"
            path_dev_id = f"dup-crate 1.0.0 (path+file://{local_dup_dir})"

            metadata = {
                "workspace_members": [ws_id],
                "packages": [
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
                        "name": "dup-crate",
                        "version": "1.0.0",
                        "license": "MIT",
                        "source": "registry+https://github.com/rust-lang/crates.io-index",
                        "manifest_path": "/cargo/registry/dup-crate-1.0.0/Cargo.toml",
                    },
                    {
                        "id": path_dev_id,
                        "name": "dup-crate",
                        "version": "1.0.0",
                        "license": "GPL-3.0-only",
                        "source": None,
                        "manifest_path": str(local_dup_dir / "Cargo.toml"),
                    },
                ],
            }

            # Case A: active_packages contains only the registry runtime crate (`pkg_dir=None`).
            # The local path dev-dependency (`source=None`, `GPL-3.0-only`) MUST be excluded!
            runtime_only = check_licenses.collect_runtime_packages(
                metadata,
                root,
                root_name="aisix-server",
                active_packages={
                    ("aisix-server", "0.1.0", str(root)),
                    ("dup-crate", "1.0.0", None),
                },
            )
            self.assertEqual({p["id"] for p in runtime_only}, {ws_id, reg_id})

            # Case B: active_packages contains BOTH `(name, ver, None)` and `(name, ver, "/path")`.
            # Sorting must NOT raise TypeError comparing `None` and `str`!
            both = check_licenses.collect_runtime_packages(
                metadata,
                root,
                root_name="aisix-server",
                active_packages={
                    ("aisix-server", "0.1.0", str(root)),
                    ("dup-crate", "1.0.0", None),
                    ("dup-crate", "1.0.0", str(local_dup_dir)),
                },
            )
            self.assertEqual({p["id"] for p in both}, {ws_id, reg_id, path_dev_id})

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
    """Drives `scripts/check-licenses.py` as a real CLI subprocess against a
    disposable Cargo workspace matching the production `aisix-server` (with
    `fips` feature) + `aisix-pii-wasm` layout and dev-only feature isolation.
    """

    def _write_disposable_workspace(
        self,
        base_dir: Path,
        *,
        fips_dep_name: str = "fips-only-dep",
        fips_dep_version: str = "0.1.0",
        fips_dep_license: str = "MIT",
        wasm_dep_license: str = "MIT OR Apache-2.0",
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
        for rel in ("fips-dep/src", "wasm-dep/src", "dev-only-gpl/src"):
            (vendor / rel).mkdir(parents=True, exist_ok=True)

        if license_fips_override is None:
            shutil.copyfile(_REAL_AWS_LC_FIPS_LICENSE, root / "LICENSE-aws-lc-fips")
        elif license_fips_override != "":
            (root / "LICENSE-aws-lc-fips").write_text(
                license_fips_override, encoding="utf-8"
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
""",
            encoding="utf-8",
        )
        (root / "src/lib.rs").write_text("pub fn run() {}\n", encoding="utf-8")

        (vendor / "fips-dep/Cargo.toml").write_text(
            f"""[workspace]

[package]
name = "{fips_dep_name}"
version = "{fips_dep_version}"
edition = "2021"
license = "{fips_dep_license}"
""",
            encoding="utf-8",
        )
        (vendor / "fips-dep/src/lib.rs").write_text("", encoding="utf-8")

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

    def _run_cli(self, ws_root: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(_SCRIPT_PATH), "--repo-root", str(ws_root)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_production_graphs_dev_isolation_and_failure_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)

            # 1. Passing run: exercises all 3 production graph labels while ignoring
            # dev-only `shared-core/test-gpl-helper` -> `dev-only-gpl` (GPL-3.0-only).
            ws_root = self._write_disposable_workspace(base)
            ok_run = self._run_cli(ws_root)
            self.assertEqual(
                ok_run.returncode,
                0,
                f"expected exit 0, got {ok_run.returncode}\nstdout: {ok_run.stdout}\nstderr: {ok_run.stderr}",
            )
            self.assertIn("OK [default (--bin aisix)]:", ok_run.stdout)
            self.assertIn("OK [fips (--features aisix-server/fips)]:", ok_run.stdout)
            self.assertIn("OK [pii-wasm (-p aisix-pii-wasm)]:", ok_run.stdout)

            # 2. FIPS-only violation: disallowed crate behind `aisix-server/fips`
            ws_root = self._write_disposable_workspace(
                base, fips_dep_license="GPL-3.0-only"
            )
            fips_bad = self._run_cli(ws_root)
            self.assertEqual(fips_bad.returncode, 1)
            self.assertIn("OK [default (--bin aisix)]:", fips_bad.stdout)
            self.assertIn(
                "[fips (--features aisix-server/fips)] fips-only-dep@0.1.0",
                fips_bad.stderr,
            )

            # 3. Local path crate spoofing `aws-lc-fips-sys` 0.14.6 with `OpenSSL`
            # MUST fail closed because its source is not crates.io!
            ws_root = self._write_disposable_workspace(
                base,
                fips_dep_name="aws-lc-fips-sys",
                fips_dep_version="0.14.6",
                fips_dep_license="ISC AND (Apache-2.0 OR ISC) AND OpenSSL",
            )
            spoof_bad = self._run_cli(ws_root)
            self.assertEqual(spoof_bad.returncode, 1)
            self.assertIn("aws-lc-fips-sys@0.14.6", spoof_bad.stderr)

            # 4. WASM-only violation: disallowed crate on `aisix-pii-wasm`
            ws_root = self._write_disposable_workspace(
                base, wasm_dep_license="GPL-3.0-only"
            )
            wasm_bad = self._run_cli(ws_root)
            self.assertEqual(wasm_bad.returncode, 1)
            self.assertIn(
                "[pii-wasm (-p aisix-pii-wasm)] wasm-only-dep@0.1.0",
                wasm_bad.stderr,
            )

            # 5. Missing or corrupted `LICENSE-aws-lc-fips` -> fails closed in FIPS graph
            ws_root = self._write_disposable_workspace(
                base, license_fips_override=""
            )
            missing_lic = self._run_cli(ws_root)
            self.assertEqual(missing_lic.returncode, 1)
            self.assertIn("missing LICENSE-aws-lc-fips", missing_lic.stderr)


if __name__ == "__main__":
    unittest.main()
