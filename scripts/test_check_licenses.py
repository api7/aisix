#!/usr/bin/env python3
"""Unit tests (including negative mutation tests) for scripts/check-licenses.py."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parent / "check-licenses.py"
_SPEC = importlib.util.spec_from_file_location("check_licenses", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
check_licenses = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_licenses)


class SpdxLicenseCheckTests(unittest.TestCase):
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
            # Dual/tri-licensed where at least one option is permissive:
            "Apache-2.0 OR GPL-2.0",
            "MIT OR Apache-2.0 OR LGPL-2.1-or-later",
        ]
        for expr in permitted:
            with self.subTest(expr=expr):
                ok, reason = check_licenses.is_license_permitted("some-crate", expr)
                self.assertTrue(ok, f"expected {expr!r} to pass, got: {reason}")

    def test_rejected_copyleft_missing_and_invalid_expressions(self) -> None:
        rejected = [
            None,
            "",
            "   ",
            "NOASSERTION",
            "NONE",
            "Unknown",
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

        # Permitted ONLY for aws-lc-fips-sys when evaluating the fips graph:
        ok, reason = check_licenses.is_license_permitted(
            "aws-lc-fips-sys", expr, fips_graph=True
        )
        self.assertTrue(ok, reason)

        # Rejected for aws-lc-fips-sys in the default non-fips graph:
        ok, _ = check_licenses.is_license_permitted(
            "aws-lc-fips-sys", expr, fips_graph=False
        )
        self.assertFalse(ok)

        # Rejected for any other package even in the fips graph:
        for other_pkg in ("openssl-sys", "openssl", "aws-lc-sys", "some-crate"):
            ok, _ = check_licenses.is_license_permitted(
                other_pkg, expr, fips_graph=True
            )
            self.assertFalse(ok, f"OpenSSL must be rejected for {other_pkg}")

    def test_graph_excludes_dev_dependencies_and_catches_bad_runtime_dep(self) -> None:
        repo_root = Path("/repo")
        metadata = {
            "workspace_members": [
                "aisix-server 0.0.0 (path+file:///repo/crates/aisix-server)",
                "aisix-pii-wasm 0.0.0 (path+file:///repo/crates/aisix-pii-wasm)",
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
                    "id": "aisix-pii-wasm 0.0.0 (path+file:///repo/crates/aisix-pii-wasm)",
                    "name": "aisix-pii-wasm",
                    "version": "0.0.0",
                    "license": "Apache-2.0",
                    "manifest_path": "/repo/crates/aisix-pii-wasm/Cargo.toml",
                },
                {
                    "id": "good-dep 1.0.0",
                    "name": "good-dep",
                    "version": "1.0.0",
                    "license": "MIT",
                    "manifest_path": "/cargo/good-dep/Cargo.toml",
                },
                {
                    "id": "wasm-dep 1.0.0",
                    "name": "wasm-dep",
                    "version": "1.0.0",
                    "license": "MIT OR Apache-2.0",
                    "manifest_path": "/cargo/wasm-dep/Cargo.toml",
                },
                {
                    "id": "dev-only-copyleft 1.0.0",
                    "name": "dev-only-copyleft",
                    "version": "1.0.0",
                    "license": "GPL-3.0-only",
                    "manifest_path": "/cargo/dev-only-copyleft/Cargo.toml",
                },
            ],
            "resolve": {
                "nodes": [
                    {
                        "id": "aisix-server 0.0.0 (path+file:///repo/crates/aisix-server)",
                        "deps": [
                            {"pkg": "good-dep 1.0.0", "dep_kinds": [{"kind": None}]},
                            {
                                "pkg": "dev-only-copyleft 1.0.0",
                                "dep_kinds": [{"kind": "dev"}],
                            },
                        ],
                    },
                    {
                        "id": "aisix-pii-wasm 0.0.0 (path+file:///repo/crates/aisix-pii-wasm)",
                        "deps": [
                            {"pkg": "wasm-dep 1.0.0", "dep_kinds": [{"kind": None}]},
                        ],
                    },
                    {"id": "good-dep 1.0.0", "deps": []},
                    {"id": "wasm-dep 1.0.0", "deps": []},
                    {"id": "dev-only-copyleft 1.0.0", "deps": []},
                ]
            },
        }
        self.assertEqual(
            check_licenses.evaluate_metadata(metadata, repo_root, fips_graph=False),
            [],
        )
        self.assertEqual(
            check_licenses.evaluate_metadata(
                metadata, repo_root, fips_graph=False, root_name="aisix-pii-wasm"
            ),
            [],
        )

        # Mutate normal dependency to MPL-2.0 -> must fail closed:
        metadata["packages"][2]["license"] = "MPL-2.0"
        violations = check_licenses.evaluate_metadata(
            metadata, repo_root, fips_graph=False
        )
        self.assertEqual(len(violations), 1)
        self.assertIn("good-dep@1.0.0", violations[0])

        # Mutate pii-wasm dependency to `license: None, license_file: "LICENSE"` -> must fail closed:
        metadata["packages"][3]["license"] = None
        metadata["packages"][3]["license_file"] = "LICENSE"
        wasm_violations = check_licenses.evaluate_metadata(
            metadata, repo_root, fips_graph=False, root_name="aisix-pii-wasm"
        )
        self.assertEqual(len(wasm_violations), 1)
        self.assertIn("wasm-dep@1.0.0", wasm_violations[0])
        self.assertIn("license_file='LICENSE'", wasm_violations[0])


if __name__ == "__main__":
    unittest.main()
