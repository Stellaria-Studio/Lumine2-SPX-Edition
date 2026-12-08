# SPDX-License-Identifier: AGPL-3.0-or-later
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from community_tools import device_info, layout, pack_i8

ROOT = Path(__file__).resolve().parent


def cli(*args, ok=True):
    got = subprocess.run([sys.executable, str(ROOT / "community_pack.py"), *map(str, args)],
                         capture_output=True, text=True)
    if (got.returncode == 0) != ok:
        raise AssertionError((got.returncode, got.stdout, got.stderr))
    return got.stdout


class PackToolTests(unittest.TestCase):
    def test_metadata_reports_family_not_a_qualification(self):
        row, = device_info("0, NVIDIA GeForce RTX 5070, 12.0, 621.40\n")
        self.assertEqual(row["reported_target"], "cuda.sm120-family")
        with self.assertRaises(ValueError):
            device_info("invalid,nvidia\n")

    def test_layout_matches_tail_and_scale_contract(self):
        counts = json.loads(cli("layout", "nvfp4", 3, 18, 48))
        self.assertEqual(counts["words"], {"activation": 54, "weight": 108, "scale": 18, "output": 54})
        self.assertEqual(layout("w3", 1, 1, 64)["words"]["weight"], 6)
        cli("layout", "w3", 1, 1, 48, ok=False)
        cli("layout", "w3", 2**31, 1, 1024, ok=False)

    def test_fixture_contains_signed_int8_and_zero_tail(self):
        nums = pack_i8([[0.0, 1.0, -1.0]], 3)
        s, *q = struct.unpack("<f32b", nums)
        self.assertAlmostEqual(s, 1 / 127)
        self.assertEqual(q, [0, 127, -127] + 29 * [0])
        self.assertEqual(struct.unpack("<f32b", pack_i8([[0]], 1)), (1.0,) + (0,) * 32)
        with self.assertRaises(ValueError):
            pack_i8([[float("nan")]], 1)

    def test_cli_fixture_does_not_replace_output(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "in.json").write_text("[[1,-1]]", encoding="utf-8")
            cli("pack-fixture", p / "in.json", p / "out.bin", 2)
            self.assertEqual(len((p / "out.bin").read_bytes()), 36)
            cli("pack-fixture", p / "in.json", p / "out.bin", 2, ok=False)

    def test_cli_package_archive_is_deterministic_and_pinned(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            a, b = p / "a.zip", p / "b.zip"
            cli("build", a)
            cli("build", b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            h = hashlib.sha256(a.read_bytes()).hexdigest()
            report = json.loads(cli("inspect", "--archive", a, "--expect-sha256", h))
            self.assertEqual(report["architectures"], ["cuda.sm89"])
            self.assertFalse(report["end_to_end_inference"])
            self.assertEqual(len(report["components"]), 2)
            cli("verify", "--archive", a, "--expect-sha256", "0" * 64, ok=False)
            cli("verify", "--expect-sha256", h, ok=False)

    def test_projection_fixture_w3_and_fp4_complete_roundtrip(self):
        for kind, expected in (("w3", [26, 39, 52]), ("fp4", [18.5, 27.75, 37])):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                root = Path(d) / kind
                meta = json.loads(cli("projection-fixture", "generate", kind, root))
                self.assertEqual([row[0] for row in meta["expected_output"]], expected)
                self.assertEqual([row[1] for row in meta["expected_output"]], [-x for x in expected])
                report = json.loads(cli("projection-fixture", "verify", kind, root))
                self.assertTrue(report["packing_bit_exact"])
                self.assertFalse(report["gpu_validation"])
                self.assertFalse(report["rocm_validation"])
                self.assertEqual(report["cpu_numeric_check"]["values"], 54)
                self.assertEqual(report["cpu_numeric_check"]["max_absolute_error"], 0)
                candidate = Path(d) / "result.bin"
                data = bytearray((root / "expected-fp32.bin").read_bytes())
                struct.pack_into("<f", data, 0, expected[0] + 0.000004)
                candidate.write_bytes(data)
                got = json.loads(cli("projection-fixture", "verify", kind, root, "--candidate-output", candidate))
                self.assertGreater(got["candidate_numeric_check"]["max_absolute_error"], 0)
                struct.pack_into("<f", data, 0, expected[0] + 0.00002)
                candidate.write_bytes(data)
                cli("projection-fixture", "verify", kind, root, "--candidate-output", candidate, ok=False)
                target = root / "weights.bin"
                modified = bytearray(target.read_bytes())
                modified[0] ^= 1
                target.write_bytes(modified)
                cli("projection-fixture", "verify", kind, root, ok=False)

    def test_cli_rebuild_check_compares_actual_bytes(self):
        path = ROOT / "w3-indexed" / "operator.ptx"
        self.assertIn("Byte-identical", cli("check-rebuild", "w3-indexed", path))
        cli("check-rebuild", "scaled-fp4-tile16", path, ok=False)


if __name__ == "__main__":
    unittest.main()
