# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from verify import POLICY, SCHEMA, TARGET, elf_probe, sha

HERE = Path(__file__).resolve().parent
PTX = """.version 8.7
.target sm_{arch}
.address_size 64
.visible .entry public_fixture() {{ ret; }}
{other}
"""


def record(root, binary=b"fake", extra=False):
    # All paths/artifacts are synthetic and kept out of published packs.
    comp = root / "synthetic"
    (comp / "source").mkdir(parents=True)
    files = {"operator.cubin": binary, "abi.json": b'{"name":"public_fixture","threadGroupSize":[32,1,1]}',
             "source/public_fixture.cu": b'extern "C" __global__ void public_fixture() {}'}
    for name, content in files.items():
        (comp / name).write_bytes(content)
    components = {"synthetic": {"entry": "public_fixture", "sha256": {p: sha(b) for p, b in files.items()}}}
    manifest = {"schema": SCHEMA, "target": TARGET, "components": components}
    (root / "manifest.json").write_bytes(json.dumps(manifest).encode())
    approval = root.parent / "approval.json"
    manifest["schema"] = POLICY
    approval.write_bytes(json.dumps(manifest).encode())
    if extra:
        (comp / "unknown.bin").touch()
    return approval


def check(root, approval, pin=None, ok=False):
    cmd = [sys.executable, str(HERE / "verify.py"), str(root), "--approval", str(approval),
           "--approval-sha256", pin if pin is not None else sha(approval.read_bytes())]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if (p.returncode == 0) != ok:
        raise AssertionError((p.returncode, p.stdout, p.stderr))
    return p.stdout if ok else p.stderr


@unittest.skipUnless(shutil.which("ptxas") and shutil.which("cuobjdump"), "CUDA Toolkit offline tools not on PATH")
class RealCudaElfFixture(unittest.TestCase):
    def compile(self, root, arch, other=""):
        pt, out = root / "fixture.ptx", root / "fixture.cubin"
        pt.write_text(PTX.format(arch=arch, other=other), encoding="ascii")
        subprocess.run(["ptxas", f"-arch=sm_{arch}", str(pt), "-o", str(out)],
                       capture_output=True, check=True, timeout=15)
        return out.read_bytes()

    def test_accept_real_sm120a_no_runtime_claim(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            root = base / "candidate"
            approval = record(root, self.compile(base, "120a"))
            report = json.loads(check(root, approval, ok=True))
            self.assertEqual(report["target"], TARGET)
            self.assertFalse(report["module_loaded"])
            self.assertFalse(report["gpu_executed"])
            self.assertFalse(report["model_parity_verified"])

    def test_reject_sm120_even_when_hashes_and_manifest_agree(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            root = base / "candidate"
            approval = record(root, self.compile(base, "120"))
            self.assertIn("did not identify exactly one SM120a image", check(root, approval))

    def test_reject_unapproved_second_launch_entry(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            root = base / "candidate"
            approval = record(root, self.compile(base, "120a", ".visible .entry extra_fixture() { ret; }"))
            self.assertIn("unexpected CUDA launch entries", check(root, approval))


class FailClosedTests(unittest.TestCase):
    def test_wrong_approval_pin(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "candidate"
            approval = record(root)
            self.assertIn("approval SHA-256", check(root, approval, "0" * 64))

    def test_empty_inventory_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "candidate"
            approval = record(root)
            approval.write_bytes(json.dumps({"schema": POLICY, "target": TARGET, "components": {}}).encode())
            self.assertIn("at least one component", check(root, approval))

    def test_extra_file_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "candidate"
            approval = record(root, extra=True)
            self.assertIn("unexpected or missing members", check(root, approval))

    def test_candidate_must_match_approved_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "candidate"
            approval = record(root)
            path = root / "manifest.json"
            path.write_bytes(path.read_bytes().replace(b"public_fixture", b"changed_fixture"))
            self.assertIn("independently approved inventory", check(root, approval))

    def test_raw_elf_magic_not_optional(self):
        with self.assertRaisesRegex(ValueError, "not a 64-bit"):
            elf_probe(b"sm_120a", "must-not-run")

    def test_duplicate_json_key_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "candidate"
            approval = record(root)
            path = root / "manifest.json"
            path.write_bytes(path.read_bytes().replace(b'{"schema"', b'{"target":null,"schema"'))
            self.assertIn("duplicate JSON key: target", check(root, approval))


if __name__ == "__main__":
    unittest.main()
