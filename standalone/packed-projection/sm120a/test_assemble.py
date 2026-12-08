# SPDX-License-Identifier: AGPL-3.0-or-later
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from assemble import assemble
from test_verify import record
from verify import sha


class AssemblyTests(unittest.TestCase):
    def test_deterministic_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            top = Path(d)
            inp = top / "inputs"
            approval = record(inp, extra=True)
            kwargs = (approval, sha(approval.read_bytes()))
            a, b = top / "a.zip", top / "b.zip"
            with patch("assemble.verify", return_value={"components": ["synthetic"]}):
                assemble(inp, a, *kwargs)
                assemble(inp, b, *kwargs)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            with zipfile.ZipFile(a) as archive:
                self.assertEqual(set(archive.namelist()), {"manifest.json", "synthetic/operator.cubin",
                    "synthetic/abi.json", "synthetic/source/public_fixture.cu"})

    def test_modified_source_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as d:
            top = Path(d)
            inp = top / "inputs"
            approval = record(inp)
            (inp / "synthetic/source/public_fixture.cu").write_bytes(b"changed")
            out = top / "output.zip"
            with self.assertRaisesRegex(ValueError, "file digest mismatch"):
                assemble(inp, out, approval, sha(approval.read_bytes()))
            self.assertFalse(out.exists())

    def test_wrong_approval_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as d:
            top = Path(d)
            approval = record(top / "inputs")
            with self.assertRaisesRegex(ValueError, "approval digest mismatch"):
                assemble(top / "inputs", top / "output.zip", approval, "0"*64)
            self.assertFalse((top / "output.zip").exists())
