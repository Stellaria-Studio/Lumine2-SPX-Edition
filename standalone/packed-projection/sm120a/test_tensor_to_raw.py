# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from tensor_to_raw import export_tensor


class MigrationTests(unittest.TestCase):
    def test_preserves_bits_layout_and_existing_output(self):
        payload = b"\x11\x00\x22\x00"
        meta = dict(encoding="BF16", shape=[2], parts={"weight": {"dtype":"BF16","shape":[2]}})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "tensor.zip"
            with patch("tensor_to_raw.Weights") as stub:
                stub.return_value.tensors={"layer": {"sha256":"e"*64}}
                stub.return_value.read.return_value=(meta, {"weight":memoryview(payload)})
                export_tensor(root, "a"*64, "layer", target)
                with zipfile.ZipFile(target) as z:
                    entry=json.loads(z.read("tensor.json"))
                    self.assertEqual(z.read("weight.bin"),payload)
                    self.assertEqual(entry["parts"]["weight"]["sha256"],hashlib.sha256(payload).hexdigest())
                    self.assertEqual(entry["source_shard_sha256"],"e"*64)
                with self.assertRaises(FileExistsError):
                    export_tensor(root,"a"*64,"layer",target)
            with self.assertRaisesRegex(ValueError,"invalid tensor name"):
                export_tensor(root,"a"*64,"../layer",target)
