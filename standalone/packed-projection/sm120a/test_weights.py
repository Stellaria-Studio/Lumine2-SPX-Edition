import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from weights import SCHEMA, Weights


class LoadWeightsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.shard = self.root / ("1" * 64 + ".safetensors")
        self.payload = b"\x80\x3f\x00\x40"
        header = json.dumps({"weight": {"dtype": "BF16", "shape": [2],
                                       "data_offsets": [0, 4]}}).encode()
        self.shard.write_bytes(struct.pack("<Q", len(header)) + header + self.payload)
        self.manifest = {"schema": SCHEMA, "state": "PackedWeightCandidate", "packed_payload_bytes": 4,
                         "tensors": {"x": {"file": self.shard.name, "encoding": "BF16", "shape": [2],
                                          "payload_bytes": 4, "sha256": self.sha(self.shard.read_bytes())}}}

    @staticmethod
    def sha(data):
        return hashlib.sha256(data).hexdigest()

    def seal(self):
        data = json.dumps(self.manifest).encode()
        (self.root / "spx-weights.json").write_bytes(data)
        return self.sha(data)

    def test_load_bits(self):
        meta, parts = Weights(self.root, self.seal()).read("x")
        self.assertEqual(meta["shape"], [2])
        self.assertEqual(bytes(parts["weight"]), self.payload)
        self.assertTrue(parts["weight"].readonly)

    def test_verify_without_materializing(self):
        _, parts = Weights(self.root, self.seal()).read("x", materialize=False)
        self.assertFalse(parts)

    def test_manifest_wrong_pin(self):
        self.seal()
        with self.assertRaisesRegex(ValueError, "trusted SHA"):
            Weights(self.root, "0" * 64)

    def test_corrupted_shard(self):
        weights = Weights(self.root, self.seal())
        self.shard.write_bytes(self.shard.read_bytes()[:-1] + b"\xff")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            weights.read("x")

    def test_reject_path_traversal(self):
        self.manifest["tensors"]["x"]["file"] = "../" + self.shard.name
        with self.assertRaisesRegex(ValueError, "invalid manifest"):
            Weights(self.root, self.seal())

    def test_reject_header_shape_disagreement(self):
        self.manifest["tensors"]["x"]["shape"] = [1, 2]
        with self.assertRaisesRegex(ValueError, "invalid tensor part"):
            Weights(self.root, self.seal()).read("x")


if __name__ == "__main__":
    unittest.main()
