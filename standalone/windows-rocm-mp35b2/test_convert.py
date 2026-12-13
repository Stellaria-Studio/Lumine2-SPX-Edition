"""CPU-only conversion checks using small synthetic tensors, no model or GPU."""

from hashlib import sha256
import io
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import convert
from container_b2 import B2
import mapping
import repack


def int3():
    """16 x 256 with every signed INT3 value crossing the word boundaries."""
    meta = dict(encoding="INT3", shape=[16, 256], group_size=64, tensor_scale=1.0)
    codes = sum(i << (3 * i) for i in range(8)).to_bytes(3, "little")
    return meta, dict(words=codes * 512, scales=struct.pack("<e", 0.5) * 64)


class ConversionTests(unittest.TestCase):
    def test_all_codec_headers(self):
        # Ground truth for 4096 values including the aligned allocation.
        for codec, encoding, group, kind, size, words, scales in [
            (0, "MXFP4_W3", 32, 11, 1760, 1536, 128),
            (1, "INT3",     64, 11, 1760, 1536, 128),
            (2, "NF3_32",   32,  2, 2304, 1536, 256),
            (3, "NF3_64",   64, 11, 1760, 1536, 128),
            (4, "MXFP4",    32,  2, 2304, 2048, 128),
            (5, "NVFP4",    16,  6, 2816, 2048, 256),
        ]:
            with self.subTest(encoding=encoding):
                meta = dict(encoding=encoding, shape=[16, 256], group_size=group, tensor_scale=0.5)
                header = struct.pack("<7If32x", 0x32425853, codec, 16, 256, group, words, scales, 0.5)
                self.assertEqual(repack.storage(meta), (kind, size, header))

    def test_int3_row_slice(self):
        meta, parts = int3()
        got = mapping.unpack(meta, parts, 2, 5)
        expect = np.tile([0, 0.5, 1, 1.5, -2, -1.5, -1, -0.5], (3, 32))
        np.testing.assert_array_equal(got, expect)
        with self.assertRaises(ValueError):
            mapping.unpack(meta, parts, 0, 17)

    def test_padded_nvfp4_scales(self):
        meta = dict(encoding="NVFP4", shape=[2, 4304], group_size=16, tensor_scale=0.5)
        # The three padding bytes after each set of scales must never be decoded.
        scales = b"".join(bytes([value]) * 269 + b"\xff" * 3 for value in (0x38, 0x40))
        parts = dict(words=b"\x2a" * 4304, scales=scales)
        got = mapping.unpack(meta, parts)
        np.testing.assert_array_equal(got, np.tile([[-0.5, 0.5], [-1, 1]], (1, 2152)))

    def test_head_reordering_keeps_bytes(self):
        meta = dict(shape=[4096, 4096])
        rows = np.tile(np.arange(32, dtype=np.uint8), (4096, 1))
        parts = dict(words=rows.tobytes(), scales=(31 - rows).tobytes())
        out = mapping.packed("blk.0.ssm_out.weight", meta, parts)
        order = [*range(0, 32, 2), *range(1, 32, 2)]
        self.assertEqual(out["words"], bytes(order) * 4096)
        self.assertEqual(out["scales"], bytes(31 - i for i in order) * 4096)

    def test_bf16_round_to_even(self):
        values = np.array([0x3f808000, 0x3f818000, 0xbf808001], dtype="<u4").view("<f4")
        np.testing.assert_array_equal(convert.bf16(values), [0x3f80, 0x3f82, 0xbf81])

    def test_compact_writer_and_verification(self):
        class Source:
            def read(self, name):
                return int3()

        prefix = b"synthetic-directory".ljust(32, b"\0")
        entry = dict(offset=0, size=1760, shape=(16, 256), kind=11, encoding="INT3", sources=("q",))
        entries = {"output.weight": entry}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mini.b2pack"
            convert.write_graph(path, Source(), prefix, entries)
            expected = struct.pack("<7If32x", 0x32425853, 1, 16, 256, 64, 1536, 128, 1.0)
            expected += int3()[1]["words"] + int3()[1]["scales"]
            self.assertEqual(path.read_bytes(), prefix + expected + bytes(32))
            checksum, stats = repack.verify_language(path, prefix, entries)
            self.assertEqual(checksum, sha256(path.read_bytes()).hexdigest())
            self.assertEqual(stats["payload_sha256"], sha256(expected).hexdigest())
            for offset in (0, len(prefix), len(prefix) + len(expected)):
                with self.subTest(corrupt_byte=offset):
                    data = bytearray(prefix + expected + bytes(32))
                    data[offset] ^= 1
                    path.write_bytes(data)
                    with self.assertRaises(ValueError):
                        repack.verify_language(path, prefix, entries)

    def test_bad_packed_inputs(self):
        meta, parts = int3()
        for override in (dict(group_size=32), dict(tensor_scale=float("nan")), dict(shape=[8, 256])):
            with self.assertRaises(ValueError):
                repack.storage(dict(meta, **override))
        with self.assertRaises(ValueError):
            repack.write_packed(io.BytesIO(), meta, dict(parts, scales=b""))

    def test_invalid_source_and_output(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / convert.NAMES[0]
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "MP3.5b2"):
                B2(path)
            with self.assertRaisesRegex(ValueError, "metadata SHA-256"):
                convert.metadata(folder, False)
            with self.assertRaisesRegex(ValueError, "empty"):
                convert.convert(path, folder, folder)
            self.assertEqual(path.read_bytes(), b"invalid")


if __name__ == "__main__":
    unittest.main()
