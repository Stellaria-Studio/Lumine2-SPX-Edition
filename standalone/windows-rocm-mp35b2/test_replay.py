"""Local protocol, image, dispatch and sampled-reference checks without a GPU."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

import audit
import replay


class ReplayTest(unittest.TestCase):
    def test_prepare(self):
        frame = np.zeros((1080, 1920, 4), np.uint8)
        frame[:, 960:, 2] = 255
        jpeg = replay.prepare(frame)
        self.assertEqual(jpeg, replay.prepare(frame[:, :, :3].copy()))
        result = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(result.shape, (720, 1280, 3))
        self.assertGreater(result[360, 1000, 2], 245)
        for bad in (None, frame[:720], frame[..., 0], frame.astype(np.uint16)):
            with self.assertRaises(ValueError):
                replay.prepare(bad)

    def test_pipe(self):
        for reuse in (True, False):
            data = replay.request("示例", b"test", reuse)
            n, = struct.unpack_from("<I", data)
            self.assertEqual(data[4:5], b"1" if reuse else b"0")
            prompt = data[5:4+n].decode()
            self.assertIn("示例", prompt)
            self.assertEqual(prompt.count(replay.MARKER), 1)
            self.assertTrue(prompt.endswith("<|im_start|>assistant\n<|action_start|>"))
            self.assertEqual(data[4+n:], b"\x04\x00\x00\x00test")
        for invalid in (" ", replay.MARKER, "<|im_start|>", "x" * 65536):
            with self.assertRaises(ValueError):
                replay.request(invalid, b"image", True)

    def test_dispatch(self):
        groups = {f"layer{i}": i % 6 for i in range(197)}
        matrices = {**groups, **dict.fromkeys(replay.LAST, 1)}
        trace = ("using device ROCm0 (AMD Radeon RX 7800M)\n"
                 "offloaded 34/34 layers to GPU\nmtmd_backends: using ROCm0 backend\n")
        trace += "".join(f"B2_MAT {name} {i} gemm 887\n" for name, i in groups.items())
        trace += "".join(f"B2_MAT {name} {i} gemv 1\n" for name, i in matrices.items())
        report = replay.verify_dispatch(trace, matrices)
        self.assertEqual(report["gemv"]["count"], 201)
        self.assertEqual(report["gemm"]["count"], 197)
        for old, new in (("ROCm0", "CPU"), ("34/34", "31/34"), ("gemm 887", "gemm 880"),
                         ("layer1 1", "layer1 2"), ("output.weight", "unknown"),
                         ("B2_MAT layer0", "SKIP layer0")):
            with self.assertRaises(ValueError):
                replay.verify_dispatch(trace.replace(old, new, 1), matrices)

    def test_transfer_accounting(self):
        entries = {f"v.blk.{i+3}.weight": {"size": 730791936 // 96} for i in range(96)}
        text = "".join(f"B2_STREAM stage name={k} bytes={v['size']}\n" for k, v in entries.items())
        text += "B2_STREAM free bytes=921684928 copies=192 copied_bytes=1461583872 loaded_bytes=921684928 unique=96"
        self.assertEqual(replay.verify_stream(text, entries, 2)["unique"], 96)
        with self.assertRaises(ValueError):
            replay.verify_stream(text.replace("copies=192", "copies=191"), entries, 2)
        with self.assertRaises(ValueError):
            replay.verify_stream(text, entries, 3)

    def test_projection_capture(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.bin"
            weights = np.array([[1, 2], [3, -1]], dtype=np.float64)
            def compare(output):
                np.array([2, 1, 4, output], dtype="<f4").tofile(path)
                return audit.compare(path, (2, 2), [0, 1], weights)
            self.assertFalse(compare(5)["failures"])
            self.assertTrue(compare(7)["failures"])
            with self.assertRaises(ValueError):
                compare(np.nan)


if __name__ == "__main__":
    unittest.main()
