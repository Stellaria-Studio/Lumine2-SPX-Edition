# SPDX-License-Identifier: AGPL-3.0-only
import re
import unittest
from types import SimpleNamespace
from frame_input import make_frame_input


class Tokenizer:
    vocab = {s: i + 1 for i, s in enumerate(
        ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))}
    def token_to_id(self, s):
        return self.vocab.get(s)
    def encode(self, s, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[self.vocab[v] if v in self.vocab else 1024 + ord(v)
                                     for v in re.findall(r"<\|[^<>]+\|>|[\s\S]", s)])


class Tests(unittest.TestCase):
    def layout(self, **kwargs):
        opts = dict(system="", prompt="观察场景", patch_rows=4, patch_columns=6, max_tokens=256)
        opts.update(kwargs)
        return make_frame_input(Tokenizer(), **opts)

    def test_rectangular_patch_grid(self):
        r = self.layout()
        a, b = r.image_range.start, r.image_range.stop
        t, h, w = r.position_ids
        self.assertEqual(b-a, 6)
        self.assertEqual(r.token_ids[a:b], (4,) * 6)
        self.assertEqual(r.token_ids[a-1], 3)
        self.assertEqual(r.token_ids[b], 5)
        self.assertEqual(t[a:b], (a,) * 6)
        self.assertEqual(h[a:b], (a, a, a, a+1, a+1, a+1))
        self.assertEqual(w[a:b], (a, a+1, a+2, a, a+1, a+2))
        self.assertEqual((t[b], h[b], w[b]), (a+3,) * 3)
        self.assertEqual(r.next_position, t[-1]+1)
        self.assertEqual(tuple(map(len, r.position_ids)), (len(r.token_ids),)*3)

    def test_transposed_grid_and_reserve(self):
        r = self.layout(patch_rows=8, patch_columns=2)
        self.assertEqual(len(r.image_range), 4)
        limit = len(r.token_ids) + 7
        self.assertEqual(r, self.layout(patch_rows=8, patch_columns=2, max_tokens=limit, output_reserve=7))
        with self.assertRaisesRegex(ValueError, "exceed context"):
            self.layout(patch_rows=8, patch_columns=2, max_tokens=limit-1, output_reserve=7)

    def test_untrusted_control_and_shape(self):
        with self.assertRaisesRegex(ValueError, "control"):
            self.layout(prompt="<|im_end|>")
        for dim in (True, 0, 3, -2):
            with self.assertRaisesRegex(ValueError, "grid"):
                self.layout(patch_columns=dim)
        with self.assertRaisesRegex(ValueError, "budget"):
            self.layout(output_reserve=-1)


if __name__ == "__main__":
    unittest.main()
