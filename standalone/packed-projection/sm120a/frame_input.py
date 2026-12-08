# SPDX-License-Identifier: AGPL-3.0-only
"""Standalone Lumine 2 frame-token / three-axis position construction."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameInput:
    token_ids: tuple[int, ...]
    position_ids: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    image_range: range
    next_position: int


def make_frame_input(tokenizer, *, system: str, prompt: str, patch_rows: int,
                     patch_columns: int, max_tokens: int, output_reserve: int = 0) -> FrameInput:
    """Construct one RGB frame request. Grid dimensions are before spatial 2x2 merge.

    Tokenizer must be loaded from the pinned MP3.5a bundle. Image embeddings are
    written into image_range; this function never executes actions.
    """
    if (type(patch_rows) is not int or type(patch_columns) is not int
            or min(patch_rows, patch_columns) <= 0 or patch_rows % 2 or patch_columns % 2):
        raise ValueError("visual patch grid must have positive even dimensions")
    if (type(max_tokens) is not int or type(output_reserve) is not int
            or not 0 <= output_reserve < max_tokens):
        raise ValueError("invalid context budget")
    if not isinstance(system, str) or not isinstance(prompt, str):
        raise TypeError("system and prompt must be strings")
    if "<|" in system or "<|" in prompt:
        raise ValueError("request text must not contain tokenizer control tokens")

    start, stop = "<|im_start|>", "<|im_end|>"
    v_start, v_pad, v_stop = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
    controls = [tokenizer.token_to_id(v) for v in (start, stop, v_start, v_pad, v_stop)]
    if any(type(v) is not int or v < 0 for v in controls) or len(set(controls)) != len(controls):
        raise ValueError("tokenizer does not expose distinct Lumine control tokens")
    _, _, v_start_id, v_pad_id, v_stop_id = controls
    header = f"{start}system\n{system}{stop}\n{start}user\n"
    p = f"\n{start}user\n{prompt}{stop}\n{v_start}"
    suffix = f"{v_stop}{stop}\n{start}assistant\n"
    prefix_ids = (tuple(tokenizer.encode(header, add_special_tokens=False).ids)
                  + tuple(tokenizer.encode(p, add_special_tokens=False).ids))
    suffix_ids = tuple(tokenizer.encode(suffix, add_special_tokens=False).ids)
    if not prefix_ids or not suffix_ids or prefix_ids[-1] != v_start_id or suffix_ids[0] != v_stop_id:
        raise ValueError("tokenizer does not preserve the image boundary")
    if v_pad_id in prefix_ids or v_pad_id in suffix_ids:
        raise ValueError("unexpected image placeholder in the text")

    h, w = patch_rows // 2, patch_columns // 2
    first = len(prefix_ids)
    count = h * w
    full = first + count + len(suffix_ids)
    if full + output_reserve > max_tokens:
        raise ValueError("frame request and output reserve exceed context budget")
    visual_end_position = first + max(h, w)
    left = tuple(range(first))
    right = tuple(range(visual_end_position, visual_end_position + len(suffix_ids)))
    visual_t = (first,) * count
    visual_h = tuple(first + row for row in range(h) for _ in range(w))
    visual_w = tuple(first + col for _ in range(h) for col in range(w))
    return FrameInput(prefix_ids + (v_pad_id,) * count + suffix_ids,
                      (left + visual_t + right, left + visual_h + right, left + visual_w + right),
                      range(first, first + count), visual_end_position + len(suffix_ids))
