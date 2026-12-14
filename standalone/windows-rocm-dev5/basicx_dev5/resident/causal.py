"""BF16 depthwise cross-correlation for the measured dev5 prefill and decode shapes."""

import torch


def layout_ok(length, padding):
    return (length, tuple(padding)) in {(2052, (3,)), (2054, (3,)), (5, (0,))}


def supported(func, args, kwargs, *, prefill_rows=None):
    if func is not torch.ops.aten.conv1d.default or kwargs or len(args) != 7:
        return False
    x, w, bias, stride, padding, dilation, groups = args
    return (
        groups == 8192
        and bias is None
        and list(stride) == [1]
        and x.ndim == 3
        and (layout_ok(x.shape[-1], padding)
             or (x.shape[-1] == prefill_rows and tuple(padding) == (3,)))
        and list(dilation) == [1]
        and x.shape[:2] == (1, 8192)
        and w.shape == (8192, 1, 4)
        and x.dtype == w.dtype == torch.bfloat16
        and x.device == w.device
        and x.is_cuda
        and bool(torch.version.hip)
        and not torch.is_grad_enabled()
    )


def depthwise4(x, w, padding=3):
    # Full padded result, including the 3 trailing positions. The caller crops it.
    batch, channels, length = x.shape
    tokens = x.transpose(1, 2).float()
    coeff = w[:, 0].T.float().contiguous()
    y = torch.zeros((batch, length + 3, channels), dtype=torch.float32, device=x.device)
    for j in range(4):
        y[:, 3 - j : 3 - j + length].addcmul_(tokens, coeff[j])
    if padding == 0:
        y = y[:, 3:length]
    return y.to(x.dtype).transpose(1, 2).contiguous()


def compare(x, w, ref, padding):
    import time

    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    actual = depthwise4(x, w, padding)
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - start) / 1e6
    if actual.shape != ref.shape or actual.dtype != ref.dtype or actual.device != ref.device:
        raise ValueError('Depthwise layout mismatch')
    delta = (actual.float() - ref.float()).abs_()
    return dict(
        ms=ms,
        cells=ref.numel(),
        changed=int(torch.count_nonzero(delta).item()),
        max_abs=delta.max().item(),
        rel_l2=(delta.norm() / ref.float().norm().clamp_min(1e-20)).item(),
    )
