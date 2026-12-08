#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CUDA Driver-only smoke for the experimental SM120a W3 GEMV."""
import ctypes as C
from pathlib import Path
import sys

P, I, U, X = C.c_void_p, C.c_int, C.c_uint, C.c_uint64
Z = C.c_size_t
api = C.WinDLL("nvcuda.dll") if sys.platform == "win32" else C.CDLL("libcuda.so.1")


def call(symbol, types, *args):
    fn = getattr(api, symbol)
    fn.argtypes, fn.restype = types, I
    error = fn(*args)
    if error:
        raise RuntimeError(f"{symbol}: CUDA error {error}")


def smoke(binary):
    call("cuInit", [U], 0)
    dev = I()
    call("cuDeviceGet", [C.POINTER(I), I], C.byref(dev), 0)
    ctx, module, fn, stream = P(), P(), P(), P()
    major, minor = I(), I()
    for value, attribute in ((major, 75), (minor, 76)):
        call("cuDeviceGetAttribute", [C.POINTER(I), I, I], C.byref(value), attribute, dev)
    if (major.value, minor.value) != (12, 0):
        raise RuntimeError("This smoke is intended for a compute-capability 12.0 device")
    call("cuDevicePrimaryCtxRetain", [C.POINTER(P), I], C.byref(ctx), dev)
    call("cuCtxPushCurrent_v2", [P], ctx)
    allocations = []
    try:
        call("cuStreamCreate", [C.POINTER(P), U], C.byref(stream), 1)
        blob = C.create_string_buffer(binary.read_bytes())
        call("cuModuleLoadData", [C.POINTER(P), P], C.byref(module), blob)
        call("cuModuleGetFunction", [C.POINTER(P), P, C.c_char_p],
             C.byref(fn), module, b"spx_w3_gemv_bf16")
        for rows, cols in ((8, 128), (16, 256)):
            # Each lane is 16 copies of the same 3-bit signed W3 index. Paired
            # lanes share three 32-bit words. Each row uses one index.
            sequence = []
            for row8 in range(rows // 8):
                for _ in range(cols // 64):
                    for r in range(8):
                        code = (r + row8) % 8
                        word96 = sum(code << (j * 3) for j in range(32))
                        triplet = [(word96 >> (32 * j)) & 0xffffffff for j in range(3)]
                        sequence.extend(triplet * 2)
            packed = (U * len(sequence))(*sequence)
            scales = (U * (rows * cols // 128))(*([0x7f7f7f7f] * (rows * cols // 128)))
            half = C.c_uint16
            inputs = (half * cols)(*([0x3f80] * cols))
            out = (half * rows)()
            addresses = []
            for host in (packed, scales, inputs, out):
                ptr = X()
                call("cuMemAlloc_v2", [C.POINTER(X), Z], C.byref(ptr), C.sizeof(host))
                allocations.append(ptr)
                addresses.append(ptr)
                if host is not out:
                    call("cuMemcpyHtoD_v2", [X, P, Z], ptr, C.cast(host, P), C.sizeof(host))
            values = [*addresses, I(rows), I(cols)]
            argv = (P * len(values))(*(C.addressof(v) for v in values))
            call("cuLaunchKernel", [P, *([U] * 7), P, C.POINTER(P), P],
                 fn, (rows+3)//4, 1, 1, 128, 1, 1, 0, stream, argv, None)
            call("cuStreamSynchronize", [P], stream)
            call("cuMemcpyDtoH_v2", [P, X, Z], out, addresses[-1], C.sizeof(out))
            import struct
            lut = [0., 1., 2., 4., 0., -1., -2., -4.]
            expected = [struct.unpack("<I", struct.pack("<f", lut[(i%8+i//8)%8]*cols))[0] >> 16
                        for i in range(rows)]
            if list(out) != expected:
                raise ValueError(f"incorrect packed projection for {rows}x{cols}: {list(out)}")
            print(f"PASS: {rows} exact BF16 outputs at N={rows}, K={cols}")
    finally:
        for address in allocations:
            call("cuMemFree_v2", [X], address)
        if module:
            call("cuModuleUnload", [P], module)
        if stream:
            call("cuStreamDestroy_v2", [P], stream)
        popped = P()
        call("cuCtxPopCurrent_v2", [C.POINTER(P)], C.byref(popped))
        call("cuDevicePrimaryCtxRelease_v2", [I], dev)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python smoke.py operator.cubin")
    smoke(Path(sys.argv[1]))
