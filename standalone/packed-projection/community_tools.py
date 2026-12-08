# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only environment checks and host-side integration for the community pack."""
import csv
import math
import platform
import shutil
import struct
import subprocess

UINT32_MAX = 2**32 - 1


def device_info(query):
    devices = []
    for fields in csv.reader(query.splitlines(), skipinitialspace=True):
        if len(fields) != 4:
            raise ValueError("unexpected nvidia-smi output")
        idx, name, capability, driver = (s.strip() for s in fields)
        if not idx.isdecimal():
            raise ValueError("unexpected NVIDIA device index")
        target = {"8.9": "cuda.sm89", "12.0": "cuda.sm120-family"}.get(capability)
        devices.append({"index": int(idx), "name": name, "compute_capability": capability,
                        "driver": driver, "reported_target": target})
    return devices


def doctor(architectures):
    names = ("cmake", "nvcc", "ptxas", "stslc", "nvidia-smi")
    tools = {name: shutil.which(name) for name in names}
    report = {"python": platform.python_version(), "host": platform.system(),
              "pointer_bits": struct.calcsize("P") * 8,
              "included_architectures": architectures, "tools_on_path": tools,
              "devices": [], "probe": "not_queried",
              "executes_kernels": False, "confirms_gpu_compatibility": False}
    if not tools["nvidia-smi"]:
        report["probe"] = "nvidia-smi not found on PATH"
        return report
    try:
        probe = subprocess.run(
            [tools["nvidia-smi"], "--query-gpu=index,name,compute_cap,driver_version",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=8, check=True,
        )
        report["devices"] = device_info(probe.stdout)
        for device in report["devices"]:
            # nvidia-smi's 12.0 does not prove acceptance of an sm_120a module.
            # Keep this distinct from a driver-module load or numerical smoke.
            device["pack_coverage"] = (
                "matching_architecture_only" if device["reported_target"] in architectures
                else "family_only_exact_target_unverified" if device["reported_target"] == "cuda.sm120-family"
                and any(a in architectures for a in ("cuda.sm120", "cuda.sm120a"))
                else "not_included"
            )
        report["probe"] = "metadata_only"
    except (OSError, ValueError, subprocess.SubprocessError):
        report["probe"] = "NVIDIA metadata query unavailable"
    return report


def layout(format_, rows, columns, width):
    """Same admitted canonical shape/launch domain as the C preview wrapper."""
    block = {"w3": 32, "mxfp4": 32, "nvfp4": 16}[format_]
    unit, tile = (32, 32) if format_ == "w3" else (16, 16)
    if not (0 < rows <= UINT32_MAX - 63 and 0 < columns <= UINT32_MAX - 31
            and 0 < width <= UINT32_MAX - 127 and width % unit == 0):
        raise ValueError("shape is outside the standalone wrapper's canonical domain")
    ceildiv = lambda x, b: (x + b - 1) // b
    groups = ceildiv(width, 32)
    grid = ceildiv(rows, 64) * ceildiv(columns, tile)
    counts = {
        "activation": rows * groups * 9,
        "weight": columns * (groups * 3 if format_ == "w3" else ceildiv(width, 8)),
        "scale": columns * ceildiv(width, block * 4),
        "output": rows * columns,
    }
    if max(counts.values()) > UINT32_MAX or ceildiv(rows, 64) * 64 * groups * 9 > UINT32_MAX or grid > 2**31 - 1:
        raise ValueError("shape exceeds standalone kernel index range")
    return {"format": format_, "rows": rows, "columns": columns, "width": width,
            "word_byte_order": "little", "word_bytes": 4, "scale_block": block,
            "grid": [grid, 1, 1], "threads": [128, 1, 1],
            "words": counts, "bytes": {name: n*4 for name, n in counts.items()}}


def pack_i8(rows, width):
    """Pack synthetic fixture input, not a production quantization policy.

    One FP32 scale and eight words of four signed INT8 values per 32 inputs.
    Uses symmetric representable [-127,127] and Python round-to-nearest-even.
    """
    if not isinstance(rows, list) or not rows or width <= 0:
        raise ValueError("expected a nonempty JSON matrix")
    if len(rows) * ((width + 31) // 32) * 36 > 16 * 1024 * 1024:
        raise ValueError("fixture would exceed 16 MiB")
    result = bytearray()
    for row in rows:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("each fixture row must have exactly the requested width")
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in row):
            raise ValueError("fixture values must be finite numbers")
        for off in range(0, width, 32):
            v = row[off:off+32]
            peak = max(map(abs, v))
            scale = struct.unpack("<f", struct.pack("<f", peak / 127 if peak else 1.0))[0]
            if scale == 0 or not math.isfinite(scale):
                raise ValueError("fixture scale is outside the finite FP32 range")
            q = [max(-127, min(127, round(x / scale))) for x in v]
            result.extend(struct.pack("<f32b", scale, *q, *([0] * (32 - len(v)))))
    return result
