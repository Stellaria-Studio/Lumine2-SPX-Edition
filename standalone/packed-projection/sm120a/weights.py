"""Read the public MP 3.5a safetensors weight distribution without BasicX."""

import argparse
import hashlib
import json
import math
import re
import struct
from pathlib import Path

SCHEMA = "basicx.lumine2.spx-weight-candidate.v1"
HASH = re.compile(r"[0-9a-f]{64}")
RULES = {
    "BF16": None,
    "INT3": (64, "FP16"),
    "NF3_32": (32, "FP16"),
    "NF3_64": (64, "FP16"),
    "MXFP4": (32, "UE8M0"),
    "MXFP4_W3": (32, "UE8M0"),
    "NVFP4": (16, "UE4M3"),
}


def unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def dimensions(shape):
    if not isinstance(shape, list) or not 1 <= len(shape) <= 8 or any(
        type(x) is not int or not 0 < x <= 2**31 for x in shape
    ):
        raise ValueError("invalid dimensions")
    return math.prod(shape)


class Weights:
    def __init__(self, directory, manifest_sha256):
        self.root = Path(directory).resolve(strict=True)
        path = self._regular("spx-weights.json")
        with path.open("rb") as file:
            raw = file.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != manifest_sha256.lower():
            raise ValueError("weight manifest does not match the trusted SHA-256")
        manifest = json.loads(raw, object_pairs_hook=unique)
        if (manifest["schema"], manifest["state"]) != (SCHEMA, "PackedWeightCandidate"):
            raise ValueError("unsupported weight manifest")
        self.tensors = manifest["tensors"]
        if not isinstance(self.tensors, dict) or not self.tensors:
            raise ValueError("empty tensor inventory")
        total = 0
        for name, entry in self.tensors.items():
            kind = entry["encoding"]
            dimensions(entry["shape"])
            size, digest, filename = entry["payload_bytes"], entry["sha256"], entry["file"]
            if (kind not in RULES or not HASH.fullmatch(digest)
                or not re.fullmatch(r"[0-9a-f]{64}\.safetensors", filename)
                or type(size) is not int or not 0 < size <= 2**31):
                raise ValueError(f"invalid manifest entry: {name}")
            if RULES[kind] is not None:
                scale = entry["tensor_scale"]
                if ((entry["group_size"], entry["scale_encoding"]) != RULES[kind]
                    or not math.isfinite(scale) or scale <= 0 or len(entry["shape"]) != 2
                    or (kind != "MXFP4" and entry["shape"][1] % entry["group_size"])
                    or (kind == "MXFP4_W3" and entry.get("physical_layout") != "mxfp4-lanes-v1")):
                    raise ValueError(f"unsupported quantization layout: {name}")
            total += size
        if total != manifest["packed_payload_bytes"]:
            raise ValueError("packed payload size does not match manifest")

    def _regular(self, name):
        path = self.root / name
        if path.resolve(strict=True).parent != self.root or path.is_symlink() or not path.is_file():
            raise ValueError(f"weight file is not a regular sibling: {name}")
        return path

    def read(self, name, *, materialize=True):
        entry = self.tensors[name]
        path = self._regular(entry["file"])
        with path.open("rb") as file:
            prefix = file.read(8)
            head_size, = struct.unpack("<Q", prefix)
            if not 2 <= head_size <= 64 * 1024:
                raise ValueError(f"invalid safetensors header size: {name}")
            encoded = file.read(head_size)
            if len(encoded) != head_size:
                raise ValueError(f"truncated header: {name}")
            header = json.loads(encoded, object_pairs_hook=unique)
            header.pop("__metadata__", None)
            dense = entry["encoding"] == "BF16"
            expected = {"weight": "BF16"} if dense else {"words": "I32", "scales": "I32"}
            if set(header) != set(expected):
                raise ValueError(f"unexpected tensor parts: {name}")
            ranges = {}
            cursor = 0
            for part, spec in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
                begin, end = spec["data_offsets"]
                dtype, shape = spec["dtype"], spec["shape"]
                if (type(begin) is not int or type(end) is not int or begin != cursor
                    or dtype != expected[part] or end - begin != dimensions(shape) * (2 if dense else 4)
                    or (dense and shape != entry["shape"])):
                    raise ValueError(f"invalid tensor part: {name}/{part}")
                ranges[part] = (begin, end)
                cursor = end
            if cursor != entry["payload_bytes"]:
                raise ValueError(f"invalid payload size: {name}")
            digest = hashlib.sha256(prefix + encoded)
            payload = bytearray() if materialize else None
            remaining = cursor
            while remaining:
                block = file.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError(f"truncated weight file: {name}")
                remaining -= len(block)
                digest.update(block)
                if payload is not None:
                    payload.extend(block)
            if file.read(1) or digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"unexpected data or SHA-256 mismatch: {name}")
        result = {"name": name, "encoding": entry["encoding"], "shape": entry["shape"], "parts": header}
        result.update({key: entry[key] for key in ("group_size", "scale_encoding", "tensor_scale",
                                                   "physical_layout") if key in entry})
        if payload is not None:
            view = memoryview(payload).toreadonly()
            return result, {part: view[a:b] for part, (a, b) in ranges.items()}
        return result, {}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="unpacked official MP 3.5a model directory")
    cli.add_argument("--manifest-sha256", required=True, help="trusted published hash, not a local self-pin")
    scope = cli.add_mutually_exclusive_group(required=True)
    scope.add_argument("--verify-all", action="store_true")
    scope.add_argument("--tensor", help="verify and display metadata for one named tensor")
    args = cli.parse_args()
    try:
        weights = Weights(args.directory, args.manifest_sha256)
        if args.verify_all:
            for name in weights.tensors:
                weights.read(name, materialize=False)
            result = {"verified_tensors": len(weights.tensors)}
        else:
            result, _ = weights.read(args.tensor, materialize=False)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        cli.exit(1, f"Weight verification failed: {exc}\n")


if __name__ == "__main__":
    main()
