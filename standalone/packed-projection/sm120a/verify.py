#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline verifier for the independent SM120a candidate format (not a release)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import tempfile

SCHEMA = "stellaria.spx-community-sm120a-candidate.v1"
POLICY = "stellaria.spx-community-sm120a-approved-files.v1"
TARGET = "cuda.sm120a"
MAX_RECORD = 1024 * 1024
MAX_ARTIFACT = 32 * 1024 * 1024
MAX_TOTAL = 256 * 1024 * 1024
MAX_COMPONENTS = 128
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
ENTRY = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,191}")
HEX = re.compile(r"[0-9a-f]{64}")
SOURCE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,79}\.(?:stsl|hlsli|cu|cuh|h|hpp|c|cpp|md|txt)")
ELF_LINE = re.compile(r"^64-bit ELF: type=ET_EXEC, ABI=\d+, sm=(\w+), toolkit=[\d.]+, flags=0x[\da-fA-F]+$", re.M)
ENTRY_LINE = re.compile(r"^STT_FUNC\s+STB_GLOBAL\s+STO_ENTRY\s+(\S+)\s*$", re.M)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def no_duplicates(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = val
    return obj


def load_json(data):
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=no_duplicates)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def member_type(path):
    st = path.lstat()
    # Reject all reparse points (also junctions on Windows), not just symlinks.
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"reparse point or symlink is not allowed: {path.name}")
    return st


def read_file(path, maximum):
    st = member_type(path)
    if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= maximum:
        raise ValueError(f"invalid file type or size: {path.name}")
    with path.open("rb") as f:
        data = f.read(maximum + 1)
    if len(data) != st.st_size:
        raise ValueError(f"file changed while reading: {path.name}")
    return data


def records_type(info, schema):
    if set(info) != {"schema", "target", "components"} or info["schema"] != schema or info["target"] != TARGET:
        raise ValueError(f"invalid schema or target: expected {schema} / {TARGET}")
    records = info["components"]
    if not isinstance(records, dict) or not 0 < len(records) <= MAX_COMPONENTS:
        raise ValueError("approval and candidate must name at least one component")
    seen = set()
    for component, record in records.items():
        if not NAME.fullmatch(component) or not isinstance(record, dict) or set(record) != {"entry", "sha256"}:
            raise ValueError(f"invalid component record: {component}")
        entry, members = record["entry"], record["sha256"]
        if not isinstance(entry, str) or not ENTRY.fullmatch(entry) or entry in seen:
            raise ValueError(f"invalid or duplicate entry: {entry!r}")
        seen.add(entry)
        if not isinstance(members, dict) or not 3 <= len(members) <= 40:
            raise ValueError(f"invalid inventory: {component}")
        required = {"operator.cubin", "abi.json"}
        sources = set(members) - required
        if (not required <= set(members) or not any(x.startswith("source/") and x.endswith((".stsl", ".cu", ".cpp", ".c")) for x in sources)
                or any(not x.startswith("source/") or not SOURCE.fullmatch(x[7:]) for x in sources)
                or len({x.lower() for x in members}) != len(members)):
            raise ValueError(f"invalid files or missing corresponding source: {component}")
        if any(not isinstance(d, str) or not HEX.fullmatch(d) for d in members.values()):
            raise ValueError(f"invalid file digest: {component}")
    return records


def tree(root, expected, directories):
    for d in directories:
        target = root / d
        if not stat.S_ISDIR(member_type(target).st_mode):
            raise ValueError(f"expected directory: {d}")
        if len(list(target.iterdir())) != sum(Path(f).parent.as_posix() == d for f in expected):
            raise ValueError(f"unexpected or missing members under {d}")
    for f in expected:
        if f not in directories and not stat.S_ISREG(member_type(root / f).st_mode):
            raise ValueError(f"expected regular file: {f}")


def elf_probe(binary, path_to_cuobjdump):
    # Check raw ELF identification before sending bytes to the offline vendor tool.
    # e_flags alone cannot distinguish SM120 from SM120a for CUDA 13.1.
    if (len(binary) < 64 or binary[:8] != b"\x7fELF\x02\x01\x01\x41"
            or struct.unpack_from("<HHI", binary, 16) != (2, 190, 1)):
        raise ValueError("not a 64-bit little-endian executable CUDA ELF")
    with tempfile.TemporaryDirectory(prefix="spx-cubin-inspect-") as d:
        sample = Path(d) / "operator.cubin"
        sample.write_bytes(binary)
        def run(flag):
            return subprocess.run([str(path_to_cuobjdump), flag, str(sample)], check=True,
                                  capture_output=True, text=True, encoding="utf-8",
                                  errors="strict", timeout=15).stdout
        image = ELF_LINE.findall(run("--dump-elf"))
        if image != ["120a"]:
            raise ValueError(f"offline ELF inspection did not identify exactly one SM120a image: {image}")
        entries = ENTRY_LINE.findall(run("--dump-elf-symbols"))
        return entries


def verify(root, approval_path, approval_pin, cuobjdump):
    if not HEX.fullmatch(approval_pin):
        raise ValueError("approval SHA-256 must be 64 lowercase hex characters from an independent trusted source")
    approval = read_file(approval_path, MAX_RECORD)
    if sha(approval) != approval_pin:
        raise ValueError("approval SHA-256 does not match trusted pin")
    authorized = records_type(load_json(approval), POLICY)
    if not stat.S_ISDIR(member_type(root).st_mode):
        raise ValueError("candidate root must be an ordinary directory")
    actual = records_type(load_json(read_file(root / "manifest.json", MAX_RECORD)), SCHEMA)
    if actual != authorized:
        raise ValueError("candidate differs from independently approved inventory")
    files = {"manifest.json"}
    directories = {"."}
    for component, record in actual.items():
        files.update({component, f"{component}/source"})
        files.update(f"{component}/{f}" for f in record["sha256"])
        directories.update({component, f"{component}/source"})
    tree(root, files, directories)
    if not cuobjdump:
        raise ValueError("CUDA Toolkit cuobjdump is required; the manifest alone is not evidence")
    checked = []
    total = 0
    for component, record in sorted(actual.items()):
        binary = None
        for name, approved_sha in record["sha256"].items():
            data = read_file(root / component / name, MAX_ARTIFACT if name.endswith(".cubin") else MAX_RECORD)
            if sha(data) != approved_sha:
                raise ValueError(f"file digest mismatch: {component}/{name}")
            total += len(data)
            if total > MAX_TOTAL:
                raise ValueError("pack exceeds size limit")
            if name == "operator.cubin":
                binary = data
            elif name == "abi.json":
                abi = load_json(data)
                group = abi.get("threadGroupSize")
                if (abi.get("name") != record["entry"] or not isinstance(group, list) or len(group) != 3
                        or any(type(d) is not int or d < 1 or d > 1024 for d in group)
                        or group[0] * group[1] * group[2] > 1024):
                    raise ValueError(f"ABI and entry mismatch: {component}")
        entries = elf_probe(binary, cuobjdump)
        if entries != [record["entry"]]:
            raise ValueError(f"unexpected CUDA launch entries in {component}: {entries}")
        checked.append({"component": component, "entry": entries[0], "target": TARGET})
    return {"target": TARGET, "evidence": "file_hashes+cuda_elf_metadata", "components": checked,
            "module_loaded": False, "gpu_executed": False, "model_parity_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--approval-sha256", required=True)
    parser.add_argument("--cuobjdump", help="local CUDA Toolkit cuobjdump executable (default: PATH)")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.candidate, args.approval, args.approval_sha256,
                                args.cuobjdump or shutil.which("cuobjdump")), indent=2))
    except (OSError, ValueError, RecursionError, subprocess.SubprocessError) as e:
        parser.exit(1, f"verification failed: {e}\n")


if __name__ == "__main__":
    main()
