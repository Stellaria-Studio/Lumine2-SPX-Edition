#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify or build the standalone, source-inclusive SM89 projection pack."""
import argparse
import hashlib
import json
import re
import struct
from pathlib import Path
import zipfile

from community_tools import doctor, layout, pack_i8
from projection_fixture import generate, verify as verify_fixture

ROOT = Path(__file__).resolve().parent
MANIFEST = "community-pack.json"
SCHEMA = "stellaria.spx-mp35a-community-projection.v1"
COMPONENTS = {
    "w3-indexed": "core_mxfp4_w3_linear_mmq_i8_indexed",
    "scaled-fp4-tile16": "core_scaled_fp4_linear_mmq_i8_tile16",
}
COMPONENT_FILES = {
    "operator.stsl", "operator.ptx", "abi.json", "CMakeLists.txt", "packed_projection_smoke.c",
}
COMMUNITY_FILES = {
    "LICENSE", "README.md", "community_pack.py", "community_tools.py", "projection_fixture.py", "test_community_tools.py", "community/README.md", "community/CMakeLists.txt",
    "community/spx_mp35a_projection.c", "community/spx_mp35a_projection.h",
    "community/tests/cuda.h", "community/tests/test_launch.c",
}
FILES = COMMUNITY_FILES | {
    f"{name}/{file}" for name in COMPONENTS for file in COMPONENT_FILES | {"component.json"}
}


def read(root, name):
    path = root
    for part in name.split("/"):
        path = path / part
        if path.is_symlink():
            raise ValueError(f"symlink is not a package member: {name}")
    if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError(f"invalid package member: {name}")
    return path.read_bytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_members(root=None, archive=None):
    if archive is None:
        contents = {p: read(root, p) for p in sorted(FILES)}
        manifest_bytes = read(root, MANIFEST)
    else:
        contents = dict(archive)
        manifest_bytes = contents.pop(MANIFEST)
    manifest = json.loads(manifest_bytes)
    if (manifest.get("schema") != SCHEMA or manifest.get("architectures") != ["cuda.sm89"]
            or manifest.get("requires_basicx_runtime") is not False
            or manifest.get("sha256") != {p: digest(data) for p, data in contents.items()}):
        raise ValueError("community manifest identity or file hashes do not match")
    for name, entry in COMPONENTS.items():
        meta = json.loads(contents[f"{name}/component.json"])
        abi = json.loads(contents[f"{name}/abi.json"])
        if (meta.get("entry") != entry or abi.get("name") != entry
                or abi.get("threadGroupSize") != [128, 1, 1]
                or meta.get("target") != "ptx" or meta.get("hardware_pack") != "cuda.sm89"
                or meta.get("requires_basicx_runtime") is not False
                or meta.get("source_license") != "AGPL-3.0-or-later"
                or meta.get("sha256") != {
                    member: digest(contents[f"{name}/{member}"]) for member in COMPONENT_FILES
                }
                or b".target sm_89" not in contents[f"{name}/operator.ptx"]
                or f".entry {entry}(".encode() not in contents[f"{name}/operator.ptx"]):
            raise ValueError(f"sealed SM89 component identity mismatch: {name}")
    return {**contents, MANIFEST: manifest_bytes}


def read_archive(path, pin=None):
    """Verify a ZIP without extracting it or following archived paths."""
    with path.open("rb") as source:
        if pin is not None:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", pin):
                raise ValueError("expected SHA-256 must be 64 hexadecimal characters")
            sha = hashlib.sha256()
            for chunk in iter(lambda: source.read(1048576), b""):
                sha.update(chunk)
            if sha.hexdigest() != pin.lower():
                raise ValueError("archive SHA-256 differs from trusted pin")
        return _read_open_archive(source)


def _read_open_archive(source):
    with zipfile.ZipFile(source, "r") as archive:
        expected = FILES | {MANIFEST}
        entries = archive.infolist()
        if len(entries) != len(expected) or {item.filename for item in entries} != expected:
            raise ValueError("archive members must match the allowlist without duplicates")
        for item in entries:
            mode = (item.external_attr >> 16) & 0o170000
            if (item.is_dir() or mode not in (0, 0o100000) or item.flag_bits & 1
                    or item.compress_type != zipfile.ZIP_STORED or item.file_size > 16 * 1024 * 1024):
                raise ValueError(f"invalid archive member: {item.filename}")
        return {item.filename: archive.read(item) for item in entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    verify = sub.add_parser("verify", help="verify exact hashes and sealed component identities")
    verify.add_argument("--archive", type=Path, help="check the distributed ZIP without extraction")
    inspect = sub.add_parser("inspect", help="list verified entries and coverage as JSON")
    inspect.add_argument("--archive", type=Path)
    for command in (verify, inspect):
        command.add_argument("--expect-sha256", help="outer archive SHA-256, from a trusted release")
    sub.add_parser("doctor", help="report tool availability and NVIDIA metadata without executing kernels")
    rebuild = sub.add_parser("check-rebuild", help="compare a rebuilt PTX to the sealed file")
    rebuild.add_argument("component", choices=COMPONENTS)
    rebuild.add_argument("ptx", type=Path)
    sizes = sub.add_parser("layout", help="print sizes for the canonical wrapper ABI")
    sizes.add_argument("format", choices=("w3", "mxfp4", "nvfp4"))
    for name in ("rows", "columns", "width"):
        sizes.add_argument(name, type=int)
    fixture = sub.add_parser("pack-fixture", help="pack a JSON matrix into a synthetic INT8 activation fixture")
    fixture.add_argument("input", type=Path)
    fixture.add_argument("output", type=Path)
    fixture.add_argument("width", type=int)
    portable = sub.add_parser("projection-fixture", help="generate or verify the complete portable projection smoke")
    portable.add_argument("action", choices=("generate", "verify"))
    portable.add_argument("format", choices=("w3", "fp4"))
    portable.add_argument("directory", type=Path)
    portable.add_argument("--candidate-output", type=Path, help="check an external little-endian FP32 result")
    pack = sub.add_parser("build", help="write a deterministic allowlisted ZIP")
    pack.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.cmd == "projection-fixture":
            if args.action == "generate":
                if args.candidate_output is not None:
                    raise ValueError("--candidate-output applies only to verification")
                report = generate(args.format, args.directory)
            else:
                report = verify_fixture(args.format, args.directory, args.candidate_output)
            print(json.dumps(report, indent=2))
            return
        if args.cmd == "layout":
            print(json.dumps(layout(args.format, args.rows, args.columns, args.width), indent=2))
            return
        if args.cmd == "pack-fixture":
            if args.input.stat().st_size > 16 * 1024 * 1024:
                raise ValueError("fixture input exceeds 16 MiB")
            data = pack_i8(json.loads(args.input.read_bytes()), args.width)
            with args.output.open("xb") as out:
                out.write(data)
            print(f"{len(data)} fixture bytes, SHA-256 {digest(data)}")
            return
        archive, pin = getattr(args, "archive", None), getattr(args, "expect_sha256", None)
        if pin is not None and archive is None:
            raise ValueError("--expect-sha256 requires --archive")
        files = checked_members(ROOT, read_archive(archive, pin) if archive else None)
        manifest = json.loads(files[MANIFEST])
        if args.cmd == "inspect":
            print(json.dumps({
                "schema": manifest["schema"], "architectures": manifest["architectures"],
                "status": manifest["status"], "requires_basicx_runtime": manifest["requires_basicx_runtime"],
                "end_to_end_inference": False,
                "components": [
                    {"name": name, "entry": entry, "metadata": json.loads(files[f"{name}/component.json"])}
                    for name, entry in COMPONENTS.items()
                ],
            }, indent=2))
            return
        if args.cmd == "doctor":
            print(json.dumps(doctor(manifest["architectures"]), indent=2))
            return
        if args.cmd == "check-rebuild":
            candidate = args.ptx
            if not candidate.is_file() or candidate.stat().st_size > 16 * 1024 * 1024:
                raise ValueError("invalid rebuilt PTX")
            actual = digest(candidate.read_bytes())
            sealed = digest(files[f"{args.component}/operator.ptx"])
            if actual != sealed:
                raise ValueError(f"rebuilt PTX differs: got {actual}, expected {sealed}")
            print(f"Byte-identical rebuilt PTX: {args.component} {sealed}")
            return
        if args.cmd == "verify":
            print(f"Verified {len(files)} files; two sealed SM89 projections.")
            return
        # Exclusive creation prevents overwriting a previously published archive.
        with zipfile.ZipFile(args.output, "x") as archive:
            for file, data in sorted(files.items()):
                info = zipfile.ZipInfo(file, (1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data)
        print(f"{digest(args.output.read_bytes())}  {args.output}")
    except (OSError, ValueError, TypeError, KeyError, OverflowError, struct.error, zipfile.BadZipFile) as e:
        parser.exit(1, f"{e}\n")


if __name__ == "__main__":
    main()
