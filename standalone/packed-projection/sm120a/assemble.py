#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a deterministic operator export from an independently approved inventory."""
import argparse
import json
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import zipfile

from verify import (HEX, MAX_ARTIFACT, MAX_RECORD, POLICY, SCHEMA, TARGET,
                    load_json, member_type, read_file, records_type, sha, verify)


def assemble(inputs, output, approval, trusted_pin, cuobjdump=None):
    exact_approval = read_file(approval, MAX_RECORD)
    if not HEX.fullmatch(trusted_pin) or sha(exact_approval) != trusted_pin:
        raise ValueError("independent approval digest mismatch")
    components = records_type(load_json(exact_approval), POLICY)
    parsed = {"schema": SCHEMA, "target": TARGET, "components": components}
    with tempfile.TemporaryDirectory(prefix="spx-community-assemble-") as tmp:
        root = Path(tmp)
        for component, inventory in components.items():
            for directory in (inputs, inputs / component, inputs / component / "source"):
                if not stat.S_ISDIR(member_type(directory).st_mode):
                    raise ValueError(f"expected ordinary input directory: {directory.name}")
            for rel, expected in inventory["sha256"].items():
                data = read_file(inputs / component / rel, MAX_ARTIFACT if rel.endswith(".cubin") else MAX_RECORD)
                if sha(data) != expected:
                    raise ValueError(f"file digest mismatch: {component}/{rel}")
                staged = root / component / rel
                staged.parent.mkdir(exist_ok=True, parents=True)
                staged.write_bytes(data)
        (root / "manifest.json").write_text(json.dumps(parsed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        report = verify(root, approval, trusted_pin, cuobjdump or shutil.which("cuobjdump"))
        # Verification is complete before the output file is created. Do not
        # overwrite anything, or reinterpret built bytes as approved.
        with output.open("xb") as dst:
            try:
                with zipfile.ZipFile(dst, "w") as z:
                    for path in sorted(root.rglob("*")):
                        if not path.is_file():
                            continue
                        info = zipfile.ZipInfo(path.relative_to(root).as_posix(), (1980, 1, 1, 0, 0, 0))
                        info.create_system, info.external_attr = 3, 0o100644 << 16
                        z.writestr(info, path.read_bytes())
            except BaseException:
                dst.close()
                output.unlink()
                raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--approval-sha256", required=True)
    parser.add_argument("--cuobjdump")
    a = parser.parse_args()
    try:
        print(json.dumps(assemble(a.inputs, a.output, a.approval, a.approval_sha256, a.cuobjdump), indent=2))
    except (OSError, ValueError, RecursionError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"operator export failed: {exc}\n")


if __name__ == "__main__":
    main()
