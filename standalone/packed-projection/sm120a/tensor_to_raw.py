# SPDX-License-Identifier: AGPL-3.0-only
"""Export one verified MP 3.5a tensor for migration to another backend."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
from weights import Weights


def export_tensor(model, manifest_sha256, name, output):
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,256}", name):
        raise ValueError("invalid tensor name")
    weight_store = Weights(model, manifest_sha256)
    meta, parts = weight_store.read(name)
    record = dict(schema="stellaria.spx-mp35a-packed-tensor-transfer.v1",
                  tensor=name, source_manifest_sha256=manifest_sha256,
                  source_shard_sha256=weight_store.tensors[name]["sha256"], byte_order="little",
                  encoding=meta["encoding"], shape=meta["shape"], parts={})
    for k in ("group_size", "physical_layout", "tensor_scale"):
        if k in meta:
            record[k] = meta[k]
    for k, data in sorted(parts.items()):
        record["parts"][k] = dict(file=k+".bin", dtype=meta["parts"][k]["dtype"],
                                  shape=meta["parts"][k]["shape"],
                                  bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    with output.open("xb") as target, zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
        for k, data in sorted(parts.items()):
            archive.writestr(k+".bin", data)
        archive.writestr("tensor.json", json.dumps(record, sort_keys=True, indent=2) + "\n")
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--tensor", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    try:
        print(json.dumps(export_tensor(a.model, a.manifest_sha256, a.tensor, a.output), indent=2))
    except (ValueError, OSError, KeyError) as exc:
        p.exit(1, f"{exc}\n")
