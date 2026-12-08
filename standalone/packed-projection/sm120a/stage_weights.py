"""Stage a SHA-256-pinned MP 3.5a ZIP into a new directory."""

import argparse
import hashlib
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from weights import Weights

FILE = re.compile(r"(?:[a-f0-9]{64}\.safetensors|[A-Za-z0-9_-]+\.(?:json|txt)|chat_template\.jinja|LICENSE)")
HASH = re.compile(r"[0-9a-f]{64}")


def stream_sha256(file):
    sha = hashlib.sha256()
    for data in iter(lambda: file.read(1024 * 1024), b''):
        sha.update(data)
    return sha.hexdigest()


def stage(archive, destination, digest, *, max_size=6 * 1024**3):
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not HASH.fullmatch(digest):
        raise ValueError("expected lowercase SHA-256")
    with Path(archive).open("rb") as raw:
        sha = stream_sha256(raw)
        if sha != digest:
            raise ValueError("model ZIP does not match trusted SHA-256")
        raw.seek(0)
        with zipfile.ZipFile(raw) as bundle:
            files, seen = {}, set()
            expanded = 0
            for info in bundle.infolist():
                name = info.filename
                path = PurePosixPath(name)
                parts = name.rstrip("/").split("/")
                if (not parts or any(not re.fullmatch(r"[A-Za-z0-9._-]+", p) or p in (".", "..")
                                     for p in parts)
                    or any(p.endswith(".") for p in parts)
                    or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG, stat.S_IFDIR)
                    or path.as_posix().casefold() in seen):
                    raise ValueError(f"invalid ZIP member: {name}")
                seen.add(path.as_posix().casefold())
                if info.is_dir():
                    continue
                if not FILE.fullmatch(path.name):
                    raise ValueError(f"unexpected model ZIP member: {name}")
                expanded += info.file_size
                if expanded > max_size or len(files) >= 4096:
                    raise ValueError("ZIP exceeds supported model limits")
                if path.name.casefold() in files:
                    raise ValueError(f"duplicate filename: {path.name}")
                files[path.name.casefold()] = (path, info)
            parent = files["spx-weights.json"][0].parent
            if any(p.parent != parent for p, _ in files.values()):
                raise ValueError("model data are not siblings")
            if shutil.disk_usage(destination.parent).free < expanded:
                raise OSError("insufficient disk space for unpacked model")
            with tempfile.TemporaryDirectory(prefix=".mp35a-stage-", dir=destination.parent) as work:
                root = Path(work) / "model"
                root.mkdir()
                for p, info in files.values():
                    with bundle.open(info) as src, (root / p.name).open("xb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                with (root / "spx-weights.json").open("rb") as manifest:
                    manifest_sha = stream_sha256(manifest)
                loader = Weights(root, manifest_sha)
                expected_shards = {e["file"] for e in loader.tensors.values()}
                if expected_shards != {p.name for p, _ in files.values() if p.suffix == ".safetensors"}:
                    raise ValueError("unexpected or missing weight shard")
                for name in loader.tensors:
                    loader.read(name, materialize=False)
                if destination.exists() or destination.is_symlink():
                    raise FileExistsError(destination)
                os.rename(root, destination)
    return manifest_sha


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--archive-sha256", required=True, help="obtain it from the trusted model release")
    args = cli.parse_args()
    try:
        value = stage(args.archive, args.destination, args.archive_sha256)
        print(f"Staged {args.destination}; manifest SHA-256: {value}")
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        cli.exit(1, f"Model staging failed: {exc}\n")


if __name__ == "__main__":
    main()
