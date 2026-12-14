"""Fetch missing parts or verify a local set, then restore the original MP3.5b2 SPX."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

BASE = "https://github.com/jiyounohanteisen/Lumine2-SPX-Edition/releases/download/mp35b2-dev5-rocm-gfx1101-v2/"
MODEL = "Lumine2-SPX-MP3.5b2.spx"
SHA = "c18c2237671dc759b1c2be836e9eb6895ef80eecef423721c53bbfb3623ad138"
SIZE = 4225697018


def copy_part(source, target, entry, total=None):
    digest = sha256()
    count = 0
    while data := source.read(4 << 20):
        count += len(data)
        if count > entry["size"]:
            raise ValueError("Oversized " + entry["name"])
        digest.update(data)
        if total is not None:
            total.update(data)
        target.write(data)
    if count != entry["size"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError("Corrupt part " + entry["name"])


def create(path, writer):
    # Publish only verified files. Refuse an existing destination, even if another
    # restore process created it between our initial check and final rename.
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as output:
            writer(output)
        path.hardlink_to(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def restore(parts, output, offline):
    manifest = json.loads(Path(__file__).with_name("model.json").read_bytes())
    if (manifest["file"], manifest["size"], manifest["sha256"]) != (MODEL, SIZE, SHA):
        raise ValueError("Unexpected model manifest")
    def combine(stream):
        digest = sha256()
        for i, part in enumerate(manifest["parts"], 1):
            name = f"{MODEL}.{i:03}"
            if part["name"] != name or part["size"] != min(256 << 20, SIZE - stream.tell()):
                raise ValueError("Invalid part sequence")
            path = parts / name
            print(f"{i}/{len(manifest['parts'])} {name}", flush=True)
            if not path.exists() and not offline:
                with urlopen(BASE + name, timeout=180) as remote:
                    create(path, lambda f: copy_part(remote, f, part))
            with path.open("rb") as data:
                copy_part(data, stream, part, digest)
        if stream.tell() != SIZE or digest.hexdigest() != SHA:
            raise ValueError("Incorrect combined SPX digest")
    create(output, combine)
    print("Verified", SHA, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", type=Path, default=Path("parts"))
    p.add_argument("--output", type=Path, default=Path("models/mp35b2") / MODEL)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    restore(args.parts, args.output, args.offline)
