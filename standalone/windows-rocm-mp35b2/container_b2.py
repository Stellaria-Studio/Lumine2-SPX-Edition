"""Read the pinned MP3.5b2 STSPX001 container without extracting weights."""

from hashlib import sha256
import json
from math import prod
from pathlib import Path
import struct


SIZE = 4_225_697_018
SHA = "c18c2237671dc759b1c2be836e9eb6895ef80eecef423721c53bbfb3623ad138"
HEADER = struct.Struct("<8sII16xQQQ32s")
ENTRY = struct.Struct("<QQIIII32s")
MANIFEST = "provenance/source-weight-manifest.json"


def _directory(stream):
    stream.seek(0)
    magic, version, base, offset, size, count, digest = HEADER.unpack(stream.read(HEADER.size))
    if (magic, version, base, count) != (b"STSPX001", 1, 4096, 783) or offset + size != SIZE:
        raise ValueError("Unsupported MP3.5b2 header")
    stream.seek(offset)
    index = stream.read(size)
    if sha256(index).digest() != digest:
        raise ValueError("Invalid SPX section index SHA-256")

    sections = {}
    cursor, previous = 0, base
    for _ in range(count):
        start, length, kind, align, flags, nchars, checksum = ENTRY.unpack_from(index, cursor)
        cursor += ENTRY.size
        name = index[cursor:cursor + nchars].decode("utf-8")
        cursor += nchars
        if (not name or name in sections or not length or start < previous or start + length > offset
                or align not in (1, 4096) or start % align):
            raise ValueError(f"Invalid SPX section: {name}")
        sections[name] = (start, length, checksum)
        previous = start + length
    if cursor != len(index):
        raise ValueError("Invalid SPX section directory length")
    return sections


def _check_fields(name, source, fields):
    dense = source["encoding"] == "BF16"
    if set(fields) != ({"weight"} if dense else {"words", "scales"}):
        raise ValueError(f"Unexpected fields for {name}")
    cursor = 0
    for part, spec in sorted(fields.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        begin, end = spec["data_offsets"]
        if (begin != cursor or end <= begin or spec["dtype"] != ("BF16" if dense else "I32")
                or end - begin != prod(spec["shape"]) * (2 if dense else 4)
                or (dense and spec["shape"] != source["shape"])):
            raise ValueError(f"Bad field layout: {name}/{part}")
        cursor = end
    if cursor != source["payload_bytes"]:
        raise ValueError(f"Invalid payload length: {name}")


class B2:
    """Verify the whole container once, then verify each requested payload on read."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve(strict=True)
        if self.path.stat().st_size != SIZE:
            raise ValueError(f"Expected a {SIZE}-byte MP3.5b2 file")
        digest = sha256()
        with self.path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 << 20), b""):
                digest.update(block)
            self.sha256 = digest.hexdigest()
            if self.sha256 != SHA:
                raise ValueError("MP3.5b2 container SHA-256 mismatch")
            self._sections = _directory(stream)
        directory = json.loads(self.asset("tensors/index.json"))
        source = json.loads(self.asset(MANIFEST))
        self.manifest_sha256 = self._sections[MANIFEST][2].hex()
        if (directory["schema"] != "basicx.spx.tensor-directory.v1"
                or directory["source_manifest_sha256"] != self.manifest_sha256
                or source["quantization"] != "MP3.5b2" or len(source["tensors"]) != 775
                or source["tensors"].keys() != directory["tensors"].keys()):
            raise ValueError("SPX tensor directory and source manifest disagree")

        self.tensors = {}
        for name, item in directory["tensors"].items():
            entry = source["tensors"][name]
            section = item["section"]
            _, length, checksum = self._sections[section]
            if length != entry["payload_bytes"] or checksum.hex() != item["payload_sha256"]:
                raise ValueError(f"Bad SPX section mapping: {name}")
            _check_fields(name, entry, item["fields"])
            # The manifest's file/sha256 describe the original separate safetensors file.
            # The section contains only its packed data, without the safetensors header.
            self.tensors[name] = dict(entry, name=name, parts=item["fields"], section=section,
                                      payload_sha256=item["payload_sha256"])

    def asset(self, name: str) -> bytes:
        """Read a model asset by basename or an exact metadata section by its full name."""
        if "/" not in name:
            name = "model/" + name
        if name.startswith("weights/"):
            raise KeyError("Use read(tensor_name) for tensor payloads")
        offset, size, digest = self._sections[name]
        with self.path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(size)
        if len(data) != size or sha256(data).digest() != digest:
            raise ValueError(f"Invalid asset SHA-256: {name}")
        return data

    def read(self, name: str) -> tuple[dict, dict[str, bytes]]:
        """Return physical field shapes and bytes, preserving row padding in scale buffers."""
        meta = self.tensors[name]
        offset, size, expected = self._sections[meta["section"]]
        digest = sha256()
        parts = {}
        # Read each field once to avoid a second copy of the large embedding / LM head.
        with self.path.open("rb") as stream:
            stream.seek(offset)
            for part, spec in sorted(meta["parts"].items(), key=lambda pair: pair[1]["data_offsets"][0]):
                begin, end = spec["data_offsets"]
                parts[part] = stream.read(end - begin)
                digest.update(parts[part])
        if sum(map(len, parts.values())) != size or digest.digest() != expected:
            raise ValueError(f"Invalid tensor payload SHA-256: {name}")
        if "weight" in parts:
            parts["data"] = parts["weight"]  # Alias the original BF16 field for the b2 loader.
        return meta, parts
