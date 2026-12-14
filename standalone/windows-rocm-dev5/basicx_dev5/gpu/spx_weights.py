"""Lazy MP3.5b2 CPU weights via BasicX dev5's public PackedSPXModel API.

Use "with open_weights() as weights" or SPXWeights(already_open_pack).
Indexing returns owned CPU storage. For a synchronous copy into caller-owned
memory, "with weights.borrow(name) as w" avoids the clone. Treat borrowed
tensors as immutable and never use them after the context or for async DMA.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Iterator
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/mp35b2/Lumine2-SPX-MP3.5b2.spx"
PLATFORM = ROOT / "upstream/BasicX-SDK-0B01-dev5/files/BasicX-SDK-0B01-dev5/platforms/windows-x86_64"
ARCHIVE_ROOT = "d6bab050f92debac250be3b5148525e6a35b2ed060173225ee7658ecf8bdf117"
READER_SHA = "bf64404d5019282a8ac631ca4c00f8e8399e0723b0296abb24b1dd4f147b687c"


@dataclass(frozen=True, slots=True)
class Weight:
    """Logical shape and codec. Physical fields keep their exact archive layout."""

    name: str
    shape: tuple[int, ...]
    codec: str
    group: int
    scale: str
    outer: float
    layout: str
    nbytes: int
    sha256: str
    weight: torch.Tensor | None = field(default=None, repr=False, compare=False)
    words: torch.Tensor | None = field(default=None, repr=False, compare=False)
    scales: torch.Tensor | None = field(default=None, repr=False, compare=False)

    @property
    def field_names(self) -> tuple[str, ...]:
        return ("weight",) if self.codec == "BF16" else ("words", "scales")


class SPXWeights:
    """Non-owning reader for one open SDK pack. Only metadata is cached."""

    def __init__(self, pack):
        if pack.container.content_root != ARCHIVE_ROOT:
            raise ValueError("Expected the verified MP3.5b2 archive root")
        source = pack.source_manifest["tensors"]
        if len(source) != 775 or source.keys() != pack.tensors.keys():
            raise ValueError("Inconsistent MP3.5b2 inventory")
        index = {}
        for name, data in pack.tensors.items():
            spec = source[name]
            section = pack.container.sections[data["section"]]
            info = Weight(name, tuple(spec["shape"]), spec["encoding"],
                          spec.get("group_size", 0), spec.get("scale_encoding", ""),
                          spec.get("tensor_scale", 1.0), spec.get("physical_layout", "dense.le.row"),
                          spec["payload_bytes"], data["payload_sha256"])
            if (section.sha256 != info.sha256 or section.size != info.nbytes
                    or data["fields"].keys() != set(info.field_names)):
                raise ValueError(f"Unexpected SPX section for {name}")
            index[name] = info
        self.metadata = MappingProxyType(index)
        self._pack = pack

    def __iter__(self):
        return iter(self.metadata)

    def __len__(self):
        return len(self.metadata)

    @contextmanager
    def borrow(self, name: str) -> Iterator[Weight]:
        """Get verified read-only CPU tensors for this scope only."""
        if self._pack is None:
            raise RuntimeError("SPX archive is closed")
        info = self.metadata[name]
        fields = self._pack.tensors[name]["fields"]
        # The Reader verifies the mapped section. Request fields by name:
        # the archive stores scales before words, while callers want words first.
        with self._pack.tensor_fields(name, info.field_names) as tensors:
            values = dict(zip(info.field_names, tensors, strict=True))
            for key, value in values.items():
                dtype = torch.bfloat16 if key == "weight" else torch.int32
                if (value.device.type != "cpu" or value.dtype != dtype or not value.is_contiguous()
                        or tuple(value.shape) != tuple(fields[key]["shape"])):
                    raise ValueError(f"Unexpected storage for {name}/{key}")
            if sum(t.nbytes for t in tensors) != info.nbytes:
                raise ValueError(f"Wrong payload size for {name}")
            yield replace(info, **values)

    def __getitem__(self, name: str) -> Weight:
        """Copy just one weight. No borrowed buffer can escape via this method."""
        with self.borrow(name) as item:
            return replace(item, **{key: getattr(item, key).clone() for key in item.field_names})


@contextmanager
def open_weights(path: Path = MODEL) -> Iterator[SPXWeights]:
    """Open the standard local Reader without setting environment variables."""
    reader = PLATFORM / "bin/BasicXReader.dll"
    if sha256(reader.read_bytes()).hexdigest() != READER_SHA:
        raise ValueError("Unexpected dev5 Reader binary")
    runtime = str(PLATFORM / "model")
    sys.path.insert(0, runtime)
    try:
        from lumine2_product.developer import PackedSPXModel
    finally:
        sys.path.remove(runtime)
    with PackedSPXModel(str(path), library=str(reader)) as pack:
        weights = SPXWeights(pack)
        try:
            yield weights
        finally:
            weights._pack = None
