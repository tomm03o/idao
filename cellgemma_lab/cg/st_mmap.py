"""Zero-copy access to safetensors shards.

A safetensors file is: 8-byte little-endian header length N, N bytes of JSON header
({name: {dtype, shape, data_offsets:[begin,end]}}), then a raw byte buffer. Offsets are
relative to the start of that buffer. We memory-map the file and expose every tensor as a
torch view over the mapping, so an 8B-parameter checkpoint can be inspected (and the huge
Per-Layer-Embedding table used for lookups) on a 15 GB machine without materialising it.
"""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

import numpy as np
import torch

_NP_VIEW = {  # safetensors dtype -> (numpy storage dtype, torch dtype to view as)
    "BF16": (np.int16, torch.bfloat16),
    "F16": (np.float16, torch.float16),
    "F32": (np.float32, torch.float32),
    "I64": (np.int64, torch.int64),
    "I32": (np.int32, torch.int32),
    "U8": (np.uint8, torch.uint8),
    "BOOL": (np.bool_, torch.bool),
}


def read_header(path: str | Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return header, 8 + n


class MappedShard:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.header, self.data_start = read_header(self.path)
        self.header.pop("__metadata__", None)
        self._f = open(self.path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)

    def keys(self):
        return self.header.keys()

    def info(self, name: str) -> dict:
        return self.header[name]

    def get(self, name: str) -> torch.Tensor:
        """Zero-copy, read-only tensor view (pages are faulted in on access)."""
        meta = self.header[name]
        np_dt, th_dt = _NP_VIEW[meta["dtype"]]
        b, e = meta["data_offsets"]
        count = (e - b) // np.dtype(np_dt).itemsize
        arr = np.frombuffer(self._mm, dtype=np_dt, count=count, offset=self.data_start + b)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # read-only buffer warning: we never write through it
            t = torch.from_numpy(arr)
        if th_dt != t.dtype:
            t = t.view(th_dt)
        return t.view(meta["shape"])


class MappedCheckpoint:
    """All shards of a (possibly sharded) checkpoint behind one name -> tensor interface."""

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        idx = model_dir / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
            files = sorted(set(wm.values()))
        else:
            files = [p.name for p in sorted(model_dir.glob("*.safetensors"))]
        self.shards = {f: MappedShard(model_dir / f) for f in files}
        self.where = {k: f for f, s in self.shards.items() for k in s.keys()}

    def keys(self):
        return self.where.keys()

    def __contains__(self, k):
        return k in self.where

    def get(self, name: str) -> torch.Tensor:
        return self.shards[self.where[name]].get(name)

    def info(self, name: str) -> dict:
        return self.shards[self.where[name]].info(name)
