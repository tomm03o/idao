"""Fetch individual tensors from (possibly sharded) safetensors repos on the Hugging Face Hub with HTTP range
requests -- read the JSON header, download only the byte range of the tensors you need.
"""
from __future__ import annotations

import json
import os
import struct
import time

import numpy as np
import requests
import torch

S = requests.Session()
S.verify = os.environ.get("REQUESTS_CA_BUNDLE", "/root/.ccr/ca-bundle.crt" if os.path.exists("/root/.ccr/ca-bundle.crt") else True)


def _get(url: str, a: int, b: int, tries: int = 8) -> bytes:
    for t in range(tries):
        try:
            r = S.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=300)
            r.raise_for_status()
            if len(r.content) != b - a + 1:
                raise IOError("short read")
            return r.content
        except Exception as e:
            print(f"retry {t}: {e}", flush=True)
            time.sleep(2 ** t)
    raise RuntimeError(url)


def resolve(repo: str, fname: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{fname}"


def weight_map(repo: str) -> dict[str, str]:
    r = S.get(resolve(repo, "model.safetensors.index.json"), timeout=60)
    if r.status_code == 200:
        return r.json()["weight_map"]
    return {"*": "model.safetensors"}


def header(repo: str, fname: str) -> tuple[dict, int]:
    url = resolve(repo, fname)
    n = struct.unpack("<Q", _get(url, 0, 7))[0]
    h = json.loads(_get(url, 8, 8 + n - 1))
    h.pop("__metadata__", None)
    return h, 8 + n


def fetch(repo: str, name: str, chunk: int = 256 << 20) -> torch.Tensor:
    wm = weight_map(repo)
    fname = wm.get(name, wm.get("*"))
    h, start = header(repo, fname)
    meta = h[name]
    a, b = meta["data_offsets"]
    buf = bytearray()
    for s in range(a, b, chunk):
        buf += _get(resolve(repo, fname), start + s, start + min(b, s + chunk) - 1)
    dt = {"BF16": (np.int16, torch.bfloat16), "F32": (np.float32, torch.float32), "F16": (np.float16, torch.float16)}[meta["dtype"]]
    t = torch.from_numpy(np.frombuffer(bytes(buf), dtype=dt[0]).copy())
    return t.view(dt[1]).view(meta["shape"])


def list_tensors(repo: str) -> dict[str, dict]:
    wm = weight_map(repo)
    out = {}
    for fname in sorted(set(wm.values())):
        h, _ = header(repo, fname)
        out.update({k: {"file": fname, **v} for k, v in h.items()})
    return out
