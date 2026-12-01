"""Fetch ONLY the text-decoder tensors of google/gemma-4-E4B-it via HTTP range requests.

The base checkpoint is one 16 GB multimodal safetensors file (vision + audio towers included).
We read its JSON header (first bytes), select the language-model tensors, and download each
byte range into a new local text-only safetensors file with names mapped to CellGemma's
(`model.language_model.X` -> `model.X`). This is what makes the CellGemma-vs-base weight diff
feasible on a small disk/network budget.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg.paths import BASE_DIR, BASE_REPO_URL  # noqa: E402

SESSION = requests.Session()
SESSION.verify = os.environ.get("REQUESTS_CA_BUNDLE", True)


def get_range(url: str, start: int, end_incl: int, tries: int = 8) -> bytes:
    for t in range(tries):
        try:
            r = SESSION.get(url, headers={"Range": f"bytes={start}-{end_incl}"}, timeout=300, allow_redirects=True)
            r.raise_for_status()
            if len(r.content) != end_incl - start + 1:
                raise IOError(f"short read {len(r.content)} vs {end_incl - start + 1}")
            return r.content
        except Exception as e:  # network hiccup -> exponential backoff
            wait = 2**t
            print(f"retry {t} for range {start}-{end_incl}: {e}; sleeping {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("range fetch failed")


def main():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    out = BASE_DIR / "model.safetensors"
    if out.exists():
        print("already present", out)
        return
    n = struct.unpack("<Q", get_range(BASE_REPO_URL, 0, 7))[0]
    header = json.loads(get_range(BASE_REPO_URL, 8, 8 + n - 1))
    header.pop("__metadata__", None)
    data_start = 8 + n
    keep = {k: v for k, v in header.items() if k.startswith("model.language_model.")}
    print(f"{len(header)} tensors in base; keeping {len(keep)} text tensors "
          f"({sum(v['data_offsets'][1] - v['data_offsets'][0] for v in keep.values()) / 1e9:.2f} GB)")
    (BASE_DIR / "full_header.json").write_text(json.dumps(header))
    # new header with contiguous offsets
    new_header, off = {}, 0
    order = sorted(keep, key=lambda k: keep[k]["data_offsets"][0])
    for k in order:
        b, e = keep[k]["data_offsets"]
        new_header[k.replace("model.language_model.", "model.")] = {
            "dtype": keep[k]["dtype"], "shape": keep[k]["shape"], "data_offsets": [off, off + (e - b)]}
        off += e - b
    hb = json.dumps(new_header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = out.with_suffix(".partial")
    CHUNK = 256 * 1024 * 1024
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        done = 0
        for k in order:
            b, e = keep[k]["data_offsets"]
            for s in range(b, e, CHUNK):
                f.write(get_range(BASE_REPO_URL, data_start + s, data_start + min(e, s + CHUNK) - 1))
            done += e - b
            print(f"{done / 1e9:6.2f} GB  {k}", flush=True)
    tmp.rename(out)
    print("done", out)


if __name__ == "__main__":
    main()
