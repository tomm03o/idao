"""HGNC symbol harmonisation: any symbol / previous symbol / alias / Ensembl gene id -> current approved symbol
(upper case, the convention of CellGemma's gene vocabulary).

Rules (explicit, so the cleaning is auditable):
  1. approved symbol -> itself
  2. previous symbol -> approved, only if it maps to exactly one approved symbol and is not itself approved
  3. alias -> approved, only if unambiguous and not an approved/previous symbol of another gene
  4. Ensembl gene id -> approved symbol
Ambiguous names are dropped (returned as None) rather than guessed.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from .paths import DATA_DIR

HGNC = DATA_DIR / "hgnc" / "hgnc_complete_set.txt"
URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"


@lru_cache(maxsize=1)
def tables() -> tuple[dict[str, str], dict[str, str], dict[str, str], set[str]]:
    if not HGNC.exists():
        raise FileNotFoundError(f"download {URL} to {HGNC}")
    approved: set[str] = set()
    prev: dict[str, set[str]] = {}
    alias: dict[str, set[str]] = {}
    ens: dict[str, str] = {}
    with open(HGNC, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["status"] != "Approved":
                continue
            s = row["symbol"].upper()
            approved.add(s)
            if row["ensembl_gene_id"]:
                ens[row["ensembl_gene_id"]] = s
            for p in filter(None, row["prev_symbol"].strip('"').split("|")):
                prev.setdefault(p.upper(), set()).add(s)
            for a in filter(None, row["alias_symbol"].strip('"').split("|")):
                alias.setdefault(a.upper(), set()).add(s)
    prev1 = {k: next(iter(v)) for k, v in prev.items() if len(v) == 1 and k not in approved}
    alias1 = {k: next(iter(v)) for k, v in alias.items() if len(v) == 1 and k not in approved and k not in prev1}
    return prev1, alias1, ens, approved


def to_approved(name: str) -> str | None:
    prev1, alias1, ens, approved = tables()
    if name.startswith("ENSG"):
        return ens.get(name.split(".")[0])
    u = name.upper()
    if u in approved:
        return u
    return prev1.get(u) or alias1.get(u)


def harmonise(names: list[str]) -> tuple[list[str | None], dict[str, int]]:
    out, stats = [], {"approved": 0, "remapped": 0, "unmapped": 0}
    _, _, _, approved = tables()
    for n in names:
        a = to_approved(n)
        out.append(a)
        if a is None:
            stats["unmapped"] += 1
        elif n.upper() in approved:
            stats["approved"] += 1
        else:
            stats["remapped"] += 1
    return out, stats
