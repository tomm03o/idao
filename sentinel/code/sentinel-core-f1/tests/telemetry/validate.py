#!/usr/bin/env python3
"""Validate agent telemetry (JSON Lines) against sentinel.event.v1.

usage: validate.py <schema.json> <events.jsonl> [path/to/sentinel_tpu]

Checks every line with the JSON Schema (draft 2020-12). If the sentinel_tpu
checkout is given, also runs its own reader (stpu.schema.read_jsonl), so the
agent output is checked by the exact code the training pipeline uses.
Exit 0 only if every line passes both.
"""
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator


def main() -> int:
    schema = json.loads(Path(sys.argv[1]).read_text())
    Draft202012Validator.check_schema(schema)
    v = Draft202012Validator(schema)
    n = bad = 0
    names = {}
    for i, line in enumerate(Path(sys.argv[2]).read_text().splitlines(), 1):
        if not line.strip():
            continue
        n += 1
        obj = json.loads(line)
        errs = sorted(v.iter_errors(obj), key=lambda e: list(e.path))
        if errs:
            bad += 1
            if bad <= 5:
                print(f"line {i}: {errs[0].message} at {list(errs[0].path)}")
        names[obj.get("event_name")] = names.get(obj.get("event_name"), 0) + 1
    print(f"jsonschema: {n - bad}/{n} valid; event_name counts {dict(sorted(names.items()))}")
    ok = n > 0 and bad == 0
    if len(sys.argv) > 3:
        sys.path.insert(0, sys.argv[3])
        from stpu.schema import read_jsonl  # noqa: E402

        rows = list(read_jsonl(sys.argv[2]))
        print(f"stpu.schema.read_jsonl: {len(rows)} rows accepted")
        ok = ok and len(rows) == n
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
