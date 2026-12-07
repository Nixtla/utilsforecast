"""Write tests/snapshots/*.json from the current library outputs.

Run from the repo root: uv run python tests/make_snapshots.py
Flags: --missing (only missing_cutoff), --only a,b (restrict metrics),
--names (only evaluate metric-name entries), --signatures (only signatures.json).
"""

import argparse
import json
from pathlib import Path

from snapshot_data import (
    AGG_FNS,
    METRIC_CALLS,
    metric_record,
    names_record,
    signatures,
    snapshot_cases,
)

OUT = Path(__file__).parent / "snapshots"


def _load(p):
    return json.loads(p.read_text()) if p.exists() else {}


def _dump(p, d):
    p.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missing", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--names", action="store_true")
    ap.add_argument("--signatures", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.signatures:
        _dump(OUT / "signatures.json", signatures())
        return
    only = a.only.split(",") if a.only else list(METRIC_CALLS)
    for engine in ("pandas", "polars"):
        path = OUT / f"losses_{engine}.json"
        snap = _load(path)
        for case, (df, train) in snapshot_cases(engine).items():
            if a.missing and case != "missing_cutoff":
                continue
            entry = snap.setdefault(case, {"metrics": {}, "names": {}})
            if not a.names:
                for name in only:
                    entry["metrics"][name] = metric_record(name, df, train)
            if a.names or not (a.only or a.missing):
                for agg in AGG_FNS:
                    entry["names"][str(agg)] = names_record(df, train, agg)
        _dump(path, snap)
    if not (a.missing or a.only or a.names):
        _dump(OUT / "signatures.json", signatures())


if __name__ == "__main__":
    main()
