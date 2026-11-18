#!/usr/bin/env python
"""Give a KD corpus long queries: a seeded sample of its long passages changes kind from passage to query.

The kd_v1 corpus (`{"text", "kind", ...}` lines) has short queries only, so a static query encoder trained on its
queries never sees a query like those of arguana-pl. This writes a copy of the corpus in which `--n` random passages of
at least `--min-chars` characters carry `"kind": "query"` (and `"was": "passage"`); every other line is copied as it
is. A passage that became a query is no longer a passage, so a pool mined from the copy cannot pair it with itself.
Two streaming passes, nothing is held in memory but the chosen line numbers.

    python scripts/kd_long_queries.py --corpus datasets/kd/kd_v1.jsonl --out datasets/kd/kd_v1_longq.jsonl --n 120000
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def is_long_passage(line: str, min_chars: int) -> bool:
    if '"kind": "passage"' not in line:
        return False
    return len(json.loads(line).get("text") or "") >= min_chars


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=120000)
    ap.add_argument("--min-chars", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    lines = queries = passages = eligible = 0
    with args.corpus.open(encoding="utf-8") as fh:
        for line in fh:
            lines += 1
            queries += '"kind": "query"' in line
            passages += '"kind": "passage"' in line
            eligible += is_long_passage(line, args.min_chars)
    take = min(args.n, eligible)
    chosen = set(random.Random(args.seed).sample(range(eligible), take))
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    seen = moved = 0
    with args.corpus.open(encoding="utf-8") as fh, tmp.open("w", encoding="utf-8") as out:
        for line in fh:
            if is_long_passage(line, args.min_chars):
                if seen in chosen:
                    row = json.loads(line)
                    row["kind"], row["was"] = "query", "passage"
                    line = json.dumps(row, ensure_ascii=False) + "\n"
                    moved += 1
                seen += 1
            out.write(line)
    tmp.replace(args.out)
    print(json.dumps({"corpus": str(args.corpus), "out": str(args.out), "lines": lines, "queries": queries, "passages": passages,
                      "passages_of_min_chars": eligible, "min_chars": args.min_chars, "moved_to_queries": moved, "queries_after": queries + moved,
                      "passages_after": passages - moved, "seed": args.seed}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
