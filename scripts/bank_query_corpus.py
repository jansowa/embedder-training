#!/usr/bin/env python
"""Corpus for a static-table arm trained on a query-bank sample.

The output keeps the passage lines of a kd corpus verbatim and in their order (the seeded passage sample of
`distill.static_mine` then is the one of the tables built on that corpus) and replaces its queries by the queries of
a query-bank sample (JSON lines with `text` and `kind: query`), written as `{"text", "kind": "query"}`.

- Queries are compared case-folded with collapsed whitespace; a query is written once.
- `--control-pool`: the queries of the rows `distill.train_static` holds out of that mined pool (`--val-rows`,
  `--seed`) are left out, so those rows stay an untouched control set for every arm.
- When fewer than `--union-below` of the kd queries occur in the bank sample, the missing kd queries are appended
  (the arm then trains on the union of both sets).

The sidecar `<out>.stats.json` and the last line printed report the counts.

    python scripts/bank_query_corpus.py --kd datasets/kd/kd_v1.jsonl --bank kd-queries-v1.jsonl \\
        --control-pool cache/static_pools/kd-soup-v20-dqf-bias015-r2 --out cache/static_bank/kdp-v1.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

QUERY_MARK = '"kind": "query"'
PASSAGE_MARK = '"kind": "passage"'


def norm(text: str) -> str:
    return " ".join(text.casefold().split())


def control_queries(pool: Path, val_rows: int, seed: int) -> set[str]:
    """Normalized queries of the rows `distill.train_static` holds out of a mined pool (rows with scores, shuffled by
    the seed, the first `val_rows`)."""
    queries, usable = [], []
    with (pool / "rows.jsonl").open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            row = json.loads(line)
            queries.append(row["query"])
            if row.get("scores") is not None:
                usable.append(i)
    random.Random(seed).shuffle(usable)
    return {norm(queries[i]) for i in usable[:val_rows]}


def build(kd: Path, bank: Path, out: Path, control: set[str], union_below: float = 0.5, long_chars: int = 150) -> dict:
    tmp = out.with_suffix(out.suffix + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    kd_queries: dict[str, str] = {}
    passages = 0
    with kd.open(encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
        for line in src:
            if PASSAGE_MARK in line:
                dst.write(line if line.endswith("\n") else line + "\n")
                passages += 1
            elif QUERY_MARK in line:
                text = json.loads(line).get("text")
                if isinstance(text, str) and text.strip():
                    kd_queries.setdefault(norm(text), text)
        bank_lines = control_removed = 0
        seen: set[str] = set()
        written: list[int] = []

        def write(text: str) -> None:
            dst.write(json.dumps({"text": text, "kind": "query"}, ensure_ascii=False) + "\n")
            written.append(len(text))

        with bank.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = row.get("text")
                if row.get("kind", "query") != "query" or not isinstance(text, str) or not text.strip():
                    continue
                bank_lines += 1
                key = norm(text)
                if key in seen:
                    continue
                seen.add(key)
                if key in control:
                    control_removed += 1
                    continue
                write(text)
        from_bank = len(written)
        in_bank = sum(1 for key in kd_queries if key in seen)
        share = in_bank / max(len(kd_queries), 1)
        union = share < union_below
        added = 0
        if union:
            for key, text in kd_queries.items():
                if key in seen:
                    continue
                if key in control:
                    control_removed += 1
                    continue
                write(text)
                added += 1
    tmp.replace(out)
    stats = {
        "kd": str(kd), "bank": str(bank), "out": str(out), "passages": passages, "kd_queries": len(kd_queries), "bank_lines": bank_lines,
        "bank_queries": len(seen), "kd_queries_in_bank": in_bank, "share_of_kd_queries_in_bank": round(share, 4), "union_below": union_below,
        "union": union, "kd_queries_added": added, "control_queries": len(control), "control_queries_removed": control_removed,
        "queries_from_bank": from_bank, "queries_written": len(written),
        "query_chars_median": statistics.median(written) if written else None,
        "share_long_queries": round(sum(n >= long_chars for n in written) / max(len(written), 1), 4), "long_chars": long_chars,
    }
    Path(str(out) + ".stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kd", type=Path, required=True, help="kd corpus (JSON lines with text + kind); its passage lines are kept")
    ap.add_argument("--bank", type=Path, required=True, help="query-bank sample (JSON lines with text, kind: query)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--control-pool", type=Path, default=None, help="mined pool whose held-out rows are the control set")
    ap.add_argument("--val-rows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--union-below", type=float, default=0.5, help="add the kd queries when a smaller share of them is in the bank sample")
    args = ap.parse_args(argv)
    control = control_queries(args.control_pool, args.val_rows, args.seed) if args.control_pool else set()
    s = build(args.kd, args.bank, args.out, control, args.union_below)
    print(json.dumps(s, indent=2, ensure_ascii=False))
    print("passages=%d queries_written=%d (bank %d unique of %d lines%s); kd queries %d, in the bank %d (%.1f %%); control queries left out %d of %d; "
          "median query %s chars, %.1f %% of %d chars or more" % (
              s["passages"], s["queries_written"], s["bank_queries"], s["bank_lines"], ", + %d kd queries (union)" % s["kd_queries_added"] if s["union"] else ", no union",
              s["kd_queries"], s["kd_queries_in_bank"], 100 * s["share_of_kd_queries_in_bank"], s["control_queries_removed"], s["control_queries"],
              s["query_chars_median"], 100 * s["share_long_queries"], s["long_chars"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
