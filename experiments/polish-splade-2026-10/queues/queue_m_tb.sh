#!/usr/bin/env bash
# Queue m, stage tb (asked for by the user on 20.11; about 1 h 45 min per table): the benchmark tasks of the new static
# query table beyond tiny10 and heldout8, as far as the 3060 carries them. Queries from the table, documents from the
# frozen full model (soup-v20-dqf-bias015), the quantized regime.
#   Tables (TB_TABLES): the table of the bank arm T-wide (wide-q600k-phr2-k8-kd-r2-mw020: 62.91 / 41.69) and its copy
#   with both masks of stage tm (-mask-both: 62.96 / 41.65 at 5.7 % fewer postings per query).
#   Tasks: czy-wiesz, gpt3.5-wiki, quora, poquad, trec-covid (the 23 tasks), then legal-questions test-B and mqa
#   (25 of the 32 public tasks). The other 7 (nq-pl 3.9 h on this card, dbpedia-pl, hotpotqa-pl, msmarco-pl and the
#   three wiki-trivia sets) are left to the 5070.
# Nothing is trained, deleted or packaged. Always exits 0; a failed task is logged and the others go on.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
unset RESULTS_ROOT REGIMES_ROOT
export QUEUE_TAG=tb
source experiments/polish-splade-small-2026-11/queues/p1_common.sh
SM="models/static-$FULL-bank"; TB="$RS/tb"; P1="$TB"; ST="$TB/state.tsv"; SUM="$RESULTS_ROOT/summary_tb.md"
mkdir -p "$TB"; touch "$ST"
lab() { echo "asym-$FULL-q-staticbank-$1"; }
TABLES=(${TB_TABLES:-wide-q600k-phr2-k8-kd-r2-mw020 wide-q600k-phr2-k8-kd-r2-mw020-mask-both})
TASKS=(heldout2_czywiesz heldout2_gpt35wiki heldout2_quora heldout2_poquad heldout2_treccovid legalB mqa)
log "=== tb start ($(date '+%d.%m %H:%M')): ${#TASKS[@]} more tasks for ${TABLES[*]}; $(free_gb) GB free on / ==="
for n in "${TABLES[@]}"; do
    [ -f "$SM/$n/static_query.json" ] || { log "  $n: $SM/$n missing; skipped"; continue; }
    for ts in "${TASKS[@]}"; do
        need_space || { log "  $n $ts: not enough space on /; skipped"; continue; }
        bs=16; case "$ts" in heldout2_poquad|heldout2_treccovid) bs=8;; esac
        PIRB_QUERY_MODEL="$SM/$n" regime quantized "$(lab "$n")" "$DOC" "$ts" "$bs"
        log "  $n $ts: $(lbv "$(lab "$n")" "$ts")"
    done
    log "  TB RESULT $n: czy-wiesz $(lbv "$(lab "$n")" heldout2_czywiesz), gpt3.5-wiki $(lbv "$(lab "$n")" heldout2_gpt35wiki), quora $(lbv "$(lab "$n")" heldout2_quora), poquad $(lbv "$(lab "$n")" heldout2_poquad), trec-covid $(lbv "$(lab "$n")" heldout2_treccovid), legal-questions test-B $(lbv "$(lab "$n")" legalB), mqa $(lbv "$(lab "$n")" mqa); tiny10 $(t10 "$n"), heldout8 $(lbv "$(lab "$n")" heldout8)"
done

# --- summary: one row per task
"$PY" - "$REGIMES_ROOT/quantized" "$MAIN/results-regimes/quantized/$FULL" "$FULL" "${TABLES[@]}" > "$SUM" 2> "$LOGS/tb_summary.log" <<'PYEOF'
import json
import sys
from pathlib import Path

regimes, full_dir, full = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
tables = sys.argv[4:]
SETS = ["tiny10", "heldout8", "heldout2_czywiesz", "heldout2_gpt35wiki", "heldout2_quora", "heldout2_poquad", "heldout2_treccovid", "legalB", "mqa"]
# the released table and the full model on the tasks they were measured on the 5070 only (BENCHMARK-PIRB-32-2026-11-18.md, 18.11)
OLD_5070 = {"maupqa-czy-wiesz-v2": 81.66, "maupqa-gpt3.5-wiki": 87.46, "quora-pl": 74.14, "maupqa-poquad": 16.67, "trec-covid-pl": 59.16,
            "poleval-2022-test-B-legal-questions": 76.21, "maupqa-mqa": 17.68}
FULL_5070 = {"poleval-2022-test-B-legal-questions": 84.70, "maupqa-mqa": 20.02}


def tasks_of(folder: Path) -> dict[str, tuple[float, str]]:
    out: dict[str, tuple[float, str]] = {}
    for ts in SETS:
        p = folder / f"{ts}.json"
        if p.exists():
            for name, v in json.loads(p.read_text(encoding="utf-8")).get("tasks", {}).items():
                if v is not None:
                    out[name] = (float(v), ts)
    return out


old = {k: v[0] for k, v in tasks_of(regimes / f"asym-{full}-q-static-phr2-k8-kd-r2-mw020").items()}
old_src = {k: "3060" for k in old}
for k, v in OLD_5070.items():
    old.setdefault(k, v)
    old_src.setdefault(k, "5070")
fm = {k: v[0] for k, v in tasks_of(full_dir).items()}
for k, v in FULL_5070.items():
    fm.setdefault(k, v)
new = {t: tasks_of(regimes / f"asym-{full}-q-staticbank-{t}") for t in tables}
order: list[tuple[str, str]] = []
for t in tables:
    for name, (_, ts) in new[t].items():
        if name not in [o[0] for o in order]:
            order.append((name, ts))
fmt = lambda x: "-" if x is None else f"{x:.2f}"
print("# tb (quantized regime, nDCG@10): the new static query table on the tasks beyond tiny10 and heldout8\n")
print(f"Queries from the table, documents from the frozen full model (`{full}`). Tables: " + ", ".join(f"`{t}`" for t in tables) +
      ". The released table `phr2-k8-kd-r2-mw020` and the full model were measured on the 3060 on tiny10 and heldout8 (the full model also on the five held-out-2 tasks); "
      "their other numbers are those of the 5070 run of 18.11 (`BENCHMARK-PIRB-32-2026-11-18.md`), marked 5070.\n")
print("| set | task | released table | source | " + " | ".join(f"`{t}`" for t in tables) + " | " + " | ".join(f"vs released" for _ in tables) + " | full model |")
print("|---|---|---:|---|" + "---:|" * (2 * len(tables) + 1))
for name, ts in order:
    vals = [new[t].get(name, (None,))[0] for t in tables]
    diffs = [fmt(v - old[name]) if v is not None and name in old else "-" for v in vals]
    print(f"| {ts} | {name} | {fmt(old.get(name))} | {old_src.get(name, '-')} | " + " | ".join(fmt(v) for v in vals) + " | " + " | ".join(diffs) + f" | {fmt(fm.get(name))} |")
print()
print("| mean over | tasks | released table | " + " | ".join(f"`{t}`" for t in tables) + " | full model |")
print("|---|---:|---:|" + "---:|" * (len(tables) + 1))
groups = [("tiny10 + heldout8", {"tiny10", "heldout8"}), ("the 23 tasks", set(SETS[:7])), ("all measured here", set(SETS))]
for title, sets in groups:
    names = [n for n, ts in order if ts in sets and all(n in new[t] for t in tables) and n in old]
    if not names:
        continue
    mean = lambda d: sum(d[n] for n in names) / len(names)
    full_mean = fmt(mean(fm)) if all(n in fm for n in names) else "-"
    print(f"| {title} | {len(names)} | {mean(old):.2f} | " + " | ".join(f"{mean({n: new[t][n][0] for n in names}):.2f}" for t in tables) + f" | {full_mean} |")
print("\nNo training, no package. Not measured here: nq-pl, dbpedia-pl, hotpotqa-pl, msmarco-pl and the three wiki-trivia sets (the 5070).")
PYEOF
[ -s "$SUM" ] && log "summary written to $SUM" || log "  the summary was not written (logs/tb_summary.log): $(tail -n 1 "$LOGS/tb_summary.log" | cut -c1-200)"
git add "$SUM" "$MAIN/queues/queue_m_tb.sh" 2>/dev/null
for n in "${TABLES[@]}"; do p="$REGIMES_ROOT/quantized/$(lab "$n")"; [ -e "$p" ] && git add "$p" 2>/dev/null; done
git commit -q -m "Add the tb results: the new static query table on the tasks beyond tiny10 and heldout8" 2>/dev/null && log "committed $(git log --oneline -1)"
log "=== tb done ($(date '+%d.%m %H:%M')) ==="
exit 0
