#!/usr/bin/env bash
# Queue m, stage tkm (asked for by the user on 21.11; about 40 min per variant, then about 1 h 35 min of benchmark): the
# slot limit of stage tk together with the masks of stage tm, the choice of the table and its benchmark.
#   1  LIMIT + MASKS: for every limit of stage tk whose mean of tiny10 and heldout8 is not more than 0.10 under the
#      base, the table with both masks cut to that many slots per row (the masks first: in a rare-token row the generic
#      dims carry the largest weights and would take the kept slots). Each on tiny10 and heldout8 with dims and
#      postings per query. Nothing is retrained.
#   2  CHOICE: the table with the best results = the highest mean of tiny10 and heldout8 (unrounded) among the base
#      (T-wide), its three masked copies, the limits and the limits with masks; at an equal mean the one with fewer
#      postings per query. The cheapest table within 0.05 of that mean is named next to it.
#   3  BENCHMARK of the chosen table: the seven tasks of stage tb (czy-wiesz, gpt3.5-wiki, quora, poquad, trec-covid,
#      legal-questions test-B, mqa) through queue_m_tb.sh, whose summary then lists T-wide, T-wide with both masks and
#      the chosen table.
# New folders next to the bank tables; nothing is deleted, no package, no Sentence Transformers module.
# Always exits 0; a failure is logged as "TKM FAILED".
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
unset RESULTS_ROOT REGIMES_ROOT
export QUEUE_TAG=tkm
source experiments/polish-splade-small-2026-11/queues/p1_common.sh
SM="models/static-$FULL-bank"; TKM="$RS/tkm"; P1="$TKM"; ST="$TKM/state.tsv"; SUM="$RESULTS_ROOT/summary_tkm.md"
mkdir -p "$TKM"; touch "$ST"
lab() { echo "asym-$FULL-q-staticbank-$1"; }
BASE=${TK_BASE:-wide-q600k-phr2-k8-kd-r2-mw020}; MASKED="$BASE-mask-both"
stof() {  # stof KEY: the value of a state key in the state files of the table stages (this one first)
    local f v
    for f in "$TKM/state.tsv" "$RS/tk/state.tsv" "$RS/tm/state.tsv" "$RS/t2/state.tsv"; do
        v=$(awk -F'\t' -v k="$1" '$1==k {v=$2} END {print v}' "$f" 2>/dev/null); [ -n "$v" ] && { echo "$v"; return 0; }
    done
}
h8n() { regime_mean "$REGIMES_ROOT/quantized/$(lab "$1")/heldout8.json" 2>/dev/null | awk '{print $2}'; }
h8t() {  # h8t NAME: asymmetric heldout8 with all 8 tasks (fiqa-pl alone and merged when it failed in the batch run)
    ev "$1" heldout8
    if [ "$(h8n "$1")" = 7 ]; then
        log "  $1: heldout8 has 7 tasks; fiqa-pl alone"
        PIRB_QUERY_MODEL="$SM/$1" regime quantized "$(lab "$1")" "$DOC" heldout8_fiqa 8 && "$PY" scripts/merge_regime_task.py --into "$REGIMES_ROOT/quantized/$(lab "$1")/heldout8.json" \
            --from "$REGIMES_ROOT/quantized/$(lab "$1")/heldout8_fiqa.json" --n-tasks 8 | while read -r l; do log "  $l"; done
    fi
    [ "$(h8n "$1")" = 8 ]
}
umean() {  # umean NAME: the unrounded mean of tiny10 and heldout8 of a table, empty unless both are complete (10 and 8 tasks)
    "$PY" - "$REGIMES_ROOT/quantized/$(lab "$1")" <<'PYEOF' 2>/dev/null
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); a, b = d / "tiny10.json", d / "heldout8.json"
if a.exists() and b.exists():
    a, b = json.loads(a.read_text()), json.loads(b.read_text())
    if a.get("n_tasks") == 10 and b.get("n_tasks") == 8 and a.get("mean_ndcg@10") is not None and b.get("mean_ndcg@10") is not None:
        print("%.4f" % ((a["mean_ndcg@10"] + b["mean_ndcg@10"]) / 2))
PYEOF
}
tstat() { "$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));print(d.get(sys.argv[2], ''))" "$SM/$1/static_query.json" "$2" 2>/dev/null; }
BASE_MEAN=$(umean "$BASE")
log "=== tkm start ($(date '+%d.%m %H:%M')): the slot limit with the masks, the choice and the benchmark; base $BASE $(t10 "$BASE") / $(lbv "$(lab "$BASE")" heldout8) (mean $BASE_MEAN) at $(stof "dq:$BASE") dims and $(stof "pq:$BASE") postings per query; $(free_gb) GB free on / ==="
[ -n "$BASE_MEAN" ] && [ -f "$SM/$MASKED/static_query.json" ] || { log "  TKM FAILED: the results of the base or the table with both masks are missing"; log "=== tkm done ($(date '+%d.%m %H:%M')) without a result ==="; exit 0; }

# --- 1. the limits with the masks
log "=== tkm step 1: the limits of stage tk on the table with both masks ($MASKED) ==="
for k in 7 6 5 4 3 2 1; do
    m=$(umean "$BASE-k$k"); [ -n "$m" ] || continue
    if [ "$(gte "$m" "$BASE_MEAN" -0.10)" != 1 ]; then log "  limit $k: $BASE-k$k has the mean $m, more than 0.10 under the base $BASE_MEAN; not combined with the masks"; continue; fi
    out="$MASKED-k$k"
    need_space || { log "  $out: not enough space on /; skipped"; continue; }
    prune "$MASKED" "$out" --top-k "$k" || { log "  TKM FAILED for $out: the table was not written"; continue; }
    [ ! -L "$SM/$out" ] || { log "  TKM FAILED for $out: $SM/$out is a link"; continue; }
    cost "tkm-k$k" "$out"
    ev "$out" tiny10
    h8t "$out" || log "  $out: heldout8 is not complete ($(h8n "$out") tasks)"
    log "  TKM RESULT masks + limit $k ($out, $(tstat "$out" active_slots) active slots): tiny10 $(t10 "$out"), heldout8 $(lbv "$(lab "$out")" heldout8), mean $(umean "$out") (limit alone $m, base $BASE_MEAN), $(stof "dq:$out") dims/query and $(stof "pq:$out") postings/query (limit alone $(stof "pq:$BASE-k$k"), base $(stof "pq:$BASE"))"
done

# --- 2. the choice
log "=== tkm step 2: the choice ==="
CANDS=("$BASE" "$BASE-mask-iso" "$BASE-mask-eos" "$MASKED")
for k in 7 6 5 4 3 2 1; do CANDS+=("$BASE-k$k" "$MASKED-k$k"); done
: > "$TKM/candidates.tsv"
for n in "${CANDS[@]}"; do
    [ -f "$SM/$n/static_query.json" ] || continue
    m=$(umean "$n"); p=$(stof "pq:$n"); [ -n "$m" ] && [ -n "$p" ] || continue
    [ "$(gte "$MAX_POSTINGS" "$p")" = 1 ] || continue
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$m" "$(t10 "$n")" "$(lbv "$(lab "$n")" heldout8)" "$(stof "dq:$n")" "$p" "$(tstat "$n" active_slots)" >> "$TKM/candidates.tsv"
done
WIN=$(LC_ALL=C sort -t$'\t' -k2,2gr -k6,6g "$TKM/candidates.tsv" | head -n 1 | cut -f1)
[ -n "$WIN" ] || { log "  TKM FAILED: no measured table"; log "=== tkm done ($(date '+%d.%m %H:%M')) without a result ==="; exit 0; }
WIN_MEAN=$(awk -F'\t' -v n="$WIN" '$1==n {print $2}' "$TKM/candidates.tsv")
CHEAP=$(LC_ALL=C awk -F'\t' -v b="$WIN_MEAN" '$2 >= b - 0.05' "$TKM/candidates.tsv" | LC_ALL=C sort -t$'\t' -k6,6g -k2,2gr | head -n 1 | cut -f1)
row_of() { awk -F'\t' -v n="$1" '$1==n {printf "%s / %s (mean %s) at %s dims and %s postings per query", $3, $4, $2, $5, $6}' "$TKM/candidates.tsv"; }
LC_ALL=C sort -t$'\t' -k2,2gr -k6,6g "$TKM/candidates.tsv" | while IFS=$'\t' read -r n m v h d p s; do log "  $n: $v / $h, mean $m, $d dims and $p postings per query, $s active slots"; done
log "  TKM CHOICE: $WIN: $(row_of "$WIN") = the highest mean of tiny10 and heldout8 of $(wc -l < "$TKM/candidates.tsv") measured tables. The cheapest table within 0.05 of that mean: $CHEAP: $(row_of "$CHEAP")"

# --- summary of the variants (the benchmark gets its own summary from queue_m_tb.sh)
{
    echo "# tkm (quantized regime, nDCG@10): the slot limit with the masks and the choice of the static query table"; echo
    echo "All tables derive from \`$BASE\` (bank arm T-wide) without any training: the masks of stage tm, the slot limits of stage tk and both together (the masks first, then the strongest k slots of every row). Queries are encoded by the table, documents by the frozen full model (\`$FULL\`). Sorted by the unrounded mean of tiny10 and heldout8; one run each, so differences of a few hundredths are inside the noise."; echo
    echo "**Chosen (the highest mean):** \`$WIN\`: $(row_of "$WIN"). **The cheapest within 0.05 of it:** \`$CHEAP\`: $(row_of "$CHEAP")."; echo
    echo "| table | tiny10 | heldout8 | mean | dims/query | postings/query | active slots |"
    echo "|---|---:|---:|---:|---:|---:|---:|"
    LC_ALL=C sort -t$'\t' -k2,2gr -k6,6g "$TKM/candidates.tsv" | while IFS=$'\t' read -r n m v h d p s; do echo "| \`$n\` | $v | $h | $m | $d | $p | $s |"; done
    echo; echo "Released table \`phr2-k8-kd-r2-mw020\`: 60.67 / 39.20 at 75.9 dims and 9651 postings per query. The benchmark of the chosen table: \`summary_tb.md\`. No package and no Sentence Transformers module were made."
} > "$SUM"
log "summary written to $SUM"
git add "$SUM" "$MAIN/queues/queue_m_tkm.sh" 2>/dev/null
[ -e "$TKM" ] && git add "$TKM" 2>/dev/null
for k in 7 6 5 4 3 2 1; do p="$REGIMES_ROOT/quantized/$(lab "$MASKED-k$k")"; [ -e "$p" ] && git add "$p" 2>/dev/null; done
git commit -q -m "Add the tkm results: the slot limit with the masks and the choice of the static query table" 2>/dev/null && log "committed $(git log --oneline -1)"

# --- 3. the benchmark of the chosen table
log "=== tkm step 3: the benchmark of $WIN (logs/queue_m_tkm_tb.out) ==="
TABLES="$BASE $MASKED"; case " $TABLES " in *" $WIN "*) ;; *) TABLES="$TABLES $WIN";; esac
TB_TABLES="$TABLES" bash "$MAIN/queues/queue_m_tb.sh" >> "$LOGS/queue_m_tkm_tb.out" 2>&1
log "  $(grep "TB RESULT $WIN:" "$LOGS/queue_m_tkm_tb.out" | tail -n 1 | sed -e 's/^\[[0-9:]*\] \[tb\] *//' | cut -c1-400)"
log "=== tkm done ($(date '+%d.%m %H:%M')): chosen $WIN: $(row_of "$WIN") ==="
exit 0
