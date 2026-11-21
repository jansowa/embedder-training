#!/usr/bin/env bash
# Queue m, stage tk (asked for by the user on 20.11; about 45 min per variant, no training): the static query table of
# the bank arm T-wide with at most 6 and at most 4 slots per row.
#   Never measured before: only 32 against 8 slots per row (s5), up to 2 more slots (p1) and the weight floors 0.05 /
#   0.10 / 0.20 (p1). In the released table the mean weight by rank within a row is 1.46, 1.13, 0.90, 0.67, 0.53, 0.40,
#   0.28, 0.19; ranks 7-8 carry 3 % of the weight mass after the floor of 0.20, ranks 5-6 carry 17 %.
#   Base: wide-q600k-phr2-k8-kd-r2-mw020 (62.91 / 41.69 at 75.9 dims and 9903 postings per query), the base of the masks
#   of stage tm. Variants: -k6 and -k4 = the strongest 6 / 4 slots of every row kept (distill.static_query prune
#   --top-k), nothing retrained. Each on tiny10 and heldout8 with dims and postings per query. TK_KS="3 2" measures
#   other limits (stage tk2: 6 and 4 cost nothing, so the limit where the quality starts to fall was still unknown).
# New folders next to the bank tables; nothing is deleted, no package, no Sentence Transformers module.
# Always exits 0; a failure is logged as "TK FAILED".
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
unset RESULTS_ROOT REGIMES_ROOT
export QUEUE_TAG=tk
source experiments/polish-splade-small-2026-11/queues/p1_common.sh
SM="models/static-$FULL-bank"; T2="$RS/t2"; TK="$RS/tk"; P1="$TK"; ST="$TK/state.tsv"; SUM="$RESULTS_ROOT/summary_tk.md"
mkdir -p "$TK"; touch "$ST"
lab() { echo "asym-$FULL-q-staticbank-$1"; }
BASE=${TK_BASE:-wide-q600k-phr2-k8-kd-r2-mw020}
t2get() { awk -F'\t' -v k="$1" '$1==k {v=$2} END {print v}' "$T2/state.tsv" 2>/dev/null; }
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
tstat() { "$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));print(d.get(sys.argv[2], ''))" "$SM/$1/static_query.json" "$2" 2>/dev/null; }
BASE_T10=$(t10 "$BASE"); BASE_H8=$(lbv "$(lab "$BASE")" heldout8); BASE_DQ=$(t2get "dq:$BASE"); BASE_PQ=$(t2get "pq:$BASE")
log "=== tk start ($(date '+%d.%m %H:%M')): at most 6 and 4 slots per row of $BASE ($BASE_T10 / $BASE_H8 at $BASE_DQ dims and $BASE_PQ postings per query, $(tstat "$BASE" active_slots) active slots); $(free_gb) GB free on / ==="
[ -f "$SM/$BASE/static_query.json" ] && [ -n "$BASE_T10" ] && [ -n "$BASE_H8" ] || { log "  TK FAILED: the base table or its results are missing"; log "=== tk done ($(date '+%d.%m %H:%M')) without a result ==="; exit 0; }
DONE=()
for k in ${TK_KS:-6 4}; do
    out="$BASE-k$k"
    need_space || { log "  $out: not enough space on /; skipped"; continue; }
    prune "$BASE" "$out" --top-k "$k" || { log "  TK FAILED for $out: the table was not written"; continue; }
    [ ! -L "$SM/$out" ] || { log "  TK FAILED for $out: $SM/$out is a link"; continue; }
    cost "tk-k$k" "$out"
    ev "$out" tiny10
    h8t "$out" || log "  $out: heldout8 is not complete ($(h8n "$out") tasks)"
    v=$(t10 "$out"); h=$(lbv "$(lab "$out")" heldout8)
    log "  TK RESULT k$k ($out, $(tstat "$out" active_slots) active slots of $(tstat "$BASE" active_slots)): tiny10 ${v:-?} ($([ -n "$v" ] && fsub "$v" "$BASE_T10") against $BASE $BASE_T10), heldout8 ${h:-?} ($([ -n "$h" ] && fsub "$h" "$BASE_H8") against $BASE_H8), $(sget "dq:$out") dims/query and $(sget "pq:$out") postings/query (base $BASE_DQ / $BASE_PQ)"
    DONE+=("$k")
done
{
    echo "# tk (quantized regime, nDCG@10): the static query table with fewer slots per row"; echo
    echo "The table of the bank arm T-wide (\`$BASE\`, at most 8 slots per row, weights below 0.20 dropped) with only the strongest 6 or 4 slots of every row kept (\`distill.static_query prune --top-k\`), nothing retrained. Queries are encoded by the table, documents by the frozen full model (\`$FULL\`). One run each."; echo
    echo "| slots per row at most | table | active slots | tiny10 | vs the base | heldout8 | vs the base | dims/query | postings/query |"
    echo "|---:|---|---:|---:|---:|---:|---:|---:|---:|"
    echo "| 8 (base) | \`$BASE\` | $(tstat "$BASE" active_slots) | $BASE_T10 | reference | $BASE_H8 | reference | $BASE_DQ | $BASE_PQ |"
    for k in 7 6 5 4 3 2 1; do                             # every variant measured so far, also by an earlier run of this stage
        out="$BASE-k$k"; v=$(t10 "$out"); h=$(lbv "$(lab "$out")" heldout8); [ -n "$v" ] || continue
        echo "| $k | \`$out\` | $(tstat "$out" active_slots) | ${v:--} | $([ -n "$v" ] && fsub "$v" "$BASE_T10") | ${h:--} | $([ -n "$h" ] && fsub "$h" "$BASE_H8") | $(sget "dq:$out") | $(sget "pq:$out") |"
    done
    echo; echo "For comparison, the masks of stage tm on the same base: both masks 62.96 / 41.65 at 74.4 dims and 9342 postings per query. No package and no Sentence Transformers module were made."
} > "$SUM"
log "summary written to $SUM"
git add "$SUM" "$MAIN/queues/queue_m_tk.sh" 2>/dev/null
[ -e "$TK" ] && git add "$TK" 2>/dev/null
for k in "${DONE[@]}"; do p="$REGIMES_ROOT/quantized/$(lab "$BASE-k$k")"; [ -e "$p" ] && git add "$p" 2>/dev/null; done
git commit -q -m "Add the tk results: the static query table with fewer slots per row" 2>/dev/null && log "committed $(git log --oneline -1)"
log "=== tk done ($(date '+%d.%m %H:%M')): base $BASE_T10 / $BASE_H8 ($BASE_PQ postings); $(for k in "${DONE[@]}"; do echo -n "k$k $(t10 "$BASE-k$k") / $(lbv "$(lab "$BASE-k$k")" heldout8) ($(sget "pq:$BASE-k$k") postings); "; done)==="
exit 0
