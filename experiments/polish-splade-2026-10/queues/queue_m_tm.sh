#!/usr/bin/env bash
# Queue m, stage tm (asked for by the user on 19.11, after stage a3; about 1 h per measured variant, no training): masks
# of the static query table.
#   Finding: in the released table about 13 900 token rows hold the same dims (<s> 1.85, a number piece 1.66, "." 1.50,
#   "," 0.67, </s> 0.57): tokens seen in fewer than 3 queries got their row from the teacher run on the token alone, and
#   that is the teacher's answer to a degenerate input, with weights above the useful ones (0.6-0.9). The row of </s>,
#   which is in every query, emits "." (0.39): every query hits the 30 % of the passages that have the "." dim.
#   0  unit tests of the mask tool (distill/static_mask.py);
#   1  COUNT: how many such rare-token rows each table has: the released one, the credited tables of both bank arms
#      (v1-phr2-k8, wide-phr2-k8) and the measured tables of queue t2. The bank has 3-5 times the queries of kd_v1, so
#      fewer tokens should be rare;
#   2  BASE: the better table after t2 = the released phr2-k8-kd-r2-mw020 (60.67 / 39.20, 75.9 dims and 9651 postings
#      per query) or the measured table of a bank arm with a higher mean of tiny10 and heldout8 within 16 807
#      postings/query;
#   3  three masked copies of the base, each on tiny10 and heldout8 with dims and postings per query:
#      iso  = the generic dims dropped from the rare-token rows (their other slots stay),
#      eos  = the punctuation / special dims dropped from the rows of the special tokens ("." of </s>),
#      both = the two together. A mask that drops nothing, or repeats another one, is not measured.
# The tables are new folders next to the bank tables; nothing is deleted, no package, no Sentence Transformers module.
# Always exits 0; a failure is logged as "TM FAILED".
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
unset RESULTS_ROOT REGIMES_ROOT
export QUEUE_TAG=tm
source experiments/polish-splade-small-2026-11/queues/p1_common.sh
REL="$SM"; REF="$T-mw020"; REF_T10=60.67; REF_H8=39.20; REF_DQ=75.9; REF_PQ=9651
T2="$RS/t2"; TM="$RS/tm"; P1="$TM"; ST="$TM/state.tsv"; SUM="$RESULTS_ROOT/summary_tm.md"
SM="models/static-$FULL-bank"                              # the masked tables go next to the bank tables; ev and cost read $SM/NAME
mkdir -p "$SM" "$TM"; touch "$ST"
lab() { echo "asym-$FULL-q-staticbank-$1"; }
fail() { log "  TM FAILED: $*"; log "=== tm done ($(date '+%d.%m %H:%M')) without a result ==="; exit 0; }
mean2() { "$PY" -c "import sys;a,b=sys.argv[1:3];print('%.3f' % ((float(a) + float(b)) / 2) if a and b else '')" "$1" "$2" 2>/dev/null; }
jget() { "$PY" -c "import json,sys;d=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]);v=d.get(sys.argv[2]);print('' if v is None else v)" "$1" "$2" 2>/dev/null; }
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
log "=== tm start ($(date '+%d.%m %H:%M')): masks of the static query table; released $REF $REF_T10 / $REF_H8 at $REF_DQ dims and $REF_PQ postings per query; $(free_gb) GB free on / ==="
[ -f "$REL/$REF/static_query.json" ] || fail "$REL/$REF missing"
need_space || fail "not enough space on /"

# --- 0. unit tests
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 ORPHAN_GUARD_EXEMPT=1 timeout -k 30 900 "$PY" -m pytest -q tests/test_distill_static_mask.py -p no:cacheprovider > "$LOGS/tm_tests.log" 2>&1; rc=$?
log "  unit tests (tests/test_distill_static_mask.py): exit $rc: $(tail -n 1 "$LOGS/tm_tests.log" | cut -c1-160)"
[ $rc = 0 ] || fail "the tests of the mask tool fail (logs/tm_tests.log)"

# --- 1. the rare-token rows of every table
count() {  # count KEY FOLDER: the rare-token rows of a table -> $TM/count_KEY.json and a log line
    local key="$1" dir="$2"
    [ -f "$dir/static_query.json" ] || return 1
    wait_ram
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 timeout -k 30 900 "$PY" -m distill.static_mask --model "$dir" --mode count > "$TM/count_$key.json" 2> "$LOGS/tm_count_$key.log" \
        || { log "  count $key FAILED (logs/tm_count_$key.log): $(tail -n 1 "$LOGS/tm_count_$key.log" | cut -c1-200)"; rm -f "$TM/count_$key.json"; return 1; }
    log "  COUNT $key ($dir): tokens with a teacher-alone row at the build $(jget "$TM/count_$key.json" tokens_isolated_meta), rare-token rows found $(jget "$TM/count_$key.json" rare_token_rows) (rows with the <s> dim $(jget "$TM/count_$key.json" anchor_rows)) of $(jget "$TM/count_$key.json" token_rows) token rows; generic slots in them $(jget "$TM/count_$key.json" generic_slots_in_rare_rows) of $(jget "$TM/count_$key.json" active_slots) active slots; punctuation slots in the special rows $(jget "$TM/count_$key.json" junk_slots_in_special_rows); generic dims: $("$PY" -c "import json,sys;d=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]);print(', '.join('%s (%d rows)' % (g['token'], g['rows']) for g in d.get('generic_dims_text', [])) or 'none')" "$TM/count_$key.json" 2>/dev/null)"
}
log "=== tm step 1: the rare-token rows ==="
COUNTED=()
count released "$REL/$REF" && COUNTED+=("released=$REF")
for n in v1-phr2-k8 wide-phr2-k8; do count "$n" "$SM/$n" && COUNTED+=("$n=$n"); done
if [ -s "$T2/arms.tsv" ]; then
    while IFS=$'\t' read -r a n nq nall; do [ -n "$n" ] && count "$n" "$SM/$n" && COUNTED+=("$n=$n"); done < "$T2/arms.tsv"
fi

# --- 2. the base table
BASE_DIR="$REL/$REF"; BASE="$REF"; BASE_KEY="rel-mw020"; BASE_T10=$REF_T10; BASE_H8=$REF_H8; BASE_DQ=$REF_DQ; BASE_PQ=$REF_PQ
BEST=$(mean2 "$REF_T10" "$REF_H8"); WHY="the released table: no bank arm has a higher mean of tiny10 and heldout8 within $MAX_POSTINGS postings/query"
if [ -s "$T2/arms.tsv" ]; then
    while IFS=$'\t' read -r a n nq nall; do
        [ -n "$n" ] && [ -f "$SM/$n/static_query.json" ] || continue
        v=$(lbv "$(lab "$n")" tiny10); h=$(lbv "$(lab "$n")" heldout8); p=$(t2get "pq:$n"); d=$(t2get "dq:$n")
        [ -n "$v" ] && [ -n "$h" ] && [ "$(h8n "$n")" = 8 ] && [ -n "$p" ] && [ "$(gte "$MAX_POSTINGS" "$p")" = 1 ] || { log "  T-$a $n: not a base (tiny10 ${v:-?}, heldout8 ${h:-?} on $(h8n "$n") tasks, ${p:-?} postings/query)"; continue; }
        m=$(mean2 "$v" "$h"); log "  T-$a $n: $v / $h (mean $m) at $d dims and $p postings per query; best so far $BEST"
        if [ "$(gte "$m" "$BEST" 0.0005)" = 1 ]; then
            BEST=$m; BASE_DIR="$SM/$n"; BASE="$n"; BASE_KEY="$n"; BASE_T10=$v; BASE_H8=$h; BASE_DQ=$d; BASE_PQ=$p
            WHY="the table of the bank arm T-$a: the highest mean of tiny10 and heldout8 ($m; released $(mean2 "$REF_T10" "$REF_H8")) within $MAX_POSTINGS postings/query"
        fi
    done < "$T2/arms.tsv"
fi
log "=== tm step 2: base table $BASE ($BASE_T10 / $BASE_H8, $BASE_DQ dims and $BASE_PQ postings per query): $WHY ==="

# --- 3. the masked copies
log "=== tm step 3: masks of $BASE ==="
RESULTS=(); SEEN=""
for mode in iso eos both; do
    out="$BASE_KEY-mask-$mode"
    if [ ! -f "$SM/$out/static_query.json" ]; then
        wait_ram
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 timeout -k 30 900 "$PY" -m distill.static_mask --model "$BASE_DIR" --out "$SM/$out" --mode "$mode" > "$TM/mask_$out.json" 2> "$LOGS/tm_mask_$out.log" \
            && [ -f "$SM/$out/static_query.json" ] && [ ! -L "$SM/$out" ] || { log "  mask $out FAILED (logs/tm_mask_$out.log): $(tail -n 1 "$LOGS/tm_mask_$out.log" | cut -c1-200)"; continue; }
    fi
    n=$(jget "$TM/mask_$out.json" slots_dropped); iso=$(jget "$TM/mask_$out.json" generic_slots_in_rare_rows); eos=$(jget "$TM/mask_$out.json" junk_slots_in_special_rows)
    log "  $out: $n slots dropped of $(jget "$TM/mask_$out.json" active_slots) (generic slots of $(jget "$TM/mask_$out.json" rare_token_rows) rare-token rows: $iso; punctuation slots of the special rows: $eos; rows left empty: $(jget "$TM/mask_$out.json" rows_emptied))"
    [ "${n:-0}" -gt 0 ] || { log "  $out: nothing to drop; not measured"; RESULTS+=("$mode=$out=0=not measured: nothing to drop"); continue; }
    case " $SEEN " in *" $n "*) [ "$mode" = both ] && { log "  $out: the same slots as one of the masks above; not measured"; RESULTS+=("$mode=$out=$n=not measured: the same as one of the masks above"); continue; } ;; esac
    SEEN="$SEEN $n"
    cost "tm-$mode" "$out"
    ev "$out" tiny10
    h8t "$out" || log "  $out: heldout8 is not complete ($(h8n "$out") tasks)"
    v=$(t10 "$out"); h=$(lbv "$(lab "$out")" heldout8)
    log "  MASK RESULT $mode ($out, $n slots dropped): tiny10 ${v:-?} ($([ -n "$v" ] && fsub "$v" "$BASE_T10") against $BASE $BASE_T10), heldout8 ${h:-?} ($([ -n "$h" ] && fsub "$h" "$BASE_H8") against $BASE_H8), $(sget "dq:$out") dims/query and $(sget "pq:$out") postings/query (base $BASE_DQ / $BASE_PQ; limit $MAX_POSTINGS)"
    RESULTS+=("$mode=$out=$n=measured")
done

# --- 4. summary and commit
{
    echo "# tm (quantized regime, nDCG@10): masks of the static query table"; echo
    echo "Tokens seen in fewer than 3 queries of the build get their table row from the teacher run on the token alone (\`<s> t </s>\`). On that degenerate input the teacher answers with the same few dims for every token, with weights above those of the useful slots; the rows are found from the table itself (token rows with the \`<s>\` dim give the generic dims; a row with at least 3 of them is a rare-token row, \`distill/static_mask.py\`). The row of \`</s>\`, which is in every query, can also emit a punctuation dim, a constant of every query vector. Queries are encoded by the table, documents by the frozen full model (\`$FULL\`); limit $MAX_POSTINGS postings/query."; echo
    echo "## Rare-token rows"; echo
    echo "| table | tokens with a teacher-alone row at the build | rare-token rows found | token rows | generic slots in them | active slots | punctuation slots in the special rows | generic dims (rows) |"
    echo "|---|---:|---:|---:|---:|---:|---:|---|"
    for c in "${COUNTED[@]}"; do
        k=${c%%=*}; f="$TM/count_$k.json"
        echo "| \`${c#*=}\`$([ "$k" = released ] && echo " (released)") | $(jget "$f" tokens_isolated_meta) | $(jget "$f" rare_token_rows) | $(jget "$f" token_rows) | $(jget "$f" generic_slots_in_rare_rows) | $(jget "$f" active_slots) | $(jget "$f" junk_slots_in_special_rows) | $("$PY" -c "import json,sys;d=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]);print(', '.join('\`%s\` (%d)' % (g['token'], g['rows']) for g in d.get('generic_dims_text', [])) or '-')" "$f" 2>/dev/null) |"
    done
    echo; echo "## Masks of \`$BASE\`"; echo
    echo "Base: $WHY."; echo
    echo "| mask | table | slots dropped | tiny10 | vs the base | heldout8 | vs the base | dims/query | postings/query | note |"
    echo "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
    echo "| none (base) | \`$BASE\` | 0 | $BASE_T10 | reference | $BASE_H8 | reference | $BASE_DQ | $BASE_PQ | |"
    for r in "${RESULTS[@]}"; do
        IFS='=' read -r mode out n note <<< "$r"
        v=$(t10 "$out"); h=$(lbv "$(lab "$out")" heldout8)
        echo "| $mode | \`$out\` | $n | ${v:--} | $([ -n "$v" ] && fsub "$v" "$BASE_T10") | ${h:--} | $([ -n "$h" ] && fsub "$h" "$BASE_H8") | $(sget "dq:$out") | $(sget "pq:$out") | $([ "$note" = measured ] || echo "$note") |"
    done
    echo; echo "iso = the generic dims dropped from the rare-token rows; eos = the punctuation and special dims dropped from the rows of the special tokens; both = the two together. One run each, no training; the tables are in \`$SM\`. No package and no Sentence Transformers module were made."
} > "$SUM"
log "summary written to $SUM"
git add "$SUM" "$MAIN/queues/queue_m_tm.sh" distill/static_mask.py tests/test_distill_static_mask.py 2>/dev/null
[ -e "$TM" ] && git add "$TM" 2>/dev/null
for r in "${RESULTS[@]}"; do IFS='=' read -r mode out n note <<< "$r"; p="$REGIMES_ROOT/quantized/$(lab "$out")"; [ -e "$p" ] && git add "$p" 2>/dev/null; done
git commit -q -m "Add the tm results: masks of the static query table" 2>/dev/null && log "committed $(git log --oneline -1)"
log "=== tm done ($(date '+%d.%m %H:%M')): base $BASE; $(for r in "${RESULTS[@]}"; do IFS='=' read -r mode out n note <<< "$r"; echo -n "$mode $(t10 "$out") / $(lbv "$(lab "$out")" heldout8) ($n slots, $(sget "pq:$out") postings); "; done)base $BASE_T10 / $BASE_H8 ($BASE_PQ postings) ==="
exit 0
