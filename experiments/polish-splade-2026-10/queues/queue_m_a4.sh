#!/usr/bin/env bash
# Queue m, stage a4 (asked for by the user on 20.11; about 50 min + 45 min): the ALBERT distilled with the queries of
# the query bank (a3) read in the bias form of the released ALBERT.
#   a3 measured arm-hl-dqf-bank-s3n5kj-r2d3 in its first form within the limits, bias015 (64.35 / 43.05 / trec-covid
#   67.60 at 400.9 dims/doc, 138.1 dims/query, 16 557 postings/query); the released arm-hl-dqf-full-s3n5kj-r2d3 needed
#   bias020 (64.34 / 42.89 / 64.80 at 339.8 / 120.7 / 12 725), so the two were not compared at the same cost. Here the
#   new model gets the form bias020: its cost, tiny10, heldout8, trec-covid, then the model as the query encoder over
#   the index of the frozen full model (tiny10, heldout8; released 64.90 / 43.33).
# The form is a real copy (cp -rL, checked not to be a link); nothing is deleted; no package and no export.
# Always exits 0; a failure is logged as "A4 FAILED".
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
unset RESULTS_ROOT REGIMES_ROOT HOLDOUT_ROOT HOLDOUT2_ROOT
export QUEUE_TAG=a4 MIN_RAM_GB=6
export EXP_ROOT=experiments/polish-splade-small-2026-11
export WANDB_MODE=offline PYTHONUNBUFFERED=1
source scripts/queue_lib.sh
MAIN=experiments/polish-splade-2026-10
source "$MAIN/queues/arm_common.sh"
source "$MAIN/queues/release_common.sh"
guard_alive

fail() { log "  A4 FAILED: $*"; log "=== a4 done ($(date '+%d.%m %H:%M')) without a result ==="; exit 0; }
FULL=$(final_full); [ -n "$FULL" ] && [ -d "models/$FULL" ] || fail "no frozen full model in $FINAL_FULL_FILE"
FTAG=$(echo "$FULL" | sed -e 's/^arm-dense-kl-n5kj-mined-//' -e 's/-ens400-r2v12//')
R2=arm-hl-dqf-bank-s3n5kj-r2d3; NEW="$R2-bias020"; A3_PICK="$R2-bias015"
OLD=arm-hl-dqf-full-s3n5kj-r2d3-bias020
FORMS="$RESULTS_ROOT/a3/forms"; SUM="$RESULTS_ROOT/summary_a4.md"
MAX_POSTINGS=${MAX_POSTINGS:-16807}; MAX_DIMS=410
mkdir -p "$FORMS"
log "=== a4 start ($(date '+%d.%m %H:%M')): $R2 in the form bias020 of the released ALBERT ($OLD $(lbs "$OLD") / trec-covid $(tc "$OLD")); $(free_gb) GB free on / ==="
[ -s "models/$R2/model.safetensors" ] && [ ! -L "models/$R2" ] || fail "models/$R2 missing or a link"
need_space || fail "not enough space on /"

pq() { "$PY" -c "import json,sys;print('%.0f' % json.load(open(sys.argv[1]))['models'][sys.argv[2]]['postings_per_query'])" "$1" "$2" 2>/dev/null; }
qd() { "$PY" -c "import json,sys;print('%.1f' % json.load(open(sys.argv[1]))['models'][sys.argv[2]]['query_active_mean'])" "$1" "$2" 2>/dev/null; }
if [ ! -d "models/$NEW" ]; then
    cp -rL "models/$R2" "models/$NEW" && [ ! -L "models/$NEW" ] && "$PY" - "models/$NEW" 0.20 > "$LOGS/a4_bias_$NEW.log" 2>&1 <<'PYEOF' || fail "the form $NEW was not written (logs/a4_bias_$NEW.log); the partial copy is left in place"
import math, sys
from safetensors.torch import load_file, save_file
d = sys.argv[1] + "/model.safetensors"; thr = float(sys.argv[2])
t = load_file(d); b = math.exp(thr) - 1.0; n = 0
for base in ("lm_head.bias", "predictions.bias"):
    if base in t:
        shifted = t[base] - b
        t[base] = shifted; t[base.replace(".bias", ".decoder.bias")] = shifted.clone(); n += 1
        print(base, "and its decoder copy shifted by", -b)
assert n, "no MLM head bias tensor found"
save_file(t, d, metadata={"format": "pt"})
PYEOF
    log "$NEW written (head bias shifted by -(e^0.20 - 1); a real copy of models/$R2)"
fi
[ ! -L "models/$NEW" ] || fail "models/$NEW is a link"
sparsity "$NEW" "models/$NEW"
index_cost "$FORMS/$NEW.json" "$NEW"
log "  $NEW: $(dims "$NEW") dims/doc, $(qd "$FORMS/$NEW.json" "$NEW") dims/query, $(pq "$FORMS/$NEW.json" "$NEW") postings/query (released $OLD: $(dims "$OLD") / $(qd "$FORMS/$OLD.json" "$OLD") / $(pq "$FORMS/$OLD.json" "$OLD"))"
fix8() {  # fix8 LABEL MODEL_DIR [QUERY_MODEL]: when heldout8 came back with 7 tasks (fiqa-pl failed), run fiqa-pl alone and fold it in
    local label="$1" n; n=$(regime_mean "$REGIMES_ROOT/quantized/$label/heldout8.json" 2>/dev/null | awk '{print $2}')
    [ "$n" = 7 ] || return 0
    log "  $label: heldout8 has 7 tasks; fiqa-pl alone"
    { if [ -n "${3:-}" ]; then PIRB_QUERY_MODEL="$3" regime quantized "$label" "$2" heldout8_fiqa 16; else regime quantized "$label" "$2" heldout8_fiqa 16; fi; } && "$PY" scripts/merge_regime_task.py --into "$REGIMES_ROOT/quantized/$label/heldout8.json" \
        --from "$REGIMES_ROOT/quantized/$label/heldout8_fiqa.json" --n-tasks 8 | while read -r l; do log "  $l"; done
}
regime quantized "$NEW" "models/$NEW" tiny10 16
regime quantized "$NEW" "models/$NEW" heldout8 16; fix8 "$NEW" "models/$NEW"
regime quantized "$NEW" "models/$NEW" heldout2_treccovid 8
mean2() { "$PY" -c "import sys;a,b=sys.argv[1:3];print('%.3f' % ((float(a) + float(b)) / 2) if a and b else '')" "$1" "$2" 2>/dev/null; }
dif() { "$PY" -c "import sys;print('%+.3f' % (float(sys.argv[1]) - float(sys.argv[2])))" "$1" "$2" 2>/dev/null; }
MN=$(mean2 "$(lbv "$NEW" tiny10)" "$(lbv "$NEW" heldout8)"); MO=$(mean2 "$(lbv "$OLD" tiny10)" "$(lbv "$OLD" heldout8)")
VERDICT="not comparable (a result is missing)"
if [ -n "$MN" ] && [ -n "$MO" ]; then
    if [ "$(gte "$MN" "$MO" 0.0005)" = 1 ]; then VERDICT="in the same form bias020 the ALBERT with the bank queries is better on the mean of tiny10 and heldout8 ($MN against $MO, $(dif "$MN" "$MO"))"
    else VERDICT="in the same form bias020 the ALBERT with the bank queries is not better on the mean of tiny10 and heldout8 ($MN against $MO, $(dif "$MN" "$MO"))"; fi
fi
log "  A4 RESULT (symmetric): new \`$NEW\` $(lbs "$NEW") / trec-covid $(tc "$NEW") at $(dims "$NEW") dims/doc, $(qd "$FORMS/$NEW.json" "$NEW") dims/query, $(pq "$FORMS/$NEW.json" "$NEW") postings/query; released \`$OLD\` $(lbs "$OLD") / trec-covid $(tc "$OLD") at $(dims "$OLD") / $(qd "$FORMS/$OLD.json" "$OLD") / $(pq "$FORMS/$OLD.json" "$OLD"); the form of a3 \`$A3_PICK\` $(lbs "$A3_PICK") / $(tc "$A3_PICK"). $VERDICT"
PIRB_QUERY_MODEL="models/$NEW" regime quantized "asym-$FTAG-q-$NEW" "models/$FULL" tiny10 16
PIRB_QUERY_MODEL="models/$NEW" regime quantized "asym-$FTAG-q-$NEW" "models/$FULL" heldout8 16; fix8 "asym-$FTAG-q-$NEW" "models/$FULL" "models/$NEW"
AN=$(mean2 "$(lbv "asym-$FTAG-q-$NEW" tiny10)" "$(lbv "asym-$FTAG-q-$NEW" heldout8)"); AO=$(mean2 "$(lbv "asym-$FTAG-q-$OLD" tiny10)" "$(lbv "asym-$FTAG-q-$OLD" heldout8)")
[ -n "$AN" ] && [ -n "$AO" ] && VERDICT="$VERDICT; as the query encoder over the full model $AN against $AO ($(dif "$AN" "$AO"))"
log "  A4 RESULT (query encoder over $FULL): new $(lbs "asym-$FTAG-q-$NEW"), released $(lbs "asym-$FTAG-q-$OLD"), the form of a3 $(lbs "asym-$FTAG-q-$A3_PICK")"
v() { local x; x=$(lbv "$1" "$2"); echo "${x:--}"; }
row() { echo "| $1 | \`$2\` | $(v "$2" tiny10) | $(v "$2" heldout8) | $(v "$2" heldout2_treccovid) | $(v "asym-$FTAG-q-$2" tiny10) | $(v "asym-$FTAG-q-$2" heldout8) | $(dims "$2") | $(qd "$FORMS/$2.json" "$2") | $(pq "$FORMS/$2.json" "$2") |"; }
{
    echo "# a4 (quantized regime, nDCG@10): the ALBERT with the bank queries in the bias form of the released ALBERT"; echo
    echo "Stage a3 read \`$R2\` in its first form within the limits (bias015), a denser form than the bias020 of the released model. Here the same weights are read in bias020. asym = the model as the query encoder over the index of the frozen full model (\`$FULL\`). One seed each; the seed noise of the ranking recipe is 0.13-0.2."; echo
    echo "**Reading:** $VERDICT."; echo
    echo "| model | form | tiny10 | heldout8 | trec-covid | asym tiny10 | asym heldout8 | dims/doc | dims/query | postings/query |"
    echo "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    row "with the bank queries, bias020 (a4)" "$NEW"
    row "released ALBERT, bias020 (a1)" "$OLD"
    row "with the bank queries, bias015 (a3)" "$A3_PICK"
    echo; echo "No package and no export were made."
} > "$SUM"
log "summary written to $SUM"
git add "$SUM" "$MAIN/queues/queue_m_a4.sh" "$FORMS/$NEW.json" 2>/dev/null
for m in "$NEW" "asym-$FTAG-q-$NEW"; do for p in "$REGIMES_ROOT/quantized/$m" "$RESULTS_ROOT/sparsity/$m.json"; do [ -e "$p" ] && git add "$p" 2>/dev/null; done; done
git commit -q -m "Add the a4 results: the ALBERT with the bank queries in the bias form of the released ALBERT" 2>/dev/null && log "committed $(git log --oneline -1)"
log "=== a4 done ($(date '+%d.%m %H:%M')): $VERDICT ==="
exit 0
