#!/usr/bin/env bash
# Queue m, stage a3 (asked for by the user on 19.11; about 3.5 h of training + 2 h of measurement): the two ranking
# stages of the released ALBERT repeated from the student that was distilled with the queries of the query bank (a2).
#   Why: a2 read the two distillations right after the distillation (tiny10 63.98 against 64.11, inside the seed noise);
#   the ranking stages move tiny10 by as much, so only the finished model answers whether the bank queries help.
#   Recipe: stage 3 (the n5 + kj rows, stage3_hl_dqf_bank_n5kj_ens400.yaml) from models/kd-...-full-bank-v1, then
#   round 2 on the dose3 rows (stage3_hl_dqf_bank_r2_dose3.yaml). Configs and row files of the released lineage
#   (arm-hl-dqf-full-s3n5kj, -r2d3), only the start model differs; the rows were mined by the full model, not by ALBERT.
#   Reading: as for the released model, the first bias form on the grid of 0.05 within <= 410 dims/doc and <= 16 807
#   postings/query: tiny10 of stage 3; tiny10, heldout8, trec-covid of round 2 and round 2 as the query encoder over the
#   index of the frozen full model (tiny10, heldout8). Against the released arm-hl-dqf-full-s3n5kj-r2d3-bias020
#   (64.34 / 42.89 / trec-covid 64.80; as the query encoder 64.90 / 43.33). Rule: the higher mean of tiny10 and
#   heldout8, any margin; the decision belongs to the user.
# Bias forms are real copies (cp -rL, checked not to be links); nothing is deleted; no package and no export.
# Always exits 0; a failure is logged as "A3 FAILED".
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
unset RESULTS_ROOT REGIMES_ROOT HOLDOUT_ROOT HOLDOUT2_ROOT
export QUEUE_TAG=a3 MIN_RAM_GB=6
export EXP_ROOT=experiments/polish-splade-small-2026-11
export WANDB_MODE=offline PYTHONUNBUFFERED=1
export TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-21600}
source scripts/queue_lib.sh
MAIN=experiments/polish-splade-2026-10
source "$MAIN/queues/arm_common.sh"
source "$MAIN/queues/release_common.sh"
guard_alive

fail() { log "  A3 FAILED: $*"; log "=== a3 done ($(date '+%d.%m %H:%M')) without a result ==="; exit 0; }
C="$EXP_ROOT/configs/3060"
FULL=$(final_full); [ -n "$FULL" ] && [ -d "models/$FULL" ] || fail "no frozen full model in $FINAL_FULL_FILE"
FTAG=$(echo "$FULL" | sed -e 's/^arm-dense-kl-n5kj-mined-//' -e 's/-ens400-r2v12//')
KD2=kd-b4-l0125-f1536-hl-r256-w-dqf-full-bank-v1         # the distillation of a2
S3=arm-hl-dqf-bank-s3n5kj; R2=$S3-r2d3                   # the new stage 3 and round 2
OLD_S3_PICK=arm-hl-dqf-full-s3n5kj-bias015; OLD_PICK=arm-hl-dqf-full-s3n5kj-r2d3-bias020   # the released lineage, measured forms
A3="$RESULTS_ROOT/a3"; FORMS="$A3/forms"; SUM="$RESULTS_ROOT/summary_a3.md"
MAX_POSTINGS=${MAX_POSTINGS:-16807}; MAX_DIMS=410
mkdir -p "$A3" "$FORMS"
mlbv() { regime_mean "$MAIN/results-regimes/quantized/$1/$2.json" 2>/dev/null | awk '{print $1}'; }   # the full models live in the main series
log "=== a3 start ($(date '+%d.%m %H:%M')): the ranking stages of the released ALBERT from $KD2; released $OLD_PICK $(lbs "$OLD_PICK") / trec-covid $(tc "$OLD_PICK"), as the query encoder $(lbs "asym-$FTAG-q-$OLD_PICK"); $(free_gb) GB free on /, $(df -BG --output=avail runs/ | tail -1 | tr -dc '0-9') GB under runs/ ==="
for f in "models/$KD2/model.safetensors" datasets/arms/n5-plus-kj-tens400.jsonl datasets/arms/n5-plus-kj-mined-dose3.jsonl \
         "$C/stage3_hl_dqf_bank_n5kj_ens400.yaml" "$C/stage3_hl_dqf_bank_r2_dose3.yaml" scripts/merge_regime_task.py; do
    [ -s "$f" ] || fail "$f missing"
done
[ ! -L "models/$KD2" ] || fail "models/$KD2 is a link"
need_space || fail "not enough space on /"
[ "$(df -BG --output=avail runs/ | tail -1 | tr -dc '0-9')" -ge 3 ] || fail "less than 3 GB under runs/"

pq() { "$PY" -c "import json,sys;print('%.0f' % json.load(open(sys.argv[1]))['models'][sys.argv[2]]['postings_per_query'])" "$1" "$2" 2>/dev/null; }
qd() { "$PY" -c "import json,sys;print('%.1f' % json.load(open(sys.argv[1]))['models'][sys.argv[2]]['query_active_mean'])" "$1" "$2" 2>/dev/null; }
breal() {  # breal MODEL OUT THRESHOLD: models/OUT = a real copy of models/MODEL with the MLM head bias (and its decoder copy) shifted by -(e^THRESHOLD - 1)
    local src="models/$1" out="$2" thr="$3"
    [ -d "models/$out" ] && [ ! -L "models/$out" ] && return 0
    [ -d "$src" ] || { log "$out: $src missing"; return 1; }
    need_space || return 1
    if cp -rL "$src" "models/$out" && [ ! -L "models/$out" ] && "$PY" - "models/$out" "$thr" > "$LOGS/a3_bias_$out.log" 2>&1 <<'PYEOF'
import math, sys
from safetensors.torch import load_file, save_file
d = sys.argv[1] + "/model.safetensors"; thr = float(sys.argv[2])
t = load_file(d); b = math.exp(thr) - 1.0; n = 0
for base in ("lm_head.bias", "predictions.bias"):
    if base in t:
        shifted = t[base] - b
        t[base] = shifted; t[base.replace(".bias", ".decoder.bias")] = shifted.clone(); n += 1
        print(base, "and its decoder copy shifted by", -b)
assert n, "no MLM head bias tensor found: " + ", ".join(k for k in t if "bias" in k and ("head" in k or "pred" in k or "decoder" in k))
save_file(t, d, metadata={"format": "pt"})
PYEOF
    then log "$out written (head bias shifted by -(e^$thr - 1); a real copy of $src)"
    else log "$out FAILED (logs/a3_bias_$out.log); the partial copy models/$out is left in place"; return 1; fi
}
try_form() {  # try_form LABEL: 0 when LABEL is within both limits, 1 when not, 2 when it could not be measured
    local f="$1" p
    sparsity "$f" "models/$f"
    [ -n "$(dims "$f")" ] || { log "  $f: no sparsity"; return 2; }
    [ "$(gte "$MAX_DIMS" "$(dims "$f")")" = 1 ] || { log "  $f: $(dims "$f") dims/doc, above $MAX_DIMS"; return 1; }
    index_cost "$FORMS/$f.json" "$f"
    p=$(pq "$FORMS/$f.json" "$f")
    [ -n "$p" ] || { log "  $f: no index cost"; return 2; }
    log "  $f: $(dims "$f") dims/doc, $(qd "$FORMS/$f.json" "$f") dims/query, $p postings/query (limits $MAX_DIMS and $MAX_POSTINGS)"
    [ "$(gte "$MAX_POSTINGS" "$p")" = 1 ]
}
form05() {  # form05 MODEL: PICK = the first form within both limits on the grid of 0.05 (the rule of the released ALBERT)
    local m="$1" t rc; PICK=""
    try_form "$m"; rc=$?; [ $rc = 0 ] && { PICK="$m"; return 0; }; [ $rc = 2 ] && return 1
    for t in 005 010 015 020 025 030 035 040 045 050; do
        breal "$m" "$m-bias$t" "0.${t#0}" || return 1
        try_form "$m-bias$t"; rc=$?; [ $rc = 2 ] && return 1
        [ $rc = 0 ] && { PICK="$m-bias$t"; return 0; }
    done
    log "  $m: no bias form within both limits up to 0.50"; return 1
}
fix8() {  # fix8 LABEL: when heldout8 came back with 7 tasks (fiqa-pl failed), run fiqa-pl alone and fold it in
    local label="$1" n; n=$(regime_mean "$REGIMES_ROOT/quantized/$label/heldout8.json" 2>/dev/null | awk '{print $2}')
    [ "$n" = 7 ] || return 0
    log "  $label: heldout8 has 7 tasks; fiqa-pl alone"
    regime quantized "$label" "models/$label" heldout8_fiqa 16 && "$PY" scripts/merge_regime_task.py --into "$REGIMES_ROOT/quantized/$label/heldout8.json" \
        --from "$REGIMES_ROOT/quantized/$label/heldout8_fiqa.json" --n-tasks 8 | while read -r l; do log "  $l"; done
}
mean2() { "$PY" -c "import sys;a,b=sys.argv[1:3];print('%.3f' % ((float(a) + float(b)) / 2) if a and b else '')" "$1" "$2" 2>/dev/null; }

# --- 1. stage 3
log "=== a3 step 1: stage 3 on the n5 + kj rows from $KD2 ==="
train "${S3#arm-}" "$C/stage3_hl_dqf_bank_n5kj_ens400.yaml"
[ -d "models/$S3" ] && [ -s "models/$S3/model.safetensors" ] || fail "stage 3 gave no model (logs/arm_${S3#arm-}.log): $(tail -n 1 "$LOGS/arm_${S3#arm-}.log" 2>/dev/null | cut -c1-200)"
form05 "$S3"; S3_PICK="$PICK"
[ -n "$S3_PICK" ] && regime quantized "$S3_PICK" "models/$S3_PICK" tiny10 16
log "  stage 3: new ${S3_PICK:-no form} tiny10 $([ -n "$S3_PICK" ] && lbv "$S3_PICK" tiny10) at $([ -n "$S3_PICK" ] && dims "$S3_PICK") dims/doc ($(dims "$S3") unbiased); released lineage $OLD_S3_PICK tiny10 $(lbv "$OLD_S3_PICK" tiny10) at $(dims "$OLD_S3_PICK")"

# --- 2. round 2
log "=== a3 step 2: round 2 on the dose3 rows from $S3 ==="
train "${R2#arm-}" "$C/stage3_hl_dqf_bank_r2_dose3.yaml"
[ -d "models/$R2" ] && [ -s "models/$R2/model.safetensors" ] || fail "round 2 gave no model (logs/arm_${R2#arm-}.log): $(tail -n 1 "$LOGS/arm_${R2#arm-}.log" 2>/dev/null | cut -c1-200)"
form05 "$R2"; NEW_PICK="$PICK"
[ -n "$NEW_PICK" ] || fail "round 2 has no form within the limits"

# --- 3. the reading
log "=== a3 step 3: $NEW_PICK on tiny10, heldout8, trec-covid and as the query encoder over $FULL ==="
regime quantized "$NEW_PICK" "models/$NEW_PICK" tiny10 16
regime quantized "$NEW_PICK" "models/$NEW_PICK" heldout8 16; fix8 "$NEW_PICK"
log "  $NEW_PICK: $(lbs "$NEW_PICK") at $(dims "$NEW_PICK") dims/doc; released $OLD_PICK: $(lbs "$OLD_PICK") at $(dims "$OLD_PICK")"
regime quantized "$NEW_PICK" "models/$NEW_PICK" heldout2_treccovid 8; log "  $NEW_PICK trec-covid $(tc "$NEW_PICK") (released $(tc "$OLD_PICK"))"
PIRB_QUERY_MODEL="models/$NEW_PICK" regime quantized "asym-$FTAG-q-$NEW_PICK" "models/$FULL" tiny10 16
PIRB_QUERY_MODEL="models/$NEW_PICK" regime quantized "asym-$FTAG-q-$NEW_PICK" "models/$FULL" heldout8 16
log "  $NEW_PICK as the query encoder over the index of $FULL: $(lbs "asym-$FTAG-q-$NEW_PICK") (released $(lbs "asym-$FTAG-q-$OLD_PICK"); full model $(mlbv "$FULL" tiny10) / $(mlbv "$FULL" heldout8))"
try_form "$OLD_PICK" > /dev/null 2>&1                    # the cost of the released form, measured by the same tool

MN=$(mean2 "$(lbv "$NEW_PICK" tiny10)" "$(lbv "$NEW_PICK" heldout8)"); MO=$(mean2 "$(lbv "$OLD_PICK" tiny10)" "$(lbv "$OLD_PICK" heldout8)")
AN=$(mean2 "$(lbv "asym-$FTAG-q-$NEW_PICK" tiny10)" "$(lbv "asym-$FTAG-q-$NEW_PICK" heldout8)"); AO=$(mean2 "$(lbv "asym-$FTAG-q-$OLD_PICK" tiny10)" "$(lbv "asym-$FTAG-q-$OLD_PICK" heldout8)")
dif() { "$PY" -c "import sys;print('%+.3f' % (float(sys.argv[1]) - float(sys.argv[2])))" "$1" "$2" 2>/dev/null; }
VERDICT="not comparable (a result is missing)"
if [ -n "$MN" ] && [ -n "$MO" ]; then
    if [ "$(gte "$MN" "$MO" 0.0005)" = 1 ]; then VERDICT="THE ALBERT WITH THE BANK QUERIES IS BETTER on the mean of tiny10 and heldout8 within the limits ($MN against $MO, $(dif "$MN" "$MO")); the decision belongs to the user"
    else VERDICT="the ALBERT with the bank queries is not better on the mean of tiny10 and heldout8 within the limits ($MN against $MO, $(dif "$MN" "$MO"))"; fi
    [ -n "$AN" ] && [ -n "$AO" ] && VERDICT="$VERDICT; as the query encoder over the full model $AN against $AO ($(dif "$AN" "$AO"))"
fi
line() { echo "\`$1\` $(lbs "$1") / trec-covid $(tc "$1"), as the query encoder $(lbs "asym-$FTAG-q-$1"), at $(dims "$1") dims/doc, $(qd "$FORMS/$1.json" "$1") dims/query, $(pq "$FORMS/$1.json" "$1") postings/query"; }
log "  A3 RESULT: new $(line "$NEW_PICK"); released $(line "$OLD_PICK"). $VERDICT"

# --- 4. summary and commit
v() { local x; x=$(lbv "$1" "$2"); echo "${x:--}"; }
row() {  # row NAME LABEL
    echo "| $1 | \`$2\` | $(v "$2" tiny10) | $(v "$2" heldout8) | $(v "$2" heldout2_treccovid) | $(v "asym-$FTAG-q-$2" tiny10) | $(v "asym-$FTAG-q-$2" heldout8) | $(dims "$2") | $(qd "$FORMS/$2.json" "$2") | $(pq "$FORMS/$2.json" "$2") |"
}
tt() { awk -F'\t' -v k="train:$1" '$1==k && $2=="ok" {v=$4} END {print v}' "$STATE"; }
{
    echo "# a3 (quantized regime, nDCG@10): the ranking stages of the ALBERT distilled with the queries of the query bank"; echo
    echo "The two ranking stages of the released ALBERT repeated from \`$KD2\` (the distillation of a1 with 851 610 queries of the query bank added, queue a2): stage 3 on the n5 + kj rows, then round 2 on the dose3 rows. Configs and row files of the released lineage, only the start model differs. Every model is read in its first bias form on the grid of 0.05 with at most $MAX_DIMS dims/doc and at most $MAX_POSTINGS postings/query. asym = the model as the query encoder over the index of the frozen full model (\`$FULL\`, symmetric $(mlbv "$FULL" tiny10) / $(mlbv "$FULL" heldout8)). One seed each; the seed noise of the ranking recipe is 0.13-0.2."; echo
    echo "**Reading:** $VERDICT."; echo
    echo "| model | form | tiny10 | heldout8 | trec-covid | asym tiny10 | asym heldout8 | dims/doc | dims/query | postings/query |"
    echo "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    row "with the bank queries, round 2 (a3)" "$NEW_PICK"
    row "released ALBERT, round 2 (a1)" "$OLD_PICK"
    [ -n "$S3_PICK" ] && row "with the bank queries, stage 3 (a3)" "$S3_PICK"
    row "released lineage, stage 3 (a1)" "$OLD_S3_PICK"
    echo; echo "After the distillation alone (a2, tiny10 within the limits): with the bank queries 63.98, without 64.11. Training time: stage 3 $(tt "$S3"), round 2 $(tt "$R2") (released lineage: 3175s and 9305s). No package and no export were made."
} > "$SUM"
log "summary written to $SUM"
git add "$SUM" "$MAIN/queues/queue_m_a3.sh" "$C/stage3_hl_dqf_bank_n5kj_ens400.yaml" "$C/stage3_hl_dqf_bank_r2_dose3.yaml" 2>/dev/null
[ -e "$A3" ] && git add "$A3" 2>/dev/null
for m in "$S3" "$S3_PICK" "$R2" "$NEW_PICK" "asym-$FTAG-q-$NEW_PICK"; do [ -n "$m" ] || continue; for p in "$REGIMES_ROOT/quantized/$m" "$RESULTS_ROOT/sparsity/$m.json"; do [ -e "$p" ] && git add "$p" 2>/dev/null; done; done
git add "$RESULTS_ROOT"/sparsity/"$S3"-bias*.json "$RESULTS_ROOT"/sparsity/"$R2"-bias*.json 2>/dev/null
git commit -q -m "Add the a3 results: the ranking stages of the ALBERT distilled with the queries of the query bank" 2>/dev/null && log "committed $(git log --oneline -1)"
log "=== a3 done ($(date '+%d.%m %H:%M')): $VERDICT ==="
exit 0
