#!/usr/bin/env bash
# Queue m, stage a2 (the plan of 18.11, point 1b; about 5-5.5 h of distillation + 1 h of measurement): the ALBERT
# student (50 M) distilled once more with the queries of the query bank, read after the distillation alone.
#   Recipe: the distillation of queue a1 unchanged. Student models/students/b4-l0125-f1536-hl-r256-w-dqf (cut from the
#   raw weights of the frozen full model), teacher the same raw weights (models/soup-v20-dqf), token KL x 0.3 + pooled
#   MSE, one epoch, lr 5e-5, warmup 300, linear, fp16, 256 tokens, batch 16, seed 42.
#   Texts: all of kd_v1 (1 905 058 passages + 359 618 queries) + the queries of the better table arm of 0b (T-v1 or
#   T-wide: the higher mean of tiny10 and heldout8 of its table) that kd_v1 does not have yet. A2_ARM=v1|wide overrides
#   the choice; when no table arm has a result, kd-queries-v1 is taken (the base sample, wide is its superset).
#   Reading: tiny10 of the first bias form within the limits (<= 410 dims/doc and <= 16 807 postings/query; steps of
#   0.05, then steps of 0.01 inside the last step), tiny10 without a bias shift, fidelity to the teacher apart for
#   queries and passages. The same reading for the ALBERT after the distillation of a1 alone (64.03 without a bias
#   shift; not measured within the limits before). No ranking rounds; the decision belongs to the user.
# Bias forms are real copies (cp -rL, checked not to be links); nothing is deleted. Always exits 0 (the faq20 arm
# behind it does not depend on it); a failure is logged as "A2 FAILED".
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
unset RESULTS_ROOT REGIMES_ROOT HOLDOUT_ROOT HOLDOUT2_ROOT
export QUEUE_TAG=a2 MIN_RAM_GB=6
export EXP_ROOT=experiments/polish-splade-small-2026-11
export WANDB_MODE=offline PYTHONUNBUFFERED=1
export KD_TIMEOUT=${KD_TIMEOUT:-50400}
source scripts/queue_lib.sh
MAIN=experiments/polish-splade-2026-10
source "$MAIN/queues/arm_common.sh"
source "$MAIN/queues/release_common.sh"
guard_alive

fail() { log "  A2 FAILED: $*"; log "=== a2 done ($(date '+%d.%m %H:%M')) without a result ==="; exit 0; }
CORPUS=datasets/kd/kd_v1.jsonl
FULL=$(final_full); [ -n "$FULL" ] && [ -d "models/$FULL" ] || fail "no frozen full model in $FINAL_FULL_FILE"
RAW=${FULL%-bias[0-9][0-9][0-9]}
TEACHER="models/$RAW"                                    # read by fidelity() of queue_lib.sh
ST=b4-l0125-f1536-hl-r256-w-dqf; KD=kd-$ST-full          # the student of a1 and its distillation on kd_v1 alone
A2="$RESULTS_ROOT/a2"; FORMS="$A2/forms"; SUM="$RESULTS_ROOT/summary_a2.md"
T2R="$RESULTS_ROOT/static-$FULL/t2"
BANK="${T2_BANK:-/media/jsowa/6aaaf1ac-2d6f-44c6-9a39-a59761abdadf/work/kitchen-data/query-bank-v1/samples}"
MAX_POSTINGS=${MAX_POSTINGS:-16807}; MAX_DIMS=410
A1_SECONDS=14359; A1_STEPS=141543                        # the distillation of a1 on kd_v1 (queue state)
mkdir -p "$A2" "$FORMS" "$RESULTS_ROOT/fidelity" cache/static_bank
log "=== a2 start ($(date '+%d.%m %H:%M')): the ALBERT distillation of a1 with the queries of the query bank; teacher $TEACHER; $(free_gb) GB free on /, $(df -BG --output=avail runs/ | tail -1 | tr -dc '0-9') GB under runs/ ==="
for f in "$TEACHER/model.safetensors" "$CORPUS" "models/students/$ST/model.safetensors" "models/$KD/model.safetensors" scripts/bank_query_corpus.py; do
    [ -s "$f" ] || fail "$f missing"
done
need_space || fail "not enough space on /"
[ "$(df -BG --output=avail runs/ | tail -1 | tr -dc '0-9')" -ge 3 ] || fail "less than 3 GB under runs/ (the checkpoints of the distillation)"

# --- 0. the arm of the query bank
arm_score() {  # arm_score ARM: "MEAN TINY10 HELDOUT8 TABLE" of the measured table of that arm of queue t2
    local n v h
    n=$(awk -F'\t' -v a="$1" '$1==a {v=$2} END {print v}' "$T2R/arms.tsv" 2>/dev/null); [ -n "$n" ] || return 1
    v=$(lbv "asym-$FULL-q-staticbank-$n" tiny10); h=$(lbv "asym-$FULL-q-staticbank-$n" heldout8)
    [ -n "$v" ] && [ -n "$h" ] || return 1
    echo "$("$PY" -c "import sys;print('%.3f' % ((float(sys.argv[1]) + float(sys.argv[2])) / 2))" "$v" "$h") $v $h $n"
}
ARM="${A2_ARM:-}"; WHY="set by A2_ARM"
if [ -z "$ARM" ]; then
    SV=$(arm_score v1); SW=$(arm_score wide)
    if [ -n "$SV" ] && [ -n "$SW" ]; then
        if [ "$(gte "${SW%% *}" "${SV%% *}" 0.0005)" = 1 ]; then ARM=wide; else ARM=v1; fi
        WHY="the higher mean of tiny10 and heldout8 of its static table (mean tiny10 heldout8 table): T-v1 $SV; T-wide $SW"
    elif [ -n "$SV" ]; then ARM=v1; WHY="only T-v1 has a measured table ($SV)"
    elif [ -n "$SW" ]; then ARM=wide; WHY="only T-wide has a measured table ($SW)"
    else ARM=v1; WHY="NO TABLE ARM OF 0b HAS A RESULT: kd-queries-v1 by default (the base sample; wide is its superset)"; fi
fi
case "$ARM" in
    v1)   QSRC="$BANK/kd-queries-v1.jsonl" ;;
    wide) QSRC="$BANK/kd-queries-v1-wide.jsonl" ;;
    *)    fail "unknown arm $ARM" ;;
esac
[ -s "$QSRC" ] || fail "$QSRC missing"
log "  queries of the query bank: arm $ARM ($(basename "$QSRC")): $WHY"

# --- 1. the queries of that arm that kd_v1 does not have
QF="cache/static_bank/a2-queries-$ARM.jsonl"
if [ ! -s "$QF" ] || [ ! -s "$QF.stats.json" ]; then
    wait_ram
    ORPHAN_GUARD_EXEMPT=1 timeout -k 30 3600 "$PY" - "$CORPUS" "$QSRC" "$QF" > "$LOGS/a2_queries_$ARM.log" 2>&1 <<'PYEOF' || fail "the query file was not built (logs/a2_queries_$ARM.log): $(tail -n 1 "$LOGS/a2_queries_$ARM.log" | cut -c1-200)"
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from bank_query_corpus import PASSAGE_MARK, QUERY_MARK, norm

kd, bank, out = (Path(p) for p in sys.argv[1:4])
have, passages, kd_queries, kd_lines = set(), 0, 0, 0
with kd.open(encoding="utf-8") as handle:
    for line in handle:
        kd_lines += 1
        if QUERY_MARK in line:
            text = json.loads(line).get("text")
            if isinstance(text, str) and text.strip():
                have.add(norm(text))
                kd_queries += 1
        elif PASSAGE_MARK in line:
            passages += 1
seen, lines, in_kd, written = set(), 0, 0, 0
tmp = out.with_suffix(out.suffix + ".tmp")
with bank.open(encoding="utf-8") as handle, tmp.open("w", encoding="utf-8") as dst:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        text = row.get("text")
        if row.get("kind", "query") != "query" or not isinstance(text, str) or not text.strip():
            continue
        lines += 1
        key = norm(text)
        if key in have:
            in_kd += 1
            continue
        if key in seen:
            continue
        seen.add(key)
        dst.write(json.dumps({"text": text, "kind": "query", "source": "query-bank-v1"}, ensure_ascii=False) + "\n")
        written += 1
tmp.replace(out)
stats = {"kd": str(kd), "bank": str(bank), "out": str(out), "kd_lines": kd_lines, "kd_passages": passages, "kd_queries": kd_queries,
         "bank_queries": lines, "bank_queries_in_kd": in_kd, "queries_written": written, "texts": kd_lines + written}
Path(str(out) + ".stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(stats))
PYEOF
fi
qstat() { "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$QF.stats.json" "$1" 2>/dev/null; }
NTEXT=$(qstat texts); NNEW=$(qstat queries_written)
[ -n "$NTEXT" ] && [ "${NNEW:-0}" -gt 0 ] || fail "no new queries in $QF"
EST=$("$PY" -c "import sys;n=int(sys.argv[1]);a=int(sys.argv[2]);print(int(a + (n + 15) // 16 * 0.045))" "$NNEW" "$A1_SECONDS")
log "  TEXTS: $NTEXT = kd_v1 $(qstat kd_lines) ($(qstat kd_passages) passages + $(qstat kd_queries) queries) + $NNEW queries of $(basename "$QSRC") that kd_v1 does not have ($(qstat bank_queries_in_kd) of its $(qstat bank_queries) are in kd_v1 already)"
log "  ESTIMATE: $(( (NTEXT + 15) / 16 )) steps; about $((EST / 60)) min of distillation (a1: $A1_SECONDS s for the $A1_STEPS steps of kd_v1; the batches are length-bucketed, so the added ones hold short queries only: 0.045 s per step assumed), then about 1 h of measurement"

# --- 2. the distillation
KD2=kd-$ST-full-bank-$ARM
log "=== a2 step 2: the distillation of $ST on kd_v1 + the bank queries ($KD2) ==="
KD_COMMON=(--teacher "$TEACHER" --corpus "$CORPUS" "$QF" --max-seq-length 256 --batch-size 16
           --lr 5e-5 --warmup-steps 300 --schedule linear --epochs 1 --precision fp16 --head-chunk 64
           --save-every 3000 --keep-last 1 --fidelity-texts "$CORPUS" --fidelity-n 256 --log-every 50)
KD_LOSS=(--token-loss kl --token-weight 0.3 --temperature 2.0 --top-k 128 --pooled-loss mse --pooled-weight 1.0)
kd "${KD2#kd-}" "models/students/$ST" "${KD_COMMON[@]}" "${KD_LOSS[@]}" --seed 42
[ -d "models/$KD2" ] && [ ! -L "models/$KD2" ] && [ -s "models/$KD2/model.safetensors" ] || fail "no distilled student (logs/kd_${KD2#kd-}.log): $(tail -n 1 "$LOGS/kd_${KD2#kd-}.log" 2>/dev/null | cut -c1-200)"
log "  texts the trainer read: $("$PY" -c "import json;d=json.load(open('runs/$KD2/kd_summary.json'));print('steps', d.get('steps'), '; corpus', json.dumps(d.get('corpus'))[:300])" 2>/dev/null)"

# --- 3. fidelity to the teacher, queries and passages apart
log "=== a2 step 3: fidelity ==="
fid() {  # fid FILE KIND: one line of a distill.fidelity JSON
    "$PY" -c "import json,sys;ks=json.load(open(sys.argv[1]))['kinds'];k=ks.get(sys.argv[2]) or ks['all'];m=lambda n:k[n]['mean'];print('cosine %.4f, recall of the teacher dims %.3f, Jaccard %.3f, L1 rel. error %.3f, dims teacher / student %.0f / %.0f (n=%d)' % (m('cosine'), m('teacher_active_recall'), m('jaccard_active'), m('l1_relative_error'), m('teacher_active_dims'), m('student_active_dims'), k['n']))" "$1" "$2" 2>/dev/null || echo "not measured"
}
fidrow() {  # fidrow NAME FILE KIND: a table row
    "$PY" -c "import json,sys;ks=json.load(open(sys.argv[2]))['kinds'];k=ks.get(sys.argv[3]) or ks['all'];m=lambda n:k[n]['mean'];print('| %s | %d | %.4f | %.3f | %.3f | %.3f | %.0f | %.0f |' % (sys.argv[1], k['n'], m('cosine'), m('teacher_active_recall'), m('jaccard_active'), m('l1_relative_error'), m('teacher_active_dims'), m('student_active_dims')))" "$1" "$2" "$3" 2>/dev/null || echo "| $1 | - | - | - | - | - | - | - |"
}
FD="$RESULTS_ROOT/fidelity"
for K in "$KD2" "$KD"; do
    fidelity "$K.queries" "models/$K" "$CORPUS" --kinds query --n 512 --fp32-head
    fidelity "$K.passages" "models/$K" "$CORPUS" --kinds passage --n 512 --fp32-head
    fidelity "$K.bankq-$ARM" "models/$K" "$QF" --kinds query --n 512 --fp32-head
    log "  $K, 512 queries of kd_v1: $(fid "$FD/$K.queries.json" query)"
    log "  $K, 512 passages of kd_v1: $(fid "$FD/$K.passages.json" passage)"
    log "  $K, 512 new queries of the bank: $(fid "$FD/$K.bankq-$ARM.json" query)"
done

# --- 4. the first bias form within the limits, tiny10
log "=== a2 step 4: the first form within $MAX_DIMS dims/doc and $MAX_POSTINGS postings/query; tiny10 ==="
pq() { "$PY" -c "import json,sys;print('%.0f' % json.load(open(sys.argv[1]))['models'][sys.argv[2]]['postings_per_query'])" "$1" "$2" 2>/dev/null; }
qd() { "$PY" -c "import json,sys;print('%.1f' % json.load(open(sys.argv[1]))['models'][sys.argv[2]]['query_active_mean'])" "$1" "$2" 2>/dev/null; }
breal() {  # breal MODEL OUT THRESHOLD: models/OUT = a real copy of models/MODEL with the MLM head bias (and its decoder copy) shifted by -(e^THRESHOLD - 1)
    local src="models/$1" out="$2" thr="$3"
    [ -d "models/$out" ] && [ ! -L "models/$out" ] && return 0
    [ -d "$src" ] || { log "$out: $src missing"; return 1; }
    need_space || return 1
    if cp -rL "$src" "models/$out" && [ ! -L "models/$out" ] && "$PY" - "models/$out" "$thr" > "$LOGS/a2_bias_$out.log" 2>&1 <<'PYEOF'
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
    else log "$out FAILED (logs/a2_bias_$out.log); the partial copy models/$out is left in place"; return 1; fi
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
form_fit() {  # form_fit MODEL: PICK = the first form within both limits (no shift, steps of 0.05, then steps of 0.01 inside the last step)
    local m="$1" t c="" prev=0 k rc; PICK=""
    try_form "$m"; rc=$?; [ $rc = 0 ] && { PICK="$m"; return 0; }; [ $rc = 2 ] && return 1
    for t in 005 010 015 020 025 030 035 040 045 050; do
        breal "$m" "$m-bias$t" "0.${t#0}" || return 1
        try_form "$m-bias$t"; rc=$?; [ $rc = 2 ] && return 1
        [ $rc = 0 ] && { c=$t; break; }
        prev=$((10#$t))
    done
    [ -n "$c" ] || { log "  $m: no bias form within both limits up to 0.50"; return 1; }
    PICK="$m-bias$c"
    for k in 1 2 3 4; do
        t=$(printf '%03d' $((prev + k)))
        breal "$m" "$m-bias$t" "0.${t#0}" || break
        try_form "$m-bias$t"; rc=$?; [ $rc = 2 ] && break
        [ $rc = 0 ] && { PICK="$m-bias$t"; break; }
    done
    return 0
}
form_fit "$KD2"; NEW_PICK="$PICK"
form_fit "$KD"; OLD_PICK="$PICK"
log "  forms: new ${NEW_PICK:-none}, a1 ${OLD_PICK:-none}"
for m in "$NEW_PICK" "$OLD_PICK" "$KD2" "$KD"; do
    [ -n "$m" ] && [ -d "models/$m" ] && regime quantized "$m" "models/$m" tiny10 16
done
line() {  # line LABEL: tiny10 and the cost of a measured form
    [ -n "$1" ] || { echo "no form within the limits"; return; }
    echo "\`$1\` tiny10 $(lbv "$1" tiny10) at $(dims "$1") dims/doc, $(qd "$FORMS/$1.json" "$1") dims/query, $(pq "$FORMS/$1.json" "$1") postings/query"
}
TN=""; TO=""; [ -n "$NEW_PICK" ] && TN=$(lbv "$NEW_PICK" tiny10); [ -n "$OLD_PICK" ] && TO=$(lbv "$OLD_PICK" tiny10)
VERDICT="not comparable (a tiny10 result is missing)"
if [ -n "$TN" ] && [ -n "$TO" ]; then
    if [ "$(gte "$TN" "$TO" 0.005)" = 1 ]; then VERDICT="THE NEW DISTILLATION IS BETTER on tiny10 within the limits ($(fsub "$TN" "$TO"); any margin counts); the decision belongs to the user"
    else VERDICT="the new distillation is not better on tiny10 within the limits ($(fsub "$TN" "$TO"))"; fi
fi
log "  A2 RESULT: new (kd_v1 + bank queries of arm $ARM): $(line "$NEW_PICK"); a1 (kd_v1 alone): $(line "$OLD_PICK"). Without a bias shift: new $(lbv "$KD2" tiny10) at $(dims "$KD2") dims/doc, a1 $(lbv "$KD" tiny10) at $(dims "$KD"). $VERDICT"

# --- 5. summary and commit
row() {  # row NAME RAW PICK
    local c="$FORMS/$3.json"
    echo "| $1 | \`${3:--}\` | $([ -n "$3" ] && lbv "$3" tiny10) | $([ -n "$3" ] && dims "$3") | $([ -n "$3" ] && qd "$c" "$3") | $([ -n "$3" ] && pq "$c" "$3") | $(lbv "$2" tiny10) | $(dims "$2") |"
}
{
    echo "# a2 (quantized regime, nDCG@10): the ALBERT distillation with the queries of the query bank"; echo
    echo "The distillation of queue a1 repeated with more texts and nothing else changed: student \`models/students/$ST\`, teacher the raw weights of the frozen full model (\`$TEACHER\`), token KL x 0.3 + pooled MSE, one epoch, lr 5e-5, batch 16, 256 tokens, seed 42. Texts: all of kd_v1 ($(qstat kd_lines): $(qstat kd_passages) passages + $(qstat kd_queries) queries) + the $NNEW queries of \`$(basename "$QSRC")\` that kd_v1 does not have ($(qstat bank_queries_in_kd) of its $(qstat bank_queries) are in kd_v1), $NTEXT texts in all. Arm of the query bank: $ARM ($WHY). Both students are read after the distillation alone, without any ranking round, in their first bias form with at most $MAX_DIMS dims/doc and at most $MAX_POSTINGS postings/query (steps of 0.05, then of 0.01 inside the last step)."; echo
    echo "**Reading:** $VERDICT."; echo
    echo "| distillation | form within the limits | tiny10 | dims/doc | dims/query | postings/query | tiny10 without a bias shift | dims/doc without a shift |"
    echo "|---|---|---:|---:|---:|---:|---:|---:|"
    row "new: kd_v1 + bank queries ($ARM)" "$KD2" "$NEW_PICK"
    row "a1: kd_v1 alone" "$KD" "$OLD_PICK"
    echo; echo "Distillation time: new $(awk -F'\t' -v k="kd:${KD2#kd-}" '$1==k && $2=="ok" {v=$4} END {print v}' "$STATE") (a1: ${A1_SECONDS}s)."; echo
    echo "## Fidelity to the teacher (512 texts each, the fp32 head path of the trainer)"; echo
    echo "The new queries of the bank were training texts of the new distillation and are unseen by the one of a1; the kd_v1 texts were training texts of both."; echo
    echo "| student, texts | texts | cosine | recall of the teacher dims | Jaccard | L1 rel. error | teacher dims | student dims |"
    echo "|---|---:|---:|---:|---:|---:|---:|---:|"
    fidrow "new, queries of kd_v1" "$FD/$KD2.queries.json" query
    fidrow "a1, queries of kd_v1" "$FD/$KD.queries.json" query
    fidrow "new, passages of kd_v1" "$FD/$KD2.passages.json" passage
    fidrow "a1, passages of kd_v1" "$FD/$KD.passages.json" passage
    fidrow "new, new queries of the bank" "$FD/$KD2.bankq-$ARM.json" query
    fidrow "a1, new queries of the bank" "$FD/$KD.bankq-$ARM.json" query
    echo; echo "No ranking round, no package and no export were made."
} > "$SUM"
log "summary written to $SUM"
git add "$SUM" "$MAIN/queues/queue_m_a2.sh" 2>/dev/null
cp "$QF.stats.json" "$A2/queries_$ARM.stats.json" 2>/dev/null
for f in "$A2" "$FD/$KD2.queries.json" "$FD/$KD2.passages.json" "$FD/$KD2.bankq-$ARM.json" "$FD/$KD.passages.json" "$FD/$KD.bankq-$ARM.json"; do [ -e "$f" ] && git add "$f" 2>/dev/null; done
for m in "$KD2" "$KD" "$NEW_PICK" "$OLD_PICK"; do [ -n "$m" ] || continue; for p in "$REGIMES_ROOT/quantized/$m" "$RESULTS_ROOT/sparsity/$m.json"; do [ -e "$p" ] && git add "$p" 2>/dev/null; done; done
git add "$RESULTS_ROOT"/sparsity/"$KD2"-bias*.json "$RESULTS_ROOT"/sparsity/"$KD"-bias*.json 2>/dev/null
git commit -q -m "Add the a2 results: the ALBERT distillation with the queries of the query bank" 2>/dev/null && log "committed $(git log --oneline -1)"
log "=== a2 done ($(date '+%d.%m %H:%M')): $VERDICT ==="
exit 0
