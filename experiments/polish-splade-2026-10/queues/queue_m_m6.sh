#!/usr/bin/env bash
# Queue m, stage m6 (about 11 h of training + 1.5 h + 1.5 h): the faq20 arm of the 124 M model. Rows
# n5-plus-kj-mined-dose3-faq20.jsonl (the dose3 rows + 20 000 webfaq-v1 rows), the start and the config of R-c'-d3
# (models/arm-b1-rc-s1p4, b1_rc_d3.yaml with the row file changed). With W true the arm trains on own negatives: the
# dose3 rows as mined in m0 and the 20 000 FAQ rows mined now by the same miner (arm-b1-rc-d3-bias000) with the tool,
# pool and teacher of their build (queue_v58.sh: bridge/splade_mine_big_pool.py over the rows' own answers and the
# pool of answers, fixed dense scale); with W false the rows stay as they are. Then tiny10, trec-covid, heldout8 of
# the arm and the soup of the three arms (the dose3 arm that is better on the 19 tasks, fact20, faq20) merged from
# the copies with both bias keys, with the 19 tasks.
export QUEUE_TAG=m6 MIN_RAM_GB=6
export TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-79200}
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
export WANDB_MODE=offline PYTHONUNBUFFERED=1
source scripts/queue_lib.sh
source "$EXP_ROOT/queues/arm_common.sh"
source "$EXP_ROOT/queues/release_common.sh"
source "$EXP_ROOT/queues/b2_common.sh"
source "$EXP_ROOT/queues/m_common.sh"
guard_alive
m_refs
w_flag; log "=== m m6 start: the faq20 arm; $WTXT ==="
[ -s "$FQROWS" ] || { log "  $FQROWS missing: m6 stops"; exit 1; }
ROWS6="$FQROWS"; RDESC="\`$FQROWS\` unchanged (W is false)"
if [ "$W" = 1 ]; then
    OLDF=$A/webfaq-v1-faq20-old.jsonl; NEWF=$A/webfaq-v1-faq20-mrcd.jsonl; ROWS6=$A/n5-plus-kj-mined-dose3-faq20-mrcd.jsonl
    [ -s "$POOLFAQ" ] || { log "  $POOLFAQ missing (is the data drive mounted?): m6 stops"; exit 1; }
    [ -s "$OLDF" ] || "$PY" - "$FQROWS" "$OLDF" <<'PYEOF' | while read -r l; do log "  $l"; done
import json, sys
src, out = sys.argv[1:3]; n = 0
with open(src, encoding="utf-8") as f, open(out + ".tmp", "w", encoding="utf-8") as g:
    for line in f:
        if json.loads(line).get("dataset") == "webfaq-v1":
            g.write(line if line.endswith("\n") else line + "\n"); n += 1
import os; os.replace(out + ".tmp", out)
print("the webfaq-v1 rows of the faq20 file, in its order: %d" % n)
PYEOF
    [ "$(grep -c . "$OLDF")" = 20000 ] || { log "  $OLDF does not have 20 000 rows: m6 stops"; exit 1; }
    if [ ! -s "$NEWF" ]; then
        kscript m_mine_faq 14400 "$NEWF" "$PY" "$KITCHEN/bridge/splade_mine_big_pool.py" --student "models/$MINER" --splade-teacher models/soup-v9b \
            --dense-teacher "$PD" --rows "$OLDF" --extra-pool "$POOLFAQ" --extra-chars 1 1000000 --extra-max 0 --dense-scale "$SCALE" --dense-cache "$DCACHE" --output "$NEWF" \
            || { log "  mining of the FAQ rows FAILED (logs/m_mine_faq.log): m6 stops"; exit 1; }
    fi
    rows_control "$OLDF" "$NEWF" "$MD/control_faq.json" | while read -r l; do log "  $l (FAQ rows)"; done
    [ -s "$MD/control_faq.json" ] || { log "  the check of the FAQ rows FAILED: m6 stops"; exit 1; }
    [ -s "$ROWS6" ] || "$PY" - "$FQROWS" "$MROWS" "$NEWF" "$ROWS6" <<'PYEOF' | while read -r l; do log "  $l"; done
import json, os, sys
src, base, faq, out = sys.argv[1:5]
def key(r): return (str(r.get("dataset")), str(r.get("translation")), str(r.get("query_id")), r["query"])
mined = {}
for line in open(base, encoding="utf-8"):
    r = json.loads(line); k = key(r)
    assert k not in mined, "duplicate key among the dose3 rows"
    mined[k] = line if line.endswith("\n") else line + "\n"
faq_lines = [l if l.endswith("\n") else l + "\n" for l in open(faq, encoding="utf-8") if l.strip()]
n = nb = nf = 0
with open(src, encoding="utf-8") as f, open(out + ".tmp", "w", encoding="utf-8") as g:
    for line in f:
        r = json.loads(line); n += 1
        if r.get("dataset") == "webfaq-v1":
            w = json.loads(faq_lines[nf]); assert w["query"] == r["query"] and w["pos"] == r["pos"], "FAQ row %d differs" % nf
            g.write(faq_lines[nf]); nf += 1
        else:
            g.write(mined[key(r)]); nb += 1
assert nf == len(faq_lines) and nb == len(mined), (nf, len(faq_lines), nb, len(mined))
os.replace(out + ".tmp", out)
json.dump({"rows": n, "dose3_rows_with_own_negatives": nb, "faq_rows_with_own_negatives": nf, "order_of": src, "dose3_rows_file": base, "faq_rows_file": faq}, open(out + ".rows.json", "w"), indent=2)
print("rows with own negatives in the order of the faq20 file: %d = %d dose3 rows (as mined in m0) + %d FAQ rows" % (n, nb, nf))
PYEOF
    [ -s "$ROWS6" ] && [ "$(grep -c . "$ROWS6")" = "$(grep -c . "$FQROWS")" ] || { log "  $ROWS6 was not built: m6 stops"; exit 1; }
    RDESC="\`$ROWS6\`: the rows of \`$FQROWS\` with negatives mined by \`$MINER\` (W is true)"
fi
CFG="$C/b1_rc_faq20.yaml"
if [ ! -d "models/$FQ" ]; then
    [ "$RMODE" = gc ] || { log "  ranking mode is $RMODE, not gc: m6 stops"; exit 1; }
    derive_cfg "$CFG" "$FQ" "$ROWS6" arm-b1-rc-s1p4 2e-5 2 "Queue m, the faq20 arm of the 124 M model: the start and the recipe of R-c'-d3 on $ROWS6" || { log "  the config FAILED: m6 stops"; exit 1; }
    train_rank "${FQ#arm-}" "$CFG"
fi
[ -d "models/$FQ" ] || { log "  $FQ was not trained (logs/arm_${FQ#arm-}.log): m6 stops"; exit 1; }
pause_point
arm_cand m6 "$FQ" "faq20 arm from the start of R-c'$([ "$W" = 1 ] && echo " (own negatives)")" || { log "  $FQ has no measured form: m6 stops"; exit 1; }
P="$ARM_PICK"
log "  $P: $(lbs "$P") / trec-covid $(tc "$P"), 19 tasks $(m19 "$P") (R-c' $(m19 "$RC"), frozen $(m19 "$FULL"))"
msummary "Add the m results: the faq20 arm of the 124 M model"
pause_point
D3BEST=$RCRAW; DP=$(measured_form "$D3M"); [ -n "$DP" ] && [ "$(gte "$(m19 "$DP")" "$(m19 "$RC")")" = 1 ] && D3BEST=$D3M
S3=soup-b1-3arms; SP=""
for m in "$D3BEST" "$FA" "$FQ"; do bias000 "$m" || { log "  no copy of $m with both bias keys: no soup"; D3BEST=""; break; }; done
if [ -n "$D3BEST" ] && mksoup "$S3" uniform "$D3BEST-bias000" "$FA-bias000" "$FQ-bias000"; then
    B=$("$PY" -c "
import sys
from safetensors import safe_open
with safe_open(sys.argv[1], 'pt') as f:
    print('%.4f' % float(f.get_tensor('lm_head.bias').float().mean()))" "models/$S3/model.safetensors" 2>/dev/null)      # the merge tool writes lm_head.bias alone; the measured forms get both keys from biased2
    [ -n "$B" ] && log "  $S3: mean head bias $B (members about -1.27)"
    if [ -n "$B" ] && [ "$(gte "$B" -1.6)" = 1 ] && [ "$(gte -0.9 "$B")" = 1 ]; then
        to_dd "$S3"
        if form_fit2 "$S3"; then SP="$PICK"; measure19 "$SP"; cand m6 "soup of three arms: $D3BEST + fact20 + faq20" "$SP" "$S3" "uniform average of the raw weights, merged with both bias keys"; fi
    else log "  $S3: the mean bias is not near -1.27: not measured"; fi
fi
log "  soup of the three arms: ${SP:-not measured} $(lbs "${SP:-none}") / trec-covid $(tc "${SP:-none}"), 19 tasks $(m19 "${SP:-none}") (R-c' $(m19 "$RC"), frozen $(m19 "$FULL"))"
{ echo "## m6: the faq20 arm and the soup of three arms"; echo
  echo "\`$FQ\`: start \`models/arm-b1-rc-s1p4\` and the recipe of R-c'-d3 on $RDESC; training time $(tsec "$FQ") s. Measured form \`$P\`: $(lbs "$P") / trec-covid $(tc "$P"), mean of the 19 tasks $(m19 "$P") at $(dims "$P") dims/doc, $(qd "$FORMS/$P.json" "$P") dims/query, $(pq "$FORMS/$P.json" "$P") postings/query."; echo
  echo "\`$S3\` = \`${D3BEST:-?}\` + \`$FA\` + \`$FQ\` (uniform, merged from the copies with both bias keys; mean head bias ${B:-not read}): $([ -n "$SP" ] && echo "\`$SP\` $(lbs "$SP") / trec-covid $(tc "$SP"), mean of the 19 tasks $(m19 "$SP") at $(dims "$SP") dims/doc, $(pq "$FORMS/$SP.json" "$SP") postings/query" || echo "not measured") (R-c' $(m19 "$RC"), frozen model $(m19 "$FULL")). No package of the 124 M model was made."
  if [ "$W" = 1 ]; then echo; echo "Check of the FAQ rows mined for this arm (\`results/m/control_faq.json\`):"; echo; grep -a "CONTROL" "$LOGS/queue_m_m6.out" | sed -E 's/^\[[0-9:]+\] \[m6\] +CONTROL /- /'; fi; } > "$MD/notes_m6.md"
msummary "Add the m results: the soup of three arms of the 124 M model"
log "=== m m6 done ($(date '+%d.%m %H:%M')) ==="
