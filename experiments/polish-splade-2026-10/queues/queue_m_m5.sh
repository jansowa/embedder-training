#!/usr/bin/env bash
# Queue m, stage m5 (about 4 h of training + 1.5 h of measurement): round 2. From the raw weights (both bias keys) of
# the best 124 M candidate on the 19 tasks (an arm or a soup; R-c'-d3 itself when nothing of the night beats it) one
# epoch on the dose3 rows with lr 1e-5, the rest of the recipe of R-c'-d3. With W true (d3m better than R-c'-d3:
# a higher mean of the 19 tasks, by any margin; rule of 18.11 late evening) the negatives are mined again by that candidate (the same rules, pool and teacher)
# and checked like the first mining; with W false the dose3 rows stay as they are. Measured: tiny10, trec-covid,
# heldout8 in the first form within the limits. A further cycle is justified only when this round is above its start (any margin)
# on the 19 tasks over its start; this stage only says so.
export QUEUE_TAG=m5 MIN_RAM_GB=6
export TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-43200}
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
w_flag; log "=== m m5 start: round 2; $WTXT ==="
BESTL=$(best_cand --metric m19 --exclude "$FULL")
SLABEL=$(echo "$BESTL" | cut -f1); START=$(echo "$BESTL" | cut -f2); SNAME=$(echo "$BESTL" | cut -f3)
[ -n "$START" ] && [ -d "models/$START" ] || { SLABEL=$RC; START=$RCRAW; SNAME="R-c' after the dose3 round"; }
log "  start of round 2: $START ($SNAME; measured form $SLABEL, 19 tasks $(m19 "$SLABEL"))"
bias000 "$START" || { log "  no copy of $START with both bias keys: m5 stops"; exit 1; }
ROWS2="$DROWS"; RDESC="the dose3 rows unchanged (W is false)"
if [ "$W" = 1 ]; then
    ROWS2=$A/n5-plus-kj-mined-dose3-mr2.jsonl
    mine_rows r2 "$ROWS2" "$START-bias000" "$DROWS" || { log "  mining for round 2 FAILED (logs/m_mine_r2.log): m5 stops"; exit 1; }
    rows_control "$DROWS" "$ROWS2" "$MD/control_r2.json" | while read -r l; do log "  $l (against the dose3 rows)"; done
    rows_control "$MROWS" "$ROWS2" "$MD/control_r2_vs_first.json" | head -n 1 | while read -r l; do log "  $l (against the rows of the first own mining)"; done
    [ -s "$MD/control_r2.json" ] || { log "  the check of the rows of round 2 FAILED: m5 stops"; exit 1; }
    RDESC="the dose3 rows with negatives mined by $START-bias000 (W is true)"
fi
CFG="$C/b1_rc_r2.yaml"
if [ ! -d "models/$R2N" ]; then
    [ "$RMODE" = gc ] || { log "  ranking mode is $RMODE, not gc: m5 stops"; exit 1; }
    derive_cfg "$CFG" "$R2N" "$ROWS2" "$START-bias000" 1e-5 1 "Queue m, round 2: one epoch with lr 1e-5 from models/$START-bias000 on $ROWS2; everything else as in R-c'-d3" || { log "  the config FAILED: m5 stops"; exit 1; }
    echo "$START	$SLABEL	$ROWS2" > "$MD/r2_start.txt"
    train_rank "${R2N#arm-}" "$CFG"
fi
[ -d "models/$R2N" ] || { log "  $R2N was not trained (logs/arm_${R2N#arm-}.log): m5 stops"; exit 1; }
pause_point
arm_cand m5 "$R2N" "round 2: ($SNAME) + one epoch on dose3, lr 1e-5" || { log "  $R2N has no measured form: m5 stops"; exit 1; }
P="$ARM_PICK"
GAIN=$("$PY" -c "import sys;print('%+.3f' % (float(sys.argv[1]) - float(sys.argv[2])))" "$(m19 "$P")" "$(m19 "$SLABEL")" 2>/dev/null)
NEXT="closed: the round is not above its start on the 19 tasks"; [ "$(gte "$(m19 "$P")" "$(m19 "$SLABEL")" 0.001)" = 1 ] && NEXT="a further cycle of mining and one round is justified by the rule (a higher mean of the 19 tasks than its start, by any margin); it was not started here"
log "  round 2 $P: $(lbs "$P") / trec-covid $(tc "$P"), 19 tasks $(m19 "$P") ($GAIN over its start $SLABEL $(m19 "$SLABEL")); $NEXT"
{ echo "## m5: round 2"; echo
  echo "$(cat "$MD/w.txt")."; echo
  echo "\`$R2N\`: from \`models/$START-bias000\` ($SNAME; measured form \`$SLABEL\`, 19 tasks $(m19 "$SLABEL")) one epoch with lr 1e-5 on $RDESC, the rest of the recipe of R-c'-d3; training time $(tsec "$R2N") s. Measured form \`$P\`: $(lbs "$P") / trec-covid $(tc "$P"), mean of the 19 tasks $(m19 "$P") ($GAIN over its start) at $(dims "$P") dims/doc, $(qd "$FORMS/$P.json" "$P") dims/query, $(pq "$FORMS/$P.json" "$P") postings/query. Verdict: $NEXT."
  if [ "$W" = 1 ]; then echo; echo "Check of the rows mined for this round (\`results/m/control_r2.json\`):"; echo; grep -a "CONTROL" "$LOGS/queue_m_m5.out" | sed -E 's/^\[[0-9:]+\] \[m5\] +CONTROL /- /'; fi; } > "$MD/notes_m5.md"
msummary "Add the m results: round 2 of the 124 M model"
log "=== m m5 done ($(date '+%d.%m %H:%M')) ==="
