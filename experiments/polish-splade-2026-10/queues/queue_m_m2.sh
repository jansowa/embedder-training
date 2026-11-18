#!/usr/bin/env bash
# Queue m, stage m2 (about 1.6 h): arm-b1-rc-d3m in its first form within both limits (410 dims/doc, 16 807
# postings/query, grid of 0.01; forms are real copies with both bias keys): tiny10, trec-covid, heldout8, the mean of
# the 19 tasks. References: R-c'-d3 56.652 (65.59 / 44.01 / 68.42), the frozen 82 M model 56.435 (65.06 / 43.64 / 72.48).
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=m2 MIN_RAM_GB=6
export WANDB_MODE=offline PYTHONUNBUFFERED=1
source scripts/queue_lib.sh
source "$EXP_ROOT/queues/arm_common.sh"
source "$EXP_ROOT/queues/release_common.sh"
source "$EXP_ROOT/queues/b2_common.sh"
source "$EXP_ROOT/queues/m_common.sh"
guard_alive
log "=== m m2 start: the form and the 19 tasks of $D3M; R-c' $RC $(lbs "$RC") / $(tc "$RC") (19 tasks $(m19 "$RC")), frozen $(m19 "$FULL") ==="
m_refs
arm_cand m2 "$D3M" "the dose3 round of R-c' on negatives mined by R-c' itself" || { log "  $D3M has no measured form: m2 stops"; exit 1; }
P="$ARM_PICK"
D19=$("$PY" -c "import sys;print('%+.3f' % (float(sys.argv[1]) - float(sys.argv[2])))" "$(m19 "$P")" "$(m19 "$RC")" 2>/dev/null)
DTC=$("$PY" -c "import sys;print('%+.2f' % (float(sys.argv[1]) - float(sys.argv[2])))" "$(tc "$P")" "$(tc "$RC")" 2>/dev/null)
log "  $P: $(lbs "$P") / trec-covid $(tc "$P"), 19 tasks $(m19 "$P") ($D19 against R-c' $(m19 "$RC"); trec-covid $DTC against $(tc "$RC"); frozen $(m19 "$FULL") with trec-covid $(tc "$FULL")); $(dims "$P") dims/doc, $(qd "$FORMS/$P.json" "$P") dims/query, $(pq "$FORMS/$P.json" "$P") postings/query"
{ echo "## m2: the arm with its own negatives"; echo
  echo "\`$D3M\`: start \`models/arm-b1-rc-s1p4\` and config as for \`$RCRAW\` (\`b1_rc_d3m_gc.yaml\` = \`b1_rc_d3_gc.yaml\` with the row file and the run directory changed), training time $(tsec "$D3M") s (\`$RCRAW\`: 29386 s). Measured form \`$P\`: $(lbs "$P") / trec-covid $(tc "$P"), mean of the 19 tasks $(m19 "$P") at $(dims "$P") dims/doc, $(qd "$FORMS/$P.json" "$P") dims/query, $(pq "$FORMS/$P.json" "$P") postings/query. Against R-c' with the negatives of the 82 M miner (\`$RC\`: $(lbs "$RC") / $(tc "$RC"), $(m19 "$RC")): $D19 on the 19 tasks, $DTC on trec-covid. The frozen 82 M model: $(lbs "$FULL") / $(tc "$FULL"), $(m19 "$FULL")."; } > "$MD/notes_m2.md"
bias000 "$D3M" || log "  the copy of $D3M with both bias keys FAILED: the soups of m3 will stop"
msummary "Add the m results: the 124 M arm with negatives mined by itself"
log "=== m m2 done ($(date '+%d.%m %H:%M')); $P 19 tasks $(m19 "$P") (R-c' $(m19 "$RC"), frozen $(m19 "$FULL")) ==="
