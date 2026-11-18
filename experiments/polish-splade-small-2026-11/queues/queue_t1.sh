#!/usr/bin/env bash
# Queue t1 (18.11, after stage s2 of queue e): arms of the static query encoder in format 2, see t1_common.sh.
# Stages are scripts queue_t1_<stage>.sh, run one after another; logs/t1.skip.<stage> skips one, logs/t1.hold.<stage>
# holds one (a stage script still being written), logs/b1.pause pauses between stages. Do not edit while it runs.
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
echo $$ > "$LOGS/queue_t1.pid"
Q=experiments/polish-splade-small-2026-11/queues
log "=== t1 start ($(date '+%d.%m %H:%M')): format-2 arms of the static query encoder; reference $REF $REF_T10 / $REF_H8; $(left_min) min before the last start ($DEADLINE); $(free_gb) GB free on / ==="
for st in ${STAGES:-b12 g32 g64 gs32 b4 r2}; do
    pause_point
    [ -e "$LOGS/t1.skip.$st" ] && { log "=== t1 stage $st: skipped (logs/t1.skip.$st) ==="; continue; }
    [ -e "$LOGS/t1.done.$st" ] && { log "=== t1 stage $st: done earlier (logs/t1.done.$st) ==="; continue; }
    until [ -f "$Q/queue_t1_$st.sh" ] && [ ! -e "$LOGS/t1.hold.$st" ]; do sleep 30; done
    log "=== t1 stage $st starts ($(date '+%d.%m %H:%M')) ==="; s=$SECONDS
    bash "$Q/queue_t1_$st.sh" >> "$LOGS/queue_t1_$st.out" 2>&1; rc=$?
    log "=== t1 stage $st: exit $rc in $(( (SECONDS - s) / 60 )) min ($(date '+%d.%m %H:%M')); best arm so far: $(sget best) $(t2 "$(sget best)") ==="
    [ $rc = 0 ] && touch "$LOGS/t1.done.$st"
done
log "=== t1 done ($(date '+%d.%m %H:%M')) ==="
