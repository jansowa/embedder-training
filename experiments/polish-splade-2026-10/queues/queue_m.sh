#!/usr/bin/env bash
# Queue m (18/19.11): the 124 M model with negatives mined by itself, see m_common.sh. Stages are scripts
# queue_m_<stage>.sh run one after another: m0 mining and its check, m1 the training of arm-b1-rc-d3m (about 8.2 h),
# m2 its form and the 19 tasks, m3 the soups, m4 the 23 tasks and the GPU speed. logs/m.skip.<stage> skips a stage,
# logs/m.hold.<stage> holds one, logs/b1.pause pauses between stages; a stage that fails stops the queue (the later
# ones need its output). Do not edit while it runs; a stage script may be edited until its stage starts.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=m MIN_RAM_GB=6
export WANDB_MODE=offline PYTHONUNBUFFERED=1
source scripts/queue_lib.sh
source "$EXP_ROOT/queues/arm_common.sh"
echo $$ > "$LOGS/queue_m.pid"
guard_alive
Q="$EXP_ROOT/queues"
pause_point() { local said=0; while [ -e "$LOGS/b1.pause" ]; do [ "$said" = 0 ] && { log "  paused by logs/b1.pause (remove it to continue)"; said=1; }; sleep 60; done; }
log "=== m start ($(date '+%d.%m %H:%M')): the 124 M model with negatives mined by itself; $(free_gb) GB free on / ==="
for st in ${STAGES:-m0 m1 m2 m3 m4}; do
    pause_point
    [ -e "$LOGS/m.skip.$st" ] && { log "=== m stage $st: skipped (logs/m.skip.$st) ==="; continue; }
    [ -e "$LOGS/m.done.$st" ] && { log "=== m stage $st: done earlier (logs/m.done.$st) ==="; continue; }
    until [ -f "$Q/queue_m_$st.sh" ] && [ ! -e "$LOGS/m.hold.$st" ]; do sleep 30; done
    log "=== m stage $st starts ($(date '+%d.%m %H:%M')) ==="; s=$SECONDS
    bash "$Q/queue_m_$st.sh" >> "$LOGS/queue_m_$st.out" 2>&1; rc=$?
    log "=== m stage $st: exit $rc in $(( (SECONDS - s) / 60 )) min ($(date '+%d.%m %H:%M')) ==="
    [ $rc = 0 ] && touch "$LOGS/m.done.$st" || { log "=== m stops: stage $st failed ==="; exit 1; }
done
log "=== m done ($(date '+%d.%m %H:%M')) ==="
