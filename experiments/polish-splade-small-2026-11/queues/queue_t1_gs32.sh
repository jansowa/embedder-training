#!/usr/bin/env bash
# Queue t1, stage gs32 (about 45-60 min): B3, the context gate d = 32 with per-slot gates (projection 8). The gate is fitted to the teacher's query vectors on
# every kd_v1 query (4 epochs, 2 more while the validation cosine still rises), then the ranking training of the probe
# of p2 (3 epochs on pool r2, lr 5e-3 for the table and the gate), tiny10 and the cost.
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1gs32
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
N=gate32-slot8
log "=== t1 gs32 start: B3 d = 32 with per-slot gates (projection 8); $(left_min) min before $DEADLINE ==="
if [ -d "$SM2/$N-kd" ] || fits 45 "the arm $N"; then
    convert2 "$SM/$T" "$N" --ctx-dim 32 --slot-ctx-dim 8 && vec2 "$N" && kd2 "$N-kd" "$VEC/final" --extra-lr 5e-3 \
        && { ev2 "$N-kd"; cost2 "$N-kd"; arm "$N-kd" "B3: d = 32 with per-slot gates (projection 8); vector stage cosine $(sget "vcos:$N"), then 3 epochs on pool r2"; }
fi
log "=== t1 gs32 done ($(date '+%d.%m %H:%M')) ==="
