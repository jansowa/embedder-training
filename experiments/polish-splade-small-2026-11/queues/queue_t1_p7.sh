#!/usr/bin/env bash
# Queue t1, stage p7 (the time left before the deadline of the last start): the size of the slot gates in both
# directions, with the recipe of the gate arms (vector stage on the kd_v1 queries, 3 epochs on pool r2). gate32-slot8
# has 16.5 M parameters beyond the table (79 MB) for +0.52 on tiny10. A smaller one first (d = 16, projection 4: about
# 8.3 M, 45 MB), then a larger one (d = 32, projection 16: about 26 M) to see whether the gain follows the size.
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1p7
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
gate_arm() {  # gate_arm NAME DESCRIPTION [convert switches]
    local n="$1" d="$2"; shift 2
    [ -d "$SM2/$n-kd" ] || fits 50 "the arm $n" || return 0
    convert2 "$SM/$T" "$n" "$@" && vec2 "$n" && kd2 "$n-kd" "$VEC/final" --extra-lr 5e-3 \
        && { ev2 "$n-kd"; cost2 "$n-kd"; arm "$n-kd" "B3: $d; vector stage cosine $(sget "vcos:$n"), then 3 epochs on pool r2"; }
}
log "=== t1 p7 start: smaller and larger slot gates; $(left_min) min before $DEADLINE ==="
gate_arm gate16-slot4 "d = 16 with per-slot gates (projection 4)" --ctx-dim 16 --slot-ctx-dim 4
pause_point
gate_arm gate32-slot16 "d = 32 with per-slot gates (projection 16)" --ctx-dim 32 --slot-ctx-dim 16
ttable
log "=== t1 p7 done ($(date '+%d.%m %H:%M')); best arm $(sget best) $(t2 "$(sget best)") ==="
