#!/usr/bin/env bash
# Queue t1, stage r2 (written after the slot gates gave +0.52 on tiny10, the first arm over +0.5): what stands on the
# slot gates. 1. The slot-gate encoder after its vector stage alone (the ranking stage moved its validation top-1 from
# 0.7325 to 0.7270), tiny10 only: 10 min. 2. Two compositions of the winning switches, each with the recipe of the
# gate arms: d = 32 with slot gates on a projection of 16, d = 64 with slot gates on a projection of 8 (d = 64 was
# +0.10 over d = 32 without slot gates). Round 2 and the rest follow in stage r3.
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1r2
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
gate_arm() {  # gate_arm NAME DESCRIPTION [convert switches]
    local n="$1" d="$2"; shift 2
    [ -d "$SM2/$n-kd" ] || fits 50 "the arm $n" || return 0
    convert2 "$SM/$T" "$n" "$@" && vec2 "$n" && kd2 "$n-kd" "$VEC/final" --extra-lr 5e-3 \
        && { ev2 "$n-kd"; cost2 "$n-kd"; arm "$n-kd" "B3: $d; vector stage cosine $(sget "vcos:$n"), then 3 epochs on pool r2"; }
}
log "=== t1 r2 start: the slot gates without the ranking stage, two compositions; $(left_min) min before $DEADLINE ==="
V="runs/static2-$FULL-gate32-slot8-vec6/final"; N=gate32-slot8-vec
if [ -d "$V" ] && fits 12 "the slot gates after the vector stage alone"; then
    [ -d "$SM2/$N" ] || cp -rL "$V" "$SM2/$N"
    real_dir "$SM2/$N" && { ev2 "$N"; cost2 "$N"; arm "$N" "B3: d = 32 with per-slot gates (projection 8) after the vector stage alone, no ranking training"; }
fi
pause_point
gate_arm gate32-slot16 "d = 32 with per-slot gates (projection 16)" --ctx-dim 32 --slot-ctx-dim 16
pause_point
gate_arm gate64-slot8 "d = 64 with per-slot gates (projection 8)" --ctx-dim 64 --slot-ctx-dim 8
log "=== t1 r2 done ($(date '+%d.%m %H:%M')); best arm $(sget best) $(t2 "$(sget best)") ==="
