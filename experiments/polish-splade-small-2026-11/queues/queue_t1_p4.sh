#!/usr/bin/env bash
# Queue t1, stage p4 (10 min): the best arm cut to its 96 heaviest dimensions, with the converter fixed. The arms
# gate32-slot8-kd-top96 / -top64 of stage b4 are INVALID: `python -m distill.static_v2 convert` on a format-2 folder
# rebuilt the encoder as a plain table and dropped its gates. The new arm carries the suffix -m96 and is checked for
# its gates before it is measured.
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1p4
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
B=$(sget best); N="$B-m96"
log "=== t1 p4 start: top-m 96 on the best arm ($B, tiny10 $(t2 "$B")) with the fixed converter; $(left_min) min before $DEADLINE ==="
if fits 12 "top-m 96"; then
    convert2 "$SM2/$B" "$N" --top-m 96 && stats2 "$N"
    if [ "$(sget "xpar:$N")" = "$(sget "xpar:$B")" ] && [ -n "$(sget "xpar:$N")" ] && [ "$(sget "xpar:$N")" != 0 ]; then
        ev2 "$N"; cost2 "$N"; arm "$N" "P4: $B cut to its 96 heaviest dimensions (gates kept: $(sget "xpar:$N") parameters beyond the table), no training"
    else log "  $N has $(sget "xpar:$N") parameters beyond the table and $B has $(sget "xpar:$B"): the gates were NOT kept, not measured"; fi
fi
log "=== t1 p4 done ($(date '+%d.%m %H:%M')) ==="
