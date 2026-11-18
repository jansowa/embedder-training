#!/usr/bin/env bash
# Queue t1, stage b4 (about 15 min + 10 min per top-m): B4. Length multipliers (one multiplier of the expansion slots
# per query-length bucket, edges 8,16,32,64 tokens) trained alone for one epoch on the released table; then the best
# arm so far cut to its m heaviest dimensions (96, 64, 48), no training. The table loses most on arguana-pl.
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1b4
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
log "=== t1 b4 start: B4 (length multipliers, top-m); $(left_min) min before $DEADLINE ==="
if fits 16 "the length multipliers"; then
    convert2 "$SM/$T" "$T-len" --length-edges 8,16,32,64 && kd2 "$T-len-kd" "$SM2/$T-len" --train extra --extra-lr 1e-2 --epochs 1 \
        && { ev2 "$T-len-kd"; cost2 "$T-len-kd"; arm "$T-len-kd" "B4: length multipliers (edges 8,16,32,64), 1 epoch on pool r2, the table frozen"; }
fi
pause_point
B=$(sget best); [ -n "$B" ] || { B="$T-plain"; convert2 "$SM/$T" "$B"; }
for m in 96 64 48; do
    fits 12 "top-m $m" || break
    convert2 "$SM2/$B" "$B-top$m" --top-m "$m" && { ev2 "$B-top$m"; cost2 "$B-top$m"; arm "$B-top$m" "B4: $B cut to its $m heaviest dimensions, no training"; }
done
log "=== t1 b4 done ($(date '+%d.%m %H:%M')) ==="
