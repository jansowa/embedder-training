#!/usr/bin/env bash
# Queue t1, stage p2: the regression test of `python -m distill.static_v2 convert` on a gated folder (a CPU step of its
# own; the fix of 18.11), then heldout8 of the better of the slot-gate encoder after the vector stage alone
# (gate32-slot8-vec) and after the ranking stage (gate32-slot8-kd).
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1p2
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
K=gate32-slot8-kd; V=gate32-slot8-vec
log "=== t1 p2 start: regression test of convert, heldout8 of the better of $K ($(t2 "$K")) and $V ($(t2 "$V")); $(left_min) min before $DEADLINE ==="
wait_gpu_free; wait_ram
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 timeout -k 30 1200 "$PY" -m pytest -q tests/test_distill_static_v2.py -k "convert" -p no:cacheprovider > "$LOGS/t1_test_convert.log" 2>&1
log "  regression test (tests/test_distill_static_v2.py -k convert): exit $?: $(tail -n 1 "$LOGS/t1_test_convert.log" | cut -c1-200)"
B=$K; [ "$(gte "$(t2 "$V")" "$(t2 "$K")")" = 1 ] && B=$V
sset p1_better "$B"
if [ -z "$(h2 "$B")" ] && fits 40 "heldout8 of $B"; then h8b "$B"; fi
log "  $B: tiny10 $(t2 "$B") / heldout8 $(h2 "$B") (released $REF: $REF_T10 / $REF_H8; the swap needs +1.0 and +0.5)"
ttable
log "=== t1 p2 done ($(date '+%d.%m %H:%M')) ==="
