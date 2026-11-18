#!/usr/bin/env bash
# Queue t1, stage r3: round 2 for the best gate (step 6 of the plan, open because an arm passed +0.5). A new candidate
# pool is mined like pool r2 of the released table (250 k passages, 120 k queries of kd_v1, the frozen model as the
# teacher) with the best gate encoder and the released table as the students and a new seed; the best gate then trains
# 3 more epochs on it with its own recipe. Last: heldout8 of the best arm of the queue when it has none (an arm at
# +0.8 gets it at once in arm(); below that it is measured for the report only).
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1r3
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
B=$(sget best); NP="cache/static_pools/kd-$FULL-t1r2"
log "=== t1 r3 start: round 2 for the best gate ($B, tiny10 $(t2 "$B")); $(left_min) min before $DEADLINE ==="
case "$B" in gate*) ;; *) log "  the best arm is not a gate: no round 2"; B="";; esac
if [ -n "$B" ] && { [ -d "$SM2/$B-r2" ] || fits 35 "round 2 of $B"; }; then
    if [ ! -f "$NP/pool.json" ]; then
        need_space || exit 1; wait_gpu_free; wait_ram; s=$SECONDS; log "  mine $(basename "$NP") with $B and $T as the students (seed 11)"
        ORPHAN_GUARD_EXEMPT=1 timeout -k 60 7200 "$PY" -m distill.static_mine --doc-model "$DOC" --corpus "$KD_TEXTS" --out "$NP" --student "$SM/$T" --student "$SM2/$B" --seed 11 --device cuda --dtype fp16 \
            --n-docs 250000 --n-queries 120000 --teacher-top 32 --student-top 16 --max-candidates 64 --batch-size 16 --search-batch 128 > "$LOGS/t1_mine.log" 2>&1
        log "  mine: exit $? in $((SECONDS - s))s: $(tail -n 1 "$LOGS/t1_mine.log" | cut -c1-240)"; record "t1:mine" "$([ -f "$NP/pool.json" ] && echo ok || echo FAILED)" "-" "$((SECONDS - s))s"
    fi
    if [ -f "$NP/pool.json" ]; then
        POOL2="$NP" kd2 "$B-r2" "$SM2/$B" --extra-lr 5e-3 && { ev2 "$B-r2"; cost2 "$B-r2"; arm "$B-r2" "round 2: $B + 3 epochs on a new pool mined with it (seed 11)"; }
    fi
fi
pause_point
B=$(sget best)
if [ -n "$B" ] && [ -z "$(h2 "$B")" ] && [ "$(gte "$(t2 "$B")" "$REF_T10" 0.3)" = 1 ] && fits 40 "heldout8 of the best arm"; then
    log "  heldout8 of the best arm $B (tiny10 $(t2 "$B")) for the report"; h8b "$B" && log "  $B: heldout8 $(h2 "$B") against $REF_H8 of $REF"
fi
ttable
log "=== t1 r3 done ($(date '+%d.%m %H:%M')); best arm $(sget best) $(t2 "$(sget best)") / $(h2 "$(sget best)") ==="
