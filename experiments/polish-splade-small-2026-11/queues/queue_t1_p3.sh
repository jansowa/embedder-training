#!/usr/bin/env bash
# Queue t1, stage p3 (about 60 min): long queries in both training stages of the slot gates. kd_v1 has 359 618 queries,
# all short (msmarco, nq, fever, hotpotqa, fiqa), and both the vector stage and the pool read only them; arguana-pl,
# where the table loses most (the oracle of weights recovers 6.98 of 7.36 points there), did not move in any arm.
#   1  datasets/kd/kd_v1_longq.jsonl: 120 000 random passages of at least 500 characters become queries (a CPU step).
#   2  vector stage: 2 more epochs from the slot-gate encoder after its vector stage, on every query of that file.
#   3  the ranking stage helped the slot gates on tiny10 (61.19 against 60.93 after the vector stage alone), so: a pool
#      mined from that file (150 000 queries, 250 000 passages; students: the released table and gate32-slot8-kd) and
#      3 epochs on it. This is also the round 2 (a new pool) of the plan.
#   4  tiny10 and the cost of both points. The measure is arguana-pl (42.97 in gate32-slot8-kd) with the rest not losing.
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1p3
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
LQ=datasets/kd/kd_v1_longq.jsonl; G=gate32-slot8; V0="runs/static2-$FULL-$G-vec6/final"
RUN="runs/static2-$FULL-$G-lq-vec"; NP="cache/static_pools/kd-$FULL-lq"
log "=== t1 p3 start: long queries for the slot gates; $(left_min) min before $DEADLINE ==="
fits 45 "the long-query arm" || exit 0
if [ ! -s "$LQ" ]; then
    wait_gpu_free; wait_ram; s=$SECONDS
    timeout -k 60 1800 "$PY" scripts/kd_long_queries.py --corpus "$KD_TEXTS" --out "$LQ" --n 120000 --min-chars 500 --seed 42 > "$LOGS/t1_longq_file.log" 2>&1
    log "  $LQ: exit $? in $((SECONDS - s))s: $(tail -n 1 "$LOGS/t1_longq_file.log" | cut -c1-400)"
fi
[ -s "$LQ" ] || { log "  no long-query file: p3 stops"; exit 1; }
if [ ! -d "$RUN/final" ]; then
    wait_gpu_free; wait_ram; s=$SECONDS; log "  vector stage on the queries of $(basename "$LQ"), 2 epochs from $V0 (lr 5e-3)"
    ORPHAN_GUARD_EXEMPT=1 timeout -k 60 5400 "$PY" -m distill.train_static_vec --teacher "$DOC" --init "$V0" --texts "$LQ" --kinds query --n 0 \
        --train extra --extra-lr 5e-3 --epochs 2 --out "$RUN" > "$LOGS/t1_vec_$G-lq-vec.log" 2>&1
    log "  vector stage: exit $? in $((SECONDS - s))s: first $(grep -m1 '"kind": "val"' "$LOGS/t1_vec_$G-lq-vec.log" | cut -c1-120) ... last $(tail -n 1 "$LOGS/t1_vec_$G-lq-vec.log" | cut -c1-200)"
    record "t1:vec:$G-lq" "$([ -d "$RUN/final" ] && echo ok || echo FAILED)" "-" "$((SECONDS - s))s"
fi
[ -d "$RUN/final" ] || { log "  the vector stage gave no model: p3 stops"; exit 1; }
N1=$G-lq-vec
[ -d "$SM2/$N1" ] || cp -rL "$RUN/final" "$SM2/$N1"
real_dir "$SM2/$N1" && { ev2 "$N1"; cost2 "$N1"; arm "$N1" "P3: slot gates + 2 epochs of the vector stage on kd_v1 queries with 120 000 long passages as queries, no ranking training"; }
pause_point
if fits 32 "the pool with long queries and the ranking stage"; then
    if [ ! -f "$NP/pool.json" ]; then
        need_space || exit 1; wait_gpu_free; wait_ram; s=$SECONDS; log "  mine $(basename "$NP") from $(basename "$LQ") with $T and $G-kd as the students (150 000 queries, seed 11)"
        ORPHAN_GUARD_EXEMPT=1 timeout -k 60 7200 "$PY" -m distill.static_mine --doc-model "$DOC" --corpus "$LQ" --out "$NP" --student "$SM/$T" --student "$SM2/$G-kd" --seed 11 --device cuda --dtype fp16 \
            --n-docs 250000 --n-queries 150000 --teacher-top 32 --student-top 16 --max-candidates 64 --batch-size 16 --search-batch 128 > "$LOGS/t1_mine_lq.log" 2>&1
        log "  mine: exit $? in $((SECONDS - s))s: $(tail -n 1 "$LOGS/t1_mine_lq.log" | cut -c1-240)"; record "t1:mine:lq" "$([ -f "$NP/pool.json" ] && echo ok || echo FAILED)" "-" "$((SECONDS - s))s"
    fi
    if [ -f "$NP/pool.json" ]; then
        POOL2="$NP" kd2 "$G-lq-kd" "$RUN/final" --extra-lr 5e-3 && { ev2 "$G-lq-kd"; cost2 "$G-lq-kd"; arm "$G-lq-kd" "P3: the same + 3 epochs on a pool mined from the file with long queries (round 2: a new pool)"; }
    fi
fi
log "  arguana-pl: $G-kd $(task_of "$G-kd" arguana), $N1 $(task_of "$N1" arguana), $G-lq-kd $(task_of "$G-lq-kd" arguana) (released table 42.73, oracle of weights +6.98)"
log "=== t1 p3 done ($(date '+%d.%m %H:%M')); best arm $(sget best) $(t2 "$(sget best)") ==="
