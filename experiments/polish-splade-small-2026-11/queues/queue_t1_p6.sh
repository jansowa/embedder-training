#!/usr/bin/env bash
# Queue t1, stage p6: what was left of P3 and the vote multiplier (P6).
#   1  unit tests of distill.static_v2 (a CPU step of its own): the new switch `vote` went into the module just before.
#   2  the pool with long queries again, smaller: the first attempt (250 000 passages, 150 000 queries) was killed by the
#      kernel for memory at 9.2 GB while it encoded the queries. Now 150 000 passages and 100 000 queries of
#      kd_v1_longq.jsonl (a quarter of them long), the same students and seed. Then step 3 of P3: 3 epochs of the
#      ranking recipe on it from the slot gates after the long-query vector stage.
#   3  P6: `vote` on the released table alone (gamma is its only parameter beyond the table, so the reading is clean),
#      one epoch of --train extra on the pool with long queries (on pool r2 when that pool could not be made).
#      arguana-pl moved only from 43.12 to 43.50 with long queries in the vector stage (the oracle of weights: +6.98).
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1p6
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
LQ=datasets/kd/kd_v1_longq.jsonl; G=gate32-slot8; RUN="runs/static2-$FULL-$G-lq-vec"; NP="cache/static_pools/kd-$FULL-lq2"
log "=== t1 p6 start: the long-query pool again (smaller), the ranking stage on it, the vote multiplier; $(left_min) min before $DEADLINE ==="
wait_gpu_free; wait_ram
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 timeout -k 30 1800 "$PY" -m pytest -q tests/test_distill_static_v2.py -p no:cacheprovider > "$LOGS/t1_test_v2.log" 2>&1; rc=$?
log "  unit tests (tests/test_distill_static_v2.py): exit $rc: $(tail -n 1 "$LOGS/t1_test_v2.log" | cut -c1-200)"
[ $rc = 0 ] || { log "  the tests of distill.static_v2 FAIL: p6 stops (logs/t1_test_v2.log)"; exit 1; }
if [ ! -f "$NP/pool.json" ] && fits 45 "the pool with long queries"; then
    need_space || exit 1; wait_gpu_free; wait_ram; s=$SECONDS; log "  mine $(basename "$NP") from $(basename "$LQ") with $T and $G-kd as the students (150 000 passages, 100 000 queries, seed 11); $(free -g | awk '/^Mem:/ {print $7}') GB of RAM available"
    ORPHAN_GUARD_EXEMPT=1 timeout -k 60 7200 "$PY" -m distill.static_mine --doc-model "$DOC" --corpus "$LQ" --out "$NP" --student "$SM/$T" --student "$SM2/$G-kd" --seed 11 --device cuda --dtype fp16 \
        --n-docs 150000 --n-queries 100000 --teacher-top 32 --student-top 16 --max-candidates 64 --batch-size 16 --search-batch 128 > "$LOGS/t1_mine_lq2.log" 2>&1
    log "  mine: exit $? in $((SECONDS - s))s: $(tail -n 1 "$LOGS/t1_mine_lq2.log" | cut -c1-240)"; record "t1:mine:lq2" "$([ -f "$NP/pool.json" ] && echo ok || echo FAILED)" "-" "$((SECONDS - s))s"
fi
if [ -f "$NP/pool.json" ] && { [ -d "$SM2/$G-lq-kd" ] || fits 18 "the ranking stage on the long-query pool"; }; then
    POOL2="$NP" kd2 "$G-lq-kd" "$RUN/final" --extra-lr 5e-3 && { ev2 "$G-lq-kd"; cost2 "$G-lq-kd"; arm "$G-lq-kd" "P3: slot gates, vector stage with long queries, then 3 epochs on a pool mined with long queries (150 000 passages, 100 000 queries; round 2: a new pool)"; }
    log "  arguana-pl: $G-kd $(task_of "$G-kd" arguana), $G-lq-vec $(task_of "$G-lq-vec" arguana), $G-lq-kd $(task_of "$G-lq-kd" arguana) (released table 42.73, oracle of weights +6.98)"
fi
pause_point
if fits 16 "the vote multiplier"; then
    VP="$POOL2"; VN="pool r2 (short queries)"; [ -f "$NP/pool.json" ] && { VP="$NP"; VN="the pool with long queries"; }
    convert2 "$SM/$T" "$T-vote" --vote && POOL2="$VP" kd2 "$T-vote-kd" "$SM2/$T-vote" --train extra --extra-lr 1e-2 --epochs 1 && {
        stats2 "$T-vote-kd"; GAMMA=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('vote_gamma'))" "$T1/stats_$T-vote-kd.json" 2>/dev/null)
        ev2 "$T-vote-kd"; cost2 "$T-vote-kd"; arm "$T-vote-kd" "P6: vote multiplier on the released table, gamma = $GAMMA after 1 epoch of --train extra on $VN"
        log "  vote multiplier: gamma $GAMMA; arguana-pl $(task_of "$T-vote-kd" arguana) (released table 42.73)"
    }
fi
ttable
log "=== t1 p6 done ($(date '+%d.%m %H:%M')); best arm $(sget best) $(t2 "$(sget best)") ==="
