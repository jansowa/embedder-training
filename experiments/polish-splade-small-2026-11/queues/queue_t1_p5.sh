#!/usr/bin/env bash
# Queue t1, stage p5 (a few minutes): the Rocchio diagnostic (`distill.static_diag prf`) on the held-out rows of pool
# r2, for the released table and for the slot-gate encoder. Nothing is trained; information for a later version only
# (feedback changes the search, not the encoder). The candidates of a row hold the 16 best passages of the table
# students of the pool out of 250 000, so k <= 10 stands for a real first pass of the table; for the gate encoder the
# list is the table's, not its own. Reference top-1: table 0.685, gate32-slot8-kd 0.727, oracle of weights 0.7905.
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1p5
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
log "=== t1 p5 start: Rocchio on pool r2; $(left_min) min before $DEADLINE ==="
wait_gpu_free; wait_ram
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 timeout -k 30 1200 "$PY" -m pytest -q tests/test_distill_static_path_a.py -k "rocchio or prf or oracles" -p no:cacheprovider > "$LOGS/t1_test_prf.log" 2>&1
log "  unit tests (tests/test_distill_static_path_a.py -k 'rocchio or prf or oracles'): exit $?: $(tail -n 1 "$LOGS/t1_test_prf.log" | cut -c1-200)"
for pair in "table=$SM/$T" "gate32-slot8-kd=$SM2/gate32-slot8-kd"; do
    n="${pair%%=*}"; m="${pair#*=}"
    [ -s "$T1/prf_$n.json" ] && continue
    wait_gpu_free; wait_ram; s=$SECONDS
    ORPHAN_GUARD_EXEMPT=1 timeout -k 60 2400 "$PY" -m distill.static_diag prf --pool "$POOL2" --model "$m" --val-rows 2000 --seed 42 --device cuda --out "$T1/prf_$n.json" > "$LOGS/t1_prf_$n.log" 2>&1
    log "  Rocchio $n: exit $? in $((SECONDS - s))s: $(tail -n 1 "$LOGS/t1_prf_$n.log" | cut -c1-300)"
done
log "=== t1 p5 done ($(date '+%d.%m %H:%M')) ==="
