#!/usr/bin/env bash
# Queue t1, stage b12 (about 25 min): B1a = sum instead of maximum on the released table, no training; B2 = phrase mode
# replace (a word that owns a row is encoded by that row alone) with the ranking training of the released table.
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=t1b12
source experiments/polish-splade-small-2026-11/queues/t1_common.sh
log "=== t1 b12 start: B1a (sum pooling, no training) and B2 (replace mode); $(left_min) min before $DEADLINE ==="
if fits 12 "B1a"; then
    convert2 "$SM/$T" "$T-sum" --pooling sum && { ev2 "$T-sum"; cost2 "$T-sum"; arm "$T-sum" "B1a: sum instead of maximum over the rows, no training"; }
fi
pause_point
if fits 16 "B2"; then
    convert2 "$SM/$T" "$T-replace" --phrase-mode replace && kd2 "$T-replace-kd" "$SM2/$T-replace" \
        && { ev2 "$T-replace-kd"; cost2 "$T-replace-kd"; arm "$T-replace-kd" "B2: phrase mode replace, 3 epochs on pool r2"; }
fi
log "=== t1 b12 done ($(date '+%d.%m %H:%M')) ==="
