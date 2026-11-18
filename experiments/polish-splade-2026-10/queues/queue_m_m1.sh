#!/usr/bin/env bash
# Queue m, stage m1 (about 8.2 h): arm-b1-rc-d3m, the dose3 round of R-c' again on the rows with its own negatives.
# Start and loading exactly as for arm-b1-rc-d3: models/arm-b1-rc-s1p4 as it stood when that round was trained (both
# bias keys, mean -1.27; file of 16.11 18:16) and the config b1_rc_d3.yaml in the mode of that run (gc); only the row
# file and the run directory change. The derived config is compared with b1_rc_d3_gc.yaml line by line before the run.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=m1 MIN_RAM_GB=6
export WANDB_MODE=offline PYTHONUNBUFFERED=1
export TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-43200}
source scripts/queue_lib.sh
source "$EXP_ROOT/queues/arm_common.sh"
source "$EXP_ROOT/queues/release_common.sh"
source "$EXP_ROOT/queues/b2_common.sh"
source "$EXP_ROOT/queues/m_common.sh"
guard_alive
CFG="$C/b1_rc_d3m.yaml"
log "=== m m1 start: training of $D3M on $MROWS; ranking mode $RMODE; $(free_gb) GB free on / ==="
[ -s "$MROWS" ] && [ -s "$MD/control.json" ] || { log "  the mined rows or their check are missing: m1 stops"; exit 1; }
if [ -d "models/$D3M" ]; then log "  models/$D3M is present: not trained again"
else
    [ "$RMODE" = gc ] || { log "  ranking mode is $RMODE, arm-b1-rc-d3 was trained in gc: m1 stops"; exit 1; }
    "$PY" - "$C/b1_rc_d3.yaml" "$CFG" "$MROWS" <<'PYEOF' || { log "  the config FAILED: m1 stops"; exit 1; }
import re, sys
base, out, rows = sys.argv[1:4]
s = open(base, encoding="utf-8").read()
def sub(pattern, repl):
    global s
    s, n = re.subn(pattern, repl, s, flags=re.M)
    assert n == 1, pattern
sub(r"^runs_dir: runs/arm-b1-rc-d3$", "runs_dir: runs/arm-b1-rc-d3m")
sub(r"^train_data: datasets/arms/n5-plus-kj-mined-dose3\.jsonl$", "train_data: " + rows)
s = s.replace("# Queue b1c, version R-c', the dose3 round:", "# Queue m: the dose3 round of R-c' again, on the dose3 rows with negatives mined by R-c' itself (written by queue_m_m1.sh from b1_rc_d3.yaml; only the two\n# lines runs_dir and train_data differ). The text of the original follows.\n# Queue b1c, version R-c', the dose3 round:", 1)
open(out, "w", encoding="utf-8").write(s)
PYEOF
    GC=$(mkcfg "$CFG" gc) || { log "  the gc config FAILED: m1 stops"; exit 1; }
    DIFF=$(diff <(grep -v '^#' "$C/b1_rc_d3_gc.yaml") <(grep -v '^#' "$GC") | grep -E '^[<>]' | sed -E 's/^[<>] //' | sort -u | tr '\n' '|')
    log "  $GC against b1_rc_d3_gc.yaml, lines that differ: $DIFF"
    [ "$(diff <(grep -v '^#' "$C/b1_rc_d3_gc.yaml") <(grep -v '^#' "$GC") | grep -c -E '^[<>]')" = 4 ] || { log "  the configs differ in more than runs_dir and train_data: m1 stops"; exit 1; }
    B=$(both_keys arm-b1-rc-s1p4) || { log "  models/arm-b1-rc-s1p4 does not carry the head bias under both keys ($B): m1 stops"; exit 1; }
    log "  start models/arm-b1-rc-s1p4: head bias under both keys, mean $B (as when arm-b1-rc-d3 was trained)"
    train_rank "${D3M#arm-}" "$CFG"
fi
[ -d "models/$D3M" ] || { log "  $D3M was not trained (logs/arm_${D3M#arm-}.log): m1 stops"; exit 1; }
to_dd "$D3M"
log "=== m m1 done ($(date '+%d.%m %H:%M')); training time $(tsec "$D3M") s (arm-b1-rc-d3: 29386 s) ==="
