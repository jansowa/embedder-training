#!/usr/bin/env bash
# Queue m, stage m4 (about 1.1 h + 20 min): the 23 tasks of the best 124 M candidate on the 19 tasks when it beats
# R-c'-d3 (56.652; its 23 tasks 59.01, the frozen model 58.80), then the GPU encoding speed of the best 124 M
# candidate next to the frozen 82 M model (release.gpu_bench, fp16 eager, GPU only; so far only an estimate of
# "about 2 x slower"). No package of the 124 M model is made here: that is the user's decision.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=m4 MIN_RAM_GB=6
export WANDB_MODE=offline PYTHONUNBUFFERED=1
source scripts/queue_lib.sh
source "$EXP_ROOT/queues/arm_common.sh"
source "$EXP_ROOT/queues/release_common.sh"
source "$EXP_ROOT/queues/b2_common.sh"
source "$EXP_ROOT/queues/m_common.sh"
guard_alive
m_refs
BEST=$(best_cand --metric m19 --exclude "$FULL" | cut -f1); BEST=${BEST:-$RC}
log "=== m m4 start: best 124 M candidate on the 19 tasks: $BEST $(m19 "$BEST") (R-c' $RC $(m19 "$RC"), frozen $(m19 "$FULL")) ==="
N23="No 124 M candidate of this queue beats R-c' on the 19 tasks, so no further 23 tasks were measured (R-c' $(m23 "$RC"), frozen model $(m23 "$FULL"))."
if [ "$BEST" != "$RC" ] && [ "$(gte "$(m19 "$BEST")" "$(m19 "$RC")" 0.0005)" = 1 ]; then
    for ts in heldout2_czywiesz heldout2_gpt35wiki heldout2_quora heldout2_poquad; do h2task "$BEST" "$ts"; log "  $BEST $ts $(lbv "$BEST" "$ts")"; done
    N23="23 tasks of \`$BEST\`: $(m23 "$BEST") (R-c' $(m23 "$RC"), frozen model $(m23 "$FULL"))."
    log "  $N23"
else log "  $BEST does not beat R-c': no further 23 tasks"; fi
pause_point
V="${DRIVE:-/media/jsowa/6aaaf1ac-2d6f-44c6-9a39-a59761abdadf}/FlagEmbedding-venvs/gpuq/bin/python"; [ -x "$V" ] || V="$PY"
gbench() {  # gbench LABEL: release.gpu_bench fp16 eager -> $MD/gpu_bench_LABEL.json
    local out="$MD/gpu_bench_$1.json" s
    [ -s "$out" ] && return 0
    wait_gpu_free; wait_ram; s=$SECONDS
    ORPHAN_GUARD_EXEMPT=1 timeout -k 60 1800 "$V" -m release.gpu_bench --model "models/$1" --variants fp16:eager --out "$out" > "$LOGS/m_gpu_bench_$1.log" 2>&1 \
        || { [ "$V" != "$PY" ] && ORPHAN_GUARD_EXEMPT=1 timeout -k 60 1800 "$PY" -m release.gpu_bench --model "models/$1" --variants fp16:eager --out "$out" > "$LOGS/m_gpu_bench_$1.log" 2>&1; }
    log "  gpu_bench $1: $([ -s "$out" ] && echo ok || echo FAILED) in $((SECONDS - s))s: $(grep -E "^\| *fp16" "$LOGS/m_gpu_bench_$1.log" | tail -n 1 | cut -c1-300)"
    record "gpu-bench:$1" "$([ -s "$out" ] && echo ok || echo FAILED)" "-" "$((SECONDS - s))s"
}
gbench "$FULL"; gbench "$BEST"
SPEED=$(for l in "$FULL" "$BEST"; do echo "\`$l\`:"; echo; grep -E "^\|" "$LOGS/m_gpu_bench_$l.log" 2>/dev/null | cut -c1-400; echo; done)
{ echo "## m4: the 23 tasks and the GPU speed"; echo
  echo "Best 124 M candidate on the 19 tasks: \`$BEST\` $(lbs "$BEST") / trec-covid $(tc "$BEST"), $(m19 "$BEST") (R-c' \`$RC\` $(m19 "$RC"), frozen model $(m19 "$FULL")). $N23"; echo
  echo "GPU encoding speed (RTX 3060 Ti, \`release.gpu_bench\`, fp16 eager; one run after the other in this stage):"; echo; echo "$SPEED"
  echo "No package of the 124 M model was made."; } > "$MD/notes_m4.md"
msummary "Add the m results: the 23 tasks and the GPU speed of the best 124 M candidate"
log "=== m m4 done ($(date '+%d.%m %H:%M')) ==="
