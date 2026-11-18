#!/usr/bin/env bash
# Queue m, stage m3b = stage m3 again (18.11 23:32 it measured nothing: its check asked for the head bias under both keys, and
# scripts/merge_splade_weights.py writes it under lm_head.bias alone; the soups themselves were merged right, mean bias -1.275).
# Here the mean of lm_head.bias is checked; the measured forms are copies by biased2 and carry both keys.
# Stage m3 (about 45 min per soup + 45 min): soups of the R-c' lineage, merged from the copies with both bias
# keys (the merge script loads in fp32 and reads a bias kept under one key as zero); the mean head bias of every soup
# is checked (about -1.27). Uniform averages of the raw weights; every member starts from models/arm-b1-rc-s1p4.
#   soup2-b1-rcd-fact20      R-c'-d3 + fact20 (the soup of 17.11 was merged without the bias; this replaces it)
#   soup-b1-rcd-d3m          R-c'-d3 + d3m
#   soup-b1-rcd-d3m-fact20   R-c'-d3 + d3m + fact20
# Each in its first form within both limits: tiny10 and trec-covid. The best of the three on those 11 tasks: heldout8.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=m3b MIN_RAM_GB=6
export WANDB_MODE=offline PYTHONUNBUFFERED=1
source scripts/queue_lib.sh
source "$EXP_ROOT/queues/arm_common.sh"
source "$EXP_ROOT/queues/release_common.sh"
source "$EXP_ROOT/queues/b2_common.sh"
source "$EXP_ROOT/queues/m_common.sh"
guard_alive
log "=== m m3b start: soups of R-c'-d3, d3m and fact20 (the stage m3 again with the bias check repaired) ==="
head_bias() {  # head_bias MODEL: the mean of lm_head.bias of models/MODEL (the merge tool writes this key alone)
    "$PY" -c "
import sys
from safetensors import safe_open
with safe_open(sys.argv[1], 'pt') as f:
    print('%.4f' % float(f.get_tensor('lm_head.bias').float().mean()))" "models/$1/model.safetensors" 2>/dev/null
}
m_refs
for m in "$RCRAW" "$D3M" "$FA"; do bias000 "$m" || { log "  no copy of $m with both bias keys: m3 stops"; exit 1; }; done
msoup() {  # msoup NAME DESCRIPTION MODEL...: soup of the -bias000 copies, bias check, data drive, first form within the limits, tiny10 + trec-covid, candidate line
    local name="$1" desc="$2" b members=(); shift 2
    for m in "$@"; do members+=("$m-bias000"); done
    mksoup "$name" uniform "${members[@]}" || return 1
    b=$(head_bias "$name"); [ -n "$b" ] || { log "  $name: no lm_head.bias in the soup: not measured"; return 1; }
    log "  $name: mean head bias $b (members about -1.27)"
    [ "$(gte "$b" -1.6)" = 1 ] && [ "$(gte -0.9 "$b")" = 1 ] || { log "  $name: the mean bias is not near -1.27: the soup was merged wrongly, not measured"; return 1; }
    sset_bias "$name" "$b"
    to_dd "$name"
    form_fit2 "$name" || return 1
    measure11 "$PICK"
    cand m3 "$desc" "$PICK" "$name" "$desc"
    pause_point
}
: > "$MD/soup_bias.tsv"
sset_bias() { printf '%s\t%s\n' "$1" "$2" >> "$MD/soup_bias.tsv"; }
msoup soup2-b1-rcd-fact20 "soup R-c'-d3 + fact20" "$RCRAW" "$FA"
msoup soup-b1-rcd-d3m "soup R-c'-d3 + d3m" "$RCRAW" "$D3M"
msoup soup-b1-rcd-d3m-fact20 "soup R-c'-d3 + d3m + fact20" "$RCRAW" "$D3M" "$FA"
BEST=$(best_cand --stages m3 --metric m11 | cut -f1)
if [ -n "$BEST" ]; then
    h8 "$BEST"
    log "  best soup on the 11 tasks: $BEST $(lbs "$BEST") / trec-covid $(tc "$BEST"), 19 tasks $(m19 "$BEST") (R-c' $(m19 "$RC"), frozen $(m19 "$FULL")); $(dims "$BEST") dims/doc, $(pq "$FORMS/$BEST.json" "$BEST") postings/query"
else log "  no soup was measured"; fi
{ echo "## m3: soups"; echo
  echo "Uniform averages of the raw weights, merged from the copies with both bias keys (\`-bias000\`); mean head bias of the soups: $(tr '\t' ' ' < "$MD/soup_bias.tsv" 2>/dev/null | tr '\n' ';' | sed 's/;$//; s/;/, /g') (members about -1.27). Each soup was read on tiny10 and trec-covid in its first form within the limits; heldout8 went to the best of them on those 11 tasks: \`${BEST:-none}\` $(lbs "${BEST:-none}") / trec-covid $(tc "${BEST:-none}"), mean of the 19 tasks $(m19 "${BEST:-none}") (R-c' $(m19 "$RC"), frozen model $(m19 "$FULL"))."; } > "$MD/notes_m3.md"
msummary "Add the m results: soups of the 124 M model with the arm of its own negatives"
log "=== m m3b done ($(date '+%d.%m %H:%M')) ==="
