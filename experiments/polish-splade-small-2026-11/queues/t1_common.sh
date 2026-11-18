# Shared by the stages of queue t1 (18.11): arms of the static query encoder in format 2 (static-sparse-query/2, path B)
# over the index of the frozen full model, each started from the released table before its pruning (phr2-k8-kd-r2).
# The reference is the released pruned table phr2-k8-kd-r2-mw020 (tiny10 60.67, heldout8 39.20). Every arm gets tiny10
# and its cost (dims and postings per query); an arm at +0.8 or more gets heldout8 at once. An arm is skipped when less
# time is left before the deadline of the last start (16:30) than it needs. Sourced by queue_t1_<stage>.sh; state in
# $T1/state.tsv, arms in $T1/arms.tsv. `source` reads the whole file first, so it may be replaced between stages.
unset RESULTS_ROOT REGIMES_ROOT
export QUEUE_TAG=${QUEUE_TAG:-t1}
source experiments/polish-splade-small-2026-11/queues/p1_common.sh
SM2="models/static2-$FULL"; T1="$RS/t1"; P1="$T1"; ST="$T1/state.tsv"; ARMS="$T1/arms.tsv"
mkdir -p "$T1" "$SM2"; touch "$ST" "$ARMS"
REF="$T-mw020"; REF_T10=60.67; REF_H8=39.20; H8_AT=0.8
DEADLINE=${T1_DEADLINE:-2026-11-18 16:30}
KD_TEXTS=datasets/kd/kd_v1.jsonl

pause_point() { local said=0; while [ -e "$LOGS/b1.pause" ]; do [ "$said" = 0 ] && { log "  paused by logs/b1.pause (remove it to continue)"; said=1; }; sleep 60; done; }
left_min() { echo $(( ($(date -d "$DEADLINE" +%s) - $(date +%s)) / 60 )); }
fits() {  # fits MINUTES WHAT: true when at least MINUTES are left before the deadline of the last start
    local l; l=$(left_min); [ "$l" -ge "$1" ] && return 0
    log "  $2 needs about $1 min and $l min are left before $DEADLINE: skipped"; return 1
}
lab2() { echo "asym-$FULL-q-static2-$1"; }
t2()   { lbv "$(lab2 "$1")" tiny10; }
h2()   { lbv "$(lab2 "$1")" heldout8; }
h2n()  { regime_mean "$REGIMES_ROOT/quantized/$(lab2 "$1")/heldout8.json" 2>/dev/null | awk '{print $2}'; }
task_of() {  # task_of NAME SUBSTRING: nDCG@10 of one tiny10 task of an arm
    "$PY" -c "
import json,sys
d=json.load(open(sys.argv[1]))
for t,x in d.get('tasks', {}).items():
    if sys.argv[2] in t: print('%.2f' % x); break" "$REGIMES_ROOT/quantized/$(lab2 "$1")/tiny10.json" "$2" 2>/dev/null
}
real_dir() { [ -d "$1" ] && [ ! -L "$1" ] || { log "  $1 is missing or is a link: not used"; return 1; }; }
ev2() {  # ev2 NAME [TASKSET]: asymmetric evaluation, queries from $SM2/NAME, the index of the frozen model
    [ -e "$SM2/$1" ] || { log "  ev2 $1: $SM2/$1 missing"; return 1; }
    PIRB_QUERY_MODEL="$SM2/$1" regime quantized "$(lab2 "$1")" "$DOC" "${2:-tiny10}" 16
}
h8b() {  # h8b NAME: asymmetric heldout8 with all 8 tasks (fiqa-pl alone and merged when it failed in the batch run)
    ev2 "$1" heldout8
    if [ "$(h2n "$1")" = 7 ]; then
        log "  $1: heldout8 has 7 tasks; fiqa-pl alone"
        PIRB_QUERY_MODEL="$SM2/$1" regime quantized "$(lab2 "$1")" "$DOC" heldout8_fiqa 8 && "$PY" scripts/merge_regime_task.py --into "$REGIMES_ROOT/quantized/$(lab2 "$1")/heldout8.json" \
            --from "$REGIMES_ROOT/quantized/$(lab2 "$1")/heldout8_fiqa.json" --n-tasks 8 | while read -r l; do log "  $l"; done
    fi
    [ "$(h2n "$1")" = 8 ] || { log "  $1: heldout8 is not complete ($(h2n "$1") tasks)"; return 1; }
}
cost2() {  # cost2 NAME: dims and postings per query on the cost sample -> $T1/cost_NAME.json, state pq: dq: pqa: dqa: pqr:
    local n="$1" out="$T1/cost_$1.json" s
    [ -n "$(sget "pq:$n")" ] && return 0
    [ -e "$SM2/$n" ] || return 1
    wait_gpu_free; wait_ram; s=$SECONDS
    ORPHAN_GUARD_EXEMPT=1 timeout -k 60 2400 "$PY" scripts/splade_index_cost_asym.py --doc-model "full=$DOC" --query "$n=$SM2/$n" --output-json "$out" > "$LOGS/t1_cost_$n.log" 2>&1 \
        || { log "  cost $n FAILED (logs/t1_cost_$n.log)"; record "t1:cost:$n" FAILED "-" "$((SECONDS - s))s"; return 1; }
    "$PY" - "$out" <<'PYEOF' | while IFS=$'\t' read -r k v; do sset "$k" "$v"; done
import json, sys
d = json.load(open(sys.argv[1]))
for name, r in d["pairs"].items():
    a = r.get("per_task", {}).get("arguana-pl", {}); w = r.get("without_arguana", {})
    print("pq:%s\t%.0f" % (name, r["postings_per_query"]))
    print("dq:%s\t%.1f" % (name, r["query_active_mean"]))
    print("pqa:%s\t%.0f" % (name, a.get("postings_per_query", 0)))
    print("dqa:%s\t%.1f" % (name, a.get("query_active_mean", 0)))
    print("pqr:%s\t%.0f" % (name, w.get("postings_per_query", 0)))
PYEOF
    record "t1:cost:$n" ok "-" "$((SECONDS - s))s"
}
stats2() {  # stats2 NAME: size and parameters of an encoder folder -> state mb: (tensors), du: (folder), par: (table slots), xpar: (parameters beyond the table)
    local n="$1"
    [ -n "$(sget "du:$n")" ] && return 0
    timeout -k 30 600 "$PY" -m distill.static_v2 stats --model "$SM2/$n" > "$T1/stats_$n.json" 2> "$LOGS/t1_stats_$n.log" || { log "  stats $n FAILED (logs/t1_stats_$n.log)"; return 1; }
    "$PY" - "$T1/stats_$n.json" "$n" <<'PYEOF' | while IFS=$'\t' read -r k v; do sset "$k" "$v"; done
import json, sys
d = json.load(open(sys.argv[1])); n = sys.argv[2]
print("mb:%s\t%s" % (n, d.get("megabytes")))
print("xpar:%s\t%s" % (n, d.get("extra_parameters")))
for key in ("slots", "active_slots", "nonzero_slots", "weights", "rows"):
    if d.get(key) is not None:
        print("%s:%s\t%s" % (key, n, d[key]))
PYEOF
    sset "du:$n" "$(du -sh "$SM2/$n" | cut -f1)"
}
convert2() {  # convert2 SRC_FOLDER NAME [static_v2 convert switches]: a CPU step of its own
    local src="$1" n="$2"; shift 2
    [ -d "$SM2/$n" ] && return 0
    [ -e "$src" ] || { log "  convert $n: $src missing"; return 1; }
    wait_gpu_free; wait_ram
    timeout -k 60 900 "$PY" -m distill.static_v2 convert --model "$src" --out "$SM2/$n" "$@" > "$LOGS/t1_convert_$n.log" 2>&1 || { log "  convert $n FAILED (logs/t1_convert_$n.log): $(tail -n 1 "$LOGS/t1_convert_$n.log" | cut -c1-200)"; return 1; }
    real_dir "$SM2/$n" && log "  converted $n from $src ($*)"
}
kd2() {  # kd2 NAME INIT_FOLDER [train_static args]: ranking training on pool r2 with the baseline recipe (lr 5e-3, 3 epochs) + the given options -> $SM2/NAME
    local n="$1" init="$2" run="runs/static2-$FULL-$1" s; shift 2
    [ -d "$SM2/$n" ] && return 0
    [ -d "$init" ] || { log "  train $n: init $init missing"; return 1; }
    wait_gpu_free; wait_ram; s=$SECONDS; log "train $n from $init on $(basename "$POOL2") ($*)"
    ORPHAN_GUARD_EXEMPT=1 timeout -k 60 3600 "$PY" -m distill.train_static --pool "$POOL2" --init "$init" --out "$run" --lr 5e-3 --epochs 3 "${TRAIN[@]}" "$@" > "$LOGS/t1_train_$n.log" 2>&1
    [ -d "$run/final" ] || { log "  train $n FAILED after $((SECONDS - s))s (logs/t1_train_$n.log): $(tail -n 1 "$LOGS/t1_train_$n.log" | cut -c1-200)"; record "t1:train:$n" FAILED "-" "$((SECONDS - s))s"; return 1; }
    cp -rL "$run/final" "$SM2/$n" && real_dir "$SM2/$n" || return 1
    cp "$run/static_summary.json" "$RS/static2-$n.json" 2>/dev/null
    log "  train $n done in $((SECONDS - s))s: val top1 $(sval "static2-$n" top1_agreement val_init) -> $(sval "static2-$n" top1_agreement) (released table 0.6850, probe gate32 0.7105, oracle weights 0.7905), dims/query $(sval "static2-$n" dims_per_query)"
    record "t1:train:$n" ok "$(sval "static2-$n" top1_agreement)" "$((SECONDS - s))s"
}
vcos() {  # vcos RUN [epochs_back EPOCHS]: the final validation cosine of a vector-stage run; with two more arguments the gain of its last epoch
    "$PY" - "$LOGS/t1_vec_$1.log" "${2:-}" "${3:-}" <<'PYEOF' 2>/dev/null
import json, sys
rows = []
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.strip()
    if line.startswith("{") and '"cosine"' in line:
        try: rows.append(json.loads(line))
        except ValueError: pass
if not rows: raise SystemExit
last = rows[-1]
if not sys.argv[2]:
    print("%.4f" % last["cosine"])
else:
    per_epoch = last["step"] / float(sys.argv[3])
    before = [r for r in rows if r["step"] <= last["step"] - per_epoch]
    print("%.4f" % (last["cosine"] - before[-1]["cosine"]) if before else "")
PYEOF
}
vec2() {  # vec2 NAME: fit the non-table parameters of $SM2/NAME to the teacher's query vectors on every kd_v1 query (the corpus has fewer than
          # 800 000), 4 epochs; when the validation cosine gained at least 0.001 in the last epoch, 2 more epochs from that point with the learning
          # rate a 6-epoch linear schedule would have there (3e-3). VEC = the run folder whose final/ has the higher validation cosine
    local n="$1" run="runs/static2-$FULL-$1-vec4" run2="runs/static2-$FULL-$1-vec6" s c4 g c6
    VEC=""
    if [ ! -d "$run/final" ]; then
        wait_gpu_free; wait_ram; s=$SECONDS; log "  vector stage of $n: every kd_v1 query, 4 epochs"
        ORPHAN_GUARD_EXEMPT=1 timeout -k 60 7200 "$PY" -m distill.train_static_vec --teacher "$DOC" --init "$SM2/$n" --texts "$KD_TEXTS" --kinds query --n 0 \
            --train extra --extra-lr 1e-2 --epochs 4 --out "$run" > "$LOGS/t1_vec_$n-vec4.log" 2>&1
        log "  vector stage of $n: exit $? in $((SECONDS - s))s: $(tail -n 1 "$LOGS/t1_vec_$n-vec4.log" | cut -c1-260)"; record "t1:vec:$n" "$([ -d "$run/final" ] && echo ok || echo FAILED)" "-" "$((SECONDS - s))s"
    fi
    [ -d "$run/final" ] || return 1
    VEC="$run"; c4=$(vcos "$n-vec4"); g=$(vcos "$n-vec4" back 4)
    log "  vector stage of $n: validation cosine $c4 after 4 epochs, +$g in the last epoch (the probe: 0.8929 after 2 epochs on the same queries)"
    if [ "$(gte "${g:-0}" 0.001)" = 1 ]; then
        if [ ! -d "$run2/final" ] && fits 25 "2 more epochs of the vector stage of $n"; then
            wait_gpu_free; wait_ram; s=$SECONDS; log "  the cosine is still rising: 2 more epochs (lr 3e-3)"
            ORPHAN_GUARD_EXEMPT=1 timeout -k 60 3600 "$PY" -m distill.train_static_vec --teacher "$DOC" --init "$run/final" --texts "$KD_TEXTS" --kinds query --n 0 \
                --train extra --extra-lr 3e-3 --epochs 2 --out "$run2" > "$LOGS/t1_vec_$n-vec6.log" 2>&1
            log "  2 more epochs: exit $? in $((SECONDS - s))s: $(tail -n 1 "$LOGS/t1_vec_$n-vec6.log" | cut -c1-260)"; record "t1:vec6:$n" "$([ -d "$run2/final" ] && echo ok || echo FAILED)" "-" "$((SECONDS - s))s"
        fi
        if [ -d "$run2/final" ]; then
            c6=$(vcos "$n-vec6")
            [ "$(gte "${c6:-0}" "$c4")" = 1 ] && VEC="$run2"
            log "  vector stage of $n: validation cosine $c6 after 6 epochs against $c4 after 4: the ranking stage starts from $(basename "$VEC")"
        fi
    else log "  the cosine has stopped rising: no further epochs"; fi
    sset "vcos:$n" "$([ "$VEC" = "$run2" ] && echo "$c6 (6 epochs)" || echo "$c4 (4 epochs)")"
}
arm() {  # arm NAME NOTE: register a measured arm; the best one within the postings limit goes to state best; heldout8 at once from +$H8_AT
    local n="$1" v d b
    v=$(t2 "$n"); [ -n "$v" ] || { log "  $n: no tiny10: not registered"; return 1; }
    stats2 "$n"
    cut -f1 "$ARMS" | grep -q -x -F -- "$n" || printf '%s\t%s\n' "$n" "${2:-}" >> "$ARMS"
    d=$(fsub "$v" "$REF_T10")
    log "  ARM $n: tiny10 $v ($d against $REF $REF_T10; arguana-pl $(task_of "$n" arguana)), $(sget "dq:$n") dims/query, $(sget "pq:$n") postings/query (limit $MAX_POSTINGS), folder $(sget "du:$n"), parameters beyond the table $(sget "xpar:$n")"
    within "$n" || { log "  $n is over the postings limit: not a candidate"; return 0; }
    b=$(sget best)
    if [ -z "$b" ] || [ "$(gte "$v" "$(t2 "$b")" 0.005)" = 1 ]; then sset best "$n"; log "  best arm so far: $n ($v)"; fi
    if [ "$(gte "$v" "$REF_T10" "$H8_AT")" = 1 ] && [ -z "$(h2 "$n")" ]; then
        log "  $n is at +$H8_AT or more: heldout8 now"; h8b "$n" && log "  $n: heldout8 $(h2 "$n") against $REF_H8 of $REF"
    fi
    ttable
}
ttable() {  # the arms so far as a markdown table -> $T1/arms.md
    {
        echo "| encoder | tiny10 | vs \`$REF\` | arguana-pl | heldout8 | dims/query | postings/query | arguana-pl: dims / postings | other tasks: postings | folder | parameters beyond the table | note |"
        echo "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
        echo "| \`$REF\` (released, format 1) | $REF_T10 | reference | $("$PY" -c "
import json,sys
d=json.load(open(sys.argv[1]))
for t,x in d.get('tasks', {}).items():
    if 'arguana' in t: print('%.2f' % x); break" "$REGIMES_ROOT/quantized/$(lab "$REF")/tiny10.json" 2>/dev/null) | $REF_H8 | 75.9 | 9651 | 322.3 / 37628 | 6154 | $(du -sh "$SM/$REF" | cut -f1) | 0 | weights below 0.20 dropped |"
        local n v
        while IFS=$'\t' read -r n note; do
            v=$(t2 "$n")
            echo "| \`$n\` | $v | $([ -n "$v" ] && fsub "$v" "$REF_T10") | $(task_of "$n" arguana) | $(h2 "$n") | $(sget "dq:$n") | $(sget "pq:$n") | $(sget "dqa:$n") / $(sget "pqa:$n") | $(sget "pqr:$n") | $(sget "du:$n") | $(sget "xpar:$n") | $note |"
        done < "$ARMS"
        echo; echo "Format 2 (\`static-sparse-query/2\`), queries over the index of \`$FULL\`; unpruned released table \`$T\` 60.74 / 39.24 at 89.7 dims and 11 764 postings per query; oracle \`weights\` 62.98 (+2.24 over the unpruned table); full model 65.06 / 43.64. Best arm within $MAX_POSTINGS postings/query: \`$(sget best)\`."
    } > "$T1/arms.md"
}
