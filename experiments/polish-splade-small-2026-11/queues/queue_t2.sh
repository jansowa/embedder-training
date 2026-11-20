#!/usr/bin/env bash
# Queue t2 (19.11), one arm per call: the static query table of the release recipe trained on a query-bank sample.
#   bash queue_t2.sh v1     T-v1:   kd-queries-v1.jsonl (1 074 091 queries)
#   bash queue_t2.sh wide   T-wide: kd-queries-v1-wide.jsonl (1 849 044 queries, a superset of v1)
# The recipe of the released table phr2-k8-kd-r2-mw020 (queue st1 + the pruning of p2) step by step, same teacher and
# document side (the frozen full model), same 250 000 passages (the passage lines of kd_v1 are kept verbatim, so the
# seeded sample of the miner does not change); only the queries change:
#   0  corpus = passages of kd_v1 + the queries of the bank sample (scripts/bank_query_corpus.py); how many kd_v1
#      queries are in the bank is counted first, and when most are missing the arm gets the union of both sets; the
#      2 000 held-out queries of the released pool r2 are left out of every arm: they are the common control set
#   1  credit-k32 -> credit-k8 and phr2-k32 -> phr2-k8 credited on ALL queries of the arm
#   2  pool 1 (seed 42; students idf + credit-k32), credit-k8-kd and phr2-k8-kd, 2 epochs
#   3  pool 2 (seed 7; students = the two trained tables), phr2-k8-kd-r2, 3 epochs
#   4  phr2-k8-kd-r2-mw020 (weights below 0.20 dropped)
#   5  top-1 on the control set, dims and postings per query on the cost sample, tiny10, heldout8, the size
# Queries per pool: $NQ (600 000 by default; the released table: 120 000). distill.train_static keeps the rows of a
# pool in memory (3.8 kB per row measured): a pool of every v1 query needs about 8.5 GB, of every wide query about
# 12 GB, on a box with 15 GB. The two pools are sampled separately, so about 80 % of the v1 queries are seen at least
# once. Every GPU step runs in a systemd scope with a memory cap (it is killed there instead of hanging the box); when
# a pool of $NQ queries does not fit, the arm is repeated once with half of it.
# First run (19.11, 03:34-04:47): both arms lost their pool mining to that cap. The encoding of the 250 000 passages
# alone leaves about 10 GB of resident memory (freed per-batch buffers that glibc keeps between the row arrays; the
# finished matrix has 0.5 GB), the released recipe ran uncapped. Since then distill.static_pool.encode_texts returns
# the freed pages while it encodes and prints the host memory, the miner runs with a fixed mmap threshold, and a
# mining that still dies under the cap is repeated once under $T2_MEM_MINE2 (12 GB).
# A candidate for the release (the user's rule): better than mw020 on tiny10 AND heldout8, within 16 807
# postings/query; then the Sentence Transformers module and its agreement check are made (no package).
# Always exits 0: the stages after it in queue m do not depend on it; a failure is logged as ARM ... FAILED.
ARM="${1:?arm: v1 or wide}"
cd "$(dirname "$0")/../../.." || exit 1
unset RESULTS_ROOT REGIMES_ROOT
export QUEUE_TAG="t2$ARM"
source experiments/polish-splade-small-2026-11/queues/p1_common.sh
BANK="${T2_BANK:-/media/jsowa/6aaaf1ac-2d6f-44c6-9a39-a59761abdadf/work/kitchen-data/query-bank-v1/samples}"
case "$ARM" in
    v1)   QFILE="$BANK/kd-queries-v1.jsonl" ;;
    wide) QFILE="$BANK/kd-queries-v1-wide.jsonl" ;;
    *)    echo "unknown arm $ARM" >&2; exit 0 ;;
esac
REL="$SM"; RELPOOL1="cache/static_pools/kd-$FULL"; RELPOOL="$POOL2"; REF="$T-mw020"; REF_T10=60.67; REF_H8=39.20; REF_DQ=75.9; REF_PQ=9651
KD=datasets/kd/kd_v1.jsonl
SM="models/static-$FULL-bank"; T2="$RS/t2"; P1="$T2"; ST="$T2/state.tsv"; ARMS="$T2/arms.tsv"; SUM="$RESULTS_ROOT/summary_t2.md"
mkdir -p "$SM" "$T2" cache/static_bank models/st; touch "$ST" "$ARMS"
lab() { echo "asym-$FULL-q-staticbank-$1"; }
CORPUS="cache/static_bank/kdp-$ARM.jsonl"
CAP_OK=0; systemd-run --user --scope -q -p MemoryMax=1G true 2>/dev/null && CAP_OK=1
runc() {  # runc CAP SECONDS COMMAND...: in a systemd scope with that memory cap and no swap (when scopes work here)
    local cap="$1"; shift
    if [ "$CAP_OK" = 1 ]; then ORPHAN_GUARD_EXEMPT=1 systemd-run --user --scope -q -p "MemoryMax=$cap" -p MemorySwapMax=0 timeout -k 60 "$@"
    else ORPHAN_GUARD_EXEMPT=1 timeout -k 60 "$@"; fi
}
run() { runc "${T2_MEM:-10G}" "$@"; }      # run SECONDS COMMAND...
pause_point() { local said=0; while [ -e "$LOGS/b1.pause" ]; do [ "$said" = 0 ] && { log "  paused by logs/b1.pause (remove it to continue)"; said=1; }; sleep 60; done; }
stat_of() { "$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get(sys.argv[2], ''))" "$CORPUS.stats.json" "$1" 2>/dev/null; }

log "=== t2 $ARM start ($(date '+%d.%m %H:%M')): the released table recipe on $(basename "$QFILE"); reference $REF $REF_T10 / $REF_H8 at $REF_DQ dims and $REF_PQ postings per query; memory cap $([ "$CAP_OK" = 1 ] && echo "${T2_MEM:-10G} per step (systemd scope, no swap)" || echo none); $(free_gb) GB free on / ==="
[ -s "$QFILE" ] || { log "  ARM T-$ARM FAILED: $QFILE missing"; exit 0; }
[ -f "$REL/idf/static_query.json" ] && [ -f "$REL/$REF/static_query.json" ] && [ -f "$RELPOOL/pool.json" ] || { log "  ARM T-$ARM FAILED: the released tables or the pool r2 are missing"; exit 0; }
need_space || { log "  ARM T-$ARM FAILED: not enough space on /"; exit 0; }
wait_gpu_free; wait_ram
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 ORPHAN_GUARD_EXEMPT=1 timeout -k 30 1800 "$PY" -m pytest -q tests/test_distill_static_mine.py tests/test_bank_query_corpus.py -p no:cacheprovider > "$LOGS/t2_tests_$ARM.log" 2>&1; rc=$?
log "  unit tests (tests/test_distill_static_mine.py, tests/test_bank_query_corpus.py): exit $rc: $(tail -n 1 "$LOGS/t2_tests_$ARM.log" | cut -c1-200)"
[ $rc = 0 ] || { log "  ARM T-$ARM FAILED: the tests of the miner fail (logs/t2_tests_$ARM.log)"; exit 0; }

# --- 0. the corpus of the arm
if [ ! -s "$CORPUS" ] || [ ! -s "$CORPUS.stats.json" ]; then
    wait_ram; s=$SECONDS
    run 3600 "$PY" scripts/bank_query_corpus.py --kd "$KD" --bank "$QFILE" --control-pool "$RELPOOL" --val-rows 2000 --seed 42 --out "$CORPUS" > "$LOGS/t2_corpus_$ARM.log" 2>&1 \
        || { log "  ARM T-$ARM FAILED: the corpus was not built (logs/t2_corpus_$ARM.log): $(tail -n 1 "$LOGS/t2_corpus_$ARM.log" | cut -c1-200)"; exit 0; }
    record "t2:corpus:$ARM" ok "-" "$((SECONDS - s))s"
fi
log "  corpus $CORPUS: $(tail -n 1 "$LOGS/t2_corpus_$ARM.log" | cut -c1-400)"
NQALL=$(stat_of queries_written)

build() {  # build NAME PHRASES: credited table $ARM-NAME-k32 on every query of the arm (PHRASES 0 = token rows only) and its cut -k8
    local name="$ARM-$1" ph="$2" extra=() s n
    [ "$ph" != 0 ] && extra=(--phrases "$ph" --phrase-min-count 5 --max-phrases 200000)
    for n in 0 900000; do
        [ -f "$SM/$name-k32/static_query.json" ] && break
        wait_gpu_free; wait_ram; s=$SECONDS; log "build $name-k32 (phrases $ph, $([ "$n" = 0 ] && echo "all $NQALL queries" || echo "a sample of $n queries: the full set did not fit"))"
        run 10800 "$PY" -m distill.static_query build --out "$SM/$name-k32" --init credit --teacher "$DOC" --texts "$CORPUS" \
            --kinds query --n "$n" --top-k 32 --min-count 3 --batch-size 64 --device cuda --dtype fp16 "${extra[@]}" > "$LOGS/t2_build_$name.log" 2>&1
        if [ -f "$SM/$name-k32/static_query.json" ]; then
            log "build $name-k32 done in $((SECONDS - s))s: $("$PY" -c "import json;d=json.load(open('$SM/$name-k32/static_query.json'));print('rows', d.get('rows'), 'phrases', d.get('phrases'))")"
            record "t2:build:$name" ok "-" "$((SECONDS - s))s"; sset "buildn:$name" "$n"
        else log "build $name-k32 FAILED after $((SECONDS - s))s (logs/t2_build_$name.log): $(tail -n 1 "$LOGS/t2_build_$name.log" | cut -c1-200)"; record "t2:build:$name" FAILED "-" "$((SECONDS - s))s"; fi
    done
    [ -f "$SM/$name-k32/static_query.json" ] || return 1
    [ -f "$SM/$name-k8/static_query.json" ] || "$PY" -m distill.static_query prune --model "$SM/$name-k32" --out "$SM/$name-k8" --top-k 8 > "$LOGS/t2_prune_$name.log" 2>&1
    [ -f "$SM/$name-k8/static_query.json" ]
}
mine() {  # mine POOL_DIR SEED RELEASED_POOL [--student ...]: 250 000 passages (the sample of the released pool with that seed) and $NQ queries of the arm
    local pool="$1" seed="$2" relpool="$3" s cap name mlog; shift 3
    [ -f "$pool/pool.json" ] && return 0
    name=$(basename "$pool"); mlog="$LOGS/t2_mine_$name.log"
    for cap in "${T2_MEM:-10G}" "${T2_MEM_MINE2:-12G}"; do
        need_space || return 1; wait_gpu_free; wait_ram; s=$SECONDS; log "mine $pool ($NQ queries, seed $seed, memory cap $cap)"
        runc "$cap" 21600 env MALLOC_MMAP_THRESHOLD_=1048576 "$PY" -m distill.static_mine --doc-model "$DOC" --corpus "$CORPUS" --out "$pool" "$@" --seed "$seed" --device cuda --dtype fp16 \
            --n-docs 250000 --n-queries "$NQ" --teacher-top 32 --student-top 16 --max-candidates 64 --batch-size 16 --search-batch 128 > "$mlog" 2>&1
        [ -f "$pool/pool.json" ] && break
        log "mine $name FAILED after $((SECONDS - s))s under the cap $cap (logs/t2_mine_$name.failed-$cap.log): $(tail -n 1 "$mlog" | cut -c1-200); last host memory printed: $(grep -o 'host memory [0-9]* MB' "$mlog" | tail -n 1)"
        record "t2:mine:$name" FAILED "$cap" "$((SECONDS - s))s"; cp "$mlog" "$LOGS/t2_mine_$name.failed-$cap.log"
    done
    [ -f "$pool/pool.json" ] || return 1
    record "t2:mine:$name" ok "-" "$((SECONDS - s))s"
    log "mine $name done in $((SECONDS - s))s, largest host memory printed $(grep -o 'host memory [0-9]* MB' "$mlog" | LC_ALL=C sort -k3 -n | tail -n 1 | cut -d' ' -f3) MB: $("$PY" - "$pool" "$relpool" <<'PYEOF' 2>&1 | tail -n 1
import json, sys
from safetensors.torch import load_file
new, rel = sys.argv[1:3]
m, r = json.load(open(new + "/pool.json")), json.load(open(rel + "/pool.json"))
a, b = load_file(new + "/docs.safetensors"), load_file(rel + "/docs.safetensors")
same = a["indptr"].shape == b["indptr"].shape and bool((a["indptr"] == b["indptr"]).all()) and bool((a["indices"] == b["indices"]).all())
print("%d rows, %.1f candidates per row, recall of the teacher's top 10 %s; passages %d, %.1f dims/doc (released pool %d, %.1f): %s" % (
    m["rows"], m["candidates_mean"], m["student_recall_of_teacher_top10"], m["docs"], m["doc_dims_mean"], r["docs"], r["doc_dims_mean"],
    "the same passage matrix as the released pool" if same else "THE PASSAGE MATRIX DIFFERS FROM THE RELEASED POOL"))
PYEOF
)"
}
btrain() {  # btrain NAME INIT POOL EPOCHS: the training of queue st1 (KL against the row scores, learned scale, lr 5e-3)
    local name="$1" init="$2" pool="$3" ep="$4" run="runs/static-$FULL-bank-$1" s
    [ -f "$SM/$name/static_query.json" ] && return 0
    [ -f "$SM/$init/static_query.json" ] || { log "train $name: init $init missing"; return 1; }
    wait_gpu_free; wait_ram; s=$SECONDS; log "train $name from $init on $(basename "$pool"), $ep epochs"
    run 14400 "$PY" -m distill.train_static --pool "$pool" --init "$SM/$init" --out "$run" --lr 5e-3 \
        --target rows --learn-scale --epochs "$ep" --batch-size 64 --warmup-steps 200 --schedule linear --val-rows 2000 --eval-every 500 \
        --log-every 100 --device cuda --seed 42 > "$LOGS/t2_train_$name.log" 2>&1
    [ -f "$run/final/static_query.json" ] || { log "train $name FAILED after $((SECONDS - s))s (logs/t2_train_$name.log): $(tail -n 1 "$LOGS/t2_train_$name.log" | cut -c1-200)"; record "t2:train:$name" FAILED "-" "$((SECONDS - s))s"; return 1; }
    cp -rL "$run/final" "$SM/$name" && [ ! -L "$SM/$name" ] || return 1
    cp "$run/static_summary.json" "$RS/bank-$name.json"
    log "train $name done in $((SECONDS - s))s: own validation top1 $(sval "bank-$name" top1_agreement val_init) -> $(sval "bank-$name" top1_agreement), dims/query $(sval "bank-$name" dims_per_query val_init) -> $(sval "bank-$name" dims_per_query)"
    record "t2:train:$name" ok "$(sval "bank-$name" top1_agreement)" "$((SECONDS - s))s"
}
control() {  # control KEY FOLDER: top-1 agreement with the teacher on the 2 000 held-out rows of the released pool r2 -> state ctl:KEY
    local key="$1" dir="$2" s
    [ -n "$(sget "ctl:$key")" ] && return 0
    [ -f "$dir/static_query.json" ] || return 1
    wait_gpu_free; wait_ram; s=$SECONDS
    run 1800 "$PY" -m distill.static_diag oracles --pool "$RELPOOL" --model "$dir" --val-rows 2000 --seed 42 --device cuda --out "$T2/control_$key.json" > "$LOGS/t2_control_$key.log" 2>&1 \
        || { log "  control $key FAILED (logs/t2_control_$key.log)"; return 1; }
    sset "ctl:$key" "$("$PY" -c "import json,sys;print('%.4f' % json.load(open(sys.argv[1]))['student']['top1_agreement'])" "$T2/control_$key.json")"
    record "t2:control:$key" ok "$(sget "ctl:$key")" "$((SECONDS - s))s"
}
h8n() { regime_mean "$REGIMES_ROOT/quantized/$(lab "$1")/heldout8.json" 2>/dev/null | awk '{print $2}'; }
h8t() {  # h8t NAME: asymmetric heldout8 with all 8 tasks (fiqa-pl alone and merged when it failed in the batch run)
    ev "$1" heldout8
    if [ "$(h8n "$1")" = 7 ]; then
        log "  $1: heldout8 has 7 tasks; fiqa-pl alone"
        PIRB_QUERY_MODEL="$SM/$1" regime quantized "$(lab "$1")" "$DOC" heldout8_fiqa 8 && "$PY" scripts/merge_regime_task.py --into "$REGIMES_ROOT/quantized/$(lab "$1")/heldout8.json" \
            --from "$REGIMES_ROOT/quantized/$(lab "$1")/heldout8_fiqa.json" --n-tasks 8 | while read -r l; do log "  $l"; done
    fi
    [ "$(h8n "$1")" = 8 ]
}
ttable() {  # the arms so far as a markdown table -> $T2/arms.md
    {
        echo "| arm | table | queries of the arm | queries per pool | tiny10 | vs \`$REF\` | heldout8 | vs \`$REF\` | dims/query | postings/query | control top-1 | own validation top-1 | table folder | candidate |"
        echo "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
        echo "| released | \`$REF\` | 359 618 (kd_v1) | 120 000 | $REF_T10 | reference | $REF_H8 | reference | $REF_DQ | $REF_PQ | $(sget "ctl:ref-mw020") (unpruned $(sget "ctl:ref")) | 0.6850 (unpruned) | $(du -sh "$REL/$REF" | cut -f1) | released |"
        local a n nq nall v h
        while IFS=$'\t' read -r a n nq nall; do
            v=$(t10 "$n"); h=$(lbv "$(lab "$n")" heldout8)
            echo "| T-$a | \`$n\` | $nall | $nq | $v | $([ -n "$v" ] && fsub "$v" "$REF_T10") | $h | $([ -n "$h" ] && fsub "$h" "$REF_H8") | $(sget "dq:$n") | $(sget "pq:$n") | $(sget "ctl:$n") (unpruned $(sget "ctl:${n%-mw020}")) | $(sval "bank-${n%-mw020}" top1_agreement) (unpruned) | $(du -sh "$SM/$n" | cut -f1) | $(sget "verdict:$n") |"
        done < "$ARMS"
    } > "$T2/arms.md"
}
tsummary() {  # tsummary COMMIT_MESSAGE: summary_t2.md and a commit of the results of this queue
    local f
    ttable
    {
        echo "# t2 (quantized regime, nDCG@10): the static query table trained on the query bank"; echo
        echo "The released table \`$REF\` was credited and trained on the 359 618 queries of kd_v1 (78 % translations of fever, nq and hotpotqa, no native queries). Here the same recipe (queue st1: credit, phrase rows phr2, k8, pool mining, KD, a second pool r2, then the pruning at 0.20) runs on samples of the kitchen's query bank; teacher, document side (\`$FULL\`) and the 250 000 passages are unchanged. T-v1: \`kd-queries-v1\`; T-wide: \`kd-queries-v1-wide\` (a superset). Credit and phrase rows use every query of the arm; each of the two pools samples its own queries (the number per pool is in the table; the trainer keeps a pool in memory, 3.8 kB per row, which caps it on the 15 GB box). The control top-1 is the agreement with the teacher's first passage on the 2 000 held-out rows of the released pool r2 (kd_v1 queries; left out of the queries of every arm). A candidate for the release has to beat \`$REF\` on tiny10 and on heldout8 within $MAX_POSTINGS postings/query."; echo
        cat "$T2/arms.md"; echo
        for f in "$T2"/notes_*.md; do [ -s "$f" ] && { cat "$f"; echo; }; done
    } > "$SUM"
    git add "$SUM" 2>/dev/null
    for f in "$T2" "$EXP_ROOT/queues/queue_t2.sh" scripts/bank_query_corpus.py tests/test_bank_query_corpus.py distill/static_pool.py distill/static_mine.py tests/test_distill_static_mine.py "$RS"/bank-"$ARM"-*.json "$REGIMES_ROOT/quantized"/asym-"$FULL"-q-staticbank-"$ARM"-*; do
        [ -e "$f" ] && git add "$f" 2>/dev/null      # one path per call: a pattern without a match must not drop the others
    done
    git commit -q -m "$1" 2>/dev/null && log "committed $(git log --oneline -1)"
}

core() {  # core: the arm with $NQ queries per pool; false when a step failed
    local tag="$ARM-q$((NQ / 1000))k" pool1 pool2 U M v h vd
    pool1="cache/static_pools/bank-$tag"; pool2="cache/static_pools/bank-$tag-r2"; U="$tag-$T"; M="$tag-$T-mw020"
    log "=== t2 $ARM: pools of $NQ queries (tables $tag-*) ==="
    mine "$pool1" 42 "$RELPOOL1" --student "$REL/idf" --student "$SM/$ARM-credit-k32" || return 1
    pause_point
    btrain "$tag-credit-k8-kd" "$ARM-credit-k8" "$pool1" 2
    btrain "$tag-phr2-k8-kd" "$ARM-phr2-k8" "$pool1" 2 || return 1
    pause_point
    local stud=(--student "$SM/$tag-phr2-k8-kd"); [ -f "$SM/$tag-credit-k8-kd/static_query.json" ] && stud=(--student "$SM/$tag-credit-k8-kd" --student "$SM/$tag-phr2-k8-kd")
    mine "$pool2" 7 "$RELPOOL" "${stud[@]}" || return 1
    pause_point
    btrain "$U" "$tag-phr2-k8-kd" "$pool2" 3 || return 1
    prune "$U" "$M" --min-weight 0.20 || return 1
    control ref "$REL/$T"; control ref-mw020 "$REL/$REF"; control "$U" "$SM/$U"; control "$M" "$SM/$M"
    cost "$tag" "$U" "$M"
    log "  $M: control top-1 $(sget "ctl:$M") (unpruned $(sget "ctl:$U"); released $(sget "ctl:ref-mw020"), unpruned $(sget "ctl:ref")); $(sget "dq:$M") dims/query, $(sget "pq:$M") postings/query (released $REF_DQ / $REF_PQ)"
    pause_point
    ev "$M" tiny10
    h8t "$M" || log "  $M: heldout8 is not complete ($(h8n "$M") tasks)"
    v=$(t10 "$M"); h=$(lbv "$(lab "$M")" heldout8)
    [ -n "$v" ] || { log "  $M: no tiny10"; return 1; }
    vd="not a candidate"
    if [ -n "$h" ] && [ "$(h8n "$M")" = 8 ] && [ "$(gte "$v" "$REF_T10" 0.005)" = 1 ] && [ "$(gte "$h" "$REF_H8" 0.005)" = 1 ] && within "$M"; then vd="CANDIDATE"; fi
    sset "verdict:$M" "$vd"
    cut -f2 "$ARMS" | grep -q -x -F -- "$M" || printf '%s\t%s\t%s\t%s\n' "$ARM" "$M" "$NQ" "$NQALL" >> "$ARMS"
    log "  ARM T-$ARM RESULT ($M): tiny10 $v ($(fsub "$v" "$REF_T10") against $REF $REF_T10), heldout8 ${h:-?} ($([ -n "$h" ] && fsub "$h" "$REF_H8") against $REF_H8), $(sget "dq:$M") dims/query and $(sget "pq:$M") postings/query (released $REF_DQ / $REF_PQ; limit $MAX_POSTINGS), control top-1 $(sget "ctl:$M") (released $(sget "ctl:ref-mw020")), table folder $(du -sh "$SM/$M" | cut -f1) (released $(du -sh "$REL/$REF" | cut -f1)); $NQALL queries in the arm, $NQ per pool: $vd"
    if [ "$vd" = CANDIDATE ]; then
        local st="models/st/$FULL-static-bank-$tag"
        if [ ! -e "$st" ] && [ ! -e "$st-query" ]; then
            wait_gpu_free; wait_ram
            run 1800 "$PY" -m release.st_export --doc-model "$DOC" --table "$SM/$M" --out "$st" --query-only-out "$st-query" > "$LOGS/t2_st_export_$tag.log" 2>&1 \
                && log "  Sentence Transformers module written: $st (and $st-query)" || log "  st_export FAILED (logs/t2_st_export_$tag.log)"
        fi
        if [ -f "$st/modules.json" ]; then
            run 900 "$PY" - "$st" "$SM/$M" > "$LOGS/t2_st_check_$tag.log" 2>&1 <<'PYEOF' && { log "  agreement check: $(tail -n 1 "$LOGS/t2_st_check_$tag.log" | cut -c1-300)"; sset "st:$M" ok; } || { log "  agreement check FAILED (logs/t2_st_check_$tag.log): $(tail -n 1 "$LOGS/t2_st_check_$tag.log" | cut -c1-200)"; sset "st:$M" FAILED; }
import sys
import torch
from sentence_transformers import SparseEncoder
from transformers import AutoTokenizer
from distill.static_query import load_static_encoder
m = SparseEncoder(sys.argv[1], trust_remote_code=True, device="cpu")
qs = ["jak działa splade?", "ile kosztuje wymiana dowodu osobistego", "objawy grypy u dzieci", "Kto napisał Pana Tadeusza i w którym roku ukazało się pierwsze wydanie?"]
q = m.encode_query(qs, convert_to_tensor=True); d = m.encode_document(["SPLADE to rzadki model wyszukiwania, który rozszerza tekst o powiązane terminy."], convert_to_tensor=True)
q = q.to_dense() if q.layout != torch.strided else q; d = d.to_dense() if d.layout != torch.strided else d
nq = (q > 0).sum(dim=1).tolist(); nd = (d > 0).sum(dim=1).tolist()
assert min(nq) > 0 and min(nd) > 0, (nq, nd)
table = load_static_encoder(sys.argv[2], "cpu"); tok = AutoTokenizer.from_pretrained(sys.argv[2])
with torch.no_grad():
    ref = table(**table.tokenize(tok, qs, "cpu")).float()
diff = float((q.float().cpu() - ref).abs().max())
assert diff < 1e-4, "the module and the table differ by %.6f" % diff
print("module = table on %d queries (largest difference %.2e); active dims per query %s, per document %s, score of the first query %.2f" % (len(qs), diff, nq, nd, float((q[0] * d[0]).sum())))
PYEOF
        fi
    fi
    {
        echo "## T-$ARM"; echo
        echo "Queries: $(tail -n 1 "$LOGS/t2_corpus_$ARM.log" | cut -c1-600)"; echo
        echo "\`$M\`: tiny10 $v ($(fsub "$v" "$REF_T10") against \`$REF\`), heldout8 ${h:-not measured} ($([ -n "$h" ] && fsub "$h" "$REF_H8")), $(sget "dq:$M") dims/query and $(sget "pq:$M") postings/query on the cost sample (released $REF_DQ / $REF_PQ), control top-1 $(sget "ctl:$M") (released $(sget "ctl:ref-mw020")); before the pruning: control top-1 $(sget "ctl:$U"), $(sget "dq:$U") dims/query, $(sget "pq:$U") postings/query, own validation top-1 $(sval "bank-$U" top1_agreement). Pools of $NQ queries (\`$pool1\`, \`$pool2\`). Verdict: $vd$([ "$vd" = CANDIDATE ] && echo "; Sentence Transformers module \`models/st/$FULL-static-bank-$tag\`, agreement check $(sget "st:$M"); no package was made")."
    } > "$T2/notes_$ARM.md"
    return 0
}

# --- 1. tables credited on every query of the arm
build credit 0 || { log "  ARM T-$ARM FAILED: no credit table"; tsummary "Add the t2 results: the static query table on the query bank (arm $ARM failed)"; exit 0; }
pause_point
build phr2 2 || { log "  ARM T-$ARM FAILED: no phrase table"; tsummary "Add the t2 results: the static query table on the query bank (arm $ARM failed)"; exit 0; }
pause_point
# --- 2-5. pools, trainings, measurement; once more with half the queries per pool when a step fails
NQ=${T2_NQ:-600000}
if ! core; then
    log "  the arm failed with $NQ queries per pool: once more with $((NQ / 2))"
    NQ=$((NQ / 2))
    core || log "  ARM T-$ARM FAILED with $NQ queries per pool as well"
fi
tsummary "Add the t2 results: the static query table on the query bank (arm $ARM)"
log "=== t2 $ARM done ($(date '+%d.%m %H:%M')) ==="
exit 0
