#!/usr/bin/env bash
# Queue lq1 (3060, Saturday 21.11, ~13 h): do the long generated queries add anything under KD?
# datasets/long-generated-queries/train_all_query_pos.jsonl = 16 507 long queries (median 33 words, p90 57) written
# by an LLM from the seeds of kitchen-data/longq-v2/seeds_v3.jsonl (query bank v1: one short query + its passage;
# sources webfaq 38 %, msmarco 20 %, pl-web-faq 16 %, squadv2 8 %, nq 7 %, ...; eight styles), one positive each
# (the seed's passage), no embedder or reranker gate. Positives: no exact match in the PIRB corpora under 300 MB.
#   0  MINING (done before this queue, kitchen-data/longq-v2/kd/mine.sh): r2v12 mines over the 16.5 k positives +
#      the 438 k passages of corpus_v2 (5 best + 5 random of its top-60, length window 0.5-2.0, query max length
#      256), the ensemble teacher (soup-v9b + PolDense-400M) scores with the fixed dense scale. Two groups on the
#      same positives: longq-v3 (the long queries) and longq-seed (the seeds' original short queries).
#   1  ARM L1 = the dose3 rows unchanged + the longq-v3 rows; the recipe of dose3 unchanged (from soup-v12, 2 epochs).
#   2  ARM C1 (control) = the dose3 rows unchanged + the longq-seed rows: the same passages with the short queries,
#      so a gain of L1 over C1 belongs to the long form, a gain of both to the new passages. Starts only before
#      LQ_CTRL_LATEST (default 15:50), else skipped.
#   3  MEASURE each at the cost of dose3-bias015 (bias steps of 0.01, <= 1.02 x its dims/doc): tiny10 (arguana-pl
#      inside), heldout8 (fiqa-pl inside), trec-covid; query-side index cost (dims and postings per query).
#   4  summary_lq1.md, commit (no push loop needed, but harmless).
#   setsid nohup bash experiments/polish-splade-2026-10/queues/queue_lq1.sh > logs/queue_lq1.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=lq1 MIN_RAM_GB=6
export WANDB_MODE=offline PYTHONUNBUFFERED=1
export TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-25200}
source scripts/queue_lib.sh
source "$EXP_ROOT/queues/arm_common.sh"
echo $$ > "$LOGS/queue_lq1.pid"
guard_alive
C="$EXP_ROOT/configs/next/3060"
D3=arm-dense-kl-n5kj-mined-dose3-ens400-r2v12; G=arm-dense-kl-n5kj-mined-dose3-gooaq-ens400-r2v12
L=arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12; CT=arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12
A=datasets/arms
D3ROWS=$A/n5-plus-kj-mined-dose3.jsonl
KD=/media/jsowa/6aaaf1ac-2d6f-44c6-9a39-a59761abdadf/work/kitchen-data/longq-v2/kd
MINED=$KD/longq-mined.jsonl
LM=$A/longq-v3-mined.jsonl
LROWS=$A/n5-plus-kj-mined-dose3-longq.jsonl; CROWS=$A/n5-plus-kj-mined-dose3-longqseed.jsonl
BASECFG="$C/distil_dense_kl_n5kj_mined_dose3_ens400_r2v12.yaml"
LCFG="$C/distil_dense_kl_n5kj_mined_dose3_longq_ens400_r2v12.yaml"; CCFG="$C/distil_dense_kl_n5kj_mined_dose3_longqseed_ens400_r2v12.yaml"
SCALE=84.19441654567078
COST="$RESULTS_ROOT/index_cost_lq1.json"; VERDICT="$RESULTS_ROOT/lq1_reading.json"; VERDICT_C="$RESULTS_ROOT/lq1_reading_control.json"
KEEP="$RESULTS_ROOT/lq1_longq"; mkdir -p "$KEEP"
CTRL_LATEST=${LQ_CTRL_LATEST:-15:50}
D3_PICK=$(measured_form "$D3"); G_PICK=$(measured_form "$G")
log "=== lq1 start: long generated queries under KD; dose arm ${D3_PICK:-none} $(lbs "$D3_PICK") / $(tc "$D3_PICK") at $(dims "$D3_PICK") dims/doc; gooaq ${G_PICK:-none} $(lbs "$G_PICK"); $(free_gb) GB free on / ==="

# 0. wait for the mining run, check its output
MP=$(cat "$LOGS/lq_mine.pid" 2>/dev/null)
while [ -n "$MP" ] && ps -p "$MP" -o args= 2>/dev/null | grep -q mine.sh; do sleep 60; done
for f in "$D3ROWS" "$BASECFG" "$MINED" scripts/arm_reading.py; do [ -s "$f" ] || { log "  $f missing: lq1 stops"; exit 1; }; done
[ -n "$D3_PICK" ] && [ -d "models/$D3_PICK" ] || { log "  the measured form of the dose arm is missing: lq1 stops"; exit 1; }
NM=$(grep -c . "$MINED")
[ "$NM" = 33014 ] || { log "  $MINED has $NM rows, not 33014: lq1 stops"; exit 1; }
need_space || { log "  not enough space on /: lq1 stops"; exit 1; }
"$PY" - "$MINED" "$SCALE" "$KEEP" <<'PYEOF' | while read -r l; do log "  $l"; done
import json, math, statistics as st, sys
from collections import Counter, defaultdict
path, scale, keep = sys.argv[1], float(sys.argv[2]), sys.argv[3]
by = defaultdict(list)
for line in open(path, encoding="utf-8"):
    r = json.loads(line)
    assert len(r["neg"]) == 10 == len(r["neg_scores"]) and len(r["pos_scores"]) == len(r["pos"]) == 1, "row shape: " + str(r["query_id"])
    assert abs(r["dense_scale"] - scale) < 1e-9
    by[r["dataset"]].append(r)
for ds, rows in sorted(by.items()):
    masses, flip, first, pools = [], 0, 0, Counter()
    for r in rows:
        s = [max(r["pos_scores"])] + list(r["neg_scores"]); m = max(s); e = [math.exp((x - m) / 2.0) for x in s]
        masses.append(e[0] / sum(e)); flip += max(r["neg_scores"]) > min(r["pos_scores"]); first += min(r["pos_student_rank"]) == 1; pools.update(r.get("neg_pool", []))
    n = len(rows)
    stats = {"rows": n, "datasets": {ds: n}, "teacher_positive_mass_median": st.median(masses), "teacher_positive_mass_above_095": sum(x > 0.95 for x in masses) / n,
             "rows_with_negative_above_positive": flip, "student_ranks_the_positive_first": first / n, "negatives_by_pool": dict(pools), "dense_scale": scale}
    json.dump(stats, open(f"{keep}/mining_{ds}.json", "w"), indent=2)
    print("%s rows %d: teacher P(pos) median %.3f, share above 0.95 %.3f, negative above positive %.1f %%, student ranks the positive first %.3f"
          % (ds, n, st.median(masses), stats["teacher_positive_mass_above_095"], 100 * flip / n, first / n))
PYEOF
cp "$MINED.mined.json" "$KEEP/mining_tool.json" 2>/dev/null

arm() {  # arm NAME ROWS CFG GROUP COMMENT: merge the dose3 rows with one group of the mined rows, train, measure at the cost of dose3
    local name="$1" rows="$2" cfg="$3" grp="$4" comment="$5"
    merge_rows "$D3ROWS" "$MINED" "$rows" "$grp" || { log "  row file $rows not written: $name skipped"; return 1; }
    log "  $rows: $(jget "$rows.rows.json" rows) rows, $(jget "$rows.rows.json" new_rows) $grp rows ($(jget "$rows.rows.json" new_rows_left_out_duplicate_query) left out as duplicate queries)"
    sed -e "4s|.*|# $comment|" -e "s|^runs_dir: .*|runs_dir: runs/$name|" -e "s|^train_data: .*|train_data: $rows|" "$BASECFG" > "$cfg"
    train "${name#arm-}" "$cfg" || return 1
    at_cost "$name" "dose arm $D3_PICK $(lbs "$D3_PICK") / $(tc "$D3_PICK")" "$D3_PICK"
}

# 1. arm L1
log "=== lq1 step 1: arm $L = the dose3 rows unchanged + the long queries ==="
arm "$L" "$LROWS" "$LCFG" longq-v3 "The long-query arm (queue lq1): the rows of the dose arm of v56 ($D3ROWS, unchanged) plus the 16507 long generated queries of datasets/long-generated-queries (one positive each, no gate), negatives mined by r2v12 from their positives plus the 438 k passages of longq-v2/corpus_v2, scored by the ensemble teacher (soup-v9b + PolDense-400M) with the fixed dense scale $SCALE. The recipe of the mined arm from soup-v12, only the row file differs."
L_PICK=${PICK:-}; [ -d "models/$L" ] || L_PICK=""

# 2. arm C1 (control), only if it can still finish tonight
if [ "$(date +%s)" -le "$(date -d "today $CTRL_LATEST" +%s)" ]; then
    log "=== lq1 step 2: control arm $CT = the dose3 rows unchanged + the seeds' short queries on the same positives ==="
    arm "$CT" "$CROWS" "$CCFG" longq-seed "The control of the long-query arm (queue lq1): the rows of the dose arm of v56 ($D3ROWS, unchanged) plus the seeds' original short queries on the same 16507 positives as the long-query arm (query bank v1), negatives mined by r2v12 from the positives plus the 438 k passages of longq-v2/corpus_v2, scored by the ensemble teacher with the fixed dense scale $SCALE. The recipe of the mined arm from soup-v12, only the row file differs."
    C_PICK=${PICK:-}; [ -d "models/$CT" ] || C_PICK=""
else
    log "=== lq1 step 2: control arm skipped ($(date +%H:%M) is past $CTRL_LATEST) ==="; C_PICK=""
fi

# 3. query-side cost
index_cost "$COST" "$D3_PICK" "$G_PICK" "$L_PICK" "$C_PICK"

# 4. summary
log "=== lq1 step 4: summary ==="
SUM="$RESULTS_ROOT/summary_lq1.md"
RGROUPS=(--group "arguana-pl (long queries, median 153 words)=arguana-pl" --group "fiqa-pl=fiqa-pl" --group "scifact-pl=scifact-pl"
        --group "FAQ tasks (Allegro FAQ A, B, mfaq)=poleval-2022-test-A-allegro-faq,poleval-2022-test-B-allegro-faq,mfaq"
        --group "MAUPQA tasks=maupqa-*" --group "all tasks=*")
CCOL=(); [ -n "$C_PICK" ] && CCOL=(--column "dose3 + seed queries (lq1 control)=$C_PICK")
{
    echo "# lq1 (quantized regime, nDCG@10): long generated queries under KD"; echo
    echo "dose3 + longq = the rows of the dose arm of v56 (\`$D3ROWS\`, unchanged) plus $(jget "$LROWS.rows.json" new_rows) long generated queries (median 33 words; one positive each, no embedder or reranker gate), negatives mined by r2v12 from the positives plus the 438 k passages of longq-v2/corpus_v2, scores of the ensemble teacher with the fixed dense scale; the recipe unchanged (from soup-v12, 2 epochs). The control replaces the long queries by the seeds' original short queries on the same positives. Each arm is measured in the first bias form (steps of 0.01) with at most 1.02 x the dims/doc of \`$D3_PICK\`."; echo
    echo "## Long queries against dose3"; echo
    "$PY" scripts/arm_reading.py --regimes "$REGIMES_ROOT/quantized" --sparsity "$RESULTS_ROOT/sparsity" --cost "$COST" \
        --column "dose3 (v56)=$D3_PICK" --column "dose3 + gooaq (v61b)=${G_PICK:-$G}" "${CCOL[@]}" --column "dose3 + longq (lq1)=${L_PICK:-$L}" \
        --pick "${L_PICK:-$L}" --ref "$D3_PICK" "${RGROUPS[@]}" \
        --win "THE LONG QUERIES GAIN (>= +0.2 on both sets over the dose arm at its cost)" \
        --noise "within the seed noise of the dose arm" --loss "a LOSS on both sets against the dose arm" --json "$VERDICT"
    if [ -n "$C_PICK" ]; then
        echo; echo "## Long queries against the control (same positives, short queries)"; echo
        "$PY" scripts/arm_reading.py --regimes "$REGIMES_ROOT/quantized" --sparsity "$RESULTS_ROOT/sparsity" --cost "$COST" \
            --column "dose3 (v56)=$D3_PICK" --column "dose3 + seed queries (lq1 control)=$C_PICK" --column "dose3 + longq (lq1)=${L_PICK:-$L}" \
            --pick "${L_PICK:-$L}" --ref "$C_PICK" "${RGROUPS[@]}" \
            --win "THE LONG FORM GAINS over the same passages with short queries" --noise "the long form is within noise of the short form" \
            --loss "the long form LOSES against the short form" --json "$VERDICT_C"
    fi
    echo; echo "Nothing further was started by this queue."
    echo; echo "## Mining (teacher P(pos) at T = 2)"; echo
    echo "| rows | n | teacher P(pos) median | share with P(pos) > 0.95 | rows with a negative above the positive | student ranks the positive first |"; echo "|---|---:|---:|---:|---:|---:|"
    "$PY" - "$KEEP" "$RESULTS_ROOT" <<'PYEOF'
import json, sys
from pathlib import Path
keep, res = Path(sys.argv[1]), Path(sys.argv[2])
def row(name, m):
    print("| %s | %d | %.3f | %.3f | %d (%.1f %%) | %.3f |" % (name, m["rows"], m["teacher_positive_mass_median"], m["teacher_positive_mass_above_095"],
          m["rows_with_negative_above_positive"], 100 * m["rows_with_negative_above_positive"] / m["rows"], m["student_ranks_the_positive_first"]))
for p in sorted(keep.glob("mining_longq-*.json")):
    row(p.stem.replace("mining_", "") + " (lq1)", json.load(open(p)))
g = res / "v61b_gooaq" / "mining_gooaq.json"
if g.exists(): row("gooaq (v61b)", json.load(open(g)))
for p in sorted((res / "v61_fact").glob("mining_[a-z]*.json")):
    if not p.name.startswith("mining_tool_"): row(p.stem.replace("mining_", "") + " (v61)", json.load(open(p)))
print("| new SQuAD-v2 rows of dose3 (v56) | 40093 | 0.856 | 0.296 | 4168 (10.4 %) | 0.867 |")
print("| FAQ rows (v58) | 60000 | 0.982 | 0.655 | 3864 (6.4 %) | 0.868 |")
PYEOF
    for f in "$LROWS" "$CROWS"; do [ -s "$f.rows.json" ] && { echo; echo "## Rows of $(basename "$f")"; echo; echo '```'; cat "$f.rows.json"; echo; echo '```'; }; done
    echo; echo "## Queue state (lq1)"; echo; echo '```'; grep -E "dose3-longq|chain:lq1_" "$STATE" | tail -n 60; echo '```'
} > "$SUM"
log "summary written to $SUM"
grep -A 2 '^## Reading' "$SUM" | tail -n 1 | cut -c1-900 | while read -r l; do log "  READING: $l"; done
git add "$SUM" "$EXP_ROOT/queues/queue_lq1.sh" "$LCFG" "$KEEP" 2>/dev/null
for f in "$CCFG" "$VERDICT" "$VERDICT_C" "$COST"; do [ -e "$f" ] && git add "$f" 2>/dev/null; done
for m in ${L_PICK:-} ${C_PICK:-} $L $CT; do for p in "$REGIMES_ROOT/quantized/$m" "$RESULTS_ROOT/sparsity/$m.json"; do [ -e "$p" ] && git add "$p" 2>/dev/null; done; done
git add "$RESULTS_ROOT"/sparsity/$L-bias0??.json "$RESULTS_ROOT"/sparsity/$CT-bias0??.json 2>/dev/null
git commit -q -m "Add the lq1 results: long generated queries under KD" 2>/dev/null && log "committed $(git log --oneline -1)"
push_loop lq1
log "=== lq1 done ($(date '+%d.%m %H:%M')) ==="
