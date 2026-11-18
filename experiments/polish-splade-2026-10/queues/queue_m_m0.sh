#!/usr/bin/env bash
# Queue m, stage m0 (about 15 min): R-c' after its dose3 round mines new negatives for the 60 385 dose3 rows.
# Tool and rules of the dose3 build (queue_v56.sh, own-pool branch): bridge/splade_mine_and_score.py of the kitchen,
# 10 negatives per row = 5 best + 5 random of the miner's top 60, length window 0.5-2.0 of the positive, pools = the
# passages of the rows and of n5-plus-kj-tens400.jsonl by (dataset, translation). Teacher unchanged: the per-pair mean
# of soup-v9b and PolDense-400M cosines x 84.19441654567078 (the fixed scale of dose3). Then the check asked for
# before the training (reported, not a gate): new negatives against the old rows, rows with a negative above a
# positive and the teacher's P(pos) next to the old rows (11.3 % and 0.855), the miner's rank of the positives.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
export QUEUE_TAG=m0 MIN_RAM_GB=6
export WANDB_MODE=offline PYTHONUNBUFFERED=1
source scripts/queue_lib.sh
source "$EXP_ROOT/queues/arm_common.sh"
source "$EXP_ROOT/queues/release_common.sh"
source "$EXP_ROOT/queues/b2_common.sh"
source "$EXP_ROOT/queues/m_common.sh"
guard_alive
log "=== m m0 start: negatives of the dose3 rows mined by $MINER; $(free_gb) GB free on / ==="
for f in "$DROWS" "$POOLROWS" "models/$MINER/model.safetensors" "models/soup-v9b/model.safetensors" "$KITCHEN/bridge/splade_mine_and_score.py"; do [ -s "$f" ] || { log "  $f missing: m0 stops"; exit 1; }; done
[ -d "$DCACHE" ] || { log "  $DCACHE missing: m0 stops"; exit 1; }
B=$(both_keys "$MINER") || { log "  models/$MINER does not carry the head bias under both keys ($B): m0 stops"; exit 1; }
log "  miner models/$MINER: head bias under both keys, mean $B (the raw models/$RCRAW has one key and reads as zero in fp32)"
mine() {  # mine TAG OUT [tool args]
    local tag="$1" out="$2"; shift 2
    [ -s "$out" ] && return 0
    kscript "m_mine_$tag" 7200 "$out" "$PY" "$KITCHEN/bridge/splade_mine_and_score.py" --student "models/$MINER" --splade-teacher models/soup-v9b \
        --dense-teacher "$PD" --rows "$DROWS" --pool-rows "$POOLROWS" --dense-scale "$SCALE" --dense-cache "$DCACHE" --output "$out" "$@"
}
if [ ! -s "$MROWS" ]; then
    mkdir -p cache/smoke_m
    if mine smoke cache/smoke_m/rows.jsonl --limit 300 && [ "$(grep -c . cache/smoke_m/rows.jsonl)" = 300 ]; then
        log "  smoke passed: dense scale $(side cache/smoke_m/rows.jsonl dense_scale), teacher P(pos) median $(side cache/smoke_m/rows.jsonl teacher_positive_mass_median), miner ranks a positive first in $(side cache/smoke_m/rows.jsonl student_ranks_a_positive_first), pools $(side cache/smoke_m/rows.jsonl pools)"
    else log "  smoke FAILED (logs/m_mine_smoke.log): m0 stops"; exit 1; fi
    pause_point
    mine full "$MROWS" || { log "  mining FAILED (logs/m_mine_full.log): m0 stops"; exit 1; }
fi
log "  mined: $(grep -c . "$MROWS") rows; pools $(side "$MROWS" pools); negatives $(side "$MROWS" by_origin); dense texts encoded now $(side "$MROWS" dense_texts_encoded_now)"
"$PY" - "$DROWS" "$MROWS" "$MD/control.json" <<'PYEOF' | while read -r l; do log "  $l"; done
import json, math, statistics as st, sys
old_path, new_path, out = sys.argv[1:4]
def mass(r):
    s = [max(r["pos_scores"])] + list(r["neg_scores"]); m = max(s); e = [math.exp((x - m) / 2.0) for x in s]
    return e[0] / sum(e)
side = json.load(open(new_path + ".mined.json"))
n = same_q = 0; new_neg = tot_neg = all_new = none_new = 0
flip = {"old": 0, "new": 0}; p = {"old": [], "new": []}; margin = {"old": [], "new": []}; pos_diff = []; chars = {"old": [], "new": []}
with open(old_path, encoding="utf-8") as fo, open(new_path, encoding="utf-8") as fn:
    for lo, ln in zip(fo, fn):
        o, w = json.loads(lo), json.loads(ln); n += 1
        assert o["query"] == w["query"] and o["pos"] == w["pos"], "row %d: query or positives differ" % n
        assert len(w["neg"]) == 10 and len(w["neg_scores"]) == 10 and len(w["pos_scores"]) == len(w["pos"]), "row %d: shape" % n
        old = set(o["neg"]); fresh = sum(t not in old for t in w["neg"])
        new_neg += fresh; tot_neg += len(w["neg"]); all_new += fresh == len(w["neg"]); none_new += fresh == 0
        for name, r in (("old", o), ("new", w)):
            flip[name] += max(r["neg_scores"]) > min(r["pos_scores"]); p[name].append(mass(r)); margin[name].append(min(r["pos_scores"]) - max(r["neg_scores"]))
            chars[name].append(st.median(len(t) for t in r["neg"]))
        pos_diff.extend(abs(a - b) for a, b in zip(o["pos_scores"], w["pos_scores"]))
    assert fo.readline() == "" and fn.readline() == "", "the files differ in length"
pos_diff.sort()
rep = {"rows": n, "old_rows": old_path, "new_rows": new_path, "miner": side.get("student"), "teacher": side.get("teacher"), "dense_scale": side.get("dense_scale"),
       "negatives_new_share": new_neg / tot_neg, "rows_with_all_negatives_new": all_new / n, "rows_with_no_new_negative": none_new / n,
       "rows_with_negative_above_positive": {k: flip[k] for k in flip}, "share_with_negative_above_positive": {k: flip[k] / n for k in flip},
       "teacher_positive_mass_median": {k: st.median(p[k]) for k in p}, "teacher_positive_mass_above_095": {k: sum(x > 0.95 for x in p[k]) / n for k in p},
       "median_margin": {k: st.median(margin[k]) for k in margin}, "median_negative_chars": {k: st.median(chars[k]) for k in chars},
       "miner_ranks_a_positive_first": side.get("student_ranks_a_positive_first"), "teacher_ranks_a_positive_first": side.get("teacher_ranks_a_positive_first"),
       "by_origin": side.get("by_origin"), "pools": side.get("pools"), "top_k": side.get("top_k"), "hard": side.get("hard"), "len_window": side.get("len_window"),
       "positive_scores_old_vs_new": {"median_abs_diff": pos_diff[len(pos_diff) // 2], "p99_abs_diff": pos_diff[int(0.99 * (len(pos_diff) - 1))], "max_abs_diff": pos_diff[-1]}}
json.dump(rep, open(out, "w"), indent=2)
print("CONTROL rows %d (queries and positives identical to the dose3 rows); negatives new against the old rows: %.1f %% (rows with all 10 new %.1f %%, with none new %.1f %%)" % (
    n, 100 * rep["negatives_new_share"], 100 * rep["rows_with_all_negatives_new"], 100 * rep["rows_with_no_new_negative"]))
print("CONTROL rows with a negative above a positive: new %.1f %% (%d), old %.1f %% (%d); teacher P(pos) at T=2 median: new %.3f, old %.3f; share above 0.95: new %.3f, old %.3f; median margin new %.2f, old %.2f" % (
    100 * flip["new"] / n, flip["new"], 100 * flip["old"] / n, flip["old"], rep["teacher_positive_mass_median"]["new"], rep["teacher_positive_mass_median"]["old"],
    rep["teacher_positive_mass_above_095"]["new"], rep["teacher_positive_mass_above_095"]["old"], rep["median_margin"]["new"], rep["median_margin"]["old"]))
print("CONTROL the miner ranks a positive first in %.1f %% of the rows (r2v12 on the new rows of dose3: 86.7 %%), the teacher in %.1f %%; positive scores old vs new: median |diff| %.4f, max %.4f; median negative length new %d, old %d chars" % (
    100 * (rep["miner_ranks_a_positive_first"] or 0), 100 * (rep["teacher_ranks_a_positive_first"] or 0), rep["positive_scores_old_vs_new"]["median_abs_diff"], rep["positive_scores_old_vs_new"]["max_abs_diff"],
    rep["median_negative_chars"]["new"], rep["median_negative_chars"]["old"]))
PYEOF
[ -s "$MD/control.json" ] || { log "  the check of the mined rows FAILED: m0 stops"; exit 1; }
{ echo "## m0: negatives mined by R-c' for the dose3 rows"; echo
  echo "\`$MROWS\`: the 60 385 dose3 rows with negatives mined by \`models/$MINER\` (the raw R-c' after its dose3 round, loaded from the copy with both bias keys), tool and rules of the dose3 build (\`bridge/splade_mine_and_score.py\`: 5 best + 5 random of the miner's top 60, length window 0.5-2.0 of the positive, pools = the passages of the rows and of \`$POOLROWS\`), teacher unchanged (soup-v9b + PolDense-400M x $SCALE). Check before the training (\`results/m/control.json\`):"; echo
  grep -a "CONTROL" "$LOGS/queue_m_m0.out" | sed -E 's/^\[[0-9:]+\] \[m0\] +CONTROL /- /' | tail -n 3; } > "$MD/notes_m0.md"
log "=== m m0 done ($(date '+%d.%m %H:%M')) ==="
