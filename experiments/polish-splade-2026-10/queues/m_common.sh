# Shared by the stages of queue m (18/19.11): the 124 M model with negatives mined by itself. In the 82 M family negatives
# mined once by the model itself gave +0.3-0.45 on both task sets and +4.5 on trec-covid (67.02 -> 71.48, summary_v52.md);
# the 124 M model never mined its own: the dose3 rows carry negatives chosen by the 82 M model r2v12, and its trec-covid
# stands at 67-68. Here R-c' after its dose3 round mines new negatives for all dose3 rows (queries and positives
# unchanged, the rules and the pool of the dose3 build, the old ensemble teacher soup-v9b + PolDense-400M with the fixed
# dense scale), and the dose3 round of R-c' is trained again on them from the same start with the same config
# (arm-b1-rc-d3m), so the arm compares 1:1 with arm-b1-rc-d3 and can be averaged with it. Sourced after b2_common.sh.
MD="$RESULTS_ROOT/m"; MSUM="$RESULTS_ROOT/summary_m.md"; mkdir -p "$MD"
A=datasets/arms
DROWS=$A/n5-plus-kj-mined-dose3.jsonl          # the dose3 rows (60 385), negatives mined by r2v12 (82 M)
POOLROWS=$A/n5-plus-kj-tens400.jsonl           # n5 + kj with the old negatives: its rows complete the pools, as in the dose3 build
MROWS=$A/n5-plus-kj-mined-dose3-mrcd.jsonl     # the same rows with negatives mined by R-c' after its dose3 round
MINER=arm-b1-rc-d3-bias000                     # the raw R-c'-d3 with both bias keys (a loader in fp32 reads its bias as zero otherwise)
RCRAW=arm-b1-rc-d3; D3M=arm-b1-rc-d3m; FA=arm-b1-rc-fact20
PD=OPI-PIB/PolDense-400M; SCALE=84.19441654567078; DCACHE=cache/dense_pool/pd400
KITCHEN="$HOME/work/speakleash/retrieval-data-kitchen"
kscript() {  # kscript TAG TIMEOUT OUTPUT COMMAND...: a GPU helper script; OUTPUT is removed when it fails (callers skip an OUTPUT that exists)
    local tag="$1" to="$2" out="$3"; shift 3
    wait_gpu_free; wait_ram; local s=$SECONDS rc
    ORPHAN_GUARD_EXEMPT=1 timeout -k 60 "$to" "$@" > "$LOGS/$tag.log" 2>&1; rc=$?
    [ $rc = 0 ] && [ -s "$out" ] || { rm -f "$out"; rc=1; }      # only the partial output this call just wrote
    log "  $tag rc=$rc in $((SECONDS - s))s: $(tail -n 1 "$LOGS/$tag.log" | cut -c1-300)"
    record "chain:$tag" "$([ $rc = 0 ] && echo ok || echo FAILED)" "-" "$((SECONDS - s))s"
    return $rc
}
side() { "$PY" -c "import json,sys;d=json.load(open(sys.argv[1]+'.mined.json'));print(d[sys.argv[2]])" "$1" "$2" 2>/dev/null; }
both_keys() {  # both_keys MODEL: true when models/MODEL has the MLM head bias under both keys with the same values; prints their mean
    "$PY" - "models/$1/model.safetensors" <<'PYEOF'
import sys
from safetensors import safe_open
with safe_open(sys.argv[1], "pt") as f:
    keys = set(f.keys())
    if not {"lm_head.bias", "lm_head.decoder.bias"} <= keys:
        print("missing key"); raise SystemExit(1)
    a, b = f.get_tensor("lm_head.bias").float(), f.get_tensor("lm_head.decoder.bias").float()
print("%.4f" % float(a.mean()))
raise SystemExit(0 if bool((a == b).all()) else 1)
PYEOF
}
CANDS="$MD/candidates.tsv"
RC=$(measured_form "$RCRAW"); FAF=$(measured_form "$FA")
m_refs() {  # the reference lines of the candidate table of this queue
    cand ref "frozen full model A (82 M)" "$FULL" "$RAW" "dose3 + faq20 + fact20, soup of the 82 M arms"
    cand b1 "R-c' after the dose3 round (negatives of the 82 M miner)" "$RC" "$RCRAW" "arm-b1-rc-s1p4 + the dose3 rows"
    cand p2 "fact20 arm from the start of R-c'" "$FAF" "$FA" "arm-b1-rc-s1p4 + the dose3 + fact20 rows"
}
bias000() {  # bias000 MODEL: models/MODEL-bias000 = a real copy with the head bias under both keys (threshold 0), then on the data drive; prints nothing
    local m="$1" b
    if [ ! -d "models/$m-bias000" ]; then
        biased2 "$m" "$m-bias000" 0.00 || return 1
        [ -d "models/$m-bias000" ] && [ ! -L "models/$m-bias000" ] || { log "  models/$m-bias000 is a link right after the copy: not used"; return 1; }
        to_dd "$m-bias000"
    fi
    b=$(both_keys "$m-bias000") || { log "  models/$m-bias000 has no head bias under both keys ($b)"; return 1; }
    log "  $m-bias000: head bias under both keys, mean $b"
}
msummary() {  # msummary COMMIT_MESSAGE: summary_m.md from the candidates and the notes of the stages; commit
    local s l
    {
        echo "# m (quantized regime, nDCG@10): the 124 M model with negatives mined by itself"; echo
        echo "Hypothesis: in the 82 M family negatives mined once by the model itself gave +0.3-0.45 on both task sets and +4.5 on trec-covid (67.02 -> 71.48, \`summary_v52.md\`). The 124 M model never mined its own: the dose3 rows carry negatives chosen by the 82 M model r2v12, and its trec-covid stands at 67-68. Here R-c' after its dose3 round mines the negatives of all 60 385 dose3 rows (rules, pool and teacher of the dose3 build) and the dose3 round is trained again from the same start with the same config (\`$D3M\`), so the arm compares 1:1 with \`$RCRAW\`. Limits of every comparison: $MAX_DIMS dims/doc and $MAX_POSTINGS postings/query; forms on the grid of 0.01, written with both bias keys."; echo
        echo "## Candidates"; echo
        cand_table
        echo; echo "Bold = within the limits and at least $MARGIN above the frozen model on the 19 tasks. A dash in the 19-task column = no heldout8 (read on tiny10 and trec-covid only). 23 tasks: frozen model $(m23 "$FULL"), R-c' $(m23 "$RC")."; echo
        for s in m0 m2 m3 m4 m5 m6; do [ -s "$MD/notes_$s.md" ] && { cat "$MD/notes_$s.md"; echo; }; done
        echo "## Queue state (m)"; echo; echo '```'; grep -a -E "m_mine|b1-rc-d3m|b1-rc-r2|b1-rc-faq20|soup2-b1-rcd|soup-b1-rcd-d3m|soup-b1-3arms|gpu-bench" "$STATE" | tail -n 120; echo '```'
    } > "$MSUM"
    log "summary written to $MSUM"
    git add "$MSUM" "$MD" "$EXP_ROOT/queues/queue_m.sh" "$EXP_ROOT"/queues/queue_m_m*.sh "$EXP_ROOT/queues/m_common.sh" 2>/dev/null
    for l in $(cut -f3 "$CANDS" 2>/dev/null); do
        [ -e "$QREG/$l" ] && git add "$QREG/$l" 2>/dev/null
        [ -e "$FORMS/$l.json" ] && git add "$FORMS/$l.json" 2>/dev/null
    done
    for l in "$C"/b1_rc_d3m*.yaml "$C"/b1_rc_r2*.yaml "$C"/b1_rc_faq20*.yaml "$RESULTS_ROOT"/sparsity/arm-b1-rc-d3m*.json "$RESULTS_ROOT"/sparsity/arm-b1-rc-r2*.json \
        "$RESULTS_ROOT"/sparsity/arm-b1-rc-faq20*.json "$RESULTS_ROOT"/sparsity/soup2-b1-rcd-*.json "$RESULTS_ROOT"/sparsity/soup-b1-rcd-d3m*.json "$RESULTS_ROOT"/sparsity/soup-b1-3arms*.json; do
        [ -e "$l" ] && git add "$l" 2>/dev/null      # one path per call: a pattern without a match must not drop the others
    done
    git commit -q -m "$1" 2>/dev/null && log "committed $(git log --oneline -1)"
}

# ---- added 18.11 afternoon for the stages m5 (round 2) and m6 (the faq20 arm); the user's rule W: d3m is better than R-c'-d3 when its
# trec-covid is at least 1.5 higher or its mean of the 19 tasks at least 0.1 higher; with W true the negatives of the next rows are mined by the
# 124 M model, otherwise the rows stay as they are
FQROWS=$A/n5-plus-kj-mined-dose3-faq20.jsonl   # the dose3 rows + 20 000 webfaq-v1 rows (80 385), negatives of the 82 M miner
POOLFAQ="$DRIVE/work/kitchen-data/webfaq-kd-v1/pool-answers.jsonl"
FQ=arm-b1-rc-faq20; R2N=arm-b1-rc-r2
w_flag() {  # w_flag: W=1 when the rule holds; written with its numbers to $MD/w.txt. The rule since 18.11 late evening (the user's decision, no noise
           # thresholds): d3m has a higher mean of the 19 tasks than R-c'-d3, by any margin (before: trec-covid +1.5 or 19 tasks +0.1)
    local p; p=$(measured_form "$D3M")
    W=$("$PY" -c "
import sys
try:
    t, t0, m, m0 = (float(x) for x in sys.argv[1:5])
    print(int(round(m, 3) > round(m0, 3)))
except ValueError:
    print(0)" "$(tc "$p")" "$(tc "$RC")" "$(m19 "$p")" "$(m19 "$RC")")
    WTXT="W = $W: d3m \`${p:-not measured}\` trec-covid $(tc "$p") and 19 tasks $(m19 "$p") against R-c'-d3 \`$RC\` $(tc "$RC") and $(m19 "$RC") (the rule: a higher mean of the 19 tasks, by any margin)"
    echo "$WTXT" > "$MD/w.txt"
}
mine_rows() {  # mine_rows TAG OUT STUDENT ROWS [tool args]: negatives for ROWS mined by models/STUDENT with the tool, rules, pool and teacher of the dose3 build
    local tag="$1" out="$2" student="$3" rows="$4"; shift 4
    [ -s "$out" ] && return 0
    kscript "m_mine_$tag" 7200 "$out" "$PY" "$KITCHEN/bridge/splade_mine_and_score.py" --student "models/$student" --splade-teacher models/soup-v9b \
        --dense-teacher "$PD" --rows "$rows" --pool-rows "$POOLROWS" --dense-scale "$SCALE" --dense-cache "$DCACHE" --output "$out" "$@"
}
rows_control() {  # rows_control OLD NEW OUT_JSON: the check of mined rows against the rows they replace (same rows in the same order); prints three CONTROL lines
    "$PY" - "$1" "$2" "$3" <<'PYEOF'
import json, math, statistics as st, sys
old_path, new_path, out = sys.argv[1:4]
def mass(r):
    s = [max(r["pos_scores"])] + list(r["neg_scores"]); m = max(s); e = [math.exp((x - m) / 2.0) for x in s]
    return e[0] / sum(e)
side = json.load(open(new_path + ".mined.json"))
n = 0; new_neg = tot_neg = all_new = none_new = 0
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
       "rows_with_negative_above_positive": dict(flip), "share_with_negative_above_positive": {k: flip[k] / n for k in flip},
       "teacher_positive_mass_median": {k: st.median(p[k]) for k in p}, "teacher_positive_mass_above_095": {k: sum(x > 0.95 for x in p[k]) / n for k in p},
       "median_margin": {k: st.median(margin[k]) for k in margin}, "median_negative_chars": {k: st.median(chars[k]) for k in chars},
       "miner_ranks_a_positive_first": side.get("student_ranks_a_positive_first"), "teacher_ranks_a_positive_first": side.get("teacher_ranks_a_positive_first"),
       "by_origin": side.get("by_origin"), "pools": side.get("pools"), "top_k": side.get("top_k"), "hard": side.get("hard"), "len_window": side.get("len_window"),
       "positive_scores_old_vs_new": {"median_abs_diff": pos_diff[len(pos_diff) // 2], "p99_abs_diff": pos_diff[int(0.99 * (len(pos_diff) - 1))], "max_abs_diff": pos_diff[-1]}}
json.dump(rep, open(out, "w"), indent=2)
print("CONTROL rows %d (queries and positives identical to the old rows); negatives new against the old rows: %.1f %% (rows with all 10 new %.1f %%, with none new %.1f %%)" % (
    n, 100 * rep["negatives_new_share"], 100 * rep["rows_with_all_negatives_new"], 100 * rep["rows_with_no_new_negative"]))
print("CONTROL rows with a negative above a positive: new %.1f %% (%d), old %.1f %% (%d); teacher P(pos) at T=2 median: new %.3f, old %.3f; share above 0.95: new %.3f, old %.3f; median margin new %.2f, old %.2f" % (
    100 * flip["new"] / n, flip["new"], 100 * flip["old"] / n, flip["old"], rep["teacher_positive_mass_median"]["new"], rep["teacher_positive_mass_median"]["old"],
    rep["teacher_positive_mass_above_095"]["new"], rep["teacher_positive_mass_above_095"]["old"], rep["median_margin"]["new"], rep["median_margin"]["old"]))
print("CONTROL the miner ranks a positive first in %.1f %% of the rows, the teacher in %.1f %%; positive scores old vs new: median |diff| %.4f, max %.4f; median negative length new %d, old %d chars" % (
    100 * (rep["miner_ranks_a_positive_first"] or 0), 100 * (rep["teacher_ranks_a_positive_first"] or 0), rep["positive_scores_old_vs_new"]["median_abs_diff"], rep["positive_scores_old_vs_new"]["max_abs_diff"],
    rep["median_negative_chars"]["new"], rep["median_negative_chars"]["old"]))
PYEOF
}
derive_cfg() {  # derive_cfg OUT_YAML RUN_NAME ROWS START_MODEL LR EPOCHS HEADER: a config from b1_rc_d3.yaml (the recipe of R-c'-d3) with these fields changed
    "$PY" - "$C/b1_rc_d3.yaml" "$@" <<'PYEOF'
import re, sys
base, out, run, rows, start, lr, epochs, header = sys.argv[1:9]
s = open(base, encoding="utf-8").read()
def sub(pattern, repl):
    global s
    s, n = re.subn(pattern, repl, s, flags=re.M)
    assert n == 1, pattern
sub(r"^runs_dir: runs/arm-b1-rc-d3$", "runs_dir: runs/" + run)
sub(r"^train_data: datasets/arms/n5-plus-kj-mined-dose3\.jsonl$", "train_data: " + rows)
sub(r"^  - models/arm-b1-rc-s1p4$", "  - models/" + start)
sub(r"^  - learning_rate: 2e-5$", "  - learning_rate: " + lr)
sub(r"^    num_train_epochs: 2$", "    num_train_epochs: " + epochs)
s = s.replace("# Queue b1c, version R-c', the dose3 round:", "# " + header + " (written by a stage of queue m from b1_rc_d3.yaml). The text of the original follows.\n# Queue b1c, version R-c', the dose3 round:", 1)
open(out, "w", encoding="utf-8").write(s)
PYEOF
}
