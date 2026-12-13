"""Planner Z2/Z3 measurements; symmetric fallback is explicit in every row."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now
from queue_5070_query_policy import POSTINGS_BUDGET, choose_two_front_forms, comparison, q0_decision, measurement_bias_grid

PREFIX = "mlm-query-replan-20261112"
RESULT = EXP / f"results/data/{PREFIX}.json"
CHOICE = ROOT / f"logs/{PREFIX}-q0-decision.json"
FRONT_CACHE = ROOT / "cache" / PREFIX


def native_baseline_export():
    """Make the genuine Hub model usable by the existing regime runner on CPU."""
    source = Path(json.loads((ROOT / "logs/mlm-stage2-20261111-manifest.json").read_text())["specs"]["t1-b"]["start"])
    target = FRONT_CACHE / "native-polish-splade"
    marker = target / "verified-native-export.json"
    if target.exists():
        recorded = json.loads(marker.read_text())
        if recorded["source_sha256"] != digest(source / "model.safetensors") or recorded["export_sha256"] != digest(target / "model.safetensors"):
            raise ValueError("Native baseline export changed")
        return target
    from sentence_transformers import SparseEncoder
    from safetensors.torch import load_file
    import torch
    from training.backends.splade_checkpoint_compat import restore_and_verify_mlm_weights, clear_single_device_map, add_decoder_bias_alias
    model = SparseEncoder(str(source), device="cpu", model_kwargs={"device_map": "cpu"})
    verified = restore_and_verify_mlm_weights(model, source)
    clear_single_device_map(model[0].auto_model)
    model.max_seq_length = 512
    model.save(str(target))
    add_decoder_bias_alias(target)
    original, exported = load_file(str(source / "model.safetensors")), load_file(str(target / "model.safetensors"))
    buffers = dict(model[0].auto_model.named_buffers())
    for key, value in original.items():
        actual = exported.get(key, buffers.get(key))
        if actual is None or not torch.equal(value, actual):
            raise ValueError(f"Native export tensor changed: {key}")
    save_json(marker, {"source": str(source), "source_sha256": digest(source / "model.safetensors"),
                       "export_sha256": digest(target / "model.safetensors"), "verification": verified,
                       "bias": "original preserved; both aliases", "max_seq_length": 512})
    return target


def stage2_arm(tag):
    return next(a for a in json.loads((EXP / "results/data/mlm-stage2-20261111.json").read_text())["arms"] if a["tag"] == tag)


def row_from_stage2(arm, label):
    selected = next(v for v in arm["variants"] if v["threshold"] == arm["selected_threshold"])
    return {"model": label, "threshold": arm["selected_threshold"], "index_form": selected["model"], "query_form": selected["model"],
            "evaluation_mode": "symmetric", "tiny10": arm["tiny10"], "cost": arm["cost"], "density": arm["selected_density"],
            "documents_change_with_bias": True}


def profiled_form(followup, raw, tag, threshold, env):
    path = raw if threshold == 0 else followup.measurements.shifted_export(raw, FRONT_CACHE / tag / f"bias-{threshold:.2f}", threshold)
    label = f"queryfront-{tag}-bias{threshold:.2f}"
    return {"model": tag, "threshold": threshold, "index_form": str(path), "query_form": str(path),
            "evaluation_mode": "symmetric_fallback_no_query_model_support", "documents_change_with_bias": True,
            "cost": followup.measurements.cost(path, label, env), "label": label}


def frontier(followup, env, result):
    if "frontier" in result:
        return result["frontier"]
    a, b = stage2_arm("t1-a"), stage2_arm("t1-b")
    for arm in (a, b):
        if digest(ROOT / arm["training"]["final"] / "model.safetensors") != arm["training"]["final_weights_sha256"]:
            raise ValueError("Frozen T1 frontier source changed")
    rows = [row_from_stage2(a, "T1-A-control"), row_from_stage2(b, "T1-B-control")]
    b_forms = [profiled_form(followup, ROOT / b["training"]["final"], "t1-b", t, env) for t in (0.25, 0.35, 0.50, 0.70)]
    selected = choose_two_front_forms(b_forms)
    for form in selected:
        form["tiny10"] = followup.measurements.evaluate(Path(form["index_form"]), form["label"], "tiny10", env)
        form["density"] = followup.measurements.density(Path(form["index_form"]), form["label"], env)
        rows.append(form)
    a_forms = [profiled_form(followup, ROOT / a["training"]["final"], "t1-a", t, env) for t in (0.0, 0.05, 0.10)]
    for form in a_forms:
        form["tiny10"] = followup.measurements.evaluate(Path(form["index_form"]), form["label"], "tiny10", env)
        form["density"] = followup.measurements.density(Path(form["index_form"]), form["label"], env)
        rows.append(form)
    native = native_baseline_export()
    native_row = {"model": "native-polish-splade", "threshold": 0, "index_form": str(native), "query_form": str(native),
                  "evaluation_mode": "symmetric_native_preserved_bias", "documents_change_with_bias": False,
                  "tiny10": followup.measurements.evaluate(native, "queryfront-native", "tiny10", env),
                  "cost": {"metrics": json.loads((EXP / "results/sparsity/mlm-stage2-20261111-base-index-cost.json").read_text())["models"]["model"],
                           "file": str(EXP / "results/sparsity/mlm-stage2-20261111-base-index-cost.json")}}
    rows.append(native_row)
    matched = next(row for row in selected if row["target_postings"] == 5300)
    gap = matched["tiny10"]["score"] - a["tiny10"]["score"]
    branch = "operating_point_explains_most_gap" if gap <= 1.0 else "stage1_quality_gap_remains" if gap >= 2.0 else "both_components"
    points = [{"postings": row["cost"]["metrics"]["postings_per_query"], "score": row["tiny10"]["score"], "model": row["model"],
               "score_file": row["tiny10"]["file"], "cost_file": row["cost"]["file"]} for row in rows if row["model"] in {"T1-A-control", "t1-a"}]
    data = {"rows": rows, "b_profile_grid": b_forms, "a_reference_points": points,
            "b_near_5300_minus_t1a": gap, "b_actual_postings_near_5300": matched["cost"]["metrics"]["postings_per_query"],
            "branch": branch, "asymmetric_supported": False,
            "limitation": "PIRB_QUERY_MODEL / separate query model absent in this fork. Symmetric fallback changes BOTH documents and queries. Bias is a coarse front, not a best achievable model or a causal query-only experiment."}
    result["frontier"] = data
    result["status"] = "frontier_completed"
    save_json(RESULT, result)
    return data


def register_q0(followup):
    import yaml
    manifest = json.loads(followup.MANIFEST.read_text())
    if "q0" in manifest["specs"]:
        return
    base_manifest = json.loads((ROOT / "logs/mlm-stage2-20261111-manifest.json").read_text())
    base = base_manifest["specs"]["t1-a"]
    config = yaml.safe_load(Path(base["config"]).read_text())
    config["sentence_transformers"]["query_regularizer_weight"] = 0.0
    config["runs_dir"] = f"runs/arm-{PREFIX}-t1-a-q0"
    path = EXP / "configs/next/5070" / f"{PREFIX}-t1-a-q0.yaml"
    if path.exists() and yaml.safe_load(path.read_text()) != config:
        raise ValueError("q0 configuration changed")
    if not path.exists():
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    original = yaml.safe_load(Path(base["config"]).read_text())
    check = deepcopy(config)
    check["runs_dir"] = original["runs_dir"]
    check["sentence_transformers"]["query_regularizer_weight"] = original["sentence_transformers"]["query_regularizer_weight"]
    if check != original:
        raise ValueError("q0 differs from T1-A in settings other than query penalty/output")
    manifest["specs"]["q0"] = {"tag": "q0", "config": str(path), "config_sha256": digest(path), "data": str(ROOT / config["train_data"]),
            "start": base["start"], "start_sha256": base["start_sha256"], "run_name": Path(config["runs_dir"]).name,
            "epochs": 2, "batch_size": 2, "accumulation": 16, "quarter_measurements": False}
    save_json(followup.MANIFEST, manifest)


def q0_measurement(followup, env, result):
    if "q0" in result:
        return result["q0"]
    register_q0(followup)
    trained = followup.train("q0", env)
    raw = Path(trained["final"])
    variants, first_density_fit, chosen = [], None, None
    for threshold in measurement_bias_grid():
        path = raw if threshold == 0 else followup.measurements.shifted_export(raw, followup.CACHE / "q0" / f"bias-{threshold:.2f}", threshold)
        label = f"q0-bias{threshold:.2f}"
        density = followup.measurements.density(path, label, env)
        if density["mean"] > 410:
            variants.append({"threshold": threshold, "density": density, "model": str(path)})
            continue
        form = {"tag": "T1-A-q0", "threshold": threshold, "model": str(path), "selected_density": density,
                "density": density, "index_form": str(path), "query_form": str(path), "evaluation_mode": "symmetric",
                "cost": followup.measurements.cost(path, label, env)}
        if first_density_fit is None or form["cost"]["metrics"]["postings_per_query"] <= POSTINGS_BUDGET:
            form["tiny10"] = followup.measurements.evaluate(path, label, "tiny10", env)
            form["heldout8"] = followup.measurements.evaluate(path, label, "heldout8", env)
        variants.append(form)
        if first_density_fit is None:
            first_density_fit = form
        if form["cost"]["metrics"]["postings_per_query"] <= POSTINGS_BUDGET:
            chosen = form
            break
    if chosen is None:
        save_json(EXP / f"results/data/{PREFIX}-q0-unmatched.json", {"variants": variants})
        raise ValueError("No measured q0 form meets density<=410 and postings<=16807; review required")
    policy_path = ROOT / f"logs/{PREFIX}-marginal-policy.json"
    marginal = json.loads(policy_path.read_text()).get("policy", "keep") if policy_path.exists() else "keep"
    decision = q0_decision(chosen, stage2_arm("t1-a"), result["frontier"]["a_reference_points"], marginal)
    decision["source"] = str(RESULT)
    save_json(CHOICE, decision)
    data = {"selected": chosen, "first_density_fit": first_density_fit, "variants": variants, "decision": decision,
            "input_config": json.loads(followup.MANIFEST.read_text())["specs"]["q0"]}
    result["q0"] = data
    result["status"] = "q0_completed"
    save_json(RESULT, result)
    return data


def report(result, legacy=None):
    rows = list(result.get("frontier", {}).get("rows", []))
    q0 = result.get("q0", {})
    if q0:
        rows.append(q0["selected"])
        first = q0["first_density_fit"]
        if first["threshold"] != q0["selected"]["threshold"]:
            rows.append(dict(first, model="q0-first-density-fit-over-postings-budget"))
    lines = ["# Z2/Z3: front koszt–jakość i query lambda=0", "", f"Updated {now()}; state {result.get('status')}.", "",
             "PIRB_QUERY_MODEL absent: symmetric fallback changes documents and queries together. These are coarse descriptive fronts, not query-only causal effects.", "",
             "| model | index | queries | tiny10 | doc dims | query dims | postings/query | source JSON |", "|---|---|---|---:|---:|---:|---:|---|"]
    for row in rows:
        if "tiny10" not in row:
            continue
        metrics = row["cost"]["metrics"]
        name = row.get("tag", row.get("model"))
        lines.append(f"| {name} T={row['threshold']} | {row['index_form']} | {row['query_form']} | {row['tiny10']['score']:.4f} | {metrics['doc_active_mean']:.2f} | {metrics['query_active_mean']:.2f} | {metrics['postings_per_query']:.2f} | {row['tiny10']['file']}; {row['cost']['file']} |")
    if "frontier" in result:
        f = result["frontier"]
        lines += ["", f"Z2: B near {f['b_actual_postings_near_5300']:.1f} postings minus T1-A = {f['b_near_5300_minus_t1a']:+.4f}; branch={f['branch']}. Symmetric document changes confound a query-only interpretation."]
    if q0:
        d = q0["decision"]
        lines += ["", f"Z3: tiny10 delta={d['tiny10_delta']:+.4f}; postings delta={d['postings_delta']:+.1f}; branch={d['branch']}; S1 query lambda={d['s1_query_regularizer_weight']}; post-S1 stage2 query lambda={d['post_s1_stage2_query_regularizer_weight']}.",
                  "Front movement is a descriptive proxy, not a proved causal decomposition: " + json.dumps(d, ensure_ascii=False)]
    if legacy:
        for name in ("u", "mined"):
            if name in legacy:
                delta = comparison(legacy[name], legacy["p0"], result.get("frontier", {}).get("a_reference_points", []))
                lines += ["", name + " versus P0: " + json.dumps(delta, ensure_ascii=False)]
    if "s1_configuration" in result:
        lines += ["", "S1 configuration and launch status: " + json.dumps(result["s1_configuration"], ensure_ascii=False)]
    (EXP / "results/summary_5070_query_front_20261112.md").write_text("\n".join(lines) + "\n")
