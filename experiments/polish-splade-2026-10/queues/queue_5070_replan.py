"""Planner 12 Nov: after U, query-cost front and q0 BEFORE mining and S1."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import queue_5070_followup as f
from queue_5070_p1_train import ROOT, EXP, PYTHON, digest, save_json, now
from queue_5070_query_policy import POSTINGS_BUDGET, pilot_decision, comparison, arm_density, inside_budget, measurement_bias_grid
import queue_5070_query_front as q

ACTIVATION = ROOT / f"logs/{q.PREFIX}-activation.json"


def configure_s1(decision):
    import yaml
    manifest = json.loads(f.MANIFEST.read_text())
    spec = manifest["specs"]["s1"]
    weight = decision["s1_query_regularizer_weight"]
    path = Path(spec["config"])
    config = yaml.safe_load(path.read_text())
    if config["sentence_transformers"]["query_regularizer_weight"] == weight:
        return {"query_regularizer_weight": weight, "config": str(path), "sha256": digest(path), "reason": decision["branch"]}
    if (ROOT / f"logs/{f.PREFIX}-s1-inputs.json").exists():
        raise ValueError("S1 already frozen/started; refusing a lambda change")
    config["sentence_transformers"]["query_regularizer_weight"] = weight
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    spec["config_sha256"] = digest(path)
    save_json(f.MANIFEST, manifest)
    return {"query_regularizer_weight": weight, "config": str(path), "sha256": digest(path), "reason": decision["branch"]}


def post_s1_measurement(model, env):
    variants = []
    for threshold in measurement_bias_grid():
        path = model if threshold == 0 else f.measurements.shifted_export(model, f.CACHE / "s1-stage2" / f"bias-{threshold:.2f}", threshold)
        label = f"s1-stage2-bias{threshold:.2f}"
        density = f.measurements.density(path, label, env)
        form = {"threshold": threshold, "model": str(path), "density": density}
        variants.append(form)
        if density["mean"] > 410:
            continue
        cost = f.measurements.cost(path, label, env)
        form["cost"] = cost
        if not inside_budget(cost["metrics"], density["mean"], 410):
            continue
        return {"tag": "s1-stage2", "variants": variants, "selected": form, "cost": cost,
                "tiny10": f.measurements.evaluate(path, label, "tiny10", env),
                "heldout8": f.measurements.evaluate(path, label, "heldout8", env)}
    save_json(EXP / f"results/data/{q.PREFIX}-s1-stage2-unmatched.json", {"variants": variants})
    raise ValueError("Post-S1 stage2 has no bias form inside native-base cost budget")


def supervisor():
    import fcntl
    if not ACTIVATION.exists():
        raise ValueError("Replanning boundary has not been activated after U")
    f.bind_measurements()
    result = json.loads(q.RESULT.read_text()) if q.RESULT.exists() else {"status": "activated_after_u", "started_at": now(),
                    "plan": str(EXP / "docs/PLAN-5070-QUERY-FRONT-2026-11-12.md"), "asymmetric_supported": False,
                    "deviations": ["PIRB has no separate query model; Z2 uses authorized symmetric fallback"]}
    if result.get("status") == "completed":
        f.status("completed", result=str(q.RESULT))
        return
    env = dict(os.environ, WANDB_MODE="disabled", ORPHAN_GUARD_EXEMPT="1", PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PIRB_DTYPE="fp16",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", REGIMES_ROOT=str(EXP / "results-regimes"), RESULTS_ROOT=str(EXP / "results"))
    with (ROOT / f"logs/{q.PREFIX}.lock").open("a") as own, (ROOT / "logs/gpu_5070.lock").open("a") as gpu:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                f.status("waiting_gpu_lock", plan=q.PREFIX)
                time.sleep(15)
        while subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
            f.status("waiting_gpu_idle", plan=q.PREFIX)
            time.sleep(15)
        legacy = json.loads(f.RESULT.read_text())
        if "u" not in legacy:
            raise ValueError("U is not fully measured; refusing to interrupt or replace it")
        manifest = json.loads(f.MANIFEST.read_text())
        if digest(f.P0_DATA) != manifest["p0_data_sha256"]:
            raise ValueError("Frozen 80k P0 rows changed")
        for filename, expected in manifest["tools_sha256"].items():
            if digest(f.KITCHEN / filename) != expected:
                raise ValueError("Reviewed kitchen tool changed")
        front = q.frontier(f, env, result)
        q.report(result, legacy)
        q0 = q.q0_measurement(f, env, result)
        result["s1_configuration"] = dict(configure_s1(q0["decision"]), launched=False)
        save_json(q.RESULT, result)
        q.report(result, legacy)
        target_density = arm_density(legacy["p0"])
        smoke_path = f.DATA / "mining-smoke300.jsonl"
        if "mined" not in legacy:
            f.mine(f.P0_DATA, smoke_path, env, limit=300, cache_tag="smoke300")
            smoke = json.loads(Path(str(smoke_path) + ".mined.json").read_text())
            save_json(EXP / f"results/data/{f.PREFIX}-mining-estimate.json", f.estimate_mining(smoke, f.P0_DATA))
            f.mine(f.P0_DATA, f.DATA / "mined-80k-raw.jsonl", env)
            f.score(f.DATA / "mined-80k-raw.jsonl", f.DATA / "mined-80k-scored.jsonl", env)
            save_json(EXP / f"results/data/{f.PREFIX}-mined-targets.json", f.list_report(f.P0_DATA, f.DATA / "mined-80k-scored.jsonl"))
            trained = f.train("mined", env)
            legacy["mined"] = f.measured_arm(Path(trained["final"]), "mined", target_density, env)
            legacy["status"] = "pilots_completed_replanned"
            f.save_report(legacy)
        legacy["decisions"] = pilot_decision(legacy["p0"], legacy["mined"], legacy["u"], front["a_reference_points"])
        legacy["query_regularization_decision"] = q0["decision"]
        legacy["seed43_policy"] = {"skipped": True, "reason": "P0+one pilot repeat would exceed the authorized 3h maximum delay before best-shot S1"}
        f.save_report(legacy)
        q.report(result, legacy)
        if "s1" not in legacy:
            use_fresh = legacy["decisions"]["u_branch"] == "include_fresh"
            argv = [str(PYTHON), str(f.KITCHEN / "followup_rows_5070.py"), "build-s1", "--root", str(ROOT), "--output", str(f.DATA)]
            if use_fresh:
                argv += ["--use-fresh"]
            f.command(argv, "prepare-s1", env)
            source = f.DATA / "s1-raw.jsonl"
            selection = json.loads((f.DATA / "s1-selection.json").read_text())
            smoke = json.loads(Path(str(smoke_path) + ".mined.json").read_text())
            estimate = f.estimate_mining(smoke, source) if legacy["decisions"]["use_mined_lists"] else None
            use_mined = estimate is not None and estimate["estimated_mining_seconds"] <= 8 * 3600
            legacy["s1_preparation"] = {"selection": selection, "mining_estimate": estimate, "use_mined_lists": use_mined,
                                         "query_regularizer_weight": q0["decision"]["s1_query_regularizer_weight"]}
            if estimate is not None and not use_mined:
                legacy["deviations"].append("S1 mining estimate exceeds 8h; use old own-row lists as authorized")
            f.save_report(legacy)
            if use_mined:
                f.mine(source, f.DATA / "s1-mined-raw.jsonl", env, cache_tag="s1")
                f.score(f.DATA / "s1-mined-raw.jsonl", f.DATA / "s1-scored.jsonl", env)
            elif use_fresh:
                f.score(source, f.DATA / "s1-scored.jsonl", env)
            elif not (f.DATA / "s1-scored.jsonl").exists():
                (f.DATA / "s1-scored.jsonl").symlink_to(source.resolve())
            result["s1_configuration"].update(launched=True, launched_at=now(), selection=selection)
            save_json(q.RESULT, result)
            q.report(result, legacy)
            trained = f.train("s1", env)
            model = Path(trained["final"])
            legacy["s1"] = {"tag": "s1", "model": str(model), "density": f.measurements.density(model, "s1-final", env),
                            "tiny10": f.measurements.evaluate(model, "s1-final", "tiny10", env),
                            "heldout8": f.measurements.evaluate(model, "s1-final", "heldout8", env),
                            "cost": f.measurements.cost(model, "s1-final", env)}
            legacy["status"] = "s1_completed_stage2_pending"
            f.save_report(legacy)
        if "s1-stage2" not in legacy:
            f.prepare_s1_stage2(Path(legacy["s1"]["model"]))
            trained = f.train("s1-stage2", env)
            legacy["s1-stage2"] = post_s1_measurement(Path(trained["final"]), env)
        reference = q0["selected"] if q0["decision"]["adopt_q0"] else q.stage2_arm("t1-a")
        final_delta = comparison(legacy["s1-stage2"], reference, front["a_reference_points"])
        legacy["s1_readout"] = dict(final_delta, primary_metric="post-stage2 tiny10 versus matching T1-A/q0 recipe",
                                     reference="T1-A-q0" if q0["decision"]["adopt_q0"] else "T1-A",
                                     heldout8_delta=legacy["s1-stage2"]["heldout8"]["score"] - reference["heldout8"]["score"],
                                     within_budget=inside_budget(legacy["s1-stage2"]["cost"]["metrics"], arm_density(legacy["s1-stage2"]), 410),
                                     next="Wait for user decision on epoch5/F; raw S1 is diagnostic, not the success criterion")
        legacy.update(status="completed", finished_at=now())
        f.save_report(legacy)
        result.update(status="completed", finished_at=now(), s1_readout=legacy["s1_readout"])
        save_json(q.RESULT, result)
        q.report(result, legacy)
        f.status("completed", result=str(q.RESULT), next="User decision required for epoch5/F")


if __name__ == "__main__":
    os.chdir(ROOT)
    try:
        supervisor()
    except Exception as exc:
        f.status("failed", error=str(exc), plan=q.PREFIX)
        raise
