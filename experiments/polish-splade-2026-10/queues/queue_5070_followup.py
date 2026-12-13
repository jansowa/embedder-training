"""Authorized steps 3, 3b and conditional S1 after the matched T1 transfer test."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, attach_checkpoint_observer, digest, now, save_json
import queue_5070_stage2 as measurements
from queue_5070_teacher_pilots import EXPECTED_START
sys.path.insert(0, str(ROOT))

PREFIX = "mlm-followup-20261111"
STATE = ROOT / f"logs/{PREFIX}-state.json"
MANIFEST = ROOT / f"logs/{PREFIX}-manifest.json"
RESULT = EXP / f"results/data/{PREFIX}.json"
DATA = ROOT / "datasets/arms" / PREFIX
CACHE = ROOT / "cache" / PREFIX
KITCHEN = Path("/mnt/c/work/data-kitchen/retrieval-data-kitchen-stage2-20261111/bridge")
P0_DATA = ROOT / "datasets/arms/mlm-next-days-20261110/p0-ensemble-80k.jsonl"
MIN_FREE_DISK_BYTES = 12_000_000_000
STAGE2 = EXP / "results/data/mlm-stage2-20261111.json"


def status(value, **extra):
    save_json(STATE, dict(status=value, updated_at=now(), pid=os.getpid(), **extra))


def bind_measurements():
    # Reuse measurement code without touching the already-running T1 service or its globals.
    measurements.PREFIX = PREFIX
    measurements.STATE = STATE


def equal_or_lower_cost(candidate, control):
    # Selection-sample density is checked separately by pilot_decision.
    from queue_5070_query_policy import POSTINGS_BUDGET
    return math.isfinite(candidate["postings_per_query"]) and candidate["postings_per_query"] <= POSTINGS_BUDGET + 1e-6


def pilot_decision(control, mined, rejected):
    from queue_5070_query_policy import pilot_decision as decide
    front_path = EXP / "results/data/mlm-query-replan-20261112.json"
    front = json.loads(front_path.read_text()).get("frontier", {}).get("a_reference_points", []) if front_path.exists() else []
    return decide(control, mined, rejected, front)


def prepare_templates():
    import yaml
    DATA.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    stage2_manifest = json.loads((ROOT / "logs/mlm-stage2-20261111-manifest.json").read_text())
    start = Path(stage2_manifest["specs"]["t1-a"]["start"])
    if digest(start / "model.safetensors") != EXPECTED_START:
        raise ValueError("Protected A weights changed")
    alias = CACHE / "start-A"
    if alias.exists() or alias.is_symlink():
        if alias.resolve() != start.resolve():
            raise ValueError("Starting alias changed")
    else:
        alias.symlink_to(start.resolve(), target_is_directory=True)
    template = yaml.safe_load((EXP / "configs/next/5070/mlm-teacher-pilots-20261111-p0-ensemble.yaml").read_text())
    specs = {}
    for tag, data in (("mined", DATA / "mined-80k-scored.jsonl"), ("u", DATA / "u-80k-scored.jsonl"), ("s1", DATA / "s1-scored.jsonl")):
        config = deepcopy(template)
        config["architectures"] = [str(alias.relative_to(ROOT))]
        config["train_data"] = str(data.relative_to(ROOT))
        config["runs_dir"] = f"runs/arm-{PREFIX}-{tag}"
        # No quality/density stopping gates; only numerical or infrastructure failures stop training.
        config["sentence_transformers"]["splade_activation_stats"].pop("stop_below", None)
        if tag == "s1":
            config["hparams"][0]["learning_rate"] = 2e-5
            config["sentence_transformers"].update(warmup_steps=250, lr_scheduler_type="linear", save_at_fractions=[0.25, 0.5, 0.75, 1.0])
        path = EXP / "configs/next/5070" / f"{PREFIX}-{tag}.yaml"
        if path.exists() and yaml.safe_load(path.read_text()) != config:
            raise ValueError("Refusing to change a follow-up configuration")
        if not path.exists():
            path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        specs[tag] = {"tag": tag, "config": str(path), "config_sha256": digest(path), "data": str(data),
                      "start": str(start), "start_sha256": EXPECTED_START, "run_name": Path(config["runs_dir"]).name,
                      "epochs": 1, "batch_size": 8, "accumulation": 4, "quarter_measurements": tag == "s1"}
    result = {"created_at": now(), "specs": specs, "start_sha256": EXPECTED_START,
              "p0_data_sha256": digest(P0_DATA), "frozen_pilot_ids_sha256": digest(P0_DATA.parent / "pilot80k.ids"),
              "kitchen": str(KITCHEN), "tools_sha256": {p.name: digest(p) for p in KITCHEN.glob("*.py")},
              "scope": "After T1: step3 own-group mining + step3b U; one full S1; stage2 after S1 if it helped A. No epoch5/F; no cleanup or publishing.",
              "source_plan": str(EXP / "docs/PLAN-5070-STAGE2-2026-11-11.md")}
    if MANIFEST.exists():
        old = json.loads(MANIFEST.read_text())
        if any(old["specs"].get(k) != v for k, v in specs.items()) or old["p0_data_sha256"] != result["p0_data_sha256"]:
            raise ValueError("Follow-up manifest changed")
        return old
    save_json(MANIFEST, result)
    return result


def freeze_spec(tag):
    manifest = json.loads(MANIFEST.read_text())
    spec = manifest["specs"][tag]
    if digest(Path(spec["config"])) != spec["config_sha256"] or digest(Path(spec["start"]) / "model.safetensors") != spec["start_sha256"]:
        raise ValueError("Frozen config or starting weights changed")
    frozen_path = ROOT / f"logs/{PREFIX}-{tag}-inputs.json"
    value = dict(spec, data_sha256=digest(Path(spec["data"])))
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != value:
        raise ValueError("Training data/config changed after binding")
    save_json(frozen_path, value)
    return value


def checkpoints(run, expected):
    import struct
    import zipfile
    from queue_5070_p1_service import intact_checkpoint
    paths = list(run.glob("checkpoint-*")) + list((run / "epoch-checkpoints").glob("epoch-*-step-*"))
    for path in sorted(paths, key=lambda p: int(p.name.split("-")[-1]), reverse=True):
        try:
            state = json.loads((path / "trainer_state.json").read_text())
            intact_checkpoint(path, max_steps=state["max_steps"])
        except (OSError, ValueError, KeyError, struct.error, zipfile.BadZipFile):
            continue
        if json.loads((path / "followup-inputs.json").read_text()) != expected:
            raise ValueError("Resume provenance differs")
        return path
    raise ValueError("No complete follow-up checkpoint; refusing to restart")


def quarter_steps(max_steps):
    return {max(1, round(f * max_steps)) for f in (0.25, 0.5, 0.75)} - {max_steps}


def worker(tag, resume):
    from transformers import TrainerCallback
    from sentence_transformers import SparseEncoderTrainer
    from training.backends import sentence_transformers_backend as backend
    from training.backends.splade_checkpoint_compat import (
        add_decoder_bias_alias, clear_single_device_map, restore_and_verify_mlm_weights, reload_sparse_model_on_cpu,
    )
    from queue_5070_p1_service import intact_checkpoint
    from queue_5070_p1_continue_ab import apply_arm_checkpoint_policy
    from training.train import main as train_main
    spec = json.loads((ROOT / f"logs/{PREFIX}-{tag}-inputs.json").read_text())
    if digest(Path(spec["config"])) != spec["config_sha256"] or digest(Path(spec["data"])) != spec["data_sha256"] or digest(Path(spec["start"]) / "model.safetensors") != spec["start_sha256"]:
        raise ValueError("Worker inputs changed")
    original = backend._build_splade_model
    def build(*args, **kwargs):
        model = original(*args, **kwargs)
        clear_single_device_map(model[0].auto_model)
        print(restore_and_verify_mlm_weights(model, Path(spec["start"])), flush=True)
        return model
    backend._build_splade_model = build
    if resume:
        SparseEncoderTrainer._load_from_checkpoint = lambda trainer, path: reload_sparse_model_on_cpu(trainer, Path(path))
    result = {"tag": tag, "started_at": now(), "inputs": spec}
    resumed_step = json.loads((resume / "trainer_state.json").read_text())["global_step"] if resume else 0
    class Monitor(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.consecutive_amp_skips = 0
            self.last_amp_skip = False
            apply_arm_checkpoint_policy(args, state)
            if args.per_device_train_batch_size != spec["batch_size"] or args.gradient_accumulation_steps != spec["accumulation"] or args.num_train_epochs != spec["epochs"]:
                raise ValueError("Physical batch, accumulation or epoch recipe changed")
            if state.global_step != resumed_step:
                raise ValueError("Optimizer step did not resume")
            if resume and state.max_steps != json.loads((resume / "trainer_state.json").read_text())["max_steps"]:
                raise ValueError("LR scheduler duration changed on resume")
            if tag.split("-seed")[0] in {"mined", "u", "p0"} and state.max_steps != 2500:
                raise ValueError("Pilot must have 2500 optimizer updates")
            self.quarters = quarter_steps(state.max_steps) if spec["quarter_measurements"] else set()
            from queue_5070_numerics import restore_scaler
            scaler = getattr(kwargs.get('optimizer'), 'scaler', None)
            if resume and scaler is not None:
                restored = restore_scaler(scaler, resume)
                print(f'[AMP] scaler restored={restored}, scale={scaler.get_scale()}', flush=True)
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            from queue_5070_numerics import validate_log
            def parameters_finite():
                import torch
                return all(bool(torch.isfinite(p).all()) for p in kwargs['model'].parameters())
            skipped = bool(getattr(kwargs.get('optimizer'), 'step_was_skipped', False))
            if validate_log(logs, step_was_skipped=skipped, parameters_finite=parameters_finite):
                logs['amp_overflow_step_skipped'] = 1
                print(f'[AMP] step {state.global_step}: verified skipped overflow, finite loss and weights; continue with adapted scale', flush=True)
            with (Path(args.output_dir) / "followup-telemetry.jsonl").open("a") as out:
                out.write(json.dumps({"step": state.global_step, "epoch": state.epoch, "time": now(), "metrics": logs}) + "\n")
            return control

        def on_step_end(self, args, state, control, **kwargs):
            self.last_amp_skip = bool(getattr(kwargs.get('optimizer'), 'step_was_skipped', False))
            self.consecutive_amp_skips = self.consecutive_amp_skips + 1 if self.last_amp_skip else 0
            if self.consecutive_amp_skips > 16:
                raise RuntimeError('More than 16 consecutive skipped AMP updates; diagnose numeric instability')
            if self.last_amp_skip:
                scaler = getattr(kwargs.get('optimizer'), 'scaler', None)
                with (Path(args.output_dir) / 'amp-overflows.jsonl').open('a') as out:
                    out.write(json.dumps({'step': state.global_step, 'time': now(), 'optimizer_step_skipped': True,
                        'scale': scaler.get_scale() if scaler else None, 'consecutive': self.consecutive_amp_skips}) + '\n')
            if state.global_step == resumed_step + 1 or state.global_step in self.quarters:
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            output = Path(args.output_dir)
            targets = [output / f"checkpoint-{state.global_step}"] + list((output / "epoch-checkpoints").glob(f"epoch-*-step-{state.global_step}"))
            from training.checkpoints import fraction_checkpoint_name
            targets += [output / fraction_checkpoint_name(f) for f in (0.25, 0.5, 0.75, 1.0) if round(f * state.max_steps) == state.global_step and (output / fraction_checkpoint_name(f)).exists()]
            for target in targets:
                from queue_5070_numerics import save_scaler
                save_scaler(getattr(kwargs.get('optimizer'), 'scaler', None), target)
                add_decoder_bias_alias(target)
                intact_checkpoint(target, max_steps=state.max_steps)
                save_json(target / "followup-inputs.json", spec)
            if state.global_step in self.quarters and state.global_step > resumed_step:
                # Yield only AFTER a complete optimizer/scheduler/RNG save; the next worker
                # resumes the same total scheduler and data position after GPU measurements.
                control.should_training_stop = True
            return control

        def on_train_end(self, args, state, control, **kwargs):
            result.update(step=state.global_step, max_steps=state.max_steps, epoch=state.epoch,
                          output_dir=args.output_dir, completed=state.global_step == state.max_steps,
                          checkpoint=str(Path(args.output_dir) / f"checkpoint-{state.global_step}"),
                          final=str(Path(args.output_dir) / "final"), finished_at=now())
            return control
    attach_checkpoint_observer(Monitor)
    command = ["--config", spec["config"]]
    if resume:
        from queue_5070_resume_paths import resume_cli_path
        command += ["--resume-from-checkpoint", str(resume_cli_path(resume))]
    rc = train_main(command)
    if rc:
        return rc
    if not result["completed"] and (not spec["quarter_measurements"] or result["step"] not in quarter_steps(result["max_steps"])):
        raise RuntimeError("Training ended early outside an authorized quarter measurement")
    add_decoder_bias_alias(Path(result["final"]))
    result["final_sha256"] = digest(Path(result["final"]) / "model.safetensors")
    save_json(ROOT / f"logs/{PREFIX}-{tag}-segment.json", result)
    if result["completed"]:
        save_json(ROOT / f"logs/{PREFIX}-{tag}-training.json", result)
    return 0


def wait_disk(tag):
    import shutil
    while min(shutil.disk_usage("/mnt/c").free, shutil.disk_usage(CACHE).free) < MIN_FREE_DISK_BYTES:
        status("waiting_disk", next_action=tag, required_free_bytes=MIN_FREE_DISK_BYTES)
        time.sleep(30)


def command(argv, label, env, *, new_arm=True):
    if new_arm:
        wait_disk(label)
    measurements.run_command(argv, label, env)


def train(tag, env):
    spec = freeze_spec(tag)
    target = CACHE / tag
    target.mkdir(exist_ok=True)
    link = ROOT / "runs" / spec["run_name"]
    if link.exists() or link.is_symlink():
        if link.resolve() != target.resolve():
            raise ValueError("Unexpected run target")
    else:
        link.symlink_to(target.resolve(), target_is_directory=True)
    final_result = ROOT / f"logs/{PREFIX}-{tag}-training.json"
    while not final_result.exists():
        runs = list(target.glob("**/resolved_config.yaml"))
        if len(runs) > 1:
            raise ValueError("Ambiguous existing training run")
        resume = checkpoints(runs[0].parent, spec) if runs else None
        if resume:
            checkpoint_state = json.loads((resume / "trainer_state.json").read_text())
            if spec["quarter_measurements"] and checkpoint_state["global_step"] in quarter_steps(checkpoint_state["max_steps"]):
                label = f"{tag}-s{checkpoint_state['global_step']}"
                measured = {"density": measurements.density(resume, label, env), "tiny10": measurements.evaluate(resume, label, "tiny10", env),
                            "cost": measurements.cost(resume, label, env)}
                save_json(EXP / f"results/data/{PREFIX}-{label}.json", measured)
        argv = [str(PYTHON), str(Path(__file__).resolve()), "--worker", "--tag", tag]
        if resume:
            argv += ["--resume", str(resume)]
        command(argv, tag + "-train", env, new_arm=resume is None)
    result = json.loads(final_result.read_text())
    if result["inputs"] != spec or digest(Path(result["final"]) / "model.safetensors") != result["final_sha256"]:
        raise ValueError("Completed training export differs")
    return result


def score(source, output, env):
    command([str(PYTHON), str(KITCHEN / "score_followup_5070.py"), "--rows", str(source), "--output", str(output),
             "--teacher", str(ROOT / "models/soup-v12"), "--root", str(ROOT)], output.stem + "-score", env)


def mine(source, output, env, *, limit=0, cache_tag="pilot"):
    argv = [str(PYTHON), str(KITCHEN / "mine_own_pool_sharded_5070.py"), "--root", str(ROOT), "--rows", str(source),
            "--student", str(CACHE / "start-A"), "--output", str(output), "--cache", str(CACHE / "mining" / cache_tag)]
    if limit:
        argv += ["--limit", str(limit)]
    command(argv, cache_tag + "-mine", env)


def measured_arm(model, tag, target_density, env):
    from queue_5070_query_policy import measurement_bias_grid
    variants = []
    selected = None
    for threshold in measurement_bias_grid():
        if threshold > 0.20 and selected is not None:
            break
        path = model if threshold == 0 else measurements.shifted_export(model, CACHE / tag / f"bias-{threshold:.2f}", threshold)
        measured = measurements.density(path, f"{tag}-bias{threshold:.2f}", env)
        variants.append({"threshold": threshold, "model": str(path), "density": measured})
        if selected is None and measured["mean"] <= target_density:
            selected = variants[-1]
    if selected is None:
        save_json(EXP / f"results/data/{PREFIX}-{tag}-unmatched.json", {"variants": variants})
        raise ValueError("No specified bias variant matches P0 density; no automatic extra tuning")
    label = f"{tag}-bias{selected['threshold']:.2f}"
    path = Path(selected["model"])
    return {"tag": tag, "variants": variants, "selected": selected,
            "tiny10": measurements.evaluate(path, label, "tiny10", env), "heldout8": measurements.evaluate(path, label, "heldout8", env),
            "cost": measurements.cost(path, label, env)}


def list_report(original, mined):
    sys.path.insert(0, str(KITCHEN))
    from followup_rows_5070 import rows, score_statistics
    before = score_statistics(original)
    after = score_statistics(mined)
    total, repeated = {}, {}
    from itertools import zip_longest
    for a, b in zip_longest(rows(original), rows(mined)):
        if a is None or b is None or (a["query_id"], a["query"], a["pos"]) != (b["query_id"], b["query"], b["pos"]):
            raise ValueError("Mining changed IDs, queries, positive passages or row order")
        group = a["p1_source"]
        total[group] = total.get(group, 0) + len(b["neg"])
        repeated[group] = repeated.get(group, 0) + sum(t in a["neg"] for t in b["neg"])
    return {"before": before, "after": after, "fraction_new_negatives_in_old_lists": {g: repeated[g] / n for g, n in total.items()},
            "original_file": str(original), "new_file": str(mined)}


def save_report(result):
    save_json(RESULT, result)
    lines = ["# Kroki 3 / 3b / S1", "", f"Stan: {result.get('status')}, aktualizacja {now()}.", "",
             f"Pełne źródła JSON, warianty biasu i decyzje: `{RESULT.relative_to(ROOT)}`.", "",
             "| ramię | tiny10 | heldout8 | wym./dok (koszt) | wym./query | postings/query |", "|---|---:|---:|---:|---:|---:|"]
    for name in ("p0", "u", "mined", "s1", "s1-stage2"):
        if name not in result:
            continue
        arm = result[name]
        c = arm["cost"]["metrics"]
        lines.append(f"| {name} | {arm['tiny10']['score']:.4f} | {arm['heldout8']['score']:.4f} | {c['doc_active_mean']:.2f} | {c['query_active_mean']:.2f} | {c['postings_per_query']:.2f} |")
        lines += ["", name + " źródła: " + ", ".join(arm[k]["file"] for k in ("tiny10", "heldout8", "cost")), ""]
    for key in ("decisions", "s1_preparation", "s1_readout", "deviations"):
        if key in result:
            lines += ["", key + ": " + json.dumps(result[key], ensure_ascii=False)]
    lines += ["", "Epoka 5 ani nowy start F nie są uruchamiane. Potrzebna będzie decyzja użytkownika po S1. Nie usuwamy artefaktów, nie publikujemy commitów."]
    (EXP / f"results/summary_5070_followup_20261111.md").write_text("\n".join(lines) + "\n")


def estimate_mining(smoke, source):
    """Include the Q*D exact-search term instead of linearly extrapolating only encodings."""
    sys.path.insert(0, str(KITCHEN))
    from followup_rows_5070 import rows
    from splade_mine_row_negatives import build_pools
    values = list(rows(source))
    pools = build_pools(values, ["p1_source"])
    from collections import Counter
    counts = Counter(r["p1_source"] for r in values)
    seconds = 0.0
    for group, telemetry in smoke["timings"].items():
        q, d = counts[group], len(pools[group])
        seconds += telemetry["query_seconds"] * q / telemetry["queries"]
        seconds += telemetry["document_seconds"] * d / telemetry["passages"]
        seconds += telemetry["search_seconds"] * q * d / telemetry["queries"] / telemetry["passages"]
    return {"estimated_mining_seconds": seconds, "pools": {g: len(v) for g, v in pools.items()}, "rows": dict(counts),
            "method": "smoke query/document encoding rates and exact search Q*D scaling; scoring additional"}


def supervisor():
    import fcntl
    bind_measurements()
    manifest = json.loads(MANIFEST.read_text())
    result = json.loads(RESULT.read_text()) if RESULT.exists() else {"status": "waiting_t1", "started_at": now(), "deviations": []}
    if result["status"] == "completed":
        status("completed", result=str(RESULT))
        return
    env = dict(os.environ, WANDB_MODE="disabled", ORPHAN_GUARD_EXEMPT="1", PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PIRB_DTYPE="fp16",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", REGIMES_ROOT=str(EXP / "results-regimes"), RESULTS_ROOT=str(EXP / "results"))
    with (ROOT / f"logs/{PREFIX}.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not STAGE2.exists() or json.loads(STAGE2.read_text()).get("status") != "completed":
            status("waiting_t1")
            time.sleep(30)
        with (ROOT / "logs/gpu_5070.lock").open("a") as gpu:
            while True:
                try:
                    fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    status("waiting_gpu_lock")
                    time.sleep(15)
            while subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
                status("waiting_gpu_idle")
                time.sleep(15)
            if digest(P0_DATA) != manifest["p0_data_sha256"]:
                raise ValueError("Frozen P0 list changed")
            for filename, expected in manifest["tools_sha256"].items():
                if digest(KITCHEN / filename) != expected:
                    raise ValueError("Reviewed kitchen tool changed")
            from training.backends.splade_checkpoint_compat import compatible_export
            p0_result = json.loads((EXP / "results/data/mlm-teacher-pilots-20261111.json").read_text())
            p0 = next(a for a in p0_result["arms"] if a["tag"] == "p0-ensemble")
            p0_model = compatible_export(ROOT / p0["final"], CACHE / "p0-compatible")
            if "p0" not in result:
                result["p0"] = {"tag": "p0", "density": measurements.density(p0_model, "p0", env),
                                "tiny10": {"score": p0["tiny10"], "file": str(EXP / "results-regimes/quantized/mlm-teacher-pilots-20261111-p0-ensemble/tiny10.json")},
                                "heldout8": measurements.evaluate(p0_model, "p0", "heldout8", env), "cost": measurements.cost(p0_model, "p0", env)}
                result["status"] = "p0_reference_completed"
                save_report(result)
            target_density = result["p0"]["density"]["mean"]
            # U was prepared on CPU while P1/T1 ran, so it is the first ready pilot.
            while not (DATA / "u-selection.json").exists():
                active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "splade-followup-prepare.service"]).returncode == 0
                if not active:
                    raise ValueError("CPU preparation of U did not complete; inspect the prepare service log")
                status("waiting_u_preparation")
                time.sleep(30)
            if "u" not in result:
                score(DATA / "u-80k-raw.jsonl", DATA / "u-80k-scored.jsonl", env)
                sys.path.insert(0, str(KITCHEN))
                from followup_rows_5070 import score_statistics
                u_stats = {"p0": score_statistics(P0_DATA), "u": score_statistics(DATA / "u-80k-scored.jsonl")}
                save_json(EXP / f"results/data/{PREFIX}-u-targets.json", u_stats)
                training = train("u", env)
                result["u"] = measured_arm(Path(training["final"]), "u", target_density, env)
                result["status"] = "u_completed"
                save_report(result)
            smoke_path = DATA / "mining-smoke300.jsonl"
            if "mined" not in result:
                mine(P0_DATA, smoke_path, env, limit=300, cache_tag="smoke300")
                smoke = json.loads(Path(str(smoke_path) + ".mined.json").read_text())
                estimate = estimate_mining(smoke, P0_DATA)
                save_json(EXP / f"results/data/{PREFIX}-mining-estimate.json", estimate)
                mine(P0_DATA, DATA / "mined-80k-raw.jsonl", env)
                score(DATA / "mined-80k-raw.jsonl", DATA / "mined-80k-scored.jsonl", env)
                save_json(EXP / f"results/data/{PREFIX}-mined-targets.json", list_report(P0_DATA, DATA / "mined-80k-scored.jsonl"))
                training = train("mined", env)
                result["mined"] = measured_arm(Path(training["final"]), "mined", target_density, env)
                result["status"] = "pilots_completed"
                save_report(result)
            result.setdefault("decisions", pilot_decision(result["p0"], result["mined"], result["u"]))
            save_report(result)
            selection = json.loads((DATA / "u-selection.json").read_text())
            proposed_rows = (selection["fresh_unused_rows"] if selection["fresh_unused_rows"] >= 80000 else 160000) if result["decisions"]["u_branch"] == "include_fresh" else 301026
            borderline = []
            if proposed_rows / 32 * 3.06 >= 8 * 3600:
                if result["decisions"]["use_mined_lists"] and abs(result["decisions"]["mined_minus_p0"]) <= 0.3 + 1e-9:
                    borderline.append("mined")
                if result["decisions"]["u_branch"] == "include_fresh" and abs(result["decisions"]["u_minus_p0"]) <= 0.3 + 1e-9:
                    borderline.append("u")
            if borderline and "seed43_readout" not in result:
                repeated = {}
                for original_tag in ("p0", *borderline):
                    tag = original_tag + "-seed43"
                    prepare_seed43(original_tag, tag)
                    trained = train(tag, env)
                    repeated[original_tag] = measured_arm(Path(trained["final"]), tag, target_density, env)
                    result["repeats"] = dict(result.get("repeats", {}), **{original_tag: repeated[original_tag]})
                    save_report(result)
                for tag in borderline:
                    delta = repeated[tag]["tiny10"]["score"] - repeated["p0"]["tiny10"]["score"]
                    acceptable_cost = equal_or_lower_cost(repeated[tag]["cost"]["metrics"], repeated["p0"]["cost"]["metrics"])
                    if tag == "mined" and not (delta >= 0.3 - 1e-9 and acceptable_cost):
                        result["decisions"]["use_mined_lists"] = False
                    if tag == "u" and not (delta >= -0.1 - 1e-9 and acceptable_cost):
                        result["decisions"]["u_branch"] = "inconclusive_after_repeat"
                result["seed43_readout"] = {tag: repeated[tag]["tiny10"]["score"] - repeated["p0"]["tiny10"]["score"] for tag in borderline}
                save_report(result)
            if "s1" not in result:
                use_fresh = result["decisions"]["u_branch"] == "include_fresh"
                argv = [str(PYTHON), str(KITCHEN / "followup_rows_5070.py"), "build-s1", "--root", str(ROOT), "--output", str(DATA)]
                if use_fresh:
                    argv += ["--use-fresh"]
                command(argv, "prepare-s1", env)
                source = DATA / "s1-raw.jsonl"
                selected = json.loads((DATA / "s1-selection.json").read_text())
                smoke = json.loads(Path(str(smoke_path) + ".mined.json").read_text())
                estimate = estimate_mining(smoke, source) if result["decisions"]["use_mined_lists"] else None
                use_mined = estimate is not None and estimate["estimated_mining_seconds"] <= 8 * 3600
                result["s1_preparation"] = {"selection": selected, "mining_estimate": estimate, "use_mined_lists": use_mined}
                if estimate is not None and not use_mined:
                    result["deviations"].append("Estimated S1 mining alone exceeds 8h; use old lists as authorized")
                save_report(result)
                if use_mined:
                    mine(source, DATA / "s1-mined-raw.jsonl", env, cache_tag="s1")
                    score(DATA / "s1-mined-raw.jsonl", DATA / "s1-scored.jsonl", env)
                elif use_fresh:
                    score(source, DATA / "s1-scored.jsonl", env)
                else:
                    target = DATA / "s1-scored.jsonl"
                    if not target.exists():
                        target.symlink_to(source.resolve())
                training = train("s1", env)
                model = Path(training["final"])
                result["s1"] = {"tag": "s1", "model": str(model), "density": measurements.density(model, "s1-final", env),
                                "tiny10": measurements.evaluate(model, "s1-final", "tiny10", env), "heldout8": measurements.evaluate(model, "s1-final", "heldout8", env),
                                "cost": measurements.cost(model, "s1-final", env)}
                result["status"] = "s1_completed"
                save_report(result)
            base_a = json.loads((EXP / "results/data/mlm-p1-v2-continuation-ab.json").read_text())["arms"]
            base_a = next(a for a in base_a if a["tag"] == "kl")
            delta = result["s1"]["tiny10"]["score"] - base_a["tiny10"]
            result["s1_readout"] = {"tiny10_minus_A": delta, "cost_ratios_A": {k: result["s1"]["cost"]["metrics"][k] / base_a["density"][k] for k in ("doc_active_mean", "query_active_mean", "postings_per_query")},
                                    "quality_threshold_met": delta >= 0.3, "next": "Report cost alongside gain; wait for user decision about epoch 5 or F"}
            stage2 = json.loads(STAGE2.read_text())
            t1_a = next(a for a in stage2["arms"] if a["tag"] == "t1-a")
            t1_b = next(a for a in stage2["arms"] if a["tag"] == "t1-b")
            original_a_heldout = json.loads((EXP / "results-regimes/quantized/mlm-p1-continue-ab-kl/heldout8.json").read_text())["mean_ndcg@10"]
            control_reproduced = t1_b["tiny10"]["score"] >= 64.1 and t1_b["heldout8"]["score"] >= 43.0
            stage2_helped = control_reproduced and t1_a["tiny10"]["score"] > base_a["tiny10"] and t1_a["heldout8"]["score"] > original_a_heldout
            if not control_reproduced and "T1 control below expected range; diagnose before post-S1 stage2" not in result["deviations"]:
                result["deviations"].append("T1 control below expected range; diagnose before post-S1 stage2")
            result["stage2_after_s1_needed"] = stage2_helped
            if stage2_helped and "s1-stage2" not in result:
                prepare_s1_stage2(Path(result["s1"]["model"]))
                training = train("s1-stage2", env)
                result["s1-stage2"] = measured_arm(Path(training["final"]), "s1-stage2", 410, env)
            result.update(status="completed", finished_at=now(), next="User decision required for epoch5/F; no further GPU jobs queued")
            save_report(result)
            status("completed", result=str(RESULT), next=result["next"])


def prepare_s1_stage2(start):
    import yaml
    manifest = json.loads(MANIFEST.read_text())
    if "s1-stage2" in manifest["specs"]:
        return
    config = yaml.safe_load((EXP / "configs/next/5070/mlm-stage2-20261111-t1-a.yaml").read_text())
    query_choice = ROOT / "logs/mlm-query-replan-20261112-q0-decision.json"
    if query_choice.exists() and json.loads(query_choice.read_text()).get("adopt_q0"):
        config["sentence_transformers"]["query_regularizer_weight"] = 0.0
    alias = CACHE / "start-s1-stage2"
    if not alias.exists():
        alias.symlink_to(start.resolve(), target_is_directory=True)
    config["architectures"] = [str(alias.relative_to(ROOT))]
    config["runs_dir"] = f"runs/arm-{PREFIX}-s1-stage2"
    path = EXP / "configs/next/5070" / f"{PREFIX}-s1-stage2.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    manifest["specs"]["s1-stage2"] = {"tag": "s1-stage2", "config": str(path), "config_sha256": digest(path),
            "data": str(ROOT / config["train_data"]), "start": str(start), "start_sha256": digest(start / "model.safetensors"),
            "run_name": Path(config["runs_dir"]).name, "epochs": 2, "batch_size": 2, "accumulation": 16, "quarter_measurements": False}
    save_json(MANIFEST, manifest)


def prepare_seed43(original_tag, tag):
    import yaml
    manifest = json.loads(MANIFEST.read_text())
    if tag in manifest["specs"]:
        return
    source = manifest["specs"][original_tag if original_tag != "p0" else "u"]
    spec = deepcopy(source)
    config = yaml.safe_load(Path(source["config"]).read_text())
    if original_tag == "p0":
        config["train_data"] = str(P0_DATA.relative_to(ROOT))
    config["sentence_transformers"]["seed"] = 43
    config["runs_dir"] = f"runs/arm-{PREFIX}-{tag}"
    path = EXP / "configs/next/5070" / f"{PREFIX}-{tag}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    spec.update(tag=tag, config=str(path), config_sha256=digest(path), data=str(ROOT / config["train_data"]), run_name=Path(config["runs_dir"]).name)
    manifest["specs"][tag] = spec
    save_json(MANIFEST, manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--prepare-data", action="store_true")
    p.add_argument("--hold-wsl", action="store_true")
    p.add_argument("--tag", choices=("mined", "u", "s1", "s1-stage2", "q0"))
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    os.chdir(ROOT)
    if a.hold_wsl:
        while True:
            try:
                if json.loads(STATE.read_text()).get("status") == "completed":
                    break
            except (OSError, ValueError):
                pass
            time.sleep(30)
    elif a.prepare:
        print(json.dumps(prepare_templates(), indent=2))
    elif a.prepare_data:
        bind_measurements()
        measurements.STATE = ROOT / f"logs/{PREFIX}-prepare-state.json"
        wait_disk("prepare-u")
        measurements.run_command([str(PYTHON), str(KITCHEN / "followup_rows_5070.py"), "prepare-u", "--root", str(ROOT), "--output", str(DATA)], "prepare-u-cpu", dict(os.environ, PYTHONUNBUFFERED="1"))
        save_json(measurements.STATE, {"status": "completed", "finished_at": now(), "manifest": str(DATA / "u-selection.json")})
    elif a.worker:
        raise SystemExit(worker(a.tag, a.resume))
    else:
        try:
            from queue_5070_replan import supervisor as replanned_supervisor
            replanned_supervisor()
        except Exception as exc:
            status("failed", error=str(exc))
            raise
