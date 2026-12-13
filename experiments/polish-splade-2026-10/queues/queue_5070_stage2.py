"""Finish active teacher pilot, measure references, then run the matched T1 transfer test."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, attach_checkpoint_observer, digest, now, save_json
from prepare_5070_stage2 import PREFIX, MANIFEST, DATA_SHA
sys.path.insert(0, str(ROOT))

STATE = ROOT / f"logs/{PREFIX}-state.json"
RESULT = EXP / f"results/data/{PREFIX}.json"
DENSITY_TASKS = "maupqa-gpt3-cc,maupqa-mkqa,maupqa-poleval2021-pairs,maupqa-templates,poleval-2022-allegro-faq,arguana-pl,nfcorpus-pl,scifact-pl,gpt-exams"


def status(value: str, **extra):
    save_json(STATE, dict(status=value, time=now(), pid=os.getpid(), **extra))


def provenance(spec: dict) -> dict:
    return {"config_sha256": spec["config_sha256"], "start_sha256": spec["start_sha256"], "data_sha256": DATA_SHA}


def resume_checkpoint(run: Path, expected: dict) -> Path:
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
        if json.loads((path / "stage2-provenance.json").read_text()) != expected:
            raise ValueError("Checkpoint provenance changed")
        return path
    raise ValueError("No complete stage-2 checkpoint; refusing to restart from scratch")


def worker(tag: str, resume: Path | None):
    from transformers import TrainerCallback
    from sentence_transformers import SparseEncoderTrainer
    from training.backends import sentence_transformers_backend as backend
    from training.backends.splade_checkpoint_compat import (
        add_decoder_bias_alias, clear_single_device_map, restore_and_verify_mlm_weights, reload_sparse_model_on_cpu,
    )
    from queue_5070_p1_ab import worker as train_worker
    from queue_5070_p1_continue_ab import apply_arm_checkpoint_policy, archive_interrupted_telemetry
    spec = json.loads(MANIFEST.read_text())["specs"][tag]
    original = backend._build_splade_model
    def build(*args, **kwargs):
        model = original(*args, **kwargs)
        clear_single_device_map(model[0].auto_model)
        print(restore_and_verify_mlm_weights(model, Path(spec["start"])), flush=True)
        return model
    backend._build_splade_model = build
    if resume:
        SparseEncoderTrainer._load_from_checkpoint = lambda trainer, path: reload_sparse_model_on_cpu(trainer, Path(path))
    class Checkpoints(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if args.per_device_train_batch_size != 2 or args.gradient_accumulation_steps != 16 or args.num_train_epochs != 2:
                raise ValueError("T1 recipe changed")
            apply_arm_checkpoint_policy(args, state)
            if resume:
                restored = json.loads((resume / "trainer_state.json").read_text())
                if state.global_step != restored["global_step"] or state.max_steps != restored["max_steps"]:
                    raise ValueError("Resume state changed")
                archive_interrupted_telemetry(Path(args.output_dir), state.global_step)
            self.first_step = state.global_step + 1
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == self.first_step:
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            targets = [Path(args.output_dir) / f"checkpoint-{state.global_step}"]
            targets += list((Path(args.output_dir) / "epoch-checkpoints").glob(f"epoch-*-step-{state.global_step}"))
            from queue_5070_p1_service import intact_checkpoint
            for target in targets:
                add_decoder_bias_alias(target)
                intact_checkpoint(target, max_steps=state.max_steps)
                save_json(target / "stage2-provenance.json", provenance(spec))
            return control
    attach_checkpoint_observer(Checkpoints)
    return train_worker(Path(spec["config"]), tag, artifact_prefix=PREFIX, resume_from_checkpoint=resume)


def shifted_export(source: Path, target: Path, threshold: float) -> Path:
    """Shift both serialized bias aliases and preserve every other tensor exactly."""
    import torch
    from safetensors.torch import load_file, save_file
    signature = {"source": str(source.resolve()), "source_sha256": digest(source / "model.safetensors"), "threshold": threshold}
    if target.exists():
        recorded = json.loads((target / "bias-shift.json").read_text())
        if any(recorded[k] != v for k, v in signature.items()) or digest(target / "model.safetensors") != recorded["weights_sha256"]:
            raise ValueError("Existing bias export differs")
        return target
    temporary = target.with_name(target.name + ".creating")
    temporary.mkdir(parents=True)
    for path in source.iterdir():
        if path.name in {"model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin"}:
            continue
        (temporary / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
    tensors = load_file(str(source / "model.safetensors"))
    shifted = tensors["lm_head.bias"] - math.expm1(threshold)
    tensors["lm_head.bias"] = shifted
    tensors["lm_head.decoder.bias"] = shifted.clone()
    save_file(tensors, str(temporary / "model.safetensors"), metadata={"format": "pt"})
    check = load_file(str(temporary / "model.safetensors"))
    assert torch.equal(check["lm_head.bias"], check["lm_head.decoder.bias"])
    assert all(torch.equal(value, check[key]) for key, value in tensors.items())
    signature["weights_sha256"] = digest(temporary / "model.safetensors")
    save_json(temporary / "bias-shift.json", signature)
    temporary.rename(target)
    return target


def run_command(command: list[str], label: str, env: dict):
    log_path = ROOT / f"logs/{PREFIX}-{label}.log"
    with log_path.open("a") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        def terminate(sig, frame):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            raise SystemExit(128 + sig)
        signal.signal(signal.SIGTERM, terminate)
        signal.signal(signal.SIGINT, terminate)
        while process.poll() is None:
            free = min(shutil.disk_usage("/mnt/c").free, shutil.disk_usage(ROOT / "cache").free)
            status("running", action=label, worker_pid=process.pid, log=str(log_path), free_bytes=free)
            if free < 10_000_000_000:
                terminate(signal.SIGTERM, None)
            time.sleep(15)
        if process.returncode:
            raise RuntimeError(f"{label} failed; see {log_path}")


def density(model: Path, label: str, env: dict) -> dict:
    path = EXP / f"results/sparsity/{PREFIX}-{label}-density.json"
    if not path.exists():
        run_command([str(PYTHON), "scripts/compare_splade_sparsity.py", "--model", f"model={model}",
                     "--tasks", DENSITY_TASKS, "--max-docs-per-task", "300", "--max-seq-length", "512",
                     "--device", "cuda", "--batch-size", "4", "--output-json", str(path)], label + "-density", env)
    result = json.loads(path.read_text())["model"]
    if len(result) != 10 or result["ALL"]["docs"] != 2700:
        raise ValueError("Incomplete document density sample")
    return {"mean": result["ALL"]["mean"], "file": str(path)}


def cost(model: Path, label: str, env: dict) -> dict:
    path = EXP / f"results/sparsity/{PREFIX}-{label}-index-cost.json"
    if not path.exists():
        run_command([str(PYTHON), "scripts/splade_index_cost.py", "--model", f"model={model}",
                     "--device", "cuda", "--min-weight", "0.05", "--output-json", str(path)], label + "-cost", env)
    value = json.loads(path.read_text())
    if value["n_docs"] != 1350 or value["n_queries"] != 1350:
        raise ValueError("Wrong cost sample")
    return {"metrics": value["models"]["model"], "file": str(path)}


def evaluate(model: Path, label: str, taskset: str, env: dict) -> dict:
    path = EXP / f"results-regimes/quantized/{PREFIX}-{label}/{taskset}.json"
    if not path.exists():
        run_command(["bash", "scripts/pirb_regime_eval.sh", "quantized", f"{PREFIX}-{label}", str(model), taskset, "16", "512"], label + "-" + taskset, env)
    result = json.loads(path.read_text())
    expected = 10 if taskset == "tiny10" else 8
    if result.get("n_tasks") != expected or len(result.get("tasks", {})) != expected or not isinstance(result.get("mean_ndcg@10"), (int, float)) or not math.isfinite(result["mean_ndcg@10"]):
        raise ValueError(f"Incomplete {taskset} evaluation")
    return {"score": result["mean_ndcg@10"], "file": str(path)}


def validated_reference_density(native_density, historical, reference_cost):
    if abs(native_density - 436.3277777777778) <= 4.4:
        return True
    if historical is None or abs(historical["density"]["mean"] - 436.3277777777778) > 0.2:
        return False
    # The historical export has zero MLM bias. It must reproduce ALL cost
    # controls, not just happen to have a similar document density.
    metrics = historical["cost"]["metrics"]
    return all(math.isfinite(metrics[k]) and abs(metrics[k] / reference_cost[k] - 1) <= 0.0001
               for k in ("doc_active_mean", "query_active_mean", "postings_per_query"))


def report(result: dict):
    lines = ["# T1: matched stage 2 on A and polish-splade", "", f"Updated {now()}. State: {result['status']}.", "",
             "| arm | density (2700 docs) | tiny10 | heldout8 | cost doc dims | query dims | postings/query |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in result.get("arms", []):
        metrics = arm["cost"]["metrics"]
        lines.append(f"| {arm['tag']} T={arm['selected_threshold']} | {arm['selected_density']['mean']:.2f} | {arm['tiny10']['score']:.4f} | {arm['heldout8']['score']:.4f} | {metrics['doc_active_mean']:.2f} | {metrics['query_active_mean']:.2f} | {metrics['postings_per_query']:.2f} |")
        lines.extend(["", f"{arm['tag']} sources: " + ", ".join(arm[k]["file"] for k in ("selected_density", "tiny10", "heldout8", "cost")), ""])
    lines += ["", f"Provenance, software versions and configuration hashes: `{MANIFEST.relative_to(ROOT)}`.",
              f"Full results, all bias densities and reference profiles: `{RESULT.relative_to(ROOT)}`.",
              "No commits, push or artifact cleanup. Full weight/buffer verification; one GPU lock; disk gates 18/10 GB."]
    if "decision" in result:
        lines += ["", json.dumps(result["decision"], ensure_ascii=False)]
    (EXP / "results/summary_5070_stage2_20261111.md").write_text("\n".join(lines) + "\n")


def supervisor():
    import fcntl
    manifest = json.loads(MANIFEST.read_text())
    env = dict(os.environ, P1_AB_APPROVED="yes", WANDB_MODE="disabled", ORPHAN_GUARD_EXEMPT="1", PYTHONPATH=str(ROOT),
               PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", REGIMES_ROOT=str(EXP / "results-regimes"), RESULTS_ROOT=str(EXP / "results"))
    result = json.loads(RESULT.read_text()) if RESULT.exists() else {"status": "waiting_active_p1", "arms": [], "started_at": now()}
    if result["status"] == "completed":
        status("completed", result=str(RESULT))
        return
    with (ROOT / f"logs/{PREFIX}.lock").open("a") as own, (ROOT / "logs/gpu_5070.lock").open("a") as lock:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A service restart may make the GPU lock momentarily available before P1
        # has resumed. Wait for its recorded full result before competing for GPU.
        previous_path = EXP / "results/data/mlm-teacher-pilots-20261111.json"
        while not any(arm["tag"] == "p1-soup-v12" for arm in json.loads(previous_path.read_text())["arms"]):
            status("waiting_active_p1")
            time.sleep(15)
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                status("waiting_active_p1")
                time.sleep(15)
        # A failed P1 must never be silently replaced by T1.
        previous = json.loads((EXP / "results/data/mlm-teacher-pilots-20261111.json").read_text())
        if not any(arm["tag"] == "p1-soup-v12" for arm in previous["arms"]):
            raise ValueError("Active P1 has not completed training and evaluation")
        while subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
            status("waiting_gpu_idle")
            time.sleep(15)
        base = Path(manifest["specs"]["t1-b"]["start"])
        from training.backends.splade_checkpoint_compat import compatible_export
        base = compatible_export(base, ROOT / "cache" / PREFIX / "base-compatible")
        result["references"] = {"base_cost": cost(base, "base", env), "soup_cost": cost(ROOT / "models/soup-v12", "soup-v12", env),
                                "base_density": density(base, "base", env)}
        ref3060 = json.loads((ROOT / "datasets/transfer/stage2-20261111/results-3060/index_cost_v52p.json").read_text())["models"]["base"]
        result["references"]["base_cost_ratios_3060"] = {key: value / ref3060[key] for key, value in result["references"]["base_cost"]["metrics"].items() if key in ref3060 and key in {"doc_active_mean", "query_active_mean", "postings_per_query"}}
        result["status"] = f"{result['arms'][-1]['tag']}_completed" if result["arms"] else "references_completed"
        save_json(RESULT, result)
        report(result)
        historical = None
        historical_path = EXP / "results/data/mlm-historical-base-control-20261111.json"
        if historical_path.exists():
            audit_path = EXP / "results/data/mlm-cost-sample-audit-20261111.json"
            audit = json.loads(audit_path.read_text())
            if digest(ROOT / "models/base-splade-wrapped/model.safetensors") != audit["models"]["wrapped"]["weights_sha256"]:
                raise ValueError("Historical reference weights changed after the audit")
            historical = json.loads(historical_path.read_text())
            result["references"]["historical_zero_bias_control"] = historical
            result["references"]["bias_provenance_audit"] = str(audit_path)
            result["references"]["interpretation"] = "Historical base=436 and 3060 cost control refer to zero-bias wrapped export; original Hub weights retain nonzero MLM bias. T1-B retains its frozen original Hub weights; no historical weights are changed."
            save_json(RESULT, result)
            report(result)
        if not validated_reference_density(result["references"]["base_density"]["mean"], historical, ref3060):
            raise ValueError("Density reference differs from the requested base=436 sample; review before T1")
        for tag, spec in manifest["specs"].items():
            if any(arm["tag"] == tag for arm in result["arms"]):
                continue
            while min(shutil.disk_usage("/mnt/c").free, shutil.disk_usage(ROOT / "cache").free) < 18_000_000_000:
                status("waiting_disk", next_arm=tag, required_free_bytes=18_000_000_000)
                time.sleep(30)
            if digest(Path(spec["config"])) != spec["config_sha256"] or digest(Path(spec["start"]) / "model.safetensors") != spec["start_sha256"] or digest(ROOT / "datasets/arms/n5-plus-kj-mined-tens400.jsonl") != DATA_SHA:
                raise ValueError("Frozen T1 inputs changed")
            target = ROOT / "cache" / PREFIX / tag
            target.mkdir(parents=True, exist_ok=True)
            link = ROOT / "runs" / spec["run_name"]
            if link.exists() or link.is_symlink():
                if link.resolve() != target.resolve():
                    raise ValueError("Unexpected run path")
            else:
                link.symlink_to(target.resolve(), target_is_directory=True)
            worker_result = ROOT / f"logs/{PREFIX}-{tag}-result.json"
            if not worker_result.exists():
                runs = list(target.glob("**/resolved_config.yaml"))
                if len(runs) > 1:
                    raise ValueError("Ambiguous T1 output")
                resume = resume_checkpoint(runs[0].parent, provenance(spec)) if runs else None
                command = [str(PYTHON), str(Path(__file__).resolve()), "--worker", "--tag", tag]
                if resume:
                    command += ["--resume", str(resume)]
                run_command(command, tag + "-train", env)
            trained = json.loads(worker_result.read_text())
            final = ROOT / trained["final"]
            if trained["config_sha256"] != spec["config_sha256"] or digest(final / "model.safetensors") != trained["final_weights_sha256"] or trained["epoch"] < 1.99:
                raise ValueError("Invalid T1 final export")
            variants = []
            selected = None
            for threshold in (0.0, 0.05, 0.10, 0.15, 0.20):
                model = final if threshold == 0 else shifted_export(final, target / f"bias-{threshold:.2f}", threshold)
                measured = density(model, f"{tag}-bias{threshold:.2f}", env)
                variants.append({"threshold": threshold, "model": str(model), "density": measured})
                if selected is None and measured["mean"] <= 410:
                    selected = variants[-1]
            if selected is None:
                save_json(ROOT / f"logs/{PREFIX}-{tag}-density-unmatched.json", {"variants": variants})
                raise ValueError("No requested bias variant meets <=410 dims; no automatic extra tuning")
            label = f"{tag}-bias{selected['threshold']:.2f}"
            model = Path(selected["model"])
            arm = {"tag": tag, "training": trained, "variants": variants, "selected_threshold": selected["threshold"],
                   "selected_density": selected["density"], "cost": cost(model, label, env),
                   "tiny10": evaluate(model, label, "tiny10", env), "heldout8": evaluate(model, label, "heldout8", env)}
            result["arms"].append(arm)
            result["status"] = f"{tag}_completed"
            save_json(RESULT, result)
            report(result)
        a, b = result["arms"]
        differences = {key: a[key]["score"] - b[key]["score"] for key in ("tiny10", "heldout8")}
        result["decision"] = {"a_minus_b": differences,
                              "branch": "equivalent_stage1" if min(differences.values()) >= -0.5 else "stage1_repair_needed" if max(differences.values()) <= -1.5 else "partial_gain",
                              "control_in_expected_range": 64.1 <= b["tiny10"]["score"] <= 64.6 and 43.0 <= b["heldout8"]["score"] <= 43.5,
                              "next": "Steps 3/3b: prepare new negatives and fresh rejected-row pilot; inspect control reproducibility first"}
        result.update(status="completed", finished_at=now())
        save_json(RESULT, result)
        report(result)
        status("completed", result=str(RESULT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--tag", choices=("t1-a", "t1-b"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker:
        raise SystemExit(worker(args.tag, args.resume))
    try:
        supervisor()
    except Exception as exc:
        status("failed", error=str(exc))
        raise
