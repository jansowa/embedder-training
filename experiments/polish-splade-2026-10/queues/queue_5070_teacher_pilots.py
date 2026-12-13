"""Prepare and supervise matched 80k teacher pilots from the completed KL arm A."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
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
from queue_5070_p1_train import ROOT, EXP, PYTHON, attach_checkpoint_observer, digest, measure_model, now, save_json
sys.path.insert(0, str(ROOT))

PREFIX = "mlm-teacher-pilots-20261111"
DATA = ROOT / "datasets/arms/mlm-next-days-20261110"
MANIFEST = DATA / "teacher-pilots.json"
STATE = ROOT / f"logs/{PREFIX}-state.json"
RESULT = EXP / "results/data/mlm-teacher-pilots-20261111.json"
TAGS = ("p0-ensemble", "p1-soup-v12", "p2-source-ms")
EXPECTED_IDS = "39c32f6878a36dba33329fd904413a9d268c8027ee1a5e78724b73738b8c2655"
EXPECTED_START = "e2a42bcc613e3c34f621980afaa897d42504eb255e9791d7903ae2230702372b"
STEPS = 2500
HOLD = ROOT / f"logs/{PREFIX}-hold-before-p2.json"


def status(value: str, **extra) -> None:
    save_json(STATE, dict(status=value, updated_at=now(), pid=os.getpid(), **extra))


def validate_row(row: dict) -> None:
    if not row.get("query", "").strip() or len(row["pos"]) != 1 or len(row["neg"]) != 10:
        raise ValueError("Each pilot row needs a query, one positive and ten unchanged negatives")
    for passages, scores in ((row["pos"], row["pos_scores"]), (row["neg"], row["neg_scores"])):
        if len(passages) != len(scores) or any(not math.isfinite(float(s)) for s in scores):
            raise ValueError("Incomplete or non-finite teacher scores")
    judgment = row.get("p1_qwen") or {}
    relevance = judgment.get("relevance")
    if judgment and ((relevance is not None and relevance < 2)
            or judgment.get("passage_polish") in {"broken", "nonsense"}
            or judgment.get("query_polish") in {"broken", "nonsense", "untranslated_parts"}):
        raise ValueError("Pilot row does not pass the strict Qwen rule")
    gate = row.get("pos_scores_stronger_reranker", row.get("pos_scores_source"))
    if gate is not None and (len(gate) != 1 or not float(gate[0]) > 23.5):
        raise ValueError("Pilot row does not pass the original reranker gate")


def variant(row: dict, tag: str) -> dict:
    result = deepcopy(row)
    if tag == "p2-source-ms" and row["p1_source"] == "msmarco":
        result["pos_scores"] = list(row["pos_scores_source"])
        result["neg_scores"] = list(row["neg_scores_source"])
        result["teacher_model"] = "source-reranker-ms"
    validate_row(result)
    return result


def text_fingerprint(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps([row["query_id"], row["query"], row["pos"], row["neg"]],
                            ensure_ascii=False, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def prepare() -> dict:
    import yaml
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    ids_path = DATA / "pilot80k.ids"
    if digest(ids_path) != EXPECTED_IDS:
        raise ValueError("Frozen pilot IDs changed")
    ids = ids_path.read_text().splitlines()
    if len(ids) != 80000 or len(set(ids)) != 80000:
        raise ValueError("Expected 80,000 distinct pilot IDs")
    previous = json.loads((EXP / "results/data/mlm-p1-v2-continuation-ab.json").read_text())
    selected = next(r for r in previous["arms"] if r["tag"] == "kl")
    checkpoint = ROOT / selected["final"]
    if previous["status"] != "completed" or digest(checkpoint / "model.safetensors") != EXPECTED_START:
        raise ValueError("The frozen A starting weights are unavailable or changed")
    start = {"checkpoint": str(checkpoint), "weights_sha256": EXPECTED_START,
             "selection": "completed KL arm A; all pilots share this start",
             "regularizers": previous["start_provenance"]["regularizers"]}
    start_path = DATA / "teacher-pilots-start.json"
    save_json(start_path, start)
    template = yaml.safe_load((ROOT / "logs/mlm-p1-continue-ab-kl-bound.yaml").read_text())
    template["architectures"] = [str(short_start_alias(checkpoint))]
    # The fixed IDs have already passed the original score and Qwen gates.
    # Filtering again on a replacement teacher score would confound the pilots.
    template["dataset_filter"] = None
    template.pop("dataset_filter_cache_dir", None)
    template["sentence_transformers"].update(save_steps=100, save_total_limit=2)
    needed = set(ids)
    specs = {}
    common_text = None
    for source_tag, filename, targets in (
        ("ensemble", "mlm-p1-kl-v2-tens400.jsonl", (TAGS[0], TAGS[2])),
        ("soup-v12", "mlm-p1-kl-v2-tv12.jsonl", (TAGS[1],)),
    ):
        source = ROOT / "datasets/arms" / filename
        source_stat = source.stat()
        rows = {}
        with source.open() as handle:
            for line in handle:
                row = json.loads(line)
                key = row["query_id"]
                if key in needed:
                    if key in rows:
                        raise ValueError(f"Duplicate source ID: {key}")
                    rows[key] = row
        if set(rows) != needed:
            raise ValueError(f"Missing pilot IDs in {source}")
        ordered = [rows[key] for key in ids]
        fingerprint = text_fingerprint(ordered)
        if common_text is not None and fingerprint != common_text:
            raise ValueError("Teacher files disagree about query, positive, negative texts or order")
        common_text = fingerprint
        for tag in targets:
            path = DATA / f"{tag}-80k.jsonl"
            # Refuse to overwrite artifacts from an incomplete earlier preparation.
            counts = Counter()
            with path.open("x", encoding="utf-8") as out:
                for row in ordered:
                    rendered = variant(row, tag)
                    counts[row["p1_source"]] += 1
                    out.write(json.dumps(rendered, ensure_ascii=False, separators=(",", ":")) + "\n")
            if counts != {"msmarco": 64000, "squadv2": 16000}:
                raise ValueError("Pilot source mixture changed")
            config = deepcopy(template)
            config["train_data"] = str(path.relative_to(ROOT))
            config["runs_dir"] = f"runs/arm-{PREFIX}-{tag}"
            config_path = EXP / "configs/next/5070" / f"{PREFIX}-{tag}.yaml"
            with config_path.open("x", encoding="utf-8") as handle:
                yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
            specs[tag] = {"data": str(path), "data_sha256": digest(path), "rows": 80000,
                          "sources": dict(counts), "text_sha256": fingerprint,
                          "source": str(source), "source_bytes": source_stat.st_size,
                          "source_mtime_ns": source_stat.st_mtime_ns,
                          "config": str(config_path), "config_sha256": digest(config_path),
                          "run_name": Path(config["runs_dir"]).name}
        del rows, ordered
    manifest = {"created_at": now(), "ids_sha256": EXPECTED_IDS, "start": start,
                "start_path": str(start_path), "specs": specs,
                "checkpoint_policy": {"save_steps": 100, "save_total_limit": 2, "keep_epoch_checkpoints": True},
                "approval": "User resumed training work on 2026-11-11 after freeing disk space",
                "scope": "P0/P1/P2 teacher pilots only; review before full-data scaling; no artifact cleanup"}
    save_json(MANIFEST, manifest)
    return manifest


def find_checkpoint(run: Path, provenance: dict) -> tuple[Path, dict]:
    import struct
    import zipfile
    from queue_5070_p1_service import intact_checkpoint
    paths = list(run.glob("checkpoint-*")) + list((run / "epoch-checkpoints").glob("epoch-*-step-*"))
    for path in sorted(paths, key=lambda p: int(p.name.split("-")[-1]), reverse=True):
        try:
            state = intact_checkpoint(path, max_steps=STEPS)
        except (OSError, ValueError, KeyError, struct.error, zipfile.BadZipFile):
            continue
        if json.loads((path / "teacher-pilot-provenance.json").read_text()) != provenance:
            raise ValueError("Resume checkpoint has different data, config or starting weights")
        return path, state
    raise ValueError(f"No intact optimizer checkpoint available in {run}")


def worker(tag: str, resume: Path | None) -> int:
    from transformers import TrainerCallback
    from queue_5070_p1_ab import worker as train_worker
    from queue_5070_p1_continue_ab import apply_arm_checkpoint_policy, archive_interrupted_telemetry
    from queue_5070_p1_service import intact_checkpoint
    from training.backends import sentence_transformers_backend as backend
    from training.backends.splade_checkpoint_compat import (
        add_decoder_bias_alias, clear_single_device_map, restore_and_verify_mlm_weights, reload_sparse_model_on_cpu,
    )
    manifest = json.loads(MANIFEST.read_text())
    spec = manifest["specs"][tag]
    provenance = {"start": manifest["start"], "config_sha256": spec["config_sha256"], "data_sha256": spec["data_sha256"]}
    start = Path(manifest["start"]["checkpoint"])
    if digest(start / "model.safetensors") != EXPECTED_START:
        raise ValueError("Starting weights changed")
    original = backend._build_splade_model
    def verified_builder(*args, **kwargs):
        model = original(*args, **kwargs)
        clear_single_device_map(model[0].auto_model)
        verification = restore_and_verify_mlm_weights(model, start)
        print(f"[TEACHER PILOT] Starting weights verified: {verification}", flush=True)
        return model
    backend._build_splade_model = verified_builder
    restored = intact_checkpoint(resume, max_steps=STEPS) if resume else None
    if resume:
        from sentence_transformers import SparseEncoderTrainer
        def reload(trainer, checkpoint_path):
            print(reload_sparse_model_on_cpu(trainer, Path(checkpoint_path)), flush=True)
        SparseEncoderTrainer._load_from_checkpoint = reload
    class Checkpoints(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if state.max_steps != STEPS or state.global_step != (restored["global_step"] if restored else 0):
                raise ValueError("Unexpected number of training steps or failed state restoration")
            apply_arm_checkpoint_policy(args, state)
            if resume:
                archive_interrupted_telemetry(Path(args.output_dir), state.global_step)
            print(f"[TEACHER PILOT] {tag}: step {state.global_step}/{STEPS}; batch 8x4, no GradCache; checkpoint every 100", flush=True)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == (restored["global_step"] if restored else 0) + 1:
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            output = Path(args.output_dir)
            targets = [output / f"checkpoint-{state.global_step}"]
            targets += list((output / "epoch-checkpoints").glob(f"epoch-*-step-{state.global_step}"))
            for target in targets:
                add_decoder_bias_alias(target)
                for name in ("model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
                    if not (target / name).is_file() or not (target / name).stat().st_size:
                        raise ValueError(f"Incomplete checkpoint: {target}/{name}")
                save_json(target / "teacher-pilot-provenance.json", provenance)
            save_json(ROOT / f"logs/{PREFIX}-{tag}-checkpoints.json", {"step": state.global_step, "time": now(),
                      "checkpoints": [str(p) for p in output.glob("checkpoint-*")]})
            return control
    attach_checkpoint_observer(Checkpoints)
    return train_worker(Path(spec["config"]), tag, artifact_prefix=PREFIX, resume_from_checkpoint=resume)


def ensure_disk_cache(cache_link: Path, disk_target: Path) -> None:
    # The repository's entire cache/ may already be a symlink into WSL.
    if cache_link.resolve() == disk_target.resolve():
        disk_target.mkdir(parents=True, exist_ok=True)
    elif cache_link.exists():
        raise ValueError("Pilot cache must reside on the Ubuntu filesystem")
    elif cache_link.is_symlink():
        raise ValueError("Unexpected pilot cache symlink")
    else:
        disk_target.mkdir(parents=True, exist_ok=True)
        cache_link.symlink_to(disk_target, target_is_directory=True)


def short_start_alias(checkpoint: Path) -> Path:
    cache = ROOT / "cache" / PREFIX
    ensure_disk_cache(cache, Path("/home/jsowa/work/embedder-training-5070/cache") / PREFIX)
    alias = cache / "start-A"
    if alias.exists() or alias.is_symlink():
        if alias.resolve() != checkpoint.resolve():
            raise ValueError("Short starting-model alias points to different weights")
    else:
        alias.symlink_to(checkpoint.resolve(), target_is_directory=True)
    return alias


def run_worker(spec: dict, tag: str, manifest: dict, env: dict) -> dict:
    from training.backends.splade_checkpoint_compat import add_decoder_bias_alias
    disk_target = Path("/home/jsowa/work/embedder-training-5070/cache") / PREFIX
    ensure_disk_cache(ROOT / "cache" / PREFIX, disk_target)
    target = ROOT / "cache" / PREFIX / tag
    target.mkdir(parents=True, exist_ok=True)
    link = ROOT / "runs" / spec["run_name"]
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise ValueError("Unexpected pilot run symlink")
    elif link.exists():
        raise ValueError("Pilot output path already exists without expected symlink")
    else:
        link.symlink_to(target.resolve(), target_is_directory=True)
    provenance = {"start": manifest["start"], "config_sha256": spec["config_sha256"], "data_sha256": spec["data_sha256"]}
    result_path = ROOT / f"logs/{PREFIX}-{tag}-result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if (result["steps"] != STEPS or result["config_sha256"] != spec["config_sha256"]
                or digest(Path(result["final"]) / "model.safetensors") != result["final_weights_sha256"]):
            raise ValueError("Completed pilot artifact changed")
        return result
    runs = list(link.glob("**/resolved_config.yaml"))
    if len(runs) > 1:
        raise ValueError("Ambiguous pilot output")
    resume = None
    if runs:
        resume, state = find_checkpoint(runs[0].parent, provenance)
        if state["global_step"] == STEPS:
            final = runs[0].parent / "final"
            if not (final / "model.safetensors").is_file():
                raise ValueError("Training completed but final export is missing; explicit recovery needed")
            add_decoder_bias_alias(final)
            result = dict(tag=tag, steps=STEPS, epoch=1.0, config_sha256=spec["config_sha256"],
                          final=str(final), final_weights_sha256=digest(final / "model.safetensors"),
                          recovered_completed_export=True, finished_at=now())
            save_json(result_path, result)
            return result
    command = [str(PYTHON), str(Path(__file__).resolve()), "--worker", "--tag", tag]
    if resume:
        command += ["--resume-checkpoint", str(resume)]
    log_path = ROOT / f"logs/{PREFIX}-{tag}-{time.time_ns()}.log"
    with log_path.open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        def stop(sig, frame):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            raise SystemExit(128 + sig)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        while process.poll() is None:
            free = min(shutil.disk_usage("/mnt/c").free, shutil.disk_usage(target).free)
            status("training", arm=tag, worker_pid=process.pid, log=str(log_path), free_bytes=free)
            if free < 10_000_000_000:
                stop(signal.SIGTERM, None)
            if time.time() - log_path.stat().st_mtime > 900:
                stop(signal.SIGTERM, None)
            time.sleep(15)
        if process.returncode:
            raise RuntimeError(f"Pilot {tag} failed: {log_path}")
    return json.loads(result_path.read_text())


def supervisor() -> None:
    import fcntl
    if os.environ.get("TEACHER_PILOTS_APPROVED") != "yes":
        raise RuntimeError("Teacher-pilot training approval required")
    manifest = json.loads(MANIFEST.read_text())
    result = json.loads(RESULT.read_text()) if RESULT.exists() else {"status": "running", "started_at": now(), "arms": []}
    if result.get("status") == "completed":
        status("completed", result=str(RESULT))
        return
    env = dict(os.environ, P1_AB_APPROVED="yes", WANDB_MODE="disabled", ORPHAN_GUARD_EXEMPT="1",
               PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TORCHINDUCTOR_COMPILE_THREADS="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               REGIMES_ROOT=str(EXP / "results-regimes"), RESULTS_ROOT=str(EXP / "results"))
    with (ROOT / "logs/gpu_5070.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                status("waiting_gpu_lock")
                time.sleep(15)
        for tag in TAGS:
            if any(r["tag"] == tag for r in result["arms"]):
                continue
            if tag == "p2-source-ms" and HOLD.exists():
                status("held_before_p2", reason=json.loads(HOLD.read_text()), result=str(RESULT))
                return
            spec = manifest["specs"][tag]
            if digest(Path(spec["config"])) != spec["config_sha256"] or digest(Path(spec["data"])) != spec["data_sha256"]:
                raise ValueError("Frozen pilot configuration or data changed")
            # Budget includes complete rolling/epoch checkpoints and temporary benchmark encodings.
            while min(shutil.disk_usage("/mnt/c").free, shutil.disk_usage(ROOT / "cache").free) < 18_000_000_000:
                status("waiting_disk", next_arm=tag, required_free_bytes=18_000_000_000)
                time.sleep(30)
            while subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
                status("waiting_gpu_idle", next_arm=tag)
                time.sleep(15)
            arm = run_worker(spec, tag, manifest, env)
            status("evaluating", arm=tag)
            arm.update(measure_model(Path(arm["final"]), f"{PREFIX}-{tag}", env, reuse_tiny=True, append_log=True))
            arm["data_sha256"] = spec["data_sha256"]
            result["arms"].append(arm)
            result["updated_at"] = now()
            save_json(RESULT, result)
        result.update(status="completed", finished_at=now(),
                      next_step="Review teacher pilots; P3 new-domain scoring and full-data scaling are separate steps")
        save_json(RESULT, result)
        status("completed", result=str(RESULT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--hold-wsl", action="store_true")
    parser.add_argument("--tag", choices=TAGS)
    parser.add_argument("--resume-checkpoint", type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.hold_wsl:
        failed_since = None
        while True:
            if STATE.exists():
                current = json.loads(STATE.read_text()).get("status")
                if current == "completed":
                    return
                if current == "failed":
                    failed_since = failed_since or time.monotonic()
                    if time.monotonic() - failed_since > 300:
                        return
                else:
                    failed_since = None
            if (ROOT / f"logs/{PREFIX}.stop").exists():
                return
            time.sleep(30)
    elif args.prepare:
        print(json.dumps(prepare(), indent=2), flush=True)
    elif args.worker:
        raise SystemExit(worker(args.tag, args.resume_checkpoint))
    else:
        try:
            supervisor()
        except Exception as exc:
            status("failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
