"""Validate the transferred stage-2 recipe and freeze matched T1 configurations (CPU only)."""
from __future__ import annotations

from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, now, save_json
from queue_5070_teacher_pilots import EXPECTED_START

PREFIX = "mlm-stage2-20261111"
TRANSFER = ROOT / "datasets/transfer/stage2-20261111"
DATA_SHA = "ca34728d757be5d2c3865fe2838ed9bfbac770f0910919de5526addd13c14b4a"
MANIFEST = ROOT / f"logs/{PREFIX}-manifest.json"


def prepare() -> dict:
    import yaml
    sums = []
    for line in (TRANSFER / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        path = (TRANSFER / name.lstrip("*")).resolve()
        if not path.is_relative_to(TRANSFER.resolve()) or digest(path) != sha:
            raise ValueError(f"Transfer checksum mismatch: {name}")
        sums.append({"file": name, "sha256": sha})
    source = TRANSFER / "datasets/arms/n5-plus-kj-mined-tens400.jsonl"
    if digest(source) != DATA_SHA:
        raise ValueError("Unexpected transferred dataset")
    count = 0
    with source.open() as handle:
        for line in handle:
            row = json.loads(line)
            assert row["query"].strip() and row["pos"] and len(row["neg"]) == 10
            assert len(row["pos"]) == len(row["pos_scores"])
            assert len(row["neg"]) == len(row["neg_scores"])
            count += 1
    if count != 20292:
        raise ValueError(f"Unexpected row count: {count}")
    for path in (TRANSFER / "datasets/arms").iterdir():
        target = ROOT / "datasets/arms" / path.name
        if target.exists() and digest(target) != digest(path):
            raise ValueError(f"Refusing to overwrite {target}")
        if not target.exists():
            shutil.copy2(path, target)
    previous = json.loads((EXP / "results/data/mlm-p1-v2-continuation-ab.json").read_text())
    start = ROOT / next(r for r in previous["arms"] if r["tag"] == "kl")["final"]
    if digest(start / "model.safetensors") != EXPECTED_START:
        raise ValueError("A weights changed")
    # Use the existing verified local snapshot of the Hub model for offline repeatability.
    from huggingface_hub import snapshot_download
    base = Path(snapshot_download("sdadas/polish-splade", local_files_only=True))
    template = yaml.safe_load((TRANSFER / "configs-3060/distil_dense_kl_n5kj_mined_ens400_r2v12.yaml").read_text())
    # Supported by _install_splade_fused_head; preserve the transferred exact mode.
    template["sentence_transformers"].update(report_to=[], save_strategy="steps", save_steps=100,
                                           save_total_limit=2, keep_epoch_checkpoints=True)
    specs = {}
    for tag, model in (("t1-a", start), ("t1-b", base)):
        alias = ROOT / "cache" / PREFIX / f"start-{tag}"
        alias.parent.mkdir(parents=True, exist_ok=True)
        if alias.exists():
            if alias.resolve() != model.resolve():
                raise ValueError("Starting alias changed")
        else:
            alias.symlink_to(model.resolve(), target_is_directory=True)
        config = deepcopy(template)
        config["architectures"] = [str(alias.relative_to(ROOT))]
        config["runs_dir"] = f"runs/arm-{PREFIX}-{tag}"
        path = EXP / "configs/next/5070" / f"{PREFIX}-{tag}.yaml"
        rendered = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
        if path.exists() and yaml.safe_load(path.read_text()) != config:
            raise ValueError("Refusing to change a frozen T1 configuration")
        if not path.exists():
            path.write_text(rendered)
        specs[tag] = {"config": str(path), "config_sha256": digest(path), "start": str(model),
                      "start_sha256": digest(model / "model.safetensors"), "run_name": Path(config["runs_dir"]).name}
    comparison = []
    for spec in specs.values():
        config = yaml.safe_load(Path(spec["config"]).read_text())
        config.pop("architectures")
        config.pop("runs_dir")
        comparison.append(config)
    assert comparison[0] == comparison[1]
    manifest = {"created_at": now(), "rows": count, "data_sha256": DATA_SHA, "checksums": sums,
                "specs": specs, "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "code_status": subprocess.check_output(["git", "status", "--short", "--", "training/", "third_party/"], cwd=ROOT, text=True),
                "versions": {p: importlib.metadata.version(p) for p in ("sentence-transformers", "transformers", "torch")},
                "deviations": ["Preserved supported splade_fused_head: exact; no training/ changes", "Cached sdadas/polish-splade snapshot used as T1-B start"],
                "approval": "User pasted replacement plan 2026-11-11; T1-A then T1-B after active P1 finishes"}
    if MANIFEST.exists():
        old = json.loads(MANIFEST.read_text())
        if old["specs"] != specs or old["data_sha256"] != DATA_SHA:
            raise ValueError("Frozen T1 manifest changed")
        return old
    save_json(MANIFEST, manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
