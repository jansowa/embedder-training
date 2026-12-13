"""CPU provenance audit for cost samples and reference model exports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now


def main():
    import torch
    from safetensors.torch import load_file
    manifest = json.loads((ROOT / "logs/mlm-stage2-20261111-manifest.json").read_text())
    paths = {"cached_hub": Path(manifest["specs"]["t1-b"]["start"]),
             "compatible": ROOT / "cache/mlm-stage2-20261111/base-compatible",
             "wrapped": ROOT / "models/base-splade-wrapped"}
    reports = {}
    source = load_file(str(paths["cached_hub"] / "model.safetensors"))
    for label, path in paths.items():
        if not path.exists():
            reports[label] = {"missing": str(path)}
            continue
        weights = load_file(str(path / "model.safetensors"))
        differences = {}
        for key in source.keys() & weights.keys():
            a, b = source[key], weights[key]
            if not torch.equal(a, b):
                differences[key] = {"source_dtype": str(a.dtype), "target_dtype": str(b.dtype),
                                    "max_abs_diff": float((a.float() - b.float()).abs().max())}
        reports[label] = {"path": str(path.resolve()), "weights_sha256": digest(path / "model.safetensors"),
                          "extra_keys": sorted(weights.keys() - source.keys()), "missing_keys": sorted(source.keys() - weights.keys()),
                          "tensor_differences": differences,
                          "bias": {k: {"mean": float(v.float().mean()), "min": float(v.min()), "max": float(v.max())} for k, v in weights.items() if k in {"lm_head.bias", "lm_head.decoder.bias"}},
                          "configs": {name: json.loads((path / name).read_text()) for name in ("modules.json", "sentence_bert_config.json") if (path / name).is_file()}}
        print(label, json.dumps(reports[label])[:7000], flush=True)
    # This reproduces the script's sampling WITHOUT importing torch/CUDA in the sampler.
    tasks = ["maupqa-gpt3-cc", "maupqa-mkqa", "maupqa-poleval2021-pairs", "maupqa-templates", "arguana-pl", "nfcorpus-pl", "scifact-pl", "gpt-exams"]
    rng = random.Random(42)
    sample, files = {"documents": [], "queries": []}, {}
    def append(path, n, kind):
        values = []
        with path.open() as handle:
            for line in handle:
                if line.strip():
                    r = json.loads(line)
                    values.append(next(str(r[k]) for k in ("contents", "text", "query") if r.get(k)))
        files[str(path.relative_to(ROOT))] = {"rows": len(values), "sha256": digest(path)}
        rng.shuffle(values)
        sample[kind].extend(values[:n])
    data = ROOT / "third_party/pirb/data"
    for task in tasks:
        append(data / task / "passages/passages.jsonl", 150, "documents")
        append(data / task / "queries/queries.jsonl", 150, "queries")
    append(data / "poleval-2022/allegro-faq/passages/passages.jsonl", 150, "documents")
    for split in ("test-A", "test-B"):
        append(data / f"poleval-2022/allegro-faq/{split}/queries.jsonl", 75, "queries")
    sample_hashes = {kind: {"n": len(values), "sha256_ordered_texts": hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()} for kind, values in sample.items()}
    output = {"created_at": now(), "models": reports, "sample": sample_hashes, "files": files,
              "sampling_script_sha256": digest(ROOT / "scripts/splade_index_cost.py"), "seed": 42, "max_length": 512, "quantization": 100}
    save_json(EXP / "results/data/mlm-cost-sample-audit-20261111.json", output)
    print("sample", json.dumps(sample_hashes), flush=True)


if __name__ == "__main__":
    if "--profile-wrapped" in sys.argv:
        import fcntl
        import os
        import queue_5070_stage2 as measurements
        os.chdir(ROOT)
        measurements.PREFIX = "mlm-cost-audit-20261111"
        measurements.STATE = ROOT / "logs/mlm-cost-audit-20261111-state.json"
        with (ROOT / "logs/gpu_5070.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            model = ROOT / "models/base-splade-wrapped"
            result = {"cost": measurements.cost(model, "historical-base", dict(os.environ)),
                      "density": measurements.density(model, "historical-base", dict(os.environ))}
            save_json(EXP / "results/data/mlm-historical-base-control-20261111.json", result)
            print(json.dumps(result, indent=2))
    else:
        main()
