"""CPU-only task comparison, contamination bounds and transferred kitchen inventory."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now
from prepare_5070_stage2 import MANIFEST, TRANSFER


def main():
    manifest = json.loads(MANIFEST.read_text())
    references = {"epoch3": ROOT / "cache/mlm-p1-loadable-exports/epoch-3",
                  "A": Path(manifest["specs"]["t1-a"]["start"]),
                  "polish-splade": ROOT / "models/base-splade-wrapped", "soup-v12": ROOT / "models/soup-v12"}
    scores = {key: {} for key in references}
    for path in sorted((EXP / "results-regimes/quantized").glob("*/*.json")):
        if path.name not in {"tiny10.json", "heldout8.json"}:
            continue
        data = json.loads(path.read_text())
        expected = 10 if path.stem == "tiny10" else 8
        if data.get("n_tasks") != expected or len(data.get("tasks", {})) != expected:
            continue
        for name, model in references.items():
            if Path(data.get("model", "missing")).resolve() == model.resolve() or (name == "polish-splade" and data.get("label") == "base-splade-wrapped"):
                scores[name][path.stem] = {"file": str(path.relative_to(ROOT)), "tasks": data["tasks"], "mean": data["mean_ndcg@10"]}
    audit_path = EXP / "results/data/mlm-next-days-audit-20261110.json"
    audit = json.loads(audit_path.read_text())
    def query_key(text):
        return hashlib.sha256(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode()).digest()
    benchmark = {}
    for task in audit["benchmark_query_files"]:
        with (ROOT / "third_party/pirb/data" / task).open() as handle:
            benchmark[task] = [query_key(json.loads(line)["contents"]) for line in handle if line.strip()]
    wanted = {key for values in benchmark.values() for key in values}
    matches = set()
    with (ROOT / "datasets/arms/mlm-p1-mnrl-v2.jsonl").open() as handle:
        for line in handle:
            key = query_key(json.loads(line)["query"])
            if key in wanted:
                matches.add(key)
    bounds = []
    for task, count in audit["strict_benchmark_query_overlap_by_task"].items():
        group = "tiny10" if task.startswith(("gpt-exams/", "maupqa-gpt3-cc/", "maupqa-poleval2021-pairs/")) else "heldout8"
        n = len(benchmark[task])
        evaluation_matches = sum(key in matches for key in benchmark[task])
        bounds.append({"task": task, "overlap_rows": count, "overlapping_evaluation_queries": evaluation_matches,
                       "query_file_rows": n, "taskset": group,
                       "bound_points": 100 * evaluation_matches / n / (10 if group == "tiny10" else 8)})
    kitchen = []
    root = Path("/mnt/c/work/data-kitchen/retrieval-data-kitchen-master")
    for path in (TRANSFER / "kitchen").rglob("*.py"):
        relative = path.relative_to(TRANSFER / "kitchen")
        existing = root / relative
        kitchen.append({"transfer": str(path), "relative": str(relative), "sha256": digest(path),
                        "existing": str(existing), "existing_sha256": digest(existing) if existing.exists() else None,
                        "same": digest(existing) == digest(path) if existing.exists() else None})
    groups = {}
    pilot = ROOT / "datasets/arms/mlm-next-days-20261110/p0-ensemble-80k.jsonl"
    with pilot.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = json.dumps({k: row.get(k) for k in ("p1_source", "dataset", "translation")}, sort_keys=True)
            groups[key] = groups.get(key, 0) + 1
    result = {"created_at": now(), "scores": scores, "overlap_audit_file": str(audit_path.relative_to(ROOT)),
              "overlap_bounds": bounds, "kitchen": kitchen, "pilot_group_fields": groups}
    output = EXP / "results/data/mlm-stage2-reference-cpu-20261111.json"
    save_json(output, result)
    lines = ["# Step 1: reference audit (CPU part)", "", f"Updated {now()}.", "",
             f"Machine-readable sources and inventory: `{output.relative_to(ROOT)}`.", ""]
    for taskset in ("tiny10", "heldout8"):
        tasks = sorted({t for v in scores.values() for t in v.get(taskset, {}).get("tasks", {})})
        lines += [f"## {taskset}", "", "| task | epoch3 | A | polish-splade | soup-v12 | A minus base |", "|---|---:|---:|---:|---:|---:|"]
        for task in tasks + ["MEAN"]:
            values = [v.get(taskset, {}).get("mean") if task == "MEAN" else v.get(taskset, {}).get("tasks", {}).get(task) for v in scores.values()]
            delta = values[1] - values[2] if values[1] is not None and values[2] is not None else None
            lines.append("| " + task + " | " + " | ".join("—" if v is None else f"{v:.4f}" for v in values + [delta]) + " |")
        for name, value in scores.items():
            lines += ["", f"{name}: `{value[taskset]['file']}`" if taskset in value else f"{name}: no matching complete local quantized JSON; not substituted with a different regime."]
    lines += ["", "## Exact textual overlap", "", "| task/query file | matching evaluation queries | queries in file | taskset | upper bound (points)* |", "|---|---:|---:|---|---:|"]
    for b in bounds:
        lines.append(f"| {b['task']} | {b['overlapping_evaluation_queries']} | {b['query_file_rows']} | {b['taskset']} | {b['bound_points']:.6f} |")
    lines += ["", "*Absolute upper bound on the macro-average change after exclusion: 100 × overlapping evaluation queries / evaluated queries / task count. Counts were recomputed with NFKC/casefold/whitespace normalization against strict P1. Evaluator third_party/pirb/data.py:RetrievalTask.queries yields all query-file rows; run_benchmark.py increments its denominator for every query. The regime runner passes no query_limit. No per-query nDCG is retained in the selected aggregate JSONs, so scores excluding overlaps cannot be reconstructed from them.",
              "Total upper bounds: " + json.dumps({group: sum(b["bound_points"] for b in bounds if b["taskset"] == group) for group in ("tiny10", "heldout8")}) + " points.",
              "", "## Reproducibility", "", f"HEAD `{manifest['code_commit']}`; training/ and third_party/ status: `{manifest['code_status'].strip() or 'clean'}`.",
              "Libraries: " + json.dumps(manifest["versions"]),
              "", "GPU reference profiles wait for active P1 to finish. P2 is held. No model/data cleanup, commit or push.",
              "", "Transferred kitchen tools remain isolated under datasets/transfer/stage2-20261111/kitchen; hashes and comparison to the existing kitchen are in the JSON. Do not overwrite originals.",
              "", "Pilot group fields: " + json.dumps(groups, ensure_ascii=False)]
    (EXP / "results/summary_5070_stage2_reference_20261111.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"scores": {k: list(v) for k, v in scores.items()}, "groups": groups, "kitchen": kitchen}, indent=2))


if __name__ == "__main__":
    main()
