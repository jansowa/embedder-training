from copy import deepcopy
import json
from pathlib import Path
import runpy
import struct
import zipfile

import pytest

MODULE = runpy.run_path(str(Path(__file__).parents[1] / "experiments/polish-splade-2026-10/queues/queue_5070_teacher_pilots.py"))


def row(source="msmarco"):
    return {"query_id": f"{source}:1", "query": "query", "pos": ["positive"],
            "neg": [f"negative {i}" for i in range(10)], "pos_scores": [40.0],
            "neg_scores": [20.0] * 10, "pos_scores_source": [27.0],
            "neg_scores_source": [17.0] * 10, "pos_scores_stronger_reranker": [27.0],
            "p1_source": source, "p1_qwen": {"relevance": 2, "query_polish": "natural", "passage_polish": "natural"}}


def test_source_teacher_changes_only_msmarco_supervision():
    original = row()
    changed = MODULE["variant"](original, "p2-source-ms")
    assert changed["pos_scores"] == [27.0] and changed["neg_scores"] == [17.0] * 10
    assert original["pos_scores"] == [40.0]
    assert MODULE["text_fingerprint"]([original]) == MODULE["text_fingerprint"]([changed])
    squad = row("squadv2")
    assert MODULE["variant"](squad, "p2-source-ms") == squad


@pytest.mark.parametrize("change", [
    {"p1_qwen": {"relevance": 1}},
    {"p1_qwen": {"relevance": 3, "query_polish": "untranslated_parts"}},
    {"p1_qwen": {"relevance": 3, "passage_polish": "broken"}},
    {"pos_scores_stronger_reranker": [23.5]},
    {"neg_scores": [float("nan")] * 10},
    {"neg": ["only one"]},
])
def test_invalid_data_cannot_enter_pilots(change):
    sample = row()
    sample.update(change)
    with pytest.raises(ValueError):
        MODULE["validate_row"](sample)


def test_absent_judgment_is_kept_and_teacher_score_is_not_the_gate():
    sample = row("squadv2")
    sample["p1_qwen"] = None
    sample["pos_scores"] = [5.0]
    MODULE["validate_row"](sample)
    sample["p1_qwen"] = {"relevance": None, "query_polish": None, "passage_polish": None}
    MODULE["validate_row"](sample)


def test_fingerprint_detects_changed_negative_order():
    original = row()
    changed = deepcopy(original)
    changed["neg"].reverse()
    assert MODULE["text_fingerprint"]([original]) != MODULE["text_fingerprint"]([changed])


def test_cache_parent_can_already_point_to_ubuntu(tmp_path):
    disk = tmp_path / "ubuntu-cache"
    disk.mkdir()
    link = tmp_path / "repository-cache"
    link.symlink_to(disk, target_is_directory=True)
    target = disk / "new-pilots"
    MODULE["ensure_disk_cache"](link / "new-pilots", target)
    assert target.is_dir() and (link / "new-pilots").resolve() == target
    MODULE["ensure_disk_cache"](link / "new-pilots", target)


def test_cache_refuses_an_existing_directory_on_the_wrong_disk(tmp_path):
    existing = tmp_path / "wrong-disk"
    existing.mkdir()
    with pytest.raises(ValueError, match="Ubuntu filesystem"):
        MODULE["ensure_disk_cache"](existing, tmp_path / "ubuntu-cache")


def test_resume_skips_partial_checkpoint_and_rejects_changed_data(tmp_path):
    provenance = {"start": "A", "data_sha256": "original", "config_sha256": "config"}
    for step in (100, 200):
        path = tmp_path / f"checkpoint-{step}"
        path.mkdir()
        header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        (path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1))
        (path / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": 2500, "epoch": step / 2500}))
        (path / "teacher-pilot-provenance.json").write_text(json.dumps(provenance))
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            with zipfile.ZipFile(path / name, "w") as archive:
                archive.writestr("tensor", b"state")
    (tmp_path / "checkpoint-200/optimizer.pt").write_bytes(b"incomplete")
    path, state = MODULE["find_checkpoint"](tmp_path, provenance)
    assert path.name == "checkpoint-100" and state["global_step"] == 100
    with pytest.raises(ValueError, match="different data"):
        MODULE["find_checkpoint"](tmp_path, dict(provenance, data_sha256="changed"))
