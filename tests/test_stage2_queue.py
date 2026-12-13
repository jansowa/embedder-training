import json
from pathlib import Path
import runpy
import struct
import zipfile

import pytest

MODULE = runpy.run_path(str(Path(__file__).parents[1] / "experiments/polish-splade-2026-10/queues/queue_5070_stage2.py"))


def test_bias_export_preserves_source_and_nonbias_tensors(tmp_path):
    import math
    import torch
    from safetensors.torch import load_file, save_file
    source = tmp_path / "source"
    source.mkdir()
    tensors = {"lm_head.bias": torch.tensor([0.5, -0.3]), "weight": torch.tensor([[1.0, 2.0]])}
    save_file(tensors, str(source / "model.safetensors"))
    target = tmp_path / "shifted"
    MODULE["shifted_export"](source, target, 0.10)
    result = load_file(str(target / "model.safetensors"))
    assert torch.equal(result["lm_head.bias"], tensors["lm_head.bias"] - math.expm1(0.1))
    assert torch.equal(result["lm_head.bias"], result["lm_head.decoder.bias"])
    assert torch.equal(result["weight"], tensors["weight"])
    assert torch.equal(load_file(str(source / "model.safetensors"))["lm_head.bias"], tensors["lm_head.bias"])
    assert MODULE["shifted_export"](source, target, 0.10) == target
    with pytest.raises(ValueError, match="differs"):
        MODULE["shifted_export"](source, target, 0.15)


def test_resume_uses_complete_state_and_rejects_different_inputs(tmp_path):
    expected = {"data_sha256": "data", "config_sha256": "config", "start_sha256": "start"}
    for step in (100, 200):
        path = tmp_path / f"checkpoint-{step}"
        path.mkdir()
        header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        (path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1))
        (path / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": 1268, "epoch": step / 634}))
        (path / "stage2-provenance.json").write_text(json.dumps(expected))
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            with zipfile.ZipFile(path / name, "w") as archive:
                archive.writestr("state", b"state")
    (tmp_path / "checkpoint-200/optimizer.pt").write_bytes(b"partial")
    assert MODULE["resume_checkpoint"](tmp_path, expected).name == "checkpoint-100"
    with pytest.raises(ValueError, match="provenance"):
        MODULE["resume_checkpoint"](tmp_path, dict(expected, data_sha256="changed"))


def test_density_discrepancy_requires_both_historical_density_and_all_cost_controls():
    reference = {"doc_active_mean": 450.0451851851852, "query_active_mean": 138.58, "postings_per_query": 16414.82074074074}
    control = {"density": {"mean": 436.3277777777778}, "cost": {"metrics": dict(reference)}}
    validate = MODULE["validated_reference_density"]
    assert validate(436.33, None, reference)
    assert not validate(411.33, None, reference)
    assert validate(411.33, control, reference)
    control["cost"]["metrics"]["postings_per_query"] *= 1.02
    assert not validate(411.33, control, reference)
    control["cost"]["metrics"] = dict(reference)
    control["density"]["mean"] = 411.33
    assert not validate(411.33, control, reference)
