import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[1]
QUEUES = ROOT / "experiments/polish-splade-2026-10/queues"
sys.path.insert(0, str(QUEUES))
from queue_5070_query_policy import inside_budget, pilot_decision, q0_decision, reference_slope, comparison, choose_two_front_forms
from activate_5070_query_plan import completed_u


def arm(score=60, postings=6000, density=419.7, query_dims=90, doc_cost=425):
    return {"tiny10": {"score": score}, "heldout8": {"score": 41}, "selected": {"density": {"mean": density}},
            "cost": {"metrics": {"postings_per_query": postings, "query_active_mean": query_dims, "doc_active_mean": doc_cost}}}


def test_native_budget_accepts_large_query_cost_growth_without_a_query_dimension_gate():
    control = arm()
    candidate = arm(60.5, postings=16000, query_dims=300, doc_cost=500)
    result = pilot_decision(control, candidate, arm(59.9, postings=16500))
    assert result["use_mined_lists"]
    assert result["u_branch"] == "include_fresh"
    assert result["mined_comparison"]["postings_delta"] == 10000
    assert result["query_dims_are_gate"] is False


@pytest.mark.parametrize("postings,density,accepted", [(16807, 419.7, True), (16807.1, 419.7, False), (6000, 419.8, False), (float('nan'), 400, False)])
def test_both_postings_and_selection_sample_density_are_required(postings, density, accepted):
    assert inside_budget(arm(postings=postings)["cost"]["metrics"], density, 419.7) is accepted


def test_pilot_thresholds_are_unchanged():
    control = arm()
    assert pilot_decision(control, arm(60.3), arm(59.9))["use_mined_lists"]
    assert pilot_decision(control, arm(60.299), arm(59.9))["use_mined_lists"] is False
    assert pilot_decision(control, arm(), arm(59.899))["u_branch"] == "inconclusive"
    assert pilot_decision(control, arm(), arm(59.69))["u_branch"] == "keep_filters"


def test_q0_requires_half_point_and_native_budget_then_uses_nonzero_s1_lambda():
    control = arm(62.21, postings=5295, density=398.4)
    result = q0_decision(arm(62.71, postings=16000, density=409), control)
    assert result["adopt_q0"] and result["s1_query_regularizer_weight"] == 0.000032
    assert result["post_s1_stage2_query_regularizer_weight"] == 0
    assert not q0_decision(arm(62.9, postings=17000, density=409), control)["adopt_q0"]
    assert not q0_decision(arm(62.5, density=409), control)["adopt_q0"]


def test_marginal_policy_can_be_decided_without_touching_active_training():
    control = arm(62.21, density=398.4)
    assert q0_decision(arm(62.61, density=409), control)["branch"] == "inconclusive"
    result = q0_decision(arm(62.61, density=409), control, marginal_policy="adopt")
    assert result["adopt_q0"]
    assert result["effect_qualification"] == "efekt prawdopodobny, niepotwierdzony"


def test_front_annotation_reports_cost_delta_and_labels_extrapolation():
    points = [{"postings": 5000, "score": 62}, {"postings": 9000, "score": 64}]
    assert reference_slope(points, 6000)["points_per_1000_postings"] == 0.5
    result = comparison(arm(60.8, postings=8000), arm(60, postings=6000), points)
    assert result["postings_delta"] == 2000
    assert result["front_movement_proxy_points"] == 1
    assert result["residual_after_proxy_points"] == pytest.approx(-0.2)
    assert reference_slope(points, 12000)["extrapolation"]


def test_two_target_forms_are_distinct_and_closest_joint_assignment():
    forms = [{"threshold": t, "cost": {"metrics": {"postings_per_query": p}}} for t, p in ((0.25, 12000), (0.35, 9200), (0.5, 5500), (0.7, 2000))]
    chosen = choose_two_front_forms(forms)
    assert [x["threshold"] for x in chosen] == [0.5, 0.35]


def test_activation_never_happens_before_full_u_training_and_measurement():
    trained = {"completed": True, "step": 2500, "max_steps": 2500}
    full = {"u": arm()}
    assert completed_u(full, trained)
    assert not completed_u({}, trained)
    assert not completed_u(full, dict(trained, step=2499))
    assert not completed_u(full, dict(trained, completed=False))
    broken = {"u": arm()}
    broken["u"].pop("heldout8")
    assert not completed_u(broken, trained)


def test_q0_config_changes_only_query_weight_and_output(tmp_path, monkeypatch):
    import yaml
    import queue_5070_query_front as q
    logs = tmp_path / "logs"
    logs.mkdir()
    exp = tmp_path / "experiment"
    (exp / "configs/next/5070").mkdir(parents=True)
    original = yaml.safe_load((ROOT / "experiments/polish-splade-2026-10/configs/next/5070/mlm-stage2-20261111-t1-a.yaml").read_text())
    config_path = tmp_path / "t1-a.yaml"
    config_path.write_text(yaml.safe_dump(original))
    (logs / "mlm-stage2-20261111-manifest.json").write_text(json.dumps({"specs": {"t1-a": {"config": str(config_path), "start": "A", "start_sha256": "frozen-A"}}}))
    manifest = logs / "followup.json"
    manifest.write_text(json.dumps({"specs": {}}))
    monkeypatch.setattr(q, "ROOT", tmp_path)
    monkeypatch.setattr(q, "EXP", exp)
    q.register_q0(SimpleNamespace(MANIFEST=manifest))
    spec = json.loads(manifest.read_text())["specs"]["q0"]
    changed = yaml.safe_load(Path(spec["config"]).read_text())
    assert changed["sentence_transformers"]["query_regularizer_weight"] == 0
    changed["runs_dir"] = original["runs_dir"]
    changed["sentence_transformers"]["query_regularizer_weight"] = original["sentence_transformers"]["query_regularizer_weight"]
    assert changed == original


def test_staged_quarter_resume_records_cost_profile(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("followup_staged_test", QUEUES / "staged/queue_5070_followup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "CACHE", tmp_path / "cache")
    (tmp_path / "cache").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "logs").mkdir()
    run = tmp_path / "cache/s1/run"
    checkpoint = run / "checkpoint-1250"
    checkpoint.mkdir(parents=True)
    (run / "resolved_config.yaml").write_text("unchanged: true\n")
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 1250, "max_steps": 5000}))
    final = run / "final"
    final.mkdir()
    (final / "model.safetensors").write_bytes(b"weight")
    frozen = {"run_name": "s1", "quarter_measurements": True}
    monkeypatch.setattr(module, "freeze_spec", lambda tag: frozen)
    monkeypatch.setattr(module, "checkpoints", lambda run, expected: checkpoint)
    calls = []
    monkeypatch.setattr(module.measurements, "density", lambda *a: {"mean": 400})
    monkeypatch.setattr(module.measurements, "evaluate", lambda *a: {"score": 60})
    monkeypatch.setattr(module.measurements, "cost", lambda *a: calls.append(a[0]) or {"metrics": {"postings_per_query": 8000}})
    def complete(argv, label, env, **kwargs):
        module.save_json(tmp_path / f"logs/{module.PREFIX}-s1-training.json", {"inputs": frozen, "final": str(final), "final_sha256": module.digest(final / "model.safetensors")})
    monkeypatch.setattr(module, "command", complete)
    monkeypatch.setattr(module, "EXP", tmp_path / "experiment")
    module.train("s1", {})
    assert calls == [checkpoint]
    measured = json.loads(next((tmp_path / "experiment/results/data").glob("*.json")).read_text())
    assert measured["cost"]["metrics"]["postings_per_query"] == 8000


def test_density_matching_extends_beyond_point_two_without_retraining(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("followup_staged_density_test", QUEUES / "staged/queue_5070_followup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "CACHE", tmp_path)
    tested = []
    monkeypatch.setattr(module.measurements, "shifted_export", lambda source, target, threshold: target)
    def density(model, label, env):
        threshold = float(label.split("bias")[-1])
        tested.append(threshold)
        return {"mean": 620 - 450 * threshold}
    monkeypatch.setattr(module.measurements, "density", density)
    monkeypatch.setattr(module.measurements, "evaluate", lambda *args: {"score": 60})
    monkeypatch.setattr(module.measurements, "cost", lambda *args: {"metrics": {"postings_per_query": 8000}})
    result = module.measured_arm(tmp_path / "protected-final", "u", 419.7174, {})
    assert result["selected"]["threshold"] == 0.45
    assert tested == [i / 100 for i in range(0, 46, 5)]
    assert "tiny10" in result and "heldout8" in result
