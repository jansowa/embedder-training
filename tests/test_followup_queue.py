import importlib.util
import json
from pathlib import Path
import runpy
import sys

import pytest

ROOT = Path(__file__).parents[1]
BRIDGE = ROOT / "datasets/transfer/stage2-20261111/kitchen/bridge"
sys.path.insert(0, str(BRIDGE))
QUEUE = runpy.run_path(str(ROOT / "experiments/polish-splade-2026-10/queues/queue_5070_followup.py"))


def arm(score, factor=1.0):
    return {"tiny10": {"score": score}, "selected": {"density": {"mean": 400 * factor}}, "cost": {"metrics": {"doc_active_mean": 400 * factor,
            "query_active_mean": 90 * factor, "postings_per_query": 6000 * factor}}}


@pytest.mark.parametrize("m_delta,u_delta,m_factor,u_factor,mined,fresh", [
    (0.3, -0.1, 1, 1, True, "include_fresh"),
    (0.29, -0.31, 1, 1, False, "keep_filters"),
    (0.5, 0.2, 1.01, 1.01, False, "inconclusive"),
    (0.4, -0.2, 0.99, 0.99, True, "inconclusive"),
])
def test_planner_decisions_use_quality_and_selection_density(m_delta, u_delta, m_factor, u_factor, mined, fresh):
    from queue_5070_query_policy import pilot_decision
    result = pilot_decision(arm(60), arm(60 + m_delta, m_factor), arm(60 + u_delta, u_factor))
    assert result["use_mined_lists"] is mined
    assert result["u_branch"] == fresh


def test_query_postings_above_native_budget_disqualifies_equal_document_density():
    from queue_5070_query_policy import inside_budget
    candidate = arm(61)
    candidate["cost"]["metrics"]["postings_per_query"] = 16808
    assert not inside_budget(candidate["cost"]["metrics"], 400, 400)


def test_quarters_keep_original_total_scheduler_steps():
    assert QUEUE["quarter_steps"](9408) == {2352, 4704, 7056}
    assert QUEUE["quarter_steps"](5000) == {1250, 2500, 3750}


def test_sharded_topk_equals_full_exact_search_including_ties():
    import numpy as np
    from mine_own_pool_sharded_5070 import merge_top
    values = np.array([[0, 3, 1, 3, 0, 4, 2], [0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    current = np.empty((2, 0), dtype=np.float32)
    ids = np.empty((2, 0), dtype=np.int64)
    for start in range(0, 7, 2):
        chunk = values[:, start:start + 2]
        current, ids = merge_top(current, ids, chunk, np.broadcast_to(np.arange(start, start + chunk.shape[1]), chunk.shape), 3)
    expected = np.lexsort((np.broadcast_to(np.arange(7), values.shape), -values), axis=1)[:, :3]
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(current, np.take_along_axis(values, expected, axis=1))


def test_rejected_rows_keep_only_requested_language_filters_and_strata():
    from followup_rows_5070 import language_ok, stratum, proportional_counts
    assert not language_ok((3, "natural", "broken"))
    assert not language_ok((0, "untranslated_parts", "natural"))
    assert language_ok((0, None, None))
    assert stratum("msmarco", [23.5], (3, None, None)) == "msmarco-below-gate"
    assert stratum("msmarco", [24], (0, None, None)) == "msmarco-relevance0"
    assert stratum("squadv2", [24], (0, None, None)) is None
    quotas = proportional_counts({"below": 71385, "relevance0": 25696}, 64000)
    assert sum(quotas.values()) == 64000
    assert all(quotas[k] <= v for k, v in {"below": 71385, "relevance0": 25696}.items())


def test_target_statistics_ignore_labels_and_report_reversed_teacher_rank(tmp_path):
    from followup_rows_5070 import score_statistics
    row = {"p1_source": "squadv2", "u_stratum": "squadv2-below-gate", "pos_scores": [0], "neg_scores": [2] + [0] * 9}
    path = tmp_path / "scores.jsonl"
    path.write_text(json.dumps(row) + "\n")
    result = score_statistics(path)
    assert result["squadv2"]["negative_above_positive_fraction"] == 1
    assert result["squadv2-below-gate"]["highest_score_median"] == 2
    assert 0 < result["squadv2"]["p_pos_median"] < 1 / 11


def test_templates_match_p0_except_authorized_data_and_s1_schedule():
    import yaml
    p0 = yaml.safe_load((ROOT / "experiments/polish-splade-2026-10/configs/next/5070/mlm-teacher-pilots-20261111-p0-ensemble.yaml").read_text())
    for tag in ("u", "mined", "s1"):
        path = ROOT / f"experiments/polish-splade-2026-10/configs/next/5070/mlm-followup-20261111-{tag}.yaml"
        if not path.exists():
            pytest.skip("Templates are materialized by the WSL installer")
        config = yaml.safe_load(path.read_text())
        s = config["sentence_transformers"]
        assert s["train_batch_size"] == 8 and s["gradient_accumulation_steps"] == 4
        assert s["splade_regularizer_scheduler"] is False
        if tag == 's1' and (ROOT / 'logs/mlm-d-plan-20261112-controller.json').exists():
            controller = s['regularizer_control']
            assert controller['warmup_steps'] == 0
            assert controller['density']['reference_dims'] == 436
            assert controller['density']['query_ratio'] == 0.05
            assert controller['density']['band'] == pytest.approx([330 / 436, 460 / 436])
        else:
            assert 'regularizer_control' not in s
        assert s["max_seq_length"] == 256 and s["fp16"] is True
        assert config["hparams"][0]["loss"] == "sparse_distill_kl_div"
        assert config["hparams"][0]["document_regularizer_weight"] == pytest.approx(p0["hparams"][0]["document_regularizer_weight"])
        expected_query_weight = p0["sentence_transformers"]["query_regularizer_weight"]
        decision = ROOT / "logs/mlm-query-replan-20261112-q0-decision.json"
        if tag == "s1" and decision.exists():
            expected_query_weight = json.loads(decision.read_text())["s1_query_regularizer_weight"]
        assert s["query_regularizer_weight"] == pytest.approx(expected_query_weight)
        assert "stop_below" not in s["splade_activation_stats"]
        if tag == "s1":
            assert s["save_at_fractions"] == [0.25, 0.5, 0.75, 1.0]
            assert s["lr_scheduler_type"] == "linear" and s["warmup_steps"] == 250
            assert config["hparams"][0]["learning_rate"] == 2e-5
        else:
            assert s["lr_scheduler_type"] == "constant_with_warmup" and s["warmup_steps"] == 50


def test_real_cpu_trainer_can_yield_and_resume_all_three_quarters(tmp_path, monkeypatch):
    """Exercise the actual worker callback through Trainer save/optimizer/RNG restore."""
    import torch
    from torch import nn
    from transformers import Trainer, TrainingArguments, set_seed
    from safetensors.torch import save_file, load_file
    import training.train
    sys.path.insert(0, str(ROOT / "experiments/polish-splade-2026-10/queues"))
    import queue_5070_followup as queue
    from training.backends import sentence_transformers_backend as backend
    from sentence_transformers import SparseEncoderTrainer
    monkeypatch.setattr(backend, "_build_splade_model", backend._build_splade_model)
    monkeypatch.setattr(SparseEncoderTrainer, "_load_from_checkpoint", SparseEncoderTrainer._load_from_checkpoint)
    callbacks = []
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "attach_checkpoint_observer", lambda factory: callbacks.append(factory))
    (tmp_path / "logs").mkdir()
    data_path = tmp_path / "rows.jsonl"
    data_path.write_text("{}\n")
    start = tmp_path / "start"
    start.mkdir()
    save_file({"weight": torch.ones(1)}, str(start / "model.safetensors"))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = nn.Dropout(0.2)
            self.linear = nn.Linear(3, 2)

        def forward(self, input_ids, labels):
            logits = self.linear(self.dropout(input_ids))
            return {"loss": nn.functional.cross_entropy(logits, labels), "logits": logits}

    dataset = [{"input_ids": torch.tensor([i / 512, 1., -0.5]), "labels": i % 2} for i in range(512)]

    def run(tag, quarters):
        config = tmp_path / (tag + ".yaml")
        config.write_text("test: CPU callback integration\n")
        output = tmp_path / tag
        spec = {"tag": tag, "config": str(config), "config_sha256": queue.digest(config),
                "data": str(data_path), "data_sha256": queue.digest(data_path), "start": str(start),
                "start_sha256": queue.digest(start / "model.safetensors"), "epochs": 1, "batch_size": 8,
                "accumulation": 4, "quarter_measurements": quarters}
        queue.save_json(tmp_path / f"logs/{queue.PREFIX}-{tag}-inputs.json", spec)

        def train_main(argv):
            set_seed(42)
            output.mkdir(exist_ok=True)
            (output / "resolved_config.yaml").write_text("output_dir: " + str(output) + "\n")
            args = TrainingArguments(output_dir=str(output), use_cpu=True, num_train_epochs=1,
                                     per_device_train_batch_size=8, gradient_accumulation_steps=4,
                                     learning_rate=2e-3, warmup_steps=2, lr_scheduler_type="linear",
                                     save_strategy="steps", save_steps=100, save_total_limit=2,
                                     report_to=[], disable_tqdm=True, seed=42)
            trainer = Trainer(model=Model(), args=args, train_dataset=dataset, callbacks=[callbacks[-1]()])
            resume = argv[argv.index("--resume-from-checkpoint") + 1] if "--resume-from-checkpoint" in argv else None
            trainer.train(resume_from_checkpoint=resume)
            trainer.save_model(str(output / "final"))
            return 0
        monkeypatch.setattr(training.train, "main", train_main)
        resume = None
        observed = []
        for _ in range(4):
            assert queue.worker(tag, resume) == 0
            segment = json.loads((tmp_path / f"logs/{queue.PREFIX}-{tag}-segment.json").read_text())
            observed.append(segment["step"])
            if segment["completed"]:
                break
            resume = Path(segment["checkpoint"])
            assert (resume / "optimizer.pt").is_file() and (resume / "rng_state.pth").is_file()
        return observed, load_file(str(output / "final/model.safetensors"))

    full_steps, full = run("continuous", False)
    split_steps, split = run("quarters", True)
    assert full_steps == [16]
    assert split_steps == [4, 8, 12, 16]
    assert all(torch.equal(full[k], split[k]) for k in full)
