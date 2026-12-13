from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments/polish-splade-2026-10/queues"))
from queue_5070_resume_paths import resume_cli_path


@pytest.mark.parametrize("absolute", [False, True])
def test_resume_keeps_recorded_output_spelling_for_metadata_fingerprint(tmp_path, monkeypatch, absolute):
    import yaml
    from training.run_metadata import config_fingerprint
    from training.train import _apply_resume_to_configs
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "runs/example"
    checkpoint = run / "checkpoint-2200"
    checkpoint.mkdir(parents=True)
    spelling = str(run) if absolute else "runs/example"
    recorded = {"output_dir": spelling, "sentence_transformers": {"output_dir": spelling}, "learning_rate": 5e-6}
    (run / "resolved_config.yaml").write_text(yaml.safe_dump(recorded))
    actual = resume_cli_path(checkpoint)
    assert actual.is_absolute() is absolute
    resumed = [yaml.safe_load(yaml.safe_dump(recorded))]
    _apply_resume_to_configs(resumed, "sentence-transformers", str(actual))
    assert config_fingerprint(resumed[0]) == config_fingerprint(recorded)


def test_resume_refuses_different_output_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "runs/example"
    checkpoint = run / "checkpoint-100"
    checkpoint.mkdir(parents=True)
    (run / "resolved_config.yaml").write_text("output_dir: runs/different\n")
    with pytest.raises(ValueError, match="different"):
        resume_cli_path(checkpoint)
