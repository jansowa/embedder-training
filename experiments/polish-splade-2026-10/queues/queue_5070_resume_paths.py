"""Preserve the exact originally recorded output_dir spelling when resuming CLI runs."""
from pathlib import Path


def resume_cli_path(checkpoint: Path) -> Path:
    import yaml
    from training.checkpoints import output_dir_from_checkpoint
    checkpoint = Path(checkpoint)
    run = output_dir_from_checkpoint(checkpoint)
    recorded = yaml.safe_load((run / "resolved_config.yaml").read_text())
    spellings = [recorded.get("output_dir")]
    for section in ("sentence_transformers", "backend_config"):
        spellings.append((recorded.get(section) or {}).get("output_dir"))
    spellings = [str(p) for p in spellings if p is not None]
    if not spellings or len(set(spellings)) != 1:
        raise ValueError("Original output_dir spelling is missing or inconsistent")
    original = Path(spellings[0])
    if original.resolve() != run.resolve():
        raise ValueError("Recorded output_dir points to a different training run")
    return original / checkpoint.relative_to(run)
