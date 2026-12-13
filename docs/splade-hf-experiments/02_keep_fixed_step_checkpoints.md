# 02 - Preserve Fixed Step Checkpoints

Priority: high

## Problem

The experiment requires comparing datasets at the same amount of training, for
example after exactly 20000 optimizer steps. This reduces the confound where a
larger dataset can look better simply because the model saw more examples.

The current Trainer configuration can save checkpoints every `save_steps`, but
regular `checkpoint-*` directories are subject to `save_total_limit`. A selected
checkpoint such as `checkpoint-20000` could be deleted later by checkpoint
rotation.

## Required User-Facing Behavior

Add a way to preserve selected step checkpoints outside normal checkpoint
rotation, similarly to existing epoch checkpoint preservation.

The configuration should follow the same precedence style as existing checkpoint
settings: top-level config, `backend_config`, and backend-specific sections may
set it, with the more specific value winning.

Suggested YAML for a SentenceTransformers run:

```yaml
sentence_transformers:
  save_strategy: steps
  save_steps: 20000
  save_total_limit: 3
  keep_step_checkpoints:
    - 20000
```

Suggested output:

```text
<output_dir>/step-checkpoints/step-20000/
```

The benchmark selector from `01_benchmark_selected_checkpoints.md` should be
able to use this preserved directory for:

```yaml
benchmark:
  checkpoints:
    - step: 20000
```

## Acceptance Criteria

1. A configured step checkpoint is copied from `checkpoint-20000` into:

   ```text
   <output_dir>/step-checkpoints/step-20000/
   ```

2. The preserved step checkpoint is not deleted by `save_total_limit`.
3. Multiple step checkpoints can be configured:

   ```yaml
   keep_step_checkpoints: [10000, 20000, 50000]
   ```

4. If the run never reaches a configured step, no error is raised; a warning is
   acceptable.
5. The implementation is not SPLADE-specific. It works for trainer-controlled
   backends where this project owns the callback registration, initially:
   SentenceTransformers training types (`embedder`, `matryoshka`, `splade`) and
   PyLate training types (`colbert`, `late-interaction`).
6. The implementation does not import heavy backend packages at CLI import
   time.

## Suggested Implementation

Extend `training/checkpoints.py` with a callback similar to
`EpochCheckpointCallback`.

Possible design:

- `StepCheckpointCallback(output_dir, steps, step_checkpoint_dir="step-checkpoints")`
- On save, if `global_step` is one of the configured steps:
  - copy `<output_dir>/checkpoint-<step>` to
    `<output_dir>/step-checkpoints/step-<step>`
  - preserve metadata files exactly as in the source checkpoint.

Add builder:

```python
build_step_checkpoint_callback(config, backend_config)
```

Then register it next to the epoch checkpoint callback for every backend whose
trainer callbacks are controlled by this project. Do not wire it only into the
SPLADE branch.

## Tests

Add tests that:

1. Create a fake `checkpoint-20000` with `trainer_state.json` and model weights.
2. Call the callback on save with `global_step=20000`.
3. Assert that `step-checkpoints/step-20000` exists.
4. Assert that non-selected steps are ignored.
5. Assert that a configured custom directory name works:

   ```yaml
   step_checkpoint_dir: fixed-step-checkpoints
   ```
6. Assert that at least one dense SentenceTransformers path and one SPLADE path
   use the same callback builder. Add PyLate coverage if callback registration
   is available in the same lightweight unit-test style.

## Notes

This task is important for fair dataset comparison. Without it, a step
checkpoint may disappear before post-training benchmarks run.
