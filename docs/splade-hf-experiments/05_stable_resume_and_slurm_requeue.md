# 05 - Stable Resume And Slurm Requeue

Priority: medium

## Problem

Large cluster jobs can be interrupted by time limits, preemption, node failures,
or manual cancellation. The experiment should be easy to resume without
accidentally creating a new timestamped output directory.

The current training CLI supports `--resume` and `--resume-from-checkpoint`,
but the Slurm workflow should make stable output directories the default.

## Recommended Current Practice

For cluster jobs, prefer:

```bash
--set-str output_dir=/scratch/$USER/splade-hf-dataset-comparison/dataset-1/run
--resume
```

Avoid `timestamp_output_dir: true` for jobs that must resume automatically.

## Proposed Improvements

Add a warning or validation for cluster-oriented runs:

```yaml
slurm:
  require_stable_output_dir: true
```

If this is set, fail early when:

- `output_dir` is missing,
- `timestamp_output_dir: true`,
- `run_name`/`output_dir` would be generated from a timestamp.

## Acceptance Criteria

1. A config can opt into strict stable output validation.
2. Validation runs before backend import and before training starts.
3. The error message tells the user exactly how to fix the config.
4. Resume examples are documented.

Suggested error:

```text
Stable Slurm output requested, but output_dir is not configured.
Set --set-str output_dir=/scratch/... or add output_dir to the YAML.
```

## Suggested Implementation

Add a helper in `training.train` after config expansion:

```python
validate_stable_output_dirs(configs, require_stable_output_dir=True)
```

It should inspect every expanded run config.

## Tests

Add tests that:

1. Strict mode passes with explicit `output_dir`.
2. Strict mode fails without `output_dir`.
3. Strict mode fails with `timestamp_output_dir: true`.
4. Non-strict mode preserves current behavior.

## Notes

This is less urgent than checkpoint benchmark selection, but useful before
running long jobs on a cluster.
