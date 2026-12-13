# 01 - Benchmark Selected Training Checkpoints

Priority: highest

## Problem

The training CLI should support post-training benchmarks for selected saved
model checkpoints in a backend-neutral way. The desired SPLADE experiment needs
this immediately, but the feature must not be implemented as SPLADE-only logic.

The required experiment needs benchmarking specific intermediate checkpoints:

- model after epoch 1,
- model after epoch 2,
- model after a fixed step such as 20000.

The existing `keep_epoch_checkpoints: true` logic preserves epoch checkpoints
under:

```text
<output_dir>/epoch-checkpoints/epoch-0001-step-...
<output_dir>/epoch-checkpoints/epoch-0002-step-...
```

Regular Trainer step checkpoints are stored as:

```text
<output_dir>/checkpoint-20000/
```

but a final-only post-training benchmark hook only evaluates:

```text
<output_dir>/final/
```

## Required User-Facing Behavior

Add a configuration section that selects which checkpoints should be
benchmarked. Suggested YAML:

```yaml
benchmark:
  run_pirb: true
  scope: small
  output_dir: /scratch/$USER/benchmarks/example-run
  query_instruction: ""
  checkpoints:
    - final
    - epoch: 1
    - epoch: 2
    - step: 20000
```

Equivalent CLI override example:

```bash
--set 'benchmark.checkpoints=["final", {"epoch": 1}, {"epoch": 2}, {"step": 20000}]'
```

The benchmark runner should evaluate only checkpoints that exist. Missing
selected checkpoints should produce a clear warning and should not fail the
whole training job by default.

## Acceptance Criteria

1. Supported post-training backends can benchmark `final`, selected epoch
   checkpoints, and selected step checkpoints in one post-training benchmark
   pass.
2. The initial supported scope includes trainer instances controlled by this
   project: SentenceTransformers training types (`embedder`, `matryoshka`,
   `splade`) and PyLate training types (`colbert`, `late-interaction`).
   Backend-specific conversion, if needed, should plug into the same generic
   benchmark target interface instead of branching only on SPLADE.
3. Benchmark output directories are stable and distinguishable, for example:

   ```text
   <benchmark_output_dir>/final/metrics.json
   <benchmark_output_dir>/epoch-0001/metrics.json
   <benchmark_output_dir>/epoch-0002/metrics.json
   <benchmark_output_dir>/step-20000/metrics.json
   ```

4. W&B metric prefixes are distinguishable:

   ```text
   final/pirb_average_ndcg@10
   epoch-0001/pirb_average_ndcg@10
   epoch-0002/pirb_average_ndcg@10
   step-20000/pirb_average_ndcg@10
   ```

5. Distributed training runs benchmarks only on rank 0 and uses a barrier so
   other ranks do not exit early.
6. Existing final-only benchmark behavior continues to work when
   `benchmark.checkpoints` is absent.
7. Unsupported or not-yet-adapted backends produce a clear warning or error;
   they must not silently ignore `benchmark.checkpoints`.

## Suggested Implementation

Add checkpoint selection helpers in `training/benchmarks.py`, for example:

- `BenchmarkTarget(label: str, path: Path)`
- `resolve_benchmark_targets(output_dir: Path, settings: BenchmarkSettings)`

Support these target forms:

```yaml
benchmark:
  checkpoints:
    - final
    - epoch: 1
    - step: 20000
```

Resolution rules:

- `final` maps to `<output_dir>/final`.
- `epoch: 1` maps to the latest matching
  `<output_dir>/epoch-checkpoints/epoch-0001-step-*`.
- `step: 20000` first tries preserved
  `<output_dir>/step-checkpoints/step-20000`, then falls back to
  `<output_dir>/checkpoint-20000` if the preserved copy does not exist.

Then update backend post-training benchmark hooks to iterate over resolved
targets instead of benchmarking only `final`.

Do this through shared helpers rather than training-type-specific branches:

- SentenceTransformers should use the same path for `embedder`, `matryoshka`,
  and `splade`.
- PyLate should use the same target selection if its saved checkpoint
  directories are directly benchmarkable.
- FlagEmbedding can use an adapter if conversion is required, but the public
  config shape should remain the same.

## Tests

Add tests that:

1. Create fake directories:

   ```text
   out/final/
   out/epoch-checkpoints/epoch-0001-step-123/
   out/epoch-checkpoints/epoch-0002-step-456/
   out/checkpoint-20000/
   ```

2. Configure:

   ```yaml
   benchmark:
     checkpoints:
       - final
       - epoch: 1
       - epoch: 2
       - step: 20000
   ```

3. Mock `run_benchmarks_for_model`.
4. Assert that all four targets are benchmarked with correct labels.
5. Assert that a missing target logs a warning and is skipped.
6. Assert that backend integration is not limited to SPLADE. At minimum, cover
   one dense SentenceTransformers training type and SPLADE through the same
   helper path; add PyLate coverage if its checkpoint format supports direct
   benchmarking.

## Notes

This task is required before the Hugging Face dataset comparison can fully meet
the requirement "benchmark two epoch checkpoints and a fixed-step checkpoint".
Although that experiment uses SPLADE, this is an infrastructure feature and
must remain generic.
