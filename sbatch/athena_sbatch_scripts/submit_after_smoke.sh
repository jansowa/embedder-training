#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

smoke_job_id="$(sbatch --parsable 01_smoke_test.sbatch)"
echo "Smoke test: $smoke_job_id"

for script in   02_fever.sbatch   03_squadv2.sbatch   04_trivia.sbatch   05_hotpotqa.sbatch   06_fiqa.sbatch   07_nq.sbatch   08_msmarco.sbatch   09_all_datasets.sbatch
do
  job_id="$(sbatch --parsable --dependency=afterok:${smoke_job_id} "$script")"
  echo "$script: $job_id (afterok:$smoke_job_id)"
done
