#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
mode="${1:-full}"
output="${2:-runs/public_replay}"
if [[ "$mode" != full && "$mode" != compact ]]; then
  echo 'Usage: bash run.sh [full|compact] [output]' >&2
  exit 2
fi
config=audit/cle_followup/continued/selected
python -m tools.cle_resume_acquisition_gate --raw --source "$config/decision/recipe.json" --out "$output/route"
if [[ "$mode" == compact ]]; then
  printf 'Compact results at %s/route/compact/replay.json\n' "$output"
else
  python -m tools.cle_followup_candidate_replay --recipe "$config/reference/recipe.json" --out "$output/reference"
  python -m tools.cle_resume_rank_readouts --decision "$output/route" --reference "$output/reference" --weight 0 --margin .30 --out "$output/final"
fi
