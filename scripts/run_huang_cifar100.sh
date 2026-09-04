#!/usr/bin/env bash
set -euo pipefail

SEEDS_VALUE="${SEEDS:-1 2 3 4 5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_huang_cifar100}"
FIGURES_ROOT="${FIGURES_ROOT:-figures_huang_cifar100}"
DATA_PATH="${DATA_PATH:-./data}"
ROUNDS="${ROUNDS:-}"
JOBS="${JOBS:-2}"

ARGS=(
  --seeds $SEEDS_VALUE
  --jobs "$JOBS"
  --data-path "$DATA_PATH"
  --output-root "$OUTPUT_ROOT"
  --figures-root "$FIGURES_ROOT"
)
if [[ -n "$ROUNDS" ]]; then
  ARGS+=(--rounds "$ROUNDS")
fi

python scripts/run_huang_cifar100_suite.py "${ARGS[@]}"
