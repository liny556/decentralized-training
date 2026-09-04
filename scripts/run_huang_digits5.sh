#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

SEEDS_VALUE="${SEEDS:-1 2 3 4 5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_huang_digits5}"
FIGURES_ROOT="${FIGURES_ROOT:-figures_huang_digits5}"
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

python scripts/run_huang_digits5_suite.py "${ARGS[@]}"
