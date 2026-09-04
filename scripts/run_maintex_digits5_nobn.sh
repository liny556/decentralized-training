#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SEEDS_VALUE="${SEEDS:-1 2 3}"
DATA_PATH="${DATA_PATH:-./data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_maintex_digits5_nobn_placement}"
FIGURES_ROOT="${FIGURES_ROOT:-figures_maintex_digits5_nobn_placement}"
JOBS="${JOBS:-2}"
ROUNDS="${ROUNDS:-}"

ARGS=(
  --suite nobn-placement
  --seeds $SEEDS_VALUE
  --data-path "$DATA_PATH"
  --output-root "$OUTPUT_ROOT"
  --figures-root "$FIGURES_ROOT"
  --jobs "$JOBS"
)
if [[ -n "$ROUNDS" ]]; then
  ARGS+=(--rounds "$ROUNDS")
fi

python scripts/run_maintex_digits5_topology_suite.py "${ARGS[@]}" "$@"
