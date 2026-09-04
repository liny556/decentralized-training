#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
SEEDS="${SEEDS:-1 2 3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_maintex_hard}"
FIGURES_ROOT="${FIGURES_ROOT:-figures_maintex_hard}"
ROUNDS="${ROUNDS:-}"

cd "$ROOT_DIR"

run_sweep() {
  echo
  echo "[run] $PYTHON_BIN scripts/run_seed_sweep.py $*"
  local extra_args=(--output-root "$OUTPUT_ROOT")
  if [[ -n "$ROUNDS" ]]; then
    extra_args+=(--rounds "$ROUNDS")
  fi
  "$PYTHON_BIN" scripts/run_seed_sweep.py "$@" "${extra_args[@]}"
}

echo "[info] root=$ROOT_DIR"
echo "[info] python=$PYTHON_BIN"
echo "[info] seeds=$SEEDS"
echo "[info] output_root=$OUTPUT_ROOT"
echo "[info] figures_root=$FIGURES_ROOT"
echo "[info] rounds=${ROUNDS:-<config default>}"

# Hard setting used by the adjusted run: K=20, m=50, n_train=100,
# n_test=2000, d=1000, ||mu||=1, sigma_p=1, lr=0.1, rounds=1000.
for method in local fedavg; do
  run_sweep --config configs/maintex_hard_iid.json --seeds $SEEDS --method "$method"
done
for topology in all exponential meshgrid star ring; do
  run_sweep --config configs/maintex_hard_iid.json --seeds $SEEDS --method dsgd --topology "$topology"
done

for config in \
  configs/maintex_hard_non_iid_imbalanced.json \
  configs/maintex_hard_non_iid_balanced_alternating.json; do
  for method in local fedavg; do
    run_sweep --config "$config" --seeds $SEEDS --method "$method"
  done
  for topology in all exponential meshgrid star ring; do
    run_sweep --config "$config" --seeds $SEEDS --method dsgd --topology "$topology"
  done
done

shopt -s nullglob
for dir in "$ROOT_DIR"/"$OUTPUT_ROOT"/maintex_hard_*; do
  if [[ -d "$dir" ]]; then
    echo "[aggregate] $(basename "$dir")"
    "$PYTHON_BIN" scripts/aggregate_runs.py --experiment-root "$dir" || true
  fi
done
shopt -u nullglob

"$PYTHON_BIN" scripts/plot_paper_figures.py \
  --outputs-root "$OUTPUT_ROOT" \
  --figures-root "$FIGURES_ROOT" \
  --figures f1 f2 f3

"$PYTHON_BIN" scripts/plot_maintex_diagnostics.py \
  --outputs-root "$OUTPUT_ROOT" \
  --figures-root "$FIGURES_ROOT/diagnostics"

echo
echo "[done] main.tex hard theory experiment bundle finished."
