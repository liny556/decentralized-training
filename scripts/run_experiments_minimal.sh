#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
SEEDS="${SEEDS:-1 2 3}"
RUN_DIGITS5="${RUN_DIGITS5:-1}"
GENERATE_FIGURES="${GENERATE_FIGURES:-1}"
DATA_PATH="${DATA_PATH:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"

cd "$ROOT_DIR"

run_sweep() {
  echo
  echo "[run] $PYTHON_BIN scripts/run_seed_sweep.py $*"
  local extra_args=()
  if [[ -n "$DATA_PATH" ]]; then
    extra_args+=(--data-path "$DATA_PATH")
  fi
  if [[ -n "$OUTPUT_ROOT" ]]; then
    extra_args+=(--output-root "$OUTPUT_ROOT")
  fi
  "$PYTHON_BIN" scripts/run_seed_sweep.py "$@" "${extra_args[@]}"
}

digits5_ready() {
  "$PYTHON_BIN" -m scripts.check_digits5 --data-path "${DATA_PATH:-./data}"
}

aggregate_if_exists() {
  local prefix="$1"
  local root="${OUTPUT_ROOT:-outputs}"
  shopt -s nullglob
  local dirs=("$root"/"$prefix"*)
  shopt -u nullglob
  for dir in "${dirs[@]}"; do
    if [[ -d "$dir" ]]; then
      echo "[aggregate] $(basename "$dir")"
      "$PYTHON_BIN" scripts/aggregate_runs.py --experiment-root "$dir" || true
    fi
  done
}

echo "[info] root=$ROOT_DIR"
echo "[info] python=$PYTHON_BIN"
echo "[info] seeds=$SEEDS"
echo "[info] run_digits5=$RUN_DIGITS5"
echo "[info] data_path=${DATA_PATH:-<config default>}"
echo "[info] output_root=${OUTPUT_ROOT:-outputs}"

# This bundle runs the empirical experiments only. Use the full bundle for S1-S3.
# E1: CIFAR10 pathological label skew
run_sweep --config configs/e1_cifar10_pathological.json --seeds $SEEDS --method local
run_sweep --config configs/e1_cifar10_pathological.json --seeds $SEEDS --method fedavg
for topology in all ring single; do
  run_sweep --config configs/e1_cifar10_pathological.json --seeds $SEEDS --method dsgd --topology "$topology"
done

# E2: CIFAR10 Dirichlet, minimal heterogeneity sweep
for alpha_cfg in \
  configs/e2_cifar10_dirichlet_alpha01.json \
  configs/e2_cifar10_dirichlet_alpha08.json; do
  run_sweep --config "$alpha_cfg" --seeds $SEEDS --method fedavg
  for topology in all ring; do
    run_sweep --config "$alpha_cfg" --seeds $SEEDS --method dsgd --topology "$topology"
  done
done

# E5 (CIFAR10): similarity-aware sparse graph
run_sweep --config configs/e5_cifar10_similarity_graph.json --seeds $SEEDS

# E4 + E5 (Digits-5) only if the local domains are prepared.
if [[ "$RUN_DIGITS5" == "1" ]]; then
  if digits5_ready; then
    run_sweep --config configs/e4_digits5_feature_skew.json --seeds $SEEDS --method local
    run_sweep --config configs/e4_digits5_feature_skew.json --seeds $SEEDS --method fedavg
    for topology in all ring; do
      run_sweep --config configs/e4_digits5_feature_skew.json --seeds $SEEDS --method dsgd --topology "$topology"
    done
    run_sweep --config configs/e5_digits5_similarity_graph.json --seeds $SEEDS
  else
    echo "[warn] Skipping Digits-5. Check DATA_PATH and the data layout in docs/experiments.md." >&2
  fi
fi

for prefix in \
  e1_cifar10_pathological \
  e2_cifar10_dirichlet_alpha01 \
  e2_cifar10_dirichlet_alpha08 \
  e4_digits5_feature_skew \
  e5_cifar10_similarity_graph \
  e5_digits5_similarity_graph; do
  aggregate_if_exists "$prefix"
done

if [[ "$GENERATE_FIGURES" == "1" ]]; then
  echo "[figures] Generating figures from ${OUTPUT_ROOT:-outputs}"
  "$PYTHON_BIN" scripts/plot_paper_figures.py --outputs-root "${OUTPUT_ROOT:-outputs}" --figures-root figures_minimal --figures t1 f4 f5
fi

echo
echo "[done] Minimal experiment bundle finished."
