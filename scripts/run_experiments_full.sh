#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
SEEDS="${SEEDS:-1 2 3 4 5}"
RUN_DIGITS5="${RUN_DIGITS5:-1}"
RUN_APPENDIX="${RUN_APPENDIX:-1}"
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
  [[ -d "$ROOT_DIR/data/digits5/mnist_m/train" ]] && [[ -d "$ROOT_DIR/data/digits5/synthdigits/train" ]]
}

aggregate_if_exists() {
  local prefix="$1"
  local root="${OUTPUT_ROOT:-outputs}"
  shopt -s nullglob
  local dirs=("$ROOT_DIR"/"$root"/"$prefix"*)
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
echo "[info] run_appendix=$RUN_APPENDIX"
echo "[info] data_path=${DATA_PATH:-<config default>}"
echo "[info] output_root=${OUTPUT_ROOT:-outputs}"

# S1: synthetic convergence
for topology in all exponential meshgrid star ring single; do
  run_sweep --config configs/s1_synthetic_convergence.json --seeds $SEEDS --method dsgd --topology "$topology"
done

# S2: clustered vs alternating, multiple sparse topologies
for config in configs/s2_synthetic_clustered.json configs/s2_synthetic_alternating.json; do
  for topology in meshgrid ring star; do
    run_sweep --config "$config" --seeds $SEEDS --method dsgd --topology "$topology"
  done
done

# S3: gap to FedAvg
for topology in all meshgrid star ring; do
  run_sweep --config configs/s3_synthetic_fedavg_gap.json --seeds $SEEDS --method dsgd --topology "$topology"
done

# E1: CIFAR10 pathological
run_sweep --config configs/e1_cifar10_pathological.json --seeds $SEEDS --method local
run_sweep --config configs/e1_cifar10_pathological.json --seeds $SEEDS --method fedavg
for topology in all exponential meshgrid star ring single; do
  run_sweep --config configs/e1_cifar10_pathological.json --seeds $SEEDS --method dsgd --topology "$topology"
done
run_sweep --config configs/e5_cifar10_similarity_graph.json --seeds $SEEDS

# E2: CIFAR10 Dirichlet, full alpha sweep
for alpha_cfg in \
  configs/e2_cifar10_dirichlet_alpha01.json \
  configs/e2_cifar10_dirichlet_alpha03.json \
  configs/e2_cifar10_dirichlet_alpha08.json; do
  run_sweep --config "$alpha_cfg" --seeds $SEEDS --method local
  run_sweep --config "$alpha_cfg" --seeds $SEEDS --method fedavg
  for topology in all meshgrid ring; do
    run_sweep --config "$alpha_cfg" --seeds $SEEDS --method dsgd --topology "$topology"
  done
done

# E3: CIFAR100 pathological
run_sweep --config configs/e3_cifar100_pathological.json --seeds $SEEDS --method local
run_sweep --config configs/e3_cifar100_pathological.json --seeds $SEEDS --method fedavg
for topology in all meshgrid ring; do
  run_sweep --config configs/e3_cifar100_pathological.json --seeds $SEEDS --method dsgd --topology "$topology"
done

# E4/E5: Digits-5 feature skew
if [[ "$RUN_DIGITS5" == "1" ]]; then
  if digits5_ready; then
    run_sweep --config configs/e4_digits5_feature_skew.json --seeds $SEEDS --method local
    run_sweep --config configs/e4_digits5_feature_skew.json --seeds $SEEDS --method fedavg
    for topology in all meshgrid ring; do
      run_sweep --config configs/e4_digits5_feature_skew.json --seeds $SEEDS --method dsgd --topology "$topology"
    done
    run_sweep --config configs/e5_digits5_similarity_graph.json --seeds $SEEDS
  else
    echo "[warn] Skipping Digits-5 because data/digits5/mnist_m or synthdigits is missing."
  fi
fi

# Appendix: communication-frequency ablation
if [[ "$RUN_APPENDIX" == "1" ]]; then
  run_sweep --config configs/e1_cifar10_pathological.json --seeds $SEEDS --method dsgd --topology ring
  run_sweep --config configs/a1_cifar10_commfreq5.json --seeds $SEEDS --method dsgd --topology ring
fi

for prefix in \
  s1_synthetic_convergence \
  s2_synthetic_clustered \
  s2_synthetic_alternating \
  s3_synthetic_fedavg_gap \
  e1_cifar10_pathological \
  e2_cifar10_dirichlet_alpha01 \
  e2_cifar10_dirichlet_alpha03 \
  e2_cifar10_dirichlet_alpha08 \
  e3_cifar100_pathological \
  e4_digits5_feature_skew \
  e5_cifar10_similarity_graph \
  e5_digits5_similarity_graph \
  a1_cifar10_commfreq5; do
  aggregate_if_exists "$prefix"
done

if [[ "$GENERATE_FIGURES" == "1" ]]; then
  echo "[figures] Generating figures from outputs/"
  "$PYTHON_BIN" scripts/plot_paper_figures.py --outputs-root "${OUTPUT_ROOT:-outputs}" --figures-root figures_full
fi

echo
echo "[done] Full experiment bundle finished."
