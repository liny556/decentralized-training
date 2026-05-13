# Decentralized FL Theory Experiment Framework

This workspace contains a lightweight experiment framework for the paper plan we discussed:

- synthetic direct verification
- CIFAR label-skew experiments
- Digits-5 feature-skew experiments
- topology-aware and similarity-aware decentralized training

## What is included

- `run_experiment.py`: main entrypoint
- `dsgd_research/`: experiment package
- `configs/`: ready-to-run JSON configs for the planned experiments
- `scripts/aggregate_runs.py`: merge multiple seed outputs
- `scripts/plot_paper_figures.py`: generate the main paper figures and tables
- `scripts/run_experiments_minimal.sh`: minimal paper-ready bash bundle
- `scripts/run_experiments_full.sh`: more complete bash bundle

## Output files

Each run writes:

- `run_config.json`
- `metrics_round.csv`: global-test metrics, averaged-model metrics, personalized/local-test metrics, consensus gap
- `metrics_client_final.csv`: client-level global-test and personalized/local-test metrics
- `topology.csv`
- `summary.json`

under `outputs/<experiment_name>/seed_<seed>/`.

## Supported methods

- `local`
- `fedavg`
- `dsgd`
- `similarity_dsgd`

## Supported datasets

- `synthetic`
- `cifar10`
- `cifar100`
- `digits5`

`digits5` supports:

- automatic download for `mnist`, `usps`, `svhn`
- local `ImageFolder` domains for `mnist_m` and `synthdigits`

Expected folder layout for local domains:

```text
<data_root>/digits5/
  mnist_m/
    train/0 ... 9/
    test/0 ... 9/
  synthdigits/
    train/0 ... 9/
    test/0 ... 9/
```

## Example usage

Run a small synthetic smoke test:

```bash
python run_experiment.py --config configs/smoke_synthetic.json
```

Run the CIFAR-10 pathological setup:

```bash
python run_experiment.py --config configs/e1_cifar10_pathological.json --seed 1
```

Aggregate seed runs:

```bash
python scripts/aggregate_runs.py --experiment-root outputs/e1_cifar10_pathological
```

Run the default 5-seed sweep:

```bash
python scripts/run_seed_sweep.py --config configs/e1_cifar10_pathological.json
```

Run the minimal bash bundle:

```bash
bash scripts/run_experiments_minimal.sh
```

Run the more complete bash bundle:

```bash
bash scripts/run_experiments_full.sh
```

Use an existing dataset root, such as AutoDL's public CIFAR folders:

```bash
DATA_PATH=/root/autodl-pub bash scripts/run_experiments_minimal.sh
python scripts/run_seed_sweep.py --config configs/e1_cifar10_pathological.json --method local --data-path /root/autodl-pub
```

Generate the paper figures from finished runs:

```bash
python scripts/plot_paper_figures.py --outputs-root outputs --figures-root figures
```

Use an explicit manifest when you want fine-grained control over which experiment roots feed each figure:

```bash
python scripts/plot_paper_figures.py --manifest configs/paper_figures_manifest.example.json
```

## Notes

- The main reported accuracy is now global test accuracy: every client model is evaluated on the same full test set. Client-local test split accuracy is retained as `personalized_*`.
- `mean_test_acc`, `worst_client_acc`, `client_acc_std`, and `test_acc` are kept as backward-compatible aliases for the new global-test metrics in newly generated runs.
- `avg_model_global_test_acc` evaluates the averaged/consensus model on the global test set; BatchNorm statistics are refreshed with up to 10 global-train batches before this evaluation.
- `complete-graph D-SGD` and `FedAvg` are both supported so you can check the expected alignment.
- `chi_hat` is logged for every client using either the exact synthetic similarity matrix or a prototype cosine proxy.
- `communication_interval` is exposed in configs for the appendix communication-budget sweep.
- Progress bars and metric logging are enabled by default through `logging.show_progress=true` and `logging.print_metrics=true`.
- The plotting script auto-detects `S1/S2/S3/E1/E2/E3/E4/E5` style experiment prefixes by default and skips figures with missing data.
