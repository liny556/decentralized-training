# Experiment guide

Start with the [installation and demo](../README.md#quick-start). Run all commands from the project root. Consult the [paper](https://arxiv.org/abs/2612.37375) for the definitions of the reported metrics. Historical measurements below describe prior runs and have not been independently revalidated.

## Experiment index

| Scope | Launcher in `scripts/` | Configuration family in `configs/` | Default seeds | Output and plot directories |
| --- | --- | --- | --- | --- |
| Table 12 settings with BatchNorm | `run_maintex_digits5_topology.sh` | `maintex_digits5_topology_random`, `maintex_digits5_ring_domain_*` | 1–3 | `outputs_maintex_digits5_topology/`, `figures_maintex_digits5_topology/` |
| Table 12 settings without BatchNorm | `run_maintex_digits5_nobn.sh` | `maintex_digits5_nobn_*` | 1–3 | `outputs_maintex_digits5_nobn_placement/`, `figures_maintex_digits5_nobn_placement/` |
| Related synthetic diagnostics | `run_maintex_hard.sh` | `maintex_hard_*` | 1–3 | `outputs_maintex_hard/`, `figures_maintex_hard/` |
| Earlier synthetic settings | `run_maintex_theory.sh` | `maintex_synthetic_*` | 1–3 | `outputs_maintex/`, `figures_maintex/` |
| Huang-style comparison suites | `run_huang_cifar10.sh`, `run_huang_cifar100.sh`, `run_huang_digits5.sh` | `huang_<dataset>_*` | 1–5 | `outputs_huang_<dataset>/`, `figures_huang_<dataset>/` |
| Earlier empirical subset | `run_experiments_minimal.sh` | E1, E2, E5 and optional Digits-5 | 1–3 | `outputs/`, `figures_minimal/` |
| Earlier full sweep | `run_experiments_full.sh` | S1–S3, E1–E5, optional A1 | 1–5 | `outputs/`, `figures_full/` |

The synthetic suites give context for the paper's graph and placement studies. They do not provide an exact rerun of the matched-block comparison in Figure 1(a) or the 16-client lazy ring of Table 1. The binary Rotated MNIST study requires code outside this snapshot.

## Run files

Each run writes to `<output_root>/<resolved_experiment_name>/seed_<seed>/`. The [runner](../dsgd_research/runner.py) adds the method, effective topology and applicable dataset or communication details to the experiment name. The final line of `run_experiment.py` prints the directory. Preserve `run_config.json` with each run.

| File | Contents |
| --- | --- |
| `run_config.json` | Resolved configuration and topology metadata |
| `metrics_round.csv` | Training, global, averaged-model and personalized metrics at evaluation rounds |
| `metrics_client_final.csv` | Per-client metrics at the final round |
| `topology.csv`, `client_order.json` | Mixing matrix and placement |
| `summary.json` | Best recorded metrics when enabled |

## Supported methods

- `local`
- `fedavg`
- `dsgd`
- `similarity_dsgd`

Client placement is configured independently from topology. In particular,
`dataset.client_order=label_similarity_greedy` keeps the ring mixing matrix
fixed and only places clients with similar class histograms next to each other.

## Datasets

- `synthetic`
- `cifar10`
- `cifar100`
- `digits5`

The Digits-5 loader supports three data sources.

- the [preprocessed Digits-5 archive](https://huggingface.co/datasets/Jemary/FedBN_Dataset/blob/main/digit_dataset.zip) distributed with [FedBN](https://github.com/med-air/FedBN)
- automatic download for `mnist`, `usps`, `svhn` as a fallback
- local `ImageFolder` domains for `mnist_m` and `synthdigits`

The pickle loader searches `<data_root>`, `digits5/`, `digits/`, `data/`, and
`data/digits/` for the standard `MNIST`, `SVHN`, `USPS`, `SynthDigits`, and
`MNIST_M` directories. By default, Digits-5 uses 10% of each balanced training
domain and trims test domains to an equal sample count so global-test accuracy
weights all five domains equally.

For ImageFolder data, arrange the two local domains as follows.

```text
<data_root>/digits5/
  mnist_m/
    train/0 ... 9/
    test/0 ... 9/
  synthdigits/
    train/0 ... 9/
    test/0 ... 9/
```

The optional Digits-5 stages in the two earlier sweeps check both local domains under `DATA_PATH` before launching. They also recognize FedBN directories with `test.pkl` and either `train.pkl` or `partitions/train_part*.pkl`. To check the layout without downloading or loading data, run `python -m scripts.check_digits5 --data-path "$DATA_PATH"`. Use trusted sources for pickle data.

## Reading the Digits-5 results

Run the [two Digits-5 suites](../README.md#run-the-digits-5-comparison) with their default seeds and rounds. The topology suite includes comparisons beyond the ring. For [Table 12](https://arxiv.org/pdf/2612.37375#page=51), select `round == 100` and check `seeds == 3` in both files.

| File | Ring rows for Clustered, Random and Alternating |
| --- | --- |
| `figures_maintex_digits5_topology/maintex_digits5_topology_checkpoints.csv` | `Clustered`, `D-SGD (ring)`, `Alternating` |
| `figures_maintex_digits5_nobn_placement/maintex_digits5_nobn_placement_checkpoints.csv` | `Clustered`, `Random`, `Alternating` |

Check seeds 1–3 in the corresponding `*_runs.csv`. Use `own_domain_test_acc_mean` for own-domain performance and `global_test_acc_mean` for the balanced mixture. The CSVs report accuracy fractions. For the paper's error percentages, use `100 * (1 - mean_accuracy)` and scale the corresponding `*_std` by 100. Keep the round-50 diagnostics below separate from this comparison.

## Topology-sensitive Digits-5 bundle

The five-client Huang-style benchmark is too small for a clean topology comparison. A five-node ring has diameter two,
and the implemented exponential graph is identical to the complete graph at
that size. The topology-sensitive bundle therefore keeps the Huang Digits CNN
and feature-skew data while matching the synthetic experiment's structural
regime with 20 clients, 100 randomly sampled training examples per client, one
full-batch update per communication round, and plain SGD. The primary run uses
a 100-round finite horizon because this is where graph diffusion differs. A
longer run can be used as a control showing that placement effects decay after
the ring mixes.

```bash
DATA_PATH=/path/to/unpacked/digit_dataset \
  bash scripts/run_maintex_digits5_topology.sh

# Optional long-horizon control
SEEDS=1 ROUNDS=1000 DATA_PATH=/path/to/unpacked/digit_dataset \
  OUTPUT_ROOT=outputs_maintex_digits5_topology_long \
  FIGURES_ROOT=figures_maintex_digits5_topology_long \
  bash scripts/run_maintex_digits5_topology.sh

# One-seed smoke test
SEEDS=1 ROUNDS=10 DATA_PATH=/path/to/unpacked/digit_dataset \
  OUTPUT_ROOT=outputs_maintex_digits5_topology_pilot \
  FIGURES_ROOT=figures_maintex_digits5_topology_pilot \
  bash scripts/run_maintex_digits5_topology.sh
```

In addition to Local, FedAvg, and five topology families, this suite compares
the `Clustered`, `Random`, and `Alternating` placements on the same ring.
The placement ablation keeps the graph, client data and communication budget
fixed. The two suites have separate default output directories.

The diagnostic figure keeps train loss, train accuracy, test loss, and test
accuracy in one artifact. Its communication-round axis is logarithmic so the
finite-time checkpoints `1/2/5/10/25/50/100` are visible instead of being
compressed near the origin. Regular graph families should be compared at the
same checkpoint. In the three-seed run at round 50, global accuracy is `66.5%`
for all-to-all, `65.6%` for exponential, `60.2%` for meshgrid, and `56.1%` for
ring. All-to-all and exponential are expected to be close because both mix
quickly. Star is retained as an irregular-degree stress case and need not be
ordered by spectral gap alone on non-IID real data.

For the fixed-ring row, the primary metric is own-domain test accuracy. Client
`k`'s local model is evaluated on its domain test set, matching the theorem's
`L_{D_k}(W_k)`. Mean global test accuracy is retained for comparison, but it
answers a different question and may favor alternating domains because each
client receives more cross-domain information. Each run also writes
`topology_factor.csv` with the exact cumulative-filter quantities
`S_k(T)`, `Q_k(T)`, and `S_k(T)^2 / Q_k(T)`. The paper's horizon convention is
`sum_{t=0}^{T-1} M^t`. Therefore `T=1` contains only the identity term and the
first neighbor-signal contribution appears at `T=2`.

Digits-5 uses domain identity as an empirical proxy for exact signal type. The
strict theorem covers identical signal vectors. Interpreting same-domain images
as one signal type, or prototype cosine similarity as signal similarity, is an
experimental hypothesis.

### No-BatchNorm placement control

The no-BN control keeps the data splits, client placement, Huang Digits CNN
architecture, optimizer, learning rate, full-batch schedule, ring, and
evaluation horizons unchanged. It replaces the five BatchNorm modules with
identity maps and uses standard Kaiming-ReLU initialization, since the original
BatchNorm-oriented default initialization remains near chance without
normalization. It then runs the three fixed-ring placements. Both normalization
and initialization change in this comparison. The strict
same-initialization diagnostic is retained under the model name
`huang_digits_cnn_no_bn`.

```bash
DATA_PATH=/path/to/unpacked/digit_dataset \
  bash scripts/run_maintex_digits5_nobn.sh
```

At round 50, the three-seed own-domain accuracies are `44.8%`, `42.6%`, and
`40.9%` for Clustered, Random, and Alternating. The corresponding BatchNorm run
is `64.9%`, `60.4%`, and `59.8%`. A separate compact-CNN pilot using the hard
synthetic learning rate was rejected because it reduced overall accuracy and did not
produce spectral-gap ordering, so it is not part of either formal suite.

The topology-sensitive configs materialize their deterministic Digits-5
transforms once per run. This changes only input-loading cost. Selected sample
indices and transformed tensor values are unchanged.

## Synthetic diagnostics

These two suites implement the same D-SGD update under different synthetic settings.

```bash
bash scripts/run_maintex_theory.sh

# Adjusted synthetic settings
bash scripts/run_maintex_hard.sh

# Quick end-to-end smoke run
ROUNDS=2 SEEDS=1 OUTPUT_ROOT=outputs_hard_pilot FIGURES_ROOT=figures_hard_pilot bash scripts/run_maintex_hard.sh
```

Both bundles run IID, non-IID imbalanced, and non-IID balanced-alternating
layouts. Each includes Local, FedAvg, and the five D-SGD topologies. The hard
setting uses `K=20`, `m=50`, `n_train=100`, `n_test=2000`, `d=1000`,
`||mu||=1`, `sigma_p=1`, `lr=0.1`, and `1000` rounds.

Both parameter families remain available for comparison.

| Config family | Meaning | `signal_norm` | LR | Rounds | Eval interval |
| --- | --- | ---: | ---: | ---: | ---: |
| `maintex_synthetic_*` | Original/legacy run | 2.0 | 1.0 | 500 | 25 |
| `maintex_hard_*` | Later adjusted rerun | 1.0 | 0.1 | 1000 | 50 |

`scripts/run_maintex_hard.sh` points only to the adjusted `maintex_hard_*`
family. Every output also stores the fully resolved values in
`run_config.json`, so old and new runs can be distinguished without relying on
folder timestamps.

The D-SGD update is
`W_k^{t+1}=sum_l M_kl W_l^t - eta grad L_k(W_k^t)`. Diagnostics include train
loss/accuracy and all three test modes (local model/local test, local
model/global test, and averaged model/global test).

## Huang-style CIFAR-10 decentralized bundle

The CIFAR-10 bundle uses the experimental setting from
[Huang et al. (ICLR 2024)](https://openreview.net/pdf?id=EcetCr4trp) while
keeping the same method matrix as the synthetic experiments.

```bash
bash scripts/run_huang_cifar10.sh

# Fast end-to-end check
ROUNDS=2 SEEDS=1 OUTPUT_ROOT=outputs_cifar10_pilot FIGURES_ROOT=figures_cifar10_pilot bash scripts/run_huang_cifar10.sh

# Two concurrent runs by default. Tune explicitly for the current machine
JOBS=2 bash scripts/run_huang_cifar10.sh
```

For each pathological and Dirichlet setting, the script runs Local, FedAvg,
and D-SGD on `all`, `exponential`, `meshgrid`, `star`, and `ring`. It then adds
one fixed-ring ablation comparing random client placement with
class-histogram-similar clients placed adjacently. The plotting script produces
one consolidated train-loss/train-accuracy/global-test-loss/global-test-accuracy
panel per partition.

- Huang et al. specify two convolutional plus three fully connected layers,
  300 communication rounds, SGD with LR 0.03, private client test sets,
  pathological 8 classes/client, and Dirichlet `alpha=0.8`.
- The settings follow the [public framework used by the same authors](https://github.com/zhyczy/Fed-CO2) with
  10 clients, batch size 64, one local epoch, momentum 0, weight decay `1e-5`,
  and `ToTensor()` without augmentation or normalization.
- In the decentralized adaptation, all clients participate in synchronous
  D-SGD because dropping half the nodes changes the active graph. The
  `main.tex` theory update and the same five topology matrices as synthetic are
  used. The extra all-topology shadow model is disabled only to avoid doubling
  compute. This does not alter training.

The Dirichlet train and private-test partitions share each class-wise
Dirichlet draw, so a client's private test distribution matches its local train
distribution in expectation. `client_order.json` records the exact graph
position, neighbors, and edge similarities for every run.
`run_huang_cifar10_suite.py` writes one log per run and skips completed
config/seed combinations on restart.

## Huang-style CIFAR-100 decentralized bundle

The CIFAR-100 bundle mirrors the CIFAR-10 method and topology matrix while
using the CIFAR-100 setting stated by Huang et al.

```bash
bash scripts/run_huang_cifar100.sh

# Fast end-to-end check
ROUNDS=2 SEEDS=1 OUTPUT_ROOT=outputs_cifar100_pilot FIGURES_ROOT=figures_cifar100_pilot bash scripts/run_huang_cifar100.sh
```

It keeps 10 clients, the two-convolution/three-linear Huang CNN, 300 rounds,
SGD with learning rate `0.03`, and Dirichlet `alpha=0.8`. The pathological
split uses 20 classes/client, as specified for CIFAR-100 in the paper. Results
and plots are written separately under `outputs_huang_cifar100` and
`figures_huang_cifar100`.

## Huang-style Digits-5 decentralized bundle

The Digits-5 suite uses one client for each of MNIST, SVHN, USPS, SynthDigits,
and MNIST-M. It follows the architecture and preprocessing implementation cited
by Huang et al. and released with FedBN. It uses three convolutional layers, three fully
connected layers, BatchNorm after every feature layer, 28x28 RGB inputs, 743
training samples per client, batch size 32, plain SGD with LR `0.01`, one local
epoch, full participation, and 300 rounds.

```bash
DATA_PATH=/path/to/unpacked/digit_dataset bash scripts/run_huang_digits5.sh

# Fast end-to-end check
ROUNDS=2 SEEDS=1 OUTPUT_ROOT=outputs_digits5_pilot FIGURES_ROOT=figures_digits5_pilot DATA_PATH=/path/to/unpacked/digit_dataset \
  bash scripts/run_huang_digits5.sh
```

Each seed includes Local, FedAvg, and D-SGD on `all`, `exponential`,
`meshgrid`, `star`, and `ring`, plus a fixed-ring client-placement ablation.
The placement compares a random domain order against input-prototype-similar
domains placed adjacently. It does not alter the ring mixing matrix.

Huang et al. describe this network as four convolutional layers, but their
cited FedBN architecture table and released implementation contain three
convolutional layers and three fully connected layers. The suite follows the
executable reference implementation so the choice is reproducible.

## Earlier experiments

The two launchers below share `outputs/` by default. Specify different `OUTPUT_ROOT` values to avoid mixing results. The minimal launcher runs an empirical subset. The full launcher also runs the synthetic S1–S3 experiments. Use `RUN_DIGITS5=0` to omit the optional Digits-5 stages.

```bash
OUTPUT_ROOT=outputs_minimal DATA_PATH=/path/to/data bash scripts/run_experiments_minimal.sh
DATA_PATH=/path/to/data bash scripts/run_experiments_full.sh
```

### Aggregate a single configuration

For the earlier CIFAR-10 pathological setting, run one seed or run `scripts/run_seed_sweep.py` for seeds 1–5. Either command writes the ring configuration to the directory used by the aggregator below.

```bash
python run_experiment.py --config configs/e1_cifar10_pathological.json --seed 1
# Alternatively, run all five seeds
python scripts/run_seed_sweep.py --config configs/e1_cifar10_pathological.json

python scripts/aggregate_runs.py \
  --experiment-root outputs/e1_cifar10_pathological__method-dsgd__topology-ring__cpc-2
```

The resulting `aggregated_metrics.csv` contains the last recorded metrics for each seed. Other methods and topologies have different directory names.

### Plot earlier runs

The plot IDs are local to [the plotting utility](../scripts/plot_paper_figures.py). The following table lists the earlier experiment families that supply them.

| ID | Experiment family | Artifact |
| --- | --- | --- |
| `f1` | S1 or IID synthetic diagnostics | Training loss curves |
| `f2` | S2 or non-IID synthetic diagnostics | Client error against signal statistic |
| `f3` | S3 or synthetic diagnostics | Gap to FedAvg against spectral gap |
| `t1` | E1–E3 | Empirical global accuracy table |
| `f4` | E4 | Digits-5 accuracy scatter |
| `f5` | E5 with corresponding E1 or E4 baseline | Similarity-aware graph comparison |

```bash
python scripts/plot_paper_figures.py --outputs-root outputs --figures-root figures
python scripts/plot_paper_figures.py --manifest configs/paper_figures_manifest.example.json --figures f1 f2 f3
```

The first command selects matching runs and reports missing plots. The [example manifest](../configs/paper_figures_manifest.example.json) selects a subset of the earlier full sweep by exact project-relative paths. Adapt the paths when using a custom output root and pass that root with `--outputs-root`. Each requested ID must have all its listed directories. For `f5`, include the matching sparse baseline for each dataset. The minimal suite omits the meshgrid baseline for Digits-5, so that comparison is skipped.

The default plotter excludes runs whose experiment name or experiment directory begins with `smoke` or `demo`. Use `--demo` for the five-round example. Manually shortened runs keep their original experiment names, so always give them separate output and figure roots. Review `generated_figures.json` for this invocation's files.

## Notes

- The earlier empirical summary uses global test accuracy. Every client model is evaluated on the same full test set. Client-local test split accuracy is retained as `personalized_*`.
- `mean_test_acc`, `worst_client_acc`, `client_acc_std`, and `test_acc` are kept as backward-compatible aliases for the new global-test metrics in newly generated runs.
- `avg_model_global_test_acc` evaluates the averaged/consensus model on the global test set. BatchNorm statistics are refreshed with up to 10 global-train batches before this evaluation.
- `complete-graph D-SGD` and `FedAvg` are both supported so you can check the expected alignment.
- `chi_hat` is logged for every client using either the exact synthetic similarity matrix or a prototype cosine proxy.
- `communication_interval` is exposed in configs for the appendix communication-budget sweep.
- Progress bars and metric logging are enabled by default through `logging.show_progress=true` and `logging.print_metrics=true`.
