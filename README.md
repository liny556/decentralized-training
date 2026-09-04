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

Client placement is configured independently from topology. In particular,
`dataset.client_order=label_similarity_greedy` keeps the ring mixing matrix
fixed and only places clients with similar class histograms next to each other.

## Supported datasets

- `synthetic`
- `cifar10`
- `cifar100`
- `digits5`

`digits5` supports:

- the preprocessed pickle release linked by the FedBN authors
- automatic download for `mnist`, `usps`, `svhn` as a fallback
- local `ImageFolder` domains for `mnist_m` and `synthdigits`

The pickle loader searches `<data_root>`, `digits5/`, `digits/`, `data/`, and
`data/digits/` for the standard `MNIST`, `SVHN`, `USPS`, `SynthDigits`, and
`MNIST_M` directories. By default, Digits-5 uses 10% of each balanced training
domain and trims test domains to an equal sample count so global-test accuracy
weights all five domains equally.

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

## main.tex theory-aligned synthetic bundle

The original CIFAR/Digits experiments remain available. The dedicated synthetic
bundle matches the dimensions and D-SGD update in `main.tex`:

```bash
bash scripts/run_maintex_theory.sh

# Adjusted harder parameters used in the final rerun
bash scripts/run_maintex_hard.sh

# Quick end-to-end smoke run
ROUNDS=2 SEEDS=1 bash scripts/run_maintex_hard.sh
```

Both bundles run IID, non-IID imbalanced, and non-IID balanced-alternating
layouts. Each includes Local, FedAvg, and the five D-SGD topologies. The hard
setting uses `K=20`, `m=50`, `n_train=100`, `n_test=2000`, `d=1000`,
`||mu||=1`, `sigma_p=1`, `lr=0.1`, and `1000` rounds.

The two synthetic parameter families are intentionally both retained:

| Config family | Meaning | `||mu||` | LR | Rounds | Eval interval |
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
keeping the same method matrix as the synthetic experiments:

```bash
bash scripts/run_huang_cifar10.sh

# Fast end-to-end check
ROUNDS=2 SEEDS=1 bash scripts/run_huang_cifar10.sh

# Two concurrent runs by default; tune explicitly for the current machine
JOBS=2 bash scripts/run_huang_cifar10.sh
```

For each pathological and Dirichlet setting, the script runs Local, FedAvg,
and D-SGD on `all`, `exponential`, `meshgrid`, `star`, and `ring`. It then adds
one fixed-ring ablation comparing random client placement with
class-histogram-similar clients placed adjacently. The plotting script produces
one consolidated train-loss/train-accuracy/global-test-loss/global-test-accuracy
panel per partition.

Parameter provenance is kept explicit:

- Stated in Huang et al.: two convolutional plus three fully connected layers,
  300 communication rounds, SGD with LR 0.03, private client test sets,
  pathological 8 classes/client, and Dirichlet `alpha=0.8`.
- Matched to the [public framework used by the same authors](https://github.com/zhyczy/Fed-CO2):
  10 clients, batch size 64, one local epoch, momentum 0, weight decay `1e-5`,
  and `ToTensor()` without augmentation or normalization.
- Deliberate decentralized adaptation: all clients participate in synchronous
  D-SGD because dropping half the nodes changes the active graph. The
  `main.tex` theory update and the same five topology matrices as synthetic are
  used. The extra all-topology shadow model is disabled only to avoid doubling
  compute; this does not alter training.

The Dirichlet train and private-test partitions share each class-wise
Dirichlet draw, so a client's private test distribution matches its local train
distribution in expectation. `client_order.json` records the exact graph
position, neighbors, and edge similarities for every run.
`run_huang_cifar10_suite.py` writes one log per run and skips completed
config/seed combinations on restart.

## Huang-style CIFAR-100 decentralized bundle

The CIFAR-100 bundle mirrors the CIFAR-10 method and topology matrix while
using the CIFAR-100 setting stated by Huang et al.:

```bash
bash scripts/run_huang_cifar100.sh

# Fast end-to-end check
ROUNDS=2 SEEDS=1 bash scripts/run_huang_cifar100.sh
```

It keeps 10 clients, the two-convolution/three-linear Huang CNN, 300 rounds,
SGD with learning rate `0.03`, and Dirichlet `alpha=0.8`. The pathological
split uses 20 classes/client, as specified for CIFAR-100 in the paper. Results
and plots are written separately under `outputs_huang_cifar100` and
`figures_huang_cifar100`.

## Huang-style Digits-5 decentralized bundle

The Digits-5 suite uses one client for each of MNIST, SVHN, USPS, SynthDigits,
and MNIST-M. It follows the architecture and preprocessing implementation cited
by Huang et al. and released with FedBN: three convolutional layers, three fully
connected layers, BatchNorm after every feature layer, 28x28 RGB inputs, 743
training samples per client, batch size 32, plain SGD with LR `0.01`, one local
epoch, full participation, and 300 rounds.

```bash
DATA_PATH=/path/to/unpacked/digit_dataset bash scripts/run_huang_digits5.sh

# Fast end-to-end check
ROUNDS=2 SEEDS=1 DATA_PATH=/path/to/unpacked/digit_dataset \
  bash scripts/run_huang_digits5.sh
```

Each seed includes Local, FedAvg, and D-SGD on `all`, `exponential`,
`meshgrid`, `star`, and `ring`, plus a fixed-ring client-placement ablation.
The placement compares a random domain order against input-prototype-similar
domains placed adjacently; it does not alter the ring mixing matrix.

Huang et al. describe this network as four convolutional layers, but their
cited FedBN architecture table and released implementation contain three
convolutional layers and three fully connected layers. The suite follows the
executable reference implementation so the choice is reproducible.

## Topology-sensitive Digits-5 bundle

The five-client Huang-style bundle is the benchmark reproduction, but it is
too small for a clean topology comparison: a five-node ring has diameter two,
and the implemented exponential graph is identical to the complete graph at
that size. The topology-sensitive bundle therefore keeps the Huang Digits CNN
and feature-skew data while matching the synthetic experiment's structural
regime: 20 clients, 100 randomly sampled training examples per client, one
full-batch update per communication round, and plain SGD. The primary run uses
a 100-round finite horizon because this is where graph diffusion differs; a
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
three placements on the exact same ring: `Clustered`, `Random`, and
`Alternating`. Thus the placement ablation changes only the mapping from clients
to fixed graph positions, not the graph, client data, or communication budget.
The original `outputs_huang_digits5` results are never overwritten.

The diagnostic figure keeps train loss, train accuracy, test loss, and test
accuracy in one artifact. Its communication-round axis is logarithmic so the
finite-time checkpoints `1/2/5/10/25/50/100` are visible instead of being
compressed near the origin. Regular graph families should be compared at the
same checkpoint: in the three-seed run at round 50, global accuracy is `66.5%`
for all-to-all, `65.6%` for exponential, `60.2%` for meshgrid, and `56.1%` for
ring. All-to-all and exponential are expected to be close because both mix
quickly. Star is retained as an irregular-degree stress case and need not be
ordered by spectral gap alone on non-IID real data.

For the fixed-ring row, the primary metric is own-domain test accuracy: client
`k`'s local model is evaluated on its domain test set, matching the theorem's
`L_{D_k}(W_k)`. Mean global test accuracy is retained for comparison, but it
answers a different question and may favor alternating domains because each
client receives more cross-domain information. Each run also writes
`topology_factor.csv` with the exact cumulative-filter quantities
`S_k(T)`, `Q_k(T)`, and `S_k(T)^2 / Q_k(T)`. The paper's horizon convention is
`sum_{t=0}^{T-1} M^t`; therefore `T=1` contains only the identity term and the
first neighbor-signal contribution appears at `T=2`.

Digits-5 uses domain identity as an empirical proxy for exact signal type. The
strict theorem covers identical signal vectors; interpreting same-domain images
as one signal type, or prototype cosine similarity as signal similarity, is an
experimental hypothesis rather than a theorem consequence.

### No-BatchNorm placement control

The no-BN control keeps the data splits, client placement, Huang Digits CNN
architecture, optimizer, learning rate, full-batch schedule, ring, and
evaluation horizons unchanged. It replaces the five BatchNorm modules with
identity maps and uses standard Kaiming-ReLU initialization, since the original
BatchNorm-oriented default initialization remains near chance without
normalization. It then runs the three fixed-ring placements. This separates
topology-sensitive feature transfer from the simpler explanation that clustered
domains merely preserve compatible BatchNorm statistics. The strict
same-initialization diagnostic is retained under the model name
`huang_digits_cnn_no_bn`.

```bash
DATA_PATH=/path/to/unpacked/digit_dataset \
  bash scripts/run_maintex_digits5_nobn.sh
```

At round 50, the three-seed own-domain accuracies are `44.8%`, `42.6%`, and
`40.9%` for Clustered, Random, and Alternating. The corresponding BatchNorm run
is `64.9%`, `60.4%`, and `59.8%`. A separate compact-CNN pilot using the hard
synthetic learning rate was rejected: it reduced overall accuracy and did not
produce spectral-gap ordering, so it is not part of either formal suite.

The topology-sensitive configs materialize their deterministic Digits-5
transforms once per run. This changes only input-loading cost; selected sample
indices and transformed tensor values are unchanged.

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
