# How Communication Shapes Convergence and Generalization in Decentralized Training: A Feature Learning Perspective

**Guangyu Li, Meng Ding, Youming Tao, Shaopeng Fu, Yi Chen and Di Wang** · ICLR 2027

[Paper](https://arxiv.org/abs/2612.37375) · [Experiment guide](docs/experiments.md) · [MIT license](LICENSE) · [Citation](#citation)

These experiments study how communication graphs and client placement affect
decentralized training. Synthetic experiments vary the strength and placement
of signals across clients. CIFAR and Digits-5 test how those effects change when
clients see different classes or image domains.

## Quick start

Run these commands from the repository root in a Bash shell with Python 3.11 or 3.12. The [dependency list](requirements.txt) gives suggested version ranges. If you need CUDA, install a matching PyTorch and torchvision pair for your platform first. The demo works on CPU and needs no downloaded datasets.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiment.py --config configs/smoke_synthetic.json --output-root outputs_demo
python scripts/plot_paper_figures.py --demo
```

Look for five rounds in `outputs_demo/smoke_synthetic__method-dsgd__topology-ring__layout-clustered/seed_7/metrics_round.csv` and a loss curve in `figures_demo/f1_synthetic_train_loss.png`. Run the tests with `python -m unittest discover -s tests`.

## Experiments

| Experiment | What to compare | Run scripts |
| --- | --- | --- |
| [Synthetic experiments](docs/experiments.md#synthetic-experiments) | Training loss and test accuracy across signal layouts and five graph topologies. Both suites use 20 clients and seeds 1–3. | [Original settings](scripts/run_maintex_theory.sh) · [Adjusted settings](scripts/run_maintex_hard.sh) · [Topology statistics](dsgd_research/topology.py) |
| [Digits-5 experiments](docs/experiments.md#digits-5-experiments) | Own-domain and global accuracy for clustered, random and alternating placements on a 20-client ring. Each client has 100 training examples. Both suites use 100 updates and seeds 1–3. | [BatchNorm](scripts/run_maintex_digits5_topology.sh) · [No BatchNorm with Kaiming initialization](scripts/run_maintex_digits5_nobn.sh) |
| [CIFAR experiments](docs/experiments.md#cifar-experiments) | Class-restricted and Dirichlet partitions across 10 clients, 300 rounds and seeds 1–5. | [CIFAR-10](scripts/run_huang_cifar10.sh) · [CIFAR-100](scripts/run_huang_cifar100.sh) |

### Run the Digits-5 comparison

Prepare [the data](docs/experiments.md#datasets), then set the directory containing the unpacked files.

```bash
export DATA_PATH=/path/to/unpacked/digit_dataset
python -m scripts.check_digits5 --data-path "$DATA_PATH"
bash scripts/run_maintex_digits5_topology.sh
bash scripts/run_maintex_digits5_nobn.sh
```

Read the round-100 rows of the two `*_checkpoints.csv` files in `figures_maintex_digits5_topology/` and `figures_maintex_digits5_nobn_placement/`. The [guide](docs/experiments.md#reading-the-digits-5-results) explains the placement labels and conversion from accuracy to percentage error. Use fresh output and figure directories for shortened runs to keep them separate from full runs.

### Additional experiments and analysis

The [five-client Digits-5 benchmark](docs/experiments.md#five-client-digits-5-benchmark) assigns one client to each domain. For larger sweeps, see [combined experiments](docs/experiments.md#combined-experiments), [seed aggregation](docs/experiments.md#aggregate-a-single-configuration) and [plotting](docs/experiments.md#plot-experiment-results). Each run saves its effective options in `run_config.json`.

## Citation

```bibtex
@inproceedings{li2027communication,
  title = {How Communication Shapes Convergence and Generalization in Decentralized Training: A Feature Learning Perspective},
  author = {Li, Guangyu and Ding, Meng and Tao, Youming and Fu, Shaopeng and Chen, Yi and Wang, Di},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://arxiv.org/abs/2612.37375}
}
```
