# How Communication Shapes Convergence and Generalization in Decentralized Training: A Feature Learning Perspective

**Guangyu Li, Meng Ding, Youming Tao, Shaopeng Fu, Yi Chen and Di Wang** · ICLR 2027

[Paper](https://arxiv.org/abs/2612.37375) · [Experiment guide](docs/experiments.md) · [MIT license](LICENSE) · [Citation](#citation)

How much does a client's position in a communication graph affect learning?
The Digits-5 experiment in Table 12 keeps the ring fixed and varies which
clients are neighbors. Compare the three placements at the same round.

```mermaid
flowchart LR
  R["20 clients on one ring"] --> C["Clustered"]
  R --> A["Alternating"]
  R --> B["Random"]
  C --> E["Own-domain and global error at round 100"]
  A --> E
  B --> E
```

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

## Reproduction guide

| Paper comparison | Commands and corresponding settings | Coverage |
| --- | --- | --- |
| [Table 12](https://arxiv.org/pdf/2612.37375#page=51) · Digits-5 | [BatchNorm](scripts/run_maintex_digits5_topology.sh) and [no BatchNorm with Kaiming initialization](scripts/run_maintex_digits5_nobn.sh) | 20 clients, 100 examples per client, 100 updates, seeds 1–3. Compare the three ring placements. |
| [Figure 1](https://arxiv.org/pdf/2612.37375#page=9) and [Table 1](https://arxiv.org/pdf/2612.37375#page=10) · synthetic comparisons | [Synthetic suite](scripts/run_maintex_hard.sh) and [topology statistics](dsgd_research/topology.py) | Related diagnostics only. The suite uses 20 clients and three seeds. Exact matched layouts and the 16-client lazy-ring sweep require additional experiment definitions. |
| [Rotated MNIST](https://arxiv.org/pdf/2612.37375#page=51) | No dedicated entry point in this snapshot | The binary rotation experiment is outside the available suites. |

These links describe the available settings. Numerical agreement with the published results has yet to be verified. The plot IDs `f1`–`f5` and `t1` belong to earlier diagnostics and have their own numbering.

### Run the Digits-5 comparison

Prepare [the data](docs/experiments.md#datasets), then set the directory containing the unpacked files.

```bash
export DATA_PATH=/path/to/unpacked/digit_dataset
python -m scripts.check_digits5 --data-path "$DATA_PATH"
bash scripts/run_maintex_digits5_topology.sh
bash scripts/run_maintex_digits5_nobn.sh
```

Read the round-100 rows of the two `*_checkpoints.csv` files in `figures_maintex_digits5_topology/` and `figures_maintex_digits5_nobn_placement/`. The [guide](docs/experiments.md#reading-the-digits-5-results) explains the placement labels and conversion from accuracy to percentage error. Use fresh output and figure directories for shortened runs to keep them separate from full runs.

### Other experiments

The [experiment guide](docs/experiments.md) covers the synthetic diagnostics, Huang-style benchmarks, earlier CIFAR and Digits-5 sweeps, plotting manifests and [aggregation](docs/experiments.md#aggregate-a-single-configuration). Each run saves its effective options in `run_config.json`. [Archived outputs and the draft](docs/archive.md) remain accessible at the original revision.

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
