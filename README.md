# Gauge Freedom as a Numerical Design Variable in Generative Dynamics

Christian L. Hines · The Alan Turing Institute · DynaFront 2, NeurIPS 2026

[arXiv:2612.26990](https://arxiv.org/abs/2612.26990) · [PDF](https://arxiv.org/pdf/2612.26990)

Two velocity fields can produce the same distribution at every instant
yet give different results after eight Euler steps.

## Run the experiments

Install [uv](https://docs.astral.sh/uv/) and run the following command
from the folder containing [gauge_design.py](gauge_design.py).

```sh
uv run gauge_design.py
```

uv installs Python 3.13 and the packages it needs. The script runs on a CPU
and saves five PDFs in `figures/` and the results in [results/summary.json](results/summary.json).
Add `--output-dir reproduction` to keep the original files.

To run one experiment, add an option to the command. Each experiment
writes its own results file.

| Option | Experiment | Figures |
| --- | --- | --- |
| `--runge-kutta` | Gaussian contraction | 1(a), 3 |
| `--flow-matching` | Euler and Heun methods | 1(b), 4 |
| `--finite-state` | Eight-state Markov chains | 2 |

The script checks the squared Wasserstein distance after eight Euler steps
against the values in Section 4 of the paper. These are 0.3835 for the
original field, 0.04013 with rescaling and 0.00000790 with the tuned gauge.

## Citation

```bibtex
@inproceedings{hines2026gauge,
  author = {Hines, Christian L.},
  title = {Gauge Freedom as a Numerical Design Variable in Generative Dynamics},
  booktitle = {DynaFront 2 Workshop at NeurIPS},
  year = {2026},
  eprint = {2612.26990},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.26990}
}
```

## Licence

The code is available under the [MIT licence](LICENSE).
