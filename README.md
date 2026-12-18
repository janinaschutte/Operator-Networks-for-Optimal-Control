# Operator neural networks for parametrized optimal control

Reproduction code for the numerical experiments in **Analysis of operator
neural networks for parametrized optimal control problems**, by Hendrik Kleikamp
and Janina Enrica Schütte.

We learn the map from a target image (and a diffusivity image when it varies)
to the optimal final-time adjoint of a heat-equation control problem. A single
U-Net is compared with residual stacks of 2, 3, 5 and 7 U-Nets, each with about
two million parameters. The reference adjoint determines the optimal control.

![Three problems: input target and diffusivity, then reference adjoint](figures/problems.png)

## Install

Use **Python 3.12**. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

These are the experiment's pinned versions, including PyTorch with CUDA 11.8.

## Reproduce

Recreate the paper's table, interface error plot and problem illustration
from the included original measurements; no GPU or training is needed:

```bash
python reproduce.py figures
```

Outputs are in `results/figures/`: `table.tex`, `table.csv`, `figure4.pdf`,
`figure4.png`, the plot data `mean.dat`/`max.dat`, and `problems.png`.
The table uses CPU evaluations; Figure 4 uses GPU evaluations, as in the paper.
`published/metrics.json` records per-sample errors and original checkpoint hashes.

Rerun the entire experiment from reference solves through training and reporting
on a **CUDA GPU**:

```bash
python reproduce.py all --output rerun
```

Widths are calculated from the stage count, input channels and parameter cap.
The largest integer width within the cap is used. Default per-stage caps in
`reproduce.py` preserve the paper's exact architectures. To instead give all
architectures a common two-million-parameter cap:

```bash
python reproduce.py all --parameters 2000000 --output budget_2m
```

This trains **75 fresh models** and requires substantial compute. Data and
checkpoints go in `rerun/`; cached data are reused and models are never
overwritten. Seeds are fixed; fresh results can vary across GPU hardware.

To distribute the trainings across GPUs, first generate the data once, then run
the 75 combinations of `--problem rectangle/interface/affine`, `--repeat 1..5`
and `--stages 1/2/3/5/7` independently. For example:

```bash
python reproduce.py data --output rerun
python reproduce.py train --output rerun --problem rectangle --repeat 1 --stages 2
# After all 75 trainings:
python reproduce.py evaluate --output rerun
```

## What is where

| File | Purpose |
|---|---|
| `physics.py` | Three coefficient/target definitions, finite differences, CN midpoint Gramian and reference solve |
| `data.py` | Exact random draws, duplicate rejection, 51/13 split, cached reference data |
| `networks.py` | Conventional U-Net and independently parametrized residual U-Net stacks |
| `training.py` | Training-only scalar normalization, standardized-target MSE, Adam and L-BFGS |
| `reproduce.py` | Run data generation, training, validation-based architecture selection and CPU test evaluation |
| `report.py` | Table and interface plot from the measured relative errors |
| `problem_plot.py` | Input/output illustration above |

Settings: 64×64 interior grid, 400 time steps, five repeats of 51 training/13
validation samples and 100 fixed test samples; batch size 16, up to 30,000 Adam
epochs and 100 L-BFGS updates. Checkpoints minimize physical validation L²
squared; stage counts minimize mean relative validation error across repeats.
The smooth affine problem has 52 parameters. The baseline uses max pooling
and GELU; stacks use strided/transpose convolutions and ReLU. All settings are
explicit in the source. The original project's license is in `LICENSE.txt`.
