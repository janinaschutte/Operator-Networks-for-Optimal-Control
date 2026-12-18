# Operator neural networks for parametrized optimal control

Reproduction code for the numerical experiments in **Multilevel-in-time neural networks for parametrized optimal control: construction and analysis**, by Hendrik Kleikamp and Janina Enrica Schütte.

We learn the map from a target image (and a diffusivity image when it varies) to the optimal final-time adjoint of a heat-equation control problem. A single U-Net is compared with residual stacks of 2, 3, 5 and 7 U-Nets, each with about two million parameters. The reference adjoint uniquely determines the optimal control.

![Smooth affine problem: target and diffusivity mapped to the optimal final-time adjoint](figures/problem_affine.png)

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

Rerun the entire experiment from reference solves through training and reporting on a **CUDA GPU**:

```bash
python reproduce.py all --parameters 2000000 --output budget_2m
```

Training requires an explicit `--parameters` target. Network widths are calculated from the stage count, input channels and this target. The width yielding the closest parameter count is used, allowing it to exceed the target. Ties prefer the smaller network.

This trains **75 fresh models** (5 repetitions of training networks for 5 different stages for 3 different problem settings) and requires substantial compute. Data and checkpoints go in `budget_2m/`, cached data are reused and models are never overwritten. Seeds are fixed, fresh results can vary across GPU hardware.

#### Partial tests

To distribute the trainings across GPUs, first generate the data once, then run the 75 combinations of `--problem rectangle/interface/affine`, `--repeat 1..5` and `--stages 1/2/3/5/7` independently. For example:

```bash
python reproduce.py data --output budget_2m
python reproduce.py train --output budget_2m --problem rectangle --repeat 1 --stages 2 --parameters 2000000
# After all 75 trainings:
python reproduce.py evaluate --output budget_2m
```
#### HTCondor run
On an **HTCondor cluster with a shared filesystem**, use the three job files in `htcondor/`. From this folder, after the installation above:

```bash
mkdir -p htcondor/logs
condor_submit htcondor/rectangle.sub
condor_submit htcondor/interface.sub
condor_submit htcondor/affine.sub
```

These are **three jobs, one GPU each**. Each generates its problem's data and trains 25 fresh models sequentially (five architectures × five repeats), using the common **2,000,000-parameter target**. The resulting widths are **33, 64, 52, 40, 34**. Jobs use `.venv/bin/python`. to reuse another environment, submit with 
`condor_submit -append "executable = /absolute/path/to/pOptCont/bin/python" htcondor/rectangle.sub`
and similarly for the other two files. After all three jobs finish:

```bash
.venv/bin/python reproduce.py evaluate --output budget_2m
```

Data and models are in `budget_2m/`, plots and tables in `budget_2m/figures/`, and logs in `htcondor/logs/`. Existing model directories cause an error. Jobs do not resume interrupted training or overwrite models.

#### Reproduce figures

Recreate the paper's table, interface error plot and problem illustration from the included original measurements; no GPU or training is needed:

```bash
python reproduce.py figures
```

Outputs are in `results/figures/`: `table.tex`, `table.csv`, `figure4.pdf`, `figure4.png`, the plot data `mean.dat`/`max.dat`, and `problem_affine.png`. The table uses CPU evaluations. Figure 4 uses GPU evaluations, as in the paper. `published/metrics.json` records per-sample errors and original checkpoint hashes.

## What is where

| File | Purpose |
|---|---|
| `physics.py` | Three coefficient/target definitions, finite differences, CN midpoint Gramian and reference solve |
| `data.py` | Exact random draws, duplicate rejection, 51/13 split, cached reference data |
| `networks.py` | Conventional U-Net and independently parametrized residual U-Net stacks |
| `training.py` | Training-only scalar normalization, standardized-target MSE, Adam and L-BFGS |
| `reproduce.py` | Run data generation, training, validation-based architecture selection and CPU test evaluation |
| `report.py` | Table and interface plot from the measured relative errors |
| `htcondor/*.sub` | One GPU job per problem for the common parameter target |

Settings: 64×64 interior grid, 400 time steps, five repeats of 51 training/13
validation samples and 100 fixed test samples; batch size 16, up to 30,000 Adam
epochs and 100 L-BFGS updates. Checkpoints minimize physical validation L²
squared; stage counts minimize mean relative validation error across repeats.
The smooth affine problem has 52 parameters. The baseline uses max pooling
and GELU; stacks use strided/transpose convolutions and ReLU. All settings are
explicit in the source. The original project's license is in `LICENSE.txt`.
