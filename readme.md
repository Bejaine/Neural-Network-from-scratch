# Neural Network From Scratch

A 2-hidden-layer neural network (784-256-128-10) for MNIST, written with **only NumPy**: hand-derived backprop, a numerical gradient check, SGD and Adam, five experiments, and a confusion-matrix error analysis.

**Headline results:** gradient check max relative error 6.4e-8, test accuracy 98.21%.

## Repository layout

```
Neural-Network-from-scratch/
├── dataset/        MNIST IDX files (not tracked by git)
├── src/
│   ├── model.py           network, loss, backprop, grad check, optimizers, training loop
│   ├── experiments.py     SGD vs Adam, LR sweep, init, regularisation, batch size
│   ├── convergence.py     epochs-to-95%/97% table and convergence plot
│   ├── regularisation.py  regularisation sweep
│   └── analysis.py        final model, test accuracy, confusion matrix
├── results/           plots and .pkl training histories (generated)
├── report/            LaTeX report (report.tex)
├── explanation/       written explanation in markdown
└── assistant/         assistant usage
```

## 1. Setup

Run everything from the **repository root**. Python 3.9 or newer is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
```

NumPy is the only library used for the model. Matplotlib is used only for plots.

## 2. Dataset

Place the four MNIST files in `dataset/`, unzipped or as `.gz`:

```
dataset/
├── train-images.idx3-ubyte
├── train-labels.idx1-ubyte
├── t10k-images.idx3-ubyte
└── t10k-labels.idx1-ubyte
```

Any file whose name starts with `train-images`, `train-labels`, `t10k-images` or `t10k-labels` is picked up.

## 3. Running

The scripts use relative paths (`../dataset`, `../results`), so they must be launched from inside `src/`. The `( cd src && ... )` form below does that and leaves your shell in the repo root.

Run these in order:

```bash
# 1. Load data, sanity checks, gradient check, and one training run (~15 s)
( cd src && python3 model.py )

# 2. All experiments; writes results/*.png and results/*.pkl (~7 min)
( cd src && python3 experiments.py )

# 3. Convergence table and plot; needs step 2 first (seconds)
( cd src && python3 convergence.py )

# 4. Final model, test-set accuracy, confusion matrix (~2 min)
( cd src && python3 analysis.py )
```

### What each script produces

| Script | Console output | Files written to `results/` |
|---|---|---|
| `model.py` | shapes, init and loss sanity checks, **gradient-check relative errors**, per-epoch training log | none |
| `experiments.py` | one summary line per run (val loss, val acc, time) | `optimizers`, `lr_sweep`, `init`, `regularisation`, `batch_size` as `.png` and `.pkl` |
| `convergence.py` | epoch at which each run reaches 95% and 97% validation accuracy | `convergence.png` |
| `analysis.py` | chosen model, **test accuracy**, per-class accuracy, top confusions | `confusion.png`, `misclassified.png` |

Runs are seeded (`seed=0`), so results should reproduce. Wall-clock times will vary by machine.

## 4. Configuration

All hyperparameters live in the `Config` dataclass in `src/model.py`:

```python
Config(
    layer_sizes=(784, 256, 128, 10),
    init="he",           # "zeros" | "xavier" | "he"
    seed=0,
    lr=0.1,
    batch_size=128,
    epochs=10,
    optimizer="sgd",     # "sgd" | "adam"
    l2=0.0,
    dropout=0.0,
)
```

An experiment is the base config with one field changed:

```python
from dataclasses import replace
cfg = replace(base, optimizer="adam", lr=1e-3)
```

Note that Adam needs a much smaller learning rate than SGD (about 1e-3 against 0.1 to 0.5).

## 5. Report and Explanations

The report and explanation for the approach sit in `report/` and `explanation/`.

## 6. Assistant Usage

AI assistant usage is detailed in `assistant/`.

## Notes

- The **test set is used once**, in `analysis.py`, after the model is chosen on validation accuracy (50,000 train / 10,000 validation split).
- Weights are float64 so that finite-difference gradient checking is accurate.
- Most experiments use a single seed. Differences of about 0.2% are within noise (see the Limitations section of the report).

## Troubleshooting

| Problem | Fix |
|---|---|
| `error: externally-managed-environment` | Use the virtual environment from step 1 instead of a system `pip install`. |
| `ModuleNotFoundError: matplotlib` or `numpy` | Activate the venv (`source .venv/bin/activate`) and run `pip install numpy matplotlib`. |
| `struct.error: unpack requires a buffer...` | A `Zone.Identifier` file was read as data. Delete them as shown in section 2. |
| `FileNotFoundError` for the dataset | Run the scripts from `src/` (use the `( cd src && ... )` form) and check the four filenames. |
| `convergence.py` fails to open a `.pkl` | Run `experiments.py` first. |