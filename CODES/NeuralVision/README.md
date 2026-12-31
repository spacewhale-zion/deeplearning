# NeuralVision

NeuralVision is a small MNIST study project. It loads the MNIST dataset, prepares flattened image arrays, trains binary and multiclass perceptrons, and provides evaluation and visualization helpers.

## Project layout

- `models/` contains the perceptron implementations and dataset preparation functions.
- `utils/` contains the MNIST loader and evaluation helpers.
- `experiments/` contains dataset exploration and perceptron experiment scripts.
- `evaluation/` contains model evaluation code.
- `tests/` contains model persistence checks.
- `results/` contains the current perceptron experiment results.

## Setup

From this directory, create and activate an environment, then install the pinned dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The MNIST loader downloads the dataset into `data/MNIST` the first time it is imported. Dataset files, the virtual environment, and generated model checkpoints are local artifacts and are excluded from Git.

## Run

Run the dataset verification and exploration scripts from this directory:

```powershell
python verify_dataset.py
python -m experiments.explore_dataset
```

Run the multiclass perceptron experiments with:

```powershell
python experiments/perceptron/experiments.py
```

That script trains several configurations and writes `results/all_experiment_results.csv`, replacing the existing file. Details are in [`experiments/perceptron/README.md`](experiments/perceptron/README.md).

## Tests

The persistence test uses pytest. Install pytest into the environment if needed, then run:

```powershell
python -m pip install pytest
python -m pytest tests
```
