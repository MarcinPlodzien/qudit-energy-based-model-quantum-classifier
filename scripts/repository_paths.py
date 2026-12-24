"""Folders of the repository and file names of the stored results, shared by the scripts."""

from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
DATA = REPOSITORY / "data"
RESULTS = REPOSITORY / "results"
FIGURES = REPOSITORY / "figures"

DATASETS = ("mnist", "fashion")


def run_file(dataset, d, loss, seed, folder=RESULTS):
    """One trained classifier with both readouts on the test set (scripts/train_classifier.py)."""
    return Path(folder) / f"{dataset}_d{d}_{loss}_seed{seed}.npz"
