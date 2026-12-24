"""Images for the two-qudit experiments, read with the loader of the package (src/qudit_classifier/datasets.py).

The loader module is imported from its file, without the package, so that neither JAX nor Quimera.jax is loaded
here: the worker processes of core.set_threads must be started before JAX. The two-qudit runs use double-precision
images: the pixel values are divided by 255 and the mean of the 20 000 training images is subtracted, in float64.
"""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
HERE = Path(__file__).resolve().parent
STORED = HERE / "stored"          # compact results, tracked
RESULTS = HERE / "results"        # trained models and their logs, not tracked
DATASETS = ("mnist", "fashion")

_spec = importlib.util.spec_from_file_location("_qudit_classifier_datasets", ROOT / "src/qudit_classifier/datasets.py")
_datasets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_datasets)


def load_images(name="mnist", n_train=20000, n_test=10000, data_dir=DATA):
    """Centred images (n, 784) in double precision and their classes: train, train classes, test, test classes."""
    d = _datasets.load_dataset(name, data_dir, n_train=n_train, n_test=n_test, dtype=np.float64)
    return d.train, d.train_classes.astype(int), d.test, d.test_classes.astype(int)


def halves(images):
    """Left half (columns 0-13) and right half (columns 14-27) of 28 x 28 images given as rows of 784 pixels, each
    half flattened row-major to 392 pixels."""
    a = images.reshape(len(images), 28, 28)
    return a[:, :, :14].reshape(len(a), -1), a[:, :, 14:].reshape(len(a), -1)
