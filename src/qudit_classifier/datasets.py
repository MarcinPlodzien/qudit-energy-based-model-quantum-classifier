"""MNIST and Fashion-MNIST as centred pixel vectors with their classes.

Images are flattened in row-major order, divided by 255 and centred by the
mean training image.
Use the first n_train training and n_test test images of the original splits.

The arrays are read from <data_dir>/mnist.npz and <data_dir>/fashion_mnist.npz, each with the uint8 arrays train_images,
train_classes, test_images, test_classes in the original order of the data sets; scripts/prepare_datasets.py downloads and writes them.
Sources: LeCun et al., Proc. IEEE 86, 2278 (1998), doi:10.1109/5.726791 (MNIST);
Xiao, Rasul and Vollgraf, arXiv:1708.07747 (2017) (Fashion-MNIST).

Example
    >>> data = load_dataset("mnist", "data", n_train=20000, n_test=2000)
    >>> data.train.shape, data.test.shape, len(data.classes)
    ((20000, 784), (2000, 784), 10)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILES = {"mnist": "mnist.npz", "fashion": "fashion_mnist.npz"}
SHAPES = {"mnist": (28, 28), "fashion": (28, 28)}
CLASS_NAMES = {
    "mnist": [str(k) for k in range(10)],
    "fashion": [
        "T-shirt",
        "trouser",
        "pullover",
        "dress",
        "coat",
        "sandal",
        "shirt",
        "sneaker",
        "bag",
        "ankle boot",
    ],
}
DATASETS = tuple(FILES)


@dataclass
class ImageDataset:
    """Centred training and test images x (float32 unless another dtype is requested, (n, L^2)), the integer class k of every image (train_classes,
    test_classes), the mean training image and the names of the K classes."""

    train: np.ndarray
    train_classes: np.ndarray
    test: np.ndarray
    test_classes: np.ndarray
    mean: np.ndarray
    classes: list


def load_dataset(name, data_dir, n_train=None, n_test=None, dtype=np.float32):
    """Centred images and their classes from <data_dir>. Truncate each split before computing training means.

    The single-qudit runs of the paper use the default single-precision images and mean image. The two-qudit runs
    (experiments/two_qudits) pass dtype=np.float64."""
    if name not in FILES:
        raise ValueError(f"dataset must be one of {DATASETS}, got {name!r}")
    path = Path(data_dir) / FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/prepare_datasets.py first")
    with np.load(path) as f:
        size = int(np.prod(SHAPES[name]))
        train = f["train_images"][:n_train].reshape(-1, size).astype(dtype) / 255
        test = f["test_images"][:n_test].reshape(-1, size).astype(dtype) / 255
        train_classes = f["train_classes"][:n_train].reshape(-1).astype(np.int32)
        test_classes = f["test_classes"][:n_test].reshape(-1).astype(np.int32)
    if len(train) != len(train_classes) or len(test) != len(test_classes):
        raise ValueError(f"{name} images and classes have different lengths")
    mean = train.mean(0)
    return ImageDataset(
        train - mean, train_classes, test - mean, test_classes, mean, CLASS_NAMES[name]
    )
