"""Download MNIST and Fashion-MNIST and write the npz files that qudit_classifier.datasets reads.

Produces data/mnist.npz and data/fashion_mnist.npz (arrays train_images, train_classes, test_images,
test_classes in the original order); the downloaded files stay in data/raw/. Neither folder is committed to the repository.

Sources: the MNIST archive of the Keras dataset mirror (LeCun et al., Proc. IEEE 86, 2278 (1998)) and the
Fashion-MNIST IDX files of Zalando Research (Xiao, Rasul and Vollgraf, arXiv:1708.07747),
https://github.com/zalandoresearch/fashion-mnist.

Run:  python scripts/prepare_datasets.py
"""

import argparse
import gzip
import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np

from repository_paths import DATA

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
FASHION_URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
FASHION_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_classes": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_classes": "t10k-labels-idx1-ubyte.gz",
}


def download(url, path):
    """Download url to path unless the file is already there; an interrupted download leaves only a .part file."""
    if not path.exists():
        print("downloading", url, flush=True)
        partial = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
        partial.rename(path)
    return path


def read_idx(path):
    """Array stored in a gzipped IDX file (unsigned bytes; 16-byte header for images, 8-byte header for the classes)."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    dimensions = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(dimensions))
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * dimensions).reshape(shape)


# Hash the decoded examples in split order. The label dtype can differ
# between mirrors, so serialize the four arrays as unsigned bytes first.
EXPECTED = {
    "mnist": "06b0d1f124c4e5fa796686ade41a9b778edacc8622f2195a352ef479ad44fc16",
    "fashion_mnist": "ca3ab2a37f845e1b8ae23cab1b51749a3011ba3bf1d9016176d75cbaabac376f",
}


def verify_data(folder):
    """Check all images, labels and split ordering against the training inputs."""
    for dataset, expected in EXPECTED.items():
        h = hashlib.sha256()
        with np.load(folder / (dataset + ".npz")) as f:
            for name in ("train_images", "train_classes", "test_images", "test_classes"):
                h.update(f[name].astype("uint8").tobytes())
        if h.hexdigest() != expected:
            raise ValueError(f"{dataset} differs from the paper data")
        print("Verified", dataset, h.hexdigest())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default=DATA, type=Path)
    parser.add_argument("--check-only", action="store_true", help="Verify existing arrays offline.")
    args = parser.parse_args()
    if args.check_only:
        verify_data(args.data_dir)
        return
    raw = args.data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    mnist = download(MNIST_URL, raw / "mnist.npz")
    if hashlib.sha256(mnist.read_bytes()).hexdigest() != MNIST_SHA256:
        raise RuntimeError(f"{mnist} does not have the expected SHA-256 checksum")
    with np.load(mnist) as archive:  # the archive names its arrays x_train, y_train, ...
        np.savez_compressed(
            args.data_dir / "mnist.npz",
            train_images=archive["x_train"],
            train_classes=archive["y_train"],
            test_images=archive["x_test"],
            test_classes=archive["y_test"],
        )

    fashion = {
        key: read_idx(download(FASHION_URL + name, raw / name))
        for key, name in FASHION_FILES.items()
    }
    np.savez_compressed(args.data_dir / "fashion_mnist.npz", **fashion)
    verify_data(args.data_dir)
    print("wrote", args.data_dir / "mnist.npz", "and", args.data_dir / "fashion_mnist.npz")


if __name__ == "__main__":
    main()
