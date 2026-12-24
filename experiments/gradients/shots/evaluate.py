"""Validate all 30 endpoints and reconstruct predictions from their coefficients.

This check replays the batch index stream, matches the initial parameter
digests, validates every shot budget and compares the independent NumPy
energy readout with the saved decisions. The default has no partial output.
Use --cache DIR to reuse evaluations whose input digests match.
"""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from study import (
    BORN,
    BUDGETS,
    COUNTS,
    HERE,
    SEEDS,
    SETS,
    aggregate,
    checkpoint,
    paired_row,
    write_table,
)

sys.path.insert(0, str(HERE.parent))
from numpy_energy import H, matrices


def load_data(data_dir, ds):
    """The original training subset determines centering and class vectors."""
    file = "mnist.npz" if ds == "mnist" else "fashion_mnist.npz"
    with np.load(data_dir / file) as data:
        train = data["train_images"][:20000].reshape(-1, 784).astype("float32") / 255
        test = data["test_images"].reshape(-1, 784).astype("float32") / 255
        frequencies = np.eye(10, dtype="float32")[data["train_classes"][:20000].ravel()].mean(0)
        cv = 2 * (np.eye(10, dtype="float32") - frequencies)
        return (test - train.mean(0)).astype(float), data["test_classes"].ravel(), cv


def batch_digest(seed):
    """Replay the indices, including the without-replacement draw at each step."""
    h = hashlib.sha256()
    rng = np.random.default_rng(seed)
    for _ in range(4000):
        h.update(rng.choice(20000, 250, replace=False).tobytes())
    return h.hexdigest()


def validate(r, ds, seed, shots, cv, initial, batches):
    """Validate metadata and pairing before comparing outcomes."""
    assert str(r["dataset"]) == ds and int(r["seed"]) == seed
    assert int(r["steps"]) == 4000 and int(r["batch_size"]) == 250
    assert r["w"].shape == (784, 64) and r["v"].shape == (10, 64)
    assert str(r["initial_sha256"]) == initial and str(r["batches_sha256"]) == batches
    np.testing.assert_array_equal(r["cv"], cv)
    assert str(r["gradient_source"]) == (BORN if shots is None else COUNTS)
    assert int(r["shots_per_basis"]) == (shots or 0)
    history = r["history"]
    np.testing.assert_array_equal(history[:, 0], np.arange(1, 4001))
    assert np.isfinite(history[:, 1]).all()
    if shots is not None:
        assert int(r["shot_seed"]) == 4186 + seed
        assert int(r["total_sampled_preparations"]) == shots * 15 * 10 * 250 * 4000
        assert history[:, 2].min() > 0
        np.testing.assert_array_equal(r["checks"][:, 0], [*range(1, 4000, 200), 4000])
        assert r["checks"][:, 2].max() > 0


def score(path, r, x, y, cv, cache):
    """Read no labels until after the candidate energies have been minimized."""
    if cache:
        key = hashlib.sha256(path.read_bytes() + x.tobytes() + y.tobytes()).hexdigest()
        file = cache / (key + ".npy")
        if file.exists():
            return np.load(file)
    image = matrices(r["w"])
    candidates = H(cv.astype(float), matrices(r["v"]))
    # The 784 image terms are shared by all ten candidates. Prepare each
    # block once, then add all class terms and take the lowest eigenvalues.
    constant = 0.5 * sum(z @ z for z in image)

    def energies(block):
        projection = (block @ image.reshape(784, -1)).reshape(-1, 8, 8)
        hx = constant - projection + 0.5 * np.eye(8) * (block * block).sum(1)[:, None, None]
        return np.linalg.eigvalsh(hx[:, None] + candidates[None])[..., 0]

    E = np.concatenate([energies(b) for b in np.split(x, 40)])
    assert E.shape == (10000, 10) and np.isfinite(E).all()
    labels = E.argmin(1).astype("uint8")
    if "energies" in r:
        np.testing.assert_allclose(E, r["energies"], atol=1e-9, rtol=0)
        np.testing.assert_array_equal(labels, r["energies"].argmin(1))
        assert int(r["correct"]) == (labels == y).sum()
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        np.save(file, labels)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parents[2] / "data")
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Report completed runs only without replacing the tables.",
    )
    args = parser.parse_args()
    batches = {s: batch_digest(s) for s in SEEDS}
    rows = []
    for ds in SETS:
        x, y, cv = load_data(args.data_dir, ds)
        for seed in SEEDS:
            with np.load(checkpoint(ds, seed, None)) as ref:
                initial = str(ref["initial_sha256"])
                validate(ref, ds, seed, None, cv, initial, batches[seed])
                exact = score(checkpoint(ds, seed, None), ref, x, y, cv, args.cache)
            for shots in (*BUDGETS, None):
                path = checkpoint(ds, seed, shots)
                if args.partial and not path.exists():
                    continue
                if shots is None:
                    labels = exact
                else:
                    with np.load(path) as r:
                        validate(r, ds, seed, shots, cv, initial, batches[seed])
                        labels = score(path, r, x, y, cv, args.cache)
                row = paired_row(ds, seed, shots, y, exact, labels)
                rows.append(row)
                print(
                    ds,
                    seed,
                    shots if shots else "exact",
                    row["correct"],
                    row["difference_pp"],
                    row["disagreements"],
                    flush=True,
                )
    if not args.partial:
        summary = aggregate(rows)
        write_table(HERE / "runs.csv", rows)
        write_table(HERE / "summary.csv", summary)


if __name__ == "__main__":
    main()
