"""Export a compact record and a separate ZIP of the 90 completed CPU runs.

Run this after full evaluation in a working copy. The release manifest uses
the original NPZ bytes and relative paths. Repeating training can produce
different byte digests even when every predicted class is identical.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
G = Path("experiments/gradients")
S = G / "sweep"
F = Path("experiments/fashion64")
TABLE = ROOT / "results/run_manifest.csv"
sys.path.insert(0, str(ROOT / G / "shots"))
from study import BORN, BUDGETS, COUNTS, SEEDS, checkpoint


def digest(path):
    """Stream large files so the archive can be verified on a laptop."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory():
    """Enumerate the paper settings, excluding partial and exploratory runs."""
    for ds in ["mnist", "fashion"]:
        for d in [2, 3, 4, 6, 8, 16, 32, 64]:
            for seed in range(3 if d == 8 or (ds == "fashion" and d == 64) else 1):
                extra = d == 64 and seed > 0
                folder = F if extra else Path(".")
                for loss in ["energy", "measurement"]:
                    yield (
                        "fashion64" if extra else "reference"
                    ), folder / "results" / f"{ds}_d{d}_{loss}_seed{seed}.npz", ds, d, seed, loss, "jax_automatic_differentiation", 0
        for source in [
            "jax_automatic_differentiation",
            "analytic_ground_state_expectations",
            BORN,
            "sampled_measurement_counts",
        ]:
            shots = 100 if source == "sampled_measurement_counts" else 0
            tag = "_shots_per_basis100" if shots else ""
            yield "matched", G / "results" / f"{ds}_d8_energy_gradients_from_{source}{tag}_seed0_steps4000.npz", ds, 8, 0, "energy", source, shots
        for d in [2, 3, 4, 6, 8, 16, 32]:
            for seed in (1, 2) if d == 8 else (0,):
                yield "sweep", S / "results" / f"{ds}_d{d}_energy_gradients_from_{BORN}_seed{seed}_steps4000.npz", ds, d, seed, "energy", BORN, 0

        # Exact references are already present in the two groups above.
        # Only the seed-zero run at 100 shots belongs to both sampled sets.
        for shots in BUDGETS:
            for seed in SEEDS:
                if (shots, seed) == (100, 0):
                    continue
                path = checkpoint(ds, seed, shots).relative_to(ROOT)
                yield "shots", path, ds, 8, seed, "energy", COUNTS, shots


def export(destination):
    """Copy the classifier checkpoints once and retain the new training traces in Git."""
    rows = []
    history = {}
    labels = {}
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_STORED) as archive:
        for group, relative, ds, d, seed, loss, mode, shots in inventory():
            path = ROOT / relative
            with np.load(path) as r:
                assert (
                    str(r["dataset"]) == ds and int(r["steps"]) == 4000 and int(r["seed"]) == seed
                )
                if group in ("matched", "sweep", "shots"):
                    assert str(r["gradient_source"]) == mode and int(r["shots_per_basis"]) == shots
                    history[path.stem + "_history"] = r["history"]
                    history[path.stem + "_checks"] = r["checks"]
                    if group in ("matched", "shots"):
                        labels[path.stem + "_energy"] = r["energies"].argmin(1).astype("uint8")
                    if mode == BORN:
                        with np.load(ROOT / S / "predictions" / path.name) as pred:
                            assert str(pred["sha256"]) == digest(path)
                            for readout, key in [("energy", "energy"), ("measurement", "common")]:
                                name = path.stem + "_" + readout
                                y = pred[key].argmin(1).astype("uint8")
                                if name in labels:
                                    np.testing.assert_array_equal(labels[name], y)
                                labels[name] = y
                else:
                    assert int(r["d"]) == d and str(r["loss"]) == loss
            rows.append(
                dict(
                    group=group,
                    dataset=ds,
                    d=d,
                    seed=seed,
                    loss=loss,
                    gradient_source=mode,
                    shots_per_basis=shots,
                    steps=4000,
                    path=relative.as_posix(),
                    sha256=digest(path),
                )
            )
            archive.write(path, relative.as_posix())
    assert len(rows) == 90 and len(labels) == 64 and len(history) == 92
    with TABLE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, data in [("predictions", labels), ("history", history)]:
        np.savez_compressed(ROOT / "results/gradients" / (name + ".npz"), **data)


def verify(destination):
    """Check all member names, sizes via the ZIP reader, CRCs and SHA-256 digests."""
    with TABLE.open() as stream:
        hashes = {r["path"]: r["sha256"] for r in csv.DictReader(stream)}
    with zipfile.ZipFile(destination) as archive:
        assert len(archive.namelist()) == len(hashes) == 90 and set(archive.namelist()) == set(
            hashes
        )
        for name, value in hashes.items():
            with archive.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != value:
                    raise ValueError(f"Different checkpoint bytes in {name}")
    print("Verified 90 checkpoints in", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--create",
        action="store_true",
        help="Replace compact summaries from completed runs and create a new archive.",
    )
    args = parser.parse_args()
    if args.create:
        export(args.archive)
    verify(args.archive)
