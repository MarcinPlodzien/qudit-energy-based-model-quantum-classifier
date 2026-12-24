"""Recluster the stored trajectories and check stationarity and curvature once per distinct end point."""

import csv
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from check_energy_landscape import response, largest_chi, spectrum


def clusters(z):
    """Match the first representative within 1e-4 root-mean-square displacement."""
    ids, centres = [], []
    for x in z:
        j = next(
            (k for k, c in enumerate(centres) if np.linalg.norm(x - c) < np.sqrt(len(x)) * 1.0e-4),
            len(centres),
        )
        if j == len(centres):
            centres.append(x)
        ids.append(j)
    return np.array(ids), np.asarray(centres)


rdir = root / "results"
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    [
        "dataset",
        "objective",
        "d",
        "Ntest",
        "Nrandom",
        "centres",
        "new_centres",
        "new_starts",
        "max_gradient_norm",
        "max_chi",
        "test_centres_by_class",
        "end_true_fraction",
        "fixed_image_one_end_fraction",
        "fixed_image_agrees_fraction",
    ]
)
for d in [2, 3, 4, 6, 8, 16, 32]:
    for row in csv.DictReader(open(rdir / f"energy_descent_d{d}.csv")):
        ds, loss = row["dataset"], row["loss"]
        name = f"{ds}_d{d}_{loss}"
        with np.load(rdir / (name + "_seed0.npz")) as x:
            Z = np.concatenate([x["pixel_operators"], x["class_operators"]]).astype(complex)
            V = x["class_vectors"].astype(float)
        S = (Z @ Z).sum(axis=0) / 2
        with np.load(rdir / ("energy_descent_" + name + ".npz")) as s:
            ends, random = s["ends"], s["random_ends"]
            ids, reps = clusters(np.vstack([ends, random]))
            n = len(ends)
            np.testing.assert_array_equal(ids[:n], s["cluster"])
            m = ids[:n].max() + 1
            q = np.sum(ids[n:] >= m)
            assert m == int(row["joint_distinct_ends"]) and len(reps) - m == int(
                row["random_starts_new_minima"]
            )
            assert np.isclose(
                1 - q / len(random), float(row["random_starts_ending_in_a_minimum_of_the_images"])
            )
            labels = np.linalg.norm(ends[:, None, -10:] - V, axis=-1).argmin(axis=1)
            np.testing.assert_array_equal(labels, s["class_of_end_class_vector"])
            np.testing.assert_array_equal(labels, s["readout_end"])
            acc = (labels == s["true_classes"]).mean()
            assert np.isclose(acc, float(row["end_class_vector_points_to_true_class"]))
            assert (s["energy_drop"] > 0).all()
        grad = []
        chi = []
        classes = []
        for i, z in enumerate(reps):
            _, mean, R, gap = response(Z, S, z)
            grad.append(np.linalg.norm(z - mean))
            chi.append(largest_chi(R))
            assert gap > 0
            if i < m:
                cl = int(np.argmin([spectrum(Z, S, np.r_[z[:-10], v])[0][0] for v in V]))
                assert (labels[ids[:n] == i] == cl).all()
                classes.append(cl)
        assert max(grad) < 1e-8 and max(chi) < 1, (name, max(grad), max(chi))
        out.writerow(
            [
                ds,
                loss,
                d,
                n,
                len(random),
                m,
                len(reps) - m,
                q,
                max(grad),
                max(chi),
                " ".join(map(str, np.bincount(classes, minlength=10))),
                acc,
                row["fixed_image_single_end"],
                row["fixed_image_end_agrees_with_energy_readout"],
            ]
        )
