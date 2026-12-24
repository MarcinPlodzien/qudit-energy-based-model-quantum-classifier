"""Recompute all test predictions and check pairing and gradient differences."""

from pathlib import Path
import os
import hashlib
import csv

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

root = Path(__file__).resolve().parent
repo = root.parents[1]


from numpy_energy import H, matrices

rows = []
rng = np.random.default_rng(0)
batches = hashlib.sha256()
for _ in range(4000):
    batches.update(rng.choice(20000, 250, replace=False).tobytes())
for dataset in ("mnist", "fashion"):
    data = np.load(repo / "data" / ("mnist.npz" if dataset == "mnist" else "fashion_mnist.npz"))
    train = data["train_images"][:20000].reshape(-1, 784).astype("f") / 255
    x = (data["test_images"].reshape(-1, 784).astype("f") / 255 - train.mean(0)).astype(float)
    y = data["test_classes"].ravel()
    f = np.eye(10, dtype="f")[data["train_classes"][:20000].ravel()].mean(0)
    cv = 2 * (np.eye(10, dtype="f") - f)
    src = root / "results"
    # Select only the four paper settings, even if extra shot budgets exist.
    paths = sorted(
        src / (dataset + "_d8_energy_gradients_from_" + tag + "_seed0_steps4000.npz")
        for tag in [
            "analytic_ground_state_expectations",
            "exact_born_probabilities",
            "jax_automatic_differentiation",
            "sampled_measurement_counts_shots_per_basis100",
        ]
    )
    assert len(paths) == 4
    ref = np.load(next(p for p in paths if "_jax_" in p.name))
    for p in paths:
        d = np.load(p)
        method = str(d["gradient_source"])
        assert method in p.name and str(d["initial_sha256"]) == str(ref["initial_sha256"])
        assert str(d["batches_sha256"]) == batches.hexdigest() and np.array_equal(d["cv"], cv)
        assert (
            np.array_equal(d["history"][:, 0], np.arange(1, 4001))
            and np.isfinite(d["history"][:, 1]).all()
        )
        checks = d["checks"]
        assert np.array_equal(checks[:, 0], [*range(1, 4000, 200), 4000])
        if "automatic" not in method:
            assert d["history"][:, 2].min() > 0
        Hc = H(cv.astype(float), matrices(d["v"]))
        X = matrices(d["w"])
        E = np.concatenate(
            [np.linalg.eigvalsh(H(u, X)[:, None] + Hc[None])[..., 0] for u in np.split(x, 40)]
        )
        delta = np.max(abs(E - d["energies"]))
        pred = E.argmin(1)
        assert delta < 1e-10 and np.array_equal(pred, d["energies"].argmin(1))
        correct = np.sum(pred == y)
        assert correct == int(d["correct"])
        different = int(np.sum(pred != ref["energies"].argmin(1)))
        drift = abs(d["history"][:, 1] - ref["history"][:, 1]).max()
        par = max(abs(d[k] - ref[k]).max() for k in ("w", "v", "log_gamma"))
        if "sampled" not in method:
            assert different == 0 and drift < 1e-8 and par < 1e-8 and checks[:, 2].max() < 1e-9
        else:
            assert (
                int(d["shots_per_basis"]) == 100
                and int(d["total_sampled_preparations"]) == 15_000_000_000
            )
        row = [
            dataset,
            method,
            int(d["shots_per_basis"]),
            correct,
            correct / 100,
            different,
            checks[:, 2].max(),
            drift,
            par,
            delta,
        ]
        rows.append(row)
        print(*row)
with (root / "summary.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        "dataset source shots correct accuracy_pct disagreements_vs_autodiff max_abs_component_vs_original_jax max_loss_drift_vs_matched_jax max_parameter_difference_vs_matched_jax max_abs_energy_error".split()
    )
    w.writerows(rows)
