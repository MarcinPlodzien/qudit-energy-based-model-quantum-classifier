"""Recompute both readouts from each set of trained coefficients on the 10k test set."""

from pathlib import Path
import sys
import csv
import hashlib

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from train import repo, BORN, load_dataset, init_parameters, flat, get_class_vectors

sys.path.insert(0, str(repo / "scripts"))
from check_results import recompute
from qudit_classifier.operators import operators_from_coefficients
import numpy as np
import jax

dims = (2, 3, 4, 6, 8, 16, 32)
full = []
for name in ["mnist", "fashion"]:
    data = load_dataset(name, repo / "data", 20000, 10000)
    cv = get_class_vectors(data.train_classes, 10, 2.0)
    scale = float(np.concatenate([data.train, cv[data.train_classes]], axis=1).std())
    for d in dims:
        for seed in range(3 if d == 8 else 1):
            stem = f"{name}_d{d}_energy_gradients_from_{BORN}_seed{seed}_steps4000.npz"
            src = (here.parent if (d, seed) == (8, 0) else here) / "results" / stem
            if not src.exists() and "--partial" in sys.argv:
                continue
            r = np.load(src)
            # A matching seed alone does not establish a paired comparison.
            # Replay initialization and every batch before scoring this run.
            initial = init_parameters(jax.random.PRNGKey(seed), 784, 10, d, scale)
            assert hashlib.sha256(flat(initial).tobytes()).hexdigest() == str(r["initial_sha256"])
            rng = np.random.default_rng(seed)
            h = hashlib.sha256()
            for step in range(4000):
                h.update(rng.choice(20000, 250, replace=False).tobytes())
            assert h.hexdigest() == str(r["batches_sha256"])
            assert (
                str(r["gradient_source"]) == BORN
                and not r["shots_per_basis"]
                and np.array_equal(cv, r["cv"])
            )
            assert (
                np.array_equal(r["history"][:, 0], np.arange(1, 4001))
                and np.isfinite(r["history"][:, 1]).all()
            )
            assert np.all(np.isin([1, 1001, 2001, 3001, 4000], r["checks"][:, 0]))
            assert r["checks"][:, 2].max() < 1e-8
            f = here / "predictions" / stem
            f.parent.mkdir(exist_ok=True)
            key = hashlib.sha256(src.read_bytes()).hexdigest()
            # Cache by checkpoint bytes. A new endpoint needs a new evaluation.
            reuse = False
            if f.exists():
                with np.load(f) as previous:
                    reuse = str(previous["sha256"]) == key
            if not reuse:
                Z = np.asarray(operators_from_coefficients(np.vstack([r["w"], r["v"]])))
                E, q, T = recompute(Z[:-10], Z[-10:], r["cv"], data.test)
                assert E.shape == (10000, 10) and (T - E).min() > -1e-9
                # A common offset cancels when comparing candidate energies.
                # Test both the identity and the argmin in case of near ties.
                check = -q @ r["cv"].T + 0.5 * (r["cv"] ** 2).sum(1)
                assert np.max(abs((T - T[:, 0:1]) - (check - check[:, 0:1]))) < 1e-9
                assert np.array_equal(T.argmin(1), check.argmin(1))
                if "energies" in r:
                    assert np.max(abs(E - r["energies"])) < 1e-9
                temp = f.with_suffix(".partial")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, energy=E, common=T, expectations=q, sha256=key)
                temp.replace(f)
            pred = np.load(f)
            assert str(pred["sha256"]) == key
            e = pred["energy"].argmin(1)
            m = pred["common"].argmin(1)
            row = [
                name,
                d,
                seed,
                "energy",
                BORN,
                (e == data.test_classes).sum(),
                (m == data.test_classes).sum(),
                (e != m).sum(),
                r["checks"][:, 2].max(),
            ]
            full.append(row)
            print(*row)
if len(full) == 18:
    with (here / "summary.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            "dataset d seed training source energy_correct measurement_correct disagreements max_abs_gradient_error".split()
        )
        writer.writerows(full)
else:
    print("interim", len(full), "of 18")
