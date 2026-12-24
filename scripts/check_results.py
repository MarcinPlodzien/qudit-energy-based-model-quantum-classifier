"""Check every stored run independently of JAX and Quimera.jax, and evaluate it on the remaining test images.

For each results/<dataset>_d<d>_<loss>_seed<seed>.npz the script recomputes, with NumPy in double precision and
from the stored operators alone, the class energies E_k(x), the class expectations ybar_k in the class-free state
psi_∅ (ground state of H_D(x, 0)) and the single-state energies Etilde_k = <psi_∅|H_D(x, y^(k))|psi_∅> on all 10 000
test images. On the first n_test images, which the
training script evaluated in single precision, it compares the scores with the stored ones, counts the predictions
that change, and requires every change to be a near tie. On the remaining images it gives the accuracy of both
readouts on data that no run has seen.

Output
  results/checks.csv                 one row per run: accuracies on both test subsets, numbers of changed
                                     predictions, largest deviations of the stored scores
  results/predictions/<run>.npz      classes and both predictions on all 10 000 test images
                                     (stored first subset, double precision on the remainder)

The stored coefficient vectors are compared with the stored operators in the joint form.
Z (L^2 + K, d, d): joint operators Z_a of the paper, the pixel operators X_ij first (a = (i-1)L + j), then the class
operators Y_k (a = L^2 + k).

Run:  nice -n 10 python scripts/check_results.py
"""

import argparse
import csv
from pathlib import Path

import numpy as np

# Make the local implementation available for direct command-line use.
import sys
from pathlib import Path as _Path

_root = _Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_root / "src"), str(_root / "vendor")]
from qudit_classifier.datasets import load_dataset
from qudit_classifier.model import get_class_vectors
from qudit_classifier.operators import gell_mann_matrices
from repository_paths import DATA, RESULTS

NEAR_TIE = 5e-3


def recompute(X, Y, class_vectors, images, chunk=100):
    """Class energies (n, K), class expectations (n, K) and single-state energies (n, K) in double precision, for
    pixel operators X (L^2, d, d), class operators Y (K, d, d) and the class vectors y^(k) as rows (K, K).
    """
    d, eye = X.shape[-1], np.eye(X.shape[-1])
    square_x, square_y = (X @ X).sum(0) / 2, (Y @ Y).sum(0) / 2
    shifted = Y[None] - class_vectors[:, :, None, None] * eye
    class_hamiltonian = (shifted @ shifted).sum(1) / 2  # H_C(y^(k)), (K, d, d)
    energies, expectations, single_state = [], [], []
    for start in range(0, len(images), chunk):
        x = images[start : start + chunk].astype(float)
        image_hamiltonian = (
            square_x
            - (x @ X.reshape(len(X), -1)).reshape(-1, d, d)
            + (x * x).sum(1)[:, None, None] * eye / 2
        )  # H_X(x), (B, d, d)
        psi_free = np.linalg.eigh(image_hamiltonian + square_y)[1][
            :, :, 0
        ]  # ground state of H_D(x, 0)
        class_hamiltonians = (
            image_hamiltonian[:, None] + class_hamiltonian[None]
        )  # H_k(x), (B, K, d, d)
        energies.append(np.linalg.eigvalsh(class_hamiltonians)[:, :, 0])
        expectations.append(
            np.einsum("bi,aij,bj->ba", psi_free.conj(), Y, psi_free, optimize=True).real
        )
        single_state.append(
            np.einsum(
                "bi,bkij,bj->bk", psi_free.conj(), class_hamiltonians, psi_free, optimize=True
            ).real
        )
    return np.vstack(energies), np.vstack(expectations), np.vstack(single_state)


def check(path, data):
    with np.load(path) as run:
        n = int(run["n_test"])
        X, Y = run["pixel_operators"].astype(complex), run["class_operators"].astype(complex)
        Z, class_vectors = np.concatenate([X, Y]), run["class_vectors"].astype(float)
        np.testing.assert_array_equal(Z, Z.conj().swapaxes(1, 2))
        np.testing.assert_array_equal(run["mean_image"], data.mean)
        np.testing.assert_array_equal(run["test_classes"], data.test_classes[:n])
        np.testing.assert_array_equal(
            run["class_vectors"],
            get_class_vectors(data.train_classes, len(class_vectors), float(run["kappa"])),
        )
        assert (
            int(run["history"][-1, 0]) == int(run["steps"]) - 1
            and np.isfinite(run["history"]).all()
        )
        # The stored operators are the Gell-Mann expansions of the stored trained coefficient vectors.
        coefficients = np.concatenate(
            [run["pixel_coefficients"], run["class_coefficients"]]
        ).astype(float)
        basis = np.concatenate([np.eye(Z.shape[-1])[None], gell_mann_matrices(Z.shape[-1])])
        np.testing.assert_allclose(
            np.einsum("am,mij->aij", coefficients, basis, optimize=True), Z, atol=2e-6
        )
        energies, expectations, single_state = recompute(X, Y, class_vectors, data.test)
        assert (single_state - energies).min() > -1e-9  # the energy lowering is >= 0
        row = dict(
            run=path.stem,
            dataset=str(run["dataset"]),
            d=int(run["d"]),
            loss=str(run["loss"]),
            seed=int(run["seed"]),
            gamma=float(run["gamma"]),
            seconds=round(float(run["seconds"])),
        )
        predictions = {
            "energy": energies.argmin(1),
            "measurement": single_state.argmin(1),
            "largest_expectation": expectations.argmax(1),
        }
        stored = {
            "energy": run["test_energy_prediction"],
            "measurement": run["test_measurement_prediction"],
        }
        for name, scores, saved in (
            ("energy", energies, run["test_class_energies"]),
            ("measurement", expectations, run["test_class_expectations"]),
            ("single_state", single_state, run["test_single_state_energies"]),
        ):
            row[f"{name}_max_deviation"] = float(np.abs(scores[:n] - saved).max())
        for name in ("energy", "measurement"):
            changed = np.flatnonzero(predictions[name][:n] != stored[name])
            row[f"{name}_changed"] = len(changed)
            ordered = np.sort(
                energies[changed] if name == "energy" else single_state[changed], axis=1
            )
            assert len(changed) == 0 or (ordered[:, 1] - ordered[:, 0]).max() < NEAR_TIE, (
                path.stem,
                name,
            )
            # The reported predictions on the first n images are the stored single-precision ones.
            predictions[name][:n] = stored[name]
        classes = data.test_classes
        for name in ("energy", "measurement"):
            row[f"{name}_accuracy_first"] = float(np.mean(predictions[name][:n] == classes[:n]))
            row[f"{name}_accuracy_remaining"] = float(np.mean(predictions[name][n:] == classes[n:]))
        row["largest_expectation_differs_from_measurement"] = int(
            np.sum(predictions["largest_expectation"][:n] != stored["measurement"])
        )
        row["readouts_agree_first"] = float(np.mean(stored["energy"] == stored["measurement"]))
        return row, dict(
            classes=classes, energy=predictions["energy"], measurement=predictions["measurement"]
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=RESULTS)
    results = parser.parse_args().results
    rows, cache = [], {}
    (results / "predictions").mkdir(exist_ok=True)
    for path in sorted(results.glob("*_seed*.npz")):
        with np.load(path) as run:
            key = (str(run["dataset"]), int(run["n_train"]))
        if key not in cache:
            cache[key] = load_dataset(key[0], DATA, key[1], None)
        row, predictions = check(path, cache[key])
        rows.append(row)
        np.savez_compressed(results / "predictions" / path.name, **predictions)
        print(
            row["run"],
            f"energy {row['energy_accuracy_first']:.4f} {row['energy_accuracy_remaining']:.4f}",
            f"measurement {row['measurement_accuracy_first']:.4f} {row['measurement_accuracy_remaining']:.4f}",
            f"changed {row['energy_changed']} {row['measurement_changed']}",
            flush=True,
        )
    if not rows:
        raise FileNotFoundError(f"no runs in {results}")
    with (results / "checks.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
