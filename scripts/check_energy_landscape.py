"""Curvature of the energy E(x, y) of the trained classifier: minima or saddle points.

The energy is the lowest eigenvalue of the data Hamiltonian H_D(x, y), written in the joint form
H(z) = 1/2 sum_a (Z_a - z_a)^2 for the joint vector z = (x, y) with N = L^2 + K entries.
Z (L^2 + K, d, d): joint operators Z_a of the paper, the pixel operators X_ij first (a = (i-1)L + j), then the class
operators Y_k (a = L^2 + k).
The gradient of the energy is dE/dz_a = z_a - <Z_a> (Hellmann-Feynman) and its Hessian is

    d^2E / dz_a dz_b = delta_ab - chi_ab,
    chi_ab = 2 Re sum_{m>=1} <psi_0|Z_a|psi_m><psi_m|Z_b|psi_0> / (E_m - E_0),

with chi positive semidefinite of rank at most 2(d-1). A stationary point is a minimum when all eigenvalues of chi
are below one and a saddle point when some exceed one. The script evaluates, with NumPy in double precision,

  1. the gradient and the Hessian at the points the classifier uses, (x, y^(k)) for every class k, on the whole
     joint space and on the class vector alone (image fixed);
  2. the stationary points of E(x, y) in the class vector at fixed image, found by Newton iteration from every
     y^(k) and from y = 0, with the sign of their Hessian;
  3. the stationary point of E in the whole joint space reached by Newton iteration from (x, y^(k_true)).

Reads   results/<dataset>_d<d>_<loss>_seed<seed>.npz and data/<dataset>.npz
Writes  results/energy_landscape.csv (one row per run) and prints the same numbers.
Run:    python scripts/check_energy_landscape.py [--d 8] [--images 300]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILES = {"mnist": "mnist.npz", "fashion": "fashion_mnist.npz"}


def spectrum(Z, S, z):
    """Eigenvalues and eigenvectors of H(z), with S = 1/2 sum_a Z_a^2."""
    H = S - np.tensordot(z, Z, axes=1) + 0.5 * (z @ z) * np.eye(Z.shape[-1])
    return np.linalg.eigh(H)


def response(Z, S, z):
    """Energy, expectation values <Z_a> and the real factor R with chi = R R^T, at the point z."""
    energies, states = spectrum(Z, S, z)
    psi0, excited = states[:, 0], states[:, 1:]
    zbar = np.einsum("i,aij,j->a", psi0.conj(), Z, psi0).real
    M = np.einsum("i,aij,jm->am", psi0.conj(), Z, excited) / np.sqrt(energies[1:] - energies[0])
    return (
        energies[0],
        zbar,
        np.sqrt(2) * np.concatenate([M.real, M.imag], axis=1),
        energies[1] - energies[0],
    )


def largest_chi(R):
    """Largest eigenvalue of chi = R R^T (from the small Gram matrix)."""
    return np.linalg.eigvalsh(R.T @ R)[-1]


def newton(Z, S, z, free, steps=200, tolerance=1e-10):
    """Stationary point of E in the coordinates `free` (boolean mask), the others fixed. Returns z, |gradient|,
    largest eigenvalue of chi restricted to the free coordinates, and whether it converged."""
    z = z.copy()
    for _ in range(steps):
        _, zbar, R, _ = response(Z, S, z)
        g = (z - zbar)[free]
        if np.linalg.norm(g) < tolerance:
            break
        Rf = R[free]
        hessian = np.eye(free.sum()) - Rf @ Rf.T
        step = np.linalg.lstsq(hessian, g, rcond=None)[0]
        norm = np.linalg.norm(step)
        z[free] -= step * min(1.0, 2.0 / norm)  # damped where the Hessian is nearly singular
    _, zbar, R, _ = response(Z, S, z)
    return (
        z,
        np.linalg.norm((z - zbar)[free]),
        largest_chi(R[free]),
        np.linalg.norm((z - zbar)[free]) < 1e-7,
    )


def finite_difference_check(Z, S, z, rng):
    """Largest deviation of delta - chi from the second difference of the energy along random directions."""
    _, _, R, _ = response(Z, S, z)
    worst, h = 0.0, 1e-4
    for _ in range(5):
        u = rng.normal(size=z.size)
        u /= np.linalg.norm(u)
        e = [spectrum(Z, S, z + sign * h * u)[0][0] for sign in (-1, 0, 1)]
        worst = max(worst, abs((e[0] - 2 * e[1] + e[2]) / h**2 - (1.0 - np.sum((R.T @ u) ** 2))))
    return worst


def analyse(dataset, loss, d, seed, n_images, rng):
    run = np.load(ROOT / "results" / f"{dataset}_d{d}_{loss}_seed{seed}.npz")
    Z = np.concatenate([run["pixel_operators"], run["class_operators"]]).astype(np.complex128)
    class_vectors = run["class_vectors"].astype(float)
    K = class_vectors.shape[0]
    num_pixels = Z.shape[0] - K
    with np.load(ROOT / "data" / FILES[dataset]) as f:
        images = f["test_images"][:n_images].reshape(n_images, -1) / 255.0 - run["mean_image"]
        classes = f["test_classes"][:n_images].astype(int)
    S = 0.5 * np.einsum("aij,ajk->ik", Z, Z)
    class_vector = np.zeros(num_pixels + K, bool)  # mask of the entries of z that hold y
    class_vector[num_pixels:] = True
    everything = np.ones(num_pixels + K, bool)
    out = dict(
        dataset=dataset,
        loss=loss,
        d=d,
        seed=seed,
        images=n_images,
        finite_difference_error=finite_difference_check(
            Z, S, np.r_[images[0], class_vectors[classes[0]]], rng
        ),
    )
    grad_class_vector, grad_image, chi_joint, chi_class_vector = [], [], [], []
    minima_counts, saddle_counts, minimum_is_true = [], [], []
    joint_converged, joint_minimum, joint_shift_image, joint_class = [], [], [], []
    for image, true in zip(images, classes):
        energies = []
        for k in range(K):
            z = np.r_[image, class_vectors[k]]
            e, zbar, R, _ = response(Z, S, z)
            energies.append(e)
            if k == true:
                grad_class_vector.append(np.linalg.norm((z - zbar)[num_pixels:]))
                grad_image.append(np.linalg.norm((z - zbar)[:num_pixels]))
            chi_joint.append(largest_chi(R))
            chi_class_vector.append(largest_chi(R[num_pixels:]))
        # stationary points of the energy in the class vector, image fixed
        found = []
        for start in list(class_vectors) + [np.zeros(K)]:
            z, g, chi, ok = newton(Z, S, np.r_[image, start], class_vector)
            if ok and not any(np.linalg.norm(z[num_pixels:] - other[0]) < 1e-5 for other in found):
                found.append((z[num_pixels:], chi))
        minima = [y for y, chi in found if chi < 1]
        minima_counts.append(len(minima))
        saddle_counts.append(len(found) - len(minima))
        if minima:
            lowest = min(minima, key=lambda y: spectrum(Z, S, np.r_[image, y])[0][0])
            minimum_is_true.append(int(np.argmax(lowest)) == true)
        # stationary point in the whole joint space from the image with the class vector of its true class
        z, g, chi, ok = newton(Z, S, np.r_[image, class_vectors[true]], everything)
        joint_converged.append(ok)
        if ok:
            joint_minimum.append(chi < 1)
            joint_shift_image.append(np.linalg.norm(z[:num_pixels] - image) / np.linalg.norm(image))
            joint_class.append(int(np.argmax(z[num_pixels:])) == true)
    out.update(
        gradient_class_vector_true_median=np.median(grad_class_vector),
        gradient_image_true_median=np.median(grad_image),
        chi_joint_max_median=np.median(chi_joint),
        chi_joint_max_largest=np.max(chi_joint),
        fraction_points_joint_negative_curvature=np.mean(np.array(chi_joint) > 1),
        chi_class_vector_max_median=np.median(chi_class_vector),
        chi_class_vector_max_largest=np.max(chi_class_vector),
        fraction_points_class_vector_negative_curvature=np.mean(np.array(chi_class_vector) > 1),
        class_vector_minima_per_image_mean=np.mean(minima_counts),
        class_vector_minima_per_image_max=np.max(minima_counts),
        class_vector_saddles_per_image_mean=np.mean(saddle_counts),
        fraction_images_single_class_vector_minimum=np.mean(np.array(minima_counts) == 1),
        fraction_lowest_class_vector_minimum_at_true_class=(
            np.mean(minimum_is_true) if minimum_is_true else np.nan
        ),
        joint_newton_converged=np.mean(joint_converged),
        joint_stationary_is_minimum=np.mean(joint_minimum) if joint_minimum else np.nan,
        joint_stationary_image_shift_median=(
            np.median(joint_shift_image) if joint_shift_image else np.nan
        ),
        joint_stationary_keeps_class=np.mean(joint_class) if joint_class else np.nan,
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--d", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--images", type=int, default=300)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for dataset in ("mnist", "fashion"):
        for loss in ("energy", "measurement"):
            if not (ROOT / "results" / f"{dataset}_d{args.d}_{loss}_seed{args.seed}.npz").exists():
                continue
            row = analyse(dataset, loss, args.d, args.seed, args.images, rng)
            rows.append(row)
            print(
                f"\n{row['dataset']}, trained on the {row['loss']} loss, d = {row['d']}, {row['images']} test images"
            )
            for key, value in list(row.items())[5:]:
                print(f"  {key:56s} {value:.4g}", flush=True)
    path = ROOT / "results" / "energy_landscape.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
