"""Steepest descent on the energy E(x, y) of the trained classifier, started at the data points.

Names as in the paper: Z (L^2 + K, d, d) are the joint operators Z_a, the pixel operators X_ij first
(a = (i-1)L + j), then the class operators Y_k (a = L^2 + k); z = (x, y) is the joint vector of an image x and a
class vector y; class_vectors (K, K) has the rows y^(k) = kappa (e_k - f).

The energy is the lowest eigenvalue of the data Hamiltonian H_D(x, y) = H(z) = 1/2 sum_a (Z_a - z_a)^2. Its gradient is dE/dz_a = z_a - <Z_a>, so one step of steepest
descent with step eta is z <- (1 - eta) z + eta <Z>, and a stationary point is a vector equal to the expectation
values of the operators in its own ground state. The Hessian is delta_ab - chi_ab with chi positive semidefinite,
so a stationary point is a minimum when the largest eigenvalue of chi is below one.

Two descents are followed for every test image x with true class k, in double precision with NumPy:

  joint         all of z free, from (x, y^(k)): where does a data point go when nothing is held fixed;
  class vector  the image held fixed and only y free, from y^(k') for every class k': where does the class
                vector go for a given image.

A third set of descents starts from random joint vectors and counts the minima they reach.

Reads   results/<dataset>_d<d>_<loss>_seed<seed>.npz and data/<dataset>.npz
Writes  results/energy_descent_d<d>.csv (one row per run), results/energy_descent_<dataset>_d<d>_<loss>.npz (end
        points, the path of the first images, end points of random starts)
Run:    python scripts/descend_energy_landscape.py [--d 8] [--images 200]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
FILES = {"mnist": "mnist.npz", "fashion": "fashion_mnist.npz"}


class Model:
    def __init__(self, Z):
        self.Z = Z
        self.N, self.d = Z.shape[0], Z.shape[-1]
        self.flat = Z.reshape(self.N, -1)
        self.S = 0.5 * np.einsum("aij,ajk->ik", Z, Z)
        self.eye = np.eye(self.d)

    def spectrum(self, z):
        H = (
            self.S
            - (z.astype(complex) @ self.flat).reshape(self.d, self.d)
            + 0.5 * (z @ z) * self.eye
        )
        return np.linalg.eigh(H)

    def energy(self, z):
        return self.spectrum(z)[0][0]

    def point(self, z, curvature=False):
        """Energy, expectation values <Z_a>, and (optionally) the largest eigenvalue of chi with its eigenvector."""
        w, v = self.spectrum(z)
        psi = v[:, 0]
        zbar = (self.flat @ np.outer(psi.conj(), psi).reshape(-1)).real
        if not curvature:
            return w[0], zbar
        M = np.einsum("i,aij,jm->am", psi.conj(), self.Z, v[:, 1:]) / np.sqrt(w[1:] - w[0])
        R = np.sqrt(2) * np.concatenate([M.real, M.imag], axis=1)
        return w[0], zbar, R


def largest_chi(R):
    """Largest eigenvalue of chi = R R^T and its unit eigenvector."""
    values, vectors = np.linalg.eigh(R.T @ R)
    direction = R @ vectors[:, -1]
    return values[-1], direction / np.linalg.norm(direction)


def descend(model, z, free, tolerance=1e-9, max_time=5000.0, record=False):
    """Steepest descent dz/dt = -(z - <Z>) in the coordinates `free`, integrated with an adaptive Runge-Kutta
    method in intervals of 25 time units until the gradient is below 1e-6 at a point of positive curvature
    (largest eigenvalue of chi below one), and finished there by Newton steps. Returns the end point, the
    descent time, the final gradient norm and, if asked, the path (time, z, energy, gradient norm).
    """
    z = z.copy()
    path, time, norm = [], 0.0, np.inf
    rhs = lambda t, z: -np.where(free, z - model.point(z)[1], 0.0)
    while time < max_time:
        solution = solve_ivp(rhs, (0.0, 25.0), z, method="RK45", rtol=1e-7, atol=1e-9)
        if record:
            for t, point in zip(solution.t[:-1], solution.y.T[:-1]):
                energy, zbar = model.point(point)
                path.append((time + t, point, energy, np.linalg.norm((point - zbar)[free])))
        z, time = solution.y[:, -1], time + 25.0
        _, zbar, R = model.point(z, curvature=True)
        norm = np.linalg.norm((z - zbar)[free])
        if norm < 1e-6 and np.linalg.eigvalsh(R[free].T @ R[free])[-1] < 1 - 1e-6:
            break
    for _ in range(20):  # Newton, (1 - R R^T)^-1 = 1 + R (1 - R^T R)^-1 R^T
        energy, zbar, R = model.point(z, curvature=True)
        g = (z - zbar)[free]
        norm = np.linalg.norm(g)
        R = R[free]
        gram = R.T @ R
        if norm < tolerance or np.linalg.eigvalsh(gram)[-1] >= 1:
            break
        z[free] -= g + R @ np.linalg.solve(np.eye(gram.shape[0]) - gram, R.T @ g)
    if record:
        path.append((time, z.copy(), energy, norm))
    return z, time, norm, path


def cluster(points, tolerance):
    """Index of the cluster of every point (points closer than `tolerance` to the first member of a cluster)."""
    centres, index = [], []
    for p in points:
        for i, c in enumerate(centres):
            if np.linalg.norm(p - c) < tolerance:
                index.append(i)
                break
        else:
            centres.append(p)
            index.append(len(centres) - 1)
    return np.array(index), np.array(centres)


def analyse(dataset, loss, d, seed, n_images, n_paths, n_random):
    run = np.load(ROOT / "results" / f"{dataset}_d{d}_{loss}_seed{seed}.npz")
    X, Y = run["pixel_operators"], run["class_operators"]
    Z = np.concatenate([X, Y]).astype(np.complex128)  # joint operators Z_a: X_ij first, then Y_k
    class_vectors = run["class_vectors"].astype(float)
    K = class_vectors.shape[0]
    num_pixels = Z.shape[0] - K
    with np.load(ROOT / "data" / FILES[dataset]) as f:
        images = f["test_images"][:n_images].reshape(n_images, -1) / 255.0 - run["mean_image"]
        classes = f["test_classes"][:n_images].astype(int)
    model = Model(Z)
    everything = np.ones(num_pixels + K, bool)
    only_class = np.zeros(num_pixels + K, bool)
    only_class[num_pixels:] = True
    # kappa f_k from y^(k) = kappa (e_k - f): minus an off-diagonal entry of the matrix of class vectors
    frequency_term = -np.array([class_vectors[(k + 1) % K, k] for k in range(K)])

    def energy_readout(x):
        return int(np.argmin([model.energy(np.r_[x, class_vectors[k]]) for k in range(K)]))

    ends, steps, converged, is_minimum, chi_end, energy_drop, shift, overlap = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    readout_start, readout_end, class_of_y_end, paths = [], [], [], []
    single_end, end_spread, end_class, start_chi = [], [], [], []
    for n, (x, true) in enumerate(zip(images, classes)):
        z0 = np.r_[x, class_vectors[true]]
        e0, _, R0 = model.point(z0, curvature=True)
        start_chi.append(largest_chi(R0)[0])
        z, n_steps, norm, path = descend(model, z0, everything, record=n < n_paths)
        e1, _, R1 = model.point(z, curvature=True)
        chi = largest_chi(R1)[0]
        ends.append(z)
        steps.append(n_steps)
        converged.append(norm < 1e-8)
        is_minimum.append(chi < 1)
        chi_end.append(chi)
        energy_drop.append(e0 - e1)
        shift.append(np.linalg.norm(z[:num_pixels] - x) / np.linalg.norm(x))
        overlap.append(z[:num_pixels] @ x / (np.linalg.norm(z[:num_pixels]) * np.linalg.norm(x)))
        readout_start.append(energy_readout(x))
        readout_end.append(energy_readout(z[:num_pixels]))
        class_of_y_end.append(int(np.argmax(z[num_pixels:] + frequency_term)))
        if path:
            paths.append(path)
        # image fixed, class vector free, from every class vector
        y_ends = np.array(
            [
                descend(model, np.r_[x, class_vectors[k]], only_class)[0][num_pixels:]
                for k in range(K)
            ]
        )
        spread = np.abs(y_ends - y_ends[0]).max()
        end_spread.append(spread)
        single_end.append(spread < 1e-5)
        end_class.append(int(np.argmax(y_ends[true] + frequency_term)))
        if (n + 1) % 50 == 0:
            print(f"  {dataset} {loss}: {n + 1} images", flush=True)
    # random starts: every pixel drawn from a normal distribution with the mean and spread of that pixel over the
    # test images, and a class vector with independent standard normal entries
    rng = np.random.default_rng(0)
    random_ends = np.array(
        [
            descend(
                model,
                np.r_[
                    images.mean(0) + images.std(0) * rng.normal(size=num_pixels), rng.normal(size=K)
                ],
                everything,
            )[0]
            for _ in range(n_random)
        ]
    )
    ends = np.array(ends)
    readout_start, readout_end = np.array(readout_start), np.array(readout_end)
    class_of_y_end, end_class = np.array(class_of_y_end), np.array(end_class)
    index, centres = cluster(ends, 1e-4 * np.sqrt(num_pixels + K))
    counts = np.bincount(index)
    random_index = cluster(np.concatenate([centres, random_ends]), 1e-4 * np.sqrt(num_pixels + K))[
        0
    ][len(centres) :]
    np.savez_compressed(
        ROOT / "results" / f"energy_descent_{dataset}_d{d}_{loss}.npz",
        random_ends=random_ends,
        start_images=images,
        true_classes=classes,
        class_vectors=class_vectors,
        mean_image=run["mean_image"],
        ends=ends,
        cluster=index,
        steps=np.array(steps),
        energy_drop=np.array(energy_drop),
        shift=np.array(shift),
        readout_start=readout_start,
        readout_end=readout_end,
        class_of_end_class_vector=class_of_y_end,
        **{
            f"path{i}_{name}": np.array([p[j] for p in path])
            for i, path in enumerate(paths)
            for j, name in enumerate(("time", "z", "energy", "gradient"))
        },
    )
    return dict(
        dataset=dataset,
        loss=loss,
        d=d,
        seed=seed,
        images=n_images,
        start_largest_chi_median=np.median(start_chi),
        joint_converged=np.mean(converged),
        joint_time_median=np.median(steps),
        joint_time_max=np.max(steps),
        joint_end_is_minimum=np.mean(is_minimum),
        joint_end_largest_chi_max=np.max(chi_end),
        joint_energy_drop_median=np.median(energy_drop),
        joint_image_shift_median=np.median(shift),
        joint_image_overlap_median=np.median(overlap),
        joint_distinct_ends=len(centres),
        joint_largest_end_share=counts.max() / n_images,
        joint_ends_with_one_image=np.sum(counts == 1),
        random_starts=n_random,
        random_starts_ending_in_a_minimum_of_the_images=np.mean(random_index < len(centres)),
        random_starts_new_minima=len(set(random_index[random_index >= len(centres)])),
        start_energy_readout_correct=np.mean(readout_start == classes),
        end_image_energy_readout_is_true_class=np.mean(readout_end == classes),
        end_image_energy_readout_unchanged=np.mean(readout_end == readout_start),
        end_class_vector_points_to_true_class=np.mean(class_of_y_end == classes),
        end_class_vector_agrees_with_readout_of_end_image=np.mean(class_of_y_end == readout_end),
        fixed_image_single_end=np.mean(single_end),
        fixed_image_end_spread_max=np.max(end_spread),
        fixed_image_end_points_to_true_class=np.mean(end_class == classes),
        fixed_image_end_agrees_with_energy_readout=np.mean(end_class == readout_start),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--d", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--images", type=int, default=200)
    parser.add_argument(
        "--paths", type=int, default=12, help="number of images whose joint path is stored"
    )
    parser.add_argument("--random", type=int, default=200, help="number of random starting points")
    parser.add_argument("--dataset", choices=("mnist", "fashion"), help="only this data set")
    parser.add_argument("--loss", choices=("energy", "measurement"), help="only this training")
    args = parser.parse_args()
    rows = []
    for dataset in (args.dataset,) if args.dataset else ("mnist", "fashion"):
        for loss in (args.loss,) if args.loss else ("energy", "measurement"):
            if not (ROOT / "results" / f"{dataset}_d{args.d}_{loss}_seed{args.seed}.npz").exists():
                continue
            row = analyse(dataset, loss, args.d, args.seed, args.images, args.paths, args.random)
            rows.append(row)
            print(
                f"\n{row['dataset']}, trained on the {row['loss']} loss, d = {row['d']}, {row['images']} test images"
            )
            for key, value in list(row.items())[5:]:
                print(f"  {key:52s} {value:.4g}", flush=True)
    part = "".join(f"_{name}" for name in (args.dataset, args.loss) if name)
    path = ROOT / "results" / f"energy_descent_d{args.d}{part}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
