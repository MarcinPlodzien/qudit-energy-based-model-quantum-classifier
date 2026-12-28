"""Evaluate the paper's coefficient and scale derivatives in NumPy.

Compare the explicit expressions with the package functions and JAX gradients.

The model of the check is small (random coefficient vectors, d = 5, 6 pixels, 4 classes, double precision), and the
quantities of the package are obtained through the same functions that the training uses (operators_from_parameters,
pixel_and_class_operators, energy_loss, measurement_loss, class_expectations, class_energies), differentiated by JAX.

The formulas with the joint index a are checked in the joint form, with the joint coefficients theta (rows w_ij, then
rows v_k) and
Z (L^2 + K, d, d): joint operators Z_a of the paper, the pixel operators X_ij first (a = (i-1)L + j), then the class
operators Y_k (a = L^2 + k).

Formulas checked (equation names of the manuscript source in brackets)
  1  X_ij = sum_mu w_ij,mu Lambda_mu, Y_k = sum_mu v_k,mu Lambda_mu, Lambda_0 = 1, Tr Lambda_mu Lambda_nu = 2 delta
     [eq:parametrisation], and the number of trained numbers (L^2 + K) d^2 + 1
  2  dE_k / d theta_a,mu = Tr[G_a^(k) Lambda_mu], G_a^(k) = {Z_a - z_a^(k), |psi_k><psi_k|} / 2  [eq:matrix_gradient]
  3  dL_n / d theta_a,mu = gamma Tr{[G_a^(k_n) - sum_k p(k|x) G_a^(k)] Lambda_mu}  [eq:entry_gradient]
  4  dL_n / d gamma = E_k_n - sum_k p(k|x) E_k  [eq:log_scale_gradient, printed there for ln gamma]
  5  xbar_ij = w_ij . n, ybar_k = v_k . n with n_0 = 1  (Bloch-vector form; in the code only, no longer in the paper)
  6  H(z) = 1/2 sum_a Z_a^2 - sum_mu u_mu Lambda_mu + (|z|^2/2 - sum_a theta_a,0 z_a) 1, u_mu = sum_a theta_a,mu z_a
     (in the code only, no longer in the paper)
  7  <dH/d theta_a,mu> in the Bloch vector, with the symmetric structure constants  (in the code only)
  8  a gradient step of a coefficient vector: dZ_a = -eta [2 G + (1 - 2/d) Tr G 1], and the changes of the
     expectation value and of the fluctuation  (in the code only, no longer in the paper)
  9  single-state energies: Etilde_k = A(x) - kappa ybar_k - kappa^2 f_k, and the measurement loss as the
     cross-entropy of softmax(-gamma Etilde_k)  [eq:app_mismatch, eq:measurement_loss]

Run:  PYTHONPATH=src python scripts/check_paper_formulas.py      (exits with an error if a check fails)
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["QUIMERAJAX_PRECISION"] = "double"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

# Make the local implementation available for direct command-line use.
import sys
from pathlib import Path as _Path

_root = _Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_root / "src"), str(_root / "vendor")]
from qudit_classifier.model import (
    class_energies,
    class_expectations,
    energy_loss,
    get_class_vectors,  # noqa: E402
    measurement_loss,
)
from qudit_classifier.operators import (
    gell_mann_matrices,
    init_parameters,
    operators_from_parameters,  # noqa: E402
    pixel_and_class_operators,
    symmetric_structure_constants,
)

NUM_PIXELS, NUM_CLASSES, DIM, KAPPA = 6, 4, 5, 2.0
results = []


def report(name, difference, scale):
    results.append((name, difference, scale))
    assert difference < 1e-9 * max(1.0, scale), (name, difference)


def main():
    rng = np.random.default_rng(0)
    params = init_parameters(
        jax.random.PRNGKey(1), NUM_PIXELS, NUM_CLASSES, DIM, scale=0.7, gamma=1.3
    )
    train_classes = np.array([0, 1, 1, 2, 3, 3, 3, 0, 2, 1])
    class_vectors = get_class_vectors(train_classes, NUM_CLASSES, KAPPA).astype(float)  # rows y^(k)
    class_frequencies = np.bincount(train_classes, minlength=NUM_CLASSES) / len(train_classes)
    # y^(k) = kappa (e_k - f), stored in single precision
    assert (
        np.abs(class_vectors - KAPPA * (np.eye(NUM_CLASSES) - class_frequencies[None])).max() < 1e-7
    )
    image, true_class = rng.normal(size=NUM_PIXELS), 2
    images, classes = jnp.asarray(image[None]), jnp.asarray([true_class])
    gamma = float(np.exp(params["log_gamma"]))
    w, v = np.asarray(params["w"]), np.asarray(params["v"])
    theta = np.concatenate([w, v])  # joint coefficients theta_a,mu
    basis = np.concatenate([np.eye(DIM)[None], gell_mann_matrices(DIM)])  # Lambda_0 = 1, Lambda_mu
    eye = np.eye(DIM)

    # 1. operators and number of trained numbers
    Z = np.asarray(operators_from_parameters(params))
    X, Y = pixel_and_class_operators(params)
    report(
        "1  operators = sum_mu theta_mu Lambda_mu",
        np.abs(Z - np.einsum("am,mij->aij", theta, basis)).max(),
        1,
    )
    report(
        "1  Tr Lambda_mu Lambda_nu = 2 delta (mu, nu >= 1)",
        np.abs(np.einsum("mij,nji->mn", basis[1:], basis[1:]) - 2 * np.eye(DIM * DIM - 1)).max(),
        1,
    )
    count = sum(int(np.prod(p.shape)) for p in params.values())
    assert count == (NUM_PIXELS + NUM_CLASSES) * DIM * DIM + 1, count

    # ground states and energies of the K data Hamiltonians of the image, from the printed Hamiltonian
    z = np.concatenate(
        [np.repeat(image[None], NUM_CLASSES, 0), class_vectors], axis=1
    )  # z^(k), shape (K, N)
    shifted = Z[None] - z[:, :, None, None] * eye  # Z_a - z_a^(k)
    class_hamiltonians = 0.5 * np.einsum("kaij,kajl->kil", shifted, shifted)  # H_k(x)
    values, vectors = np.linalg.eigh(class_hamiltonians)
    energies, psi_k = values[:, 0], vectors[:, :, 0]  # E_k, psi_k (rows)
    report(
        "   class energies E_k: package vs printed Hamiltonian",
        np.abs(
            np.asarray(class_energies(X, Y, jnp.asarray(class_vectors), images))[0] - energies
        ).max(),
        1,
    )
    projector = np.einsum("ki,kj->kij", psi_k, psi_k.conj())
    G = 0.5 * (
        np.einsum("kaij,kjl->kail", shifted, projector)
        + np.einsum("kij,kajl->kail", projector, shifted)
    )

    # 2. derivative of one class energy
    def energy_of_class(parameters, k):
        return class_energies(
            *pixel_and_class_operators(parameters), jnp.asarray(class_vectors), images
        )[0, k]

    for k in (0, true_class):
        g = jax.grad(energy_of_class)(params, k)
        automatic = np.concatenate([np.asarray(g["w"]), np.asarray(g["v"])])
        report(
            f"2  dE_{k}/d theta = Tr[G Lambda_mu]",
            np.abs(automatic - np.einsum("aij,mji->am", G[k], basis).real).max(),
            np.abs(automatic).max(),
        )

    # 3, 4. gradient of the loss of one image
    p = np.exp(-gamma * energies)
    p /= p.sum()  # class probabilities p(k|x)
    grads = jax.grad(energy_loss)(params, jnp.asarray(class_vectors), images, classes)
    automatic = np.concatenate([np.asarray(grads["w"]), np.asarray(grads["v"])])
    combination = G[true_class] - np.einsum("k,kaij->aij", p, G)
    report(
        "3  dL_n/d theta = gamma Tr{[G^(k_n) - sum_k p G^(k)] Lambda_mu}",
        np.abs(automatic - gamma * np.einsum("aij,mji->am", combination, basis).real).max(),
        np.abs(automatic).max(),
    )
    # the code trains ln gamma, so its derivative is gamma times the printed dL_n/d gamma
    report(
        "4  dL_n/d gamma = E_k_n - sum_k p E_k",
        abs(float(grads["log_gamma"]) / gamma - (energies[true_class] - p @ energies)),
        1,
    )

    # 5. Bloch-vector readout in the class-free state
    shifted_free = Z - np.concatenate([image, np.zeros(NUM_CLASSES)])[:, None, None] * eye
    class_free_hamiltonian = 0.5 * np.einsum("aij,ajl->il", shifted_free, shifted_free)  # H_D(x, 0)
    values_free, vectors_free = np.linalg.eigh(class_free_hamiltonian)
    psi_free = vectors_free[:, 0]
    n = np.einsum("i,mij,j->m", psi_free.conj(), basis, psi_free).real  # n_0 = 1, n_mu
    assert abs(n[0] - 1) < 1e-12
    ybar = np.asarray(class_expectations(X, Y, images))[0]
    report("5  ybar_k = v_k . n (package: measured class operators)", np.abs(ybar - v @ n).max(), 1)
    report(
        "5  xbar_ij = w_ij . n",
        np.abs(
            np.einsum("i,aij,j->a", psi_free.conj(), Z[:NUM_PIXELS], psi_free).real - w @ n
        ).max(),
        1,
    )

    # 6. Hamiltonian in fields
    zk = z[true_class]
    fields = theta[:, 1:].T @ zk
    printed = (
        0.5 * np.einsum("aij,ajl->il", Z, Z)
        - np.einsum("m,mij->ij", fields, basis[1:])
        + (0.5 * zk @ zk - theta[:, 0] @ zk) * eye
    )
    report(
        "6  H(z) = 1/2 sum Z^2 - sum u_mu Lambda_mu + const 1",
        np.abs(printed - class_hamiltonians[true_class]).max(),
        1,
    )

    # 7. Bloch-vector form of the energy derivative
    nk = np.einsum("i,mij,j->m", psi_k[true_class].conj(), basis[1:], psi_k[true_class]).real
    dsym = symmetric_structure_constants(DIM)
    formula = (
        (theta[:, 0] - zk)[:, None] * nk[None]
        + 2 / DIM * theta[:, 1:]
        + np.einsum("av,vml,l->am", theta[:, 1:], dsym, nk)
    )
    g = jax.grad(energy_of_class)(params, true_class)
    automatic = np.concatenate([np.asarray(g["w"]), np.asarray(g["v"])])
    report(
        "7  dE/d theta_a,mu in the Bloch vector (mu >= 1)",
        np.abs(automatic[:, 1:] - formula).max(),
        1,
    )
    report(
        "7  dE/d theta_a,0 = zbar_a - z_a",
        np.abs(automatic[:, 0] - (theta[:, 0] + theta[:, 1:] @ nk - zk)).max(),
        1,
    )

    # 8. a gradient step of one coefficient vector at fixed state
    a, k, eta = 3, true_class, 1e-7
    shifted_operator = shifted[k, a]
    step = -eta * np.einsum("m,mij->ij", np.einsum("ij,mji->m", G[k, a], basis).real, basis)
    report(
        "8  dZ = -eta [2 G + (1 - 2/d) Tr G 1]",
        np.abs(step + eta * (2 * G[k, a] + (1 - 2 / DIM) * np.trace(G[k, a]).real * eye)).max()
        / eta,
        1,
    )
    mean = lambda M: (psi_k[k].conj() @ M @ psi_k[k]).real
    variance = lambda M: mean(M @ M) - mean(M) ** 2
    assert (
        abs(
            (mean(shifted_operator + step) - mean(shifted_operator)) / eta
            + (3 - 2 / DIM) * mean(shifted_operator)
        )
        < 1e-5
    )
    assert (
        abs(
            (variance(shifted_operator + step) - variance(shifted_operator)) / eta
            + 2 * variance(shifted_operator)
        )
        < 1e-5
    )
    results.append(
        ("8  d<Z_a - z_a> = -eta (3 - 2/d) <Z_a - z_a>, d var = -2 eta var (first order)", 0.0, 0.0)
    )

    # 9. single-state energies and the measurement loss
    # Etilde_k = <psi_∅|H_k|psi_∅>
    single_state = np.einsum("i,kij,j->k", psi_free.conj(), class_hamiltonians, psi_free).real
    report(
        "9  Etilde_k = E_∅ - y^(k) . ybar + |y^(k)|^2 / 2",
        np.abs(
            single_state - (values_free[0] - class_vectors @ ybar + 0.5 * (class_vectors**2).sum(1))
        ).max(),
        1,
    )
    # The package stores the class vectors in single precision, so kappa (e_k - f) holds to 1e-7 only.
    constant = single_state + KAPPA * ybar + KAPPA**2 * class_frequencies  # must not depend on k
    assert np.ptp(constant) < 1e-6, np.ptp(constant)
    results.append(
        (
            "9  Etilde_k = A(x) - kappa ybar_k - kappa^2 f_k (class vectors stored in single precision)",
            float(np.ptp(constant)),
            1,
        )
    )
    q = np.exp(-gamma * (single_state - single_state.min()))
    q /= q.sum()
    report(
        "9  measurement loss = -ln softmax(-gamma Etilde)_k_n",
        abs(
            float(measurement_loss(params, jnp.asarray(class_vectors), images, classes))
            + np.log(q[true_class])
        ),
        1,
    )

    width = max(len(name) for name, *_ in results)
    for name, difference, scale in results:
        print(f"{name:{width}s}   largest difference {difference:.1e}")
    print("all formulas agree with the code")


if __name__ == "__main__":
    main()
