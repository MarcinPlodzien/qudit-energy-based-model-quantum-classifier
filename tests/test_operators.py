"""Gell-Mann expansion of the operators: the trained coefficient vectors, the Bloch-vector readout and the
Bloch-vector form of the energy gradient.

The formulas with the joint index a are tested in the joint form, with the joint coefficients theta (L^2 + K, d^2),
the rows w_ij followed by the rows v_k, and
Z (L^2 + K, d, d): joint operators Z_a of the paper, the pixel operators X_ij first (a = (i-1)L + j), then the class
operators Y_k (a = L^2 + k)."""

import jax
import jax.numpy as jnp
import numpy as np

from qudit_classifier.operators import (
    bloch_vector,
    coefficients_from_operators,
    gell_mann_coefficients,
    gell_mann_matrices,
    hermitian_from_real,
    init_parameters,
    operators_from_coefficients,
    operators_from_parameters,
    symmetric_structure_constants,
)


def test_operators_from_coefficients_is_the_gell_mann_expansion_and_is_inverted():
    """sum_mu theta_mu Lambda_mu with Lambda_0 = 1, Hermitian for any real theta, and theta is recovered from the
    operator."""
    rng = np.random.default_rng(0)
    for d in (2, 3, 5, 8):
        theta = rng.normal(size=(6, d * d))
        basis = np.concatenate([np.eye(d)[None], gell_mann_matrices(d)])
        Z = np.asarray(operators_from_coefficients(jnp.asarray(theta)))
        np.testing.assert_allclose(Z, np.einsum("am,mij->aij", theta, basis), atol=1e-13)
        np.testing.assert_allclose(Z, Z.conj().swapaxes(1, 2), atol=0)
        np.testing.assert_allclose(coefficients_from_operators(Z), theta, atol=1e-13)
        offsets, rest = gell_mann_coefficients(Z)
        np.testing.assert_allclose(np.c_[offsets, rest], theta, atol=1e-13)


def test_initial_operators_are_those_of_the_real_matrix_construction():
    """The coefficient vectors of a key start from (P + P^T)/2 + i (Q - Q^T)/2 of the same Gaussian draws."""
    key, num_pixels, num_classes, d, scale = jax.random.PRNGKey(5), 7, 3, 4, 0.3
    params = init_parameters(key, num_pixels, num_classes, d, scale)
    assert params["w"].shape == (num_pixels, d * d) and params["v"].shape == (num_classes, d * d)
    key_p, key_q = jax.random.split(key)
    draw = lambda subkey: np.asarray(
        scale
        / np.sqrt(d)
        * jax.random.normal(subkey, (num_pixels + num_classes, d, d), dtype=jnp.float32)
    )
    np.testing.assert_allclose(
        np.asarray(operators_from_parameters(params)),
        hermitian_from_real(draw(key_p), draw(key_q)),
        atol=1e-6,
    )


def test_gradient_of_the_energy_in_the_coefficients_is_the_bloch_vector_form(small_model):
    """Automatic differentiation of the ground-state energy with respect to the coefficient vectors gives
    dE/dtheta_{a,0} = zbar_a - z_a and, for mu >= 1, dE/dtheta_{a,mu} = (theta_{a,0} - z_a) n_mu
    + (2/d) theta_{a,mu} + sum_{nu,lambda} theta_{a,nu} d_{nu,mu,lambda} n_lambda."""
    params, class_vectors, images, classes = small_model
    theta = jnp.concatenate([params["w"], params["v"]])
    d = int(round(np.sqrt(theta.shape[1])))
    z = jnp.asarray(np.r_[images[0], class_vectors[classes[0]]])

    def energy(theta):
        shifted = operators_from_coefficients(theta) - z[:, None, None] * jnp.eye(d)
        return jnp.linalg.eigvalsh(0.5 * (shifted @ shifted).sum(0))[0]

    gradient = np.asarray(jax.grad(energy)(theta))
    Z = np.asarray(operators_from_coefficients(theta))
    shifted = Z - np.asarray(z)[:, None, None] * np.eye(d)
    psi = np.linalg.eigh(0.5 * (shifted @ shifted).sum(0))[1][:, 0]
    n = bloch_vector(psi[None])[0]
    offsets, rest = np.asarray(theta)[:, 0], np.asarray(theta)[:, 1:]
    formula = (
        (offsets - np.asarray(z))[:, None] * n[None]
        + 2 / d * rest
        + np.einsum("av,vml,l->am", rest, symmetric_structure_constants(d), n)
    )
    np.testing.assert_allclose(gradient[:, 1:], formula, atol=1e-9)
    np.testing.assert_allclose(gradient[:, 0], offsets + rest @ n - np.asarray(z), atol=1e-9)


def test_gell_mann_matrices_are_orthogonal_and_traceless():
    for d in (2, 3, 5):
        gell_mann = gell_mann_matrices(d)
        assert gell_mann.shape == (d * d - 1, d, d)
        np.testing.assert_allclose(gell_mann, gell_mann.conj().swapaxes(1, 2), atol=0)
        np.testing.assert_allclose(np.einsum("mii->m", gell_mann), 0, atol=1e-14)
        np.testing.assert_allclose(
            np.einsum("mij,nji->mn", gell_mann, gell_mann), 2 * np.eye(d * d - 1), atol=1e-13
        )


def test_expectation_values_are_linear_in_the_bloch_vector(small_model):
    """zbar_a = theta_a,0 + sum_mu theta_a,mu n_mu, and |n|^2 = 2 (d - 1) / d for a pure state."""
    params, *_ = small_model
    Z = np.asarray(operators_from_parameters(params))
    d = Z.shape[-1]
    rng = np.random.default_rng(4)
    psi = rng.normal(size=(3, d)) + 1j * rng.normal(size=(3, d))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    offsets, rest = gell_mann_coefficients(Z)
    n = bloch_vector(psi)
    direct = np.einsum("bi,aij,bj->ba", psi.conj(), Z, psi).real
    np.testing.assert_allclose(offsets + n @ rest.T, direct, atol=1e-12)
    np.testing.assert_allclose((n**2).sum(1), 2 * (d - 1) / d, atol=1e-12)


def test_energy_gradient_in_bloch_vector_form_and_in_matrix_form(small_model):
    """<dH/dtheta_a,mu> = (theta_a,0 - z_a) n_mu + (2/d) theta_a,mu + sum theta_a,nu d_nu,mu,lambda n_lambda, with
    dH/dtheta_a,mu = {Z_a - z_a, Lambda_mu} / 2, and dE = Tr[G_a dZ_a] with G_a = {Z_a - z_a, |psi><psi|} / 2.
    """
    params, class_vectors, images, classes = small_model
    Z = np.asarray(operators_from_parameters(params))
    d = Z.shape[-1]
    z = np.r_[images[0], class_vectors[classes[0]]]
    shifted = Z - z[:, None, None] * np.eye(d)
    energy = lambda Z: np.linalg.eigvalsh(
        0.5 * ((Z - z[:, None, None] * np.eye(d)) @ (Z - z[:, None, None] * np.eye(d))).sum(0)
    )[0]
    psi = np.linalg.eigh(0.5 * (shifted @ shifted).sum(0))[1][:, 0]
    gell_mann = gell_mann_matrices(d)
    anticommutator = np.einsum("aij,mjk->amik", shifted, gell_mann) + np.einsum(
        "mij,ajk->amik", gell_mann, shifted
    )
    direct = 0.5 * np.einsum("i,amij,j->am", psi.conj(), anticommutator, psi).real
    offsets, rest = gell_mann_coefficients(Z)
    n = bloch_vector(psi[None])[0]
    dsym = symmetric_structure_constants(d)
    formula = (
        (offsets - z)[:, None] * n[None] + 2 / d * rest + np.einsum("av,vml,l->am", rest, dsym, n)
    )
    np.testing.assert_allclose(formula, direct, atol=1e-12)
    np.testing.assert_allclose(
        offsets + rest @ n - z, np.einsum("i,aij,j->a", psi.conj(), shifted, psi).real, atol=1e-12
    )
    # matrix form, against a finite difference along a random Hermitian direction of one operator
    rng = np.random.default_rng(3)
    direction = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    direction = direction + direction.conj().T
    projector = np.outer(psi, psi.conj())
    G = 0.5 * (shifted[2] @ projector + projector @ shifted[2])
    h = 1e-6
    plus, minus = Z.copy(), Z.copy()
    plus[2] += h * direction
    minus[2] -= h * direction
    np.testing.assert_allclose(
        np.trace(G @ direction).real, (energy(plus) - energy(minus)) / (2 * h), atol=1e-7
    )
