"""Operators, class vectors, the two readouts, the single-state energy, the commuting limit and training.

The plain references are written in the joint form.
Z (L^2 + K, d, d): joint operators Z_a of the paper, the pixel operators X_ij first (a = (i-1)L + j), then the class
operators Y_k (a = L^2 + k)."""

import jax
import jax.numpy as jnp
import numpy as np

from conftest import NUM_CLASSES, NUM_PIXELS
from qudit_classifier.model import evaluate, get_class_vectors, loss_function
from qudit_classifier.operators import (
    hermitian_from_real,
    init_parameters,
    operators_from_parameters,
)
from qudit_classifier.training import train


def joint_matrix(Z, z):
    """H(z) = 1/2 sum_a (Z_a - z_a)^2 written with dense NumPy matrices."""
    shifted = np.asarray(Z) - np.asarray(z)[:, None, None] * np.eye(Z.shape[-1])
    return 0.5 * (shifted @ shifted).sum(0)


def test_operators_are_hermitian():
    rng = np.random.default_rng(0)
    operators = hermitian_from_real(rng.normal(size=(7, 5, 5)), rng.normal(size=(7, 5, 5)))
    np.testing.assert_allclose(operators, operators.conj().swapaxes(-1, -2), atol=0)


def test_class_vectors_are_centred_and_scaled():
    classes = np.array([0, 1, 1, 2, 2, 2])
    class_vectors = get_class_vectors(classes, 3, kappa=2.0)
    np.testing.assert_allclose(class_vectors[classes].mean(0), 0, atol=1e-7)
    np.testing.assert_allclose(
        class_vectors[1] - class_vectors[0], 2.0 * np.array([-1, 1, 0]), atol=1e-7
    )


def test_energy_readout_equals_brute_force_over_the_class_vectors(small_model):
    params, class_vectors, images, _ = small_model
    Z = np.asarray(operators_from_parameters(params))
    out = evaluate(Z[:NUM_PIXELS], Z[NUM_PIXELS:], class_vectors, images)
    brute = np.array(
        [
            [
                np.linalg.eigvalsh(joint_matrix(Z, np.r_[image, class_vectors[k]]))[0]
                for k in range(NUM_CLASSES)
            ]
            for image in images
        ]
    )
    np.testing.assert_allclose(out["class_energies"], brute, atol=1e-10)
    np.testing.assert_array_equal(out["energy_prediction"], brute.argmin(1))


def test_measurement_readout_and_single_state_energy(small_model):
    """In the class-free state psi_∅, the ground state of H_D(x, 0): ybar_k = <Y_k>, and the single-state energy of
    class k is <psi_∅|H_D(x, y^(k))|psi_∅> = E_∅(x) - y^(k).ybar + |y^(k)|^2/2, which lies above E_k(x).
    """
    params, class_vectors, images, _ = small_model
    Z = np.asarray(operators_from_parameters(params))
    X, Y = Z[:NUM_PIXELS], Z[NUM_PIXELS:]
    out = evaluate(X, Y, class_vectors, images)
    for b, image in enumerate(images):
        energies, vectors = np.linalg.eigh(joint_matrix(Z, np.r_[image, np.zeros(NUM_CLASSES)]))
        psi_free = vectors[:, 0]
        ybar = np.array([np.vdot(psi_free, Y_k @ psi_free).real for Y_k in Y])
        np.testing.assert_allclose(out["class_expectations"][b], ybar, atol=1e-10)
        np.testing.assert_allclose(out["class_free_energies"][b], energies[0], atol=1e-10)
        np.testing.assert_allclose(
            out["single_state_energies"][b],
            energies[0] - class_vectors @ ybar + 0.5 * (class_vectors**2).sum(1),
            atol=1e-10,
        )
        direct = [
            np.vdot(psi_free, joint_matrix(Z, np.r_[image, class_vectors[k]]) @ psi_free).real
            for k in range(NUM_CLASSES)
        ]
        np.testing.assert_allclose(out["single_state_energies"][b], direct, atol=1e-10)
    assert out["energy_lowerings"].min() >= -1e-12
    np.testing.assert_array_equal(
        out["measurement_prediction"], out["single_state_energies"].argmin(1)
    )


def test_commuting_limit_is_nearest_prototype_classifier():
    """Diagonal operators: level l of the qudit carries the joint prototype (pixel_prototypes[l], class_prototypes[l]).

    Energy readout = class of the nearest joint prototype of (x, y^(k)) over k and l;
    measurement readout = class whose class vector is nearest to the class part of the prototype nearest to (x, 0).
    """
    rng = np.random.default_rng(11)
    d, num_pixels, num_classes = 6, 4, 3
    pixel_prototypes, class_prototypes = rng.normal(size=(d, num_pixels)), rng.normal(
        size=(d, num_classes)
    )
    Z = np.stack(
        [
            np.diag(column)
            for column in np.concatenate([pixel_prototypes, class_prototypes], axis=1).T
        ]
    ).astype(complex)
    class_vectors = get_class_vectors(np.arange(num_classes), num_classes, kappa=2.0).astype(
        np.float64
    )
    images = rng.normal(size=(50, num_pixels))
    out = evaluate(Z[:num_pixels], Z[num_pixels:], class_vectors, images)
    distances = ((images[:, None, None] - pixel_prototypes[None, None]) ** 2).sum(-1) + (
        (class_vectors[None, :, None] - class_prototypes[None, None]) ** 2
    ).sum(
        -1
    )  # (B, K, d)
    np.testing.assert_allclose(out["class_energies"], 0.5 * distances.min(2), atol=1e-10)
    np.testing.assert_array_equal(out["energy_prediction"], distances.min(2).argmin(1))
    nearest = (
        ((images[:, None] - pixel_prototypes[None]) ** 2).sum(-1)
        + (class_prototypes**2).sum(-1)[None]
    ).argmin(1)
    np.testing.assert_array_equal(
        out["measurement_prediction"],
        ((class_vectors[None] - class_prototypes[nearest][:, None]) ** 2).sum(-1).argmin(1),
    )


def test_class_dependence_of_the_single_state_energy_with_unequal_frequencies(small_model):
    """Etilde_k + kappa ybar_k + kappa^2 f_k does not depend on k, so with unequal class frequencies the class of
    lowest single-state energy is argmax_k (ybar_k + kappa f_k)."""
    params, _, images, _ = small_model
    Z = np.asarray(operators_from_parameters(params))
    class_frequencies, kappa = np.array([0.6, 0.3, 0.1]), 2.0
    class_vectors = kappa * (np.eye(3) - class_frequencies)
    out = evaluate(Z[:NUM_PIXELS], Z[NUM_PIXELS:], class_vectors, images)
    constant = (
        out["single_state_energies"]
        + kappa * out["class_expectations"]
        + kappa**2 * class_frequencies
    )
    np.testing.assert_allclose(constant - constant[:, :1], 0, atol=1e-10)
    np.testing.assert_array_equal(
        out["single_state_energies"].argmin(1),
        (out["class_expectations"] + kappa * class_frequencies).argmax(1),
    )
    np.testing.assert_array_equal(
        out["measurement_prediction"],
        (out["class_expectations"] + kappa * class_frequencies).argmax(1),
    )


def test_short_training_lowers_both_losses():
    rng = np.random.default_rng(2)
    centres = rng.normal(size=(NUM_CLASSES, NUM_PIXELS))
    classes = rng.integers(NUM_CLASSES, size=120).astype(np.int32)
    images = centres[classes] + 0.3 * rng.normal(size=(120, NUM_PIXELS))
    class_vectors = get_class_vectors(classes, NUM_CLASSES, kappa=2.0).astype(np.float64)
    for name in ("energy", "measurement"):
        params, history, _ = train(
            name,
            images,
            classes,
            class_vectors,
            d=3,
            kappa=2.0,
            steps=150,
            batch_size=60,
            learning_rate=2e-2,
            seed=0,
            log_every=10,
            verbose=False,
        )
        initial = init_parameters(
            jax.random.PRNGKey(0),
            NUM_PIXELS,
            NUM_CLASSES,
            3,
            float(np.concatenate([images, class_vectors[classes]], axis=1).std()),
        )
        loss = loss_function(name)
        before = float(
            loss(initial, jnp.asarray(class_vectors), jnp.asarray(images), jnp.asarray(classes))
        )
        after = float(
            loss(params, jnp.asarray(class_vectors), jnp.asarray(images), jnp.asarray(classes))
        )
        assert after < 0.7 * before, (name, before, after)
