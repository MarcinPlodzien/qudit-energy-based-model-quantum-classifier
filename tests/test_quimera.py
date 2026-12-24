"""The Quimera.jax calls of ground_state.py against plain references: the Hamiltonian, the ground state and its
phase convention, expectation values, and the gradients of both losses.

The plain references are written in the joint form.
Z (L^2 + K, d, d): joint operators Z_a of the paper, the pixel operators X_ij first (a = (i-1)L + j), then the class
operators Y_k (a = L^2 + k)."""

import jax
import jax.numpy as jnp
import numpy as np
from quimerajax import configuration

from conftest import NUM_PIXELS
from qudit_classifier import ground_state as qudit
from qudit_classifier.model import (
    class_energies,
    class_expectations,
    class_hamiltonians,
    energy_loss,
    measurement_loss,
)
from qudit_classifier.model import loss_function  # noqa: E402
from qudit_classifier.operators import (
    as_operators,
    gamma_from_parameters,
    operators_from_parameters,
    pixel_and_class_operators,
)


def plain_hamiltonians(Z, num_pixels, class_vectors, images):
    """H_D(x, y^(k)) = 1/2 sum_a Z_a^2 - sum_a z_a Z_a + |z|^2/2 written with plain contractions; (B, K, d, d)."""
    X, Y = Z[:num_pixels], Z[num_pixels:]
    eye = jnp.eye(Z.shape[-1], dtype=Z.dtype)
    quadratic = 0.5 * jnp.einsum("aij,ajk->ik", Z, Z)
    fields = (
        jnp.einsum("ba,aij->bij", images.astype(Z.dtype), X)[:, None]
        + jnp.einsum("ka,aij->kij", class_vectors.astype(Z.dtype), Y)[None]
    )
    constants = 0.5 * (images**2).sum(1)[:, None] + 0.5 * (class_vectors**2).sum(1)[None]
    return quadratic - fields + constants[..., None, None] * eye


def plain_energy_loss(params, class_vectors, images, classes):
    Z, num_pixels = operators_from_parameters(params), images.shape[1]
    energies = jnp.linalg.eigvalsh(plain_hamiltonians(Z, num_pixels, class_vectors, images))[..., 0]
    log_p = jax.nn.log_softmax(-gamma_from_parameters(params) * energies, axis=1)
    return -jnp.take_along_axis(log_p, classes[:, None], axis=1).mean()


def plain_measurement_loss(params, class_vectors, images, classes):
    """Cross-entropy of softmax(-gamma Etilde_k), the single-state energies written as expectation values of the data
    Hamiltonians of the K classes in the class-free state, the ground state of H_D(x, 0)."""
    Z, num_pixels = operators_from_parameters(params), images.shape[1]
    class_free_hamiltonian = plain_hamiltonians(
        Z, num_pixels, jnp.zeros((1, class_vectors.shape[1])), images
    )[:, 0]
    psi_free = jnp.linalg.eigh(class_free_hamiltonian)[1][..., 0]
    single_state = jnp.einsum(
        "bi,bkij,bj->bk",
        psi_free.conj(),
        plain_hamiltonians(Z, num_pixels, class_vectors, images),
        psi_free,
    ).real
    log_p = jax.nn.log_softmax(-gamma_from_parameters(params) * single_state, axis=1)
    return -jnp.take_along_axis(log_p, classes[:, None], axis=1).mean()


def test_hamiltonian_terms_equal_the_square_written_with_dense_matrices(small_model):
    params, class_vectors, images, _ = small_model
    Z = as_operators(operators_from_parameters(params))
    X, Y = Z[:NUM_PIXELS], Z[NUM_PIXELS:]
    ours = class_hamiltonians(X, Y, jnp.asarray(class_vectors), jnp.asarray(images))
    np.testing.assert_allclose(
        ours,
        plain_hamiltonians(Z, NUM_PIXELS, jnp.asarray(class_vectors), jnp.asarray(images)),
        atol=1e-12,
    )
    z = np.r_[images[2], class_vectors[1]]
    shifted = np.asarray(Z) - z[:, None, None] * np.eye(Z.shape[-1])
    np.testing.assert_allclose(ours[2, 1], 0.5 * (shifted @ shifted).sum(0), atol=1e-12)


def test_ground_state_follows_the_quimera_conventions(small_model):
    """Energy and state equal NumPy diagonalisation; the state is normalised with its largest amplitude real
    positive."""
    params, class_vectors, images, _ = small_model
    X, Y = (as_operators(operators) for operators in pixel_and_class_operators(params))
    real = configuration.get_real_dtype()
    for b, k in ((0, 0), (3, 2)):
        image, class_vector = jnp.asarray(images[b], real), jnp.asarray(class_vectors[k], real)
        hamiltonian = np.asarray(qudit.data_hamiltonian(X, image, Y, class_vector))
        eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
        state = np.asarray(qudit.ground_state(X, image, Y, class_vector))
        np.testing.assert_allclose(
            qudit.ground_energy(X, image, Y, class_vector), eigenvalues[0], atol=1e-12
        )
        np.testing.assert_allclose(abs(np.vdot(eigenvectors[:, 0], state)), 1, atol=1e-12)
        pivot = state[np.argmax(abs(state))]
        assert abs(pivot.imag) < 1e-14 and pivot.real > 0
        np.testing.assert_allclose(
            qudit.matrix_ground_energy(jnp.asarray(hamiltonian)), eigenvalues[0], atol=1e-12
        )
        np.testing.assert_allclose(
            qudit.matrix_ground_state(jnp.asarray(hamiltonian)), state, atol=1e-12
        )


def test_expectation_values_equal_the_plain_contraction(small_model):
    params, *_ = small_model
    Z = as_operators(operators_from_parameters(params))
    rng = np.random.default_rng(8)
    psi = rng.normal(size=(3, Z.shape[-1])) + 1j * rng.normal(size=(3, Z.shape[-1]))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    direct = np.einsum("bi,aij,bj->ba", psi.conj(), np.asarray(Z), psi).real
    ours = jax.vmap(lambda state: qudit.expectation(Z, state))(jnp.asarray(psi))
    np.testing.assert_allclose(ours, direct, atol=1e-12)


def test_losses_and_their_gradients_equal_the_plain_reference(small_model):
    """Values and gradients of the energy loss and of the measurement loss against eigvalsh, eigh and einsum."""
    params, class_vectors, images, classes = small_model
    class_vectors, images, classes = (
        jnp.asarray(class_vectors),
        jnp.asarray(images),
        jnp.asarray(classes),
    )
    for ours, plain in (
        (energy_loss, plain_energy_loss),
        (measurement_loss, plain_measurement_loss),
    ):
        value, gradient = jax.value_and_grad(ours)(params, class_vectors, images, classes)
        reference, reference_gradient = jax.value_and_grad(plain)(
            params, class_vectors, images, classes
        )
        np.testing.assert_allclose(value, reference, atol=1e-12)
        for key in gradient:
            np.testing.assert_allclose(gradient[key], reference_gradient[key], atol=1e-9)
            assert np.linalg.norm(gradient[key]) > 0


def test_energy_gradient_is_the_hellmann_feynman_expectation_value(small_model):
    """dE/dz_a = z_a - <Z_a> for the joint vector z, and d(-ln p)/dtheta = gamma [<dH>_true - sum_k p_k <dH>_k],
    against finite differences."""
    params, class_vectors, images, classes = small_model
    X, Y = (as_operators(operators) for operators in pixel_and_class_operators(params))
    image, class_vector = jnp.asarray(images[0]), jnp.asarray(class_vectors[classes[0]])
    force_x, force_y = jax.grad(lambda x, y: qudit.ground_energy(X, x, Y, y), argnums=(0, 1))(
        image, class_vector
    )
    psi = qudit.ground_state(X, image, Y, class_vector)
    np.testing.assert_allclose(force_x, image - qudit.expectation(X, psi), atol=1e-9)
    np.testing.assert_allclose(force_y, class_vector - qudit.expectation(Y, psi), atol=1e-9)

    rng = np.random.default_rng(7)
    direction = {
        "w": rng.normal(size=params["w"].shape),
        "v": rng.normal(size=params["v"].shape),
        "log_gamma": jnp.ones(()),
    }
    for name in (
        "energy",
        "measurement",
    ):  # both losses, along a random direction of w, v and log gamma
        loss_of = loss_function(name)
        loss = lambda t: loss_of(
            jax.tree.map(lambda a, b: a + t * b, params, direction),
            jnp.asarray(class_vectors),
            jnp.asarray(images),
            jnp.asarray(classes),
        )
        h = 1e-6
        np.testing.assert_allclose(
            jax.grad(loss)(0.0), (loss(h) - loss(-h)) / (2 * h), atol=2e-7, err_msg=name
        )


def test_batched_class_energies_and_class_expectations_have_the_expected_shapes(small_model):
    params, class_vectors, images, _ = small_model
    X, Y = (as_operators(operators) for operators in pixel_and_class_operators(params))
    shape = (len(images), len(class_vectors))
    assert class_energies(X, Y, jnp.asarray(class_vectors), jnp.asarray(images)).shape == shape
    assert class_expectations(X, Y, jnp.asarray(images)).shape == shape
