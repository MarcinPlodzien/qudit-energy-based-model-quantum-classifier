"""Energy-based classifier that consists of a single qudit (paper, Sec. "Qudit energy-based classifier").

Visible units are a centred image x (L^2 pixels) and a class vector y (K entries). Class k has the class vector
y^(k) = kappa (e_k - f), the one-hot vector e_k of the class centred by the vector f of class frequencies in the
training set and multiplied by kappa, so that the class vectors average to zero over the training set. The array
class_vectors (K, K) holds the vectors y^(k) as rows. With the pixel operators X (L^2, d, d) and the class operators
Y (K, d, d) of operators.py and the Quimera calls of ground_state.py,

    H_D(x, y) = 1/2 sum_ij (X_ij - x_ij)^2 + 1/2 sum_k (Y_k - y_k)^2     data Hamiltonian = H_X(x) + H_C(y)
    H_k(x)    = H_D(x, y^(k))                                            data Hamiltonian of class k
    E_k(x)    = lowest eigenvalue of H_k(x)                              class energy, ground state psi_k

Readouts
- energy readout: class k_en = argmin_k E_k(x), with class probabilities p(k|x) = softmax_k(-gamma E_k(x));
- measurement readout: the qudit is in the class-free state psi_∅, the ground state of the class-free data
  Hamiltonian H_∅(x) = H_D(x, 0), the expectation values ybar_k = <psi_∅|Y_k|psi_∅> are measured, and the class
  k_meas is the one of lowest single-state energy (below), which is argmax_k (ybar_k + kappa f_k). One ground state
  per image.

Relation between them. The single-state energy of class k is the energy of H_k with the qudit held in psi_∅,

    Etilde_k = <psi_∅|H_k(x)|psi_∅> = E_∅(x) - y^(k) . ybar + |y^(k)|^2 / 2  >=  E_k,

with E_∅(x) the class-free energy, and Delta_k = Etilde_k - E_k >= 0 is the energy lowering. The class dependence
is Etilde_k = A(x) - kappa (ybar_k + kappa f_k), so the measurement readout is the energy readout evaluated in the
single state psi_∅, for any class frequencies, and the energy readout prefers class k to the measured class k' when
Delta_k - Delta_k' > Etilde_k - Etilde_k'.

Training losses
- energy_loss: cross-entropy -ln p(k_n|x) of the energy readout, with k_n the class of the training image;
- measurement_loss: cross-entropy of softmax_k(-gamma Etilde_k) = softmax_k(gamma kappa (ybar_k + kappa f_k)).

Example
    >>> import jax, numpy as np
    >>> from qudit_classifier.operators import init_parameters, pixel_and_class_operators
    >>> class_vectors = get_class_vectors(np.arange(10), 10, kappa=2.0)
    >>> params = init_parameters(jax.random.PRNGKey(0), 784, 10, d=4, scale=0.3)
    >>> X, Y = pixel_and_class_operators(params)
    >>> out = evaluate(X, Y, class_vectors, np.zeros((5, 784), np.float32))
    >>> out["energy_prediction"].shape, out["measurement_prediction"].shape
    ((5,), (5,))
"""

import jax
import jax.numpy as jnp
import numpy as np
from quimerajax import configuration

from . import ground_state as qudit
from .operators import (
    as_operators,
    gamma_from_parameters,
    operators_from_parameters,
    pixel_and_class_operators,
)

LOSSES = ("energy", "measurement")


def get_class_vectors(train_classes, num_classes, kappa):
    """Class vectors y^(k) = kappa (e_k - f) as rows, with f the vector of class frequencies of the training classes
    (integers, (n,)); shape (K, K)."""
    eye = np.eye(num_classes, dtype=np.float32)
    return (kappa * (eye - eye[np.asarray(train_classes)].mean(0))).astype(np.float32)


def _real(values):
    """Values as a JAX array of the configured real dtype (Quimera refuses any other precision)."""
    return jnp.asarray(values).astype(configuration.get_real_dtype())


def class_energies(X, Y, class_vectors, images):
    """Class energies E_k(x) of every image (B, L^2) for every class vector, rows of class_vectors (K, K); returns
    (B, K)."""
    energies_of_image = lambda image: jax.vmap(
        lambda class_vector: qudit.ground_energy(X, image, Y, class_vector)
    )(_real(class_vectors))
    return jax.vmap(energies_of_image)(_real(images))


def class_hamiltonians(X, Y, class_vectors, images):
    """Dense matrices of the data Hamiltonians H_k(x) = H_D(x, y^(k)) of every image and every class; returns
    (B, K, d, d)."""
    of_image = lambda image: jax.vmap(
        lambda class_vector: qudit.data_hamiltonian(X, image, Y, class_vector)
    )(_real(class_vectors))
    return jax.vmap(of_image)(_real(images))


def class_free_states(X, Y, images):
    """Class-free states psi_∅, the ground states of the class-free data Hamiltonian H_D(x, 0); returns (B, d)."""
    zero = jnp.zeros(Y.shape[0], dtype=configuration.get_real_dtype())
    return jax.vmap(lambda image: qudit.ground_state(X, image, Y, zero))(_real(images))


def class_expectations(X, Y, images):
    """Expectation values ybar_k = <psi_∅|Y_k|psi_∅> of the class operators in the class-free state; returns
    (B, K)."""
    return jax.vmap(lambda psi_free: qudit.expectation(Y, psi_free))(
        class_free_states(X, Y, images)
    )


def class_log_probabilities(params, class_vectors, images):
    """ln p(k|x) = ln softmax_k(-gamma E_k(x)); returns (B, K)."""
    X, Y = pixel_and_class_operators(params)
    logits = -gamma_from_parameters(params) * class_energies(X, Y, class_vectors, images)
    return jax.nn.log_softmax(logits, axis=1)


def energy_loss(params, class_vectors, images, classes):
    """Energy loss L_en: mean cross-entropy -ln p(k_n|x) of the energy readout over the images (B, L^2) with their
    integer classes (B,) (paper, Eq. "energy loss")."""
    log_p = class_log_probabilities(params, class_vectors, images)
    return -jnp.take_along_axis(log_p, classes[:, None], axis=1).mean()


def single_state_scores(expectations, class_vectors):
    """Minus the class-dependent part of the single-state energy, y^(k) . ybar - |y^(k)|^2 / 2 = E_∅(x) - Etilde_k,
    for class expectations ybar (B, K) and the class vectors (K, K); returns (B, K). The largest score is the lowest
    single-state energy."""
    return expectations @ class_vectors.T - 0.5 * (class_vectors**2).sum(1)


def measurement_loss(params, class_vectors, images, classes):
    """Measurement loss L_meas: mean cross-entropy of softmax_k(-gamma Etilde_k(x)), the class probabilities of the
    single-state energies, computed from the class expectations in one ground state per image.

    The operators are taken in the joint form and the class operators are sliced from it twice, once for the
    class-free state and once for the measurement. This fixes the order in which automatic differentiation adds the
    two contributions to the gradient, so that training reproduces the stored runs bit for bit.
    Z (L^2 + K, d, d): joint operators Z_a of the paper, the pixel operators X_ij first (a = (i-1)L + j), then the
    class operators Y_k (a = L^2 + k)."""
    num_pixels, Z = params["w"].shape[0], operators_from_parameters(params)
    states = class_free_states(Z[:num_pixels], Z[num_pixels:], images)
    expectations = jax.vmap(lambda psi_free: qudit.expectation(Z[num_pixels:], psi_free))(states)
    logits = gamma_from_parameters(params) * single_state_scores(expectations, _real(class_vectors))
    return -jnp.take_along_axis(jax.nn.log_softmax(logits, axis=1), classes[:, None], axis=1).mean()


def loss_function(name):
    """The training loss "energy" or "measurement"."""
    if name not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, got {name!r}")
    return energy_loss if name == "energy" else measurement_loss


@jax.jit
def _evaluate_batch(X, Y, class_vectors, images):
    energies = class_energies(X, Y, class_vectors, images)
    states = class_free_states(X, Y, images)
    hamiltonians = class_hamiltonians(X, Y, class_vectors, images)
    single_state = jax.vmap(qudit.expectation)(hamiltonians, states)
    expectations = jax.vmap(lambda psi_free: qudit.expectation(Y, psi_free))(states)
    zero = jnp.zeros((1, class_vectors.shape[1]), dtype=class_vectors.dtype)
    return energies, expectations, single_state, class_energies(X, Y, zero, images)[:, 0]


def evaluate(X, Y, class_vectors, images, chunk_size=250):
    """Both readouts for a set of images (n, L^2), in chunks, for pixel operators X (L^2, d, d), class operators
    Y (K, d, d) and the class vectors (K, K).

    Returns NumPy arrays
      class_energies (n, K)          E_k(x), lowest eigenvalue of H_k(x) = H_D(x, y^(k))
      class_expectations (n, K)      ybar_k(x) = <psi_∅|Y_k|psi_∅> in the class-free state psi_∅, ground state of H_D(x, 0)
      single_state_energies (n, K)   Etilde_k = <psi_∅|H_k(x)|psi_∅>, the energy of class k in the class-free state
      energy_lowerings (n, K)        Delta_k = Etilde_k - E_k >= 0
      class_free_energies (n,)       E_∅(x), lowest eigenvalue of H_D(x, 0)
      energy_prediction (n,)         k_en = argmin_k E_k(x)
      measurement_prediction (n,)    k_meas = argmin_k Etilde_k = argmax_k (ybar_k + kappa f_k)
    Classes are counted from 0 in the predictions.
    """
    if X.shape[0] != np.shape(images)[1] or Y.shape[0] != np.shape(class_vectors)[0]:
        raise ValueError("X must hold one operator per pixel and Y one operator per class")
    X, Y, class_vectors = as_operators(X), as_operators(Y), _real(class_vectors)
    parts = [
        _evaluate_batch(X, Y, class_vectors, _real(images[i : i + chunk_size]))
        for i in range(0, len(images), chunk_size)
    ]
    energies, expectations, single_state, class_free = (
        np.concatenate([np.asarray(part[index]) for part in parts]) for index in range(4)
    )
    return {
        "class_energies": energies,
        "class_expectations": expectations,
        "single_state_energies": single_state,
        "energy_lowerings": single_state - energies,
        "class_free_energies": class_free,
        "energy_prediction": energies.argmin(1),
        "measurement_prediction": single_state.argmin(1),
    }
