"""The qudit as a Quimera.jax register: Hamiltonian terms, ground-state energy, ground state, expectation values.

The classifier is one qudit of dimension d, declared as the single site of a Quimera register
(quimerajax.registers). Everything in this module is a call of Quimera.jax (version 0.1.2 or later) for one
Hamiltonian; model.py maps these calls over images and class vectors with jax.vmap.

- Hamiltonian. For pixel operators X (L^2, d, d) with an image x (L^2,) and class operators Y (K, d, d) with a class
  vector y (K,), the data Hamiltonian is the sum of the image Hamiltonian H_X(x) and the class Hamiltonian H_C(y),

      H_D(x, y) = 1/2 sum_ij (X_ij - x_ij)^2 + 1/2 sum_k (Y_k - y_k)^2.

  It is the list of Quimera terms returned by quimerajax.model_builders.get_stacked_displacement_terms, called once
  for H_X(x) and once for H_C(y) (data_hamiltonian_terms). Each call sums its operators in one contraction.
- Ground state and energy. quimerajax.ground_states.find_ground_state_with_full_matrix diagonalises the d x d
  matrix. The state is normalised with its amplitude of largest modulus real and positive. The derivative of the
  energy is the Hellmann-Feynman expectation value dE = <psi|dH|psi> in the ground state psi, a rule of the Quimera
  solver, so gradients of energies never involve derivatives of eigenvectors. The derivative of the state is that
  of the eigendecomposition.
- Expectation values of many operators in one state come from
  quimerajax.ground_states.get_stacked_local_expectation_values, one contraction with the state.

Example
    >>> import jax.numpy as jnp
    >>> from quimerajax import configuration
    >>> hamiltonian = jnp.diag(jnp.array([0.3, -1.0, 2.0])).astype(configuration.get_complex_dtype())
    >>> float(matrix_ground_energy(hamiltonian))
    -1.0
"""

from functools import lru_cache

from quimerajax import ground_states, hybrid_register, model_builders, registers

SITE = "qudit"


@lru_cache(maxsize=None)
def get_register(d):
    """The Quimera register of the model: one qudit of dimension d, named SITE."""
    return registers.make_register([registers.qudit(int(d), SITE)])


def data_hamiltonian_terms(X, image, Y, class_vector):
    """Quimera terms of the data Hamiltonian H_D(x, y) = H_X(x) + H_C(y) for pixel operators X (L^2, d, d), an image
    x (L^2,), class operators Y (K, d, d) and a class vector y (K,); operators complex, values real, all in the
    configured precision and possibly traced."""
    register = get_register(X.shape[-1])
    return model_builders.get_stacked_displacement_terms(
        register, SITE, X, image
    ) + model_builders.get_stacked_displacement_terms(register, SITE, Y, class_vector)


def ground_energy(X, image, Y, class_vector):
    """Energy E(x, y), the lowest eigenvalue of H_D(x, y), of one image and one class vector; a real scalar."""
    register = get_register(X.shape[-1])
    terms = data_hamiltonian_terms(X, image, Y, class_vector)
    return ground_states.find_ground_state_with_full_matrix(terms, register)["energy"]


def ground_state(X, image, Y, class_vector):
    """Ground state of H_D(x, y) for one image and one class vector; a complex array (d,)."""
    register = get_register(X.shape[-1])
    terms = data_hamiltonian_terms(X, image, Y, class_vector)
    return ground_states.find_ground_state_with_full_matrix(terms, register)["state"]


def data_hamiltonian(X, image, Y, class_vector):
    """Dense matrix (d, d) of H_D(x, y), from the Quimera terms (hybrid_register.get_full_matrix)."""
    return hybrid_register.get_full_matrix(
        data_hamiltonian_terms(X, image, Y, class_vector), get_register(X.shape[-1])
    )


def expectation(operators, psi):
    """Expectation values <psi|O_a|psi> (A,) of Hermitian operators (A, d, d) in one state psi (d,); real."""
    register = get_register(psi.shape[-1])
    return ground_states.get_stacked_local_expectation_values(
        psi, register, SITE, operators, False
    ).real


def matrix_ground_energy(hamiltonian):
    """Lowest eigenvalue of one Hermitian matrix (d, d), as a one-term Quimera Hamiltonian on the qudit."""
    register = get_register(hamiltonian.shape[-1])
    return ground_states.find_ground_state_with_full_matrix(
        [(((SITE, hamiltonian),), 1.0)], register
    )["energy"]


def matrix_ground_state(hamiltonian):
    """Ground state (d,) of one Hermitian matrix (d, d), as a one-term Quimera Hamiltonian on the qudit."""
    register = get_register(hamiltonian.shape[-1])
    return ground_states.find_ground_state_with_full_matrix(
        [(((SITE, hamiltonian),), 1.0)], register
    )["state"]
