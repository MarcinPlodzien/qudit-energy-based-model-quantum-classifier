"""Pixel and class operators of the qudit classifier: Hermitian d x d matrices trained through their Gell-Mann
expansion coefficients.

The model has one Hermitian d x d operator per pixel, the pixel operator X_ij, and one per class, the class operator
Y_k. In the code they are the arrays X (L^2, d, d), pixels in row-major order, and Y (K, d, d)
(pixel_and_class_operators). Where a formula treats pixels and classes alike the two are joined:
Z (L^2 + K, d, d): joint operators Z_a of the paper, the pixel operators X_ij first (a = (i-1)L + j), then the class
operators Y_k (a = L^2 + k), with the joint coefficients theta (L^2 + K, d^2), the rows w_ij followed by the rows v_k.

Trained parameters (paper, Sec. "Data, class vectors and parametrisation"). With Lambda_0 the identity
and Lambda_mu, mu = 1, ..., d^2 - 1, the generalised Gell-Mann matrices, Tr Lambda_mu Lambda_nu = 2 delta_mu,nu,

    X_ij = sum_{mu=0}^{d^2-1} w_{ij,mu} Lambda_mu,      Y_k = sum_{mu=0}^{d^2-1} v_{k,mu} Lambda_mu,

with one real coefficient vector w_ij per pixel and one v_k per class. The trainable parameters are the dict
{"w": (L^2, d^2), "v": (K, d^2), "log_gamma": ()}, where gamma = exp(log_gamma) is the positive number in the class
probabilities. Any real coefficients give Hermitian operators. A state enters every expectation value only through
its Bloch vector n_mu = <psi|Lambda_mu|psi>, extended by n_0 = 1: xbar_ij = w_ij . n and ybar_k = v_k . n.

Initial coefficients (paper, Appendix "Training protocol"). The coefficients are independent Gaussian random numbers
with zero mean and standard deviation scale / sqrt(2 d) for the Gell-Mann matrices and scale / d for the identity. The
code draws them through two real d x d matrices P, Q with independent Gaussian entries of standard deviation
scale / sqrt(d): the coefficients of the Hermitian matrix (P + P^T) / 2 + i (Q - Q^T) / 2 have exactly this
distribution.

Example
    >>> import jax
    >>> params = init_parameters(jax.random.PRNGKey(0), num_pixels=784, num_classes=10, d=8, scale=0.3)
    >>> X, Y = pixel_and_class_operators(params)   # (784, 8, 8) and (10, 8, 8), Hermitian
"""

import jax
import jax.numpy as jnp
import numpy as np
from quimerajax import configuration


def as_operators(operators):
    """Stored operators (A, d, d) as a JAX array of the configured complex dtype (complex128 in double precision)."""
    return jnp.asarray(operators, dtype=configuration.get_complex_dtype())


def hermitian_from_real(p, q):
    """Hermitian matrices (p + p^T)/2 + i (q - q^T)/2 from real arrays p, q of shape (..., d, d)."""
    return 0.5 * (p + p.swapaxes(-1, -2)) + 0.5j * (q - q.swapaxes(-1, -2))


def _index_tables(d):
    """Positions of the coefficients in a coefficient vector of length d^2, in the order of gell_mann_matrices
    preceded by the identity: rows l and columns m of the pairs l < m, the positions of their symmetric and
    antisymmetric coefficients, the positions of the d - 1 diagonal coefficients, and the (d - 1, d) table of the
    diagonal entries of the diagonal matrices."""
    rows, columns = np.triu_indices(d, 1)
    pairs = len(rows)
    symmetric, antisymmetric = 1 + 2 * np.arange(pairs), 2 + 2 * np.arange(pairs)
    diagonal = 1 + 2 * pairs + np.arange(d - 1)
    table = np.zeros((d - 1, d))
    for level in range(1, d):
        table[level - 1, :level], table[level - 1, level] = 1, -level
        table[level - 1] *= np.sqrt(2 / (level * (level + 1)))
    return rows, columns, symmetric, antisymmetric, diagonal, table


def operators_from_coefficients(coefficients):
    """Hermitian operators sum_mu coefficients[..., mu] Lambda_mu, shape (A, d, d), from real coefficient vectors
    (A, d^2). Lambda_0 is the identity and Lambda_1, ... are the matrices of gell_mann_matrices(d), in that order.
    """
    d = int(round(np.sqrt(coefficients.shape[-1])))
    rows, columns, symmetric, antisymmetric, diagonal, table = _index_tables(d)
    complex_dtype = jnp.result_type(coefficients.dtype, jnp.complex64)
    upper = coefficients[:, symmetric] - 1j * coefficients[:, antisymmetric]
    levels = coefficients[:, :1] + coefficients[:, diagonal] @ jnp.asarray(
        table, dtype=coefficients.dtype
    )
    operators = jnp.zeros((coefficients.shape[0], d, d), dtype=complex_dtype)
    operators = operators.at[:, rows, columns].set(upper.astype(complex_dtype))
    operators = operators.at[:, columns, rows].set(jnp.conj(upper).astype(complex_dtype))
    return operators.at[:, np.arange(d), np.arange(d)].set(levels.astype(complex_dtype))


def coefficients_from_operators(operators):
    """Real coefficient vectors (A, d^2) of Hermitian operators (A, d, d): the inverse of
    operators_from_coefficients (NumPy)."""
    operators = np.asarray(operators)
    d = operators.shape[-1]
    rows, columns, symmetric, antisymmetric, diagonal, table = _index_tables(d)
    coefficients = np.zeros((operators.shape[0], d * d), dtype=operators.real.dtype)
    levels = np.diagonal(operators, axis1=1, axis2=2).real
    coefficients[:, 0] = levels.mean(1)
    coefficients[:, symmetric] = operators[:, rows, columns].real
    coefficients[:, antisymmetric] = operators[:, columns, rows].imag
    coefficients[:, diagonal] = 0.5 * levels @ table.T.astype(levels.dtype)
    return coefficients


def init_parameters(key, num_pixels, num_classes, d, scale, gamma=1.0):
    """Initial coefficient vectors w (L^2, d^2) of the num_pixels pixel operators and v (K, d^2) of the num_classes
    class operators; gamma starts at the given value.

    The coefficients are independent Gaussian numbers of standard deviation scale / sqrt(2 d), and scale / d for the
    identity. They are drawn as the coefficients of the Hermitian matrices (P + P^T)/2 + i (Q - Q^T)/2 of two real
    arrays with Gaussian entries of standard deviation scale / sqrt(d). The Gaussian numbers are drawn in float32 and converted to the
    configured real dtype, so that a given key gives the same initial operators in single and in double precision.
    """
    key_p, key_q = jax.random.split(key)
    std = scale / np.sqrt(d)
    real_dtype = configuration.get_real_dtype()
    draw = lambda subkey: np.asarray(
        std * jax.random.normal(subkey, (num_pixels + num_classes, d, d), dtype=jnp.float32)
    )
    coefficients = coefficients_from_operators(hermitian_from_real(draw(key_p), draw(key_q)))
    coefficients = jnp.asarray(coefficients, dtype=real_dtype)
    return {
        "w": coefficients[:num_pixels],
        "v": coefficients[num_pixels:],
        "log_gamma": jnp.asarray(np.log(gamma), dtype=real_dtype),
    }


def operators_from_parameters(params):
    """All operators of a parameter dict in the joint form.

    Z (L^2 + K, d, d): joint operators Z_a of the paper, the pixel operators X_ij first (a = (i-1)L + j), then the
    class operators Y_k (a = L^2 + k)."""
    return operators_from_coefficients(jnp.concatenate([params["w"], params["v"]], axis=0))


def pixel_and_class_operators(params):
    """Pixel operators X (L^2, d, d) and class operators Y (K, d, d) of a parameter dict."""
    num_pixels = params["w"].shape[0]
    operators = operators_from_parameters(params)
    return operators[:num_pixels], operators[num_pixels:]


def gamma_from_parameters(params):
    """The positive number gamma = exp(log_gamma) of the class probabilities of a parameter dict."""
    return jnp.exp(params["log_gamma"])


def gell_mann_matrices(d):
    """The d^2 - 1 generalised Gell-Mann matrices of dimension d, shape (d^2 - 1, d, d), complex128.

    Order: the symmetric matrices |l><m| + |m><l| and the antisymmetric matrices -i|l><m| + i|m><l| for every l < m,
    then the diagonal matrices sqrt(2 / (l (l + 1))) (sum_{m<l} |m><m| - l |l><l|) for l = 1, ..., d - 1.
    Kimura, Phys. Lett. A 314, 339 (2003), doi:10.1016/S0375-9601(03)00941-1;
    Bertlmann and Krammer, J. Phys. A 41, 235303 (2008), doi:10.1088/1751-8113/41/23/235303.
    """
    matrices = []
    for row in range(d):
        for column in range(row + 1, d):
            symmetric = np.zeros((d, d), complex)
            symmetric[row, column] = symmetric[column, row] = 1
            antisymmetric = np.zeros((d, d), complex)
            antisymmetric[row, column], antisymmetric[column, row] = -1j, 1j
            matrices += [symmetric, antisymmetric]
    for level in range(1, d):
        diagonal = np.zeros(d)
        diagonal[:level], diagonal[level] = 1, -level
        matrices.append(np.sqrt(2 / (level * (level + 1))) * np.diag(diagonal).astype(complex))
    return np.array(matrices)


def gell_mann_coefficients(operators):
    """Coefficients of Hermitian operators (A, d, d) in the Gell-Mann expansion: theta_{a,0} of the identity, shape
    (A,), and theta_{a,mu} of Lambda_mu for mu = 1, ..., d^2 - 1, shape (A, d^2 - 1)."""
    operators = np.asarray(operators)
    d = operators.shape[-1]
    offsets = np.trace(operators, axis1=1, axis2=2).real / d
    coefficients = 0.5 * np.einsum("aij,mji->am", operators, gell_mann_matrices(d)).real
    return offsets, coefficients


def bloch_vector(psi):
    """Generalised Bloch vectors n_mu = <psi|Lambda_mu|psi> of normalised states psi (B, d); returns (B, d^2 - 1)."""
    psi = np.asarray(psi)
    return np.einsum("bi,mij,bj->bm", psi.conj(), gell_mann_matrices(psi.shape[-1]), psi).real


def symmetric_structure_constants(d):
    """d_{mu nu lambda} = Tr[{Lambda_mu, Lambda_nu} Lambda_lambda] / 4, shape (d^2 - 1,) * 3."""
    gell_mann = gell_mann_matrices(d)
    anticommutators = np.einsum("mij,njk->mnik", gell_mann, gell_mann) + np.einsum(
        "nij,mjk->mnik", gell_mann, gell_mann
    )
    return 0.25 * np.einsum("mnik,lki->mnl", anticommutators, gell_mann).real
