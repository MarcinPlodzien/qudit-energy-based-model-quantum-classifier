"""Independent expansion and scoring for eight-level checkpoints.

Reconstruction uses only real coefficients, analytic Gell-Mann entries
and NumPy. Neither the JAX solver nor the training loss is called.
"""

import numpy as np


def matrices(w):
    """Expand real coefficients independently of the training library.

    The first column multiplies I. Columns 1 through 56 encode the real
    and imaginary pairs. The last seven give the traceless diagonal part.
    """
    i, j = np.triu_indices(8, 1)
    out = w[:, 0, None, None] * np.eye(8, dtype=complex)
    out[:, i, j] = w[:, 1:57:2] - 1j * w[:, 2:57:2]
    out[:, j, i] = out[:, i, j].conj()
    for k in range(1, 8):
        out += (
            w[:, 56 + k, None, None]
            * np.sqrt(2 / (k * (k + 1)))
            * np.diag([1] * k + [-k] + [0] * (7 - k))
        )
    return out


def H(vec, Z):
    """Build the image or class displacement Hamiltonian for each row of vec."""
    const = 0.5 * sum(z @ z for z in Z)
    return (
        const
        - np.einsum("na,aij->nij", vec, Z)
        + 0.5 * np.eye(8) * (vec * vec).sum(1)[:, None, None]
    )
