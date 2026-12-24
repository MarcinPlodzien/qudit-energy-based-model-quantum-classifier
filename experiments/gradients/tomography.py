"""Projective tomography of one eight-level system, using fifteen bases.

Rows of bases[t] are measurement bras. Basis 0 reads populations. Each of the
seven masks contributes consecutive real and complex bases. Each unordered
pair occurs exactly once. Positive and negative outcomes are adjacent.
The last two axes of q are basis (15) and outcome (8). All leading batch
and class axes are preserved.
"""

import numpy as np
from qudit_classifier.operators import gell_mann_matrices

d = 8
I = np.eye(d, dtype=complex)
basis = np.concatenate([I[None], gell_mann_matrices(d)])
# Each nonzero three-bit mask pairs up all eight levels. Rows are measurement bras.
bases = [I]
pairs = []
for mask in range(1, 8):
    group = [(i, i ^ mask) for i in range(d) if i < (i ^ mask)]
    assert len(group) == 4
    pairs.append(group)
    for phase in (1, 1j):
        bases.append(
            np.stack(
                [
                    (I[i] + sgn * phase.conjugate() * I[j]) / np.sqrt(2)
                    for i, j in group
                    for sgn in (1, -1)
                ]
            )
        )
bases = np.array(bases)
assert (
    len(set(sum(pairs, []))) == 28
    and np.max(np.abs(bases @ bases.conj().transpose(0, 2, 1) - I)) < 1e-14
)


def reconstruct(q, project):
    """Invert basis probabilities or frequencies to a Hermitian density matrix.

    For a pair i < j the difference of the real outcomes is 2 Re rho_ij.
    The bra corresponding to (|i> + i|j>)/sqrt(2) contains -i. Therefore
    the imaginary outcome difference is -2 Im rho_ij. Sampling can produce
    a nonpositive matrix. For pure-state estimation take its top eigenvector.
    """
    if q.shape[-2:] != (15, 8):
        raise ValueError("Expected 15 bases with eight outcomes per basis")
    rho = q[..., 0, :, None] * I
    for m, group in enumerate(pairs):
        for l, (i, j) in enumerate(group):
            x = q[..., 2 * m + 1 : 2 * m + 3, 2 * l] - q[..., 2 * m + 1 : 2 * m + 3, 2 * l + 1]
            rho[..., i, j] = (x[..., 0] - 1j * x[..., 1]) * 0.5
            rho[..., j, i] = rho[..., i, j].conj()
    if project:
        v = np.linalg.eigh(rho)[1][..., -1:]
        rho = v @ v.conj().swapaxes(-2, -1)
    return rho
