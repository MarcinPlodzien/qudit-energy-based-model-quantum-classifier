"""Check the projective measurements independently of data files and optimizers."""

import numpy as np
import pytest
from tomography import basis, bases, reconstruct, pairs


def measurements():
    """Use complex amplitudes to detect conjugation errors in either quadrature."""
    rng = np.random.default_rng(16)
    v = rng.normal(size=(4, 3, 8)) + 1j * rng.normal(size=(4, 3, 8))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return v, np.abs(np.einsum("tij,bkj->bkti", bases, v)) ** 2


def test_full_coverage():
    assert sorted(pair for group in pairs for pair in group) == list(zip(*np.triu_indices(8, 1)))
    np.testing.assert_allclose(
        bases @ bases.conj().transpose(0, 2, 1), np.broadcast_to(np.eye(8), bases.shape), atol=1e-14
    )


def test_born_reconstruction_and_generator_normalization():
    v, p = measurements()
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-14)
    direct = v[..., None] * v.conj()[..., None, :]
    rho = reconstruct(p, False)
    np.testing.assert_allclose(rho, direct, atol=1e-14)
    means = np.einsum("bkij,mji->bkm", rho, basis[1:])
    expanded = np.eye(8) / 8 + np.einsum("bkm,mij->bkij", means, basis[1:]) / 2
    np.testing.assert_allclose(expanded, direct, atol=1e-14)


def test_sampling_projection():
    _, p = measurements()
    q = np.random.default_rng(23).multinomial(37, p) / 37
    rho = reconstruct(q, True)
    np.testing.assert_allclose(rho @ rho, rho, atol=1e-14)
    np.testing.assert_allclose(np.trace(rho, axis1=-2, axis2=-1), 1, atol=1e-14)
    with pytest.raises(ValueError):
        reconstruct(q[..., 1:, :], False)
