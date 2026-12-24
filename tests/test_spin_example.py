"""The spin classifier built from Quimera.jax spin operators: single-state energy, energy lowering and class
selection."""

import numpy as np

from qudit_classifier.model import evaluate, get_class_vectors
from qudit_classifier.spin_example import spin_classifier, spin_operators


def test_spin_operators_from_quimera():
    """[F_x, F_y] = i F_z and F_x^2 + F_y^2 + F_z^2 = F (F + 1), in the basis |m = +F>, ..., |m = -F>."""
    d = 6
    F = (d - 1) / 2
    Fx, Fy, Fz = spin_operators(d)
    np.testing.assert_allclose(Fx @ Fy - Fy @ Fx, 1j * Fz, atol=1e-12)
    np.testing.assert_allclose(np.diag(Fz).real, F - np.arange(d), atol=1e-13)
    np.testing.assert_allclose(Fx @ Fx + Fy @ Fy + Fz @ Fz, F * (F + 1) * np.eye(d), atol=1e-12)


def test_energy_lowering_and_class_selection_on_a_spin():
    """E_k = Etilde_k - Delta_k with Delta_k > 0 for noncommuting operators; for equal class frequencies the class
    of lowest single-state energy is the measured class k_meas; and the energy readout prefers class k to k_meas
    exactly when Delta_k - Delta_k_meas > Etilde_k - Etilde_k_meas."""
    X, Y = spin_classifier(d=6)
    class_vectors = get_class_vectors(np.array([0, 1]), 2, kappa=2.0).astype(np.float64)
    rng = np.random.default_rng(3)
    images = 2.5 * rng.normal(size=(400, 2))
    out = evaluate(X, Y, class_vectors, images)
    single_state, energy, lowering = (
        out["single_state_energies"],
        out["class_energies"],
        out["energy_lowerings"],
    )
    assert lowering.min() > 1e-6
    np.testing.assert_allclose(single_state - lowering, energy, atol=1e-12)
    k_meas = out["measurement_prediction"]
    np.testing.assert_array_equal(single_state.argmin(1), k_meas)
    other, rows = 1 - k_meas, np.arange(len(images))
    criterion = (lowering[rows, other] - lowering[rows, k_meas]) > (
        single_state[rows, other] - single_state[rows, k_meas]
    )
    np.testing.assert_array_equal(criterion, out["energy_prediction"] != k_meas)
    assert 0 < criterion.sum() < len(images)
