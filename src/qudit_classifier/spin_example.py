"""A spin-F qudit as a classifier with two pixels and two classes, built from spin operators of Quimera.jax.

The pixel operators are X_1 = R F_x / F and X_2 = R F_y / F, and each class operator is a spin component along a unit
vector m_k, Y_k = g (m_k . F) / F, with the spin operators of spin F = (d - 1)/2. The class operators do not commute
with the pixel operators, so the ground state psi_k of the data Hamiltonian H_D(x, y^(k)) differs from the
class-free state psi_∅, the ground state of H_D(x, 0), and the energy lowering Delta_k is nonzero. The tests use
this model to check the bound Etilde_k >= E_k, the decomposition E_k = Etilde_k - Delta_k of the class energy and the
criterion for the energy readout to differ from the measurement readout.

The spin operators are built with Quimera.jax (https://github.com/MarcinPlodzien/Quimera.jax): the qudit is declared
as a site of a Quimera register, and its F_x, F_y and F_z factors come from quimerajax.hybrid_register (precision and
device are set on import of qudit_classifier).
"""

import numpy as np
from quimerajax import hybrid_register, registers

CLASS_DIRECTIONS = ((0.6, 0.0, 0.8), (0.0, 1.0, 0.0))


def spin_operators(d):
    """Spin operators F_x, F_y, F_z of spin F = (d - 1)/2 from Quimera.jax; shape (3, d, d).

    Basis |m = +F>, ..., |m = -F>, the convention of quimerajax.
    """
    register = registers.make_register([registers.qudit(d, "qudit")])
    return np.array(
        [
            np.asarray(hybrid_register.get_local_factor_matrix(register, "qudit", name))
            for name in ("Fx", "Fy", "Fz")
        ]
    )


def spin_classifier(d, radius=2.0, class_strength=3.0, class_directions=CLASS_DIRECTIONS):
    """Pixel operators X (2, d, d) and class operators Y (K, d, d) of the spin classifier, with R = radius,
    g = class_strength and the unit vectors m_k = class_directions[k]."""
    F = spin_operators(d)
    spin = (d - 1) / 2
    pixel_operators = radius / spin * F[:2]
    class_operators = (
        class_strength / spin * np.einsum("kn,nij->kij", np.asarray(class_directions, float), F)
    )
    return pixel_operators, class_operators
