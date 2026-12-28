"""qudit_classifier: code of the paper "Energy-based quantum machine learning model for classification with qudits".

This package is the energy-based image classifier that consists of a single qudit (Secs. II and III of the paper).
The two coupled qudits of Sec. IV are in experiments/two_qudits.

Every pixel (i, j) of an image x with L^2 pixels carries a trained Hermitian d x d matrix, the pixel operator X_ij,
and every class k = 1, ..., K a trained Hermitian matrix, the class operator Y_k. An image x and a class vector y in
R^K set the data Hamiltonian, the sum of the image Hamiltonian H_X(x) and the class Hamiltonian H_C(y),

    H_D(x, y) = 1/2 sum_ij (X_ij - x_ij)^2 + 1/2 sum_k (Y_k - y_k)^2,

whose lowest eigenvalue E(x, y) is the energy of the pair. Class k has the class vector y^(k) = kappa (e_k - f), with
e_k the one-hot vector of the class and f the class frequencies of the training set, and the class energy
E_k(x) = E(x, y^(k)). The class of an image is the one of lowest class energy (energy readout). The measurement
readout uses one ground state per image: the qudit is in the class-free state psi_∅, the ground state of H_D(x, 0),
the expectation values ybar_k of the class operators are measured, and the class is the one of lowest single-state
energy Etilde_k = <psi_∅|H_D(x, y^(k))|psi_∅>, which is argmax_k (ybar_k + kappa f_k).

The model runs on Quimera.jax (https://github.com/MarcinPlodzien/Quimera.jax, version 0.1.2 or later): the qudit is
a Quimera register, the Hamiltonian a list of Quimera terms, and ground states, energies with their
Hellmann-Feynman derivatives and expectation values come from quimerajax.ground_states.

Modules
-------
operators       Hermitian parametrisation of the pixel and class operators, Gell-Mann expansion, Bloch vector
ground_state    the Quimera calls for one Hamiltonian: terms, ground energy, ground state, expectation values
model           the two readouts, single-state energies and energy lowerings, the two training losses
training        minimisation of a loss with Adam (Optax), settings of the paper
datasets        MNIST and Fashion-MNIST, scaled to [0, 1] and centred by the mean training image
spin_example    a spin-F qudit with spin operators from Quimera.jax as pixel and class operators

Precision and device
--------------------
Importing the package configures JAX and Quimera.jax in this one place: JAX runs on the CPU and in double precision
(complex128/float64) unless the environment variables JAX_PLATFORMS, QUIMERAJAX_PRECISION or QUIMERAJAX_DEVICE were
set before the import. The runs of the paper used single precision (QUIMERAJAX_PRECISION=single, README.md).
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("QUIMERAJAX_PRECISION", "double")
os.environ.setdefault("QUIMERAJAX_DEVICE", "cpu")

from quimerajax import (
    configuration,
)  # noqa: E402  (reads the two QUIMERAJAX variables on its first import)

if configuration.get_precision() is None:
    configuration.set_precision(os.environ["QUIMERAJAX_PRECISION"])
if configuration.get_device() is None:
    configuration.set_device(os.environ["QUIMERAJAX_DEVICE"])

__version__ = "1.0.0"
