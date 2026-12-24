"""Test configuration: CPU and double precision, chosen before qudit_classifier (and with it JAX and Quimera.jax) is
imported, so that the identities can be checked against finite differences. The fixture is a small random model
(5 pixels, K = 3 classes, d = 4)."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["QUIMERAJAX_PRECISION"] = "double"
os.environ["QUIMERAJAX_DEVICE"] = "cpu"

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import qudit_classifier  # noqa: E402,F401
from qudit_classifier.model import get_class_vectors  # noqa: E402
from qudit_classifier.operators import init_parameters  # noqa: E402

NUM_PIXELS, NUM_CLASSES, DIM = 5, 3, 4


@pytest.fixture
def small_model():
    """Random parameters, the class vectors y^(k) as rows (K, K), images (6, L^2) and their classes (6,)."""
    rng = np.random.default_rng(1)
    params = init_parameters(
        jax.random.PRNGKey(3), NUM_PIXELS, NUM_CLASSES, DIM, scale=1.0, gamma=1.7
    )
    class_vectors = get_class_vectors(
        np.array([0, 1, 2, 2, 1, 0, 2]), NUM_CLASSES, kappa=2.0
    ).astype(np.float64)
    images = rng.normal(size=(6, NUM_PIXELS))
    classes = np.array([0, 2, 1, 1, 0, 2])
    return params, class_vectors, images, classes
