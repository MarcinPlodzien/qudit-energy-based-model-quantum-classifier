"""The stored d = 8 MNIST run: its operators reproduce the stored scores and predictions of both readouts."""

import numpy as np
import pytest

from qudit_classifier.datasets import load_dataset
from qudit_classifier.model import evaluate
from repository_paths import DATA, run_file

RUN = run_file("mnist", 8, "energy", 0)


@pytest.mark.skipif(
    not (DATA / "mnist.npz").exists() or not RUN.exists(), reason="data/ or results/ not prepared"
)
def test_stored_operators_reproduce_stored_predictions():
    with np.load(RUN) as run:
        data = load_dataset("mnist", DATA, int(run["n_train"]), int(run["n_test"]))
        images = data.test[:500]
        out = evaluate(
            run["pixel_operators"].astype(complex),
            run["class_operators"].astype(complex),
            run["class_vectors"].astype(float),
            images,
        )
        for key in ("class_energies", "class_expectations", "single_state_energies"):
            np.testing.assert_allclose(out[key], run[f"test_{key}"][:500], atol=2e-3)
        # The stored runs are in single precision; a predicted class may change only where two scores nearly tie.
        for key in ("energy_prediction", "measurement_prediction"):
            assert np.count_nonzero(out[key] != run[f"test_{key}"][:500]) <= 2
