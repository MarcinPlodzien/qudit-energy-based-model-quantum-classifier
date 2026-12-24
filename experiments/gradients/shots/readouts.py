"""Evaluate the two decision rules at every training budget in Figure 2.

This optional reconstruction needs the original images and 30 trained
checkpoints. Run from the repository root. The plotting command works
offline from the resulting CSV. No training or inference sampling occurs.
"""

from pathlib import Path
import sys
import numpy as np
from evaluate import load_data, batch_digest, validate, matrices
from study import SETS, SEEDS, BUDGETS, HERE, checkpoint, write_table

ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from check_results import recompute


def main():
    rows, decisions = [], {}
    digests = {s: batch_digest(s) for s in SEEDS}
    for dataset in SETS:
        x, y, cv = load_data(ROOT / "data", dataset)
        for seed in SEEDS:
            with np.load(checkpoint(dataset, seed, None)) as ref:
                initial = str(ref["initial_sha256"])
            for shots in (*BUDGETS, None):
                path = checkpoint(dataset, seed, shots)
                with np.load(path) as r:
                    validate(r, dataset, seed, shots, cv, initial, digests[seed])
                    energy, q, shared = recompute(
                        matrices(r["w"]), matrices(r["v"]), cv.astype(float), x, chunk=250
                    )
                e = energy.argmin(1).astype("uint8")
                m = shared.argmin(1).astype("uint8")
                # The candidate-independent contribution to each single-state
                # energy cancels. Test this identity before comparing labels.
                alt = -q @ cv.astype(float).T + 0.5 * (cv.astype(float) ** 2).sum(1)
                np.testing.assert_allclose(
                    shared - shared[:, :1], alt - alt[:, :1], atol=1e-9, rtol=0
                )
                np.testing.assert_array_equal(m, alt.argmin(1))
                assert (shared - energy).min() > -1e-9
                rows.append(
                    dict(
                        dataset=dataset,
                        d=8,
                        seed=seed,
                        shots_per_basis=shots or "",
                        energy_correct=int((e == y).sum()),
                        measurement_correct=int((m == y).sum()),
                        disagreements=int((e != m).sum()),
                    )
                )
                if shots is not None:
                    # Only these predictions are absent from the existing archive.
                    decisions[path.stem + "_measurement"] = m
    assert len(rows) == 30 and len(decisions) == 24
    np.savez_compressed(HERE / "sampled_measurement.npz", **decisions)
    write_table(HERE / "readouts.csv", rows)
    print("Evaluated both exact test readouts for 30 classifiers at eight levels.")


if __name__ == "__main__":
    main()
