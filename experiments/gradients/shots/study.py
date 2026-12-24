"""Experimental design and paired outcomes for the eight-level shot sweep.

All training budgets use the same test examples, class-frequency vectors, seeds
and minibatch sequence. Each horizontal position in the plot is a number of
draws per basis, candidate and training example. Test energies remain exact.
The exact Born reference has no finite budget, represented by None internally.
"""

from pathlib import Path
import csv
from statistics import mean, stdev

import numpy as np

SETS = ("mnist", "fashion")
SEEDS = (0, 1, 2)
BUDGETS = (1, 10, 100, 1000)
COUNTS = "sampled_measurement_counts"
BORN = "exact_born_probabilities"
HERE = Path(__file__).resolve().parent


def checkpoint(dataset, seed, shots):
    """Reuse the matched 100-shot runs and all six exact probability runs."""
    name = f"{dataset}_d8_energy_gradients_from_"
    if shots is None:
        folder = HERE.parent if seed == 0 else HERE.parent / "sweep"
        source = BORN
    else:
        folder = HERE.parent if (seed, shots) == (0, 100) else HERE
        source = f"{COUNTS}_shots_per_basis{shots}"
    return folder / "results" / f"{name}{source}_seed{seed}_steps4000.npz"


def paired_row(dataset, seed, shots, truth, reference, prediction):
    """Decompose a change in accuracy into lost, gained and changed errors."""
    assert truth.shape == reference.shape == prediction.shape == (10000,)
    for labels in (truth, reference, prediction):
        assert np.isin(labels, np.arange(10)).all()
    exact, fitted = reference == truth, prediction == truth
    lost = int((exact & ~fitted).sum())
    gained = int((~exact & fitted).sum())
    other = int((~exact & ~fitted & (reference != prediction)).sum())
    different = int((reference != prediction).sum())
    correct = int(fitted.sum())
    assert correct - exact.sum() == gained - lost
    assert different == lost + gained + other
    return dict(
        dataset=dataset,
        d=8,
        seed=seed,
        source=BORN if shots is None else COUNTS,
        shots_per_basis="" if shots is None else shots,
        simulated_preparations=(shots or 0) * 15 * 10 * 250 * 4000,
        correct=correct,
        accuracy_pct=correct / 100,
        exact_correct=int(exact.sum()),
        difference_pp=(gained - lost) / 100,
        lost=lost,
        gained=gained,
        changed_both_wrong=other,
        disagreements=different,
    )


def aggregate(rows):
    """Give each training seed equal weight. The SD has denominator n-1.

    Seed-wise differences are formed before aggregation. This preserves the
    pairing with the noiseless run initialized from the same parameters.
    """
    assert len(rows) == len(SETS) * len(SEEDS) * (len(BUDGETS) + 1)
    results = []
    for dataset in SETS:
        for shots in (*BUDGETS, None):
            code = "" if shots is None else str(shots)
            group = [
                r for r in rows if r["dataset"] == dataset and str(r["shots_per_basis"]) == code
            ]
            assert sorted(int(r["seed"]) for r in group) == list(SEEDS)
            expected = BORN if shots is None else COUNTS
            assert all(r["source"] == expected for r in group)
            row = dict(
                dataset=dataset, d=8, source=expected, shots_per_basis=code, n_seeds=len(group)
            )
            for metric in ("accuracy_pct", "difference_pp", "disagreements"):
                values = [float(r[metric]) for r in group]
                row[metric + "_mean"] = round(mean(values), 6)
                row[metric + "_sample_sd"] = round(stdev(values), 6)
            results.append(row)
    return results


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    """Replace a table only after its complete set of rows has been validated."""
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def recount(truth, predictions):
    """Rebuild all 30 rows directly from the compact decision archive."""
    rows = []
    for ds in SETS:
        for seed in SEEDS:

            def labels(shots):
                return predictions[checkpoint(ds, seed, shots).stem + "_energy"]

            exact = labels(None)
            for shots in (*BUDGETS, None):
                rows.append(paired_row(ds, seed, shots, truth[ds], exact, labels(shots)))
    return rows
