"""Check the pairing and error-bar convention independently of the trained weights."""

import numpy as np
import pytest
from study import BUDGETS, SEEDS, SETS, aggregate, checkpoint, paired_row


def test_disagreement_is_not_an_accuracy_difference():
    truth = np.zeros(10000, dtype=int)
    exact = np.array(truth)
    sampled = np.array(truth)
    exact[:2] = [1, 1]
    sampled[1:3] = [2, 2]
    r = paired_row("mnist", 0, 10, truth, exact, sampled)
    assert r["difference_pp"] == 0 and r["disagreements"] == 3
    assert (r["lost"], r["gained"], r["changed_both_wrong"]) == (1, 1, 1)


def test_paired_statistics_and_incomplete_sweep():
    truth = np.zeros(10000, dtype=int)
    rows = []
    for ds in SETS:
        for seed in SEEDS:
            reference = truth.copy()
            reference[: 100 * seed] = 1
            sampled = reference.copy()
            sampled[-50:] = 1
            for shots in (*BUDGETS, None):
                y = reference if shots is None else sampled
                rows.append(paired_row(ds, seed, shots, truth, reference, y))
    for group in aggregate(rows):
        assert group["accuracy_pct_sample_sd"] == 1.0
        assert group["difference_pp_sample_sd"] == 0.0
        assert group["difference_pp_mean"] == (-0.5 if group["shots_per_basis"] else 0.0)
    with pytest.raises(AssertionError):
        aggregate(rows[:-1])


def test_archive_reuses_the_two_matched_runs():
    paths = {checkpoint(ds, seed, shots) for ds in SETS for seed in SEEDS for shots in BUDGETS}
    assert len(paths) == 24
    assert sum(p.parent.parent.name == "shots" for p in paths) == 22
    assert checkpoint("mnist", 0, 100).parent.parent.name == "gradients"
