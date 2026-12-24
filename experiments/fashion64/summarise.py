"""Count paired test outcomes by seed. Aggregate in percentage points across paired runs."""

from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "results"
EXTRA = HERE / "results"
LOSSES = ("energy", "measurement")
SETTINGS = dict(
    dataset="fashion",
    d=64,
    n_train=20000,
    n_test=2000,
    kappa=2.0,
    steps=4000,
    batch_size=250,
    learning_rate=0.003,
)


def paired(truth, a, b, condition, seed):
    """Distinguish the difference in correct counts from all changed predictions."""
    assert truth.shape == a.shape == b.shape == (10000,)
    ca, cb = a == truth, b == truth
    e, m, wrong = (int(mask.sum()) for mask in (ca & ~cb, cb & ~ca, ~ca & ~cb & (a != b)))
    assert e + m + wrong == (a != b).sum()
    assert ca.sum() - cb.sum() == e - m
    return dict(
        training=condition,
        seed=seed,
        energy_correct=int(ca.sum()),
        measurement_correct=int(cb.sum()),
        energy_only=e,
        measurement_only=m,
        different_both_wrong=wrong,
        different=e + m + wrong,
        energy_minus_measurement_pp=(e - m) / 100,
    )


def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    results = []
    for condition in (*LOSSES, "separate"):
        group = [r for r in rows if r["training"] == condition]
        assert [r["seed"] for r in group] == [0, 1, 2]
        row = dict(training=condition)
        for key in [
            "energy_correct",
            "measurement_correct",
            "energy_minus_measurement_pp",
            "different",
        ]:
            v = np.array([r[key] for r in group]) / (1 if key.endswith("_pp") else 100)
            label = key.replace("_correct", "_pct").replace("different", "disagree_pct")
            row[label + "_mean"] = round(float(v.mean()), 6)
            row[label + "_sample_sd"] = round(float(v.std(ddof=1)), 6)
        results.append(row)
    return results


def collect():
    """Join the reference seed and the follow-up seeds on their shared test labels."""
    truth = None
    rows = []
    for seed, folder in enumerate([BASE, EXTRA, EXTRA]):
        checks = {r["run"]: r for r in csv.DictReader(open(folder / "checks.csv"))}
        matched = {}
        for loss in LOSSES:
            stem = f"fashion_d64_{loss}_seed{seed}"
            audit = checks[stem]
            with (
                np.load(folder / (stem + ".npz")) as run,
                np.load(folder / "predictions" / (stem + ".npz")) as f,
            ):
                for k, v in dict(SETTINGS, loss=loss, seed=seed).items():
                    assert run[k].item() == v, (stem, k)
                assert int(run["history"][-1, 0]) == 3999
                assert run["pixel_operators"].dtype == np.complex64
                if truth is None:
                    truth = f["classes"]
                np.testing.assert_array_equal(f["classes"], truth)
                for key in LOSSES:
                    assert int(audit[key + "_changed"]) == 0, f"Inspect near ties for {stem} {key}"
                    np.testing.assert_array_equal(run[f"test_{key}_prediction"], f[key][:2000])
                    for split, subset in [
                        ("first", slice(0, 2000)),
                        ("remaining", slice(2000, None)),
                    ]:
                        assert (f[key][subset] == truth[subset]).mean() == float(
                            audit[f"{key}_accuracy_{split}"]
                        )
                rows.append(paired(truth, f["energy"], f["measurement"], loss, seed))
                matched[loss] = f[loss]
        rows.append(paired(truth, matched["energy"], matched["measurement"], "separate", seed))
    return rows


if __name__ == "__main__":
    rows = collect()
    means = summary(rows)
    write_csv("paired.csv", rows)
    write_csv("summary.csv", means)
    print((HERE / "paired.csv").read_text())
    print((HERE / "summary.csv").read_text())
