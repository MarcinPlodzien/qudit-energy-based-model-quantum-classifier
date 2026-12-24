"""Reproduce Table II using stored test counts. Average before rounding."""

from pathlib import Path
import csv
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["dataset"], int(row["d"]), int(row["seed"])


def main():
    born = rows("experiments/gradients/sweep/figure2.csv")
    trained = {key(r): r for r in rows("results/checks.csv") if r["loss"] == "measurement"}
    pairs = {}
    for row in born:
        ds, d, seed = key(row)
        other = trained[ds, d, seed]
        # The two partitions together cover all 10,000 test examples.
        correct = round(
            2000 * float(other["measurement_accuracy_first"])
            + 8000 * float(other["measurement_accuracy_remaining"])
        )
        pairs.setdefault((ds, d), []).append(
            (int(row["energy_correct"]), int(row["measurement_correct"]), correct)
        )
    wins = 0
    print("d     MNIST (energy, measurement)   Fashion-MNIST (energy, measurement)")
    for d in (2, 3, 4, 6, 8, 16, 32):
        numbers = []
        for ds in ("mnist", "fashion"):
            runs = pairs[ds, d]
            assert len(runs) == (3 if d == 8 else 1)
            e, m, matched = (mean(v) / 100 for v in zip(*runs))
            numbers.extend([e, matched])
            wins += e > matched
            if d == 8:
                assert all(a > c for a, b, c in runs)
                print(f"{ds}, d=8, gaps in percentage points: {e-m:.2f} and {e-matched:.2f}")
        print(d, *(f"{n:.2f}" for n in numbers))
    assert wins == 11
    print("Higher energy-readout accuracy in", wins, "of", len(pairs), "comparisons.")


if __name__ == "__main__":
    main()
