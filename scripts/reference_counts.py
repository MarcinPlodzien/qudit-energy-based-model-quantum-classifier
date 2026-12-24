"""Recount predictions for all 40 reference classifiers."""

from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
results = ROOT / "results"
rows = []
for run in sorted(results.glob("*_seed*.npz")):
    with np.load(run) as raw, np.load(results / "predictions" / run.name) as pred:
        t, a, b = [pred[k].astype(int) for k in ("classes", "energy", "measurement")]
        c, d = a == t, b == t
        assert t.shape == (10000,)
        # The paired decisions use the entire test set. Only the original
        # 2,000-image diagnostic subset stores the per-candidate lowerings.
        true = raw["test_classes"].astype(int)
        delta = raw["test_energy_lowerings"].astype(float)
        lowering = delta[np.arange(len(true)), true]
        diff = (lowering - (delta.sum(1) - lowering) / 9).mean()
        loss = run.stem.split("_")[2]
        rows.append(
            dict(
                run=run.stem,
                energy_correct=c.sum(),
                measurement_correct=d.sum(),
                disagreements=(a != b).sum(),
                energy_only=(c & ~d).sum(),
                measurement_only=(d & ~c).sum(),
                different_both_wrong=((a != b) & ~c & ~d).sum(),
                training_readout_lead=int(c.sum() - d.sum()) * (1 if loss == "energy" else -1),
                true_minus_other_lowering=round(diff, 7),
            )
        )
assert len(rows) == 40
with (results / "paired_sweep.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
