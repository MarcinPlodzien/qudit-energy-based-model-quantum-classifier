"""Check the archived test decisions without images, checkpoints, JAX or network.

The digest list protects the archived plots and data. For scientific checks
we also count individual outcomes and recompute agreement independently.
Run this in a fresh checkout before writing new experimental results.
"""

import csv
from pathlib import Path
import numpy as np
from package_results import digest, inventory, ROOT, G, F, S, TABLE, BORN
from study import aggregate, recount, checkpoint


def rows(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


def verify_files():
    """Catch missing or altered release data before using any tables."""
    lines = (ROOT / "CHECKSUMS.sha256").read_text().splitlines()
    for line in lines:
        expected, path = line.split("  ", 1)
        if digest(ROOT / path) != expected:
            raise ValueError(f"{path} differs from the archived release")
    manifest = rows(TABLE)
    assert len(manifest) == 90
    for r, (group, file, name, d, seed, loss, mode, shots) in zip(
        manifest, inventory(), strict=True
    ):
        assert (
            r["group"],
            r["path"],
            r["dataset"],
            int(r["d"]),
            int(r["seed"]),
            r["loss"],
            r["gradient_source"],
            int(r["shots_per_basis"]),
        ) == (group, file.as_posix(), name, d, seed, loss, mode, shots)
        assert int(r["steps"]) == 4000
        if (ROOT / file).is_file() and digest(ROOT / file) != r["sha256"]:
            raise ValueError(f"{file} differs from its release checkpoint")
    print(f"Verified {len(lines)} data and figure files and all 90 run settings.")


def compare(row, truth, e, m):
    """Count cases with exactly one correct label and disagreements where both fail."""
    assert truth.shape == e.shape == m.shape == (10000,)
    for y in [truth, e, m]:
        assert np.isin(y, np.arange(10)).all()
    ce, cm = e == truth, m == truth
    counts = dict(
        energy_correct=ce.sum(),
        measurement_correct=cm.sum(),
        disagreements=(e != m).sum(),
        different=(e != m).sum(),
        energy_only=(ce & ~cm).sum(),
        measurement_only=(cm & ~ce).sum(),
        different_both_wrong=((e != m) & ~ce & ~cm).sum(),
    )
    for k, n in counts.items():
        if k in row:
            assert int(row[k]) == n, (row, k, n)
    assert (
        counts["disagreements"]
        == counts["energy_only"] + counts["measurement_only"] + counts["different_both_wrong"]
    )


def reference():
    labels = {}
    truth = {}
    for folder in (Path("results"), F / "results"):
        for path in sorted((ROOT / folder / "predictions").glob("*.npz")):
            name = path.stem.split("_")[0]
            with np.load(path) as r:
                np.testing.assert_array_equal(r["classes"], truth.setdefault(name, r["classes"]))
                labels[path.stem] = (r["energy"], r["measurement"])
    old = rows("results/paired_sweep.csv")
    assert len(labels) == 44 and len(old) == 40
    for r in old:
        compare(r, truth[r["run"].split("_")[0]], *labels[r["run"]])
    extra = rows(F / "paired.csv")
    assert len(extra) == 9
    for r in extra:
        kind = r["training"]
        a, b = ("energy", "measurement") if kind == "separate" else (kind, kind)
        seed = r["seed"]
        compare(
            r,
            truth["fashion"],
            labels[f"fashion_d64_{a}_seed{seed}"][0],
            labels[f"fashion_d64_{b}_seed{seed}"][1],
        )
    print("Recounted both decisions for 44 reference models and the paired 64-level control.")
    return truth


def gradients(truth):
    """Check all paired runs and trace Figure 2 back to the individual predictions."""
    with (
        np.load(ROOT / "results/gradients/predictions.npz") as p,
        np.load(ROOT / "results/gradients/history.npz") as h,
    ):
        matched = rows(G / "summary.csv")
        assert len(matched) == 8 and len(p.files) == 64 and len(h.files) == 92
        for r in matched:
            ds, mode = r["dataset"], r["source"]
            tag = "_shots_per_basis100" if mode == "sampled_measurement_counts" else ""
            prefix = f"{ds}_d8_energy_gradients_from_"
            stem = prefix + mode + tag + "_seed0_steps4000"
            y = p[stem + "_energy"]
            auto = p[prefix + "jax_automatic_differentiation_seed0_steps4000_energy"]
            assert (y == truth[ds]).sum() == int(r["correct"])
            assert (y != auto).sum() == int(r["disagreements_vs_autodiff"])
            assert int(r["shots"]) == (100 if tag else 0)
            checks = h[stem + "_checks"]
            assert checks.shape == (21, 4) and checks[:, 2].max() == float(
                r["max_abs_component_vs_original_jax"]
            )
            if not tag:
                assert checks[:, 2].max() < 2.2e-14 and np.array_equal(y, auto)
        # Recount each change against its matched exact classifier. Check
        # the means and sample SDs after pairing by seed, using all test labels.
        results = recount(truth, p)
        for actual, name in [(results, "runs"), (aggregate(results), "summary")]:
            stored = rows(G / "shots" / (name + ".csv"))
            for calculated, record in zip(actual, stored, strict=True):
                assert {k: str(v) for k, v in calculated.items()} == record
        # Independently recount both readouts for all points of the right
        # column, including the same six exact references as the left column.
        paired = rows(G / "shots/readouts.csv")
        assert len(paired) == len(results) == 30
        with np.load(ROOT / G / "shots/sampled_measurement.npz") as sampled:
            assert len(sampled.files) == 24
            for r, control in zip(paired, results, strict=True):
                ds, seed = r["dataset"], int(r["seed"])
                shots = int(r["shots_per_basis"]) if r["shots_per_basis"] else None
                for key in ("dataset", "seed", "d", "shots_per_basis"):
                    assert r[key] == str(control[key])
                stem = checkpoint(ds, seed, shots).stem
                e = p[stem + "_energy"]
                m = (sampled if shots else p)[stem + "_measurement"]
                compare(r, truth[ds], e, m)
                assert int(r["energy_correct"]) == control["correct"]
        for key in h.files:
            if key.endswith("_history"):
                np.testing.assert_array_equal(h[key][:, 0], np.arange(1, 4001))
                assert np.isfinite(h[key][:, 1]).all()
        table = rows(S / "figure2.csv")
        assert len(table) == 18 and table == rows(S / "summary.csv")
        seen = set()
        for r in table:
            ds, d, seed = r["dataset"], int(r["d"]), int(r["seed"])
            seen.add((ds, d, seed))
            assert r["training"] == "energy" and r["source"] == BORN
            stem = f"{ds}_d{d}_energy_gradients_from_{BORN}_seed{seed}_steps4000"
            e, m = p[stem + "_energy"], p[stem + "_measurement"]
            assert h[stem + "_checks"][:, 2].max() == float(r["max_abs_gradient_error"]) < 1e-8
            compare(r, truth[ds], e, m)
            if d == 6:
                # Check that correct predictions include every class at six levels.
                assert np.all(np.bincount(e[e == truth[ds]], minlength=10) > 0)
        assert seen == {
            (ds, d, s)
            for ds in truth
            for d in [2, 3, 4, 6, 8, 16, 32]
            for s in range(3 if d == 8 else 1)
        }
    print(
        "Verified 46 training histories, 8 matched runs, 18 dimension and 30 shot-study rows for Figure 2."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run checks with Python assertions enabled.")
    verify_files()
    gradients(reference())
    minima = rows("results/minima.csv")
    assert len(minima) == 28 and all(float(r["max_chi"]) < 1 for r in minima)
    print("Checked the curvature criterion for all 28 descent conditions.")
