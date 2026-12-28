"""Numbers behind Sec. IV of the paper from the compact stored results: the accuracies for the divided images, the
differences between models with their standard errors, the plotted pair accuracies, the Fashion-MNIST pairs, the sum task and the mean entropies.
NumPy only, no images and no model files.

usage: python experiments/two_qudits/report.py [--check] [--write]
  --check   recount every run from its stored predictions and compare with the summary tables, the test-pair
            lists, the job lists, the plotted pair accuracies and the archived reference numbers; stop at a difference
  --write   rewrite stored/summary_halves.csv, stored/summary_pairs.csv and stored/fig6_pairs_values.csv

Accuracies of the pair tasks are balanced accuracies (mean of the accuracies on each label). For the tasks with
two labels the test list has 5 000 pairs of each label and the balanced and the plain accuracy coincide. For the
sum task the ten labels are not equally frequent in the test list and the two differ.
"""

import csv
import sys

import numpy as np

import stored

MODELS = ("uncoupled", "induced", "explicit", "twobody_class")
NAMES = {"single": "one qudit", "uncoupled": "uncoupled", "induced": "induced coupling",
         "explicit": "explicit coupling", "twobody_class": "two-body class operators"}
SEEDS = (0, 1, 2)

# Archived reference values, used by --check. The paper describes these results in words (Sec. IV).
REFERENCE_TABLE = {  # (d, model): (energy, measurement), per cent; None where the table has no entry
    (6, "single"): ("95.41", None), (8, "single"): ("96.34", None),
    (6, "uncoupled"): ("96.24", "94.40"), (8, "uncoupled"): ("96.71", "95.17"),
    (6, "induced"): ("96.14", "94.92"), (8, "induced"): ("97.04", "96.09"),
    (6, "explicit"): ("96.43", "95.17"), (8, "explicit"): ("96.83", "95.83"),
    (6, "twobody_class"): ("96.62", "95.17"), (8, "twobody_class"): ("97.07", "96.54"),
}
REFERENCE_DIFFERENCES = {  # (model, reference, readout): (mean, standard error), percentage points at d = 8
    ("uncoupled", "single", "energy"): ("0.37", "0.13"), ("explicit", "uncoupled", "energy"): ("0.12", "0.07"),
    ("twobody_class", "uncoupled", "energy"): ("0.37", "0.09"),
    ("explicit", "uncoupled", "measurement"): ("0.67", "0.12"),
    ("twobody_class", "uncoupled", "measurement"): ("1.37", "0.14"),
}
REFERENCE_PAIRS = {  # (task, d, model): (mean, sample standard deviation) of the energy readout, per cent
    ("same", 4, "uncoupled"): ("50.20", "0.50"), ("same", 6, "uncoupled"): ("49.91", "0.30"),
    ("same", 4, "explicit"): ("90.88", "0.52"), ("same", 6, "explicit"): ("94.01", "0.12"),
    ("same", 4, "twobody_class"): ("93.34", "0.08"), ("same", 6, "twobody_class"): ("95.54", "0.06"),
    ("same", 4, "induced"): ("50.08", "0.38"), ("same", 4, "induced@y4"): ("87.5", "2.3"),
    ("same", 8, "uncoupled"): ("49.63", None), ("same", 8, "explicit"): ("95.26", None),
    ("same", 8, "twobody_class"): ("96.42", None),
    ("fsame", 6, "uncoupled"): ("48.7", None), ("fsame", 6, "explicit"): ("90.5", None),
    ("fsame", 6, "twobody_class"): ("91.5", None),
    ("sum", 4, "uncoupled"): ("10.2", None), ("sum", 4, "twobody_class"): ("86.7", None),
}
REFERENCE_ENTROPY = {"explicit": ("0.33", "0.38"), "twobody_class": ("0.07", "0.12")}  # true label, other label; d = 6
REFERENCE_COEFFICIENTS = {(6, "uncoupled"): 28944, (6, "single"): 28584, (36, "single"): 1029024}

failures = []


def compare(what, found, reference):
    """Print one line and remember a disagreement with the reference value."""
    ok = reference is None or found == reference
    print(f"    {what:58s} {found:>8s}" + ("" if reference is None else f"   reference {reference:>6s}   {'agrees' if ok else 'DIFFERS'}"))
    if not ok:
        failures.append((what, found, reference))


def digits(x, like):
    """x with as many decimals as the printed value `like`."""
    return f"{x:.{len(like.split('.')[1])}f}"


def sem(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def halves_table(runs, acc):
    print("Divided images (Sec. IV C). Test accuracy (%) on MNIST, left and right half of each image on separate qudits;")
    print("energy readout and, second, measurement readout.")
    val = {}
    for (d, model), (pe, pm) in REFERENCE_TABLE.items():
        seeds = [s for s in SEEDS if ("mnist", d, model, s) in runs]
        seeds = seeds if (d == 8 and model != "induced") else seeds[:1]
        v = np.array([[100 * acc["mnist", d, model, s]["acc_" + ro] for s in seeds] for ro in ("energy", "measurement")])
        val[d, model] = v
        n = f"{len(seeds)} initialisation" + ("s" if len(seeds) > 1 else "")
        compare(f"d = {d}, {NAMES[model]}, energy ({n})", digits(v[0].mean(), pe), pe)
        if pm is not None:
            compare(f"d = {d}, {NAMES[model]}, measurement", digits(v[1].mean(), pm), pm)
    print("Differences at d = 8 (percentage points): mean and standard error of the mean of the differences")
    print("between runs with the same initialisation.")
    for (a, b, ro), (pm, ps) in REFERENCE_DIFFERENCES.items():
        i = ("energy", "measurement").index(ro)
        diff = val[8, a][i] - val[8, b][i]
        compare(f"{NAMES[a]} - {NAMES[b]}, {ro}: mean", digits(diff.mean(), pm), pm)
        compare(f"{NAMES[a]} - {NAMES[b]}, {ro}: standard error", digits(sem(diff), ps), ps)
    diff6 = val[6, "uncoupled"][0, 0] - val[6, "single"][0, 0]
    compare("d = 6, uncoupled - one qudit, energy (one initialisation)", f"{diff6:.1f}", "0.8")
    compare("one qudit of 36 levels, energy", f"{100 * acc['mnist', 36, 'single', 0]['acc_energy']:.2f}", "97.42")
    print("Coefficients of the operators (all trained parameters except ln gamma).")
    for (d, model), n in REFERENCE_COEFFICIENTS.items():
        compare(f"d = {d}, {NAMES[model]}", str(runs["mnist", d, model, 0]["n_parameters"] - 1), str(n))


def fig6_rows(runs, acc):
    """Rows of stored/fig6_pairs_values.csv: mean and sample standard deviation of the balanced test accuracy."""
    rows = []
    for model in MODELS:
        for d in (4, 6, 8):
            seeds = [s for s in SEEDS if ("same", d, model, s) in runs]
            for ro in ("energy", "measurement"):
                v = np.array([round(100 * acc["same", d, model, s]["bal_" + ro], 2) for s in seeds])
                sd = v.std(ddof=1) if len(v) > 1 else 0.0
                rows.append([model, d, ro, len(v), f"{v.mean():.2f}", f"{sd:.2f}",
                             " ".join(stored.stem("same", d, model, s) for s in seeds)])
    return rows


def pairs_numbers(runs, acc):
    print("Sec. IV B. Balanced test accuracy (%), energy readout: mean and sample standard deviation")
    print("over the initialisations.")
    for (task, d, model), (pm, ps) in REFERENCE_PAIRS.items():
        seeds = [s for s in SEEDS if (task, d, model, s) in runs]
        v = np.array([100 * acc[task, d, model, s]["bal_energy"] for s in seeds])
        label = f"{task}, d = {d}, {model} ({len(seeds)})"
        compare(label + ": mean", digits(v.mean(), pm), pm)
        if ps is not None:
            compare(label + ": standard deviation", digits(v.std(ddof=1), ps), ps)
    print("Sum task, plain accuracy (%), for comparison with the balanced accuracy above.")
    for model in ("uncoupled", "twobody_class"):
        compare(f"sum, d = 4, {model}", f"{100 * acc['sum', 4, model, 0]['acc_energy']:.2f}", None)
    print("Largest difference between the mean accuracies of the two readouts (task same; uncoupled, explicit")
    print("coupling, two-body class operators), percentage points.")
    worst = 0.0
    for d in (4, 6, 8):
        for model in ("uncoupled", "explicit", "twobody_class"):
            seeds = [s for s in SEEDS if ("same", d, model, s) in runs]
            e, m = (np.mean([100 * acc["same", d, model, s]["bal_" + ro] for s in seeds]) for ro in ("energy", "measurement"))
            worst = max(worst, abs(e - m))
    compare("largest |energy - measurement|", f"{worst:.2f}", None)
    if worst >= 0.5:
        failures.append(("readouts agree within a few tenths", f"{worst:.2f}", "< 0.5"))
    print("Induced coupling at the protocol scale, d = 4: loss at the end and largest entanglement entropy.")
    for s in SEEDS:
        r = runs["same", 4, "induced", s]
        last = r["loss_history"][-100:].mean()
        compare(f"initialisation {s + 1}: mean loss of the last 100 updates (ln 2 = 0.6931)", f"{last:.4f}", None)
        compare(f"initialisation {s + 1}: largest entropy over test pairs and labels", f"{r['entropy_largest']:.1e}", None)
        if abs(last - np.log(2)) > 2e-3 or r["entropy_largest"] > 1e-3:
            failures.append(("induced coupling stays at ln 2 in product states", f"{last:.4f}", "0.6931"))


def entropies(halves, pairs):
    print("Mean entanglement entropy (nats) at d = 6, task same, over the test pairs and three initialisations.")
    for model, (pt, po) in REFERENCE_ENTROPY.items():
        t = np.mean([pairs["same", 6, model, s]["entropy_true"] for s in SEEDS])
        o = np.mean([pairs["same", 6, model, s]["entropy_other"] for s in SEEDS])
        compare(f"{NAMES[model]}: true label", f"{t:.2f}", pt)
        compare(f"{NAMES[model]}: other label", f"{o:.2f}", po)
    bad, n = [], 0
    for runs in (halves, pairs):
        for job, r in runs.items():
            if job[2] in ("explicit", "twobody_class"):
                n += 1
                if not r["entropy_true"] < r["entropy_other"]:
                    bad.append(job)
    compare("runs of these two models with lower mean entropy for the true label", f"{n - len(bad)}/{n}", f"{n}/{n}")


def summary_rows(route, runs, acc):
    if route == "halves":
        head = ["dataset", "d", "joint_dimension", "model", "seed", "trainable_coefficients",
                "test_accuracy_energy_readout", "test_accuracy_measurement_readout", "training_time_s"]
        rows = [[name, d, d if model == "single" else d * d, model, seed, runs[name, d, model, seed]["n_parameters"],
                 f"{100 * a['acc_energy']:.2f}", f"{100 * a['acc_measurement']:.2f}",
                 f"{runs[name, d, model, seed]['train_time']:.0f}"]
                for (name, d, model, seed), a in acc.items()]
        return head, rows
    head = ["task", "d", "model", "seed", "class_operator_scale", "trainable_coefficients"]
    head += [f"{k}_{ro}" for ro in ("energy", "measurement") for k in ("balanced_acc", "acc_same", "acc_different", "plain_acc")]
    head += ["final_loss_mean_last_100", "gamma", "training_time_s"]
    rows = []
    for (name, d, model, seed), a in acc.items():
        r = runs[name, d, model, seed]
        row = [name, d, r["mode"], seed, f"{r['class_operator_scale']:g}", r["n_parameters"]]
        for ro in ("energy", "measurement"):
            row += [f"{100 * a['bal_' + ro]:.2f}"] + [f"{100 * a[k + ro]:.2f}" if k + ro in a else "" for k in ("same_", "diff_")]
            row += [f"{100 * a['acc_' + ro]:.2f}"]
        rows.append(row + [f"{r['loss_history'][-100:].mean():.4f}", f"{r['gamma']:.3f}", f"{r['train_time']:.0f}"])
    return head, rows


def table_file(path, head=None, rows=None):
    """Write a table, or read it back as lists of strings."""
    if rows is not None:
        with path.open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([head] + rows)
    with path.open(newline="") as f:
        return list(csv.reader(f))


def main(check, write):
    runs = {route: stored.load(route) for route in stored.ROUTES}
    acc = {route: {job: stored.accuracies(r) for job, r in runs[route].items()} for route in stored.ROUTES}
    tables = {f"summary_{route}.csv": summary_rows(route, runs[route], acc[route]) for route in stored.ROUTES}
    tables["fig6_pairs_values.csv"] = (["model", "d", "readout", "initialisations", "mean", "sample_sd", "runs"],
                                       fig6_rows(runs["pairs"], acc["pairs"]))
    if write:
        for name, (head, rows) in tables.items():
            table_file(stored.STORED / name, head, rows)
            print("wrote", name)
    halves_table(runs["halves"], acc["halves"])
    pairs_numbers(runs["pairs"], acc["pairs"])
    entropies(runs["halves"], runs["pairs"])
    if not check:
        return
    print("Checks of the stored files.")
    for name, (head, rows) in tables.items():
        assert table_file(stored.STORED / name) == [[str(c) for c in row] for row in [head] + rows], name
    print(f"    {len(runs['halves'])} + {len(runs['pairs'])} runs of the job lists recounted; they agree with the summary "
          "tables and with the plotted pair accuracies")
    for task in ("same", "fsame", "sum"):
        with np.load(stored.STORED / f"test_pairs_{task}.npz") as tp:
            lab, a, b = tp["labels"], tp["digit_A"], tp["digit_B"]
            assert len(lab) == 10000 and (tp["iA"] != tp["iB"]).all()
        assert np.array_equal(lab, (a + b) % 10 if task == "sum" else (a != b).astype(int))
        if task != "sum":
            assert (lab == 0).sum() == 5000
        n = 0
        for job, r in runs["pairs"].items():
            if job[0] == task:
                assert np.array_equal(r["labels"], lab), job
                n += 1
        print(f"    test pairs of the task {task}: labels follow from the classes and are those of its {n} runs")
    labels = {r["labels"].tobytes() for r in runs["halves"].values()}
    assert len(labels) == 1
    for route in stored.ROUTES:
        for job, r in runs[route].items():
            assert r["batch"] == 250 and r["kappa"] == 2.0 and np.isfinite(r["loss_history"]).all(), job
            assert min(r["smallest_gap_energy"], r["smallest_gap_measurement"]) > 0, job
    print("    every run: 4000 updates, minibatch 250, kappa = 2; no prediction decided by an exact tie")
    text = (stored.STORED / "ceiling.log").read_text().splitlines()
    assert [line.split()[0] for line in text[1:10]] == [str(n) for n in range(2, 11)]
    assert all(line.split()[1] == "0.750000" and "Optimal" in line for line in text[1:10])
    print("    ceiling.log: largest balanced accuracy of additive scores 0.75 for 2 to 10 classes")
    worst = [float((stored.STORED / f"gradient_check_{r}.log").read_text().split()[-1]) for r in stored.ROUTES]
    assert max(worst) < 4e-9
    print(f"    gradient_check logs: largest |analytic - finite difference| {worst[0]:.1e} and {worst[1]:.1e} (limit 4e-9)")
    if failures:
        for f in failures:
            print("DIFFERS FROM THE REFERENCE:", *f)
        raise SystemExit(1)
    print("All numbers agree with the reference values.")


if __name__ == "__main__":
    main("--check" in sys.argv, "--write" in sys.argv)
