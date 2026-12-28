"""Stored two-qudit runs: the numbers behind Secs. IV B and IV C from the compact records, and, when the model
files and the images are present, the stored predictions from the stored operators and the equations."""

from pathlib import Path

import numpy as np
import pytest

import core
import data
import stored
import two_qudit_reference as ref

ROOT = Path(__file__).resolve().parents[1]
HALVES, PAIRS = stored.load("halves"), stored.load("pairs")
ACC = {job: stored.accuracies(r) for runs in (HALVES, PAIRS) for job, r in runs.items()}


def model_file(route, *job):
    return stored.RESULTS / route / (stored.stem(*job) + ".npz")


needs_models = pytest.mark.skipif(
    not (model_file("pairs", "same", 4, "explicit", 0).exists() and model_file("halves", "mnist", 6, "explicit", 0).exists()
         and (data.DATA / "mnist.npz").is_file()),
    reason="needs the image data and the two-qudit model files, which are not part of the repository",
)


def params_of(z):
    return {k[2:]: z[k] for k in z if k.startswith("p_")}


# ------------------------------------------------------------------------------------------------ protocol
def test_every_listed_job_has_a_complete_record_with_the_paper_protocol():
    assert len(HALVES) == 22 and len(PAIRS) == 49
    for runs in (HALVES, PAIRS):
        for job, r in runs.items():
            assert r["steps"] == 4000 and r["batch"] == 250 and r["kappa"] == 2.0
            assert np.isfinite(r["loss_history"]).all() and len(r["loss_history"]) == 4000
            assert len(r["labels"]) == len(r["pred_energy"]) == len(r["pred_measurement"]) == 10000
            # no exact tie decides a prediction (argmin would take the first index)
            assert r["smallest_gap_energy"] > 0 and r["smallest_gap_measurement"] > 0


def test_learning_rate_schedule_is_the_paper_one():
    import optax

    s = optax.cosine_decay_schedule(3e-3, 4000, alpha=0.05)
    assert abs(float(s(0)) - 3e-3) < 1e-9 and abs(float(s(4000)) - 1.5e-4) < 1e-9


def test_labels_of_the_records_are_the_test_lists():
    for task in ("same", "fsame", "sum"):
        tp = np.load(stored.STORED / f"test_pairs_{task}.npz")
        for job, r in PAIRS.items():
            if job[0] == task:
                assert np.array_equal(r["labels"], tp["labels"])
    reference = np.load(ROOT / "results/predictions/mnist_d8_energy_seed0.npz")["classes"]
    for r in HALVES.values():
        assert np.array_equal(r["labels"], reference)          # the 10 000 MNIST test labels in the original order


# ------------------------------------------------------------------------------------------------ reference numbers
def test_numbers_of_the_divided_images():
    acc = lambda d, m, s: (100 * ACC["mnist", d, m, s]["acc_energy"], 100 * ACC["mnist", d, m, s]["acc_measurement"])
    d6 = {"single": 95.41, "uncoupled": (96.24, 94.40), "induced": (96.14, 94.92), "explicit": (96.43, 95.17),
          "twobody_class": (96.62, 95.17)}
    for m, want in d6.items():
        e, me = acc(6, m, 0)
        if m == "single":
            assert round(e, 2) == want
        else:
            assert (round(e, 2), round(me, 2)) == want, (m, e, me)
    d8 = {"single": (96.34, None), "uncoupled": (96.71, 95.17), "explicit": (96.83, 95.83), "twobody_class": (97.07, 96.54)}
    vals = {}
    for m, want in d8.items():
        v = np.array([acc(8, m, s) for s in range(3)])
        vals[m] = v
        assert round(v[:, 0].mean(), 2) == want[0], (m, v[:, 0].mean())
        if want[1] is not None:
            assert round(v[:, 1].mean(), 2) == want[1], (m, v[:, 1].mean())
    e, me = acc(8, "induced", 0)
    assert (round(e, 2), round(me, 2)) == (97.04, 96.09)
    assert round(acc(36, "single", 0)[0], 2) == 97.42
    sem = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    # differences with the standard error of the mean of the paired differences (same initialisation)
    reference = {("uncoupled", "single", 0): (0.37, 0.13), ("explicit", "uncoupled", 0): (0.12, 0.07),
             ("twobody_class", "uncoupled", 0): (0.37, 0.09), ("explicit", "uncoupled", 1): (0.67, 0.12),
             ("twobody_class", "uncoupled", 1): (1.37, 0.14)}
    for (a, b, col), (m, s) in reference.items():
        diff = vals[a][:, col] - vals[b][:, col]
        assert (round(diff.mean(), 2), round(sem(diff), 2)) == (m, s), (a, b, col, diff.mean(), sem(diff))
    # numbers of operator coefficients (ln gamma is one more parameter)
    assert HALVES["mnist", 6, "uncoupled", 0]["n_parameters"] - 1 == 28944
    assert HALVES["mnist", 6, "single", 0]["n_parameters"] - 1 == 28584
    assert HALVES["mnist", 36, "single", 0]["n_parameters"] - 1 == 1029024


def test_plot_and_text_numbers_of_the_pair_task():
    def stat(task, d, mode, seeds=(0, 1, 2), key="bal_energy"):
        v = np.array([100 * ACC[task, d, mode, s][key] for s in seeds])
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)

    want = {("same", 4, "uncoupled"): (50.20, 0.50), ("same", 6, "uncoupled"): (49.91, 0.30),
            ("same", 4, "explicit"): (90.88, 0.52), ("same", 6, "explicit"): (94.01, 0.12),
            ("same", 4, "twobody_class"): (93.34, 0.08), ("same", 6, "twobody_class"): (95.54, 0.06),
            ("same", 4, "induced"): (50.08, 0.38)}
    for (task, d, mode), (m, s) in want.items():
        mean, sd = stat(task, d, mode)
        assert (round(mean, 2), round(sd, 2)) == (m, s), (task, d, mode, mean, sd)
    mean, sd = stat("same", 4, "induced@y4")
    assert (round(mean, 1), round(sd, 1)) == (87.5, 2.3), (mean, sd)
    for mode, m in (("uncoupled", 49.63), ("explicit", 95.26), ("twobody_class", 96.42)):
        assert round(stat("same", 8, mode, seeds=(0,))[0], 2) == m
    for mode, m in (("uncoupled", 48.7), ("explicit", 90.5), ("twobody_class", 91.5)):
        assert round(stat("fsame", 6, mode)[0], 1) == m, (mode, stat("fsame", 6, mode))
    # sum task: the reference values are balanced accuracies; the labels of the test list are not equally frequent, so the
    # plain accuracies differ
    assert round(100 * ACC["sum", 4, "uncoupled", 0]["bal_energy"], 1) == 10.2
    assert round(100 * ACC["sum", 4, "twobody_class", 0]["bal_energy"], 1) == 86.7
    assert round(100 * ACC["sum", 4, "uncoupled", 0]["acc_energy"], 2) == 10.62
    assert round(100 * ACC["sum", 4, "twobody_class", 0]["acc_energy"], 2) == 86.68
    # the two readouts agree within a few tenths of a percentage point
    worst = 0
    for d, seeds in ((4, (0, 1, 2)), (6, (0, 1, 2)), (8, (0,))):
        for mode in ("uncoupled", "explicit", "twobody_class"):
            worst = max(worst, abs(stat("same", d, mode, seeds)[0] - stat("same", d, mode, seeds, key="bal_measurement")[0]))
    assert worst < 0.5


def test_induced_model_at_protocol_scale_stays_at_ln2_and_product_states():
    for s in range(3):
        r = PAIRS["same", 4, "induced", s]
        assert abs(r["loss_history"][-100:].mean() - np.log(2)) < 2e-3
        assert r["entropy_largest"] < 1e-3


def test_entropy_numbers_and_claim_true_label_lower():
    out = {mode: (np.mean([PAIRS["same", 6, mode, s]["entropy_true"] for s in range(3)]),
                  np.mean([PAIRS["same", 6, mode, s]["entropy_other"] for s in range(3)]))
           for mode in ("explicit", "twobody_class")}
    assert (round(out["explicit"][0], 2), round(out["explicit"][1], 2)) == (0.33, 0.38)
    assert (round(out["twobody_class"][0], 2), round(out["twobody_class"][1], 2)) == (0.07, 0.12)
    # in all the runs of these two models, also for the divided images, the mean entropy is lower for the true label
    n = 0
    for runs in (HALVES, PAIRS):
        for job, r in runs.items():
            if job[2] in ("explicit", "twobody_class"):
                assert r["entropy_true"] < r["entropy_other"], job
                n += 1
    assert n == 29
    for job, r in PAIRS.items():                                # uncoupled model: product states
        if job[2] == "uncoupled":
            assert r["entropy_largest"] < 1e-9


def test_report_agrees_with_the_reference_values(capsys):
    import report

    report.main(check=True, write=False)
    assert "All numbers agree with the reference values." in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ model files
@pytest.fixture(scope="module")
def mnist():
    return data.load_images("mnist")


@needs_models
def test_compact_records_are_those_of_the_model_files():
    for route, runs in (("halves", HALVES), ("pairs", PAIRS)):
        for job in list(runs)[:6]:
            rec = stored.compact(model_file(route, *job), route)
            for k, v in rec.items():
                assert np.array_equal(v, runs[job][k]), (job, k)


@needs_models
def test_initial_scale(mnist):
    tr, ctr, te, cte = mnist
    # pairs: standard deviation of all entries of the joint vectors (image A, image B, class vector), every image
    # once as A and once as B, both class vectors equally often
    cv = ref.class_vectors([0.5, 0.5], 2.0)
    joint = np.concatenate([tr, tr[::-1], cv[np.arange(len(tr)) % 2]], axis=1)
    assert abs(joint.std() - PAIRS["same", 4, "explicit", 0]["sigma"]) < 1e-9
    # divided images: standard deviation of the entries of [image, class vector of its class] over the training set
    cvA = ref.class_vectors(np.bincount(ctr, minlength=10) / len(ctr), 2.0)
    sA = np.concatenate([tr, cvA[ctr]], axis=1).std()
    assert abs(sA - HALVES["mnist", 6, "uncoupled", 0]["sigma"]) < 1e-9


@needs_models
@pytest.mark.parametrize("mode", ["uncoupled", "induced", "explicit", "twobody_class"])
def test_pair_predictions_follow_from_stored_operators(mnist, mode):
    tr, dtr, te, dte = mnist
    tp = np.load(stored.STORED / "test_pairs_same.npz")
    z = dict(np.load(model_file("pairs", "same", 4, mode, 0)))
    p = params_of(z)
    assert np.array_equal(z["test_labels"], tp["labels"]) and np.array_equal(z["test_digit_A"], tp["digit_A"])
    n = 400
    sl = np.r_[0:n // 2, 5000:5000 + n // 2]                           # same pairs and different pairs
    ev = core.evaluate(p, mode, te[tp["iA"][sl]], te[tp["iB"][sl]], z["cv"], z["f"], 2.0, tp["labels"][sl])
    assert np.abs(ev["E"] - z["test_E"][sl]).max() < 1e-9
    assert np.abs(ev["Etilde"] - z["test_Etilde"][sl]).max() < 1e-9
    assert np.array_equal(ev["pred_energy"], z["test_pred_energy"][sl])
    assert np.array_equal(ev["pred_measurement"], z["test_pred_measurement"][sl])
    assert np.abs(ev["S_ent"] - z["test_S_ent"][sl]).max() < 1e-7
    for i in (0, 1, 5000, 5001):                                       # the printed Hamiltonian, term by term
        for k in range(2):
            H = ref.h_two(mode, p, te[tp["iA"][i]], te[tp["iB"][i]], z["cv"][k])
            assert abs(ref.ground(H)[0] - z["test_E"][i, k]) < 1e-9


@needs_models
@pytest.mark.parametrize("mode", ["uncoupled", "explicit", "twobody_class", "single"])
def test_halves_predictions_follow_from_stored_operators(mnist, mode):
    tr, ctr, te, cte = mnist
    z = dict(np.load(model_file("halves", "mnist", 6, mode, 0)))
    p = params_of(z)
    assert np.array_equal(z["test_classes"], cte)
    n = 200
    if mode == "single":
        t1, t2 = te[:n], None
    else:
        t1, t2 = data.halves(te[:n])
        img = te[:n].reshape(n, 28, 28)                               # left half: columns 0-13, right half: 14-27
        assert np.array_equal(t1.reshape(n, 28, 14), img[:, :, :14]) and np.array_equal(t2.reshape(n, 28, 14), img[:, :, 14:])
    ev = core.evaluate(p, mode, t1, t2, z["cv"], z["f"], 2.0, cte[:n])
    assert np.abs(ev["E"] - z["test_E"][:n]).max() < 1e-9
    assert np.array_equal(ev["pred_energy"], z["test_pred_energy"][:n])
    assert np.array_equal(ev["pred_measurement"], z["test_pred_measurement"][:n])
    for i in (0, 1):
        for k in (0, 7):
            H = ref.h_single(p["t1"], p["y1"], t1[i], z["cv"][k]) if mode == "single" else ref.h_two(mode, p, t1[i], t2[i], z["cv"][k])
            assert abs(ref.ground(H)[0] - z["test_E"][i, k]) < 1e-9
    # class vector row k has its positive entry at k; predictions 0..9 are compared with the labels 0..9
    assert np.array_equal(np.argmax(z["cv"], axis=1), np.arange(10))


@needs_models
def test_uncoupled_pair_model_is_exactly_additive_on_stored_run(mnist):
    """Stored uncoupled model: E_same - E_diff = g(A) + h(B) on real images, for both readouts, Eq. (30)."""
    tr, dtr, te, dte = mnist
    z = dict(np.load(model_file("pairs", "same", 4, "uncoupled", 0)))
    p = params_of(z)
    A, B = te[:6], te[100:106]
    D = np.zeros((6, 6)); Dm = np.zeros((6, 6))
    for i in range(6):
        ev = core.evaluate(p, "uncoupled", np.repeat(A[i:i + 1], 6, 0), B, z["cv"], z["f"], 2.0, np.zeros(6, int))
        D[i] = ev["E"][:, 0] - ev["E"][:, 1]
        Dm[i] = ev["Etilde"][:, 0] - ev["Etilde"][:, 1]
    for M in (D, Dm):                                                  # g_i + h_j has vanishing double differences
        dd = M[1:, 1:] - M[1:, :-1] - M[:-1, 1:] + M[:-1, :-1]
        assert np.abs(dd).max() < 1e-10
