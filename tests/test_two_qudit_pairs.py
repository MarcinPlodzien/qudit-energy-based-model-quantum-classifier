"""Pair task (experiments/two_qudits/pairs.py, stored test-pair lists) and the bound of 75 % for additive scores."""
import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chisquare

import pairs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "experiments/two_qudits/stored"
needs_images = pytest.mark.skipif(
    not all((DATA / f"{name}.npz").is_file() for name in ("mnist", "fashion_mnist")),
    reason="needs the image data (python reproduce.py data)",
)


@pytest.fixture(scope="module")
def mnist():
    with np.load(DATA / "mnist.npz") as z:
        return z["train_classes"][:20000].astype(int).ravel(), z["test_classes"][:10000].astype(int).ravel()


@needs_images
def test_draw_pairs_same_task_distribution(mnist):
    dtr, _ = mnist
    cidx = pairs.class_index(dtr)
    assert sorted(np.concatenate(cidx)) == list(range(20000))          # every training image, once
    rng = np.random.default_rng(0)
    n = 90000
    iA, iB, a, b, lab = pairs.draw_pairs(rng, cidx, n, "same")
    assert (lab == 0).sum() == n // 2 and (lab == 1).sum() == n - n // 2          # balanced: exactly half
    assert np.array_equal(dtr[iA], a) and np.array_equal(dtr[iB], b)              # digits belong to the images
    assert np.array_equal(lab == 0, a == b)                                       # "same" is defined by the digit
    assert (iA != iB).all()                                                       # never an image with itself
    same, diff = lab == 0, lab == 1
    assert chisquare(np.bincount(a[same], minlength=10)).pvalue > 1e-3            # digit uniform for same pairs
    cells = np.bincount(a[diff] * 10 + b[diff], minlength=100).reshape(10, 10)
    assert np.all(np.diag(cells) == 0)
    assert chisquare(cells[~np.eye(10, dtype=bool)]).pvalue > 1e-3                # 90 ordered pairs uniform
    # both orderings occur equally often: (a, b) and (b, a)
    up, lo = cells[np.triu_indices(10, 1)], cells.T[np.triu_indices(10, 1)]
    z = (up - lo) / np.sqrt(up + lo)
    assert np.abs(z).max() < 4.5
    # images uniform within the class (first image of same pairs of digit 3)
    c3 = cidx[3]
    cnt = np.bincount(np.searchsorted(c3, iA[same & (a == 3)]), minlength=len(c3))
    assert chisquare(cnt).pvalue > 1e-4
    # for every image, the two kinds of pairs are equally probable given its digit (used in Sec. IV B):
    # P(same | digit of A = a) = 1/2 for every a
    for dgt in range(10):
        frac = (lab[a == dgt] == 0).mean()
        assert abs(frac - 0.5) < 5 * 0.5 / np.sqrt((a == dgt).sum())
        fracb = (lab[b == dgt] == 0).mean()
        assert abs(fracb - 0.5) < 5 * 0.5 / np.sqrt((b == dgt).sum())


@needs_images
def test_draw_pairs_sum_task(mnist):
    dtr, _ = mnist
    cidx = pairs.class_index(dtr)
    iA, iB, a, b, lab = pairs.draw_pairs(np.random.default_rng(1), cidx, 50000, "sum")
    assert np.array_equal(lab, (a + b) % 10)
    assert np.array_equal(dtr[iA], a) and np.array_equal(dtr[iB], b) and (iA != iB).all()
    assert chisquare(np.bincount(lab, minlength=10)).pvalue > 1e-3
    assert np.allclose(pairs.class_frequencies("sum"), 0.1) and np.allclose(pairs.class_frequencies("same"), 0.5)


@needs_images
@pytest.mark.parametrize("name,task,stream", [("same", "same", 1), ("sum", "sum", 2)])
def test_stored_test_pairs_are_test_images_and_reproducible(mnist, name, task, stream):
    dtr, dte = mnist
    tp = np.load(RES / f"test_pairs_{name}.npz")
    iA, iB, a, b, lab = (tp[k] for k in ("iA", "iB", "digit_A", "digit_B", "labels"))
    assert len(lab) == 10000 and iA.max() < 10000 and iB.max() < 10000 and iA.min() >= 0
    assert np.array_equal(dte[iA], a) and np.array_equal(dte[iB], b)               # digits of TEST images
    assert (iA != iB).all()
    if task == "same":
        assert np.array_equal(lab == 0, a == b) and (lab == 0).sum() == 5000
    else:
        assert np.array_equal(lab, (a + b) % 10)
    assert all(np.array_equal(x, y) for x, y in zip(pairs.generate_test_pairs(name, dte), (iA, iB, a, b, lab)))
    # the list is the one drawn with the documented generator
    r = pairs.draw_pairs(np.random.default_rng([2026, 12, 23, stream]), pairs.class_index(dte), 10000, task)
    for x, y in zip(r, (iA, iB, a, b, lab)):
        assert np.array_equal(x, y)
    # the test list is not what the generator would give on the TRAINING digits (guards against a swapped split)
    r2 = pairs.draw_pairs(np.random.default_rng([2026, 12, 23, stream]), pairs.class_index(dtr), 10000, task)
    assert not np.array_equal(r2[0], iA)


@needs_images
def test_fashion_test_pairs(mnist):
    with np.load(DATA / "fashion_mnist.npz") as z:
        dte = z["test_classes"][:10000].astype(int).ravel()
    tp = np.load(RES / "test_pairs_fsame.npz")
    assert np.array_equal(dte[tp["iA"]], tp["digit_A"]) and np.array_equal(dte[tp["iB"]], tp["digit_B"])
    assert np.array_equal(tp["labels"] == 0, tp["digit_A"] == tp["digit_B"]) and (tp["labels"] == 0).sum() == 5000
    assert all(np.array_equal(x, tp[k]) for x, k in zip(pairs.generate_test_pairs("fsame", dte), ("iA", "iB", "digit_A", "digit_B", "labels")))


@needs_images
def test_no_test_image_is_a_training_image():
    """Pixel-level check that the 10 000 test images do not occur among the first 20 000 training images."""
    import hashlib
    for name in ("mnist", "fashion_mnist"):
        with np.load(DATA / f"{name}.npz") as z:
            tr = z["train_images"][:20000].reshape(20000, -1)
            te = z["test_images"][:10000].reshape(10000, -1)
        htr = {hashlib.md5(r.tobytes()).digest() for r in tr}
        dup = sum(hashlib.md5(r.tobytes()).digest() in htr for r in te)
        print(name, "test images identical to a training image:", dup)
        assert dup == 0


def test_balanced_accuracy_function():
    lab = np.array([0, 0, 0, 0, 1, 1])
    pred = np.array([0, 0, 0, 1, 1, 0])
    assert abs(pairs.balanced_accuracy(pred, lab, 2) - 0.5 * (0.75 + 0.5)) < 1e-15
    assert abs(pairs.balanced_accuracy(np.zeros(6, int), lab, 2) - 0.5) < 1e-15    # one answer for all pairs: 50 %


# ------------------------------------------------------------------------------------------------ ceiling
def balanced(Z):
    """Z[a, b] True where the rule answers 'same'. Same pairs uniform on the diagonal, different pairs uniform on
    the n (n - 1) ordered off-diagonal cells (the distribution of pairs.draw_pairs)."""
    n = len(Z)
    return 0.5 * (np.trace(Z) / n + 1 - (Z.sum() - np.trace(Z)) / (n * (n - 1)))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_ceiling_exhaustive_over_all_additive_rules_on_digits(n):
    """The sign pattern of g_a + h_b depends only on the order of the 2n numbers g_a and -h_b, so
    g in {1..n}^n and -h in {0.5, 1.5, ..., n + 0.5}^n realise every pattern."""
    best = 0.0
    gs = np.array(list(itertools.product(range(1, n + 1), repeat=n)), float)
    for t in itertools.product(np.arange(n + 1) + 0.5, repeat=n):
        Z = gs[:, :, None] > np.array(t)[None, None, :]
        diag = np.trace(Z, axis1=1, axis2=2)
        acc = 0.5 * (diag / n + 1 - (Z.sum((1, 2)) - diag) / (n * (n - 1)))
        best = max(best, acc.max())
    assert abs(best - 0.75) < 1e-12


def test_ceiling_n10_random_search_and_paper_rule():
    rng = np.random.default_rng(0)
    n, best = 10, 0.0
    for _ in range(100000):
        g, h = rng.normal(size=n), rng.normal(size=n) + rng.normal()
        best = max(best, balanced(g[:, None] + h[None, :] < 0))
    assert best <= 0.75 + 1e-12
    # a rule that reaches the bound: g(A) = -a, h(B) = b - 1/2, answer "same" when g + h < 0
    a = np.arange(n)
    Z = (-a[:, None] + a[None, :] - 0.5) < 0
    assert np.array_equal(Z, a[:, None] >= a[None, :])
    assert abs(balanced(Z) - 0.75) < 1e-15
    # the counting argument: for every a != b, at most 3 of the 4 pairs (a,a), (b,b), (a,b), (b,a) are right
    for _ in range(200):
        g, h = rng.normal(size=n), rng.normal(size=n)
        Z = g[:, None] + h[None, :] < 0
        for i, j in itertools.combinations(range(n), 2):
            assert int(Z[i, i]) + int(Z[j, j]) + int(not Z[i, j]) + int(not Z[j, i]) <= 3


@needs_images
def test_ceiling_holds_for_scores_of_images_not_only_digits(mnist):
    """Balanced accuracy over the actual test-pair distribution for arbitrary per-image scores g(A), h(B)."""
    _, dte = mnist
    tp = np.load(RES / "test_pairs_same.npz")
    rng = np.random.default_rng(5)
    worst = 0.0
    for trial in range(300):
        g, h = rng.normal(size=10000), rng.normal(size=10000)
        if trial % 3 == 0:                                   # digit-informed scores plus image noise
            g = -dte + 0.3 * g
            h = dte - 0.5 + 0.3 * h
        pred = (g[tp["iA"]] + h[tp["iB"]] >= 0).astype(int)   # label 0 = same when g + h < 0
        worst = max(worst, pairs.balanced_accuracy(pred, tp["labels"], 2))
    print("largest balanced accuracy of an additive rule on the stored test pairs:", worst)
    assert worst < 0.75 + 3 * 0.5 / np.sqrt(5000)             # finite-sample allowance (3 sigma)


def test_expected_loss_of_additive_scores_is_minimal_at_zero():
    """Sec. IV B: with zeta = -gamma (g_a + h_b) the expected cross-entropy over the pair distribution is
    minimal (ln 2) at g + h = 0."""
    n = 10
    Wsame = np.eye(n) / n * 0.5
    Wdiff = (1 - np.eye(n)) / (n * (n - 1)) * 0.5

    def loss(v):
        s = v[:n, None] + v[None, n:]                        # E_same - E_diff; P(same) = 1 / (1 + exp(s))
        return (Wsame * np.logaddexp(0, s) + Wdiff * np.logaddexp(0, -s)).sum()

    rng = np.random.default_rng(0)
    for _ in range(5):
        res = minimize(loss, rng.normal(size=2 * n), method="BFGS", options={"gtol": 1e-10})
        assert abs(res.fun - np.log(2)) < 1e-9
        s = res.x[:n, None] + res.x[None, n:]
        assert np.abs(s).max() < 1e-4


def test_stored_ceiling_output():
    """stored/ceiling.log (closed form, exhaustive grid, MILP) reports 0.75 for n = 2..10."""
    text = (RES / "ceiling.log").read_text().splitlines()
    rows = [l.split() for l in text[1:10]]
    assert [int(r[0]) for r in rows] == list(range(2, 11))
    for r in rows:
        assert float(r[1]) == 0.75
        assert "Optimal" in " ".join(r)
        milp = float(r[3]) if r[2] == "-" else float(r[3])
        assert milp == 0.75
