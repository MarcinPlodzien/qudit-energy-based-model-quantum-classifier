"""Pairs of images and their labels (paper, Sec. IV B).

Task "same":  K = 2, label 0 = "same digit", label 1 = "different digit". Balanced: exactly half of the pairs are
              "same". Same pairs: digit class uniform over 0..9, then two distinct images of that class, uniform.
              Different pairs: the ordered pair of unequal digit classes (a, b) uniform over the 90 possibilities,
              then one image of each class, uniform.
Task "fsame": the task "same" with the ten classes of Fashion-MNIST.
Task "sum":   K = 10, label = (digit of A + digit of B) mod 10. Digit classes a and b independent and uniform over
              0..9 (so the label is uniform), then one image of each class, uniform (distinct images if a = b).

The fixed lists of 10 000 test pairs are stored in stored/test_pairs_<task>.npz. They are the lists that
draw_pairs gives on the test classes with numpy.random.default_rng([2026, 12, 23, 1]) for "same" and "fsame" and
with numpy.random.default_rng([2026, 12, 23, 2]) for "sum".
"""

from pathlib import Path

import numpy as np

STORED = Path(__file__).resolve().parent / "stored"
# task: (data set, rule for drawing the pairs)
TASKS = {"same": ("mnist", "same"), "fsame": ("fashion", "same"), "sum": ("mnist", "sum")}
TEST_STREAM = {"same": 1, "sum": 2}


def class_index(digits):
    return [np.flatnonzero(digits == c) for c in range(10)]


def draw_pairs(rng, cidx, n, task):
    """Returns image indices iA, iB (n,), digit classes a, b (n,), labels (n,)."""
    if task == "same":
        ns = n // 2
        a = np.empty(n, int); b = np.empty(n, int)
        a[:ns] = rng.integers(0, 10, ns); b[:ns] = a[:ns]
        a[ns:] = rng.integers(0, 10, n - ns); b[ns:] = (a[ns:] + rng.integers(1, 10, n - ns)) % 10
        labels = np.r_[np.zeros(ns, int), np.ones(n - ns, int)]
    elif task == "sum":
        a = rng.integers(0, 10, n); b = rng.integers(0, 10, n); labels = (a + b) % 10
    else:
        raise ValueError(task)
    iA = np.empty(n, int); iB = np.empty(n, int)
    for i in range(n):
        ca = cidx[a[i]]
        if a[i] == b[i]:
            iA[i], iB[i] = ca[rng.choice(len(ca), 2, replace=False)]
        else:
            iA[i] = ca[rng.integers(len(ca))]; cb = cidx[b[i]]; iB[i] = cb[rng.integers(len(cb))]
    return iA, iB, a, b, labels


def generate_test_pairs(task, test_classes, n=10000):
    """The list of test pairs of a task from its documented generator."""
    draw_task = TASKS[task][1]
    rng = np.random.default_rng([2026, 12, 23, TEST_STREAM[draw_task]])
    return draw_pairs(rng, class_index(test_classes), n, draw_task)


def load_test_pairs(task, test_classes):
    """The stored test pairs iA, iB, classes a, b and labels; the file is written first if it is missing."""
    path = STORED / f"test_pairs_{task}.npz"
    if not path.exists():
        iA, iB, a, b, lab = generate_test_pairs(task, test_classes)
        np.savez_compressed(path, iA=iA, iB=iB, digit_A=a, digit_B=b, labels=lab)
    with np.load(path) as tp:
        out = tuple(tp[k] for k in ("iA", "iB", "digit_A", "digit_B", "labels"))
    assert np.array_equal(test_classes[out[0]], out[2]) and np.array_equal(test_classes[out[1]], out[3])
    return out


def class_frequencies(task):
    return np.array([0.5, 0.5]) if task == "same" else np.full(10, 0.1)


def balanced_accuracy(pred, labels, K):
    return float(np.mean([(pred[labels == k] == k).mean() for k in range(K)]))
