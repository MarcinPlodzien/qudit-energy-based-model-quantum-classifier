"""Small reproducibility and argument checks, separate from the reported runs."""

from pathlib import Path
import tempfile
import sys
import subprocess
import numpy as np
from train import BORN, ANALYTIC, COUNTS, AUTO
from tomography import bases, basis, reconstruct, d

root = Path(__file__).resolve().parent


def run(args, success=True):
    p = subprocess.run(
        [sys.executable, "-B", str(root / "train.py"), "--dataset", "mnist", *args],
        capture_output=True,
        text=True,
        cwd=root,
    )
    if success:
        assert p.returncode == 0, p.stderr
    else:
        assert p.returncode == 2 and "--shots-per-basis" in p.stderr, p.stderr


rng = np.random.default_rng(16)
psi = rng.standard_normal((20, d)) + 1j * rng.standard_normal((20, d))
psi /= np.linalg.norm(psi, axis=1, keepdims=True)
probs = np.abs(np.einsum("tij,kj->kti", bases, psi)) ** 2
assert np.max(abs(probs.sum(2) - 1)) < 2e-15
true = psi[:, :, None] * psi[:, None, :].conj()
# Includes nonzero coherences of both signs.
rho = reconstruct(probs, False)
bloch = np.einsum("kij,mji->km", rho, basis[1:])
assert np.max(abs(true - rho)) < 2e-15
assert np.max(abs(np.eye(8) / 8 + 0.5 * np.einsum("km,mij->kij", bloch, basis[1:]) - true)) < 2e-15
print("Fifteen bases, Gell-Mann normalisation and first-principles reconstruction passed.")
for mode in (BORN, ANALYTIC, AUTO):
    run(["--gradient-source", mode, "--shots-per-basis", "10"], False)
for tag in (
    [],
    ["--shots-per-basis", "-10"],
    ["--shots-per-basis", "0"],
    ["--shots-per-basis", "2.1"],
):
    run(["--gradient-source", COUNTS, *tag], False)
print("All seven incompatible or missing sampling arguments rejected.")
with tempfile.TemporaryDirectory() as work:
    for count in (12, 37):
        run(
            [
                "--gradient-source",
                COUNTS,
                "--shots-per-basis",
                str(count),
                "--steps",
                "2",
                "--output-dir",
                work,
            ]
        )
        (file,) = Path(work).glob("*_shots_per_basis" + str(count) + "_seed0_steps2.npz")
        r = np.load(file)
        assert int(r["shots_per_basis"]) == count and str(r["gradient_source"]) == COUNTS
        assert int(r["total_sampled_preparations"]) == 2 * 250 * 10 * 15 * count
        assert np.isfinite(r["history"]).all()
        print(
            "Two updates with",
            count,
            "shots per basis. Filename, stored mode and total copies passed.",
        )
