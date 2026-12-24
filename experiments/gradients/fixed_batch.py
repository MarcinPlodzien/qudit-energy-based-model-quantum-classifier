"""Simulate single-qudit measurements on trained d=8 classifiers, then compare with JAX."""

import os
import sys
from pathlib import Path

os.environ.update(
    JAX_PLATFORMS="cpu",
    QUIMERAJAX_PRECISION="double",
    QUIMERAJAX_DEVICE="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="",
)
repo = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(repo / "src"), str(repo / "vendor")]
import numpy as np
from qudit_classifier.datasets import load_dataset
from tomography import I, basis, bases, reconstruct
from qudit_classifier.model import energy_loss
import jax
import jax.numpy as jnp
from scipy.special import softmax

# Use the same basis grouping and projection as the optimizer. Here the
# parameters and first batch stay fixed across all 20 sampling replicates.
auto = jax.jit(jax.value_and_grad(energy_loss))
for nrun, name in enumerate(("mnist", "fashion")):
    rng = np.random.default_rng(20261222 + nrun)
    r = np.load(repo / "results" / f"{name}_d8_energy_seed0.npz")
    data = load_dataset(name, repo / "data", 20000, 100)
    B = 250
    x = data.train[:B].astype(float)
    y = data.train_classes[:B]
    cv = r["class_vectors"].astype(float)
    g = float(r["gamma"])
    pars = {
        "w": jnp.array(r["pixel_coefficients"].astype(float)),
        "v": jnp.array(r["class_coefficients"].astype(float)),
        "log_gamma": jnp.array(np.log(g)),
    }
    loss, grad = auto(pars, jnp.asarray(cv), jnp.asarray(x), jnp.asarray(y))
    ref = np.r_[np.array(grad["w"]).ravel(), np.array(grad["v"]).ravel(), float(grad["log_gamma"])]
    Z = np.einsum("am,mij->aij", np.vstack([pars["w"], pars["v"]]), basis)
    X, Y = Z[:-10], Z[-10:]

    def term(z, op):
        return (
            0.5 * (op @ op).sum(0)
            - np.einsum("ba,aij->bij", z, op)
            + 0.5 * (z * z).sum(1)[:, None, None] * I
        )

    H = term(x, X)[:, None] + term(cv, Y)[None]
    ev, U = np.linalg.eigh(H)
    v = U[..., 0]
    prob = abs(np.einsum("tij,bkj->bkti", bases, v)) ** 2
    assert np.max(abs(prob.sum(-1) - 1)) < 1e-12

    def from_stats(q, pure):
        rho = reconstruct(q, pure)
        E = np.einsum("bkij,bkji->bk", rho, H).real
        p = softmax(-g * E, axis=1)
        w = g * (np.eye(10)[y] - p) / B
        # The same ground-state estimates give all coefficients and ln gamma.
        weighted = w[..., None, None] * rho
        mean = weighted.sum((0, 1))
        diag = np.vstack(
            [x.T @ weighted.sum(1).reshape(B, -1), cv.T @ weighted.sum(0).reshape(10, -1)]
        ).reshape(Z.shape)
        M = 0.5 * (Z @ mean + mean @ Z) - diag
        return np.r_[np.einsum("aij,mji->am", M, basis).real.ravel(), np.sum(w * E)]

    ideal = from_stats(prob, False)
    print(
        name,
        "loss",
        float(loss),
        "min_gap",
        np.min(ev[..., 1] - ev[..., 0]),
        "norm",
        np.linalg.norm(ref),
        "entries",
        len(ideal),
        "max_abs_diff",
        abs(ideal - ref).max(),
        "log_scale_abs_diff",
        abs(ideal[-1] - ref[-1]),
    )
    assert len(ideal) == 50817 and abs(ideal - ref).max() < 1e-10
    for shots in (100, 1000):
        scores = []
        for rep in range(20):
            q = rng.multinomial(shots, prob) / shots
            est = from_stats(q, True)
            scores.append(
                [
                    est @ ref / np.linalg.norm(est) / np.linalg.norm(ref),
                    np.linalg.norm(est - ref) / np.linalg.norm(ref),
                ]
            )
        scores = np.array(scores)
        print(
            name,
            "shots_per_basis",
            shots,
            "total_copies",
            shots * 15 * 10 * B,
            "trials",
            len(scores),
            "cosine mean/sd",
            scores[:, 0].mean(),
            scores[:, 0].std(ddof=1),
            "relative_l2 mean/sd",
            scores[:, 1].mean(),
            scores[:, 1].std(ddof=1),
        )
        np.savetxt(
            repo / "results/gradients" / f"{name}_{shots}.csv",
            scores,
            delimiter=",",
            header="cosine,relative_l2",
            comments="",
        )
