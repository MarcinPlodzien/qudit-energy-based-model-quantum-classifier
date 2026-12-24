"""Gradient assembled ONLY from simulated outcome probabilities of product measurements (exact Born probabilities,
no sampling) against the analytic gradient from the state vector (core.loss_and_grad). Small random two-qudit
models, d = 2, 3, 4, all five two-qudit models, random nonzero J. Then a finite-shot illustration at d = 4.
Also prints the number of single-qudit bases and product settings for d = 2..8 (121 for d = 6 and 225 for
d = 8). The output of the run of the paper is stored/check_measured_gradient.log.

usage: python experiments/two_qudits/check_measured_gradient.py"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

import core
import measurement as ms

for d in range(2, 9):
    M = len(ms.pair_bases(d)[0])
    print(f"d={d}: single-qudit bases M={M}, product settings M^2={M * M}, outcomes per setting d^2={d * d}")

rng = np.random.default_rng(2026)
worst = 0.0
for d in (2, 3, 4):
    bases, R = ms.inversion_tensor(d)
    # the bases are orthonormal and the inversion is exact for a random Hermitian matrix
    assert np.allclose(np.einsum("bui,bvi->buv", bases, bases.conj()), np.eye(d)[None])
    Hm = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); Hm = Hm + Hm.conj().T
    q1 = np.einsum("bui,ij,buj->bu", bases.conj(), Hm, bases).real
    assert np.allclose(np.einsum("bu,buij->ij", q1, R), Hm)
    K, B, N1, N2 = 3, 10, 4, 3
    classes = rng.choice(K, size=B, p=[0.6, 0.3, 0.1]); classes[:3] = [0, 1, 2]
    cv, f = core.class_vectors(classes, K, 2.0)
    x1 = rng.normal(size=(B, N1)) * 0.5; x2 = rng.normal(size=(B, N2)) * 0.5
    for mode in core.MODES[1:]:
        p = core.init_params(rng, mode, d, N1, N2, K, scale=0.7, gamma=1.3)
        if "J" in p:
            p["J"] = rng.normal(size=p["J"].shape) * 0.3
        loss, g = core.loss_and_grad(p, mode, x1, x2, cv, classes)
        E, st = core.solve(p, mode, x1, x2, cv)
        q = ms.joint_probabilities(st["psi"], bases)                      # (B, K, M, M, d, d): all that is "measured"
        C = ms.correlators(ms.rho_from_probabilities(q, R))
        lm, gm_, Em = ms.loss_and_grad_from_correlators(p, mode, x1, x2, cv, classes, C)
        per = {k: np.abs(gm_[k] - g[k]).max() for k in g}
        err = max(per.values()); worst = max(worst, err)
        print(f"d={d} mode={mode:17s} settings={q.shape[2] * q.shape[3]:3d} max|E_meas - E|={np.abs(Em - E).max():.2e} "
              f"|loss diff|={abs(lm - loss):.2e} max|grad_meas - grad_state|={err:.2e} "
              f"(max|grad|={max(np.abs(g[k]).max() for k in g):.2e}) per group: "
              + ", ".join(f"{k} {v:.1e}" for k, v in per.items()), flush=True)
        if d == 4 and mode == "induced+explicit":
            gflat = np.concatenate([np.ravel(g[k]) for k in sorted(g)])
            for shots in (100, 1000, 10000):
                rel = []
                for rep in range(5):
                    Cs = ms.correlators(ms.rho_from_probabilities(ms.sample(q, shots, rng), R))
                    ls, gs, Es = ms.loss_and_grad_from_correlators(p, mode, x1, x2, cv, classes, Cs)
                    gsf = np.concatenate([np.ravel(gs[k]) for k in sorted(gs)])
                    rel.append((np.linalg.norm(gsf - gflat) / np.linalg.norm(gflat),
                                gsf @ gflat / np.linalg.norm(gsf) / np.linalg.norm(gflat), np.abs(Es - E).mean()))
                rel = np.array(rel)
                print(f"   finite shots (d=4, induced+explicit, {B} images, linear inversion without projection): "
                      f"{shots} shots per product setting: relative error of the gradient |g_est - g|/|g| = "
                      f"{rel[:, 0].mean():.3f} +- {rel[:, 0].std():.3f}, cosine {rel[:, 1].mean():.4f}, "
                      f"mean |E_est - E| = {rel[:, 2].mean():.4f} (5 repetitions)")
print(f"WORST max|gradient from probabilities - gradient from state| over all cases: {worst:.3e}")
assert worst < 1e-12
