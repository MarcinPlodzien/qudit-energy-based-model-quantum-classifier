"""Analytic Hellmann-Feynman gradient of the energy loss against central finite differences, for every parameter:
pixel coefficients of both qudits, class coefficients, ln gamma, the entries of J and the two-body class
coefficients c, on small random models. J and the two-body part of c are set to random nonzero values. Double
precision. Prints only.

usage: python experiments/two_qudits/gradient_check.py halves | pairs
  halves   two qubits and two qutrits, K = 3 with unequal class frequencies, the single qudit and the five two-qudit
           models. Also compares core.solve with Hamiltonians built term by term from Kronecker products as in
           Eq. (43), checks the product ground state of the uncoupled model and the basis routines.
  pairs    K = 2 with f = (1/2, 1/2) (task "same") and K = 10 with f = 1/10 (task "sum"), d = 2, 3, 4, the five
           two-qudit models.
The outputs of the runs of the paper are stored/gradient_check_halves.log and stored/gradient_check_pairs.log; the
largest deviation is 1.2e-9 and 3.1e-9, respectively (Appendix C 4: within 4e-9).
"""

import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

import core


def say(s):
    print(s, flush=True)


def finite_difference_errors(p, mode, x1, x2, cv, classes, g, eps=1e-6):
    """Largest |analytic - central difference| for every group of parameters, and the largest |gradient|."""
    errs, gmax, npar = {}, 0.0, 0
    for name in p:
        flat = p[name].reshape(-1)          # a view (lng is a 0-d array with one element)
        ga = np.asarray(g[name]).reshape(-1)
        e_name = 0.0
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + eps; lp = core.loss_only(p, mode, x1, x2, cv, classes)
            flat[i] = old - eps; lm = core.loss_only(p, mode, x1, x2, cv, classes)
            flat[i] = old
            e_name = max(e_name, abs((lp - lm) / (2 * eps) - ga[i])); gmax = max(gmax, abs(ga[i])); npar += 1
        errs[name] = e_name
    return errs, gmax, npar


def random_model(rng, mode, d, N1, N2, K):
    p = core.init_params(rng, mode, d, N1, N2, K, scale=0.7, gamma=1.3)
    if "J" in p:
        p["J"] = rng.normal(size=p["J"].shape) * 0.3
    if "c" in p:
        p["c"] = p["c"] + rng.normal(size=p["c"].shape) * 0.2
    return p


def halves():
    rng = np.random.default_rng(12345)
    K, kappa, B = 3, 2.0, 12
    worst = 0.0
    for d in (2, 3):
        for (N1, N2) in ((3, 2), (4, 4)):
            classes = rng.choice(K, size=B, p=[0.6, 0.3, 0.1]); classes[:3] = [0, 1, 2]
            cv, f = core.class_vectors(classes, K, kappa)
            x1 = rng.normal(size=(B, N1)) * 0.5; x2 = rng.normal(size=(B, N2)) * 0.5
            say(f"d={d} pixels=({N1},{N2}) class counts={np.bincount(classes, minlength=K)}")
            for mode in core.MODES:
                p = random_model(rng, mode, d, N1, N2, K)
                loss, g = core.loss_and_grad(p, mode, x1, x2, cv, classes)
                assert set(g) == set(p)
                errs, gmax, npar = finite_difference_errors(p, mode, x1, x2, cv, classes, g)
                err = max(errs.values()); errJ = max([errs[k] for k in ("J", "c") if k in errs], default=0.0)
                worst = max(worst, err)
                say(f"  mode={mode:17s} parameters={npar:4d} loss={loss:.6f} max|grad|={gmax:.3e} "
                    f"max|analytic-FD|={err:.3e}" + (f" (J or c entries: {errJ:.3e})" if ("J" in p or "c" in p) else ""))
            # Hamiltonians term by term: H = 1/2 sum (X - x)^2 + 1/2 sum (Y_k - y_k)^2 (+ J term), Eq. (43)
            p = core.init_params(rng, "induced+explicit", d, N1, N2, K, scale=0.7)
            p["J"] = rng.normal(size=p["J"].shape) * 0.3
            A1, Y1, A2, Y2 = (core.ops(p[k]) for k in ("t1", "y1", "t2", "y2"))
            I = np.eye(d); D = d * d; G = core.gm(d)[1:]
            HJ = sum(p["J"][m, n] * np.kron(G[m], G[n]) for m in range(D - 1) for n in range(D - 1))
            FOUR = core.MODES[1:5]
            E = {m: core.solve(p, m, x1, x2, cv) for m in FOUR}
            dev = {m: 0.0 for m in FOUR}; dov = 0.0
            p2 = core.init_params(rng, "twobody_class", d, N1, N2, K, scale=0.7)
            p2["c"] = p2["c"] + rng.normal(size=p2["c"].shape) * 0.2
            p2["t1"], p2["t2"] = p["t1"], p["t2"]
            Yj = [sum(p2["c"][kk, a, b] * np.kron(core.gm(d)[a], core.gm(d)[b]) for a in range(D) for b in range(D)) for kk in range(K)]
            E2 = core.solve(p2, "twobody_class", x1, x2, cv)[0]; dev2 = 0.0
            for n in range(B):
                for k in range(K):
                    H = np.zeros((D, D), complex)
                    for a in range(N1):
                        X = np.kron(A1[a], I) - x1[n, a] * np.eye(D); H += 0.5 * X @ X
                    for a in range(N2):
                        X = np.kron(I, A2[a]) - x2[n, a] * np.eye(D); H += 0.5 * X @ X
                    H2 = H.copy()
                    cross = np.zeros((D, D), complex)
                    for kk in range(K):
                        Yk = np.kron(Y1[kk], I) + np.kron(I, Y2[kk]) - cv[k, kk] * np.eye(D); H += 0.5 * Yk @ Yk
                        cross += np.kron(Y1[kk], Y2[kk])
                    ref = {"induced": H, "uncoupled": H - cross, "explicit": H - cross + HJ, "induced+explicit": H + HJ}
                    for m, Hm in ref.items():
                        dev[m] = max(dev[m], abs(np.linalg.eigvalsh(Hm)[0] - E[m][0][n, k]))
                    for kk in range(K):
                        Yk = Yj[kk] - cv[k, kk] * np.eye(D); H2 += 0.5 * Yk @ Yk
                    dev2 = max(dev2, abs(np.linalg.eigvalsh(H2)[0] - E2[n, k]))
                    vu = np.linalg.eigh(H - cross)[1][:, 0]
                    dov = max(dov, abs(1 - abs(np.vdot(vu, E["uncoupled"][1]["psi"][n, k].reshape(-1)))))
            say("  brute-force Kronecker H against solve(), max|dE|: " + ", ".join(f"{m} {v:.2e}" for m, v in dev.items())
                + f", twobody_class {dev2:.2e}; uncoupled: factorised state against ground state of joint matrix "
                f"without cross terms, max(1-|overlap|)={dov:.2e}")
            assert max(max(dev.values()), dev2, dov) < 1e-10
    for d in (2, 3, 6, 8):
        th = rng.normal(size=(5, d * d)); Zd = np.tensordot(th, core.gell_mann(d), axes=(1, 0))
        say(f"index-table basis routines against the dense Gell-Mann basis, d={d}: ops {np.abs(core.ops(th) - Zd).max():.1e}, "
            f"to_coeff {np.abs(core.to_coeff(Zd) - np.einsum('aij,mji->am', Zd, core.gell_mann(d)).real).max():.1e}, "
            f"coeffs(ops(theta)) - theta {np.abs(core.coeffs(Zd) - th).max():.1e}")
    return worst


def pairs():
    rng = np.random.default_rng(12345)
    kappa, worst = 2.0, 0.0
    for K, d, N1, N2, B in ((2, 2, 5, 5, 12), (2, 3, 6, 6, 12), (2, 4, 7, 7, 10), (10, 2, 4, 4, 14), (10, 3, 5, 5, 14)):
        classes = rng.integers(0, K, B); classes[:K] = np.arange(K)[:B]
        cv, f = core.class_vectors_from_f(np.full(K, 1 / K), kappa)
        x1 = rng.normal(size=(B, N1)) * 0.5; x2 = rng.normal(size=(B, N2)) * 0.5
        say(f"K={K} d={d} pixels per qudit=({N1},{N2}) pairs={B}")
        for mode in core.MODES[1:]:
            p = random_model(rng, mode, d, N1, N2, K)
            loss, g = core.loss_and_grad(p, mode, x1, x2, cv, classes)
            assert set(g) == set(p)
            errs, gmax, npar = finite_difference_errors(p, mode, x1, x2, cv, classes, g)
            worst = max(worst, max(errs.values()))
            say(f"  model={mode:17s} parameters={npar:5d} loss={loss:.6f} max|grad|={gmax:.3e} max|analytic-FD| per group: "
                + ", ".join(f"{k} {v:.2e}" for k, v in errs.items()))
    return worst


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("halves", "pairs"):
        raise SystemExit(__doc__)
    worst = halves() if sys.argv[1] == "halves" else pairs()
    say(f"WORST max|analytic - finite difference| over all cases: {worst:.3e}")
    assert worst < 4e-9
