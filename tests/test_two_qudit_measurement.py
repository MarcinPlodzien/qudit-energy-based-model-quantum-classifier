"""experiments/two_qudits/measurement.py: local measurement bases, pair inversion on two qudits, gradient from correlators
(paper: end of Sec. IV A; companion notebook, Secs. 14 and 16), with exact probabilities and with finite shots."""
import itertools

import numpy as np
import pytest

import core
import measurement as meas
import two_qudit_reference as ref

TWO = ("uncoupled", "induced", "explicit", "induced+explicit", "twobody_class")


@pytest.mark.parametrize("d", [2, 3, 4, 5, 6, 8])
def test_bases_orthonormal_complete_right_count(d):
    bases, info = meas.pair_bases(d)
    M = 2 * d - 1 if d % 2 == 0 else 2 * d + 1
    assert bases.shape == (M, d, d)
    if d == 6:
        assert M == 11 and M * M == 121                    # paper: 11^2 = 121 joint settings
    if d == 8:
        assert M == 15 and M * M == 225                    # paper: 15^2 = 225
    for b in bases:
        assert np.abs(b.conj() @ b.T - np.eye(d)).max() < 1e-14          # rows orthonormal
        assert np.abs(b.T @ b.conj() - np.eye(d)).max() < 1e-14          # complete: sum_u |u><u| = 1
    seen = sorted((i, j) for _, inf in info for (i, j, _, _) in inf)
    want = sorted(list(itertools.combinations(range(d), 2)) * 2)         # each pair once per phase
    assert seen == want
    # informational completeness: the d * M outcome projectors span all Hermitian d x d matrices
    proj = np.array([np.outer(u, u.conj()).reshape(-1) for b in bases for u in b])
    assert np.linalg.matrix_rank(np.concatenate([proj.real, proj.imag], axis=1), tol=1e-10) == d * d
    # every Gell-Mann matrix is diagonal in one of the bases (Appendix A)
    for L in ref.basis(d)[1:]:
        ok = False
        for b in bases:
            T = b.conj() @ L @ b.T
            ok |= np.abs(T - np.diag(np.diag(T))).max() < 1e-13
        assert ok


@pytest.mark.parametrize("d", [2, 3, 4])
def test_reconstruction_exact_for_any_two_qudit_state(d):
    rng = np.random.default_rng(d)
    bases, R = meas.inversion_tensor(d)
    psi = rng.normal(size=(3, d, d)) + 1j * rng.normal(size=(3, d, d))
    psi /= np.linalg.norm(psi.reshape(3, -1), axis=1)[:, None, None]
    q = meas.joint_probabilities(psi, bases)
    assert q.shape == (3, len(bases), len(bases), d, d)
    assert np.abs(q.sum((-1, -2)) - 1).max() < 1e-13
    # Born rule against an explicit projector for one setting / outcome
    b1, b2, u1, u2 = 1, len(bases) - 1, 0, d - 1
    ket = np.kron(bases[b1][u1], bases[b2][u2])
    assert abs(q[0, b1, b2, u1, u2] - abs(np.vdot(ket, psi[0].reshape(-1))) ** 2) < 1e-14
    rho = meas.rho_from_probabilities(q, R)
    for n in range(3):
        v = psi[n].reshape(-1)
        want = np.outer(v, v.conj()).reshape(d, d, d, d)
        assert np.abs(rho[n] - want).max() < 1e-13
    C = meas.correlators(rho)
    G = ref.basis(d)
    for n in range(3):
        v = psi[n].reshape(-1)
        brute = np.array([[np.vdot(v, np.kron(G[a], G[b]) @ v).real for b in range(d * d)] for a in range(d * d)])
        assert np.abs(C[n] - brute).max() < 1e-13
        assert abs(C[n, 0, 0] - 1) < 1e-13


@pytest.mark.parametrize("mode", TWO)
@pytest.mark.parametrize("d", [2, 3])
def test_gradient_from_exact_probabilities_equals_analytic(mode, d):
    rng = np.random.default_rng(100 + d)
    N1, N2, K, B = 3, 2, 3, 4
    p = core.init_params(rng, mode, d, N1, N2, K, scale=0.7, gamma=1.3)
    if "J" in p:
        p["J"] = rng.normal(size=p["J"].shape) * 0.3
    if "c" in p:
        p["c"] = p["c"] + rng.normal(size=p["c"].shape) * 0.2
    cv = ref.class_vectors(rng.dirichlet(np.ones(K) * 3), 2.0)
    x1, x2 = rng.normal(size=(B, N1)) * 0.5, rng.normal(size=(B, N2)) * 0.5
    classes = rng.integers(0, K, B)
    loss, g = core.loss_and_grad(p, mode, x1, x2, cv, classes)
    E, st = core.solve(p, mode, x1, x2, cv)
    bases, R = meas.inversion_tensor(d)
    C = meas.correlators(meas.rho_from_probabilities(meas.joint_probabilities(st["psi"], bases), R))
    loss_m, g_m, E_m = meas.loss_and_grad_from_correlators(p, mode, x1, x2, cv, classes, C)
    assert np.abs(E_m - E).max() < 1e-11                    # the energy is a linear function of the correlators
    assert abs(loss_m - loss) < 1e-11
    assert set(g_m) == set(g)
    for k in g:
        assert np.abs(g_m[k] - g[k]).max() < 1e-11, (mode, k)


def test_finite_shots_linear_estimator_unbiased_and_energy_from_it_unbiased():
    """Two qudits: the correlators are LINEAR in the frequencies, so they (and the energy computed from them) are
    unbiased. (No projection onto a pure state is made in measurement.py.)"""
    d, shots, reps = 2, 20, 4000
    rng = np.random.default_rng(7)
    mode, N1, N2, K = "induced+explicit", 2, 2, 2
    p = core.init_params(rng, mode, d, N1, N2, K, scale=0.7)
    p["J"] = rng.normal(size=p["J"].shape) * 0.3
    cv = ref.class_vectors([0.5, 0.5], 2.0)
    x1, x2 = rng.normal(size=(1, N1)) * 0.5, rng.normal(size=(1, N2)) * 0.5
    E, st = core.solve(p, mode, x1, x2, cv)
    bases, R = meas.inversion_tensor(d)
    q = meas.joint_probabilities(st["psi"], bases)
    Cex = meas.correlators(meas.rho_from_probabilities(q, R))
    qs = np.broadcast_to(q, (reps,) + q.shape)
    f = meas.sample(qs, shots, rng)
    assert np.abs(f.sum((-1, -2)) - 1).max() < 1e-12
    # independent draws for every setting: the frequencies of two different settings are uncorrelated
    a, b = f[:, 0, 0, 0, 1, 0, 0], f[:, 0, 0, 1, 0, 0, 0]
    assert abs(np.corrcoef(a, b)[0, 1]) < 5 / np.sqrt(reps)
    Cs = meas.correlators(meas.rho_from_probabilities(f, R))
    z = (Cs.mean(0) - Cex) / (Cs.std(0) / np.sqrt(reps) + 1e-12)
    assert np.abs(z).max() < 5, np.abs(z).max()
    Es = np.array([meas.loss_and_grad_from_correlators(p, mode, x1, x2, cv, np.array([0]), Cs[r])[2][0] for r in range(400)])
    zE = (Es.mean(0) - E[0]) / (Es.std(0) / np.sqrt(len(Es)))
    assert np.abs(zE).max() < 5


def test_settings_construction_for_prime_M():
    """Companion notebook, Sec. 16: for prime M the M^2 settings a_q = (s + q t) mod M give every pair of bases on every pair of
    qudits, for every Q <= M; and it fails for M = 15 (not prime), as stated there."""
    def covers(M, Q):
        for q, r in itertools.combinations(range(Q), 2):
            seen = {((s + q * t) % M, (s + r * t) % M) for s in range(M) for t in range(M)}
            if len(seen) != M * M:
                return False
        return True
    assert covers(11, 11)
    assert covers(11, 2) and covers(7, 7) and covers(3, 3)
    assert not covers(15, 4)                                # q - q' = 3 is not invertible modulo 15
    assert covers(15, 2)                                    # two qudits: all pairs of bases
