"""Two-qudit code (experiments/two_qudits/core.py) against the equations of Sec. IV of the paper."""
import numpy as np
import pytest

import core as two_qudit_core
import two_qudit_reference as ref

TWO = ("uncoupled", "induced", "explicit", "induced+explicit", "twobody_class")


def make(core, mode, d, N1, N2, K, seed, B=5, random_couplings=True):
    rng = np.random.default_rng(seed)
    p = core.init_params(rng, mode, d, N1, N2, K, scale=0.7, gamma=1.3)
    if random_couplings:
        if "J" in p:
            p["J"] = rng.normal(size=p["J"].shape) * 0.3
        if "c" in p:
            p["c"] = p["c"] + rng.normal(size=p["c"].shape) * 0.2
    freq = rng.dirichlet(np.ones(K) * 3)
    cv = ref.class_vectors(freq, 2.0)
    x1, x2 = rng.normal(size=(B, N1)) * 0.5, rng.normal(size=(B, N2)) * 0.5
    classes = rng.integers(0, K, B)
    return p, cv, freq, x1, x2, classes


@pytest.fixture
def core():
    return two_qudit_core


# ---------------------------------------------------------------------------------------------- basis
@pytest.mark.parametrize("d", [2, 3, 4, 6, 8])
def test_gell_mann_basis(core, d):
    G = core.gell_mann(d)
    assert G.shape == (d * d, d, d)
    assert np.allclose(G, G.conj().transpose(0, 2, 1))
    assert np.allclose(G[0], np.eye(d))
    gram = np.einsum("aij,bji->ab", G, G).real
    expect = 2 * np.eye(d * d)
    expect[0, 0] = d
    assert np.abs(gram - expect).max() < 1e-14              # Tr L_mu L_nu = 2 delta, traceless, orthogonal to 1
    assert np.abs(G - ref.basis(d)).max() < 1e-15
    rng = np.random.default_rng(d)
    th = rng.normal(size=(4, d * d))
    Z = ref.op(th)
    assert np.abs(core.ops(th) - Z).max() < 1e-14
    assert np.abs(core.coeffs(Z) - th).max() < 1e-14
    assert np.abs(core.to_coeff(Z) - np.einsum("aij,mji->am", Z, G).real).max() < 1e-13
    # completeness: any Hermitian matrix is reproduced by its expansion
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    M = M + M.conj().T
    assert np.abs(core.ops(core.coeffs(M[None]))[0] - M).max() < 1e-13


def test_two_body_basis_maps(core):
    d, K = 3, 2
    rng = np.random.default_rng(0)
    c = rng.normal(size=(K, d * d, d * d))
    G = ref.basis(d)
    Y = np.array([sum(c[k, a, b] * np.kron(G[a], G[b]) for a in range(d * d) for b in range(d * d)) for k in range(K)])
    assert np.abs(core.ops2(c) - Y).max() < 1e-13
    tc = core.to_coeff2(Y, d)
    brute = np.array([[[np.trace(Y[k] @ np.kron(G[a], G[b])).real for b in range(d * d)] for a in range(d * d)] for k in range(K)])
    assert np.abs(tc - brute).max() < 1e-12


def test_class_vectors(core):
    classes = np.array([0, 0, 0, 1, 2, 2, 1, 0])
    cv, f = core.class_vectors(classes, 3, 2.0)
    assert np.allclose(f, [0.5, 0.25, 0.25])
    assert np.allclose(cv, ref.class_vectors(f, 2.0))
    assert np.allclose(cv[classes].mean(0), 0)             # the class vectors average to zero over the training set


# ---------------------------------------------------------------------------------------------- Hamiltonians
@pytest.mark.parametrize("mode", TWO)
@pytest.mark.parametrize("d", [2, 3])
def test_energies_and_states_against_kronecker(core, mode, d):
    N1, N2, K = 3, 4, 3
    p, cv, f, x1, x2, classes = make(core, mode, d, N1, N2, K, seed=11 + d)
    E, st = core.solve(p, mode, x1, x2, cv)
    for n in range(len(x1)):
        for k in range(K):
            H = ref.h_two(mode, p, x1[n], x2[n], cv[k])
            assert np.abs(H - H.conj().T).max() < 1e-12
            e0, v0, w = ref.ground(H)
            assert w[1] - w[0] > 1e-6
            assert abs(E[n, k] - e0) < 1e-12
            psi = st["psi"][n, k].reshape(-1)
            assert abs(np.linalg.norm(psi) - 1) < 1e-12
            assert abs(abs(np.vdot(v0, psi)) - 1) < 1e-10
            # reduced states: Tr[rho1 O] = <O (x) 1>, Tr[rho2 O] = <1 (x) O>
            O = ref.op(np.random.default_rng(n * 7 + k).normal(size=d * d))
            assert abs(np.trace(st["rho1"][n, k] @ O) - np.vdot(psi, np.kron(O, np.eye(d)) @ psi)) < 1e-12
            assert abs(np.trace(st["rho2"][n, k] @ O) - np.vdot(psi, np.kron(np.eye(d), O) @ psi)) < 1e-12


@pytest.mark.parametrize("d", [2, 3])
def test_single_mode_against_paper_hamiltonian(core, d):
    N, K = 5, 3
    p, cv, f, x1, _, classes = make(core, "single", d, N, 0, K, seed=5)
    E, st = core.solve(p, "single", x1, None, cv)
    for n in range(len(x1)):
        for k in range(K):
            e0, v0, _ = ref.ground(ref.h_single(p["t1"], p["y1"], x1[n], cv[k]))
            assert abs(E[n, k] - e0) < 1e-12
            assert abs(abs(np.vdot(v0, st["v"][n, k])) - 1) < 1e-10


def test_single_mode_large_d_branch_uses_lowest_eigenpair(core):
    """d >= POOL_MIN_DIM goes through LAPACK zheevr (il = iu = 1): must still be the LOWEST eigenpair."""
    d, N, K = 16, 4, 3
    p, cv, f, x1, _, classes = make(core, "single", d, N, 0, K, seed=2, B=2)
    E, st = core.solve(p, "single", x1, None, cv)
    for n in range(2):
        for k in range(K):
            e0, v0, _ = ref.ground(ref.h_single(p["t1"], p["y1"], x1[n], cv[k]))
            assert abs(E[n, k] - e0) < 1e-11
            assert abs(abs(np.vdot(v0, st["v"][n, k])) - 1) < 1e-9


def test_uncoupled_has_no_interaction(core):
    d, N1, N2, K = 3, 3, 4, 3
    p, cv, f, x1, x2, classes = make(core, "uncoupled", d, N1, N2, K, seed=3, B=6)
    E, st = core.solve(p, "uncoupled", x1, x2, cv)
    # (a) the Hamiltonian of the paper with the products removed is h1 (x) 1 + 1 (x) h2: its operator-Schmidt
    #     decomposition has no L_mu (x) L_nu component with mu, nu >= 1
    G = ref.basis(d)
    H = ref.h_two("uncoupled", p, x1[0], x2[0], cv[1])
    comp = np.einsum("ijkl,aki,blj->ab", H.reshape(d, d, d, d), G, G)
    assert np.abs(comp[1:, 1:]).max() < 1e-12
    # (b) product ground states, zero entanglement entropy
    S = core.entropy(st["psi"])
    assert np.abs(S).max() < 1e-12
    # (c) the reduced state of qudit 1 does not depend on the input of qudit 2 (and vice versa)
    x2b = np.random.default_rng(9).normal(size=x2.shape)
    E2, st2 = core.solve(p, "uncoupled", x1, x2b, cv)
    assert np.abs(st["rho1"] - st2["rho1"]).max() < 1e-12
    # (d) additivity E(a, b) + E(a', b') = E(a, b') + E(a', b), the property behind Eq. (30)
    Ea = core.solve(p, "uncoupled", x1, x2[::-1], cv)[0]
    lhs = E + E[::-1]
    rhs = Ea + Ea[::-1]
    assert np.abs(lhs - rhs).max() < 1e-12
    # (e) and hence E_k - E_k' = g(x1) + h(x2)
    D = E[:, 0] - E[:, 1]
    Dsw = Ea[:, 0] - Ea[:, 1]
    assert np.abs((D + D[::-1]) - (Dsw + Dsw[::-1])).max() < 1e-12


def test_explicit_with_zero_J_is_uncoupled(core):
    d, N1, N2, K = 3, 3, 4, 3
    p, cv, f, x1, x2, classes = make(core, "explicit", d, N1, N2, K, seed=4, random_couplings=False)
    assert np.all(p["J"] == 0)                              # paper: J equals zero at the beginning of the training
    q = {k: v for k, v in p.items() if k != "J"}
    assert np.abs(core.solve(p, "explicit", x1, x2, cv)[0] - core.solve(q, "uncoupled", x1, x2, cv)[0]).max() < 1e-12


def test_induced_coupling_is_what_the_paper_says(core):
    """H_induced - H_uncoupled = sum_k Y1_k (x) Y2_k = sum_{mu,nu>=0} J_mu,nu L_mu (x) L_nu with
    J_mu,nu = sum_k v1_k,mu v2_k,nu; rank at most K; the mu = 0 or nu = 0 part is single-qudit."""
    d, N1, N2, K = 3, 2, 2, 2
    p, cv, f, x1, x2, classes = make(core, "induced", d, N1, N2, K, seed=6)
    G = ref.basis(d)
    diff = ref.h_two("induced", p, x1[0], x2[0], cv[0]) - ref.h_two("uncoupled", p, x1[0], x2[0], cv[0])
    J = p["y1"].T @ p["y2"]
    built = sum(J[m, n] * np.kron(G[m], G[n]) for m in range(d * d) for n in range(d * d))
    assert np.abs(diff - built).max() < 1e-12
    assert np.linalg.matrix_rank(J[1:, 1:]) <= K
    assert np.abs(core.interaction(p, "induced") - diff).max() < 1e-12
    # the same J added as an EXPLICIT coupling to the uncoupled model gives the induced model up to single-qudit terms
    pe = dict(p)
    pe["J"] = J[1:, 1:]
    He = ref.h_two("explicit", pe, x1[0], x2[0], cv[0])
    rest = ref.h_two("induced", p, x1[0], x2[0], cv[0]) - He
    comp = np.einsum("ijkl,aki,blj->ab", rest.reshape(d, d, d, d), G, G)
    assert np.abs(comp[1:, 1:]).max() < 1e-12


def test_twobody_class_initial_point_is_the_induced_model(core):
    """init_params puts y1, y2 into c[:, :, 0], c[:, 0, :]: the two-body class model starts at the INDUCED model."""
    d, N1, N2, K = 3, 3, 3, 2
    pi_, cv, f, x1, x2, _ = make(core, "induced", d, N1, N2, K, seed=8)
    pt, *_ = make(core, "twobody_class", d, N1, N2, K, seed=8, random_couplings=False)
    for k in ("t1", "t2"):
        assert np.array_equal(pi_[k], pt[k])                # same local operators for the same generator state
    assert np.abs(core.solve(pi_, "induced", x1, x2, cv)[0] - core.solve(pt, "twobody_class", x1, x2, cv)[0]).max() < 1e-12
    assert np.abs(pt["c"][:, 1:, 1:]).max() == 0


def test_all_two_qudit_modes_share_local_operators(core):
    d, N1, N2, K = 3, 3, 3, 2
    ps = {m: core.init_params(np.random.default_rng([1, d]), m, d, N1, N2, K, 0.3) for m in TWO}
    for m in TWO[:4]:
        for k in ("t1", "t2", "y1", "y2"):
            assert np.array_equal(ps[m][k], ps["uncoupled"][k])
    assert np.array_equal(ps["twobody_class"]["t1"], ps["uncoupled"]["t1"])
    assert np.array_equal(ps["twobody_class"]["c"][:, 1:, 0], ps["uncoupled"]["y1"][:, 1:])
    assert np.array_equal(ps["twobody_class"]["c"][:, 0, 1:], ps["uncoupled"]["y2"][:, 1:])


def test_full_model_is_single_qudit_of_dimension_d_squared(core):
    """Any two-qudit model, rewritten in the Gell-Mann basis of dimension D = d^2, is mode 'single' with d = D."""
    d, N1, N2, K = 2, 3, 2, 3
    p, cv, f, x1, x2, classes = make(core, "twobody_class", d, N1, N2, K, seed=12)
    I = np.eye(d)
    X = np.array([np.kron(M, I) for M in ref.op(p["t1"])] + [np.kron(I, M) for M in ref.op(p["t2"])])
    Y = core.ops2(p["c"])
    ps = {"t1": core.coeffs(X), "y1": core.coeffs(Y), "lng": p["lng"]}
    assert ps["t1"].shape == (N1 + N2, d ** 4)
    x = np.concatenate([x1, x2], axis=1)
    E2 = core.solve(p, "twobody_class", x1, x2, cv)[0]
    E1 = core.solve(ps, "single", x, None, cv)[0]
    assert np.abs(E1 - E2).max() < 1e-11
    l2, _ = core.loss_and_grad(p, "twobody_class", x1, x2, cv, classes)
    l1, _ = core.loss_and_grad(ps, "single", x, None, cv, classes)
    assert abs(l1 - l2) < 1e-11


# ---------------------------------------------------------------------------------------------- loss
@pytest.mark.parametrize("mode", TWO + ("single",))
def test_loss_is_the_cross_entropy_of_the_paper(core, mode):
    d, N1, N2, K = 2, 3, 3, 3
    p, cv, f, x1, x2, classes = make(core, mode, d, N1, N2 if mode != "single" else 0, K, seed=21)
    x2 = None if mode == "single" else x2
    loss, g = core.loss_and_grad(p, mode, x1, x2, cv, classes)
    E = np.zeros((len(x1), K))
    for n in range(len(x1)):
        for k in range(K):
            H = ref.h_single(p["t1"], p["y1"], x1[n], cv[k]) if mode == "single" else ref.h_two(mode, p, x1[n], x2[n], cv[k])
            E[n, k] = ref.ground(H)[0]
    gamma = float(np.exp(p["lng"]))
    assert abs(loss - ref.loss_from_energies(E, classes, gamma)) < 1e-12
    assert abs(core.loss_only(p, mode, x1, x2, cv, classes) - loss) < 1e-14
    # Eq. (13)
    pk = np.exp(-gamma * E)
    pk /= pk.sum(1, keepdims=True)
    dlng = np.mean(gamma * (E[np.arange(len(classes)), classes] - (pk * E).sum(1)))
    assert abs(g["lng"] - dlng) < 1e-12


# ---------------------------------------------------------------------------------------------- gradients
@pytest.mark.parametrize("mode", TWO + ("single",))
@pytest.mark.parametrize("d,K", [(2, 2), (3, 3)])
def test_gradient_against_finite_differences(core, mode, d, K):
    N1, N2 = 3, 2
    p, cv, f, x1, x2, classes = make(core, mode, d, N1, N2 if mode != "single" else 0, K, seed=31 + d)
    x2 = None if mode == "single" else x2
    loss, g = core.loss_and_grad(p, mode, x1, x2, cv, classes)
    assert set(g) == set(p)
    eps, worst = 1e-6, {}
    for name in p:
        flat = p[name].reshape(-1)
        ga = np.asarray(g[name]).reshape(-1)
        assert ga.size == flat.size
        e = 0.0
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + eps
            lp = core.loss_only(p, mode, x1, x2, cv, classes)
            flat[i] = old - eps
            lm = core.loss_only(p, mode, x1, x2, cv, classes)
            flat[i] = old
            e = max(e, abs((lp - lm) / (2 * eps) - ga[i]))
        worst[name] = e
    print(mode, d, K, {k: f"{v:.1e}" for k, v in worst.items()})
    assert max(worst.values()) < 2e-8, worst


@pytest.mark.parametrize("mode", TWO)
@pytest.mark.parametrize("d,K", [(2, 2), (3, 3)])
def test_gradient_against_jax_autodiff_of_independent_hamiltonian(core, mode, d, K):
    jax, jnp = ref.jax_modules()
    N1, N2 = 3, 2
    p, cv, f, x1, x2, classes = make(core, mode, d, N1, N2, K, seed=41 + d)
    loss, g = core.loss_and_grad(p, mode, x1, x2, cv, classes)
    fn = ref.jax_loss_two(mode, d, N1, N2, K)
    pj = {k: jnp.asarray(v) for k, v in p.items()}
    lj, gj = jax.value_and_grad(fn)(pj, jnp.asarray(x1), jnp.asarray(x2), jnp.asarray(cv), jnp.asarray(classes))
    assert abs(float(lj) - loss) < 1e-12
    for name in p:
        err = np.abs(np.asarray(gj[name]) - g[name]).max()
        assert err < 1e-11, (mode, name, err)


def test_printed_derivative_formulas_appendix_C(core):
    """Eqs. (14.6)-(14.8) of the companion notebook for single energies, by finite differences of E_k."""
    d, N1, N2, K = 3, 2, 2, 2
    G = ref.basis(d)
    I, ID = np.eye(d), np.eye(d * d)
    for mode in ("uncoupled", "explicit", "induced"):
        p, cv, f, x1, x2, _ = make(core, mode, d, N1, N2, K, seed=51)
        k = 1
        H = ref.h_two(mode, p, x1[0], x2[0], cv[k])
        e0, psi, _ = ref.ground(H)
        Pi = np.outer(psi, psi.conj())
        kp, mu = 0, 4
        Y = np.kron(ref.op(p["y1"][kp]), I) + np.kron(I, ref.op(p["y2"][kp]))
        Q = Y - cv[k, kp] * ID
        Gk = 0.5 * (Q @ Pi + Pi @ Q)
        formula = np.trace(Gk @ np.kron(G[mu], I)).real
        if "induced" not in mode:
            formula -= np.vdot(psi, np.kron(G[mu], ref.op(p["y2"][kp])) @ psi).real
        eps = 1e-6
        q = {a: b.copy() for a, b in p.items()}
        q["y1"][kp, mu] += eps
        ep = ref.ground(ref.h_two(mode, q, x1[0], x2[0], cv[k]))[0]
        q["y1"][kp, mu] -= 2 * eps
        em = ref.ground(ref.h_two(mode, q, x1[0], x2[0], cv[k]))[0]
        assert abs((ep - em) / (2 * eps) - formula) < 1e-8, mode
        if mode == "explicit":
            m, n = 2, 5
            q = {a: b.copy() for a, b in p.items()}
            q["J"][m - 1, n - 1] += eps
            ep = ref.ground(ref.h_two(mode, q, x1[0], x2[0], cv[k]))[0]
            q["J"][m - 1, n - 1] -= 2 * eps
            em = ref.ground(ref.h_two(mode, q, x1[0], x2[0], cv[k]))[0]
            assert abs((ep - em) / (2 * eps) - np.vdot(psi, np.kron(G[m], G[n]) @ psi).real) < 1e-8


# ---------------------------------------------------------------------------------------------- readouts
@pytest.mark.parametrize("mode", TWO + ("single",))
def test_both_readouts_in_evaluate(core, mode):
    d, N1, N2, K, kappa = 3, 3, 3, 3, 2.0
    p, cv, f, x1, x2, classes = make(core, mode, d, N1, N2 if mode != "single" else 0, K, seed=61, B=7)
    x2 = None if mode == "single" else x2
    ev = core.evaluate(p, mode, x1, x2, cv, f, kappa, classes, chunk=3)
    zero = np.zeros(K)
    for n in range(len(x1)):
        build = (lambda y: ref.h_single(p["t1"], p["y1"], x1[n], y)) if mode == "single" else (lambda y: ref.h_two(mode, p, x1[n], x2[n], y))
        e_free, psi0, _ = ref.ground(build(zero))
        assert abs(ev["E_free"][n] - e_free) < 1e-12
        Et = np.array([np.vdot(psi0, build(cv[k]) @ psi0).real for k in range(K)])
        Ek = np.array([ref.ground(build(cv[k]))[0] for k in range(K)])
        assert np.abs(ev["E"][n] - Ek).max() < 1e-12
        assert np.abs(ev["Etilde"][n] - Et).max() < 1e-11            # single-state energy with the model's own H_k
        assert (Et - Ek).min() > -1e-12                              # energy lowering, Eq. (22)
        assert ev["pred_energy"][n] == Ek.argmin()
        assert ev["pred_measurement"][n] == Et.argmin()              # measurement readout, unequal f
        if mode != "single":
            for k in range(K):
                psi = ref.ground(build(cv[k]))[1]
                assert abs(ev["S_ent"][n, k] - ref.vn_entropy(psi, d)) < 1e-10
            assert abs(ev["S_free"][n] - ref.vn_entropy(psi0, d)) < 1e-10
    assert abs(ev["acc_energy"] - (ev["pred_energy"] == classes).mean()) < 1e-15


def test_entropy_definition_and_bounds(core):
    d = 4
    bell = np.zeros((d, d)); bell[0, 0] = bell[1, 1] = 1 / np.sqrt(2)
    assert abs(core.entropy(bell) - np.log(2)) < 1e-12
    full = np.eye(d) / np.sqrt(d)
    assert abs(core.entropy(full) - np.log(d)) < 1e-12              # maximum ln d
    a, b = np.random.default_rng(0).normal(size=(2, d)) + 1j * np.random.default_rng(1).normal(size=(2, d))
    prod = np.outer(a / np.linalg.norm(a), b / np.linalg.norm(b))
    assert abs(core.entropy(prod)) < 1e-12
    rng = np.random.default_rng(3)
    psi = rng.normal(size=(5, d, d)) + 1j * rng.normal(size=(5, d, d))
    psi /= np.linalg.norm(psi.reshape(5, -1), axis=1)[:, None, None]
    S = core.entropy(psi)
    for n in range(5):
        assert abs(S[n] - ref.vn_entropy(psi[n].reshape(-1), d)) < 1e-12
        m = psi[n]
        rho2 = m.T @ m.conj()
        ev = np.linalg.eigvalsh(rho2)
        assert abs(S[n] + (ev * np.log(ev)).sum()) < 1e-10          # same entropy from either qudit
    assert (S <= np.log(d) + 1e-12).all() and (S >= 0).all()


def test_initial_scale_of_operators(core):
    """Appendix C 1, as drawn in the code: P, Q Gaussian with standard deviation scale / sqrt(d);
    operator (P + P^T)/2 + i (Q - Q^T)/2."""
    d, n, scale = 4, 20000, 0.37
    p = core.init_params(np.random.default_rng(0), "uncoupled", d, n, n, 2, scale)
    Z = core.ops(p["t1"])
    s = scale / np.sqrt(d)
    diag = Z[:, np.arange(d), np.arange(d)]
    off = Z[:, 0, 1]
    assert abs(diag.real.std() - s) < 0.02 * s                      # diagonal: P_ii
    assert np.abs(diag.imag).max() == 0
    assert abs(off.real.std() - s / np.sqrt(2)) < 0.02 * s          # (P_ij + P_ji)/2
    assert abs(off.imag.std() - s / np.sqrt(2)) < 0.02 * s
    assert float(np.exp(p["lng"])) == 1.0                           # gamma = 1 at the start
