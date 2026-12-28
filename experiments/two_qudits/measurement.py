"""Gradient of the energy loss of two qudits from local measurements (paper, end of Sec. IV A;
derivation in Secs. 14 and 16 of the companion notebook).

Pipeline: joint outcome probabilities of product measurements in the single-qudit pair bases  ->  two-qudit
reduced state rho_12 (linear pair inversion on each qudit)  ->  correlators C_ab = <L_a (x) L_b>, a, b = 0..d^2-1
(L_0 = 1)  ->  energies and gradient from the correlators alone (no state vector, no Hamiltonian matrix).
"""
import numpy as np
import core


def pairings(d):
    """Pairings of the d levels such that every pair i < j occurs in exactly one pairing (round-robin schedule):
    d - 1 pairings for even d, d pairings (one level left out in each) for odd d."""
    n = d if d % 2 == 0 else d + 1
    out = []
    for r in range(n - 1):
        pairs = [(n - 1, r)] + [((r + s) % (n - 1), (r - s) % (n - 1)) for s in range(1, n // 2)]
        out.append(sorted(tuple(sorted(p)) for p in pairs if max(p) < d))
    assert sorted(p for g in out for p in g) == [(i, j) for i in range(d) for j in range(i + 1, d)]
    return out


def pair_bases(d):
    """Single-qudit measurement bases (M, d, d), kets as rows: the computational basis and, for every pairing, one
    basis with (|i> +- |j>)/sqrt2 and one with (|i> +- i|j>)/sqrt2 (an unpaired level stays a basis vector).
    M = 2d - 1 for even d and 2d + 1 for odd d. Also returns, for every basis after the first, the list of
    (i, j, row of +, row of -)."""
    I = np.eye(d, dtype=complex); bases = [I]; info = []
    for group in pairings(d):
        for phase in (1, 1j):
            rows, inf = [], []
            for i, j in group:
                inf.append((i, j, len(rows), len(rows) + 1))
                rows += [(I[i] + phase * I[j]) / np.sqrt(2), (I[i] - phase * I[j]) / np.sqrt(2)]
            used = {l for p in group for l in p}
            rows += [I[l] for l in range(d) if l not in used]
            bases.append(np.array(rows)); info.append((phase, inf))
    return np.array(bases), info


def inversion_tensor(d):
    """R (M, d, d, d): rho = sum_{b,u} q[b, u] R[b, u] for the Born probabilities q[b, u] = <u_b| rho |u_b> of any
    Hermitian rho (the pair inversion of Appendix A as one linear map)."""
    bases, info = pair_bases(d)
    R = np.zeros((len(bases), d, d, d), complex)
    for u in range(d):
        R[0, u, u, u] = 1
    for b, (phase, inf) in enumerate(info, start=1):
        for i, j, rp, rm in inf:
            c = 0.5 if phase == 1 else -0.5j           # rho_ij = (p^R_+ - p^R_-)/2 - i (p^I_+ - p^I_-)/2
            R[b, rp, i, j] += c; R[b, rm, i, j] -= c
            R[b, rp, j, i] += np.conj(c); R[b, rm, j, i] -= np.conj(c)
    return bases, R


def joint_probabilities(psi, bases):
    """q[..., b1, b2, u1, u2] = |<u1_b1| <u2_b2| psi>|^2 for amplitudes psi (..., d, d): M^2 product settings,
    d^2 outcomes each."""
    amp = np.einsum("aui,bvj,...ij->...abuv", bases.conj(), bases.conj(), psi, optimize=True)
    return np.abs(amp) ** 2


def sample(q, shots, rng):
    """Observed frequencies for `shots` copies per product setting."""
    sh = q.shape; flat = q.reshape(-1, sh[-2] * sh[-1])
    flat = flat / flat.sum(1, keepdims=True)
    return (rng.multinomial(shots, flat) / shots).reshape(sh)


def rho_from_probabilities(q, R):
    """Two-qudit state rho[..., i, j, i', j'] from joint probabilities, by the pair inversion on each qudit."""
    return np.einsum("...abuv,auik,bvjl->...ijkl", q, R, R, optimize=True)


def correlators(rho):
    """C[..., a, b] = Tr[rho (L_a (x) L_b)] = <L_a (x) L_b>, a, b = 0..d^2-1, L_0 = 1."""
    d = rho.shape[-1]; G = core.gm(d)
    return np.einsum("...ijkl,aki,blj->...ab", rho, G, G, optimize=True).real


def anticommutator_coefficients(d):
    """s[a, m, b] with (1/2){L_a, L_m} = sum_b s[a, m, b] L_b (computed numerically; s is real)."""
    G = core.gm(d); norm = np.full(d * d, 2.0); norm[0] = d
    AC = 0.5 * (np.einsum("aij,mjk->amik", G, G) + np.einsum("mij,ajk->amik", G, G))
    return np.einsum("amik,bki->amb", AC, G).real / norm


def commutator_coefficients(d):
    """f[a, m, b] with (1/2i)[L_a, L_m] = sum_b f[a, m, b] L_b (real), so that L_a L_m = sum_b (s + i f)[a, m, b] L_b."""
    G = core.gm(d); norm = np.full(d * d, 2.0); norm[0] = d
    CM = (np.einsum("aij,mjk->amik", G, G) - np.einsum("mij,ajk->amik", G, G)) / 2j
    return np.einsum("amik,bki->amb", CM, G).real / norm


def loss_and_grad_from_correlators(params, mode, x1, x2, cv, classes, C):
    """Energy loss and its gradient from the correlators C (n, K, d^2, d^2) of the K ground states of every image.
    Uses b1 = C[..., :, 0] = <L_a (x) 1>, b2 = C[..., 0, :] = <1 (x) L_b> and the two-qudit block C[a, b]."""
    n, K = len(classes), len(cv)
    d = int(round(np.sqrt(params["t1"].shape[1]))); s = anticommutator_coefficients(d)
    if mode == "twobody_class":
        return _twobody_from_correlators(params, x1, x2, cv, classes, C)
    t1, t2, v1, v2 = params["t1"], params["t2"], params["y1"], params["y2"]
    b1, b2 = C[:, :, :, 0], C[:, :, 0, :]
    induced, explicit = "induced" in mode, "explicit" in mode
    # energies: E = const + eta1 . b1 + eta2 . b2 + sum_ab Jtot_ab C_ab
    def eta(t, v, x):       # Gell-Mann coefficients of h_q(x, k): (n, K, d^2)
        quad = np.einsum("pa,pm,amb->b", t, t, s) / 2 + np.einsum("ka,km,amb->b", v, v, s) / 2
        return quad[None, None] - (x @ t)[:, None] - (cv @ v)[None]
    Jtot = np.zeros((d * d, d * d))
    if induced:
        Jtot += v1.T @ v2
    if explicit:
        Jtot[1:, 1:] += params["J"]
    const = 0.5 * (cv * cv).sum(1)[None] + 0.5 * (x1 * x1).sum(1)[:, None] + 0.5 * (x2 * x2).sum(1)[:, None]
    E = (const + np.einsum("nkb,nkb->nk", eta(t1, v1, x1), b1) + np.einsum("nkb,nkb->nk", eta(t2, v2, x2), b2)
         + np.einsum("ab,nkab->nk", Jtot, C))
    gamma = np.exp(params["lng"]); logp = core.log_probs(E, gamma)
    loss = -logp[np.arange(n), classes].mean()
    w = gamma * (np.eye(K)[classes] - np.exp(logp)) / n
    g = {"lng": np.array((w * E).sum())}
    wb1, wb2 = np.einsum("nk,nkb->b", w, b1), np.einsum("nk,nkb->b", w, b2)
    def site(t, v, x, b, wb):
        gt = np.einsum("pa,amb,b->pm", t, s, wb) - x.T @ np.einsum("nk,nkm->nm", w, b)
        gv = np.einsum("ka,amb,b->km", v, s, wb) - np.einsum("nk,kj,nkm->jm", w, cv, b)
        return gt, gv
    g["t1"], g["y1"] = site(t1, v1, x1, b1, wb1)
    g["t2"], g["y2"] = site(t2, v2, x2, b2, wb2)
    wC = np.einsum("nk,nkab->ab", w, C)
    if induced:
        g["y1"] = g["y1"] + v2 @ wC.T          # sum_nu v2[k, nu] <L_mu (x) L_nu>
        g["y2"] = g["y2"] + v1 @ wC
    if explicit:
        g["J"] = wC[1:, 1:]
    return loss, g, E


def _twobody_from_correlators(params, x1, x2, cv, classes, C):
    """Variant twobody_class: Y_k = sum_ab c_kab L_a (x) L_b. Uses
    (1/2){L_a (x) L_b, L_m (x) L_n} = sum_ef (s_ame s_bnf - f_ame f_bnf) L_e (x) L_f."""
    n, K = len(classes), len(cv)
    t1, t2, c = params["t1"], params["t2"], params["c"]
    d = int(round(np.sqrt(t1.shape[1]))); s, fc = anticommutator_coefficients(d), commutator_coefficients(d)
    b1, b2 = C[:, :, :, 0], C[:, :, 0, :]
    P = (np.einsum("ame,bnf->abmnef", s, s) - np.einsum("ame,bnf->abmnef", fc, fc))     # product-basis anticommutator
    eta = lambda t, x: (np.einsum("pa,pm,amb->b", t, t, s) / 2)[None] - x @ t            # (n, d^2), pixel parts
    Q = 0.5 * np.einsum("kab,kmn,abmnef->ef", c, c, P, optimize=True)                    # 1/2 sum_k Y_k^2
    lab = Q[None] - np.einsum("kj,jef->kef", cv, c)                                       # label part, (K, d^2, d^2)
    const = 0.5 * (cv * cv).sum(1)[None] + 0.5 * (x1 * x1).sum(1)[:, None] + 0.5 * (x2 * x2).sum(1)[:, None]
    E = (const + np.einsum("nb,nkb->nk", eta(t1, x1), b1) + np.einsum("nb,nkb->nk", eta(t2, x2), b2)
         + np.einsum("kef,nkef->nk", lab, C))
    gamma = np.exp(params["lng"]); logp = core.log_probs(E, gamma)
    loss = -logp[np.arange(n), classes].mean()
    w = gamma * (np.eye(K)[classes] - np.exp(logp)) / n
    g = {"lng": np.array((w * E).sum())}
    for key, t, x, b in (("t1", t1, x1, b1), ("t2", t2, x2, b2)):
        g[key] = np.einsum("pa,amb,b->pm", t, s, np.einsum("nk,nkb->b", w, b)) - x.T @ np.einsum("nk,nkm->nm", w, b)
    wC = np.einsum("nk,nkab->ab", w, C)
    g["c"] = np.einsum("kab,abmnef,ef->kmn", c, P, wC, optimize=True) - np.einsum("ik,kj,ikmn->jmn", w, cv, C)
    return loss, g, E
