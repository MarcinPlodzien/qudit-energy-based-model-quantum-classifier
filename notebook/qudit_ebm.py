"""Numerical routines of the companion notebook to
M. Plodzien, "Energy-based quantum machine learning model for classification with qudits".

NumPy only. The routines are written independently of the research code of the paper, so that agreement with the
stored results of the paper tests both. Conventions follow the paper: the joint vector z = (x, y) has the L^2 pixels
first and the K class coordinates last, and the joint operators Z_a are stacked in the same order. The routines for
a register of several qudits are collected at the end of the file.
"""
import itertools
import numpy as np


def gell_mann(d):
    """Identity and the d^2 - 1 generalised Gell-Mann matrices, shape (d^2, d, d), with Tr(L_mu L_nu) = 2 delta.
    Order: identity; for every pair i < j the symmetric and then the antisymmetric matrix; the d - 1 diagonal ones."""
    out = [np.eye(d, dtype=complex)]
    for i in range(d):
        for j in range(i + 1, d):
            s = np.zeros((d, d), complex); s[i, j] = s[j, i] = 1; out.append(s)
            a = np.zeros((d, d), complex); a[i, j] = -1j; a[j, i] = 1j; out.append(a)
    for l in range(1, d):
        diag = np.zeros(d); diag[:l] = 1; diag[l] = -l
        out.append(np.diag(diag * np.sqrt(2 / (l * (l + 1)))).astype(complex))
    return np.array(out)


def operators(theta):
    """Hermitian operators Z_a = sum_mu theta[a, mu] Lambda_mu from real coefficients theta (A, d^2)."""
    d = int(round(np.sqrt(theta.shape[1])))
    return np.einsum("am,mij->aij", theta, gell_mann(d))


def coefficients(Z):
    """Real coefficients theta (A, d^2) of Hermitian operators Z (A, d, d)."""
    d = Z.shape[-1]
    c = np.einsum("aij,mji->am", Z, gell_mann(d)).real
    c[:, 0] /= d; c[:, 1:] /= 2
    return c


def random_operators(rng, A, d, scale=0.6):
    """A Hermitian d x d matrices with Gaussian entries."""
    M = rng.normal(size=(A, d, d)) + 1j * rng.normal(size=(A, d, d))
    return scale * (M + M.conj().swapaxes(1, 2)) / 2


def class_vectors(train_classes, K, kappa):
    """Rows y^(k) = kappa (e_k - f), with f the class frequencies of the training classes."""
    f = np.bincount(train_classes, minlength=K) / len(train_classes)
    return kappa * (np.eye(K) - f), f


def hamiltonian(Z, z):
    """Data Hamiltonian H_D(z) = 1/2 sum_a (Z_a - z_a)^2 for joint vectors z (..., A); returns (..., d, d)."""
    d = Z.shape[-1]
    S = 0.5 * np.einsum("aij,ajk->ik", Z, Z)
    lin = np.einsum("...a,aij->...ij", z, Z)
    return S - lin + 0.5 * (z * z).sum(-1)[..., None, None] * np.eye(d)


def ground(H):
    """Lowest eigenvalue and eigenvector of Hermitian matrices (..., d, d)."""
    w, v = np.linalg.eigh(H)
    return w[..., 0], v[..., :, 0]


def joint(x, cv):
    """Joint vectors (n, K, A) of images x (n, L^2) with each of the K class vectors."""
    n, K = len(x), len(cv)
    return np.concatenate([np.repeat(x[:, None], K, 1), np.repeat(cv[None], n, 0)], axis=2)


def evaluate(Z, cv, x):
    """Both readouts for images x (n, L^2). Returns a dict with the class energies E (n, K), the single-state
    energies Etilde (n, K), the class expectations ybar (n, K), the energy lowerings and the two predictions."""
    K = len(cv); N = Z.shape[0] - K
    z0 = np.concatenate([x, np.zeros((len(x), K))], axis=1)
    H0 = hamiltonian(Z, z0)                                                  # class-free Hamiltonians, one per image
    field = np.einsum("ka,aij->kij", cv, Z[N:])                              # sum_k' y^(k)_k' Y_k' for every candidate
    shift = 0.5 * (cv * cv).sum(1)
    E = np.stack([np.linalg.eigvalsh(H0 - field[k])[:, 0] + shift[k] for k in range(K)], axis=1)   # Eq. (5.6)
    E0, psi = ground(H0)
    ybar = np.einsum("ni,kij,nj->nk", psi.conj(), Z[N:], psi).real
    Et = E0[:, None] - ybar @ cv.T + 0.5 * (cv * cv).sum(1)[None]
    return dict(E=E, Etilde=Et, ybar=ybar, lowering=Et - E, E_free=E0, energy=E.argmin(1), measurement=Et.argmin(1))


def energy_loss(Z, cv, gamma, x, classes):
    """Mean cross-entropy of the energy readout."""
    E, _ = ground(hamiltonian(Z, joint(x, cv)))
    u = -gamma * E
    logp = u - np.log(np.exp(u - u.max(1, keepdims=True)).sum(1, keepdims=True)) - u.max(1, keepdims=True)
    return -logp[np.arange(len(x)), classes].mean()


def loss_and_gradient(Z, cv, gamma, x, classes, projectors):
    """Energy loss and its gradient from ground-state projectors (n, K, d, d) alone, Eqs. (7.8)-(7.10) of the
    notebook. No eigenvalue enters: energies are Tr(Pi H). Returns loss, gradient in theta (A, d^2), gradient in
    ln gamma."""
    n, K = len(x), len(cv); d = Z.shape[-1]; G = gell_mann(d)
    zj = joint(x, cv)
    H = hamiltonian(Z, zj)
    E = np.einsum("nkij,nkji->nk", projectors, H).real
    u = -gamma * E; m = u.max(1, keepdims=True)
    logp = u - m - np.log(np.exp(u - m).sum(1, keepdims=True))
    w = gamma * (np.eye(K)[classes] - np.exp(logp)) / n                    # weights w_{nk}
    S = np.einsum("nk,nkij->ij", w, projectors)                            # sum_{nk} w_{nk} Pi_{nk}
    D = np.einsum("nk,nka,nkij->aij", w, zj, projectors)                   # sum_{nk} w_{nk} z_a^{(n,k)} Pi_{nk}
    M = 0.5 * (Z @ S + S @ Z) - D
    return -logp[np.arange(n), classes].mean(), np.einsum("aij,mji->am", M, G).real, float((w * E).sum())


def pair_bases(d):
    """Measurement bases for the pairwise reconstruction at even d: the computational basis and, for each of d - 1
    divisions of the levels into disjoint pairs, one basis with relative phase 1 and one with relative phase i.
    For a power of two the divisions are the d - 1 nonzero bit masks, otherwise the rounds of a round-robin
    tournament. Returns (bases (2d - 1, d, d) with the kets as rows, list of pairings)."""
    assert d % 2 == 0, "d must be even"
    I = np.eye(d, dtype=complex); bases = [I]; pairings = []
    for r in range(1, d):
        if d & (d - 1) == 0:
            group = [(i, i ^ r) for i in range(d) if i < (i ^ r)]
        else:                                                              # level d - 1 is fixed, the others rotate
            group = sorted([tuple(sorted((d - 1, r - 1)))]
                           + [tuple(sorted(((r - 1 + i) % (d - 1), (r - 1 - i) % (d - 1)))) for i in range(1, d // 2)])
        pairings.append(group)
        for phase in (1, 1j):
            bases.append(np.array([(I[i] + s * phase * I[j]) / np.sqrt(2) for i, j in group for s in (1, -1)]))
    return np.array(bases), pairings


def born(psi, bases):
    """Born probabilities |<u|psi>|^2 of states psi (..., d) in every basis; returns (..., number of bases, d)."""
    return np.abs(np.einsum("bud,...d->...bu", bases.conj(), psi)) ** 2


def reconstruct(q, pairings, project=False):
    """Hermitian matrix from outcome probabilities or frequencies q (..., 2d - 1, d), Eq. (8.5). With
    project=True the result is replaced by the projector onto its leading eigenvector."""
    d = q.shape[-1]
    rho = np.zeros(q.shape[:-2] + (d, d), complex)
    rho[..., np.arange(d), np.arange(d)] = q[..., 0, :]
    for m, group in enumerate(pairings):
        for l, (i, j) in enumerate(group):
            dR = q[..., 2 * m + 1, 2 * l] - q[..., 2 * m + 1, 2 * l + 1]
            dI = q[..., 2 * m + 2, 2 * l] - q[..., 2 * m + 2, 2 * l + 1]
            rho[..., i, j] = 0.5 * dR - 0.5j * dI
            rho[..., j, i] = rho[..., i, j].conj()
    if project:
        v = np.linalg.eigh(rho)[1][..., -1]
        rho = v[..., :, None] * v[..., None, :].conj()
    return rho


def means(Z, z):
    """Operator means zbar_a(z) in the ground state of H_D(z), for z (..., A)."""
    _, psi = ground(hamiltonian(Z, z))
    return np.einsum("...i,aij,...j->...a", psi.conj(), Z, psi).real


def susceptibility(Z, z):
    """chi_ab(z) of Eq. (12.5) for one joint vector z (A,)."""
    w, v = np.linalg.eigh(hamiltonian(Z, z))
    M = np.einsum("i,aij,jm->am", v[:, 0].conj(), Z, v[:, 1:])
    return 2 * np.real((M / (w[1:] - w[0])) @ M.conj().T)


def descend(Z, z, dt=0.1, steps=400, polish=20000, tol=1e-10):
    """Follow dz/dt = -(z - zbar(z)) with the exact exponential step for frozen zbar, then iterate z = zbar(z).
    z may be (A,) or (n, A). Returns the end points and the largest residual |z - zbar|."""
    z = np.array(z, float)
    for _ in range(steps):
        b = means(Z, z); z = b + np.exp(-dt) * (z - b)
    for _ in range(polish):
        b = means(Z, z); r = np.abs(b - z).max(); z = b
        if r < tol:
            break
    return z, r


def adam(grad_fn, params, steps, lr=3e-3, lr_end=1.5e-4, b1=0.9, b2=0.999, eps=1e-8):
    """Adam with a cosine decay of the learning rate. grad_fn(params, step) returns (loss, list of gradients)."""
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]; history = []
    for t in range(1, steps + 1):
        rate = lr_end + 0.5 * (lr - lr_end) * (1 + np.cos(np.pi * (t - 1) / steps))
        loss, grads = grad_fn(params, t - 1); history.append(loss)
        for i, g in enumerate(grads):
            m[i] = b1 * m[i] + (1 - b1) * g; v[i] = b2 * v[i] + (1 - b2) * g * g
            params[i] = params[i] - rate * (m[i] / (1 - b1 ** t)) / (np.sqrt(v[i] / (1 - b2 ** t)) + eps)
    return params, np.array(history)


# ---------------------------------------------------------------------------------------------------------------
# Registers of several qudits (Secs. 14-16 of the notebook). The basis state of the register is the tensor product
# with qudit 0 as the leftmost factor.

def embed(ops, Q):
    """Tensor product over Q qudits of d levels with the matrices of the dict ops {qudit: matrix} and identities."""
    d = next(iter(ops.values())).shape[0]; out = np.eye(1, dtype=complex)
    for q in range(Q):
        out = np.kron(out, ops.get(q, np.eye(d)))
    return out


def embed_pair(T, q, p, Q):
    """Operator on Q qudits from a two-qudit operator T (d, d, d, d), with the indices (row of qudit q, row of
    qudit p, column of qudit q, column of qudit p), acting on the qudits q < p and as the identity on the others."""
    d = T.shape[0]; rest = [r for r in range(Q) if r not in (q, p)]; row = {q: 0, p: 1}; col = {q: 2, p: 3}
    for n, r in enumerate(rest):
        T = np.multiply.outer(T, np.eye(d)); row[r] = 4 + 2 * n; col[r] = 5 + 2 * n
    return T.transpose([row[r] for r in range(Q)] + [col[r] for r in range(Q)]).reshape(d ** Q, d ** Q)


def register_hamiltonian(w, v, x, y, J=None, induced=True):
    """Hamiltonian of a register of Q qudits for one input and one class vector y (K,).
    w: list of Q arrays (N_q, d^2), pixel coefficients of each qudit; x: list of Q arrays (N_q,), its inputs;
    v: array (Q, K, d^2), coefficients of the single-qudit parts Y^(q)_k of the class operators;
    induced: keep the products Y^(q)_k Y^(q')_k of the squared class term (False removes them);
    J: optional dict {(q, q'): array (d^2 - 1, d^2 - 1)} with q < q', the explicit interaction."""
    Q = len(w); d = int(round(np.sqrt(v.shape[-1]))); G = gell_mann(d); I = np.eye(d)
    H = 0.5 * (y @ y) * np.eye(d ** Q, dtype=complex)
    Y = [operators(v[q]) for q in range(Q)]
    for q in range(Q):
        M = operators(w[q]); R = M - x[q][:, None, None] * I
        h = 0.5 * np.einsum("aij,ajk->ik", R, R) + 0.5 * np.einsum("kij,kjl->il", Y[q], Y[q]) - np.einsum("k,kij->ij", y, Y[q])
        H = H + embed({q: h}, Q)
    for q in range(Q):
        for p in range(q + 1, Q):
            if induced:
                H = H + embed_pair(np.einsum("kij,kmn->imjn", Y[q], Y[p]), q, p, Q)
            if J is not None and (q, p) in J:
                H = H + embed_pair(np.einsum("ab,aij,bmn->imjn", J[q, p], G[1:], G[1:]), q, p, Q)
    return H


def register_gradient(w, v, x, y, Pi, J=None, induced=True):
    """Derivatives of the ground-state energy of register_hamiltonian from the projector Pi (d^Q, d^Q), by the
    Hellmann-Feynman theorem with the full matrices, Eqs. (14.6)-(14.8). Returns (list of arrays like w, array like
    v, dict like J with every pair q < q')."""
    Q = len(w); d = int(round(np.sqrt(v.shape[-1]))); G = gell_mann(d); K = len(y)
    mean = lambda O: np.trace(Pi @ O).real
    Y = [operators(v[q]) for q in range(Q)]
    Yfull = [sum(embed({q: Y[q][k]}, Q) for q in range(Q)) - y[k] * np.eye(d ** Q) for k in range(K)]
    gw = [np.zeros_like(wq) for wq in w]; gv = np.zeros_like(v); gJ = {}
    for q in range(Q):
        L = [embed({q: G[m]}, Q) for m in range(d * d)]
        M = operators(w[q])
        for a in range(len(M)):
            R = embed({q: M[a]}, Q) - x[q][a] * np.eye(d ** Q)
            gw[q][a] = [mean(0.5 * (R @ L[m] + L[m] @ R)) for m in range(d * d)]
        for k in range(K):
            for m in range(d * d):
                gv[q, k, m] = mean(0.5 * (Yfull[k] @ L[m] + L[m] @ Yfull[k]))
                if not induced:
                    gv[q, k, m] -= sum(mean(embed({q: G[m], p: Y[p][k]}, Q)) for p in range(Q) if p != q)
        for p in range(q + 1, Q):
            gJ[q, p] = np.array([[mean(embed({q: G[m], p: G[n]}, Q)) for n in range(1, d * d)] for m in range(1, d * d)])
    return gw, gv, gJ


def two_body_hamiltonian(w, c, x, y):
    """Two qudits with class operators Y_k = sum_{alpha, beta} c[k, alpha, beta] Lambda_alpha x Lambda_beta acting on
    both; w and x as in register_hamiltonian with Q = 2. Returns (H, the class operators (K, d^2, d^2))."""
    d = int(round(np.sqrt(c.shape[-1]))); G = gell_mann(d); I = np.eye(d * d)
    Y = np.einsum("kab,aij,bmn->kimjn", c, G, G).reshape(len(c), d * d, d * d)
    R = Y - y[:, None, None] * I
    H = 0.5 * np.einsum("kij,kjl->il", R, R)
    for q in range(2):
        Rq = operators(w[q]) - x[q][:, None, None] * np.eye(d)
        H = H + embed({q: 0.5 * np.einsum("aij,ajk->ik", Rq, Rq)}, 2)
    return H, Y


def two_body_gradient(c, y, Y, Pi):
    """dE/dc[k, alpha, beta] = Tr[(1/2){Y_k - y_k, Pi} Lambda_alpha x Lambda_beta], Eq. (14.6)."""
    d = int(round(np.sqrt(c.shape[-1]))); G = gell_mann(d)
    R = Y - y[:, None, None] * np.eye(d * d)
    Gk = 0.5 * (R @ Pi + Pi @ R)
    return np.einsum("kimjn,aji,bnm->kab", Gk.reshape(len(c), d, d, d, d), G, G).real


def entanglement_entropy(psi, d):
    """Von Neumann entropy of the reduced state of the first of two qudits."""
    p = np.linalg.svd(psi.reshape(d, d), compute_uv=False) ** 2
    p = p[p > 1e-300]
    return float(-(p * np.log(p)).sum())


def symmetrised_products(d):
    """D[alpha, mu, lam] with (1/2){Lambda_alpha, Lambda_mu} = sum_lam D[alpha, mu, lam] Lambda_lam, Eq. (16.2)."""
    G = gell_mann(d)
    norm = np.einsum("lij,lji->l", G, G).real
    return 0.5 * (np.einsum("aij,mjk,lki->aml", G, G, G) + np.einsum("mij,ajk,lki->aml", G, G, G)).real / norm


def local_means(psi, d, Q):
    """Means b[q, mu] = <Lambda^(q)_mu> and correlators C[q, q'][mu, nu] = <Lambda^(q)_mu Lambda^(q')_nu> (q < q') of
    a register state psi, with mu, nu = 0, ..., d^2 - 1 and Lambda_0 = 1, Eq. (16.1)."""
    G = gell_mann(d); t = psi.reshape((d,) * Q); b = np.zeros((Q, d * d)); C = {}
    for q in range(Q):
        rho = np.tensordot(t, t.conj(), axes=([i for i in range(Q) if i != q],) * 2)
        b[q] = np.einsum("ij,mji->m", rho, G).real
        for p in range(q + 1, Q):
            rest = [i for i in range(Q) if i not in (q, p)]
            rho2 = np.tensordot(t, t.conj(), axes=(rest, rest))                  # indices (q, p, q', p')
            C[q, p] = np.einsum("ijkl,mki,nlj->mn", rho2, G, G).real
    return b, C


def register_energy_local(w, v, x, y, b, C, J=None, induced=True):
    """Energy <H> of register_hamiltonian from the local means and correlators alone."""
    Q = len(w); d = int(round(np.sqrt(v.shape[-1]))); D = symmetrised_products(d)
    E = 0.5 * (y @ y)
    for q in range(Q):
        E += 0.5 * np.einsum("pa,pm,aml,l->", w[q], w[q], D, b[q]) - x[q] @ w[q] @ b[q] + 0.5 * x[q] @ x[q]
        E += 0.5 * np.einsum("ka,km,aml,l->", v[q], v[q], D, b[q]) - y @ v[q] @ b[q]
        for p in range(q + 1, Q):
            if induced:
                E += np.einsum("km,mn,kn->", v[q], C[q, p], v[p])
            if J is not None and (q, p) in J:
                E += (J[q, p] * C[q, p][1:, 1:]).sum()
    return E


def register_gradient_local(w, v, x, y, b, C, induced=True):
    """The derivatives of register_gradient from the local means and correlators alone, Eqs. (16.3)-(16.5)."""
    Q = len(w); d = int(round(np.sqrt(v.shape[-1]))); D = symmetrised_products(d)
    gw = [np.einsum("pa,aml,l->pm", w[q], D, b[q]) - np.outer(x[q], b[q]) for q in range(Q)]
    gv = np.stack([np.einsum("ka,aml,l->km", v[q], D, b[q]) - np.outer(y, b[q]) for q in range(Q)])
    if induced:
        for q in range(Q):
            for p in range(Q):
                if p != q:
                    Cqp = C[q, p] if q < p else C[p, q].T
                    gv[q] += v[p] @ Cqp.T
    gJ = {pair: Cm[1:, 1:].copy() for pair, Cm in C.items()}
    return gw, gv, gJ


def generator_readout(d):
    """For every Gell-Mann matrix mu = 1, ..., d^2 - 1: the index of the basis of pair_bases(d) in which it is
    diagonal, and its eigenvalue for each of the d outcomes of that basis. Returns (indices (d^2 - 1,), eigenvalues
    (d^2 - 1, d))."""
    G = gell_mann(d); bases, _ = pair_bases(d); index = []; values = []
    for m in range(1, d * d):
        for a, B in enumerate(bases):
            T = B.conj() @ G[m] @ B.T                                           # matrix elements <u_r|Lambda|u_s>
            if np.abs(T - np.diag(np.diag(T))).max() < 1e-12:
                index.append(a); values.append(np.diag(T).real); break
        else:
            raise ValueError("generator not diagonal in any basis")
    return np.array(index), np.array(values)


def register_born(psi, setting, bases):
    """Joint outcome probabilities (d, ..., d) of a register state when qudit q is measured in the basis
    bases[setting[q]]."""
    Q = len(setting); d = bases.shape[-1]; t = psi.reshape((d,) * Q)
    for q, a in enumerate(setting):
        t = np.moveaxis(np.tensordot(bases[a].conj(), t, axes=(1, q)), 0, q)
    return np.abs(t) ** 2


def local_means_from_settings(probabilities, settings, d):
    """Means and correlators, in the format of local_means, from the joint outcome probabilities of a list of
    settings (each a tuple with one basis index per qudit). Every pair of bases must occur on every pair of qudits."""
    Q = len(settings[0]); index, values = generator_readout(d)
    b = np.zeros((Q, d * d)); b[:, 0] = 1; C = {}
    marginal = lambda P, keep: P.sum(axis=tuple(i for i in range(Q) if i not in keep))
    for q in range(Q):
        for m in range(1, d * d):
            P = next(P for P, s in zip(probabilities, settings) if s[q] == index[m - 1])
            b[q, m] = marginal(P, (q,)) @ values[m - 1]
    for q in range(Q):
        for p in range(q + 1, Q):
            Cm = np.zeros((d * d, d * d)); Cm[0] = b[p]; Cm[:, 0] = b[q]
            for m in range(1, d * d):
                for n in range(1, d * d):
                    P = next(P for P, s in zip(probabilities, settings) if s[q] == index[m - 1] and s[p] == index[n - 1])
                    Cm[m, n] = values[m - 1] @ marginal(P, (q, p)) @ values[n - 1]
            C[q, p] = Cm
    return b, C
