"""Energy-based classifier with two coupled qudits (paper, Sec. IV). NumPy, double precision, CPU.

Qudit 1 carries the input x1 and qudit 2 the input x2 (the two halves of one image, or two whole images); the label
is shared. The joint index of the two qudits is i * d + j with qudit 1 first.

Models (mode)
  "single"            one qudit of dimension d which receives all pixels (the model of Sec. II). With d equal to the
                      joint dimension of two qudits every operator is general on the joint space.
  "uncoupled"         pixel operators M (x) 1 and 1 (x) M; class operators Y_k = Y1_k (x) 1 + 1 (x) Y2_k; the
                      Hamiltonian of Eq. (27) with the products sum_k Y1_k (x) Y2_k removed, H = h1 (x) 1 + 1 (x) h2
  "induced"           the full sum of squares of Eq. (27): H_uncoupled + sum_k Y1_k (x) Y2_k
  "explicit"          H_uncoupled + sum_{mu,nu>=1} J_mu,nu Lambda_mu (x) Lambda_nu, Eq. (28); J real, trainable and
                      zero at the start
  "induced+explicit"  H_induced + the same free J
  "twobody_class"     local pixel operators; class operators general on the joint space, Eq. (29),
                      Y_k = sum_{a,b=0}^{d^2-1} c[k,a,b] Lambda_a (x) Lambda_b; H = sum of squares

Parameters (dict of real arrays): "t1" (N1, d^2), "t2" (N2, d^2) Gell-Mann coefficients of the pixel operators of
qudit 1 and 2; "y1", "y2" (K, d^2) coefficients of the single-qudit parts of the class operators; "lng" = ln gamma;
"J" (d^2-1, d^2-1) in the explicit modes; "c" (K, d^2, d^2) in "twobody_class" (replaces y1, y2).
For mode "single" only "t1", "y1", "lng" exist.

Every Hamiltonian is  H(x, k) = [image part](x) + [label part](k) + const(x, k),  const = 1/2 |x|^2 + 1/2 |y^(k)|^2:
  image part   a1(x) (x) 1 + 1 (x) a2(x),   a_q(x) = 1/2 sum_p A_p^2 - sum_p x_p A_p
  label part   single-qudit class parts: l1(k) (x) 1 + 1 (x) l2(k) + V,
               l_q(k) = 1/2 sum_k' Yq_k'^2 - sum_k' y^(k)_k' Yq_k',
               V = [induced] sum_k Y1_k (x) Y2_k + [explicit] sum J_mu,nu Lambda_mu (x) Lambda_nu;
               twobody_class: 1/2 sum_k' Y_k'^2 - sum_k' y^(k)_k' Y_k'
The gradient is the analytic Hellmann-Feynman gradient, Eqs. (14.6)-(14.8) of the companion notebook; it needs the ground
states only.
"""
import numpy as np
from scipy.linalg import lapack

MODES = ("single", "uncoupled", "induced", "explicit", "induced+explicit", "twobody_class")
_POOL = None
N_PROC = 1
POOL_MIN_DIM = 16          # matrices of at least this dimension go to the worker processes


def set_threads(n):
    """Start n worker processes for the ground states. Call it before importing jax, because the pool is forked.
    LAPACK called through SciPy keeps the interpreter lock, so threads would not help. The results do not depend
    on n. Forked workers need Linux; with n = 1 (the default) no process is started and any platform works."""
    global _POOL, N_PROC
    import multiprocessing as mp
    if n > 1 and "fork" not in mp.get_all_start_methods():
        raise RuntimeError("more than one process needs the fork start method (Linux); use one process")
    N_PROC = n
    _POOL = mp.get_context("fork").Pool(n) if n > 1 else None


def kron_sum(h1, h2):
    """h1 (x) 1 + 1 (x) h2, shape (..., d^2, d^2); joint index i*d + j (qudit 1 first)."""
    d = h1.shape[-1]
    H = np.zeros(h1.shape[:-2] + (d, d, d, d), complex)
    for j in range(d):
        H[..., :, j, :, j] += h1
        H[..., j, :, j, :] += h2
    return H.reshape(h1.shape[:-2] + (d * d, d * d))


def _lowest(args):
    """Worker: lowest eigenpair of every H = image[b] + label[k] by LAPACK zheevr (index range 1..1).
    image is (b, D, D) or a pair (a1, a2) of (b, d, d) arrays for a1 (x) 1 + 1 (x) a2; label is (Kc, D, D)."""
    image, label = args
    if isinstance(image, tuple):
        image = kron_sum(*image)
    b, Kc, D = image.shape[0], label.shape[0], label.shape[-1]
    E = np.empty((b, Kc)); psi = np.empty((b, Kc, D), complex)
    for i in range(b):
        for k in range(Kc):
            w, z, m, isuppz, info = lapack.zheevr(image[i] + label[k], range="I", il=1, iu=1, lower=1, overwrite_a=1)
            if info != 0 or m != 1:
                raise RuntimeError(f"zheevr failed: info={info}, m={m}")
            E[i, k] = w[0]; psi[i, k] = z[:, 0]
    return E, psi


def ground_all(image, label):
    """Lowest eigenvalue (B, Kc) and eigenvector (B, Kc, D) of image[b] + label[k]; see _lowest."""
    B = len(image[0]) if isinstance(image, tuple) else len(image)
    if _POOL is None or B < 2 * N_PROC:
        return _lowest((image, label))
    parts = np.array_split(np.arange(B), 2 * N_PROC)
    sub = lambda i: tuple(a[i] for a in image) if isinstance(image, tuple) else image[i]
    out = _POOL.map(_lowest, [(sub(i), label) for i in parts])
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def gell_mann(d):
    """Identity and the d^2 - 1 generalised Gell-Mann matrices (d^2, d, d), Tr(L_mu L_nu) = 2 delta for mu, nu > 0.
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


_GM, _IDX = {}, {}


def gm(d):
    if d not in _GM:
        _GM[d] = gell_mann(d)
    return _GM[d]


def _idx(d):
    """Index tables of the basis: rows i, columns j of the pairs i < j, and the (d, d) matrix of the diagonals of
    the identity and of the d - 1 diagonal generators."""
    if d not in _IDX:
        iu = np.triu_indices(d, 1)
        Dm = np.zeros((d, d)); Dm[0] = 1
        for l in range(1, d):
            Dm[l, :l] = 1; Dm[l, l] = -l; Dm[l] *= np.sqrt(2 / (l * (l + 1)))
        _IDX[d] = (iu[0], iu[1], Dm)
    return _IDX[d]


def ops(theta):
    """Hermitian operators Z_a = sum_mu theta[a, mu] Lambda_mu, shape (A, d, d). Same result as
    tensordot(theta, gell_mann(d)), without the dense basis."""
    d = int(round(np.sqrt(theta.shape[1]))); i, j, Dm = _idx(d); npair = len(i)
    Z = np.zeros((theta.shape[0], d, d), complex)
    off = theta[:, 1:1 + 2 * npair:2] - 1j * theta[:, 2:2 + 2 * npair:2]
    Z[:, i, j] = off; Z[:, j, i] = off.conj()
    diag = theta[:, 0:1] * Dm[0][None] + theta[:, 1 + 2 * npair:] @ Dm[1:]
    Z[:, np.arange(d), np.arange(d)] = diag
    return Z


def to_coeff(M):
    """Re Tr[M_a Lambda_mu] for Hermitian matrices M (A, d, d): the gradient with respect to the coefficients.
    Same result as einsum("aij,mji->am", M, gell_mann(d)).real."""
    d = M.shape[-1]; i, j, Dm = _idx(d); npair = len(i)
    g = np.empty((M.shape[0], d * d))
    off = M[:, i, j]
    g[:, 1:1 + 2 * npair:2] = 2 * off.real; g[:, 2:2 + 2 * npair:2] = -2 * off.imag
    diag = M[:, np.arange(d), np.arange(d)].real
    g[:, 0] = diag.sum(1); g[:, 1 + 2 * npair:] = diag @ Dm[1:].T
    return g


def coeffs(Z):
    """Real Gell-Mann coefficients (A, d^2) of Hermitian operators (A, d, d)."""
    d = Z.shape[-1]
    c = to_coeff(Z)
    c[:, 0] /= d; c[:, 1:] /= 2
    return c


def ops2(c):
    """Joint operators Y_k = sum_ab c[k, a, b] Lambda_a (x) Lambda_b, shape (K, d^2, d^2)."""
    d = int(round(np.sqrt(c.shape[1]))); G = gm(d)
    return np.einsum("kab,aim,bjn->kijmn", c, G, G, optimize=True).reshape(c.shape[0], d * d, d * d)


def to_coeff2(M, d):
    """Re Tr[M_k (Lambda_a (x) Lambda_b)] for Hermitian M (K, d^2, d^2), shape (K, d^2, d^2)."""
    G = gm(d)
    return np.einsum("kijmn,ami,bnj->kab", M.reshape(-1, d, d, d, d), G, G, optimize=True).real


def class_vectors(train_classes, K, kappa):
    f = np.bincount(train_classes, minlength=K) / len(train_classes)
    return kappa * (np.eye(K) - f), f


def init_params(rng, mode, d, N1, N2, K, scale, gamma=1.0):
    """Initial coefficients: independent Gaussian numbers of standard deviation scale / sqrt(2 d), and scale / d for the
    identity, drawn as the coefficients of (P + P^T)/2 + i (Q - Q^T)/2 with Gaussian P, Q of standard
    deviation scale / sqrt(d)
    (Appendix C 1), d the dimension of the qudit the operator acts on. Returned as coefficients.
    The random numbers are drawn in the same order for all two-qudit modes, so a given rng state gives the same
    local operators in every two-qudit mode. J and the two-body class coefficients start at zero."""
    def herm(n):
        P = rng.normal(size=(n, d, d)) * scale / np.sqrt(d); Q = rng.normal(size=(n, d, d)) * scale / np.sqrt(d)
        return coeffs((P + P.swapaxes(1, 2)) / 2 + 1j * (Q - Q.swapaxes(1, 2)) / 2)
    p = {"t1": herm(N1)}
    if mode != "single":
        p["t2"] = herm(N2)
    p["y1"] = herm(K)
    if mode != "single":
        p["y2"] = herm(K)
    p["lng"] = np.array(np.log(gamma))
    if "explicit" in mode:
        p["J"] = np.zeros((d * d - 1, d * d - 1))
    if mode == "twobody_class":
        y1, y2 = p.pop("y1"), p.pop("y2")
        c = np.zeros((K, d * d, d * d)); c[:, :, 0] = y1; c[:, 0, :] += y2      # c[k,0,0] = y1[k,0] + y2[k,0]
        p["c"] = c
    return p


def n_parameters(params):
    return int(sum(np.size(v) for v in params.values()))


def interaction(params, mode):
    """V (d^2, d^2) = c sum_k Y1_k (x) Y2_k + sum J_mu,nu L_mu (x) L_nu, or None: the products of the class
    term of Eq. (27) and the interaction of Eq. (28)."""
    if mode in ("single", "uncoupled", "twobody_class"):
        return None
    d = int(round(np.sqrt(params["y1"].shape[1])))
    V = np.zeros((d, d, d, d), complex)
    if "induced" in mode:
        V += np.einsum("kac,kbd->abcd", ops(params["y1"]), ops(params["y2"]))
    if "explicit" in mode:
        G = gm(d)[1:]
        V += np.einsum("mn,mac,nbd->abcd", params["J"], G, G, optimize=True)
    return V.reshape(d * d, d * d)


def _sq(A):
    """1/2 sum_a A_a^2."""
    a, d = A.shape[0], A.shape[-1]
    return 0.5 * (A.transpose(1, 0, 2).reshape(d, a * d) @ A.reshape(a * d, d))


def solve(params, mode, x1, x2, cv):
    """Ground states of H(x, k) for all images and all rows of cv (K rows, or one zero row for the class-free case).
    Returns E (B, Kc) and a dict: for a single qudit the eigenvectors v (B, Kc, d); for two qudits rho1, rho2 and
    psi (B, Kc, d, d) with psi[i, j] the amplitude of |i>_1 |j>_2."""
    B, Kc = len(x1), len(cv)
    A1 = ops(params["t1"]); d = A1.shape[-1]
    a1 = _sq(A1)[None] - ops(x1 @ params["t1"])                              # image part of qudit 1, (B, d, d)
    const = 0.5 * (cv * cv).sum(1)[None] + 0.5 * (x1 * x1).sum(1)[:, None]
    if mode == "single":
        Y1 = ops(params["y1"])
        l1 = _sq(Y1)[None] - np.tensordot(cv, Y1, axes=(1, 0))               # label part, (Kc, d, d)
        if d >= POOL_MIN_DIM:
            E, v = ground_all(a1, l1)
        else:
            w, vv = np.linalg.eigh(a1[:, None] + l1[None])
            E, v = w[..., 0], vv[..., :, 0]
        return E + const, {"v": v}                                           # eigenvectors (B, Kc, d)
    if mode not in MODES:
        raise ValueError(mode)
    A2 = ops(params["t2"])
    a2 = _sq(A2)[None] - ops(x2 @ params["t2"])
    const = const + 0.5 * (x2 * x2).sum(1)[:, None]
    if mode == "twobody_class":
        Y = ops2(params["c"])
        label = _sq(Y)[None] - np.tensordot(cv, Y, axes=(1, 0))              # (Kc, D, D)
        E, v = ground_all((a1, a2), label)
        psi = v.reshape(B, Kc, d, d)
    else:
        Y1, Y2 = ops(params["y1"]), ops(params["y2"])
        l1 = _sq(Y1)[None] - np.tensordot(cv, Y1, axes=(1, 0))
        l2 = _sq(Y2)[None] - np.tensordot(cv, Y2, axes=(1, 0))
        if mode == "uncoupled":                                              # two d x d problems
            w1, v1 = np.linalg.eigh(a1[:, None] + l1[None]); w2, v2 = np.linalg.eigh(a2[:, None] + l2[None])
            psi = v1[..., :, 0][..., :, None] * v2[..., :, 0][..., None, :]
            E = w1[..., 0] + w2[..., 0]
        else:
            E, v = ground_all((a1, a2), kron_sum(l1, l2) + interaction(params, mode)[None])
            psi = v.reshape(B, Kc, d, d)
    rho1 = np.einsum("nkij,nklj->nkil", psi, psi.conj())      # Tr[rho1 O] = <O (x) 1>
    rho2 = np.einsum("nkij,nkil->nkjl", psi, psi.conj())      # Tr[rho2 O] = <1 (x) O>
    return E + const, {"rho1": rho1, "rho2": rho2, "psi": psi}


def log_probs(E, gamma):
    """ln p(k|x) = ln softmax_k(-gamma E_k), Eq. (9)."""
    u = -gamma * E; m = u.max(1, keepdims=True)
    return u - m - np.log(np.exp(u - m).sum(1, keepdims=True))


def loss_only(params, mode, x1, x2, cv, classes):
    E, _ = solve(params, mode, x1, x2, cv)
    return -log_probs(E, np.exp(params["lng"]))[np.arange(len(classes)), classes].mean()


def _weighted(w, rho=None, v=None):
    """S = sum_nk w_nk rho_nk, R_n = sum_k w_nk rho_nk, R_k = sum_n w_nk rho_nk, from reduced states
    rho (B, K, d, d) or, for a single qudit, from the eigenvectors v (B, K, d) without forming the projectors."""
    if v is not None:
        vw = v * w[..., None]
        R = vw.transpose(0, 2, 1) @ v.conj()                                  # (B, d, d)
        Rk = vw.transpose(1, 2, 0) @ v.conj().transpose(1, 0, 2)              # (K, d, d)
    else:
        R = np.einsum("nk,nkij->nij", w, rho); Rk = np.einsum("nk,nkij->kij", w, rho)
    return R.sum(0), R, Rk


def _site_grad(A, Y, x, cv, w, rho=None, v=None):
    """Gradients of one qudit without cross terms, Eq. (14.6) of the notebook summed over images and labels:
    pixels: Re Tr(M_p L_mu) with M_p = 1/2 {A_p, S} - D_p, returned as coefficients (N, d^2);
    local class parts: the matrices M_k' = 1/2 {Y_k', S} - D_k' (K, d, d), or None when Y is None.
    Uses 1/2 {A, S} = Herm(A S) for Hermitian A, S and the linearity of to_coeff: to_coeff(D_p) = x^T to_coeff(R)."""
    S, R, Rk = _weighted(w, rho, v)
    AS = A @ S
    gA = to_coeff(0.5 * (AS + AS.conj().swapaxes(1, 2))) - x.T @ to_coeff(R)
    if Y is None:
        return gA, None
    Dy = np.tensordot(cv.T, Rk, axes=(1, 0))                   # (K, d, d)  sum_nk w_nk y^(k)_k' rho_nk
    MY = 0.5 * (Y @ S + S @ Y) - Dy
    return gA, MY


def loss_and_grad(params, mode, x1, x2, cv, classes):
    """Energy loss (mean cross-entropy of softmax(-gamma E_k)) and its analytic gradient for every parameter
    (Eqs. (11)-(15) with the derivatives of Eqs. (14.6)-(14.8) of the companion notebook)."""
    n, K = len(classes), len(cv)
    gamma = np.exp(params["lng"])
    E, st = solve(params, mode, x1, x2, cv)
    logp = log_probs(E, gamma)
    loss = -logp[np.arange(n), classes].mean()
    w = gamma * (np.eye(K)[classes] - np.exp(logp)) / n        # dL/dE_nk
    g = {"lng": np.array((w * E).sum())}                       # Eq. (13)
    A1 = ops(params["t1"]); d = A1.shape[-1]
    if mode == "single":
        g["t1"], MY1 = _site_grad(A1, ops(params["y1"]), x1, cv, w, v=st["v"])
        g["y1"] = to_coeff(MY1)
        return loss, g
    A2 = ops(params["t2"])
    if mode == "twobody_class":
        g["t1"], _ = _site_grad(A1, None, x1, cv, w, rho=st["rho1"])
        g["t2"], _ = _site_grad(A2, None, x2, cv, w, rho=st["rho2"])
        psi = st["psi"].reshape(n, K, d * d)
        Rk = np.einsum("nk,nki,nkj->kij", w, psi, psi.conj(), optimize=True)   # sum_n w_nk Pi_nk, (K, D, D)
        S = Rk.sum(0)
        Y = ops2(params["c"])
        MY = 0.5 * (Y @ S + S @ Y) - np.tensordot(cv.T, Rk, axes=(1, 0))       # notebook, Eq. (14.6)
        g["c"] = to_coeff2(MY, d)
        return loss, g
    Y1, Y2 = ops(params["y1"]), ops(params["y2"])
    g["t1"], MY1 = _site_grad(A1, Y1, x1, cv, w, rho=st["rho1"])
    g["t2"], MY2 = _site_grad(A2, Y2, x2, cv, w, rho=st["rho2"])
    if mode != "uncoupled":
        psi = st["psi"].reshape(n * K, d * d)
        W = ((w.reshape(-1, 1) * psi).T @ psi.conj()).reshape(d, d, d, d)   # W[i',j',i,j] = sum w psi_i'j' psi*_ij
        if "induced" in mode:                                  # products Y1 (x) Y2 kept
            MY1 = MY1 + np.einsum("ajcb,kbj->kac", W, Y2)      # T1_k[i',i] = sum_jj' W[i',j',i,j] Y2_k[j,j']
            MY2 = MY2 + np.einsum("ibaj,kai->kbj", W, Y1)      # T2_k[j',j] = sum_ii' W[i',j',i,j] Y1_k[i,i']
        if "explicit" in mode:                                 # notebook, Eq. (14.8): dL/dJ_mn = sum_nk w_nk <L_m (x) L_n>
            G = gm(d)[1:]
            g["J"] = np.einsum("abij,mia,njb->mn", W, G, G, optimize=True).real
    g["y1"], g["y2"] = to_coeff(MY1), to_coeff(MY2)
    return loss, g


def entropy(psi):
    """Entanglement entropy (natural log) between the two qudits for amplitudes psi (..., d, d)."""
    s = np.linalg.svd(psi, compute_uv=False) ** 2
    s = np.clip(s, 1e-300, None)
    return -(s * np.log(s)).sum(-1)


def evaluate(params, mode, x1, x2, cv, f, kappa, classes, chunk=500, log=None):
    """Both readouts by exact diagonalisation. Returns a dict of arrays over the images."""
    K = len(cv)
    out = {k: [] for k in ("E", "ybar", "E_free", "S_ent", "S_free")}
    for i in range(0, len(classes), chunk):
        a, b = x1[i:i + chunk], (x2[i:i + chunk] if x2 is not None else None)
        E, st = solve(params, mode, a, b, cv)
        E0, s0 = solve(params, mode, a, b, np.zeros((1, K)))
        if mode == "twobody_class":
            p0 = s0["psi"][:, 0].reshape(len(a), -1)
            ybar = np.einsum("ni,kij,nj->nk", p0.conj(), ops2(params["c"]), p0, optimize=True).real
        elif mode == "single":
            v0 = s0["v"][:, 0]
            ybar = np.einsum("ni,kij,nj->nk", v0.conj(), ops(params["y1"]), v0, optimize=True).real
        else:
            ybar = (np.einsum("nij,kji->nk", s0["rho1"][:, 0], ops(params["y1"])).real
                    + np.einsum("nij,kji->nk", s0["rho2"][:, 0], ops(params["y2"])).real)
        if mode != "single":
            out["S_ent"].append(entropy(st["psi"])); out["S_free"].append(entropy(s0["psi"][:, 0]))
        out["E"].append(E); out["ybar"].append(ybar); out["E_free"].append(E0[:, 0])
        if log is not None and (i // chunk) % 5 == 0:
            log(f"  evaluated {i + len(a)} images")
    out = {k: np.concatenate(v) for k, v in out.items() if v}
    out["Etilde"] = out["E_free"][:, None] - out["ybar"] @ cv.T + 0.5 * (cv * cv).sum(1)[None]
    out["pred_energy"] = out["E"].argmin(1)
    out["pred_measurement"] = (out["ybar"] + kappa * f[None]).argmax(1)
    out["acc_energy"] = float((out["pred_energy"] == classes).mean())
    out["acc_measurement"] = float((out["pred_measurement"] == classes).mean())
    return out


def class_vectors_from_f(f, kappa):
    """y^(k) = kappa (e_k - f) for given class frequencies f."""
    f = np.asarray(f, float)
    return kappa * (np.eye(len(f)) - f), f
