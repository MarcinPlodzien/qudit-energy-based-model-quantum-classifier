"""Reference implementation of the Hamiltonians of the paper for the tests of the two-qudit code.

Nothing here imports the tested code. Every Hamiltonian is built term by term from Kronecker products and explicit
squares, as printed in the paper:

  single qudit   H(x, y) = 1/2 sum_p (X_p - x_p)^2 + 1/2 sum_k (Y_k - y_k)^2                      Eq. (12)
  two qudits     X^(1)_p = M^(1)_p (x) 1, X^(2)_p = 1 (x) M^(2)_p                                    Eq. (43)
     induced        Y_k = Y1_k (x) 1 + 1 (x) Y2_k, full square
     uncoupled      induced minus sum_k Y1_k (x) Y2_k
     explicit       uncoupled + sum_{mu,nu>=1} J_mu,nu L_mu (x) L_nu                                 Eq. (44)
     induced+explicit   induced + the same J term
     twobody_class  Y_k = sum_{a,b>=0} c_kab L_a (x) L_b, full square                               Eq. (45)

The only convention shared with the code is the order of the basis matrices in a coefficient vector (identity; for
every pair i < j in row-major order the symmetric and then the antisymmetric matrix; the d - 1 diagonal matrices),
which the paper does not fix. The matrices themselves are written from the textbook definition.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np


def basis(d):
    """Lambda_0 = 1 and the d^2 - 1 generalised Gell-Mann matrices, Tr L_mu L_nu = 2 delta (mu, nu >= 1)."""
    out = [np.eye(d, dtype=complex)]
    for i in range(d):
        for j in range(i + 1, d):
            e = np.zeros((d, d), complex)
            e[i, j] = 1
            out.append(e + e.T)                    # |i><j| + |j><i|
            out.append(-1j * e + 1j * e.T)         # -i|i><j| + i|j><i|
    for l in range(1, d):
        v = np.zeros(d)
        v[:l] = 1
        v[l] = -l
        out.append(np.sqrt(2.0 / (l * (l + 1))) * np.diag(v).astype(complex))
    return np.array(out)


def op(theta, d=None):
    """sum_mu theta[..., mu] Lambda_mu."""
    d = int(round(np.sqrt(theta.shape[-1]))) if d is None else d
    return np.tensordot(theta, basis(d), axes=(-1, 0))


def class_vectors(freq, kappa):
    freq = np.asarray(freq, float)
    return kappa * (np.eye(len(freq)) - freq[None, :])       # row k is y^(k) = kappa (e_k - f)


def h_single(w, v, x, y):
    """Single qudit, Eq. (12): w (N, d^2), v (K, d^2), x (N,), y (K,)."""
    d = int(round(np.sqrt(w.shape[1])))
    I = np.eye(d)
    H = np.zeros((d, d), complex)
    for p in range(len(w)):
        Q = op(w[p]) - x[p] * I
        H += 0.5 * Q @ Q
    for k in range(len(v)):
        Q = op(v[k]) - y[k] * I
        H += 0.5 * Q @ Q
    return H


def h_two(mode, p, x1, x2, y):
    """Two qudits, joint index i*d + j (qudit 1 first). p: dict with t1, t2 and y1, y2 [, J] or c."""
    d = int(round(np.sqrt(p["t1"].shape[1])))
    I, ID = np.eye(d), np.eye(d * d)
    G = basis(d)
    H = np.zeros((d * d, d * d), complex)
    for a in range(len(p["t1"])):
        Q = np.kron(op(p["t1"][a]), I) - x1[a] * ID
        H += 0.5 * Q @ Q
    for a in range(len(p["t2"])):
        Q = np.kron(I, op(p["t2"][a])) - x2[a] * ID
        H += 0.5 * Q @ Q
    K = len(y)
    if mode == "twobody_class":
        for k in range(K):
            Y = sum(p["c"][k, a, b] * np.kron(G[a], G[b]) for a in range(d * d) for b in range(d * d))
            Q = Y - y[k] * ID
            H += 0.5 * Q @ Q
        return H
    for k in range(K):
        Y1, Y2 = op(p["y1"][k]), op(p["y2"][k])
        Q = np.kron(Y1, I) + np.kron(I, Y2) - y[k] * ID
        H += 0.5 * Q @ Q
        if "induced" not in mode:                 # uncoupled, explicit: the products Y1 (x) Y2 are removed
            H -= np.kron(Y1, Y2)
    if "explicit" in mode:
        for m in range(1, d * d):
            for n in range(1, d * d):
                H += p["J"][m - 1, n - 1] * np.kron(G[m], G[n])
    return H


def ground(H):
    w, v = np.linalg.eigh(H)
    return w[0], v[:, 0], w


def loss_from_energies(E, classes, gamma):
    """Eqs. (18)-(20): mean of gamma E_kn + ln sum_k exp(-gamma E_k)."""
    E = np.asarray(E)
    n = len(classes)
    return float(np.mean(gamma * E[np.arange(n), classes] + np.log(np.exp(-gamma * E).sum(1))))


def vn_entropy(psi, d):
    """S = -Tr rho_1 ln rho_1, rho_1 = Tr_2 |psi><psi|, from the definition (eigenvalues of rho_1)."""
    m = psi.reshape(d, d)
    rho1 = m @ m.conj().T
    ev = np.linalg.eigvalsh(rho1)
    ev = ev[ev > 1e-300]
    return float(-(ev * np.log(ev)).sum())


# ----------------------------------------------------------------------------------------------- JAX versions
def jax_modules():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    return jax, jnp


def jax_loss_two(mode, d, N1, N2, K):
    """Returns loss(params, x1, x2, cv, classes) in JAX (dense Kronecker Hamiltonians, eigvalsh), for autodiff."""
    jax, jnp = jax_modules()
    G = jnp.asarray(basis(d))
    I, ID = jnp.eye(d), jnp.eye(d * d)
    GG = jnp.einsum("aij,bkl->abikjl", G, G).reshape(d * d, d * d, d * d, d * d)   # L_a (x) L_b

    def o(theta):
        return jnp.tensordot(theta, G, axes=(-1, 0))

    def ham(p, x1, x2, y):
        A1 = jnp.einsum("pij,kl->pikjl", o(p["t1"]), I).reshape(-1, d * d, d * d) - x1[:, None, None] * ID
        A2 = jnp.einsum("kl,pij->pkilj", I, o(p["t2"])).reshape(-1, d * d, d * d) - x2[:, None, None] * ID
        H = 0.5 * jnp.einsum("pij,pjk->ik", A1, A1) + 0.5 * jnp.einsum("pij,pjk->ik", A2, A2)
        if mode == "twobody_class":
            Y = jnp.einsum("kab,abij->kij", p["c"], GG) - y[:, None, None] * ID
            return H + 0.5 * jnp.einsum("kij,kjl->il", Y, Y)
        Y1, Y2 = o(p["y1"]), o(p["y2"])
        Y1f = jnp.einsum("pij,kl->pikjl", Y1, I).reshape(-1, d * d, d * d)
        Y2f = jnp.einsum("kl,pij->pkilj", I, Y2).reshape(-1, d * d, d * d)
        Y = Y1f + Y2f - y[:, None, None] * ID
        H = H + 0.5 * jnp.einsum("kij,kjl->il", Y, Y)
        if "induced" not in mode:
            H = H - jnp.einsum("kij,kjl->il", Y1f, Y2f)
        if "explicit" in mode:
            H = H + jnp.einsum("mn,mnij->ij", p["J"], GG[1:, 1:])
        return H

    def loss(p, x1, x2, cv, classes):
        Hs = jax.vmap(lambda a, b: jax.vmap(lambda y: ham(p, a, b, y))(cv))(x1, x2)
        E = jnp.linalg.eigvalsh(Hs)[..., 0]
        g = jnp.exp(p["lng"])
        lp = jax.nn.log_softmax(-g * E, axis=1)
        return -lp[jnp.arange(len(classes)), classes].mean()

    return loss
