"""Generate 00_analytics_and_numerics.ipynb (run: python3 build_notebook.py)."""
import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =============================================================================
md(r"""
# Energy-based quantum machine learning model for classification with qudits: analytics and numerics

Companion notebook to M. Płodzień, *Energy-based quantum machine learning model for classification with qudits*.

The sections follow the order of the paper. Sections 1–3, 11 and 16, as well as the derivatives of Sec. 14, contain background and derivations that the paper leaves out. Each analytical result is derived in the text, its identities are verified with SymPy, exactly or at random points with 30-digit precision, and it is compared with an independent numerical evaluation, usually a dense diagonalisation or a finite difference. A failed identity stops the notebook. The numerical routines are collected in `qudit_ebm.py`, which shares no code with the research code of the paper. Equations are numbered by section, so Eq. (7.3) is the third equation of Sec. 7. Sections 1–13 treat the classifier with a single qudit, Secs. 14–16 two qudits and larger registers, and Secs. 17 and 18 are numerical demonstrations with a single qudit. The correspondence with the sections and equations of the paper is given at the start of every section.

**Contents**
1. Associative memory in a Hopfield network
2. Classification with a Boltzmann machine
3. Quantum Boltzmann machines
4. Hermitian operators on a qudit and the displacement Hamiltonian
5. Hamiltonians and energies of an image and a label
6. Bound for commuting pixel and class operators
7. Training and the analytical gradient of the loss
8. Reconstruction of the ground-state projector from Born probabilities
9. The measurement readout as the energy readout in a single state
10. Response of the ground state
11. Effect of an update at fixed state
12. The energy landscape in the joint vector
13. Counting coefficients, bases and state preparations
14. Two coupled qudits: Hamiltonians and derivatives of the energy
15. Bound for separate qudits
16. Gradient for a register of several qudits from local measurements
17. A classifier trained from start to finish
18. The stored models of the paper

The notebook requires Python ≥ 3.10 with NumPy, SciPy, SymPy, mpmath, Matplotlib and scikit-learn (used only for its bundled set of 8×8 digits). All computations run on the CPU. With the default parameters of the next cell the notebook runs in a few minutes.
""")

code(r"""
D_SMALL    = 4      # qudit dimension of the classifier trained in Sec. 17
STEPS      = 600    # Adam updates in Sec. 17
BATCH      = 100    # images per update in Sec. 17
SAVE_FIGS  = True   # write figures to ./figures
PAPER_DATA = ".."                        # repository root: data/ and results/ with the stored models (Sec. 18, optional)
PAPER_RUNS = "../experiments/gradients"

import os, time, itertools
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np, sympy as sp, mpmath as mp
from scipy.linalg import expm
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import qudit_ebm as qe

plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 300})
PALETTE = ["#3B6EA8", "#C0803A", "#5B8C5A", "#9C5B8C", "#7F7F7F"]
os.makedirs("figures", exist_ok=True)

def verify(expr, statement, ntest=4):
    # Assert that a SymPy expression (scalar or matrix) vanishes identically. Exact
    # expansion and, for short expressions, simplification are attempted first; otherwise
    # the expression is evaluated at random points of its free symbols with 30 significant digits.
    is_zero = lambda e: e == 0 or (hasattr(e, "is_zero_matrix") and e.is_zero_matrix is True)
    z = expr.applyfunc(sp.expand) if hasattr(expr, "applyfunc") else sp.expand(expr)
    if not is_zero(z) and sp.count_ops(z) < 600:
        z = sp.simplify(z)
    if is_zero(z):
        print(f"[exact]    {statement}"); return
    rng = np.random.default_rng(0)
    free = sorted(z.free_symbols, key=str)
    for _ in range(ntest):
        val = sp.N(z.subs({v: sp.Float(rng.uniform(0.1, 1.3), 30) for v in free}), 30)
        vals = val if hasattr(val, "shape") else [val]
        assert max(abs(complex(e)) for e in vals) < 1e-20, f"failed: {statement}"
    print(f"[numeric]  {statement}")

def check(error, statement, tol=1e-7):
    # Assert that a numerical error is below a tolerance and print it.
    assert error < tol, f"failed: {statement} (error {error:.1e})"
    print(f"[{error:.1e}]  {statement}")

def gell_mann_sym(d):
    # identity and generalised Gell-Mann matrices as exact SymPy matrices, in the order of qudit_ebm.gell_mann
    out = [sp.eye(d)]
    for i in range(d):
        for j in range(i + 1, d):
            s = sp.zeros(d, d); s[i, j] = s[j, i] = 1; out.append(s)
            a = sp.zeros(d, d); a[i, j] = -sp.I; a[j, i] = sp.I; out.append(a)
    for l in range(1, d):
        out.append(sp.diag(*([1] * l + [-l] + [0] * (d - l - 1))) * sp.sqrt(sp.Rational(2, l * (l + 1))))
    return out

def hermitian_sym(name, d):
    # generic Hermitian d x d matrix with independent real symbols
    M = sp.zeros(d, d)
    for i in range(d):
        M[i, i] = sp.Symbol(f"{name}_{i}{i}", real=True)
        for j in range(i + 1, d):
            re, im = sp.Symbol(f"{name}r_{i}{j}", real=True), sp.Symbol(f"{name}i_{i}{j}", real=True)
            M[i, j] = re + sp.I * im; M[j, i] = re - sp.I * im
    return M

anti = lambda A, B: A * B + B * A
""")

# =============================================================================
md(r"""
## 1. Associative memory in a Hopfield network

*Paper: not derived there. Background for the minima of the energy in Sec. III C.*

A Hopfield network consists of $N_{\rm s}$ Ising spins $s_p=\pm1$ with symmetric couplings $J_{pq}=J_{qp}$ and the energy [1, 2]
$$E(\mathbf s)=-\frac12\sum_{p=1}^{N_{\rm s}}\sum_{q\neq p}J_{pq}\,s_ps_q. \tag{1.1}$$
The field that the other spins exert on spin $p$ is
$$h_p(\mathbf s)=\sum_{q\neq p}J_{pq}s_q , \tag{1.2}$$
and since every pair appears twice in Eq. (1.1), the terms that contain $s_p$ add up to $-s_ph_p$. Flipping the single spin $p$, $s_p\to-s_p$, therefore changes the energy by
$$E(\mathbf s')-E(\mathbf s)=2\,s_p\,h_p(\mathbf s). \tag{1.3}$$
At zero temperature one spin at a time aligns with its field, $s_p\to\mathrm{sgn}\,h_p$. The spin flips only if $s_ph_p<0$, and then Eq. (1.3) gives the change $-2|h_p|<0$. Such an update never raises the energy. The symmetry of the couplings and the absence of the term $q=p$ are both needed for Eq. (1.3).
""")

code(r"""
Ns = 4
s = sp.symbols(f"s1:{Ns + 1}")
J = sp.zeros(Ns, Ns)
for p in range(Ns):
    for q in range(p + 1, Ns):
        J[p, q] = J[q, p] = sp.Symbol(f"J_{p + 1}{q + 1}")
E_hop = lambda spins: -sp.Rational(1, 2) * sum(J[p, q] * spins[p] * spins[q] for p in range(Ns) for q in range(Ns) if q != p)
for p in range(Ns):
    flipped = [(-s[q] if q == p else s[q]) for q in range(Ns)]
    h_p = sum(J[p, q] * s[q] for q in range(Ns) if q != p)
    verify(sp.expand(E_hop(flipped) - E_hop(s) - 2 * s[p] * h_p), f"flip of spin {p + 1}: E(s') - E(s) = 2 s_p h_p")
""")

md(r"""
The network stores $N_{\rm pat}$ patterns $\boldsymbol\xi^{(n)}$, each a configuration with entries $\xi^{(n)}_p=\pm1$, through the Hebbian rule [3, 2]
$$J_{pq}=\frac1{N_{\rm s}}\sum_{n=1}^{N_{\rm pat}}\xi^{(n)}_p\xi^{(n)}_q . \tag{1.4}$$
To see why a stored pattern is stable, place the network in pattern $m$ and evaluate the field (1.2). Separating the term $n=m$ of Eq. (1.4) and using $(\xi^{(m)}_q)^2=1$ gives
$$h_p\big(\boldsymbol\xi^{(m)}\big)=\frac{N_{\rm s}-1}{N_{\rm s}}\,\xi^{(m)}_p+\frac1{N_{\rm s}}\sum_{n\neq m}\xi^{(n)}_p\sum_{q\neq p}\xi^{(n)}_q\xi^{(m)}_q . \tag{1.5}$$
The first term has the sign of the stored spin. The second is the crosstalk with the other patterns. For uncorrelated patterns the inner sum is a sum of $N_{\rm s}-1$ random signs, so the crosstalk has a magnitude of order $\sqrt{N_{\rm pat}/N_{\rm s}}$ and is small when $N_{\rm pat}\ll N_{\rm s}$ [2]. The next cell verifies Eq. (1.5) for four spins and two patterns, reducing every $\xi^2$ to one, and then recovers a corrupted pattern numerically.
""")

code(r"""
xi = [sp.symbols(f"xi{n}_1:{Ns + 1}") for n in (1, 2)]
reduce_squares = lambda e: sp.expand(e).subs({v ** 2: 1 for pat in xi for v in pat})
J_hebb = lambda p, q: sp.Rational(1, Ns) * sum(pat[p] * pat[q] for pat in xi)
for p in range(Ns):
    field = sum(J_hebb(p, q) * xi[0][q] for q in range(Ns) if q != p)
    signal = sp.Rational(Ns - 1, Ns) * xi[0][p]
    crosstalk = sp.Rational(1, Ns) * xi[1][p] * sum(xi[1][q] * xi[0][q] for q in range(Ns) if q != p)
    verify(reduce_squares(field - signal - crosstalk), f"spin {p + 1}: field in pattern 1 = signal + crosstalk, Eq. (1.5)")
""")

code(r"""
rng = np.random.default_rng(1)
Ns_num, Npat = 200, 5
patterns = rng.choice([-1, 1], size=(Npat, Ns_num))
Jn = patterns.T @ patterns / Ns_num; np.fill_diagonal(Jn, 0)
energy = lambda v: -0.5 * v @ Jn @ v
state = patterns[0].copy(); flip = rng.choice(Ns_num, 50, replace=False); state[flip] *= -1      # 25% of the spins corrupted
energies, overlaps, largest_rise = [energy(state)], [state @ patterns[0] / Ns_num], 0.0
for sweep in range(4):
    for p in rng.permutation(Ns_num):
        before = energy(state); h = Jn[p] @ state
        if h != 0: state[p] = np.sign(h)
        largest_rise = max(largest_rise, energy(state) - before)
        energies.append(energy(state)); overlaps.append(state @ patterns[0] / Ns_num)
check(max(largest_rise, 0.0), "no single-spin update raised the energy", 1e-12)
print(f"overlap with the stored pattern: {overlaps[0]:.2f} before, {overlaps[-1]:.2f} after {len(energies) - 1} updates")
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
ax[0].plot(energies, color=PALETTE[0], lw=2); ax[0].set_xlabel("single-spin updates"); ax[0].set_ylabel(r"$E(\mathbf{s})$")
ax[1].plot(overlaps, color=PALETTE[1], lw=2); ax[1].set_xlabel("single-spin updates"); ax[1].set_ylabel("overlap with the pattern")
plt.tight_layout()
if SAVE_FIGS: plt.savefig("figures/hopfield_recall.pdf")
plt.show()
""")

# =============================================================================
md(r"""
## 2. Classification with a Boltzmann machine

*Paper: not derived there. Background for the energy-based classifiers mentioned in Sec. I.*

In classification the input is held fixed and the possible labels are compared. A model with hidden units assigns an energy $E(\mathbf x,\mathbf y,\mathbf h)$ to an input $\mathbf x$, a class vector $\mathbf y$ and a configuration $\mathbf h$ of the hidden units. Summing the Boltzmann weights over $\mathbf h$ gives the joint probability of the visible variables [4, 5],
$$p(\mathbf x,\mathbf y)=\frac1{\mathcal Z}\sum_{\mathbf h}e^{-\beta E(\mathbf x,\mathbf y,\mathbf h)}=\frac{e^{-\beta F(\mathbf x,\mathbf y)}}{\mathcal Z},\qquad F(\mathbf x,\mathbf y)=-\beta^{-1}\ln\sum_{\mathbf h}e^{-\beta E(\mathbf x,\mathbf y,\mathbf h)} . \tag{2.1}$$
For $K$ classes with class vectors $\mathbf y^{(1)},\dots,\mathbf y^{(K)}$ the conditional probability is the ratio $p(\mathbf x,\mathbf y^{(k)})/\sum_{k'}p(\mathbf x,\mathbf y^{(k')})$, in which the normalisation $\mathcal Z$ cancels,
$$p(k\,|\,\mathbf x)=\frac{e^{-\beta F(\mathbf x,\mathbf y^{(k)})}}{\sum_{k'=1}^Ke^{-\beta F(\mathbf x,\mathbf y^{(k')})}} . \tag{2.2}$$
The most probable class has the lowest free energy. The cell below verifies Eq. (2.2) for three classes and two binary hidden units, with an independent symbol for each of the twelve energies.
""")

code(r"""
beta = sp.Symbol("beta", positive=True)
K_, n_hidden = 3, 4                                           # three classes, two binary hidden units = four configurations
E_kh = sp.Matrix(K_, n_hidden, lambda k, h: sp.Symbol(f"E_{k + 1}{h + 1}", real=True))
Zsym = sp.Symbol("Z", positive=True)
weight = [sum(sp.exp(-beta * E_kh[k, h]) for h in range(n_hidden)) for k in range(K_)]
F = [-sp.log(w) / beta for w in weight]
p_joint = [w / Zsym for w in weight]
for k in range(K_):
    verify(p_joint[k] / sum(p_joint) - sp.exp(-beta * F[k]) / sum(sp.exp(-beta * Fk) for Fk in F),
           f"class {k + 1}: p(x, y^(k)) / sum_k' p(x, y^(k')) = softmax of -beta F, Eq. (2.2)")
""")

md(r"""
In a restricted Boltzmann machine for classification the hidden units are binary, $h_j\in\{0,1\}$, and couple to the visible variables but not to each other [6], so that the energy is linear in every $h_j$,
$$E(\mathbf x,\mathbf y,\mathbf h)=-c(\mathbf x,\mathbf y)-\sum_{j=1}^Mh_j\,a_j(\mathbf x,\mathbf y). \tag{2.3}$$
The sum over the $2^M$ hidden configurations then factorises into $M$ sums of two terms,
$$\sum_{\mathbf h}e^{-\beta E}=e^{\beta c}\prod_{j=1}^M\big(1+e^{\beta a_j}\big),\qquad F=-c-\beta^{-1}\sum_{j=1}^M\ln\big(1+e^{\beta a_j}\big), \tag{2.4}$$
and Eq. (2.2) is evaluated from $K$ free energies without sampling.
""")

code(r"""
M_ = 3
a = sp.symbols(f"a1:{M_ + 1}", real=True); c = sp.Symbol("c", real=True)
brute = sum(sp.exp(beta * (c + sum(hj * aj for hj, aj in zip(h, a)))) for h in itertools.product([0, 1], repeat=M_))
verify(sp.expand(brute - sp.exp(beta * c) * sp.prod([1 + sp.exp(beta * aj) for aj in a])),
       "sum over the 8 hidden configurations = exp(beta c) prod_j (1 + exp(beta a_j)), Eq. (2.4)")
""")

md(r"""
Discriminative training minimises the cross-entropy $-\ln p(k\,|\,\mathbf x)$ of every training example with true class $k$ [6]. Let the energy depend on a parameter $\theta$. From Eq. (2.2), $-\ln p(k\,|\,\mathbf x)=\beta F_k+\ln\sum_{k'}e^{-\beta F_{k'}}$ with $F_k\equiv F(\mathbf x,\mathbf y^{(k)})$, and the derivative of the logarithm is $-\beta\sum_{k'}p(k'\,|\,\mathbf x)\,\partial_\theta F_{k'}$, so that
$$-\partial_\theta\ln p(k\,|\,\mathbf x)=\beta\Big[\partial_\theta F_k-\sum_{k'=1}^Kp(k'\,|\,\mathbf x)\,\partial_\theta F_{k'}\Big]. \tag{2.5}$$
The first term is the positive phase and the sum is the negative phase, here an exact average over the $K$ classes at fixed input. This structure reappears in Sec. 7 with the free energy replaced by a ground-state energy.
""")

code(r"""
theta = sp.Symbol("theta", real=True)
# near any value of theta each free energy is F_k + theta F_k' with independent F_k and F_k', which is all that a first derivative sees
Ff = [sp.Symbol(f"F_{k + 1}", real=True) + theta * sp.Symbol(f"dF_{k + 1}", real=True) for k in range(K_)]
p_cond = [sp.exp(-beta * Fk) / sum(sp.exp(-beta * Fj) for Fj in Ff) for Fk in Ff]
for k in range(K_):
    lhs = -sp.diff(sp.log(p_cond[k]), theta)
    rhs = beta * (sp.diff(Ff[k], theta) - sum(p_cond[j] * sp.diff(Ff[j], theta) for j in range(K_)))
    verify(lhs - rhs, f"true class {k + 1}: gradient of the cross-entropy = positive phase - negative phase, Eq. (2.5)")
""")

# =============================================================================
md(r"""
## 3. Quantum Boltzmann machines

*Paper: not derived there. Background for the comparison with quantum Boltzmann machines in Sec. I.*

In a quantum Boltzmann machine the output and hidden units are qubits, and their Hamiltonian can contain noncommuting terms [7, 8]. A classical input $\mathbf x$ can set the longitudinal fields of a transverse-field Ising model,
$$\hat H_{\mathbf x}=-\sum_{a<b}J_{ab}\,\hat\sigma^z_a\hat\sigma^z_b-\sum_a\big[h_a(\mathbf x)\,\hat\sigma^z_a+\Gamma_a\hat\sigma^x_a\big]. \tag{3.1}$$
The projector $\hat P_k$ selects the output configurations assigned to class $k$ and acts as the identity on the hidden qubits. The probability of measuring class $k$ in the thermal state is
$$p(k\,|\,\mathbf x)=\frac{\mathrm{Tr}\big[\hat P_ke^{-\beta\hat H_{\mathbf x}}\big]}{\mathrm{Tr}\,e^{-\beta\hat H_{\mathbf x}}} . \tag{3.2}$$
If $\Gamma_a=0$ the Hamiltonian is diagonal in the $z$ basis and commutes with every $\hat P_k$. The numerator is then the partition function restricted to the configurations of class $k$, and Eq. (3.2) reduces to Eq. (2.2) with $F_k=-\beta^{-1}\ln\mathrm{Tr}[\hat P_ke^{-\beta\hat H_{\mathbf x}}]$. The cell below verifies this for one output and two hidden qubits with symbolic couplings and fields.
""")

code(r"""
sx = sp.Matrix([[0, 1], [1, 0]]); sz = sp.Matrix([[1, 0], [0, -1]]); I2 = sp.eye(2)
def site(op, a, n):
    out = sp.eye(1)
    for b in range(n):
        out = sp.kronecker_product(out, op if b == a else I2)
    return out
n_q = 3                                                            # qubit 0 is the output, qubits 1 and 2 are hidden
Jq = {(a, b): sp.Symbol(f"J_{a}{b}", real=True) for a in range(n_q) for b in range(a + 1, n_q)}
hq = sp.symbols(f"h0:{n_q}", real=True)
H_classical = -sum((Jq[a, b] * site(sz, a, n_q) * site(sz, b, n_q) for a, b in Jq), sp.zeros(2 ** n_q, 2 ** n_q)) - sum((hq[a] * site(sz, a, n_q) for a in range(n_q)), sp.zeros(2 ** n_q, 2 ** n_q))
assert H_classical.is_diagonal()
boltzmann = sp.diag(*[sp.exp(-beta * H_classical[i, i]) for i in range(2 ** n_q)])
for k, sign in ((1, +1), (2, -1)):
    P_k = (sp.eye(2 ** n_q) + sign * site(sz, 0, n_q)) / 2
    restricted = sum(sp.exp(-beta * H_classical[i, i]) for i in range(2 ** n_q) if P_k[i, i] == 1)
    verify((P_k * boltzmann).trace() - restricted, f"commuting case, class {k}: Tr[P_k exp(-beta H)] = partition function of the class subspace")
""")

md(r"""
A transverse field on the output qubit does not commute with $\hat P_k$ and mixes the two class subspaces. One can still define a clamped Hamiltonian $\hat P_k\hat H_{\mathbf x}\hat P_k$ restricted to the subspace of class $k$, with the output fixed before the exponential is taken, but its partition function no longer equals the numerator of Eq. (3.2). It is a lower bound: for a projector $\hat P$ and a Hermitian $\hat H$, the convexity of the exponential gives $\langle u|e^{-\beta\hat H}|u\rangle\ge e^{-\beta\langle u|\hat H|u\rangle}$ for every unit vector, and summing over the eigenvectors of the clamped Hamiltonian gives
$$\mathrm{Tr}\big[\hat P_ke^{-\beta\hat H_{\mathbf x}}\big]\;\ge\;\mathrm{Tr}_{k}\,e^{-\beta\hat P_k\hat H_{\mathbf x}\hat P_k}, \tag{3.3}$$
where $\mathrm{Tr}_k$ is the trace over the subspace of class $k$. This is the bound used for training in Ref. [7]. The cell below evaluates both sides numerically for random couplings.
""")

code(r"""
rng = np.random.default_rng(2)
X2, Z2 = np.array([[0., 1.], [1., 0.]]), np.diag([1., -1.])
def site_n(op, a, n):
    out = np.eye(1)
    for b in range(n):
        out = np.kron(out, op if b == a else np.eye(2))
    return out
smallest_excess, n_q, beta_n = np.inf, 4, 1.0
for trial in range(200):
    H = -sum(rng.normal() * site_n(Z2, a, n_q) @ site_n(Z2, b, n_q) for a in range(n_q) for b in range(a))
    H = H - sum(rng.normal() * site_n(Z2, a, n_q) + rng.normal() * site_n(X2, a, n_q) for a in range(n_q))
    keep = np.diag(site_n(Z2, 0, n_q)) > 0                           # class 1: output qubit up
    exact = np.trace(expm(-beta_n * H)[np.ix_(keep, keep)])
    clamped = np.trace(expm(-beta_n * H[np.ix_(keep, keep)]))
    smallest_excess = min(smallest_excess, exact - clamped)
    if trial == 0:
        print(f"first draw: Tr[P exp(-beta H)] = {exact:.6f}, clamped partition function = {clamped:.6f}")
assert smallest_excess > -1e-10
print(f"200 random transverse-field Ising models of {n_q} qubits: smallest value of exact - clamped = {smallest_excess:.2e} >= 0, Eq. (3.3)")
""")

md(r"""
In these models a label identifies a subspace of the output qubits. In the classifier of the following sections each candidate label specifies a Hamiltonian on the full Hilbert space of a single qudit (Secs. 4–13) or of a register of qudits (Secs. 14–16).
""")

# =============================================================================
md(r"""
## 4. Hermitian operators on a qudit and the displacement Hamiltonian

*Paper: Secs. II A and II B, Eqs. (1b), (3)–(5).*

The qudit has the Hilbert space $\mathcal H=\mathbb C^d$ with orthonormal basis $|\ell\rangle$, $\ell=0,\dots,d-1$. Hermitian operators on it are expanded in the identity $\hat\Lambda_0=\mathbb 1$ and the $d^2-1$ generalised Gell-Mann matrices [9, 10]. For every pair of levels $i<j$ there is a symmetric and an antisymmetric matrix,
$$\hat\Lambda^{\rm s}_{ij}=|i\rangle\langle j|+|j\rangle\langle i|,\qquad\hat\Lambda^{\rm a}_{ij}=-i|i\rangle\langle j|+i|j\rangle\langle i|, \tag{4.1}$$
and there are $d-1$ diagonal matrices,
$$\hat\Lambda^{\rm d}_l=\sqrt{\frac2{l(l+1)}}\Big(\sum_{m=0}^{l-1}|m\rangle\langle m|-l\,|l\rangle\langle l|\Big),\qquad l=1,\dots,d-1 . \tag{4.2}$$
They are Hermitian and traceless, and they are normalised as
$$\mathrm{Tr}\,\hat\Lambda_\mu\hat\Lambda_\nu=2\,\delta_{\mu\nu},\qquad\mu,\nu=1,\dots,d^2-1 . \tag{4.3}$$
At $d=2$ they are the Pauli matrices. The count $2\binom d2+(d-1)=d^2-1$, together with the identity, equals the number $d^2$ of real parameters of a Hermitian $d\times d$ matrix.
""")

code(r"""
for d in (2, 3, 4):
    L = gell_mann_sym(d)
    assert len(L) == d * d and all(M == M.H for M in L) and all(M.trace() == 0 for M in L[1:])
    gram = sp.Matrix(d * d - 1, d * d - 1, lambda m, n: sp.simplify((L[m + 1] * L[n + 1]).trace()))
    verify(gram - 2 * sp.eye(d * d - 1), f"d = {d}: {d * d - 1} Hermitian traceless matrices with Tr L_mu L_nu = 2 delta, Eq. (4.3)")
    assert np.abs(np.array(L, dtype=complex) - qe.gell_mann(d)).max() < 1e-15
print("the Gell-Mann matrices at d = 2:"); display(*gell_mann_sym(2)[1:])
""")

md(r"""
Since the $d^2$ matrices are orthogonal under the trace product, every Hermitian matrix $\hat A$ has the expansion $\hat A=c_0\mathbb 1+\sum_{\mu\ge1}c_\mu\hat\Lambda_\mu$. Taking the trace gives $c_0=\mathrm{Tr}\hat A/d$, and taking the trace with $\hat\Lambda_\nu$ gives $c_\nu=\frac12\mathrm{Tr}(\hat A\hat\Lambda_\nu)$ by Eq. (4.3), so that
$$\hat A=\frac{\mathrm{Tr}\hat A}{d}\,\mathbb 1+\frac12\sum_{\mu=1}^{d^2-1}\mathrm{Tr}\big(\hat A\hat\Lambda_\mu\big)\,\hat\Lambda_\mu . \tag{4.4}$$
The same statement, written as a sum over all $d^2$ matrices including $\hat\Lambda_0=\mathbb 1$, reads
$$\sum_{\mu=0}^{d^2-1}\mathrm{Tr}\big(\hat A\hat\Lambda_\mu\big)\,\hat\Lambda_\mu=2\hat A+\Big(1-\frac2d\Big)\mathrm{Tr}(\hat A)\,\mathbb 1 , \tag{4.5}$$
because the term $\mu=0$ contributes $\mathrm{Tr}(\hat A)\mathbb 1$ and Eq. (4.4) gives $\sum_{\mu\ge1}\mathrm{Tr}(\hat A\hat\Lambda_\mu)\hat\Lambda_\mu=2\hat A-\frac2d\mathrm{Tr}(\hat A)\mathbb 1$. Equation (4.4) is used for the reconstruction of a state in Sec. 8 and Eq. (4.5) for the effect of an update in Sec. 11.
""")

code(r"""
for d in (2, 3):
    L = gell_mann_sym(d); A = hermitian_sym("A", d)
    expansion = A.trace() / d * sp.eye(d) + sum(((A * M).trace() * M for M in L[1:]), sp.zeros(d, d)) / 2
    verify(sp.expand(expansion - A), f"d = {d}: generic Hermitian A = Tr(A)/d + (1/2) sum Tr(A L_mu) L_mu, Eq. (4.4)")
    verify(sp.expand(sum(((A * M).trace() * M for M in L), sp.zeros(d, d)) - 2 * A - (1 - sp.Rational(2, d)) * A.trace() * sp.eye(d)),
           f"d = {d}: sum over all d^2 matrices = 2A + (1 - 2/d) Tr(A), Eq. (4.5)")
""")

md(r"""
In an operator embedding each feature has its own Hermitian matrix [11]. For an image $\mathbf x$ with $L$ rows and $L$ columns, pixel $(i,j)$ is represented by a $d\times d$ matrix $\hat X_{ij}$, and the intensities $x_{ij}$ specify the displacement Hamiltonian [11, 12]
$$\hat H_{\mathcal X}(\mathbf x)=\frac12\sum_{i,j=1}^L\big(\hat X_{ij}-x_{ij}\mathbb 1\big)^2 . \tag{4.6}$$
Its expectation value has a direct meaning. For one Hermitian operator $\hat Z$, a real number $z$ and a normalised state with $\bar z=\langle\hat Z\rangle$, expanding the square and adding and subtracting $\bar z^2$ gives
$$\big\langle(\hat Z-z\mathbb 1)^2\big\rangle=(\bar z-z)^2+\langle\hat Z^2\rangle-\bar z^2 . \tag{4.7}$$
The first term is the squared distance of the expectation value from the datum and the other two are the variance of $\hat Z$ in the state. Summing over the pixels,
$$\langle\psi|\hat H_{\mathcal X}(\mathbf x)|\psi\rangle=\tfrac12\big|\bar{\mathbf x}(\psi)-\mathbf x\big|^2+\tfrac12\sigma_X^2(\psi),\qquad\sigma_X^2(\psi)=\sum_{i,j}\big(\langle\hat X_{ij}^2\rangle-\bar x_{ij}^2\big), \tag{4.8}$$
where $\bar x_{ij}(\psi)=\langle\psi|\hat X_{ij}|\psi\rangle$ is the image that the state assigns. The ground state minimises the sum of the reconstruction error and the fluctuations. The cell below verifies Eq. (4.7) for a generic qubit operator and state, and Eq. (4.8) numerically at $d=5$.
""")

code(r"""
th_, ph_, zz = sp.symbols("vartheta varphi z", real=True)
psi2 = sp.Matrix([sp.cos(th_ / 2), sp.exp(sp.I * ph_) * sp.sin(th_ / 2)])
Zg = hermitian_sym("Z", 2)
mean = lambda O: (psi2.H * O * psi2)[0]
verify(mean((Zg - zz * sp.eye(2)) ** 2) - (mean(Zg) - zz) ** 2 - mean(Zg ** 2) + mean(Zg) ** 2,
       "qubit: <(Z - z)^2> = (<Z> - z)^2 + <Z^2> - <Z>^2, Eq. (4.7)")

rng = np.random.default_rng(3); d, n_pix = 5, 12
X = qe.random_operators(rng, n_pix, d); x = rng.normal(size=n_pix)
psi = rng.normal(size=d) + 1j * rng.normal(size=d); psi /= np.linalg.norm(psi)
xbar = np.einsum("i,aij,j->a", psi.conj(), X, psi).real
var = np.einsum("i,aij,ajk,k->a", psi.conj(), X, X, psi).real - xbar ** 2
check(abs((psi.conj() @ qe.hamiltonian(X, x) @ psi).real - 0.5 * ((xbar - x) ** 2).sum() - 0.5 * var.sum()),
      "d = 5, 12 pixels, random state: <H_X> = distance/2 + variance/2, Eq. (4.8)", 1e-12)
""")

md(r"""
The classifier assigns one trainable Hermitian operator to each pixel position and one to each class, all acting on the same qudit,
$$\hat X_{ij}=\sum_{\mu=0}^{d^2-1}w_{ij,\mu}\,\hat\Lambda_\mu,\qquad\hat Y_{k'}=\sum_{\mu=0}^{d^2-1}v_{k',\mu}\,\hat\Lambda_\mu , \tag{4.9}$$
with real coefficient vectors $\mathbf w_{ij},\mathbf v_{k'}\in\mathbb R^{d^2}$. Every operator is Hermitian for any real coefficients, so training needs no constraint. Where a formula applies to pixels and classes alike we write $\mathbf z=(\mathbf x,\mathbf y)$ for the joint vector of $N=L^2+K$ entries, $\hat Z_a$ for the corresponding operator and $\theta_{a,\mu}$ for its coefficient.

A candidate class $k$ is represented by the fixed class vector
$$\mathbf y^{(k)}=\kappa\,(\mathbf e_k-\mathbf f),\qquad f_{k'}=\frac1{N_{\rm tr}}\sum_{n=1}^{N_{\rm tr}}\delta_{k_nk'}, \tag{4.10}$$
where $\mathbf e_k$ is the one-hot vector of the class, $\mathbf f$ holds the class frequencies of the training set and $\kappa>0$ sets the size of the class entries against the pixel intensities. The class vectors average to zero over the training set, as the centred images do: with $n_k=N_{\rm tr}f_k$ images in class $k$, $\sum_kn_k\mathbf y^{(k)}=\kappa N_{\rm tr}(\mathbf f-\mathbf f\sum_kf_k)=0$.
""")

code(r"""
kappa = sp.Symbol("kappa", positive=True)
counts = sp.symbols("n1:4", positive=True); N_tr = sum(counts)
f_sym = sp.Matrix([n / N_tr for n in counts])
y_class = [kappa * (sp.Matrix([1 if j == k else 0 for j in range(3)]) - f_sym) for k in range(3)]
verify(sum((counts[k] * y_class[k] for k in range(3)), sp.zeros(3, 1)), "class vectors average to zero over the training set, Eq. (4.10)")
verify(sp.Matrix([(y_class[k].T * y_class[k])[0] - kappa ** 2 * (1 - 2 * f_sym[k] + (f_sym.T * f_sym)[0]) for k in range(3)]),
       "|y^(k)|^2 = kappa^2 (1 - 2 f_k + |f|^2)")
""")

# =============================================================================
md(r"""
## 5. Hamiltonians and energies of an image and a label

*Paper: Secs. II A and II C, Eqs. (1), (2), (6)–(8), the class-field form, Eq. (18). The free energy is treated only here.*

Applying the displacement construction (4.6) to the class coordinates and adding the result to the image Hamiltonian gives the data Hamiltonian of an image and a class vector,
$$\hat H_{\mathcal D}(\mathbf x,\mathbf y)=\frac12\sum_{i,j=1}^L\big(\hat X_{ij}-x_{ij}\mathbb 1\big)^2+\frac12\sum_{k'=1}^K\big(\hat Y_{k'}-y_{k'}\mathbb 1\big)^2=\frac12\sum_{a=1}^N\big(\hat Z_a-z_a\mathbb 1\big)^2 . \tag{5.1}$$
The energy of the pair is the lowest eigenvalue,
$$E(\mathbf x,\mathbf y)=\min_{\|\psi\|=1}\langle\psi|\hat H_{\mathcal D}(\mathbf x,\mathbf y)|\psi\rangle . \tag{5.2}$$
Expanding the squares separates the dependence on the data,
$$\hat H_{\mathcal D}(\mathbf z)=\hat S-\sum_{a=1}^Nz_a\hat Z_a+\tfrac12|\mathbf z|^2\,\mathbb 1,\qquad\hat S=\frac12\sum_{a=1}^N\hat Z_a^2 . \tag{5.3}$$
The data enter as a field that couples linearly to the operators, plus a multiple of the identity. Two consequences follow. First, $E(\mathbf z)-\frac12|\mathbf z|^2$ is the lowest eigenvalue of a matrix that is linear in $\mathbf z$, and is therefore a concave function of $\mathbf z$. Second, the image enters only through the matrix $\sum_{ij}x_{ij}\hat X_{ij}$, whose traceless part is fixed by the $d^2-1$ linear combinations $\sum_{ij}x_{ij}w_{ij,\mu}$, $\mu\ge1$. Its identity part and the term $\frac12|\mathbf x|^2$ shift all levels of all candidates equally.
""")

code(r"""
n_op, d = 3, 2
Zs = [hermitian_sym(f"Z{a}", d) for a in range(n_op)]; zs = sp.symbols(f"z1:{n_op + 1}", real=True)
H_D = sum(((Zs[a] - zs[a] * sp.eye(d)) ** 2 for a in range(n_op)), sp.zeros(d, d)) / 2
S_ = sum((Za ** 2 for Za in Zs), sp.zeros(d, d)) / 2
verify(sp.expand(H_D - (S_ - sum((zs[a] * Zs[a] for a in range(n_op)), sp.zeros(d, d)) + sum(v ** 2 for v in zs) / 2 * sp.eye(d))),
       "H_D(z) = S - sum_a z_a Z_a + |z|^2/2, Eq. (5.3)")

rng = np.random.default_rng(4); d, n_pix, K = 4, 30, 3
Z = qe.random_operators(rng, n_pix + K, d); E_of = lambda z: qe.ground(qe.hamiltonian(Z, z))[0]
worst = 0.0
for _ in range(200):
    z1, z2 = rng.normal(size=(2, n_pix + K)); c = lambda z: E_of(z) - 0.5 * z @ z
    worst = max(worst, 0.5 * (c(z1) + c(z2)) - c(0.5 * (z1 + z2)))
check(max(worst, 0.0), "E(z) - |z|^2/2 is concave: midpoint inequality on 200 random pairs", 1e-12)
W = qe.coefficients(Z[:n_pix])[:, 1:]                                 # traceless coefficients of the pixel operators, (30, 15)
cv = 2.0 * (np.eye(K) - np.array([0.2, 0.3, 0.5])); x = rng.normal(size=n_pix)
outside = (np.eye(n_pix) - W @ np.linalg.pinv(W)) @ rng.normal(size=n_pix) * 10      # image component with x.W = 0
E1 = np.array([E_of(np.r_[x, cv[k]]) for k in range(K)]); E2 = np.array([E_of(np.r_[x + outside, cv[k]]) for k in range(K)])
check(np.abs((E1 - E1[0]) - (E2 - E2[0])).max(),
      f"energy differences between labels unchanged by an image component outside the span of the {d * d - 1} coefficient columns", 1e-10)
""")

md(r"""
For each image we obtain $K$ Hamiltonians by inserting the candidate class vectors,
$$\hat H_k(\mathbf x)=\hat H_{\mathcal D}\big(\mathbf x,\mathbf y^{(k)}\big),\qquad E_k(\mathbf x)=E\big(\mathbf x,\mathbf y^{(k)}\big)=\langle\psi_k|\hat H_k(\mathbf x)|\psi_k\rangle,\qquad k=1,\dots,K, \tag{5.4}$$
with ground states $|\psi_k\rangle$. The energy readout predicts the class of lowest energy,
$$k_{\rm en}(\mathbf x)=\arg\min_kE_k(\mathbf x). \tag{5.5}$$
With the class-free Hamiltonian $\hat H_\varnothing(\mathbf x)=\hat H_{\mathcal D}(\mathbf x,\mathbf 0)$, Eq. (5.3) gives
$$\hat H_k(\mathbf x)=\hat H_\varnothing(\mathbf x)-\sum_{k'=1}^Ky^{(k)}_{k'}\hat Y_{k'}+\tfrac12\big|\mathbf y^{(k)}\big|^2\mathbb 1=\hat H_\varnothing(\mathbf x)+\kappa\sum_{k'}f_{k'}\hat Y_{k'}-\kappa\,\hat Y_k+\tfrac12\big|\mathbf y^{(k)}\big|^2\mathbb 1 . \tag{5.6}$$
All candidates share the image Hamiltonian and all $K$ class operators. The label enters only through the field $-\kappa\hat Y_k$, which can change the ground state, and through a constant that by Eq. (4.10) depends on the class as $-\kappa^2f_k$. The ground states of different candidates need not be orthogonal, and the comparison of $K$ energies as such places no constraint on $K$ relative to $d$. Section 6 shows that more than $d$ classes can be predicted only if some pixel operator does not commute with some class operator.
""")

code(r"""
d, K = 2, 3
Ys = [hermitian_sym(f"Y{k}", d) for k in range(K)]; X1 = hermitian_sym("X", d); x1 = sp.Symbol("x", real=True)
fs = sp.symbols("f1:4", positive=True); kap = sp.Symbol("kappa", positive=True)
H_of = lambda y: ((X1 - x1 * sp.eye(d)) ** 2 + sum(((Ys[j] - y[j] * sp.eye(d)) ** 2 for j in range(K)), sp.zeros(d, d))) / 2
H_free = H_of([0] * K)
for k in range(K):
    y = [kap * ((1 if j == k else 0) - fs[j]) for j in range(K)]
    rhs = H_free + kap * sum((fs[j] * Ys[j] for j in range(K)), sp.zeros(d, d)) - kap * Ys[k] + sum(v ** 2 for v in y) / 2 * sp.eye(d)
    verify(sp.expand(H_of(y) - rhs), f"class {k + 1}: H_k = H_0 + kappa sum f Y - kappa Y_k + |y^(k)|^2/2, Eq. (5.6)")
""")

md(r"""
**The qudit as the hidden unit.** At fixed $(\mathbf x,\mathbf y)$ the qudit plays the role of the hidden units of Eq. (2.1). The sum over hidden configurations becomes a trace over the $d$ eigenstates of $\hat H_{\mathcal D}$, with eigenvalues $E_0<E_1\le\dots$, and the free energy is
$$F_{\mathcal D}(\mathbf x,\mathbf y;\beta)=-\beta^{-1}\ln\mathrm{Tr}\,e^{-\beta\hat H_{\mathcal D}(\mathbf x,\mathbf y)}=E_0-\beta^{-1}\ln\Big[1+\sum_{m\ge1}e^{-\beta(E_m-E_0)}\Big]\;\xrightarrow{\;\beta\to\infty\;}\;E_0 . \tag{5.7}$$
The correction is negative and exponentially small in $\beta$ times the gap. The classifier of the paper uses the zero-temperature limit, the ground-state energy (5.2).
""")

code(r"""
E0 = sp.Symbol("E_0", real=True); g1, g2 = sp.symbols("Delta_1 Delta_2", positive=True); b = sp.Symbol("beta", positive=True)
trace_exp = sp.exp(-b * E0) + sp.exp(-b * (E0 + g1)) + sp.exp(-b * (E0 + g2))                 # Tr exp(-beta H) for three levels
verify(trace_exp - sp.exp(-b * E0) * (1 + sp.exp(-b * g1) + sp.exp(-b * g2)), "three levels: Tr exp(-beta H) = exp(-beta E_0) [1 + sum exp(-beta gap)], Eq. (5.7)")
# the correction ln[1 + sum exp(-beta gap)] / beta lies between 0 and ln(3) / beta, and both bounds vanish
assert sp.limit(sp.log(3) / b, b, sp.oo) == 0 and sp.limit(sp.log(1 + 2 * sp.exp(-b * g1)) / b, b, sp.oo) == 0
print("[exact]    the correction vanishes for beta -> infinity, so F -> E_0")
""")

md(r"""
**Exact solution for a qubit.** At $d=2$ every operator is $\hat Z_a=\theta_{a,0}\mathbb 1+\boldsymbol\theta_a\cdot\hat{\boldsymbol\sigma}$ with a real three-vector $\boldsymbol\theta_a$, and $(\boldsymbol\theta\cdot\hat{\boldsymbol\sigma})^2=|\boldsymbol\theta|^2\mathbb 1$ gives
$$\hat H_{\mathcal D}(\mathbf z)=c(\mathbf z)\,\mathbb 1-\mathbf b(\mathbf z)\cdot\hat{\boldsymbol\sigma},\qquad c(\mathbf z)=\frac12\sum_a\big[(z_a-\theta_{a,0})^2+|\boldsymbol\theta_a|^2\big],\qquad\mathbf b(\mathbf z)=\sum_a(z_a-\theta_{a,0})\,\boldsymbol\theta_a . \tag{5.8}$$
The data produce an effective magnetic field $\mathbf b$ that is linear in $\mathbf z$. The ground state is the spin aligned with it, with Bloch vector $\mathbf n=\mathbf b/|\mathbf b|$, and the energy is
$$E(\mathbf z)=c(\mathbf z)-|\mathbf b(\mathbf z)| . \tag{5.9}$$
For the candidate labels, Eq. (5.6) gives the fields $\mathbf b_k=\mathbf b_\varnothing+\kappa\sum_{k'}f_{k'}\mathbf v_{k'}-\kappa\mathbf v_k$, where $\mathbf v_k$ is the three-vector of $\hat Y_k$ and $\mathbf b_\varnothing$ the field at $\mathbf y=\mathbf 0$. Ten labels give ten fields and ten energies on a single qubit.
""")

code(r"""
n_op = 3
t0 = sp.symbols(f"t1:{n_op + 1}_0", real=True)
tv = [sp.Matrix(sp.symbols(f"t{a + 1}_1:4", real=True)) for a in range(n_op)]
zq = sp.symbols(f"z1:{n_op + 1}", real=True)
sy = sp.Matrix([[0, -sp.I], [sp.I, 0]]); pauli = [sx, sy, sz]
Zq = [t0[a] * sp.eye(2) + sum((tv[a][i] * pauli[i] for i in range(3)), sp.zeros(2, 2)) for a in range(n_op)]
Hq = sum(((Zq[a] - zq[a] * sp.eye(2)) ** 2 for a in range(n_op)), sp.zeros(2, 2)) / 2
c_q = sum((zq[a] - t0[a]) ** 2 + (tv[a].T * tv[a])[0] for a in range(n_op)) / 2
b_q = sum(((zq[a] - t0[a]) * tv[a] for a in range(n_op)), sp.zeros(3, 1))
verify(sp.expand(Hq - c_q * sp.eye(2) + sum((b_q[i] * pauli[i] for i in range(3)), sp.zeros(2, 2))), "qubit: H_D = c - b.sigma, Eq. (5.8)")
E_q = c_q - sp.sqrt((b_q.T * b_q)[0])
verify(sp.expand((Hq - E_q * sp.eye(2)).det()), "qubit: c - |b| is an eigenvalue of H_D, Eq. (5.9)")
verify(sp.expand(Hq.trace() - 2 * c_q), "qubit: the two eigenvalues are c - |b| and c + |b|")
""")

# =============================================================================
md(r"""
## 6. Bound for commuting pixel and class operators

*Paper: Sec. II D and Appendix B 5, Eqs. (B12), (B13).*

The energy readout (5.5) compares $K$ energies of a system with $d$ levels, and $K$ may exceed $d$. We now ask how many of the $K$ classes can actually be predicted. Assume that every pixel operator commutes with every class operator,
$$[\hat X_{ij},\hat Y_{k'}]=0\qquad\text{for all }i,j\text{ and }k', \tag{6.1}$$
while the pixel operators need not commute with each other, and neither do the class operators. Assume also that ties between the class energies are resolved by a fixed order of the classes, for example by the lowest index among the classes of lowest energy. We show that the energy readout then predicts at most $d$ different classes, whatever the images are.

**Decomposition.** By Eq. (5.1) the Hamiltonian of candidate $k$ is the sum of a part that contains the image and a part that contains the label,
$$\hat H_k(\mathbf x)=\hat A(\mathbf x)+\hat B_k,\qquad\hat A(\mathbf x)=\frac12\sum_{i,j}\big(\hat X_{ij}-x_{ij}\mathbb 1\big)^2,\qquad\hat B_k=\frac12\sum_{k'}\big(\hat Y_{k'}-y^{(k)}_{k'}\mathbb 1\big)^2 . \tag{6.2}$$
The first is a polynomial in the pixel operators and the second a polynomial in the class operators, so Eq. (6.1) gives $[\hat A(\mathbf x),\hat B_k]=0$ for every image and every class.

**A common eigenvector in the ground space.** Two commuting Hermitian matrices have a common orthonormal eigenbasis. In this basis their sum is diagonal with the entries $a+b$, where $a$ and $b$ are the eigenvalues of the two matrices on the same basis vector, and the lowest of these entries is the ground-state energy. Hence among the ground states of $\hat A(\mathbf x)+\hat B_k$ there is a common eigenvector of both operators. Let $\mathcal S$ be the set of classes that are predicted for at least one image, and for every $k\in\mathcal S$ choose an image $\tilde{\mathbf x}_k$ with $k_{\rm en}(\tilde{\mathbf x}_k)=k$ and such a common eigenvector $|\phi_k\rangle$,
$$\hat A(\tilde{\mathbf x}_k)|\phi_k\rangle=a_k|\phi_k\rangle,\qquad\hat B_k|\phi_k\rangle=b_k|\phi_k\rangle,\qquad E_k(\tilde{\mathbf x}_k)=a_k+b_k . \tag{6.3}$$

**Orthogonality.** We show that $\langle\phi_k|\phi_l\rangle=0$ for two different classes $k,l\in\mathcal S$. Assume the contrary, and let $\hat P_k$ be the projector onto the eigenspace of $\hat A(\tilde{\mathbf x}_k)$ with the eigenvalue $a_k$. Since $\hat P_k|\phi_k\rangle=|\phi_k\rangle$, we have $\langle\phi_k|\hat P_k|\phi_l\rangle=\langle\phi_k|\phi_l\rangle\neq0$, so the vector $\hat P_k|\phi_l\rangle$ does not vanish. The projector $\hat P_k$ is a polynomial in $\hat A(\tilde{\mathbf x}_k)$ and therefore commutes with $\hat B_l$, which gives $\hat B_l\hat P_k|\phi_l\rangle=\hat P_k\hat B_l|\phi_l\rangle=b_l\hat P_k|\phi_l\rangle$. The vector $\hat P_k|\phi_l\rangle$ is thus an eigenvector of $\hat A(\tilde{\mathbf x}_k)$ with the eigenvalue $a_k$ and of $\hat B_l$ with the eigenvalue $b_l$, that is, an eigenvector of $\hat H_l(\tilde{\mathbf x}_k)$ with the eigenvalue $a_k+b_l$, which cannot lie below the ground-state energy $E_l(\tilde{\mathbf x}_k)$. Since class $k$ is predicted for $\tilde{\mathbf x}_k$,
$$a_k+b_k=E_k(\tilde{\mathbf x}_k)\le E_l(\tilde{\mathbf x}_k)\le a_k+b_l , \tag{6.4}$$
that is, $b_k\le b_l$. The same argument with $k$ and $l$ interchanged gives $b_l\le b_k$. Hence $b_k=b_l$, the inequalities in Eq. (6.4) are equalities, and $E_k(\tilde{\mathbf x}_k)=E_l(\tilde{\mathbf x}_k)$ as well as $E_k(\tilde{\mathbf x}_l)=E_l(\tilde{\mathbf x}_l)$. Both classes then have the lowest energy for both images, and a fixed order of the classes selects the same one of them for both. This contradicts the choice of the two images.

**The bound.** The vectors $|\phi_k\rangle$, $k\in\mathcal S$, are mutually orthogonal vectors of $\mathbb C^d$, so
$$|\mathcal S|\le d . \tag{6.5}$$
No image of a class outside $\mathcal S$ is classified correctly. For $K>d$ classes with the same number of test images the accuracy is therefore at most $d/K$, and in general it is bounded by the total fraction of the $d$ most frequent classes. The ground states were not assumed to be nondegenerate. On the Fashion-MNIST test set, which has the same number of images in each of the ten classes, commuting pixel and class operators give at most $20\%$ for a qubit and $60\%$ for $d=6$, whereas the trained operators of the paper reach $77.95\%$ and $86.29\%$ (Table I of the paper). An accuracy above $d/K$ thus requires at least one pixel operator and one class operator that do not commute.

The first cell below tests the bound for operators that are all diagonal in one basis, the simplest case of Eq. (6.1). The count is made first in exact rational arithmetic, where ties are resolved exactly, and then for random real operators.
""")

code(r"""
from fractions import Fraction
import random
random.seed(8); d, n_pix, K = 3, 5, 7
Xd = [[Fraction(random.randint(-3, 3)) for _ in range(d)] for _ in range(n_pix)]         # diagonals of the pixel operators, small integers
Yd = [[Fraction(random.randint(-2, 2)) for _ in range(d)] for _ in range(K)]             # diagonals of the class operators
y_cls = [[2 * ((1 if j == k else 0) - Fraction(1, K)) for j in range(K)] for k in range(K)]
B_exact = [[sum((Yd[j][s] - y_cls[k][j]) ** 2 for j in range(K)) / 2 for s in range(d)] for k in range(K)]
predicted, ties = set(), 0
for _ in range(4000):
    xs = [Fraction(random.randint(-3, 3)) for _ in range(n_pix)]
    A_exact = [sum((Xd[i][s] - xs[i]) ** 2 for i in range(n_pix)) / 2 for s in range(d)]
    energies_exact = [min(A_exact[s] + B_exact[k][s] for s in range(d)) for k in range(K)]   # a diagonal Hamiltonian
    ties += energies_exact.count(min(energies_exact)) > 1
    predicted.add(energies_exact.index(min(energies_exact)))                                 # lowest index among the lowest energies
assert len(predicted) <= d
print(f"[exact]    diagonal operators, d = {d}, K = {K}, 4000 images in rational arithmetic ({ties} with tied energies): "
      f"classes predicted {sorted(predicted)}, {len(predicted)} <= d")

def predicted_classes(Zc, n_pixels, cvec, xs):
    # energy readout for images xs with the lowest index among tied classes (numpy argmin)
    return np.linalg.eigvalsh(qe.hamiltonian(Zc, qe.joint(xs, cvec)))[..., 0].argmin(1)

rng = np.random.default_rng(6); n_pix, K = 6, 8
cv_bal = 2.0 * (np.eye(K) - 1 / K); x_many = rng.normal(size=(20000, n_pix))
for d in (2, 3, 4, 5):
    Zdiag = np.array([np.diag(rng.normal(size=d)) for _ in range(n_pix + K)]).astype(complex)
    n_pred = len(np.unique(predicted_classes(Zdiag, n_pix, cv_bal, x_many)))
    check(float(n_pred > d), f"diagonal operators, d = {d}, K = {K}, 20000 images: {n_pred} classes predicted, at most d, Eq. (6.5)", 0.5)
for d_, K_b, table in ((2, 10, 77.95), (6, 10, 86.29)):
    assert sp.Rational(d_, K_b) * 100 < sp.Rational(str(table))
    print(f"[exact]    d = {d_}, K = {K_b} balanced classes: bound d/K = {100 * d_ // K_b}% < {table}% of Table I of the paper")
""")

md(r"""
**Operators that commute only across the two sets.** Equation (6.1) does not require a common eigenbasis of all operators. If the pixel operators act on one factor of a tensor product and the class operators on the other, $\hat X_{ij}=\hat M_{ij}\otimes\mathbb 1$ and $\hat Y_{k'}=\mathbb 1\otimes\hat N_{k'}$, the two sets commute with each other although neither commutes within itself. This example is of little use, however: the energy is $E_k(\mathbf x)=\alpha(\mathbf x)+\beta_k$ with the lowest eigenvalues $\alpha$ of the pixel part and $\beta_k$ of the class part, and the same class, that of the smallest $\beta_k$, is predicted for every image.

Several classes are predicted when the Hilbert space is a direct sum of blocks $b=1,\dots,n_{\rm b}$, each of them a tensor product $\mathbb C^{m_b}\otimes\mathbb C^{n_b}$ with $\sum_bm_bn_b=d$, and
$$\hat X_{ij}=\bigoplus_{b}\hat M_{ij,b}\otimes\mathbb 1_{n_b},\qquad\hat Y_{k'}=\bigoplus_{b}\mathbb 1_{m_b}\otimes\hat N_{k',b}, \tag{6.6}$$
with independent Hermitian matrices $\hat M_{ij,b}$ of size $m_b$ and $\hat N_{k',b}$ of size $n_b$ in every block. Equation (6.1) holds block by block. The pixel operators do not commute with each other as soon as one block has $m_b\ge2$, and the class operators as soon as one block has $n_b\ge2$. In block $b$ the Hamiltonian (6.2) is $\hat A_b(\mathbf x)\otimes\mathbb 1+\mathbb 1\otimes\hat B_{k,b}$, whose lowest eigenvalue is the sum of the lowest eigenvalues $\alpha_b(\mathbf x)$ and $\beta_{k,b}$ of the two terms, so that
$$E_k(\mathbf x)=\min_b\big[\alpha_b(\mathbf x)+\beta_{k,b}\big],\qquad\min_kE_k(\mathbf x)=\min_b\Big[\alpha_b(\mathbf x)+\min_k\beta_{k,b}\Big]. \tag{6.7}$$
The image selects a block and the block selects its class of smallest $\beta_{k,b}$. In this family the number of predicted classes is at most the number of blocks $n_{\rm b}\le d$, in agreement with Eq. (6.5), and it equals $d$ only if every block has dimension one, the diagonal case. Equation (6.7) is a consequence of the construction and is not written in the paper.

The cell below builds such operators at $d=10$ from five blocks of the shapes $2\otimes2$, $2\otimes1$, $1\otimes2$, $1\otimes1$ and $1\otimes1$, and hides the block structure by a random unitary transformation, which does not affect any commutator. It then checks the key step of the proof: for every predicted class the ground state at a witness image is a common eigenvector of $\hat A(\tilde{\mathbf x}_k)$ and $\hat B_k$, Eq. (6.3), and these vectors are mutually orthogonal. The inequality used in the proof, $E_l(\tilde{\mathbf x}_k)\le a_k+b_l$ whenever $\hat P_k|\phi_l\rangle\neq0$, is tested for every class $l$, predicted or not, with $|\phi_l\rangle$ the ground state of $\hat H_l$ at random images.
""")

code(r"""
from scipy.linalg import block_diag
rng = np.random.default_rng(29); shapes = [(2, 2), (2, 1), (1, 2), (1, 1), (1, 1)]
d = sum(m * n for m, n in shapes); n_pix, K = 6, 8
def random_hermitian(n):
    M = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); return (M + M.conj().T) / 2
M_blocks = [[random_hermitian(m) for m, n in shapes] for _ in range(n_pix)]
N_blocks = [[random_hermitian(n) for m, n in shapes] for _ in range(K)]
U = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))[0]
Xb = np.array([U @ block_diag(*[np.kron(Mb, np.eye(n)) for Mb, (m, n) in zip(row, shapes)]) @ U.conj().T for row in M_blocks])
Yb = np.array([U @ block_diag(*[np.kron(np.eye(m), Nb) for Nb, (m, n) in zip(row, shapes)]) @ U.conj().T for row in N_blocks])
commutator = lambda P, Q: np.abs(P @ Q - Q @ P).max()
check(max(commutator(P, Q) for P in Xb for Q in Yb), f"d = {d}: every pixel operator commutes with every class operator, Eq. (6.1)", 1e-12)
print(f"           largest commutator among the pixel operators {max(commutator(P, Q) for P in Xb for Q in Xb):.2f}, "
      f"among the class operators {max(commutator(P, Q) for P in Yb for Q in Yb):.2f}")
assert min(max(commutator(P, Q) for P in S_ for Q in S_) for S_ in (Xb, Yb)) > 0.1

Zb = np.concatenate([Xb, Yb]); cv_bal = 2.0 * (np.eye(K) - 1 / K); x_many = rng.normal(size=(20000, n_pix))
E_block = np.linalg.eigvalsh(qe.hamiltonian(Zb, qe.joint(x_many, cv_bal)))[..., 0]
pred = E_block.argmin(1); classes, counts = np.unique(pred, return_counts=True)
alpha = np.stack([np.linalg.eigvalsh(qe.hamiltonian(np.array([row[b] for row in M_blocks]), x_many))[:, 0] for b in range(len(shapes))], axis=1)
beta = np.array([[np.linalg.eigvalsh(qe.hamiltonian(np.array([row[b] for row in N_blocks]), cv_bal[k]))[0] for b in range(len(shapes))] for k in range(K)])
check(np.abs(E_block - (alpha[:, None, :] + beta[None]).min(2)).max(), "class energies = min over blocks of alpha_b(x) + beta_(k,b), Eq. (6.7)", 1e-10)
print(f"           20000 images: classes predicted {classes.tolist()} with counts {counts.tolist()}")
check(float(len(classes) > len(shapes)), f"{len(classes)} classes predicted <= {len(shapes)} blocks <= d = {d}, although K = {K}, Eq. (6.5)", 0.5)
assert len(classes) >= 3

def witness(Zc, cvec, xk, k):
    # ground state of H_k at the image xk and its eigenvalues under A(xk) and B_k, Eq. (6.3)
    A = qe.hamiltonian(Zc[:n_pix], xk); B = qe.hamiltonian(Zc[n_pix:], cvec[k])
    w, v = np.linalg.eigh(A + B); assert w[1] - w[0] > 1e-8                 # nondegenerate, hence itself the common eigenvector
    phi = v[:, 0]; a = (phi.conj() @ A @ phi).real; b = (phi.conj() @ B @ phi).real
    return A, phi, a, b, max(np.linalg.norm(A @ phi - a * phi), np.linalg.norm(B @ phi - b * phi)), w[0]
wit = {k: witness(Zb, cv_bal, x_many[np.flatnonzero(pred == k)[0]], k) for k in classes}
check(max(t[4] for t in wit.values()), "ground state at each witness image: common eigenvector of A and B_k, Eq. (6.3)", 1e-9)
check(max(abs(t[2] + t[3] - t[5]) for t in wit.values()), "its energy is a_k + b_k", 1e-10)
gram = np.array([[abs(wit[k][1].conj() @ wit[l][1]) for l in classes] for k in classes])
check(np.abs(gram - np.eye(len(classes))).max(), f"the {len(classes)} common eigenvectors of the predicted classes are mutually orthogonal", 1e-9)
tested, worst = 0, -np.inf
for k in classes:
    A, phi_k, a_k = wit[k][0], wit[k][1], wit[k][2]
    w, v = np.linalg.eigh(A); keep = np.abs(w - a_k) < 1e-8; P_k = v[:, keep] @ v[:, keep].conj().T
    xk = x_many[np.flatnonzero(pred == k)[0]]
    for l in range(K):
        for x_other in x_many[:10]:
            _, phi_l, _, b_l, res, _ = witness(Zb, cv_bal, x_other, l)
            if np.linalg.norm(P_k @ phi_l) > 1e-6:
                tested += 1; worst = max(worst, E_block[np.flatnonzero(pred == k)[0], l] - a_k - b_l)
check(max(worst, 0.0), f"E_l(x_k) <= a_k + b_l in all {tested} cases with P_k phi_l != 0, Eq. (6.4)", 1e-9)
""")

md(r"""
For generic operators the bound does not hold. The last cell of this section draws random Hermitian operators, which commute neither within nor across the two sets, and counts the classes predicted for the same number of random images.
""")

code(r"""
rng = np.random.default_rng(13)
for d in (2, 3):
    Zg = qe.random_operators(rng, n_pix + K, d, 1.0)
    largest = max(commutator(P, Q) for P in Zg[:n_pix] for Q in Zg[n_pix:])
    classes_g, counts_g = np.unique(predicted_classes(Zg, n_pix, cv_bal, x_many), return_counts=True)
    frequent = int((counts_g >= 10).sum())                               # classes predicted for at least 10 of the 20000 images
    print(f"generic operators, d = {d}, K = {K}: largest commutator of a pixel with a class operator {largest:.2f}; "
          f"{len(classes_g)} classes predicted, {frequent} of them for at least 10 images, more than d")
    assert frequent > d
""")

# =============================================================================
md(r"""
## 7. Training and the analytical gradient of the loss

*Paper: Sec. II E and II E 1, Eqs. (9)–(15); Appendix B 1, Eqs. (B1)–(B3).*

Training turns the $K$ energies of an image into class probabilities, as in Eq. (2.2) with the free energy replaced by the ground-state energy,
$$p(k\,|\,\mathbf x)=\frac{e^{-\gamma E_k(\mathbf x)}}{\sum_{k'=1}^Ke^{-\gamma E_{k'}(\mathbf x)}} . \tag{7.1}$$
The positive number $\gamma$ sets how strongly an energy difference favours one class. It is a trained scale of the classical post-processing, independent of the temperature of the qudit, and it does not affect the prediction (5.5). The loss of a training image $n$ with true class $k_n$ is the cross-entropy
$$\mathcal L_n=-\ln p(k_n\,|\,\mathbf x^{(n)})=\gamma E_{k_n}+\ln\sum_{k=1}^Ke^{-\gamma E_k}, \tag{7.2}$$
and the loss of the training set is the average $\mathcal L_{\rm en}=N_{\rm tr}^{-1}\sum_n\mathcal L_n$. The trained parameters are the coefficients $\theta_{a,\mu}$ and $\ln\gamma$. Differentiating Eq. (7.2) as in Eq. (2.5), with $\gamma$ fixed for a coefficient and with the energies fixed for $\ln\gamma$, gives
$$\frac{\partial\mathcal L_n}{\partial\theta}=\gamma\Big[\partial_\theta E_{k_n}-\sum_{k=1}^Kp(k\,|\,\mathbf x^{(n)})\,\partial_\theta E_k\Big],\qquad\frac{\partial\mathcal L_n}{\partial\ln\gamma}=\gamma\Big[E_{k_n}-\sum_{k=1}^Kp(k\,|\,\mathbf x^{(n)})\,E_k\Big]. \tag{7.3}$$
""")

code(r"""
gam, lng = sp.Symbol("gamma", positive=True), sp.Symbol("g", real=True)
Ef = [sp.Symbol(f"E_{k + 1}", real=True) + theta * sp.Symbol(f"dE_{k + 1}", real=True) for k in range(3)]     # as in Sec. 2
prob = [sp.exp(-gam * Ek) / sum(sp.exp(-gam * Ej) for Ej in Ef) for Ek in Ef]
for kn in range(3):
    loss = gam * Ef[kn] + sp.log(sum(sp.exp(-gam * Ej) for Ej in Ef))
    verify(loss + sp.log(prob[kn]), f"true class {kn + 1}: -ln p = gamma E + ln sum exp(-gamma E), Eq. (7.2)")
    verify(sp.diff(loss, theta) - gam * (sp.diff(Ef[kn], theta) - sum(prob[k] * sp.diff(Ef[k], theta) for k in range(3))),
           f"true class {kn + 1}: derivative in a coefficient, Eq. (7.3)")
    Es = sp.symbols("e1:4", real=True)
    loss_g = sp.exp(lng) * Es[kn] + sp.log(sum(sp.exp(-sp.exp(lng) * e) for e in Es))
    p_g = [sp.exp(-sp.exp(lng) * e) / sum(sp.exp(-sp.exp(lng) * ej) for ej in Es) for e in Es]
    verify(sp.diff(loss_g, lng) - sp.exp(lng) * (Es[kn] - sum(p_g[k] * Es[k] for k in range(3))),
           f"true class {kn + 1}: derivative in ln gamma, Eq. (7.3)")
""")

md(r"""
**Hellmann–Feynman theorem.** Let $\hat H(\alpha)$ depend smoothly on a parameter and have a nondegenerate ground state $|\psi(\alpha)\rangle$ with energy $E(\alpha)$. Differentiating $E=\langle\psi|\hat H|\psi\rangle$ produces one term with $\partial_\alpha\hat H$ and two terms with derivatives of the state. In the latter, $\hat H|\psi\rangle=E|\psi\rangle$ and its adjoint give $E\,(\langle\partial_\alpha\psi|\psi\rangle+\langle\psi|\partial_\alpha\psi\rangle)=E\,\partial_\alpha\langle\psi|\psi\rangle=0$, since the norm is constant. Hence [14]
$$\partial_\alpha E=\langle\psi|\partial_\alpha\hat H|\psi\rangle . \tag{7.4}$$
The derivatives of the energies in Eq. (7.3) therefore require no derivative of a ground state.

For the pair $(\mathbf x^{(n)},\mathbf y^{(k)})$ with entries $z^{(k)}_a$, write $\hat Q^{(k)}_a=\hat Z_a-z^{(k)}_a\mathbb 1$, so that $\hat H_k=\frac12\sum_a(\hat Q^{(k)}_a)^2$. Only $\hat Z_a$ depends on the coefficient $\theta_{a,\mu}$, with $\partial\hat Z_a/\partial\theta_{a,\mu}=\hat\Lambda_\mu$, and the product rule keeps both orders of the matrices,
$$\frac{\partial\hat H_k}{\partial\theta_{a,\mu}}=\frac12\big\{\hat Q^{(k)}_a,\hat\Lambda_\mu\big\}. \tag{7.5}$$
With the projector $\hat\Pi_k=|\psi_k\rangle\langle\psi_k|$ and the cyclicity of the trace, $\langle\psi_k|\frac12\{\hat Q_a,\hat\Lambda_\mu\}|\psi_k\rangle=\frac12\mathrm{Tr}[(\hat Q_a\hat\Pi_k+\hat\Pi_k\hat Q_a)\hat\Lambda_\mu]$, so that
$$\frac{\partial E_k}{\partial\theta_{a,\mu}}=\mathrm{Tr}\big[\hat G^{(k)}_a\hat\Lambda_\mu\big],\qquad\hat G^{(k)}_a=\frac12\big\{\hat Z_a-z^{(k)}_a\mathbb 1,\ |\psi_k\rangle\langle\psi_k|\big\}. \tag{7.6}$$
Inserting Eq. (7.6) into Eq. (7.3) gives the gradient with respect to every coefficient,
$$\frac{\partial\mathcal L_n}{\partial\theta_{a,\mu}}=\gamma\,\mathrm{Tr}\Big\{\Big[\hat G^{(k_n)}_a-\sum_{k=1}^Kp(k\,|\,\mathbf x^{(n)})\,\hat G^{(k)}_a\Big]\hat\Lambda_\mu\Big\}. \tag{7.7}$$
The first term is the positive phase and the sum the negative phase of Sec. 2, here an exact sum over the $K$ classes. The cell below verifies Eq. (7.5) for generic operators at $d=2$ and $d=3$, and Eq. (7.6) on the exact qubit solution (5.9).
""")

code(r"""
for d in (2, 3):
    L = gell_mann_sym(d); th = sp.symbols(f"theta0:{d * d}", real=True); zeta = sp.Symbol("zeta", real=True)
    Za = sum((th[m] * L[m] for m in range(d * d)), sp.zeros(d, d)); other = hermitian_sym("B", d)
    Hk = ((Za - zeta * sp.eye(d)) ** 2 + other ** 2) / 2
    err = sp.zeros(d, d)
    for m in range(d * d):
        err += (sp.diff(Hk, th[m]) - anti(Za - zeta * sp.eye(d), L[m]) / 2).applyfunc(sp.expand).applyfunc(sp.Abs)
    verify(err, f"d = {d}: dH/dtheta_(a,mu) = (1/2){{Z_a - z_a, Lambda_mu}} for all {d * d} coefficients, Eq. (7.5)")

# Eq. (7.6) on the qubit: E = c - |b|, projector (1 + n.sigma)/2 with n = b/|b|
norm_b = sp.sqrt((b_q.T * b_q)[0]); n_q_vec = b_q / norm_b
Pi_q = (sp.eye(2) + sum((n_q_vec[i] * pauli[i] for i in range(3)), sp.zeros(2, 2))) / 2
verify((Hq * Pi_q - E_q * Pi_q), "qubit: (1 + n.sigma)/2 with n = b/|b| projects onto the ground state")
basis2 = [sp.eye(2)] + pauli
params_q = [[t0[a]] + list(tv[a]) for a in range(n_op)]
for a in range(n_op):
    G_a = anti(Zq[a] - zq[a] * sp.eye(2), Pi_q) / 2
    verify(sp.Matrix([sp.diff(E_q, params_q[a][m]) - (G_a * basis2[m]).trace() for m in range(4)]),
           f"qubit, operator {a + 1}: dE/dtheta_(a,mu) = Tr(G_a Lambda_mu) for mu = 0..3, Eq. (7.6)")
""")

md(r"""
**Gradient of a minibatch.** For a minibatch $\mathcal B$ of $B$ images, Adam [15] uses the average $g_\theta(\mathcal B)=B^{-1}\sum_{n\in\mathcal B}\partial_\theta\mathcal L_n$. Collect the factors of Eq. (7.3) in the weights
$$w_{nk}=\frac\gamma B\big[\delta_{k,k_n}-p(k\,|\,\mathbf x^{(n)})\big], \tag{7.8}$$
and denote by $\hat\Pi_{nk}$ the ground-state projector of image $n$ with candidate $k$ and by $z^{(n,k)}_a$ the entries of the joint vector. Since $\hat G^{(k)}_a$ is linear in the projector, the sum over images and classes can be carried out before the anticommutator is formed,
$$g_{a,\mu}=\mathrm{Tr}\big[\hat M_a\hat\Lambda_\mu\big],\qquad\hat M_a=\frac12\big\{\hat Z_a,\hat S\big\}-\hat D_a,\qquad\hat S=\sum_{n,k}w_{nk}\hat\Pi_{nk},\qquad\hat D_a=\sum_{n,k}w_{nk}\,z^{(n,k)}_a\,\hat\Pi_{nk}, \tag{7.9}$$
$$g_{\ln\gamma}=\sum_{n,k}w_{nk}\,E_k(\mathbf x^{(n)}),\qquad E_k(\mathbf x^{(n)})=\mathrm{Tr}\big[\hat\Pi_{nk}\hat H_k(\mathbf x^{(n)})\big]. \tag{7.10}$$
Every quantity on the right is a trace of a ground-state projector with a known matrix. The projectors are the only input from the quantum system. The routine `loss_and_gradient` of `qudit_ebm.py` implements Eqs. (7.8)–(7.10). The cell below compares it with central finite differences of the loss, computed from eigenvalues alone, for every coefficient of a random model.
""")

code(r"""
rng = np.random.default_rng(5); d, n_pix, K, Bn = 5, 9, 4, 6
Z = qe.random_operators(rng, n_pix + K, d); theta_n = qe.coefficients(Z)
cv, f = qe.class_vectors(rng.integers(0, K, 60), K, 2.0); x = rng.normal(size=(Bn, n_pix)) * 0.7; y = rng.integers(0, K, Bn); gamma_n = 1.7
E, psi = qe.ground(qe.hamiltonian(Z, qe.joint(x, cv)))
Pi = psi[..., :, None] * psi[..., None, :].conj()
loss, g_theta, g_lng = qe.loss_and_gradient(Z, cv, gamma_n, x, y, Pi)
check(abs(loss - qe.energy_loss(Z, cv, gamma_n, x, y)), "loss from Tr(Pi H) = loss from eigenvalues", 1e-12)
h = 1e-6; fd = np.zeros_like(theta_n)
for a_ in range(n_pix + K):
    for mu in range(d * d):
        tp, tm = theta_n.copy(), theta_n.copy(); tp[a_, mu] += h; tm[a_, mu] -= h
        fd[a_, mu] = (qe.energy_loss(qe.operators(tp), cv, gamma_n, x, y) - qe.energy_loss(qe.operators(tm), cv, gamma_n, x, y)) / (2 * h)
check(np.abs(fd - g_theta).max(), f"all {theta_n.size} coefficient derivatives: Eq. (7.9) against finite differences", 1e-7)
fd_g = (qe.energy_loss(Z, cv, gamma_n * np.exp(h), x, y) - qe.energy_loss(Z, cv, gamma_n * np.exp(-h), x, y)) / (2 * h)
check(abs(fd_g - g_lng), "derivative in ln gamma: Eq. (7.10) against finite differences", 1e-7)
""")

# =============================================================================
md(r"""
## 8. Reconstruction of the ground-state projector from Born probabilities

*Paper: Sec. II E 2, Eq. (16); Appendix A, Eqs. (A1)–(A3).*

For candidate $k$ we prepare copies of the ground state $|\psi_k\rangle$. Both the energy and its derivatives involve only the projector $\hat\Pi_k=|\psi_k\rangle\langle\psi_k|$, Eqs. (7.9) and (7.10), which we reconstruct from measurements in a fixed set of orthonormal bases. In a basis that contains $|u\rangle$, the outcome associated with $|u\rangle$ has the Born probability $|\langle u|\psi_k\rangle|^2=\mathrm{Tr}(\hat\Pi_k|u\rangle\langle u|)$.

**Generator means.** Let $r$ index the distinct eigenvalues $\lambda_{\mu r}$ of $\hat\Lambda_\mu$ and let $\hat P_{\mu r}$ project onto the corresponding eigenspace, so that $\hat\Lambda_\mu=\sum_r\lambda_{\mu r}\hat P_{\mu r}$. Measuring in an eigenbasis of $\hat\Lambda_\mu$ gives the outcome probabilities and, weighting them by the eigenvalues, the mean of the generator,
$$q_{k\mu r}=\mathrm{Tr}\big(\hat\Pi_k\hat P_{\mu r}\big),\qquad b_{k\mu}=\sum_r\lambda_{\mu r}q_{k\mu r}=\mathrm{Tr}\big(\hat\Pi_k\hat\Lambda_\mu\big). \tag{8.1}$$
Equation (4.4) with $\mathrm{Tr}\,\hat\Pi_k=1$ then gives the projector [9],
$$\hat\Pi_k=\frac{\mathbb 1}d+\frac12\sum_{\mu=1}^{d^2-1}b_{k\mu}\hat\Lambda_\mu . \tag{8.2}$$
The trace alone fixes the identity term, which requires no measurement. The cell below carries out Eq. (8.1) for every Gell-Mann matrix at $d=3$ and a generic Hermitian matrix $\hat\rho$ of unit trace, using the exact spectral projectors.
""")

code(r"""
d = 3; L = gell_mann_sym(d)
rho = hermitian_sym("rho", d); rho[d - 1, d - 1] = 1 - sum(rho[i, i] for i in range(d - 1))        # unit trace
b_mu = []
for m in range(1, d * d):
    mean, total = 0, sp.zeros(d, d)
    for lam, mult, vecs in L[m].eigenvects():
        ortho = sp.GramSchmidt(vecs, True)
        P = sum((v * v.H for v in ortho), sp.zeros(d, d)); total += P
        mean += lam * (rho * P).trace()                               # eigenvalue times Born probability of the outcome
    assert sp.simplify(total - sp.eye(d)) == sp.zeros(d, d)
    verify(sp.expand(mean - (rho * L[m]).trace()), f"generator {m}: sum_r lambda_r q_r = Tr(rho Lambda), Eq. (8.1)")
    b_mu.append(sp.expand(mean))
verify(sp.expand(sp.eye(d) / d + sum((b_mu[m - 1] * L[m] for m in range(1, d * d)), sp.zeros(d, d)) / 2 - rho),
       "rho = 1/d + (1/2) sum_mu b_mu Lambda_mu from the eight generator means, Eq. (8.2)")
""")

md(r"""
**Matrix entries from pairs of levels.** The same measurements give the matrix entries $\rho_{ij}=\langle i|\hat\Pi_k|j\rangle$ directly. The computational basis gives the diagonal, $p_i=\rho_{ii}$. For a pair $i<j$, a phase $\alpha\in\{1,i\}$ and a sign $s=\pm1$, consider the outcome
$$|u^\alpha_s\rangle=\frac{|i\rangle+s\alpha|j\rangle}{\sqrt2} . \tag{8.3}$$
Taking the adjoint conjugates $\alpha$, and expanding the Born probability gives
$$p^\alpha_s=\tfrac12\big(\rho_{ii}+\rho_{jj}\big)+s\,\mathrm{Re}\big(\alpha\rho_{ij}\big). \tag{8.4}$$
The difference of the two signs cancels the diagonal terms. With $p^{\rm R}_s=p^{1}_s$ and $p^{\rm I}_s=p^{i}_s$, $p^{\rm R}_+-p^{\rm R}_-=2\,\mathrm{Re}\,\rho_{ij}$ and $p^{\rm I}_+-p^{\rm I}_-=-2\,\mathrm{Im}\,\rho_{ij}$, so that
$$\rho_{ij}=\tfrac12\big(p^{\rm R}_+-p^{\rm R}_-\big)-\tfrac i2\big(p^{\rm I}_+-p^{\rm I}_-\big). \tag{8.5}$$
The two reconstructions agree, because the difference of the projectors onto the two outcomes is one of the generators (4.1),
$$|u^\alpha_+\rangle\langle u^\alpha_+|-|u^\alpha_-\rangle\langle u^\alpha_-|=\alpha^*|i\rangle\langle j|+\alpha|j\rangle\langle i|=\begin{cases}\hat\Lambda^{\rm s}_{ij},&\alpha=1,\\ \hat\Lambda^{\rm a}_{ij},&\alpha=i,\end{cases} \tag{8.6}$$
so the probability differences are the means of the symmetric and antisymmetric generators of the pair.
""")

code(r"""
ket = lambda i: sp.Matrix([1 if l == i else 0 for l in range(d)])
index = 1
for i in range(d):
    for j in range(i + 1, d):
        p = {}
        for name, alpha in (("R", 1), ("I", sp.I)):
            for s_ in (1, -1):
                u = (ket(i) + s_ * alpha * ket(j)) / sp.sqrt(2)
                p[name, s_] = sp.expand((u.H * rho * u)[0])
                verify(sp.expand(p[name, s_] - (rho[i, i] + rho[j, j]) / 2 - s_ * sp.re(sp.expand(alpha * rho[i, j]))),
                       f"pair ({i},{j}), alpha = {alpha}, s = {s_:+d}: Born probability, Eq. (8.4)")
            up, um = (ket(i) + alpha * ket(j)) / sp.sqrt(2), (ket(i) - alpha * ket(j)) / sp.sqrt(2)
            verify(up * up.H - um * um.H - L[index], f"pair ({i},{j}), alpha = {alpha}: difference of outcome projectors = Gell-Mann matrix {index}, Eq. (8.6)")
            index += 1
        verify(sp.expand((p["R", 1] - p["R", -1]) / 2 - sp.I * (p["I", 1] - p["I", -1]) / 2 - rho[i, j]), f"pair ({i},{j}): entry from two probability differences, Eq. (8.5)")
""")

md(r"""
**Grouping the pairs into bases.** The four outcomes (8.3) of one pair do not form a basis, but disjoint pairs can be measured together. When $d=2^n$, label each level by $n$ bits and denote bitwise addition modulo two by $\oplus$. For a nonzero mask $m$, pair every level $i$ with $i\oplus m$. The map $i\mapsto i\oplus m$ changes at least one bit and applying it twice restores $i$, so the $d$ levels fall into $d/2$ disjoint pairs. A prescribed pair $\{i,j\}$ occurs for exactly one mask, $m=i\oplus j$. At fixed phase the two signs give orthogonal vectors within a pair, and vectors of different pairs have disjoint support, so each mask and phase give one orthonormal basis. The $d-1$ masks with two phases each, together with the computational basis, give
$$M=1+2(d-1)=2d-1\ \text{bases},\qquad M=15\ \text{at}\ d=8 , \tag{8.7}$$
which cover all $\binom d2$ pairs. The same count holds for any even $d$, because the pairs of an even number of levels can always be arranged into $d-1$ rounds of disjoint pairs, as in a round-robin tournament (Appendix A of the paper), which gives $11$ bases at $d=6$. The bit masks are one explicit arrangement for powers of two. For other even $d$ the routine `pair_bases` keeps the last level fixed and rotates the others, as in the schedule of a tournament.
""")

code(r"""
for d in (2, 4, 6, 8, 16):
    bases, pairings = qe.pair_bases(d)
    all_pairs = sorted(pair for group in pairings for pair in group)
    assert all_pairs == sorted(itertools.combinations(range(d), 2)) and all(len(g) == d // 2 for g in pairings)
    ortho = max(np.abs(Bm.conj() @ Bm.T - np.eye(d)).max() for Bm in bases)
    rng = np.random.default_rng(d); psi = rng.normal(size=d) + 1j * rng.normal(size=d); psi /= np.linalg.norm(psi)
    err = np.abs(qe.reconstruct(qe.born(psi, bases), pairings) - np.outer(psi, psi.conj())).max()
    print(f"d = {d:2d}: {len(bases):2d} bases = 2d - 1, {len(all_pairs):3d} pairs each covered once, "
          f"orthonormality error {ortho:.1e}, reconstruction error of a random pure state {err:.1e}")
    assert len(bases) == 2 * d - 1 and ortho < 1e-14 and err < 1e-14
print("\nthe seven pairings at d = 8 (mask: pairs):")
for mask, group in enumerate(qe.pair_bases(8)[1], start=1):
    print(f"  {mask:03b}: {group}")
""")

md(r"""
**Finite numbers of shots.** Equations (8.2) and (8.5) are exact for Born probabilities. With $S$ shots per basis the probabilities are replaced by observed frequencies. The reconstruction is linear in the frequencies, so it gives an unbiased Hermitian estimate $\hat\rho_S$ of unit trace, which can have negative eigenvalues. Replacing it by the projector onto its leading eigenvector gives a physical pure state $|\phi\rangle$, but the variational principle then gives $\langle\phi|\hat H_k|\phi\rangle\ge E_k$ for every outcome of the experiment, so the energy estimate is biased upwards. A shift common to all candidates cancels in the class probabilities (7.1). A label-dependent part does not. The estimate converges to $\hat\Pi_k$ as $S\to\infty$ because $\hat\Pi_k$ has a simple largest eigenvalue.

The cell below draws multinomial counts for the ground state of a random eight-level Hamiltonian and compares the two estimators of the energy.
""")

code(r"""
rng = np.random.default_rng(7); d, n_op_, reps = 8, 40, 4000
Z = qe.random_operators(rng, n_op_, d, 0.5); z = rng.normal(size=n_op_) * 0.5
H = qe.hamiltonian(Z, z); w, v = np.linalg.eigh(H); psi = v[:, 0]
bases, pairings = qe.pair_bases(d); probabilities = qe.born(psi, bases)
shots = [1, 3, 10, 30, 100, 300, 1000]; rows = []
print("shots/basis   linear estimate: bias +- standard error     projected estimate: bias    fidelity    smallest eigenvalue of the linear estimate")
for S in shots:
    q = rng.multinomial(S, np.broadcast_to(probabilities, (reps,) + probabilities.shape)) / S
    lin = qe.reconstruct(q, pairings); proj = qe.reconstruct(q, pairings, project=True)
    e_lin = np.einsum("rij,ji->r", lin, H).real - w[0]; e_proj = np.einsum("rij,ji->r", proj, H).real - w[0]
    fid = np.einsum("i,rij,j->r", psi.conj(), proj, psi).real
    rows.append((S, e_lin.mean(), e_lin.std() / np.sqrt(reps), e_proj.mean(), fid.mean()))
    assert e_proj.min() > -1e-10                                                     # variational bound, every sample
    assert abs(e_lin.mean()) < 5 * e_lin.std() / np.sqrt(reps)                        # unbiased within the statistical error
    print(f"{S:8d}      {e_lin.mean():+.4f} +- {e_lin.std() / np.sqrt(reps):.4f}                 {e_proj.mean():+.4f}                {fid.mean():.4f}      {np.linalg.eigvalsh(lin)[:, 0].mean():+.3f}")
rows = np.array(rows)
fig, ax = plt.subplots(figsize=(6.0, 4.0))
ax.loglog(rows[:, 0], rows[:, 3], "o-", color=PALETTE[1], lw=2, label="projected onto the leading eigenvector")
ax.loglog(rows[:, 0], np.abs(rows[:, 1]) + rows[:, 2], "s--", color=PALETTE[0], lw=2, label="linear (|bias| + standard error)")
ax.set_xlabel("shots per basis"); ax.set_ylabel("bias of the energy estimate"); ax.legend(frameon=False)
plt.tight_layout()
if SAVE_FIGS: plt.savefig("figures/shot_bias.pdf")
plt.show()
""")

# =============================================================================
md(r"""
## 9. The measurement readout as the energy readout in a single state

*Paper: Sec. II F, Eqs. (17)–(24); Appendix B 4, Eqs. (B10), (B11).*

To compare the $K$ Hamiltonians of an image in a common state, set the class vector to its training mean, zero. The class-free Hamiltonian keeps the squares of the class operators,
$$\hat H_\varnothing(\mathbf x)=\hat H_{\mathcal D}(\mathbf x,\mathbf 0)=\hat H_{\mathcal X}(\mathbf x)+\frac12\sum_{k'=1}^K\hat Y_{k'}^2 , \tag{9.1}$$
with ground state $|\psi_\varnothing\rangle$, the class-free state, and energy $E_\varnothing(\mathbf x)$. Holding the qudit in this state and taking the expectation value of Eq. (5.6) gives the single-state energy of candidate $k$,
$$\tilde E_k(\mathbf x)=\langle\psi_\varnothing|\hat H_k(\mathbf x)|\psi_\varnothing\rangle=E_\varnothing(\mathbf x)-\sum_{k'=1}^Ky^{(k)}_{k'}\,\bar y_{k'}(\mathbf x)+\tfrac12\big|\mathbf y^{(k)}\big|^2,\qquad\bar y_k(\mathbf x)=\langle\psi_\varnothing|\hat Y_k|\psi_\varnothing\rangle . \tag{9.2}$$
Inserting the class vectors (4.10) separates the dependence on the class,
$$\tilde E_k=A(\mathbf x)-\kappa\,\bar y_k-\kappa^2f_k,\qquad A(\mathbf x)=E_\varnothing+\kappa\sum_{k'}f_{k'}\bar y_{k'}+\tfrac12\kappa^2\Big(1+\sum_{k'}f_{k'}^2\Big). \tag{9.3}$$
The measurement readout predicts the class of lowest single-state energy,
$$k_{\rm meas}(\mathbf x)=\arg\min_k\tilde E_k(\mathbf x)=\arg\max_k\big[\bar y_k(\mathbf x)+\kappa f_k\big]. \tag{9.4}$$
It needs only the expectation values of the class operators in one state per image. For equally frequent classes the largest expectation value selects the class, as in the measurement rule of Ref. [13]. Here the class operators also help determine the state in which they are measured, through their squares in Eq. (9.1).
""")

code(r"""
ybar = sp.symbols("ybar1:4", real=True); f1, f2 = sp.symbols("f1 f2", positive=True); fv = [f1, f2, 1 - f1 - f2]
E_free = sp.Symbol("E_free", real=True)
A_x = E_free + kap * sum(fv[j] * ybar[j] for j in range(3)) + kap ** 2 * (1 + sum(fj ** 2 for fj in fv)) / 2
for k in range(3):
    y = [kap * ((1 if j == k else 0) - fv[j]) for j in range(3)]
    Et_k = E_free - sum(y[j] * ybar[j] for j in range(3)) + sum(yj ** 2 for yj in y) / 2
    verify(sp.expand(Et_k - (A_x - kap * ybar[k] - kap ** 2 * fv[k])), f"class {k + 1}: single-state energy = A - kappa ybar_k - kappa^2 f_k, Eq. (9.3)")
""")

md(r"""
**Energy lowering.** The class-free state is a trial state for every candidate Hamiltonian, so by the variational principle
$$\Delta_k(\mathbf x)=\tilde E_k(\mathbf x)-E_k(\mathbf x)\ge0 . \tag{9.5}$$
Suppose the measurement readout selects $k_{\rm meas}$. The energy readout prefers a competing class $k$ if $E_k<E_{k_{\rm meas}}$. Writing each energy as $\tilde E-\Delta$ shows that the order reverses precisely when the difference of the lowerings exceeds the initial gap,
$$\Delta_k-\Delta_{k_{\rm meas}}>\tilde E_k-\tilde E_{k_{\rm meas}} . \tag{9.6}$$

**Weak field.** Equation (5.6) reads $\hat H_k=\hat H_\varnothing+\hat V_k+\frac12|\mathbf y^{(k)}|^2\mathbb 1$ with the field $\hat V_k=-\sum_{k'}y^{(k)}_{k'}\hat Y_{k'}$. For a nondegenerate class-free ground state, Rayleigh–Schrödinger perturbation theory in $\hat V_k$ gives, with the excited states $|\psi_{\varnothing,m}\rangle$ and energies $E_{\varnothing,m}$ of $\hat H_\varnothing$,
$$E_k=\underbrace{E_\varnothing+\langle\psi_\varnothing|\hat V_k|\psi_\varnothing\rangle+\tfrac12\big|\mathbf y^{(k)}\big|^2}_{\tilde E_k}-\sum_{m=1}^{d-1}\frac{\big|\langle\psi_{\varnothing,m}|\hat V_k|\psi_\varnothing\rangle\big|^2}{E_{\varnothing,m}-E_\varnothing}+O(\hat V_k^3). \tag{9.7}$$
The first-order result is the single-state energy, so the measurement readout is the energy readout to first order in the class field, and the energy lowering is the second-order term. On the qubit of Eq. (5.9) this can be checked in closed form. A field $\lambda\mathbf w\cdot\hat{\boldsymbol\sigma}$ added to $-\mathbf b\cdot\hat{\boldsymbol\sigma}$ changes the energy by $-|\mathbf b-\lambda\mathbf w|+|\mathbf b|$, whose expansion is
$$-|\mathbf b-\lambda\mathbf w|=-|\mathbf b|+\lambda\,\mathbf n\cdot\mathbf w-\lambda^2\,\frac{|\mathbf w|^2-(\mathbf n\cdot\mathbf w)^2}{2|\mathbf b|}+O(\lambda^3). \tag{9.8}$$
The first-order term is the expectation value of the field in the unperturbed state. The second-order term has the gap $2|\mathbf b|$ in the denominator and the squared component of $\mathbf w$ perpendicular to $\mathbf n$, which is the squared matrix element $|\langle\psi_1|\mathbf w\cdot\hat{\boldsymbol\sigma}|\psi_0\rangle|^2$, in the numerator.
""")

code(r"""
lam = sp.Symbol("lambda", real=True)
bb = sp.Matrix(sp.symbols("b1:4", real=True)); ww = sp.Matrix(sp.symbols("w1:4", real=True))
nb = sp.sqrt((bb.T * bb)[0]); nvec = bb / nb
series = sp.series(-sp.sqrt(((bb - lam * ww).T * (bb - lam * ww))[0]), lam, 0, 3).removeO()
verify(series - (-nb + lam * (nvec.T * ww)[0] - lam ** 2 * ((ww.T * ww)[0] - (nvec.T * ww)[0] ** 2) / (2 * nb)), "qubit: expansion of -|b - lambda w| to second order, Eq. (9.8)")
# the perpendicular component is the squared transition matrix element: check with b along z
w_sigma = sum((ww[i] * pauli[i] for i in range(3)), sp.zeros(2, 2))
up, down = sp.Matrix([1, 0]), sp.Matrix([0, 1])                       # for -b sigma_z with b > 0 the ground state is 'up' and n = e_z
verify(sp.Abs((down.H * w_sigma * up)[0]) ** 2 - (ww[0] ** 2 + ww[1] ** 2), "qubit, n = e_z: |<1|w.sigma|0>|^2 = |w|^2 - (n.w)^2")

rng = np.random.default_rng(8); d, n_pix, K = 5, 12, 4
Z = qe.random_operators(rng, n_pix + K, d); cv, f = qe.class_vectors(rng.integers(0, K, 80), K, 2.0); x = rng.normal(size=(50, n_pix)) * 0.7
out = qe.evaluate(Z, cv, x)
A_num = out["E_free"] + 2.0 * out["ybar"] @ f + 0.5 * 4.0 * (1 + f @ f)
check(np.abs(out["Etilde"] - (A_num[:, None] - 2.0 * out["ybar"] - 4.0 * f)).max(), "d = 5: single-state energies, Eq. (9.3)", 1e-12)
check(float((out["measurement"] != (out["ybar"] + 2.0 * f).argmax(1)).sum()), "argmin of single-state energy = argmax(ybar + kappa f), Eq. (9.4)", 0.5)
check(max(0.0, -out["lowering"].min()), "energy lowering is nonnegative for all 50 images and 4 labels, Eq. (9.5)", 1e-12)
gap_meas = out["Etilde"] - out["Etilde"][np.arange(50), out["measurement"]][:, None]
dl = out["lowering"] - out["lowering"][np.arange(50), out["measurement"]][:, None]
agree = ((dl > gap_meas).any(1) == (out["energy"] != out["measurement"])).all()
assert agree; print(f"[exact]    reversal condition (9.6) reproduces the {int((out['energy'] != out['measurement']).sum())} of 50 images on which the two readouts differ")
N_ = n_pix; w0, v0 = np.linalg.eigh(qe.hamiltonian(Z, np.r_[x[0], np.zeros(K)])); ps = v0[:, 0]
print("\nsecond-order formula (9.7): residual / field^3 at field scales 0.01, 0.02, 0.04, 0.08 (constant => third order)")
for k in range(K):
    row = []
    for scale in (0.01, 0.02, 0.04, 0.08):
        yk = scale * cv[k]; V = -np.einsum("k,kij->ij", yk, Z[N_:])
        exact = np.linalg.eigvalsh(qe.hamiltonian(Z, np.r_[x[0], yk]))[0]
        m_el = v0[:, 1:].conj().T @ V @ ps
        pert = w0[0] + (ps.conj() @ V @ ps).real + 0.5 * yk @ yk - (np.abs(m_el) ** 2 / (w0[1:] - w0[0])).sum()
        row.append(abs(exact - pert) / scale ** 3)
    print(f"  class {k + 1}: " + "  ".join(f"{r:.5f}" for r in row))
    assert max(row) < 1.5 * min(row) + 1e-9
""")

md(r"""
**Training for the measurement readout.** The operators can also be trained for this readout. Replacing $E_k$ by $\tilde E_k$ in Eq. (7.1) and using Eq. (9.3), in which $A(\mathbf x)$ cancels,
$$p_{\rm meas}(k\,|\,\mathbf x)=\frac{e^{-\gamma\tilde E_k(\mathbf x)}}{\sum_{k'}e^{-\gamma\tilde E_{k'}(\mathbf x)}}=\frac{e^{\gamma\kappa(\bar y_k+\kappa f_k)}}{\sum_{k'}e^{\gamma\kappa(\bar y_{k'}+\kappa f_{k'})}},\qquad\mathcal L_{\rm meas}=-\frac1{N_{\rm tr}}\sum_n\ln p_{\rm meas}(k_n\,|\,\mathbf x^{(n)}). \tag{9.9}$$
The probabilities now depend on expectation values $\bar y_k$ and not on energies, so the Hellmann–Feynman theorem no longer removes the derivative of the state. Changing a coefficient changes both the observable and the state,
$$\partial_\theta\bar y_k=\langle\psi_\varnothing|\partial_\theta\hat Y_k|\psi_\varnothing\rangle+2\,\mathrm{Re}\,\langle\psi_\varnothing|\hat Y_k|\partial_\theta\psi_\varnothing\rangle . \tag{9.10}$$
The second term requires the response of the ground state, derived next.
""")

# =============================================================================
md(r"""
## 10. Response of the ground state

*Paper: Sec. II F; Appendix B 2, Eqs. (B4)–(B6).*

Let $|\psi_0\rangle$ be a nondegenerate ground state of a differentiable Hamiltonian $\hat H(\theta)$ with excited eigenstates $|\psi_m\rangle$ and energies $E_m$. Differentiating $\hat H|\psi_0\rangle=E_0|\psi_0\rangle$ and collecting the derivatives of the state gives
$$\big(\hat H-E_0\mathbb 1\big)|\partial_\theta\psi_0\rangle=-\big(\partial_\theta\hat H-\partial_\theta E_0\,\mathbb 1\big)|\psi_0\rangle . \tag{10.1}$$
Projecting onto $\langle\psi_m|$ with $m>0$ removes the term proportional to $|\psi_0\rangle$, and $\langle\psi_m|\hat H=E_m\langle\psi_m|$ gives $(E_m-E_0)\langle\psi_m|\partial_\theta\psi_0\rangle=-\langle\psi_m|\partial_\theta\hat H|\psi_0\rangle$. The remaining component $\langle\psi_0|\partial_\theta\psi_0\rangle$ is purely imaginary by normalisation and can be set to zero by the choice of the phase of the state along $\theta$. Then
$$|\partial_\theta\psi_0\rangle=\sum_{m=1}^{d-1}|\psi_m\rangle\,\frac{\langle\psi_m|\partial_\theta\hat H|\psi_0\rangle}{E_0-E_m} . \tag{10.2}$$
An expectation value $\bar o=\langle\psi_0|\hat O|\psi_0\rangle$ of a Hermitian operator is independent of that phase, and its derivative is
$$\partial_\theta\bar o=\langle\psi_0|\partial_\theta\hat O|\psi_0\rangle+2\,\mathrm{Re}\sum_{m=1}^{d-1}\frac{\langle\psi_0|\hat O|\psi_m\rangle\langle\psi_m|\partial_\theta\hat H|\psi_0\rangle}{E_0-E_m} . \tag{10.3}$$
For $\hat H=\hat H_\varnothing(\mathbf x)$ and $\hat O=\hat Y_k$ this is Eq. (9.10). The cell below checks Eq. (10.3) with mpmath at 40 digits. The Hamiltonian is $\hat H(\theta)=\hat A+\theta\hat B+\frac12\theta^2\hat C$ at $d=4$ and the observable is $\hat O(\theta)=\hat O_0+\theta\hat O_1$, with random Hermitian matrices, and the left-hand side is a central difference with step $10^{-12}$.
""")

code(r"""
mp.mp.dps = 40
rng = np.random.default_rng(9); d = 4
def mp_hermitian():
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); M = (M + M.conj().T) / 2
    return mp.matrix(d, d) + mp.matrix([[mp.mpc(float(M[i, j].real), float(M[i, j].imag)) for j in range(d)] for i in range(d)])
A_, B_, C_, O0, O1 = (mp_hermitian() for _ in range(5))
H_at = lambda t: A_ + t * B_ + t * t / 2 * C_
def expectation(t):
    E, Q = mp.eigh(H_at(t)); psi0 = Q[:, 0]
    return mp.re((psi0.H * (O0 + t * O1) * psi0)[0])
t0_, step = mp.mpf("0.3"), mp.mpf("1e-12")
numerical = (expectation(t0_ + step) - expectation(t0_ - step)) / (2 * step)
E, Q = mp.eigh(H_at(t0_)); psi0 = Q[:, 0]; dH = B_ + t0_ * C_; O = O0 + t0_ * O1
analytic = mp.re((psi0.H * O1 * psi0)[0])
for m in range(1, d):
    analytic += 2 * mp.re((psi0.H * O * Q[:, m])[0] * (Q[:, m].H * dH * psi0)[0] / (E[0] - E[m]))
error = abs(numerical - analytic)
assert error < mp.mpf("1e-20"), error
print(f"[numeric]  d = 4: derivative of an expectation value, Eq. (10.3), against a 40-digit central difference: error {mp.nstr(error, 3)}")
hf = mp.re((psi0.H * dH * psi0)[0]); e_num = (mp.eigh(H_at(t0_ + step))[0][0] - mp.eigh(H_at(t0_ - step))[0][0]) / (2 * step)
assert abs(hf - e_num) < mp.mpf("1e-20")
print(f"[numeric]  d = 4: Hellmann-Feynman derivative of the energy, Eq. (7.4), same test: error {mp.nstr(abs(hf - e_num), 3)}")
""")

md(r"""
**Gradient of the measurement loss.** Equation (10.3) gives the gradient of $\mathcal L_{\rm meas}$ in a form that needs one linear solve per image. Let $c_k=\partial\mathcal L/\partial\bar y_k=-\gamma\kappa[\delta_{k,k_n}-p_{\rm meas}(k\,|\,\mathbf x)]$ for one image, from Eq. (9.9), and define the reduced resolvent and the auxiliary vector
$$\hat R=\sum_{m\ge1}\frac{|\psi_m\rangle\langle\psi_m|}{E_0-E_m},\qquad|\phi\rangle=\hat R\sum_kc_k\hat Y_k|\psi_\varnothing\rangle . \tag{10.4}$$
Then $\sum_kc_k\,\partial_\theta\bar y_k=\sum_kc_k\langle\partial_\theta\hat Y_k\rangle+2\,\mathrm{Re}\,\langle\phi|\partial_\theta\hat H_\varnothing|\psi_\varnothing\rangle$. With $\partial\hat H_\varnothing/\partial\theta_{a,\mu}=\frac12\{\hat Q_a,\hat\Lambda_\mu\}$ from Eq. (7.5), $\hat Q_a=\hat Z_a-z_a\mathbb 1$ at $\mathbf z=(\mathbf x,\mathbf 0)$, and $\hat T=|\psi_\varnothing\rangle\langle\phi|$,
$$\frac{\partial\mathcal L}{\partial\theta_{a,\mu}}=\mathrm{Tr}\Big[\hat\Lambda_\mu\,\tfrac12\big(\hat A_a+\hat A_a^\dagger\big)\Big]+c_a\,\mathrm{Tr}\big[\hat\Lambda_\mu\hat\Pi_\varnothing\big],\qquad\hat A_a=\hat T\hat Q_a+\hat Q_a\hat T, \tag{10.5}$$
where the last term is present only for class operators, with $c_a$ the weight of that class. Section 13 implements Eq. (10.5) and compares it with finite differences.
""")

# =============================================================================
md(r"""
## 11. Effect of an update at fixed state

*Paper: not derived there. A supplementary result.*

To see what a gradient step does to one operator, hold $|\psi_k\rangle$ fixed and take a step of size $\eta>0$ along the negative gradient of the single class energy $E_k$. Write $\hat Q=\hat Q^{(k)}_a$, $\hat G=\hat G^{(k)}_a$ and $\langle\cdot\rangle$ for the expectation value in $|\psi_k\rangle$. By Eq. (7.6) each coefficient changes by $-\eta\,\mathrm{Tr}(\hat G\hat\Lambda_\mu)$, and Eq. (4.5) sums the changes to
$$\delta\hat Z_a=-\eta\sum_{\mu=0}^{d^2-1}\mathrm{Tr}\big(\hat G\hat\Lambda_\mu\big)\hat\Lambda_\mu=-\eta\Big[2\hat G+\Big(1-\frac2d\Big)\mathrm{Tr}(\hat G)\,\mathbb 1\Big]. \tag{11.1}$$
Since $\hat\Pi_k|\psi_k\rangle=|\psi_k\rangle$, the definition $\hat G=\frac12(\hat Q\hat\Pi_k+\hat\Pi_k\hat Q)$ gives
$$\mathrm{Tr}\,\hat G=\langle\hat G\rangle=\langle\hat Q\rangle,\qquad\langle\{\hat Q,\hat G\}\rangle=\langle\hat Q^2\rangle+\langle\hat Q\rangle^2 , \tag{11.2}$$
where the second relation uses $\langle\hat Q\hat\Pi_k\hat Q\rangle=\langle\hat Q\rangle^2$. The datum $z_a$ is fixed, so $\delta\hat Q=\delta\hat Z_a$. To first order in $\eta$ the mean changes by $\langle\delta\hat Q\rangle$ and the second moment by $\langle\{\hat Q,\delta\hat Q\}\rangle$, and subtracting $2\langle\hat Q\rangle\delta\langle\hat Q\rangle$ gives the change of the variance,
$$\delta\langle\hat Q\rangle=-\eta\Big(3-\frac2d\Big)\langle\hat Q\rangle,\qquad\delta\,\mathrm{Var}(\hat Q)=-2\eta\,\mathrm{Var}(\hat Q). \tag{11.3}$$
The expectation value of $\hat Z_a$ approaches the datum $z_a$ and the fluctuation decreases, the two contributions to the energy in Eq. (4.8). In training, each update combines such steps for all classes of every image in the minibatch with the weights (7.8), and the states change as well. The cell below verifies Eqs. (11.1)–(11.3) for a generic Hermitian $\hat Q$ at $d=2,3,4$. The state is taken as $|0\rangle$, which is no restriction because $\hat Q$ is generic.
""")

code(r"""
eta = sp.Symbol("eta", positive=True)
for d in (2, 3, 4):
    L = gell_mann_sym(d); Qm = hermitian_sym("Q", d)
    Pi0 = sp.zeros(d, d); Pi0[0, 0] = 1
    ev = lambda O: sp.expand((Pi0 * O).trace())
    Gm = anti(Qm, Pi0) / 2
    dZ = (-eta * sum(((Gm * M).trace() * M for M in L), sp.zeros(d, d))).applyfunc(sp.expand)
    verify(dZ + eta * (2 * Gm + (1 - sp.Rational(2, d)) * Gm.trace() * sp.eye(d)), f"d = {d}: operator shift, Eq. (11.1)")
    verify(sp.Matrix([Gm.trace() - ev(Qm), ev(Gm) - ev(Qm), ev(anti(Qm, Gm)) - ev(Qm ** 2) - ev(Qm) ** 2]), f"d = {d}: Tr G = <G> = <Q> and <{{Q,G}}> = <Q^2> + <Q>^2, Eq. (11.2)")
    d_mean = ev(dZ); d_second = ev(anti(Qm, dZ)); variance = ev(Qm ** 2) - ev(Qm) ** 2
    verify(d_mean + eta * (3 - sp.Rational(2, d)) * ev(Qm), f"d = {d}: change of the mean = -eta (3 - 2/d) <Q>, Eq. (11.3)")
    verify(sp.expand(d_second - 2 * ev(Qm) * d_mean + 2 * eta * variance), f"d = {d}: change of the variance = -2 eta Var(Q), Eq. (11.3)")
""")

# =============================================================================
md(r"""
## 12. The energy landscape in the joint vector

*Paper: Sec. III C, Eqs. (25), (26); Appendix B 3, Eqs. (B7)–(B9). The shift of the prototypes is described only here.*

In a Hopfield network the energy minima store patterns. To ask whether the trained classifier has common minima for images of one class, hold the operators fixed and let both the image and the continuous class vector vary. From Eq. (5.1), $\partial\hat H_{\mathcal D}/\partial z_a=-(\hat Z_a-z_a\mathbb 1)$, and the Hellmann–Feynman theorem (7.4) gives
$$\frac{\partial E}{\partial z_a}=z_a-\bar z_a(\mathbf z),\qquad\bar z_a(\mathbf z)=\langle\psi_0(\mathbf z)|\hat Z_a|\psi_0(\mathbf z)\rangle . \tag{12.1}$$
Steepest descent with a dimensionless time $t$, scaled so that the velocity equals the negative gradient, is
$$\frac{d\mathbf z}{dt}=-\big[\mathbf z-\bar{\mathbf z}(\mathbf z)\big], \tag{12.2}$$
so each coordinate moves towards its instantaneous expectation value. Along a differentiable ground-state branch
$$\frac{dE}{dt}=\sum_a\frac{\partial E}{\partial z_a}\frac{dz_a}{dt}=-\big|\mathbf z-\bar{\mathbf z}(\mathbf z)\big|^2\le0 . \tag{12.3}$$
A stationary point satisfies the self-consistency condition $\mathbf z=\bar{\mathbf z}(\mathbf z)$: the data equal the expectation values in the ground state that they define. The distance term of Eq. (4.8) then vanishes, so at every stationary point
$$E(\mathbf z^*)=\frac12\sum_a\mathrm{Var}_{\psi_0(\mathbf z^*)}\big(\hat Z_a\big). \tag{12.4}$$
This last relation is a direct consequence of Eq. (4.8) and is not written in the paper.

**Curvature.** Applying Eq. (10.3) to the fixed operator $\hat Z_a$ with $\partial_{z_b}\hat H=-(\hat Z_b-z_b\mathbb 1)$, where the identity drops out by orthogonality and the minus sign turns $E_0-E_m$ into $E_m-E_0$, gives $\partial\bar z_a/\partial z_b=\chi_{ab}$ with the static susceptibility
$$\chi_{ab}(\mathbf z)=2\,\mathrm{Re}\sum_{m=1}^{d-1}\frac{\langle\psi_0|\hat Z_a|\psi_m\rangle\langle\psi_m|\hat Z_b|\psi_0\rangle}{E_m-E_0},\qquad\frac{\partial^2E}{\partial z_a\partial z_b}=\delta_{ab}-\chi_{ab}(\mathbf z). \tag{12.5}$$
For each excited level the real and imaginary parts of the amplitudes $\langle\psi_m|\hat Z_a|\psi_0\rangle$ are two real vectors indexed by $a$, whose outer products enter $\chi$ with positive weights. Hence $\chi$ is positive semidefinite with rank at most $2(d-1)$, in agreement with the concavity of $E-\frac12|\mathbf z|^2$ found in Sec. 5. The energy can curve downwards in at most $2(d-1)$ directions, and a stationary point is a minimum when the largest eigenvalue of $\chi$ is below one.

On the qubit all of this is explicit. With Eq. (5.9), $\bar z_a=\theta_{a,0}+\boldsymbol\theta_a\cdot\mathbf n$ and
$$\chi_{ab}=\frac{\boldsymbol\theta_a\cdot\boldsymbol\theta_b-(\boldsymbol\theta_a\cdot\mathbf n)(\boldsymbol\theta_b\cdot\mathbf n)}{|\mathbf b|}, \tag{12.6}$$
the projection of the operator vectors onto the plane perpendicular to the Bloch vector, divided by half the gap. Its rank is at most two, which is $2(d-1)$ at $d=2$.
""")

code(r"""
# chain rule through the field b(z), which is linear in z with db/dz_a = theta_a
bs = sp.Matrix(sp.symbols("b1:4", real=True)); nb_ = sp.sqrt((bs.T * bs)[0]); ns_ = bs / nb_
verify(sp.Matrix([sp.diff(nb_, bs[i]) - ns_[i] for i in range(3)]), "d|b|/db_i = n_i")
verify(sp.Matrix(3, 3, lambda i, j: sp.diff(ns_[i], bs[j]) - ((1 if i == j else 0) - ns_[i] * ns_[j]) / nb_), "dn_i/db_j = (delta_ij - n_i n_j)/|b|")
verify(sp.Matrix(n_op, 3, lambda a, i: sp.diff(b_q[i], zq[a]) - tv[a][i]), "db/dz_a = theta_a")
verify(sp.Matrix([sp.diff(c_q, zq[a]) - (zq[a] - t0[a]) for a in range(n_op)]), "dc/dz_a = z_a - theta_(a,0)")
print("           hence dE/dz_a = z_a - theta_(a,0) - theta_a.n = z_a - zbar_a, Eq. (12.1), and d zbar_a/dz_b = theta_a.(1 - n n^T).theta_b/|b|, Eq. (12.6)")

# numerical check of Eq. (12.6) on a random qubit model with five operators
rng = np.random.default_rng(10); Zr = qe.random_operators(rng, 5, 2); zr = rng.normal(size=5)
cr = qe.coefficients(Zr); bvec = ((zr - cr[:, 0])[:, None] * cr[:, 1:]).sum(0); nvec_ = bvec / np.linalg.norm(bvec)
# order of the Pauli coefficients in qudit_ebm: (symmetric, antisymmetric, diagonal) = (sigma_x, sigma_y, sigma_z)
chi_closed = (cr[:, 1:] @ cr[:, 1:].T - np.outer(cr[:, 1:] @ nvec_, cr[:, 1:] @ nvec_)) / np.linalg.norm(bvec)
check(abs(qe.ground(qe.hamiltonian(Zr, zr))[0] - (0.5 * ((zr - cr[:, 0]) ** 2 + (cr[:, 1:] ** 2).sum(1)).sum() - np.linalg.norm(bvec))), "qubit, five operators: E = c - |b|, Eq. (5.9)", 1e-12)
check(np.abs(qe.susceptibility(Zr, zr) - chi_closed).max(), "qubit, five operators: chi from the sum over states = closed form (12.6)", 1e-12)
check(float(np.linalg.matrix_rank(chi_closed, tol=1e-10) > 2), "its rank is at most 2 = 2(d - 1)", 0.5)
""")

code(r"""
rng = np.random.default_rng(11); d, n_pix, K = 4, 20, 3; N_ = n_pix + K
Z = qe.random_operators(rng, N_, d, 0.5); cv, f = qe.class_vectors(rng.integers(0, K, 90), K, 2.0)
E_of = lambda z: qe.ground(qe.hamiltonian(Z, z))[0]
z_start = np.r_[rng.normal(size=n_pix) * 0.7, cv[1]]
h = 1e-6
grad_fd = np.array([(E_of(z_start + h * e) - E_of(z_start - h * e)) / (2 * h) for e in np.eye(N_)])
check(np.abs(grad_fd - (z_start - qe.means(Z, z_start))).max(), "d = 4: dE/dz = z - zbar against finite differences, Eq. (12.1)", 1e-7)
chi = qe.susceptibility(Z, z_start); h2 = 1e-4; I_ = np.eye(N_)
hess_fd = np.array([[(E_of(z_start + h2 * (I_[a_] + I_[b_])) - E_of(z_start + h2 * (I_[a_] - I_[b_])) - E_of(z_start - h2 * (I_[a_] - I_[b_]))
                      + E_of(z_start - h2 * (I_[a_] + I_[b_]))) / (4 * h2 * h2) for b_ in range(N_)] for a_ in range(N_)])
check(np.abs(hess_fd - (I_ - chi)).max(), "Hessian = 1 - chi against finite differences, Eq. (12.5)", 1e-5)
ev_chi = np.linalg.eigvalsh(chi)
check(max(0.0, -ev_chi.min()), "chi is positive semidefinite", 1e-12)
print(f"[exact]    rank of chi = {int((ev_chi > 1e-10).sum())} <= 2(d - 1) = {2 * (d - 1)} for N = {N_} coordinates")
assert (ev_chi > 1e-10).sum() <= 2 * (d - 1)

sol = solve_ivp(lambda t, z: -(z - qe.means(Z, z)), (0, 60), z_start, method="RK45", rtol=1e-10, atol=1e-12, dense_output=True)
ts = np.r_[0, np.geomspace(1e-2, 60, 200)]; path = sol.sol(ts).T
energies = np.array([E_of(z) for z in path]); gradients = np.array([np.linalg.norm(z - qe.means(Z, z)) for z in path])
check(max(0.0, np.diff(energies).max()), "the energy never increases along the descent, Eq. (12.3)", 1e-9)
rate_fd = np.gradient(energies, ts)[40:160]; rate = -gradients[40:160] ** 2
check(np.abs(rate_fd - rate).max() / np.abs(rate).max(), "dE/dt = -|z - zbar|^2 along the path (relative error of a numerical time derivative)", 2e-2)
z_end, residual = qe.descend(Z, path[-1], steps=0)
w_end, v_end = np.linalg.eigh(qe.hamiltonian(Z, z_end)); p_end = v_end[:, 0]
m1 = np.einsum("i,aij,j->a", p_end.conj(), Z, p_end).real; m2 = np.einsum("i,aij,ajk,k->a", p_end.conj(), Z, Z, p_end).real
check(abs(w_end[0] - 0.5 * (m2 - m1 ** 2).sum()), "at the stationary point the energy is half the total variance, Eq. (12.4)", 1e-8)
chi_max = np.linalg.eigvalsh(qe.susceptibility(Z, z_end))[-1]
print(f"end point: residual |z - zbar| = {residual:.1e}, largest eigenvalue of chi = {chi_max:.4f} < 1, so it is a local minimum")
assert chi_max < 1
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
ax[0].semilogx(ts[1:], energies[1:], color=PALETTE[0], lw=2); ax[0].set_xlabel("descent time $t$"); ax[0].set_ylabel(r"$E(\mathbf{x},\mathbf{y})$")
ax[1].loglog(ts[1:], gradients[1:], color=PALETTE[1], lw=2); ax[1].set_xlabel("descent time $t$"); ax[1].set_ylabel(r"$|\mathbf{z}-\bar{\mathbf{z}}|$")
plt.tight_layout()
if SAVE_FIGS: plt.savefig("figures/descent.pdf")
plt.show()
""")

md(r"""
The flow (12.2) also shows where the minima lie. The means are $\bar z_a=\sum_\mu\theta_{a,\mu}\mathrm{Tr}(\hat\Pi\hat\Lambda_\mu)$, so the vector $\bar{\mathbf z}$ always lies in the span of the $d^2$ columns of the coefficient matrix $\theta$. A component of $\mathbf z$ orthogonal to that span does not act on the qudit, by Eq. (5.3), and decays as $e^{-t}$. Every stationary point is therefore a combination of at most $d^2$ fixed vectors in the space of images and labels, with weights given by the generator means of a pure state. The cell below confirms that the end point of the descent lies in this span.
""")

code(r"""
theta_n = qe.coefficients(Z)
projector = theta_n @ np.linalg.pinv(theta_n)
check(np.linalg.norm(z_end - projector @ z_end), f"the minimum lies in the span of the {d * d} coefficient columns (N = {N_} coordinates)", 1e-8)
check(np.linalg.norm((I_ - projector) @ path[100]) / np.linalg.norm((I_ - projector) @ z_start) / np.exp(-ts[100]) - 1,
      "the component outside the span decays as exp(-t)", 1e-6)
""")

md(r"""
**Shift of the prototypes.** The pixel part of a minimum is determined by the classifier only up to a common shift. Write every pixel operator as $\hat X_{ij}=w_{ij,0}\mathbb 1+\hat M_{ij}$ with its traceless part $\hat M_{ij}=\sum_{\mu\ge1}w_{ij,\mu}\hat\Lambda_\mu$, and replace it by $\hat X'_{ij}=\hat X_{ij}+u_{ij}\mathbb 1$ with real numbers $u_{ij}$, collected in the vector $\mathbf u$. Since $\hat X'_{ij}-x_{ij}\mathbb 1=\hat X_{ij}-(x_{ij}-u_{ij})\mathbb 1$, the data Hamiltonian of the new operators is that of the old ones at a shifted image,
$$\hat H'_{\mathcal D}(\mathbf x,\mathbf y)=\hat H_{\mathcal D}(\mathbf x-\mathbf u,\mathbf y). \tag{12.7}$$
By Eq. (5.3) the image enters $\hat H_{\mathcal D}$ through $-\sum_{ij}x_{ij}\hat X_{ij}+\frac12|\mathbf x|^2\mathbb 1$, so that
$$\hat H_{\mathcal D}(\mathbf x-\mathbf u,\mathbf y)-\hat H_{\mathcal D}(\mathbf x,\mathbf y)=\sum_{i,j}u_{ij}\hat M_{ij}+\Big[\sum_{i,j}u_{ij}\big(w_{ij,0}-x_{ij}\big)+\tfrac12|\mathbf u|^2\Big]\mathbb 1 . \tag{12.8}$$
If the shift satisfies
$$\sum_{i,j}u_{ij}\hat M_{ij}=0,\qquad\text{that is,}\qquad\sum_{i,j}u_{ij}\,w_{ij,\mu}=0\quad\text{for }\mu=1,\dots,d^2-1, \tag{12.9}$$
the two Hamiltonians differ by a multiple of the identity that depends on the image and on $\mathbf u$ but not on $\mathbf y$. All eigenvectors are then unchanged, and for a given image the energies of all candidates, and of the class-free Hamiltonian, change by the same amount. The class energies and the single-state energies keep their differences and the class expectations $\bar y_k$ keep their values, so both readouts and both losses are unchanged. The energy landscape, however, is displaced: $E'(\mathbf x,\mathbf y)=E(\mathbf x-\mathbf u,\mathbf y)$ by Eq. (12.7), so every stationary point $(\mathbf x^*,\mathbf y^*)$ of the old operators becomes the stationary point $(\mathbf x^*+\mathbf u,\mathbf y^*)$ of the new ones.

Equation (12.9) is a set of $d^2-1$ homogeneous linear equations for the $L^2$ numbers $u_{ij}$. It has at least
$$L^2-(d^2-1)=L^2-d^2+1 \tag{12.10}$$
linearly independent solutions, $784-64+1=721$ for images of $28\times28$ pixels at $d=8$. These are the image directions that do not act on the qudit, found in Sec. 5. The classification therefore fixes the prototypes only up to these directions. The cell below verifies Eq. (12.8) for generic operators, and then applies a shift from the null space (12.9) to the operators of the descent above.
""")

code(r"""
d_s, n_s = 2, 3
Xs = [hermitian_sym(f"X{a}", d_s) for a in range(n_s)]; Ysym = hermitian_sym("Y", d_s)
xs_ = sp.symbols(f"x1:{n_s + 1}", real=True); us_ = sp.symbols(f"u1:{n_s + 1}", real=True); ys_ = sp.Symbol("y", real=True)
H_sym = lambda ops, xv: (sum(((ops[a] - xv[a] * sp.eye(d_s)) ** 2 for a in range(n_s)), sp.zeros(d_s, d_s)) + (Ysym - ys_ * sp.eye(d_s)) ** 2) / 2
shifted_ops = [Xs[a] + us_[a] * sp.eye(d_s) for a in range(n_s)]
w0_s = [Xs[a].trace() / d_s for a in range(n_s)]; M_s = [Xs[a] - w0_s[a] * sp.eye(d_s) for a in range(n_s)]
verify(sp.expand(H_sym(shifted_ops, xs_) - H_sym(Xs, [xs_[a] - us_[a] for a in range(n_s)])), "H'_D(x, y) = H_D(x - u, y), Eq. (12.7)")
constant = sum(us_[a] * (w0_s[a] - xs_[a]) for a in range(n_s)) + sum(u ** 2 for u in us_) / 2
verify(sp.expand(H_sym(shifted_ops, xs_) - H_sym(Xs, xs_) - sum((us_[a] * M_s[a] for a in range(n_s)), sp.zeros(d_s, d_s)) - constant * sp.eye(d_s)),
       "H'_D - H_D = sum u M + [sum u (w_0 - x) + |u|^2/2] 1 for generic operators, Eq. (12.8)")

rng = np.random.default_rng(12)
W_traceless = theta_n[:n_pix, 1:]                                              # (pixels, d^2 - 1)
null = np.linalg.svd(W_traceless.T)[2][np.linalg.matrix_rank(W_traceless):]     # rows span the solutions of Eq. (12.9)
print(f"{n_pix} pixels, d = {d}: {len(null)} independent shifts, L^2 - d^2 + 1 = {n_pix - d * d + 1}")
assert len(null) == n_pix - d * d + 1 and 784 - 8 ** 2 + 1 == 721
u = null.T @ rng.normal(size=len(null))
check(np.abs(np.einsum("a,aij->ij", u, Z[:n_pix] - theta_n[:n_pix, :1, None] * np.eye(d))).max(), "sum_ij u_ij M_ij = 0, Eq. (12.9)", 1e-12)
Z_shift = Z.copy(); Z_shift[:n_pix] += u[:, None, None] * np.eye(d)
x_test_s = rng.normal(size=(200, n_pix)) * 0.7
diff = qe.hamiltonian(Z_shift, qe.joint(x_test_s, cv)) - qe.hamiltonian(Z, qe.joint(x_test_s, cv))
const = (u * (theta_n[:n_pix, 0] - x_test_s)).sum(1) + 0.5 * u @ u
check(np.abs(diff - const[:, None, None, None] * np.eye(d)).max(), "200 images, all labels: H'_D - H_D is the multiple of the identity of Eq. (12.8), the same for every label", 1e-11)
o1, o2 = qe.evaluate(Z, cv, x_test_s), qe.evaluate(Z_shift, cv, x_test_s)
check(max(np.abs(o2["E"] - o1["E"] - const[:, None]).max(), np.abs(o2["Etilde"] - o1["Etilde"] - const[:, None]).max(), np.abs(o2["ybar"] - o1["ybar"]).max()),
      "class energies and single-state energies shift by that constant, class expectations unchanged", 1e-11)
assert (o1["energy"] == o2["energy"]).all() and (o1["measurement"] == o2["measurement"]).all()
print("[exact]    both readouts give the same predictions on the 200 images")
shift_z = np.r_[u, np.zeros(K)]
check(np.abs(qe.means(Z_shift, z_end + shift_z) - (z_end + shift_z)).max(), "the minimum displaced by u is a stationary point of the shifted operators", 1e-8)
z_end_shift, _ = qe.descend(Z_shift, path[-1] + shift_z, steps=0)
check(np.abs(z_end_shift - z_end - shift_z).max(), "the descent with the shifted operators from the displaced point ends at the displaced minimum", 1e-8)
check(abs(E_of(z_end) - qe.ground(qe.hamiltonian(Z_shift, z_end + shift_z))[0]), "with the same energy, E'(x + u, y) = E(x, y)", 1e-10)
""")

# =============================================================================
md(r"""
## 13. Counting coefficients, bases and state preparations

*Paper: Secs. II B and II E 2; Appendix C 1, Eq. (C1).*

The operators are specified by $(L^2+K)\,d^2$ real coefficients, and training adds $\ln\gamma$. For images of $28\times28$ pixels in ten classes this is $794$ coefficient vectors, and at $d=8$
$$(784+10)\times64=50\,816\ \text{coefficients}. \tag{13.1}$$
All $L^2$ pixel operators act on the same qudit, so one reconstructed projector per image and label serves every coefficient in Eq. (7.9). The number of measurement bases, $M=2d-1$ from Eq. (8.7), depends on $d$ and not on the image resolution. Each shot consumes a fresh copy of the ground state. For $B$ images per minibatch, $K$ candidates, $M$ bases and $S$ shots per basis over $T$ updates, the number of state preparations is
$$N_{\rm prep}=T\,B\,K\,M\,S . \tag{13.2}$$
The corresponding count for two and more qudits is given in Sec. 16.
""")

code(r"""
Lside, Kc, dd = 28, 10, 8
print(f"coefficient vectors: {Lside ** 2 + Kc};  coefficients at d = {dd}: {(Lside ** 2 + Kc) * dd ** 2}")
T_, B_, M_b = 4000, 250, 2 * dd - 1
for S_ in (10, 100):
    per_candidate = M_b * S_
    print(f"S = {S_:3d} shots per basis: {per_candidate} copies per candidate, {per_candidate * Kc} per image, "
          f"{per_candidate * Kc * B_} per update, {sp.Integer(T_ * B_ * Kc * M_b * S_)} = {T_ * B_ * Kc * M_b * S_:.1e} per run of {T_} updates")
assert (Lside ** 2 + Kc) * dd ** 2 == 50816 and T_ * B_ * Kc * M_b * 10 == 1_500_000_000
""")

# =============================================================================
md(r"""
## 14. Two coupled qudits: Hamiltonians and derivatives of the energy

*Paper: Sec. IV A, Eqs. (27)–(29). The derivatives and the numbers of coefficients are given only here.*

Up to this point one qudit carried the whole image and the candidate label. We now take two qudits of $d$ levels each, with the Hilbert space $\mathcal H\otimes\mathcal H$ of dimension $d^2$. Each qudit receives its own part of the input, $\mathbf x^{(1)}$ and $\mathbf x^{(2)}$ with entries $x^{(q)}_p$, $p=1,\dots,N_q$, and the label is shared. Every entry is represented by a pixel operator on its own qudit, $\hat X^{(1)}_p=\hat M^{(1)}_p\otimes\mathbb 1$ and $\hat X^{(2)}_p=\mathbb 1\otimes\hat M^{(2)}_p$, with Hermitian $d\times d$ matrices $\hat M^{(q)}_p=\sum_\mu w^{(q)}_{p,\mu}\hat\Lambda_\mu$ expanded as in Eq. (4.9). The Hamiltonian has the form of Eq. (5.1),
$$\hat H(\mathbf x^{(1)},\mathbf x^{(2)},\mathbf y)=\frac12\sum_{q=1}^2\sum_{p=1}^{N_q}\big(\hat X^{(q)}_p-x^{(q)}_p\mathbb 1\big)^2+\frac12\sum_{k'=1}^K\big(\hat Y_{k'}-y_{k'}\mathbb 1\big)^2 , \tag{14.1}$$
and the class energies, the readouts and the losses are those of Secs. 5, 7 and 9. The pixel terms act on one qudit each. The models that are compared differ only in the terms that act on both qudits.

**Induced coupling.** In the simplest case the class operators are sums of single-qudit operators, $\hat Y_{k'}=\hat Y^{(1)}_{k'}\otimes\mathbb 1+\mathbb 1\otimes\hat Y^{(2)}_{k'}$ with $\hat Y^{(q)}_{k'}=\sum_\mu v^{(q)}_{k',\mu}\hat\Lambda_\mu$. The two parts commute, and the square of the class term is
$$\frac12\big(\hat Y_{k'}-y_{k'}\mathbb 1\big)^2=\Big[\tfrac12\big(\hat Y^{(1)}_{k'}\big)^2-y_{k'}\hat Y^{(1)}_{k'}\Big]\otimes\mathbb 1+\mathbb 1\otimes\Big[\tfrac12\big(\hat Y^{(2)}_{k'}\big)^2-y_{k'}\hat Y^{(2)}_{k'}\Big]+\hat Y^{(1)}_{k'}\otimes\hat Y^{(2)}_{k'}+\tfrac12y_{k'}^2\,\mathbb 1 . \tag{14.2}$$
Only the product $\hat Y^{(1)}_{k'}\otimes\hat Y^{(2)}_{k'}$ acts on both qudits. Inserting the expansions,
$$\sum_{k'=1}^K\hat Y^{(1)}_{k'}\otimes\hat Y^{(2)}_{k'}=\sum_{\mu,\nu=0}^{d^2-1}J_{\mu\nu}\,\hat\Lambda_\mu\otimes\hat\Lambda_\nu,\qquad J_{\mu\nu}=\sum_{k'=1}^Kv^{(1)}_{k',\mu}v^{(2)}_{k',\nu} . \tag{14.3}$$
The terms with $\mu=0$ or $\nu=0$ contain $\hat\Lambda_0=\mathbb 1$ on one qudit and are single-qudit terms. The rest is an interaction $\sum_{\mu,\nu\ge1}J_{\mu\nu}\hat\Lambda_\mu\otimes\hat\Lambda_\nu$. It has no coefficients of its own, and the matrix $J$ is a sum of $K$ outer products, so its rank is at most $K$. The model in which the products are kept is the induced coupling.

**Uncoupled model.** If the products $\hat Y^{(1)}_{k'}\otimes\hat Y^{(2)}_{k'}$ are removed, Eqs. (14.1) and (14.2) leave a sum of two single-qudit Hamiltonians,
$$\hat H=\hat h_1\otimes\mathbb 1+\mathbb 1\otimes\hat h_2+\tfrac12|\mathbf y|^2\mathbb 1,\qquad\hat h_q(\mathbf x^{(q)},\mathbf y)=\frac12\sum_p\big(\hat M^{(q)}_p-x^{(q)}_p\mathbb 1\big)^2+\sum_{k'}\Big[\tfrac12\big(\hat Y^{(q)}_{k'}\big)^2-y_{k'}\hat Y^{(q)}_{k'}\Big], \tag{14.4}$$
where $\hat h_1$ contains only $\mathbf x^{(1)}$ and $\hat h_2$ only $\mathbf x^{(2)}$. The eigenvectors are products of the eigenvectors of $\hat h_1$ and $\hat h_2$, so the ground state, if nondegenerate, is a product state and its energy is the sum of the two single-qudit ground-state energies and $\frac12|\mathbf y|^2$. This model is the reference.

**Explicit coupling and two-body class operators.** To the uncoupled Hamiltonian one can add an interaction with its own real coefficients, or let the class operators themselves act on both qudits,
$$\hat H_{\rm int}=\sum_{\mu,\nu=1}^{d^2-1}J_{\mu\nu}\,\hat\Lambda_\mu\otimes\hat\Lambda_\nu,\qquad\qquad\hat Y_{k'}=\sum_{\alpha,\beta=0}^{d^2-1}c_{k',\alpha\beta}\,\hat\Lambda_\alpha\otimes\hat\Lambda_\beta . \tag{14.5}$$
The first model, the explicit coupling, has $(d^2-1)^2$ trainable coefficients $J_{\mu\nu}$, which are zero at the start of the training. In the second, the two-body class operators, the entry $y_{k'}$ of the class vector multiplies a two-qudit operator in Eq. (14.1), so the interaction depends on the label that is tested.

**Number of coefficients.** For an image of $784$ pixels divided into its two halves, each qudit has $392$ pixel operators and $K=10$ single-qudit class operators, so the uncoupled model and the induced coupling have $2\times(392+10)\,d^2$ coefficients, almost the same number as the $(784+10)\,d^2$ of one qudit of $d$ levels that receives the whole image. The explicit coupling adds $(d^2-1)^2$ coefficients, and the two-body class operators have $K\,d^4$ class coefficients in place of $2K\,d^2$. A single qudit of the total dimension $d^2$ has $(784+10)\,d^4$ coefficients. The first cell below evaluates these counts at $d=6$ and verifies Eqs. (14.2) and (14.3) for symbolic operators at $d=2$.
""")

code(r"""
n_half, Kc, d6 = 392, 10, 6
counts_6 = {"one qudit of 6 levels, whole image": (2 * n_half + Kc) * d6 ** 2, "two qudits of 6 levels, uncoupled or induced coupling": 2 * (n_half + Kc) * d6 ** 2,
            "explicit coupling, additional": (d6 ** 2 - 1) ** 2, "two-body class operators": 2 * n_half * d6 ** 2 + Kc * d6 ** 4,
            "one qudit of 36 levels, whole image": (2 * n_half + Kc) * d6 ** 4}
for name, value in counts_6.items(): print(f"{name:55s} {value:9d} coefficients")
assert counts_6["one qudit of 6 levels, whole image"] == 28584 and counts_6["two qudits of 6 levels, uncoupled or induced coupling"] == 28944
assert counts_6["one qudit of 36 levels, whole image"] == 1029024

d = 2; L = gell_mann_sym(d); kron = sp.kronecker_product; I_d = sp.eye(d); I_dd = sp.eye(d * d)
Y1, Y2 = hermitian_sym("P", d), hermitian_sym("R", d); yv = sp.Symbol("y", real=True)
Ysum = kron(Y1, I_d) + kron(I_d, Y2)
verify(sp.expand((Ysum - yv * I_dd) ** 2 / 2 - kron(Y1 ** 2 / 2 - yv * Y1, I_d) - kron(I_d, Y2 ** 2 / 2 - yv * Y2) - kron(Y1, Y2) - yv ** 2 / 2 * I_dd),
       "square of the class term of two qudits, Eq. (14.2)")
K_ = 2
v1 = sp.Matrix(K_, d * d, lambda k, m: sp.Symbol(f"a_{k}{m}", real=True)); v2 = sp.Matrix(K_, d * d, lambda k, m: sp.Symbol(f"b_{k}{m}", real=True))
Y1k = [sum((v1[k, m] * L[m] for m in range(d * d)), sp.zeros(d, d)) for k in range(K_)]
Y2k = [sum((v2[k, m] * L[m] for m in range(d * d)), sp.zeros(d, d)) for k in range(K_)]
J_ind = v1.T * v2
products = sum((kron(Y1k[k], Y2k[k]) for k in range(K_)), sp.zeros(d * d, d * d))
verify(sp.expand(products - sum((J_ind[m, n] * kron(L[m], L[n]) for m in range(d * d) for n in range(d * d)), sp.zeros(d * d, d * d))),
       "sum_k Y1_k x Y2_k = sum J_(mu nu) Lambda_mu x Lambda_nu with J = sum_k v1_k v2_k^T, Eq. (14.3)")
minors = [J_ind.extract(list(r), list(c)).det() for r in itertools.combinations(range(4), 3) for c in itertools.combinations(range(4), 3)]
verify(sp.Matrix(minors), "K = 2: all 16 minors of order three of J vanish, so its rank is at most K")
""")

md(r"""
**Derivatives of the energy.** For a nondegenerate ground state the Hellmann–Feynman theorem (7.4) holds unchanged, $\partial_\theta E_k=\mathrm{Tr}(\hat\Pi_k\,\partial_\theta\hat H_k)$ with the projector $\hat\Pi_k$ onto the two-qudit ground state. Let the coefficient $\theta$ multiply the basis matrix $\hat\Gamma$ in an operator $\hat Z_a$, where $\hat\Gamma$ is $\hat\Lambda_\mu\otimes\mathbb 1$ or $\mathbb 1\otimes\hat\Lambda_\mu$ for a single-qudit operator and $\hat\Lambda_\alpha\otimes\hat\Lambda_\beta$ for a two-body class operator. Whenever $\hat Z_a$ enters the Hamiltonian only through the square $\frac12(\hat Z_a-z^{(k)}_a\mathbb 1)^2$, the steps that led to Eq. (7.6) give
$$\frac{\partial E_k}{\partial\theta}=\mathrm{Tr}\big[\hat G^{(k)}_a\hat\Gamma\big],\qquad\hat G^{(k)}_a=\tfrac12\big\{\hat Z_a-z^{(k)}_a\mathbb 1,\hat\Pi_k\big\}. \tag{14.6}$$
This is the case for the pixel coefficients in every model, and for the class coefficients with the induced coupling and with the two-body class operators. In the uncoupled model and in the model with the explicit coupling the Hamiltonian is the full square minus the products $\hat Y^{(1)}_{k'}\otimes\hat Y^{(2)}_{k'}$. The product is linear in each factor, and its derivative with respect to $v^{(1)}_{k',\mu}$ is $\hat\Lambda_\mu\otimes\hat Y^{(2)}_{k'}$, so that, with $a$ the index of $\hat Y_{k'}$,
$$\frac{\partial E_k}{\partial v^{(1)}_{k',\mu}}=\mathrm{Tr}\big[\hat G^{(k)}_a\,\hat\Lambda_\mu\otimes\mathbb 1\big]-\langle\psi_k|\hat\Lambda_\mu\otimes\hat Y^{(2)}_{k'}|\psi_k\rangle , \tag{14.7}$$
and correspondingly for the second qudit. The interaction (14.5) is linear in its coefficients, hence
$$\frac{\partial E_k}{\partial J_{\mu\nu}}=\langle\psi_k|\hat\Lambda_\mu\otimes\hat\Lambda_\nu|\psi_k\rangle . \tag{14.8}$$
Inserted into Eq. (7.3), these derivatives give the gradient of the loss for every model. The first cell below verifies the derivatives of the Hamiltonian behind Eqs. (14.6) and (14.7) for symbolic coefficients at $d=2$. The second compares Eqs. (14.6)–(14.8), as implemented in `qudit_ebm.py`, with finite differences of the lowest eigenvalue for every coefficient of the four models at $d=3$, and checks the product form of the uncoupled ground state.
""")

code(r"""
th1 = sp.symbols(f"p0:{d * d}", real=True); th2 = sp.symbols(f"r0:{d * d}", real=True)
Y1t = sum((th1[m] * L[m] for m in range(d * d)), sp.zeros(d, d)); Y2t = sum((th2[m] * L[m] for m in range(d * d)), sp.zeros(d, d))
Yt = kron(Y1t, I_d) + kron(I_d, Y2t); H_induced = (Yt - yv * I_dd) ** 2 / 2; H_uncoupled = H_induced - kron(Y1t, Y2t)
err_ind, err_unc = sp.zeros(d * d, d * d), sp.zeros(d * d, d * d)
for m in range(d * d):
    Gamma = kron(L[m], I_d)
    err_ind += (sp.diff(H_induced, th1[m]) - anti(Yt - yv * I_dd, Gamma) / 2).applyfunc(sp.expand).applyfunc(sp.Abs)
    err_unc += (sp.diff(H_uncoupled, th1[m]) - anti(Yt - yv * I_dd, Gamma) / 2 + kron(L[m], Y2t)).applyfunc(sp.expand).applyfunc(sp.Abs)
verify(err_ind, "induced coupling: dH/dv1_mu = (1/2){Y - y, Lambda_mu x 1} for all four coefficients, Eq. (14.6)")
verify(err_unc, "products removed: dH/dv1_mu = (1/2){Y - y, Lambda_mu x 1} - Lambda_mu x Y2, Eq. (14.7)")
""")

code(r"""
rng = np.random.default_rng(14); d, K, N_q = 3, 2, (3, 4); h = 1e-6
w_reg = [rng.normal(size=(n, d * d)) * 0.5 for n in N_q]; v_reg = rng.normal(size=(2, K, d * d)) * 0.5
x_reg = [rng.normal(size=n) for n in N_q]; y_reg = rng.normal(size=K)
J_reg = {(0, 1): rng.normal(size=(d * d - 1, d * d - 1)) * 0.2}

def fd_register(J, induced):
    # central differences of the lowest eigenvalue in every coefficient of the pixel operators, the class operators and J
    E_ = lambda w_, v_, J_: np.linalg.eigvalsh(qe.register_hamiltonian(w_, v_, x_reg, y_reg, J_, induced))[0]
    fw = [np.zeros_like(u_) for u_ in w_reg]; fv = np.zeros_like(v_reg); fJ = np.zeros((d * d - 1, d * d - 1))
    for q in range(2):
        for idx in np.ndindex(*w_reg[q].shape):
            wp = [u_.copy() for u_ in w_reg]; wm = [u_.copy() for u_ in w_reg]; wp[q][idx] += h; wm[q][idx] -= h
            fw[q][idx] = (E_(wp, v_reg, J) - E_(wm, v_reg, J)) / (2 * h)
    for idx in np.ndindex(*v_reg.shape):
        vp, vm = v_reg.copy(), v_reg.copy(); vp[idx] += h; vm[idx] -= h
        fv[idx] = (E_(w_reg, vp, J) - E_(w_reg, vm, J)) / (2 * h)
    if J is not None:
        for idx in np.ndindex(*fJ.shape):
            Jp, Jm = {(0, 1): J[0, 1].copy()}, {(0, 1): J[0, 1].copy()}; Jp[0, 1][idx] += h; Jm[0, 1][idx] -= h
            fJ[idx] = (E_(w_reg, v_reg, Jp) - E_(w_reg, v_reg, Jm)) / (2 * h)
    return fw, fv, fJ

entropy = {}
for name, J, induced in (("uncoupled", None, False), ("induced coupling", None, True), ("explicit coupling", J_reg, False)):
    w_, v_ = np.linalg.eigh(qe.register_hamiltonian(w_reg, v_reg, x_reg, y_reg, J, induced)); psi = v_[:, 0]
    gw, gv, gJ = qe.register_gradient(w_reg, v_reg, x_reg, y_reg, np.outer(psi, psi.conj()), J, induced)
    fw, fv, fJ = fd_register(J, induced)
    err = max(max(np.abs(a_ - b_).max() for a_, b_ in zip(gw, fw)), np.abs(gv - fv).max(), np.abs(gJ[0, 1] - fJ).max() if J is not None else 0.0)
    n_coeff = sum(u_.size for u_ in w_reg) + v_reg.size + (J[0, 1].size if J is not None else 0)
    check(err, f"{name}, d = {d}: all {n_coeff} derivatives of the energy against finite differences, Eqs. (14.6)-(14.8)", 1e-7)
    entropy[name] = qe.entanglement_entropy(psi, d)
    if name == "uncoupled":
        h_q = []
        for q in range(2):                                                  # single-qudit Hamiltonians of Eq. (14.4)
            Mq, Yq = qe.operators(w_reg[q]), qe.operators(v_reg[q]); Rq = Mq - x_reg[q][:, None, None] * np.eye(d)
            h_q.append(0.5 * np.einsum("aij,ajk->ik", Rq, Rq) + 0.5 * np.einsum("kij,kjl->il", Yq, Yq) - np.einsum("k,kij->ij", y_reg, Yq))
        (e1, p1), (e2, p2) = qe.ground(h_q[0]), qe.ground(h_q[1])
        check(abs(w_[0] - e1 - e2 - 0.5 * y_reg @ y_reg), "uncoupled: energy = sum of the two single-qudit ground-state energies + |y|^2/2, Eq. (14.4)", 1e-12)
        check(abs(1 - abs(np.kron(p1, p2).conj() @ psi)), "uncoupled: the ground state is the product of the two single-qudit ground states", 1e-12)
c_reg = rng.normal(size=(K, d * d, d * d)) * 0.2
H2, Y2b = qe.two_body_hamiltonian(w_reg, c_reg, x_reg, y_reg); w_, v_ = np.linalg.eigh(H2); psi = v_[:, 0]
g_c = qe.two_body_gradient(c_reg, y_reg, Y2b, np.outer(psi, psi.conj())); f_c = np.zeros_like(c_reg)
for idx in np.ndindex(*c_reg.shape):
    cp, cm = c_reg.copy(), c_reg.copy(); cp[idx] += h; cm[idx] -= h
    f_c[idx] = (np.linalg.eigvalsh(qe.two_body_hamiltonian(w_reg, cp, x_reg, y_reg)[0])[0] - np.linalg.eigvalsh(qe.two_body_hamiltonian(w_reg, cm, x_reg, y_reg)[0])[0]) / (2 * h)
check(np.abs(g_c - f_c).max(), f"two-body class operators, d = {d}: all {c_reg.size} derivatives in c against finite differences, Eq. (14.6)", 1e-7)
entropy["two-body class operators"] = qe.entanglement_entropy(psi, d)
print("entanglement entropy of the ground state (at most ln 3 = 1.099): " + ", ".join(f"{k_} {s_:.3f}" for k_, s_ in entropy.items()))
assert entropy["uncoupled"] < 1e-10 and min(s_ for k_, s_ in entropy.items() if k_ != "uncoupled") > 1e-4
""")

# =============================================================================
md(r"""
## 15. Bound for separate qudits

*Paper: Sec. IV B, Eq. (30) and the argument below it.*

Let the label state a relation between the two inputs. Image $A$ is presented to the first qudit and image $B$ to the second, and there are $K=2$ labels, "same class" and "different class". Half of the pairs are of each kind. For a pair of the kind "same" the class is drawn uniformly, for a pair of the kind "different" an ordered pair of unequal classes is drawn uniformly, and the images of these classes are then drawn independently.

**Additive scores.** In the uncoupled model, Eq. (14.4), the energy of each label is $e_1(A,\mathbf y)+e_2(B,\mathbf y)+\frac12|\mathbf y|^2$ with the lowest eigenvalues $e_q$ of $\hat h_q$. The difference of the two class energies is therefore a sum of a function of the first image and a function of the second,
$$E_{\rm same}(A,B)-E_{\rm diff}(A,B)=g(A)+h(B), \tag{15.1}$$
with $g(A)=e_1(A,\mathbf y^{\rm (same)})-e_1(A,\mathbf y^{\rm (diff)})+\frac12|\mathbf y^{\rm (same)}|^2-\frac12|\mathbf y^{\rm (diff)}|^2$ and $h(B)=e_2(B,\mathbf y^{\rm (same)})-e_2(B,\mathbf y^{\rm (diff)})$. The answer is "same" if the difference is negative. The same holds for the measurement readout. The class-free Hamiltonian of the uncoupled model is a sum of two single-qudit Hamiltonians, so its ground state, if nondegenerate, is a product state, and $\hat H_k$ is a sum of single-qudit operators, whose expectation value in a product state is a sum of one term per qudit. Hence $\tilde E_{\rm same}-\tilde E_{\rm diff}$ is again of the form (15.1).

**Four pairs.** A sum of this form cannot express that two classes are equal. Take two classes $a\neq b$ and four images, $A$ and $A'$ of class $a$ and $B$ and $B'$ of class $b$. The pairs $(A,A')$ and $(B,B')$ are of the kind "same" and the pairs $(A,B')$ and $(B,A')$ of the kind "different". All four are classified correctly only if
$$g(A)+h(A')<0,\qquad g(B)+h(B')<0,\qquad g(A)+h(B')\ge0,\qquad g(B)+h(A')\ge0 . \tag{15.2}$$
The sum of the first two left-hand sides and the sum of the last two are the same quantity,
$$\big[g(A)+h(A')\big]+\big[g(B)+h(B')\big]=\big[g(A)+h(B')\big]+\big[g(B)+h(A')\big], \tag{15.3}$$
which would have to be negative and non-negative at once. At most three of the four pairs are classified correctly, for arbitrary functions $g$ and $h$.

**Balanced accuracy.** Let $\mathcal A_{\rm same}$ and $\mathcal A_{\rm diff}$ be the accuracies on the two kinds of pairs. Draw $A,A'$ independently from the images of class $a$ and $B,B'$ from those of class $b$. Then $(A,A')$ and $(B,B')$ are distributed as the pairs of the kind "same" of the classes $a$ and $b$, and $(A,B')$ and $(B,A')$ as the pairs of the kind "different" of the ordered classes $(a,b)$ and $(b,a)$. The number of correctly classified pairs among the four is at most three for every draw, so its mean is at most three. Averaging over all ordered pairs $a\neq b$, which are equally probable, every class and every ordered pair of classes appears with the same weight, and
$$2\,\mathcal A_{\rm same}+2\,\mathcal A_{\rm diff}\le3,\qquad\frac{\mathcal A_{\rm same}+\mathcal A_{\rm diff}}2\le\frac34 . \tag{15.4}$$
The value $3/4$ is reached, for classes numbered $a=0,1,\dots$, by $g(A)=-a$ and $h(B)=b-\frac12$, the answer "same" whenever the class of $A$ is not smaller than the class of $B$: all pairs of the kind "same" and half of the pairs of the kind "different" are then correct. The bound concerns the average over the distribution of the pairs.

The cell below verifies Eq. (15.3), and then finds the largest balanced accuracy of any rule of the form (15.1) by enumeration. The prediction depends only on the order of the numbers $g$ and $-h$, so all rules are covered by the orderings of these numbers. The enumeration is done for functions of the class alone with three and four classes, and for functions of the image with two classes of two images each.
""")

code(r"""
gA, gB, hA, hB = sp.symbols("g_A g_B h_A' h_B'", real=True)
verify((gA + hA) + (gB + hB) - (gA + hB) - (gB + hA), "sum of the two conditions 'same' = sum of the two conditions 'different', Eq. (15.3)")

def best_additive_rule(class_of):
    # largest balanced accuracy of 'same if g(i) + h(j) < 0' over all orderings of the values g(i) and -h(j);
    # class_of[i] is the class of image i, the images of a class are equally probable
    n = len(class_of); classes_ = sorted(set(class_of)); n_cls = len(classes_)
    size = {c_: class_of.count(c_) for c_ in classes_}
    weight_same = [[Fraction(1, n_cls * size[class_of[i]] ** 2) if class_of[i] == class_of[j] else 0 for j in range(n)] for i in range(n)]
    weight_diff = [[Fraction(1, n_cls * (n_cls - 1) * size[class_of[i]] * size[class_of[j]]) if class_of[i] != class_of[j] else 0 for j in range(n)] for i in range(n)]
    best = Fraction(0)
    for order in itertools.permutations(range(2 * n)):                      # order[i] = rank of g(i), order[n + j] = rank of -h(j)
        acc = Fraction(0)
        for i in range(n):
            for j in range(n):
                same = order[i] < order[n + j]                               # g(i) + h(j) < 0
                acc += weight_same[i][j] if same else weight_diff[i][j]
        best = max(best, acc / 2)
    return best

for class_of, text in (([0, 1, 2], "functions of the class, three classes"), ([0, 1, 2, 3], "functions of the class, four classes"),
                       ([0, 0, 1, 1], "functions of the image, two classes of two images")):
    best = best_additive_rule(class_of)
    assert best == Fraction(3, 4)
    print(f"[exact]    {text}: largest balanced accuracy over all {sp.factorial(2 * len(class_of))} orderings = {best}, Eq. (15.4)")
""")

md(r"""
**Minimum of the loss.** For $K=2$ the probability (7.1) of the answer "same" is the logistic function $\sigma(\zeta)=1/(1+e^{-\zeta})$ of $\zeta=\gamma\,[E_{\rm diff}-E_{\rm same}]$, and in the uncoupled model $\zeta(A,B)=-\gamma\,[g(A)+h(B)]$. The loss of a pair is $-\ln\sigma(\zeta)$ if the pair is of the kind "same" and $-\ln\sigma(-\zeta)$ otherwise, and the expected loss is
$$\mathcal L[\zeta]=\tfrac12\,\mathbb E_{\rm same}\big[-\ln\sigma(\zeta(A,B))\big]+\tfrac12\,\mathbb E_{\rm diff}\big[-\ln\sigma(-\zeta(A,B))\big]. \tag{15.5}$$
Both terms are convex in $\zeta$, and $\zeta$ is linear in the values of $g$ and $h$, so a stationary point is a global minimum. Consider the derivative with respect to the value of $g$ at one image $A$. In both kinds of pairs the class of the first image is uniformly distributed, so $A$ is the first image of a pair of the kind "same" and of a pair of the kind "different" with the same probability. The derivatives of the two losses with respect to $\zeta$ are $-[1-\sigma(\zeta)]$ and $\sigma(\zeta)$, which at $\zeta=0$ are $-\frac12$ and $+\frac12$ and cancel. The same holds for $h$. Hence
$$g+h=0\quad\text{is the minimum, with}\quad\mathcal L=\ln2 . \tag{15.6}$$
The two losses are strictly convex and every pair of images occurs in one of the two kinds, so the minimum is reached only there. Training the uncoupled model on the energy loss thus leads to a classifier that does not distinguish the two labels, in agreement with the accuracy of $50\%$ that the paper reports for this model (Sec. IV B), below the bound (15.4). The cell below verifies the stationarity for symbolic functions of three classes, and minimises Eq. (15.5) numerically from a random start.
""")

code(r"""
n_cls = 3; gs_ = sp.symbols(f"g0:{n_cls}", real=True); hs_ = sp.symbols(f"h0:{n_cls}", real=True); c0 = sp.Symbol("c", real=True)
sigma_ = lambda t: 1 / (1 + sp.exp(-t))
L_exp = sum(sp.Rational(1, 2 * n_cls) * -sp.log(sigma_(-gam * (gs_[a] + hs_[a]))) for a in range(n_cls)) \
      + sum(sp.Rational(1, 2 * n_cls * (n_cls - 1)) * -sp.log(sigma_(gam * (gs_[a] + hs_[b]))) for a in range(n_cls) for b in range(n_cls) if a != b)
at_zero = {**{g_: c0 for g_ in gs_}, **{h_: -c0 for h_ in hs_}}
verify(sp.Matrix([sp.diff(L_exp, v_).subs(at_zero) for v_ in gs_ + hs_]), "three classes: all derivatives of the expected loss vanish at g + h = 0, Eq. (15.6)")
verify(sp.simplify(L_exp.subs(at_zero) - sp.log(2)), "and the expected loss there is ln 2")

from scipy.optimize import minimize
rng = np.random.default_rng(15); n_cls = 5
def expected_loss(p_):
    g_, h_ = p_[:n_cls], p_[n_cls:]; zeta = -1.3 * (g_[:, None] + h_[None, :]); same = np.eye(n_cls, dtype=bool)
    return 0.5 * np.logaddexp(0, -zeta[same]).mean() + 0.5 * np.logaddexp(0, zeta[~same]).mean()
start_ = rng.normal(size=2 * n_cls) * 2
res = minimize(expected_loss, start_, method="BFGS", options={"gtol": 1e-10})
check(abs(res.fun - np.log(2)), f"five classes: minimum of the expected loss from a random start (initial value {expected_loss(start_):.3f}) = ln 2", 1e-9)
check(np.abs(res.x[:n_cls, None] + res.x[None, n_cls:]).max(), "at the minimum g(a) + h(b) = 0 for all pairs of classes", 1e-4)
check(max(0.0, np.log(2) - min(expected_loss(rng.normal(size=2 * n_cls) * s_) for s_ in np.geomspace(1e-3, 10, 400))), "no random point lies below ln 2", 1e-12)
""")

md(r"""
**Additivity in the models.** A function $D(A,B)$ is a sum $g(A)+h(B)$ if and only if its mixed second difference $D(A,B)-D(A,B')-D(A',B)+D(A',B')$ vanishes for all inputs. The cell below evaluates this difference for $D=E_{\rm same}-E_{\rm diff}$ and for $D=\tilde E_{\rm same}-\tilde E_{\rm diff}$ with random operators at $d=3$, for the uncoupled model and for the three models with an interaction.
""")

code(r"""
rng = np.random.default_rng(16); d, K, n_in = 3, 2, 4
cv2 = 2.0 * (np.eye(K) - 0.5)                                                # two equally frequent labels: same, different
w_p = [rng.normal(size=(n_in, d * d)) * 0.5 for _ in range(2)]; v_p = rng.normal(size=(2, K, d * d)) * 0.5
J_p = {(0, 1): rng.normal(size=(d * d - 1, d * d - 1)) * 0.2}; c_p = rng.normal(size=(K, d * d, d * d)) * 0.2
def score_differences(model, A, B):
    # E_same - E_diff and the same difference of the single-state energies for the inputs A, B
    if model == "two-body class operators":
        H_of_y = lambda y_: qe.two_body_hamiltonian(w_p, c_p, [A, B], y_)[0]
    else:
        H_of_y = lambda y_: qe.register_hamiltonian(w_p, v_p, [A, B], y_, J_p if model == "explicit coupling" else None, model == "induced coupling")
    E_ = [np.linalg.eigvalsh(H_of_y(cv2[k]))[0] for k in range(K)]
    psi0 = np.linalg.eigh(H_of_y(np.zeros(K)))[1][:, 0]                      # class-free state
    Et_ = [(psi0.conj() @ H_of_y(cv2[k]) @ psi0).real for k in range(K)]
    return np.array([E_[0] - E_[1], Et_[0] - Et_[1]])
inputs = rng.normal(size=(4, n_in))                                          # A, A', B, B'
for model in ("uncoupled", "induced coupling", "explicit coupling", "two-body class operators"):
    D_ = lambda i, j: score_differences(model, inputs[i], inputs[j])
    mixed = D_(0, 2) - D_(0, 3) - D_(1, 2) + D_(1, 3)
    if model == "uncoupled":
        check(np.abs(mixed).max(), "uncoupled: mixed second difference of E_same - E_diff vanishes for both readouts, Eq. (15.1)", 1e-12)
    else:
        print(f"           {model}: mixed second difference {mixed[0]:+.4f} (energy readout), {mixed[1]:+.4f} (measurement readout)")
        assert np.abs(mixed).min() > 1e-4
""")

md(r"""
**The smallest example.** The bound and its violation by an interaction can be followed on two qubits. Each qubit receives one number, $a,b\in\{+1,-1\}$, represented by the pixel operator $\hat\sigma^z$ on its qubit, and the label states whether $a=b$. There are two classes of one input each, so by Eq. (15.2) a sum of single-qubit scores classifies at most three of the four pairs. Take now the two-body class operators $\hat Y_{\rm same}=c\,\hat\sigma^z\otimes\hat\sigma^z=-\hat Y_{\rm diff}$ with $c>0$, and the class vectors $\mathbf y^{\rm (same)}=\kappa(\frac12,-\frac12)=-\mathbf y^{\rm (diff)}$ of two equally frequent labels. All operators are diagonal, and in the basis state $|s_1s_2\rangle$ with $s_q=\pm1$ the Hamiltonian (14.1) has the value $\frac12(s_1-a)^2+\frac12(s_2-b)^2+(c\,s_1s_2\mp\frac\kappa2)^2$, with the upper sign for the label "same". For $c\kappa<1$ the lowest value is that of the state $|ab\rangle$, and
$$E_{\rm same}=\Big(c\,ab-\frac\kappa2\Big)^2,\qquad E_{\rm diff}=\Big(c\,ab+\frac\kappa2\Big)^2,\qquad E_{\rm same}-E_{\rm diff}=-2c\kappa\,ab . \tag{15.7}$$
The difference is negative exactly for $a=b$, so all four pairs are classified correctly. It depends on the product $ab$ and is not a sum of a function of $a$ and a function of $b$. The number of labels does not exceed the number of levels here, so the bound of Sec. 6 is not involved.

The cell below verifies Eq. (15.7) exactly. It then trains two qubits on the four pairs with the energy loss, from random single-qubit operators, in the uncoupled model, with the explicit coupling, started at $J=0$, and with the induced coupling for three initialisations. The gradients are those of Sec. 14, evaluated from the local means of Sec. 16. This example is not in the paper. It shows in the smallest setting the behaviour that the paper reports for pairs of images: without an interaction the loss stays at $\ln2$, and with the explicit coupling the relation is learned. The induced coupling has no coefficients of its own, and whether it develops during the training depends on the initial operators.
""")

code(r"""
c_, kap_, a_s, b_s = sp.Rational(1, 4), sp.Integer(2), sp.Symbol("a"), sp.Symbol("b")
for a_val, b_val in itertools.product((1, -1), repeat=2):
    levels = {}
    for label, sign in (("same", 1), ("diff", -1)):
        levels[label] = min(sp.Rational(1, 2) * (s1 - a_val) ** 2 + sp.Rational(1, 2) * (s2 - b_val) ** 2 + (c_ * s1 * s2 - sign * kap_ / 2) ** 2
                            for s1, s2 in itertools.product((1, -1), repeat=2))
    assert levels["same"] == (c_ * a_val * b_val - kap_ / 2) ** 2 and levels["diff"] == (c_ * a_val * b_val + kap_ / 2) ** 2
    assert (levels["same"] < levels["diff"]) == (a_val == b_val)
print("[exact]    two qubits, c = 1/4, kappa = 2: E_same = (c ab - kappa/2)^2, E_diff = (c ab + kappa/2)^2, all four pairs classified correctly, Eq. (15.7)")
c_num = np.zeros((2, 4, 4)); c_num[0, 3, 3], c_num[1, 3, 3] = 0.25, -0.25         # sigma_z is the last of the four basis matrices at d = 2
sigma_z = [np.array([[0, 0, 0, 1.0]])] * 2; cv2 = 2.0 * (np.eye(2) - 0.5)
E_xor = np.array([[np.linalg.eigvalsh(qe.two_body_hamiltonian(sigma_z, c_num, [np.array([a_]), np.array([b_])], cv2[k])[0])[0] for k in range(2)]
                  for a_, b_ in itertools.product((1.0, -1.0), repeat=2)])
check(np.abs(E_xor[:, 0] - E_xor[:, 1] + 2 * 0.25 * 2 * np.array([1, -1, -1, 1])).max(), "the same from the two-qudit Hamiltonian of qudit_ebm.py: E_same - E_diff = -2 c kappa ab", 1e-12)

pairs_ab = [(a_, b_) for a_ in (1.0, -1.0) for b_ in (1.0, -1.0)]; truth_ab = [0 if a_ == b_ else 1 for a_, b_ in pairs_ab]
def train_two_qubits(model, seed=0, steps=300):
    r_ = np.random.default_rng(seed); induced = model == "induced coupling"; explicit = model == "explicit coupling"
    start = [r_.normal(size=(1, 4)) * 0.5, r_.normal(size=(1, 4)) * 0.5, r_.normal(size=(2, 2, 4)) * 0.5, np.zeros((3, 3)), np.array(0.0)]
    def energies_and_gradients(params):
        w0, w1, v_, Jm, lng_ = params; out = []
        for a_, b_ in pairs_ab:
            x_ = [np.array([a_]), np.array([b_])]; row = []
            for k in range(2):
                E_, psi = qe.ground(qe.register_hamiltonian([w0, w1], v_, x_, cv2[k], {(0, 1): Jm} if explicit else None, induced))
                b_loc, C_loc = qe.local_means(psi, 2, 2)
                row.append((E_, qe.register_gradient_local([w0, w1], v_, x_, cv2[k], b_loc, C_loc, induced)))
            out.append(row)
        return out
    def loss_gradient(params, step):
        gamma_ = np.exp(params[4]); grads = [np.zeros_like(p_) for p_ in params]; loss = 0.0
        for row, k_true in zip(energies_and_gradients(params), truth_ab):
            E_ = np.array([r[0] for r in row]); u_ = -gamma_ * E_; p_ = np.exp(u_ - u_.max()); p_ /= p_.sum(); loss -= np.log(p_[k_true]) / 4
            for k in range(2):
                weight = gamma_ * ((k == k_true) - p_[k]) / 4; gw, gv, gJ = row[k][1]                # Eq. (7.3)
                grads[0] += weight * gw[0]; grads[1] += weight * gw[1]; grads[2] += weight * gv; grads[4] += weight * E_[k]
                if explicit: grads[3] += weight * gJ[0, 1]
        return loss, grads
    params, history = qe.adam(loss_gradient, start, steps, lr=3e-2, lr_end=3e-3)
    gaps = np.array([row[0][0] - row[1][0] for row in energies_and_gradients(params)])       # E_same - E_diff for the four pairs
    return history, gaps, params

t_start = time.time()
print(f"ln 2 = {np.log(2):.6f};  E_same - E_diff is listed for (a, b) = ++, +-, -+, --")
for model, seed in (("uncoupled", 0), ("explicit coupling", 0), ("induced coupling", 0), ("induced coupling", 1), ("induced coupling", 2)):
    history, gaps, params = train_two_qubits(model, seed)
    correct = int(sum((g_ < 0) == (k_ == 0) for g_, k_ in zip(gaps, truth_ab)))
    print(f"{model:18s} seed {seed}: loss {history[0]:.4f} -> {history[-1]:.6f};  E_same - E_diff = "
          + " ".join(f"{g_:+.3f}" for g_ in gaps) + (f";  {correct} of 4 pairs correct" if model != "uncoupled" else ""))
    if model == "uncoupled":
        check(abs(history[-1] - np.log(2)), "uncoupled: the loss converges to ln 2, Eq. (15.6)", 1e-6)
        check(np.abs(gaps).max(), "uncoupled: the two class energies coincide for all four pairs, g + h = 0", 1e-3)
    if model == "explicit coupling":
        assert history[-1] < 0.05
        check(float(4 - correct), "explicit coupling: all four pairs classified correctly, one more than Eq. (15.2) allows without an interaction", 0.5)
print(f"training time {time.time() - t_start:.0f} s")
""")

# =============================================================================
md(r"""
## 16. Gradient for a register of several qudits from local measurements

*Paper: Sec. IV A (last paragraph). The derivation for a register is given only here.*

The derivatives of Sec. 14 keep their form for any number of qudits. Consider a register of $Q$ qudits of $d$ levels, and write $\hat\Lambda^{(q)}_\mu$ for the matrix $\hat\Lambda_\mu$ acting on qudit $q$ and the identity on the others. The pixel operators act on one qudit, $\hat X^{(q)}_p=\sum_\mu w^{(q)}_{p,\mu}\hat\Lambda^{(q)}_\mu$, and the class operators are sums over the qudits, $\hat Y_{k'}=\sum_q\hat Y^{(q)}_{k'}$ with $\hat Y^{(q)}_{k'}=\sum_\mu v^{(q)}_{k',\mu}\hat\Lambda^{(q)}_\mu$. The Hamiltonian is Eq. (14.1) with the sum over all qudits. The square of the class term contains the products $\hat Y^{(q)}_{k'}\hat Y^{(q')}_{k'}$ for every pair of qudits, the induced coupling, and one can add the explicit interaction $\sum_{q<q'}\sum_{\mu,\nu\ge1}J^{(qq')}_{\mu\nu}\hat\Lambda^{(q)}_\mu\hat\Lambda^{(q')}_\nu$. Every term acts on at most two qudits.

**Local means and correlators.** For the ground state $|\psi_k\rangle$ of a given input and candidate label define
$$b^{(q)}_\mu=\langle\psi_k|\hat\Lambda^{(q)}_\mu|\psi_k\rangle,\qquad C^{(qq')}_{\mu\nu}=\langle\psi_k|\hat\Lambda^{(q)}_\mu\hat\Lambda^{(q')}_\nu|\psi_k\rangle, \tag{16.1}$$
with $b^{(q)}_0=1$, $C^{(qq')}_{\mu0}=b^{(q)}_\mu$ and $C^{(qq')}_{0\nu}=b^{(q')}_\nu$. The symmetrised product of two basis matrices of the same qudit is again a combination of the basis matrices. Its coefficients follow from the orthogonality of the basis under the trace,
$$\tfrac12\{\hat\Lambda_\alpha,\hat\Lambda_\mu\}=\sum_{\lambda=0}^{d^2-1}D_{\alpha\mu\lambda}\hat\Lambda_\lambda,\qquad D_{\alpha\mu\lambda}=\frac{\mathrm{Tr}\big(\tfrac12\{\hat\Lambda_\alpha,\hat\Lambda_\mu\}\hat\Lambda_\lambda\big)}{\mathrm{Tr}\,\hat\Lambda_\lambda^2}, \tag{16.2}$$
where the denominator is $d$ for $\lambda=0$ and $2$ otherwise.

**Derivatives.** For a pixel coefficient, Eq. (14.6) with $\hat\Gamma=\hat\Lambda^{(q)}_\mu$ reads $\partial E_k/\partial w^{(q)}_{p,\mu}=\langle\frac12\{\hat X^{(q)}_p-x^{(q)}_p\mathbb 1,\hat\Lambda^{(q)}_\mu\}\rangle$. Expanding $\hat X^{(q)}_p$ and using Eq. (16.2),
$$\frac{\partial E_k}{\partial w^{(q)}_{p,\mu}}=\sum_{\alpha,\lambda}w^{(q)}_{p,\alpha}D_{\alpha\mu\lambda}\,b^{(q)}_\lambda-x^{(q)}_p\,b^{(q)}_\mu . \tag{16.3}$$
For a class coefficient the operator in the anticommutator is $\sum_{q'}\hat Y^{(q')}_{k'}-y^{(k)}_{k'}\mathbb 1$. The part on the same qudit gives the same two terms as before. The parts on the other qudits commute with $\hat\Lambda^{(q)}_\mu$, so their anticommutator is the product $\hat\Lambda^{(q)}_\mu\hat Y^{(q')}_{k'}$, whose mean is a combination of correlators,
$$\frac{\partial E_k}{\partial v^{(q)}_{k',\mu}}=\sum_{\alpha,\lambda}v^{(q)}_{k',\alpha}D_{\alpha\mu\lambda}\,b^{(q)}_\lambda-y^{(k)}_{k'}\,b^{(q)}_\mu+\sum_{q'\neq q}\sum_{\nu=0}^{d^2-1}v^{(q')}_{k',\nu}\,C^{(qq')}_{\mu\nu} . \tag{16.4}$$
The last term comes from the products $\hat Y^{(q)}_{k'}\hat Y^{(q')}_{k'}$. It is present for the induced coupling and absent when these products are removed, in the uncoupled model and with the explicit coupling alone, where the second term of Eq. (14.7) cancels it. Finally
$$\frac{\partial E_k}{\partial J^{(qq')}_{\mu\nu}}=C^{(qq')}_{\mu\nu} . \tag{16.5}$$
The energy $E_k$ is a linear combination of the same numbers, because every term of the Hamiltonian acts on at most two qudits. The whole gradient of the loss therefore follows from the one-qudit and two-qudit reduced states of the ground states, that is, from
$$Q\,(d^2-1)+\tfrac12Q(Q-1)\,(d^2-1)^2 \tag{16.6}$$
real numbers per ground state. With $n=d^2-1$ the binomial expansion $d^{2Q}-1=(1+n)^Q-1=Qn+\frac12Q(Q-1)n^2+\sum_{j\ge3}\binom Qjn^j$ shows that for $Q=2$ this is the number $d^4-1$ of real parameters of a two-qudit density matrix, whereas for $Q\ge3$ it is smaller than the number $d^{2Q}-1$ of the register.
""")

code(r"""
for d in (2, 3):
    L = gell_mann_sym(d); n_b = d * d; D_num = qe.symmetrised_products(d); worst = 0
    residual = sp.zeros(d, d)
    for al in range(n_b):
        for mu in range(n_b):
            sym_prod = anti(L[al], L[mu]) / 2
            D_row = [sp.nsimplify((sym_prod * L[lam]).trace() / (L[lam] * L[lam]).trace()) for lam in range(n_b)]
            residual += (sym_prod - sum((D_row[lam] * L[lam] for lam in range(n_b)), sp.zeros(d, d))).applyfunc(sp.expand).applyfunc(sp.Abs)
            worst = max(worst, max(abs(complex(D_row[lam]) - D_num[al, mu, lam]) for lam in range(n_b)))
    verify(residual, f"d = {d}: (1/2){{Lambda_alpha, Lambda_mu}} = sum_lambda D Lambda_lambda for all {n_b * n_b} pairs, Eq. (16.2)")
    assert worst < 1e-14
dsym, nsym = sp.Symbol("d", positive=True), sp.Symbol("n", positive=True)
count = lambda Q_: Q_ * nsym + sp.Rational(Q_ * (Q_ - 1), 2) * nsym ** 2
verify(sp.expand(count(2).subs(nsym, dsym ** 2 - 1) - (dsym ** 4 - 1)), "Q = 2: 2(d^2 - 1) + (d^2 - 1)^2 = d^4 - 1, Eq. (16.6)")
for Q_ in (3, 4, 5, 6):
    verify(sp.expand((1 + nsym) ** Q_ - 1 - count(Q_) - sum(sp.binomial(Q_, j) * nsym ** j for j in range(3, Q_ + 1))),
           f"Q = {Q_}: d^(2Q) - 1 exceeds the count (16.6) by sum_(j >= 3) binomial(Q, j) (d^2 - 1)^j > 0")
print(f"numbers per ground state at d = 8: Q = 2: {2 * 63 + 63 ** 2} of {8 ** 4 - 1};  Q = 4: {4 * 63 + 6 * 63 ** 2} of {8 ** 8 - 1}")
""")

md(r"""
**Measurement settings.** The numbers (16.1) are obtained when all qudits are measured at the same time, each in one of the $M=2d-1$ single-qudit bases of Sec. 8. Every matrix $\hat\Lambda_\mu$ is diagonal in one of these bases: the diagonal matrices in the computational basis, and the symmetric and antisymmetric matrices of a pair of levels in the two bases that contain the outcomes (8.3) of this pair, by Eq. (8.6). A setting in which qudit $q$ is measured in the basis $a_q$ gives, through the joint outcome probabilities of the qudits $q$ and $q'$, the correlators of all matrices that are diagonal in $a_q$ and in $a_{q'}$: the correlator is the mean of the product of the two eigenvalues. All correlators of all pairs of qudits are obtained if every pair of bases occurs on every pair of qudits.

For two qudits these are all $M^2$ pairs of bases, $11^2=121$ joint settings for $d=6$ and $15^2=225$ for $d=8$. For more qudits $M^2$ settings can still suffice. Number the bases and the qudits from zero, and for $s,t=0,\dots,M-1$ measure qudit $q$ in the basis
$$a_q=(s+q\,t)\bmod M . \tag{16.7}$$
For two qudits $q<q'$ and two prescribed bases $\alpha,\beta$ the conditions $a_q=\alpha$ and $a_{q'}=\beta$ require $(q'-q)\,t\equiv\beta-\alpha$ modulo $M$, and then fix $s$. This has exactly one solution if $q'-q$ has an inverse modulo $M$, which holds for all pairs of qudits if $Q$ does not exceed the smallest prime factor of $M$. If $M$ is prime, $M^2$ settings thus serve every $Q\le M$: for $d=6$, $121$ settings for up to eleven qudits, against $11^Q$ combinations of the single-qudit bases. For $d=8$, $M=15$ is not prime and the construction covers all pairs only for $Q\le3$. With $S$ shots per setting the number of state preparations (13.2) becomes
$$N_{\rm prep}=T\,B\,K\,M^2\,S . \tag{16.8}$$

The cell below checks the coverage by enumeration. It then takes three coupled qubits, for which $M=3$ is prime, and obtains the full gradient from the joint outcome probabilities of the nine settings (16.7), where all combinations of bases would be $27$. The same is done for two qudits of four levels with the $49$ pairs of bases.
""")

code(r"""
def covers_all_pairs(M_, Q_):
    settings = [tuple((s_ + q * t_) % M_ for q in range(Q_)) for s_ in range(M_) for t_ in range(M_)]
    return all(len({(st[q], st[p]) for st in settings}) == M_ * M_ for q in range(Q_) for p in range(q + 1, Q_))
assert all(covers_all_pairs(11, Q_) for Q_ in range(2, 12)) and not covers_all_pairs(11, 12)
print("[exact]    d = 6, M = 11: the 121 settings (16.7) contain every pair of bases on every pair of qudits for Q = 2, ..., 11, and not for Q = 12")
assert covers_all_pairs(15, 2) and covers_all_pairs(15, 3) and not covers_all_pairs(15, 4)
print("[exact]    d = 8, M = 15: the 225 settings cover all pairs for Q = 2 and 3, and not for Q = 4")
bases6, pairings6 = qe.pair_bases(6); index6, _ = qe.generator_readout(6)
assert len(bases6) == 11 and sorted(np.bincount(index6).tolist()) == sorted([5] + [3] * 10)
print("[exact]    d = 6: each of the 35 Gell-Mann matrices is diagonal in one of the 11 bases (5 in the computational basis, 3 in each of the others)")
T_, B_, Kc = 4000, 250, 10
print(f"two qudits, d = 8, S = 10 shots per setting, K = {Kc}: N_prep = T B K M^2 S = {T_ * B_ * Kc * 15 ** 2 * 10:.2e}, Eq. (16.8)")

def register_check(Q, d, N_q, K, seed):
    r_ = np.random.default_rng(seed); h = 1e-6
    w_ = [r_.normal(size=(n, d * d)) * 0.5 for n in N_q]; v_ = r_.normal(size=(Q, K, d * d)) * 0.5
    x_ = [r_.normal(size=n) for n in N_q]; y_ = r_.normal(size=K)
    J_ = {(q, p): r_.normal(size=(d * d - 1, d * d - 1)) * 0.2 for q in range(Q) for p in range(q + 1, Q)}
    E_ = lambda w2, v2, J2: np.linalg.eigvalsh(qe.register_hamiltonian(w2, v2, x_, y_, J2))[0]
    ev, vec = np.linalg.eigh(qe.register_hamiltonian(w_, v_, x_, y_, J_)); psi = vec[:, 0]
    bases, _ = qe.pair_bases(d); M_ = len(bases)
    settings = [tuple((s_ + q * t_) % M_ for q in range(Q)) for s_ in range(M_) for t_ in range(M_)]
    probabilities = [qe.register_born(psi, st, bases) for st in settings]         # all that leaves the simulator
    b_, C_ = qe.local_means_from_settings(probabilities, settings, d)
    b_ex, C_ex = qe.local_means(psi, d, Q)
    check(max(np.abs(b_ - b_ex).max(), max(np.abs(C_[key] - C_ex[key]).max() for key in C_)),
          f"Q = {Q}, d = {d}: means and correlators (16.1) from the joint probabilities of {len(settings)} settings (all combinations: {M_ ** Q})", 1e-12)
    check(abs(qe.register_energy_local(w_, v_, x_, y_, b_, C_, J_) - ev[0]), "the energy as a linear combination of these means and correlators", 1e-11)
    gw, gv, gJ = qe.register_gradient_local(w_, v_, x_, y_, b_, C_)
    worst = 0.0
    for q in range(Q):
        for idx in np.ndindex(*w_[q].shape):
            wp = [u_.copy() for u_ in w_]; wm = [u_.copy() for u_ in w_]; wp[q][idx] += h; wm[q][idx] -= h
            worst = max(worst, abs((E_(wp, v_, J_) - E_(wm, v_, J_)) / (2 * h) - gw[q][idx]))
    for idx in np.ndindex(*v_.shape):
        vp, vm = v_.copy(), v_.copy(); vp[idx] += h; vm[idx] -= h
        worst = max(worst, abs((E_(w_, vp, J_) - E_(w_, vm, J_)) / (2 * h) - gv[idx]))
    for key in J_:
        for idx in np.ndindex(*J_[key].shape):
            Jp = {k_: u_.copy() for k_, u_ in J_.items()}; Jm = {k_: u_.copy() for k_, u_ in J_.items()}; Jp[key][idx] += h; Jm[key][idx] -= h
            worst = max(worst, abs((E_(w_, v_, Jp) - E_(w_, v_, Jm)) / (2 * h) - gJ[key][idx]))
    n_coeff = sum(u_.size for u_ in w_) + v_.size + sum(u_.size for u_ in J_.values())
    check(worst, f"all {n_coeff} derivatives of the energy, Eqs. (16.3)-(16.5), from these settings against finite differences", 1e-7)
    full = qe.register_gradient(w_, v_, x_, y_, np.outer(psi, psi.conj()), J_)
    check(max(max(np.abs(a_ - c_).max() for a_, c_ in zip(gw, full[0])), np.abs(gv - full[1]).max(), max(np.abs(gJ[key] - full[2][key]).max() for key in gJ)),
          "and against the traces with the full projector, Eqs. (14.6)-(14.8)", 1e-11)

register_check(Q=3, d=2, N_q=(3, 2, 4), K=2, seed=16)
register_check(Q=2, d=4, N_q=(3, 2), K=2, seed=17)
""")

# =============================================================================
md(r"""
## 17. A classifier trained from start to finish

*Paper: Secs. II E, II F and III, on a smaller data set.*

This section runs the whole protocol on the 8×8 handwritten digits distributed with scikit-learn (1797 images, ten classes), with a qudit of `D_SMALL` levels. The ten classes exceed the four levels. The first 1300 images are used for training and the remaining 497 for testing. Intensities are divided by their maximum, 16, and the mean training image is subtracted. The initial coefficients are independent Gaussian random numbers with zero mean and standard deviation $\varsigma/\sqrt{2d}$ for the Gell-Mann matrices and $\varsigma/d$ for the identity, where $\varsigma$ is the standard deviation of the entries of the joint training vectors, and $\gamma=1$, $\kappa=2$.

At every update the ground states of the $B\times K$ candidate Hamiltonians are obtained by diagonalisation, which simulates state preparation. Their Born probabilities in the $2d-1$ bases of Sec. 8 are then the only information passed on. The projectors are reconstructed with Eq. (8.5), and the loss and its gradient follow from Eqs. (7.8)–(7.10). The first cell checks this gradient against finite differences on the initial operators.
""")

code(r"""
from sklearn.datasets import load_digits
digits = load_digits(); rng = np.random.default_rng(0)
images = digits.data / 16.0; labels = digits.target.astype(int)
n_train = 1300; mean_image = images[:n_train].mean(0)
x_train, y_train, x_test, y_test = images[:n_train] - mean_image, labels[:n_train], images[n_train:] - mean_image, labels[n_train:]
d, K, n_pix, kappa_n = D_SMALL, 10, 64, 2.0
cv, f = qe.class_vectors(y_train, K, kappa_n)
sigma = np.concatenate([x_train, cv[y_train]], axis=1).std()
def initial_coefficients(seed):
    # independent Gaussian coefficients, drawn as the coefficients of the Hermitian matrix (P + P^T)/2 + i (Q - Q^T)/2
    r = np.random.default_rng(seed)
    P = r.normal(size=(n_pix + K, d, d)) * sigma / np.sqrt(d); Q = r.normal(size=(n_pix + K, d, d)) * sigma / np.sqrt(d)
    return qe.coefficients((P + P.swapaxes(1, 2)) / 2 + 1j * (Q - Q.swapaxes(1, 2)) / 2)
bases, pairings = qe.pair_bases(d)

def energy_gradient(params, xb, yb, shots=None, shot_rng=None):
    # loss and gradient from Born probabilities (shots=None) or from multinomial counts with projection
    theta_, lng_ = params; Zc = qe.operators(theta_)
    _, psi = qe.ground(qe.hamiltonian(Zc, qe.joint(xb, cv)))                 # simulated state preparation
    q = qe.born(psi, bases)                                                   # all that leaves the simulator
    if shots is not None: q = shot_rng.multinomial(shots, q) / shots
    Pi = qe.reconstruct(q, pairings, project=shots is not None)
    loss, g_theta, g_lng = qe.loss_and_gradient(Zc, cv, np.exp(lng_), xb, yb, Pi)
    return loss, [g_theta, np.array(g_lng)]

theta0 = initial_coefficients(0); batch = rng.choice(n_train, 20, replace=False); h = 1e-6
loss0, (g0, g0_lng) = energy_gradient([theta0, np.array(0.0)], x_train[batch], y_train[batch])
worst = 0.0
for a_, mu in zip(rng.integers(0, n_pix + K, 40), rng.integers(0, d * d, 40)):
    tp, tm = theta0.copy(), theta0.copy(); tp[a_, mu] += h; tm[a_, mu] -= h
    fd = (qe.energy_loss(qe.operators(tp), cv, 1.0, x_train[batch], y_train[batch]) - qe.energy_loss(qe.operators(tm), cv, 1.0, x_train[batch], y_train[batch])) / (2 * h)
    worst = max(worst, abs(fd - g0[a_, mu]))
check(worst, f"digits, d = {d}: gradient from Born probabilities in {len(bases)} bases against finite differences, 40 random coefficients", 1e-7)
print(f"{n_pix + K} operators, {(n_pix + K) * d * d + 1} trained numbers, {n_train} training and {len(x_test)} test images, class frequencies between {f.min():.3f} and {f.max():.3f}")
""")

md(r"""
The measurement classifier is trained on $\mathcal L_{\rm meas}$ of Eq. (9.9) with the gradient (10.4)–(10.5), which needs the response of the class-free state. The next cell implements it and checks it against finite differences.
""")

code(r"""
G_np = qe.gell_mann(d)
def measurement_loss(theta_, lng_, xb, yb):
    out = qe.evaluate(qe.operators(theta_), cv, xb); u = -np.exp(lng_) * out["Etilde"]
    logp = u - u.max(1, keepdims=True) - np.log(np.exp(u - u.max(1, keepdims=True)).sum(1, keepdims=True))
    return -logp[np.arange(len(xb)), yb].mean()

def measurement_gradient(params, xb, yb):
    theta_, lng_ = params; Zc = qe.operators(theta_); gamma_ = np.exp(lng_); n = len(xb)
    z0 = np.concatenate([xb, np.zeros((n, K))], axis=1)
    w, v = np.linalg.eigh(qe.hamiltonian(Zc, z0)); psi = v[:, :, 0]
    ybar = np.einsum("ni,kij,nj->nk", psi.conj(), Zc[n_pix:], psi).real
    score = gamma_ * kappa_n * (ybar + kappa_n * f)                                         # -gamma Etilde up to a constant, Eq. (9.9)
    logp = score - score.max(1, keepdims=True) - np.log(np.exp(score - score.max(1, keepdims=True)).sum(1, keepdims=True))
    c = -gamma_ * kappa_n * (np.eye(K)[yb] - np.exp(logp)) / n                              # dL/dybar_k, per image
    source = np.einsum("nk,kij,nj->ni", c, Zc[n_pix:], psi)                                  # sum_k c_k Y_k |psi>
    amp = np.einsum("nim,ni->nm", v[:, :, 1:].conj(), source) / (w[:, :1] - w[:, 1:])        # reduced resolvent, Eq. (10.4)
    phi = np.einsum("nim,nm->ni", v[:, :, 1:], amp)
    T = psi[:, :, None] * phi[:, None, :].conj()                                             # |psi><phi| per image
    Tsum = T.sum(0); Tz = np.einsum("na,nij->aij", z0, T)
    A = Tsum @ Zc + Zc @ Tsum - 2 * Tz                                                       # sum_n (T Q_a + Q_a T), Eq. (10.5)
    A = 0.5 * (A + A.conj().swapaxes(1, 2))
    Pi = psi[:, :, None] * psi[:, None, :].conj()
    A[n_pix:] += np.einsum("nk,nij->kij", c, Pi)                                             # explicit dependence of Y_k
    g_theta = np.einsum("aij,mji->am", A, G_np).real
    g_lng = float((c * (ybar + kappa_n * f)).sum())                                          # d/d ln gamma of the scores
    return -logp[np.arange(n), yb].mean(), [g_theta, np.array(g_lng)]

loss_m, (gm, gm_lng) = measurement_gradient([theta0, np.array(0.0)], x_train[batch], y_train[batch])
check(abs(loss_m - measurement_loss(theta0, 0.0, x_train[batch], y_train[batch])), "measurement loss from scores = loss from single-state energies", 1e-12)
worst = 0.0
for a_, mu in zip(np.r_[rng.integers(0, n_pix, 30), rng.integers(n_pix, n_pix + K, 20)], rng.integers(0, d * d, 50)):
    tp, tm = theta0.copy(), theta0.copy(); tp[a_, mu] += h; tm[a_, mu] -= h
    fd = (measurement_loss(tp, 0.0, x_train[batch], y_train[batch]) - measurement_loss(tm, 0.0, x_train[batch], y_train[batch])) / (2 * h)
    worst = max(worst, abs(fd - gm[a_, mu]))
check(worst, "gradient of the measurement loss with the state response, Eq. (10.5), against finite differences, 50 coefficients", 1e-7)
fd = (measurement_loss(theta0, h, x_train[batch], y_train[batch]) - measurement_loss(theta0, -h, x_train[batch], y_train[batch])) / (2 * h)
check(abs(fd - gm_lng), "its derivative in ln gamma against finite differences", 1e-7)
""")

md(r"""
Both classifiers are now trained with Adam and a cosine learning-rate schedule, from the same initial operators and with the same minibatches. The energy classifier is also trained with finite numbers of shots per basis, where the projector is replaced by the leading eigenvector of the reconstruction from multinomial counts. All test predictions use exact energies and expectation values, so sampling noise enters only through training.
""")

code(r"""
def train(gradient, seed, **kw):
    batch_rng = np.random.default_rng(seed)
    order = [batch_rng.choice(n_train, BATCH, replace=False) for _ in range(STEPS)]
    fn = lambda params, step: gradient(params, x_train[order[step]], y_train[order[step]], **kw)
    (theta_, lng_), history = qe.adam(fn, [initial_coefficients(seed), np.array(0.0)], STEPS)
    return qe.operators(theta_), float(np.exp(lng_)), history

def accuracies(Zc):
    out = qe.evaluate(Zc, cv, x_test)
    return 100 * np.mean(out["energy"] == y_test), 100 * np.mean(out["measurement"] == y_test), out

t_start = time.time(); results = {}
Z_en, gamma_en, hist_en = train(energy_gradient, 0); results["energy loss, exact Born probabilities"] = accuracies(Z_en)
Z_me, gamma_me, hist_me = train(measurement_gradient, 0); results["measurement loss"] = accuracies(Z_me)
shot_runs = {}
for S_ in (1, 10, 100):
    Z_s, _, hist_s = train(energy_gradient, 0, shots=S_, shot_rng=np.random.default_rng(100 + S_))
    results[f"energy loss, {S_} shots per basis"] = accuracies(Z_s); shot_runs[S_] = hist_s
print(f"training time {time.time() - t_start:.0f} s;  gamma = {gamma_en:.2f} (energy), {gamma_me:.2f} (measurement)\n")
print(f"{'training':42s} energy readout   measurement readout   readouts differ on")
for name, (a_en, a_me, out) in results.items():
    print(f"{name:42s} {a_en:8.2f}%        {a_me:8.2f}%            {int((out['energy'] != out['measurement']).sum()):4d} of {len(y_test)}")
fig, ax = plt.subplots(figsize=(6.2, 3.8)); smooth = lambda v: np.convolve(v, np.ones(20) / 20, mode="valid")
ax.semilogy(smooth(hist_en), color=PALETTE[0], lw=2, label="energy loss, exact probabilities")
ax.semilogy(smooth(hist_me), color=PALETTE[1], lw=2, label="measurement loss")
for i, S_ in enumerate((1, 10, 100)):
    ax.semilogy(smooth(shot_runs[S_]), color=PALETTE[2 + i], lw=1.3, ls="--", label=f"energy loss, {S_} shots per basis")
ax.set_xlabel("update"); ax.set_ylabel("minibatch loss (running mean)"); ax.legend(frameon=False, fontsize=9)
plt.tight_layout()
if SAVE_FIGS: plt.savefig("figures/digits_training.pdf")
plt.show()
""")

md(r"""
The test set has 497 images, so one image is 0.2 percentage points and differences of a few images between the two readouts, or between the two losses, are within the statistical uncertainty of this small example. The comparison of the readouts in the paper uses 10 000 test images and three initialisations (Sec. 18).
""")

md(r"""
With the operators trained on the class energies, the next cell looks at the images on which the two readouts differ. For each candidate the energy can fall from $\tilde E_k$ in the class-free state to $E_k$ in its own ground state, and the prediction changes when condition (9.6) holds. The figure shows the first test image that only the energy readout classifies correctly, in the manner of Fig. 3 of the paper.
""")

code(r"""
out = results["energy loss, exact Born probabilities"][2]; en, me = out["energy"], out["measurement"]
corrected = (en == y_test) & (me != y_test); spoiled = (en != y_test) & (me == y_test)
print(f"energy-trained operators: the change of state corrects {int(corrected.sum())} test images and spoils {int(spoiled.sum())}")
rows_ = np.arange(len(y_test)); gap_meas = out["Etilde"] - out["Etilde"][rows_, me][:, None]; dl = out["lowering"] - out["lowering"][rows_, me][:, None]
assert ((dl > gap_meas).any(1) == (en != me)).all()
print("[exact]    condition (9.6) holds for some competing class on exactly the images where the readouts differ")
if corrected.any():
    i = int(np.flatnonzero(corrected)[0]); base = out["E"][i].min()
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [1, 3.2]})
    ax[0].imshow(x_test[i].reshape(8, 8) + mean_image.reshape(8, 8), cmap="gray"); ax[0].set_axis_off(); ax[0].set_title(f"true class {y_test[i]}", fontsize=12)
    for k in range(K):
        ax[1].plot([k - 0.3, k + 0.3], [out["Etilde"][i, k] - base] * 2, color=PALETTE[4], lw=1.5)
        ax[1].plot([k - 0.3, k + 0.3], [out["E"][i, k] - base] * 2, color=PALETTE[0], lw=3)
        ax[1].annotate("", xy=(k, out["E"][i, k] - base), xytext=(k, out["Etilde"][i, k] - base), arrowprops=dict(arrowstyle="->", color=PALETTE[4], lw=1))
    ax[1].plot(me[i], out["Etilde"][i, me[i]] - base + 0.25, "v", color=PALETTE[1], ms=9, label="measurement readout")
    ax[1].plot(en[i], 0, "o", color=PALETTE[0], ms=8, label="energy readout")
    ax[1].set_xticks(range(K)); ax[1].set_xlabel("candidate class"); ax[1].set_ylabel("energy above the lowest $E_k$"); ax[1].legend(frameon=False, fontsize=10)
    plt.tight_layout()
    if SAVE_FIGS: plt.savefig("figures/digits_energies.pdf")
    plt.show()
""")

md(r"""
Finally the trained operators are held fixed and every test image, paired with its true class vector, follows the descent (12.2) to a stationary point. End points closer than $10^{-4}\sqrt N$ are counted as one minimum. Each minimum is assigned to the class whose vector $\mathbf y^{(k)}$ is closest to its final class vector, which by Eq. (4.10) is the class of largest $y_k+\kappa f_k$. The pixel part of a minimum is the prototype image.
""")

code(r"""
start = np.concatenate([x_test, cv[y_test]], axis=1)
ends, residual = qe.descend(Z_en, start, dt=0.2, steps=300)
minima, member = [], []
for z_ in ends:
    for i, m_ in enumerate(minima):
        if np.linalg.norm(z_ - m_) < 1e-4 * np.sqrt(n_pix + K): member.append(i); break
    else:
        minima.append(z_); member.append(len(minima) - 1)
minima, member = np.array(minima), np.array(member)
chi_max = np.array([np.linalg.eigvalsh(qe.susceptibility(Z_en, m_))[-1] for m_ in minima])
min_class = (minima[:, n_pix:] + kappa_n * f).argmax(1)
readout_at_min = qe.evaluate(Z_en, cv, minima[:, :n_pix])["energy"]
w_m, v_m = np.linalg.eigh(qe.hamiltonian(Z_en, minima)); p_m = v_m[:, :, 0]
variance = np.einsum("ni,aij,ajk,nk->n", p_m.conj(), Z_en, Z_en, p_m).real - (np.einsum("ni,aij,nj->na", p_m.conj(), Z_en, p_m).real ** 2).sum(1)
print(f"largest residual |z - zbar| = {residual:.1e};  {len(minima)} distinct minima from {len(start)} test images;  largest eigenvalue of chi over the minima = {chi_max.max():.3f}")
check(np.abs(w_m[:, 0] - 0.5 * variance).max(), "energy of every minimum = half the total operator variance, Eq. (12.4)", 1e-7)
print(f"classes of the minima: {sorted(min_class.tolist())};  energy readout of the prototype agrees with that class at {int((readout_at_min == min_class).sum())} of {len(minima)} minima")
print(f"images ending at a minimum of their true class: {100 * np.mean(min_class[member] == y_test):.1f}%")
order = np.argsort(min_class); cols = len(minima)
fig, ax = plt.subplots(1, cols, figsize=(1.15 * cols, 1.6))
for a_, i in zip(np.atleast_1d(ax), order):
    a_.imshow(minima[i, :n_pix].reshape(8, 8) + mean_image.reshape(8, 8), cmap="gray"); a_.set_axis_off(); a_.set_title(f"{min_class[i]}  ({int((member == i).sum())})", fontsize=9)
plt.tight_layout()
if SAVE_FIGS: plt.savefig("figures/digits_prototypes.pdf")
plt.show()
print("title of each panel: class of the minimum (number of test images that reach it)")
""")

# =============================================================================
md(r"""
## 18. The stored models of the paper

*Paper: Sec. III A, Fig. 2, and Appendix C 2, Table I at $d=8$.*

If the trained coefficients of the paper are available at `PAPER_DATA` and `PAPER_RUNS`, the last cell recomputes the test accuracies of both readouts at $d=8$ from the stored coefficients, with the routines of this notebook: the expansion (4.9), the Hamiltonians (5.3) and the readouts (5.5) and (9.4). The energy classifiers were trained from exact Born probabilities in double precision and the measurement classifiers by automatic differentiation in single precision. Without the files the cell reports that they are missing and the notebook ends normally.
""")

code(r"""
names = {"mnist": "mnist", "fashion": "fashion_mnist"}
def stored(dataset, loss, seed):
    if loss == "energy":
        folder = "results" if seed == 0 else "sweep/results"
        r = np.load(f"{PAPER_RUNS}/{folder}/{dataset}_d8_energy_gradients_from_exact_born_probabilities_seed{seed}_steps4000.npz")
        return np.concatenate([r["w"], r["v"]]).astype(float), r["cv"].astype(float)
    r = np.load(f"{PAPER_DATA}/results/{dataset}_d8_measurement_seed{seed}.npz")
    return np.concatenate([r["pixel_coefficients"], r["class_coefficients"]]).astype(float), r["class_vectors"].astype(float)

if os.path.exists(f"{PAPER_DATA}/data/mnist.npz") and os.path.exists(f"{PAPER_RUNS}/sweep/results"):
    print("dataset   seed   energy-trained: energy / measurement readout    measurement-trained: measurement readout")
    for dataset in names:
        D = np.load(f"{PAPER_DATA}/data/{names[dataset]}.npz")
        train_im = D["train_images"][:20000].reshape(20000, -1) / 255.0
        test_im = D["test_images"].reshape(-1, 784) / 255.0 - train_im.mean(0); truth = D["test_classes"].astype(int).ravel()
        table = []
        for seed in (0, 1, 2):
            th_e, cv_e = stored(dataset, "energy", seed); th_m, cv_m = stored(dataset, "measurement", seed)
            oe = [qe.evaluate(qe.operators(th_e), cv_e, test_im[i:i + 2000]) for i in range(0, 10000, 2000)]
            om = [qe.evaluate(qe.operators(th_m), cv_m, test_im[i:i + 2000]) for i in range(0, 10000, 2000)]
            row = (int((np.concatenate([o["energy"] for o in oe]) == truth).sum()), int((np.concatenate([o["measurement"] for o in oe]) == truth).sum()),
                   int((np.concatenate([o["measurement"] for o in om]) == truth).sum()))
            table.append(row); print(f"{dataset:8s}  {seed}      {row[0]} / {row[1]} of 10000                         {row[2]} of 10000")
        t = np.array(table).mean(0) / 100
        print(f"{dataset:8s}  mean   energy {t[0]:.2f}%, measurement readout of the same operators {t[1]:.2f}% (difference {t[0] - t[1]:.2f}),"
              f" measurement classifier {t[2]:.2f}% (difference {t[0] - t[2]:.2f})\n")
else:
    print("stored models of the paper not found at PAPER_DATA / PAPER_RUNS; this section is skipped")
""")

md(r"""
## References

1. J. J. Hopfield, Proc. Natl. Acad. Sci. U.S.A. **79**, 2554 (1982). https://doi.org/10.1073/pnas.79.8.2554
2. D. J. Amit, H. Gutfreund, and H. Sompolinsky, Phys. Rev. Lett. **55**, 1530 (1985). https://doi.org/10.1103/PhysRevLett.55.1530
3. D. O. Hebb, *The Organization of Behavior* (Wiley, 1949).
4. D. H. Ackley, G. E. Hinton, and T. J. Sejnowski, Cogn. Sci. **9**, 147 (1985). https://doi.org/10.1207/s15516709cog0901_7
5. P. Mehta, M. Bukov, C.-H. Wang, A. G. R. Day, C. Richardson, C. K. Fisher, and D. J. Schwab, Phys. Rep. **810**, 1 (2019). https://doi.org/10.1016/j.physrep.2019.03.001
6. H. Larochelle and Y. Bengio, in *Proceedings of the 25th International Conference on Machine Learning* (ACM, 2008), p. 536. https://doi.org/10.1145/1390156.1390224
7. M. H. Amin, E. Andriyash, J. Rolfe, B. Kulchytskyy, and R. Melko, Phys. Rev. X **8**, 021050 (2018). https://doi.org/10.1103/PhysRevX.8.021050
8. M. Kieferová and N. Wiebe, Phys. Rev. A **96**, 062327 (2017). https://doi.org/10.1103/PhysRevA.96.062327
9. G. Kimura, Phys. Lett. A **314**, 339 (2003). https://doi.org/10.1016/S0375-9601(03)00941-1
10. R. A. Bertlmann and P. Krammer, J. Phys. A: Math. Theor. **41**, 235303 (2008). https://doi.org/10.1088/1751-8113/41/23/235303
11. A. G. Abanov *et al.*, PRX Intelligence **1**, 023023 (2026). https://doi.org/10.1103/ygc6-k78s
12. H. C. Steinacker, J. Phys. A: Math. Theor. **54**, 055401 (2021). https://doi.org/10.1088/1751-8121/abd735
13. L. Candelori *et al.*, arXiv:2601.03235 (2026).
14. R. P. Feynman, Phys. Rev. **56**, 340 (1939). https://doi.org/10.1103/PhysRev.56.340
15. D. P. Kingma and J. Ba, arXiv:1412.6980 (2014).
16. A. Meurer *et al.*, PeerJ Comput. Sci. **3**, e103 (2017) (SymPy). https://doi.org/10.7717/peerj-cs.103
17. P. Virtanen *et al.*, Nat. Methods **17**, 261 (2020) (SciPy). https://doi.org/10.1038/s41592-019-0686-2
18. F. Pedregosa *et al.*, J. Mach. Learn. Res. **12**, 2825 (2011) (scikit-learn, digits data set).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                 "language_info": {"name": "python"}})
nbf.write(nb, "00_analytics_and_numerics.ipynb")
print(f"wrote 00_analytics_and_numerics.ipynb with {len(cells)} cells")
