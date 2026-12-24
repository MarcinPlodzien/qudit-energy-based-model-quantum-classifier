"""Train the energy classifier with exact Born probabilities at any plotted d.

The state-preparation simulator uses NumPy by default. Supplying the optional
compiled CPU library selects the same lowest-eigenvector solver used for the
large runs. The calculation of probabilities, reconstruction and gradient
does not depend on the solver. Checkpoints include the Adam moments.

Use --steps 2 and a fresh --output-dir for a short validation.
"""

import os
import sys
import ctypes
import argparse
import time
import hashlib
from pathlib import Path

os.environ.update(
    JAX_PLATFORMS="cpu",
    QUIMERAJAX_PRECISION="double",
    QUIMERAJAX_DEVICE="cpu",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    MKL_THREADING_LAYER="SEQUENTIAL",
    CUDA_VISIBLE_DEVICES="",
)
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from train import (
    repo,
    B,
    init_parameters,
    operators_from_parameters,
    load_dataset,
    get_class_vectors,
    flat,
    BORN,
)
import jax
import jax.numpy as jnp
import numpy as np
import optax

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", choices=("mnist", "fashion"), required=True)
parser.add_argument("--dimension", type=int, required=True, choices=(2, 3, 4, 6, 8, 16, 32))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--threads", type=int, default=2)
parser.add_argument("--steps", type=int, default=4000)
parser.add_argument(
    "--solver", type=Path, help="Optional compiled solver library. Defaults to NumPy."
)
parser.add_argument("--output-dir", type=Path, default=here / "results")
a = parser.parse_args()
if a.threads < 1 or a.steps < 1 or a.seed < 0:
    parser.error("Use positive steps and threads and a nonnegative seed.")
d = a.dimension
out = (
    a.output_dir / f"{a.dataset}_d{d}_energy_gradients_from_{BORN}_seed{a.seed}_steps{a.steps}.npz"
)
out.parent.mkdir(exist_ok=True, parents=True)
checkpoint = out.with_suffix(".resume.npz")
if out.exists():
    raise FileExistsError(out)
if a.solver:
    lib = ctypes.CDLL(str(Path(a.solver).resolve()))
    ground = lib.prepare
    ground.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_int]
    ground.restype = ctypes.c_int
data = load_dataset(a.dataset, repo / "data", 20000, 10000)
cv = get_class_vectors(data.train_classes, 10, 2.0)
scale = float(np.concatenate([data.train, cv[data.train_classes]], axis=1).std())
params = init_parameters(jax.random.PRNGKey(a.seed), 784, 10, d, scale)
cv = cv.astype(float)
adam = optax.adam(optax.cosine_decay_schedule(0.003, a.steps, alpha=0.05))
state = adam.init(params)
initial_hash = hashlib.sha256(flat(params).tobytes()).hexdigest()
rng = np.random.default_rng(a.seed)
batches = hashlib.sha256()
hist = []
checks = []
if checkpoint.exists():
    with np.load(checkpoint) as stored:
        assert str(stored["initial_sha256"]) == initial_hash
        leaves, tree = jax.tree.flatten((params, state))
        params, state = jax.tree.unflatten(
            tree, [jnp.asarray(stored[f"leaf{i}"]) for i in range(len(leaves))]
        )
        hist = stored["history"].tolist()
        checks = stored["checks"].tolist()
    print("resuming after", len(hist))


def system(p, x):
    """Form image and label terms separately for reuse across the batch."""
    Z = operators_from_parameters(p)

    def term(z, op):
        # The two real contractions have the same left factor.
        A = z @ jnp.concatenate(
            [op.real.reshape(len(op), -1), op.imag.reshape(len(op), -1)], axis=1
        )
        re, im = jnp.split(A, 2, axis=1)
        return (
            0.5 * (op @ op).sum(0)
            - (re + 1j * im).reshape(-1, d, d)
            + 0.5 * (z * z).sum(1)[:, None, None] * jnp.eye(d)
        )

    return term(x, Z[:-10]), term(jnp.asarray(cv), Z[-10:]), Z


prepare = jax.jit(system)


def objective(p, x, y):
    """Independent dense energy loss for periodic JAX checks only."""
    image, cl, _ = system(p, x)
    e = jnp.linalg.eigvalsh(image[:, None] + cl[None])[..., 0]
    return -jax.nn.log_softmax(-jnp.exp(p["log_gamma"]) * e)[jnp.arange(B), y].mean()


reference = jax.jit(jax.value_and_grad(objective))
i, j = np.triu_indices(d, 1)


@jax.jit
def probabilities(v):
    """Computational outcomes and both signs of each pairwise interference experiment."""
    vi, vj = v[..., i], v[..., j]

    def abs2(t):
        return t.real**2 + t.imag**2

    return (
        abs2(v),
        0.5 * abs2(vi + vj),
        0.5 * abs2(vi - vj),
        0.5 * abs2(vi - 1j * vj),
        0.5 * abs2(vi + 1j * vj),
    )


def reconstruct(probs):
    """Recover the projectors, including the sign fixed by the complex basis."""
    pop, rp, rm, ip, im = probs
    off = 0.5 * ((rp - rm) - 1j * (ip - im))
    rho = pop[..., None] * jnp.eye(d, dtype=jnp.complex128)
    rho = rho.at[..., i, j].set(off)
    return rho.at[..., j, i].set(off.conj())


def gradient(p, x, y, image, cl, Z, probs):
    """Return mean cross-entropy and all gradients from probabilities.

    Only the known parameters, image, labels, Hamiltonians and probabilities
    enter here. Contract candidates and examples before expanding in generators.
    The symmetric and antisymmetric generators alternate in the coefficient
    array, followed by the d-1 traceless diagonal generators.
    """
    rho = reconstruct(probs)
    energy = jnp.einsum("bkij,bji->bk", rho, image).real + jnp.einsum("bkij,kji->bk", rho, cl).real
    gamma = jnp.exp(p["log_gamma"])
    logp = jax.nn.log_softmax(-gamma * energy, axis=1)
    w = gamma * (jnp.eye(10)[y] - jnp.exp(logp)) / B
    weighted = w[..., None, None] * rho
    S = weighted.sum((0, 1))
    first = weighted.sum(1).reshape(B, -1)
    second = weighted.sum(0).reshape(10, -1)
    vec = jnp.vstack([x.T @ first.real + 1j * (x.T @ first.imag), cv.T @ second])
    M = 0.5 * (Z @ S + S @ Z) - vec.reshape(Z.shape)
    diag = jnp.diagonal(M, axis1=-2, axis2=-1).real
    # The identity coefficient has derivative Tr(M), without a factor of two.
    trace = diag.sum(1, keepdims=True)
    k = jnp.arange(1, d)
    diag_coeff = (jnp.cumsum(diag, axis=1)[:, :-1] - k * diag[:, 1:]) * jnp.sqrt(2 / (k * (k + 1)))
    off = M[:, i, j]
    grad = jnp.concatenate(
        (trace, jnp.stack([2 * off.real, -2 * off.imag], axis=-1).reshape(len(Z), -1), diag_coeff),
        axis=1,
    )
    return -logp[jnp.arange(B), y].mean(), dict(
        w=grad[:-10], v=grad[-10:], log_gamma=(w * energy).sum()
    )


@jax.jit
def update(p, state, x, y, image, cl, Z, probs):
    """Apply one Optax step using the reconstructed probabilities."""
    loss, g = gradient(p, x, y, image, cl, Z, probs)
    change, state = adam.update(g, state)
    return optax.apply_updates(p, change), state, loss, g


start = time.monotonic()
for t in range(a.steps):
    ids = rng.choice(20000, B, replace=False)
    batches.update(ids.tobytes())
    # Replay indices to restore the exact batch stream after an interruption.
    if t < len(hist):
        continue
    x = data.train[ids].astype(float)
    y = data.train_classes[ids]
    im, cl, Z = prepare(params, x)
    X, Y = np.ascontiguousarray(im), np.ascontiguousarray(cl)
    v = np.empty((B, 10, d), dtype=complex)
    assert X.dtype == Y.dtype == np.dtype(complex)
    if a.solver:
        failed = ground(B, d, X.ctypes.data, Y.ctypes.data, v.ctypes.data, a.threads)
        if failed:
            raise RuntimeError(f"Ground-state solver failed on {failed} candidates.")
    else:
        # Keep peak memory bounded on laptops and allow any CPU BLAS.
        for first in range(0, B, 25):
            block = slice(first, first + 25)
            v[block] = np.linalg.eigh(X[block, None] + Y[None])[1][..., 0]

    # The gradient receives the probabilities and known Hamiltonians.
    # The exact preparation vector stays on the simulator side.
    q = probabilities(v)
    new, state, loss, g = update(params, state, x, y, im, cl, Z, q)
    assert np.isfinite(loss)
    if t % 1000 == 0 or t == a.steps - 1:
        target, gg = reference(params, x, y)
        err = np.abs(flat(g) - flat(gg))
        checks.append(
            [
                t + 1,
                float(abs(target - loss)),
                float(err.max()),
                float(np.linalg.norm(err) / np.linalg.norm(flat(gg))),
            ]
        )
        print("JAX comparison", checks[-1])
        assert err.max() < 1e-8 and abs(target - loss) < 1e-8
    params = new
    hist.append([t + 1, float(loss)])
    if t in (0, 10, 50) or (t + 1) % 100 == 0:
        print(a.dataset, d, a.seed, t + 1, float(loss), round(time.monotonic() - start, 2))
    if (t + 1) % 250 == 0:
        leaves, _ = jax.tree.flatten((params, state))
        tmp = checkpoint.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(
                f,
                initial_sha256=initial_hash,
                history=hist,
                checks=checks,
                **{f"leaf{k}": v for k, v in enumerate(leaves)},
            )
        tmp.replace(checkpoint)
with out.open("xb") as f:
    np.savez_compressed(
        f,
        **params,
        initial_sha256=initial_hash,
        batches_sha256=batches.hexdigest(),
        history=hist,
        checks=checks,
        cv=cv,
        gradient_source=BORN,
        shots_per_basis=0,
        dataset=a.dataset,
        d=d,
        seed=a.seed,
        steps=a.steps,
        batch_size=B,
    )
checkpoint.unlink(missing_ok=True)
print("Finished", out.name)
