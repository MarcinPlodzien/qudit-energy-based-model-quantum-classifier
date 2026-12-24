"""Train an eight-level energy classifier with four alternative gradient sources.

The image data, Adam schedule and random minibatches are shared. Only the
source of each gradient varies. Analytical expectations use the simulated
vectors directly. The Born and sampled modes only pass measurement
statistics to tomography. JAX comparisons are diagnostics outside the update.

Run from the root with python experiments/gradients/train.py --help.
"""

import os
import sys
import argparse
import time
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[1]
AUTO = "jax_automatic_differentiation"
ANALYTIC = "analytic_ground_state_expectations"
BORN = "exact_born_probabilities"
COUNTS = "sampled_measurement_counts"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mnist", "fashion"], required=True)
    parser.add_argument(
        "--gradient-source",
        choices=[AUTO, ANALYTIC, BORN, COUNTS],
        required=True,
        help="JAX derivative, explicit expectation in a known vector, tomography from probabilities or tomography from sampled frequencies.",
    )
    parser.add_argument(
        "--shots-per-basis",
        type=int,
        help="Independent draws for each basis, candidate and image. Required only for sampled counts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Paired initialisation and batches. Sampling uses a separate stream derived from the seed.",
    )
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--output-dir", type=Path, default=here / "results")
    a = parser.parse_args()
    if a.seed < 0 or a.steps < 1:
        parser.error("Use a nonnegative seed and positive steps.")
    if a.gradient_source == COUNTS:
        if not a.shots_per_basis or a.shots_per_basis < 1:
            parser.error("Set --shots-per-basis to a positive integer for sampled counts.")
    elif a.shots_per_basis is not None:
        parser.error("--shots-per-basis applies only to sampled_measurement_counts.")
    return a


if __name__ == "__main__":
    args = arguments()
os.environ.update(
    JAX_PLATFORMS="cpu",
    QUIMERAJAX_PRECISION="double",
    QUIMERAJAX_DEVICE="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="",
)
sys.path[:0] = [str(repo / "src"), str(repo / "vendor")]
import numpy as np
from qudit_classifier.datasets import load_dataset
from qudit_classifier.operators import init_parameters, operators_from_parameters
from qudit_classifier.model import get_class_vectors, energy_loss
from tomography import basis, bases, reconstruct
import jax
import jax.numpy as jnp
from scipy.special import log_softmax
import optax
import hashlib

B = 250


def hamiltonian(x, cv, params):
    """Return all B x 10 candidate Hamiltonians and 794 Hermitian operators.

    Expand the squared displacements once. A pixel position has one shared
    operator across all images, so the sum of operator squares is common.
    """
    op = operators_from_parameters(params)

    def term(z, op):
        return (
            0.5 * (op @ op).sum(0)
            - (z @ op.reshape(len(op), 64)).reshape(-1, 8, 8)
            + 0.5 * (z * z).sum(1)[:, None, None] * jnp.eye(8)
        )

    return term(x, op[:-10])[:, None] + term(cv, op[-10:])[None], op


def objective(params, cv, x, y):
    """Mean negative conditional log likelihood, differentiated only in JAX mode."""
    H, _ = hamiltonian(x, cv, params)
    E = jnp.linalg.eigvalsh(H)[..., 0]
    return -jax.nn.log_softmax(-jnp.exp(params["log_gamma"]) * E)[jnp.arange(B), y].mean()


differentiate = jax.jit(jax.value_and_grad(objective))
reference = jax.jit(jax.value_and_grad(energy_loss))


@jax.jit
def prepare(x, cv, pars):
    """Simulate ideal preparation and monitor the smallest ground-level gap."""
    H, Z = hamiltonian(x, cv, pars)
    evals, vec = jnp.linalg.eigh(H)
    return H, Z, vec[..., 0], jnp.min(evals[..., 1] - evals[..., 0])


@jax.jit
def born(v):
    """Born probabilities in shape (batch, class, basis, outcome)."""
    prob = jnp.abs(v.reshape(-1, 8) @ jnp.asarray(bases.reshape(-1, 8).T)) ** 2
    return prob.reshape(B, 10, 15, 8)


def evaluate(H, Z, g, x, y, cv, rho):
    """The known Hamiltonians and state estimates suffice. No eigenvalues or autodiff enter."""
    E = np.einsum("bkij,bkji->bk", rho, H).real
    lp = log_softmax(-g * E, axis=1)
    w = g * (np.eye(10)[y] - np.exp(lp)) / B
    # Combine the positive and negative phases before forming matrix gradients.
    # This avoids a separate (batch, class, coordinate, level, level) tensor.
    weighted = w[..., None, None] * rho
    mean = weighted.sum((0, 1))
    diag = np.vstack(
        [x.T @ weighted.sum(1).reshape(B, -1), cv.T @ weighted.sum(0).reshape(10, -1)]
    ).reshape(Z.shape)
    # The displacement z_a is a scalar for each image and candidate, so the
    # anticommutator with z_a I contributes exactly the subtracted term.
    M = 0.5 * (Z @ mean + mean @ Z) - diag
    mat = np.einsum("aij,mji->am", M, basis).real
    return -lp[np.arange(B), y].mean(), dict(w=mat[:-10], v=mat[-10:], log_gamma=np.sum(w * E))


def flat(g):
    """Use a fixed order for hashes and same-parameter gradient comparisons."""
    return np.concatenate([np.asarray(g[k]).ravel() for k in ("w", "v", "log_gamma")])


def train(a):
    """Run one paired experiment with independent minibatch and shot streams."""
    name, mode, seed, steps = a.dataset, a.gradient_source, a.seed, a.steps
    shots = a.shots_per_basis
    tag = f"_shots_per_basis{shots}" if shots else ""
    key = f"{name}_d8_energy_gradients_from_{mode}{tag}_seed{seed}_steps{steps}"
    a.output_dir.mkdir(parents=True, exist_ok=True)
    out = a.output_dir / (key + ".npz")
    if out.exists():
        raise FileExistsError(out)
    data = load_dataset(name, repo / "data", 20000, 10000)
    cv = get_class_vectors(data.train_classes, 10, 2.0)
    scale = float(np.concatenate([data.train, cv[data.train_classes]], axis=1).std())
    params = init_parameters(jax.random.PRNGKey(seed), 784, 10, 8, scale)
    initial = hashlib.sha256(flat(params).tobytes()).hexdigest()
    cv = cv.astype(float)
    adam = optax.adam(optax.cosine_decay_schedule(0.003, steps, alpha=0.05))
    state = adam.init(params)

    @jax.jit
    def apply(params, state, grad):
        updates, state = adam.update(grad, state)
        return optax.apply_updates(params, updates), state

    rng = np.random.default_rng(seed)
    shot_rng = np.random.default_rng(4186 + seed)
    start = time.monotonic()
    hist = []
    checks = []
    batches = hashlib.sha256()
    for step in range(steps):
        ind = rng.choice(20000, B, replace=False)
        batches.update(ind.tobytes())
        x = data.train[ind].astype(float)
        y = data.train_classes[ind]
        if mode == AUTO:
            loss, grad = differentiate(params, cv, x, y)
            gap = np.nan
        else:
            H, Z, v, gap = prepare(x, cv, params)
            assert gap > 0
            if mode == ANALYTIC:
                arr = np.asarray(v)
                rho = arr[..., None] * arr.conj()[..., None, :]
            else:
                p = np.asarray(born(v))
                assert abs(p.sum(-1) - 1).max() < 1e-10
                q = p if mode == BORN else shot_rng.multinomial(shots, p) / shots
                rho = reconstruct(q, mode == COUNTS)
            loss, grad = evaluate(
                np.asarray(H), np.asarray(Z), float(np.exp(params["log_gamma"])), x, y, cv, rho
            )
        assert np.isfinite(loss)
        if step % 200 == 0 or step == steps - 1:
            # Compare at the same parameters, then discard the reference.
            # Only the selected gradient is supplied to Adam.
            ref, gg = reference(params, cv, x, y)
            err = abs(flat(gg) - flat(grad))
            checks.append(
                (
                    step + 1,
                    abs(loss - float(ref)),
                    err.max(),
                    np.linalg.norm(err) / np.linalg.norm(flat(gg)),
                )
            )
            print("same-point check", checks[-1])
            if mode != COUNTS:
                assert err.max() < 1e-8
        params, state = apply(params, state, grad)
        hist.append((step + 1, float(loss), float(gap)))
        if step % 200 == 0 or step == steps - 1:
            print(key, step + 1, float(loss), round(time.monotonic() - start, 1), "seconds")

    @jax.jit
    def predict(x, pars):
        H, _ = hamiltonian(x, cv, pars)
        return jnp.linalg.eigvalsh(H)[..., 0]

    # The final readout uses exact energies for every mode. Only training
    # consumes simulated counts, keeping inference noise out of this test.
    pred = np.concatenate(
        [np.asarray(predict(xb, params)) for xb in np.split(data.test.astype(float), 40)]
    )
    correct = (pred.argmin(1) == data.test_classes).sum()
    print("test", correct, "of 10000")
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            **params,
            energies=pred,
            history=np.array(hist),
            checks=np.array(checks),
            correct=correct,
            cv=cv,
            dataset=name,
            gradient_source=mode,
            seed=seed,
            steps=steps,
            shots_per_basis=shots or 0,
            shot_seed=4186 + seed if shots else -1,
            total_sampled_preparations=(shots or 0) * 15 * 10 * B * steps,
            batch_size=B,
            initial_sha256=initial,
            batches_sha256=batches.hexdigest(),
        )


if __name__ == "__main__":
    train(args)
