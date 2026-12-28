"""Shared parts of train_halves.py and train_pairs.py: CPU settings, the log, the Adam loop and the stored files.

Import this module before NumPy: it limits BLAS to one thread and keeps JAX on the CPU. Protocol of the paper
(Appendix C 1; the choices for two qudits are listed in docs/reproduction.md): 4 000 Adam updates (Optax),
minibatches of 250, cosine learning-rate schedule from 3e-3 to 1.5e-4, ln gamma trainable from gamma = 1, energy loss with the analytic gradient of core.loss_and_grad.
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

import argparse
import time
from pathlib import Path

import numpy as np

import core

KAPPA, BATCH, LEARNING_RATE, STEPS = 2.0, 250, 3e-3, 4000


def arguments(doc, first, first_help, models):
    """Command line shared by the two trainers: FIRST D MODEL SEED [--processes] [--steps] [--output-dir]."""
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(first, help=first_help)
    parser.add_argument("d", type=int, help="number of levels of each qudit")
    parser.add_argument("model", help=models)
    parser.add_argument("seed", type=int)
    parser.add_argument("--processes", type=int, default=1,
                        help="worker processes for the ground states (Linux only above 1; results do not depend on it)")
    parser.add_argument("--steps", type=int, default=STEPS, help="number of updates (paper: 4000)")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


class Log:
    """Print every line with a time stamp and append it to the log file of the run."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w")

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


def tag(name, d, model, seed, steps):
    """File stem of a run. A run with another number of updates than 4 000 carries the suffix _T<steps>."""
    return f"run_{name}_d{d}_{model}_s{seed}" + ("" if steps == STEPS else f"_T{steps}")


def train(params, mode, steps, draw_batch, log, extra=lambda p: ""):
    """Adam on the energy loss. draw_batch(rng-free callable) returns (x1, x2, classes, cv) for one update.
    Returns the trained parameters, the loss before every update, the parameters after half of the updates and
    the training time. core.set_threads must have been called before, because JAX is imported here."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import optax

    opt = optax.adam(optax.cosine_decay_schedule(LEARNING_RATE, steps, alpha=0.05))
    pj = {k: jnp.asarray(v) for k, v in params.items()}
    state = opt.init(pj)

    @jax.jit
    def adam_step(pj, state, g):
        up, state = opt.update(g, state)
        return optax.apply_updates(pj, up), state

    hist = np.zeros(steps)
    ckpt = {}
    start = time.time()
    for step in range(steps):
        x1, x2, classes, cv = draw_batch()
        loss, g = core.loss_and_grad(params, mode, x1, x2, cv, classes)
        if not np.isfinite(loss):
            log(f"loss became {loss} at update {step}; stopping")
            raise FloatingPointError
        hist[step] = loss
        pj, state = adam_step(pj, state, {k: jnp.asarray(v) for k, v in g.items()})
        params = {k: np.array(v) for k, v in pj.items()}
        if step + 1 == steps // 2:
            ckpt = {"ckpt_" + k: v.copy() for k, v in params.items()}
            ckpt["ckpt_step"] = step + 1
        if step % 200 == 0 or step == steps - 1:
            el = time.time() - start
            log(f"update {step:5d} loss {loss:.4f} (mean of last 100: {hist[max(0, step - 99):step + 1].mean():.4f}) "
                f"gamma {float(np.exp(params['lng'])):.3f} " + extra(params)
                + f"elapsed {el:.0f} s ({el / (step + 1):.3f} s per update)")
    train_time = time.time() - start
    log(f"training finished: {train_time:.1f} s, {train_time / steps:.4f} s per update (measured)")
    return params, hist, ckpt, train_time


def header(steps):
    return (f"gradient: analytic Hellmann-Feynman (core.loss_and_grad); optimiser: optax.adam, "
            f"cosine_decay_schedule({LEARNING_RATE}, {steps}, alpha=0.05)")


def entropy_means(S, labels):
    """Mean entanglement entropy of the ground state for the true label and for the other labels."""
    true = S[np.arange(len(labels)), labels]
    other = (S.sum(1) - true) / (S.shape[1] - 1)
    return true, other
