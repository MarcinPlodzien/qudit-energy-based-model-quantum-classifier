"""Training of the qudit classifier with Adam and a cosine learning-rate decay.

Adam (Kingma and Ba, arXiv:1412.6980) as implemented in Optax (https://github.com/google-deepmind/optax).
The parameters {w, v, log_gamma} of operators.py (the Gell-Mann expansion coefficients of the pixel operators
and of the class operators, and the positive number gamma of the class probabilities) are trained on one of the two
losses of model.py, "energy" (the cross-entropy of the energy readout) or "measurement" (the cross-entropy of the
measurement readout). Minibatches are drawn without replacement from the training set at every step by a NumPy generator seeded with `seed`, and the
same seed sets the initial operators, so two losses trained with one seed share both. The learning rate decays from
learning_rate to alpha * learning_rate. The settings of the paper are PAPER_SETTINGS.

Example
    >>> from qudit_classifier.datasets import load_dataset
    >>> from qudit_classifier.model import get_class_vectors
    >>> data = load_dataset("mnist", "data", n_train=1000, n_test=100)
    >>> class_vectors = get_class_vectors(data.train_classes, 10, kappa=2.0)
    >>> params, history, seconds = train("energy", data.train, data.train_classes, class_vectors, d=4,
    ...                                  kappa=2.0, steps=50, batch_size=100, learning_rate=3e-3, seed=0)
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .model import loss_function
from .operators import init_parameters

PAPER_SETTINGS = dict(
    n_train=20000, n_test=2000, kappa=2.0, steps=4000, batch_size=250, learning_rate=3e-3
)
"""Settings of the original reference runs: the first images of each split, kappa = 2, and the Adam schedule."""
DIMENSIONS = (2, 3, 4, 6, 8, 16, 32, 64)
"""Qudit dimensions of the reference sweep (both losses, seed 0)."""
COMPARISON_DIMENSION, COMPARISON_SEEDS = 8, (0, 1, 2)
"""Dimension and seeds at which both losses are trained and compared."""


def train(
    loss,
    images,
    classes,
    class_vectors,
    d,
    kappa,
    steps,
    batch_size,
    learning_rate,
    seed,
    alpha=0.05,
    log_every=100,
    verbose=True,
):
    """Minimise the loss "energy" or "measurement" on the training images x (n, L^2) with their integer classes (n,);
    class_vectors (K, K) holds the class vectors y^(k) = kappa (e_k - f) as rows.

    The initial coefficients are independent Gaussian random numbers whose scale is the standard deviation of the
    entries of the joint training vectors z = [x, y^(k)] (operators.init_parameters), and gamma starts at 1.
    Returns the parameters, the loss history array [(step, loss)] and the wall time in seconds.
    """
    num_pixels = images.shape[1]
    loss_of, name = loss_function(loss), loss
    scale = float(np.concatenate([images, class_vectors[classes]], axis=1).std())
    params = init_parameters(jax.random.PRNGKey(seed), num_pixels, class_vectors.shape[0], d, scale)
    optimizer = optax.adam(optax.cosine_decay_schedule(learning_rate, steps, alpha=alpha))
    opt_state = optimizer.init(params)
    class_vectors = jnp.asarray(class_vectors)

    @jax.jit
    def update(params, opt_state, batch_images, batch_classes):
        loss, grads = jax.value_and_grad(loss_of)(
            params, class_vectors, batch_images, batch_classes
        )
        updates, opt_state = optimizer.update(grads, opt_state)
        return optax.apply_updates(params, updates), opt_state, loss

    rng = np.random.default_rng(seed)
    history, start = [], time.time()
    for step in range(steps):
        batch = rng.choice(len(images), batch_size, replace=False)
        params, opt_state, loss = update(
            params, opt_state, jnp.asarray(images[batch]), jnp.asarray(classes[batch])
        )
        loss = float(loss)
        if not np.isfinite(loss):
            raise FloatingPointError(f"{name} loss became {loss} at step {step}")
        if step % log_every == 0 or step == steps - 1:
            history.append((step, loss))
            if verbose:
                print(
                    f"{name} d={d} step {step:5d} loss {loss:.4f} ({time.time() - start:.0f} s)",
                    flush=True,
                )
    return params, np.array(history), time.time() - start
