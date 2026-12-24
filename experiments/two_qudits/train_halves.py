"""Train one model on images divided between two qudits (paper, Sec. V B and Table I) and test it.

usage: train_halves.py DATASET D MODEL SEED [--processes N] [--steps T] [--output-dir DIR]
  DATASET   mnist | fashion
  MODEL     single | uncoupled | induced | explicit | induced+explicit | twobody_class
The left half of every image (columns 0-13) is on qudit 1 and the right half (columns 14-27) on qudit 2; the model
"single" is one qudit of D levels with the whole image. Protocol of Appendix B 1 and C 4: first 20 000 training
images, kappa = 2, 4 000 Adam updates, minibatches of 250 distinct images, cosine learning-rate schedule from 3e-3 to
1.5e-4, ln gamma trainable from gamma = 1, initial operators with Gaussian entries of standard deviation
sigma / sqrt(d). Test: all 10 000 test images, exact diagonalisation, double precision, both readouts.
The initial operators come from numpy.random.default_rng([SEED, D]) and the minibatches from
numpy.random.default_rng([SEED, 777]), so all two-qudit models of one seed share both.
Output: results/halves/run_<DATASET>_d<D>_<MODEL>_s<SEED>.{log,npz}.
"""

import trainer  # first: sets the CPU and thread environment
import numpy as np

import core
import data

opt = trainer.arguments(__doc__, "dataset", "mnist | fashion", "single | " + " | ".join(core.MODES[1:]))
dataset, d, mode, seed, steps = opt.dataset, opt.d, opt.model, opt.seed, opt.steps
if mode not in core.MODES:
    raise SystemExit(f"MODEL must be one of {core.MODES}")
core.set_threads(opt.processes)          # the worker processes are forked before JAX is imported
out = opt.output_dir or data.RESULTS / "halves"
tag = trainer.tag(dataset, d, mode, seed, steps)
log = trainer.Log(out / (tag + ".log"))

K, kappa, B = 10, trainer.KAPPA, trainer.BATCH
tr, ctr, te, cte = data.load_images(dataset)
cv, f = core.class_vectors(ctr, K, kappa)
scale = float(np.concatenate([tr, cv[ctr]], axis=1).std())
if mode == "single":
    x1, x2, t1, t2 = tr, None, te, None
else:
    (x1, x2), (t1, t2) = data.halves(tr), data.halves(te)
N1, N2 = x1.shape[1], (x2.shape[1] if x2 is not None else 0)
params = core.init_params(np.random.default_rng([seed, d]), mode, d, N1, N2, K, scale)
npar = core.n_parameters(params)
log(f"dataset={dataset} d={d} mode={mode} seed={seed} processes={opt.processes} steps={steps} batch={B} kappa={kappa} "
    f"n_train={len(tr)} n_test={len(te)} sigma={scale:.6f} parameters={npar} | " + trainer.header(steps))

rng = np.random.default_rng([seed, 777])


def draw_batch():
    idx = rng.choice(len(x1), B, replace=False)
    return x1[idx], (x2[idx] if x2 is not None else None), ctr[idx], cv


params, hist, ckpt, train_time = trainer.train(
    params, mode, steps, draw_batch, log,
    extra=lambda p: f"|J|_F {np.linalg.norm(p['J']):.4f} " if "J" in p else "")

ev = core.evaluate(params, mode, t1, t2, cv, f, kappa, cte)
log(f"test ({len(cte)} images, exact diagonalisation, double precision): "
    f"accuracy energy readout {100 * ev['acc_energy']:.2f}% | measurement readout {100 * ev['acc_measurement']:.2f}%")
log(f"class energies on the test set: min {ev['E'].min():.4f} max {ev['E'].max():.4f} | class-free energy: "
    f"min {ev['E_free'].min():.4f} max {ev['E_free'].max():.4f} | gamma {float(np.exp(params['lng'])):.4f}")
if mode != "single":
    true, other = trainer.entropy_means(ev["S_ent"], cte)
    log(f"entanglement entropy (nats, max ln d = {np.log(d):.4f}) of the ground state of H_k: true label mean "
        f"{true.mean():.5f} std {true.std():.5f} | other labels mean {other.mean():.5f} | class-free state mean "
        f"{ev['S_free'].mean():.5f}")
tre = core.evaluate(params, mode, x1[:5000], x2[:5000] if x2 is not None else None, cv, f, kappa, ctr[:5000])
log(f"training accuracy (first 5000 training images): energy {100 * tre['acc_energy']:.2f}% | "
    f"measurement {100 * tre['acc_measurement']:.2f}%")
np.savez_compressed(out / (tag + ".npz"), dataset=dataset, d=d, mode=mode, seed=seed, steps=steps, batch=B,
                    kappa=kappa, sigma=scale, train_time=train_time, loss_history=hist, n_parameters=npar,
                    test_classes=cte, f=f, cv=cv, acc_energy=ev["acc_energy"], acc_measurement=ev["acc_measurement"],
                    train_acc_energy=tre["acc_energy"], train_acc_measurement=tre["acc_measurement"],
                    **{"p_" + k: v for k, v in params.items()}, **ckpt,
                    **{"test_" + k: v for k, v in ev.items() if isinstance(v, np.ndarray)})
log(f"saved {tag}.npz")
