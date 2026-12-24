"""Train one two-qudit model on pairs of images (paper, Sec. V C and Fig. 6) and test it on the fixed test pairs.

usage: train_pairs.py TASK D MODEL SEED [--processes N] [--steps T] [--output-dir DIR]
  TASK    same   K = 2, pairs of MNIST images: label 0 "same digit", 1 "different digit"
          fsame  the task "same" on Fashion-MNIST (same class of clothing or not)
          sum    K = 10, pairs of MNIST images: label (digit A + digit B) mod 10
  MODEL   uncoupled | induced | explicit | induced+explicit | twobody_class
          A suffix "@yS", for example induced@y4, multiplies the initial class operators by S. This is outside the
          protocol of the paper and is used only for the control of the induced coupling in Sec. V C.
Image A is on qudit 1 and image B on qudit 2, each with its 784 pixel operators. Protocol of Appendix B 1 and C 4:
images = first 20 000 training images; kappa = 2; 4 000 Adam updates; a minibatch of 250 pairs drawn afresh for
every update (pairs.draw_pairs, numpy.random.default_rng([SEED, 777])); cosine learning-rate schedule from 3e-3 to
1.5e-4; ln gamma trainable from gamma = 1; initial operators with Gaussian entries of standard deviation
sigma / sqrt(d) from numpy.random.default_rng([SEED, D]) (the same single-qudit operators in every model; J and the
two-body class coefficients start at zero). Test: the fixed 10 000 test pairs of stored/test_pairs_<TASK>.npz, exact
diagonalisation, double precision, both readouts.
Output: results/pairs/run_<TASK>_d<D>_<MODEL>_s<SEED>.{log,npz}.
"""

import trainer  # first: sets the CPU and thread environment
import numpy as np

import core
import data
import pairs

opt = trainer.arguments(__doc__, "task", "same | fsame | sum", " | ".join(core.MODES[1:]) + ", optional suffix @yS")
task, d, mode_arg, seed, steps = opt.task, opt.d, opt.model, opt.seed, opt.steps
if task not in pairs.TASKS:
    raise SystemExit(f"TASK must be one of {tuple(pairs.TASKS)}")
mode, yscale = mode_arg, 1.0
if "@y" in mode_arg:
    mode, ys = mode_arg.split("@y")
    yscale = float(ys)
if mode not in core.MODES[1:]:
    raise SystemExit(f"MODEL must be one of {core.MODES[1:]}")
core.set_threads(opt.processes)          # the worker processes are forked before JAX is imported
out = opt.output_dir or data.RESULTS / "pairs"
tag = trainer.tag(task, d, mode_arg, seed, steps)
log = trainer.Log(out / (tag + ".log"))

kappa, B = trainer.KAPPA, trainer.BATCH
dataset, draw_task = pairs.TASKS[task]
tr, dtr, te, dte = data.load_images(dataset)
cv, f = core.class_vectors_from_f(pairs.class_frequencies(draw_task), kappa)
K = len(f)
# initial scale: standard deviation of all entries of the joint training vectors (image A, image B, class vector).
# Every training image enters equally often as A and as B, and every class vector equally often.
nimg, ncv = tr.size, len(tr) * K
mean_all = (2 * tr.sum() + len(tr) * cv.mean() * K) / (2 * nimg + ncv)
scale = float(np.sqrt((2 * ((tr - mean_all) ** 2).sum() + len(tr) * ((cv - mean_all) ** 2).mean() * K) / (2 * nimg + ncv)))

tA, tB, ta, tb, tlab = pairs.load_test_pairs(task, dte)
cidx = pairs.class_index(dtr)
params = core.init_params(np.random.default_rng([seed, d]), mode, d, 784, 784, K, scale)
for k in ("y1", "y2", "c"):
    if k in params:
        params[k] = params[k] * yscale
npar = core.n_parameters(params)
log(f"task={task} dataset={dataset} class-operator initial scale factor={yscale} K={K} d={d} model={mode} seed={seed} "
    f"processes={opt.processes} steps={steps} batch={B} pairs kappa={kappa} n_train_images={len(tr)} "
    f"n_test_pairs={len(tlab)} sigma={scale:.6f} parameters={npar} | " + trainer.header(steps))

rng = np.random.default_rng([seed, 777])


def draw_batch():
    iA, iB, a, b, lab = pairs.draw_pairs(rng, cidx, B, draw_task)
    return tr[iA], tr[iB], lab, cv


def extra(p):
    if "J" in p:
        return f"|J|_F {np.linalg.norm(p['J']):.4f} "
    if "c" in p:
        return f"|c two-body|_F {np.linalg.norm(p['c'][:, 1:, 1:]):.4f} "
    return ""


params, hist, ckpt, train_time = trainer.train(params, mode, steps, draw_batch, log, extra)


def report(name, ev, lab, a, b):
    res = {}
    for ro in ("energy", "measurement"):
        pred = ev["pred_" + ro]
        res["bal_" + ro] = pairs.balanced_accuracy(pred, lab, K)
        res["acc_" + ro] = float((pred == lab).mean())
        if draw_task == "same":
            res["same_" + ro] = float((pred[lab == 0] == 0).mean())
            res["diff_" + ro] = float((pred[lab == 1] == 1).mean())
            log(f"{name}, {ro} readout: balanced accuracy {100 * res['bal_' + ro]:.2f}% | on same pairs "
                f"{100 * res['same_' + ro]:.2f}% | on different pairs {100 * res['diff_' + ro]:.2f}% | "
                f"plain accuracy {100 * res['acc_' + ro]:.2f}%")
        else:
            log(f"{name}, {ro} readout: balanced accuracy {100 * res['bal_' + ro]:.2f}% | plain accuracy "
                f"{100 * res['acc_' + ro]:.2f}% | on pairs with equal digits "
                f"{100 * float((pred[a == b] == lab[a == b]).mean()):.2f}%")
    return res


ev = core.evaluate(params, mode, te[tA], te[tB], cv, f, kappa, tlab)
log(f"test: {len(tlab)} fixed pairs, exact diagonalisation, double precision")
res = report("TEST", ev, tlab, ta, tb)
log(f"class energies on the test set: min {ev['E'].min():.4f} max {ev['E'].max():.4f} | class-free energy: "
    f"min {ev['E_free'].min():.4f} max {ev['E_free'].max():.4f} | gamma {float(np.exp(params['lng'])):.4f}")
true, other = trainer.entropy_means(ev["S_ent"], tlab)
log(f"entanglement entropy (nats, max ln d = {np.log(d):.4f}) of the ground state of H_k: true label mean "
    f"{true.mean():.5f} std {true.std():.5f} | other label(s) mean {other.mean():.5f} | class-free state mean "
    f"{ev['S_free'].mean():.5f}")
rA, rB, ra, rb, rlab = pairs.draw_pairs(np.random.default_rng([2026, 12, 23, 99]), cidx, 5000, draw_task)
tre = core.evaluate(params, mode, tr[rA], tr[rB], cv, f, kappa, rlab)
tres = report("TRAIN (5000 pairs of training images, fixed list)", tre, rlab, ra, rb)
np.savez_compressed(out / (tag + ".npz"), task=task if yscale == 1 else f"{task}_yscale{yscale:g}", yscale=yscale, d=d,
                    mode=mode, seed=seed, steps=steps, batch=B, kappa=kappa, sigma=scale, train_time=train_time,
                    loss_history=hist, n_parameters=npar, f=f, cv=cv, test_labels=tlab, test_digit_A=ta, test_digit_B=tb,
                    **{"res_" + k: v for k, v in res.items()}, **{"trainres_" + k: v for k, v in tres.items()},
                    **{"p_" + k: v for k, v in params.items()}, **ckpt,
                    **{"test_" + k: v for k, v in ev.items() if isinstance(v, np.ndarray)})
log(f"saved {tag}.npz")
