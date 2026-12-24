"""Train one qudit classifier and evaluate both readouts on the test set.

One run = (dataset, qudit dimension d, training loss, seed). The loss is "energy", the cross-entropy of the energy
readout, or "measurement", the cross-entropy of the measurement readout. After training, the energy readout
k_en = argmin_k E_k(x) (lowest class energy) and the measurement readout k_meas = argmin_k Etilde_k(x) (lowest
single-state energy, from the expectation values of the class operators in the class-free state, the ground state of
H_D(x, 0)) are evaluated on the first n_test test images and on the first n_test training images.

Output: <results-dir>/<dataset>_d<d>_<loss>_seed<seed>.npz (default results/) with the settings, the loss history,
the wall time, the pixel operators X (pixel_operators) and the class operators Y (class_operators) with their
coefficient vectors w and v, gamma, the class vectors y^(k) as rows (class_vectors), the mean image, and on the test
images their classes, the class energies E_k, the class expectations ybar_k, the single-state energies Etilde_k, the
energy lowerings Delta_k, the class-free energy E_∅, both predictions and both accuracies.

Run (the stored runs used single precision):
    QUIMERAJAX_PRECISION=single nice -n 10 python scripts/train_classifier.py --dataset mnist --d 8 --loss energy \\
        --seed 0
"""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

# Make the local implementation available for direct command-line use.
import sys
from pathlib import Path as _Path

_root = _Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_root / "src"), str(_root / "vendor")]
from qudit_classifier.datasets import DATASETS, load_dataset  # noqa: E402
from qudit_classifier.model import LOSSES, evaluate, get_class_vectors  # noqa: E402
from qudit_classifier.operators import pixel_and_class_operators  # noqa: E402
from qudit_classifier.training import PAPER_SETTINGS, train  # noqa: E402
from repository_paths import DATA, RESULTS, run_file  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--d", type=int, required=True, help="qudit dimension")
    parser.add_argument("--loss", required=True, choices=LOSSES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-train", type=int, default=PAPER_SETTINGS["n_train"])
    parser.add_argument("--n-test", type=int, default=PAPER_SETTINGS["n_test"])
    parser.add_argument(
        "--kappa",
        type=float,
        default=PAPER_SETTINGS["kappa"],
        help="kappa in the class vectors y^(k) = kappa (e_k - f)",
    )
    parser.add_argument("--steps", type=int, default=PAPER_SETTINGS["steps"])
    parser.add_argument("--batch-size", type=int, default=PAPER_SETTINGS["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=PAPER_SETTINGS["learning_rate"])
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()

    data = load_dataset(args.dataset, args.data_dir, args.n_train, args.n_test)
    num_classes = len(data.classes)
    class_vectors = get_class_vectors(data.train_classes, num_classes, args.kappa)
    params, history, seconds = train(
        args.loss,
        data.train,
        data.train_classes,
        class_vectors,
        args.d,
        args.kappa,
        args.steps,
        args.batch_size,
        args.learning_rate,
        args.seed,
    )
    X, Y = (np.asarray(operators) for operators in pixel_and_class_operators(params))
    gamma = float(np.exp(params["log_gamma"]))

    test = evaluate(X, Y, class_vectors, data.test)
    train_check = evaluate(X, Y, class_vectors, data.train[: args.n_test])
    accuracies = {}
    for split, out, classes in (
        ("test", test, data.test_classes),
        ("train", train_check, data.train_classes[: args.n_test]),
    ):
        for readout in ("energy", "measurement"):
            accuracies[f"{split}_{readout}_accuracy"] = float(
                np.mean(out[f"{readout}_prediction"] == classes)
            )
    print(
        f"{args.dataset} d={args.d} {args.loss} seed {args.seed}: "
        + ", ".join(f"{name} {value:.4f}" for name, value in accuracies.items())
        + f", gamma {gamma:.3f}, {seconds:.0f} s",
        flush=True,
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        name: value for name, value in vars(args).items() if name not in ("data_dir", "results_dir")
    }
    np.savez_compressed(
        run_file(args.dataset, args.d, args.loss, args.seed, args.results_dir),
        **settings,
        history=history,
        seconds=seconds,
        pixel_operators=X,
        class_operators=Y,
        pixel_coefficients=np.asarray(params["w"]),
        class_coefficients=np.asarray(params["v"]),
        gamma=gamma,
        class_vectors=class_vectors,
        mean_image=data.mean,
        test_classes=data.test_classes,
        **accuracies,
        **{f"test_{key}": value for key, value in test.items()},
    )


if __name__ == "__main__":
    main()
