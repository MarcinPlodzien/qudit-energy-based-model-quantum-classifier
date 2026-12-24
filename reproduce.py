"""Reproduce the figures, verify archived results, or launch a selected experiment.

Each subcommand runs from the repository root in an isolated Python process.
The check, demo, figures and two-qudit-check commands are offline and require no raw data.
Training commands use the original splits prepared by the data command.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
G = Path("experiments/gradients")
F = Path("experiments/fashion64")
S = G / "sweep"
SHOTS = G / "shots"
T = Path("experiments/two_qudits")
DIMS = (2, 3, 4, 6, 8, 16, 32)
SOURCES = (
    "jax_automatic_differentiation",
    "analytic_ground_state_expectations",
    "exact_born_probabilities",
    "sampled_measurement_counts",
)
SETS = ("mnist", "fashion")
TASKS = {
    "check": "Check file digests, predictions, paired outcomes, gradients and plotted values.",
    "demo": "Reconstruct a gradient from probabilities on a tiny synthetic classifier.",
    "figures": "Rebuild the six paper figures and the supplementary plot in build/figures.",
    "test": "Run the physics and protocol tests.",
    "data": "Download and prepare MNIST and Fashion-MNIST.",
    "reference": "Train the original 40 reference classifiers and check the full test sets.",
    "fashion64": "Train the four additional Fashion-MNIST models, then compare three seeds.",
    "gradients": "Train the matched eight-level experiment with four sources of gradients.",
    "shots": "Train and verify the eight-level shot curve at four budgets and three seeds.",
    "sweep": "Train the exact Born curve at every dimension, then evaluate both decisions.",
    "landscape": "Recompute all 28 joint descent conditions using reference operators.",
    "fixed-batch": "Resample the gradient at two fixed reference models.",
    "formulas": "Compare the printed identities and derivatives with the JAX implementation.",
    "verify-trained": "Recompute summary tables and figures from local checkpoints.",
    "two-qudit-check": "Recount the two-qudit runs and print Table I and the numbers of Sec. V.",
    "two-qudit-halves": "Train the missing two-qudit models for images divided between the qudits.",
    "two-qudit-pairs": "Train the missing two-qudit models for pairs of images.",
}


def run(*args, precision="double", stdout=None):
    """Set the local module path without changing the caller's environment."""
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ("src", "vendor", "scripts")),
        PYTHONDONTWRITEBYTECODE="1",
        JAX_PLATFORMS="cpu",
        QUIMERAJAX_DEVICE="cpu",
        QUIMERAJAX_PRECISION=precision,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
        SOURCE_DATE_EPOCH="1797897600",
    )
    env.setdefault("MPLCONFIGDIR", str(ROOT / "build/matplotlib"))
    print("+", *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True, stdout=stdout)


def figures():
    """Read the stored numerical summaries, leaving published figures untouched."""
    dest = ROOT / "build/figures"
    dest.mkdir(parents=True, exist_ok=True)
    run("scripts/plot_figures.py", "--from-summary", "--figures", dest)
    run("scripts/plot_fig_concept.py", "--from-stored", "--figures", dest)
    run(S / "figure2.py", dest / "fig2_born.pdf")
    run("scripts/figure5.py", dest / "fig5_prototypes.pdf")
    run(SHOTS / "plot.py", dest / "fig_shots_d8.pdf")
    run(T / "figure6.py", dest / "fig6_pairs.pdf")
    print("Figures written to", dest)


def reference(extra):
    """Use one directory per experiment to keep seed zero and follow-ups distinct."""
    dest = (F / "results") if extra else Path("results")
    (ROOT / dest).mkdir(exist_ok=True, parents=True)
    for name in ("fashion",) if extra else SETS:
        for d in (64,) if extra else (*DIMS, 64):
            for seed in (1, 2) if extra else (range(3) if d == 8 else (0,)):
                for loss in ("energy", "measurement"):
                    fn = ROOT / dest / f"{name}_d{d}_{loss}_seed{seed}.npz"
                    if not fn.exists():
                        run(
                            "scripts/train_classifier.py",
                            "--dataset",
                            name,
                            "--d",
                            d,
                            "--loss",
                            loss,
                            "--seed",
                            seed,
                            "--results-dir",
                            dest,
                            precision="single",
                        )
    run("scripts/check_results.py", "--results", dest)
    if extra:
        run(F / "summarise.py")
    else:
        run("scripts/reference_counts.py")


def matched(only_born=False):
    """The d=8, seed 0 probability model serves both the sweep and the four-way test."""
    for name in SETS:
        for mode in SOURCES:
            if only_born and mode != "exact_born_probabilities":
                continue
            counts = mode == "sampled_measurement_counts"
            tag = "_shots_per_basis100" if counts else ""
            file = (
                ROOT
                / G
                / "results"
                / f"{name}_d8_energy_gradients_from_{mode}{tag}_seed0_steps4000.npz"
            )
            if not file.exists():
                extra = ("--shots-per-basis", 100) if counts else ()
                run(G / "train.py", "--dataset", name, "--gradient-source", mode, *extra)
    if not only_born:
        run(G / "verify.py")


def sweep(solver):
    """Cover both data sets, sharing the two matched seed-zero runs with d=8."""
    matched(only_born=True)
    extra = ("--solver", solver) if solver else ()
    for name in SETS:
        for d in DIMS:
            for seed in (1, 2) if d == 8 else (0,):
                stem = f"{name}_d{d}_energy_gradients_from_exact_born_probabilities_seed{seed}_steps4000.npz"
                if not (ROOT / S / "results" / stem).exists():
                    run(
                        S / "train_born.py",
                        "--dataset",
                        name,
                        "--dimension",
                        d,
                        "--seed",
                        seed,
                        *extra,
                    )
    run(S / "evaluate.py")


def shot_curve(solver):
    """Reuse the sweep and matched checkpoints where they already exist.

    The exact models at seeds 1 and 2 use the dimension trainer. Seed 0
    comes from the matched experiment. Train all missing sampled endpoints
    with the same eight-level trainer at every finite budget.
    """
    from experiments.gradients.shots.study import BUDGETS, SEEDS, checkpoint

    extra = ("--solver", solver) if solver else ()
    for ds in SETS:
        for seed in SEEDS:
            common = ("--dataset", ds, "--seed", seed)
            if not checkpoint(ds, seed, None).exists():
                if seed == 0:
                    run(G / "train.py", *common, "--gradient-source", "exact_born_probabilities")
                else:
                    run(S / "train_born.py", *common, "--dimension", 8, *extra)
            for shots in BUDGETS:
                dst = checkpoint(ds, seed, shots)
                if not dst.exists():
                    run(
                        G / "train.py",
                        *common,
                        "--gradient-source",
                        "sampled_measurement_counts",
                        "--shots-per-basis",
                        shots,
                        "--output-dir",
                        dst.parent,
                    )
    run(SHOTS / "evaluate.py")
    run(SHOTS / "readouts.py")
    run(SHOTS / "plot.py", "build/figures/fig_shots_d8.pdf")


def landscape():
    """Reference trajectories start from original energy and measurement models."""
    for d in DIMS:
        n = 100 if d == 32 else 400
        run("scripts/descend_energy_landscape.py", "--d", d, "--images", n, "--random", n // 2)
    (ROOT / "build/reference").mkdir(exist_ok=True, parents=True)
    with (ROOT / "results/minima.csv").open("w") as stream:
        run("scripts/verify_minima.py", ROOT, stdout=stream)
    run("scripts/plot_fig_descent.py")
    run("scripts/figure5.py", "build/reference/fig5_prototypes.pdf", "--check-paths")


def two_qudits(route, processes):
    """Train every run of the job lists whose model file is missing, then store the compact records."""
    sys.path.insert(0, str(ROOT / T))
    import stored

    script = T / f"train_{route}.py"
    for job in stored.jobs(route):
        if not (stored.RESULTS / route / (stored.stem(*job) + ".npz")).exists():
            run(script, *job, "--processes", processes)
    run(T / "stored.py")
    run(T / "report.py", "--write", "--check")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="\n".join(f"{key:18} {desc}" for key, desc in TASKS.items()),
    )
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--solver", type=Path, help="Optional MKL shared library for the sweep.")
    parser.add_argument(
        "--processes", type=int, default=1, help="Worker processes of a two-qudit training (Linux)."
    )
    opt = parser.parse_args()
    task = opt.task
    if opt.solver and task not in ("sweep", "shots"):
        parser.error("--solver applies to the exact references in sweep or shots")
    if task in (
        "reference",
        "gradients",
        "shots",
        "fashion64",
        "fixed-batch",
        "landscape",
        "sweep",
        "verify-trained",
        "two-qudit-halves",
        "two-qudit-pairs",
    ):
        for dataset in ("mnist", "fashion_mnist"):
            if not (ROOT / "data" / (dataset + ".npz")).is_file():
                parser.error("Prepare the inputs first with python reproduce.py data")
    if (
        task in ("fashion64", "fixed-batch", "landscape", "verify-trained")
        and not (ROOT / "results/mnist_d8_energy_seed0.npz").exists()
    ):
        parser.error(
            "Restore the reference checkpoints or run python reproduce.py reference first."
        )
    if task == "check":
        run("scripts/check_archive.py")
    elif task == "demo":
        run("examples/measured_gradient.py")
    elif task == "test":
        run("-m", "pytest", "-q")
    elif task == "formulas":
        run("scripts/check_paper_formulas.py")
    elif task == "figures":
        figures()
    elif task == "data":
        run("scripts/prepare_datasets.py")
    elif task in ("reference", "fashion64"):
        reference(task == "fashion64")
    elif task == "gradients":
        matched()
    elif task == "shots":
        shot_curve(opt.solver.resolve() if opt.solver else None)
    elif task == "sweep":
        sweep(opt.solver.resolve() if opt.solver else None)
    elif task == "landscape":
        landscape()
    elif task == "fixed-batch":
        run(G / "fixed_batch.py")
    elif task == "two-qudit-check":
        run(T / "report.py", "--check")
    elif task in ("two-qudit-halves", "two-qudit-pairs"):
        two_qudits(task.split("-")[2], opt.processes)
    elif task == "verify-trained":
        for path in (Path("results"), F / "results"):
            run("scripts/check_results.py", "--results", path)
        run("scripts/reference_counts.py")
        run(F / "summarise.py")
        run(G / "verify.py")
        run(S / "evaluate.py")
        run(SHOTS / "evaluate.py")
        run("scripts/plot_figures.py", "--figures", "build/reference")
        run("scripts/plot_fig_concept.py", "--figures", "build/reference")
        figures()


if __name__ == "__main__":
    main()
