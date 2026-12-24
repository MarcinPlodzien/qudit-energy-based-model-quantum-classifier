"""Collect reference calculations and draw Figures 3 and 4.

This script also exports the example input and numerical macros. The
energy-loss sweep in Figure 2 is trained separately from Born probabilities.
Use python reproduce.py figures to build the complete figure set.
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent
BLUE, ORANGE, GREEN, GREY = "#1f4e79", "#c8691c", "#4f7d5c", "#6b6b6b"
ONE_COLUMN, TWO_COLUMNS = 3.4, 7.0
DATASETS = ("mnist", "fashion")
NAMES = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}
FASHION_NAMES = [
    "T-shirt",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "boot",
]
EXAMPLE_D = 8  # qudit dimension of the examples and of the comparison of losses
EXAMPLE_CLASS = {
    "mnist": 5,
    "fashion": 0,
}  # preferred class of the example image (digit 5, T-shirt)
RUN = re.compile(r"(mnist|fashion)_d(\d+)_(energy|measurement)_seed(\d+)\.npz")


def use_paper_style():
    """STIX fonts at 8 and 9 pt, inward ticks on all four sides, thin lines (the style of the paper figures)."""
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.5,
            "lines.linewidth": 1.1,
            "lines.markersize": 3.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "legend.frameon": False,
            "legend.handlelength": 2.2,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


# --------------------------------------------------------------------------- collection


def collect(results, data_dir, summary):
    runs = {}
    for path in sorted(Path(results).glob("*_seed*.npz")):
        match = RUN.fullmatch(path.name)
        if match:
            runs[(match[1], int(match[2]), match[3], int(match[4]))] = path
    if not runs:
        raise FileNotFoundError(f"no run files in {results}")
    out = {
        "runs": np.array(
            [f"{dataset}_d{d}_{loss}_seed{seed}" for (dataset, d, loss, seed) in sorted(runs)]
        )
    }
    for (dataset, d, loss, seed), path in sorted(runs.items()):
        key = f"{dataset}_d{d}_{loss}_seed{seed}"
        with np.load(path) as r:
            classes, k_en, k_meas = (
                r["test_classes"],
                r["test_energy_prediction"],
                r["test_measurement_prediction"],
            )
            lowering = r["test_energy_lowerings"]
            out[f"{key}_n_test"] = len(classes)
            for name, prediction in (("energy", k_en), ("measurement", k_meas)):
                out[f"{key}_{name}_accuracy"] = float(np.mean(prediction == classes))
                out[f"{key}_{name}_confusion"] = np.bincount(
                    10 * classes + prediction, minlength=100
                ).reshape(10, 10)
            out[f"{key}_agreement"] = float(np.mean(k_en == k_meas))
            out[f"{key}_energy_corrects"] = int(np.sum((k_en == classes) & (k_meas != classes)))
            out[f"{key}_measurement_corrects"] = int(
                np.sum((k_meas == classes) & (k_en != classes))
            )
            out[f"{key}_mean_energy_lowering"] = float(lowering.mean())
            true = lowering[
                np.arange(len(classes)), classes
            ]  # true class against the other classes
            out[f"{key}_energy_lowering_true_minus_others"] = float(
                (true - (lowering.sum(1) - true) / (lowering.shape[1] - 1)).mean()
            )
            out[f"{key}_gamma"], out[f"{key}_seconds"] = float(r["gamma"]), float(r["seconds"])

    # Example images of Figs. 1 and 3: for each data set, the first test image of the preferred class (of any class
    # if there is none) that the energy readout classifies correctly, the measurement readout misclassifies, and
    # whose lowest single-state energy is at the measured class. The run is the energy loss at EXAMPLE_D, seed 0.
    for dataset in DATASETS:
        path = runs.get((dataset, EXAMPLE_D, "energy", 0))
        if path is None:
            continue
        with (
            np.load(path) as r,
            np.load(
                Path(data_dir) / ("mnist.npz" if dataset == "mnist" else "fashion_mnist.npz")
            ) as f,
        ):
            classes, k_en, k_meas = (
                r["test_classes"],
                r["test_energy_prediction"],
                r["test_measurement_prediction"],
            )
            candidates = (
                (k_en == classes)
                & (k_meas != classes)
                & (r["test_single_state_energies"].argmin(1) == k_meas)
            )
            preferred = np.flatnonzero(candidates & (classes == EXAMPLE_CLASS[dataset]))
            index = int(preferred[0] if len(preferred) else np.flatnonzero(candidates)[0])
            out.update(
                {
                    f"example_{dataset}_index": index,
                    f"example_{dataset}_class": int(classes[index]),
                    f"example_{dataset}_measured_class": int(k_meas[index]),
                    f"example_{dataset}_class_expectations": r["test_class_expectations"][index],
                    f"example_{dataset}_class_energies": r["test_class_energies"][index],
                    f"example_{dataset}_single_state_energies": r["test_single_state_energies"][
                        index
                    ],
                    f"example_{dataset}_image": f["test_images"][index]
                    .astype(np.float32)
                    .reshape(-1)
                    / 255,
                }
            )
    # Both readouts on all 10 000 test images, from the double-precision check (results/predictions).
    for dataset, d, loss, seed in sorted(runs):
        key, path = (
            f"{dataset}_d{d}_{loss}_seed{seed}",
            Path(results) / "predictions" / f"{dataset}_d{d}_{loss}_seed{seed}.npz",
        )
        if path.is_file():
            with np.load(path) as r:
                for name in ("energy", "measurement"):
                    out[f"{key}_{name}_accuracy_all"] = float(np.mean(r[name] == r["classes"]))
                    out[f"{key}_{name}_confusion_all"] = np.bincount(
                        10 * r["classes"] + r[name], minlength=100
                    ).reshape(10, 10)
    checks = Path(results) / "checks.csv"
    if checks.is_file():
        with checks.open() as file:
            for row in csv.DictReader(file):
                for column in (
                    "energy_accuracy_first",
                    "energy_accuracy_remaining",
                    "measurement_accuracy_first",
                    "measurement_accuracy_remaining",
                ):
                    out[f"{row['run']}_{column}"] = float(row[column])
    Path(summary).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(summary, **out)


# --------------------------------------------------------------------------- helpers


def dimensions(summary, dataset):
    """Dimensions of the sweep (energy loss, seed 0) of a data set."""
    return sorted(
        int(re.search(r"_d(\d+)_", run)[1])
        for run in summary["runs"]
        if re.fullmatch(rf"{dataset}_d\d+_energy_seed0", run)
    )


def seeds(summary, dataset, loss):
    return sorted(
        int(run.rsplit("seed", 1)[1])
        for run in summary["runs"]
        if re.fullmatch(rf"{dataset}_d{EXAMPLE_D}_{loss}_seed\d+", run)
    )


def panel_label(ax, text, x=0.04, y=0.955, ha="left", va="top"):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va)


def percent(value, digits=1):
    return f"{100 * value:.{digits}f}"


# --------------------------------------------------------------------------- figures


def fig1_inputs(summary, figures):
    """Thumbnail of the example digit and the macros of the TikZ diagram and of the text."""
    plt.imsave(
        figures / "fig1_digit.png",
        summary["example_mnist_image"].reshape(28, 28),
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    measured, energies = (
        summary["example_mnist_class_expectations"],
        summary["example_mnist_class_energies"],
    )
    relative = energies - energies.min()
    bars = lambda values: ",".join(f"{k}/{height:.4f}" for k, height in enumerate(values))
    macros = {
        "figonemeasured": bars(measured),
        "figoneenergy": bars(relative),
        "figonemscale": f"{np.abs(measured).max():.4f}",
        "figoneescale": f"{relative.max():.4f}",
        "figoneclass": int(summary["example_mnist_class"]),
        "figonemax": int(summary["example_mnist_measured_class"]),
        "figoned": EXAMPLE_D,
        "figthreeclass": FASHION_NAMES[int(summary["example_fashion_class"])],
        "figthreemax": FASHION_NAMES[int(summary["example_fashion_measured_class"])],
    }
    # Counts quoted in the numerical appendix (operators trained on the energy loss, EXAMPLE_D, seed 0).
    for dataset in DATASETS:
        key = f"{dataset}_d{EXAMPLE_D}_energy_seed0"
        # Energy lowering of the true class minus the mean over the other classes, quoted in the appendix.
        for loss in ("energy", "measurement"):
            name = f"{dataset}_d{EXAMPLE_D}_{loss}_seed0_energy_lowering_true_minus_others"
            if name in summary:
                macros[f"{dataset}lowering{loss}"] = f"{float(summary[name]):.2f}"
        # Mean accuracies in percent over the seeds at EXAMPLE_D: energy readout of the energy loss, measurement
        # readout of the measurement loss, on the first and on the remaining test images (from checks.csv).
        for loss, readout, tag in (
            ("energy", "energy", "energy"),
            ("measurement", "measurement", "own"),
        ):
            for subset in ("first", "remaining"):
                names = (
                    f"{dataset}_d{EXAMPLE_D}_{loss}_seed{seed}_{readout}_accuracy_{subset}"
                    for seed in seeds(summary, dataset, loss)
                )
                values = [float(summary[name]) for name in names if name in summary]
                if values:
                    macros[f"{dataset}{tag}{subset}"] = f"{100 * np.mean(values):.1f}"
    (figures / "values.tex").write_text(
        "".join(f"\\newcommand{{\\{macro}}}{{{value}}}\n" for macro, value in macros.items())
    )


def accuracy(summary, dataset, d, loss, readout):
    """Mean and sample standard deviation over the seeds of the accuracy on all test images."""
    values = [
        float(summary[key])
        for run in summary["runs"]
        if re.fullmatch(rf"{dataset}_d{d}_{loss}_seed\d+", str(run))
        for key in [f"{run}_{readout}_accuracy_all"]
        if key in summary
    ]
    return np.mean(values), (np.std(values, ddof=1) if len(values) > 1 else 0.0)


def fig3_energy_lowering(summary, figures):
    """Single-state energy and class energy of every candidate class k for the two example images, measured from the
    lowest class energy E_k of the image. For each class a grey level gives the single-state energy Etilde_k (the
    qudit in the class-free state), a blue level the class energy E_k (the qudit in the ground state psi_k), and an
    arrow the energy lowering Delta_k between them (named in the legend). A triangle marks the class selected by the measurement readout (lowest grey
    level) and a circle the class selected by the energy readout (lowest blue level)."""
    examples = [name for name in DATASETS if f"example_{name}_class_energies" in summary]
    # Align both ten-class axes so that labels remain legible at one column.
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 9.5, "axes.labelsize": 10, "xtick.labelsize": 9,
        "ytick.labelsize": 9.5, "axes.edgecolor": "#162C3B", "text.color": "#162C3B",
        "xtick.top": False, "ytick.right": False, "axes.linewidth": 0.65,
        "xtick.direction": "out", "ytick.direction": "out",
    })
    fig, axes = plt.subplots(2, 1, figsize=(246/72, 383/72), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.984, bottom=0.160, top=0.852, hspace=0.38)
    top = max(
        (
            summary[f"example_{name}_single_state_energies"]
            - summary[f"example_{name}_class_energies"].min()
        ).max()
        for name in examples
    )
    half = 0.36
    for ax, dataset, letter in zip(axes, examples, "ab"):
        reference = summary[f"example_{dataset}_class_energies"].min()
        class_energy = summary[f"example_{dataset}_class_energies"] - reference
        single_state = summary[f"example_{dataset}_single_state_energies"] - reference
        measured, chosen = int(single_state.argmin()), int(class_energy.argmin())
        for k in range(10):
            if single_state[k] - class_energy[k] > 0.09 * top:  # an arrow only where it has room
                ax.annotate(
                    "",
                    xy=(k, class_energy[k] + 0.02 * top),
                    xytext=(k, single_state[k] - 0.02 * top),
                    arrowprops=dict(
                        arrowstyle="-|>", color=GREY, lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0
                    ),
                )
            ax.plot(
                [k - half, k + half],
                [single_state[k]] * 2,
                color=GREY,
                lw=1.4,
                solid_capstyle="butt",
            )
            ax.plot(
                [k - half, k + half],
                [class_energy[k]] * 2,
                color=BLUE,
                lw=1.8,
                solid_capstyle="butt",
            )
        ax.plot(
            [measured],
            [single_state[measured] + 0.07 * top],
            marker="v",
            color=ORANGE,
            ms=5,
            ls="none",
            zorder=5,
        )
        ax.plot(
            [chosen],
            [class_energy[chosen]],
            marker="o",
            color=BLUE,
            mec="k",
            mew=0.6,
            ms=5,
            ls="none",
            zorder=5,
            clip_on=False,
        )
        ax.set_xlim(-0.7, 9.7)
        ax.set_ylim(-0.06 * top, 1.5 * top)
        ax.tick_params(axis="x", which="both", top=False, length=0)
        if dataset == "mnist":
            ax.set_xticks(range(10))
        else:
            ax.set_xticks(range(10), FASHION_NAMES, rotation=90)
        ax.set_xlabel("Candidate class (digit)" if dataset == "mnist" else "Candidate class", labelpad=2)
        inset = ax.inset_axes([0.804, 0.712, 0.194, 0.262])
        inset.imshow(
            summary[f"example_{dataset}_image"].reshape(28, 28), cmap="gray", vmin=0, vmax=1
        )
        inset.set_xticks([]), inset.set_yticks([])
        panel_label(ax, f"({letter})", y=0.96)
    fig.text(0.023, 0.5, r"Energy above the lowest $E_k$", rotation=90, ha="center", va="center")
    handles = [
        plt.Line2D([], [], color=GREY, lw=1.4),
        plt.Line2D([], [], color=BLUE, lw=1.8),
        plt.Line2D([], [], color=ORANGE, marker="v", ms=5, ls="none"),
        plt.Line2D([], [], color=BLUE, marker="o", mec="k", mew=0.6, ms=5, ls="none"),
        plt.Line2D([], [], color=GREY, marker=r"$\downarrow$", ms=7, mew=0.3, ls="none"),
    ]
    names = [
        r"single-state energy $\tilde E_k$",
        r"ground-state energy $E_k$",
        "measurement readout",
        "energy readout",
        r"energy lowering $\Delta_k$",
    ]
    fig.legend(handles, names, loc="upper center", ncol=2, handlelength=1.45,
               handletextpad=0.34, columnspacing=0.95, fontsize=9.1)
    fig.savefig(figures / "fig3_energy_lowering.pdf")
    plt.close(fig)


@plt.rc_context()
def fig4_confusion(summary, figures):
    """Draw row-normalised confusion matrices for both readouts at the same seed.

    All distances use PDF points at a printed width of one 246 TeX point
    column. Keeping the cells as vector squares preserves the white dividers
    at high zoom. The shared scale gives a percentage of the true class.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    present = [
        ds for ds in DATASETS
        if f"{ds}_d{EXAMPLE_D}_energy_seed0_energy_confusion_all" in summary
    ]
    if not present:
        raise ValueError(f"No confusion matrices found at d={EXAMPLE_D}")

    # Use a compact typeface for two-digit counts. Restore the caller's style
    # when leaving this function so that the other plots retain their fonts.
    plt.rcdefaults()
    ink = "#122636"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.3, "axes.linewidth": .45,
        "pdf.fonttype": 42, "axes.edgecolor": "#253746", "text.color": ink,
        "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
    })
    width, height = 246 * 72 / 72.27, 173 + 125 * (len(present) - 1)
    left, side, gap = 42, 97, 7
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=300)

    def axes(x, y, w, h):
        return fig.add_axes((x / width, y / height, w / width, h / height))

    def label(x, y, text, size, **kwargs):
        fig.text(x / width, y / height, text, fontsize=size,
                 ha="center", va="center", **kwargs)

    for row, dataset in enumerate(present):
        ticks = list(map(str, range(10))) if dataset == "mnist" else FASHION_NAMES
        bottom = height - 111 - row * 125
        label(5, bottom + side / 2, "true class", 8, rotation=90)
        for col, readout in enumerate(("energy", "measurement")):
            key = f"{dataset}_d{EXAMPLE_D}_energy_seed0_{readout}_confusion_all"
            counts = summary[key]
            if counts.shape != (10, 10) or (counts.sum(axis=1) == 0).any():
                raise ValueError(f"{key} must include all ten true and predicted classes")
            shares = 100 * counts.astype(float) / counts.sum(axis=1, keepdims=True)
            x = left + col * (side + gap)
            ax = axes(x, bottom, side, side)
            ax.set_xlim(0, 10)
            ax.set_ylim(10, 0)
            ax.set_xticks(np.arange(10) + .5, ticks, rotation=90 if dataset == "fashion" else 0)
            ax.set_yticks(np.arange(10) + .5, ticks if col == 0 else [""] * 10)
            ax.tick_params(pad=1.6, length=0, labelsize=7.1)
            for i, j in np.ndindex(shares.shape):
                value = shares[i, j]
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=plt.cm.Blues(value / 100),
                                       edgecolor="white", linewidth=.29))
                if round(value):
                    ax.text(j + .5, i + .5, str(round(value)), fontsize=6.9,
                            va="center", ha="center", color="white" if value > 55 else "#0C2030")
            # Overall accuracy weights each image equally, even for imbalanced classes.
            accuracy = 100 * np.trace(counts) / counts.sum()
            letter = chr(ord("a") + 2 * row + col)
            label(x + side / 2, bottom + side + 6.6, f"({letter}) {readout}, {accuracy:.1f}%", 7.55)

    label(left + side + gap / 2, 24.5, "predicted class", 8)
    bar = axes(65, 11, left + side * 2 + gap - 6.5 - 65, 4.2)
    fig.colorbar(ScalarMappable(norm=Normalize(0, 100), cmap="Blues"),
                 cax=bar, orientation="horizontal", ticks=range(0, 101, 20))
    bar.tick_params(pad=.9, length=1.8, width=.4, labelsize=6.9)
    label(30, 12.7, "% of true class", 7.4)
    fig.savefig(figures / "fig4_confusion.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=REPOSITORY / "results")
    parser.add_argument("--data", type=Path, default=REPOSITORY / "data")
    parser.add_argument("--figures", type=Path, default=REPOSITORY / "figures")
    parser.add_argument(
        "--summary", type=Path, default=None, help="default <results>/results_summary.npz"
    )
    parser.add_argument("--from-summary", action="store_true")
    args = parser.parse_args()
    summary_file = args.summary or args.results / "results_summary.npz"
    if not args.from_summary:
        collect(args.results, args.data, summary_file)
    args.figures.mkdir(parents=True, exist_ok=True)
    use_paper_style()
    with np.load(summary_file) as f:
        summary = {key: f[key] for key in f.files}
    fig1_inputs(summary, args.figures)
    fig3_energy_lowering(summary, args.figures)
    fig4_confusion(summary, args.figures)
    print(f"figures written to {args.figures} from {len(summary['runs'])} runs")


if __name__ == "__main__":
    main()
