"""Fig. 1: the classical Hopfield network and its qudit counterpart, each as "learn once, then use on a new input".

Left, Hopfield network (schematic)
(a) Storing: the patterns xi^(n) fix the couplings J_pq of the Ising spins s_p = +-1 by the Hebbian rule.
(c) Recall: the energy over the spin configurations has a valley at each stored pattern, and zero-temperature
    dynamics brings a corrupted copy down the slope into the valley of its pattern.

Right, qudit classifier
(b) Learning: the training images with their classes fix the Hermitian operators, the pixel operator X_ij of every
    pixel and the class operator Y_k of every class (schematic, with three training images).
(d) Energy readout: a new image x and the class vector y^(k) of every candidate class k set the data Hamiltonian
    H_k = H_D(x, y^(k)) of one qudit of d levels, whose lowest eigenvalue is the class energy E_k. The plot shows the
    ten computed class energies of one test image for the stored operators trained on the energy loss. The lowest
    one is at the predicted class, which is the true class.
(e) Measurement readout: the image alone sets the class-free data Hamiltonian H_D(x, 0), and the class operators are
    measured in its ground state, the class-free state. The plot shows the ten computed values ybar_k + kappa f_k of
    the same test image.

The plots of panels (d) and (e) are data. The script recomputes the ten class energies in double precision with the
package (Quimera.jax) from the stored operators, checks that their minimum is at the stored prediction and at the
true class, and stores them in results/concept_energies.npz together with the stored single-precision class
energies. The image is the first test image of the digit EXAMPLE_CLASS that the energy readout classifies correctly.
--from-stored redraws the figure from that file alone.

Output: figures/fig_concept.pdf, results/concept_energies.npz.
Run:  python scripts/plot_fig_concept.py        (or  python scripts/plot_fig_concept.py --from-stored)
"""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("QUIMERAJAX_PRECISION", "double")

# Make the local implementation available for direct command-line use.
import sys
from pathlib import Path as _Path

_root = _Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_root / "src"), str(_root / "vendor")]
import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from plot_figures import BLUE, GREY, TWO_COLUMNS, use_paper_style

RED = "#b5342a"  # highlight colour of this figure
ORANGE = RED

REPOSITORY = Path(__file__).resolve().parents[1]
DATASET, DIMENSION, LOSS, SEED = "mnist", 8, "energy", 0
EXAMPLE_CLASS = 5  # digit of the test image of panels (d) and (e)


def compute(results, data_dir):
    """The ten class energies of the first correctly classified test image, recomputed in double precision."""
    from qudit_classifier.datasets import load_dataset
    from qudit_classifier.model import evaluate

    with np.load(Path(results) / f"{DATASET}_d{DIMENSION}_{LOSS}_seed{SEED}.npz") as run:
        data = load_dataset(DATASET, data_dir, int(run["n_train"]), int(run["n_test"]))
        classes, prediction = run["test_classes"], run["test_energy_prediction"]
        index = int(np.flatnonzero((prediction == classes) & (classes == EXAMPLE_CLASS))[0])
        class_vectors = run["class_vectors"].astype(float)
        out = evaluate(
            run["pixel_operators"].astype(complex),
            run["class_operators"].astype(complex),
            class_vectors,
            data.test[index : index + 1],
        )
        energies, stored = out["class_energies"][0], run["test_class_energies"][index]
        single_state, expectations = out["single_state_energies"][0], out["class_expectations"][0]
        assert single_state.argmin() == run["test_measurement_prediction"][index]
        # kappa f_k from the class vectors y^(k) = kappa (e_k - f): minus an off-diagonal entry of their matrix.
        frequency_term = -np.where(
            np.arange(len(class_vectors)) == 0, class_vectors[1], class_vectors[0]
        )
        assert (expectations + frequency_term).argmax() == single_state.argmin()
        assert (single_state - energies).min() > -1e-9
        # The class energy has its minimum at the predicted class, and the prediction is correct.
        assert energies.argmin() == stored.argmin() == prediction[index] == classes[index]
        np.testing.assert_allclose(energies, stored, atol=2e-3)
        # Illustration of panel (b): three test digits as stored patterns and a noisy copy of the first one.
        patterns = np.clip(data.test[:3] + data.mean, 0, 1)
        noise = np.random.default_rng(0).normal(0, 0.45, patterns[0].shape)
        np.savez_compressed(
            Path(results) / "concept_energies.npz",
            dataset=DATASET,
            d=DIMENSION,
            loss=LOSS,
            seed=SEED,
            test_index=index,
            true_class=int(classes[index]),
            predicted_class=int(prediction[index]),
            class_energies=energies,
            single_state_energies=single_state,
            class_expectations=expectations,
            frequency_term=frequency_term,
            stored_class_energies=stored,
            image=data.test[index] + data.mean,
            pattern_images=patterns,
            corrupted_image=np.clip(patterns[0] + noise, 0, 1),
            train_images=np.clip(data.train[:3] + data.mean, 0, 1),
            train_classes=data.train_classes[:3],
        )


def arrow(axis, start, end, colour="k", width=1.0, style="-|>", scale=8, **kwargs):
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=scale,
            color=colour,
            lw=width,
            shrinkA=0,
            shrinkB=0,
            **kwargs,
        )
    )


def thumbnail(axis, image, centre, width, height, edge=GREY):
    """A 28 x 28 image drawn at a point of the axis, in data coordinates."""
    box = axis.inset_axes(
        [centre[0] - width / 2, centre[1] - height / 2, width, height],
        transform=axis.transData,
        zorder=4,
    )
    box.imshow(image.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    box.set_xticks([]), box.set_yticks([])
    for spine in box.spines.values():
        spine.set_edgecolor(edge), spine.set_linewidth(0.8)


def blank(axis):
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 6)
    axis.axis("off")


def matrix_icon(axis, corner, cell=0.26, height_ratio=1.0, seed=0, step=0.15):
    """A small stack of grey d x d matrices, the learned Hermitian operators."""
    rng = np.random.default_rng(seed)
    for layer, shift in ((2, 2 * step), (1, step), (0, 0.0)):
        values = rng.uniform(0.25, 0.9, (4, 4))
        for i in range(4):
            for j in range(4):
                axis.add_patch(
                    plt.Rectangle(
                        (
                            corner[0] + shift + cell * i,
                            corner[1] + (shift + cell * j) * height_ratio,
                        ),
                        cell * 0.94,
                        cell * 0.94 * height_ratio,
                        facecolor=str(values[i, j]),
                        edgecolor="none",
                        zorder=3 - layer,
                    )
                )


def hopfield_storing(axis, patterns):
    """(a) left part: the stored patterns and the Hebbian rule that turns them into couplings."""
    blank(axis)
    for k in range(3):
        thumbnail(axis, patterns[k], (1.4 + 2.6 * k, 3.9), 2.3, 1.9, edge=BLUE)
        axis.text(
            1.4 + 2.6 * k,
            2.8,
            rf"$\boldsymbol{{\xi}}^{{({k + 1})}}$",
            ha="center",
            va="top",
            fontsize=9,
        )
    axis.text(4.0, 5.05, "stored patterns", ha="center", va="bottom", fontsize=8.5, color=BLUE)
    arrow(axis, (7.9, 3.9), (9.9, 3.9), width=1.0, clip_on=False)
    axis.text(8.9, 4.3, "Hebbian\nrule", ha="center", va="bottom", fontsize=7.5)
    axis.text(
        4.6,
        0.7,
        r"$J_{pq}=\frac{1}{N_{\mathrm{s}}}\sum_{n=1}^{N_{\mathrm{pat}}}\xi^{(n)}_p\,\xi^{(n)}_q$",
        ha="center",
        va="center",
        fontsize=9,
    )


def hopfield_network(axis):
    """(a) right part: Ising spins coupled by J_pq."""
    n = 6
    angles = np.pi / 2 + 2 * np.pi * np.arange(n) / n
    xy = np.c_[np.cos(angles), np.sin(angles)]
    spins = (1, -1, 1, 1, -1, 1)
    for i in range(n):
        for j in range(i + 1, n):
            axis.plot(*xy[[i, j]].T, color=GREY, lw=0.5, alpha=0.6, zorder=1)
    for (x, y), s in zip(xy, spins):
        axis.add_patch(plt.Circle((x, y), 0.27, facecolor="white", edgecolor="k", lw=0.8, zorder=2))
        arrow(
            axis,
            (x, y - 0.2 * s),
            (x, y + 0.2 * s),
            colour=BLUE if s > 0 else RED,
            width=1.0,
            scale=4.5,
            zorder=3,
        )
    axis.text(xy[0, 0] + 0.38, xy[0, 1] + 0.2, r"$s_p=\pm1$", fontsize=9, ha="left", va="center")
    axis.text(
        0.0,
        -0.05,
        r"$J_{pq}$",
        fontsize=9,
        ha="center",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
    )
    axis.set_xlim(-1.3, 1.6)
    axis.set_ylim(-1.35, 1.6)
    axis.set_aspect("equal")
    axis.axis("off")


def hopfield_landscape(axis, patterns, corrupted):
    """(c) Schematic energy over the configurations: a stored pattern in every valley, and a corrupted copy of the
    first pattern on the slope, which the dynamics brings down into the valley of its pattern."""
    q = np.linspace(0, 10, 600)
    minima = (1.8, 5.0, 8.2)
    energy = 1.0 - sum(
        np.exp(-((q - m) ** 2) / 0.9) * depth for m, depth in zip(minima, (1.0, 0.85, 0.95))
    )
    energy += 0.03 * (q - 5) ** 2 / 5
    axis.plot(q, energy, color="k", lw=1.2)
    for k, m in enumerate(minima):
        e = np.interp(m, q, energy)
        axis.plot(m, e, "o", color=BLUE, ms=4.5, zorder=3)
        thumbnail(axis, patterns[k], (m, e - 0.36), 1.25, 0.4, edge=BLUE)
        axis.text(
            m + 0.85,
            e - 0.36,
            rf"$\boldsymbol{{\xi}}^{{({k + 1})}}$",
            ha="left",
            va="center",
            fontsize=9,
        )
    start = 2.75
    e0 = np.interp(start, q, energy)
    thumbnail(axis, corrupted, (start + 0.2, e0 + 0.1), 1.25, 0.4, edge=RED)
    arrow(
        axis,
        (start - 0.45, e0 - 0.2),
        (minima[0] + 0.5, np.interp(minima[0] + 0.5, q, energy) + 0.1),
        colour=RED,
        width=1.1,
        connectionstyle="arc3,rad=0.2",
    )
    axis.text(
        start + 0.2, e0 + 0.36, "corrupted copy", fontsize=8, ha="center", va="bottom", color=RED
    )
    axis.set_xlim(0, 10)
    axis.set_ylim(-0.95, 1.7)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel(r"spin configuration $\boldsymbol{s}$", labelpad=3)
    axis.set_ylabel(r"energy $E(\boldsymbol{s})$", labelpad=3)
    axis.tick_params(which="both", top=False, right=False)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def qudit_learning(axis, images, classes):
    """(b) Match the pixel and class coordinates to their respective operators."""
    blank(axis)
    # The panel spans 10 units horizontally and 6 vertically. Draw the annotations
    # in points to keep their stroke widths and geometry consistent in print.
    width_pt, height_pt = axis.get_window_extent().size * 72 / axis.figure.dpi
    dx, dy = 10 / width_pt, 6 / height_pt
    side = 28.0
    pitch = side / 10
    size = side / 28
    row, col = 17, 18  # zero-based pixel indices, shared by all three images
    image_top, strip_top = 9.6, 40.3
    strip_height = 3.35
    frame_stroke = 0.86
    frame_width = size + frame_stroke
    halo = 0.22
    outer = frame_width + frame_stroke + halo
    for n in range(3):
        left = 18.0 + 34 * n
        cx = left + side / 2
        thumbnail(axis, images[n], (cx * dx, 6 - (image_top + side / 2) * dy), side * dx, side * dy)
        px, py = left + (col + 0.5) * size, image_top + (row + 0.5) * size
        # The opening in the red frame is one pixel wide. A narrow white
        # outline keeps the frame legible against either a dark or a light stroke.
        for color, lw, width in (("white", halo, outer), (RED, frame_stroke, frame_width)):
            axis.add_patch(
                plt.Rectangle(
                    ((px - width / 2) * dx, 6 - (py + width / 2) * dy),
                    width * dx,
                    width * dy,
                    fill=False,
                    edgecolor=color,
                    linewidth=lw,
                    zorder=7,
                )
            )
        active = int(classes[n])
        for k in range(10):
            axis.add_patch(
                plt.Rectangle(
                    ((left + pitch * k + 0.16) * dx, 6 - (strip_top + strip_height) * dy),
                    (pitch - 0.32) * dx,
                    strip_height * dy,
                    facecolor=RED if k == active else "0.86",
                    edgecolor="none",
                )
            )
        cy = strip_top + strip_height / 2
        kx = left + (active + 0.5) * pitch
        for color, lw in (("white", 1.15), (RED, 0.6)):
            axis.add_patch(
                plt.Rectangle(
                    ((kx - 1.85) * dx, 6 - (cy + 2.3) * dy),
                    3.7 * dx,
                    4.6 * dy,
                    fill=False,
                    edgecolor=color,
                    linewidth=lw,
                    zorder=7,
                )
            )
        axis.text(cx * dx, 6 - 48.6 * dy, f"class {active}", ha="center", va="top", fontsize=8)
        if n == 0:
            for label, ty, points in (
                (r"$x_{ij}$", 22.0, [(11.8, 22.0), (px - 1.3, py)]),
                (r"$y_k$", 45.7, [(11.8, 45.7), (kx - 4.3, 45.7), (kx - 1.85, cy + 2.3)]),
            ):
                axis.text(
                    5.1 * dx, 6 - ty * dy, label, fontsize=9.5, color=RED, ha="center", va="center"
                )
                xs, ys = np.array(points).T
                for color, lw in (("white", 1.15), (RED, 0.6)):
                    axis.plot(
                        xs * dx,
                        6 - ys * dy,
                        color=color,
                        lw=lw,
                        zorder=6,
                        solid_capstyle="butt",
                        solid_joinstyle="round",
                    )
    axis.text(
        2.3, 5.25, "training images with their classes", ha="center", va="bottom", fontsize=8.5
    )
    arrow(axis, (3.85, 3.9), (4.8, 3.9), width=1.0)
    axis.text(4.3, 4.3, "training", ha="center", va="bottom", fontsize=8)
    # Both vectors are expressed in the same d^2-element matrix basis.
    for cx, label, expansion, seed in (
        (6.10, r"pixel operator $(i,j)$", r"$\hat X_{ij}=\mathbf{w}_{ij}\cdot\hat{\boldsymbol{\Lambda}}$", 1),
        (8.68, r"class operator $k$", r"$\hat Y_k=\mathbf{v}_k\cdot\hat{\boldsymbol{\Lambda}}$", 2),
    ):
        axis.text(cx, 5.25, label, ha="center", va="bottom", fontsize=8.5)
        matrix_icon(axis, (cx - 0.37, 2.76), cell=0.15, height_ratio=dy/dx, seed=seed, step=0.07)
        axis.text(cx, 1.26, expansion, ha="center", va="center", fontsize=10.3)


def qudit_unit(axis, image, mode):
    """Narrow schematic of one readout, to the left of its computed plot. mode "energy": the image with the class
    vector of every candidate class k gives K data Hamiltonians H_k, each with its class energy E_k. mode
    "measurement": the image alone gives the class-free data Hamiltonian H_D(x, 0), and the class operators are
    measured in its ground state, the class-free state."""
    blank(axis)
    thumbnail(axis, image, (5.0, 4.75), 7.0, 2.1)
    axis.text(5.0, 3.55, r"new image $\boldsymbol{x}$", ha="center", va="top", fontsize=8.5)
    arrow(axis, (5.0, 2.8), (5.0, 2.3), width=0.9)
    if mode == "energy":
        axis.text(
            5.0,
            2.15,
            r"$\hat H_k=\hat H_{\mathscr{D}}(\boldsymbol{x},\boldsymbol{y}^{(k)})$",
            ha="center",
            va="top",
            fontsize=8.5,
        )
        axis.text(5.0, 1.35, r"$k=1,\dots,K$", ha="center", va="top", fontsize=8.5)
        axis.text(5.0, 0.55, r"energies $E_k$", ha="center", va="top", fontsize=8.5, color=RED)
    else:
        axis.text(
            5.0,
            2.15,
            r"$\hat H_{\varnothing}=\hat H_{\mathscr{D}}(\boldsymbol{x},\boldsymbol{0})$",
            ha="center",
            va="top",
            fontsize=8.5,
        )
        axis.text(5.0, 1.35, "ground state", ha="center", va="top", fontsize=8.5)
        axis.text(5.0, 0.55, r"measure $\bar y_k$", ha="center", va="top", fontsize=8.5, color=RED)


def plot_class_energies(axis, stored):
    """Level diagram of the ten computed class energies E_k of the test image, measured from the lowest."""
    energies = stored["class_energies"] - stored["class_energies"].min()
    lowest = int(stored["class_energies"].argmin())
    for k in range(10):
        axis.plot(
            [k - 0.36, k + 0.36],
            [energies[k]] * 2,
            color=RED if k == lowest else BLUE,
            lw=2.4 if k == lowest else 1.6,
            solid_capstyle="butt",
        )
    axis.set_xticks(range(10))
    axis.get_xticklabels()[lowest].set_color(RED)
    axis.set_xlim(-0.7, 9.7)
    top = energies.max()
    axis.set_ylim(-0.09 * top, 1.3 * top)
    axis.set_xlabel(r"candidate class $k$ (digit)", labelpad=2)
    axis.set_ylabel(r"$E_k$ above the lowest", labelpad=1)
    axis.tick_params(axis="x", which="both", top=False, length=0, labelsize=7)
    axis.tick_params(axis="y", labelsize=7)
    axis.text(
        0.5,
        0.97,
        r"$\arg\min_k E_k$",
        transform=axis.transAxes,
        color=RED,
        fontsize=8.5,
        ha="center",
        va="top",
    )


def plot_class_expectations(axis, stored):
    """Bars of the ten measured values ybar_k + kappa f_k of the test image in the class-free state; the largest one
    is the class of lowest single-state energy."""
    measured = stored["class_expectations"] + stored["frequency_term"]
    largest = int(measured.argmax())
    axis.bar(
        range(10), measured, width=0.7, color=[RED if k == largest else BLUE for k in range(10)]
    )
    axis.axhline(0, color="k", lw=0.5)
    axis.set_xticks(range(10))
    axis.get_xticklabels()[largest].set_color(RED)
    axis.set_xlim(-0.7, 9.7)
    span = np.abs(measured).max()
    axis.set_ylim(-0.75 * span, 1.45 * span)
    axis.set_xlabel(r"class $k$ (digit)", labelpad=2)
    axis.set_ylabel(r"$\bar y_k+\kappa f_k$", labelpad=1)
    axis.tick_params(axis="x", which="both", top=False, length=0, labelsize=7)
    axis.tick_params(axis="y", labelsize=7)
    axis.text(
        0.5,
        0.97,
        r"$\arg\max_k\,(\bar y_k+\kappa f_k)$",
        transform=axis.transAxes,
        color=RED,
        fontsize=8.5,
        ha="center",
        va="top",
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=REPOSITORY / "results")
    parser.add_argument("--data", type=Path, default=REPOSITORY / "data")
    parser.add_argument("--figures", type=Path, default=REPOSITORY / "figures")
    parser.add_argument("--from-stored", action="store_true")
    args = parser.parse_args()
    if not args.from_stored:
        compute(args.results, args.data)
    with np.load(args.results / "concept_energies.npz") as f:
        stored = {key: f[key] for key in f.files}
    use_paper_style()
    fig = plt.figure(figsize=(TWO_COLUMNS, 3.3))
    # two columns: the Hopfield network (left third) and the qudit classifier (right); two rows: learned once, then used
    split = 0.352
    hopfield_top = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.25, 0.85),
        left=0.04,
        right=split - 0.012,
        top=0.925,
        bottom=0.66,
        wspace=0.12,
    )
    qudit_top = fig.add_gridspec(1, 1, left=split + 0.02, right=0.99, top=0.925, bottom=0.66)
    hopfield_bottom = fig.add_gridspec(
        1, 1, left=0.062, right=split - 0.02, top=0.455, bottom=0.135
    )
    qudit_bottom = fig.add_gridspec(
        1,
        4,
        width_ratios=(0.62, 1.0, 0.62, 1.0),
        left=split + 0.025,
        right=0.99,
        top=0.455,
        bottom=0.135,
        wspace=0.62,
    )
    storing, network = (fig.add_subplot(hopfield_top[0, column]) for column in range(2))
    learning = fig.add_subplot(qudit_top[0, 0])
    landscape = fig.add_subplot(hopfield_bottom[0, 0])
    unit_energy, levels, unit_measurement, bars = (
        fig.add_subplot(qudit_bottom[0, column]) for column in range(4)
    )
    hopfield_storing(storing, stored["pattern_images"])
    hopfield_network(network)
    qudit_learning(learning, stored["train_images"], stored["train_classes"])
    hopfield_landscape(landscape, stored["pattern_images"], stored["corrupted_image"])
    qudit_unit(unit_energy, stored["image"], "energy")
    plot_class_energies(levels, stored)
    qudit_unit(unit_measurement, stored["image"], "measurement")
    plot_class_expectations(bars, stored)
    # titles of the columns and rows, and the divider between the two models
    fig.text(
        (0.03 + split) / 2,
        0.995,
        "Hopfield network",
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        (split + 0.99) / 2,
        0.995,
        "Qudit classifier",
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.004,
        0.79,
        "learned once",
        rotation=90,
        ha="left",
        va="center",
        fontsize=8.5,
        style="italic",
    )
    fig.text(
        0.004,
        0.3,
        "used on a new input",
        rotation=90,
        ha="left",
        va="center",
        fontsize=8.5,
        style="italic",
    )
    fig.add_artist(plt.Line2D([split, split], [0.02, 0.985], color=GREY, lw=0.6, ls=(0, (4, 3))))
    # the one construction that the two readouts share
    centre = (split + 0.99) / 2
    fig.text(
        centre,
        0.625,
        r"the same operators give the data Hamiltonian of any image $\boldsymbol{x}$ with any class vector $\boldsymbol{y}$",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    fig.text(
        centre,
        0.555,
        r"$\hat H_{\mathscr{D}}(\boldsymbol{x},\boldsymbol{y})=\frac{1}{2}\sum_{i,j=1}^{L}(\hat X_{ij}-x_{ij}\mathbb{1})^2"
        r"+\frac{1}{2}\sum_{k'=1}^{K}(\hat Y_{k'}-y_{k'}\mathbb{1})^2$",
        ha="center",
        va="center",
        fontsize=9,
    )
    for axis, letter, x, y in (
        (storing, "(a)", -0.02, 1.0),
        (learning, "(b)", 0.0, 1.0),
        (landscape, "(c)", -0.14, 1.08),
        (unit_energy, "(d)", 0.0, 1.08),
        (unit_measurement, "(e)", 0.0, 1.08),
    ):
        axis.text(x, y, letter, transform=axis.transAxes, ha="left", va="top")
    args.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figures / "fig_concept.pdf")
    plt.close(fig)
    print(
        "saved",
        args.figures / "fig_concept.pdf",
        "| test image",
        int(stored["test_index"]),
        "class",
        int(stored["true_class"]),
        "| class energies above the lowest:",
        np.round(stored["class_energies"] - stored["class_energies"].min(), 2),
    )


if __name__ == "__main__":
    main()
