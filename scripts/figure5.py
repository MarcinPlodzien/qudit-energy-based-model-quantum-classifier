"""Draw Figure 5 from stored arrays. Pass --check-paths to verify individual trajectories."""

import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "scripts"))
import plot_fig_descent as descent
from plot_figures import FASHION_NAMES

dest = Path(sys.argv[1]).resolve()
os.environ["SOURCE_DATE_EPOCH"] = "1797897600"
s = dict(np.load(repo / "results/minima_summary.npz"))
if "--check-paths" in sys.argv:
    with tempfile.TemporaryDirectory() as td:
        raw = descent.collect(Path(td) / "direct.npz")
        assert set(s) == set(raw)
        for k in raw:
            np.testing.assert_array_equal(s[k], raw[k])
    print("All", len(s), "arrays identical to the data reconstructed from 28 saved runs.")
# Final size in PDF points. Use the same display range for every 28 x 28
# prototype. None of the pixels, descent times or endpoints are resampled.
W, H = 504, 182
plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 9.5, "pdf.fonttype": 42, "axes.labelsize": 10,
    "axes.linewidth": 0.65, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
fig = plt.figure(figsize=(W / 72, H / 72))


def axes(x, y, w, h):
    return fig.add_axes([x/W, y/H, w/W, h/H])


def text(x, y, label, **kw):
    fig.text(x/W, y/H, label, **kw)


def tag(x, y, letter):
    text(x, y, f"({letter})", weight="bold", size=10)


# Two rows per data set. The stored classes determine the labels.
for i, (prefix, cols) in enumerate([("", 5), ("fashion_", 4)]):
    tag(0.5, 170 - 92*i, "ab"[i])
    for n, (k, img) in enumerate(zip(s[prefix+"minimum_classes"], s[prefix+"minimum_images"])):
        row, col = divmod(n, cols)
        x, y = 16 + (col + 0.5) * 157 / cols, 152 - 92*i - row * 42
        ax = axes(x - 14, y, 28, 28)
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, interpolation="none")
        ax.set_axis_off()
        text(x, y-1.6, FASHION_NAMES[k] if prefix else str(k), size=8.6, ha="center", va="top")

# The four line styles remain distinguishable in a monochrome print.
tag(204, 172, "c")
ax = axes(204, 29, 129, 138)
traces = {7: ("#14669B", "-"), 2: ("#008860", (0, (4, 1.7))),
          1: ("#914D91", (0, (4, 1.5, 1.1, 1.5))), 0: ("#DE6300", (0, (1.3, 1.2)))}
for n, k in enumerate(s["path_classes"]):
    t, e = s[f"path{n}_time"], s[f"path{n}_energy"]
    assert np.max(np.diff(e)) < 1e-8
    c, ls = traces[k]
    ax.plot(t, e, color=c, ls=ls, lw=1.45, label="Digit " + str(k))
ax.set_xscale("function", functions=(
    lambda t: np.log1p(10 * np.maximum(-0.0999, t)), lambda x: np.expm1(x) / 10
))
ticks = [0, 0.2, 1, 5, 50, 450]
ax.set_xticks(ticks, [str(t) for t in ticks])
ax.set(xlim=(0, 510), ylim=(56, 97), yticks=[60, 70, 80, 90])
ax.set_xlabel(r"Descent time $t$", labelpad=2)
ax.set_ylabel(r"$E(\mathbf{x},\mathbf{y})$", labelpad=1.5)
ax.legend(frameon=False, loc="upper right", fontsize=9, handletextpad=0.48,
          borderaxespad=0.45, handlelength=2.2, labelspacing=0.4)

# Show both objectives with a common key and a common pair of axes.
tag(372, 172, "d")
styles = [
    dict(ls="-", marker="o", ms=3.45, mew=0.3, lw=1.25, color="#155682"),
    dict(ls=(0, (3, 1.4)), marker="s", ms=5, mew=0.9, lw=1.1, mfc="white", color="#C65110"),
]
for i, (dataset, name) in enumerate([("mnist", "MNIST"), ("fashion", "Fashion-MNIST")]):
    ax = axes(372, 104-i*75, 128, 63)
    ax.axhline(10, ls=(0, (1.5, 1.8)), lw=0.72, color="#444444")
    for loss, style in reversed(list(zip(["energy", "measurement"], styles))):
        ax.plot(s["dimensions"], s[f"{dataset}_{loss}_number_of_minima"], **style)
    ax.set_xscale("log", base=2)
    ax.set_xticks(s["dimensions"], [str(d) for d in s["dimensions"]])
    ax.minorticks_off()
    ax.set(xlim=(1.74, 36), ylim=(0, 15), yticks=[0, 5, 10, 15])
    ax.text(0.957, 0.078, name, size=8.6, ha="right", transform=ax.transAxes)
    if i == 0:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel(r"Qudit dimension $d$", labelpad=2)
text(346, 98, "Number of minima", ha="center", va="center", rotation=90)
fig.legend(
    handles=[Line2D([], [], label=label, **style)
             for label, style in zip([r"$\mathcal{L}_{\mathrm{en}}$", r"$\mathcal{L}_{\mathrm{meas}}$"], styles)],
    loc="center right", bbox_to_anchor=(1.002, 0.961), ncol=2, frameon=False,
    fontsize=10, handletextpad=0.45, columnspacing=1.45, handlelength=1.8,
)
fig.savefig(dest, metadata={"Title": "Energy minima of the single-qudit classifier"})
