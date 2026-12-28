"""Draw Figure 5 (prototypes and numbers of minima) from stored arrays. Pass --check-paths to verify them against the saved runs."""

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
W, H = 246, 312
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 8.5, "pdf.fonttype": 42,
    "axes.labelsize": 8.5, "axes.linewidth": 0.65, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.labelsize": 8, "ytick.labelsize": 8})
fig = plt.figure(figsize=(W/72, H/72))
axes = lambda x, y, w, h: fig.add_axes([x/W, y/H, w/W, h/H])
text = lambda x, y, t, **k: fig.text(x/W, y/H, t, **k)
for i, (prefix, cols) in enumerate([("", 5), ("fashion_", 4)]):
    text(0, 302 - 93*i, f"({'ab'[i]})", weight="bold", size=9.5, va="center")
    for n, (k, img) in enumerate(zip(s[prefix+"minimum_classes"], s[prefix+"minimum_images"])):
        row, col = divmod(n, cols)
        x, y = 22 + (col + .5) * 222 / cols, 278 - 93*i - row * 45
        ax = axes(x - 16, y, 32, 32); ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, interpolation="none"); ax.set_axis_off()
        text(x, y - 1.5, FASHION_NAMES[k] if prefix else str(k), size=8, ha="center", va="top")
text(0, 116, "(c)", weight="bold", size=9.5, va="center")
styles = [dict(ls="-", marker="o", ms=3.3, mew=.3, lw=1.2, color="#155682"),
          dict(ls=(0, (3, 1.4)), marker="s", ms=4.8, mew=.9, lw=1.1, mfc="white", color="#C65110")]
for i, (ds, name) in enumerate([("mnist", "MNIST"), ("fashion", "Fashion-MNIST")]):
    ax = axes(30 + 110*i, 26, 104, 80); ax.axhline(10, ls=(0, (1.5, 1.8)), lw=.72, color="#444444")
    for loss, st in reversed(list(zip(["energy", "measurement"], styles))):
        ax.plot(s["dimensions"], s[f"{ds}_{loss}_number_of_minima"], **st)
    ax.set_xscale("log", base=2); ax.set_xticks(s["dimensions"], [str(d) for d in s["dimensions"]]); ax.minorticks_off()
    ax.set(xlim=(1.74, 36), ylim=(0, 15), yticks=[0, 5, 10, 15]); ax.text(.957, .078, name, size=8, ha="right", transform=ax.transAxes)
    ax.set_xlabel(r"Qudit dimension $d$", labelpad=2)
    if i: ax.tick_params(labelleft=False)
    else: ax.set_ylabel("Number of minima", labelpad=2)
fig.legend(handles=[Line2D([], [], label=l, **st) for l, st in zip([r"$\mathcal{L}_{\mathrm{en}}$", r"$\mathcal{L}_{\mathrm{meas}}$"], styles)],
    loc="center right", bbox_to_anchor=(1.0, 116/H), ncol=2, frameon=False, fontsize=9, handletextpad=.45, columnspacing=1.4, handlelength=1.8)
fig.savefig(dest, metadata={"Title": "Energy minima of the single-qudit classifier"})
