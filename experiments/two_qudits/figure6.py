"""Supplementary plot for Sec. IV B (the paper gives the result in words): balanced test accuracy on pairs of MNIST images (same or different digit) for two qudits
and the four couplings, from the compact stored results. NumPy and Matplotlib only.

usage: python experiments/two_qudits/figure6.py OUTPUT.pdf
Filled symbols: energy readout; open symbols: measurement readout; means over the initialisations with one sample
standard deviation. Dashed line: bound of 75 % for a sum of two single-qudit scores; dotted line: 50 %.
The plotted values are the rows of stored/fig6_pairs_values.csv.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stored

MODELS = [("uncoupled", "uncoupled"), ("induced", "induced"), ("explicit", "explicit"), ("twobody_class", "two-body")]
DIMS = [4, 6, 8]
INITIALISATIONS = {4: 3, 6: 3, 8: 1}       # expected number of runs; the induced coupling at d = 6 has one

dest = Path(sys.argv[1])
dest.parent.mkdir(parents=True, exist_ok=True)
runs = stored.load("pairs")
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42})
colours = {4: "#0072B2", 6: "#D55E00", 8: "#009E73"}
markers = {4: "o", 6: "s", 8: "^"}
fig, ax = plt.subplots(figsize=(3.37, 2.6))
for i, (key, label) in enumerate(MODELS):
    for j, d in enumerate(DIMS):
        seeds = [s for s in range(3) if ("same", d, key, s) in runs]
        assert len(seeds) == (1 if (key, d) == ("induced", 6) else INITIALISATIONS[d]), (key, d, seeds)
        acc = [stored.accuracies(runs["same", d, key, s]) for s in seeds]
        x = i + (j - 1) * 0.2
        for readout, dx, filled in (("energy", -0.035, True), ("measurement", 0.035, False)):
            # with 5 000 test pairs of each label the balanced accuracy is a multiple of 0.01 per cent
            v = [round(100 * a["bal_" + readout], 2) for a in acc]
            mean = float(np.mean(v)) if len(v) > 1 else v[0]
            sd = float(np.std(v, ddof=1)) if len(v) > 1 else None
            ax.errorbar(x + dx, mean, yerr=sd, fmt=markers[d], ms=4.2, mew=0.9, lw=0.8, capsize=1.5,
                        color=colours[d], mfc=colours[d] if filled else "white", zorder=3)
ax.axhline(75, color="0.25", lw=0.8, ls="--", zorder=1)
ax.axhline(50, color="0.5", lw=0.8, ls=":", zorder=1)
ax.set_xticks(range(len(MODELS)))
ax.set_xticklabels([m[1] for m in MODELS])
ax.set_ylabel("balanced test accuracy (%)")
ax.set_ylim(44, 100)
ax.set_xlim(-0.5, len(MODELS) - 0.5)
ax.tick_params(direction="in", length=3)
handles = [plt.Line2D([], [], marker=markers[d], ls="", ms=4.2, mew=0.9, color=colours[d], label=f"$d={d}$") for d in DIMS]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.16), frameon=False, handletextpad=0.2, borderaxespad=0.3)
fig.tight_layout(pad=0.3)
fig.savefig(dest, metadata={"CreationDate": None})
print("Pair plot written to", dest)
