"""Draw the exact-probability dimension sweep and the eight-level shot study.

The two readouts in each row use identical trained operators. The six
eight-level references occur in both comparisons and must agree seed by seed.
Inputs are counts on 10,000 test examples. No test shots are sampled.
"""

import csv
import os
from pathlib import Path
import sys

os.environ["SOURCE_DATE_EPOCH"] = "1797897600"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

DIMS = (2, 3, 4, 6, 8, 16, 32)
SHOTS = ("1", "10", "100", "1000", "")
DATASETS = ("mnist", "fashion")
HERE = Path(__file__).resolve().parent
ink = "#142939"
blue, orange = "#165485", "#BE5009"
styles = (("energy", blue, "o", "-"), ("measurement", orange, "s", (0, (3.3, 1.65))))
reference = "#EDF3F7"


def read_rows():
    """Validate identities and counts, including the shared exact references."""
    with (HERE / "summary.csv").open(newline="") as stream:
        dims = list(csv.DictReader(stream))
    with (HERE.parent / "shots/readouts.csv").open(newline="") as stream:
        shots = list(csv.DictReader(stream))
    assert len(dims) == 18 and len(shots) == 30
    assert {(r["dataset"], int(r["d"]), int(r["seed"])) for r in dims} == {
        (ds, d, s) for ds in DATASETS for d in DIMS for s in range(3 if d == 8 else 1)
    }
    assert {(r["dataset"], r["shots_per_basis"], int(r["seed"])) for r in shots} == {
        (ds, b, s) for ds in DATASETS for b in SHOTS for s in range(3)
    }
    assert all(
        r["training"] == "energy" and r["source"] == "exact_born_probabilities" for r in dims
    )
    assert all(r["d"] == "8" for r in shots)
    keys = ("dataset", "seed", "energy_correct", "measurement_correct", "disagreements")

    def refs(rows):
        return sorted(tuple(r[k] for k in keys) for r in rows)

    assert refs(r for r in dims if r["d"] == "8") == refs(
        r for r in shots if not r["shots_per_basis"]
    )
    return dims, shots


def draw(dest):
    """Lay out four panels at the final width of one manuscript column."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dims, shots = read_rows()
    for filename, rows in [("figure2.csv", dims), ("figure2_shots.csv", shots)]:
        with (dest.parent / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=rows[0].keys(), lineterminator="\n" if rows is shots else "\r\n"
            )
            writer.writeheader()
            writer.writerows(rows)

    W, H = 246 * 72 / 72.27, 448
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.linewidth": 0.52,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 2.45,
            "ytick.major.size": 2.45,
            "xtick.major.width": 0.48,
            "ytick.major.width": 0.48,
            "xtick.major.pad": 3.9,
            "ytick.major.pad": 2.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
        }
    )
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=300)

    left, right, edge, ref = 33.5, 241, 201, 208

    # Positions are PDF points at the width of one REVTeX column.
    def axes(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    def accuracy(rows, ds, key, value, readout):
        runs = sorted(
            (int(r["seed"]), int(r[readout + "_correct"]) / 100.0)
            for r in rows
            if r["dataset"] == ds and r[key] == str(value)
        )
        assert runs and [k for k, _ in runs] == list(range(len(runs)))
        return np.array([a for _, a in runs])

    def draw_series(ax, ds, mode):
        """Show sample standard deviations only where multiple seeds are available."""
        if mode == "dims":
            rows, key, vals = dims, "d", DIMS
        else:
            rows, key = shots, "shots_per_basis"
            vals = SHOTS[:-1] if mode == "shots" else ("",)
        for k, (name, col, marker, line) in enumerate(styles):
            points = [accuracy(rows, ds, key, v, name) for v in vals]
            means = [np.mean(p) for p in points]
            dx = -1 if k == 0 else 1
            if mode == "exact":
                x = [0.5 + dx * 0.14]
            elif mode == "shots":
                # A multiplicative shift gives equal offsets in printed space.
                x = np.asarray(vals, float) * 10 ** (dx * 0.079)
            else:
                x = np.asarray(vals)
            ax.plot(x, means, lw=1.02, ls=line, c=col, zorder=2)
            for xv, p in zip(x, points):
                if len(p) > 1:
                    ax.errorbar(
                        xv,
                        p.mean(),
                        yerr=p.std(ddof=1),
                        fmt="none",
                        capsize=2,
                        elinewidth=0.78,
                        capthick=0.78,
                        ecolor=col,
                        zorder=3,
                    )
            ax.plot(
                x,
                means,
                ls="none",
                marker=marker,
                ms=3.3 if k == 0 else 3.8,
                mec=col,
                mfc=col if k == 0 else "white",
                mew=0.85,
                zorder=5 - k,
            )

    def small_panel(ax, ds, y, isref=False):
        """Match the detail to the centres of the two largest budgets and the reference."""
        # The detail uses exactly the main axis centres of the 100 and 1000 shot groups.
        if isref:
            det = axes(ref, y + 7, right - ref, 26)
            det.patch.set_visible(False)
            det.set_xlim(0, 1)
            det.set_yticks([])
            centers = [0.5]
        else:
            x0 = ax.transData.transform((10**1.55, 0))[0] * 72 / fig.dpi
            det = axes(x0, y + 7, edge - x0, 26)
            det.patch.set_visible(False)
            det.set_xscale("log", base=10)
            det.set_xlim(10**1.55, ax.get_xlim()[1])
            det.set_yticks([96.1, 96.3] if ds == "mnist" else [86.3, 86.9])
            centers = [100, 1000]
        det.set_ylim((96.04, 96.40) if ds == "mnist" else (86.20, 87.05))
        det.set_xticks(centers, [""] * len(centers))
        det.minorticks_off()
        det.tick_params(labelsize=7.1, length=1.7, pad=1.8)
        for side, sp in det.spines.items():
            sp.set_visible(side in ("bottom", "left") and not (isref and side == "left"))
            sp.set_linewidth(0.45)
        for value, center in zip(("",) if isref else SHOTS[2:4], centers):
            runs = accuracy(shots, ds, "shots_per_basis", value, "energy")
            offsets = np.arange(-1, 2)
            xp = center + offsets * 0.196 if isref else center * 10 ** (0.134 * offsets)
            det.plot(
                xp, runs, ls="none", marker="o", ms=3.15, mfc="white", mec=blue, mew=0.79, zorder=3
            )
            assert np.all((runs > det.get_ylim()[0]) & (runs < det.get_ylim()[1]))
            assert (
                abs(
                    ax.transData.transform((center, 0))[0] - det.transData.transform((center, 0))[0]
                )
                < 0.001
            )

    for i, ds in enumerate(DATASETS):
        for j in range(2):
            n = 2 * i + j
            h = 72 if j == 0 else 80
            y = H - 21 - n * 105 + j * 4 - h
            ax = axes(left, y, (edge if j else right) - left, h)
            limits = (68.5, 101) if i == 0 else (65.5, 90.5)
            ax.set_ylim(limits)
            ax.set_yticks([70, 80, 90, 100] if i == 0 else [70, 80, 90])
            ax.set_ylabel("Accuracy (%)", va="center")
            ax.yaxis.set_label_coords((7.8 - left) / (edge - left if j else right - left), 0.5)
            ax.text(
                0.029,
                0.925,
                "(" + "abcd"[n] + ")",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8.5,
                weight="bold",
            )
            if not j:
                ax.set_xscale("log", base=2)
                ax.set_xticks([2, 4, 8, 16, 32], [rf"$2^{k}$" for k in range(1, 6)])
                ax.minorticks_off()
                # Measured non-power-of-two dimensions retain their own ticks.
                ax.set_xticks([3, 6], minor=True)
                ax.tick_params(which="minor", length=1.5, width=0.44)
                ax.set_xlim(1.81, 35.6)
                draw_series(ax, ds, "dims")
                ax.set_xlabel(r"Qudit dimension $d$", labelpad=0.8)
                ax.text(
                    0.955,
                    0.125,
                    ("MNIST", "Fashion-MNIST")[i],
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8.9,
                )
            else:
                ax.set_xscale("log", base=10)
                ax.set_xticks([1, 10, 100, 1000], [rf"$10^{k}$" for k in range(4)])
                ax.minorticks_off()
                ax.set_xlim(10**-0.30, 10**3.30)
                ax.set_xlabel(r"Training shots per basis at $d=8$", labelpad=0.8)
                draw_series(ax, ds, "shots")
                # Exact probabilities have no finite shot count and use a separate axis.
                exact = axes(ref, y, right - ref, h)
                exact.set_facecolor(reference)
                exact.set_xlim(0, 1)
                exact.set_ylim(limits)
                exact.set_xticks([0.5], ["Exact"])
                exact.tick_params(axis="x", length=0, pad=4.6)
                exact.set_yticks([])
                draw_series(exact, ds, "exact")
                small_panel(ax, ds, y)
                small_panel(exact, ds, y, True)
    handles = [
        Line2D(
            [],
            [],
            c=col,
            ls=ls,
            marker=marker,
            ms=3.6,
            mew=0.85,
            mfc=col if k == 0 else "white",
            lw=1.05,
            label=name.capitalize() + " readout",
        )
        for k, (name, col, marker, ls) in enumerate(styles)
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.006),
        handlelength=2.2,
        handletextpad=0.48,
        columnspacing=1.65,
        fontsize=8.9,
    )
    fig.canvas.draw()
    for item in fig.findobj(plt.Text):
        if item.get_visible() and item.get_text() and item.get_text().strip():
            b = item.get_window_extent(fig.canvas.get_renderer())
            assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.x1 and b.y1 <= fig.bbox.y1, item
    fig.savefig(dest, metadata={"Title": "Test accuracy versus qudit dimension and training shots"})
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]).resolve())
