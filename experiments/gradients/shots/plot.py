"""Draw the eight-level training curve directly from per-seed test counts.

The log-scaled x axis contains only finite shot budgets. The dashed line is
the mean accuracy of the three exact-probability classifiers, evaluated with
the same readout. Thin offsets separate seed markers at a shared budget.
"""

import argparse
import os
from pathlib import Path
import matplotlib

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797897600")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from study import HERE, BUDGETS, SETS, SEEDS, aggregate, read_table


def curve(ax, budgets, mu, sd, points, ref, detail=False):
    """Reuse the same estimates in the full plot and high-budget enlargement."""
    blue, orange = "#1F4E79", "#BA5413"
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4e8", lw=0.46)
    ax.set_xscale("log")
    ax.set_xticks(budgets, [str(x) for x in budgets])
    ax.minorticks_off()
    border = 1.65 if detail else 1.53
    ax.set_xlim(budgets[0] / border, budgets[-1] * border)
    ax.axhline(ref, color=orange, lw=1 if detail else 1.15, ls=(0, (4, 2)), zorder=2)
    ax.errorbar(
        budgets,
        mu,
        yerr=sd,
        fmt="o-",
        markersize=3.1 if detail else 4,
        lw=1.05 if detail else 1.25,
        elinewidth=0.85,
        capsize=2.6,
        color=blue,
        zorder=4,
    )
    # Jitter the seed markers in log space. The line and error bars are
    # drawn at the true budgets and always use unshifted accuracies.
    for seed, values in enumerate(points):
        ax.scatter(
            budgets * 10 ** (-0.100, 0.045, 0.120)[seed],
            values,
            marker="o",
            s=12 if detail else 14,
            facecolors="white",
            edgecolors="#516574",
            linewidths=0.8,
            zorder=3,
        )
    ax.margins(y=0.16 if detail else 0.115)
    ax.yaxis.set_major_locator(
        matplotlib.ticker.MaxNLocator(nbins=3 if detail else 5, min_n_ticks=3)
    )
    if detail:
        ax.tick_params(labelsize=7.6, length=2.2, pad=2)
        ax.set_facecolor("#fafcfd")
        for edge in ax.spines.values():
            edge.set_visible(True)
            edge.set_linewidth(0.52)
            edge.set_color("#95a5b1")


def draw(rows, dest):
    """Show absolute accuracies and sample standard deviations across trainings."""
    means = aggregate(rows)
    blue, orange, ink = "#1F4E79", "#BA5413", "#1C2832"
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.labelsize": 10,
            "axes.labelcolor": ink,
            "axes.edgecolor": ink,
            "axes.linewidth": 0.62,
            "xtick.color": ink,
            "ytick.color": ink,
            "text.color": ink,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.04, 3.04))
    fig.subplots_adjust(left=0.085, right=0.983, top=0.797, bottom=0.168, wspace=0.265)
    budgets = np.array(BUDGETS)
    for ax, ds, title in zip(axes, SETS, ["(a)  MNIST", "(b)  Fashion-MNIST"]):
        stats = [r for r in means if r["dataset"] == ds]
        assert [r["shots_per_basis"] for r in stats] == [str(s) for s in BUDGETS] + [""]
        mu = np.array([r["accuracy_pct_mean"] for r in stats[:-1]])
        sd = np.array([r["accuracy_pct_sample_sd"] for r in stats[:-1]])
        ref = stats[-1]["accuracy_pct_mean"]
        ax.set_title(title, loc="left", fontsize=10.4, fontweight="bold", pad=5)
        raw = []
        for seed in SEEDS:
            group = [
                r
                for r in rows
                if r["dataset"] == ds and int(r["seed"]) == seed and r["shots_per_basis"] != ""
            ]
            assert [int(r["shots_per_basis"]) for r in group] == list(BUDGETS)
            raw.append([int(r["correct"]) / 100 for r in group])
        points = np.asarray(raw)
        curve(ax, budgets, mu, sd, points, ref)
        ax.set_xlabel("Training shots per basis")
        # A one-shot run can be several percentage points from the mean.
        # Magnify the high-budget region so that small bars stay visible.
        inset = ax.inset_axes([0.485, 0.17, 0.48, 0.455])
        curve(inset, budgets[-2:], mu[-2:], sd[-2:], points[:, -2:], ref, detail=True)
        inset.set_title("100 and 1,000 shots", fontsize=7.8, pad=3)
    axes[0].set_ylabel("Test accuracy (%)")
    handles = [
        Line2D([], [], color=blue, marker="o", ms=4, lw=1.25, label="Sampled training, mean ± SD"),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="white",
            mec="#516574",
            ms=4,
            label="Individual training runs",
        ),
        Line2D([], [], color=orange, ls=(0, (4, 2)), lw=1.15, label="Exact Born training, mean"),
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.515, 1.005),
        columnspacing=1.65,
        handletextpad=0.52,
        frameon=False,
        fontsize=8.7,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, metadata={"Title": "Test accuracy versus training shots per basis at d = 8"})
    if dest.suffix.lower() == ".pdf":
        fig.savefig(dest.with_suffix(".png"), dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(read_table(HERE / "runs.csv"), args.output)
