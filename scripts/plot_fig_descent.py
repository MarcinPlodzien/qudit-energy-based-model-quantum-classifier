"""Collect the arrays used in Figure 5, and four energy traces which are not drawn in the paper.

Each condition contains one joint descent per labelled test example and a
separate random-start control. Only the test-start clusters enter the plot.
The endpoint audit in verify_minima.py checks both populations.
"""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIMENSIONS = (2, 3, 4, 6, 8, 16, 32)
EXAMPLE_D = 8
GREY = "#666666"


def load(dataset, d, loss):
    return np.load(ROOT / "results" / f"energy_descent_{dataset}_d{d}_{loss}.npz")


def minima(r):
    """(class of the class vector, number of test images, image) of every minimum, ordered by class."""
    num_pixels = r["start_images"].shape[1]
    out = []
    for i in np.unique(r["cluster"]):
        members = r["cluster"] == i
        out.append(
            (
                int(r["class_of_end_class_vector"][members][0]),
                int(members.sum()),
                (r["ends"][members][0][:num_pixels] + r["mean_image"]).reshape(28, 28),
            )
        )
    return sorted(out, key=lambda m: m[0])


def collect(summary_path):
    """Everything the figure shows, from the files of the descent; written to `summary_path`."""
    r = load("mnist", EXAMPLE_D, "energy")
    found = minima(r)
    shown = []
    for i in range(6):  # one path per class of the first test images
        k = int(r["true_classes"][i])
        if k not in [s[0] for s in shown] and len(shown) < 4:
            shown.append((k, i))
    out = {
        "minimum_classes": np.array([m[0] for m in found]),
        "minimum_images": np.array([m[2] for m in found]),
        "path_classes": np.array([k for k, _ in shown]),
        "dimensions": np.array(DIMENSIONS),
    }
    found_fashion = minima(load("fashion", EXAMPLE_D, "energy"))
    out["fashion_minimum_classes"] = np.array([m[0] for m in found_fashion])
    out["fashion_minimum_images"] = np.array([m[2] for m in found_fashion])
    for n, (_, i) in enumerate(shown):
        out[f"path{n}_time"], out[f"path{n}_energy"] = r[f"path{i}_time"], r[f"path{i}_energy"]
    for dataset in ("mnist", "fashion"):
        for loss in ("energy", "measurement"):
            out[f"{dataset}_{loss}_number_of_minima"] = np.array(
                [len(np.unique(load(dataset, d, loss)["cluster"])) for d in DIMENSIONS]
            )
    np.savez_compressed(summary_path, **out)
    return out


if __name__ == "__main__":
    collect(ROOT / "results/minima_summary.npz")
