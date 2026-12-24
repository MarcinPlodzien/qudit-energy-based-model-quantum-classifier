"""Recheck the proposed d=8 counts using the paper's RK45 and Newton routine."""

from pathlib import Path
import sys, csv, time
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from descend_energy_landscape import Model, descend, cluster, FILES

archive = root
start = time.monotonic()
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    (
        "dataset",
        "seed",
        "points",
        "minima",
        "missing_labels",
        "correct_endpoint_labels",
        "max_residual",
        "max_chi",
        "random_extra",
        "random_n",
    )
)
for seed in [1, 2, 0]:
    for ds in ("mnist", "fashion"):
        f = np.load(archive / "results" / f"{ds}_d8_energy_seed{seed}.npz")
        z = np.concatenate((f["pixel_operators"], f["class_operators"])).astype(complex)
        model = Model(z)
        cv = f["class_vectors"].astype(float)
        k = len(cv)
        offsets = -np.array([cv[(j + 1) % k, j] for j in range(k)])
        free = np.ones(len(z), bool)
        with np.load(archive / "data" / FILES[ds]) as data:
            x = data["test_images"][:400].reshape(400, -1) / 255.0 - f["mean_image"]
            t = data["test_classes"][:400].astype(int)
        rng = np.random.default_rng(0)
        nr = 200 if (ds == "fashion" and seed == 1) else 0
        starts = np.r_[
            np.c_[x, cv[t]],
            np.asarray(
                [
                    np.r_[x.mean(0) + x.std(0) * rng.normal(size=x.shape[1]), rng.normal(size=k)]
                    for _ in range(nr)
                ]
            ).reshape(nr, len(z)),
        ]
        ends = []
        res = []
        for i, point in enumerate(starts):
            e, _, r, _ = descend(model, point, free)
            ends.append(e)
            res.append(r)
            if (i + 1) % 100 == 0:
                print(
                    ds, seed, i + 1, round(time.monotonic() - start, 1), file=sys.stderr, flush=True
                )
        assert max(res) < 1e-8
        index, centers = cluster(np.array(ends), 1e-4 * np.sqrt(len(z)))
        chi = []
        for c in centers:
            _, _, a = model.point(c, curvature=True)
            chi.append(np.linalg.eigvalsh(a.T @ a)[-1])
        assert max(chi) < 1
        labels = (np.asarray(ends)[: len(t), -k:] + offsets).argmax(1)
        ntest = len(set(index[: len(t)]))
        out.writerow(
            [
                ds,
                seed,
                len(t),
                ntest,
                " ".join(map(str, sorted(set(range(k)) - set(labels)))),
                int(sum(labels == t)),
                f"{max(res):.3g}",
                f"{max(chi):.8f}",
                len(centers) - ntest if nr else "",
                nr,
            ]
        )
        sys.stdout.flush()
