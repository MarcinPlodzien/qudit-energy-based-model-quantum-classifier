"""Job lists and compact stored results of the two-qudit runs. NumPy only.

A compact file stored/<route>/run_<name>_d<D>_<MODEL>_s<SEED>.npz holds, for one run: the settings, the loss before
every update, the test labels, the predictions of both readouts and the mean entanglement entropies. The trained
operators are in the model files under results/, which are not part of the repository.
"""

import io
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JOBS = HERE / "jobs"
STORED = HERE / "stored"
RESULTS = HERE / "results"
ROUTES = ("halves", "pairs")
STEPS = 4000


def jobs(route):
    """The runs of the job lists of a route, in order and without repetitions: tuples (name, d, model, seed)."""
    out = []
    for path in sorted(JOBS.glob(f"{route}_*.txt")):
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                name, d, model, seed = line.split()
                job = (name, int(d), model, int(seed))
                if job not in out:
                    out.append(job)
    return out


def stem(name, d, model, seed):
    return f"run_{name}_d{d}_{model}_s{seed}"


def compact(path, route):
    """Compact record of the model file of one run (written by train_halves.py or train_pairs.py)."""
    with np.load(path) as z:
        labels = z["test_classes" if route == "halves" else "test_labels"]
        mode = str(z["mode"])
        yscale = float(z["yscale"]) if "yscale" in z.files else 1.0
        if "yscale" not in z.files and "_yscale" in str(z["task"] if "task" in z.files else ""):
            yscale = float(str(z["task"]).split("_yscale")[1])
        name = str(z["dataset"]) if route == "halves" else str(z["task"]).split("_yscale")[0]
        rec = dict(
            route=route, name=name, d=int(z["d"]), mode=mode, seed=int(z["seed"]), class_operator_scale=yscale,
            steps=int(z["steps"]), batch=int(z["batch"]), kappa=float(z["kappa"]), sigma=float(z["sigma"]),
            n_parameters=int(sum(z[k].size for k in z.files if k.startswith("p_"))),
            gamma=float(np.exp(z["p_lng"])), train_time=float(z["train_time"]), loss_history=z["loss_history"],
            labels=labels.astype(np.uint8), pred_energy=z["test_pred_energy"].astype(np.uint8),
            pred_measurement=z["test_pred_measurement"].astype(np.uint8),
        )
        if "test_S_ent" in z.files:
            S = z["test_S_ent"]
            true = S[np.arange(len(labels)), labels]
            rec.update(entropy_true=true.mean(), entropy_other=((S.sum(1) - true) / (S.shape[1] - 1)).mean(),
                       entropy_class_free=z["test_S_free"].mean(), entropy_largest=S.max())
        # the scores of the two lowest candidates never coincide exactly, so no prediction is decided by the order
        for key, pred in (("test_E", "pred_energy"), ("test_Etilde", "pred_measurement")):
            assert np.array_equal(z[key].argmin(1), rec[pred])
            s = np.sort(z[key], axis=1)
            rec["smallest_gap_" + pred[5:]] = (s[:, 1] - s[:, 0]).min()
    return rec


def save(path, rec):
    """Write a compact record as a compressed .npz with fixed time stamps, so that the same record always gives
    the same file."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for key, value in rec.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asanyarray(value), allow_pickle=False)
            info = zipfile.ZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, buffer.getvalue())


def load(route):
    """All compact records of a route: {(name, d, model, seed): dict}, in the order of the job lists. The model
    name carries the suffix @yS when the initial class operators were multiplied by S."""
    out = {}
    for job in jobs(route):
        path = STORED / route / (stem(*job) + ".npz")
        with np.load(path) as z:
            rec = {k: (z[k] if z[k].ndim else z[k].item()) for k in z.files}
        assert rec["steps"] == STEPS and len(rec["loss_history"]) == STEPS, path.name
        scale = rec["class_operator_scale"]
        assert (rec["name"], rec["d"], rec["mode"] + (f"@y{scale:g}" if scale != 1 else ""), rec["seed"]) == job, path.name
        out[job] = rec
    return out


def accuracies(rec):
    """Recount of one run from its predictions: plain and balanced accuracy of both readouts (fractions) and, for
    two labels, the accuracy on each label."""
    lab, K = rec["labels"], int(rec["labels"].max()) + 1
    out = {}
    for ro in ("energy", "measurement"):
        pred = rec["pred_" + ro]
        per_class = np.array([(pred[lab == k] == k).mean() for k in range(K)])
        out["acc_" + ro] = float((pred == lab).mean())
        out["bal_" + ro] = float(per_class.mean())
        if K == 2:
            out["same_" + ro], out["diff_" + ro] = float(per_class[0]), float(per_class[1])
    return out


if __name__ == "__main__":
    # rewrite the compact records from the model files under results/ (after training)
    for route in ROUTES:
        (STORED / route).mkdir(parents=True, exist_ok=True)
        for job in jobs(route):
            src = RESULTS / route / (stem(*job) + ".npz")
            if not src.exists():
                print("missing model file", src.relative_to(HERE))
                continue
            save(STORED / route / src.name, compact(src, route))
            print("stored", route, src.name)
