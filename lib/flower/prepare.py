import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from sklearn.model_selection import KFold

DRIVE_CODE = Path(__file__).resolve().parents[1] / "drive_capture/fixed/code"
SPECS = [f"Spec_{i}" for i in range(8)]


def truck_terms(theta, X, t, event):
    scale = np.exp(theta[-1])
    z = (np.log(t) - (theta[0] + X @ theta[1:-1])) / scale
    log_survival = log_ndtr(-z)
    log_density = -theta[-1] - 0.5 * z**2 - 0.5 * np.log(2 * np.pi)
    hazard = np.exp(-0.5 * z**2 - 0.5 * np.log(2 * np.pi) - log_survival)
    dz = np.where(event == 1, -z, -hazard)
    g = dz / scale
    d_scale = np.where(event == 1, -1.0, 0.0) + dz * (-z)
    return -np.where(event == 1, log_density, log_survival).sum(), np.r_[g.sum(), X.T @ g, -d_scale.sum()]


def prepare_truck(prepared, age, directory):
    split = pd.read_csv(prepared / "splits/split.csv")
    times = pd.read_parquet(prepared / "data/tte.parquet")
    specs = pd.read_parquet(prepared / "data/specs.parquet")
    data = times.merge(split.loc[split.role == "eval"], on="vehicle_id").merge(specs, on="vehicle_id")
    data = data.sort_values("vehicle_id").reset_index(drop=True)
    train, _ = next(KFold(5, shuffle=True, random_state=11).split(data))
    data = data.iloc[train]
    categories = {}
    for col in SPECS:
        counts = data[col].value_counts()
        categories[col] = sorted(counts[counts >= 5].index)
    parts, stats = [], []
    directory.mkdir(parents=True, exist_ok=True)
    for i, (_, rows) in enumerate(data.groupby("fleet_random", sort=True)):
        lifetime = rows.length_of_study_time_step.to_numpy()
        t = np.minimum(lifetime, age).astype(float)
        event = ((rows.in_study_repair.to_numpy() == 1) & (lifetime <= age)).astype(int)
        np.savez(directory / f"part{i}.npz", T=t, E=event,
                 **{col: np.asarray(rows[col].values, dtype=str) for col in SPECS})
        blocks = [np.stack([rows[col].values == cat for cat in categories[col]], 1).astype(float) for col in SPECS]
        parts.append((np.hstack(blocks), t, event))
        y = np.log(t)
        stats.append([len(y), y.sum(), (y**2).sum()])
    n, sy, sy2 = np.sum(stats, axis=0)
    mean = sy / n
    start = np.zeros(parts[0][0].shape[1] + 2)
    start[0] = mean + 1
    start[-1] = np.log(max(np.sqrt(max(sy2/n - mean**2, 0)), 0.3))
    lam = 0.001

    def objective(theta):
        value, grad = 0.0, np.zeros_like(theta)
        for X, t, event in parts:
            v, g = truck_terms(theta, X, t, event)
            value += v
            grad += g
        beta = theta[1:-1]
        grad /= n
        grad[1:-1] += 2 * lam * beta
        return value / n + lam * (beta @ beta), grad

    fit = minimize(objective, start, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    if not fit.success:
        raise RuntimeError(f"Truck reference fit failed: {fit.message}")
    return lam, fit.x


def prepare_drive(cache, task, directory):
    sys.path.insert(0, str(DRIVE_CODE))
    import data
    import use1
    import use2
    data.CACHE = str(cache)
    drives = data.drives("eval")
    settings = json.loads((DRIVE_CODE / "settings.json").read_text())
    if task == "ranking":
        lam = settings["use1"]["lam"]
        rows = drives.loc[drives.fold != 0].reset_index(drop=True)
        t, event = use1.labels(rows, 90)
        age = rows.age0.values
        num = np.log(rows.cap0.values / 1e12)[:, None]
        holder = pd.Categorical(rows.dc0.values, categories=use1.CENTRES).codes
        _, theta, _ = use1.fit_arm(rows, np.ones(len(rows)), rows.iloc[:5], 90, lam, holder=holder)
    else:
        study = use2.build(drives, 30, "A")
        train = study["fold"] != 0
        rows = study["D"][train].reset_index(drop=True)
        holder = study["hold"][train]
        t, event, age = (study[key][train] for key in ("t", "e", "a"))
        num = np.hstack([np.log(rows.cap0.values / 1e12)[:, None], study["Xr"][train]])
        X = np.hstack([study["Xc"], study["Xr"]])[train]
        fits, lam, _ = use2.tuned(X, X[:2], t, event, age, np.ones(len(rows)), study["inner"][train],
                                  holder, False, settings["use2"]["fixed_ridge"])
        theta = fits["tuned"]
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        m = holder == i
        np.savez(directory / f"part{i}.npz", model0=np.asarray(rows.model0[m].tolist(), dtype="U64"),
                 mfr=np.asarray(rows.mfr[m].tolist(), dtype="U64"), num=num[m], t=t[m], e=event[m], a=age[m])
    return lam, theta
