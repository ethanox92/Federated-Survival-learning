import csv
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

import fleetpaths

FIXED = fleetpaths.LIB / "drive_capture/fixed/code"
sys.path.insert(0, str(FIXED))
import data
import lib
import use2


def captures(study, risk, quota):
    count = len(risk)
    ones = np.ones(count)
    candidates = study["D"]
    indices = [np.flatnonzero(study["fold"] == fold) for fold in range(5)]
    orders = [idx[use2.order_of(risk[idx], {"D": candidates.iloc[idx]})] for idx in indices]
    survival = lib.Surv(study["T"], study["e"])
    for method in ("within_fold", "historical_full_cohort_per_fold"):
        selected = np.zeros(count, dtype=bool)
        for fold, order in enumerate(orders):
            weights = (study["fold"] == fold).astype(float) if method == "within_fold" else ones
            selected |= lib.sel_top(order, weights, quota)
        capture = lib.km_capture(survival, selected, ones, np.array([study["H"]]))
        yield (method, count, int(selected.sum()), selected.mean(), capture)


def main():
    data.CACHE = str(fleetpaths.require("backblaze_cache"))
    drives = data.drives("dev")
    protocol = json.loads((FIXED / "settings.json").read_text())["use2"]
    rows = []
    for name in ("A", "B"):
        study = use2.build(drives, protocol["landmark"], name)
        risks, _, _ = use2.crossfit(study, protocol["fixed_ridge"], arms=("fed",), seed=protocol["sm_seed"])
        for values in captures(study, risks["fed|tuned"], protocol["budget_primary"]):
            rows.append((name, protocol["budget_primary"], *values))
    target = fleetpaths.out_dir("tables") / "drive_development_features.csv"
    with NamedTemporaryFile("w", newline="", dir=target.parent, delete=False, encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("feature_set", "nominal_quota", "list_rule", "candidates", "selected",
                         "selected_fraction", "capture_fraction"))
        writer.writerows(rows)
    Path(stream.name).replace(target)
    print(target)


if __name__ == "__main__":
    main()
