import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

import fleetpaths

sys.path.insert(0, str(fleetpaths.LIB / "capture_and_workload/drives/vendor"))
import pcommon
import use2


def main():
    settings = pcommon.P
    landmark, draws, seed = settings["use2"]["landmark"], settings["boot"]["use2_B"], settings["boot"]["use2_seed"]
    drives = pd.read_parquet(fleetpaths.require("backblaze_cache") / "drives_eval.parquet")
    drives = drives[drives.age0.notna()].reset_index(drop=True)
    candidates = use2.at_risk(drives, landmark)
    time = (candidates.exit_day.values - landmark).astype(float)
    event = candidates.event.values.astype(float)
    horizon = float(use2.END - landmark)
    with np.load(fleetpaths.LIB / "drive_capture/fixed/out/eval/point_use2.npz") as fit:
        risk = fit["fed|tuned"]
    if len(risk) != len(candidates):
        raise ValueError("Evaluation risks and drive cache have different numbers of candidates")
    capture = pcommon.FastCap(time, event, candidates.fold.values, horizon, candidates)
    orders = capture.orders(risk)

    def calibration(weights):
        # The 2% list is formed within each fold from the weighted drives.
        selected = capture.sel(orders, weights, pcommon.BUD)
        listed = weights * selected
        observed = float(capture.F(listed))
        predicted = float((listed * risk).sum() / listed.sum())
        return observed, predicted, observed / predicted, int(selected.sum())

    observed, predicted, ratio, selected = calibration(np.ones(len(risk)))
    # Fixed-model resampling of drives within baseline data centre.
    boot = [calibration(weights.astype(float))[2]
            for weights in pcommon.strat_boot_u8(candidates.dc0.values, draws, seed)]
    result = dict(candidates=len(risk), selected=selected, quota=pcommon.BUD, landmark_day=landmark,
                  horizon_day=use2.END, observed_km=observed, mean_predicted=predicted,
                  observed_over_expected=ratio, percentile_95=pcommon.ci(boot), draws=draws, seed=seed)
    target = fleetpaths.out_dir("tables") / "drive_list_calibration.json"
    with NamedTemporaryFile("w", dir=target.parent, delete=False, encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    Path(stream.name).replace(target)
    print(target)


if __name__ == "__main__":
    main()
