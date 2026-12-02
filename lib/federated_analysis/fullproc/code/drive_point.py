import json
from pathlib import Path

import numpy as np
import c_assemble as A
import c_common as C
import c_drive_lib as DL


def main():
    _, cohort, _ = DL.load_eval()
    with np.load(Path(DL.REC_OUT) / "point_use2.npz") as fit:
        predictions = {name: fit[name] for name in fit.files if name.endswith("|tuned")}
    statistics = DL.draw_statistics(cohort, predictions)
    values = A.drive_draw_values([{"payload": statistics}])
    estimates = {key: float(value[0]) for key, value in values.items()}
    estimates["shares"] = {
        centre: float((cohort["hold"] == j).mean()) for j, centre in enumerate(DL.CEN)
    }
    capture = statistics["caps"]["0.02"]
    local = np.mean([capture[f"one_{c}|tuned"] for c in DL.CEN])
    if abs(capture["fed|tuned"] - 0.51747) >= 5e-6 or abs(local - 0.44404) >= 5e-6:
        raise ValueError("Drive capture at the primary quota differs from the recorded reference")
    target = Path(C.OUT) / "drive_point.json"
    target.write_text(json.dumps(estimates, indent=1))
    print(target)


if __name__ == "__main__":
    main()
