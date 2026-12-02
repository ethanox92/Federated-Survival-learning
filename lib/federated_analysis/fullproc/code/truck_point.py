import json
from pathlib import Path

import numpy as np
import c_common as C
import c_truck_lib as TL


def main():
    data = TL.Q.load()
    survival = TL.Hn.Surv(data["T"], data["E"])
    weights = np.ones(data["n"])
    random_gains = []
    configuration_gains = []
    quota_gains = {quota: [] for quota in TL.QUOTAS}
    fit_dir = Path(TL.G2OUT)
    for seed in range(TL.L.NS):
        with np.load(fit_dir / "g2_fits_eval" / f"seed{seed}.npz") as fit:
            pooled = fit["mu__fed70__g2"], fit["sg__fed70__g2"]
            random = fit["mu__single70__g2"], fit["sg__single70__g2"]
            configuration = fit["mu__singles3__g2"], fit["sg__singles3__g2"]
        fed, local = TL.own_pair(survival, weights, pooled, random, data["fr"], TL.K10)
        random_gains.append(fed - local)
        fed, local = TL.own_pair(survival, weights, pooled, configuration, data["fs"], len(data["s3_cats"]))
        configuration_gains.append(fed - local)
        fed_order = -TL.L.cond_p(*pooled)
        orders = [-TL.L.cond_p(random[0][:, j], random[1][:, j]) for j in range(TL.K10)]
        for quota in TL.QUOTAS:
            fed = TL.L.cap_list(survival, fed_order, weights, quota)
            local = np.mean([TL.L.cap_list(survival, order, weights, quota) for order in orders])
            quota_gains[quota].append(fed - local)
    estimates = {
        "km:T5_own_random_fleets": float(np.mean(random_gains)),
        "km:T6_own_config_fleets": float(np.mean(configuration_gains)),
    }
    estimates.update({f"km:T10_quota_{q}": float(np.mean(v)) for q, v in quota_gains.items()})
    capture = json.loads((fit_dir / "g2_trucks.json").read_text())["g2"]["contrasts"]
    for key, reference in (("km:T5_own_random_fleets", "own_population_random"),
                           ("km:T6_own_config_fleets", "own_population_config")):
        if abs(estimates[key] - capture[reference]["est"]) >= 1e-9:
            raise ValueError(f"Own-fleet check failed for {key}")
    target = Path(C.OUT) / "truck_point.json"
    target.write_text(json.dumps(estimates, indent=1))
    print(target)


if __name__ == "__main__":
    main()
