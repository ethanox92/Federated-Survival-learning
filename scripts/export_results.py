import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

import fleetpaths


FINAL = Path("federated_analysis")
INTERVALS = FINAL / "delete_d_intervals/out"
SOURCES = {
    "truck": INTERVALS / "v143_results_truck.json",
    "drive": INTERVALS / "v143_results_drive.json",
    "own_drives": INTERVALS / "v143_d4_size_weighted.json",
    "forward": FINAL / "calfwd/out/pilot_d017d/A90fwd/results_bca.json",
    "sweep": FINAL / "fleetsweep/out/sweep_results.json",
    "tuned": FINAL / "tuned_locals/out/sel_drives_boot.json",
    "ranking": Path("censoring_and_fallback/trucks/out/c2_rank_fallback.json"),
    "calibration": Path("readouts_and_calibration/r3r5/out/r5/results.json"),
    "truck_capture": Path("capture_and_workload/trucks/out/g2_trucks.json"),
}


SUPPORT = {
    "drive_ranking_capture": ("drive_capture/fixed/out/eval/results.json", "rows exact calibration ipcw counts"),
    "truck_design_ranking": ("capture_and_workload/trucks/out/g1_trucks.json", "n_designs trucks_in_designs by_target"),
    "truck_ranking_sensitivity": ("ranking_sensitivity/out/trucks_m2_m5.json", "M2 M5"),
    "truck_ranking_tuned": ("federated_analysis/tuned_locals/out/rank_trucks_boot.json", "100 150 200"),
    "drive_ranking_tuned": ("federated_analysis/tuned_locals/out/rank_drives_boot.json", "unit"),
    "later_drive_cohort": ("validation/n1/out/n1.json", "counts use1 use2 described"),
    "matched_size": ("readouts_and_calibration/r3r5/out/r3_sm/results.json", "arms contrasts sizes"),
    "training_composition": ("readouts_and_calibration/r3r5/out/r3_factorial/summary.json", "by mean_train_size_by_cell"),
    "truck_aggregation": ("readouts_and_calibration/r3r5/out/r4/results.json", "arms contrasts"),
    "truck_ranking_aggregation": ("model_comparisons/trucks/out/d10_rank.json", None),
    "drive_aggregation": ("model_comparisons/drives/out/d10_baselines.json", "ranking_use1_day90 capture_use2"),
    "truck_workload": ("capture_and_workload/trucks/out/g3_trucks.json", "by_score"),
    "drive_workload": ("capture_and_workload/drives/out/g3_drives.json", "by_e inspections_per_represented_event_2pct censoring_before_h_2pct"),
    "truck_entry_conditioned_capture": ("net_benefit/trucks/out/h1_trucks.json", "by_capacity"),
    "truck_net_benefit": ("net_benefit/trucks/out/h2_trucks.json", "realized quota_gap"),
    "truck_ipcw_ranking": ("capture_and_workload/trucks/out/g4_rank.json", "C contrasts"),
    "truck_ipcw_capture": ("capture_and_workload/trucks/out/g4_list.json", "arms contrasts"),
    "drive_ipcw": ("capture_and_workload/drives/out/g4_drives.json", "use1_ranking_day90 use2_capture_2pct"),
    "represented_drive_models": ("federated_analysis/represented_capture/out/boot2000.json", "res unres"),
    "drive_entry_age": ("capture_and_workload/drives/out/d5_entry_age.json", "counts restricted_C all_pairs_C_record horizon_check"),
    "truck_ranking_classifier": ("validation/trucks_posthoc/out/n2_rank.json", "arms_C avg_random_fleet_C primary described"),
    "drive_ranking_classifier": ("validation/drives_posthoc/out/n2_use1.json", "points ci contrasts"),
    "held_out_drive_centers": ("model_comparisons/drives/out/d8_loco.json", "ranking capture"),
    "truck_private_ranking": ("model_comparisons/trucks/out/d11_dp_rank.json", "exact_C record_avg_fleet_C exact_minus_avg by_eps"),
}


def native_json(value):
    if isinstance(value, dict):
        return {key: native_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [native_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_csv(directory, name, columns, rows):
    with (directory / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns.split())
        writer.writerows(rows)


def training_counts(setting, category_sizes):
    if setting == "cfg4":
        sizes = category_sizes
    else:
        match = re.fullmatch(r"(?:r|ni)K(\d+)(?:_n(\d+))?", setting)
        if match is None:
            raise ValueError(f"Unknown fleet setting {setting!r}")
        fleets = int(match[1])
        per_fleet = int(match[2]) if match[2] else sum(category_sizes) / fleets
        sizes = [per_fleet] * fleets
    return tuple(round(0.8 * rows) for rows in (sum(sizes), min(sizes), max(sizes)))


def family_bounds(records):
    truck = records["truck"]["contrasts"]
    drive = records["drive"]["contrasts"]
    family = [
        ("average_random_fleet", truck["km:R2a_fed_minus_avg_random"]),
        ("average_configuration_fleet", truck["km:R2b_feds3_minus_avg_config"]),
        ("average_center", drive["D1_fed_minus_avg_center_b0.02"]),
        ("largest_random_fleet", truck["km:R2c_fed_minus_largest_random"]),
        ("largest_configuration_fleet", truck["km:R2d_feds3_minus_largest_config"]),
        ("own_random_fleets", truck["km:T5_own_random_fleets"]),
        ("own_configuration_fleets", truck["km:T6_own_config_fleets"]),
        ("own_drives_size_weighted", records["own_drives"]),
        ("sac2", drive["D3a_fed_minus_sac2_b0.02"]),
    ]
    forward = records["forward"]["rows"]["CA2"]
    lower, upper = forward["normal"]
    family.append(("forward_average_center", {"est": forward["est"], "sd": (upper - lower) / (2 * 1.959964)}))
    # Split the 5% family error rate across all contrasts and both tails.
    critical_value = NormalDist().inv_cdf(1 - 0.05 / (2 * len(family)))
    for name, row in family:
        yield name, 100 * row["est"], 100 * row["sd"], 100 * (row["est"] - critical_value * row["sd"])


def export(records, directory):
    rows = []
    for population in ("truck", "drive"):
        for contrast, row in records[population]["contrasts"].items():
            if not row.get("too_few"):
                rows.append((population, contrast, "delete-d", row["est"], *row["CI"], row["n_draws"]))
    row = records["own_drives"]
    rows.append(("drive", "size_weighted_own", "delete-d", row["est"], *row["CI"], row["n_draws"]))
    row = records["forward"]["rows"]["CA2"]
    rows.append(("drive", "calendar_forward_three_centers", "normal bootstrap", row["est"], *row["normal"], row["n_draws"]))
    row = records["tuned"]["s2:avg_centre"]["contrast"]
    rows.append(("drive", "capture_tuned_average_center", "fixed-model percentile", row["est"], *row["pct95"], records["tuned"]["B"]))
    row = records["truck_capture"]["g2"]["contrasts"]["fed_minus_avg_random_fleet"]
    rows.append(("truck", "fed_minus_avg_random", "fixed-model percentile", row["est"], *row["cheap_ci"], records["truck_capture"]["B"]))
    write_csv(directory, "capture_contrasts", "population contrast interval_method difference_fraction lower_fraction upper_fraction draws", rows)
    write_csv(directory, "supplement_c_family_bounds", "contrast estimate_pp draw_sd_pp adjusted_lower_pp", family_bounds(records))

    quotas = []
    for key, row in records["truck"]["contrasts"].items():
        if key.startswith("km:T10_quota_"):
            quotas.append((float(key.split("_")[-1]), *(100 * v for v in (row["est"], *row["CI"]))))
    write_csv(directory, "figure_5_table_s5", "quota_fraction gain_pp lower_pp upper_pp", sorted(quotas))

    ranking = []
    for age, arms in records["ranking"]["by_tdec"].items():
        families = [("S1_one", "random"), ("S1_spec3", "configuration")]
        if str(age) == "200":
            families.append(("S1_maker", "maker"))
        for arm, fleet in families:
            for rule in ("record_mean", "a_excl_fallback"):
                row = arms[arm][rule]["S1_minus"]
                ranking.append((age, fleet, rule, row["est"], *row["ci"]))
    write_csv(directory, "figure_4_table_s2", "age fleet comparator_rule difference_c lower_c upper_c", ranking)

    calibration = []
    for row in records["calibration"]["groups"]:
        if row["group"].startswith("design:") and row["trucks"] >= 100:
            calibration.append((row["group"].split(":")[1], row["trucks"], row["repairs_by_200"], row["oe"], *row["oe_ci"]))
    write_csv(directory, "table_s6_design_calibration", "design trucks repairs observed_over_expected lower upper", calibration)

    sweep = records["sweep"]
    capture = []
    intervals = {}
    for name, stats in sweep["settings"].items():
        means = [100 * stats[k]["mean"] for k in ("fed", "local_mean", "gain")]
        counts = training_counts(name, records["truck_capture"]["fleet_sizes_spec3"])
        capture.append((name, stats["gain"]["n_draws"], *means, 100 * stats["gain"]["sd"], *counts))
        intervals[name] = stats["gain"]
    write_csv(directory, "fleet_capture", "setting draws federated_pct local_pct gain_pp gain_sd_pp training_rows_federated training_rows_local_min training_rows_local_max", capture)
    intervals.update((k, v) for k, v in sweep.items() if k.startswith("C"))
    diagnostics = []
    for name, row in intervals.items():
        values = (row["mean"], *row["normal"], *row["percentile"], *row["bc"], *row["mc_se_endpoints"])
        diagnostics.append((name, *(100 * v for v in values)))
    write_csv(directory, "table_s8_fleet_intervals", "contrast mean normal_low normal_high percentile_low percentile_high bc_low bc_high mc_se_low mc_se_high", diagnostics)


def main():
    parser = argparse.ArgumentParser(description='Write CSV tables from the final truck and drive analysis records.')
    parser.add_argument("--output", type=Path, default=fleetpaths.get("out_dir") / "tables")
    parser.add_argument("--list-inputs", action="store_true", help="list the generated input paths relative to lib")
    args = parser.parse_args()
    records = {}
    sources = {**SOURCES, **{name: Path(path) for name, (path, _) in SUPPORT.items()}}
    if args.list_inputs:
        for relative in sources.values():
            print(relative)
        return
    for name, relative in sources.items():
        path = fleetpaths.LIB / relative
        if not path.is_file():
            parser.exit(1, f"Missing generated analysis file: {path}\n")
        print(f"{name}: {path.resolve()}")
        records[name] = json.loads(path.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        directory = Path(temporary)
        export(records, directory)
        support = {}
        for name, (_, fields) in SUPPORT.items():
            data = records[name]
            support[name] = {key: data[key] for key in fields.split()} if fields else data
        support["truck_capture"] = records["truck_capture"]["g2"]
        support["drive_tuning"] = records["tuned"]["s2:avg_centre"]
        support["forward_drives"] = records["forward"]["rows"]
        support["truck_calibration"] = {k: records["calibration"][k] for k in ("oe_overall", "list", "groups", "tenths")}
        if "fleet_redraw" in records["truck"]:
            support["truck_fleet_redraw"] = records["truck"]["fleet_redraw"]
        for population in ("truck", "drive"):
            if "optimizer" in records[population]:
                support[population + "_delete_d_convergence"] = records[population]["optimizer"]
        penalty_grid = {name: setting["penalty_grid"] for name, setting in records["sweep"]["settings"].items()
                        if "penalty_grid" in setting}
        if penalty_grid:
            support["truck_penalty_grid"] = penalty_grid
        (directory / "supporting_results.json").write_text(
            json.dumps(native_json(support), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for path in sorted(directory.iterdir()):
            path.replace(args.output / path.name)
            print(args.output / path.name)


if __name__ == "__main__":
    main()
