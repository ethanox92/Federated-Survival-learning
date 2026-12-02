import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

import fleetpaths


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


CASES = ("truck100", "truck150", "truck200", "drive-ranking", "drive-selection")


def compute(case, base):
    import importlib.util
    if importlib.util.find_spec("flwr") is None:
        raise SystemExit("Use uv run --extra flower python scripts/23_flower_results.py --compute.")
    flower = fleetpaths.LIB / "flower"
    sys.path.insert(0, str(flower))
    from prepare import DRIVE_CODE, prepare_drive, prepare_truck
    from deployment import run

    directory = Path(tempfile.mkdtemp(prefix=case + "-", dir=base))
    print(f"Running {case}. Service logs: {directory}", flush=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        parts = Path(temporary)
        if case.startswith("truck"):
            equipment, task, landmark = "truck", "ranking", int(case[5:])
            lam, theta = prepare_truck(fleetpaths.require("scania_prepared"), landmark, parts)
            delays = (0, 10, 50, 200)
            app = flower / "truck_app"
        else:
            equipment, task = "drive", case.split("-")[1]
            landmark = 90 if task == "ranking" else 30
            lam, theta = prepare_drive(fleetpaths.require("backblaze_cache"), task, parts)
            delays = (None,)
            app = DRIVE_CODE / "flwrapp"
        for delay in delays:
            added_ms = delay or 0
            result = run(app, parts, lam, delay, directory / f"delay{added_ms}")
            rounds = result["rounds_nllgrad"] + int(equipment == "truck")
            fitted = np.asarray(result["theta"])
            if fitted.shape != theta.shape or not np.isfinite(fitted).all():
                raise ValueError(f"{case}: invalid fitted coefficients")
            error = float(np.max(np.abs(fitted - theta)))
            rows.append((equipment, task, landmark, added_ms, rounds, error))
            print(f"{case} {added_ms} ms: {rounds} rounds, maximum difference {error:.6g}", flush=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=base, delete=False, encoding="utf-8") as stream:
        json.dump(rows, stream, allow_nan=False)
    Path(stream.name).replace(base / f"{case}.json")


def main():
    parser = argparse.ArgumentParser(description='Export the multiprocess fitting comparisons in supplement D.2.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compute", nargs="*", metavar="CASE",
                       help="run all five cases, or name cases: " + ", ".join(CASES))
    group.add_argument("--from-local", action="store_true", help="export all five locally computed cases")
    args = parser.parse_args()
    if args.compute is None and not args.from_local:
        parser.print_help()
        return
    base = fleetpaths.out_dir("flower").resolve()
    if args.compute is not None:
        cases = args.compute or CASES
        unknown = set(cases).difference(CASES)
        if unknown:
            parser.error("unknown cases: " + ", ".join(sorted(unknown)))
        for case in dict.fromkeys(cases):
            compute(case, base)
        if set(cases) != set(CASES):
            return
    missing = [name for name in CASES if not (base / f"{name}.json").is_file()]
    if missing:
        parser.exit(1, "Missing local runs: " + ", ".join(missing) + "\n")
    rows = [row for case in CASES for row in read_json(base / f"{case}.json")]
    output = fleetpaths.out_dir("tables") / "flower_execution.csv"
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False,
                                     newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("equipment", "task", "decision_time", "added_delay_ms", "reported_rounds", "max_abs_coefficient_difference"))
        writer.writerows(rows)
    Path(stream.name).replace(output)
    print(output)


if __name__ == "__main__":
    main()
