import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import fleetpaths

VENDOR = fleetpaths.LIB / "model_comparisons/trucks/vendor"
STAGES = ("protocols", "ranking", "ranking-splits", "single-tuned", "capture-dev", "capture-eval")


def write_protocol(path, contents, pin=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(contents, indent=2) + "\n").encode()
    files = [(path, data)]
    if pin is not None:
        files.append((path.with_name(pin), (hashlib.sha256(data).hexdigest() + "\n").encode()))
    for target, value in files:
        if target.exists() and target.read_bytes() != value:
            raise SystemExit(f"Existing protocol differs: {target}. Use a new prepared directory.")
    for target, value in files:
        if not target.exists():
            with TemporaryDirectory(dir=target.parent) as tmp:
                intermediate = Path(tmp) / target.name
                intermediate.write_bytes(value)
                intermediate.replace(target)


def protocols(base):
    ranking = json.loads((VENDOR / "rank/ranking_protocol.json").read_text())
    capture = json.loads((VENDOR / "list/PROTOCOL.json").read_text())
    specification = {name: capture[name] for name in ("settings", "hypotheses")}
    write_protocol(base / "freeze/evaluation_scania_addendum.json", ranking, "ADDENDUM.sha256")
    write_protocol(base / "freeze/PROTOCOL.json", specification, "PROTOCOL.sha256")
    write_protocol(base / "eval/dryrun/protocol_dev_K10.json", specification)


def main():
    ap = argparse.ArgumentParser(description='Generate intermediate truck fits after running 01_prepare_scania.py.')
    ap.add_argument("stages", nargs="+", choices=STAGES, metavar="STAGE", help=", ".join(STAGES))
    ap.add_argument("--jobs", type=int, default=1, help="number of parallel fit workers")
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("--jobs must be positive")
    base = fleetpaths.require("scania_prepared", "splits/split.csv")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    for stage in args.stages:
        if stage == "protocols":
            protocols(base)
            continue
        if stage == "ranking":
            commands = [["rank/run_eval.py", "--role", "eval", "--addendum", base / "freeze/evaluation_scania_addendum.json",
                         "--out", base / "eval/results_eval", "--boot", "2000", "--no-flower", "--workers", args.jobs]]
        elif stage == "ranking-splits":
            commands = [["rank_posthoc/run_posthoc.py", "--stage", "all", "--workers", args.jobs]]
        elif stage == "single-tuned":
            commands = [["rank/single_tuned.py"]]
        elif stage.startswith("capture-"):
            dev = stage == "capture-dev"
            commands = [["list/run_eval.py", "--role", "dev" if dev else "eval",
                         "--protocol", base / ("eval/dryrun/protocol_dev_K10.json" if dev else "freeze/PROTOCOL.json"),
                         "--out", base / ("eval/dryrun/K10_timing" if dev else "eval/final"),
                         "--boot", 0 if dev else 1000, "--refit", 0 if dev else 200, "--jobs", args.jobs]]
            if dev:
                commands[0].append("--development-inputs")
        for program, *argv in commands:
            subprocess.run([sys.executable, str(VENDOR / program), *map(str, argv)], env=env, check=True)


if __name__ == "__main__":
    main()
