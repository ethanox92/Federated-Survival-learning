import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import steps
T = "federated_analysis/tuned_locals/code/"
S = steps.Step
OUT = "federated_analysis/tuned_locals/out"
D = ["scania_prepared"]
B = ["backblaze_cache"]
STEPS = {
    "gate-trucks": S(T + "tl_trucks.py", ["gate"], "5 min", D, writes=OUT, reproduces="stored G2 truck record (original tlB_gate_T, exit 0)"),
    "gate-drives-sel": S(T + "tl_drives.py", ["gate_sel"], "2 min", B, writes=OUT, reproduces="stored drive record (tlB_gate_Dsel)"),
    "gate-rank-trucks": S(T + "tl_rank_trucks.py", ["gate"], "10 s", D, writes=OUT),
    "gate-rank-drives": S(T + "tl_rank_drives.py", ["gate"], "30 s", B, writes=OUT),
    "trucks-fit": S(T + "tl_trucks.py", ["fit"], "1 min", D, writes=OUT),
    "trucks-refit": S(T + "tl_trucks.py", ["refit"], "5 min", D, writes=OUT),
    "trucks-gridmax": S(T + "tl_trucks.py", ["gridmax"], "1 min", D, writes=OUT),
    "trucks-boot": S(T + "tl_trucks.py", ["boot", "1000"], "5 min", D, writes=OUT),
    "drives-s2": S(T + "tl_drives.py", ["s2"], "2 min", B, writes=OUT),
    "drives-gridmax": S(T + "tl_drives.py", ["gridmax"], "1 min", B, writes=OUT),
    "drives-boot": S(T + "tl_drives.py", ["boot", "2000"], "10 min", B, writes=OUT),
    "rank-trucks-fit": S(T + "tl_rank_trucks.py", ["fit"], "2 min", D, writes=OUT),
    "rank-trucks-boot": S(T + "tl_rank_trucks.py", ["boot", "2000"], "1 min", D, writes=OUT),
    "rank-drives-fit": S(T + "tl_rank_drives.py", ["fit"], "2 min", B, writes=OUT),
    "rank-drives-boot": S(T + "tl_rank_drives.py", ["boot", "2000"], "2 min", B, writes=OUT),
}

BATCHES = {"full": tuple(STEPS)}


def run_batch():
    parser = argparse.ArgumentParser(description='Fit and evaluate separately tuned local models.')
    parser.add_argument("--batch", required=True, choices=BATCHES)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    names = BATCHES[options.batch]
    if options.dry_run:
        steps.main('Fit and evaluate separately tuned local models.', STEPS, [*names, "--dry-run"])
        return

    env = os.environ.copy()
    for key in ("TL_OUT_SUB", "TL_CS"):
        env.pop(key, None)
    logs = steps.LIB / "federated_analysis/tuned_locals/logs" / options.batch
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "timings.txt").open("w", encoding="utf-8") as timings:
        for name in names:
            command = [sys.executable, str(Path(__file__).resolve()), name]
            start = time.monotonic()
            log_path = logs / (name + ".log")
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            print(f"{name} {time.monotonic() - start:.1f} s exit {result.returncode}", file=timings, flush=True)
            if result.returncode:
                sys.exit(f"{name} failed. See {log_path}")


if __name__ == "__main__":
    if any(arg == "--batch" or arg.startswith("--batch=") for arg in sys.argv[1:]):
        run_batch()
    else:
        steps.main('Fit and evaluate separately tuned local models.', STEPS)
