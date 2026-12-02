import argparse, sys
import steps

STEPS = {
    "drives-extract": ("backblaze/code/extract.py", ["backblaze_raw"], "30 min"),
    "drives-build": ("backblaze/code/build_drives.py", ["backblaze_cache"], "10 min"),
}


def main():
    ap = argparse.ArgumentParser(description='Prepare the Backblaze drive data from the files you downloaded (this code downloads nothing).', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="*", help="steps to run: " + ", ".join(STEPS))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for n in a.step:
        if n not in STEPS:
            sys.exit(f"unknown step {n!r}; choose from {list(STEPS)}")
    if not a.step:
        for n, (s, needs, cost) in STEPS.items():
            print(f"  {n:16s} {cost:8s} {s}  (needs {', '.join(needs)})")
        return
    for n in a.step:
        s, needs, cost = STEPS[n]
        if not steps.plan(f"prepare {n}", [f"run original lib/{s}", f"needs settings: {', '.join(needs)}", "target: backblaze_cache"], a.dry_run, cost):
            continue
        for k in needs:
            steps.fp.require(k)
        steps.run_original(s, [], env={"FEDAFT_BACKBLAZE_CACHE": str(steps.fp.get("backblaze_cache"))})


if __name__ == "__main__":
    main()
