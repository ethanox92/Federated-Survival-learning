import argparse, sys
import steps

fp = steps.fp
STEPS = {
    "scania-convert": ("scania_prepare/prepare.py", "scania_prepared", "data/readouts.parquet", ["scania_raw"], "5 min"),
    "scania-split": ("scania_prepare/make_split.py", "scania_prepared", "splits/split.csv", ["scania_prepared"], "10 s"),
}


def main():
    ap = argparse.ArgumentParser(description='Prepare the SCANIA Component X data from the files you downloaded (this code downloads nothing).', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="*", help="steps to run: " + ", ".join(STEPS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing target")
    a = ap.parse_args()
    for n in a.step:
        if n not in STEPS:
            sys.exit(f"unknown step {n!r}; choose from {list(STEPS)}")
    if not a.step:
        for n, (s, cwd, tgt, needs, cost) in STEPS.items():
            print(f"  {n:16s} {cost:8s} {s}  (needs {', '.join(needs)})")
        return
    for n in a.step:
        s, cwdk, tgt, needs, cost = STEPS[n]
        if not steps.plan(f"prepare {n}", [f"run original lib/{s}", f"needs settings: {', '.join(needs)}", f"target: {tgt}"], a.dry_run, cost):
            continue
        for k in needs:
            fp.require(k)
        base = fp.get(cwdk)
        if (base / tgt).exists() and not a.force:
            sys.exit(f"[fleet] {base / tgt} exists; use --force to overwrite")
        for sub in ("data", "splits"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        steps.run_original(s, [], cwd=str(base))


if __name__ == "__main__":
    main()
