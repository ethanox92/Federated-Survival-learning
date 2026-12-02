import argparse, datetime, os, subprocess, sys, textwrap
from dataclasses import dataclass, field
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
try:
    os.nice(10)
except (AttributeError, OSError):
    pass
import fleetpaths as fp

fp.install_platform_support()
LIB = fp.LIB


@dataclass
class Step:
    script: str
    argv: list = field(default_factory=list)
    cost: str = "minutes"
    needs: list = field(default_factory=list)
    long: bool = False
    writes: str | None = None
    freeze: str | None = None
    env: dict = field(default_factory=dict)
    note: str = ""
    reproduces: str = ""
    cwd_key: str | None = None


def plan(title: str, lines: list[str], dry: bool, cost: str | None = None) -> bool:
    print(f"== {title}")
    for s in lines:
        print("   -", s)
    if cost:
        print(f"   (cost: {cost})")
    if dry:
        print("   dry run: nothing executed")
    return not dry


def run_original(rel_script: str, argv: list[str], env: dict | None = None, cwd: str | None = None):
    script = LIB / rel_script
    if not script.is_file():
        sys.exit(f"[fleet] Missing analysis script: {script}")
    print(f"[fleet] running {rel_script} {' '.join(argv)}", flush=True)
    subprocess.run([sys.executable, str(fp.__file__), str(script), *argv], cwd=cwd,
                   env={**os.environ, **(env or {})}, check=True)


def _check_out_folder(writes: str | None, fresh: bool):
    if not writes:
        return
    d = LIB / writes
    if d.is_symlink():
        if not fresh:
            sys.exit(f"[fleet] refused: {writes} is linked to the stored results. "
                     "Run again with --fresh-out to replace the link by an empty folder (the stored results are not touched).")
        d.unlink(); d.mkdir()


def main(doc: str, steps: dict[str, Step], argv=None):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="*", help="steps to run (none = list the steps): " + ", ".join(steps))
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop; nothing is run")
    ap.add_argument("--run-long", action="store_true", help="allow steps marked LONG (hours)")
    ap.add_argument("--fresh-out", action="store_true", help="replace a link to stored results by an empty output folder")
    ap.add_argument("--extra", default="", help="extra arguments for the original script (for example a worker number)")
    a = ap.parse_args(argv)
    if not a.step:
        print(textwrap.dedent(doc).strip(), "\n\nsteps:")
        for n, s in steps.items():
            print(f"  {n:18s} {'LONG ' if s.long else '     '}{s.cost:14s} {s.script} {' '.join(s.argv)}" + (f"   [{s.reproduces}]" if s.reproduces else ""))
        return
    for n in a.step:
        if n not in steps:
            sys.exit(f"unknown step {n!r}; choose from {list(steps)}")
    for n in a.step:
        s = steps[n]
        argv2 = s.argv + (a.extra.split() if a.extra else [])
        go = plan(f"{n}: {s.script} {' '.join(argv2)}",
                  [f"folder: {os.path.dirname(os.path.dirname(s.script))}", f"needs settings: {', '.join(s.needs) or 'none'}",
                   f"writes: {s.writes or 'its own out/ folder'}"] + ([f"note: {s.note}"] if s.note else [])
                  + ([f"reproduces: {s.reproduces}"] if s.reproduces else []), a.dry_run, s.cost + (" (LONG)" if s.long else ""))
        if not go:
            continue
        if s.long and not a.run_long:
            sys.exit(f"[fleet] {n} is a long run ({s.cost}); add --run-long to start it.")
        for k in s.needs:
            fp.require(k)
        _check_out_folder(s.writes, a.fresh_out)
        if s.freeze and not (LIB / s.freeze / "FREEZE_DONE").exists():
            if not a.run_long:
                sys.exit(f"[fleet] {n} needs {s.freeze}/FREEZE_DONE (the protocol was frozen); pass --run-long to create it.")
            (LIB / s.freeze / "FREEZE_DONE").write_text(f"protocol frozen as recorded in the original FROZEN.json; file created by this script {datetime.date.today()}\n")
        run_original(s.script, argv2, env=s.env, cwd=str(fp.require(s.cwd_key)) if s.cwd_key else None)
