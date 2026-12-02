import argparse
import hashlib
import json
import importlib.util
import os
import shutil
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import fleetpaths

ROOT = Path(__file__).resolve().parents[1]
RAW = {
    "scania_raw": ("train_tte.csv", "train_specifications.csv", "train_operational_readouts.csv"),
    "backblaze_raw": ("data_Q4_2025.zip", "data_Q1_2026.zip", "data_Q2_2026.zip"),
}


def numbered_steps(filename):
    spec = spec_from_file_location("paper_stages", ROOT / "scripts" / filename)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.STEPS)


def commands():
    def lib(folder, *programs):
        for command in programs:
            program, *args = command.split()
            yield [f"lib/{folder}/{program}.py", *args]

    def script(filename, *options):
        return ["scripts/" + filename + ".py", *options]

    for stage in ("scania-convert", "scania-split"):
        yield script("01_prepare_scania", stage, "--force")
    for stage in ("drives-extract", "drives-build"):
        yield script("02_prepare_backblaze", stage)
    for population in ("trucks", "drives"):
        for distribution in ("lognormal", "weibull"):
            yield from lib("model_form", f"{population}_refit --dist {distribution}")
    yield script("05_drive_features")
    for stage in ("protocols", "ranking", "ranking-splits", "single-tuned", "capture-dev", "capture-eval"):
        yield script("04_truck_inputs", stage)
    yield from lib("drive_capture/fixed/code", "run_eval --role dev point")
    for stage in ("point", "boot", "refit", "assemble"):
        yield script("11_drive_capture", stage, "--run-long")
        if stage == "point":
            yield script("15_drive_list_calibration")
    yield from lib("design_resampling", "trucks_cluster", "drives_cluster")
    yield from lib("validation/trucks_posthoc/code", "refit_scores", "n2_rank", "n2_list_fit", "boot_list")
    yield from lib("validation/drives_posthoc/code", "fits", "boot_use1", "boot_use2")
    yield from lib("validation/n1/code", "train", "extract_new", "evaluate")
    yield from lib("ranking_sensitivity", "trucks_m2_m5", "drives_m1_m4", "drives_m3_m5")
    yield from lib("censoring_and_fallback/trucks/code", "c2_rank_fallback")
    yield from lib("censoring_and_fallback/drives/code", "c2_drives", "c4_netbenefit")
    yield from lib("model_comparisons/drives/code", "d4_netbenefit_e", "d1_tipping", "d3_own_centre",
                   "d8_loco", "d9_scale --ridge-scale mean", "d9_scale --ridge-scale sum", "d10_baselines")
    yield from lib("model_comparisons/trucks/code", "d10_list fit", "d10_rank", "d11_dp_rank", "d12_list run 1000 0 1")
    for stage in numbered_steps("10_truck_capture.py"):
        yield script("10_truck_capture", stage)
    yield from lib("capture_and_workload/trucks/code", "g2_refit worker 0 1 200", "g2_refit assemble 200")
    yield from lib("net_benefit/trucks/code", "h1_fit gate", "h1_fit fit", "h1_capture", "h2_netbenefit")
    yield from lib("capture_and_workload/drives/code", "e_drives", "g3_events", "g1_design_risk", "g2_drive_score",
                   "g4_classifier", "d5_entry_age")
    for filename in ("12_readouts", "13_tuned_locals", "14_matched_sizes", "19_resampling_inputs"):
        for stage in numbered_steps(filename + ".py"):
            yield script(filename, stage, "--run-long")
    for stage in ("point-A90", "refit", "boot-A90", "assemble-A90", "interval-A90",
                  "point-A120", "fixed-capture-A120", "point-E90", "fixed-capture-E90", "summary-E5"):
        yield script("20_forward_drives", stage, "--run-long")
    for filename in ("21_fleet_sweep", "22_represented_models", "30_intervals_delete_d"):
        for stage in numbered_steps(filename + ".py"):
            yield script(filename, stage, "--run-long")
    yield script("export_results")
    yield script("23_flower_results", "--compute")


def source_files():
    for folder in ("scripts", "lib"):
        for p in sorted((ROOT / folder).rglob("*")):
            if p.is_file() and not p.is_symlink() and not any(
                x in {"out", "cache", "logs", "__pycache__", "frozen", "dist", ".venv"} for x in p.relative_to(ROOT).parts
            ) and p.suffix in {".py", ".toml", ".json", ".txt"}:
                yield p
    yield from sorted((ROOT / "notebooks").glob("*.ipynb"))
    for name in (".python-version", "pyproject.toml", "uv.lock", "config.toml"):
        yield ROOT / name


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def layout(work, code, env):
    lib = code / "lib"
    cache = work / "backblaze_cache"
    generated = work / "intermediate"
    for key, value in (("code_root", code), ("backblaze_cache", cache), ("scania_prepared", work / "scania_prepared"),
                       ("records_root", generated), ("thesis_records", generated / "thesis_records"), ("out_dir", work / "results")):
        env["FEDAFT_" + key.upper()] = str(value)
        value.mkdir(parents=True, exist_ok=True)
    fixed = lib / "drive_capture/fixed"
    for target, link in ((cache, lib / "backblaze/cache"), (cache, fixed / "cache"),
                         (cache, lib / "federated_analysis/fullproc/vendor/drives/cache"),
                         (fixed / "out", lib / "backblaze/out"), (fixed / "out", lib / "drive_capture/frozen/record")):
        target.mkdir(parents=True, exist_ok=True)
        if link.exists() and link.samefile(target):
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
        except OSError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) != 1314:
                raise
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
    for folder in ("validation/n1", "validation/trucks_posthoc", "ranking_sensitivity",
                   "censoring_and_fallback/trucks", "model_comparisons/trucks", "capture_and_workload/trucks",
                   "net_benefit/trucks"):
        (lib / folder / "out").mkdir(exist_ok=True)
    (lib / "federated_analysis/tuned_locals/FREEZE_DONE").write_text("Replicating the fixed v16.1 tuning protocol.\n")


def lock_work(stream):
    if os.name == "nt":
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def main():
    parser = argparse.ArgumentParser(description='Rebuild the v16.1 analyses in a separate working directory from the public input files.')
    parser.add_argument("--work", type=Path, help="new directory for the working copy, intermediate fits and tables")
    parser.add_argument("--list", action="store_true", help="print the computation order")
    parser.add_argument("--stop-after", type=int, metavar="N", help="stop after stage N from --list")
    args = parser.parse_args()
    runs = list(commands())
    if args.list:
        for n, command in enumerate(runs, 1):
            print(n, *command)
        return
    if args.stop_after is not None and not 1 <= args.stop_after <= len(runs):
        parser.error("--stop-after must name a stage shown by --list")
    if (args.stop_after is None or args.stop_after == len(runs)) and importlib.util.find_spec("flwr") is None:
        parser.error("install the full environment with uv sync --locked --extra flower")
    if args.work is None:
        parser.error("supply --work PATH or --list")
    work = args.work.resolve()
    if work == ROOT or ROOT in work.parents:
        parser.error("--work must be outside the extracted code directory")
    raw = {key: fleetpaths.get(key).resolve() for key in RAW}
    inputs = [raw[key] / name for key, names in RAW.items() for name in names]
    for path in inputs:
        if not path.is_file():
            parser.exit(1, f"Missing public input: {path}\n")
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".run.lock").open("a+b") as lock:
        try:
            lock_work(lock)
        except OSError as exc:
            parser.exit(1, f"Cannot lock the working directory {work}: {exc}\n")
        run_stages(work, raw, runs, args.stop_after, parser)


def run_stages(work, raw, runs, stop_after, parser):
    code = work / "code"
    files = list(source_files())
    manifest = work / "inputs.json"
    if not manifest.exists() and any(p.name not in {".run.lock", "inputs.tmp"} for p in work.iterdir()):
        parser.error("--work must start empty")
    # Completed stages are reusable only if inputs, source files and the command list still match.
    identity = {"inputs": {f"{key}/{name}": digest(raw[key] / name) for key, names in RAW.items() for name in names},
                "source": {p.relative_to(ROOT).as_posix(): digest(p) for p in files},
                "commands": runs}
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        parser.error("source files or input data changed; start with a new work directory")
    if not manifest.exists():
        pending = work / "inputs.tmp"
        pending.write_text(json.dumps(identity, indent=2))
        pending.replace(manifest)
    for p in files:
        target = code / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != identity["source"][p.relative_to(ROOT).as_posix()]:
                parser.error(f"working source has changed: {target}")
        else:
            pending = target.with_name(target.name + ".tmp")
            shutil.copyfile(p, pending)
            pending.replace(target)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FEDAFT_", "TL_", "D9_", "C_OUT"))}
    env.update({"FEDAFT_" + k.upper(): str(v) for k, v in raw.items()})
    env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "POLARS_MAX_THREADS", "PYTHONDONTWRITEBYTECODE")})
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.pop("R3_PILOT", None)
    layout(work, code, env)
    config = "".join(f"{key} = {json.dumps(env['FEDAFT_' + key.upper()], ensure_ascii=False)}\n" for key in fleetpaths.KEYS)
    (code / "config.local.toml").write_text(config, encoding="utf-8")
    checkpoints = work / "stages"
    checkpoints.mkdir(exist_ok=True)
    for n, command in enumerate(runs[:stop_after], 1):
        mark = checkpoints / f"{n:03d}.done"
        if mark.is_file():
            continue
        print(f"[{n}/{len(runs)}]", *command, flush=True)
        script, *options = command
        cmd = [sys.executable, str(code / script), *options]
        if script.startswith("lib/"):
            cmd.insert(1, str(code / "scripts/fleetpaths.py"))
        subprocess.run(cmd, env=env, cwd=code, check=True)
        mark.touch()
    print(work / "results")


if __name__ == "__main__":
    main()
