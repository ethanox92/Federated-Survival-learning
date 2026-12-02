from __future__ import annotations
import os, sys, tomllib
from pathlib import Path

ROOT = Path(os.environ.get("FEDAFT_CODE_ROOT") or Path(__file__).resolve().parents[1]).resolve()
LIB = Path(__file__).resolve().parents[1] / "lib"
KEYS = ("scania_raw", "scania_prepared", "backblaze_raw", "backblaze_cache", "records_root", "thesis_records", "out_dir")


def _root() -> Path:
    env = os.environ.get("FEDAFT_CODE_ROOT")
    return Path(env).resolve() if env else ROOT


def _read(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _desktop_ress() -> Path | None:
    desktops = []
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
                value, _ = winreg.QueryValueEx(key, "Desktop")
                desktops.append(Path(os.path.expandvars(value)))
        except OSError:
            pass
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        if os.environ.get(var):
            desktops.append(Path(os.environ[var]) / "Desktop")
    desktops.extend((Path.home() / "OneDrive" / "Desktop", Path.home() / "Desktop"))
    candidates = [desktop / "ress" for desktop in desktops]
    for folder in candidates:
        if (folder / "data").is_dir():
            return folder
    return None


def load_config() -> dict[str, Path]:
    root = _root()
    cfg: dict = {}
    if (root / "config.toml").is_file():
        cfg.update(_read(root / "config.toml"))
    workspace = _desktop_ress()
    profile = root / "config.ress.toml"
    if workspace is not None and profile.is_file():
        cfg.update({key: str(workspace / value) for key, value in _read(profile).items()})
    if (root / "config.local.toml").is_file():
        cfg.update(_read(root / "config.local.toml"))
    if os.environ.get("FEDAFT_CONFIG"):
        cfg.update(_read(Path(os.environ["FEDAFT_CONFIG"])))
    for k in KEYS:
        v = os.environ.get("FEDAFT_" + k.upper())
        if v:
            cfg[k] = v
    out: dict[str, Path] = {}
    for k in KEYS:
        if k in cfg:
            p = Path(os.path.expanduser(str(cfg[k])))
            out[k] = p if (p.is_absolute() or p.root) else (root / p).resolve()
    return out


def get(key: str) -> Path:
    cfg = load_config()
    if key not in cfg:
        raise KeyError(f"setting {key!r} is not set")
    return cfg[key]


def require(key: str, must_contain: str | None = None) -> Path:
    p = get(key)
    hint = {
        "scania_raw": "Download SCANIA Component X (https://doi.org/10.5878/jvb5-d390) and put the csv files there.",
        "scania_prepared": "Run `uv run python scripts/01_prepare_scania.py scania-convert scania-split` after downloading SCANIA.",
        "backblaze_raw": "Download the Backblaze Drive Stats quarterly zips (see README.md) and put them there.",
        "backblaze_cache": "Build the drive cache with `uv run python scripts/02_prepare_backblaze.py drives-extract drives-build`.",
        "records_root": "Run scripts/reproduce_paper.py to create the intermediate analysis directories.",
        "thesis_records": "Run scripts/04_truck_inputs.py to generate the ranking fits.",
        "out_dir": "",
    }.get(key, "")
    if not p.exists() or (must_contain and not any(p.glob(must_contain)) and not (p / must_contain).exists()):
        sys.exit(f"[fleet] data not found: setting '{key}' -> {p}"
                 + (f" (expected something like '{must_contain}')" if must_contain else "")
                 + f"\n[fleet] {hint}\n[fleet] Set the path in config.local.toml or FEDAFT_{key.upper()}. Nothing was run.")
    return p


def out_dir(sub: str = "") -> Path:
    p = get("out_dir") / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def install_platform_support() -> None:
    try:
        import resource
    except ImportError:
        import time, types
        stub = types.ModuleType("resource")
        stub.RUSAGE_SELF, stub.RUSAGE_CHILDREN = 0, -1
        stub.getrusage = lambda who: types.SimpleNamespace(ru_utime=time.process_time() if who == 0 else 0.0, ru_stime=0.0)
        sys.modules["resource"] = stub


def run_original(path: str | Path, argv: list[str] | None = None, cwd: str | Path | None = None) -> None:
    install_platform_support()
    path = Path(path).resolve()
    old = (sys.argv[:], sys.path[:], os.getcwd())
    sys.argv = [str(path)] + list(argv or [])
    sys.path.insert(0, str(path.parent))
    if cwd:
        os.chdir(cwd)
    try:
        ns = {"__name__": "__main__", "__file__": str(path), "__builtins__": __builtins__}
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    finally:
        sys.argv = old[0]
        sys.path[:] = old[1]
        os.chdir(old[2])


if __name__ == "__main__":
    import runpy
    install_platform_support()
    target = Path(sys.argv[1]).resolve()
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(target.parent))
    runpy.run_path(str(target), run_name="__main__")
