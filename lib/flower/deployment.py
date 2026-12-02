from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import psutil


def ports(count):
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]


def stop_processes(processes):
    descendants = set()
    for process in processes:
        try:
            descendants.update(psutil.Process(process.pid).children(recursive=True))
        except psutil.NoSuchProcess:
            pass
    for process in reversed(processes):
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    for child in descendants:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(descendants, timeout=5)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass


def run(app, parts, lam, delay, directory):
    fleet, control, runtime, *other = ports(13)
    proxies, nodes = other[:5], other[5:]
    directory.mkdir(parents=True)
    processes = []
    env = dict(os.environ, PYTHONUNBUFFERED="1", FLWR_TELEMETRY_ENABLED="0")
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    for name in ("flower-superlink", "flower-supernode", "flwr"):
        if not shutil.which(name, path=env["PATH"]):
            raise RuntimeError("Install the Flower dependency with uv sync --extra flower --locked.")

    def address(port):
        return f"127.0.0.1:{port}"

    def start(name, args, home, stack):
        home.mkdir(exist_ok=True)
        log = stack.enter_context((directory / (name + ".log")).open("w"))
        proc = subprocess.Popen(args, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(env, FLWR_HOME=str(home)))
        processes.append(proc)

    def check_services():
        for proc in processes:
            if proc.poll() is not None:
                raise RuntimeError(f"Flower service exited ({proc.returncode}). See {directory}.")

    def wait_for(port):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            check_services()
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    return
            time.sleep(0.2)
        raise TimeoutError(f"Flower service did not open port {port}. See {directory}.")

    with ExitStack() as stack:
        try:
            home = directory / "home"
            home.mkdir()
            (home / "config.toml").write_text(
                f'[superlink]\ndefault = "local"\n[superlink.local]\naddress = "{address(runtime)}"\ninsecure = true\n'
            )
            if delay is not None:
                start("proxy", [sys.executable, str(Path(__file__).with_name("proxy.py")),
                                "--lat-ms", str(delay), "--upstream", address(fleet),
                                "--listen", ",".join(map(str, proxies)), "--stats", str(directory / "proxy.json")], home, stack)
                wait_for(proxies[0])
            start("superlink", ["flower-superlink", "--insecure", "--fleet-api-address", address(fleet),
                                "--control-api-address", address(control), "--disable-runtime-dependency-installation",
                                "--host", "127.0.0.1", "--port", str(runtime)], home, stack)
            wait_for(fleet)
            wait_for(runtime)
            for i, node in enumerate(nodes):
                target = fleet if delay is None else proxies[i]
                conf = f'partition-id={i} data-path={json.dumps((parts / f"part{i}.npz").as_posix())}'
                start(f"node{i}", ["flower-supernode", "--insecure", "--superlink", address(target),
                                    "--host", "127.0.0.1", "--port", str(node), "--node-config", conf],
                      directory / f"node_home{i}", stack)
            output = directory / "result.json"
            cmd = ["flwr", "run", str(app), "local", "--run-config",
                   f'result-path={json.dumps(output.as_posix())} lam={lam} nfleet=5']
            with (directory / "submit.log").open("w") as log:
                subprocess.run(cmd, cwd=directory, env=dict(env, FLWR_HOME=str(home)), stdout=log,
                               stderr=subprocess.STDOUT, check=True, timeout=180)
            deadline = time.monotonic() + 3600
            while time.monotonic() < deadline:
                check_services()
                if output.exists():
                    try:
                        result = json.loads(output.read_text())
                    except json.JSONDecodeError:
                        time.sleep(0.1)
                        continue
                    if not result["ok"]:
                        raise RuntimeError(f"Flower optimizer failed. See {output}.")
                    return result
                time.sleep(1)
            raise TimeoutError(f"Flower run exceeded one hour. See {directory}.")
        finally:
            stop_processes(processes)
