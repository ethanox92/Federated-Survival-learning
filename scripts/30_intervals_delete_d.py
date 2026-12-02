import steps
V = "federated_analysis/delete_d_intervals/code/"
S = steps.Step
STEPS = {
    "v143-ref-truck": S(V + "v143_truck.py", ["ref"], "5 min", ["scania_prepared"], writes="federated_analysis/delete_d_intervals/out"),
    "v143-ref-drive": S(V + "v143_drive.py", ["ref"], "2 min", ["backblaze_cache"], writes="federated_analysis/delete_d_intervals/out"),
    "v143-gate-1": S(V + "v143_gates.py", ["g1"], needs=["scania_prepared"]),
    "v143-gate-2": S(V + "v143_gates.py", ["g2"], needs=["backblaze_cache"]),
    "v143-gates-4-5": S("federated_analysis/delete_d_intervals/tests/test_v143.py", ["--drives-real"], needs=["backblaze_cache"]),
    "v143-fleet-replicates": S(V + "v143_truck.py", ["fleetrep", "0", "1"], "20 fleet draws", ["scania_prepared"], True),
    "v143-gate-3t": S(V + "v143_gates.py", ["g3t"], "1.5 min", ["scania_prepared"], writes="federated_analysis/delete_d_intervals/out"),
    "v143-gate-3d": S(V + "v143_gates.py", ["g3d"], "2 min", ["backblaze_cache"], writes="federated_analysis/delete_d_intervals/out"),
    "v143-truck-worker": S(V + "v143_truck.py", ["worker", "0", "1"], "hours", ["scania_prepared"], True, writes="federated_analysis/delete_d_intervals/out"),
    "v143-drive-worker": S(V + "v143_drive.py", ["worker", "0", "1"], "hours", ["backblaze_cache"], True, writes="federated_analysis/delete_d_intervals/out"),
    "v143-assemble-truck": S(V + "v143_assemble.py", ["truck"], "1 min", [], writes="federated_analysis/delete_d_intervals/out"),
    "size-weighted-drives": S(V + "v143_d4sw.py", writes="federated_analysis/delete_d_intervals/out"),
    "v143-assemble-drive": S(V + "v143_assemble.py", ["drive"], "1 min", [], writes="federated_analysis/delete_d_intervals/out"),
}
if __name__ == "__main__":
    steps.main('Compute delete-d refit intervals.', STEPS)
