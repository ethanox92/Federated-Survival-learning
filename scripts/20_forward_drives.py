import steps
C = "federated_analysis/calfwd/code/"
S = steps.Step
B = ["backblaze_cache"]
R = str(steps.LIB / "federated_analysis/calfwd/out/pilot_d017d")
STEPS = {
    "point-A90": S(C + "run_patched.py", ["point", "--cohort", "A", "--s", "90", "--mode", "fwd", "--out-root", R], "30 min", B, True,
                   writes="federated_analysis/calfwd/out", freeze="federated_analysis/calfwd"),
    "refit": S(C + "run_patched.py", ["refit", "--cohort", "A", "--s", "90", "--mode", "fwd", "--draws", "0:200", "--out-root", R], "200 draws", B, True,
               writes="federated_analysis/calfwd/out", freeze="federated_analysis/calfwd"),
    "assemble-A90": S(C + "run_patched.py", ["assemble", "--cohort", "A", "--s", "90", "--mode", "fwd", "--out-root", R], needs=B, writes="federated_analysis/calfwd/out"),
    "interval-A90": S("federated_analysis/calfwd/bca_v142_partA.py", needs=B, writes="federated_analysis/calfwd/out"),
    "boot-A90": S(C + "run_patched.py", ["boot", "--cohort", "A", "--s", "90", "--mode", "fwd", "--out-root", R], "30 min", B, True,
                  writes="federated_analysis/calfwd/out", freeze="federated_analysis/calfwd"),
}
SENSITIVITIES = str(steps.LIB / "federated_analysis/calfwd/out/desc")
for cohort, day in (("A", 120), ("E", 90)):
    for stage in ("point", "fixed-capture"):
        args = [stage, "--cohort", cohort, "--s", str(day), "--mode", "fwd", "--out-root", SENSITIVITIES]
        STEPS[f"{stage}-{cohort}{day}"] = S(C + "run_patched.py", args, "fixed-prediction comparison", B, True,
                                             writes="federated_analysis/calfwd/out", freeze="federated_analysis/calfwd")
STEPS["summary-E5"] = S(C + "calendar_summary.py", writes="federated_analysis/calfwd/out")

if __name__ == "__main__":
    steps.main('Fit and evaluate calendar-forward drive models.', STEPS)
