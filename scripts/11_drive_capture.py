import steps
F = "drive_capture/fixed/code/"
S = steps.Step
OUT = "drive_capture/fixed/out"
STEPS = {
    "point": S(F + "run_eval.py", ["--role", "eval", "point"], "10 min", ["backblaze_cache"], writes=OUT,
               reproduces="stored point_use2.npz"),
    "boot": S(F + "run_eval.py", ["--role", "eval", "boot"], "15 min", ["backblaze_cache"], writes=OUT),
    "refit": S(F + "run_eval.py", ["--role", "eval", "refit", "--draws", "0:200"], "200 draws", ["backblaze_cache"], True, writes=OUT,
               note="all 200 replay draws"),
    "assemble": S(F + "run_eval.py", ["--role", "eval", "assemble"], "1 min", ["backblaze_cache"], writes=OUT),
}
if __name__ == "__main__":
    steps.main('Estimate drive capture at the 2% quota.', STEPS)
