import steps
R = "readouts_and_calibration/r3r5/code/"
S = steps.Step
OUT = "readouts_and_calibration/r3r5/out"
D = ["scania_prepared"]
STEPS = {
    "gate": S(R + "gate.py", [], "2 min", D, writes=OUT, reproduces="G-a: stored G2 fits to 1e-9, capture 0.5727724 / 0.5110578"),
    "r5-calibration": S(R + "r5_calibration.py", ["1000"], "1 min", D, writes=OUT),
    "r4-fit": S(R + "r4_baselines.py", ["fit", "0", "10"], "3 min", D, writes=OUT),
    "r4-boot": S(R + "r4_baselines.py", ["boot", "10", "1000"], "3 min", D, writes=OUT),
    "r4-rank": S("model_comparisons/trucks/code/d10_rank.py", [], "30 s", D, writes=OUT,
                 env={"FEDAFT_RANK_OUTPUT": str(steps.LIB / OUT / "ranking")}),
    "r3-sm-point": S(R + "r3_sm.py", ["point"], "20 s per seed", D, writes=OUT, note="all ten fold seeds; use --extra for a single seed"),
    "r3-sm-refit": S(R + "r3_sm.py", ["refit", "0", "1", "200"], "35 min", D, True, writes=OUT),
    "r3-sm-assemble": S(R + "r3_sm.py", ["assemble", "200"], "1 min", D, writes=OUT),
    "r3-fact-split": S(R + "r3_factorial.py", ["split", "0", "20", "1000"], "26 min", D, True, writes=OUT),
    "r3-fact-gate": S(R + "r3_factorial.py", ["gate"], "1 min", D, writes=OUT),
    "r3-fact-summary": S(R + "r3_factorial.py", ["summary"], "10 s", D, writes=OUT),
}
if __name__ == "__main__":
    steps.main('Evaluate matched-size training samples, aggregation and calibration.', STEPS)
