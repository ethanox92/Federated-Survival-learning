import steps
R = "readouts_and_calibration/r1r2/code/"
S = steps.Step
OUT = "readouts_and_calibration/r1r2/out"
STEPS = {
    "gate": S(R + "r12_fit.py", ["gate"], "4 min", ["scania_prepared"], writes=OUT, reproduces="stored G2 fits (fed70, single70) of r1r2/out"),
    "new-fits": S(R + "r12_fit.py", ["new"], "5 min", ["scania_prepared"], writes=OUT, note="fed0/single0 and fed30/single30 arms"),
    "capture": S(R + "r12_capture.py", ["1000"], "10 min", ["scania_prepared"], writes=OUT),
    "refit-worker": S(R + "r12_refit.py", ["worker", "0", "1", "200"], "hours", ["scania_prepared"], True, writes=OUT),
    "refit-assemble": S(R + "r12_refit.py", ["assemble", "200"], "1 min", ["scania_prepared"], writes=OUT),
}
if __name__ == "__main__":
    steps.main('Compare truck selection with and without operational readouts.', STEPS)
