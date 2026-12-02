import steps
W = "federated_analysis/fleetsweep/code/"
S = steps.Step
OUT = "federated_analysis/fleetsweep/out"
D = ["scania_prepared"]
STEPS = {
    "selftest": S(W + "sw_assemble.py", ["selftest"], "10 s", [], writes=OUT, note="synthetic"),
    "gate-g1": S(W + "sw_run.py", ["gate", "G1", "0,5", "10"], "20 min", D, True, writes=OUT, reproduces="stored Part C draws 0..4 (original v142-sweep-g1b)"),
    "worker": S(W + "sw_run.py", ["worker", "0", "1", "100"], "100 draws", D, True, writes=OUT, freeze="federated_analysis/fleetsweep"),
    "assemble": S(W + "sw_assemble.py", ["run"], "1 min", [], writes=OUT, freeze="federated_analysis/fleetsweep"),
}
if __name__ == "__main__":
    steps.main('Estimate capture across fleet counts and sizes.', STEPS)
