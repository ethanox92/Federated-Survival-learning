import steps
R = "federated_analysis/represented_capture/code/rep_capture.py"
S = steps.Step
OUT = "federated_analysis/represented_capture/out"
B = ["backblaze_cache", "records_root"]
STEPS = {
    "gate": S(R, ["gate"], "2 min", B, writes=OUT, reproduces="stored predictions"),
    "point": S(R, ["point"], "1 min", B, writes=OUT),
    "boot200": S(R, ["boot200"], "5 min", B, writes=OUT),
    "boot2000": S(R, ["boot2000"], "30 min", B, True, writes=OUT),
}
if __name__ == "__main__":
    steps.main('Estimate capture within the drive models represented at each center.', STEPS)
