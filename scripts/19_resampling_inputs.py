import steps

BASE = "federated_analysis/fullproc"
OUT = BASE + "/out"
S = steps.Step
STEPS = {
    "truck-point": S(BASE + "/code/truck_point.py", needs=["scania_prepared"], writes=OUT),
    "drive-point": S(BASE + "/code/drive_point.py", needs=["backblaze_cache"], writes=OUT),
    "truck-anchors": S(BASE + "/code/c_truck_refit.py", ["worker", "0", "1", "100"], "100 ten-split draws", ["scania_prepared"], True, writes=OUT, freeze=BASE),
    "drive-anchor": S(BASE + "/code/c_drive_refit.py", ["worker", "0", "1", "1"], "one drive refit draw", ["backblaze_cache"], True, writes=OUT, freeze=BASE),
}
if __name__ == "__main__":
    steps.main('Generate the reference quantities needed for the fleet sweep and delete-d intervals.', STEPS)
