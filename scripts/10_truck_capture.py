import steps
T = "capture_and_workload/trucks/code/"
S = steps.Step
STEPS = {
    "fit-eval": S(T + "g2_fit.py", ["eval"], "4 min", ["scania_prepared"], writes="capture_and_workload/trucks/out"),
    "fit-dev": S(T + "g2_fit.py", ["dev"], "2 min", ["scania_prepared"], writes="capture_and_workload/trucks/out"),
    "capture": S(T + "g2_capture.py", ["1000"], "10 min", ["scania_prepared"], writes="capture_and_workload/trucks/out",
                 reproduces="stored out/g2_trucks.json (0.5727724020 / 0.5110578122)"),
    "g3": S(T + "g3_trucks.py", ["2000"], "12 min", ["scania_prepared"], writes="capture_and_workload/trucks/out", note="net benefit and workload"),
    "g4-rank": S(T + "g4_trucks.py", ["rank"], "1 min", ["scania_prepared"], writes="capture_and_workload/trucks/out"),
    "g4-listfit": S(T + "g4_trucks.py", ["listfit"], "2 min", ["scania_prepared"], writes="capture_and_workload/trucks/out"),
    "g4-listboot": S(T + "g4_trucks.py", ["listboot", "2000"], "5 min", ["scania_prepared"], writes="capture_and_workload/trucks/out"),
    "g1": S(T + "g1_trucks.py", [], "10 s", ["scania_prepared"], writes="capture_and_workload/trucks/out"),
}
if __name__ == "__main__":
    steps.main('Estimate truck capture at the 25% quota.', STEPS)
