import json, time, logging
import numpy as np
from scipy.optimize import minimize
from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.serverapp import Grid, ServerApp

SPECS = [f'Spec_{i}' for i in range(8)]
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    logging.getLogger("flwr").setLevel(logging.WARNING)
    lam = float(context.run_config["lam"]); nfleet = int(context.run_config["nfleet"])
    out = str(context.run_config["result-path"])
    t_enter = time.time()
    while len(list(grid.get_node_ids())) < nfleet:
        time.sleep(1.0)
    nodes = sorted(grid.get_node_ids())
    t0 = time.time()
    log = []

    def agg(task):
        r = len(log) + 1; ts = time.time()
        content = RecordDict({"task": ConfigRecord({"task": json.dumps(task)})})
        msgs = [Message(content=content, dst_node_id=n, message_type="train.plain", group_id=str(r)) for n in nodes]
        reps = list(grid.send_and_receive(msgs))
        assert len(reps) == nfleet, f'round {r}: {len(reps)} replies'
        by_pid = {}
        for m in reps:
            if m.has_error():
                raise RuntimeError(m.error)
            by_pid[int(m.content.config_records["meta"]["pid"])] = m
        assert sorted(by_pid) == list(range(nfleet))
        tot = None
        for pid in range(nfleet):
            a = by_pid[pid].content.array_records["out"].to_numpy_ndarrays()
            tot = a if tot is None else [x + y for x, y in zip(tot, a)]
        log.append(dict(round=r, op=task["op"], s=time.time() - ts))
        return tot, by_pid

    _, reps = agg({"op": "catalogue"})
    tot = {s: {} for s in SPECS}
    for pid in range(nfleet):
        for s, vc in json.loads(str(reps[pid].content.config_records["meta"]["counts"])).items():
            for k, v in vc.items():
                tot[s][k] = tot[s].get(k, 0) + int(v)
    cats = {s: sorted([k for k, v in tot[s].items() if v >= 5]) for s in SPECS}
    p = sum(len(v) for v in cats.values())
    (st, ), _ = agg({"op": "stats", "cats": cats})
    n, s1, s2 = st
    ym = s1 / n; ysd = np.sqrt(max(s2 / n - ym ** 2, 0))

    def f(th):
        o, _ = agg({"op": "nllgrad", "theta": th.tolist()})
        b = th[1:p + 1]
        g = o[1] / n; g[1:p + 1] += 2 * lam * b
        return o[0][0] / n + lam * (b @ b), g
    th0 = np.zeros(p + 2); th0[0] = ym + 1.0; th0[-1] = np.log(max(ysd, 0.3))
    res = minimize(f, th0, jac=True, method='L-BFGS-B', options={'maxiter': 3000})
    t1 = time.time()
    json.dump(dict(theta=[float(x) for x in res.x], nit=int(res.nit), ok=bool(res.success), p=p, n=float(n), cats=cats,
                   rounds_total=len(log), rounds_nllgrad=sum(r['op'] == 'nllgrad' for r in log),
                   wait_nodes_s=t0 - t_enter, fit_wall_s=t1 - t0, t_fit_start=t0, t_fit_end=t1, round_log=log),
              open(out, 'w'))
