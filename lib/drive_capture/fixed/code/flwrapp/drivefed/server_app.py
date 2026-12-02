import json, time, logging
import numpy as np
from scipy.optimize import minimize
from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.serverapp import Grid, ServerApp

CATS = ['model0', 'mfr']
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    logging.getLogger("flwr").setLevel(logging.WARNING)
    lam = float(context.run_config["lam"]); nfleet = int(context.run_config["nfleet"])
    out = str(context.run_config["result-path"])
    t_enter = time.time()
    while len(list(grid.get_node_ids())) < nfleet:
        time.sleep(1.0)
    nodes = sorted(grid.get_node_ids()); t0 = time.time(); log = []; nbytes = [0]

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
            nbytes[0] += sum(x.nbytes for x in a)
            tot = a if tot is None else [x + y for x, y in zip(tot, a)]
        log.append(dict(round=r, op=task["op"], s=time.time() - ts))
        return tot, by_pid

    _, reps = agg({"op": "catalogue"})
    tot = {c: {} for c in CATS}
    for pid in range(nfleet):
        for c, vc in json.loads(str(reps[pid].content.config_records["meta"]["counts"])).items():
            for k, v in vc.items():
                tot[c][k] = tot[c].get(k, 0) + int(v)
    cats = {c: sorted([k for k, v in tot[c].items() if v >= 5]) for c in CATS}
    (cnt, s1, s2, ts), _ = agg({"op": "stats", "cats": cats})
    mu = s1 / np.maximum(cnt, 1e-12); var = s2 / np.maximum(cnt, 1e-12) - mu ** 2
    keep = (var > 1e-10) & (cnt > 0); sd = np.sqrt(np.where(keep, var, 1))
    agg({"op": "setup", "std": {"mu": mu.tolist(), "sd": sd.tolist(), "keep": keep.astype(int).tolist()}})
    n = ts[0]; p = int(keep.sum())

    def f(th):
        o, _ = agg({"op": "nllgrad", "theta": th.tolist()})
        b = th[1:-1]; g = o[1] / n; g[1:-1] += lam * b
        return o[0][0] / n + 0.5 * lam * (b @ b), g
    th0 = np.r_[ts[1] / n + 1.0, np.zeros(p), 0.0]
    res = minimize(f, th0, jac=True, method='L-BFGS-B', options={'maxiter': 1000, 'gtol': 1e-9, 'ftol': 1e-13, 'maxls': 50})
    t1 = time.time()
    json.dump(dict(theta=[float(x) for x in res.x], nit=int(res.nit), ok=bool(res.success), p=p, n=float(n), cats=cats,
                   rounds_total=len(log), rounds_nllgrad=sum(r['op'] == 'nllgrad' for r in log), bytes_received_total=nbytes[0],
                   wait_nodes_s=t0 - t_enter, fit_wall_s=t1 - t0, round_log=log), open(out, 'w'))
