import json
import numpy as np
from scipy.special import log_ndtr
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp

LOG2PI = np.log(2 * np.pi)
CATS = ['model0', 'mfr']
app = ClientApp()


def design(z, cats):
    blocks = [np.stack([(z[c] == k) for k in cats[c]], 1).astype(float) for c in CATS]
    return np.hstack(blocks + [z['num']])


def nll_grad(theta, X, t, e, a):
    b0, beta, ls = theta[0], theta[1:-1], theta[-1]
    s = np.exp(ls); mu = b0 + X @ beta
    z = np.clip((np.log(t) - mu) / s, -1e4, 1e4); za = np.clip((np.log(a) - mu) / s, -1e4, 1e4)
    logS = log_ndtr(-z); logSa = log_ndtr(-za)
    nll = np.sum(e * (0.5 * z * z + ls + 0.5 * LOG2PI) - (1 - e) * logS + logSa)
    haz = np.exp(-0.5 * z * z - 0.5 * LOG2PI - logS); haza = np.exp(-0.5 * za * za - 0.5 * LOG2PI - logSa)
    gz = np.where(e == 1, z, haz); gmu = -gz / s + haza / s
    g = np.empty_like(theta); g[0] = gmu.sum(); g[1:-1] = X.T @ gmu
    g[-1] = np.sum(e) + np.sum(gz * -z) + np.sum(haza * za)
    return nll, g


@app.train("plain")
def local_op(msg: Message, context: Context) -> Message:
    task = json.loads(str(msg.content.config_records["task"]["task"]))
    pid = int(context.node_config["partition-id"])
    z = dict(np.load(str(context.node_config["data-path"])))
    cfg = {"pid": pid}
    if task["op"] == "catalogue":
        cnt = {}
        for c in CATS:
            k, n = np.unique(z[c], return_counts=True); cnt[c] = {str(a): int(b) for a, b in zip(k, n)}
        cfg["counts"] = json.dumps(cnt); outs = [np.zeros(1)]
    elif task["op"] == "stats":
        context.state["cats"] = ConfigRecord({"cats": json.dumps(task["cats"])})
        X = design(z, task["cats"]); ok = ~np.isnan(X)
        outs = [ok.sum(0).astype(float), np.nansum(X, 0), np.nansum(X * X, 0),
                np.array([len(z['t']), np.log(z['t']).sum()])]
    elif task["op"] == "setup":
        context.state["std"] = ConfigRecord({"std": json.dumps(task["std"])})
        outs = [np.zeros(1)]
    else:
        cats = json.loads(str(context.state["cats"]["cats"])); std = json.loads(str(context.state["std"]["std"]))
        mu, sd, keep = np.array(std["mu"]), np.array(std["sd"]), np.array(std["keep"], bool)
        X = design(z, cats); X = ((np.where(np.isnan(X), mu, X) - mu) / sd)[:, keep]
        nll, g = nll_grad(np.array(task["theta"]), X, z['t'], z['e'], z['a'])
        outs = [np.array([nll]), g]
    return Message(RecordDict({"out": ArrayRecord([np.asarray(o, float) for o in outs]),
                               "meta": ConfigRecord(cfg)}), reply_to=msg)
