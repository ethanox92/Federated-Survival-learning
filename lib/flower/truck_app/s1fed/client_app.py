import json
import numpy as np
from scipy.special import log_ndtr
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp

LOG2PI = np.log(2 * np.pi)
SPECS = [f'Spec_{i}' for i in range(8)]
app = ClientApp()


def onehot(z, cats):
    blocks = []
    for s in SPECS:
        v = z[s]
        blocks.append(np.stack([(v == k) for k in cats[s]], 1).astype(float))
    return np.hstack(blocks)


def nllgrad(theta, X, T, E):
    p = X.shape[1]; y = np.log(T)
    b0, b, ls = theta[0], theta[1:p + 1], theta[p + 1]
    s = np.exp(ls); mu = b0 + X @ b; z = (y - mu) / s
    ll_e = -ls - 0.5 * z ** 2 - 0.5 * LOG2PI; ll_c = log_ndtr(-z)
    ll = np.where(E == 1, ll_e, ll_c)
    h = np.exp(-0.5 * z ** 2 - 0.5 * LOG2PI - ll_c)
    dz = np.where(E == 1, -z, -h); dmu = -dz / s
    dls = np.where(E == 1, -1.0, 0.0) + dz * (-z)
    g_mu = -dmu
    return -ll.sum(), np.concatenate([[g_mu.sum()], X.T @ g_mu, [-dls.sum()]])


@app.train("plain")
def local_op(msg: Message, context: Context) -> Message:
    task = json.loads(str(msg.content.config_records["task"]["task"]))
    pid = int(context.node_config["partition-id"])
    z = np.load(str(context.node_config["data-path"]))
    T, E = z["T"], z["E"]
    cfg = {"pid": pid}
    if task["op"] == "catalogue":
        cnt = {}
        for s in SPECS:
            k, n = np.unique(z[s], return_counts=True)
            cnt[s] = {str(a): int(b) for a, b in zip(k, n)}
        cfg["counts"] = json.dumps(cnt)
        outs = [np.zeros(1)]
    elif task["op"] == "stats":
        context.state["cats"] = ConfigRecord({"cats": json.dumps(task["cats"])})
        lt = np.log(T); outs = [np.array([len(T), lt.sum(), (lt ** 2).sum()])]
    else:
        X = onehot(z, json.loads(str(context.state["cats"]["cats"])))
        nll, g = nllgrad(np.array(task["theta"]), X, T, E)
        outs = [np.array([nll]), g]
    return Message(RecordDict({"out": ArrayRecord([np.asarray(o, float) for o in outs]),
                               "meta": ConfigRecord(cfg)}), reply_to=msg)
