"""Metrics and paired client-clustered bootstrap. Average precision and ROC-AUC follow scikit-learn's definitions (tested)."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def ap(y, s):
    return float(average_precision_score(y, s))


def auc(y, s):
    return float(roc_auc_score(y, s))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - p)))


class Rank:
    """Scores sorted once; every bootstrap replicate is a weighted cumulative sum. Ties count as groups."""

    def __init__(self, y, s):
        s = np.asarray(s, np.float64)
        self.o = np.argsort(-s, kind="stable")
        ss = s[self.o]
        self.y = np.asarray(y, np.float64)[self.o]
        self.e = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])

    def __call__(self, w=None, tops=(0.005, 0.01, 0.05)):
        w = np.ones(len(self.y)) if w is None else np.asarray(w, np.float64)[self.o]
        tp, n = np.cumsum(self.y * w), np.cumsum(w)
        P, T = tp[-1], n[-1]
        t, c = tp[self.e], n[self.e]
        pr = np.divide(t, c, out=np.zeros_like(t), where=c > 0)
        rec = t / P
        fpr = (c - t) / (T - P)
        out = {
            "ap": float(np.sum(np.diff(np.r_[0, rec]) * pr)),
            "auc": float(np.trapezoid(np.r_[0, rec], np.r_[0, fpr])),
        }
        for k in tops:
            cap = k * T
            j = np.searchsorted(c, cap)  # expected value inside a tie group cut by the budget
            t0, c0 = (t[j - 1], c[j - 1]) if j else (0.0, 0.0)
            h = t0 + (t[j] - t0) * (cap - c0) / max(c[j] - c0, 1e-12)
            out[f"p@{k}"] = float(h / cap)
            out[f"r@{k}"] = float(h / P)
        return out


def class_metrics(y, s):
    return Rank(y, s)()


def reg_metrics(y, p, w=None):
    y, p = np.asarray(y, float), np.maximum(np.asarray(p, float), 0)
    w = np.ones(len(y)) if w is None else w
    W = w.sum()
    e = p - y
    l = np.log1p(p) - np.log1p(y)
    return {
        "mae": float((w * np.abs(e)).sum() / W),
        "rmse": float(np.sqrt((w * e * e).sum() / W)),
        "rmse_log": float(np.sqrt((w * l * l).sum() / W)),
        "bias": float((w * e).sum() / W),
    }


def boot_weights(client, B, seed=7):
    """Poisson(1)-free exact client bootstrap: yields row weights, one multinomial draw of clients per replicate."""
    _, inv = np.unique(np.asarray(client), return_inverse=True)
    C = inv.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield rng.multinomial(C, np.full(C, 1.0 / C))[inv].astype(np.float64)


def bootstrap(kind, y, preds, client, B=1000, seed=7, pairs=()):
    """kind 'B' (ranking) or 'A' (regression). Returns {model: {metric: [point, lo, hi]}}, {(a, b): {metric: [a-b, lo, hi]}}."""
    f = {
        m: (Rank(y, s) if kind == "B" else (lambda w=None, s=s: reg_metrics(y, s, w)))
        for m, s in preds.items()
    }
    pt = {m: g() for m, g in f.items()}
    R = {m: [] for m in f}
    for w in boot_weights(client, B, seed):
        for m, g in f.items():
            R[m].append(g(w))
    K = list(next(iter(pt.values())))
    A = {m: np.array([[r[k] for k in K] for r in R[m]]) for m in R}
    q = lambda v, x: [float(x), *map(float, np.percentile(v, [2.5, 97.5]))]
    one = {m: {k: q(A[m][:, i], pt[m][k]) for i, k in enumerate(K)} for m in A}
    two = {
        (a, b): {k: q(A[a][:, i] - A[b][:, i], pt[a][k] - pt[b][k]) for i, k in enumerate(K)}
        for a, b in pairs
    }
    return one, two
