"""Secondary views of E04 from the saved simulation. No model runs.

1. Scores without extreme clients (busiest month of the previous 12 above the 99.9th percentile of training counts, as in evaluate.py).
2. Inactive months: EventGPT and simple rules on the same rows, with matched estimators. "Sampled" is the share of 16 draws without a
   transaction. "Exact probability" is the Poisson rule's formula. "Calculated approximation" is EventGPT's counterpart: one minus the
   summed chances of a first transaction, averaged over 16 paths. It is not bounded and falls below 0 for some rows, so it is also scored
   after limiting it to 0-1.
3. Examples: within each activity group of the final sample, without extreme clients, the client-month whose absolute error of the median is
   the group's median error (typical) and its 95th percentile (poor); ties go to the lowest row number.
"""

import json
import numpy as np
import pandas as pd
from eventgpt.hub import load_folder
from . import paths
from .features import DIR
from .guard import require_unlocked
from .metrics import Rank, auc
from .rows import events_before, get_fold, load_labels, load_rows
from .sim import DAY, OUT, crps
from .subsets import NAMES, segment
from .util import dump


def rules(r, k):
    """Draws and rate of the simple rules of sim.analyse, with the same random draws."""
    f = get_fold(int(r.fold.iloc[0]))
    assert r.client_idx.max() < len(f.ids), "run with BFM_STREAM=aligned"
    assert (np.asarray(f.ids)[r.client_idx] == r.client_id.to_numpy()).all(), "run with BFM_STREAM=aligned"
    cut, end = r.cut.to_numpy(), r.cut_end.to_numpy()
    n = lambda j: f.trx_cum[events_before(f, r.client_idx, cut - j * 30 * 86400)]
    days = (end - cut) / DAY
    lam = (n(0) - n(3)) / 90 * days
    six = np.stack([n(j) - n(j + 1) for j in range(6)], 1).astype(float) * days[:, None] / 30
    poisson = np.random.default_rng(0).poisson(lam[:, None], (len(r), k)).astype(float)
    return poisson, six, lam


def inactivity(client, y, C, prob, poisson, six, lam, B=1000):
    z = (y == 0).astype(float)
    none = lambda q: (q == 0).mean(1)
    S = {
        "EventGPT, sampled": none(C),
        "Poisson, client's 90-day rate, sampled": none(poisson),
        "EventGPT, calculated approximation": prob,
        "EventGPT, calculated approximation limited to 0-1": prob.clip(0, 1),
        "Poisson, client's 90-day rate, exact probability": np.exp(-lam),
        "Client's last 6 months": none(six),
        "Last 30 days repeated": none(six[:, :1]),
        "Constant (observed rate)": np.full(len(z), z.mean()),
    }
    u, inv = np.unique(client, return_inverse=True)
    g = np.random.default_rng(7)
    W = [g.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv].astype(float) for _ in range(B)]
    brier = {m: (p - z) ** 2 for m, p in S.items()}
    rank = {m: Rank(z, p) for m, p in S.items()}
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    bb = {m: np.array([np.average(e, weights=w) for w in W]) for m, e in brier.items()}
    ba = {m: np.array([h(w, tops=())["auc"] for w in W]) for m, h in rank.items()}
    o = {
        "rows": len(z),
        "clients": len(u),
        "inactive_share": float(z.mean()),
        "EventGPT_approximation_below_0": int((prob < 0).sum()),
        "scores": {
            m: {
                "brier": [float(brier[m].mean()), *ci(bb[m])],
                "auc": [auc(z, p), *ci(ba[m])],
                "mean_prediction": float(p.mean()),
            }
            for m, p in S.items()
        },
        "EventGPT_minus_Poisson": {},
        "reliability": {
            m: [
                [float(p[b].mean()), float(z[b].mean()), int(b.sum())]
                for u in range(10)
                if (b := np.minimum((p * 10).astype(int), 9) == u).any()
            ]
            for m, p in S.items()
            if m in ("EventGPT, calculated approximation limited to 0-1", "Poisson, client's 90-day rate, exact probability")
        },
    }
    for e in ("sampled", "calculated approximation", "calculated approximation limited to 0-1"):
        a, b = f"EventGPT, {e}", f"Poisson, client's 90-day rate, {'sampled' if e == 'sampled' else 'exact probability'}"
        o["EventGPT_minus_Poisson"][e] = {
            "brier": [float(brier[a].mean() - brier[b].mean()), *ci(bb[a] - bb[b])],
            "auc": [auc(z, S[a]) - auc(z, S[b]), *ci(ba[a] - ba[b])],
        }
    return o


def examples(r, y, C, med, last, boosting, seg, keep):
    e, out = np.abs(med - y), []
    for n in NAMES:
        j = np.flatnonzero((seg == n) & keep)
        if len(j) < 20:
            continue
        for kind, p in (("typical", 50), ("poor", 95)):
            k = j[np.flatnonzero(e[j] == np.percentile(e[j], p, method="nearest"))[0]]
            out.append(
                {
                    "activity": n,
                    "example": kind,
                    "month": r.mon[k],
                    "last_month": round(float(last[k]), 1),
                    "actual": int(y[k]),
                    "simulated_median": float(med[k]),
                    "simulated_10_90": np.percentile(C[k], [10, 90], method="nearest").tolist(),
                    "boosting": round(float(boosting[k]), 1),
                }
            )
    return out


def main():
    require_unlocked("secondary view of E04 final")
    r = pd.read_parquet(OUT / "final_rows.parquet")
    ev = pd.read_parquet(OUT / "final_events.parquet")
    N, K = len(r), 16
    vocab = load_folder(paths.HUB / "aligned-s42")[1]
    trx = {i for t, i in vocab.structured.items() if t.startswith("name=trx_")}
    t = ev[ev["name"].isin(trx)]
    C = np.bincount(t["row"] * K + t["path"], minlength=N * K).reshape(N, K).astype(float)
    y = r["count"].to_numpy(float)
    T = load_rows("test").reset_index(drop=True)
    T["i"] = np.arange(len(T))
    i = (
        r[["client_id", "mon"]]
        .merge(T[["client_id", "mon", "i"]], on=["client_id", "mon"], how="left")
        .i.to_numpy()
    )
    assert not np.isnan(i).any()
    i = i.astype(int)
    X = pd.read_parquet(DIR / "eng_test.parquet")
    q = float(np.quantile(load_labels("train")["count"], 0.999))
    keep = np.nan_to_num(X.n_max12.to_numpy(float)[i]) <= q
    assert (load_labels("test")["count"].to_numpy(float)[i] == y).all()
    rep = np.load(paths.RUNS / "simple_last_month_A1/pred_test.npy")[i]
    med = np.median(C, 1)
    ens = {s: np.load(paths.RUNS / f"gbm_eng_A1_s{s}/pred_test.npy")[i] for s in (0, 1)}

    def m(k):
        d = {
            "rows": int(k.sum()),
            "mae_simulation_median": float(np.abs(med[k] - y[k]).mean()),
            "mae_last_month": float(np.abs(rep[k] - y[k]).mean()),
            "mae_boosting": float(np.mean([np.abs(e[k] - y[k]).mean() for e in ens.values()])),
            "crps_simulation": float(crps(C[k], y[k]).mean()),
        }
        for lo, hi in ((10, 90), (25, 75)):
            l, h = np.percentile(C[k], [lo, hi], axis=1, method="nearest")
            d[f"cover{hi - lo}"] = float(((y[k] >= l) & (y[k] <= h)).mean())
            d[f"width{hi - lo}"] = float((h - l).mean())
        d["rules"] = {
            m: {"mae_median": float(np.abs(np.median(q[k], 1) - y[k]).mean()), "crps": float(crps(q[k], y[k]).mean())}
            for m, q in (("Poisson, client's 90-day rate", poisson), ("Client's last 6 months", six))
        }
        return d

    poisson, six, lam = rules(r, K)
    prob = np.load(OUT / "final.npz")["none"]

    cl = r.client_idx.to_numpy()[keep]
    u, inv = np.unique(cl, return_inverse=True)
    g = np.random.default_rng(7)
    d = (np.abs(med - y) - np.abs(rep - y))[keep]
    W = np.array(
        [np.average(d, weights=g.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv]) for _ in range(1000)]
    )
    e = np.abs(med - y)
    o = {
        "extreme_threshold": q,
        "all": m(np.ones(N, bool)),
        "excluding_extreme": m(keep),
        "median_minus_last_month_excluding_extreme": [
            float(d.mean()),
            *map(float, np.percentile(W, [2.5, 97.5])),
        ],
        "largest_row": {
            "actual": float(y[e.argmax()]),
            "median": float(med[e.argmax()]),
            "share_of_error": float(e.max() / e.sum()),
        },
        "inactive_month": inactivity(r.client_idx.to_numpy(), y, C, prob, poisson, six, lam),
        "examples": examples(r, y, C, med, rep, np.mean(list(ens.values()), 0), segment("test")[i], keep),
    }
    dump(paths.REPORTS / "e04_secondary.json", o)
    print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
