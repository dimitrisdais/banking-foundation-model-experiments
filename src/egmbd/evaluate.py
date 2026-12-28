"""Scores saved predictions. --split val is open; test and diag need the lock. Two seeds: metrics are computed per seed and averaged,
also inside every bootstrap replicate (clients resampled, the same draw for all methods), so all differences are paired.
Ensembles average ranks (B) or log1p predictions (A); weights come from validation only.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from . import paths
from .features import DIR
from .guard import require_unlocked
from .metrics import Rank, ap, boot_weights, mae, reg_metrics
from .rows import load_labels, load_rows
from .subsets import NAMES, segment
from .util import dump

R = paths.RUNS


def singles(t):
    m = {
        "Simple statistic": [f"simple_best_{t[0]}1"] * 2,
        "Boosting, engineered (F)": [f"gbm_eng_{t}_s{s}" for s in (0, 1)],
        "Boosting, token counts + profile (T)": [f"gbm_tok_{t}_s{s}" for s in (0, 1)],
        "Boosting, embedding only": [f"gbm_emb_{t}_s0", f"gbm_emb_s43_{t}_s1"],
        "Boosting, embedding + T inputs (ET)": [f"gbm_emb+tok_{t}_s0", f"gbm_emb+tok_s43_{t}_s1"],
        "Frozen EventGPT + head (E)": [f"frozen_trx-oot-s4{2 + s}_b2048_{t}_s{s}" for s in (0, 1)],
        "Fine-tuned EventGPT (FT)": [f"ft_pre_{t}_s{s}" for s in (0, 1)],
        "Random init, same architecture (RI)": [f"ft_rand_{t}_s{s}" for s in (0, 1)],
        "Feature fusion F + PCA(embedding)": [f"gbm_eng+pcaemb_{t}_s0", f"gbm_eng+pcaemb_s43_{t}_s1"],
        "Feature fusion F + PCA(token counts), control": [f"gbm_eng+pcatok_{t}_s{s}" for s in (0, 1)],
    }
    if t[0] == "B":
        m["Prior (prevalence)"] = ["simple_prior_B1"] * 2
    else:
        m["Last month"] = ["simple_last_month_A1"] * 2
    return m


S = {
    "F": "Boosting, engineered (F)",
    "T": "Boosting, token counts + profile (T)",
    "ET": "Boosting, embedding + T inputs (ET)",
    "E": "Frozen EventGPT + head (E)",
    "FT": "Fine-tuned EventGPT (FT)",
    "RI": "Random init, same architecture (RI)",
}
BLENDS = {
    "Ensemble F + F, other seed (control)": "F2",
    "Ensemble F + T (control)": "T",
    "Ensemble F + ET": "ET",
    "Ensemble F + E": "E",
    "Ensemble F + RI (control)": "RI",
    "Ensemble F + FT": "FT",
}
PAIRS = [
    ("Ensemble F + ET", "Ensemble F + T (control)"),
    ("Ensemble F + FT", "Ensemble F + RI (control)"),
    ("Ensemble F + ET", S["F"]),
    ("Ensemble F + FT", S["F"]),
    ("Ensemble F + T (control)", S["F"]),
    ("Ensemble F + RI (control)", S["F"]),
    ("Ensemble F + F, other seed (control)", S["F"]),
    ("Feature fusion F + PCA(embedding)", "Feature fusion F + PCA(token counts), control"),
    ("Feature fusion F + PCA(embedding)", S["F"]),
    (S["FT"], S["RI"]),
    (S["FT"], S["E"]),
    (S["FT"], S["F"]),
    (S["E"], S["F"]),
    (S["ET"], S["T"]),
    (S["FT"], S["T"]),
    (S["RI"], S["F"]),
]


def load_preds(t, split):
    """{method: [pred seed 0, pred seed 1]} for one split, blends included with validation-chosen weights."""
    g = lambda sp: {
        m: [np.load(R / r / f"pred_{sp}.npy").astype(float) for r in rr]
        for m, rr in singles(t).items()
        if all((R / r / f"pred_{sp}.npy").exists() and (R / r / "result.json").exists() for r in rr)
    }
    V, P = g("val"), g(split)
    yv = load_labels("val")["count" if t[0] == "A" else "any4"].to_numpy(float)
    W = {}
    tr = (
        (lambda x: np.log1p(np.maximum(x, 0)))
        if t[0] == "A"
        else (lambda x: pd.Series(x).rank(pct=True).to_numpy())
    )
    inv = np.expm1 if t[0] == "A" else (lambda x: x)
    sc = (lambda p: -mae(yv, p)) if t[0] == "A" else (lambda p: ap(yv, p))
    for n, q in BLENDS.items():
        pick = lambda D, s: D[S["F"]][1 - s] if q == "F2" else D[S[q]][s]
        if S["F"] not in V or (q != "F2" and S[q] not in V):
            continue
        P[n], W[n] = [], []
        for s in (0, 1):
            a, b = tr(V[S["F"]][s]), tr(pick(V, s))
            w = max(np.arange(0, 1.01, 0.1), key=lambda w: sc(inv((1 - w) * a + w * b)))
            W[n].append(round(float(w), 1))
            P[n].append(inv((1 - w) * tr(P[S["F"]][s]) + w * tr(pick(P, s))))
    return P, W


CHUNK, J = 25, {}


def _chunk(i):
    return [
        [J["av"](g, w) for g in J["f"].values()]
        for w in boot_weights(J["client"], min(CHUNK, J["B"] - i * CHUNK), [J["seed"], i])
    ]


def boot(kind, y, P, client, B, pairs, seed=7, procs=5):
    """Replicates run in forked workers; every chunk of 25 has its own fixed seed, so results do not depend on the number of workers."""
    f = {
        m: [Rank(y, p) if kind == "B" else (lambda w=None, p=p: reg_metrics(y, p, w)) for p in pp]
        for m, pp in P.items()
    }
    K = list(next(iter(f.values()))[0]())
    av = lambda g, w=None: np.mean([[h(w)[k] for k in K] for h in g], 0)
    pt = {m: av(g) for m, g in f.items()}
    ps = {m: [h() for h in g] for m, g in f.items()}
    J.update(f=f, av=av, client=client, B=B, seed=seed)
    with ProcessPoolExecutor(procs, mp_context=get_context("fork")) as ex:
        Z = np.array(
            [r for c in ex.map(_chunk, range(-(-B // CHUNK))) for r in c]
        )  # replicate x method x metric
    A = {m: Z[:, i] for i, m in enumerate(f)}
    q = lambda v, x: {
        "value": float(x),
        "lo": float(np.percentile(v, 2.5)),
        "hi": float(np.percentile(v, 97.5)),
        "se": float(v.std()),
    }
    return {
        "models": {m: {k: q(A[m][:, i], pt[m][i]) for i, k in enumerate(K)} | {"per_seed": ps[m]} for m in A},
        "pairs": {
            f"{a} | {b}": {k: q(A[a][:, i] - A[b][:, i], pt[a][i] - pt[b][i]) for i, k in enumerate(K)}
            for a, b in pairs
            if a in A and b in A
        },
    }


def calib(y, p, n=10):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    b = pd.qcut(pd.Series(p).rank(method="first"), n, labels=False)
    g = (
        pd.DataFrame({"p": p, "y": y, "b": b})
        .groupby("b")
        .agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    )
    return {
        "mean_pred": float(p.mean()),
        "observed": float(y.mean()),
        "brier": float(((p - y) ** 2).mean()),
        "brier_prior": float(((y.mean() - y) ** 2).mean()),
        "ece": float((g.n * (g.p - g.y).abs()).sum() / g.n.sum()),
        "bins": g[["p", "y"]].to_numpy().tolist(),
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--split", default="val", choices=["val", "test", "diag"])
    a.add_argument("--boot", type=int, default=1000)
    a = a.parse_args()
    sp = a.split
    if sp != "val":
        require_unlocked(f"evaluation on {sp}")
    rows, L = load_rows(sp), load_labels(sp)
    cl = rows.client_id.to_numpy()
    X = pd.read_parquet(DIR / f"eng_{sp}.parquet")
    XT = pd.read_parquet(
        DIR / "eng_train.parquet", columns=["days_since_first", "n_std6", "n_med6", "nu_kind_m3", "n_all"]
    )
    out = {
        "split": sp,
        "rows": len(rows),
        "clients": int(rows.client_id.nunique()),
        "positives": int(L.any4.sum()),
        "boot": a.boot,
    }

    def tert(c, x, xt):
        q = np.nanquantile(xt, [1 / 3, 2 / 3])
        return np.where(
            np.isnan(x),
            "empty",
            np.where(x <= q[0], f"low (<={q[0]:.3g})", np.where(x <= q[1], "middle", f"high (>{q[1]:.3g})")),
        )

    cv = lambda Z: np.where(Z.n_all > 0, (Z.n_std6 / (Z.n_med6 + 1)).to_numpy(float), np.nan)
    SEG = {
        "activity": segment(sp),
        "month": rows.mon.to_numpy(),
        "history_days": tert("h", X.days_since_first.to_numpy(float), XT.days_since_first.to_numpy(float)),
        "irregularity": tert("v", cv(X), cv(XT)),
        "distinct_kinds_3m": tert(
            "k",
            X.nu_kind_m3.where(X.n_all > 0).to_numpy(float),
            XT.nu_kind_m3.where(XT.n_all > 0).to_numpy(float),
        ),
    }
    q999 = float(np.quantile(load_labels("train")["count"], 0.999))
    out["extreme_threshold_train_p99.9"] = q999
    for t in ("A1", "B1", "B0.1"):
        P, W = load_preds(t, sp)
        y = L["count" if t[0] == "A" else "any4"].to_numpy(float)
        r = boot(t[0], y, P, cl, a.boot, PAIRS)
        r["blend_weights_on_partner"] = W
        r["segments"] = {}
        for n, g in SEG.items():
            r["segments"][n] = {}
            for v in (NAMES if n == "activity" else sorted(set(g))):
                m = g == v
                pos = int(y[m].sum()) if t[0] == "B" else None
                if m.sum() < 50 or (pos is not None and pos < 15):
                    r["segments"][n][v] = {"rows": int(m.sum()), "positives": pos}
                    continue
                r["segments"][n][v] = {
                    "rows": int(m.sum()),
                    "positives": pos,
                    "pred": {
                        k: float(
                            np.mean(
                                [
                                    ap(y[m], p[m]) if t[0] == "B" else mae(y[m], np.maximum(p[m], 0))
                                    for p in pp
                                ]
                            )
                        )
                        for k, pp in P.items()
                    },
                } | (
                    {
                        "auc": {
                            k: float(np.mean([Rank(y[m], p[m])()["auc"] for p in pp])) for k, pp in P.items()
                        }
                    }
                    if t[0] == "B"
                    else {}
                )
        if t[0] == "A":
            keep = np.nan_to_num(X.n_max12.to_numpy(float)) <= q999
            b = boot("A", y[keep], {k: [p[keep] for p in pp] for k, pp in P.items()}, cl[keep], a.boot, PAIRS)
            r["excluding_extreme_paired"] = {k: v["mae"] for k, v in b["pairs"].items()}
            r["excluding_extreme_clients"] = {
                "rows": int(keep.sum()),
                "excluded_rows": int((~keep).sum()),
                **{
                    k: float(np.mean([mae(y[keep], np.maximum(p[keep], 0)) for p in pp]))
                    for k, pp in P.items()
                },
            }
            e = {k: [np.abs(np.maximum(p, 0) - y) for p in pp] for k, pp in P.items()}
            r["largest_row_share_of_abs_error"] = {
                k: float(np.mean([v.max() / v.sum() for v in vv])) for k, vv in e.items()
            }
            base = np.expm1(np.log1p(np.nan_to_num(X.n_med3.to_numpy(float))))
            dec = (base >= 5) & (y < 0.5 * base)
            el = base >= 5
            r["activity_decline"] = {
                "definition": "count below half of the client's 3-month median, clients with median >= 5",
                "rate": float(dec[el].mean()),
                "rows": int(el.sum()),
                "auc": {
                    k: float(np.mean([Rank(dec[el], -(p[el] + 1) / (base[el] + 1))()["auc"] for p in pp]))
                    for k, pp in P.items()
                },
            }
        else:
            lg = lambda m: any(z in m for z in ("(FT)", "(RI)", "(E)"))
            r["calibration"] = {
                m: calib(y, np.mean([1 / (1 + np.exp(-p)) if lg(m) else p for p in pp], 0))
                for m, pp in P.items()
                if not m.startswith("Ensemble") and "Simple" not in m
            }
            r["products"] = {
                q: {
                    "positives": int(L[q].sum()),
                    **{
                        m: {
                            "auc": float(np.mean([Rank(L[q], p)()["auc"] for p in pp])),
                            "ap": float(np.mean([ap(L[q], p) for p in pp])),
                        }
                        for m, pp in P.items()
                    },
                }
                for q in paths.PRODUCTS
            }
        out[t] = r
        K = ("mae", "rmse", "rmse_log", "bias") if t[0] == "A" else ("ap", "auc", "p@0.01", "r@0.05")
        print(f"\n== {t} {sp}")
        print(
            pd.DataFrame(
                {
                    m: {k: f"{v[k]['value']:.4f} [{v[k]['lo']:.4f},{v[k]['hi']:.4f}]" for k in K}
                    for m, v in r["models"].items()
                }
            ).T.to_string()
        )
        k = K[0]
        print(pd.DataFrame({p: v[k] for p, v in r["pairs"].items()}).T.round(4).to_string())
        print(W)
    dump(paths.REPORTS / f"downstream_{sp}.json", out)


if __name__ == "__main__":
    main()
