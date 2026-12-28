"""Gradient boosting on interchangeable input sets, with the same grid, early stopping and validation rule for every set.

Input sets: eng (engineered), tok (token counts + profile), emb (frozen EventGPT state), emb+tok, and fusions eng+pcaemb / eng+pcatok
(64 principal components each, fitted on training rows; the second is the matched non-EventGPT control).
Config selection: seed 0, validation only (AP for B, MAE for A). Seed 1 reuses the selected config with another seed (and another 10% subset).
"""

import argparse
import json
import os
import time
import lightgbm as lgb
import numpy as np
import pandas as pd
from . import paths
from .features import DIR, PROFILE
from .finetune import label_subset
from .metrics import ap, auc, mae
from .rows import load_labels, load_rows
from .util import dump

GRID = [
    dict(num_leaves=l, min_child_samples=m, feature_fraction=f, lambda_l2=r)
    for l, m, f, r in (
        (15, 200, 0.5, 1),
        (31, 100, 0.5, 1),
        (31, 500, 0.3, 10),
        (63, 200, 0.3, 10),
        (7, 200, 0.7, 1),
        (127, 500, 0.2, 30),
    )
]
OBJ_A = (
    "l1off",
    "poisoff",
    "l1log",
    "poisson",
)  # poisoff: Poisson with log(recent activity) as exposure; l1off: L1 on log1p(count) minus log1p(recent activity), so predictions can extrapolate for extreme clients


def offset(X):
    """log1p of the client's recent monthly activity, where the input set contains it; None for embedding-only inputs."""
    if "n_ewma" in X:
        return np.log1p(np.nan_to_num((X.n_ewma * X.workdays_ratio).to_numpy(float)))
    if "d30_n_events" in X:
        return np.log1p(np.maximum(np.nan_to_num(X.d30_n_events.to_numpy(float)), 0))
    return None


def pca_fit(X, k=64):
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
    Z = np.nan_to_num((X - mu) / sd)
    w, V = np.linalg.eigh(Z.T @ Z / len(Z))
    V = V[:, ::-1][:, :k]
    return lambda Q: np.nan_to_num((Q - mu) / sd) @ V


def load_X(name, split, variant, block=2048, readout="last"):
    eng = lambda: pd.read_parquet(DIR / f"eng_{split}.parquet")
    tok = lambda: pd.read_parquet(DIR / f"tok_{split}.parquet")
    emb = lambda: pd.DataFrame(
        np.load(paths.DER / f"embeddings/{variant}_b{block}/{split}.npz")[readout].astype(np.float32)
    ).add_prefix("e")
    if name == "eng":
        return eng()
    if name == "tok":
        return pd.concat([tok(), eng()[PROFILE]], axis=1)
    if name == "emb":
        return emb()
    if name == "emb+tok":
        return pd.concat([emb(), tok(), eng()[PROFILE]], axis=1)
    raise KeyError(name)


def inputs(name, variant):
    if name in ("eng+pcaemb", "eng+pcatok"):
        src = "emb" if name.endswith("emb") else "tok"
        base = {s: load_X("eng", s, variant) for s in paths.SPLITS}
        raw = {s: load_X(src, s, variant) for s in paths.SPLITS}
        raw = {s: x.drop(columns=PROFILE, errors="ignore").to_numpy(np.float32) for s, x in raw.items()}
        if src == "tok":
            raw = {s: np.log1p(np.nan_to_num(x)) for s, x in raw.items()}
        f = pca_fit(raw["train"])
        return {
            s: pd.concat([base[s], pd.DataFrame(f(raw[s]).astype(np.float32)).add_prefix("pc")], axis=1)
            for s in base
        }
    return {s: load_X(name, s, variant) for s in paths.SPLITS}


def prep(X):
    for c in PROFILE:
        if c in X["train"]:
            cats = pd.Index(
                X["train"][c].dropna().value_counts().loc[lambda v: v >= 200].index
            )  # categories fixed on training rows
            for s in X:
                X[s][c] = pd.Categorical(X[s][c].where(X[s][c].isin(cats)), categories=cats)
    for s in X:
        X[s].columns = [
            str(c).replace(":", "_").replace("=", "_").replace("-", "m").replace("[", "").replace("]", "")
            for c in X[s].columns
        ]
    return X


def floor(o):
    return np.log(np.maximum(np.expm1(o), 0.3))  # exposure in log space, floored at 0.3 transactions


def fit(task, obj, cfg, Dtr, Dva, yva, Xva, seed, threads):
    P = dict(
        learning_rate=0.03,
        bagging_fraction=0.8,
        bagging_freq=1,
        verbosity=-1,
        feature_pre_filter=False,
        num_threads=threads,
        seed=seed,
        max_bin=127,
        cat_smooth=50,
        cat_l2=50,
        min_data_per_group=200,
        **cfg,
    )
    if task == "B":
        P |= dict(objective="binary", metric="binary_logloss")
    else:
        P |= dict(
            objective="poisson" if obj.startswith("pois") else "l1",
            metric="poisson" if obj.startswith("pois") else "l1",
        )
    if task == "A":
        P["learning_rate"] = 0.06
    b = lgb.train(P, Dtr, 3000, valid_sets=[Dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    f = lambda X: post(
        task,
        obj,
        b.predict(X, num_iteration=b.best_iteration, num_threads=threads)
        + (offset(X) if obj == "l1off" else 0),
    ) * (np.exp(floor(offset(X))) if obj == "poisoff" else 1)
    p = f(Xva)
    return b, f, (ap(yva, p) if task == "B" else -mae(yva, p)), p


def post(task, obj, p):
    return p if task == "B" else np.maximum(np.expm1(p) if obj in ("l1log", "l1off") else p, 0)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--inputs", required=True)
    a.add_argument("--tasks", default="A1,B1,B0.1")
    a.add_argument("--variant", default="trx-oot-s42")
    a.add_argument("--seeds", default="0,1")
    a.add_argument("--threads", type=int, default=min(16, os.cpu_count()))
    a.add_argument("--tag", default="")
    a = a.parse_args()
    X = prep(inputs(a.inputs, a.variant))
    rows = load_rows("train")
    Y, V = load_labels("train"), load_labels("val")
    for t in a.tasks.split(","):
        task, frac = t[0], float(t[1:])
        yc = "count" if task == "A" else "any4"
        ytr, yva = Y[yc].to_numpy(float), V[yc].to_numpy(float)
        chosen = None
        for seed in map(int, a.seeds.split(",")):
            rid = f"gbm_{a.inputs}{a.tag}_{t}_s{seed}"
            rd = paths.RUNS / rid
            if (rd / "result.json").exists():
                chosen = json.loads((rd / "result.json").read_text())["selected"]
                print(rid, "exists")
                continue
            rd.mkdir(parents=True, exist_ok=True)
            ix = label_subset(rows, frac, seed)
            xt = X["train"].iloc[ix]
            t0 = time.time()
            trials = []
            best = None
            off = offset(xt) if task == "A" else None
            ov = offset(X["val"]) if task == "A" else None
            DS = {}

            def ds(obj):
                if obj not in DS:
                    g = np.log1p if obj in ("l1log", "l1off") else (lambda z: z)
                    o = obj.endswith("off")
                    h = floor if obj == "poisoff" else (lambda z: z)
                    D = lgb.Dataset(
                        xt,
                        g(ytr[ix]),
                        init_score=h(off) if o else None,
                        params={
                            "max_bin": 127,
                            "min_data_per_group": 200,
                            "verbosity": -1,
                            "feature_pre_filter": False,
                        },
                        free_raw_data=False,
                    )
                    DS[obj] = D, lgb.Dataset(
                        X["val"], g(yva), init_score=h(ov) if o else None, reference=D, free_raw_data=False
                    )
                return DS[obj]

            def trial(obj, cfg):
                nonlocal best
                c = dict(cfg)
                if frac < 1 and chosen is None:
                    c["min_child_samples"] = max(20, c["min_child_samples"] // 5)
                b, f, sc, pv = fit(task, obj, c, *ds(obj), yva, X["val"], seed, a.threads)
                trials.append({"obj": obj, "cfg": c, "score": sc, "iters": b.best_iteration})
                print(rid, obj, c, f"{sc:.5f} it={b.best_iteration} {time.time() - t0:.0f}s", flush=True)
                if best is None or sc > best[0]:
                    best = (sc, obj, c, b, f, pv)

            if chosen:
                trial(chosen["obj"], chosen["cfg"])
            else:  # objective first (one middle config), then the full grid on the best objective
                for obj in (
                    [o for o in OBJ_A if not o.endswith("off") or off is not None]
                    if task == "A"
                    else ["binary"]
                ):
                    trial(obj, GRID[2])
                o = best[1]
                [trial(o, g) for i, g in enumerate(GRID) if i != 2]
            sc, obj, c, b, f, pv = best
            np.save(rd / "pred_val.npy", pv.astype(np.float32))
            for s in paths.LOCKED_SPLITS:
                np.save(rd / f"pred_{s}.npy", f(X[s]).astype(np.float32))
            b.save_model(rd / "model.txt", num_iteration=b.best_iteration)
            sel = {"obj": obj, "cfg": c}
            chosen = chosen or sel
            imp = sorted(zip(b.feature_name(), b.feature_importance("gain").tolist()), key=lambda z: -z[1])[
                :25
            ]
            dump(
                rd / "result.json",
                {
                    "status": "completed",
                    "selected": sel,
                    "best": sc,
                    "auc": auc(yva, pv) if task == "B" else None,
                    "trials": trials,
                    "seconds": time.time() - t0,
                    "rows": len(ix),
                    "positives": int(ytr[ix].sum()) if task == "B" else None,
                    "n_features": xt.shape[1],
                    "top_features": imp,
                    "args": vars(a),
                },
            )


if __name__ == "__main__":
    main()
