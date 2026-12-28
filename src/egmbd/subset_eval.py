"""E05: native generative forecast of the monthly count against all supervised Task A models on the same client-months.

Point forecasts: median (MAE-optimal) and mean of the K paths. Clients without history are not simulated; they get the simple statistic's value.
Random subset: headline numbers with paired client bootstrap. Activity-stratified subset (test only): MAE by segment, diagnostic.
"""

import argparse
import numpy as np
import pandas as pd
from . import paths
from .evaluate import boot, load_preds
from .features import DIR
from .guard import require_unlocked
from .rows import load_labels, load_rows
from .subsets import NAMES
from .util import dump

SEEDS = ("trx-oot-s42", "trx-oot-s43")
G = "Generative forecast"


def crps(x, y):
    x = np.sort(x, 1)
    k = x.shape[1]
    return np.abs(x - y[:, None]).mean(1) - (x * (2 * np.arange(1, k + 1) - k - 1)).sum(1) / (k * k)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=["val", "test"], default="val")
    a.add_argument("--boot", type=int, default=1000)
    a = a.parse_args()
    if a.split == "test":
        require_unlocked("generative subset on test")
    d = paths.DER / "gen"
    q = pd.read_parquet(d / f"{a.split}_subset.parquet")
    ix = q.row.to_numpy()
    R = load_rows(a.split)
    assert (R.client_id.to_numpy()[ix] == q.client_id.to_numpy()).all() and (
        R.mon.to_numpy()[ix] == q.mon.to_numpy()
    ).all()
    y = load_labels(a.split)["count"].to_numpy(float)[ix]
    P = {m: [p[ix] for p in v] for m, v in load_preds("A1", a.split)[0].items()}
    fb = P["Simple statistic"][0]
    out = {"split": a.split, "rows": len(q)}
    Z = [np.load(d / f"{a.split}_{v}.npz") for v in SEEDS]
    has = np.isfinite(Z[0]["counts"][:, 0])
    fill = lambda v: np.where(has, v, fb)
    P[G + ", median"] = [fill(np.median(z["counts"], 1)) for z in Z]
    P[G + ", mean"] = [fill(z["counts"].mean(1)) for z in Z]
    pairs = [(G + ", median", m) for m in P if not m.startswith(G)]
    rnd = q["random"].to_numpy()
    r = boot(
        "A",
        y[rnd],
        {m: [p[rnd] for p in v] for m, v in P.items()},
        q.client_id.to_numpy()[rnd],
        a.boot,
        pairs,
    )
    out["random"] = r | {"rows": int(rnd.sum())}
    q999 = float(np.quantile(load_labels("train")["count"], 0.999))
    keep = rnd & (
        np.nan_to_num(
            pd.read_parquet(DIR / f"eng_{a.split}.parquet", columns=["n_max12"]).n_max12.to_numpy(float)[ix]
        )
        <= q999
    )  # same training-defined rule as evaluate.py; secondary only
    x = boot(
        "A",
        y[keep],
        {m: [p[keep] for p in v] for m, v in P.items()},
        q.client_id.to_numpy()[keep],
        a.boot,
        pairs,
    )
    err = [np.abs(p[rnd] - y[rnd]) for p in P[G + ", median"]]
    out["excluding_extreme"] = x | {
        "threshold_train_p99.9": q999,
        "rows": int(keep.sum()),
        "excluded_rows": int((rnd & ~keep).sum()),
    }
    out["largest_row_share_of_abs_error"] = float(np.mean([e.max() / e.sum() for e in err]))
    s = rnd & has
    out["simulation"] = {
        "simulated_rows": int(s.sum()),
        "cap_hit_paths": float(np.mean([z["capped"][s].mean() for z in Z])),
        "rows_with_any_capped_path": float(np.mean([z["capped"][s].any(1).mean() for z in Z])),
        "mean_forecast": float(np.mean([z["counts"][s].mean() for z in Z])),
        "mean_actual": float(y[s].mean()),
        "crps": float(np.mean([crps(z["counts"][s].astype(float), y[s]).mean() for z in Z])),
    }
    for c in (50, 80):
        lo, hi = 50 - c / 2, 50 + c / 2
        out["simulation"][f"cover{c}"] = float(
            np.mean(
                [
                    ((y[s] >= (b := np.percentile(z["counts"][s], [lo, hi], 1))[0]) & (y[s] <= b[1])).mean()
                    for z in Z
                ]
            )
        )
    sel = q.strat.to_numpy() if q.strat.any() else rnd
    seg = q.segment.to_numpy()
    out["segments_from"] = "stratified" if q.strat.any() else "random"
    out["segments"] = {
        n: {
            "rows": int((m := sel & (seg == n)).sum()),
            "cap_hit_paths": float(np.mean([z["capped"][m].mean() for z in Z])),
            "mean_actual": float(y[m].mean()),
            "mae": {
                k: float(np.mean([np.abs(np.maximum(p[m], 0) - y[m]).mean() for p in v]))
                for k, v in P.items()
            },
        }
        for n in NAMES
        if (sel & (seg == n)).sum() >= 20
    }
    dump(paths.REPORTS / f"generative_{a.split}.json", out)
    print(
        pd.DataFrame(
            {
                m: {
                    k: "%.3f [%.3f, %.3f]" % (v[k]["value"], v[k]["lo"], v[k]["hi"])
                    for k in ("mae", "rmse", "rmse_log", "bias")
                }
                for m, v in r["models"].items()
            }
        ).T.to_string()
    )
    print(pd.DataFrame({p: v["mae"] for p, v in r["pairs"].items()}).T.round(3).to_string())
    print(
        "\nexcluding extreme clients",
        {k: out["excluding_extreme"][k] for k in ("threshold_train_p99.9", "rows", "excluded_rows")},
        "largest row share",
        out["largest_row_share_of_abs_error"],
    )
    print(
        pd.DataFrame(
            {
                m: {
                    k: "%.3f [%.3f, %.3f]" % (v[k]["value"], v[k]["lo"], v[k]["hi"])
                    for k in ("mae", "rmse", "rmse_log", "bias")
                }
                for m, v in x["models"].items()
            }
        ).T.to_string()
    )
    print(pd.DataFrame({p: v["mae"] for p, v in x["pairs"].items()}).T.round(3).to_string())
    print(out["simulation"])
    print(pd.DataFrame({n: v["mae"] for n, v in out["segments"].items()}).round(2).to_string())


if __name__ == "__main__":
    main()
