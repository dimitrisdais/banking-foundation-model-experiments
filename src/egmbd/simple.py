"""Simple statistics. Task A: client counts and medians, best rule chosen on validation. Task B: monthly prior and activity rankings."""

import json
import numpy as np
import pandas as pd
from . import paths
from .features import DIR
from .metrics import ap, auc, mae
from .rows import load_labels
from .util import dump


def main():
    X = {s: pd.read_parquet(DIR / f"eng_{s}.parquet") for s in paths.SPLITS}
    Y, V = load_labels("train"), load_labels("val")
    z = lambda x: np.nan_to_num(x.to_numpy(float))
    g = float(np.median(Y["count"]))
    A = {
        "global_median": lambda x: np.full(len(x), g),
        "last_month": lambda x: z(x.n_lag1),
        "mean3": lambda x: z(x.n_m3) / 3,
        "median3": lambda x: z(x.n_med3),
        "median6": lambda x: z(x.n_med6),
        "ewma": lambda x: z(x.n_ewma),
        "client_mean": lambda x: z(x.n_all) / np.maximum(z(x.days_since_first) / 30.4, 1),
        "workday_ewma": lambda x: z(x.n_ewma) * z(x.workdays_ratio),
        "same_month_last_year": lambda x: z(x.n_lag12),
    }
    B = {
        "activity_m1": lambda x: z(x.n_m1),
        "distinct_types_m3": lambda x: z(x.nu_kind_m3),
        "recency": lambda x: -np.nan_to_num(x.days_since_last.to_numpy(float), nan=999),
        "prior": lambda x: np.full(len(x), Y.any4.mean()),
    }
    for n, D, y, m in (
        ("A1", A, V["count"].to_numpy(float), lambda y, p: -mae(y, p)),
        ("B1", B, V.any4.to_numpy(), ap),
    ):
        t = {k: m(y, f(X["val"])) for k, f in D.items()}
        b = max(t, key=t.get)
        for k in {b, "last_month" if n == "A1" else "prior"}:
            for s in (["", "_s1"] if False else [""]):
                rd = paths.RUNS / f"simple_{'best' if k == b else k}_{n}"
                rd.mkdir(parents=True, exist_ok=True)
                [np.save(rd / f"pred_{q}.npy", D[k](X[q])) for q in ("val", "test", "diag")]
                dump(
                    rd / "result.json",
                    {
                        "status": "completed",
                        "rule": k,
                        "best": t[k],
                        "auc": auc(y, D[k](X["val"])) if n == "B1" else None,
                        "trials": t,
                    },
                )
        print(n, b, json.dumps(t, indent=1))


if __name__ == "__main__":
    main()
