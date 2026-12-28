"""Fixed client-month subsets for the generative forecast, chosen without labels. Activity strata come from training rows."""

import json
import numpy as np
import pandas as pd
from . import paths
from .features import DIR
from .rows import load_rows
from .util import dump

EDGES = [-1, 0, 5, 15, 40, 100, 1e12]
NAMES = ["0", "1-5", "6-15", "16-40", "41-100", ">100"]


def segment(split):
    return (
        pd.cut(
            pd.read_parquet(DIR / f"eng_{split}.parquet", columns=["n_lag1"]).n_lag1.fillna(0),
            EDGES,
            labels=NAMES,
        )
        .astype(str)
        .to_numpy()
    )


def main():
    d = paths.DER / "gen"
    d.mkdir(exist_ok=True, parents=True)
    info = {}
    s = segment("train")
    info["train_segment_share"] = {n: float((s == n).mean()) for n in NAMES}
    for sp, nr, ns in (("val", 4000, 0), ("test", 10000, 400)):
        r = load_rows(sp)
        g = np.random.default_rng(2026)
        rnd = np.sort(g.choice(len(r), nr, replace=False))
        seg = segment(sp)
        st = np.concatenate(
            [g.choice(np.flatnonzero(seg == n), min(ns, (seg == n).sum()), replace=False) for n in NAMES]
        ).astype(int)
        ix = np.union1d(rnd, st)
        q = r.iloc[ix].copy()
        q["row"] = ix
        q["random"] = np.isin(ix, rnd)
        q["strat"] = np.isin(ix, st)
        q["segment"] = seg[ix]
        q.to_parquet(d / f"{sp}_subset.parquet")
        info[sp] = {
            "rows": len(q),
            "random": nr,
            "strat": int(q.strat.sum()),
            "empty_history": int((q.n_hist == 0).sum()),
        }
    dump(paths.REPORTS / "gen_subsets.json", info)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
