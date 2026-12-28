"""Token-count table (upstream baselines.token_counts), inputs of the second boosting model, on this study's rows and splits."""

import os
import time
import numpy as np
import pandas as pd
from multiprocessing import get_context
from eventgpt.baselines.token_counts import WINDOWS, fold_features
from eventgpt.data.vocab import SPECIALS
from . import paths
from .rows import get_fold, load_rows

DIR = paths.DER / "features"
TOP = 200


def _work(a):
    k, g, col = a
    f = get_fold(k)
    return fold_features(f, g, col, TOP, 0)


def main():
    f1 = get_fold(1)
    lim = (
        f1.event_time < 1661979600
    )  # 2022-08-31 21:00 UTC: tokens chosen from fold 1 before the validation month
    ev_len = np.diff(np.r_[f1.event_start, len(f1.tokens)])
    keep = np.repeat(lim, ev_len)
    head = int(f1.event_start[0])
    freq = np.bincount(f1.tokens[head:][keep], minlength=f1.vocab.size)
    freq[: len(SPECIALS)] = 0
    kept = np.argsort(freq)[::-1][:TOP]
    col = np.full(f1.vocab.size, -1)
    col[kept] = np.arange(TOP)
    inv = {i: t for t, i in f1.vocab.structured.items()}
    names = [f"{w}:{t}" for w in WINDOWS for t in [*(inv[int(i)] for i in kept), "n_events"]] + [
        "days_since_last",
        "days_since_first",
    ]
    for s in paths.SPLITS:
        t0 = time.time()
        r = load_rows(s)
        out = np.full((len(r), len(names)), np.nan, np.float32)
        h = r[r.n_hist > 0]
        jobs, where = [], []
        for k in sorted(h.fold.unique()):
            g = h[h.fold == k]
            get_fold(int(k))
            for p in np.array_split(np.arange(len(g)), 24):
                jobs.append((int(k), g.iloc[p][["client_id", "n_hist", "cut"]], col))
                where.append(g.index.to_numpy()[p])
        with get_context("fork").Pool(min(12, os.cpu_count())) as P:
            for w, z in zip(where, P.imap(_work, jobs)):
                out[w] = z
        pd.DataFrame(out, columns=names).to_parquet(DIR / f"tok_{s}.parquet")
        print(s, out.shape, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
