"""Engineered transaction features per (client, cut), from the raw tables. Cuts are Moscow month starts, so every window is a whole number of Moscow months.

A dense (client, 24 months, column) array of monthly aggregates is built once; features read only months before the cut's month.
Type lists come from folds 1-4 before September 2022. A row with an empty history gets zeros and missing values, including its profile.
"""

import time
import duckdb
import numpy as np
import pandas as pd
from eventgpt.data.mbd import RAW
from . import paths
from .rows import load_rows
from .util import dump

DIR = paths.DER / "features"
MSK = "interval 3 hour"
PROFILE = ["src_type21", "src_type22", "src_type31", "src_type32"]


def monthly(con):
    T = f"read_parquet('{RAW}/detail/trx/*/*.parquet', hive_partitioning=true)"
    fit = "where fold in (1,2,3,4) and event_time < '2022-08-31 21:00:00'"
    types = [
        r[0]
        for r in con.execute(
            f"select event_type from {T} {fit} group by 1 order by count(*) desc limit 25"
        ).fetchall()
    ]
    kinds = con.execute(
        f"select event_type, event_subtype from {T} {fit} group by 1,2 order by count(*) desc limit 45"
    ).fetchall()
    dst = [
        r[0]
        for r in con.execute(
            f"select dst_type11 from {T} {fit} and dst_type11 is not null group by 1 order by count(*) desc limit 10"
        ).fetchall()
    ]
    add = {
        "n": "count(*)",
        "la": "sum(ln(1+amount))",
        "amt": "sum(amount)",
        "days": "count(distinct d)",
        "n_otherccy": "sum((currency<>11)::int)",
        "n_last7": "sum((d >= last_day(d) - interval 6 day)::int)",
        "n_last14": "sum((d >= last_day(d) - interval 13 day)::int)",
        "nu_type": "count(distinct event_type)",
        "nu_kind": "count(distinct (event_type,event_subtype))",
        "n_weekend": "sum((dayofweek(d) in (0,6))::int)",
    }
    add |= (
        {f"t{t}": f"sum((event_type={t})::int)" for t in types}
        | {f"k{x}_{y}": f"sum((event_type={x} and event_subtype={y})::int)" for x, y in kinds}
        | {f"la_t{t}": f"sum(case when event_type={t} then ln(1+amount) else 0 end)" for t in types[:12]}
        | {f"d{x}": f"sum((dst_type11={x})::int)" for x in dst}
    )
    mx = {"amax": "max(amount)"}
    q = ", ".join(f'{e} as "{c}"' for c, e in (add | mx).items())
    df = con.execute(
        f"""with e as (select *, (event_time+{MSK})::date d from {T}) select client_id, (year(d)-2021)*12+month(d)-1 mi, {q}, epoch(min(event_time)) t0, epoch(max(event_time)) t1 from e group by 1,2"""
    ).df()
    prof = (
        con.execute(f"select client_id, {', '.join(f'max({c}) {c}' for c in PROFILE)} from {T} group by 1")
        .df()
        .set_index("client_id")
    )
    return df, list(add), prof


def build_all():
    DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    t0 = time.time()
    df, add, prof = monthly(con)
    ids = pd.Index(sorted(df.client_id.unique()))
    C = len(ids)
    r = ids.get_indexer(df.client_id)
    m = df.mi.to_numpy()
    print(C, "clients", len(add), "columns", f"{time.time()-t0:.0f}s", flush=True)
    X = np.zeros((C, 25, len(add)), np.float32)
    X[r, m + 1] = df[add].to_numpy(np.float32)
    cum = np.cumsum(X, axis=1, dtype=np.float64)  # cum[:, k] = months < k
    mxa = np.zeros((C, 24), np.float32)
    mxa[r, m] = df.amax
    t0_ = np.full((C, 24), np.inf)
    t0_[r, m] = df.t0
    t1_ = np.full((C, 24), -np.inf)
    t1_[r, m] = df.t1
    first = np.minimum.accumulate(t0_, 1)
    last = np.maximum.accumulate(t1_, 1)
    ncol = X[:, 1:, 0]
    hol = {
        2: 19,
        3: 22,
        4: 21,
        5: 18,
        6: 21,
        7: 21,
        8: 23,
        9: 22,
        10: 21,
        11: 21,
        12: 22,
    }  # working days per 2022 month, a calendar fact known in advance
    for s in paths.SPLITS:
        t = load_rows(s)
        i = ids.get_indexer(t.client_id)
        k = 12 + t.mon.str[5:7].astype(int).to_numpy() - 1
        ok = (t.n_trx_hist > 0).to_numpy()
        i = np.where(ok, i, 0)
        f = {}
        for w, nm in ((1, "m1"), (3, "m3"), (6, "m6"), (24, "all")):
            z = (cum[i, k] - cum[i, np.maximum(k - w, 0)]) * ok[:, None]
            use = add if w in (1, 3, 24) else ["n", "la", "days", "nu_type"]
            for c in use:
                f[f"{c}_{nm}"] = z[:, add.index(c)].astype(np.float32)
            f[f"la_mean_{nm}"] = np.where(z[:, 0] > 0, z[:, 1] / np.maximum(z[:, 0], 1), np.nan)
            a = np.stack(
                [np.where(k - j >= 0, mxa[i, np.maximum(k - j, 0)], 0) for j in range(1, min(w, 12) + 1)]
            ).max(0)
            f[f"amax_{nm}"] = np.log1p(a) * ok
        L = (
            np.stack([np.where(k - j >= 0, ncol[i, np.maximum(k - j, 0)], np.nan) for j in range(1, 13)], 1)
            * np.where(ok, 1, 0)[:, None]
        )
        for j in (1, 2, 3, 4, 5, 6, 12):
            f[f"n_lag{j}"] = L[:, j - 1]
        for w in (3, 6, 12):
            f[f"n_med{w}"] = np.nanmedian(L[:, :w], 1)
            f[f"n_std{w}"] = np.nanstd(L[:, :w], 1)
            f[f"n_min{w}"] = np.nanmin(L[:, :w], 1)
            f[f"n_max{w}"] = np.nanmax(L[:, :w], 1)
            f[f"n_zero{w}"] = (L[:, :w] == 0).sum(1)
        ew = np.nan_to_num(L[:, :6]) @ (0.5 ** np.arange(6) / (0.5 ** np.arange(6)).sum())
        f["n_ewma"] = ew
        f["n_trend"] = np.log1p(np.nan_to_num(L[:, 0])) - np.log1p(np.nan_to_num(L[:, :3]).mean(1))
        cut = t.cut.to_numpy()
        f["days_since_last"] = np.where(ok, (cut - last[i, k - 1]) / 86400, np.nan)
        f["days_since_first"] = np.where(ok, (cut - first[i, k - 1]) / 86400, np.nan)
        mo = t.mon.str[5:7].astype(int).map(hol).to_numpy()
        prev = {**hol, 1: 16}
        pm = (t.mon.str[5:7].astype(int) - 1).map(prev).to_numpy()
        f["workdays"] = mo
        f["workdays_ratio"] = mo / pm
        P = prof.reindex(t.client_id).to_numpy(np.float64, copy=True)
        P[~ok] = np.nan
        for c, v in zip(PROFILE, P.T):
            f[c] = v
        out = pd.DataFrame(f).astype(np.float32)
        assert len(out) == len(t)
        assert (last[i, k - 1][ok] < cut[ok]).all(), "event at or after the cut"
        assert np.array_equal(
            out["n_all"].to_numpy().astype(np.int64)[t.n_trx_hist < 1e5],
            t.n_trx_hist.to_numpy()[t.n_trx_hist < 1e5],
        ), "feature counts disagree with the token stream"
        out.to_parquet(DIR / f"eng_{s}.parquet")
        print(s, out.shape, f"{time.time()-t0:.0f}s", flush=True)
    dump(DIR / "eng_columns.json", {"columns": list(out.columns), "categorical": PROFILE})


if __name__ == "__main__":
    build_all()
