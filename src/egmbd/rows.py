"""Downstream rows: one per (client, target month) with cut, history length and labels. January 2023 is never built.

Task A: number of transactions in the target month (Moscow time), counted from the event stream.
Task B: any of the four product flags in the target month.
Every client of the targets table is kept. Upstream drops clients that never transact and, in the transactions-only
stream, a client's profile event can precede their first transaction; both reveal future activity. Here a row without a
transaction before its cut has an empty history (n_hist = 0) for every method.
"""

import functools
import json
import numpy as np
import pandas as pd
import duckdb
from eventgpt.data.mbd import RAW
from eventgpt.data.vocab import Vocab
from eventgpt.evaluation.probe import Fold, month_cut
from . import paths
from .guard import require_unlocked
from .util import dump

DAY = 86400
BIG = 1 << 33  # larger than any epoch second used here


@functools.lru_cache(maxsize=8)
def get_fold(k, out=None):
    from eventgpt.data.mbd import OUT

    f = Fold(k, Vocab.load(OUT / "vocab"))
    f.tokens = np.asarray(f.tokens)  # in memory
    n = np.diff(f.client_events)
    f.ev_client = np.repeat(np.arange(len(n)), n)
    f.key = f.ev_client.astype(np.int64) * BIG + f.event_time
    f.trx_cum = np.r_[0, np.cumsum(f.is_trx)]
    return f


def events_before(fold, ci, t):
    """Global index one past the last event of client ci strictly before time t (UTC seconds)."""
    return np.searchsorted(fold.key, np.asarray(ci, np.int64) * BIG + np.asarray(t, np.int64), side="left")


def build(folds, months):
    parts = []
    for k in folds:
        fold = get_fold(k)
        t = duckdb.sql(
            f"select client_id, mon, target_1, target_2, target_3, target_4 from read_parquet('{RAW}/targets/fold={k}/*.parquet')"
        ).df()
        t["mon"] = t["mon"].str[:7]
        t = t[t["mon"].isin(months)]
        t = t.sort_values(["client_id", "mon"]).reset_index(drop=True)
        t["fold"] = k
        t["cut"], t["cut_end"] = month_cut(t["mon"])
        ci = t["client_id"].map(fold.index)
        t["has_stream"] = ci.notna()
        ci = ci.fillna(0).astype(np.int64).to_numpy()
        ok = t["has_stream"].to_numpy()
        a = fold.client_events[ci]
        e0, e1 = events_before(fold, ci, t["cut"]), events_before(fold, ci, t["cut_end"])
        t["client_idx"], t["n_trx_hist"] = ci, (fold.trx_cum[e0] - fold.trx_cum[a]) * ok
        t["n_hist"] = np.where(t["n_trx_hist"] > 0, e0 - a, 0)  # counts the profile event, as upstream
        t["count"] = (fold.trx_cum[e1] - fold.trx_cum[e0]) * ok
        t["any4"] = (t[paths.PRODUCTS].sum(axis=1) > 0).astype(np.int8)
        t.attrs = {}
        parts.append(t)
        print(
            f"fold {k}: {t['client_id'].nunique()} clients, {t.loc[t.has_stream,'client_id'].nunique()} with a stream, {len(t)} rows",
            flush=True,
        )
    return pd.concat(parts, ignore_index=True)


LABELS = ["count", "any4", *paths.PRODUCTS]


def main():
    paths.ROWS.mkdir(parents=True, exist_ok=True)
    audit = {}
    for s, (folds, months) in paths.SPLITS.items():
        t = build(folds, months)
        t.drop(columns=LABELS).to_parquet(paths.ROWS / f"{s}_rows.parquet")
        t[["client_id", "mon", *LABELS]].to_parquet(
            paths.ROWS / (f"{s}_labels.LOCKED.parquet" if s in paths.LOCKED_SPLITS else f"{s}_labels.parquet")
        )
        a = {
            "rows": len(t),
            "clients": int(t.client_id.nunique()),
            "rows_empty_history": int((t.n_hist == 0).sum()),
            "clients_without_any_trx": int(t.loc[~t.has_stream, "client_id"].nunique()),
        }
        if s not in paths.LOCKED_SPLITS:
            a |= {
                "any4_pos": int(t.any4.sum()),
                **{p: int(t[p].sum()) for p in paths.PRODUCTS},
                "count_mean": float(t["count"].mean()),
                "count_zero_share": float((t["count"] == 0).mean()),
            }
        audit[s] = a
    dump(paths.REPORTS / "split_audit.json", audit)
    print(json.dumps(audit, indent=1))


def load_rows(split):
    return pd.read_parquet(paths.ROWS / f"{split}_rows.parquet")


def load_labels(split):
    if split in paths.LOCKED_SPLITS:
        require_unlocked(f"labels of split '{split}'")
        return pd.read_parquet(paths.ROWS / f"{split}_labels.LOCKED.parquet")
    return pd.read_parquet(paths.ROWS / f"{split}_labels.parquet")


if __name__ == "__main__":
    main()
