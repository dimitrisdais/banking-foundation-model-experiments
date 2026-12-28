"""E03: zero-shot scores for first-observed transaction kinds, for the whole fold-0 population, with matched controls.

Kinds: the five published ones plus every kind with >= 200 first occurrences in folds 1-4, Feb-Sep 2022 (support rule fixed on training folds).
Eligible = the kind is not in the client's available history. One pass per history; the token decoder scores `[EVT] name=X dt=g` prefixes.
--period dev (Feb-Sep 2022) is open; --period final (Oct-Dec 2022) needs the lock.
"""

import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from eventgpt.baselines.next_event import baseline_scores, kinds as kind_codes, transitions
from eventgpt.evaluation.probe import FIRST_KINDS
from eventgpt.evaluation.rollout import decode
from eventgpt.evaluation.zero_shot import first_times, kind_labels, next_event_scores
from eventgpt.hub import load_folder
from . import paths
from .guard import require_unlocked
from .rows import get_fold, events_before
from .seqs import Seqs
from .util import device, dump, prefetch
from eventgpt.evaluation.probe import month_cut

OUT = paths.DER / "zero_shot"
PERIOD = {"dev": [f"2022-{m:02d}" for m in range(2, 10)], "final": list(paths.TEST_MONTHS)}


def base_rows(k, months):
    f = get_fold(k)
    n = len(f.ids)
    t = pd.DataFrame(
        {
            "client_id": np.repeat(f.ids, len(months)),
            "client_idx": np.repeat(np.arange(n), len(months)),
            "mon": np.tile(months, n),
            "fold": k,
        }
    )
    t["cut"], t["cut_end"] = month_cut(t["mon"])
    e0, e1 = events_before(f, t.client_idx, t.cut), events_before(f, t.client_idx, t.cut_end)
    a = f.client_events[t.client_idx]
    t["n_hist"], t["n_month"] = e0 - a, e1 - a
    t["n_trx_hist"], t["count"] = f.trx_cum[e0] - f.trx_cum[a], f.trx_cum[e1] - f.trx_cum[e0]
    return t


def choose_kinds(minimum=200):
    v = get_fold(1).vocab
    tot = {}
    for k in paths.TRAIN_FOLDS:
        t = base_rows(k, PERIOD["dev"])
        f = get_fold(k)
        ft = first_times(f, np.unique(t.client_idx))
        lo, hi = month_cut(pd.Series(["2022-02", "2022-09"]))
        w = ft[(ft["first"] >= lo[0]) & (ft["first"] < hi[1])]
        for (x, y), c in w.groupby(["etype", "esub"]).size().items():
            tot[(int(x), int(y))] = tot.get((int(x), int(y)), 0) + int(c)
    ks = sorted(
        k
        for k, c in tot.items()
        if c >= minimum and f"name=trx_{k[0]}" in v.structured and f"sub={k[1]}" in v.structured
    )
    return sorted(set(ks) | set(FIRST_KINDS)), tot


@torch.no_grad()
def score(model, vocab, rows, kinds, dev, max_tokens=65536):
    """P(next event is kind k) for every row with history. Equals upstream next_event_scores (checked in --check)."""
    q = Seqs(rows, 2045, bool(model.cfg.aligned), now=False)
    q.block = 2045
    types = sorted({x for x, _ in kinds})
    out = np.zeros((len(rows), len(kinds)), np.float32)
    ok = np.flatnonzero(rows.n_hist.to_numpy() > 0)
    sub = torch.tensor([vocab.id(f"sub={y}") for _, y in kinds], device=dev)
    nid = {x: vocab.id(f"name=trx_{x}") for x in types}
    bat = q.token_batches(ok[np.argsort(q.length[ok], kind="stable")], max_tokens, 512)
    evt = vocab.id("[EVT]")
    gap = torch.from_numpy(q.gap).to(dev)
    for b, (x, L) in zip(bat, prefetch(q.batch, bat)):
        x = x.to(dev)
        h, ev, _ = model.history(x, key_mask=x != 0)
        r = torch.arange(len(b), device=dev)
        h = h[r, ev[r, L.to(dev) - 1]].float()
        n = len(b)
        E = torch.full((n, 1), evt, device=dev)
        pn = decode(model, E, h, 0)
        for t in types:
            p = decode(
                model, torch.cat([E, torch.full((n, 1), nid[t], device=dev), gap[b][:, None]], 1), h, 2
            )
            c = [j for j, (a, _) in enumerate(kinds) if a == t]
            out[b[:, None], np.array(c)[None]] = (pn[:, nid[t], None] + p[:, sub[c]]).exp().cpu().numpy()
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--period", choices=list(PERIOD), required=True)
    a.add_argument("--check", action="store_true")
    a = a.parse_args()
    if a.period == "final":
        require_unlocked("E03 on Oct-Dec 2022")
    OUT.mkdir(parents=True, exist_ok=True)
    dev = device()
    kf = OUT / "kinds.json"
    if not kf.exists():
        ks, tot = choose_kinds()
        dump(
            kf,
            {
                "kinds": ks,
                "support": {f"{x}_{y}": tot.get((x, y), 0) for x, y in ks},
                "rule": ">=200 first occurrences, folds 1-4, Feb-Sep 2022, plus the five published kinds",
            },
        )
    kinds = [tuple(k) for k in json.loads(kf.read_text())["kinds"]]
    rows = base_rows(0, PERIOD[a.period])
    f = get_fold(0)
    print(len(rows), "rows", len(kinds), "kinds", flush=True)
    pos, seen = kind_labels(
        rows, rows.client_idx.to_numpy(), first_times(f, np.unique(rows.client_idx)), kinds
    )
    S = {}
    for v in ("aligned-s42", "aligned-s43"):
        m, vocab = load_folder(paths.HUB / v)
        m.to(dev).eval()
        t0 = time.time()
        if a.check:
            r = rows[rows.n_hist > 20].sample(48, random_state=0).reset_index(drop=True)
            q = Seqs(r, 2045, True, now=False)
            s = [np.r_[q.one(i), 2, vocab.id("name=trx_48"), q.gap[i]] for i in range(48)]
            ref = next_event_scores(m, s, vocab, dev, kinds)
            print(
                "max |fast - upstream|",
                np.abs(score(m, vocab, r, kinds, dev) - ref).max(),
                "max p",
                ref.max(),
            )
        S[v] = score(m, vocab, rows, kinds, dev)
        print(v, f"{time.time() - t0:.0f}s", flush=True)
    T = [get_fold(k) for k in paths.TRAIN_FOLDS]
    codes = np.unique(np.concatenate([kind_codes(x) for x in [f, *T]]))
    tr = transitions(T, codes)
    B = baseline_scores(
        f, tr, codes, rows.client_idx.to_numpy(), rows.n_hist.to_numpy(), rows.cut.to_numpy(), kinds
    )
    np.savez(
        OUT / f"{a.period}.npz",
        pos=pos,
        seen=seen,
        **{k.replace("-", "_"): v for k, v in S.items()},
        **{f"base_{k}": v.astype(np.float32) for k, v in B.items()},
    )
    rows.to_parquet(OUT / f"{a.period}_rows.parquet")
    print("saved", flush=True)


if __name__ == "__main__":
    main()
