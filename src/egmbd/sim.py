"""E04: simulated months from aligned-s42 on fold 0. Saves every sampled event, scores counts, mixes, inactivity, intervals, validity and cap effects.

Cap sensitivity needs no rerun: a path capped at c is the first c sampled events of the same path sampled with a higher cap.
"""

import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
import eventgpt.evaluation.rollout as ro
from eventgpt.evaluation.probe import FIRST_KINDS, history_tokens
from eventgpt.evaluation.sequences import mean_compare, poisson_months, repeat_month
from eventgpt.evaluation.zero_shot import first_times, kind_labels
from eventgpt.hub import load_folder
from . import paths
from .guard import require_unlocked
from .metrics import auc, ap
from .rows import get_fold, events_before
from .util import device, dump
from .zs import PERIOD, base_rows

OUT = paths.DER / "simulation"
DAY = 86400.0


class Grammar:
    """Token-class order of a valid event: transaction [EVT] name dt sub amt [cur] s11 s12 d11 d12; location [EVT] name=geo dt g4 g5."""

    def __init__(s, vocab):
        inv = {i: t for t, i in vocab.structured.items()}
        c = [inv[i].split("=")[0] if "=" in inv[i] else inv[i] for i in range(vocab.size)]
        s.c = np.array(c)
        s.trx = np.array([inv[i].startswith("name=trx_") for i in range(vocab.size)])
        s.geo = vocab.id("name=geo")

    def ok(s, toks):
        t = toks[toks != 0]
        c = list(s.c[t[2:]])
        return (
            c
            in (
                ["dt", "sub", "amt_bin", "s11", "s12", "d11", "d12"],
                ["dt", "sub", "amt_bin", "cur", "s11", "s12", "d11", "d12"],
            )
            if s.trx[t[1]]
            else (t[1] == s.geo and c == ["dt", "g4", "g5"])
        )


def simulate(model, vocab, rows, dev, k, cap, seed, batch=24):
    f = get_fold(int(rows.fold.iloc[0]))
    n, ci, cut, end = (rows[c].to_numpy() for c in ("n_hist", "client_idx", "cut", "cut_end"))
    last = f.event_time[f.client_events[ci] + n - 1]
    rec = f.client_events[ci] + n - events_before(f, ci, cut - 30 * 86400)
    order = np.lexsort((n, rec))
    tb = ro.tables(vocab, dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    G = Grammar(vocab)
    ev = []
    R = {x: np.zeros((len(rows), 5)) for x in ("comp", "hit", "step")}
    none = np.zeros(len(rows))
    capped = np.zeros((len(rows), k), bool)
    valid = [0, 0]
    bad = {}
    t0 = time.time()
    orig = ro.history_step
    from .zs import score

    R["step"] = score(model, vocab, rows, FIRST_KINDS, dev)
    for i in range(0, len(order), batch):
        s = order[i : i + batch]
        tr, tk = [], []

        def spy(m, st, toks, filled):
            tk.append((toks * filled).cpu().numpy())
            return orig(m, st, toks, filled)

        ro.history_step = spy
        T = lambda v: torch.tensor(v, dtype=torch.float32, device=dev).repeat_interleave(k)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x, real = ro.pad([history_tokens(f, int(ci[j]), int(n[j]), 2048, aligned=True) for j in s], dev)
            st, _ = ro.prefill(model, x, real, cap)
            r = ro.sample_month(
                model, st.repeat(k), tb, T(cut[s] - last[s]), T(end[s] - cut[s]), cap, gen, tr
            )
        ro.history_step = orig
        for q in ("comp", "hit"):
            R[q][s] = r[q].float().view(-1, k, 5).mean(1).cpu().numpy()
        none[s] = 1 - r["trx_comp"].float().view(-1, k).mean(1).cpu().numpy()
        capped[s] = r["capped"].view(-1, k).cpu().numpy()
        for step, z in enumerate(tr):
            p = np.flatnonzero(z["inside"])
            if len(p):
                ev.append(
                    pd.DataFrame(
                        {
                            "row": s[p // k],
                            "path": p % k,
                            "step": step,
                            "t": z["t"][p],
                            "name": z["name"][p],
                            "sub": z["sub"][p],
                        }
                    )
                )
                if i % (batch * 5) == 0:
                    for q in p[:64]:
                        g = bool(G.ok(tk[step][q]))
                        valid[0] += g
                        valid[1] += 1
                        if not g:
                            w = tk[step][q]
                            w = w[w != 0]
                            key = " ".join(["trx" if G.trx[w[1]] else str(G.c[w[1]]), *map(str, G.c[w[2:]])])
                            bad[key] = bad.get(key, 0) + 1
        if (i // batch) % 10 == 0:
            print(f"  {i + len(s)}/{len(order)} {(i + len(s)) / (time.time() - t0):.2f} rows/s", flush=True)
    return (
        pd.concat(ev, ignore_index=True),
        R,
        none,
        capped,
        {
            "seconds": time.time() - t0,
            "valid_events": valid[0],
            "checked_events": valid[1],
            "invalid_patterns": dict(sorted(bad.items(), key=lambda v: -v[1])[:20]),
        },
    )


def crps(paths_, y):
    s = np.sort(paths_, 1)
    k = s.shape[1]
    return np.abs(s - y[:, None]).mean(1) - ((2 * np.arange(1, k + 1) - k - 1) * s).sum(1) / (k * k)


def analyse(rows, ev, R, none, capped, vocab, k, caps=(60, 120, 200, 400)):
    f = get_fold(int(rows.fold.iloc[0]))
    inv = {i: t for t, i in vocab.structured.items()}
    trx_tok = {i: int(t[9:]) for i, t in inv.items() if t.startswith("name=trx_")}
    ev["etype"] = ev["name"].map(trx_tok).fillna(-1).astype(int)
    N = len(rows)
    y = rows["count"].to_numpy(float)
    a = f.client_events[rows.client_idx].astype(int)
    n, cut, end = rows.n_hist.to_numpy(), rows.cut.to_numpy(), rows.cut_end.to_numpy()
    o = {}
    cnt = lambda d: np.bincount(d["row"] * k + d["path"], minlength=N * k).reshape(N, k).astype(float)
    t = ev[ev.etype >= 0]
    C = cnt(t)
    L = cnt(ev[ev.etype < 0])
    lag = (
        lambda j0, j1: f.trx_cum[events_before(f, rows.client_idx, cut - j0 * 30 * 86400)]
        - f.trx_cum[events_before(f, rows.client_idx, cut - j1 * 30 * 86400)]
    )
    days = (end - cut) / DAY
    rate = lag(0, 3) / 90
    rng = np.random.default_rng(0)
    hist = np.stack([lag(j, j + 1) for j in range(6)], 1).astype(float) * days[:, None] / 30
    P = {
        "EventGPT": C,
        "Poisson, client's 90-day rate": rng.poisson((rate * days)[:, None], (N, k)).astype(float),
        "Client's last 6 months": hist,
        "Last 30 days repeated": hist[:, :1],
    }
    y_loc = np.array([(~f.is_trx[x + p : x + q]).sum() for x, p, q in zip(a, n, rows.n_month)])
    o["location_count"] = {
        "mean_pred": float(L.mean()),
        "mean_real": float(y_loc.mean()),
        "mae_mean": float(np.abs(L.mean(1) - y_loc).mean()),
    }
    for m, Q in P.items():
        md, mn = np.median(Q, 1), Q.mean(1)
        r = {
            "mae_median": np.abs(md - y).mean(),
            "mae_mean": np.abs(mn - y).mean(),
            "rmse_mean": np.sqrt(((mn - y) ** 2).mean()),
            "bias_mean": (mn - y).mean(),
            "crps": crps(Q, y).mean(),
            "spearman": pd.Series(mn).corr(pd.Series(y), method="spearman"),
        }
        if Q.shape[1] > 1:
            for lo, hi in ((10, 90), (25, 75)):
                l, h = np.percentile(Q, [lo, hi], axis=1, method="nearest")
                r[f"cover{hi - lo}"] = ((y >= l) & (y <= h)).mean()
                r[f"width{hi - lo}"] = (h - l).mean()
        p0 = (Q == 0).mean(1)
        r["inactive_brier"] = ((p0 - (y == 0)) ** 2).mean()
        o[m] = {u: float(v) for u, v in r.items()}
    z = (y == 0).astype(float)
    # First version, kept to match the published files. `none` is an unbounded approximation: values below 0 fall outside these bins.
    # Use sim_secondary for the corrected comparison with simple rules.
    o["inactivity"] = {
        "rate": z.mean(),
        "mean_pred_compensator": none.mean(),
        "brier_compensator": ((none - z) ** 2).mean(),
        "brier_constant": z.mean() * (1 - z.mean()),
        "auc_compensator": auc(z, none),
        "reliability": [
            [float(none[b].mean()), float(z[b].mean()), int(b.sum())]
            for b in [(none >= u) & (none < u + 0.1 + 1e-9 * (u > 0.85)) for u in np.arange(0, 1, 0.1)]
            if b.sum() > 0
        ],
    }
    o["caps"] = {
        c: {
            "cap_hit_paths": float((cnt(ev) >= c).mean()),
            "mean_count": float(cnt(t[t.step < c]).mean()),
            "mae_median": float(np.abs(np.median(cnt(t[t.step < c]), 1) - y).mean()),
        }
        for c in caps
    }
    o["capped_paths_at_run_cap"] = float(capped.mean())
    se = C.std(1, ddof=1) / np.sqrt(k)
    o["mc_error"] = {"median_se_of_mean": float(np.median(se)), "p95": float(np.percentile(se, 95))}
    pos, seen = kind_labels(
        rows, rows.client_idx.to_numpy(), first_times(f, np.unique(rows.client_idx)), FIRST_KINDS
    )
    o["kinds"] = {}
    for j, (x, w) in enumerate(FIRST_KINDS):
        el = ~seen[:, j]
        yk = pos[el, j].astype(int)
        o["kinds"][f"{x}/{w}"] = {
            "positives": int(yk.sum()),
            "eligible": int(el.sum()),
            "base_rate": float(yk.mean()),
            **{
                f"{q}_{s}": (float(g(yk, R[q][el, j])) if yk.sum() > 4 else None)
                for q in R
                for s, g in (("auc", auc), ("ap", ap))
            },
            **{f"{q}_mean": float(R[q][el, j].mean()) for q in R},
        }
    # mix and timing against two baselines that write the month without the model
    sel = np.random.default_rng(1).choice(N, min(N, 600), replace=False)
    g = {u: d for u, d in t[t["row"].isin(sel)].groupby(["row", "path"])}
    M = {"model": [], "repeat": [], "poisson": []}
    for j in sel:
        e = np.arange(a[j], a[j] + rows.n_month.iloc[j])
        e = e[f.is_trx[e]]
        tt = (f.event_time[e] - cut[j]) / DAY
        kk = f.etype[e].astype(np.int64) * 1000 + f.esub[e]
        h = tt < 0
        real = (tt[~h], kk[~h])
        em = (np.zeros(0), np.zeros(0, np.int64))
        if len(real[0]) > 300:
            continue
        q = [
            (
                (d.t.to_numpy() / DAY, d.etype.to_numpy() * 1000 + d["sub"].to_numpy())
                if (d := g.get((j, p))) is not None
                else em
            )
            for p in range(k)
        ]
        M["model"].append(mean_compare(q, real))
        M["repeat"].append(mean_compare([repeat_month(tt[h], kk[h], days[j])], real))
        M["poisson"].append(mean_compare(poisson_months(tt[h], kk[h], days[j], k, rng), real))
    o["sequence"] = {m: {c: float(np.nanmean([r[c] for r in v])) for c in v[0]} for m, v in M.items()}
    return json.loads(json.dumps(o, default=float)), C


def case_control(model, vocab, el, dev, a):
    """First uses are too rare in a random sample. Cases: real first uses of each kind. Controls: eligible non-users of the finished random run.
    ROC-AUC is unaffected by this sampling; average precision and calibration are not reported from it."""
    f = get_fold(0)
    ft = lambda r: kind_labels(
        r, r.client_idx.to_numpy(), first_times(f, np.unique(r.client_idx)), FIRST_KINDS
    )
    pos, seen = ft(el)
    assert not (pos & seen).any()
    rng = np.random.default_rng(a.seed)
    pick = {
        j: np.sort(rng.choice(w, min(a.cases, len(w)), replace=False))
        for j in range(len(FIRST_KINDS))
        if len(w := np.flatnonzero(pos[:, j]))
    }
    ix = np.unique(np.concatenate(list(pick.values())))
    rows = el.iloc[ix].reset_index(drop=True)
    _, R, _, capped, info = simulate(model, vocab, rows, dev, a.k, a.cap, a.seed + 1)
    c = pd.read_parquet(OUT / f"{a.period}_rows.parquet")
    z = np.load(OUT / f"{a.period}.npz")
    cp, cs = ft(c)
    act = lambda r: (
        f.trx_cum[events_before(f, r.client_idx, r.cut.to_numpy())]
        - f.trx_cum[events_before(f, r.client_idx, r.cut.to_numpy() - 90 * 86400)]
    ).astype(float)
    o = {}
    S = {
        "simulated, compensator": (R["comp"], z["comp"]),
        "simulated, share of paths": (R["hit"], z["hit"]),
        "one step": (R["step"], z["step"]),
    }
    ac, ax = act(c), act(rows)
    S["one step x activity"] = (R["step"] * (ax[:, None] + 1), z["step"] * (ac[:, None] + 1))
    S["activity only"] = (np.repeat(ax[:, None], 5, 1), np.repeat(ac[:, None], 5, 1))
    for j, (x, w) in enumerate(FIRST_KINDS):
        if j not in pick:
            continue
        p, q = np.searchsorted(ix, pick[j]), np.flatnonzero(~cs[:, j] & ~cp[:, j])
        y = np.r_[np.ones(len(p)), np.zeros(len(q))]
        V = {m: np.r_[u[p, j], v[q, j]] for m, (u, v) in S.items()}
        g = np.random.default_rng(3)
        cl = np.r_[rows.client_idx.to_numpy()[p], c.client_idx.to_numpy()[q]]
        u, inv = np.unique(cl, return_inverse=True)
        B = []
        from .metrics import Rank

        rk = {m: Rank(y, v) for m, v in V.items()}
        for _ in range(1000):
            W = g.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv].astype(float)
            B.append([h(W, tops=())["auc"] for h in rk.values()])
        B = np.array(B)
        o[f"{x}/{w}"] = {
            "cases": len(p),
            "controls": len(q),
            "auc": {
                m: [auc(y, V[m]), *map(float, np.percentile(B[:, i], [2.5, 97.5]))] for i, m in enumerate(V)
            },
            "simulated_minus": {
                m: [
                    auc(y, V["simulated, compensator"]) - auc(y, V[m]),
                    *map(float, np.percentile(B[:, 0] - B[:, i], [2.5, 97.5])),
                ]
                for i, m in enumerate(V)
                if i
            },
        }
    np.savez(OUT / f"{a.period}_cases.npz", ix=ix, **R)
    rows.to_parquet(OUT / f"{a.period}_cases_rows.parquet")
    dump(
        paths.REPORTS / f"e04_{a.period}_cases.json",
        {"args": vars(a), "info": info, "capped_paths": float(capped.mean()), "kinds": o},
    )
    print(json.dumps(o, indent=1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--period", choices=list(PERIOD), required=True)
    a.add_argument("--n", type=int, default=2000)
    a.add_argument("--k", type=int, default=16)
    a.add_argument("--cap", type=int, default=400)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--tag", default="")
    a.add_argument(
        "--cases",
        type=int,
        default=0,
        help="simulate up to this many real first uses per published kind and score them against the finished random run",
    )
    a = a.parse_args()
    if a.period == "final":
        require_unlocked("E04 on Oct-Dec 2022")
    OUT.mkdir(parents=True, exist_ok=True)
    dev = device()
    model, vocab = load_folder(paths.HUB / "aligned-s42")
    model.to(dev).eval()
    t = base_rows(0, PERIOD[a.period])
    el = t[t.n_trx_hist > 0]
    if a.cases:
        return case_control(model, vocab, el.reset_index(drop=True), dev, a)
    rows = el.sample(a.n, random_state=a.seed).reset_index(drop=True)
    n = f"{a.period}{a.tag}"
    ev, R, none, capped, info = simulate(model, vocab, rows, dev, a.k, a.cap, a.seed)
    ev.to_parquet(OUT / f"{n}_events.parquet")
    rows.to_parquet(OUT / f"{n}_rows.parquet")
    np.savez(OUT / f"{n}.npz", none=none, capped=capped, **R)
    o, C = analyse(rows, ev, R, none, capped, vocab, a.k)
    dump(paths.REPORTS / f"e04_{n}.json", {"args": vars(a), "eligible_rows": len(el), "info": info, **o})
    print(json.dumps(o, indent=1)[:6000])


if __name__ == "__main__":
    main()
