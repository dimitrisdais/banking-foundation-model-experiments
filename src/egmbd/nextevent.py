"""E02: teacher-forced prediction of the next event's fields by aligned-s42 on fold 0, against frequency and Markov controls.

Each scored event lies in the evaluated month; the model reads all true earlier events in its window (one-step-ahead, not simulation).
Fields follow the token order: name | gap given name | subtype given name, gap | amount bin given name, gap, subtype.
Controls are fitted on folds 1-4 (the model's own pretraining clients). Transactions and location events are reported separately.
"""

import argparse
import time
import numpy as np
import pandas as pd
import torch
from eventgpt.hub import load_folder
from . import paths
from .guard import require_unlocked
from .rows import get_fold
from .seqs import Seqs
from .util import device, dump, prefetch
from .zs import base_rows, PERIOD

FIELDS = ("name", "dt", "sub", "amt")


class Ev:
    """Field codes of every event of a fold: name, dt, sub, amt as indices within their token class (-1 if absent)."""

    def __init__(s, f, V):
        t, e = f.tokens, f.event_start
        s.name = V["name"][t[e + 1]]
        s.dt = V["dt"][t[e + 2]]
        k = np.minimum(e + 3, len(t) - 1)
        s.sub = np.where(f.is_trx, V["sub"][t[k]], -1)
        s.amt = np.where(f.is_trx, V["amt_bin"][t[np.minimum(e + 4, len(t) - 1)]], -1)
        s.prev = np.r_[-1, s.name[:-1]]
        s.first = np.zeros(len(e), bool)
        s.first[f.client_events[:-1]] = True


def classes(vocab):
    V, ids = {}, {}
    for c in ("name", "dt", "sub", "amt_bin"):
        t = [i for k, i in vocab.structured.items() if k.startswith(c + "=")]
        lut = np.full(vocab.size, -1)
        lut[t] = np.arange(len(t))
        V[c] = lut
        ids[c] = np.array(t)
    return V, ids


def controls(V, ids):
    nN, nD, nS, nA = (len(ids[c]) for c in ("name", "dt", "sub", "amt_bin"))
    M = np.zeros((nN, nN))
    D1, D2 = np.zeros((nN, nD)), np.zeros((nN * nN, nD))
    S = np.zeros((nN, nS))
    A1, A2 = np.zeros((nN, nA)), np.zeros((nN * nS, nA))
    for k in paths.TRAIN_FOLDS:
        f = get_fold(k)
        e = Ev(f, V)
        m = ~e.first
        m[f.client_events[:-1][np.diff(f.client_events) > 1] + 1] = (
            False  # neither the profile event nor the first real event
        )
        M += np.bincount(e.prev[m] * nN + e.name[m], minlength=nN * nN).reshape(nN, nN)
        D1 += np.bincount(e.name[m] * nD + e.dt[m], minlength=nN * nD).reshape(nN, nD)
        D2 += np.bincount((e.prev[m] * nN + e.name[m]) * nD + e.dt[m], minlength=nN * nN * nD).reshape(-1, nD)
        q = m & f.is_trx & (e.sub >= 0) & (e.amt >= 0)
        S += np.bincount(e.name[q] * nS + e.sub[q], minlength=nN * nS).reshape(nN, nS)
        A1 += np.bincount(e.name[q] * nA + e.amt[q], minlength=nN * nA).reshape(nN, nA)
        A2 += np.bincount((e.name[q] * nS + e.sub[q]) * nA + e.amt[q], minlength=nN * nS * nA).reshape(-1, nA)
    n = lambda X, a=0.1: (X + a) / (X + a).sum(-1, keepdims=True)
    g = n(M.sum(0))
    bk = lambda X, prior, c=20: (X + c * prior) / (X.sum(-1, keepdims=True) + c)
    return {
        "g": g,
        "M": bk(M, g[None]),
        "D1": n(D1),
        "D2": bk(D2, np.tile(n(D1), (nN, 1))),
        "S": n(S),
        "A1": n(A1),
        "A2": bk(A2, np.repeat(n(A1), nS, 0)),
    }


def client_freq(f, name, idx, nN, half=50):
    """Smoothed share of each name among the client's previous events; recent-50 window."""
    out = np.zeros((len(idx), nN), np.float32)
    a = f.client_events[f.ev_client[idx]] + 1
    for r, (i, s) in enumerate(zip(idx, a)):
        out[r] = np.bincount(name[max(s, i - half) : i], minlength=nN)
    return out


def run(model, vocab, rows, dev, C, V, ids, lam):
    q = Seqs(rows.assign(n_hist=rows.n_month), 2048, bool(model.cfg.aligned), now=False)
    f = get_fold(int(rows.fold.iloc[0]))
    e = Ev(f, V)
    nh = rows.n_hist.to_numpy()
    nm = rows.n_month.to_numpy()
    ci = rows.client_idx.to_numpy()
    T = {c: torch.from_numpy(ids[c]).to(dev) for c in ids}
    nN, nS = len(ids["name"]), len(ids["sub"])
    rec = []
    for b, (x, L) in zip(
        bt := q.token_batches(np.argsort(q.length, kind="stable"), 32768, 128), prefetch(q.batch, bt)
    ):
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x = x.to(dev)
            h, event, _, pie, tok = model.stages(x, x != 0)
            y = model.decode_tokens(x, h, event, pie, tok).float()
        for r, j in enumerate(b):
            st = torch.nonzero(x[r] == 2).squeeze(1)
            k = min(
                int(nm[j] - nh[j]), len(st) - 2
            )  # scored events in this window; at least the profile and one event of context
            if k <= 0:
                continue
            st = st[-k:]
            gi = f.client_events[ci[j]] + nm[j] - k + np.arange(k)
            Z = (
                lambda off, c: torch.log_softmax(
                    (y[r, st + off] @ model.tok_emb.weight[T[c]].float().T).detach().float(), -1
                )
                .cpu()
                .numpy()
            )
            pn, pd_, ps, pa = Z(0, "name"), Z(1, "dt"), Z(2, "sub"), Z(3, "amt_bin")
            N, D, S, A = e.name[gi], e.dt[gi], e.sub[gi], e.amt[gi]
            ar = np.arange(k)
            trx = f.is_trx[gi]
            prev = e.prev[gi]
            cf = client_freq(f, e.name, gi, nN)
            w = cf.sum(1, keepdims=True)
            cf = (cf + 1 * C["g"]) / (w + 1)
            mk = C["M"][prev]
            mix = lam[0] * cf + lam[1] * mk + lam[2] * C["g"]
            row = {"client": np.full(k, ci[j]), "trx": trx, "rep": N == prev}
            names_trx = TRXMASK
            for m, P in (
                ("model", np.exp(pn)),
                ("global", np.tile(C["g"], (k, 1))),
                ("client_freq", cf),
                ("markov", mk),
                ("mix", mix),
            ):
                row[f"name_nll_{m}"] = -np.log(np.maximum(P[ar, N], 1e-12))
                rk = (P > P[ar, N][:, None]).sum(1)
                row[f"name_top1_{m}"] = rk == 0
                row[f"name_top3_{m}"] = rk < 3
                Q = P * names_trx
                Q = Q / np.maximum(Q.sum(1, keepdims=True), 1e-12)
                row[f"type_nll_{m}"] = np.where(trx, -np.log(np.maximum(Q[ar, N], 1e-12)), np.nan)
                rk = (Q > Q[ar, N][:, None]).sum(1)
                row[f"type_top1_{m}"] = np.where(trx, rk == 0, np.nan)
                row[f"type_top3_{m}"] = np.where(trx, rk < 3, np.nan)
            for m, P in (
                ("model", np.exp(pd_)),
                ("name_only", C["D1"][N]),
                ("markov", C["D2"][prev * nN + N]),
            ):
                row[f"dt_nll_{m}"] = -np.log(np.maximum(P[ar, D], 1e-12))
                row[f"dt_within5_{m}"] = np.abs(P.argmax(1) - D) <= 5
            s0, a0 = np.maximum(S, 0), np.maximum(A, 0)
            for m, P in (("model", np.exp(ps)), ("name_only", C["S"][N])):
                row[f"sub_nll_{m}"] = np.where(trx & (S >= 0), -np.log(np.maximum(P[ar, s0], 1e-12)), np.nan)
                row[f"sub_top1_{m}"] = np.where(trx & (S >= 0), P.argmax(1) == s0, np.nan)
            for m, P in (("model", np.exp(pa)), ("name_only", C["A1"][N]), ("kind", C["A2"][N * nS + s0])):
                v = trx & (A >= 0) & (S >= 0)
                row[f"amt_nll_{m}"] = np.where(v, -np.log(np.maximum(P[ar, a0], 1e-12)), np.nan)
                row[f"amt_top1_{m}"] = np.where(v, P.argmax(1) == a0, np.nan)
            rec.append(pd.DataFrame(row))
    return pd.concat(rec, ignore_index=True)


def summarize(d, B=500):
    cols = [c for c in d if c not in ("client", "trx", "rep")]
    out = {}
    for seg, m in (
        ("all events", np.ones(len(d), bool)),
        ("transactions", d.trx.to_numpy()),
        ("location", ~d.trx.to_numpy()),
    ):
        g = d[m]
        c, inv = np.unique(g.client, return_inverse=True)
        X = g[cols].to_numpy(float)
        ok = ~np.isnan(X)
        s = np.stack([np.bincount(inv, np.nan_to_num(X[:, i]), len(c)) for i in range(X.shape[1])], 1)
        n = np.stack([np.bincount(inv, ok[:, i].astype(float), len(c)) for i in range(X.shape[1])], 1)
        rng = np.random.default_rng(3)
        W = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), size=B)
        bs = (W @ s) / np.maximum(W @ n, 1e-9)
        r = {"events": len(g), "clients": len(c)}
        for i, k in enumerate(cols):
            if n[:, i].sum():
                r[k] = [
                    float(s[:, i].sum() / n[:, i].sum()),
                    *map(float, np.percentile(bs[:, i], [2.5, 97.5])),
                ]
        for i, k in enumerate(cols):
            if k.endswith("_model") and n[:, i].sum():
                for j, o in enumerate(cols):
                    if o != k and o.rsplit("_", 1)[0].startswith(k[:-6]) and o.startswith(k[:-5]):
                        r[f"diff {k} - {o}"] = [
                            r[k][0] - r[o][0],
                            *map(float, np.percentile(bs[:, i] - bs[:, j], [2.5, 97.5])),
                        ]
        out[seg] = r
    return out


def main():
    global TRXMASK
    a = argparse.ArgumentParser()
    a.add_argument("--period", choices=list(PERIOD), required=True)
    a.add_argument("--n", type=int, default=6000)
    a.add_argument("--variant", default="aligned-s42")
    a = a.parse_args()
    if a.period == "final":
        require_unlocked("E02 on Oct-Dec 2022")
    dev = device()
    model, vocab = load_folder(paths.HUB / a.variant)
    model.to(dev).eval()
    V, ids = classes(vocab)
    inv = {i: t for t, i in vocab.structured.items()}
    TRXMASK = np.array([inv[i].startswith("name=trx_") for i in ids["name"]], float)
    C = controls(V, ids)
    print("controls fitted", flush=True)

    def cohort(k, months, n, seed):
        t = base_rows(k, months)
        t = t[(t.n_hist > 1) & (t.n_month > t.n_hist)]
        return t.sample(min(n, len(t)), random_state=seed).reset_index(drop=True)

    # mixture weights of the strongest control: chosen on training fold 1
    r1 = cohort(1, PERIOD["dev"], 1500, 0)
    f1 = get_fold(1)
    e1 = Ev(f1, V)
    gi = np.concatenate(
        [f1.client_events[c] + np.arange(h, m) for c, h, m in zip(r1.client_idx, r1.n_hist, r1.n_month)]
    )
    gi = np.random.default_rng(0).choice(gi, min(40000, len(gi)), replace=False)
    cf = client_freq(f1, e1.name, gi, len(ids["name"]))
    cf = (cf + C["g"]) / (cf.sum(1, keepdims=True) + 1)
    N = e1.name[gi]
    r = np.arange(len(gi))
    best = min(
        (
            (
                -np.log(
                    np.maximum(
                        x * cf[r, N] + y * C["M"][e1.prev[gi], N] + max(1 - x - y, 0) * C["g"][N], 1e-12
                    )
                )
            ).mean(),
            x,
            y,
        )
        for x, y in ((i / 20, j / 20) for i in range(21) for j in range(21 - i))
    )
    lam = (best[1], best[2], round(1 - best[1] - best[2], 2))
    print("mix weights client, markov, global", lam, flush=True)
    rows = cohort(0, PERIOD[a.period], a.n, 0)
    t0 = time.time()
    d = run(model, vocab, rows, dev, C, V, ids, lam)
    s = summarize(d)
    dump(
        paths.REPORTS / f"e02_{a.period}.json",
        {"mix": lam, "rows": len(rows), "summary": s, "seconds": time.time() - t0},
    )
    d.to_parquet(paths.DER / f"e02_{a.period}.parquet")
    for g in s:
        print(g, s[g]["events"])
        [print("   ", k, np.round(v, 4)) for k, v in s[g].items() if isinstance(v, list)]


if __name__ == "__main__":
    main()
