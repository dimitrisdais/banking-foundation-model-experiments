"""Native generative forecast: K sampled months per row (upstream sample_month), saving each path's transaction count.

Rows are ordered by recent activity so that paths in a batch end at similar steps. Rows with an empty history are not simulated (count = NaN).
"""

import argparse
import time
import numpy as np
import pandas as pd
import torch
from eventgpt.hub import load_folder
from eventgpt.evaluation.probe import history_tokens
from eventgpt.evaluation.rollout import pad, prefill, sample_month, tables
from . import paths
from .rows import get_fold, events_before
from .util import device, dump, mem_gb


def simulate(
    model,
    vocab,
    rows,
    dev,
    k=16,
    cap=400,
    batch=32,
    seed=0,
    bf16=True,
    block=2048,
    temperature=1.0,
    limit_s=None,
):
    n = rows["n_hist"].to_numpy()
    ci = rows["client_idx"].to_numpy()
    cut = rows["cut"].to_numpy()
    fo = rows["fold"].to_numpy()
    has = np.flatnonzero(n > 1)
    recent, last = np.zeros(len(rows)), np.zeros(len(rows))
    for f in np.unique(fo):
        F = get_fold(int(f))
        m = fo == f
        e = F.client_events[ci[m]] + n[m]
        last[m] = F.event_time[np.maximum(e - 1, 0)]
        recent[m] = e - events_before(F, ci[m], cut[m] - 30 * 86400)
    order = has[np.lexsort((n[has], recent[has]))]
    out = np.full((len(rows), k), np.nan, np.float32)
    capped = np.zeros((len(rows), k), bool)
    comp = np.full(len(rows), np.nan)
    tb = tables(vocab, dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    t0 = time.time()
    al = bool(getattr(model.cfg, "aligned", False))
    done = 0
    for i in range(0, len(order), batch):
        s = order[i : i + batch]
        h = [history_tokens(get_fold(int(fo[j])), int(ci[j]), int(n[j]), block, aligned=al) for j in s]
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            x, real = pad(h, dev)
            st, _ = prefill(model, x, real, cap)
            st = st.repeat(k)
            T = lambda v: torch.tensor(v, dtype=torch.float32, device=dev).repeat_interleave(k)
            r = sample_month(
                model,
                st,
                tb,
                T(np.maximum(cut[s] - last[s], 0)),
                T(rows["cut_end"].to_numpy()[s] - cut[s]),
                cap,
                gen,
                None,
                temperature,
            )
        out[s] = r["n_trx"].float().view(-1, k).cpu().numpy()
        capped[s] = r["capped"].view(-1, k).cpu().numpy()
        comp[s] = 1 - r["trx_comp"].float().view(-1, k).mean(1).cpu().numpy()
        done += len(s)
        if (i // batch) % 20 == 0:
            print(
                f"  {done}/{len(order)} rows {done / (time.time() - t0):.2f} rows/s recent={recent[s].max():.0f}",
                flush=True,
            )
        if limit_s and time.time() - t0 > limit_s:
            break
    return (
        out,
        capped,
        comp,
        {
            "rows": done,
            "seconds": time.time() - t0,
            "rows_per_s": done / (time.time() - t0),
            "k": k,
            "cap": cap,
            "mem_gb": mem_gb(),
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="trx-oot-s42")
    p.add_argument("--rows", required=True, help="parquet with fold, client_idx, n_hist, cut, cut_end")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--cap", type=int, default=400)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rows = pd.read_parquet(a.rows).reset_index(drop=True)
    dev = device()
    model, vocab = load_folder(paths.HUB / a.variant)
    model.to(dev).eval()
    c, cap, churn, info = simulate(model, vocab, rows, dev, a.k, a.cap, a.batch, a.seed)
    np.savez(a.out, counts=c, capped=cap, p_none=churn)
    info["cap_hit_paths"] = float(cap[np.isfinite(c[:, 0])].mean())
    dump(a.out + ".json", info | vars(a))
    print(info)


if __name__ == "__main__":
    main()
