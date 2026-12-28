"""Frozen EventGPT states (last, mean, recency) at each row's cut, for all downstream splits. Labels are never read here."""

import argparse
import time
import numpy as np
import torch
from eventgpt.hub import load_folder
from eventgpt.evaluation.probe import RECENCY_EVENTS
from . import paths
from .rows import load_rows
from .seqs import Seqs
from .util import device, dump, prefetch, mem_gb

EMB = paths.DER / "embeddings"


@torch.no_grad()
def readouts(model, x):
    real = x != 0
    h, event, _ = model.history(x, key_mask=real)
    valid = torch.zeros(h.shape[:2], device=x.device)
    valid.scatter_(1, torch.where(real, event, torch.zeros_like(event)), 1.0)
    valid[:, 0] = 0
    h = h.float()
    rank = torch.cumsum(valid, 1)
    n = valid.sum(1, keepdim=True).clamp(min=1)
    last = (rank * valid).argmax(1)
    w = torch.exp(-(n - rank) / RECENCY_EVENTS) * valid
    r = torch.arange(len(x), device=x.device)
    return (
        h[r, last],
        (h * valid[..., None]).sum(1) / n,
        (h * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-9),
    )


def run(model, seqs, dev, max_tokens=65536, bf16=True, log=None):
    order = np.argsort(seqs.length, kind="stable")
    batches = seqs.token_batches(order, max_tokens)
    out = [np.zeros((len(seqs), model.cfg.d_model), np.float16) for _ in range(3)]
    t0 = time.time()
    done = 0
    for b, (x, _) in zip(batches, prefetch(seqs.batch, batches)):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            r = readouts(model, x.to(dev, non_blocking=True))
        for o, z in zip(out, r):
            o[b] = z.cpu().numpy()
        done += len(b)
        if log and (len(batches) < 20 or np.random.rand() < 20 / len(batches)):
            print(f"  {done}/{len(seqs)} {done / (time.time() - t0):.0f} rows/s", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--block", type=int, default=2048)
    p.add_argument("--splits", default="train,val,test,diag")
    a = p.parse_args()
    dev = device()
    model, _ = load_folder(paths.HUB / a.variant)
    model.to(dev).eval()
    d = EMB / f"{a.variant}_b{a.block}"
    d.mkdir(parents=True, exist_ok=True)
    for s in a.splits.split(","):
        f = d / f"{s}.npz"
        if f.exists():
            print(f, "exists")
            continue
        rows = load_rows(s)
        t0 = time.time()
        q = Seqs(rows, a.block, bool(model.cfg.aligned))
        e = run(model, q, dev, log=True)
        assert all(np.isfinite(x).all() for x in e), "non-finite embedding"
        np.savez(f.with_suffix(".tmp.npz"), last=e[0], mean=e[1], recency=e[2])
        f.with_suffix(".tmp.npz").rename(f)
        dump(
            d / f"{s}.json",
            {
                "rows": len(rows),
                "seconds": time.time() - t0,
                "rows_per_s": len(rows) / (time.time() - t0),
                "mem_gb": mem_gb(),
                "tokens_mean": float(q.length.mean()),
            },
        )
        print(s, len(rows), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
