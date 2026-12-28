"""Heads on frozen EventGPT states. Grid: readout x (linear | one hidden layer of 256) x weight decay, selected on validation (seed 0).
Task A also tries the recent-activity offset that boosting gets."""

import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import paths
from .finetune import activity_offset, label_subset
from .metrics import ap, auc, mae
from .rows import load_labels, load_rows
from .util import device, dump

GRID = [
    dict(readout=r, hidden=h, wd=w) for r in ("last", "all") for h in (0, 256) for w in (1e-4, 1e-2, 1e-1)
]


def load(variant, block, split, readout):
    z = np.load(paths.DER / f"embeddings/{variant}_b{block}/{split}.npz")
    return np.concatenate(
        [z[k] for k in (("last",) if readout == "last" else ("last", "mean", "recency"))], 1
    ).astype(np.float32)


def train(task, X, y, XV, yv, others, cfg, seed, dev, off=None, epochs=30, bs=4096, patience=6):
    torch.manual_seed(seed)
    d = X.shape[1]
    h = cfg["hidden"]
    net = (
        nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(0.2), nn.Linear(h, 1)) if h else nn.Linear(d, 1)
    ).to(dev)
    last = net[-1] if h else net
    nn.init.zeros_(last.weight)
    o = lambda s: off[s] if cfg.get("offset") else 0.0
    ot = o("train")
    b = float((torch.log1p(y) - ot).median() if task == "A" else torch.logit(y.mean()))
    nn.init.constant_(last.bias, b)
    bs = min(bs, max(256, len(X) // 50))
    steps = epochs * int(np.ceil(len(X) / bs))
    lr = 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg["wd"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr * (3 if not h else 1), total_steps=steps, pct_start=0.1)
    best = (-1e9, None, 0)
    bad = 0
    f = (
        lambda Q, s: (
            torch.expm1((net(Q).squeeze(1) + o(s)).clamp(0, 12)) if task == "A" else net(Q).squeeze(1)
        )
        .float()
        .cpu()
        .numpy()
    )
    for e in range(epochs):
        net.train()
        p = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), bs):
            j = p[i : i + bs]
            z = net(X[j]).squeeze(1)
            loss = (
                F.l1_loss(z + (ot[j] if cfg.get("offset") else 0.0), torch.log1p(y[j]))
                if task == "A"
                else F.binary_cross_entropy_with_logits(z, y[j])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            pv = f(XV, "val")
        s = -mae(yv, pv) if task == "A" else ap(yv, pv)
        if s > best[0]:
            best = (s, {k: v.clone() for k, v in net.state_dict().items()}, e + 1)
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break
    net.load_state_dict(best[1])
    net.eval()
    with torch.no_grad():
        return best[0], best[2], f(XV, "val"), {s: f(Q, s) for s, Q in others.items()}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--variant", default="trx-oot-s42")
    a.add_argument("--block", type=int, default=2048)
    a.add_argument("--tasks", default="A1,B1,B0.1")
    a.add_argument("--seeds", default="0,1")
    a.add_argument(
        "--config-from", default="", help="run-id prefix whose selected config is reused (context study)"
    )
    a = a.parse_args()
    dev = device()
    rows = load_rows("train")
    Y, V = load_labels("train"), load_labels("val")
    C = {}

    def data(r):
        if r not in C:
            q = load(a.variant, a.block, "train", r)
            mu, sd = q.mean(0, dtype=np.float64), q.std(0, dtype=np.float64) + 1e-5
            g = lambda s: torch.from_numpy(
                ((load(a.variant, a.block, s, r) - mu) / sd).astype(np.float32)
            ).to(dev)
            C[r] = {s: g(s) for s in paths.SPLITS}
        return C[r]

    for t in a.tasks.split(","):
        task, frac = t[0], float(t[1:])
        yc = "count" if task == "A" else "any4"
        yt = torch.from_numpy(Y[yc].to_numpy(np.float32)).to(dev)
        yv = V[yc].to_numpy(float)
        chosen = (
            json.loads((paths.RUNS / f"{a.config_from}_{t}_s0/result.json").read_text())["selected"]
            if a.config_from
            else None
        )
        for seed in map(int, a.seeds.split(",")):
            rid = f"frozen_{a.variant}_b{a.block}_{t}_s{seed}"
            rd = paths.RUNS / rid
            if (rd / "result.json").exists():
                chosen = json.loads((rd / "result.json").read_text())["selected"]
                continue
            rd.mkdir(parents=True, exist_ok=True)
            ix = torch.from_numpy(label_subset(rows, frac, seed)).to(dev)
            t0 = time.time()
            tr = []
            best = None
            grid = [c | {"offset": o} for o in (True, False) for c in GRID] if task == "A" else GRID
            if task == "A":
                off = {s: torch.from_numpy(activity_offset(s)).to(dev) for s in paths.SPLITS}
                off["train"] = off["train"][ix]
            else:
                off = None
            for cfg in ([chosen] if chosen else grid):
                D = data(cfg["readout"])
                r = train(
                    task,
                    D["train"][ix],
                    yt[ix],
                    D["val"],
                    yv,
                    {s: D[s] for s in paths.LOCKED_SPLITS},
                    cfg,
                    seed,
                    dev,
                    off,
                )
                tr.append({"cfg": cfg, "score": r[0], "epochs": r[1]})
                print(rid, cfg, f"{r[0]:.5f} ep={r[1]} {time.time() - t0:.0f}s", flush=True)
                if best is None or r[0] > best[0]:
                    best = (*r, cfg)
            chosen = best[4]
            np.save(rd / "pred_val.npy", best[2])
            for s, p in best[3].items():
                np.save(rd / f"pred_{s}.npy", p)
            dump(
                rd / "result.json",
                {
                    "status": "completed",
                    "selected": chosen,
                    "best": best[0],
                    "auc": auc(yv, best[2]) if task == "B" else None,
                    "trials": tr,
                    "seconds": time.time() - t0,
                    "args": vars(a),
                },
            )


if __name__ == "__main__":
    main()
