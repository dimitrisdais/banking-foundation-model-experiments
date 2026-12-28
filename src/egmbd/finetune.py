"""End-to-end supervised training of the trx-oot architecture on Task A or B: pretrained (init=pre) or random (init=rand).

Selection uses validation only. Test and diagnostic rows are predicted without reading their labels.
Task A: L1 on log1p(count) (its optimum, the conditional median, is also the optimum of MAE); output expm1(max(z, 0)).
The head predicts the difference from log1p(recent activity), the offset boosting also gets; --no-offset turns it off.
Task B: binary cross-entropy. Resumable from the last evaluation or 10-minute snapshot.
"""

import argparse
import json
import math
import os
import signal
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from eventgpt.hub import load_folder, build
from . import paths
from . import fast
from .metrics import ap, auc, mae
from .rows import load_rows, load_labels
from .seqs import Seqs
from .util import device, dump, mem_gb, now, prefetch

STOP = False


def _term(*_):
    global STOP
    STOP = True


class Net(nn.Module):
    def __init__(self, model, bias=0.0, kernel="masked"):
        super().__init__()
        self.kernel = kernel
        self.model = model
        self.head = nn.Linear(model.cfg.d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, bias)

    def forward(self, x, n):
        h, event = (
            fast.history(self.model, x, x != 0)
            if self.kernel == "causal"
            else self.model.history(x, key_mask=x != 0)[:2]
        )
        r = torch.arange(len(x), device=x.device)
        return self.head(h[r, event[r, n - 1]].float()).squeeze(1)


def make_backbone(variant, init, seed):
    if init == "pre":
        return load_folder(paths.HUB / variant)[0]
    from eventgpt.data.vocab import Vocab

    torch.manual_seed(seed)
    m = build(json.loads((paths.HUB / variant / "config.json").read_text()))
    m.set_vocab_tables(Vocab.load(paths.HUB / variant).structured)
    return m


def label_subset(rows, frac, seed):
    """Row indices of a random fraction of clients (all their rows). The same for every method with this seed."""
    if frac >= 1:
        return np.arange(len(rows))
    c = np.sort(rows["client_id"].unique())
    keep = np.random.default_rng(1000 + seed).choice(c, int(round(frac * len(c))), replace=False)
    return np.flatnonzero(rows["client_id"].isin(set(keep)).to_numpy())


def epoch_batches(idx, length, bs, rng, pool=50):
    """Shuffled batches of similar lengths: shuffle rows, sort inside pools of `pool` batches, shuffle batches."""
    p = rng.permutation(idx)
    out = []
    for i in range(0, len(p), bs * pool):
        q = p[i : i + bs * pool]
        q = q[np.argsort(length[q], kind="stable")]
        out += [q[j : j + bs] for j in range(0, len(q), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def activity_offset(split):
    """log1p of recent monthly activity per row, from history before the cut only; identical to the boosting offset."""
    import pandas as pd
    from .features import DIR
    from .gbm import offset

    return offset(pd.read_parquet(DIR / f"eng_{split}.parquet", columns=["n_ewma", "workdays_ratio"])).astype(
        np.float32
    )


@torch.no_grad()
def predict(net, seqs, task, dev, max_tokens=65536, off=None):
    net.eval()
    out = np.zeros(len(seqs), np.float32)
    bat = seqs.token_batches(np.argsort(seqs.length, kind="stable"), max_tokens)
    for b, (x, n) in zip(bat, prefetch(seqs.batch, bat)):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z = net(x.to(dev), n.to(dev))
        if off is not None:
            z = z + torch.from_numpy(off[b]).to(dev)
        out[b] = (torch.expm1(z.clamp(0, 12)) if task == "A" else z).float().cpu().numpy()  # Task B: logits
    net.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--task", choices="AB", required=True)
    p.add_argument("--init", choices=["pre", "rand"], required=True)
    p.add_argument("--variant", default="trx-oot-s42")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=1.0)
    p.add_argument("--block", type=int, default=2048)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=0, help="stop early on the full schedule (pilots)")
    p.add_argument("--head-steps", type=int, default=500)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--evals", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--micro-tokens", type=int, default=49152)
    p.add_argument("--no-test-preds", action="store_true")
    p.add_argument("--val-frac", type=float, default=1.0)
    p.add_argument("--no-offset", action="store_true")
    p.add_argument("--kernel", choices=["masked", "causal"], default="masked")
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--noise-seed",
        type=int,
        default=0,
        help="other dropout draws only; initialisation and data order stay the same",
    )
    a = p.parse_args()
    signal.signal(signal.SIGTERM, _term)
    rd = paths.RUNS / a.run_id
    ck = paths.CKPT / a.run_id
    rd.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    if (rd / "result.json").exists() and json.loads((rd / "result.json").read_text())[
        "status"
    ] == "completed":
        print("already completed")
        return
    dev = device()
    cu = dev.type == "cuda"
    torch.manual_seed(a.seed)
    ycol = "count" if a.task == "A" else "any4"
    tr, va = load_rows("train"), load_rows("val")
    ytr = load_labels("train")[ycol].to_numpy(np.float64)
    yva = load_labels("val")[ycol].to_numpy(np.float64)
    idx = label_subset(tr, a.frac, a.seed)
    S = Seqs(tr, a.block)
    SV = Seqs(va, a.block)
    vsel = (
        np.arange(len(va))
        if a.val_frac >= 1
        else np.sort(np.random.default_rng(5).choice(len(va), int(a.val_frac * len(va)), replace=False))
    )
    if a.val_frac < 1:
        va = va.iloc[vsel].reset_index(drop=True)
        yva = yva[vsel]
        SV = Seqs(va, a.block)
    use = a.task == "A" and not a.no_offset
    otr = activity_offset("train") if use else np.zeros(len(tr), np.float32)
    ova = activity_offset("val")[vsel] if use else None
    bias = (
        float(np.median(np.log1p(ytr[idx]) - otr[idx]))
        if a.task == "A"
        else float(np.log(ytr[idx].mean() / (1 - ytr[idx].mean())))
    )
    net = Net(make_backbone(a.variant, a.init, a.seed), bias, a.kernel).to(dev).train()
    a.compile = a.compile and fast.compile_blocks(net.model)  # the run record shows what was really used
    if a.noise_seed:
        torch.manual_seed(a.noise_seed)
    head_steps = a.head_steps if a.init == "pre" else 0
    dec = [q for q in net.model.parameters() if q.dim() >= 2]
    nod = [q for q in net.model.parameters() if q.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": dec, "peak": a.lr, "weight_decay": a.wd},
            {"params": nod, "peak": a.lr, "weight_decay": 0.0},
            {
                "params": net.head.parameters(),
                "peak": a.head_lr if a.init == "pre" else a.lr,
                "weight_decay": 0.0,
            },
        ],
        lr=0.0,
        betas=(0.9, 0.95),
        fused=True,
    )
    spe = math.ceil(len(idx) / a.bs)
    total = int(a.epochs * spe)
    stop_at = min(total, a.max_steps or total)
    every = max(1, stop_at // a.evals)
    dump(
        rd / "config.json",
        {
            **vars(a),
            "rows": len(idx),
            "clients": int(tr.iloc[idx].client_id.nunique()),
            "positives": int(ytr[idx].sum()) if a.task == "B" else None,
            "steps_per_epoch": spe,
            "total_steps": total,
            "eval_every": every,
            "started": now(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "torch": torch.__version__,
        },
    )
    st = {"step": 0, "best": None, "best_step": 0, "bad": 0, "hist": [], "train_s": 0.0, "eval_s": 0.0}
    sp = ck / "state.pt"
    if sp.exists():
        z = torch.load(sp, map_location=dev, weights_only=False)
        net.load_state_dict(z["net"])
        opt.load_state_dict(z["opt"])
        st = z["st"]
        torch.set_rng_state(z["rng"].cpu())
        if cu and z["crng"] is not None:  # None if the state was saved on a CPU
            torch.cuda.set_rng_state(z["crng"].cpu())
        print(f"resumed at step {st['step']}", flush=True)

    def save():
        torch.save(
            {
                "net": net.state_dict(),
                "opt": opt.state_dict(),
                "st": st,
                "rng": torch.get_rng_state(),
                "crng": torch.cuda.get_rng_state() if cu else None,
            },
            ck / "state.tmp",
        )
        os.replace(ck / "state.tmp", sp)

    plan, e = [], 0
    while len(plan) < total:
        plan += epoch_batches(idx, S.length, a.bs, np.random.default_rng([a.seed, e]))
        e += 1
    plan = plan[:total]

    def build_mb(b):
        b = b[np.argsort(S.length[b])]
        mb = [(m, *S.batch(m)) for m in S.token_batches(b, a.micro_tokens)]
        if a.kernel == "causal":
            [fast.check_windows(x) for _, x, _ in mb]
        return mb, len(b)

    t0 = time.time()
    last_save = t0
    ema = None
    it = prefetch(build_mb, plan[st["step"] : stop_at], depth=12, workers=6)
    wn = [time.time(), 0, 0, 0.0]  # throughput window: start, rows, real tokens, loader wait
    while True:
        tw = time.time()
        nx = next(it, None)
        wn[3] += time.time() - tw
        if nx is None:
            break
        mbs, nb = nx
        wn[1] += nb
        wn[2] += sum(int(n.sum()) for _, _, n in mbs)
        s = st["step"] + 1
        f = (
            s / a.warmup
            if s < a.warmup
            else 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, total - a.warmup)))
        )
        for i, g in enumerate(opt.param_groups):
            g["lr"] = g["peak"] * f * (0.0 if i < 2 and s <= head_steps else 1.0)
        tot = 0.0
        for m, x, n in mbs:
            y = torch.from_numpy(ytr[m]).float().to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = net(x.to(dev, non_blocking=True), n.to(dev))
            if use:
                z = z + torch.from_numpy(otr[m]).to(dev)
            loss = (
                F.l1_loss(z, torch.log1p(y), reduction="sum")
                if a.task == "A"
                else F.binary_cross_entropy_with_logits(z, y, reduction="sum")
            ) / nb
            loss.backward()
            tot += loss.detach()
        gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        st["step"] = s
        if s % 50 == 0:
            l = float(tot)
            ema = l if ema is None else 0.9 * ema + 0.1 * l
            if not math.isfinite(l) or not math.isfinite(float(gn)):
                dump(rd / "result.json", {"status": "diverged", "step": s})
                raise SystemExit("diverged")
            if s % 200 == 0:
                print(
                    f"step {s}/{total} loss {ema:.5f} gn {float(gn):.2f} {(time.time() - t0) / 60:.1f}m",
                    flush=True,
                )
            if s % 200 == 0:
                d = time.time() - wn[0]
                with open(rd / "throughput.jsonl", "a") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "time": now(),
                                "step": s,
                                "seconds": d,
                                "rows_per_s": wn[1] / d,
                                "tokens_per_s": wn[2] / d,
                                "loader_wait_s": wn[3],
                                "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cu else 0,
                            }
                        )
                        + "\n"
                    )
                wn = [time.time(), 0, 0, 0.0]
        if s % every == 0 or s == stop_at:
            cu and torch.cuda.synchronize()
            t1 = time.time()
            st["train_s"] += t1 - t0
            pv = predict(net, SV, a.task, dev, off=ova)
            rec = {"step": s, "epoch": s / spe, "train_loss": ema} | (
                {"mae": mae(yva, pv), "mae_log": mae(np.log1p(yva), np.log1p(pv))}
                if a.task == "A"
                else {"ap": ap(yva, pv), "auc": auc(yva, pv)}
            )
            sc = -rec["mae"] if a.task == "A" else rec["ap"]
            st["hist"].append(rec)
            print("eval", json.dumps(rec), flush=True)
            if st["best"] is None or sc > st["best"]:
                st.update(best=sc, best_step=s, bad=0)
                torch.save(net.state_dict(), ck / "best.pt")
                np.save(rd / "pred_val.npy", pv)
            else:
                st["bad"] += 1
            st["eval_s"] += time.time() - t1
            save()
            t0 = last_save = time.time()
            wn = [t0, 0, 0, 0.0]
            dump(rd / "metrics.json", st)
            if st["bad"] >= a.patience:
                print("early stop", flush=True)
                break
        elif STOP or time.time() - last_save > 600:
            st["train_s"] += time.time() - t0
            save()
            t0 = last_save = time.time()
            if STOP:
                print("SIGTERM: state saved", flush=True)
                raise SystemExit(75)
    res = {
        "status": "completed",
        "best_step": st["best_step"],
        "best": st["best"],
        "steps": st["step"],
        "train_s": st["train_s"],
        "eval_s": st["eval_s"],
        "mem_gb": mem_gb(),
        "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cu else 0,
        "ended": now(),
    }
    if not a.no_test_preds:
        net.load_state_dict(torch.load(ck / "best.pt", map_location=dev))
        for s in paths.LOCKED_SPLITS:
            np.save(
                rd / f"pred_{s}.npy",
                predict(
                    net, Seqs(load_rows(s), a.block), a.task, dev, off=activity_offset(s) if use else None
                ),
            )
    dump(rd / "result.json", res)
    sp.unlink(missing_ok=True)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
