"""Training-speed benchmark: attention kernel, microbatch size and torch.compile. Writes outputs/results/speed_bench.json.

python scripts/compute/speed_bench.py            (GPU, about 13 minutes)
python scripts/compute/speed_bench.py --quick    (small CPU test of the logic)
To adopt a setting, copy it to "speed" in configs/final_runs.json before the first final run.

Same training batches (64 rows, block 2048, real length distribution) for every configuration, bias and learning-rate schedule untouched. Validation labels are not used.
A setting is adopted only if eval-mode outputs, losses and gradients match the reference and a final run gets at least 5% shorter including compilation.
"""

import gc
import json
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from egmbd import fast, paths
from egmbd.finetune import Net, make_backbone, epoch_batches, predict, activity_offset
from egmbd.rows import load_rows, load_labels
from egmbd.seqs import Seqs
from egmbd.util import dump, mem_gb, now, prefetch

QUICK = "--quick" in sys.argv
WARM, MEAS = (1, 2) if QUICK else (40, 200)
BLOCK = 48 if QUICK else 2048
EVAL_N = 60 if QUICK else 8000
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cu = dev.type == "cuda"
sync = torch.cuda.synchronize if cu else (lambda: None)
TR = load_rows("train")
S = Seqs(TR, BLOCK)
LB = load_labels("train")
Y = {"A": LB["count"].to_numpy(float), "B": LB["any4"].to_numpy(float)}
OFF = activity_offset("train")
PLAN = epoch_batches(np.arange(len(TR)), S.length, 64, np.random.default_rng([0, 0]))[: WARM + MEAS]
VA = load_rows("val").sample(EVAL_N, random_state=0).reset_index(drop=True)
SV = Seqs(VA, BLOCK)
R = {
    "started": now(),
    "device": torch.cuda.get_device_name() if cu else "cpu",
    "warmup_steps": WARM,
    "measured_steps": MEAS,
    "mean_tokens_batches": float(np.mean([S.length[b].mean() for b in PLAN])),
    "mean_tokens_all_train": float(S.length.mean()),
    "load_avg_start": open("/proc/loadavg").read().split()[:3],
    "runs": [],
}


def loss_of(z, m, task):
    y = torch.from_numpy(Y[task][m]).float().to(dev)
    return (
        F.l1_loss(z + torch.from_numpy(OFF[m]).to(dev), torch.log1p(y), reduction="sum")
        if task == "A"
        else F.binary_cross_entropy_with_logits(z, y, reduction="sum")
    )


def mbs(b, micro):
    b = b[np.argsort(S.length[b])]
    return [(m, *S.batch(m)) for m in S.token_batches(b, micro)]


# ---- equivalence, dropout off ----
def outputs(net, kernel, micro, task, b, bf16):
    net.kernel = kernel
    net.zero_grad(set_to_none=True)
    st, zs, ls = [], [], 0.0
    for m, x, n in mbs(b, micro):
        fast.check_windows(x)
        x, n = x.to(dev), n.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16 and cu):
            z = net(x, n)
            with torch.no_grad():
                h, ev = (
                    fast.history(net.model, x, x != 0)
                    if kernel == "causal"
                    else net.model.history(x, key_mask=x != 0)[:2]
                )
        occ = torch.zeros(h.shape[:2], dtype=torch.bool, device=dev).scatter_(
            1, torch.where(x != 0, ev, torch.ones_like(ev)), True
        )  # events holding real tokens
        st.append(h[occ].float())
        zs.append(z.detach().float())
        l = loss_of(z, m, task) / len(b)
        l.backward()
        ls += float(l.detach())
    return (
        torch.cat(st),
        torch.cat(zs),
        ls,
        torch.cat([p.grad.flatten().float() for p in net.parameters() if p.grad is not None]),
    )


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-12))


def diff(a, b):
    return {
        "states_rel": rel(a[0], b[0]),
        "states_worst_cosine": float(F.cosine_similarity(a[0], b[0], dim=1).min()),
        "outputs_max_abs": float((a[1] - b[1]).abs().max()),
        "loss_rel": abs(a[2] - b[2]) / abs(b[2]),
        "grad_rel": rel(a[3], b[3]),
        "grad_cosine": float(F.cosine_similarity(a[3].double(), b[3].double(), dim=0)),
    }


def equivalence(variants):
    order = np.argsort([S.length[b].mean() for b in PLAN])
    pick = [PLAN[order[int(q * (len(PLAN) - 1))]] for q in ((0.5,) if QUICK else (0.05, 0.5, 0.95))]
    out = {}
    worst = lambda ds: {k: (min if "cosine" in k else max)(d[k] for d in ds) for k in ds[0]}
    for init in (("pre",) if QUICK else ("pre", "rand")):
        net = Net(make_backbone("trx-oot-s42", init, 0)).to(dev).eval()
        torch.manual_seed(1)
        nn.init.normal_(net.head.weight, std=0.02)
        D = {}
        for task in ("B" if QUICK else "AB"):
            for b in pick:
                r32 = outputs(net, "masked", 49152, task, b, False)
                r16 = outputs(net, "masked", 49152, task, b, True)
                D.setdefault("reference bf16 vs fp32", []).append(diff(r16, r32))
                for v in variants:
                    e32 = outputs(net, *v, task, b, False)
                    D.setdefault(f"{v} fp32 vs reference fp32", []).append(diff(e32, r32))
                    del e32
                    e16 = outputs(net, *v, task, b, True)
                    D.setdefault(f"{v} bf16 vs reference fp32", []).append(diff(e16, r32))
                    del e16
        out[init] = {k: worst(v) for k, v in D.items()}
        del net
        gc.collect()
        cu and torch.cuda.empty_cache()
    ok = {}
    for v in variants:
        ok[str(v)] = all(
            o[f"{v} fp32 vs reference fp32"]["states_rel"] < 1e-4
            and o[f"{v} fp32 vs reference fp32"]["loss_rel"] < 1e-5
            and o[f"{v} fp32 vs reference fp32"]["grad_rel"] < 1e-3
            and all(
                o[f"{v} bf16 vs reference fp32"][k] <= 1.5 * o["reference bf16 vs fp32"][k] + 1e-6
                for k in ("states_rel", "grad_rel", "loss_rel")
            )
            for o in out.values()
        )
    return {
        "rule": "fp32: states < 1e-4, loss < 1e-5, gradients < 1e-3 (relative). bf16: error against fp32 at most 1.5 times the reference's own bf16 error (+1e-6). Worst of 2 tasks x 3 length groups per initialisation.",
        "worst": out,
        "passed": ok,
    }


# ---- throughput with real optimiser steps, dropout on ----
def train_run(kernel, micro, comp, rep):
    torch.manual_seed(rep)
    cu and torch.cuda.reset_peak_memory_stats()
    net = (
        Net(
            make_backbone("trx-oot-s42", "pre", 0), float(np.log(Y["B"].mean() / (1 - Y["B"].mean()))), kernel
        )
        .to(dev)
        .train()
    )
    if comp and not fast.compile_blocks(net.model):
        raise RuntimeError("torch.compile is not available")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-5, betas=(0.9, 0.95), fused=True)
    t0 = t = time.time()
    rows = toks = parts = 0
    wait = first = 0.0
    L = []
    it = prefetch(lambda b: mbs(b, micro), PLAN, depth=12, workers=6)
    for s in range(len(PLAN)):
        w = time.time()
        q = next(it)
        w = time.time() - w
        nb = len(PLAN[s])
        for m, x, n in q:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = net(x.to(dev, non_blocking=True), n.to(dev))
            l = loss_of(z, m, "B") / nb
            l.backward()
            L.append(l.detach()) if s >= WARM else None
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if s == WARM - 1:
            sync()
            first = time.time() - t0
            t = time.time()
        elif s >= WARM:
            wait += w
            rows += nb
            parts += len(q)
            toks += sum(int(n.sum()) for _, _, n in q)
    sync()
    d = time.time() - t
    te = time.time()
    predict(net, SV, "B", dev)
    e1 = time.time() - te
    te = time.time()
    predict(net, SV, "B", dev)
    e2 = time.time() - te
    r = {
        "kernel": kernel,
        "micro_tokens": micro,
        "compile": comp,
        "repeat": rep,
        "rows_per_s": rows / d,
        "tokens_per_s": toks / d,
        "microbatches_per_step": parts / MEAS,
        "loader_wait_s": wait,
        "mean_loss": float(torch.stack(L).sum()) / MEAS,
        "startup_overhead_s": max(0.0, first - d / MEAS * WARM) + max(0.0, e1 - e2),
        "eval_rows_per_s": EVAL_N / e2,
        "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cu else 0,
        "mem_gb": mem_gb(),
    }
    R["runs"].append(r)
    dump(OUT, R)
    print(json.dumps(r), flush=True)
    del net, opt
    gc.collect()
    cu and torch.cuda.empty_cache()


def final_hours(c):
    """A full-size final run: 4 epochs of training rows, 12 validation passes, overhead once."""
    q = [r for r in R["runs"] if (r["kernel"], r["micro_tokens"], r["compile"]) == c]
    mean = lambda k: float(np.mean([r[k] for r in q]))
    return (
        4 * len(TR) / mean("rows_per_s") + 12 * 79896 / mean("eval_rows_per_s") + mean("startup_overhead_s")
    ) / 3600


OUT = paths.REPORTS / ("speed_bench_quick.json" if QUICK else "speed_bench.json")
BASE = ("masked", 49152, False)
if __name__ == "__main__":
    R["equivalence"] = equivalence([("masked", 131072), ("causal", 49152), ("causal", 131072)])
    ok = R["equivalence"]["passed"]
    dump(OUT, R)
    print(json.dumps(R["equivalence"], indent=1), flush=True)
    good = lambda k, m: (k, m) == BASE[:2] or ok.get(str((k, m)), False)
    C = [BASE] + [
        (k, m, False) for k, m in (("masked", 131072), ("causal", 49152), ("causal", 131072)) if good(k, m)
    ]
    for rep in (0, 1):
        for c in (C if rep == 0 else C[::-1]):
            train_run(*c, rep)
    best = min(C, key=final_hours)
    cc = (*best[:2], not QUICK)
    try:
        for rep in (0, 1):
            train_run(*cc, rep)
        C.append(cc)
    except Exception as e:
        R["compile_error"] = repr(e)[:500]
        print("compile failed", e, flush=True)
    H = {str(c): final_hours(c) for c in C}
    pick = best if final_hours(best) <= 0.95 * final_hours(BASE) else BASE
    if cc in C and final_hours(cc) <= 0.95 * final_hours(pick):
        pick = cc
    R.update(
        final_run_hours=H,
        selected={"kernel": pick[0], "micro_tokens": pick[1], "compile": pick[2]},
        load_avg_end=open("/proc/loadavg").read().split()[:3],
        ended=now(),
    )
    dump(OUT, R)
    print(json.dumps({"hours": H, "selected": R["selected"]}, indent=1), flush=True)
