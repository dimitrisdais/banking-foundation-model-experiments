"""Benchmark of the simulation batch size. Writes outputs/results/sim_bench.json.

python scripts/compute/sim_bench.py            (GPU, about 14 minutes; needs the `subsets` step)
python scripts/compute/sim_bench.py --quick    (small CPU test of the logic)

Blocks of 256 neighbouring rows of the validation subset at five activity levels (the real job also batches neighbours). Labels are not used.
Batch size changes random draws, so equality is tested as: identical prefill states (tolerance), and mean counts that differ by no more than Monte Carlo noise.
"""

import json
import sys
import numpy as np
import pandas as pd
import torch
from eventgpt.evaluation.probe import history_tokens
from eventgpt.evaluation.rollout import pad, prefill
from eventgpt.hub import load_folder
from egmbd import paths
from egmbd.gen import simulate
from egmbd.rows import get_fold, events_before
from egmbd.util import dump, mem_gb

QUICK = "--quick" in sys.argv
K, NB, SIZES, CAP, B0 = (2, 8, (4, 8), 4, 4) if QUICK else (16, 256, (32, 64, 128, 256), 400, 32)
TAG = "_quick" if QUICK else ""
cu = torch.cuda.is_available()
dev = torch.device("cuda" if cu else "cpu")
model, vocab = load_folder(paths.HUB / "trx-oot-s42")
model.to(dev).eval()
V = pd.read_parquet(paths.DER / "gen/val_subset.parquet").reset_index(drop=True)
V = V[V.n_hist > 1].reset_index(drop=True)
rec = np.zeros(len(V))
for f in V.fold.unique():
    F = get_fold(int(f))
    m = (V.fold == f).to_numpy()
    q = V[m]
    rec[m] = (
        F.client_events[q.client_idx]
        + q.n_hist
        - events_before(F, q.client_idx.to_numpy(), q.cut.to_numpy() - 30 * 86400)
    )
O = np.lexsort((V.n_hist, rec))
T = [O[int(q * (len(V) - NB)) :][:NB] for q in ((0.3, 0.5, 0.7) if QUICK else (0.1, 0.3, 0.5, 0.7, 0.9))]


def states(rows, b, bf16):
    out = []
    for i in range(0, len(rows), b):
        r = rows.iloc[i : i + b]
        x, real = pad(
            [
                history_tokens(get_fold(int(a)), int(c), int(n), 2048)
                for a, c, n in zip(r.fold, r.client_idx, r.n_hist)
            ],
            dev,
        )
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16 and cu):
            out.append(prefill(model, x, real, 1)[0].h.float())
    return torch.cat(out)


E = V.iloc[T[2]].reset_index(drop=True)
rel = lambda a, b: float(((a - b).norm(dim=1) / b.norm(dim=1)).max())
r32 = states(E, B0, False)
R = {
    "k": K,
    "cap": CAP,
    "rows_per_block": NB,
    "states": {f"bf16 vs fp32 at {B0}": rel(states(E, B0, True), r32)}
    | {f"fp32 {b} vs {B0}": rel(states(E, b, False), r32) for b in SIZES[1:]},
    "runs": {},
}
simulate(model, vocab, V.iloc[T[2][:B0]].reset_index(drop=True), dev, K, CAP, B0, 9)
base = None  # warm-up
for b in SIZES:
    cu and (torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats())
    sec, C, cap = [], [], []
    try:
        for t in T:
            c, cp, _, info = simulate(model, vocab, V.iloc[t].reset_index(drop=True), dev, K, CAP, b, seed=b)
            sec.append(info["seconds"])
            C.append(c)
            cap.append(cp.mean())
    except torch.OutOfMemoryError:
        R["runs"][b] = {"error": "out of memory"}
        break
    C = np.concatenate(C)
    r = {
        "rows_per_s": NB * len(T) / sum(sec),
        "seconds_by_activity": sec,
        "mean_count": float(C.mean()),
        "cap_hit_paths": float(np.mean(cap)),
        "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cu else 0,
        "mem_gb": mem_gb(),
    }
    if base is None:
        base = C
    else:
        d = C.mean(1) - base.mean(1)
        r |= {
            "mean_diff_vs_32": float(d.mean()),
            "z": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))),
            "row_z_sd": float(np.std(d / np.sqrt((C.var(1, ddof=1) + base.var(1, ddof=1)) / K + 1e-9))),
        }
    R["runs"][b] = r
    dump(paths.REPORTS / f"sim_bench{TAG}.json", R)
    print(b, json.dumps(r), flush=True)
    if len(R["runs"]) > 1 and r["rows_per_s"] < 0.9 * max(x.get("rows_per_s", 0) for x in R["runs"].values()):
        break
ok = {
    b: r
    for b, r in R["runs"].items()
    if "error" not in r
    and (b == B0 or (abs(r["z"]) < 3 and R["states"][f"fp32 {b} vs {B0}"] < 1e-3))
    and r["mem_gb"] < 100
}
best = max(ok, key=lambda b: ok[b]["rows_per_s"])
if ok[best]["rows_per_s"] < 1.05 * ok[B0]["rows_per_s"]:
    best = B0
R["selected_batch"] = best
dump(paths.REPORTS / f"sim_bench{TAG}.json", R)
print("selected", best)
