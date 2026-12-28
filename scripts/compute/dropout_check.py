"""Is training with dropout statistically the same under the faster settings? Same weights and batches, K dropout draws per setting.
If gradients are unbiased, |difference of mean gradients|^2 / (var_a/K + var_b/K) is about 1; the reference compared with itself (other draws) calibrates it.
Also compared: gradient variance (would reveal repeated or missing dropout masks). Pass: ratio <= 2 x max(1, reference ratio) and variance ratio 0.75-1.33.

python scripts/compute/dropout_check.py                 (GPU, about 4 minutes)
python scripts/compute/dropout_check.py --quick pre     (small CPU test of the logic)
"""

import json
import sys
import numpy as np
import torch
import torch.nn as nn
import speed_bench as sb
from egmbd import fast, paths
from egmbd.finetune import Net, make_backbone
from egmbd.util import dump, now

K = 3 if sb.QUICK else 48
SETS = [
    ("reference", "masked", False),
    ("reference, other draws", "masked", False),
    ("causal", "causal", False),
    ("causal compiled", "causal", True),
]
INITS = [i for i in ("pre", "rand") if not sb.QUICK or i in sys.argv]
order = np.argsort([sb.S.length[b].mean() for b in sb.PLAN])
picks = [sb.PLAN[order[int(q * (len(sb.PLAN) - 1))]] for q in ((0.5,) if sb.QUICK else (0.25, 0.75))]
R = {
    "at": now(),
    "draws": K,
    "rule": __doc__,
    "results": [],
    "passed": {"causal": True, "causal compiled": True},
}


def draws(net, kernel, b, seed):
    net.kernel = kernel
    torch.manual_seed(seed)
    m1 = None
    q = 0.0
    L = []
    data = [(m, x.to(sb.dev), n.to(sb.dev)) for m, x, n in sb.mbs(b, 49152)]
    for _ in range(K):
        net.zero_grad(set_to_none=True)
        t = 0.0
        for m, x, n in data:
            with torch.autocast(sb.dev.type, dtype=torch.bfloat16, enabled=sb.cu):
                z = net(x, n)
            l = sb.loss_of(z, m, "A") / len(b)
            l.backward()
            t += float(l.detach())
        g = torch.cat([p.grad.flatten().float() for p in net.parameters() if p.grad is not None]).double()
        m1 = g if m1 is None else m1 + g
        q += float(g @ g)
        L.append(t)
    m1 = m1 / K
    return {
        "mean": m1,
        "var": (q - K * float(m1 @ m1)) / (K - 1),
        "loss": float(np.mean(L)),
        "loss_se": float(np.std(L, ddof=1) / K**0.5),
    }


for init in INITS:
    net = Net(make_backbone("trx-oot-s42", init, 0)).to(sb.dev).train()
    torch.manual_seed(1)
    nn.init.normal_(net.head.weight, std=0.02)
    D = {}
    for name, kernel, comp in SETS:
        if comp:
            (
                [
                    b.compile(dynamic=True, backend="aot_eager")
                    for b in [*net.model.event_blocks, *net.model.hist_blocks]
                ]
                if sb.QUICK
                else fast.compile_blocks(net.model) or sys.exit("torch.compile is not available: nothing to check")
            )
        for j, b in enumerate(picks):
            D[(name, j)] = draws(net, kernel, b, 100 + 10 * len(D))
    for j in range(len(picks)):
        r = D[("reference", j)]
        null = None
        for name, _, _ in SETS[1:]:
            d = D[(name, j)]
            ratio = float((d["mean"] - r["mean"]) @ (d["mean"] - r["mean"])) / ((d["var"] + r["var"]) / K)
            null = ratio if null is None else null
            vr = d["var"] / r["var"]
            ok = ratio <= 2 * max(1, null) and 0.75 <= vr <= 1.33
            row = {
                "init": init,
                "batch": j,
                "setting": name,
                "mean_gradient_ratio": ratio,
                "variance_ratio": vr,
                "loss": d["loss"],
                "loss_reference": r["loss"],
                "loss_se": d["loss_se"],
                "gradient_cosine": float(d["mean"] @ r["mean"] / d["mean"].norm() / r["mean"].norm()),
                "ok": bool(ok),
            }
            R["results"].append(row)
            print(json.dumps(row), flush=True)
            if name in R["passed"]:
                R["passed"][name] &= bool(ok)
    del net, D
dump(paths.REPORTS / (f"dropout_check_quick_{sys.argv[-1]}.json" if sb.QUICK else "dropout_check.json"), R)
print(json.dumps(R["passed"]))
