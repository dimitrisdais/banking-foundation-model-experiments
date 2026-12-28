"""Compare the compiled encoder with the upstream reference: states, outputs, loss and gradients, dropout off. speed_bench.py compares the attention kernels but only times compilation.

python scripts/compute/compile_check.py                 (GPU, about 2 minutes; exit code 1 if the results differ)
python scripts/compute/compile_check.py --quick pre     (small CPU test of the logic)
"""

import gc
import json
import sys
import traceback
import numpy as np
import torch
import torch.nn as nn
import speed_bench as sb
from egmbd import fast, paths
from egmbd.finetune import Net, make_backbone
from egmbd.util import dump, now

C = json.loads(paths.FINAL_SETTINGS.read_text())["speed"]
OUT = paths.REPORTS / (f"compile_check_quick_{sys.argv[-1]}.json" if sb.QUICK else "compile_check.json")

INITS = [
    i for i in ("pre", "rand") if not sb.QUICK or i in sys.argv
]  # quick CPU test: --quick pre | --quick rand, light backend, logic only


def light(model):
    [b.compile(dynamic=True, backend="aot_eager") for b in [*model.event_blocks, *model.hist_blocks]]


def check():
    k, mt = C["kernel"], C["micro_tokens"]
    order = np.argsort([sb.S.length[b].mean() for b in sb.PLAN])
    pick = [sb.PLAN[order[int(q * (len(sb.PLAN) - 1))]] for q in ((0.5,) if sb.QUICK else (0.05, 0.5, 0.95))]
    worst = lambda ds: {n: (min if "cosine" in n else max)(d[n] for d in ds) for n in ds[0]}
    out, ok = {}, True
    for init in INITS:
        net = Net(make_backbone("trx-oot-s42", init, 0)).to(sb.dev).eval()
        torch.manual_seed(1)
        nn.init.normal_(net.head.weight, std=0.02)
        cases = [(t, b) for t in "AB" for b in pick]
        ref = []
        for t, b in cases:
            r = sb.outputs(net, "masked", 49152, t, b, False)
            r16 = sb.outputs(net, "masked", 49152, t, b, True)
            ref.append((r, sb.diff(r16, r)))  # uncompiled first
        light(net.model) if sb.QUICK else fast.compile_blocks(net.model) or sys.exit("torch.compile is not available: nothing to check")
        d32, d16 = [], []
        for (t, b), (r, _) in zip(cases, ref):
            d32.append(sb.diff(sb.outputs(net, k, mt, t, b, False), r))
            d16.append(sb.diff(sb.outputs(net, k, mt, t, b, True), r))
        w = {
            "reference bf16 vs fp32": worst([d for _, d in ref]),
            "compiled fp32 vs reference fp32": worst(d32),
            "compiled bf16 vs reference fp32": worst(d16),
        }
        out[init] = w
        f = w["compiled fp32 vs reference fp32"]
        ok &= (
            f["states_rel"] < 1e-4
            and f["loss_rel"] < 1e-5
            and f["grad_rel"] < 1e-3
            and all(
                w["compiled bf16 vs reference fp32"][n] <= 1.5 * w["reference bf16 vs fp32"][n] + 1e-6
                for n in ("states_rel", "grad_rel", "loss_rel")
            )
        )
        del net, ref
        gc.collect()
        sb.cu and torch.cuda.empty_cache()
    return bool(ok), out


if not C["compile"]:
    print("compilation not selected, nothing to check")
    sys.exit(0)
try:
    ok, out = check()
except Exception:
    ok, out = False, {"error": traceback.format_exc()[-1500:]}
dump(
    OUT,
    {
        "at": now(),
        "device": sb.R["device"],
        "settings": C,
        "rule": "same tolerances as outputs/results/speed_bench.json",
        "passed": ok,
        "worst": out,
    },
)
print(json.dumps({"passed": ok, "worst": out}, indent=1), flush=True)
sys.exit(0 if ok else 1)
