"""E08: frozen EventGPT + head at context lengths 256-2,048 tokens. Same head config and seeds; paired against 2,048. Subgroups by tokens available."""

import argparse
import numpy as np
from . import paths
from .evaluate import boot
from .guard import require_unlocked
from .metrics import ap, mae
from .rows import load_labels, load_rows
from .seqs import Seqs
from .util import dump

BLOCKS = (256, 512, 1024, 2048)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=["val", "test"], default="val")
    a.add_argument("--boot", type=int, default=500)
    a = a.parse_args()
    if a.split == "test":
        require_unlocked("context study on test")
    rows, L = load_rows(a.split), load_labels(a.split)
    n = np.asarray(Seqs(rows, 2048).length)
    out = {
        "split": a.split,
        "rows": len(rows),
        "share_truncated": {
            b: float((n >= b).mean()) if b < 2048 else float((n >= 2047).mean()) for b in BLOCKS
        },
    }
    G = {
        "<=256": n <= 256,
        "257-512": (n > 256) & (n <= 512),
        "513-1024": (n > 512) & (n <= 1024),
        ">1024": n > 1024,
    }
    for t in ("A1", "B1", "B0.1"):
        y = L["count" if t[0] == "A" else "any4"].to_numpy(float)
        P = {
            str(b): [
                np.load(paths.RUNS / f"frozen_trx-oot-s4{2 + s}_b{b}_{t}_s{s}/pred_{a.split}.npy").astype(
                    float
                )
                for s in (0, 1)
            ]
            for b in BLOCKS
        }
        r = boot(t[0], y, P, rows.client_id.to_numpy(), a.boot, [("2048", str(b)) for b in BLOCKS[:-1]])
        f = (lambda y, p: mae(y, np.maximum(p, 0))) if t[0] == "A" else ap
        r["by_tokens"] = {
            g: {
                "rows": int(m.sum()),
                "positives": int(y[m].sum()) if t[0] == "B" else None,
                "score": {b: float(np.mean([f(y[m], p[m]) for p in v])) for b, v in P.items()},
            }
            for g, m in G.items()
            if m.sum() >= 50 and (t[0] == "A" or y[m].sum() >= 15)
        }
        k = "mae" if t[0] == "A" else "ap"
        out[t] = r
        print(
            t,
            k,
            {
                b: "%.4f [%.4f, %.4f]" % (v[k]["value"], v[k]["lo"], v[k]["hi"])
                for b, v in r["models"].items()
            },
        )
        print(
            {
                p: "%+.4f [%+.4f, %+.4f]" % (v[k]["value"], v[k]["lo"], v[k]["hi"])
                for p, v in r["pairs"].items()
            }
        )
        print(r["by_tokens"])
    dump(paths.REPORTS / f"context_{a.split}.json", out)


if __name__ == "__main__":
    main()
