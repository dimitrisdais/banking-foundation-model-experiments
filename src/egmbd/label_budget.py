"""Does the value of pretraining change with the number of labels? Saved predictions only, no model runs.

Uses the bootstrap draws of evaluate.py for both budgets, so the change between budgets is paired as well.
"""

import json
import numpy as np
from . import paths
from .evaluate import CHUNK, S, singles
from .guard import require_unlocked
from .metrics import Rank, boot_weights
from .rows import load_labels, load_rows
from .util import dump

METHODS = {"FT": S["FT"], "RI": S["RI"], "F": S["F"]}
PAIRS = (("FT", "RI"), ("FT", "F"), ("RI", "F"))
BUDGETS = {"10%": "B0.1", "100%": "B1"}


def main(B=1000, seed=7):
    require_unlocked("label budgets on the test split")
    y = load_labels("test").any4.to_numpy(float)
    client = load_rows("test").client_id.to_numpy()
    rank = {
        (b, m): [Rank(y, np.load(paths.RUNS / r / "pred_test.npy").astype(float)) for r in singles(t)[name]]
        for b, t in BUDGETS.items()
        for m, name in METHODS.items()
    }
    ap = lambda w=None: {k: [h(w, tops=())["ap"] for h in v] for k, v in rank.items()}
    point = ap()
    draws = [ap(w) for i in range(-(-B // CHUNK)) for w in boot_weights(client, CHUNK, [seed, i])]
    ci = lambda f: [float(f(point)), *map(float, np.percentile([f(d) for d in draws], [2.5, 97.5]))]
    diff = lambda b, p, q: lambda d: np.mean(d[b, p]) - np.mean(d[b, q])
    o = {"metric": "average precision, new product, locked test", "budgets": {}, "change_10%_minus_100%": {}}
    for b in BUDGETS:
        o["budgets"][b] = {
            "scores": {
                name: {"mean": ci(lambda d: np.mean(d[b, m])), "per_seed": point[b, m]} for m, name in METHODS.items()
            },
            "differences": {
                f"{METHODS[p]} | {METHODS[q]}": {
                    "mean": ci(diff(b, p, q)),
                    "per_seed": [u - v for u, v in zip(point[b, p], point[b, q])],
                }
                for p, q in PAIRS
            },
        }
    for p, q in PAIRS:
        o["change_10%_minus_100%"][f"{METHODS[p]} | {METHODS[q]}"] = ci(
            lambda d: diff("10%", p, q)(d) - diff("100%", p, q)(d)
        )
    dump(paths.REPORTS / "label_budget.json", o)
    print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
