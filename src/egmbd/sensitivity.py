"""What Task B differences can the test detect? Uses validation predictions only, before the test is unlocked.

SE of a paired difference is taken from the client bootstrap on validation and scaled by sqrt(validation positives / expected test positives).
The expected count of test positives comes from the published planning numbers (524 before exclusions), not from test labels.
MDE = 2.8 x SE: detected with 80% power at two-sided 5%. Test rows repeat clients over three months, which the scaling ignores.
"""

import numpy as np
from . import paths
from .evaluate import PAIRS, boot, load_preds
from .rows import load_labels, load_rows
from .util import dump


def main(B=1000, exp_pos=524):
    r = load_rows("val")
    y = load_labels("val").any4.to_numpy(float)
    out = {}
    for t in ("B1", "B0.1"):
        P, _ = load_preds(t, "val")
        b = boot("B", y, P, r.client_id, B, PAIRS, seed=11)
        f = np.sqrt(y.sum() / exp_pos)
        out[t] = {
            "scale": f,
            "pairs": {
                p: {
                    k: {
                        "val_diff": v[k]["value"],
                        "val_se": v[k]["se"],
                        "test_se": v[k]["se"] * f,
                        "mde80": 2.8 * v[k]["se"] * f,
                    }
                    for k in ("ap", "auc")
                }
                for p, v in b["pairs"].items()
            },
        }
        print(t)
        [
            print(
                f"  {p:90s} AP mde {v['ap']['mde80']:.4f} (val diff {v['ap']['val_diff']:+.4f})  AUC mde {v['auc']['mde80']:.4f}"
            )
            for p, v in out[t]["pairs"].items()
        ]
    dump(paths.REPORTS / "sensitivity_task_b.json", out)


if __name__ == "__main__":
    main()
