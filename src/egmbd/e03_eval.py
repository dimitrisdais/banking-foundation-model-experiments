"""E03 analysis of saved zero-shot scores on fold 0. Eligible-only (kind not yet seen by the client) is the main view.

Also reported: full population, and the rule 'eligible or not' alone, which shows how much of the full-population AUC comes from exclusion.
x activity = score times (events in the activity window + 1). Paired client bootstrap; macro means weight every kind equally.
--period final needs the lock.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from eventgpt.evaluation.probe import FIRST_KINDS
from . import paths
from .guard import require_unlocked
from .metrics import Rank
from .util import dump

BOOTED = ("EventGPT", "EventGPT x activity", "markov", "markov_recent", "markov_activity", "activity")
D = {}


def scores(z, j):
    act = z["base_activity"][:, j].astype(float)
    m = [z[k][:, j].astype(float) for k in ("aligned_s42", "aligned_s43")]
    s = {"EventGPT": m, "EventGPT x activity": [x * (act + 1) for x in m]} | {
        k[5:]: [z[k][:, j].astype(float)] for k in z if k.startswith("base_") and k != "base_activity"
    }
    s["activity"] = [act]
    return s


def one(j):
    z, inv, C, B, seed = D["z"], D["inv"], D["C"], D["B"], D["seed"]
    y = z["pos"][:, j]
    el = ~z["seen"][:, j]
    S = scores(z, j)
    r = {
        "positives": int(y.sum()),
        "eligible_rows": int(el.sum()),
        "excluded_share_of_negatives": float((~el & ~y).sum() / (~y).sum()),
        "base_rate_eligible": float(y[el].mean()),
    }
    av = lambda g, w=None: np.mean([[h(w, tops=(0.01,))[k] for k in ("auc", "ap", "r@0.01")] for h in g], 0)
    f = {m: [Rank(y[el], s[el]) for s in v] for m, v in S.items()}
    r["eligible"] = {m: av(g).tolist() for m, g in f.items()}
    lo = lambda s: np.where(el, s, -1.0)  # upstream convention: seen kinds rank last
    r["full"] = {m: av([Rank(y, lo(s)) for s in v]).tolist() for m, v in S.items()}
    r["full"]["rule only"] = av([Rank(y, el.astype(float))]).tolist()
    keep = [m for m in BOOTED if m in f]
    rng = np.random.default_rng(seed)
    ie = inv[el]
    bs = np.empty((B, len(keep), 3))
    for b in range(B):
        w = rng.multinomial(C, np.full(C, 1.0 / C))[ie].astype(float)
        bs[b] = (
            [av(f[m], w) for m in keep] if (w * y[el]).sum() else np.nan
        )  # same client draws for all kinds and methods
    return j, r, keep, bs


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--period", choices=["dev", "final"], required=True)
    a.add_argument("--boot", type=int, default=300)
    a.add_argument("--procs", type=int, default=5)
    a.add_argument("--min-pos", type=int, default=20)
    a = a.parse_args()
    if a.period == "final":
        require_unlocked("E03 on Oct-Dec 2022")
    d = paths.DER / "zero_shot"
    f = np.load(d / f"{a.period}.npz")
    z = {k: f[k] for k in f.files}
    rows = pd.read_parquet(d / f"{a.period}_rows.parquet")
    kinds = [tuple(k) for k in json.loads((d / "kinds.json").read_text())["kinds"]]
    assert not (z["pos"] & z["seen"]).any(), "a first occurrence cannot be already seen"
    _, inv = np.unique(rows.client_id.to_numpy(), return_inverse=True)
    D.update(z=z, inv=inv, C=inv.max() + 1, B=a.boot, seed=7)
    J = [j for j in range(len(kinds)) if z["pos"][:, j].sum() >= a.min_pos]
    out = {
        "period": a.period,
        "rows": len(rows),
        "clients": int(inv.max() + 1),
        "kinds_scored": len(J),
        "metrics": ["auc", "ap", "r@0.01"],
        "kinds": {},
    }
    X = {}
    with ProcessPoolExecutor(a.procs, mp_context=get_context("fork")) as ex:  # forked workers share the arrays
        for j, r, keep, bs in ex.map(one, J, chunksize=1):
            out["kinds"]["%d/%d" % kinds[j]] = r
            X[j] = bs
    pub = [j for j in J if kinds[j] in set(map(tuple, FIRST_KINDS))]
    q = lambda v, x: [float(x), *map(float, np.nanpercentile(v, [2.5, 97.5]))]
    for name, js in (
        ("published five", pub),
        ("all kinds", J),
        ("not published", [j for j in J if j not in pub]),
    ):
        if not js:
            continue
        P = np.array([[out["kinds"]["%d/%d" % kinds[j]]["eligible"][m] for m in keep] for j in js]).mean(0)
        A = np.mean([X[j] for j in js], 0)
        g = {
            "n_kinds": len(js),
            "eligible": {
                m: {k: q(A[:, i, c], P[i, c]) for c, k in enumerate(out["metrics"])}
                for i, m in enumerate(keep)
            },
            "diff_vs_EventGPT": {},
        }
        for ref in ("EventGPT", "EventGPT x activity"):
            i0 = keep.index(ref)
            g["diff_vs_EventGPT"][ref] = {
                m: {k: q(A[:, i0, c] - A[:, i, c], P[i0, c] - P[i, c]) for c, k in enumerate(out["metrics"])}
                for i, m in enumerate(keep)
                if m != ref
            }
        g["full"] = {
            m: np.mean([out["kinds"]["%d/%d" % kinds[j]]["full"][m] for j in js], 0).tolist()
            for m in out["kinds"]["%d/%d" % kinds[js[0]]]["full"]
        }
        g["excluded_share_of_negatives"] = float(
            np.mean([out["kinds"]["%d/%d" % kinds[j]]["excluded_share_of_negatives"] for j in js])
        )
        g["kinds_where_EventGPT_x_activity_beats_all_controls_auc"] = int(
            sum(
                max(r["eligible"][m][0] for m in keep if not m.startswith("EventGPT"))
                < r["eligible"]["EventGPT x activity"][0]
                for r in (out["kinds"]["%d/%d" % kinds[j]] for j in js)
            )
        )
        out[name] = g
        print(f"\n== {name} ({len(js)} kinds), eligible rows only")
        print(
            pd.DataFrame(
                {m: {k: "%.4f [%.4f, %.4f]" % tuple(v[k]) for k in v} for m, v in g["eligible"].items()}
            ).T.to_string()
        )
        print(
            "full population AUC:",
            {m: round(v[0], 3) for m, v in g["full"].items()},
            "| negatives removed by the rule:",
            round(g["excluded_share_of_negatives"], 3),
        )
        for ref, v in g["diff_vs_EventGPT"].items():
            print(ref, "minus", {m: "%+.3f [%+.3f, %+.3f]" % tuple(x["auc"]) for m, x in v.items()})
    dump(paths.REPORTS / f"e03_{a.period}.json", out)


if __name__ == "__main__":
    main()
