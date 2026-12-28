"""Build results.csv and the figures from saved aggregate scores. Needs matplotlib only: no GPU, data or weights.

python scripts/make_report_assets.py                                              from the published results
python scripts/make_report_assets.py --results outputs/results --out outputs/report   from your own run
"""

import argparse
import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS = Path(__file__).resolve().parents[1] / "reports"
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("--results", type=Path, default=REPORTS / "results", help="folder with the JSON results")
a.add_argument("--out", type=Path, default=REPORTS, help="where results.csv and figures/ are written")
a = a.parse_args()
R, OUT = a.results, a.out
F = OUT / "figures"
F.mkdir(parents=True, exist_ok=True)
J = lambda n: json.loads((R / f"{n}.json").read_text())
BOX = dict(fc="white", ec="none", pad=1)
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
    }
)
D = {s: J(f"downstream_{s}") for s in ("val", "test", "diag")}
T = (
    ("A1", "mae", "Transactions next month"),
    ("B1", "ap", "New product, all labels"),
    ("B0.1", "ap", "New product, 10% of labels"),
)


def results():
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "source",
                "split",
                "task",
                "kind",
                "method",
                "compared_with",
                "metric",
                "value",
                "ci_low",
                "ci_high",
                "seed0",
                "seed1",
            ]
        )

        def block(src, split, task, b):
            for m, v in b["models"].items():
                for k, x in v.items():
                    if k != "per_seed":
                        w.writerow(
                            [
                                src,
                                split,
                                task,
                                "score",
                                m,
                                "",
                                k,
                                x["value"],
                                x["lo"],
                                x["hi"],
                                *[s[k] for s in v["per_seed"]],
                            ]
                        )
            for p, v in b["pairs"].items():
                for k, x in v.items():
                    w.writerow(
                        [
                            src,
                            split,
                            task,
                            "difference",
                            *p.split(" | "),
                            k,
                            x["value"],
                            x["lo"],
                            x["hi"],
                            "",
                            "",
                        ]
                    )

        for s, d in D.items():
            for t, _, _ in T:
                block("E05-E07", s, t, d[t])
            for p, x in d["A1"]["excluding_extreme_paired"].items():
                w.writerow(
                    [
                        "E05-E07",
                        s,
                        "A1 without extreme clients",
                        "difference",
                        *p.split(" | "),
                        "mae",
                        x["value"],
                        x["lo"],
                        x["hi"],
                        "",
                        "",
                    ]
                )
        for s in ("val", "test"):
            g = J(f"generative_{s}")
            block("E05 matched subset", s, "A1", g["random"])
            block("E05 matched subset", s, "A1 without extreme clients", g["excluding_extreme"])
            c = J(f"context_{s}")
            for t, _, _ in T:
                block("E08 context tokens", s, t, c[t])
        for p in ("dev", "final"):
            e = J(f"e02_{p}")["summary"]
            for seg, v in e.items():
                for k, x in v.items():
                    if isinstance(x, list):
                        w.writerow(
                            [
                                "E02",
                                p,
                                seg,
                                "difference" if k.startswith("diff") else "score",
                                k,
                                "",
                                "",
                                *x,
                                "",
                                "",
                            ]
                        )
            z = J(f"e03_{p}")
            for g in ("published five", "all kinds", "not published"):
                for m, v in z[g]["eligible"].items():
                    for k, x in v.items():
                        w.writerow(["E03 eligible only", p, g, "score", m, "", k, *x, "", ""])
                for ref, v in z[g]["diff_vs_EventGPT"].items():
                    for m, u in v.items():
                        for k, x in u.items():
                            w.writerow(["E03 eligible only", p, g, "difference", ref, m, k, *x, "", ""])
            for m, v in J(f"e04_{p}").items():
                if isinstance(v, dict) and "crps" in v:
                    for k, x in v.items():
                        w.writerow(["E04", p, "simulated month", "score", m, "", k, x, "", "", "", ""])
            for kind, v in J(f"e04_{p}_cases")["kinds"].items():
                for m, x in v["auc"].items():
                    w.writerow(["E04 rare kinds", p, kind, "score", m, "", "auc", *x, "", ""])
        v = J("e04_secondary")["inactive_month"]
        for m, x in v["scores"].items():
            for k in ("brier", "auc"):
                w.writerow(["E04 inactive month", "final", "inactive month", "score", m, "", k, *x[k], "", ""])
        for e, x in v["EventGPT_minus_Poisson"].items():
            for k, z in x.items():
                w.writerow(["E04 inactive month", "final", "inactive month", "difference", f"EventGPT, {e}", "Poisson, client's 90-day rate", k, *z, "", ""])
        for m, x in J("label_budget")["change_10%_minus_100%"].items():
            w.writerow(["E07 label budget", "test", "B0.1 minus B1", "change of difference", *m.split(" | "), "ap", *x, "", ""])


def dots(ax, y, v, c=BLUE, **k):
    ax.plot(v[1:], [y, y], color=c, lw=2, solid_capstyle="round", zorder=3)
    ax.plot(v[0], y, "o", ms=8, color=c, mec="white", mew=1.2, zorder=4, **k)


tri = lambda x: (x["value"], x["lo"], x["hi"])


def headline():
    P = [
        ("Fine-tuned EventGPT (FT) | Random init, same architecture (RI)", "Pretrained vs\nrandom start"),
        ("Fine-tuned EventGPT (FT) | Boosting, engineered (F)", "Fine-tuned EventGPT\nvs boosting"),
        ("Ensemble F + FT | Boosting, engineered (F)", "Boosting + EventGPT\nvs boosting alone"),
        ("Ensemble F + FT | Ensemble F + RI (control)", "Boosting + EventGPT vs\nboosting + random start"),
    ]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
    for a, (t, k, n) in zip(ax, T):
        for i, (p, _) in enumerate(P):
            v = tri(D["test"][t]["pairs"][p][k])
            v = tuple(-x for x in (v[0], v[2], v[1])) if k == "mae" else v
            dots(a, -i, v)
            a.annotate(
                f"{v[0]:+.3f}" if k == "mae" else f"{v[0]:+.4f}",
                (v[0], -i),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                bbox=BOX,
                zorder=5,
            )
        a.axvline(0, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        a.set_title(n)
        a.set_xlabel("MAE reduction" if k == "mae" else "AP gain")
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
        a.set_ylim(-3.5, 0.6)
    ax[0].set_yticks([-i for i in range(4)], [l for _, l in P])
    fig.suptitle(
        "Right of the dashed line favours the first-named method (locked test, 95% intervals)",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(F / "headline_differences.png", dpi=170)
    plt.close(fig)


def label_budget():
    b = J("label_budget")["budgets"]
    FT, RI, G = b["10%"]["scores"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    panels = (
        (ax[0], "scores", [(FT, "Pretrained, fine-tuned"), (RI, "Random start"), (G, "Boosting")], "{:.3f}"),
        (
            ax[1],
            "differences",
            [
                (f"{FT} | {RI}", "Pretrained minus\nrandom start"),
                (f"{FT} | {G}", "Pretrained minus\nboosting"),
                (f"{RI} | {G}", "Random start minus\nboosting"),
            ],
            "{:+.3f}",
        ),
    )
    for a, key, names, form in panels:
        for budget, c, dy in (("10%", ORANGE, 0.17), ("100%", BLUE, -0.17)):
            for i, (n, _) in enumerate(names):
                v = b[budget][key][n]
                y = -i + dy
                dots(a, y, v["mean"], c, label=f"{budget} of labels" if i == 0 else None)
                a.plot(v["per_seed"], [y - 0.11] * 2, "|", ms=8, mew=1.8, color=c, zorder=4)
                a.annotate(
                    form.format(v["mean"][0]),
                    (v["mean"][2], y),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                    bbox=BOX,
                )
        a.set_yticks([-i for i in range(3)], [l for _, l in names])
        a.set_ylim(-2.55, 0.55)
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
    ax[0].set_xlim(0, 0.062)
    ax[0].axvline(J("downstream_test")["positives"] / J("downstream_test")["rows"], color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax[0].annotate("random ranking", (0.0086, -2.48), xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=INK2)
    ax[0].set_xlabel("Average precision (higher is better)")
    ax[0].set_title("Scores")
    ax[1].axvline(0, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax[1].set_xlabel("Difference in average precision")
    ax[1].set_title("Paired differences on the same clients")
    ax[1].set_xlim(-0.014, 0.025)
    ax[1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle(
        "New-product prediction with few and all labels (locked test; dots: mean of two seeds with 95% interval; ticks: each seed)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(F / "label_budget.png", dpi=170)
    plt.close(fig)


def first_use():
    M = [
        ("EventGPT x activity", "EventGPT x activity"),
        ("EventGPT", "EventGPT"),
        ("markov_activity", "Recent Markov x activity"),
        ("activity", "Activity only"),
        ("markov_recent", "Recent Markov"),
        ("markov", "Markov"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.1))
    for p, c, dy, l in (
        ("dev", ORANGE, 0.13, "Feb-Sep 2022 (development, 65 kinds)"),
        ("final", BLUE, -0.13, "Oct-Dec 2022 (locked test, 58 kinds)"),
    ):
        e = J(f"e03_{p}")["all kinds"]["eligible"]
        for i, (m, _) in enumerate(M):
            v = e[m]["auc"]
            dots(ax, -i + dy, v, c, label=l if i == 0 else None)
            if p == "final":
                ax.annotate(
                    f"{v[0]:.3f}",
                    (v[2], -i + dy),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                )
    ax.set_yticks([-i for i in range(6)], [n for _, n in M])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Mean ROC-AUC, clients who have not used the kind before")
    ax.set_title("Zero-shot prediction of first-time transaction kinds")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(F / "first_use.png", dpi=170)
    plt.close(fig)


def context():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    B = ("256", "512", "1024", "2048")
    for a, (t, k, n) in zip(ax, T):
        for s, c, dx, l in (
            ("val", ORANGE, -0.06, "Validation (Sep 2022)"),
            ("test", BLUE, 0.06, "Locked test (Oct-Dec 2022)"),
        ):
            m = J(f"context_{s}")[t]["models"]
            v = [tri(m[b][k]) for b in B]
            x = [i + dx for i in range(4)]
            a.plot(x, [z[0] for z in v], color=c, lw=2, marker="o", ms=7, mec="white", label=l, zorder=4)
            for i, z in zip(x, v):
                a.plot([i, i], z[1:], color=c, lw=1.2, alpha=0.6, zorder=3)
        a.set_xticks(range(4), ["256", "512", "1,024", "2,048"])
        a.tick_params(axis="y", labelcolor=INK2, length=0)
        a.grid(axis="x", visible=False)
        a.set_title(n)
        a.set_xlabel("Tokens of history")
        a.set_ylabel("MAE (lower is better)" if k == "mae" else "AP (higher is better)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper right", ncol=2, fontsize=9)
    fig.suptitle(
        "Frozen EventGPT with shorter and longer histories (95% intervals)", x=0.01, ha="left", fontsize=12
    )
    fig.tight_layout()
    fig.savefig(F / "history_length.png", dpi=170)
    plt.close(fig)


def simulation():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    e = J("e04_final")
    a = ax[0]
    a.plot([0, 1], [0, 1], color=INK2, lw=1.5, ls=(0, (6, 4)))
    r = J("e04_secondary")["inactive_month"]["reliability"]
    for m, c, l in (
        ("EventGPT, calculated approximation limited to 0-1", BLUE, "EventGPT simulation (approximation, 0-1)"),
        ("Poisson, client's 90-day rate, exact probability", ORANGE, "Poisson, 90-day rate (exact)"),
    ):
        a.plot([x[0] for x in r[m]], [x[1] for x in r[m]], "-o", color=c, lw=2, ms=8, mec="white", label=l)
    a.legend(frameon=False, loc="upper left", fontsize=9)
    a.annotate("dashed: perfect calibration", (0.98, 0.03), fontsize=9, color=INK2, ha="right")
    a.set_xlabel("Predicted probability of no transactions")
    a.set_ylabel("Observed share")
    a.set_title("Inactive next month: predicted and observed")
    a.tick_params(axis="y", labelcolor=INK2)
    a = ax[1]
    M = (
        ("EventGPT", "EventGPT simulation"),
        ("Poisson, client's 90-day rate", "Poisson, 90-day rate"),
        ("Client's last 6 months", "Client's last 6 months"),
    )
    for i, (m, _) in enumerate(M):
        for k, c, dy, l in (
            ("cover80", BLUE, 0.16, "80% interval"),
            ("cover50", ORANGE, -0.16, "50% interval"),
        ):
            v = 100 * e[m][k]
            a.barh(-i + dy, v, 0.28, color=c, label=l if i == 0 else None, zorder=3)
            a.annotate(
                f"{v:.0f}%",
                (v, -i + dy),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                bbox=BOX,
                zorder=5,
            )
    for q in (50, 80):
        a.axvline(q, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=2)
        a.annotate(
            f"target {q}%", (q, 0.5), xytext=(3, 0), textcoords="offset points", fontsize=8.5, color=INK2
        )
    a.set_yticks([0, -1, -2], [n for _, n in M])
    a.set_ylim(-2.95, 0.7)
    a.set_xlim(0, 100)
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Months inside the interval (%)")
    a.set_title("Coverage of the count intervals")
    a.legend(facecolor="white", edgecolor="none", framealpha=1, loc="lower right", fontsize=9, ncol=2)
    fig.suptitle("Simulated months, locked test, 2,000 client-months", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(F / "simulation.png", dpi=170)
    plt.close(fig)


results()
headline()
label_budget()
first_use()
context()
simulation()
print(sum(1 for _ in open(OUT / "results.csv")), "result lines;", sorted(p.name for p in F.glob("*.png")))
