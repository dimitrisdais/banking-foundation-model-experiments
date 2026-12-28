"""Run the study stage by stage, on any Linux machine. No scheduler is needed.

python scripts/reproduce.py --list                 stages, steps and the time each took
python scripts/reproduce.py --dry-run all          print every command, run nothing
python scripts/reproduce.py smoke                  short check after `prepare`; validation data only
python scripts/reproduce.py prepare baselines ...  run stages in order
python scripts/reproduce.py baselines --only gbm_eng   one step; independent steps can run side by side

Finished steps leave a marker in outputs/steps and are skipped next time; training resumes from its last checkpoint.
Each step logs to outputs/logs. The stage `test` scores the locked test period. It runs only with --final, after `lock`.
"""

import argparse
import json
import os
import subprocess
import sys
import time

from egmbd import paths

F = json.loads(paths.FINAL_SETTINGS.read_text())
TRX = ("trx-oot-s42", "trx-oot-s43")
ALIGNED = ("aligned-s42", "aligned-s43")
GEN = paths.DER / "gen"
PT = paths.PT
REPRO = paths.OUTPUTS / "reproduction"


def m(module, *args):
    return [sys.executable, "-u", "-m", module, *map(str, args)]


def finetune(init, task, seed):
    s, c = F["schedule"][task], F["shared"]
    args = ["--run-id", f"ft_{init}_{task}_s{seed}", "--task", task[0], "--frac", task[1:], "--init", init]
    args += ["--seed", seed, "--variant", F["seeds"][str(seed)], "--lr", F["learning_rate"][f"{init}_{task}"]]
    args += ["--epochs", s["epochs"], "--warmup", s["warmup"], "--evals", c["validation_passes"], "--patience", c["patience"]]
    args += ["--bs", c["batch_size"], "--block", c["tokens"], "--head-lr", c["head_lr"], "--wd", c["weight_decay"]]
    args += ["--head-steps", c["head_only_steps"], "--kernel", F["speed"]["kernel"], "--micro-tokens", F["speed"]["micro_tokens"]]
    return m("egmbd.finetune", *args, *(["--compile"] if F["speed"]["compile"] else []))


def stages():
    """{stage: (about, needs GPU, [(step, token stream, command)])}"""
    S = {}
    S["prepare"] = ("token streams, rows, engineered features (CPU)", False, [
        ("tokens_aligned", "aligned", m("eventgpt.data.mbd", "--test-fold", 0)),
        ("tokens_trx", "trx", m("eventgpt.data.mbd", "--test-fold", 0, "--no-geo")),
        ("rows", "trx", m("egmbd.rows")),
        ("features", "trx", m("egmbd.features")),
        ("token_counts", "trx", m("egmbd.tokcounts")),
        ("convert_weights", "trx", m("egmbd.convert")),
    ])
    S["baselines"] = ("simple rules and boosting (CPU, about 1.2 h on 14 threads)", False, [
        ("simple", "trx", m("egmbd.simple")),
        *((f"gbm_{i}", "trx", m("egmbd.gbm", "--inputs", i)) for i in ("eng", "tok", "eng+pcatok")),
    ])
    S["embed"] = ("frozen EventGPT states and heads on them (GPU, about 0.5 h)", True, [
        *((f"embed_{v}", "trx", m("egmbd.embed", "--variant", v)) for v in TRX),
        *((f"frozen_{v}", "trx", m("egmbd.heads", "--variant", v)) for v in TRX),
    ])
    S["boost_embeddings"] = ("boosting on EventGPT states (CPU, about 2.4 h with two processes of 7 threads)", False, [
        (f"gbm_{i}{tag}", "trx", m("egmbd.gbm", "--inputs", i, "--variant", v, "--tag", tag))
        for v, tag in zip(TRX, ("", "_s43"))
        for i in ("emb", "emb+tok", "eng+pcaemb")
    ])
    S["finetune"] = ("12 final runs, pretrained and random start (GPU, 14.2 h)", True, [
        (f"ft_{i}_{t}_s{s}", "trx", finetune(i, t, s)) for s in (0, 1) for t in ("B1", "A1", "B0.1") for i in ("pre", "rand")
    ])
    sim = ["--k", F["simulation"]["paths"], "--cap", F["simulation"]["event_cap"], "--batch", F["simulation"]["batch"]]
    S["simulate"] = ("simulated months for the count forecast (GPU, 3.0 h)", True, [
        ("subsets", "trx", m("egmbd.subsets")),
        *(
            (f"gen_{s}_{v}", "trx", m("egmbd.gen", "--variant", v, *sim, "--rows", GEN / f"{s}_subset.parquet", "--out", GEN / f"{s}_{v}.npz"))
            for v in TRX
            for s in ("val", "test")
        ),
    ])
    S["context"] = ("shorter histories: 256, 512 and 1,024 tokens (GPU, 0.7 h)", True, [
        step
        for v in TRX
        for b in (256, 512, 1024)
        for step in (
            (f"embed_{v}_b{b}", "trx", m("egmbd.embed", "--variant", v, "--block", b)),
            (f"frozen_{v}_b{b}", "trx", m("egmbd.heads", "--variant", v, "--block", b, "--config-from", f"frozen_{v}_b2048")),
        )
    ])
    S["development"] = ("next event, first-time kinds and simulation on February-September 2022 (GPU, 1.0 h)", True, [
        ("e03_dev", "aligned", m("egmbd.zs", "--period", "dev", "--check")),
        ("e03_eval_dev", "aligned", m("egmbd.e03_eval", "--period", "dev")),
        ("e02_dev", "aligned", m("egmbd.nextevent", "--period", "dev")),
        ("e04_dev", "aligned", m("egmbd.sim", "--period", "dev", "--n", 2000)),
        ("e04_dev_cases", "aligned", m("egmbd.sim", "--period", "dev", "--cases", 100)),
    ])
    S["published"] = ("scores published with the released weights (GPU, 2.2 h)", True, [
        *((f"probe_{v}", "aligned", m("eventgpt.evaluation.probe", PT / f"{v}.pt", "--now", "--out", REPRO / v)) for v in ALIGNED),
        *(
            (f"zero_shot_{v}", "aligned", m("eventgpt.evaluation.zero_shot", PT / f"{v}.pt", "--probe-dir", REPRO / v, "--save-scores", "--out", REPRO / v / "zero_shot.csv"))
            for v in ALIGNED
        ),
        *((f"next_event_{v}", "aligned", m("eventgpt.baselines.next_event", REPRO / v / "zero_shot_scores.parquet")) for v in ALIGNED),
        *((f"probe_{v}", "trx", m("eventgpt.evaluation.probe", PT / f"{v}.pt", "--now", "--out", REPRO / v)) for v in TRX),
    ])
    S["validate"] = ("scores on validation, September 2022 (CPU)", False, [
        ("evaluate_val", "trx", m("egmbd.evaluate", "--split", "val")),
        ("forecast_val", "trx", m("egmbd.subset_eval", "--split", "val")),
        ("context_val", "trx", m("egmbd.context_eval", "--split", "val")),
        ("sensitivity", "trx", m("egmbd.sensitivity")),
    ])
    S["lock"] = ("fix settings, code and predictions before any test label is read", False, [("lock", "trx", m("egmbd.guard"))])
    S["test"] = ("locked test, October-December 2022; needs --final (GPU, about 0.7 h)", True, [
        ("evaluate_test", "trx", m("egmbd.evaluate", "--split", "test")),
        ("label_budget", "trx", m("egmbd.label_budget")),
        ("evaluate_diag", "trx", m("egmbd.evaluate", "--split", "diag")),
        ("forecast_test", "trx", m("egmbd.subset_eval", "--split", "test")),
        ("context_test", "trx", m("egmbd.context_eval", "--split", "test")),
        ("e03_final", "aligned", m("egmbd.zs", "--period", "final")),
        ("e03_eval_final", "aligned", m("egmbd.e03_eval", "--period", "final")),
        ("e02_final", "aligned", m("egmbd.nextevent", "--period", "final")),
        ("e04_final", "aligned", m("egmbd.sim", "--period", "final", "--n", 2000)),
        ("e04_final_cases", "aligned", m("egmbd.sim", "--period", "final", "--cases", 100)),
        ("e04_secondary", "aligned", m("egmbd.sim_secondary")),
    ])
    S["report"] = ("results.csv and figures from the new results (CPU)", False, [
        ("report", "trx", [sys.executable, str(paths.REPO / "scripts/make_report_assets.py"), "--results", str(paths.REPORTS), "--out", str(paths.OUTPUTS / "report")]),
    ])
    return S


ORDER = list(stages())


def smoke():
    base = ["--task", "B", "--frac", "0.1", "--lr", "3e-5", "--epochs", 1, "--max-steps", 6, "--evals", 1, "--warmup", 2]
    base += ["--bs", 8, "--block", 256, "--head-steps", 1, "--val-frac", "0.005", "--no-test-preds", "--kernel", "causal"]
    return [(f"smoke_{i}", "trx", m("egmbd.finetune", "--run-id", f"smoke_{i}", "--init", i, *base)) for i in ("pre", "rand")]


def run(step, stream, cmd, final):
    done = paths.OUTPUTS / "steps" / f"{step}.ok"
    if done.exists():
        print(f"{step}: already done")
        return
    log = paths.OUTPUTS / "logs" / f"{step}.log"
    for d in (done, log):
        d.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("MBD_ROOT", "MBD_OUT", "BFM_FINAL_EVAL")}
    env |= {"BFM_STREAM": stream, "MBD_ROOT": str(paths.TABLES), "MBD_OUT": str(paths.DATA / f"tokens_{stream}")}
    if final:
        env["BFM_FINAL_EVAL"] = "1"
    t = time.time()
    print(f"{step}: started, log {log}", flush=True)
    with open(log, "a") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=paths.REPO).returncode
    if rc:  # 75: stopped by SIGTERM after saving its state; run the same command again to resume
        print(f"{step}: {'interrupted, state saved' if rc == 75 else 'failed'} (exit code {rc})", flush=True)
        sys.exit(rc)
    done.write_text(f"{time.time() - t:.0f}\n")
    print(f"{step}: done in {time.time() - t:.0f} s", flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("stages", nargs="*", choices=["all", "smoke", *ORDER, []], metavar="stage")
    a.add_argument("--list", action="store_true")
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--only", nargs="+", default=[], metavar="step", help="only these steps, e.g. to run independent steps side by side")
    a.add_argument("--final", action="store_true", help="allow scoring of the locked test period")
    a = a.parse_args()
    S = stages()
    if a.list or not a.stages:
        for n, (about, _, steps) in S.items():
            print(f"{n:17s} {len(steps):2d} steps  {about}")
        print(f"{'smoke':17s}  2 steps  tiny training runs on validation data, for checking an installation")
        return
    names = ORDER if "all" in a.stages else a.stages
    if "test" in names and not (a.final or a.dry_run):
        sys.exit("stage 'test' scores the locked test period: add --final when model selection is finished")
    plan = [(n, *x) for n in names for x in (smoke() if n == "smoke" else S[n][2])]
    if unknown := set(a.only) - {x[1] for x in plan}:
        sys.exit(f"no such step in {', '.join(names)}: {', '.join(sorted(unknown))}")
    for n, step, stream, cmd in plan:
        if not a.only or step in a.only:
            if a.dry_run:
                print(f"[{n}] BFM_STREAM={stream} python {' '.join(cmd[1:])}")
            else:
                run(step, stream, cmd, final=a.final and n in ("test", "report"))


if __name__ == "__main__":
    main()
