"""Kill -9 a short run after its first saved evaluation, resume it, and compare with an uninterrupted run. Uses the speed settings of the final runs.

python scripts/compute/recovery_check.py        (GPU, about 5 minutes; writes outputs/results/recovery_check.json)
"""

import json
import shutil
import subprocess
import sys
import time
from egmbd import paths
from egmbd.util import dump

c = json.loads(paths.FINAL_SETTINGS.read_text())["speed"]


def cmd(i):
    return [
        sys.executable,
        "-u",
        "-m",
        "egmbd.finetune",
        "--run-id",
        i,
        "--task",
        "B",
        "--frac",
        "0.1",
        "--init",
        "pre",
        "--lr",
        "3e-5",
        "--epochs",
        "1",
        "--max-steps",
        "240",
        "--evals",
        "4",
        "--warmup",
        "20",
        "--head-steps",
        "10",
        "--val-frac",
        "0.05",
        "--no-test-preds",
        "--kernel",
        c["kernel"],
        "--micro-tokens",
        str(c["micro_tokens"]),
    ] + ["--compile"] * c["compile"]


for i in ("recovery_whole", "recovery_whole2", "recovery_killed"):
    for d in (paths.RUNS / i, paths.CKPT / i):
        shutil.rmtree(d, ignore_errors=True)
subprocess.run(cmd("recovery_whole"), check=True)
subprocess.run(cmd("recovery_whole2"), check=True)
p = subprocess.Popen(cmd("recovery_killed"))
m = paths.RUNS / "recovery_killed/metrics.json"
while not m.exists() and p.poll() is None:
    time.sleep(0.5)
time.sleep(3)
early = p.poll()
p.kill()
p.wait()
q = subprocess.run(cmd("recovery_killed"), capture_output=True, text=True, check=True)
print(q.stdout)
h = {
    i: json.loads((paths.RUNS / i / "metrics.json").read_text())["hist"]
    for i in ("recovery_whole", "recovery_whole2", "recovery_killed")
}
f = lambda a, b: max(abs(x["ap"] - y["ap"]) for x, y in zip(h[a], h[b]))
r = {
    "settings": c,
    "killed_while_running": early is None,
    "resumed_from_checkpoint": "resumed at step" in q.stdout,
    "ap": {i: [e["ap"] for e in v] for i, v in h.items()},
    "max_ap_diff_killed": f("recovery_whole", "recovery_killed"),
    "max_ap_diff_repeat": f("recovery_whole", "recovery_whole2"),
    "steps": [len(v) for v in h.values()],
}
dump(paths.REPORTS / "recovery_check.json", r)
print(json.dumps(r, indent=1))
sys.exit(0 if r["killed_while_running"] and r["resumed_from_checkpoint"] and len(set(r["steps"])) == 1 else 1)
