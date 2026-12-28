"""Append one resource sample every 30 s to outputs/monitor/<date>.csv. Linux, standard library only. A lock keeps it to one instance.

nohup python3 scripts/compute/monitor.py >/dev/null 2>&1 &      stops by itself after 7 days, or: kill $(cat outputs/monitor/pid)
GPU columns stay empty without nvidia-smi; the job column stays empty without Slurm.
"""

import csv
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "outputs/monitor"
D.mkdir(parents=True, exist_ok=True)
L = open(D / "lock", "w")
try:
    fcntl.flock(L, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("already running")
(D / "pid").write_text(str(os.getpid()))
Q = "utilization.gpu,power.draw,temperature.gpu,clocks.sm,clocks_event_reasons.active"


def cpu():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    return sum(v), v[3] + v[4]


def swap():
    return sum(int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpin ", "pswpout ")))


c0, s0, end = cpu(), swap(), time.time() + 7 * 86400
while time.time() < end:
    time.sleep(30)
    try:
        g = [
            x.strip()
            for x in subprocess.run(
                ["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout.split(",")
        ]
    except Exception:
        g = [""] * 5
    m = {l.split(":")[0]: int(l.split()[1]) / 1048576 for l in open("/proc/meminfo")}
    c1, s1 = cpu(), swap()
    try:
        job = (
            subprocess.run(
                ["squeue", "-h", "-t", "R", "--me", "-o", "%i:%j"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            .stdout.strip()
            .replace("\n", " ")
        )
    except Exception:
        job = ""
    f = D / f"{time.strftime('%Y-%m-%d')}.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(
                [
                    "time",
                    "job",
                    "gpu_util_pct",
                    "gpu_power_w",
                    "gpu_temp_c",
                    "gpu_sm_mhz",
                    "gpu_clock_reasons",
                    "cpu_busy_pct",
                    "load1",
                    "mem_used_gib",
                    "mem_available_gib",
                    "swapped_pages",
                ]
            )
        w.writerow(
            [
                time.strftime("%Y-%m-%dT%H:%M:%S"),
                job,
                *g[:5],
                round(100 * (1 - (c1[1] - c0[1]) / max(1, c1[0] - c0[0])), 1),
                os.getloadavg()[0],
                round(m["MemTotal"] - m["MemAvailable"], 1),
                round(m["MemAvailable"], 1),
                s1 - s0,
            ]
        )
    c0, s0 = c1, s1
