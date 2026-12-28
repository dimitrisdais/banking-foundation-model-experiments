"""Test-scoring guard: labels of locked splits are readable only with BFM_FINAL_EVAL=1 and a valid lock file.

The lock file (outputs/LOCK.json) holds the hash of the final settings, the code and every saved test prediction.
Writing it ends model selection: `python -m egmbd.guard`. If a locked file changes afterwards, the guard refuses again.
"""

import hashlib
import json
import os
import sys
from datetime import datetime
from . import paths

LOCK = paths.LOCK


class TestScoringLocked(RuntimeError):
    __test__ = False


def _sha(p):
    return hashlib.sha256((paths.REPO / p).read_bytes()).hexdigest()


def write_lock(files, note=""):
    if LOCK.exists():
        raise RuntimeError(f"{LOCK} already exists; configurations are locked")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(
        json.dumps(
            {
                "locked_at": datetime.now().isoformat(timespec="seconds"),
                "note": note,
                "files": {str(f): _sha(f) for f in files},
            },
            indent=1,
        )
    )


def require_unlocked(what):
    if os.environ.get("BFM_FINAL_EVAL") != "1":
        raise TestScoringLocked(f"{what}: test scoring is off (BFM_FINAL_EVAL is not set)")
    if not LOCK.exists():
        raise TestScoringLocked(f"{what}: configurations are not locked ({LOCK} is missing)")
    bad = [
        f
        for f, h in json.loads(LOCK.read_text())["files"].items()
        if not (paths.REPO / f).exists() or _sha(f) != h
    ]
    if bad:
        raise TestScoringLocked(f"{what}: configurations changed after the lock: {bad}")


if __name__ == "__main__":
    preds = sorted(paths.RUNS.glob("*/pred_*.npy"))
    if not preds:
        sys.exit("nothing to lock: no saved predictions")
    code = sorted((paths.REPO / "src/egmbd").glob("*.py"))
    write_lock([paths.FINAL_SETTINGS.relative_to(paths.REPO), *(c.relative_to(paths.REPO) for c in code), *preds])
    print(f"locked {len(preds)} prediction files, the code and the final settings in {LOCK}")
