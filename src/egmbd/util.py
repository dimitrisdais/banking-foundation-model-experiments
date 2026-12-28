import json
import os
from datetime import datetime
from pathlib import Path


def device():
    """GPU if there is one. Automatic mixed precision (BF16) is used on the GPU only."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def now():
    return datetime.now().isoformat(timespec="seconds")


def dump(p, o):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(o, indent=1, default=float))
    os.replace(t, p)


def prefetch(fn, items, depth=8, workers=4):
    """Ordered results of fn(item), computed by a few threads ahead of the consumer."""
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque

    with ThreadPoolExecutor(workers) as ex:
        q = deque()
        it = iter(items)
        for i in it:
            q.append(ex.submit(fn, i))
            if len(q) >= depth:
                break
        while q:
            r = q.popleft().result()
            n = next(it, None)
            if n is not None:
                q.append(ex.submit(fn, n))
            yield r


def mem_gb():
    if not os.path.exists("/proc/meminfo"):
        return None  # not Linux
    m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    return round((m["MemTotal"] - m["MemAvailable"]) / 1e6, 1)
