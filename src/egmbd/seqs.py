"""Token sequences per row: upstream history_tokens plus the probe's 'now' event, batched with padding."""

import numpy as np
import torch
from eventgpt.evaluation.probe import history_tokens
from .rows import get_fold

TOP = 1e12


class Seqs:
    """Builds [USR] profile events... [EVT] dt=<gap to cut>. A row without any event before its cut is [USR][EVT] dt=top."""

    def __init__(self, rows, block=2048, aligned=False, now=True):
        self.fold = rows["fold"].to_numpy()
        self.ci = rows["client_idx"].to_numpy()
        self.n = rows["n_hist"].to_numpy()
        self.block, self.aligned, self.now = block, aligned, now
        cut = rows["cut"].to_numpy()
        self.gap = np.zeros(len(rows), np.int64)
        self.length = np.zeros(len(rows), np.int64)
        self.F = {int(k): get_fold(int(k)) for k in np.unique(self.fold)}
        for k, f in self.F.items():
            m = np.flatnonzero(self.fold == k)
            a = f.client_events[self.ci[m]]
            e = a + self.n[m]
            last = f.event_time[np.maximum(e - 1, 0)]
            g = np.where(self.n[m] > 0, np.maximum(cut[m] - last, 0), TOP).astype(np.float64)
            self.gap[m] = f.vocab.dt_tokens(g)
            self.evt = f.vocab.id("[EVT]")
            ends = np.array(
                [
                    f.event_start[x] if x < f.client_events[c + 1] else f.end_of_client(c)
                    for x, c in zip(e, self.ci[m])
                ]
            )
            self.length[m] = np.minimum(ends - (f.event_start[a] - 1) + 2 * now, block)

    def __len__(self):
        return len(self.n)

    def one(self, i):
        f = self.F[int(self.fold[i])]
        now = np.array([self.evt, self.gap[i]]) if self.now else None
        if self.n[i] == 0:
            s = np.array([1], np.int64)
            return np.r_[s, now] if self.now else s
        return history_tokens(f, int(self.ci[i]), int(self.n[i]), self.block, now, self.aligned)

    def batch(self, idx):
        s = [self.one(i) for i in idx]
        L = np.array([len(x) for x in s])
        x = np.zeros((len(s), L.max()), np.int64)
        for r, q in enumerate(s):
            x[r, : len(q)] = q
        return torch.from_numpy(x), torch.from_numpy(L)

    def token_batches(self, order, max_tokens, max_rows=256):
        """Consecutive groups of `order` (sorted by length) under a padded-token budget."""
        out, cur, mx = [], [], 0
        for i in order:
            m = max(mx, int(self.length[i]))
            if cur and ((len(cur) + 1) * m > max_tokens or len(cur) >= max_rows):
                out.append(np.array(cur))
                cur, m = [], int(self.length[i])
            cur.append(i)
            mx = m
        if cur:
            out.append(np.array(cur))
        return out
