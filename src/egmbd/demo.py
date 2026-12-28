"""Invented client histories for the quickstart, and a small wrapper that simulates a month from them.

No record comes from the dataset. The clients, dates and amounts are made up; only the code combinations are common ones,
because the model can read nothing else: MBD publishes integer codes without their meaning.
"""

import numpy as np
import pandas as pd
import torch
from eventgpt import api
from eventgpt.evaluation.probe import history_tokens, month_cut
from eventgpt.evaluation.rollout import pad, prefill, sample_month, tables

# (event_type, event_subtype): typical amount and the codes that usually come with this kind
KINDS = {
    (1, 12): (34_500, dict(dst_type11=306, dst_type12=26766)),
    (46, 40): (46_400, dict(dst_type11=780, dst_type12=21619)),
    (40, 52): (335, dict(dst_type11=1549, dst_type12=16067)),
    (49, 48): (6_500, dict(dst_type11=556, dst_type12=31980)),
    (11, 32): (6_100, dict(dst_type11=1569, dst_type12=7793)),
}
COMMON = dict(currency=11, src_type11=22, src_type12=47, src_type21=22508, src_type22=8, src_type31=347, src_type32=19)


def histories(seed=0):
    """Three invented clients, January to September 2022 (UTC timestamps, as in MBD)."""
    rng = np.random.default_rng(seed)
    plans = {
        "steady": {m: [(1, 12)] * 8 + [(46, 40)] * 3 + [(49, 48)] * 4 for m in range(1, 10)},
        "occasional": {m: [(1, 12)] * 2 for m in range(1, 10)},
        "fading": {m: [(1, 12)] * n + [(11, 32)] * (n // 2) for m, n in zip(range(1, 7), (10, 10, 8, 5, 3, 1))},
    }
    rows = []
    for client, months in plans.items():
        for month, kinds in months.items():
            for kind in kinds:
                amount, codes = KINDS[kind]
                when = pd.Timestamp(2022, month, int(rng.integers(1, 28)), int(rng.integers(6, 16)), int(rng.integers(60)))
                rows.append(
                    dict(client_id=client, event_time=when, amount=round(amount * rng.lognormal(0, 0.5), 2))
                    | dict(event_type=kind[0], event_subtype=kind[1])
                    | COMMON
                    | codes
                )
    return pd.DataFrame(rows).sort_values(["client_id", "event_time"], ignore_index=True)


def month_start(month):
    """UTC start of a Moscow month: '2022-10' gives 2022-09-30 21:00."""
    return pd.to_datetime(month_cut(pd.Series([month]))[0][0], unit="s")


@torch.no_grad()
def simulate_counts(model, vocab, trx, month, paths=32, cap=60, seed=0):
    """{client: sampled transaction counts in the month}. At most `cap` events per path."""
    dev = next(model.parameters()).device
    fold = api.stream(vocab, trx, geo_events=False)
    start, end = (int(x[0]) for x in month_cut(pd.Series([month])))
    clients = list(fold.index)
    first, last = fold.client_events[:-1], fold.client_events[1:]
    n = [int((fold.event_time[a:b] < start).sum()) for a, b in zip(first, last)]
    x, real = pad([history_tokens(fold, fold.index[c], k, 2048) for c, k in zip(clients, n)], dev)
    state, _ = prefill(model, x, real, cap)
    silence = torch.tensor([float(start - fold.event_time[a + k - 1]) for a, k in zip(first, n)], device=dev)
    r = sample_month(
        model,
        state.repeat(paths),
        tables(vocab, dev),
        silence.repeat_interleave(paths),
        torch.full((len(clients) * paths,), float(end - start), device=dev),
        cap,
        torch.Generator(device=dev).manual_seed(seed),
    )
    return dict(zip(clients, r["n_trx"].view(-1, paths).cpu().numpy()))
