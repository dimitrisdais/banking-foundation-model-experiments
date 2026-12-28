"""Faster, equivalent history encoder for single-client windows, and optional per-block torch.compile. Upstream code is not modified.

Upstream builds a dense per-client mask for the history decoder. Every window here is one client that starts with its only [USR], so the mask is the
plain causal triangle, except that slot 0 (events before [USR], always empty) is hidden. Dropping slot 0 allows is_causal=True without a mask.
Padding follows the last real event, so causal attention never lets a real event see it. Empty event slots also skip the event encoder.
"""

import torch


def check_windows(x, usr=1):
    """Raise unless every row starts with its only [USR]; called on CPU batches."""
    if not (bool((x[:, 0] == usr).all()) and bool(((x == usr).sum(1) == 1).all())):
        raise ValueError("fast encoder needs single-client windows that start with [USR]")
    return x


def history(model, x, key_mask):
    """Same as model.history(x, key_mask)[:2] at every occupied event; empty slots are zero."""
    c = model.cfg
    assert c.packed and c.rope and c.n_experts == 1 and model.profile_proj is None
    event, client, _, n_ev = model.segmenter(x, key_mask)
    pk = model.packer(event, n_ev, key_mask)
    enc = pk.masks()[0]
    occ = pk.filled.any(1).nonzero().squeeze(1)
    xp = pk.pack(model.drop(model.tok_emb(x)))[occ]
    enc = enc[occ]
    for blk in model.event_blocks:
        xp = blk(xp, enc)
    w = pk.filled[occ].unsqueeze(-1).to(xp.dtype)
    m = (model.ln_event(xp) * w).sum(1) / w.sum(1)
    ev = m.new_zeros(pk.b * n_ev, m.size(-1)).index_copy(0, occ, m).view(pk.b, n_ev, -1)
    b = x.size(0)
    ev_client = torch.zeros(b, n_ev, dtype=torch.long, device=x.device).scatter_(1, event, client)
    ar = torch.arange(n_ev, device=x.device).expand(b, -1)
    start = torch.zeros_like(ev_client, dtype=torch.bool)
    start[:, 1:] = ev_client[:, 1:] != ev_client[:, :-1]
    first = torch.cummax(torch.where(start, ar, torch.zeros_like(ar)), 1).values
    pos = model.time_positions(
        x, event, n_ev, first, model.dt_seconds, (ar - first).clamp(max=c.max_events - 1)
    )[:, 1:]
    h = ev[:, 1:]
    for blk in model.hist_blocks:
        h = blk(h, None, pos=pos)
    h = model.ln_hist(h)
    h = h * pk.filled.any(1).view(b, n_ev)[:, 1:].unsqueeze(-1).to(h.dtype)
    return torch.cat([h.new_zeros(b, 1, h.size(-1)), h], 1), event


def can_compile(device):
    """Try torch.compile on a tiny function. It needs a C compiler and the Python headers (python3-dev on Debian and Ubuntu)."""
    try:
        torch.compile(lambda t: t.sin() + 1)(torch.ones(8, device=device))
        return True
    except Exception as e:
        print(
            f"torch.compile is not available here ({type(e).__name__}); training continues without it, about 20% slower."
            " Installing a C compiler and the Python headers (python3-dev) usually fixes this.",
            flush=True,
        )
        return False


def compile_blocks(model):
    """Compile each transformer block in place with dynamic shapes; parameter names stay the same. Returns False if compiling is not possible."""
    if not can_compile(next(model.parameters()).device):
        return False
    for b in [*model.event_blocks, *model.hist_blocks]:
        b.compile(dynamic=True)
    return True
