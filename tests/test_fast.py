"""The faster history encoder equals upstream at every real event: states, losses and gradients (CPU float32, no dropout)."""

import pytest
import torch
import torch.nn.functional as F
from egmbd import fast
from egmbd.finetune import Net, make_backbone
from egmbd.rows import load_rows
from egmbd.seqs import Seqs


@pytest.mark.data
@pytest.mark.parametrize("init", ["pre", "rand"])
@pytest.mark.parametrize("block", [64, 700])
def test_equal_states_losses_gradients(init, block):
    r = load_rows("val")
    r = r.iloc[[*range(5), *r.index[r.n_hist == 0][:2], *r.n_hist.nlargest(2).index]].reset_index(drop=True)
    x, n = Seqs(r, block).batch(range(len(r)))
    fast.check_windows(x)
    net = Net(make_backbone("trx-oot-s42", init, 0)).eval()
    torch.nn.init.normal_(net.head.weight, std=0.02)
    out = []
    for k in ("masked", "causal"):
        net.kernel = k
        net.zero_grad()
        h, ev = (
            fast.history(net.model, x, x != 0) if k == "causal" else net.model.history(x, key_mask=x != 0)[:2]
        )
        z = net(x, n)
        (
            F.binary_cross_entropy_with_logits(z, torch.arange(len(x)) % 2 * 1.0)
            + F.l1_loss(z, torch.ones(len(x)))
        ).backward()
        out.append(
            (
                torch.cat([h[i, ev[i, :m]] for i, m in enumerate(n)]).detach(),
                z.detach(),
                torch.cat(
                    [
                        (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                        for p in net.parameters()
                    ]
                ),
            )
        )
    (h0, z0, g0), (h1, z1, g1) = out
    assert (
        g0.norm() > 0
        and (h0 - h1).abs().max() < 1e-4
        and (z0 - z1).abs().max() < 1e-4
        and (g0 - g1).norm() / g0.norm() < 1e-4
    )


def test_rejects_multi_client_windows():
    with pytest.raises(ValueError):
        fast.check_windows(torch.tensor([[1, 2, 1, 2]]))
