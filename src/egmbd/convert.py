"""Published safetensors folder -> the .pt layout upstream's probe, zero-shot and rollout load. No optimizer state exists, none is invented."""

import json
import sys
import torch
from eventgpt.hub import load_folder
from .paths import HUB, PT


def convert(v):
    model, vocab = load_folder(HUB / v)
    meta = json.loads((HUB / v / "config.json").read_text())
    out = PT / f"{v}.pt"
    out.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        {
            "arch": meta["arch"],
            "cfg": meta["cfg"],
            "model": model.state_dict(),
            "step": meta["step"],
            "vocab_sha256": meta["vocab_sha256"],
        },
        out,
    )
    return out


if __name__ == "__main__":
    for v in sys.argv[1:] or ["aligned-s42", "aligned-s43", "trx-oot-s42", "trx-oot-s43"]:
        print(convert(v))
