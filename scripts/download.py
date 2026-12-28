"""Download MBD-mini and the EventGPT weights at the pinned revisions, check them and extract the tables.

python scripts/download.py            everything: 1.9 GB of archives (2.1 GB extracted) and 0.4 GB of weights
python scripts/download.py --weights  only the weights, enough for the notebook

Files go to $BFM_DATA (default: data/). Nothing is uploaded; no account is needed.
"""

import argparse
import hashlib
import tarfile

from huggingface_hub import hf_hub_download, snapshot_download

from egmbd import paths

WEIGHTS = ("deburky/EventGPT", "b83680d268102fb539815582372671f7cd1f243f")
DATASET = ("ai-lab/MBD-mini", "4b0d5b4c0b014e02af6c2e6b7b27851e6fb0d5c3")
VARIANTS = ("trx-oot-s42", "trx-oot-s43", "aligned-s42", "aligned-s43")
ARCHIVES = {
    "client_split": "79b5127764f00cf2db755709b89ad93c3dcd9192d6dcce8bd7d792ea92787f3e",
    "targets": "6e9130a14ea0adeb4924f76a77430f0d57a376030410166679eb9f31864ccb0b",
    "detail": "3f5cba0deb0ace86a7c5dd76ffc39f3320c0920b01ee2e034bdf92c1835f7e11",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def weights():
    snapshot_download(WEIGHTS[0], revision=WEIGHTS[1], local_dir=paths.HUB, allow_patterns=[f"{v}/*" for v in VARIANTS])
    print("weights:", ", ".join(VARIANTS), "in", paths.HUB)


def dataset():
    for name, expected in ARCHIVES.items():
        if (paths.TABLES / name).exists():
            print(name, "already extracted")
            continue
        f = hf_hub_download(DATASET[0], f"{name}.tar.gz", repo_type="dataset", revision=DATASET[1], local_dir=paths.RAW)
        if sha256(f) != expected:
            raise SystemExit(f"{f}: checksum does not match the version used in this study")
        part = paths.TABLES / f"{name}.partial"
        with tarfile.open(f) as t:
            t.extractall(part, filter="data")  # refuses links and paths outside the target folder
        (part / name).rename(paths.TABLES / name)
        part.rmdir()
        print(name, "checked and extracted")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--weights", action="store_true", help="only the model weights")
    a = a.parse_args()
    weights()
    if not a.weights:
        dataset()
