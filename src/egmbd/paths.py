"""Locations and the frozen split definitions.

BFM_DATA     data, published weights and derived files (default: <repository>/data)
BFM_OUTPUTS  runs, checkpoints, logs and results (default: <repository>/outputs)
The published aggregates in reports/results are never written by the experiment code.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # needs an editable install: pip install -e .
DATA = Path(os.environ.get("BFM_DATA", REPO / "data")).resolve()
OUTPUTS = Path(os.environ.get("BFM_OUTPUTS", REPO / "outputs")).resolve()

RAW = DATA / "raw"  # downloaded archives
TABLES = DATA / "mbd-mini"  # extracted tables: detail/, targets/, client_split/
HUB = DATA / "weights"  # published EventGPT weights, one folder per variant
DER = DATA / "derived"  # everything computed from the tables
ROWS = DER / "rows"  # one row per client and target month; labels of locked splits are separate files
PT = DATA / "weights_pt"  # the same weights in the format of upstream's evaluation scripts
RUNS = OUTPUTS / "runs"  # one folder per run: settings, scores, predictions
CKPT = OUTPUTS / "checkpoints"  # fine-tuned weights and training states, next to the runs they belong to
REPORTS = OUTPUTS / "results"  # aggregated scores
LOCK = OUTPUTS / "LOCK.json"  # written once, before any test label is scored
FINAL_SETTINGS = REPO / "configs/final_runs.json"

TEST_FOLD = 0
TRAIN_FOLDS = (1, 2, 3, 4)
TRAIN_MONTHS = tuple(f"2022-{m:02d}" for m in range(2, 9))
VAL_MONTHS = ("2022-09",)
TEST_MONTHS = ("2022-10", "2022-11", "2022-12")
SPLITS = {
    "train": (TRAIN_FOLDS, TRAIN_MONTHS),
    "val": (TRAIN_FOLDS, VAL_MONTHS),
    "test": ((0,), TEST_MONTHS),
    "diag": ((0,), VAL_MONTHS),
}
LOCKED_SPLITS = ("test", "diag")
PRODUCTS = ["target_1", "target_2", "target_3", "target_4"]
