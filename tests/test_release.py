"""The published numbers, the final settings and the runner agree with each other. No data needed."""

import csv
import json
import subprocess
import sys

import pytest

from egmbd import paths

RESULTS = paths.REPO / "reports/results"


def rows(path):
    with open(path) as f:
        return list(csv.reader(f))


def test_results_csv_and_figures_regenerate(tmp_path):
    subprocess.run([sys.executable, paths.REPO / "scripts/make_report_assets.py", "--out", tmp_path], check=True)
    assert rows(tmp_path / "results.csv") == rows(paths.REPO / "reports/results.csv")
    assert {p.name for p in (tmp_path / "figures").iterdir()} == {p.name for p in (paths.REPO / "reports/figures").glob("*.png")}


def test_published_results_hold_no_client_identifiers():
    for p in RESULTS.glob("*.json"):
        assert "client_id" not in p.read_text(), p.name


def run(*args):
    return subprocess.run([sys.executable, "scripts/reproduce.py", *args], cwd=paths.REPO, capture_output=True, text=True)


def test_locked_test_needs_explicit_flag():
    r = run("test")
    assert r.returncode != 0 and "--final" in r.stderr


def test_dry_run_covers_every_final_run():
    out = run("--dry-run", "finetune").stdout
    s = json.loads(paths.FINAL_SETTINGS.read_text())
    assert out.count("egmbd.finetune") == 12
    for init in ("pre", "rand"):
        for task in ("A1", "B1", "B0.1"):
            for seed in (0, 1):
                line = next(x for x in out.splitlines() if f"--run-id ft_{init}_{task}_s{seed} " in x)
                assert f"--lr {s['learning_rate'][f'{init}_{task}']} " in line


@pytest.mark.parametrize("name", ["downstream_test", "e03_final", "e04_final", "context_test", "generative_test"])
def test_headline_result_files_present(name):
    assert json.loads((RESULTS / f"{name}.json").read_text())
