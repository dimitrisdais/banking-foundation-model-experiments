import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from egmbd.metrics import Rank, bootstrap, reg_metrics
from egmbd.finetune import label_subset, epoch_batches
import pandas as pd


def test_rank_matches_sklearn_with_ties_and_weights():
    r = np.random.default_rng(0)
    y = r.random(4000) < 0.03
    s = np.round(r.normal(size=4000) + y, 1)
    w = r.integers(0, 4, 4000)
    for ww in (None, w):
        m = Rank(y, s)(ww)
        assert abs(m["ap"] - average_precision_score(y, s, sample_weight=ww)) < 1e-9
        assert abs(m["auc"] - roc_auc_score(y, s, sample_weight=ww)) < 1e-9


def test_top_k_constant_scores_give_prevalence():
    y = np.zeros(1000)
    y[:20] = 1
    m = Rank(y, np.ones(1000))()
    assert abs(m["p@0.01"] - 0.02) < 1e-12 and abs(m["r@0.05"] - 0.05) < 1e-12


def test_paired_bootstrap_same_model_is_zero():
    r = np.random.default_rng(1)
    y = r.random(500) < 0.1
    s = r.random(500)
    c = np.repeat(np.arange(100), 5)
    _, two = bootstrap("B", y, {"a": s, "b": s.copy()}, c, 50, pairs=[("a", "b")])
    assert two[("a", "b")]["ap"] == [0, 0, 0]


def test_reg_clips_negative_predictions():
    assert reg_metrics([0, 2], [-5, 2])["mae"] == 0


def test_label_subset_and_batches():
    rows = pd.DataFrame({"client_id": np.repeat([f"c{i}" for i in range(100)], 7)})
    a, b = label_subset(rows, 0.1, 0), label_subset(rows, 0.1, 1)
    assert (
        len(a) == 70
        and rows.client_id[a].nunique() == 10
        and set(a) != set(b)
        and np.array_equal(a, label_subset(rows, 0.1, 0))
    )
    e = epoch_batches(a, np.arange(700), 8, np.random.default_rng(0))
    assert sorted(np.concatenate(e)) == sorted(a)
