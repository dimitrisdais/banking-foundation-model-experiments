"""Cutoff boundaries, count targets, guard, sequence construction, conversion parity.

The first tests use synthetic events. Tests marked `data` need the prepared dataset; they read training and validation labels only.
"""

import os
import numpy as np
import pandas as pd
import pytest
import torch
import duckdb
from eventgpt import api
from eventgpt.data.vocab import Vocab
from eventgpt.evaluation.probe import month_cut
from eventgpt.hub import load_folder
from egmbd import guard, paths, rows as R
from egmbd.seqs import Seqs

HUB = paths.HUB


def mk(times, cid="a"):
    n = len(times)
    return pd.DataFrame(
        {
            "client_id": [cid] * n,
            "event_time": pd.to_datetime(times),
            "amount": 10.0,
            "event_type": 48,
            "event_subtype": 31,
            "currency": 11,
            **{
                c: 1
                for c in [
                    "src_type11",
                    "src_type12",
                    "dst_type11",
                    "dst_type12",
                    "src_type21",
                    "src_type22",
                    "src_type31",
                    "src_type32",
                ]
            },
        }
    )


def fold_of(times):
    f = api.stream(Vocab.load(HUB / "trx-oot-s42"), mk(times), None, geo_events=False)
    n = np.diff(f.client_events)
    f.ev_client = np.repeat(np.arange(len(n)), n)
    f.key = f.ev_client.astype(np.int64) * R.BIG + f.event_time
    f.trx_cum = np.r_[0, np.cumsum(f.is_trx)]
    return f


def test_month_cut_is_moscow_midnight():
    a, b = month_cut(pd.Series(["2022-10-31", "2022-02-28"]))
    assert pd.to_datetime(a[0], unit="s") == pd.Timestamp("2022-09-30 21:00:00") and pd.to_datetime(
        b[0], unit="s"
    ) == pd.Timestamp("2022-10-31 21:00:00")
    assert pd.to_datetime(a[1], unit="s") == pd.Timestamp("2022-01-31 21:00:00")


def test_boundary_events():
    f = fold_of(
        [
            "2022-09-01 12:00:00",
            "2022-09-30 20:59:59",
            "2022-09-30 21:00:00",
            "2022-09-30 23:59:59",
            "2022-10-31 20:59:59",
            "2022-10-31 21:00:00",
        ]
    )
    c0, c1 = month_cut(pd.Series(["2022-10"]))
    e0, e1 = R.events_before(f, [0], c0), R.events_before(f, [0], c1)
    assert f.trx_cum[e0][0] == 2  # only events up to 20:59:59 are history
    assert (
        f.trx_cum[e1][0] - f.trx_cum[e0][0] == 3
    )  # 21:00:00, 23:59:59 and 31 Oct 20:59:59 belong to October


def test_history_ignores_future_events():
    past = ["2022-09-01 12:00:00", "2022-09-30 20:59:59"]
    a, b = fold_of(past), fold_of(past + ["2022-09-30 21:00:00", "2022-12-01 00:00:00"])
    c = int(month_cut(pd.Series(["2022-10"]))[0][0])
    out = []
    for f in (a, b):
        cuts = pd.DataFrame({"client_id": ["a"], "cut": [pd.to_datetime(c, unit="s")]})
        out.append(api.sequences(f, cuts, 2048, False, np.array([2]))[0][0])
    assert np.array_equal(out[0], out[1])


def test_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "LOCK", tmp_path / "LOCK.json")
    monkeypatch.delenv("BFM_FINAL_EVAL", raising=False)
    for s in paths.LOCKED_SPLITS:
        with pytest.raises(guard.TestScoringLocked):
            R.load_labels(s)
    monkeypatch.setenv("BFM_FINAL_EVAL", "1")
    with pytest.raises(guard.TestScoringLocked):
        R.load_labels("test")  # switch alone is not enough
    f = tmp_path / "c.json"
    f.write_text("{}")
    guard.write_lock([f])
    guard.require_unlocked("x")
    f.write_text('{"a":1}')
    with pytest.raises(guard.TestScoringLocked):
        guard.require_unlocked("x")  # changed after the lock


@pytest.mark.data
def test_locked_rows_hold_no_labels():
    for s in paths.LOCKED_SPLITS:
        assert not set(R.LABELS) & set(R.load_rows(s).columns)


@pytest.mark.data
def test_split_isolation():
    assert set(R.load_rows("train").fold) == {1, 2, 3, 4} == set(R.load_rows("val").fold)
    assert set(R.load_rows("test").fold) == {0}
    assert not set(R.load_rows("train").mon) & set(R.load_rows("val").mon) and "2023-01" not in set(
        R.load_rows("test").mon
    )


@pytest.mark.data
def test_counts_match_raw_table():
    r = (
        R.load_rows("val")
        .merge(R.load_labels("val"), on=["client_id", "mon"])
        .query("fold==1")
        .sample(300, random_state=0)
    )
    raw = (
        duckdb.sql(
            f"select client_id, count(*) n from read_parquet('{os.environ['MBD_ROOT']}/detail/trx/fold=1/*.parquet') where event_time >= '2022-08-31 21:00:00' and event_time < '2022-09-30 21:00:00' group by 1"
        )
        .df()
        .set_index("client_id")["n"]
    )
    assert (r["count"].to_numpy() == raw.reindex(r.client_id).fillna(0).to_numpy()).all()


@pytest.mark.data
def test_real_sequences_end_before_cut_and_fit_block():
    t = R.load_rows("train").sample(400, random_state=1).reset_index(drop=True)
    for block in (256, 2048):
        s = Seqs(t, block)
        f = {k: R.get_fold(k) for k in (1, 2, 3, 4)}
        for i in range(len(t)):
            q = s.one(i)
            assert len(q) == s.length[i] or (len(q) <= block and s.length[i] == block)
            assert q[0] == 1 and q[-2] == 2
            starts = np.flatnonzero(q == 2)
            assert len(starts) <= t.n_hist[i] + 1
            if t.n_hist[i] > 0:
                ff = f[t.fold[i]]
                e = ff.client_events[t.client_idx[i]] + t.n_hist[i]
                assert ff.event_time[e - 1] < t.cut[i] and (
                    e == ff.client_events[t.client_idx[i] + 1] or ff.event_time[e] >= t.cut[i]
                )
            else:
                assert len(q) == 3 and q[-1] == ff_top(s)


def ff_top(s):
    return next(iter(s.F.values())).vocab.id("dt=140")


@pytest.mark.data
@pytest.mark.parametrize("v", ["aligned-s42", "trx-oot-s42", "trx-oot-s43"])
def test_conversion_parity(v):
    from eventgpt.models.flat import load_checkpoint

    a, vocab = load_folder(HUB / v)
    b = load_checkpoint(str(paths.PT / f"{v}.pt")).eval()
    x, _ = Seqs(R.load_rows("train").query("n_hist>30").head(4), 512, a.cfg.aligned).batch(range(4))
    with torch.no_grad():
        ha, hb = a.history(x, x != 0)[0], b.history(x, x != 0)[0]
        la, lb = a(x)[0], b(x)[0]
    assert torch.isfinite(la).all() and torch.equal(ha, hb) and torch.equal(la, lb)
    assert a.dt_seconds.abs().sum() > 0 and a.kind_lut.sum() > 0


@pytest.mark.data
def test_batch_padding_does_not_change_state():
    m, _ = load_folder(HUB / "trx-oot-s42")
    s = Seqs(R.load_rows("train").query("n_hist>5").head(6), 512)
    x, L = s.batch(range(6))
    with torch.no_grad():
        h = m.hidden(x, key_mask=x != 0)[torch.arange(6), L - 1]
        for i in range(6):
            q, l = s.batch([i])
            assert torch.allclose(m.hidden(q, key_mask=q != 0)[0, -1], h[i], atol=2e-4)
