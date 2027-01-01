"""Task 18 weighted conformal: quantile rule, no future errors in the pool, end-to-end run."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.features import Calendar
from src.experiments.conformal import conformal_q
from src.experiments.weighted_conformal import (
    holm,
    intervals,
    main,
    named_shocks,
    weighted_q,
)
from src.validation.splitters import label_published

CFG = load_config()
CAL = Calendar.from_cfg(CFG)


@pytest.mark.parametrize("alpha", [0.5, 0.2, 0.1, 0.05])
def test_equal_weights_match_split_conformal(alpha):
    r = np.random.default_rng(0).gamma(2, 300, size=57)
    assert weighted_q(r, np.ones_like(r), alpha) == conformal_q(r, alpha)


def test_too_few_points_is_infinite():
    assert weighted_q(np.array([1.0, 2.0]), np.ones(2), 0.1) == float("inf")
    assert weighted_q(np.array([]), np.array([]), 0.1) == float("inf")


def test_recent_errors_weigh_more():
    old, new = np.full(100, 100.0), np.full(5, 1000.0)
    r = np.concatenate([old, new])
    age = np.concatenate([np.full(100, 10.0), np.full(5, 1.0)])
    assert weighted_q(r, np.ones_like(r), 0.1) == 100.0
    assert weighted_q(r, 0.8 ** age, 0.1) == 1000.0


def _fake_preds(seasons=None, n_d=7, seed=1):
    seasons = range(2000, 2016) if seasons is None else seasons
    rng = np.random.default_rng(seed)
    rows, order = [], 0
    for y in seasons:
        for s in ("Maha", "Yala"):
            order += 1
            for d in range(n_d):
                yt = 4000 + rng.normal(0, 400)
                rows.append({"district": f"D{d}", "season": s, "season_year": y,
                             "season_order": order, "y_true": yt,
                             "y_pred": yt + rng.normal(0, 300)})
    return pd.DataFrame(rows)


def test_pool_uses_only_earlier_published_errors():
    p = _fake_preds()
    lead = 4
    out = intervals(p, CAL, lead)
    pub = label_published(p, CAL)
    for (s, y, o), g in out.groupby(["season", "season_year", "season_order"]):
        fdate = CAL.forecast_date(s, y, lead)
        expect = int(((p.season_order < o) & (pub <= fdate)).sum())
        assert g.n_pool.iloc[0] == expect
    # the season just before is never in the pool (its label is not yet published)
    last = out[out.season_order == out.season_order.max()].n_pool.iloc[0]
    assert last <= 7 * (p.season_order.max() - 2)


def test_named_shocks_from_config():
    assert named_shocks(CFG) == {("Maha", 2021), ("Yala", 2022), ("Maha", 2022), ("Maha", 2010)}


def test_holm_monotone():
    adj = holm(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_end_to_end(tmp_path):
    inp = tmp_path / "in" / "preds"
    inp.mkdir(parents=True)
    base = _fake_preds(range(1998, 2025))
    for lead in (12, 8, 4):
        for m in ("random_forest", "baseline_last5"):
            fw = base.assign(splitter="forward", lead_weeks=lead, model=m, seed=42)
            fw.to_parquet(inp / f"unmasked_L{lead}__{m}__seed42.parquet")
            sc = base.assign(q_standard_0_1=800.0).rename(columns={"q_standard_0_1":
                                                                   "q_standard_0.1"})
            sc.to_parquet(inp / f"conformal_unmasked_L{lead}__{m}__seed42.parquet")
    out = tmp_path / "out"
    main(tmp_path / "in", out)
    t = pd.read_csv(out / "wcp_coverage.csv")
    assert set(t.method) >= {"split_standard", "weighted_pooled", "weighted_mondrian"}
    assert t.coverage.between(0, 1).all()
    prim = pd.read_csv(out / "wcp_primary_mcnemar.csv")
    assert len(prim) == 3 and prim.p_holm.between(0, 1).all()
