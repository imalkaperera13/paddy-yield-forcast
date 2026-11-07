"""The serving feature table must equal the Step 6 unmasked table on every labelled row, and
must not contain forecast dates the saved series do not cover. Skips without the data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import REPO_ROOT, load_config
from src.data.features import Calendar
from src.serving.features import OUT, data_end

PROC = REPO_ROOT / "data" / "processed"
KEY = ["district", "season", "season_year", "lead_weeks"]


def test_data_end_is_the_earliest_series_end():
    rain = pd.DataFrame({"pentad_end": pd.to_datetime(["2026-10-01"])})
    modis = pd.DataFrame({"end": pd.to_datetime(["2026-09-30"])})
    era5 = pd.DataFrame({"date": pd.to_datetime(["2026-10-06"])})
    assert data_end(rain, modis, era5) == pd.Timestamp("2026-09-30")


@pytest.fixture(scope="module")
def serving():
    if not OUT.exists():
        pytest.skip("serving_features.parquet not built")
    return pd.read_parquet(OUT)


def test_labelled_rows_equal_step6_unmasked_table(serving):
    u_path = PROC / "master_unmasked_7d.parquet"
    if not u_path.exists():
        pytest.skip("master_unmasked_7d.parquet not present")
    u = pd.read_parquet(u_path)
    groups = json.loads((PROC / "feature_list.json").read_text(encoding="utf-8"))["groups"]
    feats = [c for g in groups.values() for c in g]
    j = u[KEY + feats + ["yield_kg_ha"]].merge(serving, on=KEY, suffixes=("_u", "_s"),
                                               how="left", validate="one_to_one")
    assert len(j) == len(u) == serving.yield_kg_ha.notna().sum()
    for c in feats + ["yield_kg_ha"]:
        assert np.allclose(j[f"{c}_u"].astype(float), j[f"{c}_s"].astype(float),
                           equal_nan=True, atol=1e-6), c


def test_no_forecast_date_after_data_end(serving):
    cal = Calendar.from_cfg(load_config())
    end = pd.Timestamp(serving.data_end.iloc[0])
    for r in serving.itertuples():
        assert cal.forecast_date(r.season, r.season_year, r.lead_weeks) <= end
        assert pd.Timestamp(r.forecast_date) <= end


def test_one_row_per_key(serving):
    assert not serving.duplicated(KEY).any()
    assert set(serving.lead_weeks) == {12, 8, 4}
