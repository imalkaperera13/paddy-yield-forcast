"""API tests. They run on a SYNTHETIC fixture (fake districts, fake features, a tiny model
fitted on fake numbers) so CI needs neither the real models nor the git-ignored data. Nothing
here is a result. One extra test runs on the real served artifacts when they are present."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from app.api import ROOT, Settings, create_app

LEADS = (12, 8, 4)
FEATS = ["f1", "f2"]


def _synthetic(tmp_path, with_models=True):
    rng = np.random.default_rng(0)
    rows = []
    for d, code in (("SYNTHETIC_A", "XX01"), ("SYNTHETIC_B", "XX02")):
        for season in ("Maha", "Yala"):
            for y in range(2015, 2021):
                for lead in LEADS:
                    hy = y + (season == "Maha")
                    rows.append({
                        "district": d, "adm2_pcode": code, "season": season, "season_year": y,
                        "lead_weeks": lead, "harvest_year": hy,
                        "season_order": 2 * hy + (season == "Yala"),
                        "season_label": f"{y} {season} (SYNTHETIC)",
                        "forecast_date": pd.Timestamp(f"{hy}-03-01"),
                        "data_end": pd.Timestamp("2021-01-01"),
                        "f1": rng.normal(), "f2": rng.normal() if lead < 12 else np.nan,
                        "y_last5_same": 4000 + rng.normal(0, 100),
                        "yield_kg_ha": np.nan if y == 2020 else 4000 + rng.normal(0, 300)})
    feats = pd.DataFrame(rows)
    fp = tmp_path / "serving_features.parquet"
    feats.to_parquet(fp, index=False)

    mdir = tmp_path / "models"
    mdir.mkdir()
    if with_models:
        import sklearn
        man = {"model": "random_forest", "feature_source": "SYNTHETIC", "code_commit": "test",
               "versions": {"sklearn": sklearn.__version__}, "leads": {}}
        lab = feats[feats.yield_kg_ha.notna()]
        for lead in LEADS:
            t = lab[lab.lead_weeks == lead]
            X = t[FEATS].assign(is_maha=(t.season == "Maha").astype(float))
            m = make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestRegressor(n_estimators=10, random_state=0))
            m.fit(X, t.yield_kg_ha)
            joblib.dump(m, mdir / f"rf_lead{lead}.joblib")
            man["leads"][str(lead)] = {
                "file": f"rf_lead{lead}.joblib", "features": FEATS + ["is_maha"],
                "train_harvest_years": [int(t.harvest_year.min()), int(t.harvest_year.max())],
                "conformal": {"alpha": 0.1, "method": "split conformal, Mondrian by season",
                              "q_kg_ha": {"Maha": 500.0, "Yala": 400.0},
                              "n_calibration": {"Maha": 6, "Yala": 6},
                              "calibration_harvest_years": [2018, 2019, 2020]}}
        (mdir / "serving_manifest.json").write_text(json.dumps(man))

    tdir = tmp_path / "tables"
    tdir.mkdir()
    pd.DataFrame([{"season": "Maha", "year": 2017, "shock_type": "SYNTHETIC shock",
                   "anom_pct": -30.0}]).to_csv(tdir / "shock_season_list.csv", index=False)
    pd.DataFrame([{"mask": "unmasked", "lead": L, "model": m, "rmse_mean": 600.0 + i,
                   "rmse_std": 1.0, "mae_mean": 450.0, "r2_mean": 0.5, "n_rows": 10,
                   "n_seeds": 5} for L in LEADS for i, m in
                  enumerate(["baseline_last5", "random_forest"])]).to_csv(
        tdir / "masked_model_comparison.csv", index=False)
    pd.DataFrame([{"mask": "unmasked", "lead": L, "model": "random_forest",
                   "rank_biserial_r": 0.01, "p_holm": 1.0, "share_better": 0.5}
                  for L in LEADS]).to_csv(tdir / "masked_wilcoxon_vs_baseline.csv", index=False)
    return Settings(models_dir=mdir, features_path=fp, tables_dir=tdir)


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(_synthetic(tmp_path)))


def _req(**kw):
    return {"district": "SYNTHETIC_A", "season": "Maha", "weeks_before_harvest": 8} | kw


# ---------------------------------------------------------------- happy path and schema
def test_health(client):
    h = client.get("/health").json()
    assert h["models_loaded"] == [4, 8, 12]
    assert h["features_rows"] > 0
    assert set(h) >= {"status", "data_end", "problems", "tables_loaded"}


def test_districts_schema(client):
    r = client.get("/districts")
    assert r.status_code == 200
    body = r.json()
    assert body["leads"] == [12, 8, 4]
    d = {x["district"]: x for x in body["districts"]}
    assert set(d) == {"SYNTHETIC_A", "SYNTHETIC_B"}
    assert d["SYNTHETIC_A"]["season_years"]["Maha"] == list(range(2015, 2021))
    assert {"season": "Yala", "season_year": 2020} in [
        {k: v for k, v in u.items() if k != "season_label"}
        for u in d["SYNTHETIC_A"]["unpublished_seasons"]]


def test_predict_schema(client):
    r = client.post("/predict", json=_req(season_year=2018))
    assert r.status_code == 200
    b = r.json()
    for k in ("point_forecast_kg_ha", "interval", "baseline_kg_ha", "shock_warning",
              "observed_yield_kg_ha", "in_training_data", "forecast_date", "model", "notes"):
        assert k in b
    assert b["interval"]["level"] == pytest.approx(0.9)
    assert set(b["shock_warning"]) == {"flag", "reason"}
    assert b["weeks_before_harvest"] == 8 and b["season_year"] == 2018


@pytest.mark.parametrize("lead", LEADS)
def test_interval_contains_point_for_every_row(client, lead):
    for d in ("SYNTHETIC_A", "SYNTHETIC_B"):
        for season in ("Maha", "Yala"):
            for y in range(2015, 2021):
                b = client.post("/predict", json={"district": d, "season": season,
                                                  "weeks_before_harvest": lead,
                                                  "season_year": y}).json()
                i = b["interval"]
                assert i["lower_kg_ha"] <= b["point_forecast_kg_ha"] <= i["upper_kg_ha"]
                assert i["lower_kg_ha"] >= 0


def test_mondrian_half_width_by_season(client):
    m = client.post("/predict", json=_req(season="Maha", season_year=2018)).json()
    y = client.post("/predict", json=_req(season="Yala", season_year=2018)).json()
    assert m["interval"]["half_width_kg_ha"] == 500.0
    assert y["interval"]["half_width_kg_ha"] == 400.0


def test_default_season_is_latest_and_unpublished(client):
    b = client.post("/predict", json=_req()).json()
    assert b["season_year"] == 2020
    assert b["observed_yield_kg_ha"] is None and b["in_training_data"] is False
    assert any("forecast" in n for n in b["notes"])


def test_labelled_season_is_flagged_in_sample(client):
    b = client.post("/predict", json=_req(season_year=2016)).json()
    assert b["observed_yield_kg_ha"] is not None and b["in_training_data"] is True


def test_district_name_is_case_insensitive(client):
    assert client.post("/predict", json=_req(district="synthetic_a")).status_code == 200


def test_shock_flag(client):
    assert client.post("/predict", json=_req(season_year=2017)).json()["shock_warning"]["flag"]
    assert not client.post("/predict", json=_req(season_year=2018)).json()["shock_warning"][
        "flag"]


def test_evaluation_headline(client):
    e = client.get("/evaluation").json()
    assert len(e["accuracy"]) == 6 and len(e["vs_baseline"]) == 3
    assert "does not significantly beat" in e["headline"]


# ---------------------------------------------------------------- bad input
@pytest.mark.parametrize("body", [
    _req(weeks_before_harvest=6),
    _req(weeks_before_harvest="eight"),
    _req(season="Spring"),
    _req(season_year=1999),
    {"district": "SYNTHETIC_A", "season": "Maha"},
    {},
])
def test_bad_input_is_422(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_unknown_district_is_404(client):
    r = client.post("/predict", json=_req(district="ATLANTIS"))
    assert r.status_code == 404 and "unknown district" in r.json()["detail"]


def test_unavailable_season_year_is_404(client):
    assert client.post("/predict", json=_req(season_year=2030)).status_code == 404


def test_missing_models_is_503(tmp_path):
    c = TestClient(create_app(_synthetic(tmp_path, with_models=False)))
    assert c.post("/predict", json=_req()).status_code == 503
    h = c.get("/health").json()
    assert h["status"] == "degraded" and any("serving models missing" in p
                                             for p in h["problems"])


def test_missing_features_is_503(tmp_path):
    s = _synthetic(tmp_path)
    s.features_path = tmp_path / "nope.parquet"
    c = TestClient(create_app(s))
    assert c.get("/districts").status_code == 503
    assert c.post("/predict", json=_req()).status_code == 503


# ---------------------------------------------------------------- real served artifacts
REAL = Settings()


@pytest.mark.skipif(not ((REAL.models_dir / "serving_manifest.json").exists()
                         and REAL.features_path.exists()),
                    reason="real serving models / feature table not present")
def test_real_artifacts_every_row_interval_ordered():
    c = TestClient(create_app(REAL))
    assert c.get("/health").json()["models_loaded"] == [4, 8, 12]
    f = pd.read_parquet(REAL.features_path)
    for r in f.drop_duplicates(["district", "season", "season_year", "lead_weeks"]).itertuples():
        b = c.post("/predict", json={"district": r.district, "season": r.season,
                                     "weeks_before_harvest": int(r.lead_weeks),
                                     "season_year": int(r.season_year)})
        assert b.status_code == 200, b.text
        b = b.json()
        assert b["interval"]["lower_kg_ha"] <= b["point_forecast_kg_ha"] <= \
            b["interval"]["upper_kg_ha"]


def test_repo_root_points_at_repo():
    assert (ROOT / "app" / "api.py").exists()
