"""PaddyCast API: district paddy yield forecasts with calibrated 90% intervals.

    uvicorn app.api:app --port 8000

Endpoints
  GET  /health      what is loaded (features, models, backtest tables) and any problems
  GET  /districts   study districts and the seasons that can be forecast
  POST /predict     {district, season, weeks_before_harvest (12|8|4), season_year?}
  GET  /evaluation  the real Step 6 backtest numbers for the served model and the baseline

Inputs (paths can be changed with environment variables):
  PADDY_MODELS_DIR  models/serving/  rf_lead{12,8,4}.joblib + serving_manifest.json, from the
                    private Kaggle kernel paddy-07-serving-models (never in git; see README)
  PADDY_FEATURES    data/processed/serving_features.parquet  (python -m src.serving.features)
  PADDY_TABLES      results/tables/  (Step 6 backtest tables, committed)
The API only reads files; it never trains and never invents numbers. If a file is missing
the related endpoint answers 503 and /health says what is missing.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
LEADS = (12, 8, 4)
SHOCK_NOTE = ("The model cannot see policy, economic or flood shocks. In the named shock "
              "seasons (e.g. the 2021/22 fertiliser ban) every model over-forecast by far more "
              "than the interval width.")


@dataclass
class Settings:
    models_dir: Path = field(default_factory=lambda: Path(
        os.environ.get("PADDY_MODELS_DIR", ROOT / "models" / "serving")))
    features_path: Path = field(default_factory=lambda: Path(
        os.environ.get("PADDY_FEATURES", ROOT / "data" / "processed" / "serving_features.parquet")))
    tables_dir: Path = field(default_factory=lambda: Path(
        os.environ.get("PADDY_TABLES", ROOT / "results" / "tables")))


class Store:
    """Everything the API serves, loaded once. Missing pieces are recorded, not fatal."""

    def __init__(self, s: Settings):
        self.s = s
        self.problems: list[str] = []
        self.features: pd.DataFrame | None = None
        self.manifest: dict | None = None
        self.models: dict[int, object] = {}
        self.tables: dict[str, pd.DataFrame] = {}
        self.shocks: pd.DataFrame | None = None
        self._load()

    def _load(self) -> None:
        if self.s.features_path.exists():
            self.features = pd.read_parquet(self.s.features_path)
        else:
            self.problems.append(f"feature table missing: {self.s.features_path} "
                                 "(run python -m src.serving.features)")
        mp = self.s.models_dir / "serving_manifest.json"
        if mp.exists():
            self.manifest = json.loads(mp.read_text(encoding="utf-8"))
            self._check_versions()
            for lead in LEADS:
                meta = self.manifest["leads"].get(str(lead))
                f = self.s.models_dir / meta["file"] if meta else None
                if f is None or not f.exists():
                    self.problems.append(f"model for lead {lead} missing in {self.s.models_dir}")
                    continue
                try:
                    self.models[lead] = joblib.load(f)
                except Exception as e:  # pickles are tied to library versions
                    self.problems.append(f"could not load {f.name}: {type(e).__name__}: {e}")
        else:
            self.problems.append(f"serving models missing: {mp} (download them from the "
                                 "private Kaggle kernel paddy-07-serving-models, see README)")
        for name in ("masked_model_comparison", "masked_wilcoxon_vs_baseline", "masked_conformal",
                     "masked_conformal_by_season", "shock_season_list"):
            p = self.s.tables_dir / f"{name}.csv"
            if p.exists():
                self.tables[name] = pd.read_csv(p)
            else:
                self.problems.append(f"table missing: {p}")
        self.shocks = self.tables.get("shock_season_list")

    def _check_versions(self) -> None:
        import sklearn
        want = self.manifest.get("versions", {}).get("sklearn")
        if want and want != sklearn.__version__:
            self.problems.append(f"scikit-learn {sklearn.__version__} installed but the models "
                                 f"were saved with {want}; install requirements-app.txt")

    @property
    def ready(self) -> bool:
        return self.features is not None and self.manifest is not None and len(self.models) == 3


# ------------------------------------------------------------------ schemas
class PredictRequest(BaseModel):
    district: str = Field(..., min_length=2, examples=["POLONNARUWA"])
    season: Literal["Maha", "Yala"]
    weeks_before_harvest: Literal[12, 8, 4]
    season_year: int | None = Field(None, ge=2000, le=2100, description=(
        "year the season starts (Maha 2025 = 2025/26 Maha). Default: the latest season that "
        "can be forecast for this district, season and lead."))


class Interval(BaseModel):
    level: float
    lower_kg_ha: float
    upper_kg_ha: float
    half_width_kg_ha: float
    method: str
    calibration_harvest_years: list[int]
    n_calibration: int


class ShockWarning(BaseModel):
    flag: bool
    reason: str


class PredictResponse(BaseModel):
    district: str
    adm2_pcode: str
    season: str
    season_year: int
    season_label: str
    weeks_before_harvest: int
    forecast_date: str
    data_end: str
    point_forecast_kg_ha: float
    interval: Interval
    baseline_kg_ha: float | None
    observed_yield_kg_ha: float | None
    in_training_data: bool
    shock_warning: ShockWarning
    model: dict
    notes: list[str]


# ------------------------------------------------------------------ app
def create_app(settings: Settings | None = None) -> FastAPI:
    store = Store(settings or Settings())
    api = FastAPI(title="PaddyCast API", version="1.0",
                  description="District paddy yield forecasts for 7 Sri Lankan districts with "
                              "90% split-conformal intervals. The model does not beat the "
                              "5-season baseline in backtests; see /evaluation.")
    api.state.store = store

    def need_features() -> pd.DataFrame:
        if store.features is None:
            raise HTTPException(503, "feature table not loaded; see /health")
        return store.features

    @api.get("/health")
    def health() -> dict:
        f = store.features
        return {
            "status": "ok" if store.ready and not store.problems else "degraded",
            "features_rows": 0 if f is None else len(f),
            "data_end": None if f is None else str(pd.Timestamp(f.data_end.iloc[0]).date()),
            "models_loaded": sorted(store.models),
            "model_commit": (store.manifest or {}).get("code_commit"),
            "tables_loaded": sorted(store.tables),
            "problems": store.problems,
        }

    @api.get("/districts")
    def districts() -> dict:
        f = need_features()
        out = []
        for (d, code), g in f.groupby(["district", "adm2_pcode"]):
            seasons = {s: sorted(int(y) for y in h.season_year.unique())
                       for s, h in g.groupby("season")}
            nxt = g[g.yield_kg_ha.isna()].drop_duplicates(["season", "season_year"])
            out.append({"district": d, "adm2_pcode": code, "season_years": seasons,
                        "unpublished_seasons": [
                            {"season": r.season, "season_year": int(r.season_year),
                             "season_label": r.season_label} for r in nxt.itertuples()]})
        return {"districts": out, "leads": list(LEADS)}

    @api.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        f = need_features()
        if not store.ready:
            raise HTTPException(503, "serving models not loaded; see /health")
        d = req.district.strip().upper()
        if d not in set(f.district):
            raise HTTPException(404, f"unknown district {req.district!r}; see /districts")
        lead = int(req.weeks_before_harvest)
        rows = f[(f.district == d) & (f.season == req.season) & (f.lead_weeks == lead)]
        if req.season_year is None:
            row = rows.sort_values("season_year").iloc[-1]
        else:
            hit = rows[rows.season_year == req.season_year]
            if hit.empty:
                raise HTTPException(404, f"no feature row for {d} {req.season} "
                                         f"{req.season_year} at {lead} weeks; available "
                                         f"{int(rows.season_year.min())}-"
                                         f"{int(rows.season_year.max())}")
            row = hit.iloc[0]
        meta = store.manifest["leads"][str(lead)]
        X = pd.DataFrame([row]).assign(is_maha=float(row.season == "Maha"))
        X = X.reindex(columns=meta["features"]).astype(float)
        with warnings.catch_warnings():
            # blocks after the cutoff are all-NaN in training; the imputer drops them (expected)
            warnings.filterwarnings("ignore", message="Skipping features without any observed")
            point = float(store.models[lead].predict(X)[0])
        conf = meta["conformal"]
        q = float(conf["q_kg_ha"][row.season])
        obs = None if pd.isna(row.yield_kg_ha) else float(row.yield_kg_ha)
        base = None if pd.isna(row.y_last5_same) else float(row.y_last5_same)
        y0, y1 = meta["train_harvest_years"]
        in_train = obs is not None and y0 <= int(row.harvest_year) <= y1
        notes = [SHOCK_NOTE]
        if in_train:
            notes.insert(0, "This season was used to train the model, so this point is not a "
                            "fair test. Out-of-sample accuracy is in /evaluation.")
        if obs is None:
            notes.insert(0, "DCS has not published this season's yield yet: this is a forecast.")
        return PredictResponse(
            district=d, adm2_pcode=row.adm2_pcode, season=row.season,
            season_year=int(row.season_year), season_label=row.season_label,
            weeks_before_harvest=lead, forecast_date=str(pd.Timestamp(row.forecast_date).date()),
            data_end=str(pd.Timestamp(row.data_end).date()),
            point_forecast_kg_ha=round(point, 1),
            interval=Interval(level=1 - conf["alpha"], lower_kg_ha=round(max(0.0, point - q), 1),
                              upper_kg_ha=round(point + q, 1), half_width_kg_ha=round(q, 1),
                              method=conf["method"],
                              calibration_harvest_years=conf["calibration_harvest_years"],
                              n_calibration=int(conf["n_calibration"][row.season])),
            baseline_kg_ha=None if base is None else round(base, 1),
            observed_yield_kg_ha=None if obs is None else round(obs, 1),
            in_training_data=in_train,
            shock_warning=shock_flag(store.shocks, row.season, int(row.season_year)),
            model={"name": store.manifest["model"], "file": meta["file"],
                   "features": store.manifest["feature_source"],
                   "train_harvest_years": [y0, y1], "code_commit": store.manifest["code_commit"]},
            notes=notes)

    @api.get("/evaluation")
    def evaluation() -> dict:
        return evaluation_summary(store.tables)

    return api


def shock_flag(shocks: pd.DataFrame | None, season: str, season_year: int) -> ShockWarning:
    """Flag seasons in the pre-registered shock list (results/tables/shock_season_list.csv;
    `year` there is the season start year, as season_year here)."""
    if shocks is not None:
        hit = shocks[(shocks.season == season) & (shocks.year == season_year)]
        if len(hit):
            r = hit.iloc[0]
            return ShockWarning(flag=True, reason=(
                f"Known shock season ({r.shock_type}): national yield {r.anom_pct:+.1f}% vs the "
                "previous 10 same seasons. Expect a large over-forecast."))
    return ShockWarning(flag=False, reason="Not a known shock season. " + SHOCK_NOTE)


def evaluation_summary(t: dict[str, pd.DataFrame]) -> dict:
    """Real Step 6 backtest numbers (forward chaining, 7 districts, 231 test rows) for the
    served configuration: random forest on unmasked features, and the baseline."""
    out: dict = {"source": "results/tables/masked_*.csv (Step 6, Kaggle kernels 06a/06b)",
                 "served_model": "random_forest", "features": "unmasked"}
    c = t.get("masked_model_comparison")
    if c is not None:
        c = c[(c["mask"] == "unmasked") & c.model.isin(["random_forest", "baseline_last5"])]
        out["accuracy"] = [{"lead": int(r.lead), "model": r.model, "rmse": round(r.rmse_mean, 1),
                            "rmse_seed_std": round(r.rmse_std, 1), "mae": round(r.mae_mean, 1),
                            "r2": round(r.r2_mean, 3), "n_rows": int(r.n_rows),
                            "n_seeds": int(r.n_seeds)}
                           for r in c.sort_values(["lead", "model"]).itertuples()]
    w = t.get("masked_wilcoxon_vs_baseline")
    if w is not None:
        w = w[(w["mask"] == "unmasked") & (w.model == "random_forest")]
        out["vs_baseline"] = [{"lead": int(r.lead),
                               "rank_biserial_r": round(r.rank_biserial_r, 3),
                               "p_holm": round(r.p_holm, 4),
                               "share_rows_better": round(r.share_better, 3)}
                              for r in w.sort_values("lead").itertuples()]
    k = t.get("masked_conformal")
    if k is not None:
        k = k[(k["mask"] == "unmasked") & (k.model == "random_forest")
              & (k.variant == "mondrian_season") & np.isclose(k.alpha, 0.1)]
        out["coverage_90"] = [{"lead": int(r.lead), "coverage": round(r.coverage, 3),
                               "mean_width_kg_ha": round(r.mean_width_finite, 1),
                               "n_rows": int(r.n)} for r in k.sort_values("lead").itertuples()]
    if "accuracy" in out and "vs_baseline" in out:
        beats = any(r["p_holm"] < 0.05 and r["rank_biserial_r"] > 0 for r in out["vs_baseline"])
        out["headline"] = ("The model beats the 5-season baseline at some lead." if beats else
                           "The model does not significantly beat the 5-season baseline at any "
                           "lead (paired Wilcoxon, Holm). Its value is the calibrated "
                           "uncertainty, not a better point forecast.")
    return out


app = create_app()
