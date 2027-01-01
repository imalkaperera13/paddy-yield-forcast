# Paddy yield forecast (Stage 1: ML)

Calibrated early-warning forecasting of district-level paddy (rice) yield in Sri Lanka. The labels are official DCS yields; the features come from satellite and climate data.
Final-year project, BSc Computer Science, University of Bedfordshire (CIS013-3 / CIS017-3).

## Quick start (Windows, Git Bash)

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
python scripts/env_check.py   # environment report
python -m pytest              # tests
python -m src.run_all         # full pipeline (stages are added task by task)
```

Training runs on Kaggle. The master table and the code are uploaded as two **private** datasets, and there is one kernel per experiment group. See `kaggle/README.md`.
Report-ready write-ups go in `results/EXPLAINED.md` and `results/METHODS_FOR_REPORT.md`.

## Layout

```
configs/config.yaml        all settings (windows, seeds, splits, alpha)
data/{raw,interim,processed}   git-ignored; raw files are never edited
src/data                   DCS cleaning, Earth Engine extraction, master table
src/validation             leakage-safe splitters (forward-chaining, leave-district-out)
src/models                 baselines, ridge, RF, LightGBM, XGBoost, hybrid
src/analysis               statistics, conformal, earliness, ablation, SHAP, shock tests
kaggle/kernels/            thin Kaggle kernels (one per experiment group)
scripts/                   env_check.py, kaggle_prepare.py
src/serving                serving feature table + serving-model training (Kaggle kernel 07)
app/                       FastAPI service (app/api.py)
dashboard/                 Streamlit dashboard (dashboard/app.py)
tests/                     pytest, including the leakage tests and the API tests
results/{tables,figures}   real outputs only, figures at 300 dpi
docs/                      decisions.md, data_dictionary.md
```

## Rules

- Every reported number comes from code that was actually run, and is traceable to a run ID and commit.
- No random k-fold. Anything fitted on the data uses only seasons before the one being predicted.
- Synthetic data is used only to test code, and is always labelled `SYNTHETIC`.

## Status

| step | status |
|---|---|
| pilot: 25 districts, lead 0–12 (kernels 01–05) | done, `results/RESULTS.md` §1–10 |
| 1–4: district selection, static paddy mask, masked features, leakage tests | done |
| 5–6: private Kaggle dataset, masked vs unmasked training (kernels 06a/06b) | done, `results/RESULTS.md` §11 |
| PaddyCast app: API, dashboard, Docker, CI (kernel 07 for the served models) | built |

## PaddyCast app (API + dashboard)

Forecasts district paddy yield for the 7 study districts, 12, 8 or 4 weeks before the
reference harvest date, with a 90% split-conformal interval (Mondrian by season), the
5-season baseline, and a shock-season flag.

**Honest result shown on the dashboard:** in the Step 6 backtest the model does **not**
significantly beat the 5-season baseline at any lead. The app's value is the calibrated
uncertainty, not a better point forecast. Every accuracy number in the app is read from the
saved backtest tables (`results/tables/masked_*.csv`); the app never trains a model.

### What it serves
- **Model:** a random forest per lead (12, 8, 4 weeks) on the WorldCover-cropland features.
  Step 6 did not adopt the paddy mask. Trained on all published DCS labels by the private Kaggle
  kernel `paddy-07-serving-models` (`src/serving/train.py`).
- **Interval:** split conformal, calibrated on the last 3 harvest years, separately for Maha and
  Yala. Backtest coverage of the same procedure was 82–84% (target 90%).
- **Rows:** `data/processed/serving_features.parquet` (`python -m src.serving.features`). It holds
  every labelled season plus seasons DCS has not published yet (the real forecasts), as long as
  the saved satellite/climate series cover the forecast date.
- **Shock flag:** set for the pre-registered shock seasons in
  `results/tables/shock_season_list.csv`. The model cannot foresee new shocks.

### 1. Get the models (private Kaggle output, never committed)
The `.joblib` files are git-ignored. Train them once on Kaggle, then download them:

```bash
python scripts/kaggle_prepare.py code
kaggle datasets version -p kaggle/_build/code -r zip -m "serving code $(git rev-parse --short HEAD)"
python scripts/kaggle_prepare.py kernels
kaggle kernels push -p kaggle/_build/kernels/07_serving_models      # private, CPU, no internet
kaggle kernels status imalkaperera/paddy-07-serving-models          # wait for COMPLETE
kaggle kernels output imalkaperera/paddy-07-serving-models -p results/runs/07
mkdir -p models/serving
cp results/runs/07/07_serving_models/models/serving/* models/serving/
```
`models/serving/` then holds `rf_lead12.joblib`, `rf_lead8.joblib`, `rf_lead4.joblib` and
`serving_manifest.json`. That manifest records the features, parameters, conformal q per
season, calibration years, code commit and library versions.

### 2. Build the serving feature table
```bash
python -m src.serving.features        # data/processed/serving_features.parquet
```

### 3a. Run with Docker
```bash
docker compose up --build
# API docs   http://localhost:8000/docs
# dashboard  http://localhost:8501
```

### 3b. Run without Docker
The pickles need scikit-learn 1.6.1 and numpy 2.1.3 (the Kaggle versions), so use a separate
venv:
```bash
py -3.12 -m venv .venv-app && source .venv-app/Scripts/activate
pip install -r requirements-app.txt
uvicorn app.api:app --port 8000                                     # terminal 1
PADDY_API_URL=http://localhost:8000 streamlit run dashboard/app.py  # terminal 2
```

### API
| method | path | what |
|---|---|---|
| GET | `/health` | what is loaded; `problems` lists anything missing |
| GET | `/districts` | districts, available season years, unpublished (forecast) seasons |
| POST | `/predict` | body `{"district": "POLONNARUWA", "season": "Yala", "weeks_before_harvest": 4, "season_year": 2026}` (`season_year` optional: latest) |
| GET | `/evaluation` | the saved backtest numbers for the served model and the baseline |

`/predict` returns:
- `point_forecast_kg_ha`;
- `interval` (lower/upper, half-width, method, calibration years);
- `baseline_kg_ha`;
- `observed_yield_kg_ha` (null until DCS publishes);
- `in_training_data` (true for seasons the model was trained on; those points are not a fair test);
- `shock_warning` (`flag`, `reason`);
- `forecast_date` and `data_end`.

Errors: 422 for invalid input (e.g. `weeks_before_harvest` not 12/8/4), 404 for an unknown
district or season, 503 if the models or feature table are not loaded.

### Tests and CI
```bash
python -m pytest -q tests/test_api.py tests/test_serving_features.py
ruff check .
```
GitHub Actions (`.github/workflows/ci.yml`) runs `ruff`, the full pytest suite and a Docker
build plus smoke test on every push.
- The API tests use a SYNTHETIC fixture, so CI needs no models or data. Tests that need the
  git-ignored data skip.
- CI also fails if any `.joblib`, `.pkl` or `.parquet` file is tracked.

## Licence
Code: MIT (see LICENSE). Data (DCS statistics, MODIS, CHIRPS, ERA5-Land, ESA WorldCover) are not covered and keep their own licences.
