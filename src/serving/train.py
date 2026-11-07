"""Train the served models: one random forest per lead (12, 8, 4 weeks), WorldCover-cropland
features, the 7 study districts, every published DCS label. Runs in the private Kaggle kernel
07_serving_models; the .joblib files are never committed.

    python -m src.serving.train --input DIR --out DIR

Saved in out/models/serving/:
  rf_lead{12,8,4}.joblib    sklearn Pipeline (median imputer + RandomForestRegressor)
  serving_manifest.json     features, tuned parameters, training rows and years, the
                            split-conformal q per season (Mondrian, alpha from config), library
                            versions, data SHA-256 and code commit
Same procedure as Step 6 (src.experiments.masked_compare), applied once to all labels:
  - parameters tuned with the pilot's time-aware inner splits (src.models.train.tune);
  - calibration = the last calibration_years harvest years; a copy of the model is fitted on
    the older years only, and q per season comes from its calibration |residuals|;
  - the served model is then refitted on all labelled rows.
These fits are for forecasting only. Accuracy and coverage come from the Step 6 backtest
(results/tables/masked_*.csv), never from these fits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, set_seed
from src.experiments.conformal import conformal_q
from src.models.registry import BASELINE_COL, MODELS
from src.models.train import _fit_predict, design_matrix, tune
from src.validation.splitters import calibration_split

LEADS = (12, 8, 4)
TABLE = "master_unmasked_7d.parquet"


def fit_lead(df: pd.DataFrame, features: list[str], seed: int, cfg: dict) -> tuple[object, dict]:
    spec = MODELS["random_forest"]
    df = df.reset_index(drop=True)
    X, y = design_matrix(df, features), df["yield_kg_ha"].astype(float)
    b = df[BASELINE_COL].astype(float)
    idx = np.arange(len(df))
    params = tune(spec, df, X, y, b, idx, seed)
    proper, calib = calibration_split(df, idx, cfg["validation"]["calibration_years"])
    p_cal = _fit_predict(spec, params, seed, X.loc[proper], y.loc[proper].to_numpy(),
                         b.loc[proper].to_numpy(), X.loc[calib], b.loc[calib].to_numpy())
    res = np.abs(y.loc[calib].to_numpy() - p_cal)
    seas = df.loc[calib, "season"].to_numpy()
    alpha = cfg["conformal"]["alpha"]
    q = {s: conformal_q(res[seas == s], alpha) for s in ("Maha", "Yala")}
    if not all(np.isfinite(v) for v in q.values()):
        raise RuntimeError(f"infinite conformal q {q}: too few calibration rows")
    model = spec.build(params, seed)
    model.fit(X, y.to_numpy())
    hy = df["harvest_year"]
    return model, {
        "features": list(X.columns), "params": params, "seed": seed,
        "n_train": len(df), "train_harvest_years": [int(hy.min()), int(hy.max())],
        "districts": sorted(df.district.unique()),
        "conformal": {"alpha": alpha, "method": "split conformal, Mondrian by season",
                      "q_kg_ha": q,
                      "n_calibration": {s: int((seas == s).sum()) for s in ("Maha", "Yala")},
                      "calibration_harvest_years": sorted(int(v) for v in hy.loc[calib].unique()),
                      "n_proper": len(proper)}}


def main(input_dir: Path, out_dir: Path, commit: str | None = None) -> None:
    import sklearn
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    seed = cfg["followup_seed"]
    table = pd.read_parquet(input_dir / TABLE)
    groups = json.loads((input_dir / "feature_list.json").read_text(encoding="utf-8"))["groups"]
    features = [c for g in groups.values() for c in g]
    mdir = out_dir / "models" / "serving"
    mdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": "random_forest", "feature_source": "WorldCover cropland (pilot), unmasked",
        "data_file": TABLE,
        "data_sha256": hashlib.sha256((input_dir / TABLE).read_bytes()).hexdigest(),
        "code_commit": commit or os.environ.get("PADDY_COMMIT", "unknown"),
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
        "baseline": f"column {BASELINE_COL} (mean of the last 5 published same-season yields)",
        "leads": {}}
    for lead in LEADS:
        df = table[table.lead_weeks == lead]
        model, meta = fit_lead(df, features, seed, cfg)
        name = f"rf_lead{lead}.joblib"
        joblib.dump(model, mdir / name)
        manifest["leads"][str(lead)] = {"file": name, **meta}
        print(f"lead {lead}: params {meta['params']}, q {meta['conformal']['q_kg_ha']}, "
              f"n_train {meta['n_train']}", flush=True)
    (mdir / "serving_manifest.json").write_text(json.dumps(manifest, indent=2, default=float),
                                                encoding="utf-8")
    print("serving models complete")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed")
    ap.add_argument("--out", default="results/runs/07_serving_models")
    a = ap.parse_args()
    main(Path(a.input), Path(a.out))
