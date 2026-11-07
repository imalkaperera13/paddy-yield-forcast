"""Serving feature table: the rows the PaddyCast API can forecast.

    python -m src.serving.features            # -> data/processed/serving_features.parquet

One row per study district x season x season_year x lead (12, 8, 4 weeks) whose forecast date
is covered by the saved satellite/climate series, INCLUDING seasons that have no DCS yield yet
(the actual forecasts). Features are the pilot's WorldCover-cropland features built with the
unchanged src/data/features.py, so labelled rows equal data/processed/master_unmasked_7d.parquet
(tested in tests/test_serving_features.py). Step 6 did not adopt the paddy mask, so the
served model uses these unmasked features.

Inputs : data/processed/series_{rain_daily,modis,era5_daily}.parquet (from src.data.build_master),
         data/interim/dcs_yield_tidy.csv, data/processed/selected_districts.csv
"""

from __future__ import annotations

import pandas as pd

from src.config import REPO_ROOT, load_config
from src.data.features import Calendar, build_season_features

PROC = REPO_ROOT / "data" / "processed"
OUT = PROC / "serving_features.parquet"
LEADS = (12, 8, 4)


def data_end(rain: pd.DataFrame, modis: pd.DataFrame, era5: pd.DataFrame) -> pd.Timestamp:
    """Last date covered by ALL three series (a forecast date after it would see gaps)."""
    return min(pd.Timestamp(rain.pentad_end.max()), pd.Timestamp(modis.end.max()),
               pd.Timestamp(era5.date.max()) + pd.Timedelta(days=1))


def build(cfg: dict) -> pd.DataFrame:
    cal = Calendar.from_cfg(cfg)
    labels = pd.read_csv(REPO_ROOT / "data" / "interim" / "dcs_yield_tidy.csv")
    sel = pd.read_csv(REPO_ROOT / cfg["data"]["selected_districts_file"])
    rain = pd.read_parquet(PROC / "series_rain_daily.parquet")
    modis = pd.read_parquet(PROC / "series_modis.parquet")
    era5 = pd.read_parquet(PROC / "series_era5_daily.parquet")
    end = data_end(rain, modis, era5)
    first = cfg["data"]["modelling_first_season"]

    # same grid start as src.data.build_master (first CHIRPS year), so anomalies have the same
    # history; rows before the modelling period are dropped after the build
    y0 = int(pd.Timestamp(rain.date.min()).year)
    codes = labels[labels.district.isin(sel.district)].drop_duplicates("district")
    grid = pd.DataFrame([(d, p, s, y) for d, p in codes[["district", "adm2_pcode"]]
                         .itertuples(index=False)
                         for s in ("Maha", "Yala") for y in range(y0, end.year + 1)],
                        columns=["district", "adm2_pcode", "season", "season_year"])
    lab = labels[["district", "season", "season_year", "season_label", "harvest_year",
                  "season_order", "yield_kg_ha"]]
    parts = []
    for lead in LEADS:
        g = grid[[cal.forecast_date(s, y, lead) <= end
                  for s, y in zip(grid.season, grid.season_year, strict=True)]]
        f = build_season_features(g, labels, rain, modis, cal, lead, 0, era5=era5,
                                  heat_thr=cfg["features"]["heat_day_tmax_c"])
        f = g.merge(f, on=["district", "season", "season_year"], how="left")
        f["lead_weeks"] = lead
        parts.append(f)
    out = pd.concat(parts, ignore_index=True).merge(lab, on=["district", "season",
                                                             "season_year"], how="left")
    # seasons without a DCS row: fill the calendar columns the API reports
    out["harvest_year"] = out.harvest_year.fillna(
        out.season_year + (out.season == "Maha").astype(int)).astype(int)
    out["season_order"] = 2 * out.harvest_year + (out.season == "Yala").astype(int)
    out["season_label"] = out.season_label.fillna(
        out.apply(lambda r: f"{r.season_year}/{str(r.season_year + 1)[-2:]} Maha"
                  if r.season == "Maha" else f"{r.season_year} Yala", axis=1))
    out = out[out.season_year >= out.season.map(first)]
    out["data_end"] = end
    forbidden = set(cfg["forbidden_features"]) - {"yield_kg_ha", "season_year", "harvest_year",
                                                   "season_order", "mahaweli_merged"}
    assert not forbidden & set(out.columns), forbidden & set(out.columns)
    return out.sort_values(["district", "season", "season_year", "lead_weeks"]).reset_index(
        drop=True)


def main() -> None:
    cfg = load_config()
    t = build(cfg)
    t.to_parquet(OUT, index=False)
    new = t[t.yield_kg_ha.isna()]
    end = pd.Timestamp(t.data_end.iloc[0])
    print(f"wrote {OUT.relative_to(REPO_ROOT)}: {len(t)} rows, data end {end:%Y-%m-%d}")
    print("seasons without a DCS yield (true forecasts):",
          sorted(set(new.season_label)) or "none")


if __name__ == "__main__":
    main()
