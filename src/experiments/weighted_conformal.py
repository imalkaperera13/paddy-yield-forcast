"""Task 18: recency-weighted conformal intervals for shock seasons (no retraining).

    python -m src.experiments.weighted_conformal --input DIR --out DIR     # Kaggle kernel 08

Design fixed before any run (docs/decisions.md, "Task 18 pre-registration"):
  * Point forecasts: the saved forward-chaining predictions of kernel 06a
    (unmasked = served WorldCover-cropland features, seed 42, leads 12/8/4,
    random_forest and baseline_last5). Nothing is refitted.
  * Calibration pool for a test season t: absolute errors |y - yhat| of every EARLIER
    forward-chaining test row whose DCS label is published by t's forecast date
    (harvest_ref + label lag <= forecast date). Each of these errors is out of sample.
  * Weights (Barber et al., 2023): w_i = rho ** age_i, age_i = years between the harvest
    references of row i and of t; the test point has weight 1 and mass at +inf.
    rho in {1.0, 0.9, 0.8}. rho = 1.0 is the unweighted version of the same pool.
  * Variants: 'pooled' (all seasons) and 'mondrian' (same season type only).
  * Rows scored: test rows whose pooled calibration pool has >= MIN_POOL errors.
  * Comparison: kernel 06b split conformal (standard, last 3 harvest years) on the same rows.
  * Primary test: RF, rho = 0.9, pooled vs 06b standard, coverage on the 4 shock seasons
    named in advance (config shocks.policy_economic + shocks.weather_named); exact McNemar
    test per lead, Holm over the 3 leads. Everything else is descriptive.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.config import load_config
from src.data.features import Calendar
from src.validation.splitters import label_published

LEADS = (12, 8, 4)
MODELS_USED = ("random_forest", "baseline_last5")
RHOS = (1.0, 0.9, 0.8)
VARIANTS = ("pooled", "mondrian")
SEED = 42
ALPHA = 0.1
MIN_POOL = 20
KEY = ["district", "season", "season_year"]


def weighted_q(resid: np.ndarray, w: np.ndarray, alpha: float) -> float:
    """(1 - alpha) quantile of sum_i p_i delta(r_i) + p_test delta(+inf), p = w / (sum w + 1).
    With equal weights this equals the split-conformal ceil((n+1)(1-alpha))-th residual."""
    ok = ~np.isnan(resid)
    r, w = resid[ok], w[ok]
    if len(r) == 0:
        return float("inf")
    o = np.argsort(r, kind="stable")
    r, w = r[o], w[o]
    cum = np.cumsum(w) / (w.sum() + 1.0)
    hit = np.nonzero(cum >= 1 - alpha - 1e-12)[0]
    return float(r[hit[0]]) if len(hit) else float("inf")


def named_shocks(cfg: dict) -> set[tuple[str, int]]:
    s = cfg["shocks"]
    return {(a, int(b)) for a, b in s["policy_economic"] + s["weather_named"]}


def intervals(pred: pd.DataFrame, cal: Calendar, lead: int) -> pd.DataFrame:
    """Recency-weighted conformal half-widths for every test row of one model x lead."""
    p = pred.reset_index(drop=True).copy()
    p["resid"] = (p.y_true - p.y_pred).abs()
    p["pub"] = label_published(p, cal)
    p["href"] = [cal.harvest_ref(s, y) for s, y in zip(p.season, p.season_year, strict=True)]
    rows = []
    for (season, sy, order), _g in p.groupby(["season", "season_year", "season_order"]):
        fdate = cal.forecast_date(season, sy, lead)
        href_t = cal.harvest_ref(season, sy)
        pool = p[(p.season_order < order) & (p.pub <= fdate)]
        age = (href_t - pool.href).dt.days.to_numpy() / 365.25
        rec = {"season": season, "season_year": sy, "season_order": order,
               "forecast_date": str(fdate.date()), "n_pool": len(pool),
               "n_pool_same_season": int((pool.season == season).sum()),
               "pool_last_harvest": str(pool.href.max().date()) if len(pool) else None}
        for rho in RHOS:
            w = rho ** age
            rec[f"q_pooled_{rho}"] = weighted_q(pool.resid.to_numpy(), w, ALPHA)
            same = (pool.season == season).to_numpy()
            rec[f"q_mondrian_{rho}"] = weighted_q(pool.resid.to_numpy()[same], w[same], ALPHA)
        rows.append(rec)
    q = pd.DataFrame(rows)
    return p.merge(q, on=["season", "season_year", "season_order"], validate="many_to_one")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: boolean covered indicators on the same rows."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    pv = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return {"only_weighted": only_a, "only_split": only_b, "p": pv}


def find(root: Path, name: str) -> Path:
    hits = [Path(r) / name for r, _, f in os.walk(root, followlinks=True) if name in f]
    if not hits:
        raise SystemExit(f"{name} not found under {root}")
    return hits[0]


def main(input_dir: Path, out: Path) -> None:
    cfg = load_config()
    cal = Calendar.from_cfg(cfg)
    shocks = named_shocks(cfg)
    out.mkdir(parents=True, exist_ok=True)
    long = []
    for lead in LEADS:
        for model in MODELS_USED:
            fw = pd.read_parquet(find(input_dir, f"unmasked_L{lead}__{model}__seed{SEED}.parquet"))
            sc = pd.read_parquet(find(input_dir,
                                      f"conformal_unmasked_L{lead}__{model}__seed{SEED}.parquet"))
            assert fw.splitter.eq("forward").all() and fw.lead_weeks.eq(lead).all()
            d = intervals(fw, cal, lead)
            sc = sc[KEY + ["y_true", "y_pred", f"q_standard_{ALPHA}"]].rename(
                columns={"y_pred": "y_pred_split", "y_true": "y_true_split",
                         f"q_standard_{ALPHA}": "q_split"})
            d = d.merge(sc, on=KEY, how="left", validate="one_to_one")
            assert np.allclose(d.y_true.dropna(), d.y_true_split[d.y_true.notna()])
            d = d[(d.n_pool >= MIN_POOL) & d.y_pred.notna() & d.y_pred_split.notna()].copy()
            d["shock"] = [(s, int(y)) in shocks for s, y in zip(d.season, d.season_year,
                                                                  strict=True)]
            d["lead"], d["model"] = lead, model
            d["cov_split"] = (d.y_true - d.y_pred_split).abs() <= d.q_split
            d["w_split"] = 2 * d.q_split
            for v in VARIANTS:
                for rho in RHOS:
                    q = d[f"q_{v}_{rho}"]
                    d[f"cov_{v}_{rho}"] = (d.y_true - d.y_pred).abs() <= q
                    d[f"w_{v}_{rho}"] = 2 * q
            long.append(d)
    D = pd.concat(long, ignore_index=True)
    D.drop(columns=["pub", "href"]).to_parquet(out / "wcp_rows.parquet", index=False)

    methods = [("split_standard", None, "split")] + [
        (f"weighted_{v}", rho, f"{v}_{rho}") for v in VARIANTS for rho in RHOS]
    recs = []
    for (lead, model), g in D.groupby(["lead", "model"]):
        for grp, m in (("all", slice(None)), ("named_shock", g.shock), ("non_shock", ~g.shock)):
            h = g[m]
            for name, rho, col in methods:
                c, w = h[f"cov_{col}"], h[f"w_{col}"]
                lo, hi = wilson(int(c.sum()), len(c))
                fin = np.isfinite(w)
                recs.append({"lead": lead, "model": model, "group": grp, "method": name,
                             "rho": rho, "n": len(c), "coverage": c.mean(),
                             "wilson_lo": lo, "wilson_hi": hi,
                             "mean_width_finite": w[fin].mean() if fin.any() else np.nan,
                             "share_infinite": 1 - fin.mean(), "nominal": 1 - ALPHA})
    T = pd.DataFrame(recs)
    T.to_csv(out / "wcp_coverage.csv", index=False)

    s = (D.groupby(["lead", "model", "season", "season_year", "shock"])
         .agg(n=("y_true", "size"), n_pool=("n_pool", "first"),
              cov_split=("cov_split", "mean"), cov_pooled_09=("cov_pooled_0.9", "mean"),
              w_split=("w_split", "mean"), w_pooled_09=("w_pooled_0.9", "mean"))
         .reset_index())
    s.to_csv(out / "wcp_by_season.csv", index=False)

    prim = []
    for lead in LEADS:
        g = D[(D.lead == lead) & (D.model == "random_forest") & D.shock]
        r = mcnemar_exact(g["cov_pooled_0.9"].to_numpy(), g["cov_split"].to_numpy())
        prim.append({"lead": lead, "n_shock_rows": len(g),
                     "cov_weighted_pooled_0.9": g["cov_pooled_0.9"].mean(),
                     "cov_split_standard": g["cov_split"].mean(), **r})
    P = pd.DataFrame(prim)
    P["p_holm"] = holm(P.p.to_numpy())
    P.to_csv(out / "wcp_primary_mcnemar.csv", index=False)
    meta = {"alpha": ALPHA, "rhos": RHOS, "min_pool": MIN_POOL, "seed": SEED,
            "named_shocks": sorted(shocks), "rows_scored": int(len(D))}
    (out / "wcp_meta.json").write_text(json.dumps(meta, indent=2, default=list))
    print(P.to_string(index=False))
    print(T[T.model == "random_forest"].to_string(index=False))
    print("weighted conformal complete")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="results/runs/08_weighted_conformal")
    a = ap.parse_args()
    main(Path(a.input), Path(a.out))
