"""PaddyCast dashboard (Streamlit). Talks to the PaddyCast API only; shows no number the API
did not return, and every accuracy number comes from the saved Step 6 backtest tables.

    PADDY_API_URL=http://localhost:8000 streamlit run dashboard/app.py
"""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("PADDY_API_URL", "http://localhost:8000").rstrip("/")
LEADS = [12, 8, 4]

st.set_page_config(page_title="PaddyCast", page_icon="🌾", layout="wide")


@st.cache_data(ttl=300)
def get(path: str) -> dict:
    r = requests.get(f"{API}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=300)
def predict(district: str, season: str, lead: int, season_year: int) -> dict:
    r = requests.post(f"{API}/predict", json={"district": district, "season": season,
                                              "weeks_before_harvest": lead,
                                              "season_year": season_year}, timeout=30)
    if r.status_code != 200:
        return {"error": r.json().get("detail", r.text), "status": r.status_code}
    return r.json()


def kg(v: float | None) -> str:
    return "—" if v is None else f"{v:,.0f} kg/ha"


st.title("🌾 PaddyCast: district paddy yield forecasts")
st.caption("Seven flat dry/intermediate-zone districts of Sri Lanka · Maha and Yala · "
           "forecasts 12, 8 and 4 weeks before the reference harvest date")

try:
    health, dists, ev = get("/health"), get("/districts"), get("/evaluation")
except requests.RequestException as e:
    st.error(f"Cannot reach the PaddyCast API at {API}: {e}")
    st.stop()

if health["problems"]:
    st.warning("API problems: " + "; ".join(health["problems"]))

# ---------------------------------------------------------------- honest-result banner
acc = pd.DataFrame(ev.get("accuracy", []))
cov = pd.DataFrame(ev.get("coverage_90", []))
if not acc.empty:
    a4 = acc[acc.lead == 4].set_index("model")
    cov_txt = (f" Its 90% intervals covered {cov.coverage.min():.0%}–{cov.coverage.max():.0%} "
               "of observed yields in the same backtest." if not cov.empty else "")
    st.info(
        f"**Honest result.** {ev.get('headline', '')} "
        f"In the backtest (forward chaining, {int(a4.n_rows.iloc[0])} district-seasons, "
        f"{int(a4.n_seeds.max())} seeds) the 5-season baseline scored RMSE "
        f"{a4.loc['baseline_last5', 'rmse']:,.1f} kg/ha and the model "
        f"{a4.loc['random_forest', 'rmse']:,.1f} kg/ha at 4 weeks.{cov_txt} "
        "Use the interval, and compare the forecast with the baseline.", icon="ℹ️")

# ---------------------------------------------------------------- selectors
names = {d["district"].title(): d for d in dists["districts"]}
with st.sidebar:
    st.header("Forecast")
    dname = st.selectbox("District", sorted(names))
    d = names[dname]
    open_seasons = [u["season"] for u in d["unpublished_seasons"]]
    season = st.radio("Season", ["Maha", "Yala"], horizontal=True,
                      index=1 if open_seasons and open_seasons[0] == "Yala" else 0,
                      help="Defaults to the season with an unpublished (true) forecast")
    years = d["season_years"].get(season, [])
    if not years:
        st.error("No forecastable seasons for this choice.")
        st.stop()
    unpub = {u["season_year"] for u in d["unpublished_seasons"] if u["season"] == season}
    year = st.selectbox("Season (start year)", years[::-1],
                        format_func=lambda y: (f"{y}/{str(y + 1)[-2:]}" if season == "Maha"
                                               else str(y)) + ("  · forecast" if y in unpub
                                                               else ""))
    lead = st.radio("Weeks before harvest", LEADS, index=2, horizontal=True)
    st.caption(f"Data up to {health['data_end']} · model commit "
               f"{(health.get('model_commit') or 'n/a')[:7]}")

p = predict(d["district"], season, lead, year)
if "error" in p:
    st.error(f"{p['status']}: {p['error']}")
    st.stop()

# ---------------------------------------------------------------- forecast
st.subheader(f"{dname} · {p['season_label']} · {lead} weeks before harvest "
             f"(forecast date {p['forecast_date']})")
if p["shock_warning"]["flag"]:
    st.error("⚠️ " + p["shock_warning"]["reason"])
if p["observed_yield_kg_ha"] is None:
    st.success("DCS has not published this season yet: this is a real forecast.")
elif p["in_training_data"]:
    st.warning("This season was used to train the model, so this point is not a fair test. "
               "Fair, out-of-sample accuracy is in the backtest panel below.")

iv = p["interval"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model forecast", kg(p["point_forecast_kg_ha"]))
c2.metric(f"{iv['level']:.0%} interval", f"{iv['lower_kg_ha']:,.0f} – {iv['upper_kg_ha']:,.0f}",
          help=f"{iv['method']}; ±{iv['half_width_kg_ha']:,.0f} kg/ha from "
               f"{iv['n_calibration']} calibration seasons "
               f"({', '.join(map(str, iv['calibration_harvest_years']))})")
base = p["baseline_kg_ha"]
c3.metric("5-season baseline", kg(base),
          None if base is None else f"{p['point_forecast_kg_ha'] - base:+,.0f} model − baseline",
          delta_color="off")
c4.metric("Observed (DCS)", kg(p["observed_yield_kg_ha"]))

pts = [{"what": "model forecast", "kg_ha": p["point_forecast_kg_ha"]}]
if base is not None:
    pts.append({"what": "5-season baseline", "kg_ha": base})
if p["observed_yield_kg_ha"] is not None:
    pts.append({"what": "observed", "kg_ha": p["observed_yield_kg_ha"]})
band = alt.Chart(pd.DataFrame([iv])).mark_rule(strokeWidth=14, opacity=0.25).encode(
    y=alt.Y("lower_kg_ha:Q", title="yield (kg/ha)", scale=alt.Scale(zero=False)),
    y2="upper_kg_ha:Q")
dots = alt.Chart(pd.DataFrame(pts)).mark_point(size=180, filled=True).encode(
    y="kg_ha:Q", color=alt.Color("what:N", title=None), shape=alt.Shape("what:N", title=None),
    tooltip=["what", alt.Tooltip("kg_ha:Q", format=",.0f")])
st.altair_chart((band + dots).properties(height=320, width=220), use_container_width=False)

# ---------------------------------------------------------------- earliness view
st.subheader("Earliness: the same season forecast 12, 8 and 4 weeks ahead")
rows = []
for L in LEADS:
    q = predict(d["district"], season, L, year)
    if "error" not in q:
        rows.append({"weeks_before_harvest": L, "forecast": q["point_forecast_kg_ha"],
                     "lower": q["interval"]["lower_kg_ha"], "upper": q["interval"]["upper_kg_ha"],
                     "baseline": q["baseline_kg_ha"], "observed": q["observed_yield_kg_ha"]})
er = pd.DataFrame(rows)
left, right = st.columns(2)
if not er.empty:
    x = alt.X("weeks_before_harvest:O", sort=LEADS, title="weeks before harvest")
    area = alt.Chart(er).mark_area(opacity=0.2).encode(
        x=x, y=alt.Y("lower:Q", title="kg/ha", scale=alt.Scale(zero=False)), y2="upper:Q")
    long = er.melt(id_vars="weeks_before_harvest", value_vars=["forecast", "baseline",
                                                              "observed"]).dropna()
    lines = alt.Chart(long).mark_line(point=True).encode(
        x=x, y="value:Q", color=alt.Color("variable:N", title=None),
        tooltip=["variable", alt.Tooltip("value:Q", format=",.0f")])
    left.altair_chart((area + lines).properties(height=300, title="This season"),
                      use_container_width=True)
if not acc.empty:
    a = acc.assign(model=acc.model.map({"baseline_last5": "5-season baseline",
                                        "random_forest": "model (random forest)"}))
    bars = alt.Chart(a).mark_line(point=True).encode(
        x=alt.X("lead:O", sort=LEADS, title="weeks before harvest"),
        y=alt.Y("rmse:Q", title="backtest RMSE (kg/ha)", scale=alt.Scale(zero=False)),
        color=alt.Color("model:N", title=None),
        tooltip=["model", "lead", alt.Tooltip("rmse:Q", format=",.1f"), "n_rows"])
    right.altair_chart(bars.properties(height=300, title="Backtest error by lead (lower is "
                                                         "better)"), use_container_width=True)

with st.expander("Backtest numbers (Step 6, saved results)"):
    if not acc.empty:
        st.dataframe(acc, hide_index=True, use_container_width=True)
    if ev.get("vs_baseline"):
        st.markdown("**Model vs baseline, paired Wilcoxon (Holm):**")
        st.dataframe(pd.DataFrame(ev["vs_baseline"]), hide_index=True,
                     use_container_width=True)
    if not cov.empty:
        st.markdown("**90% interval coverage (Mondrian by season):**")
        st.dataframe(cov, hide_index=True, use_container_width=True)
    st.caption(f"Source: {ev.get('source')}")

st.caption(" · ".join(p["notes"]))
