"""Streamlit dashboard for the Delhi Air Forecast API."""

import os
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import requests
import streamlit as st


API_URL = os.environ.get("AQI_API_URL", "http://127.0.0.1:8000").rstrip("/")
IST = ZoneInfo("Asia/Kolkata")
COLORS = {
    "Good": "#6ce0aa", "Satisfactory": "#b8dc7b", "Moderately polluted": "#f4dc80",
    "Poor": "#f6af65", "Very poor": "#ff937f", "Severe": "#ef7baf",
}
POLLUTANTS = {"pm25": "PM₂.₅", "pm10": "PM₁₀", "no2": "NO₂"}

STYLE = """
<style>
.block-container {max-width: 1160px; padding-top: 4.2rem; padding-bottom: 3rem}
.air-title {font-size:clamp(2.2rem,6vw,4rem); margin:.3rem 0 .4rem; line-height:1.08;
  font-weight:730; letter-spacing:-.055em}
.air-subtitle {color:#a7bcb9; font-size:1.02rem; margin:0 0 1.5rem}
.air-hero {background:radial-gradient(ellipse at 12% 0%,#26403e 0%,transparent 65%),#172329;
  border:1px solid #344747; border-radius:22px; padding:clamp(1.2rem,3vw,2rem)}
.air-top {display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap}
.air-label {color:#a7bcb9; font-size:.84rem; font-weight:600}
.air-score {font-size:clamp(4rem,9vw,6rem); font-weight:730; letter-spacing:-.07em; line-height:1.05}
.air-status {border:1px solid currentColor; border-radius:100px; padding:.3rem .75rem;
  font-weight:650; font-size:.8rem; display:inline-block}
.air-window {color:#e1edeb; margin-top:.45rem; font-size:.95rem}
.air-scale {margin-top:1.9rem; height:8px; background:linear-gradient(to right,#6ce0aa 0% 10%,
 #b8dc7b 10% 20%,#f4dc80 20% 40%,#f6af65 40% 60%,#ff937f 60% 80%,#ef7baf 80% 100%);
 border-radius:10px; position:relative}
.air-mark {position:absolute; height:18px; width:4px; background:#fff; top:-5px;
  border-radius:4px; box-shadow:0 0 0 2px #172329; transform:translateX(-50%)}
.air-ticks {display:flex; justify-content:space-between; color:#b4c6c2; font-size:.72rem; margin-top:.45rem}
.air-freshness {color:#a7bcb9; font-size:.82rem; margin:.85rem 0 1.5rem}
.air-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:.75rem; margin:0 0 1.5rem}
.air-card {background:#19252a; border:1px solid #2e3d42; border-radius:14px; padding:1rem 1.15rem}
.air-card strong {font-size:1.65rem; letter-spacing:-.035em}
.air-card small {color:#a7bcb9; font-size:.78rem}
</style>
"""


@st.cache_data(ttl=30, show_spinner=False)
def get_data(base_url, path, **params):
    response = requests.get(f"{base_url}/{path}", params=params, timeout=8)
    response.raise_for_status()
    return response.json()


def date_label(value):
    return datetime.fromisoformat(value).astimezone(IST).strftime("%d %b %Y, %H:%M")


def forecast_panel(forecast):
    category = escape(forecast["category"])
    aqi = int(forecast["aqi"])
    color = COLORS.get(forecast["category"], "#edf4f1")
    start = date_label(forecast["issue_time"])
    end = date_label(forecast["window_end"])
    st.html(f"""
        <section class="air-hero" aria-label="Next 24-hour forecast">
          <div class="air-top">
            <div><div class="air-label">Next 24-hour AQI</div>
              <div class="air-score" style="color:{color}">{aqi}</div></div>
            <div><span class="air-status" style="color:{color}">{category}</span>
              <div class="air-window">{start} → {end} IST</div></div>
          </div>
          <div class="air-scale" aria-hidden="true"><div class="air-mark"
              style="left:{min(max(aqi, 0), 500) / 5}%"></div></div>
          <div class="air-ticks" aria-hidden="true"><span>0</span><span>100</span><span>200</span>
             <span>300</span><span>400</span><span>500</span></div>
        </section>
        <div class="air-freshness">Dataset through {start} IST · Forecast from stored observations</div>
    """)
    st.subheader("Pollutant outlook")
    cards = []
    highest = max(item["subindex"] for item in forecast["pollutants"])
    for item in forecast["pollutants"]:
        label = POLLUTANTS[item["name"]]
        subindex = int(item["subindex"])
        driver = " · Drives AQI" if subindex == highest else ""
        cards.append(f"""
            <div class="air-card">
              <div class="air-label">{label}</div>
              <div><strong>{item["concentration_ug_m3"]:.1f}</strong> <small>µg/m³</small></div>
              <small>Sub-index {subindex}{driver}</small>
            </div>
        """)
    st.html('<div class="air-grid">' + "".join(cards) + "</div>")
    st.caption("CPCB AQI uses the highest pollutant sub-index. This forecast covers PM₂.₅, PM₁₀ and NO₂ across the stations in the dataset.")


def performance_panel(evaluation):
    metrics = evaluation["metrics"]
    model, baseline = metrics["model"], metrics["persistence"]
    columns = st.columns(3)
    columns[0].metric("Mean absolute error", f'{model["mae"]:.2f}', delta=f'{model["mae"] - baseline["mae"]:+.2f} vs baseline', delta_color="inverse")
    columns[1].metric("Root mean squared error", f'{model["rmse"]:.2f}')
    columns[2].metric("AQI category accuracy", f'{model["category_accuracy"]:.1%}',
                      delta=f'{100 * (model["category_accuracy"] - baseline["category_accuracy"]):+.1f} pp vs baseline')
    st.caption(f'{evaluation["windows"]:,} held-out forecasts · Baseline carries forward the prior 24-hour AQI.')

    labels = {"actual_aqi": "Observed", "predicted_aqi": "Model", "persistence_aqi": "Persistence"}
    data = pd.DataFrame(evaluation["series"]).rename(columns=labels)
    data["Window end (IST)"] = pd.to_datetime(data["target_end"], utc=True).dt.tz_convert(IST).dt.tz_localize(None)
    plot = data.melt(id_vars="Window end (IST)", value_vars=list(labels.values()),
                     var_name="Series", value_name="AQI")
    # Keep gaps visible where held-out windows lacked sufficient observations.
    plot = plot.sort_values(["Series", "Window end (IST)"])
    plot["segment"] = plot.groupby("Series")["Window end (IST)"].diff().gt(pd.Timedelta(hours=1)).cumsum()
    chart = (
        alt.Chart(plot)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Window end (IST):T", title="24-hour window end · IST", axis=alt.Axis(grid=False)),
            y=alt.Y("AQI:Q", scale=alt.Scale(domain=[0, 500]), title="AQI"),
            color=alt.Color("Series:N", scale=alt.Scale(domain=list(labels.values()),
                            range=["#72e7c3", "#f7bb7b", "#91a7bd"]),
                            legend=alt.Legend(title=None, orient="top")),
            detail="segment:N",
            tooltip=[alt.Tooltip("Window end (IST):T", format="%d %b %H:%M"), "Series:N", "AQI:Q"],
        )
        .properties(height=340)
    )
    with alt.data_transformers.enable("default", max_rows=6500):
        st.altair_chart(chart, width="stretch")


def main():
    st.set_page_config(page_title="Delhi Air Forecast", page_icon="🌿", layout="wide")
    st.html(STYLE)
    st.html("""
        <h1 class="air-title">Delhi Air Forecast</h1>
        <p class="air-subtitle">Forecasts from Delhi-area monitoring stations.</p>
    """)
    forecast_tab, evaluation_tab = st.tabs(["Forecast", "Model performance"])
    with forecast_tab:
        try:
            forecast_panel(get_data(API_URL, "forecast"))
        except requests.RequestException:
            st.error("The forecast is unavailable. Check that the FastAPI service and forecast files are available.")
    with evaluation_tab:
        st.subheader("Forecast vs. observed AQI")
        days = st.segmented_control("Chart range", [7, 14, 30, 90], default=7,
                                    format_func=lambda value: f"{value} days")
        try:
            performance_panel(get_data(API_URL, "evaluation", days=days or 7))
        except requests.RequestException:
            st.error("The held-out evaluation is unavailable. Check that the FastAPI service and evaluation CSV are available.")


if __name__ == "__main__":
    main()
