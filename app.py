"""SmartPace: marathon wall-risk and pace-curve explorer (Streamlit app).

Needs these files in the same folder:
    app.py, smartpace_features.py, smartpace_explain.py, models/smartpace_models.pkl
Run:  streamlit run app.py
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from smartpace_explain import SmartPaceExplainer, explain_in_words
from smartpace_features import build_features

st.set_page_config(page_title="SmartPace", page_icon="🏃", layout="wide")

# ----------------------------------------------------------------------------- constants
MODEL_PATH = next((p for p in (Path(__file__).parent / "smartpace_models.pkl", Path(__file__).parent / "models" / "smartpace_models.pkl") if p.exists()), Path(__file__).parent / "smartpace_models.pkl")
NAVY, RED, GOLD, GREY = "#16324F", "#B83227", "#B8860B", "#6B7785"
GREEN, AMBER = "#2E7D4F", "#B7791F"
GREEN_BG, AMBER_BG, RED_BG = "#EAF4EE", "#FBF2E1", "#FBEAE8"

HALF, FULL = 21.0975, 42.195
# (model key, label, start km, end km): the sections the pace models predict
SEGMENTS = [
    ("10_15k", "10\u201315 km", 10, 15),
    ("15_20k", "15\u201320 km", 15, 20),
    ("20k_half", "20 km\u2013half", 20, HALF),
    ("half_25k", "Half\u201325 km", HALF, 25),
    ("25_30k", "25\u201330 km", 25, 30),
    ("30_35k", "30\u201335 km", 30, 35),
    ("35_40k", "35\u201340 km", 35, 40),
    ("40k_finish", "40 km\u2013finish", 40, FULL),
]

# Risk bands, taken from how all 79,027 runners in 2015-2017 ranked:
# below 14% is roughly the lowest third, 25% and above is roughly the top fifth.
RISK_LOW, RISK_HIGH = 0.14, 0.25
# Pace range (min/km) covered by almost all runners the model was trained on.
PACE_RANGE = (3.4, 8.0)

COUNTRY_NAMES = {
    "USA": "United States", "CAN": "Canada", "GBR": "United Kingdom", "MEX": "Mexico",
    "GER": "Germany", "JPN": "Japan", "AUS": "Australia", "ITA": "Italy", "CHN": "China",
    "BRA": "Brazil", "FRA": "France", "ESP": "Spain", "IND": "India", "KEN": "Kenya",
    "ETH": "Ethiopia", "NED": "Netherlands", "SUI": "Switzerland", "SWE": "Sweden",
    "NOR": "Norway", "DEN": "Denmark", "IRL": "Ireland", "KOR": "South Korea",
    "RSA": "South Africa", "NZL": "New Zealand", "ARG": "Argentina", "COL": "Colombia",
    "RUS": "Russia", "POL": "Poland", "TUR": "Turkey", "ISR": "Israel", "SIN": "Singapore",
    "HKG": "Hong Kong", "TPE": "Chinese Taipei", "UAE": "United Arab Emirates",
    "KSA": "Saudi Arabia", "THA": "Thailand", "PHI": "Philippines", "MAS": "Malaysia",
    "INA": "Indonesia", "CHI": "Chile", "PER": "Peru", "VEN": "Venezuela", "BEL": "Belgium",
    "AUT": "Austria", "FIN": "Finland", "POR": "Portugal", "GRE": "Greece",
    "CZE": "Czech Republic", "HUN": "Hungary", "ROU": "Romania", "UKR": "Ukraine",
    "EGY": "Egypt", "MAR": "Morocco", "NGR": "Nigeria", "UGA": "Uganda", "ZIM": "Zimbabwe",
    "JAM": "Jamaica", "TRI": "Trinidad and Tobago", "CRC": "Costa Rica", "GUA": "Guatemala",
    "DOM": "Dominican Republic", "PAN": "Panama", "PAR": "Paraguay", "URU": "Uruguay",
    "ECU": "Ecuador", "ESA": "El Salvador", "HON": "Honduras", "NCA": "Nicaragua",
}


# ----------------------------------------------------------------------------- helpers
@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_explainer():
    return SmartPaceExplainer(load_artifacts()["classifier"], probability=True)


def parse_time(text):
    """'49:30' -> 49.5 (minutes); '3:30:00' -> 210.0. Returns None if it can't be read."""
    parts = text.strip().split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 2:
        h, m, s = 0.0, nums[0], nums[1]
    elif len(nums) == 3:
        h, m, s = nums
    else:
        return None
    if min(nums) < 0 or s >= 60 or (len(nums) == 3 and m >= 60):
        return None
    return h * 60 + m + s / 60


def fmt_pace(minutes_per_km):
    secs = int(round(minutes_per_km * 60))
    return f"{secs // 60}:{secs % 60:02d}"


def fmt_time(minutes):
    secs = int(round(minutes * 60))
    return f"{secs // 3600}:{(secs % 3600) // 60:02d}:{secs % 60:02d}"


def country_label(code):
    name = COUNTRY_NAMES.get(code)
    return f"{name} ({code})" if name else code


def risk_band(p):
    if p < RISK_LOW:
        return "lower than typical", GREEN, GREEN_BG
    if p < RISK_HIGH:
        return "about typical", AMBER, AMBER_BG
    return "higher than typical", RED, RED_BG


def predict_runner(art, age, gender, country, t5, t10):
    row = pd.DataFrame([{"Age": age, "M/F": gender, "Country": country,
                         "5K (min)": t5, "10K (min)": t10}])
    feats = build_features(row)
    risk = float(art["classifier"].predict_proba(feats)[:, 1][0])
    early = t10 / 10
    recs = []
    for key, label, a, b in SEGMENTS:
        ratio = float(art["regressors"][key].predict(feats)[0])
        recs.append({"key": key, "section": label, "start": a, "end": b,
                     "ratio": ratio, "pace": ratio * early,
                     "wall": ratio >= art["wall_threshold"]})
    return feats, risk, pd.DataFrame(recs)


def finish_time(t10, curve):
    return t10 + float((curve["pace"] * (curve["end"] - curve["start"])).sum())


def make_pace_chart(curve, t5, t10, wall_ratio, goal_pace=None):
    early = t10 / 10
    p_a, p_b = t5 / 5, (t10 - t5) / 5
    wall_line = early * wall_ratio

    fig = go.Figure()
    for r in curve.itertuples():
        if r.wall:
            fig.add_vrect(x0=r.start, x1=r.end, fillcolor=RED, opacity=0.14,
                          line_width=0, layer="below")

    # reference lines
    fig.add_trace(go.Scatter(x=[0, FULL], y=[early, early], mode="lines", hoverinfo="skip",
                             name="Your first-10 km pace",
                             line=dict(color=GREY, width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=[0, FULL], y=[wall_line, wall_line], mode="lines", hoverinfo="skip",
                             name=f"Wall line ({wall_ratio - 1:.0%} slower)",
                             line=dict(color=RED, width=1.5, dash="dot")))
    if goal_pace:
        fig.add_trace(go.Scatter(x=[0, FULL], y=[goal_pace, goal_pace], mode="lines",
                                 hoverinfo="skip", name="Goal pace",
                                 line=dict(color=GOLD, width=2, dash="dash")))

    # what the runner entered (0-10 km)
    fig.add_trace(go.Scatter(
        x=[0, 5, 5, 10], y=[p_a, p_a, p_b, p_b], mode="lines", hoverinfo="skip",
        name="Your splits (entered)", line=dict(color=NAVY, width=4)))
    fig.add_trace(go.Scatter(
        x=[2.5, 7.5], y=[p_a, p_b], mode="markers", showlegend=False,
        marker=dict(color=NAVY, size=8),
        customdata=[["0\u20135 km", fmt_pace(p_a), "entered"], ["5\u201310 km", fmt_pace(p_b), "entered"]],
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} per km (%{customdata[2]})<extra></extra>"))

    # what the model predicts (10 km to finish)
    xs, ys = [10], [p_b]
    for r in curve.itertuples():
        xs += [r.start, r.end]
        ys += [r.pace, r.pace]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", name="Predicted",
                             line=dict(color=NAVY, width=4, dash="dash")))
    fig.add_trace(go.Scatter(
        x=((curve["start"] + curve["end"]) / 2).tolist(), y=curve["pace"].tolist(),
        mode="markers", showlegend=False, marker=dict(color=NAVY, size=8),
        customdata=[[r.section, fmt_pace(r.pace), f"{r.ratio - 1:+.0%} vs first 10 km"] for r in curve.itertuples()],
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} per km<br>%{customdata[2]}<extra></extra>"))

    all_y = [p_a, p_b, wall_line, early] + curve["pace"].tolist() + ([goal_pace] if goal_pace else [])
    lo, hi = min(all_y) - 0.15, max(all_y) + 0.2
    ticks = np.arange(np.floor(lo * 4) / 4, hi + 0.25, 0.25)
    fig.update_layout(
        template="plotly_white", height=440, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
        xaxis=dict(title="Distance (km)", range=[0, 43],
                   tickvals=[0, 5, 10, 15, 20, 25, 30, 35, 40, FULL],
                   ticktext=["0", "5", "10", "15", "20", "25", "30", "35", "40", "42.2"]),
        yaxis=dict(title="Pace per km (higher means slower)", range=[lo, hi],
                   tickvals=ticks.tolist(), ticktext=[fmt_pace(t) for t in ticks]),
        hoverlabel=dict(bgcolor="white"),
    )
    return fig


def make_waterfall(exp_row):
    """Waterfall in percentage points of wall risk."""
    scaled = shap.Explanation(
        values=exp_row.values * 100, base_values=exp_row.base_values * 100,
        data=exp_row.data, display_data=exp_row.display_data,
        feature_names=exp_row.feature_names)
    plt.figure()
    shap.plots.waterfall(scaled, show=False, max_display=6)
    fig = plt.gcf()
    fig.set_size_inches(6.2, 3.4)
    return fig


# ----------------------------------------------------------------------------- page
art = load_artifacts()
cats = art["classifier"].named_steps["prep"].named_transformers_["cat"].categories_[1]
countries = sorted(cats, key=lambda c: country_label(c).lower())

st.title("SmartPace")
st.write("See where your marathon pace is likely to fade, using only your age, gender, "
         "country and your first 10 km.")

with st.sidebar:
    st.subheader("Runner")
    age = st.number_input("Age", min_value=18, max_value=90, value=35, step=1)
    gender_label = st.radio("Gender", ["Male", "Female"], horizontal=True)
    country = st.selectbox("Country", countries, index=countries.index("USA"),
                           format_func=country_label)
    st.subheader("Your first 10 km")
    t5_text = st.text_input("5K time (mm:ss)", "24:30")
    t10_text = st.text_input("10K time (mm:ss)", "49:30")
    st.subheader("Goal (optional)")
    goal_text = st.text_input("Goal finish time (h:mm:ss)", "", placeholder="3:30:00")

t5, t10 = parse_time(t5_text), parse_time(t10_text)
if t5 is None or t10 is None:
    st.error("Enter the 5K and 10K times as minutes and seconds, for example 24:30 and 49:30.")
    st.stop()
if t10 <= t5:
    st.error("The 10K time must be longer than the 5K time. Check both splits.")
    st.stop()
pace_a, pace_b = t5 / 5, (t10 - t5) / 5
if not (2.5 <= pace_a <= 10 and 2.5 <= pace_b <= 10):
    st.error("These splits give a pace outside 2:30\u201310:00 per km. Check both times.")
    st.stop()
if not (PACE_RANGE[0] <= t10 / 10 <= PACE_RANGE[1]):
    st.warning(f"Your first-10 km pace is outside {fmt_pace(PACE_RANGE[0])}\u2013{fmt_pace(PACE_RANGE[1])} per km, "
               "where almost all training runners were. Treat the result as very rough.")

goal_pace = None
if goal_text.strip():
    goal_min = parse_time(goal_text)
    if goal_min is None or goal_min < 90:
        st.warning("Goal time not understood, so it is not shown. Use h:mm:ss, for example 3:30:00.")
    else:
        goal_pace = goal_min / FULL

gender = "M" if gender_label == "Male" else "F"
feats, risk, curve = predict_runner(art, age, gender, country, t5, t10)
predicted_finish = finish_time(t10, curve)
even_finish = (t10 / 10) * FULL
typical = float(load_explainer().explain(feats).base_values[0])

# ---- risk banner and finish time
label, color, bg = risk_band(risk)
left, right = st.columns([3, 2])
with left:
    st.markdown(
        f"""<div style="border-left:6px solid {color};background:{bg};padding:14px 18px;border-radius:6px;">
<div style="font-size:2.3rem;font-weight:700;color:{color};line-height:1.1;">{risk:.0%}</div>
<div style="font-weight:600;margin-top:2px;color:#1B2430;">Chance of hitting the wall: {label}</div>
<div style="color:#4A5563;font-size:0.92rem;margin-top:4px;">A typical runner in the 2015\u20132017 data has about {typical:.0%}.
Hitting the wall here means running the second half at least 20% slower than the first half.</div>
</div>""",
        unsafe_allow_html=True)
with right:
    diff = predicted_finish - even_finish
    st.metric("Predicted finish time", fmt_time(predicted_finish),
              delta=f"+{fmt_time(diff)} vs holding your first-10 km pace", delta_color="inverse")
    if goal_pace:
        gap = (t10 / 10 - goal_pace) * 60
        word = "faster" if gap > 0 else "slower"
        st.caption(f"Your first 10 km is {abs(gap):.0f} s per km {word} than your goal pace "
                   f"of {fmt_pace(goal_pace)}.")

# ---- hero chart
st.subheader("Where your pace is likely to fade")
wall_rows = curve[curve["wall"]]
if len(wall_rows):
    st.write(f"The predicted pace first crosses the wall line in the **{wall_rows.iloc[0]['section']}** section "
             f"(about km {wall_rows.iloc[0]['start']:.0f}). The red shading marks those sections.")
else:
    st.write("No section is predicted to reach the wall line, so there is no red zone for this runner.")
st.plotly_chart(make_pace_chart(curve, t5, t10, art["wall_threshold"], goal_pace),
                config={"displayModeBar": False}, theme=None)
st.caption("This is the pace expected for runners with your profile, not a forecast of your race day. "
           "Sections after 10 km are predicted; the first 10 km is what you entered.")

# ---- why this risk
st.subheader("Why this risk?")
exp_row = load_explainer().explain(feats)[0]
c1, c2 = st.columns([3, 2])
with c1:
    fig_w = make_waterfall(exp_row)
    st.pyplot(fig_w)
    plt.close(fig_w)
with c2:
    st.markdown("**Biggest reasons**")
    st.write(explain_in_words(exp_row, top=3) + ".")
    st.caption("Red bars raise your risk and blue bars lower it, starting from the "
               "typical runner and ending at your estimate. These are patterns the model found "
               "in the data, not proof of what causes a wall.")

# ---- table + download
st.subheader("Pace table")
rows = [
    {"Section": "0\u20135 km", "Start (km)": 0.0, "End (km)": 5.0, "Pace (min/km)": pace_a,
     "vs first 10 km": pace_a / (t10 / 10) - 1, "Wall zone": "No", "Source": "Entered"},
    {"Section": "5\u201310 km", "Start (km)": 5.0, "End (km)": 10.0, "Pace (min/km)": pace_b,
     "vs first 10 km": pace_b / (t10 / 10) - 1, "Wall zone": "No", "Source": "Entered"},
]
for r in curve.itertuples():
    rows.append({"Section": r.section, "Start (km)": round(r.start, 2), "End (km)": round(r.end, 2),
                 "Pace (min/km)": r.pace, "vs first 10 km": r.ratio - 1,
                 "Wall zone": "Yes" if r.wall else "No", "Source": "Predicted"})
raw = pd.DataFrame(rows)
shown = pd.DataFrame({
    "Section": raw["Section"],
    "Pace per km": raw["Pace (min/km)"].map(fmt_pace),
    "Compared with first 10 km": raw["vs first 10 km"].map(lambda v: f"{v:+.0%}"),
    "Wall zone": raw["Wall zone"],
    "Source": raw["Source"],
})
st.dataframe(shown, hide_index=True)

csv = raw.assign(**{"Pace (min/km)": raw["Pace (min/km)"].round(3),
                    "vs first 10 km": raw["vs first 10 km"].round(4)}).to_csv(index=False).encode("utf-8")
st.download_button("Download pace table (CSV)", csv, file_name="smartpace_pace_table.csv", mime="text/csv")

# ---- honest limits
with st.expander("How reliable is this?"):
    m = art["metrics"]["classifier_2017"]
    st.markdown(
        f"""- **Wall risk.** On the 2017 race, which the model never saw during training, it scored **{m['roc_auc']:.2f}** on a scale where 0.50 is a coin flip. It ranks runners better than chance, but not sharply.
- **Most of that comes from gender.** Men hit the wall about twice as often as women in this data, and gender alone scores 0.61.
- **Only the first 10 km is known.** Training, nutrition, heat and a bad day are not in the data, so two runners with the same inputs can finish very differently.
- **Race conditions differ by year.** The share of runners who hit the wall was 10% in 2015, 22% in 2016 and 25% in 2017, probably because of weather.
- **Not in the model:** weekly mileage and course elevation.""")
    reg = pd.DataFrame(art["metrics"]["regressors_2017"])
    seg_label = {k: lbl for k, lbl, _, _ in SEGMENTS}
    st.markdown("**Pace sections (2017 test).** The typical error grows toward the finish, where the first 10 km says little.")
    st.dataframe(pd.DataFrame({
        "Section": reg["segment"].map(seg_label),
        "Typical error (% of your pace)": (reg["MAE"] * 100).round(1),
        "R\u00b2": reg["R2"].round(2),
    }), hide_index=True)
    st.caption("Data: Boston Marathon 2015\u20132017, 79,027 runners. SmartPace is an estimate for planning, not coaching or medical advice.")
