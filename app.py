"""BIT34503 Data Science Project — Interactive Streamlit Dashboard
UN SDG 3 (Good Health & Well-Being):
Forecasting COVID-19 Reporting Surges in Johor, Pulau Pinang, and Selangor
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="COVID-19 Surge Forecasting | UN SDG 3",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Color Palette aligned with UTHM Navy + UN SDG 3 Green
NAVY = "#1E3557"
SDG3_GREEN = "#4C9F38"
AMBER = "#F39C12"
RED = "#C0392B"
SLATE = "#4A607A"

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "scored_dataset.csv"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.markdown(
    f"""
    <style>
    .main-header {{
        background: linear-gradient(135deg, {NAVY} 0%, #264A73 100%);
        padding: 1.25rem 1.75rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.1rem;
        border-left: 8px solid {SDG3_GREEN};
    }}
    .main-header h1 {{
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #FFFFFF;
    }}
    .main-header p {{
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #DCE6F2;
    }}
    .sdg-pill {{
        display: inline-block;
        background-color: {SDG3_GREEN};
        color: white;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
        letter-spacing: 0.03em;
    }}
    .kpi-card {{
        background: #FFFFFF;
        border: 1px solid #E1E8F0;
        border-top: 4px solid {NAVY};
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 2px 6px rgba(30, 53, 87, 0.06);
    }}
    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        color: {SLATE};
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .kpi-value {{
        font-size: 1.65rem;
        font-weight: 800;
        color: {NAVY};
        margin-top: 0.2rem;
    }}
    .kpi-sub {{
        font-size: 0.8rem;
        color: #6B7C93;
        margin-top: 0.15rem;
    }}
    .alert-box {{
        padding: 1rem 1.2rem;
        border-radius: 10px;
        border-left: 6px solid;
        margin-top: 0.5rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return df.sort_values(["state", "date"]).reset_index(drop=True)


@st.cache_data
def load_metrics() -> dict:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)



df = load_data()
metrics = load_metrics()

# ---------------- Header ----------------
st.markdown(
    """
    <div class="main-header">
        <span class="sdg-pill">UN SDG 3 · GOOD HEALTH &amp; WELL-BEING</span>
        <h1>COVID-19 Reporting Surge Forecasting Dashboard</h1>
        <p>BIT34503 Data Science Project · Universiti Tun Hussein Onn Malaysia (FSKTM) ·
        Harmonized MoH Malaysia &amp; Google Community Mobility Data (2020-02-15 to 2022-10-15)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- Sidebar Filters ----------------
st.sidebar.markdown(f"<h3 style='color:{NAVY};margin-bottom:0.2rem;'>Dashboard Controls</h3>", unsafe_allow_html=True)
st.sidebar.caption("Filter state, surveillance window, and early-warning sensitivity.")

states = sorted(df["state"].unique().tolist())
selected_state = st.sidebar.selectbox("1. Target State", states, index=states.index("Selangor") if "Selangor" in states else 0)

min_date = df["date"].min().date()
max_date = df["date"].max().date()
date_range = st.sidebar.slider(
    "2. Date Range",
    min_value=min_date,
    max_value=max_date,
    value=(min_date, max_date),
    format="YYYY-MM-DD",
)

critical_threshold = st.sidebar.slider(
    "3. Critical Alert Threshold (Surge Probability)",
    min_value=0.30,
    max_value=0.85,
    value=0.70,
    step=0.05,
    help="Adjust model probability cutoff for triggering Red (Critical Surge Alert).",
)
moderate_threshold = round(critical_threshold * 0.50, 2)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    **Risk Zones (Dynamic):**
    - 🟢 **Normal:** `p < {moderate_threshold:.2f}`
    - 🟠 **Moderate:** `{moderate_threshold:.2f} ≤ p < {critical_threshold:.2f}`
    - 🔴 **Critical:** `p ≥ {critical_threshold:.2f}`
    """
)
st.sidebar.markdown("---")
best_model = metrics["best_model"]
best_auc = metrics["models"][best_model]["test_roc_auc"]
st.sidebar.info(f"**Active Model:** {best_model}\n\n**Holdout ROC-AUC:** `{best_auc:.4f}`")

# ---------------- Filter Active Slice ----------------
mask = (
    (df["state"] == selected_state)
    & (df["date"].dt.date >= date_range[0])
    & (df["date"].dt.date <= date_range[1])
)
sub = df.loc[mask].copy().sort_values("date")

if sub.empty:
    st.warning("No records match the selected date range. Please widen the slider.")
    st.stop()

latest_row = sub.iloc[-1]
latest_date_str = latest_row["date"].strftime("%Y-%m-%d")
latest_7d_avg = float(latest_row["cases_7d_avg"])
baseline_thr = float(metrics["state_thresholds"][selected_state])
surge_prob = float(latest_row["surge_prob"])

if surge_prob >= critical_threshold:
    risk_label = "CRITICAL SURGE ALERT"
    risk_color = RED
    risk_bg = "#FDECEA"
    risk_badge = "🔴 Critical"
    protocols = [
        "**Activate Hospital Bed Surge Protocol:** Reserve +20% COVID-19 ward & ICU capacity immediately.",
        "**Public Health Advisory:** Issue congestion warnings for high-traffic transit stations & retail hubs.",
        "**Resource Reallocation:** Redeploy mobile vaccination/testing teams and fast-track RTK-Ag supply logistics.",
        "**Inter-Agency Escalation:** Trigger daily situational briefings with Jabatan Kesihatan Negeri (JKN) & PKD.",
    ]
elif surge_prob >= moderate_threshold:
    risk_label = "MODERATE ALERT"
    risk_color = AMBER
    risk_bg = "#FEF5E7"
    risk_badge = "🟠 Moderate"
    protocols = [
        "**Scale Testing Capacity:** Increase RTK-Ag & PCR screening throughput by **+15%** in hotspot districts.",
        "**District Readiness:** Alert Pejabat Kesihatan Daerah (PKD) and verify clinic triage workflows.",
        "**Pre-Stage Supplies:** Audit and pre-stage PPE, oxygen concentrators, and antiviral stock.",
        "**Enhanced Surveillance:** Monitor 7-day mobility rebounds in retail, transit, and workplace sectors.",
    ]
else:
    risk_label = "NORMAL SURVEILLANCE"
    risk_color = SDG3_GREEN
    risk_bg = "#EAF5E7"
    risk_badge = "🟢 Normal"
    protocols = [
        "**Routine Monitoring:** Maintain standard weekly epidemiological surveillance and reporting cadence.",
        "**Preventive Maintenance:** Keep baseline hospital surge plans updated and run quarterly stock checks.",
        "**Public Communication:** Share routine hygiene reminders and booster uptake updates.",
    ]

# ---------------- Row 1: Executive KPI Cards ----------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Active State</div>
            <div class="kpi-value">{selected_state}</div>
            <div class="kpi-sub">Latest window date: {latest_date_str}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    pct_vs_base = ((latest_7d_avg - baseline_thr) / baseline_thr) * 100.0 if baseline_thr else 0.0
    sign = "+" if pct_vs_base >= 0 else ""
    st.markdown(
        f"""<div class="kpi-card" style="border-top-color:#2E86AB;">
            <div class="kpi-label">Latest 7-Day Avg Cases</div>
            <div class="kpi-value">{latest_7d_avg:,.1f}</div>
            <div class="kpi-sub">{sign}{pct_vs_base:.1f}% vs. baseline threshold</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card" style="border-top-color:#6C5B7B;">
            <div class="kpi-label">Epidemic Baseline (75th Pct)</div>
            <div class="kpi-value">{baseline_thr:,.0f}</div>
            <div class="kpi-sub">State historical surge cutoff</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card" style="border-top-color:{risk_color};">
            <div class="kpi-label">Predicted 7d Surge Risk</div>
            <div class="kpi-value" style="color:{risk_color};">{surge_prob*100:.1f}%</div>
            <div class="kpi-sub">{risk_badge} · Cutoff: {critical_threshold*100:.0f}%</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

# ---------------- Row 2: Fever Chart + Risk Gauge ----------------
col_left, col_right = st.columns([2.2, 1.0])

with col_left:
    fig_fever = go.Figure()
    fig_fever.add_trace(
        go.Bar(
            x=sub["date"],
            y=sub["cases_new"],
            name="Daily New Cases",
            marker_color="rgba(46, 134, 171, 0.28)",
            hovertemplate="%{x|%Y-%m-%d}<br>Daily Cases: %{y:,.0f}<extra></extra>",
        )
    )
    fig_fever.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["cases_7d_avg"],
            name="7-Day Rolling Avg",
            mode="lines",
            line=dict(color=NAVY, width=2.6),
            hovertemplate="%{x|%Y-%m-%d}<br>7d Avg: %{y:,.1f}<extra></extra>",
        )
    )
    fig_fever.add_trace(
        go.Scatter(
            x=[sub["date"].min(), sub["date"].max()],
            y=[baseline_thr, baseline_thr],
            name=f"Baseline Threshold ({baseline_thr:,.0f})",
            mode="lines",
            line=dict(color=RED, width=2.0, dash="dash"),
        )
    )
    fig_fever.update_layout(
        title=f"Longitudinal Fever Chart — {selected_state}",
        xaxis_title="Date",
        yaxis_title="Reported Cases / Day",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=55, b=40),
        height=390,
        template="plotly_white",
    )
    st.plotly_chart(fig_fever, use_container_width=True)

with col_right:
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(surge_prob * 100.0, 1),
            number={"suffix": "%", "font": {"size": 34, "color": risk_color}},
            title={"text": f"<b>Early Warning Risk Gauge</b><br><span style='font-size:0.8em;color:{SLATE};'>{latest_date_str}</span>"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": SLATE},
                "bar": {"color": risk_color, "thickness": 0.28},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, moderate_threshold * 100], "color": "rgba(76, 159, 56, 0.25)"},
                    {"range": [moderate_threshold * 100, critical_threshold * 100], "color": "rgba(243, 156, 18, 0.28)"},
                    {"range": [critical_threshold * 100, 100], "color": "rgba(192, 57, 43, 0.28)"},
                ],
                "threshold": {
                    "line": {"color": RED, "width": 3},
                    "thickness": 0.85,
                    "value": critical_threshold * 100,
                },
            },
        )
    )
    fig_gauge.update_layout(height=390, margin=dict(l=25, r=25, t=60, b=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

# ---------------- Row 3: Prescriptive Alert Banner ----------------
protocol_html = "".join(f"<li style='margin-bottom:0.25rem;'>{p}</li>" for p in protocols)
# Convert **bold** markdown inside list items to <strong>
import re
protocol_html = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", protocol_html)

st.markdown(
    f"""
    <div class="alert-box" style="background-color:{risk_bg}; border-left-color:{risk_color};">
        <div style="font-weight:800; font-size:1.05rem; color:{risk_color}; margin-bottom:0.35rem;">
            PRESCRIPTIVE DECISION SUPPORT — {risk_label} ({selected_state}, p = {surge_prob:.3f})
        </div>
        <ul style="margin:0.25rem 0 0 1.2rem; color:#2C3E50; font-size:0.93rem;">
            {protocol_html}
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

# ---------------- Row 4: Diagnostic Panel ----------------
st.subheader("Diagnostic Analytics: Lagged Mobility Drivers")
diag_left, diag_right = st.columns(2)

with diag_left:
    corr_features = {
        "cases_7d_avg": "Cases (7d Avg)",
        "retail_rec_lag_7": "Retail (L7)",
        "retail_rec_lag_14": "Retail (L14)",
        "transit_lag_7": "Transit (L7)",
        "transit_lag_14": "Transit (L14)",
        "workplaces_lag_7": "Workplaces (L7)",
        "workplaces_lag_14": "Workplaces (L14)",
        "residential_lag_14": "Residential (L14)",
    }
    corr_df = sub[list(corr_features.keys())].corr()
    corr_df.index = list(corr_features.values())
    corr_df.columns = list(corr_features.values())

    fig_heat = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdYlGn_r",
        zmin=-1,
        zmax=1,
        title=f"Lagged Mobility Correlation Heatmap ({selected_state})",
        aspect="auto",
    )
    fig_heat.update_layout(height=390, margin=dict(l=30, r=20, t=50, b=30))
    st.plotly_chart(fig_heat, use_container_width=True)

with diag_right:
    lag_options = {
        "Retail & Recreation (14-Day Lag)": "retail_rec_lag_14",
        "Transit Stations (14-Day Lag)": "transit_lag_14",
        "Workplaces (14-Day Lag)": "workplaces_lag_14",
        "Residential (14-Day Lag)": "residential_lag_14",
        "Retail & Recreation (7-Day Lag)": "retail_rec_lag_7",
        "Transit Stations (7-Day Lag)": "transit_lag_7",
    }
    chosen_label = st.selectbox("Select Lagged Mobility Driver (X-Axis)", list(lag_options.keys()), index=0)
    chosen_col = lag_options[chosen_label]

    fig_scatter = px.scatter(
        sub,
        x=chosen_col,
        y="cases_new_capped",
        color="risk_zone",
        color_discrete_map={
            "Green (Normal)": SDG3_GREEN,
            "Amber (Moderate Alert)": AMBER,
            "Red (Critical Surge Alert)": RED,
        },
        trendline="ols",
        trendline_scope="overall",
        opacity=0.65,
        labels={
            chosen_col: f"{chosen_label} (% vs. Baseline)",
            "cases_new_capped": "Daily New Cases (1.5×IQR Capped)",
            "risk_zone": "Risk Zone",
        },
        title=f"{chosen_label} vs. Capped Cases ({selected_state})",
    )
    fig_scatter.update_layout(height=345, margin=dict(l=30, r=20, t=50, b=30), template="plotly_white")
    st.plotly_chart(fig_scatter, use_container_width=True)

# ---------------- Row 5: Model Performance Expander ----------------
with st.expander("Model Evaluation & Feature Importance (Holdout Test Set)"):
    m_cols = st.columns([1.3, 1.0])
    with m_cols[0]:
        rows = []
        for m_name, mv in metrics["models"].items():
            rows.append(
                {
                    "Model": m_name,
                    "CV ROC-AUC": f"{mv['cv_roc_auc_mean']:.4f} ± {mv['cv_roc_auc_std']:.4f}",
                    "Test ROC-AUC": f"{mv['test_roc_auc']:.4f}",
                    "Precision": f"{mv['precision']:.4f}",
                    "Recall": f"{mv['recall']:.4f}",
                    "F1-Score": f"{mv['f1_score']:.4f}",
                }
            )
        st.markdown(f"**Chronological Split:** Train `< {metrics['split_date']}` ({metrics['train_rows']:,} rows) · Test `≥ {metrics['split_date']}` ({metrics['test_rows']:,} rows)")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        cm = np.array(metrics["models"][best_model]["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred Normal (0)", "Pred Surge (1)"],
            y=["Actual Normal (0)", "Actual Surge (1)"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {best_model}",
        )
        fig_cm.update_layout(height=280, margin=dict(l=20, r=20, t=45, b=20), coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    with m_cols[1]:
        fi_df = pd.DataFrame(metrics["top_features"]).sort_values("importance", ascending=True)
        fig_fi = px.bar(
            fi_df,
            x="importance",
            y="feature",
            orientation="h",
            title=f"Top Predictive Features ({best_model})",
            color_discrete_sequence=[SDG3_GREEN],
        )
        fig_fi.update_layout(height=420, margin=dict(l=20, r=20, t=45, b=20), template="plotly_white")
        st.plotly_chart(fig_fi, use_container_width=True)

st.caption("Sources: Ministry of Health Malaysia (covid19-public GitHub) & Google COVID-19 Community Mobility Reports · BIT34503 Data Science (UTHM FSKTM).")
