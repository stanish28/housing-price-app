"""Housing Price Intelligence App — Streamlit UI.

Run with: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.calibration import CALIBRATION
from src.predict import (
    MODEL_CHOICES,
    load_metrics,
    predict_price,
    reference_row,
)
from src.preprocessing import load_data

st.set_page_config(
    page_title="Housing Price Intelligence",
    page_icon="🏠",
    layout="wide",
)


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_data()


@st.cache_data
def get_metrics() -> dict:
    return load_metrics()


df = get_data()
metrics = get_metrics()
ref = reference_row()

NEIGHBORHOODS = sorted(df["Neighborhood"].dropna().unique().tolist())

st.title("🏠 Housing Price Intelligence")
st.caption(
    "Predicting Ames, Iowa residential property values · CMPE 188 · "
    "Tanish Shah & Dorian Vail"
)

# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Property details")
    gr_liv_area = st.slider(
        "Above-grade living area (sq ft)", 400, 5500, int(ref["GrLivArea"]), step=50
    )
    lot_area = st.number_input(
        "Lot area (sq ft)", min_value=1000, max_value=215000,
        value=int(ref["LotArea"]), step=500,
    )
    bedrooms = st.slider("Bedrooms (above grade)", 0, 8, int(ref["BedroomAbvGr"]))
    full_bath = st.slider("Full bathrooms", 0, 4, int(ref["FullBath"]))
    half_bath = st.slider("Half bathrooms", 0, 3, int(ref["HalfBath"]))
    year_built = st.slider("Year built", 1872, 2010, int(ref["YearBuilt"]))
    year_remod = st.slider(
        "Year remodeled", 1950, 2010, int(ref["YearRemodAdd"])
    )
    garage_cars = st.slider("Garage size (cars)", 0, 4, int(ref["GarageCars"]))
    overall_qual = st.slider("Overall quality (1–10)", 1, 10, int(ref["OverallQual"]))
    neighborhood = st.selectbox(
        "Neighborhood",
        NEIGHBORHOODS,
        index=NEIGHBORHOODS.index(ref["Neighborhood"])
        if ref["Neighborhood"] in NEIGHBORHOODS
        else 0,
    )
    model_label = st.selectbox(
        "Model", list(MODEL_CHOICES.keys()), index=2  # default XGBoost
    )

    st.divider()
    st.subheader("Inflate to today's $")
    inflate = st.toggle(
        f"Apply FHFA HPI calibration (×{CALIBRATION.multiplier:.3f})",
        value=False,
        help=(
            f"The Ames dataset spans 2006–2010. This toggle scales every dollar "
            f"value by the FHFA All-Transactions HPI ratio between the sales-weighted "
            f"training average ({CALIBRATION.training_avg_hpi:.1f}) and the latest "
            f"available index ({CALIBRATION.latest_hpi:.2f}, {CALIBRATION.latest_period}). "
            f"Single MSA-wide scalar — does not capture neighborhood-level drift."
        ),
    )

user_inputs = {
    "GrLivArea": gr_liv_area,
    "LotArea": lot_area,
    "BedroomAbvGr": bedrooms,
    "FullBath": full_bath,
    "HalfBath": half_bath,
    "YearBuilt": year_built,
    "YearRemodAdd": year_remod,
    "GarageCars": garage_cars,
    "OverallQual": overall_qual,
    "Neighborhood": neighborhood,
}

raw_predicted = predict_price(user_inputs, model_label)
raw_nbhd_prices = df.loc[df["Neighborhood"] == neighborhood, "SalePrice"]

scale = CALIBRATION.multiplier if inflate else 1.0
era_label = CALIBRATION.latest_period if inflate else "2006–2010 (training era)"

predicted = raw_predicted * scale
nbhd_prices = raw_nbhd_prices * scale
nbhd_mean = (
    float(nbhd_prices.mean()) if len(nbhd_prices) else float(df["SalePrice"].mean()) * scale
)
delta = predicted - nbhd_mean

# ─── Tabs ───────────────────────────────────────────────────────────────────
tab_pred, tab_imp, tab_models, tab_eda = st.tabs(
    ["💰 Prediction", "📊 Why this price", "⚖️ Model comparison", "🔎 Data insights"]
)

with tab_pred:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted price", f"${predicted:,.0f}", delta=f"{delta:+,.0f} vs neighborhood")
    c2.metric(f"{neighborhood} avg", f"${nbhd_mean:,.0f}")
    c3.metric("Model", model_label)
    c4.metric("Dollar era", era_label)

    if inflate:
        st.info(
            f"Prices scaled by **×{CALIBRATION.multiplier:.3f}** using FHFA All-Transactions "
            f"HPI for the Ames, IA MSA "
            f"({CALIBRATION.training_avg_hpi:.1f} → {CALIBRATION.latest_hpi:.2f}, "
            f"{CALIBRATION.latest_period}). Raw model output: "
            f"**${raw_predicted:,.0f}** in training-era dollars. "
            f"[Source]({CALIBRATION.source_url})"
        )
    else:
        st.caption(
            "Predictions shown in 2006–2010 dollars (the training era). "
            "Toggle **Inflate to today's $** in the sidebar to apply the FHFA HPI calibration."
        )

    st.subheader(f"How this property compares in {neighborhood}")
    if len(nbhd_prices) >= 1:
        fig = px.histogram(
            nbhd_prices, nbins=20, title=f"Sale price distribution — {neighborhood}",
            labels={"value": "Sale price ($)"},
        )
        fig.add_vline(x=predicted, line_dash="dash", line_color="red",
                      annotation_text="Your prediction", annotation_position="top")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough comparable sales in this neighborhood.")

    with st.expander("Show all input values used"):
        st.json(user_inputs)

with tab_imp:
    st.subheader(f"Top features driving {model_label}")
    key = MODEL_CHOICES[model_label]
    if key in metrics["top_features"]:
        imp_df = pd.DataFrame(metrics["top_features"][key]).head(15)
        imp_df = imp_df.sort_values("importance")
        fig = px.bar(
            imp_df, x="importance", y="feature", orientation="h",
            title="Feature importance (top 15)",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Tree-based feature importance. Linear Regression coefficients are not "
            "directly comparable, so importance is shown for tree models only."
        )
    else:
        st.info("Feature importance is only available for tree-based models. "
                "Switch to Random Forest or XGBoost in the sidebar.")

with tab_models:
    st.subheader(f"Test-set performance across models — {era_label}")
    rows = []
    for name, scores in metrics["models"].items():
        label = next(k for k, v in MODEL_CHOICES.items() if v == name)
        rows.append({
            "Model": label,
            "rmse": scores["rmse"] * scale,
            "mae": scores["mae"] * scale,
            "r2": scores["r2"],  # scale-invariant
        })
    perf = pd.DataFrame(rows)
    if inflate:
        st.caption(
            f"RMSE and MAE scaled by ×{CALIBRATION.multiplier:.3f} (FHFA HPI). "
            "R² is unchanged — it is a scale-invariant metric."
        )
    st.dataframe(
        perf.style.format({"rmse": "${:,.0f}", "mae": "${:,.0f}", "r2": "{:.3f}"}),
        use_container_width=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(
        px.bar(perf, x="Model", y="rmse", title="RMSE (lower is better)"),
        use_container_width=True,
    )
    c2.plotly_chart(
        px.bar(perf, x="Model", y="mae", title="MAE (lower is better)"),
        use_container_width=True,
    )
    c3.plotly_chart(
        px.bar(perf, x="Model", y="r2", title="R² (higher is better)"),
        use_container_width=True,
    )

with tab_eda:
    df_eda = df.copy()
    df_eda["SalePrice"] = df_eda["SalePrice"] * scale

    st.subheader(f"Sale price distribution — {era_label}")
    st.plotly_chart(
        px.histogram(df_eda, x="SalePrice", nbins=50, title="All Ames sales"),
        use_container_width=True,
    )

    st.subheader(f"Price by neighborhood — {era_label}")
    order = df_eda.groupby("Neighborhood")["SalePrice"].median().sort_values().index.tolist()
    st.plotly_chart(
        px.box(df_eda, x="Neighborhood", y="SalePrice", category_orders={"Neighborhood": order}),
        use_container_width=True,
    )

    st.subheader("Correlation with SalePrice (top numeric features)")
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()["SalePrice"].drop("SalePrice").abs().sort_values(ascending=False).head(15)
    st.plotly_chart(
        px.bar(corr[::-1], orientation="h",
               title="|Pearson correlation| with SalePrice",
               labels={"value": "|correlation|", "index": "feature"}),
        use_container_width=True,
    )
