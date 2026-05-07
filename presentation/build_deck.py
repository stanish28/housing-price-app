"""Generate the CMPE 188 presentation deck.

Produces:
  - presentation/assets/*.png  (chart images)
  - presentation/CMPE188_Housing_Price.pptx
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import load_data  # noqa: E402

ASSETS = Path(__file__).parent / "assets"
ASSETS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


# ─── Charts ─────────────────────────────────────────────────────────────────
def make_charts(df: pd.DataFrame, metrics: dict) -> dict[str, Path]:
    paths = {}

    plt.figure(figsize=(7, 4))
    sns.histplot(df["SalePrice"], bins=40, kde=True, color="steelblue")
    plt.title("Ames Sale Price Distribution")
    plt.xlabel("Sale price ($)")
    plt.tight_layout()
    p = ASSETS / "price_dist.png"
    plt.savefig(p, dpi=140)
    plt.close()
    paths["price_dist"] = p

    numeric = df.select_dtypes(include="number")
    top = (
        numeric.corr()["SalePrice"].drop("SalePrice").abs()
        .sort_values(ascending=False).head(12)
    )
    plt.figure(figsize=(7, 4))
    sns.barplot(x=top.values, y=top.index, color="steelblue")
    plt.title("Top features by |correlation| with SalePrice")
    plt.xlabel("|Pearson correlation|")
    plt.tight_layout()
    p = ASSETS / "corr.png"
    plt.savefig(p, dpi=140)
    plt.close()
    paths["corr"] = p

    perf = pd.DataFrame(metrics["models"]).T.reset_index().rename(columns={"index": "model"})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, col, color in zip(axes, ["rmse", "mae", "r2"], ["#d62728", "#ff7f0e", "#2ca02c"]):
        sns.barplot(data=perf, x="model", y=col, ax=ax, color=color)
        ax.set_title(col.upper())
        ax.set_xlabel("")
    plt.tight_layout()
    p = ASSETS / "model_compare.png"
    plt.savefig(p, dpi=140)
    plt.close()
    paths["model_compare"] = p

    xgb = pd.DataFrame(metrics["top_features"]["xgboost"]).head(12)
    plt.figure(figsize=(7, 4.5))
    sns.barplot(data=xgb.iloc[::-1], x="importance", y="feature", color="darkorange")
    plt.title("XGBoost — top features")
    plt.tight_layout()
    p = ASSETS / "feat_imp.png"
    plt.savefig(p, dpi=140)
    plt.close()
    paths["feat_imp"] = p

    return paths


# ─── Slide helpers ──────────────────────────────────────────────────────────
PRIMARY = RGBColor(0x0B, 0x3D, 0x91)
TEXT = RGBColor(0x22, 0x22, 0x22)


def add_title_slide(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    left, top, width, height = Inches(0.6), Inches(2.0), Inches(12.4), Inches(2.0)
    tx = slide.shapes.add_textbox(left, top, width, height).text_frame
    tx.word_wrap = True
    p = tx.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(44); r.font.bold = True; r.font.color.rgb = PRIMARY
    p2 = tx.add_paragraph()
    p2.add_run().text = subtitle
    p2.runs[0].font.size = Pt(22)
    p2.runs[0].font.color.rgb = TEXT
    return slide


def add_bullets_slide(prs, title, bullets, *, footnote=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, title)
    body = slide.shapes.add_textbox(Inches(0.6), Inches(1.2), Inches(12.4), Inches(5.5)).text_frame
    body.word_wrap = True
    for i, b in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = f"• {b}"
        p.runs[0].font.size = Pt(20)
        p.runs[0].font.color.rgb = TEXT
        p.space_after = Pt(8)
    if footnote:
        f = slide.shapes.add_textbox(Inches(0.6), Inches(6.8), Inches(12.4), Inches(0.5)).text_frame
        f.text = footnote
        f.paragraphs[0].runs[0].font.size = Pt(12)
        f.paragraphs[0].runs[0].font.italic = True
    return slide


def add_image_slide(prs, title, image_path, caption=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, title)
    slide.shapes.add_picture(
        str(image_path), Inches(1.5), Inches(1.3), width=Inches(10.0)
    )
    if caption:
        c = slide.shapes.add_textbox(Inches(0.6), Inches(6.7), Inches(12.4), Inches(0.5)).text_frame
        c.text = caption
        c.paragraphs[0].alignment = PP_ALIGN.CENTER
        c.paragraphs[0].runs[0].font.size = Pt(14)
        c.paragraphs[0].runs[0].font.italic = True
    return slide


def add_table_slide(prs, title, headers, rows):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_title(slide, title)
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table = slide.shapes.add_table(
        n_rows, n_cols, Inches(1.5), Inches(1.5), Inches(10.0), Inches(0.6 * n_rows)
    ).table
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        cell.text_frame.paragraphs[0].runs[0].font.bold = True
        cell.text_frame.paragraphs[0].runs[0].font.size = Pt(18)
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(v)
            cell.text_frame.paragraphs[0].runs[0].font.size = Pt(16)
    return slide


def _add_title(slide, text):
    tx = slide.shapes.add_textbox(Inches(0.6), Inches(0.3), Inches(12.4), Inches(0.8)).text_frame
    tx.text = text
    r = tx.paragraphs[0].runs[0]
    r.font.size = Pt(32); r.font.bold = True; r.font.color.rgb = PRIMARY


# ─── Main ───────────────────────────────────────────────────────────────────
def main() -> None:
    df = load_data()
    with (ROOT / "models" / "metrics.json").open() as f:
        metrics = json.load(f)
    charts = make_charts(df, metrics)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    add_title_slide(
        prs,
        "Housing Price Intelligence App",
        "Predicting Residential Property Values Using Socioeconomic and Structural Features\n"
        "Tanish Shah · Dorian Vail · CMPE 188",
    )

    add_bullets_slide(prs, "Problem statement & goal", [
        "Buyers, sellers, and agents need transparent, interpretable price estimates.",
        "Commercial tools (Zestimate, Redfin Estimate) are black boxes — users see a number, not the why.",
        "Goal: build an ML web app that predicts a home's sale price AND explains the drivers.",
        "Why it matters: more informed offers, better counter-offers, and a teaching tool for ML interpretability.",
    ])

    add_bullets_slide(prs, "Approach, methods & materials", [
        "Dataset: Ames Housing (Dean De Cock) — 2,930 properties, 80+ features.",
        "Models compared: Linear Regression, Random Forest, XGBoost.",
        "Pipeline: median/mode imputation → one-hot encoding → standard scaling → log1p target.",
        "Stack: scikit-learn, XGBoost, pandas; Streamlit for the interactive web demo.",
        "Interpretability: tree feature importance, neighborhood comparisons, model-vs-model charts.",
    ])

    add_bullets_slide(prs, "Dataset & features", [
        f"Rows: {df.shape[0]:,}  ·  Columns: {df.shape[1]:,}  ·  Target: SalePrice",
        "Structural: GrLivArea, LotArea, BedroomAbvGr, FullBath, YearBuilt, GarageCars, OverallQual.",
        f"Socioeconomic proxy: Neighborhood ({df['Neighborhood'].nunique()} categories) — captures location/income effects.",
        "All public, no proprietary data — meets proposal constraints.",
    ])

    add_image_slide(prs, "EDA — sale price distribution", charts["price_dist"],
                    caption="Right-skewed; we train on log1p(SalePrice) for better linear-model behavior.")

    add_image_slide(prs, "EDA — top correlations with SalePrice", charts["corr"],
                    caption="OverallQual and GrLivArea dominate the linear signal.")

    m = metrics["models"]
    rows = [
        ["Linear Regression",
         f"${m['linear']['rmse']:,.0f}",
         f"${m['linear']['mae']:,.0f}",
         f"{m['linear']['r2']:.3f}"],
        ["Random Forest",
         f"${m['random_forest']['rmse']:,.0f}",
         f"${m['random_forest']['mae']:,.0f}",
         f"{m['random_forest']['r2']:.3f}"],
        ["XGBoost",
         f"${m['xgboost']['rmse']:,.0f}",
         f"${m['xgboost']['mae']:,.0f}",
         f"{m['xgboost']['r2']:.3f}"],
    ]
    add_table_slide(prs, "Model comparison — test set",
                    ["Model", "RMSE", "MAE", "R²"], rows)

    add_image_slide(prs, "Model comparison — visual", charts["model_compare"],
                    caption="XGBoost wins on RMSE / MAE / R² — captures non-linear feature interactions.")

    add_image_slide(prs, "Feature importance (XGBoost)", charts["feat_imp"],
                    caption="Quality, living area, and neighborhood encodings dominate.")

    add_bullets_slide(prs, "Live demo — Streamlit app", [
        "Sidebar: enter property details + pick a model (LR / RF / XGB).",
        "Tab 1: predicted price + delta vs neighborhood average + price distribution.",
        "Tab 2: feature importance for the chosen model.",
        "Tab 3: side-by-side model performance.",
        "Tab 4: EDA — price distribution, neighborhood boxplot, correlations.",
    ], footnote="Run locally with: streamlit run app.py")

    add_bullets_slide(prs, "Challenges & changes in direction", [
        "Pivoted from Zillow → Ames: Zillow's ZHVI is region-level time-series and lacks per-property structural features needed for an 'enter your house' demo.",
        "Narrowed the socioeconomic angle to the Neighborhood column — adding Census joins ballooned scope without much accuracy gain.",
        "Skewed target hurt Linear Regression badly; switching to log1p(SalePrice) lifted Linear R² substantially.",
        "Apple Silicon: XGBoost needed `brew install libomp` to load — documented in README.",
    ])

    add_bullets_slide(prs, "Final submission plan", [
        "DONE: data pipeline, 3 trained models, Streamlit app, EDA notebook, this deck.",
        "REMAINING: UI polish (input validation, layout tweaks), short written report, demo rehearsal.",
        "HOW: 1 evening on UI polish; report from this deck + notebook; rehearse twice before in-class demo.",
        "Final deliverables: GitHub repo with code, models, notebook, README, deck, and report.",
    ])

    add_bullets_slide(prs, "References", [
        "Dean De Cock — Ames, Iowa: Alternative to the Boston Housing Data (JSE 2011).",
        "Zillow Research Data — https://www.zillow.com/research/data/",
        "scikit-learn — https://scikit-learn.org",
        "XGBoost — https://xgboost.readthedocs.io",
        "Streamlit — https://docs.streamlit.io",
    ])

    out = Path(__file__).parent / "CMPE188_Housing_Price.pptx"
    prs.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
