"""Prediction helpers for the Streamlit app."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import inv_log_target, load_data

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_CHOICES = {
    "Linear Regression": "linear",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
}


@lru_cache(maxsize=1)
def load_preprocessor():
    return joblib.load(MODELS_DIR / "preprocessor.pkl")


@lru_cache(maxsize=4)
def load_model(key: str):
    return joblib.load(MODELS_DIR / f"{key}.pkl")


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    with (MODELS_DIR / "metrics.json").open() as f:
        return json.load(f)


@lru_cache(maxsize=1)
def reference_row() -> pd.Series:
    """A 'typical' Ames row: numeric medians + categorical modes.

    Used to fill in fields the user does not edit in the UI.
    """
    df = load_data().drop(columns=["SalePrice"])
    row = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            row[col] = df[col].median()
        else:
            row[col] = df[col].mode().iloc[0]
    return pd.Series(row)


def predict_price(user_inputs: dict, model_label: str) -> float:
    base = reference_row().copy()
    for k, v in user_inputs.items():
        base[k] = v
    X = pd.DataFrame([base])
    pre = load_preprocessor()
    Xt = pre.transform(X)
    model = load_model(MODEL_CHOICES[model_label])
    pred_log = model.predict(Xt)
    return float(inv_log_target(pred_log)[0])
