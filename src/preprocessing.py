"""Preprocessing pipeline for the Ames Housing dataset.

Builds a sklearn ColumnTransformer that:
  - imputes + scales numeric columns
  - imputes + one-hot encodes categorical columns

Target (SalePrice) is log1p-transformed during training; predictions are
expm1-inverted at inference time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "AmesHousing.csv"
TARGET = "SalePrice"
DROP_COLS = ["Order", "PID"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])


def split_features_target(df: pd.DataFrame):
    y = df[TARGET].astype(float)
    X = df.drop(columns=[TARGET])
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    names: list[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            ohe = trans.named_steps["onehot"]
            names.extend(ohe.get_feature_names_out(cols).tolist())
    return names


def log_target(y: pd.Series) -> np.ndarray:
    return np.log1p(y.to_numpy())


def inv_log_target(y_log: np.ndarray) -> np.ndarray:
    return np.expm1(y_log)
