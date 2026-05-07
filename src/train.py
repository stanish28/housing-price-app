"""Train and persist Linear, Random Forest, and XGBoost regressors on Ames."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from src.preprocessing import (
    build_preprocessor,
    get_feature_names,
    inv_log_target,
    load_data,
    log_target,
    split_features_target,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    df = load_data()
    X, y = split_features_target(df)
    y_log = log_target(y)

    X_train, X_test, y_train_log, y_test_log = train_test_split(
        X, y_log, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(X)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor)

    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")

    models = {
        "linear": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "xgboost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        ),
    }

    metrics: dict = {"models": {}, "feature_names": feature_names}
    y_test = inv_log_target(y_test_log)

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_t, y_train_log)
        pred_log = model.predict(X_test_t)
        pred = inv_log_target(pred_log)
        metrics["models"][name] = _scores(y_test, pred)
        joblib.dump(model, MODELS_DIR / f"{name}.pkl")
        print(f"  {name}: {metrics['models'][name]}")

    importances: dict[str, list] = {}
    for name in ("random_forest", "xgboost"):
        model = models[name]
        imp = getattr(model, "feature_importances_", None)
        if imp is None:
            continue
        order = np.argsort(imp)[::-1][:20]
        importances[name] = [
            {"feature": feature_names[i], "importance": float(imp[i])} for i in order
        ]
    metrics["top_features"] = importances

    with (MODELS_DIR / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    print("\nDone. Saved to", MODELS_DIR)


if __name__ == "__main__":
    main()
