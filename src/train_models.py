"""Stage 6: Train final validated ML models on all 2009–2026 transitions and persist artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.model_validation import make_model_factory


def train_final_models() -> dict:
    """Fit the winning model (plus MLR/Ridge for equation interpretability) on full historical data."""
    train_df = pd.read_csv(config.DATA_PROCESSED_DIR / "ml_training_dataset.csv")
    with open(config.TABLES_DIR / "04_validation_summary.json", encoding="utf-8") as f:
        val_sum = json.load(f)

    best_name = val_sum["best_model_name"]
    features = val_sum["selected_features"]
    X = train_df[features].values.astype(float)
    y = train_df["target_wickets"].values.astype(float)

    factories = make_model_factory()

    # Fit & save all non-baseline models so predictions/diagnostics are reproducible
    fitted_models = {}
    for m_name, builder in factories.items():
        if m_name.startswith("Baseline"):
            continue
        model = builder()
        model.fit(X, y)
        safe_slug = m_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, config.MODELS_DIR / f"{safe_slug}.joblib")
        fitted_models[m_name] = model

    best_model = fitted_models[best_name]
    joblib.dump(best_model, config.MODELS_DIR / "best_model.joblib")

    # Always extract exact OLS & Ridge equations for full interpretability
    mlr = fitted_models["Linear Regression (MLR)"]
    ridge_pipe = fitted_models["Ridge Regression"]
    ridge = ridge_pipe.named_steps["ridge"]
    scaler = ridge_pipe.named_steps["scaler"]

    # Unscale Ridge coefficients into raw feature units so users get exact real-unit equation!
    ridge_coef_raw = ridge.coef_ / scaler.scale_
    ridge_intercept_raw = float(ridge.intercept_ - np.sum(ridge.coef_ * scaler.mean_ / scaler.scale_))

    # Compute standardized beta (effect of +1 SD step in each feature) for apples-to-apples impact
    feat_means = X.mean(axis=0)
    feat_stds = X.std(axis=0)
    coef_rows = []
    for i, feat in enumerate(features):
        coef_rows.append(
            {
                "feature": feat,
                "train_mean": float(feat_means[i]),
                "train_std": float(feat_stds[i]),
                "ols_coef": float(mlr.coef_[i]),
                "ols_std_beta": float(mlr.coef_[i] * feat_stds[i]),
                "ridge_coef_raw": float(ridge_coef_raw[i]),
                "ridge_std_beta": float(ridge.coef_[i]),
            }
        )
    coef_df = pd.DataFrame(coef_rows).sort_values("ridge_std_beta", key=abs, ascending=False).reset_index(drop=True)
    coef_df.to_csv(config.TABLES_DIR / "05_linear_model_coefficients.csv", index=False)

    # Compute permutation importance on full training data & native importance if tree-based
    perm = permutation_importance(
        best_model,
        X,
        y,
        n_repeats=30,
        random_state=config.RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
    )
    imp_rows = []
    for i, feat in enumerate(features):
        native_imp = np.nan
        if hasattr(best_model, "feature_importances_"):
            native_imp = float(best_model.feature_importances_[i])
        elif best_name == "Ridge Regression":
            native_imp = float(abs(ridge.coef_[i]))
        elif best_name == "Linear Regression (MLR)":
            native_imp = float(abs(mlr.coef_[i] * feat_stds[i]))
        imp_rows.append(
            {
                "feature": feat,
                "perm_importance_rmse": float(perm.importances_mean[i]),
                "perm_importance_std": float(perm.importances_std[i]),
                "native_importance": native_imp,
                "ols_std_beta": float(mlr.coef_[i] * feat_stds[i]),
                "ridge_std_beta": float(ridge.coef_[i]),
            }
        )
    imp_df = pd.DataFrame(imp_rows).sort_values("perm_importance_rmse", ascending=False).reset_index(drop=True)
    imp_df.to_csv(config.TABLES_DIR / "05_feature_importance.csv", index=False)

    meta = {
        "best_model_name": best_name,
        "selected_features": features,
        "n_train": int(len(train_df)),
        "train_target_mean": float(y.mean()),
        "train_target_std": float(y.std()),
        "ols_intercept": float(mlr.intercept_),
        "ridge_alpha": float(ridge.alpha_),
        "ridge_intercept_raw": ridge_intercept_raw,
        "ols_equation_terms": [
            {"feature": f, "coef": float(mlr.coef_[i])} for i, f in enumerate(features)
        ],
        "ridge_equation_terms": [
            {"feature": f, "coef": float(ridge_coef_raw[i])} for i, f in enumerate(features)
        ],
    }
    with open(config.MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[Train] Trained {len(fitted_models)} models on n={len(train_df):,} bowler-seasons (2009–2026).")
    print(f"[Train] Best model saved: {best_name} | Ridge alpha={ridge.alpha_:.3f}")
    print(f"[Train] Mean target wickets in training set: {y.mean():.2f} (SD {y.std():.2f})")
    return meta


if __name__ == "__main__":
    train_final_models()
