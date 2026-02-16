from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from src.data_pipeline import TARGET_COLUMN, prepare_dataset
except ModuleNotFoundError:
    from data_pipeline import TARGET_COLUMN, prepare_dataset


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DATASET_PATH = ROOT_DIR / "data" / "processed" / "acid_treatment_dataset.csv"
TEST_PRED_PATH = ROOT_DIR / "data" / "processed" / "test_predictions.csv"
MODEL_PATH = ROOT_DIR / "models" / "model.pkl"
META_PATH = ROOT_DIR / "models" / "metadata.json"
FEATURE_IMPORTANCE_PATH = ROOT_DIR / "models" / "feature_importance.csv"

CATEGORICAL_FEATURES = ["acid_type"]
NUMERIC_FEATURES = [
    "permeability_md",
    "porosity_frac",
    "skin_factor",
    "reservoir_pressure_bar",
    "water_cut_percent",
    "bottomhole_temp_c",
    "perforation_depth_m",
    "acid_concentration_percent",
    "acid_volume_m3",
    "injection_rate_m3h",
    "soak_time_h",
    "pre_treatment_oil_rate_tpd",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def _build_rf_pipeline(random_state: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def _build_gb_pipeline(random_state: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    model = GradientBoostingRegressor(random_state=random_state, n_estimators=160, learning_rate=0.05, max_depth=3)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def _extract_feature_importance(rf_pipeline: Pipeline) -> pd.DataFrame:
    preprocessor: ColumnTransformer = rf_pipeline.named_steps["preprocessor"]
    model: RandomForestRegressor = rf_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)


def train_and_evaluate(df: pd.DataFrame, target_col: str = TARGET_COLUMN, random_state: int = 42) -> dict:
    for col in FEATURE_COLUMNS + [target_col]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    X = df[FEATURE_COLUMNS]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, shuffle=True
    )

    rf_pipeline = _build_rf_pipeline(random_state=random_state)
    rf_pipeline.fit(X_train, y_train)
    rf_pred = rf_pipeline.predict(X_test)
    rf_metrics = _evaluate(y_test, rf_pred)

    gb_pipeline = _build_gb_pipeline(random_state=random_state)
    gb_pipeline.fit(X_train, y_train)
    gb_pred = gb_pipeline.predict(X_test)
    gb_metrics = _evaluate(y_test, gb_pred)

    cv = KFold(n_splits=3, shuffle=True, random_state=random_state)
    cv_size = min(35_000, len(X_train))
    cv_idx = y_train.sample(cv_size, random_state=random_state).index
    cv_r2 = cross_val_score(
        _build_rf_pipeline(random_state=random_state),
        X_train.loc[cv_idx],
        y_train.loc[cv_idx],
        cv=cv,
        scoring="r2",
        n_jobs=-1,
    )

    pred_df = X_test.copy()
    pred_df["actual"] = y_test.to_numpy()
    pred_df["predicted"] = rf_pred
    pred_df["residual"] = pred_df["actual"] - pred_df["predicted"]

    feature_importance_df = _extract_feature_importance(rf_pipeline)

    return {
        "rf_pipeline": rf_pipeline,
        "rf_metrics": rf_metrics,
        "gb_metrics": gb_metrics,
        "cv_r2_mean": float(np.mean(cv_r2)),
        "cv_r2_std": float(np.std(cv_r2)),
        "predictions": pred_df,
        "feature_importance": feature_importance_df,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "feature_columns": FEATURE_COLUMNS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ML model for acid treatment gain prediction.")
    parser.add_argument("--dataset-path", type=str, default=str(PROCESSED_DATASET_PATH))
    parser.add_argument("--target", type=str, default=TARGET_COLUMN)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}. Building it first.")
        prepare_dataset(target_size=120_000, random_state=args.seed)
        dataset_path = PROCESSED_DATASET_PATH

    df = pd.read_csv(dataset_path)
    result = train_and_evaluate(df, target_col=args.target, random_state=args.seed)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_PRED_PATH.parent.mkdir(parents=True, exist_ok=True)

    model_artifact = {
        "model_type": "RandomForestRegressor",
        "pipeline": result["rf_pipeline"],
        "feature_columns": result["feature_columns"],
        "target_column": args.target,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(model_artifact, MODEL_PATH)

    result["predictions"].to_csv(TEST_PRED_PATH, index=False)
    result["feature_importance"].to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    metadata = {
        "project": "Acid treatment ML",
        "model_type": "RandomForestRegressor",
        "benchmark_model_type": "GradientBoostingRegressor",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(Path("data") / "processed" / dataset_path.name),
        "dataset_rows": int(len(df)),
        "target_column": args.target,
        "feature_columns": result["feature_columns"],
        "train_size": result["train_size"],
        "test_size": result["test_size"],
        "metrics": {
            "random_forest_test": result["rf_metrics"],
            "gradient_boosting_test": result["gb_metrics"],
            "random_forest_cv_r2": {
                "mean": result["cv_r2_mean"],
                "std": result["cv_r2_std"],
            },
        },
        "artifacts": {
            "model_path": str(Path("models") / MODEL_PATH.name),
            "test_predictions_path": str(Path("data") / "processed" / TEST_PRED_PATH.name),
            "feature_importance_path": str(Path("models") / FEATURE_IMPORTANCE_PATH.name),
        },
    }
    with META_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metadata saved to: {META_PATH}")
    print("RandomForest metrics:", result["rf_metrics"])
    print("GradientBoosting metrics:", result["gb_metrics"])


if __name__ == "__main__":
    main()
