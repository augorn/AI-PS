from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "model.pkl"


@lru_cache(maxsize=2)
def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `python PS/src/train_model.py` first."
        )
    return joblib.load(model_path)


def predict_one(feature_dict: dict, model_path: str | Path = DEFAULT_MODEL_PATH) -> float:
    artifact = load_model(str(model_path))
    feature_columns = artifact["feature_columns"]
    missing = [c for c in feature_columns if c not in feature_dict]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = pd.DataFrame([feature_dict])[feature_columns]
    pred = artifact["pipeline"].predict(X)[0]
    return float(pred)


if __name__ == "__main__":
    sample = {
        "acid_type": "HCl_HF",
        "permeability_md": 190.0,
        "porosity_frac": 0.21,
        "skin_factor": 5.0,
        "reservoir_pressure_bar": 242.0,
        "water_cut_percent": 41.0,
        "bottomhole_temp_c": 94.0,
        "perforation_depth_m": 3090.0,
        "acid_concentration_percent": 11.0,
        "acid_volume_m3": 34.0,
        "injection_rate_m3h": 5.2,
        "soak_time_h": 16.0,
        "pre_treatment_oil_rate_tpd": 36.0,
    }
    print(f"Predicted gain, %: {predict_one(sample):.2f}")

