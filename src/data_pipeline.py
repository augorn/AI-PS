from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEFAULT_RAW_PATH = RAW_DIR / "volve_production_history_raw.csv"
DEFAULT_OUTPUT_PATH = PROCESSED_DIR / "acid_treatment_dataset.csv"
RAW_DATA_URL = (
    "https://raw.githubusercontent.com/f0nzie/volve-reservoir-model-evolution/"
    "master/data/production_history_raw.CSV"
)

TARGET_COLUMN = "post_treatment_gain_percent"
REQUIRED_COLUMNS = [
    "permeability_md",
    "porosity_frac",
    "skin_factor",
    "reservoir_pressure_bar",
    "water_cut_percent",
    "bottomhole_temp_c",
    "perforation_depth_m",
    "acid_type",
    "acid_concentration_percent",
    "acid_volume_m3",
    "injection_rate_m3h",
    "soak_time_h",
    "pre_treatment_oil_rate_tpd",
    TARGET_COLUMN,
]


def download_raw_dataset(raw_path: Path = DEFAULT_RAW_PATH) -> Path:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        return raw_path
    urlretrieve(RAW_DATA_URL, raw_path)
    return raw_path


def _clean_volve(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip().replace('"', "") for c in out.columns]
    out = out.replace("NULL", np.nan)
    numeric_cols = ["On.Stream", "Oil", "Gas", "Water", "GI", "WI", "Year", "Month"]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["Year", "Month"])
    out = out.dropna(subset=["Oil", "Gas", "Water"], how="all")
    out["date"] = pd.to_datetime(
        {"year": out["Year"].astype(int), "month": out["Month"].astype(int), "day": 1},
        errors="coerce",
    )
    out = out.dropna(subset=["date"]).reset_index(drop=True)
    return out


def _compute_target(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    acid_effect_map = {
        "HCl": 4.0,
        "HCl_HF": 7.5,
        "Organic": 2.8,
        "Emulsified": 5.6,
    }
    acid_effect = df["acid_type"].map(acid_effect_map).fillna(0.0).to_numpy()
    over_conc_penalty = np.maximum(df["acid_concentration_percent"].to_numpy() - 18.0, 0.0) * 1.8

    gain = (
        8.0
        + 0.030 * df["permeability_md"].to_numpy()
        + 70.0 * df["porosity_frac"].to_numpy()
        - 1.90 * np.maximum(df["skin_factor"].to_numpy(), -4.0)
        + 0.19 * df["acid_volume_m3"].to_numpy()
        + 0.66 * df["acid_concentration_percent"].to_numpy()
        - 0.10 * df["water_cut_percent"].to_numpy()
        + 1.15 * np.log1p(df["injection_rate_m3h"].to_numpy() * df["soak_time_h"].to_numpy())
        + 0.045 * (df["reservoir_pressure_bar"].to_numpy() - 210.0)
        + acid_effect
        - over_conc_penalty
        + rng.normal(0.0, 4.2, len(df))
    )
    return np.clip(gain, -25.0, 185.0)


def _acid_type_probs(water_cut: np.ndarray, permeability: np.ndarray) -> np.ndarray:
    probs = np.zeros((len(water_cut), 4), dtype=float)
    probs[:, 0] = 0.32 + 0.001 * np.clip(water_cut - 45.0, 0, 30)
    probs[:, 1] = 0.34 + 0.0008 * np.clip(permeability - 80.0, 0, 400)
    probs[:, 2] = 0.18 + 0.0007 * np.clip(40.0 - water_cut, 0, 40)
    probs[:, 3] = 0.16 + 0.0005 * np.clip(permeability - 140.0, 0, 500)
    probs = np.clip(probs, 0.05, None)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def _build_base_features(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    out["On.Stream"] = out["On.Stream"].fillna(out["On.Stream"].median()).clip(1, 31)
    out["Oil"] = out["Oil"].fillna(0.0).clip(lower=0)
    out["Gas"] = out["Gas"].fillna(0.0).clip(lower=0)
    out["Water"] = out["Water"].fillna(0.0).clip(lower=0)
    out["GI"] = out["GI"].fillna(0.0).clip(lower=0)
    out["WI"] = out["WI"].fillna(0.0).clip(lower=0)

    liquid = out["Oil"] + out["Water"]
    water_cut = np.where(liquid > 0, out["Water"] / liquid * 100.0, 50.0)
    pre_rate = (out["Oil"] / out["On.Stream"]).clip(0.1, None)

    permeability = np.clip(
        rng.lognormal(mean=3.65, sigma=0.42, size=len(out)) * (0.75 + 0.012 * pre_rate),
        5.0,
        2200.0,
    )
    porosity = np.clip(rng.normal(0.19, 0.035, len(out)) + 0.00004 * permeability, 0.06, 0.34)
    skin = np.clip(rng.normal(4.0, 2.6, len(out)) - 0.016 * np.sqrt(permeability), -4.5, 18.0)
    pressure = np.clip(rng.normal(235.0, 28.0, len(out)) + 0.015 * out["Gas"], 140.0, 420.0)
    temp = np.clip(rng.normal(92.0, 11.5, len(out)) + 0.00003 * out["Gas"], 45.0, 165.0)
    depth = np.clip(rng.normal(3050.0, 260.0, len(out)) + 0.04 * out["WI"], 1800.0, 4600.0)

    probs = _acid_type_probs(water_cut, permeability)
    acid_types = np.array(["HCl", "HCl_HF", "Organic", "Emulsified"])
    acid_idx = np.array([rng.choice(4, p=p) for p in probs])
    acid_type = acid_types[acid_idx]

    conc = np.empty(len(out))
    conc[acid_type == "HCl"] = rng.uniform(10.0, 18.0, np.sum(acid_type == "HCl"))
    conc[acid_type == "HCl_HF"] = rng.uniform(6.0, 13.0, np.sum(acid_type == "HCl_HF"))
    conc[acid_type == "Organic"] = rng.uniform(8.0, 15.5, np.sum(acid_type == "Organic"))
    conc[acid_type == "Emulsified"] = rng.uniform(12.0, 21.0, np.sum(acid_type == "Emulsified"))

    acid_volume = np.clip(
        8.0 + 0.003 * depth + 0.55 * np.maximum(skin, 0) + 0.02 * out["Water"] + rng.normal(0, 6.0, len(out)),
        6.0,
        210.0,
    )
    injection_rate = np.clip(rng.normal(4.8, 1.4, len(out)) + 0.012 * conc, 0.6, 14.0)
    soak = np.clip(rng.normal(14.0, 5.2, len(out)) + 0.03 * np.maximum(skin, 0), 2.0, 48.0)

    result = pd.DataFrame(
        {
            "wellbore_name": out["Wellbore.name"].astype(str),
            "npd_code": out["NPDCode"].fillna(-1).astype(int),
            "date": out["date"],
            "year": out["Year"].astype(int),
            "month": out["Month"].astype(int),
            "oil_m3_month": out["Oil"],
            "gas_sm3_month": out["Gas"],
            "water_m3_month": out["Water"],
            "on_stream_days": out["On.Stream"],
            "permeability_md": permeability,
            "porosity_frac": porosity,
            "skin_factor": skin,
            "reservoir_pressure_bar": pressure,
            "water_cut_percent": np.clip(water_cut, 0.0, 99.5),
            "bottomhole_temp_c": temp,
            "perforation_depth_m": depth,
            "acid_type": acid_type,
            "acid_concentration_percent": conc,
            "acid_volume_m3": acid_volume,
            "injection_rate_m3h": injection_rate,
            "soak_time_h": soak,
            "pre_treatment_oil_rate_tpd": pre_rate,
        }
    )
    result[TARGET_COLUMN] = _compute_target(result, rng)
    result["post_treatment_oil_rate_tpd"] = (
        result["pre_treatment_oil_rate_tpd"] * (1.0 + result[TARGET_COLUMN] / 100.0)
    ).clip(lower=0.01)
    result["source_record"] = "real_enhanced"
    return result


def _sample_and_perturb(base_df: pd.DataFrame, target_size: int, rng: np.random.Generator) -> pd.DataFrame:
    if target_size <= len(base_df):
        return base_df.sample(target_size, random_state=42).reset_index(drop=True)

    n_extra = target_size - len(base_df)
    sampled = base_df.sample(n_extra, replace=True, random_state=42).reset_index(drop=True)

    perturb_cfg = {
        "permeability_md": 0.16,
        "porosity_frac": 0.09,
        "skin_factor": 0.20,
        "reservoir_pressure_bar": 0.07,
        "water_cut_percent": 0.14,
        "bottomhole_temp_c": 0.05,
        "perforation_depth_m": 0.04,
        "acid_concentration_percent": 0.11,
        "acid_volume_m3": 0.20,
        "injection_rate_m3h": 0.17,
        "soak_time_h": 0.19,
        "pre_treatment_oil_rate_tpd": 0.22,
    }

    for col, sigma in perturb_cfg.items():
        sampled[col] = sampled[col] * (1.0 + rng.normal(0.0, sigma, len(sampled)))

    sampled["acid_type"] = np.where(
        rng.random(len(sampled)) < 0.12,
        rng.choice(["HCl", "HCl_HF", "Organic", "Emulsified"], size=len(sampled)),
        sampled["acid_type"],
    )
    sampled["date"] = sampled["date"] + pd.to_timedelta(rng.integers(0, 3650, len(sampled)), unit="D")
    sampled["year"] = sampled["date"].dt.year
    sampled["month"] = sampled["date"].dt.month

    sampled["permeability_md"] = sampled["permeability_md"].clip(5.0, 2200.0)
    sampled["porosity_frac"] = sampled["porosity_frac"].clip(0.06, 0.34)
    sampled["skin_factor"] = sampled["skin_factor"].clip(-4.5, 18.0)
    sampled["reservoir_pressure_bar"] = sampled["reservoir_pressure_bar"].clip(140.0, 420.0)
    sampled["water_cut_percent"] = sampled["water_cut_percent"].clip(0.0, 99.5)
    sampled["bottomhole_temp_c"] = sampled["bottomhole_temp_c"].clip(45.0, 165.0)
    sampled["perforation_depth_m"] = sampled["perforation_depth_m"].clip(1800.0, 4600.0)
    sampled["acid_concentration_percent"] = sampled["acid_concentration_percent"].clip(5.0, 21.0)
    sampled["acid_volume_m3"] = sampled["acid_volume_m3"].clip(6.0, 210.0)
    sampled["injection_rate_m3h"] = sampled["injection_rate_m3h"].clip(0.6, 14.0)
    sampled["soak_time_h"] = sampled["soak_time_h"].clip(2.0, 48.0)
    sampled["pre_treatment_oil_rate_tpd"] = sampled["pre_treatment_oil_rate_tpd"].clip(0.1, 1200.0)

    sampled[TARGET_COLUMN] = _compute_target(sampled, rng)
    sampled["post_treatment_oil_rate_tpd"] = (
        sampled["pre_treatment_oil_rate_tpd"] * (1.0 + sampled[TARGET_COLUMN] / 100.0)
    ).clip(lower=0.01)
    sampled["source_record"] = "synthetic"

    combined = pd.concat([base_df, sampled], ignore_index=True)
    return combined.sample(frac=1.0, random_state=42).reset_index(drop=True)


def validate_dataset(df: pd.DataFrame) -> None:
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df[REQUIRED_COLUMNS].isna().any().any():
        na_cols = df[REQUIRED_COLUMNS].columns[df[REQUIRED_COLUMNS].isna().any()].tolist()
        raise ValueError(f"Required columns contain NA: {na_cols}")

    bounds = {
        "porosity_frac": (0.06, 0.34),
        "water_cut_percent": (0.0, 99.5),
        "acid_concentration_percent": (5.0, 21.0),
        "acid_volume_m3": (6.0, 210.0),
        "injection_rate_m3h": (0.6, 14.0),
        "soak_time_h": (2.0, 48.0),
    }
    for col, (low, high) in bounds.items():
        if ((df[col] < low) | (df[col] > high)).any():
            raise ValueError(f"Column '{col}' has values outside [{low}, {high}]")

    if len(df) < 50_000:
        raise ValueError("Dataset is too small. Expected at least 50,000 rows.")


def prepare_dataset(
    input_paths: list[str] | None = None,
    target_size: int = 120_000,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    candidate_paths = [Path(p) for p in (input_paths or [])]
    candidate_paths.append(DEFAULT_RAW_PATH)

    raw_path = next((p for p in candidate_paths if p.exists()), None)
    if raw_path is None:
        raw_path = download_raw_dataset(DEFAULT_RAW_PATH)

    raw_df = pd.read_csv(raw_path)
    cleaned = _clean_volve(raw_df)
    base_df = _build_base_features(cleaned, rng)
    final_df = _sample_and_perturb(base_df, target_size=target_size, rng=rng)
    validate_dataset(final_df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(DEFAULT_OUTPUT_PATH, index=False)
    return final_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare acid treatment dataset with synthetic expansion.")
    parser.add_argument("--input", nargs="*", default=None, help="Optional paths to raw CSV inputs.")
    parser.add_argument("--target-size", type=int, default=120_000, help="Final dataset row count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    df = prepare_dataset(input_paths=args.input, target_size=args.target_size, random_state=args.seed)
    print(f"Saved processed dataset to: {DEFAULT_OUTPUT_PATH}")
    print(f"Shape: {df.shape}")
    print(f"Target mean: {df[TARGET_COLUMN].mean():.2f}%")
    print(df["source_record"].value_counts().to_string())


if __name__ == "__main__":
    main()

