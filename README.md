# Acid Treatment ML Project (isolated in `PS`)

## Goal
Build an end-to-end ML project that predicts post-treatment production gain after acid stimulation.

- Task type: regression
- Main model: `RandomForestRegressor`
- Target: `post_treatment_gain_percent`
- UI: Streamlit dashboard with metrics and visual analytics

## Data strategy
This project uses a hybrid dataset:

1. **Real public base data**:
   - Volve field production history
   - Repository: https://github.com/f0nzie/volve-reservoir-model-evolution
   - Raw CSV: `data/production_history_raw.CSV`
2. **Synthetic expansion**:
   - Additional rows generated from real distribution anchors
   - Engineering constraints are applied for all generated features
   - Final dataset size defaults to `120,000` rows

The project includes both original-derived and synthetic records in `source_record`.

## Project structure
```text
PS/
  app_dashboard.py
  requirements.txt
  README.md
  data/
    raw/
      volve_production_history_raw.csv
    processed/
      acid_treatment_dataset.csv
      test_predictions.csv
  models/
    model.pkl
    metadata.json
    feature_importance.csv
  src/
    data_pipeline.py
    train_model.py
    inference.py
```

## Quick start (PowerShell, from `PS` folder)

```powershell
cd "c:\Users\Ainur\Downloads\Учеба\Искусственный интеллект\PS"
.\start.ps1
```

This script creates/uses `PS\.venv_ps`, installs requirements, builds data/model if missing, and starts Streamlit on `http://localhost:8506`.

## Manual run (optional)
From repository root:

```powershell
.\PS\.venv_ps\Scripts\python.exe .\PS\src\data_pipeline.py
.\PS\.venv_ps\Scripts\python.exe .\PS\src\train_model.py
.\PS\.venv_ps\Scripts\python.exe -m streamlit run .\PS\app_dashboard.py --server.port 8506
```

## Public interfaces
- `prepare_dataset(input_paths) -> pd.DataFrame` in `PS/src/data_pipeline.py`
- `train_and_evaluate(df, target_col) -> dict` in `PS/src/train_model.py`
- `predict_one(feature_dict) -> float` in `PS/src/inference.py`

## Validation and acceptance checks
`data_pipeline.py`:
- required fields are present
- no missing values in required model columns
- generated values are clipped to engineering ranges
- final size must be at least `50,000` rows

`train_model.py`:
- trains RandomForest and benchmark GradientBoosting
- stores `MAE`, `RMSE`, `R2`, and CV metrics in `models/metadata.json`
- saves model and prediction artifacts

`app_dashboard.py`:
- loads model and artifacts
- displays EDA, model quality plots, feature importance
- supports what-if scenario prediction

## Notes and limitations
- Acid-treatment-specific parameters are not fully present in the raw source; they are synthesized with physically plausible rules.
- Therefore, this is a realistic educational project, not a certified production optimizer.
- For operational deployment, replace synthetic-enriched data with field operation logs and retune the model.
