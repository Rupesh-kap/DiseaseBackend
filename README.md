# Disease Prediction Backend

Flask API that predicts one of five outcomes — **Diabetes, Heart Disease,
Hypertension, Respiratory Infection, Healthy** — from patient demographics,
symptoms, and vitals. Built to work with an existing React frontend without
any frontend changes.

## What changed in this refactor

| Area | Before | After |
|---|---|---|
| Dataset | 100% synthetic (`np.random` + hand-written if/else rules) | Built from 5 real public medical datasets, mapped to the same schema — see `DATA_SOURCES.md` |
| Model | Single RandomForest, no comparison | 5 candidates (Logistic Regression, Random Forest, Gradient Boosting, XGBoost, SVM) compared with 5-fold CV; best by macro-F1 auto-selected — see `MODEL_EVALUATION.md` |
| `requirement.txt` | Missing Flask, flask-cors, pandas, numpy, scikit-learn, joblib (app couldn't actually run); included unused `opencv-python` | Corrected to the packages the app actually imports, pinned versions, added `xgboost` |
| `app.py` | Bare `except Exception` returning `str(e)` for every failure; no input range checks | Input clamped to physiologically plausible ranges; 400 vs 500 distinguished; debug/port read from env for deployment |
| Deployment | No Procfile/runtime config | `Procfile`, `runtime.txt` added (see Deployment below) |

**Everything the frontend touches is unchanged:** same routes (`/`, `/health`,
`/predict`), same request JSON shape, same response JSON shape
(`disease`, `confidence`, `riskLevel`, `riskFactors`, `recommendations`, `bmi`).

## Project structure

```
backend/
├── app.py                  # Flask API (routes unchanged, internals hardened)
├── build_dataset.py        # NEW: builds disease_dataset.csv from raw_data/
├── train_model.py          # Rewritten: multi-model comparison + auto-selection
├── disease_dataset.csv     # Generated (real-data-derived, see DATA_SOURCES.md)
├── disease_model.pkl       # Generated: the selected best model
├── scaler.pkl              # Generated: StandardScaler for numerical_cols
├── label_encoders.pkl      # Generated: LabelEncoders for categorical_cols
├── target_encoder.pkl      # Generated: LabelEncoder for the disease label
├── model_info.json         # Generated: feature/column lists, accuracy, comparison table
├── raw_data/                # NEW: the 5 raw source CSVs (see DATA_SOURCES.md)
├── DATA_SOURCES.md         # NEW: full dataset provenance & methodology
├── MODEL_EVALUATION.md     # NEW: model comparison table, confusion matrix, report
├── requirement.txt         # Corrected dependency list (filename kept as-is)
├── Procfile                 # NEW: gunicorn entrypoint for Render/Railway/Heroku
└── runtime.txt              # NEW: Python version pin
```

## Retraining the model later

```bash
pip install -r requirement.txt --break-system-packages   # or a venv, without the flag
python build_dataset.py     # rebuilds disease_dataset.csv from raw_data/
python train_model.py       # compares models, saves the best one + reports
```

Both scripts are deterministic (seeded) — rerunning them reproduces the same
dataset and the same selected model.

## Deployment

The app needs scikit-learn, xgboost, and pandas, which puts it well over
typical serverless size limits — **Vercel's Python serverless functions are
not a good fit here** (250MB unzipped limit; these libraries alone exceed
that once compiled). **Render or Railway are the practical choices** for a
Flask + ML-model backend like this one:

### Render / Railway
1. Push this backend to a GitHub repo.
2. Create a new **Web Service** pointing at the repo.
3. Build command: `pip install -r requirement.txt`
4. Start command: (already in `Procfile`) `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120`
5. Both platforms auto-detect `$PORT`; no extra env vars are required. Set `FLASK_DEBUG=false` in production (defaults to `true` for local dev convenience).

### Local run
```bash
pip install -r requirement.txt --break-system-packages
python app.py
```

## Known limitation (read before demoing)

The model reports very high accuracy (~99.5–99.8%) on its own held-out test
set. This is expected given how the training data was assembled — each
disease class comes from a different real dataset with legitimately strong
diagnostic features (e.g. blood pressure literally defines the Hypertension
class here) — but it means the reported accuracy is **not a reliable
estimate of real-world performance** on live frontend users, whose inputs
won't match any single source distribution as closely. Full explanation in
`DATA_SOURCES.md`.
